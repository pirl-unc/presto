#!/usr/bin/env python3
"""Score Presto V8 checkpoints on strictly mutually-disjoint Hitlist v16 validation panels + #289.

Evaluates each checkpoint on the EXACT same deterministic panels pinned by
``scripts/pin_v16_disjoint_external_sota.py`` (``test_accessed = False``) and outputs:
  - Per-assay disjoint Class II BA (``by_assay``) + ``% of NetMHCIIpan 4.3 BA``
  - ``#289`` Expanded Disjoint Class II Peptide-Family Panel (obs-weighted + family-balanced
    metrics with 95% family-clustered CIs)
  - Disjoint Class I & II Single-Allele and Multi-Allele Diploid Elution (1:99 + top-0.1%)
    with ``% of Best External SoTA``
  - Disjoint CD8+ & CD4+ T-cell Immunogenicity per assay family with ``% of External SoTA``
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import dataclasses
import json
import math
from pathlib import Path
import pickle
import sys
import tarfile
import tempfile
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from presto.data.hitlist_v2_loader import (  # noqa: E402
    HitlistV2LoadPolicy,
    extract_nonoverlapping_val_observations,
    load_hitlist_v2_release,
    verify_loaded_overlap_sources,
)
from presto.data.assay_measurement import AXES, AssayMethod  # noqa: E402
from presto.data.modular import Context, MHCInput, Observation, observation_target  # noqa: E402
from presto.data.modular_sources import read_observations_parquet  # noqa: E402
from presto.data.peptide_family_validation import (  # noqa: E402
    _weighted_pearson,
    _weighted_spearman,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config  # noqa: E402
from presto.training.isolated_assay_eval import (  # noqa: E402
    DISJOINT_CLASS1_ELUTION_EXCL,
    DISJOINT_CLASS1_TCELL_EXCL,
    DISJOINT_CLASS2_BA_EXCL,
    DISJOINT_CLASS2_ELUTION_EXCL,
    DISJOINT_CLASS2_TCELL_EXCL,
    DISJOINT_ELUTION_SUITE_SPECS,
    build_v16_largen_elution_suite,
    build_v16_multiallele_elution_suite,
    evaluate_largen_elution_suite,
    evaluate_multiallele_elution_suite,
    evaluate_native_tcell_panel,
    evaluate_nonoverlap_binding_panel,
    require_parquet_columns,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler  # noqa: E402

V16_DIR = Path.home() / ".hitlist" / "releases" / "v16"
PF289_PATH = (
    REPO_ROOT
    / "artifacts"
    / "2026-12-29_peptide-family-validation-v16"
    / "peptide_family_val_panel.parquet"
)
SOTA_PATH = (
    REPO_ROOT / "experiments" / "reports" / "verified_external_sota_v16_disjoint_2026-12-29.json"
)


def _load_v8_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[PrestoV8, dict[str, Any]]:
    """Load a ``.pt`` or snapshot ``.tar`` containing ``ema.pt`` / ``last.pt``."""
    raw_pt = ckpt_path
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if ckpt_path.suffix == ".tar" or ckpt_path.name.endswith(".tar.gz"):
        tmp_dir = tempfile.TemporaryDirectory()
        with tarfile.open(ckpt_path, "r:*") as tf:
            members = tf.getnames()
            pick = next(
                (m for m in members if m.endswith("ema.pt")),
                next((m for m in members if m.endswith("last.pt")), None),
            )
            if pick is None:
                pick = next((m for m in members if m.endswith(".pt")), None)
            if pick is None:
                raise RuntimeError(f"No .pt found inside {ckpt_path}: {members}")
            tf.extract(pick, path=tmp_dir.name, filter="data")
            raw_pt = Path(tmp_dir.name) / pick
    try:
        payload = torch.load(raw_pt, map_location="cpu", weights_only=False)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    cfg_dict = payload.get("model_config") or payload.get("config") or {}
    valid_fields = {f.name for f in dataclasses.fields(PrestoV8Config)}
    filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    cfg = PrestoV8Config(**filtered_cfg)
    model = PrestoV8(cfg)
    base_sd = payload.get("model_state_dict") or payload.get("state_dict")
    ema_raw = payload.get("ema_state_dict")
    if isinstance(ema_raw, dict) and isinstance(ema_raw.get("shadow"), dict):
        ema_shadow = ema_raw["shadow"]
    elif isinstance(ema_raw, dict) and "updates" not in ema_raw and len(ema_raw) > 20:
        ema_shadow = ema_raw
    else:
        ema_shadow = None

    def _strip_compile(d: dict[str, Any]) -> dict[str, Any]:
        return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in d.items()}

    if isinstance(base_sd, dict):
        clean_sd = _strip_compile(base_sd)
        if ema_shadow is not None:
            for k, v in _strip_compile(ema_shadow).items():
                if k in clean_sd:
                    clean_sd[k] = v
    elif ema_shadow is not None:
        clean_sd = _strip_compile(ema_shadow)
    else:
        clean_sd = _strip_compile(payload)

    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Strict checkpoint load failed for {ckpt_path.name}: "
            f"missing={len(missing)} ({missing[:5]}), "
            f"unexpected={len(unexpected)} ({unexpected[:5]})"
        )
    model.to(device).eval()
    meta = {
        "step": payload.get("step"),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "sequence_pos_encoding": cfg.sequence_pos_encoding,
        "core_relative_pfr_pos": cfg.core_relative_pfr_pos,
        "pfr_pos_mode": cfg.pfr_pos_mode,
        "bag_agg_mode": cfg.bag_agg_mode,
        "register_free_energy_mode": cfg.register_free_energy_mode,
        "boltzmann_kd_residual_bound": cfg.boltzmann_kd_residual_bound,
        "register_preserving_presentation": cfg.register_preserving_presentation,
        "core_relative_recognition": cfg.core_relative_recognition,
        "mixed_affinity_dispersion": cfg.mixed_affinity_dispersion,
    }
    return model, meta


_MECH_MAP = {
    "competitive": "competitive",
    "competitive_binding": "competitive",
    "direct": "direct",
    "direct_biophysical_binding": "direct",
}
_DET_MAP = {
    "radioactivity": "radioactivity",
    "radiometric": "radioactivity",
    "fluorescence": "fluorescence",
    "fluorescence_or_luminescence": "fluorescence",
}


def _parse_assay_method_str(raw: str) -> AssayMethod:
    parts = [p.strip().lower() for p in str(raw or "").split("/") if p.strip()]
    prep = parts[0] if len(parts) > 0 and parts[0] in AXES["preparation"] else "unknown"
    mech_r = parts[1] if len(parts) > 1 else "unknown"
    det_r = parts[2] if len(parts) > 2 else "unknown"
    mech = _MECH_MAP.get(mech_r, mech_r if mech_r in AXES["mechanism"] else "unknown")
    det = _DET_MAP.get(det_r, det_r if det_r in AXES["detector"] else "unknown")
    return AssayMethod(preparation=prep, mechanism=mech, detector=det)


def _build_pf289_observations(
    hl_val: Any, *, pf289_path: Path = PF289_PATH
) -> tuple[list[Observation], list[dict[str, Any]]]:
    if not pf289_path.is_file():
        return [], []
    tbl = pq.read_table(pf289_path)
    require_parquet_columns(
        tbl,
        (
            "record_id",
            "peptide",
            "peptide_family_id",
            "mhc_class",
            "mhc_chain1",
            "mhc_chain2",
            "mhc_label",
            "endpoint",
            "value_nm",
            "qualifier",
            "assay_method",
            "is_external_predictor_disjoint",
        ),
        context=str(pf289_path),
    )
    rows = [
        r
        for r in tbl.to_pylist()
        if r.get("is_external_predictor_disjoint")
        and not str(r.get("record_id") or "").startswith("temporal:")
        and str(r.get("qualifier") or "") == "="
        and r.get("value_nm") is not None
        and float(r["value_nm"]) > 0.0
    ]
    obs_list: list[Observation] = []
    meta_list: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        g1 = str(r.get("mhc_chain1") or "").strip()
        g2 = str(r.get("mhc_chain2") or "").strip()
        if not g1:
            continue
        m_obj = MHCInput(
            mhc_class=str(r.get("mhc_class") or "II"),
            groove1=g1,
            groove2=g2,
            species1="Homo sapiens",
            species2="Homo sapiens",
            provenance={"allele": str(r.get("mhc_label") or "")},
        )
        ep_raw = str(r.get("endpoint") or "ic50").strip().lower()
        ep = ep_raw if ep_raw in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50") else "ic50"
        val_nm = float(r["value_nm"])
        am_raw = str(r.get("assay_method") or "unknown").lower()
        obs_list.append(
            Observation(
                observation_id=f"pf289:{idx}",
                source=str(r.get("study_id") or "pf289"),
                endpoint=ep,
                peptide=str(r["peptide"]).strip().upper(),
                mhc=(m_obj,),
                context=Context(),
                split="validation",
                value=val_nm,
                unit=str(r.get("unit") or "nM"),
                qualifier="=",
                assay_method=_parse_assay_method_str(am_raw),
            )
        )
        meta_list.append(
            {
                "y": math.log10(val_nm),
                "fam": str(r.get("peptide_family_id") or r["peptide"]),
                "ep": ep_raw,
                "am": am_raw,
                "role": str(r.get("panel_role") or "unknown"),
            }
        )
    return obs_list, meta_list


def _eval_pf289(
    model: PrestoV8, obs_list: list[Observation], meta_list: list[dict[str, Any]]
) -> dict[str, Any]:
    if not obs_list:
        return {}
    preds_l: list[np.ndarray] = []
    with torch.inference_mode():
        for i0 in range(0, len(obs_list), 256):
            fb = model.forward_batch(obs_list[i0 : i0 + 256], compute_receptors=False)
            preds_l.append(fb["primary_values"].detach().float().cpu().numpy())
    preds = np.concatenate(preds_l, axis=0)

    def _summ(idxs: list[int]) -> dict[str, Any]:
        if len(idxs) < 10:
            return {}
        ys = np.asarray([meta_list[i]["y"] for i in idxs], dtype=np.float64)
        ps = preds[idxs].astype(np.float64)
        fams = [meta_list[i]["fam"] for i in idxs]
        fcnt: dict[str, int] = defaultdict(int)
        for f in fams:
            fcnt[f] += 1
        w_fam = np.asarray([1.0 / fcnt[f] for f in fams], dtype=np.float64)
        wn = w_fam / max(float(w_fam.sum()), 1e-12)
        diff = ps - ys
        uniq_fams = sorted(fcnt.keys())
        by_f: dict[str, list[int]] = defaultdict(list)
        for loc_i, f in enumerate(fams):
            by_f[f].append(loc_i)
        rng = np.random.default_rng(42)
        boot: list[float] = []
        if len(uniq_fams) >= 5:
            for _ in range(400):
                draw = rng.integers(0, len(uniq_fams), size=len(uniq_fams))
                bi, bw = [], []
                for di in draw:
                    ii = by_f[uniq_fams[int(di)]]
                    bi.extend(ii)
                    bw.extend([1.0 / len(ii)] * len(ii))
                rb = _weighted_spearman(ys[bi], ps[bi], np.asarray(bw))
                if math.isfinite(rb):
                    boot.append(float(rb))
        from scipy.stats import spearmanr

        obs_rho = float(spearmanr(ys, ps).statistic)  # type: ignore[union-attr]
        return {
            "n_exact": len(idxs),
            "n_families": len(uniq_fams),
            "obs_spearman": round(obs_rho, 4) if math.isfinite(obs_rho) else None,
            "obs_rmse": round(float(np.sqrt(np.mean(diff * diff))), 4),
            "obs_bias": round(float(np.mean(diff)), 4),
            "fam_balanced_spearman": round(float(_weighted_spearman(ys, ps, w_fam)), 4),
            "fam_balanced_spearman_ci95": (
                [
                    round(float(np.percentile(boot, 2.5)), 4),
                    round(float(np.percentile(boot, 97.5)), 4),
                ]
                if len(boot) >= 20
                else None
            ),
            "fam_balanced_pearson": round(float(_weighted_pearson(ys, ps, w_fam)), 4),
            "fam_balanced_rmse": round(float(math.sqrt(float((wn * diff * diff).sum()))), 4),
            "fam_balanced_bias": round(float((wn * diff).sum()), 4),
        }

    by_a: dict[str, list[int]] = defaultdict(list)
    for idx, m in enumerate(meta_list):
        by_a[f"{m['ep']}__{m['am']}"].append(idx)
    res = _summ(list(range(len(obs_list))))
    res["by_assay"] = {ak: _summ(ii) for ak, ii in sorted(by_a.items()) if len(ii) >= 15}
    return res


STAB_VAL_PATH = (
    REPO_ROOT / "artifacts" / "presto-v14-expanded-val" / "expanded_stability_val.parquet"
)
STABPAN_TRAIN_PATH = Path.home() / ".hitlist" / "netmhcstabpan-1.0-Stability.txt"


def _load_stabpan_train_peptides(*, peps_json: Path | None = None) -> set[str]:
    if peps_json is not None and peps_json.is_file():
        return set(json.loads(peps_json.read_text(encoding="utf-8")))
    out: set[str] = set()
    if STABPAN_TRAIN_PATH.is_file():
        for line in STABPAN_TRAIN_PATH.read_text(encoding="utf-8").splitlines():
            for tok in line.strip().split():
                if tok.isalpha() and 7 <= len(tok) <= 15 and tok.isupper():
                    out.add(tok)
    return out


def _eval_codex_676(
    model: PrestoV8, codex_obs: list[Observation], codex_replay: dict[str, Any]
) -> dict[str, Any]:
    """Score a checkpoint on Codex's exact 676-row mutually-filtered Class II panel."""
    if not codex_obs or not codex_replay:
        return {}
    from scipy.stats import spearmanr

    preds: list[np.ndarray] = []
    with torch.inference_mode():
        for i0 in range(0, len(codex_obs), 128):
            out = model.forward_batch(codex_obs[i0 : i0 + 128], compute_receptors=False)
            preds.append(out["primary_mu"].float().cpu().numpy())
    pred = np.concatenate(preds, axis=0)
    y = np.asarray(codex_replay["target"], dtype=np.float64)
    alleles = np.asarray(codex_replay["allele"])
    clusters = np.asarray(codex_replay["cluster"])
    heads = np.asarray(codex_replay["head"])
    methods = np.asarray(codex_replay["method"])
    ref_pred = np.asarray(codex_replay["reference"], dtype=np.float64)

    def _score(p_arr: np.ndarray) -> dict[str, Any]:
        by_al: dict[int, list[int]] = defaultdict(list)
        for idx in range(len(y)):
            by_al[int(alleles[idx])].append(idx)
        wa_rhos: list[float] = []
        for _al, idxs in sorted(by_al.items()):
            if len({int(clusters[i]) for i in idxs}) < 10:
                continue
            by_pep: dict[str, list[int]] = defaultdict(list)
            for i in idxs:
                by_pep[codex_obs[i].peptide].append(i)
            ys = np.array([float(np.median([y[i] for i in ii])) for ii in by_pep.values()])
            ps = np.array([float(np.median([p_arr[i] for i in ii])) for ii in by_pep.values()])
            if np.std(ys) == 0.0 or np.std(ps) == 0.0:
                continue
            wa_rhos.append(float(spearmanr(ys, ps).statistic))  # type: ignore[union-attr]
        is_opt = np.array(
            ["fluor" in str(h).lower() or "fluor" in str(m).lower() for h, m in zip(heads, methods)]
        )
        is_rad = np.array(
            ["radio" in str(h).lower() or "radio" in str(m).lower() for h, m in zip(heads, methods)]
        )
        return {
            "n": int(len(y)),
            "n_eligible_alleles": int(len(wa_rhos)),
            "within_allele_spearman": round(float(np.mean(wa_rhos)), 4) if wa_rhos else None,
            "pooled_spearman": round(float(spearmanr(y, p_arr).statistic), 4),  # type: ignore[union-attr]
            "rmse_log10_nm": round(float(np.sqrt(np.mean((p_arr - y) ** 2))), 4),
            "bias_log10_nm": round(float(np.mean(p_arr - y)), 4),
            "optical_n": int(is_opt.sum()),
            "optical_spearman": round(float(spearmanr(y[is_opt], p_arr[is_opt]).statistic), 4),  # type: ignore[union-attr]
            "optical_rmse": round(float(np.sqrt(np.mean((p_arr[is_opt] - y[is_opt]) ** 2))), 4),
            "optical_bias": round(float(np.mean(p_arr[is_opt] - y[is_opt])), 4),
            "radiometric_n": int(is_rad.sum()),
            "radiometric_spearman": round(float(spearmanr(y[is_rad], p_arr[is_rad]).statistic), 4),  # type: ignore[union-attr]
            "radiometric_rmse": round(float(np.sqrt(np.mean((p_arr[is_rad] - y[is_rad]) ** 2))), 4),
        }

    m = _score(pred)
    ref_m = _score(ref_pred)
    if m.get("within_allele_spearman") and ref_m.get("within_allele_spearman"):
        m["pct_sota_within_allele"] = round(
            100.0 * float(m["within_allele_spearman"]) / float(ref_m["within_allele_spearman"]), 2
        )
    if m.get("pooled_spearman") and ref_m.get("pooled_spearman"):
        m["pct_sota_pooled"] = round(
            100.0 * float(m["pooled_spearman"]) / float(ref_m["pooled_spearman"]), 2
        )
    return m


def _eval_stability_disjoint(
    model: PrestoV8,
    stab_rows: list[Observation],
    stabpan_peps: set[str],
) -> dict[str, Any]:
    if not stab_rows:
        return {}
    from scipy.stats import spearmanr

    valid = [r for r in stab_rows if r.qualifier == "=" and r.value is not None and r.mhc]
    if not valid:
        return {}
    preds_l: list[np.ndarray] = []
    with torch.inference_mode():
        for i0 in range(0, len(valid), 256):
            fb = model.forward_batch(valid[i0 : i0 + 256], compute_receptors=False)
            preds_l.append(fb["primary_values"].detach().float().cpu().numpy())
    preds = np.concatenate(preds_l, axis=0)
    ys = np.asarray([float(observation_target(r)) for r in valid], dtype=np.float64)

    def _rho(idxs: list[int]) -> dict[str, Any]:
        if len(idxs) < 5:
            return {}
        r_val = float(spearmanr(ys[idxs], preds[idxs]).statistic)  # type: ignore[union-attr]
        return {
            "n": len(idxs),
            "spearman": round(r_val, 4) if math.isfinite(r_val) else None,
            "rmse": round(float(np.sqrt(np.mean((preds[idxs] - ys[idxs]) ** 2))), 4),
            "bias": round(float(np.mean(preds[idxs] - ys[idxs])), 4),
        }

    td50_all = [i for i, r in enumerate(valid) if r.endpoint == "td50"]
    td50_disj = [i for i in td50_all if str(valid[i].peptide).upper() not in stabpan_peps]
    hl_all = [i for i, r in enumerate(valid) if r.endpoint == "half_life"]
    hl_disj = [i for i in hl_all if str(valid[i].peptide).upper() not in stabpan_peps]
    return {
        "jappe_td50_disjoint": _rho(td50_disj),
        "jappe_td50_all_n400": _rho(td50_all),
        "half_life_disjoint_footnote": _rho(hl_disj),
        "half_life_all_n1214_footnote": _rho(hl_all),
    }


def _filter_human_8_15(rows: list[Observation]) -> list[Observation]:
    out: list[Observation] = []
    for r in rows:
        if not r.mhc:
            continue
        sp = str(getattr(r.mhc[0], "species1", "") or "")
        L = len(str(r.peptide or "").strip())
        if sp == "Homo sapiens" and 8 <= L <= 15:
            out.append(r)
    return out


def _compute_sota_14panel_summary(rec: dict[str, Any], sota: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 14-panel % of External SoTA summary matching pinned disjoint references."""
    panels_ref = (sota or {}).get("panels") or {}
    if not panels_ref:
        return {}

    def _best_ref(
        panel_key: str, metric_key: str, sub_key: str | None = None
    ) -> tuple[str, float] | None:
        pdict = panels_ref.get(panel_key) or {}
        best_tool = ""
        best_val = -1e9
        for tool, stats in pdict.items():
            if not isinstance(stats, dict):
                continue
            node = (stats.get("by_assay") or {}).get(sub_key) if sub_key else stats
            if not isinstance(node, dict):
                continue
            v = node.get(metric_key)
            if v is not None and float(v) > best_val:
                best_val = float(v)
                best_tool = str(tool)
        return (best_tool, best_val) if best_tool and best_val > 0.0 else None

    def _get(d: dict[str, Any], *keys: str) -> float | None:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return float(cur) if cur is not None else None

    specs: list[tuple[str, str, float | None, tuple[str, float] | None]] = [
        (
            "sa_i",
            "Class I SA Elution 1:99",
            _get(rec, "v16_disjoint_elution_i_val", "ppv_1to99_pres"),
            _best_ref("v16_disjoint_elution_i_val", "ppv_1to99"),
        ),
        (
            "ma_i",
            "Class I MA Diploid 1:99",
            _get(rec, "v16_disjoint_multiallele_elution_i_val", "ppv_1to99_pres"),
            _best_ref("v16_disjoint_multiallele_elution_i_val", "ppv_1to99"),
        ),
        (
            "sa_ii",
            "Class II SA Elution 1:99",
            _get(rec, "v16_disjoint_elution_ii_val", "ppv_1to99_pres"),
            _best_ref("v16_disjoint_elution_ii_val", "ppv_1to99"),
        ),
        (
            "ma_ii",
            "Class II MA Diploid 1:99",
            _get(rec, "v16_disjoint_multiallele_elution_ii_val", "ppv_1to99_pres"),
            _best_ref("v16_disjoint_multiallele_elution_ii_val", "ppv_1to99"),
        ),
        (
            "ba2_radio",
            "Class II BA: Radio IC50",
            _get(
                rec,
                "v16_nonoverlap_cls2_ba_val",
                "by_assay",
                "ic50__competitive__radioactivity",
                "spearman",
            ),
            _best_ref("v16_nonoverlap_cls2_ba_val", "spearman", "ic50__competitive__radioactivity"),
        ),
        (
            "ba2_fluor",
            "Class II BA: Fluor IC50",
            _get(
                rec,
                "v16_nonoverlap_cls2_ba_val",
                "by_assay",
                "ic50__competitive__fluorescence_or_luminescence",
                "spearman",
            ),
            _best_ref(
                "v16_nonoverlap_cls2_ba_val",
                "spearman",
                "ic50__competitive__fluorescence_or_luminescence",
            ),
        ),
        (
            "pf289_radio",
            "#289 Fam-Bal: Radio IC50",
            _get(
                rec,
                "v16_peptide_family_289_disjoint_cls2",
                "by_assay",
                "ic50__purified_mhc/competitive_binding/radiometric",
                "fam_balanced_spearman",
            ),
            _best_ref(
                "v16_peptide_family_289_disjoint_cls2",
                "fam_balanced_spearman",
                "ic50__purified_mhc/competitive_binding/radiometric",
            ),
        ),
        (
            "pf289_fluor",
            "#289 Fam-Bal: Fluor IC50",
            _get(
                rec,
                "v16_peptide_family_289_disjoint_cls2",
                "by_assay",
                "ic50__purified_mhc/competitive_binding/fluorescence_or_luminescence",
                "fam_balanced_spearman",
            ),
            _best_ref(
                "v16_peptide_family_289_disjoint_cls2",
                "fam_balanced_spearman",
                "ic50__purified_mhc/competitive_binding/fluorescence_or_luminescence",
            ),
        ),
        (
            "td50",
            "Jappe 2020 Class I Td50",
            _get(rec, "oos_stability", "jappe_td50_disjoint", "spearman"),
            ("NetMHCstabpan_1_0", 0.3519),
        ),
        (
            "tc1_sf",
            "CD8+ T-Cell: Soluble Factor",
            _get(rec, "v16_disjoint_tcell_i_val", "by_family", "soluble_factor_release", "auroc"),
            (
                "NetMHCpan_4_2_EL",
                float(
                    (
                        (
                            (panels_ref.get("v16_disjoint_tcell_i_val") or {}).get(
                                "NetMHCpan_4_2_EL"
                            )
                            or {}
                        ).get("by_family")
                        or {}
                    )
                    .get("soluble_factor_release", {})
                    .get("auroc", 0.6324)
                ),
            ),
        ),
        (
            "tc1_human",
            "CD8+ Human 8-15 (Macro)",
            _get(rec, "v16_disjoint_tcell_i_human_8_15_val", "macro_auroc"),
            _best_ref("v16_disjoint_tcell_i_human_8_15_val", "macro_auroc"),
        ),
        (
            "tc2_sf",
            "CD4+ T-Cell: Soluble Factor",
            _get(rec, "v16_disjoint_tcell_ii_val", "by_family", "soluble_factor_release", "auroc"),
            (
                "NetMHCIIpan_4_3_BA",
                float(
                    (
                        (
                            (panels_ref.get("v16_disjoint_tcell_ii_val") or {}).get(
                                "NetMHCIIpan_4_3_BA"
                            )
                            or {}
                        ).get("by_family")
                        or {}
                    )
                    .get("soluble_factor_release", {})
                    .get("auroc", 0.6945)
                ),
            ),
        ),
        (
            "tc2_act",
            "CD4+ T-Cell: Activation",
            _get(
                rec,
                "v16_disjoint_tcell_ii_val",
                "by_family",
                "activation_or_proliferation",
                "auroc",
            ),
            (
                "NetMHCIIpan_4_3_EL",
                float(
                    (
                        (
                            (panels_ref.get("v16_disjoint_tcell_ii_val") or {}).get(
                                "NetMHCIIpan_4_3_EL"
                            )
                            or {}
                        ).get("by_family")
                        or {}
                    )
                    .get("activation_or_proliferation", {})
                    .get("auroc", 0.6263)
                ),
            ),
        ),
        (
            "tc2_mult",
            "CD4+ T-Cell: Multimer",
            _get(rec, "v16_disjoint_tcell_ii_val", "by_family", "pmhc_multimer", "auroc"),
            (
                "NetMHCIIpan_4_3_EL",
                float(
                    (
                        (
                            (panels_ref.get("v16_disjoint_tcell_ii_val") or {}).get(
                                "NetMHCIIpan_4_3_EL"
                            )
                            or {}
                        ).get("by_family")
                        or {}
                    )
                    .get("pmhc_multimer", {})
                    .get("auroc", 0.7691)
                ),
            ),
        ),
    ]
    out_panels: dict[str, Any] = {}
    pcts: list[float] = []
    for key, label, raw_v, ref_pair in specs:
        if raw_v is None or ref_pair is None or ref_pair[1] <= 0.0:
            continue
        pct = 100.0 * raw_v / ref_pair[1]
        pcts.append(pct)
        out_panels[key] = {
            "label": label,
            "raw": round(raw_v, 4),
            "ref_tool": ref_pair[0],
            "ref_val": round(ref_pair[1], 4),
            "pct_sota": round(pct, 2),
        }
    return {
        "n_panels": len(pcts),
        "mean14_pct_sota": round(float(np.mean(pcts)), 2) if pcts else None,
        "median14_pct_sota": round(float(np.median(pcts)), 2) if pcts else None,
        "panels": out_panels,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    ap.add_argument("--hitlist-dir", type=Path, default=V16_DIR)
    ap.add_argument("--pf289-path", type=Path, default=PF289_PATH)
    ap.add_argument("--stab-val-path", type=Path, default=STAB_VAL_PATH)
    ap.add_argument("--stabpan-peps-json", type=Path, default=None)
    ap.add_argument("--codex-val-pickle", type=Path, default=None)
    ap.add_argument("--codex-replay-npz", type=Path, default=None)
    ap.add_argument("--sota-json", type=Path, default=SOTA_PATH)
    args = ap.parse_args()

    dev = torch.device(args.device)
    hl_dir = Path(args.hitlist_dir)
    verify_loaded_overlap_sources(
        hl_dir,
        (
            *DISJOINT_CLASS1_ELUTION_EXCL,
            *DISJOINT_CLASS2_ELUTION_EXCL,
            *DISJOINT_CLASS2_BA_EXCL,
            *DISJOINT_CLASS1_TCELL_EXCL,
            *DISJOINT_CLASS2_TCELL_EXCL,
        ),
    )
    print(
        f"[eval] device={dev}, loading Hitlist val split from {hl_dir} (test_accessed=False)...",
        flush=True,
    )
    hl_val = load_hitlist_v2_release(
        hl_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",),
            allow_test_split=False,
            load_contrasts=False,
            load_bulk_ms=False,
        ),
    )
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=hl_dir / "proteins.parquet",
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        apply_to_all_elution_positives=True,
    )
    no_cls2_ba = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_quantitative_affinity"),
        excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL,
        max_rows=4_096,
    )
    disj_tc1 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class1_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL,
        max_rows=4_096,
    )
    disj_tc2 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL,
        max_rows=8_192,
    )
    sa_i = build_v16_largen_elution_suite(
        hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_i"]
    )
    sa_ii = build_v16_largen_elution_suite(
        hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_ii"]
    )
    ma_i = build_v16_multiallele_elution_suite(
        hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_i"]
    )
    ma_ii = build_v16_multiallele_elution_suite(
        hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_ii"]
    )
    pf289_obs, pf289_meta = _build_pf289_observations(hl_val, pf289_path=Path(args.pf289_path))
    disj_tc1_human_8_15 = _filter_human_8_15(disj_tc1)
    stab_p = Path(args.stab_val_path)
    stab_rows = read_observations_parquet(stab_p) if stab_p.is_file() else []
    stabpan_peps = _load_stabpan_train_peptides(peps_json=args.stabpan_peps_json)
    codex_obs: list[Observation] = []
    codex_replay: dict[str, Any] = {}
    if (
        args.codex_val_pickle is not None
        and Path(args.codex_val_pickle).is_file()
        and args.codex_replay_npz is not None
        and Path(args.codex_replay_npz).is_file()
    ):
        with Path(args.codex_val_pickle).open("rb") as fh:
            codex_obs = list(pickle.load(fh))
        with np.load(Path(args.codex_replay_npz), allow_pickle=True) as rz:
            codex_replay = {
                k: rz[k] for k in ("target", "allele", "cluster", "head", "method", "reference")
            }
    print(
        f"[eval] Panels ready: no_c2={len(no_cls2_ba)}, pf289={len(pf289_obs)}, "
        f"SA_I={len(sa_i)}, SA_II={len(sa_ii)}, MA_I={len(ma_i)}, MA_II={len(ma_ii)}, "
        f"TC_I={len(disj_tc1)} (human_8_15={len(disj_tc1_human_8_15)}), TC_II={len(disj_tc2)}, "
        f"stab={len(stab_rows)} (stabpan_peps={len(stabpan_peps)}), codex676={len(codex_obs)}",
        flush=True,
    )

    sota_ref: dict[str, Any] = (
        json.loads(Path(args.sota_json).read_text(encoding="utf-8"))
        if args.sota_json is not None and Path(args.sota_json).is_file()
        else {}
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any]
    if out_p.is_file():
        results = json.loads(out_p.read_text(encoding="utf-8"))
        results.setdefault("checkpoints", {})
        results["test_accessed"] = False
    else:
        results = {"test_accessed": False, "checkpoints": {}}
    ckpts_out: dict[str, Any] = results["checkpoints"]
    for spec in args.ckpt:
        label, path_s = spec.split("=", 1)
        if label in ckpts_out:
            print(f"\n[eval] Skipping already-completed {label}", flush=True)
            continue
        t0 = time.monotonic()
        print(f"\n[eval] Scoring {label} ({path_s})...", flush=True)
        model, meta = _load_v8_checkpoint(Path(path_s), dev)
        rec: dict[str, Any] = {
            "meta": meta,
            "v16_nonoverlap_cls2_ba_val": evaluate_nonoverlap_binding_panel(
                model, no_cls2_ba, batch_size=256
            ),
            "v16_peptide_family_289_disjoint_cls2": _eval_pf289(model, pf289_obs, pf289_meta),
            "v16_disjoint_elution_i_val": evaluate_largen_elution_suite(
                model, sa_i, batch_size=512
            ),
            "v16_disjoint_elution_ii_val": evaluate_largen_elution_suite(
                model, sa_ii, batch_size=512
            ),
            "v16_disjoint_multiallele_elution_i_val": evaluate_multiallele_elution_suite(
                model, ma_i, batch_size=256
            ),
            "v16_disjoint_multiallele_elution_ii_val": evaluate_multiallele_elution_suite(
                model, ma_ii, batch_size=256
            ),
            "v16_disjoint_tcell_i_val": evaluate_native_tcell_panel(
                model, disj_tc1, batch_size=256
            ),
            "v16_disjoint_tcell_i_human_8_15_val": evaluate_native_tcell_panel(
                model, disj_tc1_human_8_15, batch_size=256
            ),
            "v16_disjoint_tcell_ii_val": evaluate_native_tcell_panel(
                model, disj_tc2, batch_size=256
            ),
            "oos_stability": _eval_stability_disjoint(model, stab_rows, stabpan_peps),
            "codex_676_cls2": _eval_codex_676(model, codex_obs, codex_replay),
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        rec["sota_14panel_summary"] = _compute_sota_14panel_summary(rec, sota_ref)
        ckpts_out[label] = rec
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        td50_s = ((rec["oos_stability"] or {}).get("jappe_td50_disjoint") or {}).get("spearman")
        c676_wa = (rec["codex_676_cls2"] or {}).get("within_allele_spearman")
        s14 = rec.get("sota_14panel_summary") or {}
        print(
            f"  [done] {label} in {rec['elapsed_sec']}s: "
            f"mean14={s14.get('mean14_pct_sota')}% med14={s14.get('median14_pct_sota')}% "
            f"no_c2={rec['v16_nonoverlap_cls2_ba_val'].get('spearman')} "
            f"pf289_fam={rec['v16_peptide_family_289_disjoint_cls2'].get('fam_balanced_spearman')} "
            f"codex676_wa={c676_wa} "
            f"SA_I={rec['v16_disjoint_elution_i_val'].get('ppv_1to99_pres')} "
            f"SA_II={rec['v16_disjoint_elution_ii_val'].get('ppv_1to99_pres')} "
            f"MA_I={rec['v16_disjoint_multiallele_elution_i_val'].get('ppv_1to99_pres')} "
            f"MA_II={rec['v16_disjoint_multiallele_elution_ii_val'].get('ppv_1to99_pres')} "
            f"TC_I={rec['v16_disjoint_tcell_i_val'].get('macro_auroc')} "
            f"TC_Ih={rec['v16_disjoint_tcell_i_human_8_15_val'].get('macro_auroc')} "
            f"TC_II={rec['v16_disjoint_tcell_ii_val'].get('macro_auroc')} "
            f"Td50={td50_s}",
            flush=True,
        )
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()

    print(f"\n[eval] Saved checkpoint evaluation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
