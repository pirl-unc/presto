"""Offline Codex 4-Gate Checkpoint Evaluator & Per-Example Prediction Dumper for ``PrestoV6``.

Loads any saved ``PrestoV6`` checkpoint (local or from Modal Volume ``presto-checkpoints``),
runs the complete held-out validation suite (Part B 1:99/1:999 Pres vs. Pure-Physics vs. MS_Obs,
isolated binding/stability/T-cell with full ``<=500 nM`` threshold metrics, Wave 9B out-of-protein
Q1 direct-cleavage AUROC, Wave 9B out-of-species vertebrate AUROC/PPV, and Gate 4 mechanistic
KO/Cys/invariance audits), and writes both ``gates_report.json`` and per-example prediction dumps
(``predictions_val.parquet``) without touching sealed ``TEST`` (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.curate_tcell_context import curate_tcell_observation
from presto.data.modular import Observation, observation_target
from presto.data.modular_sources import read_observations_parquet
from presto.data.tcell_assay import TCellTrack
from presto.models.presto_v6 import PrestoV6, PrestoV6Config
from presto.scripts.runplz_presto_v6 import (
    PPV_EXP_NAME,
    VAL_PARQUET_VOL_DIR,
    VOLUME_NAME,
    WAVE9B_VOL_DIR,
    evaluate_v6_suites,
    fetch_volume_file_safe,
)


def _threshold_metrics_500nm(
    rows: list[Observation], preds_log10: np.ndarray, *, mhc_class: str
) -> dict[str, Any]:
    """Compute exact regression + ``<=500 nM`` binary classification metrics for one MHC class."""
    cutoff_l10 = math.log10(500.0)
    ex_y, ex_p = [], []
    bin_y, bin_p = [], []
    for r, p in zip(rows, preds_log10, strict=True):
        if r.endpoint != "ic50" or r.value is None or not r.mhc:
            continue
        if (r.mhc[0].class_override or r.mhc[0].mhc_class) != mhc_class:
            continue
        y_l10 = observation_target(r)
        if r.qualifier == "=":
            ex_y.append(y_l10)
            ex_p.append(float(p))
            bin_y.append(1 if y_l10 <= cutoff_l10 else 0)
            bin_p.append(float(p))
        elif r.qualifier in (">", ">=") and y_l10 >= cutoff_l10:
            bin_y.append(0)
            bin_p.append(float(p))
        elif r.qualifier in ("<", "<=") and y_l10 <= cutoff_l10:
            bin_y.append(1)
            bin_p.append(float(p))

    out: dict[str, Any] = {"n_exact": len(ex_y), "n_binary_500nm": len(bin_y)}
    if len(ex_y) >= 3:
        ya = np.asarray(ex_y, dtype=np.float64)
        pa_arr = np.asarray(ex_p, dtype=np.float64)
        out["spearman"] = round(float(spearmanr(ya, pa_arr).statistic), 4)
        out["pearson"] = round(float(pearsonr(ya, pa_arr).statistic), 4)
        out["rmse_log10_nm"] = round(float(np.sqrt(np.mean((pa_arr - ya) ** 2))), 4)
    if len(bin_y) >= 2 and len(set(bin_y)) == 2:
        yb = np.asarray(bin_y, dtype=int)
        score = -np.asarray(bin_p, dtype=np.float64)  # lower log10(IC50) -> stronger binder
        pred_cls = (np.asarray(bin_p, dtype=np.float64) <= cutoff_l10).astype(int)
        out["auroc_500nm"] = round(float(roc_auc_score(yb, score)), 4)
        out["auprc_500nm"] = round(float(average_precision_score(yb, score)), 4)
        out["accuracy_500nm"] = round(float(accuracy_score(yb, pred_cls)), 4)
        out["balanced_accuracy_500nm"] = round(float(balanced_accuracy_score(yb, pred_cls)), 4)
        out["precision_500nm"] = round(float(precision_score(yb, pred_cls, zero_division=0)), 4)
        out["recall_500nm"] = round(float(recall_score(yb, pred_cls, zero_division=0)), 4)
        out["f1_500nm"] = round(float(f1_score(yb, pred_cls, zero_division=0)), 4)
    return out


def load_v6_model_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    *,
    allow_incompatible_legacy: bool = False,
) -> tuple[PrestoV6, dict]:
    """Load a ``PrestoV6`` checkpoint with strict architecture verification by default (#214).

    Raises ``RuntimeError`` if any parameter keys are missing or unexpected unless
    ``allow_incompatible_legacy=True`` is explicitly requested (in which case
    ``info["strict_load"]`` is set to ``False`` and plotting refuses to merge it).
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = dict(ckpt.get("model_config") or {})
    cfg_fields = set(PrestoV6Config.__dataclass_fields__.keys())
    clean_mc: dict[str, Any] = {}
    for k, v in mc.items():
        if k not in cfg_fields:
            continue
        if k == "assay_tracks" and isinstance(v, (list, tuple)):
            clean_mc[k] = tuple(AssayTrack(**x) if isinstance(x, dict) else x for x in v)
        elif k == "tcell_tracks" and isinstance(v, (list, tuple)):
            clean_mc[k] = tuple(TCellTrack(**x) if isinstance(x, dict) else x for x in v)
        elif isinstance(v, list):
            clean_mc[k] = tuple(v)
        else:
            clean_mc[k] = v
    cfg = PrestoV6Config(**clean_mc)
    model = PrestoV6(cfg).to(device)
    sd = dict(ckpt["model_state_dict"])
    ema_sd = ckpt.get("ema_state_dict")
    used_ema = False
    if isinstance(ema_sd, dict) and isinstance(ema_sd.get("shadow"), dict):
        for k, v in ema_sd["shadow"].items():
            if k in sd:
                sd[k] = v
                used_ema = True
    if allow_incompatible_legacy:
        missing, unexpected = model.load_state_dict(sd, strict=False)
    else:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Incompatible PrestoV6 checkpoint {ckpt_path} (#214): "
                f"{len(missing)} missing keys (e.g. {missing[:5]}), "
                f"{len(unexpected)} unexpected keys (e.g. {unexpected[:5]}). "
                "Evaluate with the matching commit or pass --allow-incompatible-legacy."
            )
    info = {
        "step": int(ckpt.get("step", 0)),
        "run_id": ckpt.get("run_id"),
        "run_name": ckpt.get("run_name"),
        "size_preset": ckpt.get("size_preset"),
        "used_ema": used_ema,
        "strict_load": len(missing) == 0 and len(unexpected) == 0,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "val_history": list(ckpt.get("val_history") or []),
    }
    model.eval()
    return model, info


@torch.no_grad()
def _dump_predictions(
    model: PrestoV6,
    rows: list[Observation],
    suite_name: str,
    *,
    chunk_size: int = 256,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    valid = [r for r in rows if len(r.peptide) >= 5]
    for i in range(0, len(valid), chunk_size):
        sub = valid[i : i + chunk_size]
        b = model.forward_batch(sub, compute_receptors=False)
        prim = b["primary_values"].float().cpu().numpy()
        surf = b["row_log_n_surface"].float().cpu().numpy()
        phys = b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
        ms_obs = b["q4"]["ms_observation"].float().cpu().numpy()
        ms_det = b["q4"]["ms_detectability"].float().cpu().numpy()
        for j, r in enumerate(sub):
            tgt = observation_target(r) if r.value is not None else float("nan")
            records.append(
                {
                    "suite": suite_name,
                    "observation_id": r.observation_id,
                    "endpoint": r.endpoint,
                    "source": r.source,
                    "peptide": r.peptide,
                    "mhc_class": (r.mhc[0].class_override or r.mhc[0].mhc_class) if r.mhc else "",
                    "qualifier": r.qualifier,
                    "target_transformed": float(tgt),
                    "pred_primary": float(prim[j]),
                    "pred_pres": float(surf[j]),
                    "pred_physics": float(phys[j]),
                    "pred_ms_obs": float(ms_obs[j]),
                    "pred_ms_detect": float(ms_det[j]),
                }
            )
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, help="Local path or Modal Volume rel path")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--include-999", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--stage-dir", type=Path, default=Path("/tmp/presto_v6_eval_stage"))
    ap.add_argument(
        "--allow-incompatible-legacy",
        action="store_true",
        help="Allow non-strict loading of older checkpoints (stamped strict_load=False).",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vol = None
    try:
        import importlib

        modal = importlib.import_module("modal")

        vol = modal.Volume.from_name(VOLUME_NAME)
    except Exception:  # noqa: BLE001
        vol = None

    ckpt_p = Path(args.checkpoint)
    if not ckpt_p.is_file():
        ckpt_p = fetch_volume_file_safe(
            vol, VOLUME_NAME, args.checkpoint, args.stage_dir, force_refresh=True
        )

    def _get(rel: str, local_fallback: Path | None = None) -> Path:
        if local_fallback is not None and local_fallback.is_file():
            return local_fallback
        return fetch_volume_file_safe(vol, VOLUME_NAME, rel, args.stage_dir)

    allele_cat_p = _get(f"{PPV_EXP_NAME}/inputs/allele_catalog.json")
    ppv_suite_p = _get(f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz")
    aff_val_p = _get(
        f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet",
        Path("artifacts/2026-12-10_canonical-val-parquet/affinity-validation.parquet"),
    )
    hl_val_p = _get(
        f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet",
        Path("artifacts/2026-12-10_canonical-val-parquet/purified-half_life-validation.parquet"),
    )
    tc_val_p = _get(
        f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet",
        Path("artifacts/2026-12-10_canonical-val-parquet/tcell-val.parquet"),
    )
    q1_p = _get(
        f"{WAVE9B_VOL_DIR}/wave9b_q1_direct_cleavage_v1.parquet",
        Path(
            "artifacts/2026-12-12_wave9b-q1-cleavage-and-species/wave9b_q1_direct_cleavage_v1.parquet"
        ),
    )
    try:
        xsp_p = _get(
            f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v2.parquet",
            Path(
                "artifacts/2026-12-12_wave9b-q1-cleavage-and-species/wave9b_cross_species_val_v2.parquet"
            ),
        )
    except Exception:  # noqa: BLE001
        xsp_p = _get(
            f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v1.parquet",
            Path(
                "artifacts/2026-12-12_wave9b-q1-cleavage-and-species/wave9b_cross_species_val_v1.parquet"
            ),
        )

    allele_cat = json.loads(allele_cat_p.read_text(encoding="utf-8"))
    with gzip.open(ppv_suite_p, "rt", encoding="utf-8") as fh:
        ppv_suite = json.load(fh)
    aff_val = read_observations_parquet(aff_val_p)
    hl_val = read_observations_parquet(hl_val_p)
    tc_val = [curate_tcell_observation(r) for r in read_observations_parquet(tc_val_p)]
    q1_val = [r for r in read_observations_parquet(q1_p) if r.split == "validation"]
    xsp_val = read_observations_parquet(xsp_p)

    model, ckpt_info = load_v6_model_from_checkpoint(
        ckpt_p, device, allow_incompatible_legacy=bool(args.allow_incompatible_legacy)
    )
    if model.config.use_thymic_tolerance:
        from presto.models.thymic_tolerance import HumanThymicIndex

        thym_p = _get(
            "reference/human_thymic_index_v1.npz",
            Path("data/reference/human_thymic_index_v1.npz"),
        )
        model._thymic_index = HumanThymicIndex.load(thym_p)
    val_hist = list(ckpt_info.pop("val_history", []))
    # Also check sibling val_trajectory.jsonl so Gate 2 never loses historical evidence (#215)
    sib_traj = ckpt_p.parent / "val_trajectory.jsonl"
    if not val_hist and sib_traj.is_file():
        val_hist = [
            json.loads(line)
            for line in sib_traj.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    sib_summary = ckpt_p.parent / "summary.json"
    corpus_manifest: dict[str, Any] | None = None
    if sib_summary.is_file():
        corpus_manifest = json.loads(sib_summary.read_text(encoding="utf-8")).get("corpus_manifest")
    rec = evaluate_v6_suites(
        model,
        aff_val=aff_val,
        hl_val=hl_val,
        tc_val=tc_val,
        ppv_suite=ppv_suite,
        allele_cat=allele_cat,
        step_num=ckpt_info["step"],
        include_999=args.include_999,
        chunk_size=args.chunk_size,
        q1_proc_val=q1_val,
        cross_species_val=xsp_val,
        val_history=val_hist,
        corpus_manifest=corpus_manifest,
    )

    # Full <=500 nM thresholded binding metrics + per-example prediction dump
    aff_valid = [r for r in aff_val if r.mhc and len(r.peptide) >= 5]
    aff_preds = []
    with torch.no_grad():
        for i in range(0, len(aff_valid), args.chunk_size):
            aff_preds.append(
                model.forward_batch(aff_valid[i : i + args.chunk_size], compute_receptors=False)[
                    "primary_values"
                ]
                .float()
                .cpu()
                .numpy()
            )
    aff_p_arr = np.concatenate(aff_preds) if aff_preds else np.array([], dtype=np.float64)
    rec["ic50_threshold_500nm"] = {
        "I": _threshold_metrics_500nm(aff_valid, aff_p_arr, mhc_class="I"),
        "II": _threshold_metrics_500nm(aff_valid, aff_p_arr, mhc_class="II"),
    }
    rec["checkpoint_info"] = ckpt_info
    rec["test_accessed"] = False

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_p = args.out_dir / "gates_report.json"
    report_p.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    dump_rows = (
        _dump_predictions(model, aff_valid, "affinity_val", chunk_size=args.chunk_size)
        + _dump_predictions(model, hl_val, "half_life_val", chunk_size=args.chunk_size)
        + _dump_predictions(model, tc_val, "tcell_val", chunk_size=args.chunk_size)
        + _dump_predictions(model, q1_val, "q1_direct_cleavage_val", chunk_size=args.chunk_size)
        + _dump_predictions(model, xsp_val, "cross_species_val", chunk_size=args.chunk_size)
    )
    pq.write_table(
        pa.Table.from_pylist(dump_rows),
        args.out_dir / "predictions_val.parquet",
        compression="zstd",
    )
    print(f"[v6-eval] Wrote {report_p} and {len(dump_rows):,} per-example val predictions.")


if __name__ == "__main__":
    main()
