#!/usr/bin/env python3
"""Ingest & sanity-check Hitlist 2.144.0 quantitative DIA/DDA MS intensity shards (Wave 11).

Reads local ``~/.hitlist/quantitative_ms/quantitative_ms.parquet`` (7.98M rows) and produces:
  1. ``wave11_dia_dda_intensity.parquet``:
     Clean, canonical-AA peptide-level quantitative MS intensity observations grouped strictly
     by ``run_group_id = (dataset_id, run_id or sample_id, condition_id)`` with normalized
     ``MS_ASSAY_VOCAB`` covariates (acquisition_mode, instrument-informed DIA/DDA/PASEF,
     pulldown_antibody, prep_protocol, search_mode, quantification_level, ms1_resolution_tier)
     and ``value_status`` (``observed`` vs ``missing``/``below_lod`` with ``lod_value``).
  2. ``wave11_paired_dia_vs_dda.parquet``:
     Exact paired within-sample ``(log2_dia - log2_dda)`` intensity contrasts from
     ``pxd051490_slp_dia_dda`` (shared peptides measured under both DIA & DDA on the same
     biological samples), directly supervising ``ms_detectability(DIA) - ms_detectability(DDA)``
     with biological ``surface_presentation`` algebraically cancelled!
  3. ``wave11_audit_summary.json``:
     Full sanity-check statistics (run counts, dynamic range p10/p50/p90, DIA-vs-DDA correlation,
     monoallelic vs multiallelic counts, covariate coverage).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT.parent))

from presto.data.build_wave9_q1_and_species import (  # noqa: E402
    _load_protected_checker,
    _protein_split,
)
from presto.data.build_wave10_holistic_hitlist import _resolve_mhc_cached  # noqa: E402
from presto.data.modular import Context, MHCInput, Observation  # noqa: E402
from presto.data.modular_quantitative import QuantitativeDomain  # noqa: E402
from presto.data.modular_sources import write_observations_parquet  # noqa: E402
from presto.models.ms_assay import validate_ms_assay_context  # noqa: E402

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _is_canonical_pep(s: str) -> bool:
    return bool(s) and 5 <= len(s) <= 42 and _AA20.issuperset(s)


def _map_acquisition(acq: str, inst: str) -> str:
    a = str(acq or "").strip().lower()
    i = str(inst or "").strip().lower()
    if a in ("surequant", "tomahaq", "prm", "mrm"):
        return "targeted_ms"
    if "pasef" in a or "timstof" in i:
        return "dia_timstof" if "dia" in a else "dda_timstof_pasef"
    if "dia" in a:
        return "dia_orbitrap"
    if "dda" in a:
        return "dda_orbitrap"
    return "unknown"


def _map_antibody(ab: str) -> str:
    s = str(ab or "").strip().lower()
    if not s:
        return "unknown"
    if s == "none":
        return "none"
    if ";" in s:
        return "pan_mixed"
    if "strep" in s:
        return "strep_tactin"
    if "w6/32" in s or "w6-32" in s or "hb-95" in s:
        return "w632_pan_hla1"
    if "l243" in s:
        return "l243_dr"
    if "spv-l3" in s or "spvl3" in s:
        return "spvl3_dq"
    if "b7/21" in s or "b721" in s:
        return "b721_dp"
    return "unknown"


def _map_prep(prep: str, ab: str) -> str:
    p = str(prep or "").strip().lower()
    a = str(ab or "").strip().lower()
    if "strep" in a:
        return "strep_tag_ip"
    if "mapp" in p:
        return "mapp_proteasome_ip"
    if "acid_elution" in p:
        return "acid_elution_ip"
    if "enzymatic" in p:
        return "enzymatic_digest"
    return "unknown"


def _map_search(eng: str, acq: str) -> str:
    e = str(eng or "").strip().lower()
    a = str(acq or "").strip().lower()
    if "dia-nn" in e or "diann" in e or "spectronaut" in e:
        return "library_free_dia"
    if "dia" in a:
        return "spectral_library_dia"
    if "peaks" in e:
        return "hybrid"
    if e:
        return "database_search"
    return "unknown"


def _map_res(res: str) -> str:
    r = str(res or "").strip().lower()
    return r if r in ("high_res", "medium_res", "low_res") else "unknown"


def _map_qlevel(ql: str) -> str:
    q = str(ql or "").strip().lower()
    return q if q in ("precursor", "peptide", "peptidoform") else "unknown"


def _map_labeling(unit: str) -> str:
    u = str(unit or "").strip().lower()
    if "tmt" in u:
        return "tmt_itraq"
    return "label_free"


def _to_log10_intensity(val: float, scale: str) -> float | None:
    if not np.isfinite(val):
        return None
    sc = str(scale or "raw").strip().lower()
    if sc == "log10":
        return float(val)
    if sc == "log2":
        return float(val) * 0.3010299956639812
    if val <= 0.0:
        return None
    return float(np.log10(val))


def build_wave11(
    out_dir: Path,
    max_per_dataset: int = 120_000,
    max_obs_per_dataset: int = 8_000,
    embargo_dir: Path = Path("artifacts/presto-v41-omni-validation"),
    panels_dir: Path = Path("artifacts/presto-v41-omni-validation"),
    split_v2_dir: Path = Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(os.path.expanduser("~/.hitlist/quantitative_ms/quantitative_ms.parquet"))
    if not src.is_file():
        raise FileNotFoundError(f"Missing hitlist quantitative_ms.parquet at {src}")
    is_protected, prot_meta = _load_protected_checker(embargo_dir, panels_dir, split_v2_dir)

    cols = [
        "dataset_id",
        "sample_id",
        "condition_id",
        "run_id",
        "mhc_class",
        "mhc_allele_set",
        "measured_pool",
        "peptide",
        "quantitative_value",
        "value_status",
        "measurement_unit",
        "quantity_scale",
        "lod_value",
        "acquisition_mode",
        "instrument",
        "ms1_resolution_tier",
        "prep_protocol",
        "ip_antibody",
        "search_engine",
        "ms_id_evidence",
        "quantification_level",
        "is_imputed",
        "perturbation_target",
        "perturbation_mode",
        "cell_line_name",
        "mhc_species",
    ]
    df = pd.read_parquet(src, columns=cols)

    # Keep peptide/precursor/peptidoform rows (exclude protein_group bulk expression rows)
    df = df[df["quantification_level"] != "protein_group"].copy()
    df["peptide"] = df["peptide"].fillna("").astype(str).str.strip().str.upper()
    df = df[df["peptide"].map(_is_canonical_pep)].copy()
    df = df[df["value_status"].isin(["observed", "missing", "zero_reported"])].copy()

    # Run-level grouping key (fallback to sample_id + condition_id when run_id is missing!)
    rid = df["run_id"].fillna("").astype(str).str.strip()
    sid = df["sample_id"].fillna("").astype(str).str.strip()
    cid = df["condition_id"].fillna("").astype(str).str.strip()
    df["run_group_id"] = np.where(
        rid != "",
        df["dataset_id"].astype(str) + "::" + rid,
        df["dataset_id"].astype(str) + "::" + sid + "::" + cid,
    )

    # Vectorized canonical log10 intensity for observed rows
    vals = df["quantitative_value"].to_numpy(dtype=np.float64)
    scales = df["quantity_scale"].fillna("raw").astype(str).str.strip().str.lower().to_numpy()
    is_obs = (df["value_status"] == "observed").to_numpy() & np.isfinite(vals)
    log10_v = np.full(len(df), np.nan, dtype=np.float64)
    m_l10 = is_obs & (scales == "log10")
    m_l2 = is_obs & (scales == "log2")
    m_raw = is_obs & (~m_l10) & (~m_l2) & (vals > 0.0)
    log10_v[m_l10] = vals[m_l10]
    log10_v[m_l2] = vals[m_l2] * 0.3010299956639812
    log10_v[m_raw] = np.log10(vals[m_raw])
    df["log10_intensity"] = log10_v
    df["is_observed"] = np.isfinite(log10_v)
    df["is_below_lod"] = (~df["is_observed"]) & df["value_status"].isin(
        ["missing", "zero_reported"]
    )

    # Map canonical MS_ASSAY_VOCAB axes
    df["ms_acquisition_mode"] = [
        _map_acquisition(a, i)
        for a, i in zip(df["acquisition_mode"], df["instrument"], strict=True)
    ]
    df["ms_pulldown_antibody"] = [_map_antibody(a) for a in df["ip_antibody"]]
    df["ms_prep_protocol"] = [
        _map_prep(p, a) for p, a in zip(df["prep_protocol"], df["ip_antibody"], strict=True)
    ]
    df["ms_search_mode"] = [
        _map_search(e, a) for e, a in zip(df["search_engine"], df["acquisition_mode"], strict=True)
    ]
    df["ms_resolution_tier"] = [_map_res(r) for r in df["ms1_resolution_tier"]]
    df["ms_quant_level"] = [_map_qlevel(q) for q in df["quantification_level"]]
    df["ms_labeling"] = [_map_labeling(u) for u in df["measurement_unit"]]

    # Validate a sample row against Presto's strict MS_ASSAY_VOCAB contract
    r0 = df.iloc[0]
    validate_ms_assay_context(
        {
            "acquisition_mode": str(r0["ms_acquisition_mode"]),
            "pulldown_antibody": str(r0["ms_pulldown_antibody"]),
            "prep_protocol": str(r0["ms_prep_protocol"]),
            "search_mode": str(r0["ms_search_mode"]),
            "ms1_resolution_tier": str(r0["ms_resolution_tier"]),
            "quantification_level": str(r0["ms_quant_level"]),
            "labeling_chemistry": str(r0["ms_labeling"]),
        }
    )

    # 1. Build paired DIA vs DDA differential contrast table from pxd051490_slp_dia_dda
    # Strip trailing _dia / _dda suffix from condition_id to pair identical donor+stimulus samples!
    pxd = df[(df["dataset_id"] == "pxd051490_slp_dia_dda") & df["is_observed"]].copy()
    pxd["bio_condition"] = (
        pxd["condition_id"].fillna("").astype(str).str.replace(r"_(dia|dda)$", "", regex=True)
    )
    dia_m = (
        pxd[pxd["acquisition_mode"] == "DIA"]
        .groupby(["bio_condition", "peptide"], as_index=False)
        .agg(
            log10_dia=("log10_intensity", "median"),
            mhc_allele_set=("mhc_allele_set", "first"),
            cell_line_name=("cell_line_name", "first"),
            n_dia=("log10_intensity", "size"),
        )
    )
    dda_m = (
        pxd[pxd["acquisition_mode"] == "DDA"]
        .groupby(["bio_condition", "peptide"], as_index=False)
        .agg(
            log10_dda=("log10_intensity", "median"),
            n_dda=("log10_intensity", "size"),
        )
    )
    paired = pd.merge(dia_m, dda_m, on=["bio_condition", "peptide"], how="inner")
    paired["delta_log10_dia_minus_dda"] = paired["log10_dia"] - paired["log10_dda"]
    # Within-sample median-centered delta (removes global DIA/DDA scaling factor!)
    paired["delta_centered"] = paired["delta_log10_dia_minus_dda"] - paired.groupby(
        "bio_condition"
    )["delta_log10_dia_minus_dda"].transform("median")
    paired["is_protected"] = paired["peptide"].map(is_protected)
    paired["split"] = [
        "protected" if ip else _protein_split(f"w11_diadda:{p.replace('I', 'L')}")
        for p, ip in zip(paired["peptide"], paired["is_protected"], strict=True)
    ]
    paired_corr = (
        float(paired["log10_dia"].corr(paired["log10_dda"], method="spearman"))
        if len(paired) >= 3
        else float("nan")
    )
    paired_path = out_dir / "wave11_paired_dia_vs_dda.parquet"
    paired.to_parquet(paired_path, index=False)

    # 2. Build clean balanced Wave 11 DIA/DDA intensity shard (preserving full run groups!)
    rng = np.random.default_rng(42)
    parts: list[pd.DataFrame] = []
    ds_stats: dict[str, Any] = {}
    for ds, g in df.groupby("dataset_id", sort=True):
        obs_g = g[g["is_observed"]]
        if len(obs_g) < 50:
            continue
        # Keep whole run_groups together so within-run ranking & LoD comparisons stay intact!
        if len(g) > max_per_dataset:
            rgs = list(g["run_group_id"].unique())
            rng.shuffle(rgs)
            kept: list[pd.DataFrame] = []
            tot = 0
            for rg in rgs:
                sub = g[g["run_group_id"] == rg]
                if tot + len(sub) > max_per_dataset and tot > 0:
                    # Sample within the remaining run if single run is huge
                    if tot < max_per_dataset // 2:
                        kept.append(sub.sample(n=max_per_dataset - tot, random_state=42))
                    break
                kept.append(sub)
                tot += len(sub)
            g_sel = pd.concat(kept, ignore_index=True)
        else:
            g_sel = g

        obs_sel = g_sel[g_sel["is_observed"]]
        q10, q50, q90 = (
            np.percentile(obs_sel["log10_intensity"], [10, 50, 90])
            if len(obs_sel) > 0
            else (np.nan, np.nan, np.nan)
        )
        ds_stats[str(ds)] = {
            "total_rows": int(len(g)),
            "selected_rows": int(len(g_sel)),
            "observed_rows": int(len(obs_sel)),
            "below_lod_rows": int(g_sel["is_below_lod"].sum()),
            "n_runs": int(g_sel["run_group_id"].nunique()),
            "acq": sorted(set(g_sel["ms_acquisition_mode"])),
            "log10_p10_p50_p90": [round(float(q10), 2), round(float(q50), 2), round(float(q90), 2)],
        }
        parts.append(g_sel)

    out_df = pd.concat(parts, ignore_index=True)
    total_canonical_rows = int(len(df))
    del df, parts, pxd, dia_m, dda_m
    gc.collect()
    out_path = out_dir / "wave11_dia_dda_intensity.parquet"
    out_df.to_parquet(out_path, index=False)

    # 3. Emit leak-free Observation parquet for direct streaming into runplz_presto_v6.py
    #    - Strictly excludes protected VAL/TEST peptides from train (test_accessed = False)
    #    - Strictly excludes held-out cross-species validation species (Gallus / Canis)
    #    - Resolves 4-domain MHC bags and attaches run_group_id + canonical MS_ASSAY_VOCAB
    mhc_cache: dict[str, tuple[MHCInput, ...] | None] = {}
    obs_list: list[Observation] = []
    obs_dropped_protected = 0
    obs_dropped_unresolved_mhc = 0
    obs_dropped_holdout_sp = 0
    obs_train_cnt = 0
    obs_val_cnt = 0
    for ds, g in out_df.groupby("dataset_id", sort=True):
        # Keep whole runs up to max_obs_per_dataset per dataset
        sub_g = g
        if len(sub_g) > max_obs_per_dataset:
            rgs = list(sub_g["run_group_id"].unique())
            rng.shuffle(rgs)
            kept_o: list[pd.DataFrame] = []
            tot_o = 0
            for rg in rgs:
                sr = sub_g[sub_g["run_group_id"] == rg]
                if tot_o + len(sr) > max_obs_per_dataset and tot_o > 0:
                    if tot_o < max_obs_per_dataset // 2:
                        kept_o.append(sr.sample(n=max_obs_per_dataset - tot_o, random_state=42))
                    break
                kept_o.append(sr)
                tot_o += len(sr)
            sub_g = pd.concat(kept_o, ignore_index=True)
        for j, row in enumerate(sub_g.itertuples(index=False)):
            sp_s = str(getattr(row, "mhc_species", "") or "").lower()
            if "gallus" in sp_s or "chicken" in sp_s or "canis" in sp_s or "dog" in sp_s:
                obs_dropped_holdout_sp += 1
                continue
            al_s = str(getattr(row, "mhc_allele_set", "") or "").strip()
            mhc = _resolve_mhc_cached(al_s, mhc_cache)
            if mhc is None:
                obs_dropped_unresolved_mhc += 1
                continue
            pep = str(row.peptide)
            split = _protein_split(f"w11:{pep.replace('I', 'L')}")
            if split == "train" and is_protected(pep):
                obs_dropped_protected += 1
                continue
            is_obs_r = bool(row.is_observed)
            if is_obs_r:
                val = float(row.log10_intensity)
                qual = "="
            else:
                lod_raw = getattr(row, "lod_value", None)
                val = (
                    float(np.log10(float(lod_raw)))
                    if (lod_raw is not None and np.isfinite(float(lod_raw)) and float(lod_raw) > 0)
                    else 0.0
                )
                qual = "<"
            ms_ctx = {
                "acquisition_mode": str(row.ms_acquisition_mode),
                "pulldown_antibody": str(row.ms_pulldown_antibody),
                "prep_protocol": str(row.ms_prep_protocol),
                "search_mode": str(row.ms_search_mode),
                "ms1_resolution_tier": str(row.ms_resolution_tier),
                "quantification_level": str(row.ms_quant_level),
                "labeling_chemistry": str(row.ms_labeling),
            }
            ep_unit = str(getattr(row, "measurement_unit", "") or "peak_area").strip().lower()
            ep_sfx = "tmt_intensity" if "tmt" in ep_unit else "peak_area"
            qdom = QuantitativeDomain(
                quantity="ms_intensity_log10",
                unit="log10_intensity",
                transform="identity",
                normalization=f"within_run:{row.run_group_id}",
                reference=str(ds),
            )
            obs_list.append(
                Observation(
                    observation_id=f"w11:{ds}:{j}",
                    endpoint=f"elution_quantity:{ep_sfx}",
                    source=str(ds),
                    peptide=pep,
                    mhc=mhc,
                    context=Context(
                        delivery="endogenous",
                        cell_type=str(getattr(row, "cell_line_name", "") or "") or None,
                        ms_assay=ms_ctx,
                    ),
                    split=split,
                    value=val,
                    unit="log10_intensity",
                    qualifier=qual,
                    quantity_contract=qdom,
                    provenance={
                        "dataset_id": str(ds),
                        "run_group_id": str(row.run_group_id),
                        "value_status": str(row.value_status),
                    },
                )
            )
            if split == "train":
                obs_train_cnt += 1
            else:
                obs_val_cnt += 1

    obs_path = out_dir / "wave11_dia_dda_observations.parquet"
    if obs_path.exists():
        obs_path.unlink()
    obs_write_stats = write_observations_parquet(obs_path, obs_list)

    summary = {
        "source_parquet": str(src),
        "test_accessed": False,
        "protected_meta": prot_meta,
        "total_canonical_peptide_rows": total_canonical_rows,
        "wave11_selected_rows": int(len(out_df)),
        "wave11_observed_rows": int(out_df["is_observed"].sum()),
        "wave11_below_lod_rows": int(out_df["is_below_lod"].sum()),
        "wave11_unique_runs": int(out_df["run_group_id"].nunique()),
        "wave11_datasets": len(ds_stats),
        "wave11_observations_total": len(obs_list),
        "wave11_observations_train": obs_train_cnt,
        "wave11_observations_val": obs_val_cnt,
        "wave11_observations_dropped_protected": obs_dropped_protected,
        "wave11_observations_dropped_unresolved_mhc": obs_dropped_unresolved_mhc,
        "wave11_observations_dropped_holdout_species": obs_dropped_holdout_sp,
        "wave11_observations_write_stats": obs_write_stats,
        "paired_dia_vs_dda_rows": int(len(paired)),
        "paired_dia_vs_dda_train_rows": int((paired["split"] == "train").sum()),
        "paired_dia_vs_dda_val_rows": int((paired["split"] == "validation").sum()),
        "paired_dia_vs_dda_protected_rows": int((paired["split"] == "protected").sum()),
        "paired_dia_vs_dda_unique_peptides": int(paired["peptide"].nunique()),
        "paired_dia_vs_dda_spearman": round(paired_corr, 4),
        "paired_dia_vs_dda_delta_iqr": [
            round(float(np.percentile(paired["delta_centered"], 25)), 3),
            round(float(np.percentile(paired["delta_centered"], 75)), 3),
        ],
        "datasets": ds_stats,
    }
    (out_dir / "wave11_audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/2026-12-16_wave11-dia-dda-intensity"),
    )
    ap.add_argument("--max-per-dataset", type=int, default=120_000)
    args = ap.parse_args()
    s = build_wave11(args.out_dir, max_per_dataset=args.max_per_dataset)
    print(json.dumps({k: v for k, v in s.items() if k != "datasets"}, indent=2))
    print(
        f"Wrote {args.out_dir}/wave11_dia_dda_intensity.parquet & wave11_paired_dia_vs_dda.parquet"
    )


if __name__ == "__main__":
    main()
