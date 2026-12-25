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
from typing import Any, cast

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
from presto.data.quantitative_processing_ingestion import (  # noqa: E402
    _CELL_LINE_ALLELE_FALLBACKS,
)
from presto.models.ms_assay import validate_ms_assay_context  # noqa: E402

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _is_canonical_pep(s: str) -> bool:
    return bool(s) and 5 <= len(s) <= 42 and _AA20.issuperset(s)


def _map_acquisition_scheme(acq: str, pool: str = "") -> str:
    a = str(acq or "").strip().lower()
    p = str(pool or "").strip().lower()
    if "untargeted_tmt" in p:
        return "dda"
    if a in ("surequant", "prm", "mrm"):
        return "targeted_ms2"
    if a == "tomahaq":
        return "targeted_ms3"
    if "dia" in a and "pasef" in a:
        return "dia_pasef"
    if "dda" in a and "pasef" in a:
        return "dda_pasef"
    if "dia" in a:
        return "dia"
    if "dda" in a:
        return "dda"
    return "unknown"


def _map_analyzer_family(inst: str, res_tier: str) -> str:
    s = str(inst or "").strip().lower()
    r = str(res_tier or "").strip().lower()
    if "timstof" in s:
        return "timstof"
    if "tripletof" in s or "qtof" in s or "q-tof" in s:
        return "qtof_medium_res"
    if "tsq" in s or "6495" in s or "triple quad" in s or "qqq" in s:
        return "triple_quad"
    if any(
        tok in s
        for tok in (
            "orbitrap",
            "q exactive",
            "exploris",
            "lumos",
            "eclipse",
            "fusion",
            "elite",
            "velos",
            "ltq-ft",
            "astral",
        )
    ):
        return "orbitrap_high_res"
    if "ion trap" in s or s == "ltq":
        return "ion_trap_low_res"
    if r == "medium_res":
        return "qtof_medium_res"
    if r == "low_res":
        return "ion_trap_low_res"
    if r == "high_res":
        return "orbitrap_high_res"
    return "unknown"


def _map_ion_mobility(acq: str, inst: str) -> str:
    a = str(acq or "").strip().lower()
    i = str(inst or "").strip().lower()
    if "pasef" in a or "timstof" in i:
        return "tims_pasef"
    if "faims" in a or "faims" in i:
        return "faims"
    if a or i:
        return "none"
    return "unknown"


def _map_prep(prep: str, ab: str, ext: str, mc: str) -> str:
    p = str(prep or "").strip().lower()
    a = str(ab or "").strip().lower()
    e = str(ext or "").strip().lower()
    c = str(mc or "").strip().lower()
    if e == "whole_cell_lysate":
        return "whole_cell_lysate"
    if e == "proteasome_mapp_ip" or "mapp" in p or "20s proteasome" in a:
        return "mapp_proteasome_ip"
    if "strep" in a or "strep" in c:
        return "strep_tag_ip"
    if "soluble" in c:
        return "soluble_mhc"
    if "acid_elution" in p or e == "whole_cell_ip":
        return "acid_elution_ip"
    if "enzymatic" in p:
        return "enzymatic_digest"
    if "ultrafiltration" in p:
        return "ultrafiltration"
    if "synthetic" in p or e == "synthetic_pool":
        return "synthetic_assay"
    return "unknown"


def _map_rescoring(eng: str, samp_eng: str = "") -> str:
    e = f"{eng or ''} {samp_eng or ''}".strip().lower()
    if any(tok in e for tok in ("ms2rescore", "msbooster", "prosit", "dia-nn", "diann")):
        return "dl_neural_rescore"
    if any(tok in e for tok in ("percolator", "mokapot")):
        return "ml_percolator"
    return "unknown"


def _map_fragmentation_str(frag: str) -> str:
    f = str(frag or "").strip().lower()
    if not f:
        return "unknown"
    if "ethcd" in f or "etd" in f:
        return "ethcd_etd"
    if "hcd" in f:
        return "hcd"
    if "cid" in f:
        return "cid"
    return "unknown"


def _map_alkylation_str(alk: str) -> str:
    a = str(alk or "").strip().lower()
    if a in ("alkylated", "unalkylated", "open_cysteinylation"):
        return a
    return "unknown"


def _load_v12_sample_metadata(
    corpus_dir: Path | None = None,
) -> tuple[
    dict[str, tuple[str, str, str, str]],
    dict[int, str],
    dict[int, str],
    dict[int, str],
]:
    """Load exact 1:1 ``sample_id -> (frag, alk, eng, allele_set)`` + PMID fallback."""
    candidates: list[Path] = []
    if corpus_dir is not None:
        candidates.append(corpus_dir / "samples.parquet")
    for ver in ("v13", "v12"):
        candidates.append(
            Path(os.path.expanduser(f"~/.hitlist/training_corpus/{ver}/samples.parquet"))
        )
    samp_path = next((p for p in candidates if p.is_file()), None)
    if samp_path is None:
        return {}, {}, {}, {}
    s = pd.read_parquet(
        samp_path,
        columns=[
            "sample_id",
            "pmid",
            "fragmentation",
            "alkylation_state",
            "search_engine",
            "mhc_allele_set",
        ],
    )
    sid_meta: dict[str, tuple[str, str, str, str]] = {}
    for row in s.itertuples(index=False):
        sid = str(getattr(row, "sample_id", "") or "").strip()
        if not sid:
            continue
        sid_meta[sid] = (
            _map_fragmentation_str(str(getattr(row, "fragmentation", "") or "")),
            _map_alkylation_str(str(getattr(row, "alkylation_state", "") or "")),
            str(getattr(row, "search_engine", "") or "").strip(),
            str(getattr(row, "mhc_allele_set", "") or "").strip(),
        )
    pmid_frag: dict[int, str] = {}
    pmid_alk: dict[int, str] = {}
    pmid_eng: dict[int, str] = {}
    for pmid_val, grp in s.groupby("pmid"):
        try:
            pid = int(float(str(pmid_val)))
        except (TypeError, ValueError):
            continue
        frags = [
            _map_fragmentation_str(x)
            for x in grp["fragmentation"].dropna().astype(str).unique()
            if _map_fragmentation_str(x) != "unknown"
        ]
        if len(set(frags)) == 1:
            pmid_frag[pid] = frags[0]
        alks = [
            _map_alkylation_str(x)
            for x in grp["alkylation_state"].dropna().astype(str).unique()
            if _map_alkylation_str(x) != "unknown"
        ]
        if len(set(alks)) == 1:
            pmid_alk[pid] = alks[0]
        engs = [
            str(x).strip()
            for x in grp["search_engine"].dropna().astype(str).unique()
            if str(x).strip()
        ]
        if engs:
            pmid_eng[pid] = "; ".join(sorted(set(engs)))
    return sid_meta, pmid_frag, pmid_alk, pmid_eng


def _map_id_evidence(ev: str) -> str:
    s = str(ev or "").strip().lower()
    if s == "msms":
        return "msms_direct"
    if s == "match_between_runs":
        return "match_between_runs"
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


def _parse_precursor_charge(val: Any) -> int | None:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(fv):
        return None
    iv = int(round(fv))
    return iv if 1 <= iv <= 6 else None


def _sample_whole_runs(
    sub_df: pd.DataFrame, max_rows: int, rng: np.random.Generator
) -> pd.DataFrame:
    if len(sub_df) <= max_rows:
        return sub_df
    rgs = list(sub_df["run_group_id"].unique())
    rng.shuffle(rgs)
    kept: list[pd.DataFrame] = []
    tot = 0
    for rg in rgs:
        sr = sub_df[sub_df["run_group_id"] == rg]
        if tot + len(sr) > max_rows and tot > 0:
            if tot < max_rows // 2:
                kept.append(sr.sample(n=max_rows - tot, random_state=42))
            break
        kept.append(sr)
        tot += len(sr)
    return pd.concat(kept, ignore_index=True) if kept else sub_df.iloc[:0]


def build_wave11(
    out_dir: Path,
    max_per_dataset: int | None = None,
    max_obs_per_dataset: int | None = None,
    embargo_dir: Path = Path("artifacts/presto-v41-omni-validation"),
    panels_dir: Path = Path("artifacts/presto-v41-omni-validation"),
    split_v2_dir: Path = Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
    src_parquet: Path | None = None,
    *,
    max_rt_per_dataset: int | None = None,
    max_im_per_dataset: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if src_parquet is not None:
        src = src_parquet
    else:
        v13_src = Path(os.path.expanduser("~/.hitlist/training_corpus/v13/quantitative_ms.parquet"))
        v12_src = Path(os.path.expanduser("~/.hitlist/training_corpus/v12/quantitative_ms.parquet"))
        legacy_src = Path(os.path.expanduser("~/.hitlist/quantitative_ms/quantitative_ms.parquet"))
        src = v13_src if v13_src.is_file() else (v12_src if v12_src.is_file() else legacy_src)
    if not src.is_file():
        raise FileNotFoundError(f"Missing hitlist quantitative_ms.parquet at {src}")
    is_protected, prot_meta = _load_protected_checker(embargo_dir, panels_dir, split_v2_dir)

    import pyarrow.parquet as pq

    avail_cols = set(pq.read_schema(src).names)
    val_col = "measurement_value" if "measurement_value" in avail_cols else "quantitative_value"
    want_cols = [
        "dataset_id",
        "pmid",
        "sample_id",
        "ms_sample_id",
        "condition_id",
        "run_id",
        "split_partition",
        "precursor_charge",
        "mhc_class",
        "mhc_allele_set",
        "measured_pool",
        "peptide",
        val_col,
        "value_status",
        "measurement_unit",
        "quantity_scale",
        "normalization_method",
        "lod_value",
        "acquisition_mode",
        "instrument",
        "ms1_resolution_tier",
        "prep_protocol",
        "extraction_method",
        "mhc_construct",
        "ip_antibody",
        "search_engine",
        "ms_id_evidence",
        "is_match_between_runs",
        "quantification_level",
        "is_imputed",
        "perturbation_target",
        "perturbation_mode",
        "cell_line_name",
        "mhc_species",
        "retention_time_min",
        "ion_mobility_inv_k0",
    ]
    cols = [c for c in want_cols if c in avail_cols]
    df = pd.read_parquet(src, columns=cols)
    if val_col != "quantitative_value":
        df = df.rename(columns={val_col: "quantitative_value"})
    if "ms_sample_id" not in df.columns:
        df["ms_sample_id"] = ""
    if "is_match_between_runs" not in df.columns:
        df["is_match_between_runs"] = False
    if "split_partition" not in df.columns:
        df["split_partition"] = "train"
    if "precursor_charge" not in df.columns:
        df["precursor_charge"] = np.nan
    sid_meta, pmid_frag, pmid_alk, pmid_eng = _load_v12_sample_metadata(src.parent)

    # Strictly drop Hitlist test-partition rows from Wave 11 (zero test leakage!)
    sp_norm = df["split_partition"].fillna("train").astype(str).str.strip().str.lower()
    dropped_hitlist_test = int((sp_norm == "test").sum())
    df = df[sp_norm != "test"].copy()
    df["split_partition"] = (
        df["split_partition"].fillna("train").astype(str).str.strip().str.lower()
    )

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

    # Map all 10 orthogonal MS_ASSAY_VOCAB axes using exact 1:1 ms_sample_id FK join first,
    # falling back to PMID-level backfill only when ms_sample_id is unlinked!
    pmids = df["pmid"].fillna(-1).astype(np.int64).tolist()
    ms_sids = df["ms_sample_id"].fillna("").astype(str).str.strip().tolist()
    raw_al_sets = df["mhc_allele_set"].fillna("").astype(str).str.strip().tolist()
    fk_linked_rows = 0
    fk_allele_backfilled = 0
    frag_out: list[str] = []
    alk_out: list[str] = []
    samp_eng_out: list[str] = []
    merged_al_out: list[str] = []
    for pid, msid, raw_al in zip(pmids, ms_sids, raw_al_sets, strict=True):
        sm = sid_meta.get(msid) if msid else None
        if sm is not None:
            fk_linked_rows += 1
            s_frag, s_alk, s_eng, s_al = sm
            frag_out.append(s_frag if s_frag != "unknown" else pmid_frag.get(pid, "unknown"))
            alk_out.append(s_alk if s_alk != "unknown" else pmid_alk.get(pid, "unknown"))
            samp_eng_out.append(s_eng or pmid_eng.get(pid, ""))
            if not raw_al and s_al:
                merged_al_out.append(s_al)
                fk_allele_backfilled += 1
            else:
                merged_al_out.append(raw_al)
        else:
            frag_out.append(pmid_frag.get(pid, "unknown"))
            alk_out.append(pmid_alk.get(pid, "unknown"))
            samp_eng_out.append(pmid_eng.get(pid, ""))
            merged_al_out.append(raw_al)
    df["mhc_allele_set"] = merged_al_out
    df["ms_alkylation_state"] = alk_out
    df["ms_labeling"] = [_map_labeling(u) for u in df["measurement_unit"]]
    df["ms_fragmentation_mode"] = frag_out
    df["ms_prep_protocol"] = [
        _map_prep(p, a, e, mc)
        for p, a, e, mc in zip(
            df["prep_protocol"],
            df["ip_antibody"],
            df["extraction_method"],
            df["mhc_construct"],
            strict=True,
        )
    ]
    df["ms_acquisition_scheme"] = [
        _map_acquisition_scheme(a, pool)
        for a, pool in zip(df["acquisition_mode"], df["measured_pool"], strict=True)
    ]
    df["ms_analyzer_family"] = [
        _map_analyzer_family(i, r)
        for i, r in zip(df["instrument"], df["ms1_resolution_tier"], strict=True)
    ]
    df["ms_ion_mobility"] = [
        _map_ion_mobility(a, i)
        for a, i in zip(df["acquisition_mode"], df["instrument"], strict=True)
    ]
    df["ms_search_mode"] = [
        _map_search(e, a) for e, a in zip(df["search_engine"], df["acquisition_mode"], strict=True)
    ]
    df["ms_rescoring_method"] = [
        _map_rescoring(e, se) for e, se in zip(df["search_engine"], samp_eng_out, strict=True)
    ]
    df["ms_id_evidence_norm"] = [
        "match_between_runs" if bool(is_mbr) else _map_id_evidence(ev)
        for ev, is_mbr in zip(
            df["ms_id_evidence"], df["is_match_between_runs"].fillna(False), strict=True
        )
    ]

    # Validate a sample row against Presto's strict 10-axis orthogonal MS_ASSAY_VOCAB contract
    r0 = df.iloc[0]
    validate_ms_assay_context(
        {
            "alkylation_state": str(r0["ms_alkylation_state"]),
            "labeling_chemistry": str(r0["ms_labeling"]),
            "fragmentation_mode": str(r0["ms_fragmentation_mode"]),
            "prep_protocol": str(r0["ms_prep_protocol"]),
            "acquisition_scheme": str(r0["ms_acquisition_scheme"]),
            "analyzer_family": str(r0["ms_analyzer_family"]),
            "ion_mobility": str(r0["ms_ion_mobility"]),
            "search_mode": str(r0["ms_search_mode"]),
            "rescoring_method": str(r0["ms_rescoring_method"]),
            "id_evidence": str(r0["ms_id_evidence_norm"]),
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
        # Lossless by default (max_per_dataset=None); only cap when caller explicitly requests one.
        if (
            max_per_dataset is not None
            and int(max_per_dataset) > 0
            and len(g) > int(max_per_dataset)
        ):
            cap_ds = int(max_per_dataset)
            rgs = list(g["run_group_id"].unique())
            rng.shuffle(rgs)
            kept: list[pd.DataFrame] = []
            tot = 0
            for rg in rgs:
                sub = g[g["run_group_id"] == rg]
                if tot + len(sub) > cap_ds and tot > 0:
                    # Sample within the remaining run if single run is huge
                    if tot < cap_ds // 2:
                        kept.append(sub.sample(n=cap_ds - tot, random_state=42))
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
            "acq": sorted(set(g_sel["ms_acquisition_scheme"])),
            "frag": sorted(set(g_sel["ms_fragmentation_mode"])),
            "alk": sorted(set(g_sel["ms_alkylation_state"])),
            "rescore": sorted(set(g_sel["ms_rescoring_method"])),
            "log10_p10_p50_p90": [round(float(q10), 2), round(float(q50), 2), round(float(q90), 2)],
        }
        parts.append(g_sel)

    out_df = pd.concat(parts, ignore_index=True)
    total_canonical_rows = int(len(df))
    del df, parts, pxd, dia_m, dda_m
    gc.collect()
    out_path = out_dir / "wave11_dia_dda_intensity.parquet"
    out_df.to_parquet(out_path, index=False)

    # 3. Emit leak-free Observation parquet via streaming generator (zero 2M-object RAM spike!)
    #    - Strictly excludes protected VAL/TEST peptides from train (test_accessed = False)
    #    - Strictly excludes held-out cross-species validation species (Gallus / Canis)
    #    - Resolves 4-domain MHC bags and attaches run_group_id + canonical MS_ASSAY_VOCAB
    mhc_cache: dict[str, tuple[MHCInput, ...] | None] = {}
    obs_total_cnt = 0
    obs_dropped_protected = 0
    obs_dropped_unresolved_mhc = 0
    obs_dropped_holdout_sp = 0
    obs_train_cnt = 0
    obs_val_cnt = 0

    def _iter_dia_dda_obs():
        nonlocal obs_total_cnt, obs_dropped_protected, obs_dropped_unresolved_mhc
        nonlocal obs_dropped_holdout_sp, obs_train_cnt, obs_val_cnt
        for ds, g in out_df.groupby("dataset_id", sort=True):
            # Lossless by default (max_obs_per_dataset=None); only cap when explicitly requested.
            sub_g = g
            if (
                max_obs_per_dataset is not None
                and int(max_obs_per_dataset) > 0
                and len(sub_g) > int(max_obs_per_dataset)
            ):
                cap_obs = int(max_obs_per_dataset)
                rgs = list(sub_g["run_group_id"].unique())
                rng.shuffle(rgs)
                kept_o: list[pd.DataFrame] = []
                tot_o = 0
                for rg in rgs:
                    sr = sub_g[sub_g["run_group_id"] == rg]
                    if tot_o + len(sr) > cap_obs and tot_o > 0:
                        if tot_o < cap_obs // 2:
                            kept_o.append(sr.sample(n=cap_obs - tot_o, random_state=42))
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
                cell_nm = str(getattr(row, "cell_line_name", "") or "").strip()
                if not al_s and cell_nm in _CELL_LINE_ALLELE_FALLBACKS:
                    al_s = ";".join(_CELL_LINE_ALLELE_FALLBACKS[cell_nm])
                mhc = _resolve_mhc_cached(al_s, mhc_cache)
                if mhc is None:
                    obs_dropped_unresolved_mhc += 1
                    continue
                pep = str(row.peptide)
                sp_part = str(getattr(row, "split_partition", "train") or "train").lower()
                split = (
                    "validation"
                    if sp_part == "val"
                    else _protein_split(f"w11:{pep.replace('I', 'L')}")
                )
                if split == "train" and is_protected(pep):
                    obs_dropped_protected += 1
                    continue
                z_chg = _parse_precursor_charge(getattr(row, "precursor_charge", None))
                is_obs_r = bool(row.is_observed)
                if is_obs_r:
                    val = float(cast(Any, row.log10_intensity))
                    qual = "="
                else:
                    lod_raw = getattr(row, "lod_value", None)
                    val = (
                        float(np.log10(float(lod_raw)))
                        if (
                            lod_raw is not None
                            and np.isfinite(float(lod_raw))
                            and float(lod_raw) > 0
                        )
                        else 0.0
                    )
                    qual = "<"
                ms_ctx = {
                    k: v
                    for k, v in (
                        ("alkylation_state", str(row.ms_alkylation_state)),
                        ("labeling_chemistry", str(row.ms_labeling)),
                        ("fragmentation_mode", str(row.ms_fragmentation_mode)),
                        ("prep_protocol", str(row.ms_prep_protocol)),
                        ("acquisition_scheme", str(row.ms_acquisition_scheme)),
                        ("analyzer_family", str(row.ms_analyzer_family)),
                        ("ion_mobility", str(row.ms_ion_mobility)),
                        ("search_mode", str(row.ms_search_mode)),
                        ("rescoring_method", str(row.ms_rescoring_method)),
                        ("id_evidence", str(row.ms_id_evidence_norm)),
                    )
                    if v and v != "unknown"
                }
                ep_unit = str(getattr(row, "measurement_unit", "") or "peak_area").strip().lower()
                base_sfx = "tmt_intensity" if "tmt" in ep_unit else "peak_area"
                sch = str(row.ms_acquisition_scheme)
                if sch in ("dia", "dia_pasef"):
                    ep_pfx = "dia"
                elif sch in ("dda", "dda_pasef"):
                    ep_pfx = "dda"
                elif sch in ("targeted_ms2", "targeted_ms3"):
                    ep_pfx = "targeted"
                else:
                    ep_pfx = "shotgun"
                ep_full = f"elution_quantity:{ep_pfx}_{base_sfx}"
                qdom = QuantitativeDomain(
                    quantity=f"ms_{ep_pfx}_intensity_log10",
                    unit="log10_intensity",
                    transform="identity",
                    normalization=f"within_run:{row.run_group_id}",
                    reference=str(ds),
                )
                sp_clean = str(getattr(row, "mhc_species", "") or "").strip()
                sp_map = (
                    {"apc": sp_clean, "mhc1": sp_clean, "mhc2": sp_clean}
                    if sp_clean and sp_clean.lower() not in ("nan", "none")
                    else {}
                )
                if split == "train":
                    obs_train_cnt += 1
                else:
                    obs_val_cnt += 1
                obs_total_cnt += 1
                yield Observation(
                    observation_id=f"w11:{ds}:{j}",
                    endpoint=ep_full,
                    source=str(ds),
                    peptide=pep,
                    mhc=mhc,
                    context=Context(
                        species=sp_map,
                        delivery="endogenous",
                        cell_type=cell_nm or None,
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
                        **({"precursor_charge": z_chg} if z_chg is not None else {}),
                        **({"unseen_study_val": True} if sp_part == "val" else {}),
                    },
                )

    obs_path = out_dir / "wave11_dia_dda_observations.parquet"
    if obs_path.exists():
        obs_path.unlink()
    obs_write_stats = write_observations_parquet(obs_path, _iter_dia_dda_obs())

    # 4. Emit strictly MHC-free MS physics observations via streaming generator (RT & TIMS 1/K0)
    #    - Respects Hitlist split_partition (val studies like Sarkizova stay 100% in VAL as
    #      unseen-lab / unseen-run generalization benchmarks; zero train leak!)
    #    - Preserves whole runs when capping and preserves precursor_charge for IM & RT!
    phys_total_cnt = 0
    rt_cnt = 0
    rt_unseen_study_val_cnt = 0
    im_cnt = 0
    im_with_charge_cnt = 0

    def _iter_ms_physics_obs():
        nonlocal phys_total_cnt, rt_cnt, rt_unseen_study_val_cnt, im_cnt, im_with_charge_cnt
        for ds, g in out_df.groupby("dataset_id", sort=True):
            obs_only = g[g["is_observed"]]
            if len(obs_only) == 0:
                continue
            # LC retention time (lossless by default; whole-run cap only when explicitly requested)
            rt_sub = obs_only[obs_only["retention_time_min"].notna()]
            if len(rt_sub) >= 20:
                if max_rt_per_dataset is not None and int(max_rt_per_dataset) > 0:
                    rt_sub = _sample_whole_runs(rt_sub, int(max_rt_per_dataset), rng)
                for j, row in enumerate(rt_sub.itertuples(index=False)):
                    rt_v = float(cast(Any, row.retention_time_min))
                    if not np.isfinite(rt_v) or rt_v <= 0.0:
                        continue
                    pep = str(row.peptide)
                    sp_part = str(getattr(row, "split_partition", "train") or "train").lower()
                    sp = (
                        "validation"
                        if sp_part == "val"
                        else _protein_split(f"w11_phys:{pep.replace('I', 'L')}")
                    )
                    if sp == "train" and is_protected(pep):
                        continue
                    z_chg = _parse_precursor_charge(getattr(row, "precursor_charge", None))
                    ms_ctx_p = {
                        k: v
                        for k, v in (
                            ("alkylation_state", str(row.ms_alkylation_state)),
                            ("labeling_chemistry", str(row.ms_labeling)),
                            ("acquisition_scheme", str(row.ms_acquisition_scheme)),
                            ("analyzer_family", str(row.ms_analyzer_family)),
                            ("ion_mobility", str(row.ms_ion_mobility)),
                        )
                        if v and v != "unknown"
                    }
                    prov_rt: dict[str, Any] = {
                        "dataset_id": str(ds),
                        "run_group_id": str(row.run_group_id),
                    }
                    if z_chg is not None:
                        prov_rt["precursor_charge"] = z_chg
                    if sp_part == "val":
                        prov_rt["unseen_study_val"] = True
                        rt_unseen_study_val_cnt += 1
                    rt_cnt += 1
                    phys_total_cnt += 1
                    yield Observation(
                        observation_id=f"w11rt:{ds}:{j}",
                        endpoint="ms_quantity:retention_time",
                        source=str(ds),
                        peptide=pep,
                        mhc=(),
                        context=Context(ms_assay=ms_ctx_p),
                        split=sp,
                        value=rt_v,
                        unit="min",
                        qualifier="=",
                        quantity_contract=QuantitativeDomain(
                            quantity="lc_retention_time_min",
                            unit="min",
                            transform="identity",
                            normalization=f"within_run:{row.run_group_id}",
                            reference=str(ds),
                        ),
                        provenance=prov_rt,
                    )
            # Gas-phase TIMS ion mobility 1/K0 (lossless by default; cap only if requested)
            im_sub = obs_only[obs_only["ion_mobility_inv_k0"].notna()]
            if len(im_sub) >= 20:
                if max_im_per_dataset is not None and int(max_im_per_dataset) > 0:
                    im_sub = _sample_whole_runs(im_sub, int(max_im_per_dataset), rng)
                for j, row in enumerate(im_sub.itertuples(index=False)):
                    im_v = float(cast(Any, row.ion_mobility_inv_k0))
                    if not np.isfinite(im_v) or im_v <= 0.0:
                        continue
                    pep = str(row.peptide)
                    sp_part = str(getattr(row, "split_partition", "train") or "train").lower()
                    sp = (
                        "validation"
                        if sp_part == "val"
                        else _protein_split(f"w11_phys:{pep.replace('I', 'L')}")
                    )
                    if sp == "train" and is_protected(pep):
                        continue
                    z_chg = _parse_precursor_charge(getattr(row, "precursor_charge", None))
                    if z_chg is not None:
                        im_with_charge_cnt += 1
                    ms_ctx_p = {
                        k: v
                        for k, v in (
                            ("alkylation_state", str(row.ms_alkylation_state)),
                            ("labeling_chemistry", str(row.ms_labeling)),
                            ("acquisition_scheme", str(row.ms_acquisition_scheme)),
                            ("analyzer_family", str(row.ms_analyzer_family)),
                            ("ion_mobility", str(row.ms_ion_mobility)),
                        )
                        if v and v != "unknown"
                    }
                    prov_im: dict[str, Any] = {
                        "dataset_id": str(ds),
                        "run_group_id": str(row.run_group_id),
                    }
                    if z_chg is not None:
                        prov_im["precursor_charge"] = z_chg
                    if sp_part == "val":
                        prov_im["unseen_study_val"] = True
                    im_cnt += 1
                    phys_total_cnt += 1
                    yield Observation(
                        observation_id=f"w11im:{ds}:{j}",
                        endpoint="ms_quantity:ion_mobility",
                        source=str(ds),
                        peptide=pep,
                        mhc=(),
                        context=Context(ms_assay=ms_ctx_p),
                        split=sp,
                        value=im_v,
                        unit="inv_k0",
                        qualifier="=",
                        quantity_contract=QuantitativeDomain(
                            quantity="ion_mobility_inv_k0",
                            unit="inv_k0",
                            transform="identity",
                            normalization=f"within_run:{row.run_group_id}",
                            reference=str(ds),
                        ),
                        provenance=prov_im,
                    )

    phys_path = out_dir / "wave11_ms_physics_observations.parquet"
    if phys_path.exists():
        phys_path.unlink()
    phys_write_stats = write_observations_parquet(phys_path, _iter_ms_physics_obs())
    if phys_total_cnt == 0 and phys_path.exists():
        phys_path.unlink()
        phys_write_stats = {}

    summary = {
        "source_parquet": str(src),
        "test_accessed": False,
        "explicit_caps": {
            "max_per_dataset": max_per_dataset,
            "max_obs_per_dataset": max_obs_per_dataset,
            "max_rt_per_dataset": max_rt_per_dataset,
            "max_im_per_dataset": max_im_per_dataset,
        },
        "protected_meta": prot_meta,
        "total_canonical_peptide_rows": total_canonical_rows,
        "fk_ms_sample_id_linked_rows": fk_linked_rows,
        "fk_mhc_allele_set_backfilled_rows": fk_allele_backfilled,
        "wave11_selected_rows": int(len(out_df)),
        "wave11_observed_rows": int(out_df["is_observed"].sum()),
        "wave11_below_lod_rows": int(out_df["is_below_lod"].sum()),
        "wave11_unique_runs": int(out_df["run_group_id"].nunique()),
        "wave11_datasets": len(ds_stats),
        "wave11_observations_total": obs_total_cnt,
        "wave11_observations_train": obs_train_cnt,
        "wave11_observations_val": obs_val_cnt,
        "wave11_observations_dropped_protected": obs_dropped_protected,
        "wave11_observations_dropped_unresolved_mhc": obs_dropped_unresolved_mhc,
        "wave11_observations_dropped_holdout_species": obs_dropped_holdout_sp,
        "wave11_observations_write_stats": obs_write_stats,
        "wave11_dropped_hitlist_test_rows": dropped_hitlist_test,
        "wave11_ms_physics_total": phys_total_cnt,
        "wave11_ms_physics_rt_rows": rt_cnt,
        "wave11_ms_physics_rt_unseen_study_val_rows": rt_unseen_study_val_cnt,
        "wave11_ms_physics_im_rows": im_cnt,
        "wave11_ms_physics_im_with_charge_rows": im_with_charge_cnt,
        "wave11_ms_physics_write_stats": phys_write_stats,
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
    ap.add_argument("--max-per-dataset", type=int, default=None)
    ap.add_argument("--max-obs-per-dataset", type=int, default=None)
    ap.add_argument("--max-rt-per-dataset", type=int, default=None)
    ap.add_argument("--max-im-per-dataset", type=int, default=None)
    args = ap.parse_args()
    s = build_wave11(
        args.out_dir,
        max_per_dataset=args.max_per_dataset,
        max_obs_per_dataset=args.max_obs_per_dataset,
        max_rt_per_dataset=args.max_rt_per_dataset,
        max_im_per_dataset=args.max_im_per_dataset,
    )
    print(json.dumps({k: v for k, v in s.items() if k != "datasets"}, indent=2))
    print(
        f"Wrote {args.out_dir}/wave11_dia_dda_intensity.parquet & wave11_paired_dia_vs_dda.parquet"
    )


if __name__ == "__main__":
    main()
