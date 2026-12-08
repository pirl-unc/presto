"""Leak-free ingestion of quantitative antigen-processing perturbation datasets from hitlist.

Builds a canonical Presto v2 ZSTD Parquet shard (`quantitative_apc_contrasts_v1.parquet`)
carrying `QUANT_CONTRAST_KEY = "apc_quantitative_contrast"` observations with explicit
calibration, censoring, perturbation-mode, and bulk-proteomics adjustment metadata:

  1. `shapiro_2025_hap1` (PMID 40113210, hitlist `quantitative_ms.parquet`):
     11 single-gene KOs (`B2M`, `TAP1`, `TAP2`, `TAPBP`, `ERAP1`, `CALR`, `CANX`, `PDIA3`,
     `GANAB`, `IRF2`, `SPPL3`) vs. `hap1_wildtype` on haploid HAP1 (`HLA-A*02:01`,
     `HLA-B*40:01`, `HLA-C*03:04`), adjusted by `matched_bulk_proteomics` protein log2FC
     where matched, with replicate-supported censored gains/losses (TEIPPs & ERAP1-KO long
     ligands) and an explicit B2M-KO non-specific IP-background contaminant guard.
  2. `sanz_bravo_2018b_erap2_oe` (PMID 29769354, PXD007679):
     Quantitative **ERAP2 overexpression** (`PF-ERAP2` vs. ERAP2-negative `PF-GFP` control
     on `HLA-A*29:02`) — explicitly encoded as `transfection:ERAP2` + `Component("intact")`
     vs. `Component("lost")` (NOT mislabeled as a KO), `calibration_mode="lfq_relative"`.
  3. `stopfer_2020_hipmhc_tmt` (PMID 32488085, hitlist `quantitative_ms.parquet`):
     Absolute **hipMHC-calibrated TMT** `IFNG` vs. `DMSO` and `palbociclib` vs. `DMSO` across
     `SK-MEL-5`, `SK-MEL-2`, `SK-MEL-28`, and `IPC-298` (`calibration_mode="hipmhc_absolute"`),
     preserving true absolute surface-yield elevation alongside within-plex selectivity.

Every peptide is strictly screened against the canonical Class I validation + sealed test
embargo (`ClassSeparatedProtectedIndex`: exact + 8-mer + equal-length Hamming-1,
`test_accessed = False`) and/or an explicit `excluded_il_keys` file.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..training.apc_contrasts import QUANT_CONTRAST_KEY
from .hitlist_binding_expansion import FastGrooveResolver
from .modular import Component, Context, ContextAssertion, Exposure, MHCInput, Observation
from .modular_sources import write_observations_parquet

VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_UNIPROT_RE = re.compile(r"(?:sp|tr)\|([A-Z0-9]+(?:-\d+)?)\|")

# HAP1 KO condition_id -> APM component gene symbol
SHAPIRO_KO_MAP: dict[str, str] = {
    "hap1_b2m_ko": "B2M",
    "hap1_calr_ko": "CALR",
    "hap1_canx_ko": "CANX",
    "hap1_erap1_ko": "ERAP1",
    "hap1_ganab_ko": "GANAB",
    "hap1_irf2_ko": "IRF2",
    "hap1_pdia3_ko": "PDIA3",
    "hap1_sppl3_ko": "SPPL3",
    "hap1_tap1_ko": "TAP1",
    "hap1_tap2_ko": "TAP2",
    "hap1_tapbp_ko": "TAPBP",
}

# Stopfer 2020 condition_id -> (cell_line_prefix, mode, intervention_or_cytokine, dose_tag)
STOPFER_COND_MAP: dict[str, tuple[str, str, str, str]] = {
    "sk_mel_5_ifng": ("SK-MEL-5", "cytokine", "IFNG", "10ng_ml"),
    "sk_mel_2_ifng": ("SK-MEL-2", "cytokine", "IFNG", "10ng_ml"),
    "sk_mel_28_ifng": ("SK-MEL-28", "cytokine", "IFNG", "10ng_ml"),
    "ipc_298_ifng": ("IPC-298", "cytokine", "IFNG", "10ng_ml"),
    "sk_mel_5_palbociclib_1um": ("SK-MEL-5", "drug", "drug:palbociclib", "1um"),
    "sk_mel_5_palbociclib_10um": ("SK-MEL-5", "drug", "drug:palbociclib", "10um"),
    "sk_mel_2_palbociclib_1um": ("SK-MEL-2", "drug", "drug:palbociclib", "1um"),
    "sk_mel_2_palbociclib_10um": ("SK-MEL-2", "drug", "drug:palbociclib", "10um"),
    "sk_mel_28_palbociclib_1um": ("SK-MEL-28", "drug", "drug:palbociclib", "1um"),
    "sk_mel_28_palbociclib_10um": ("SK-MEL-28", "drug", "drug:palbociclib", "10um"),
    "ipc_298_palbociclib_1um": ("IPC-298", "drug", "drug:palbociclib", "1um"),
    "ipc_298_palbociclib_10um": ("IPC-298", "drug", "drug:palbociclib", "10um"),
}


def il_norm(peptide: str) -> str:
    return peptide.strip().upper().replace("I", "L")


def is_valid_class1_peptide(peptide: str, *, min_len: int = 8, max_len: int = 25) -> bool:
    p = peptide.strip().upper()
    return min_len <= len(p) <= max_len and set(p).issubset(VALID_AA)


def load_excluded_il_keys(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    p = Path(path)
    if not p.is_file():
        return set()
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        return {line.strip().upper().replace("I", "L") for line in fh if line.strip()}


def extract_uniprot_accessions(raw: Any) -> list[str]:
    """Extract canonical non-reverse UniProt accessions from FragPipe/MaxQuant strings."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    s = str(raw).strip()
    if not s:
        return []
    accs: list[str] = []
    for tok in s.split(";"):
        t = tok.strip()
        if not t or t.lower().startswith(("rev_", "rev__", "decoy_", "con__")):
            continue
        m = _UNIPROT_RE.search(t)
        if m:
            accs.append(m.group(1).split("-")[0])
        elif re.fullmatch(r"[A-NR-Z][0-9][A-Z0-9]{3}[0-9](?:[A-Z0-9]{4})?(?:-\d+)?", t):
            accs.append(t.split("-")[0])
    return accs


def is_reverse_or_contaminant_protein(raw: Any) -> bool:
    """True when every listed protein entry is a reverse decoy or contaminant."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return False
    s = str(raw).strip()
    if not s:
        return False
    toks = [t.strip() for t in s.split(";") if t.strip()]
    if not toks:
        return False
    return all(t.lower().startswith(("rev_", "rev__", "decoy_", "con__")) for t in toks)


def load_proteome_index(proteome_parquet: str | Path | None) -> dict[str, str]:
    """Load UniProt accession -> amino-acid sequence lookup from host_protein_sequences.parquet."""
    if proteome_parquet is None:
        return {}
    p = Path(proteome_parquet)
    if not p.is_file():
        return {}
    pf = pq.ParquetFile(p)
    cols = set(pf.schema_arrow.names)
    id_col = next((c for c in ("protein_id", "accession", "uniprot_id", "id") if c in cols), None)
    seq_col = next((c for c in ("sequence", "seq", "protein_sequence") if c in cols), None)
    if id_col is None or seq_col is None:
        return {}
    tbl = pf.read(columns=[id_col, seq_col])
    ids = tbl.column(id_col).to_pylist()
    seqs = tbl.column(seq_col).to_pylist()
    out: dict[str, str] = {}
    for pid, seq in zip(ids, seqs, strict=True):
        if not pid or not seq:
            continue
        sp = str(pid).strip()
        m = _UNIPROT_RE.search(sp)
        acc = (m.group(1) if m else sp).split("-")[0]
        if acc not in out:
            out[acc] = str(seq).strip().upper()
    return out


def lookup_flanks(
    peptide: str,
    accessions: list[str],
    proteome: dict[str, str],
    *,
    flank_len: int = 15,
    fallback_n1: str | None = None,
    fallback_c1: str | None = None,
) -> tuple[str | None, str | None, bool | None, bool | None]:
    """Return `(source_n, source_c, n_terminus, c_terminus)` from proteome or 1-aa fallback."""
    pep = peptide.upper()
    for acc in accessions:
        seq = proteome.get(acc)
        if not seq:
            continue
        pos = seq.find(pep)
        if pos >= 0:
            src_n = seq[max(0, pos - flank_len) : pos] or None
            end = pos + len(pep)
            src_c = seq[end : end + flank_len] or None
            n_term = pos == 0 or (pos == 1 and seq[0] == "M")
            c_term = end == len(seq)
            return src_n, src_c, n_term, c_term
    # 1-aa fallback (e.g. MaxQuant `Amino acid before` / `Amino acid after`)
    n_term_fb: bool | None = None
    c_term_fb: bool | None = None
    sn_fb: str | None = None
    sc_fb: str | None = None
    if fallback_n1 is not None:
        f = str(fallback_n1).strip().upper()
        if f == "-":
            n_term_fb = True
        elif len(f) == 1 and f in VALID_AA:
            sn_fb = f
            n_term_fb = False
    if fallback_c1 is not None:
        f = str(fallback_c1).strip().upper()
        if f == "-":
            c_term_fb = True
        elif len(f) == 1 and f in VALID_AA:
            sc_fb = f
            c_term_fb = False
    return sn_fb, sc_fb, n_term_fb, c_term_fb


def resolve_mhc_tuple(
    alleles: list[str] | tuple[str, ...] | frozenset[str],
    resolver: FastGrooveResolver,
    *,
    species: str = "human",
) -> tuple[MHCInput, ...]:
    """Resolve sorted HLA Class I allele strings into canonical IMGT MHCInput objects."""
    out: list[MHCInput] = []
    for al in sorted(set(alleles)):
        pair = resolver.resolve(al, "I")
        if pair is not None and pair[0] and pair[1]:
            g1, g2 = pair
            out.append(
                MHCInput(
                    groove1=g1,
                    groove2=g2,
                    mhc_class="I",
                    species1=species,
                    species2=species,
                    provenance={"reported_restriction": al},
                )
            )
    return tuple(out)


def _stable_obs_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{h}"


def _make_quant_observation(
    *,
    obs_id: str,
    source: str,
    peptide: str,
    mhc: tuple[MHCInput, ...],
    context: Context,
    study_id: str,
    plex_id: str,
    target_log2_fc: float,
    control_interventions: dict[str, str],
    control_cytokines: dict[str, str],
    control_components: dict[str, str] | None,
    calibration_mode: str,
    fc_censor_status: str,
    weight: float,
    extra_provenance: dict[str, Any],
) -> Observation:
    """Build a canonical Observation carrying `QUANT_CONTRAST_KEY` metadata."""
    qmeta: dict[str, Any] = {
        "plex_id": plex_id,
        "target_log2_fc": round(float(target_log2_fc), 5),
        "control_interventions": dict(control_interventions),
        "control_cytokines": dict(control_cytokines),
        "calibration_mode": calibration_mode,
        "fc_censor_status": fc_censor_status,
        "weight": round(float(weight), 4),
    }
    if control_components is not None:
        qmeta["control_components"] = dict(control_components)
    qmeta.update(extra_provenance)

    # Value is set to 1.0 (binary) to satisfy admitted elution_observation schema;
    # APCContrastPool routes these rows exclusively to `auxiliary_indices` / `quant_buckets`
    # so they NEVER enter standard binary elution BCE batches!
    return Observation(
        observation_id=obs_id,
        source=source,
        endpoint="elution_observation",
        peptide=peptide,
        mhc=mhc,
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        group_id=f"qapc:{study_id}:{il_norm(peptide)}",
        context=context,
        provenance={
            "study_id": study_id,
            "pmid": extra_provenance.get("pmid"),
            "processing_pathway": "endogenous_whole_cell_quantitative_contrast",
            "measurement_lineage": {
                "namespace": source,
                "measurement_id": obs_id,
                "replicate_id": "",
            },
            QUANT_CONTRAST_KEY: qmeta,
        },
    )


def build_shapiro_2025_hap1_contrasts(
    quant_ms_parquet: str | Path,
    resolver: FastGrooveResolver,
    *,
    excluded_il_keys: set[str] | None = None,
    is_protected: Callable[[str], bool] | None = None,
    proteome: dict[str, str] | None = None,
    hap1_alleles: tuple[str, ...] = ("HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"),
    min_censor_reps: int = 2,
    b2m_survivor_max_lfc: float = -1.0,
    censored_fc_magnitude: float = 3.5,
    source_name: str = "hitlist_quant_apc_v1",
) -> tuple[list[Observation], dict[str, Any]]:
    """Build protein-abundance-adjusted quantitative KO-vs-WT contrasts from Shapiro 2025 HAP1."""
    excl = excluded_il_keys or set()
    prot_idx = proteome or {}
    mhc_tuple = resolve_mhc_tuple(hap1_alleles, resolver)
    if not mhc_tuple:
        raise RuntimeError(f"Failed to resolve HAP1 alleles: {hap1_alleles}")

    pf = pq.ParquetFile(quant_ms_parquet)
    avail_cols = set(pf.schema_arrow.names)
    read_cols = [
        "condition_id",
        "measured_pool",
        "peptide",
        "parent_protein_raw",
        "quantitative_value",
        "value_status",
        "biological_replicate",
    ]
    for opt_col in ("quantity_scale", "quantity_kind"):
        if opt_col in avail_cols:
            read_cols.append(opt_col)
    df = pq.read_table(
        quant_ms_parquet,
        filters=[("dataset_id", "=", "shapiro_2025_hap1")],
        columns=read_cols,
    ).to_pandas()

    # 1. Build bulk-proteomics protein log2(KO / WT) map per (acc, condition_id)
    # Strictly filter to one consistent scale (`normalized` + `lfq_intensity`) when present,
    # never pooling `lfq_intensity` (~1e8) with `relative_abundance` (~0.3)!
    bulk_mask = (df["measured_pool"] == "matched_bulk_proteomics") & (
        df["value_status"] == "observed"
    )
    if "quantity_scale" in df.columns and "quantity_kind" in df.columns:
        lfq_mask = (
            bulk_mask
            & (df["quantity_scale"] == "normalized")
            & (df["quantity_kind"] == "lfq_intensity")
        )
        if bool(lfq_mask.any()):
            bulk_mask = lfq_mask
    bulk = df[bulk_mask]
    bulk_acc_list = [extract_uniprot_accessions(x) for x in bulk["parent_protein_raw"]]
    bulk_valid_mask = [len(a) > 0 for a in bulk_acc_list]
    bulk = bulk.loc[bulk_valid_mask].copy()
    bulk["acc"] = [a[0] for a in bulk_acc_list if a]
    bulk_med = bulk.groupby(["condition_id", "acc"])["quantitative_value"].median()
    bulk_wt = (
        bulk_med.loc["hap1_wildtype"]
        if "hap1_wildtype" in bulk_med.index.get_level_values(0)
        else pd.Series(dtype=float)
    )

    bulk_lfc_map: dict[tuple[str, str], float] = {}
    for cond in SHAPIRO_KO_MAP:
        if cond not in bulk_med.index.get_level_values(0):
            continue
        ko_s = bulk_med.loc[cond]
        common = bulk_wt.index.intersection(ko_s.index)
        for acc in common:
            w_v = float(bulk_wt[acc])
            k_v = float(ko_s[acc])
            if w_v > 0 and k_v > 0:
                bulk_lfc_map[(cond, str(acc))] = math.log2(k_v / w_v)

    # 2. Canonical HLA Class I elution rows (drop decoys, invalid peptides, and val/test leaks)
    elut = df[
        (df["measured_pool"] == "hla_class_i_elution") & (df["value_status"] == "observed")
    ].copy()
    stats: Counter[str] = Counter()
    keep_rows = []
    for pep, prot_raw in zip(elut["peptide"], elut["parent_protein_raw"], strict=True):
        if is_reverse_or_contaminant_protein(prot_raw):
            stats["dropped_reverse_or_contam"] += 1
            keep_rows.append(False)
            continue
        p_s = str(pep or "").strip().upper()
        if not is_valid_class1_peptide(p_s):
            stats["dropped_invalid_pep"] += 1
            keep_rows.append(False)
            continue
        if il_norm(p_s) in excl or (is_protected is not None and is_protected(p_s)):
            stats["dropped_val_test_leak"] += 1
            keep_rows.append(False)
            continue
        keep_rows.append(True)
    elut = elut.loc[keep_rows].copy()
    elut["pep_clean"] = elut["peptide"].str.strip().str.upper()

    # Peptide -> primary accessions + flanks
    pep_to_raw_prot = elut.groupby("pep_clean")["parent_protein_raw"].first().to_dict()
    pep_accs = {p: extract_uniprot_accessions(raw) for p, raw in pep_to_raw_prot.items()}

    # Per-(condition, peptide) median intensity & observed replicate count
    agg = (
        elut.groupby(["condition_id", "pep_clean"])
        .agg(
            med_val=("quantitative_value", "median"),
            n_reps=("biological_replicate", "nunique"),
        )
        .reset_index()
    )
    wt_df = agg[agg["condition_id"] == "hap1_wildtype"].set_index("pep_clean")

    observations: list[Observation] = []
    per_cond_stats: dict[str, dict[str, Any]] = {}

    for cond_id, gene in sorted(SHAPIRO_KO_MAP.items()):
        ko_df = agg[agg["condition_id"] == cond_id].set_index("pep_clean")
        if ko_df.empty:
            continue
        c_stat: Counter[str] = Counter()
        lfc_by_len: dict[int, list[float]] = {}
        all_peps = sorted(set(wt_df.index) | set(ko_df.index))

        for pep in all_peps:
            in_wt = pep in wt_df.index
            in_ko = pep in ko_df.index
            accs = pep_accs.get(pep, [])

            # Bulk proteomics adjustment (median across mapped accessions if multiple)
            b_vals = [bulk_lfc_map[(cond_id, a)] for a in accs if (cond_id, a) in bulk_lfc_map]
            bulk_lfc: float | None = float(np.median(b_vals)) if b_vals else None

            if in_wt and in_ko:
                w_v = float(wt_df.at[pep, "med_val"])
                k_v = float(ko_df.at[pep, "med_val"])
                if not (w_v > 0 and k_v > 0):
                    continue
                raw_lfc = math.log2(k_v / w_v)
                # Explicit B2M-KO non-specific IP-background contaminant guard!
                if gene == "B2M" and raw_lfc > b2m_survivor_max_lfc:
                    c_stat["dropped_b2m_background_survivor"] += 1
                    continue
                adj_lfc = raw_lfc - bulk_lfc if bulk_lfc is not None else raw_lfc
                fc_status = "exact"
                item_w = 1.0 if bulk_lfc is not None else 0.85
                lfc_by_len.setdefault(len(pep), []).append(adj_lfc)
                c_stat["exact"] += 1
                if bulk_lfc is not None:
                    c_stat["bulk_adjusted"] += 1
            elif in_ko and not in_wt:
                if int(ko_df.at[pep, "n_reps"]) < min_censor_reps:
                    c_stat["dropped_low_rep_gain"] += 1
                    continue
                # Never emit positive B2M-KO gains (non-specific IP background!)
                if gene == "B2M":
                    c_stat["dropped_b2m_background_gain"] += 1
                    continue
                # If bulk proteomics spiked >+2.0 log2FC, skip false processing gain
                if bulk_lfc is not None and bulk_lfc > 2.0:
                    c_stat["dropped_bulk_confounded_gain"] += 1
                    continue
                raw_lfc = float(censored_fc_magnitude)
                adj_lfc = raw_lfc
                fc_status = "right_censored_gain"
                item_w = 0.75
                c_stat["right_censored_gain"] += 1
            else:
                # in_wt and not in_ko
                if int(wt_df.at[pep, "n_reps"]) < min_censor_reps:
                    c_stat["dropped_low_rep_loss"] += 1
                    continue
                if bulk_lfc is not None and bulk_lfc < -2.0:
                    c_stat["dropped_bulk_confounded_loss"] += 1
                    continue
                raw_lfc = -float(censored_fc_magnitude)
                adj_lfc = raw_lfc
                fc_status = "left_censored_loss"
                item_w = 0.75
                c_stat["left_censored_loss"] += 1

            src_n, src_c, n_term, c_term = lookup_flanks(pep, accs, prot_idx)
            ctx = Context(
                source_n=src_n,
                source_c=src_c,
                n_terminus=n_term,
                c_terminus=c_term,
                cell_type="hematologic_tumor",
                components={gene: Component("lost")},
                interventions={f"knockout:{gene}": ContextAssertion("present")},
            )
            obs_id = _stable_obs_id("shapiro2025", cond_id, pep)
            observations.append(
                _make_quant_observation(
                    obs_id=obs_id,
                    source=source_name,
                    peptide=pep,
                    mhc=mhc_tuple,
                    context=ctx,
                    study_id="shapiro_2025_hap1",
                    plex_id=f"shapiro_2025_hap1:{cond_id}",
                    target_log2_fc=adj_lfc,
                    control_interventions={},
                    control_cytokines={},
                    control_components={gene: "intact"},
                    calibration_mode="dia_lfq_relative",
                    fc_censor_status=fc_status,
                    weight=item_w,
                    extra_provenance={
                        "pmid": "40113210",
                        "dataset_id": "shapiro_2025_hap1",
                        "perturbation_target": gene,
                        "perturbation_mode": "knockout",
                        "raw_elut_log2_fc": round(float(raw_lfc), 5),
                        "bulk_prot_log2_fc": round(float(bulk_lfc), 5)
                        if bulk_lfc is not None
                        else None,
                        "bulk_prot_adjusted": bulk_lfc is not None and fc_status == "exact",
                    },
                )
            )
        per_cond_stats[cond_id] = {
            "gene": gene,
            "counts": dict(c_stat),
            "median_adj_lfc_by_len": {
                str(L): round(float(np.median(vals)), 3)
                for L, vals in sorted(lfc_by_len.items())
                if len(vals) >= 10
            },
        }

    receipt = {
        "dataset_id": "shapiro_2025_hap1",
        "pmid": "40113210",
        "n_observations": len(observations),
        "filter_stats": dict(stats),
        "per_condition": per_cond_stats,
    }
    return observations, receipt


def build_sanz_bravo_2018b_erap2_oe_contrasts(
    peptides_txt_path: str | Path,
    resolver: FastGrooveResolver,
    *,
    excluded_il_keys: set[str] | None = None,
    is_protected: Callable[[str], bool] | None = None,
    proteome: dict[str, str] | None = None,
    min_censor_reps: int = 2,
    censored_fc_magnitude: float = 3.0,
    source_name: str = "hitlist_quant_apc_v1",
) -> tuple[list[Observation], dict[str, Any]]:
    """Build quantitative ERAP2-overexpression contrasts (`PF-ERAP2` vs `PF-GFP`, `HLA-A*29:02`)."""
    excl = excluded_il_keys or set()
    prot_idx = proteome or {}
    mhc_tuple = resolve_mhc_tuple(("HLA-A*29:02",), resolver)
    if not mhc_tuple:
        raise RuntimeError("Failed to resolve HLA-A*29:02")

    df = pd.read_csv(peptides_txt_path, sep="\t", low_memory=False)
    neg_cols = ["Intensity A29(-)-1", "Intensity A29(-)-2", "Intensity A29(-)-3"]
    pos_cols = ["Intensity A29(+)-1", "Intensity A29(+)-2", "Intensity A29(+)-3"]

    stats: Counter[str] = Counter()
    observations: list[Observation] = []

    # First pass: compute plex median shift across observed-both peptides so logged FC is centered
    raw_exact_lfcs: list[float] = []
    pot_col = "Potential contaminant" if "Potential contaminant" in df.columns else None
    rev_col = "Reverse" if "Reverse" in df.columns else None
    prot_col = "Leading razor protein" if "Leading razor protein" in df.columns else "Proteins"

    valid_records: list[dict[str, Any]] = []
    stats = Counter()
    for rec in df.to_dict(orient="records"):
        if rev_col and str(rec.get(rev_col) or "").strip() == "+":
            stats["dropped_reverse"] += 1
            continue
        if pot_col and str(rec.get(pot_col) or "").strip() == "+":
            stats["dropped_contaminant"] += 1
            continue
        pep = str(rec.get("Sequence") or "").strip().upper()
        if not is_valid_class1_peptide(pep):
            stats["dropped_invalid_pep"] += 1
            continue
        if il_norm(pep) in excl or (is_protected is not None and is_protected(pep)):
            stats["dropped_val_test_leak"] += 1
            continue
        neg_vals = [float(rec[c]) for c in neg_cols if pd.notna(rec.get(c)) and float(rec[c]) > 0]
        pos_vals = [float(rec[c]) for c in pos_cols if pd.notna(rec.get(c)) and float(rec[c]) > 0]
        if not neg_vals and not pos_vals:
            continue
        if neg_vals and pos_vals:
            raw_exact_lfcs.append(
                math.log2(float(np.median(pos_vals)) / float(np.median(neg_vals)))
            )
        valid_records.append(
            {
                "pep": pep,
                "neg_vals": neg_vals,
                "pos_vals": pos_vals,
                "prot_raw": rec.get(prot_col),
                "aa_before": rec.get("Amino acid before"),
                "aa_after": rec.get("Amino acid after"),
            }
        )

    plex_median_lfc = float(np.median(raw_exact_lfcs)) if raw_exact_lfcs else 0.0

    for item in valid_records:
        pep = item["pep"]
        neg_vals = item["neg_vals"]
        pos_vals = item["pos_vals"]
        if neg_vals and pos_vals:
            raw_lfc = math.log2(float(np.median(pos_vals)) / float(np.median(neg_vals)))
            centered_lfc = raw_lfc - plex_median_lfc
            fc_status = "exact"
            item_w = 1.0
            stats["exact"] += 1
        elif pos_vals and not neg_vals:
            if len(pos_vals) < min_censor_reps:
                stats["dropped_low_rep_gain"] += 1
                continue
            raw_lfc = float(censored_fc_magnitude)
            centered_lfc = raw_lfc
            fc_status = "right_censored_gain"
            item_w = 0.70
            stats["right_censored_gain"] += 1
        else:
            if len(neg_vals) < min_censor_reps:
                stats["dropped_low_rep_loss"] += 1
                continue
            raw_lfc = -float(censored_fc_magnitude)
            centered_lfc = raw_lfc
            fc_status = "left_censored_loss"
            item_w = 0.70
            stats["left_censored_loss"] += 1

        accs = extract_uniprot_accessions(item["prot_raw"])
        src_n, src_c, n_term, c_term = lookup_flanks(
            pep,
            accs,
            prot_idx,
            fallback_n1=item["aa_before"],
            fallback_c1=item["aa_after"],
        )
        # Explicitly ERAP2 OVEREXPRESSION (`PF-ERAP2` vs ERAP2-negative `PF-GFP`), NOT KO!
        ctx = Context(
            source_n=src_n,
            source_c=src_c,
            n_terminus=n_term,
            c_terminus=c_term,
            cell_type="ebv_lcl",
            components={"ERAP2": Component("intact")},
            interventions={"transfection:ERAP2": ContextAssertion("present")},
        )
        obs_id = _stable_obs_id("sanzbravo2018b_erap2oe", pep)
        observations.append(
            _make_quant_observation(
                obs_id=obs_id,
                source=source_name,
                peptide=pep,
                mhc=mhc_tuple,
                context=ctx,
                study_id="sanz_bravo_2018b_erap2_oe",
                plex_id="sanz_bravo_2018b:pf_erap2_vs_gfp",
                target_log2_fc=centered_lfc,
                control_interventions={},
                control_cytokines={},
                control_components={"ERAP2": "lost"},
                calibration_mode="lfq_relative",
                fc_censor_status=fc_status,
                weight=item_w,
                extra_provenance={
                    "pmid": "29769354",
                    "dataset_id": "sanz_bravo_2018b_erap2_oe",
                    "perturbation_target": "ERAP2",
                    "perturbation_mode": "overexpression",
                    "raw_elut_log2_fc": round(float(raw_lfc), 5),
                    "plex_median_lfc_subtracted": round(plex_median_lfc, 5),
                },
            )
        )

    receipt = {
        "dataset_id": "sanz_bravo_2018b_erap2_oe",
        "pmid": "29769354",
        "n_observations": len(observations),
        "plex_median_lfc": round(plex_median_lfc, 4),
        "counts": dict(stats),
    }
    return observations, receipt


def build_stopfer_2020_hipmhc_contrasts(
    quant_ms_parquet: str | Path,
    resolver: FastGrooveResolver,
    *,
    cell_line_alleles: dict[str, tuple[str, ...]] | None = None,
    excluded_il_keys: set[str] | None = None,
    is_protected: Callable[[str], bool] | None = None,
    proteome: dict[str, str] | None = None,
    source_name: str = "hitlist_quant_apc_v1",
) -> tuple[list[Observation], dict[str, Any]]:
    """Build absolute hipMHC-calibrated TMT contrasts (`IFNG` & `palbociclib` vs `DMSO`)."""
    excl = excluded_il_keys or set()
    prot_idx = proteome or {}
    default_alleles: dict[str, tuple[str, ...]] = cell_line_alleles or {
        "SK-MEL-5": (
            "HLA-A*02:01",
            "HLA-A*11:01",
            "HLA-B*07:02",
            "HLA-B*40:01",
            "HLA-C*03:04",
            "HLA-C*07:02",
        ),
        "SK-MEL-28": ("HLA-A*11:01", "HLA-B*40:01", "HLA-C*03:04"),
        "SK-MEL-2": (
            "HLA-A*03:01",
            "HLA-A*26:01",
            "HLA-B*35:08",
            "HLA-B*38:01",
            "HLA-C*04:01",
            "HLA-C*12:03",
        ),
        "IPC-298": (
            "HLA-A*03:01",
            "HLA-A*24:02",
            "HLA-B*07:02",
            "HLA-B*35:02",
            "HLA-C*04:01",
            "HLA-C*07:02",
        ),
    }
    mhc_by_line = {ln: resolve_mhc_tuple(als, resolver) for ln, als in default_alleles.items()}

    pf = pq.ParquetFile(quant_ms_parquet)
    avail_cols = set(pf.schema_arrow.names)
    read_cols = [
        "condition_id",
        "control_condition_id",
        "peptide",
        "quantitative_value",
        "value_status",
        "parent_protein_raw",
    ]
    for opt_col in ("quantity_scale", "quantity_kind"):
        if opt_col in avail_cols:
            read_cols.append(opt_col)
    df = pq.read_table(
        quant_ms_parquet,
        filters=[("dataset_id", "=", "stopfer_2020_hipmhc_tmt")],
        columns=read_cols,
    ).to_pandas()
    obs_mask = df["value_status"] == "observed"
    if "quantity_scale" in df.columns and "quantity_kind" in df.columns:
        norm_mask = (
            obs_mask
            & (df["quantity_scale"] == "normalized")
            & (df["quantity_kind"] == "tmt_intensity")
        )
        if bool(norm_mask.any()):
            obs_mask = norm_mask
    obs_df = df[obs_mask].copy()
    obs_df["pep_clean"] = obs_df["peptide"].str.strip().str.upper()

    stats: Counter[str] = Counter()
    pep_to_raw_prot = obs_df.groupby("pep_clean")["parent_protein_raw"].first().to_dict()
    pep_accs = {p: extract_uniprot_accessions(raw) for p, raw in pep_to_raw_prot.items()}
    agg = obs_df.groupby(["condition_id", "pep_clean"])["quantitative_value"].median()

    observations: list[Observation] = []
    per_cond: dict[str, dict[str, Any]] = {}

    for cond_id, (line_name, mode, factor, dose) in sorted(STOPFER_COND_MAP.items()):
        ctrl_id = f"{line_name.lower().replace('-', '_')}_dmso"
        if cond_id not in agg.index.get_level_values(
            0
        ) or ctrl_id not in agg.index.get_level_values(0):
            continue
        trt_s = agg.loc[cond_id]
        ctrl_s = agg.loc[ctrl_id]
        common = sorted(trt_s.index.intersection(ctrl_s.index))
        mhc_tuple = mhc_by_line.get(line_name, ())
        if not mhc_tuple:
            continue
        lfcs: list[float] = []
        n_emitted = 0
        for pep in common:
            if not is_valid_class1_peptide(pep):
                stats["dropped_invalid_pep"] += 1
                continue
            if il_norm(pep) in excl or (is_protected is not None and is_protected(pep)):
                stats["dropped_val_test_leak"] += 1
                continue
            tv, cv = float(trt_s[pep]), float(ctrl_s[pep])
            if not (tv > 0 and cv > 0):
                continue
            lfc = math.log2(tv / cv)
            lfcs.append(lfc)
            src_n, src_c, n_term, c_term = lookup_flanks(pep, pep_accs.get(pep, []), prot_idx)
            if mode == "cytokine":
                ctx = Context(
                    source_n=src_n,
                    source_c=src_c,
                    n_terminus=n_term,
                    c_terminus=c_term,
                    cell_type="melanoma",
                    cytokines={factor: Exposure("present")},
                )
                ctrl_i: dict[str, str] = {}
                ctrl_c: dict[str, str] = {factor: "absent"}
            else:
                ctx = Context(
                    source_n=src_n,
                    source_c=src_c,
                    n_terminus=n_term,
                    c_terminus=c_term,
                    cell_type="melanoma",
                    interventions={factor: ContextAssertion("present")},
                )
                ctrl_i = {}
                ctrl_c = {}
            obs_id = _stable_obs_id("stopfer2020", cond_id, pep)
            observations.append(
                _make_quant_observation(
                    obs_id=obs_id,
                    source=source_name,
                    peptide=pep,
                    mhc=mhc_tuple,
                    context=ctx,
                    study_id="stopfer_2020_hipmhc_tmt",
                    plex_id=f"stopfer_2020:{cond_id}",
                    target_log2_fc=lfc,
                    control_interventions=ctrl_i,
                    control_cytokines=ctrl_c,
                    control_components=None,
                    calibration_mode="hipmhc_absolute",
                    fc_censor_status="exact",
                    weight=1.0,
                    extra_provenance={
                        "pmid": "32488085",
                        "dataset_id": "stopfer_2020_hipmhc_tmt",
                        "cell_line": line_name,
                        "perturbation_target": factor,
                        "perturbation_mode": mode,
                        "dose": dose,
                    },
                )
            )
            n_emitted += 1
        per_cond[cond_id] = {
            "n_observations": n_emitted,
            "median_abs_log2_fc": round(float(np.median(lfcs)), 3) if lfcs else None,
        }

    receipt = {
        "dataset_id": "stopfer_2020_hipmhc_tmt",
        "pmid": "32488085",
        "n_observations": len(observations),
        "filter_stats": dict(stats),
        "per_condition": per_cond,
    }
    return observations, receipt


def build_all_quantitative_apc_contrasts(
    *,
    out_parquet: str | Path,
    quant_ms_parquet: str | Path,
    sanz_bravo_peptides_txt: str | Path | None = None,
    excluded_il_keys_path: str | Path | None = None,
    embargo_dir: str | Path | None = None,
    panels_dir: str | Path | None = None,
    split_v2_dir: str | Path | None = None,
    proteome_parquet: str | Path | None = None,
    source_name: str = "hitlist_quant_apc_v1",
) -> dict[str, Any]:
    """Build combined leak-free v2 ZSTD Parquet shard + audit receipt."""
    excl = load_excluded_il_keys(excluded_il_keys_path)
    prot_meta: dict[str, Any] | None = None
    is_protected: Callable[[str], bool] | None = None
    if embargo_dir is not None and panels_dir is not None:
        from .corpus_builder import _load_protected

        (protected_idx, prot_meta), _ = _load_protected(
            Path(embargo_dir),
            Path(panels_dir),
            Path(split_v2_dir) if split_v2_dir is not None else None,
        )
        is_protected = lru_cache(200000)(lambda pep: bool(protected_idx.is_protected(pep, "I")))

    prot = load_proteome_index(proteome_parquet)
    resolver = FastGrooveResolver()

    all_obs: list[Observation] = []
    receipts: dict[str, Any] = {}

    if Path(quant_ms_parquet).is_file():
        obs_sh, rec_sh = build_shapiro_2025_hap1_contrasts(
            quant_ms_parquet,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_sh)
        receipts["shapiro_2025_hap1"] = rec_sh

        obs_st, rec_st = build_stopfer_2020_hipmhc_contrasts(
            quant_ms_parquet,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_st)
        receipts["stopfer_2020_hipmhc_tmt"] = rec_st

    if sanz_bravo_peptides_txt is not None and Path(sanz_bravo_peptides_txt).is_file():
        obs_sb, rec_sb = build_sanz_bravo_2018b_erap2_oe_contrasts(
            sanz_bravo_peptides_txt,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_sb)
        receipts["sanz_bravo_2018b_erap2_oe"] = rec_sb

    out_path = Path(out_parquet)
    write_stats = write_observations_parquet(
        out_path,
        all_obs,
        compact_mhc_catalog=True,
        overwrite=True,
        label_policy="measured",
    )
    full_receipt = {
        "schema": "presto.quantitative_apc_contrasts.v1",
        "out_parquet": str(out_path),
        "source_name": source_name,
        "total_observations": len(all_obs),
        "excluded_il_keys_loaded": len(excl),
        "protected_index": prot_meta,
        "proteome_proteins_loaded": len(prot),
        "test_accessed": False,
        "parquet_write_stats": write_stats,
        "datasets": receipts,
    }
    receipt_path = out_path.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(full_receipt, indent=2, sort_keys=True) + "\n")
    return full_receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--quant-ms-parquet",
        type=Path,
        default=Path.home() / ".hitlist/quantitative_ms/quantitative_ms.parquet",
    )
    ap.add_argument(
        "--sanz-bravo-peptides-txt",
        type=Path,
        default=Path.home() / ".hitlist/sanz_bravo_2018b_erap2_29769354/peptides.txt",
    )
    ap.add_argument("--excluded-il-keys", type=Path, default=None)
    ap.add_argument("--embargo-dir", type=Path, default=None)
    ap.add_argument("--panels-dir", type=Path, default=None)
    ap.add_argument("--split-v2-dir", type=Path, default=None)
    ap.add_argument("--proteome-parquet", type=Path, default=None)
    ap.add_argument("--out-parquet", type=Path, required=True)
    args = ap.parse_args()

    rec = build_all_quantitative_apc_contrasts(
        out_parquet=args.out_parquet,
        quant_ms_parquet=args.quant_ms_parquet,
        sanz_bravo_peptides_txt=args.sanz_bravo_peptides_txt,
        excluded_il_keys_path=args.excluded_il_keys,
        embargo_dir=args.embargo_dir,
        panels_dir=args.panels_dir,
        split_v2_dir=args.split_v2_dir,
        proteome_parquet=args.proteome_parquet,
    )
    print(json.dumps(rec, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
