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


def is_valid_peptide(
    peptide: str,
    *,
    mhc_class: str = "I",
    min_len: int | None = None,
    max_len: int | None = None,
) -> bool:
    p = peptide.strip().upper()
    lo = (
        min_len
        if min_len is not None
        else (8 if mhc_class == "I" else 11 if mhc_class == "II" else 7)
    )
    hi = max_len if max_len is not None else (25 if mhc_class == "I" else 42)
    return lo <= len(p) <= hi and set(p).issubset(VALID_AA)


def is_valid_class1_peptide(peptide: str, *, min_len: int = 8, max_len: int = 25) -> bool:
    return is_valid_peptide(peptide, mhc_class="I", min_len=min_len, max_len=max_len)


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


_ONE_FIELD_GROOVE_RE = re.compile(r"^[A-Za-z0-9-]+[*]\d{1,3}$")


def _canonicalize_allele_for_groove(allele: str) -> str:
    al = str(allele).strip()
    up = al.upper()
    if up == "HLA-E":
        return "HLA-E*01:01"
    if up == "HLA-G":
        return "HLA-G*01:01"
    if _ONE_FIELD_GROOVE_RE.match(al):
        return f"{al}:01"
    return al


def _infer_species(allele: str, default: str = "human") -> str:
    u = str(allele).strip().upper()
    if u.startswith(("H2-", "H-2")):
        return "mouse"
    if u.startswith("HLA-"):
        return "human"
    if u.startswith("SLA-"):
        return "Sus scrofa"
    if u.startswith("BOLA-"):
        return "Bos taurus"
    if u.startswith("DLA-"):
        return "Canis lupus familiaris"
    if u.startswith(("GAGA-", "BF2", "BLB")):
        return "Gallus gallus"
    if u.startswith("MAMU-"):
        return "Macaca mulatta"
    if u.startswith(("PTAL-", "MYOTIS", "MYLU-")):
        return "bat"
    if u.startswith(("RANO-", "RT1-")):
        return "Rattus norvegicus"
    return default


def resolve_mhc_tuple(
    alleles: list[str] | tuple[str, ...] | frozenset[str],
    resolver: FastGrooveResolver,
    *,
    mhc_class: str = "I",
    species: str | None = None,
) -> tuple[MHCInput, ...]:
    """Resolve sorted MHC Class I/II allele strings into canonical IMGT MHCInput objects."""
    from .ectodomain import resolve_mhc as _resolve_mhc_fallback

    out: list[MHCInput] = []
    seen_grooves: set[tuple[str, str, str]] = set()
    for raw_al in sorted(set(alleles)):
        al = _canonicalize_allele_for_groove(raw_al)
        if not al:
            continue
        pair = resolver.resolve(al, mhc_class)
        if pair is not None and pair[0] and pair[1]:
            g1, g2 = pair
            sig = (mhc_class, g1, g2)
            if sig in seen_grooves:
                continue
            seen_grooves.add(sig)
            sp = species if species is not None else _infer_species(al)
            prov: dict[str, Any] = {"reported_restriction": al}
            if al != str(raw_al).strip():
                prov["raw_reported_restriction"] = str(raw_al).strip()
            out.append(
                MHCInput(
                    groove1=g1,
                    groove2=g2,
                    mhc_class=mhc_class,
                    species1=sp,
                    species2=sp,
                    provenance=prov,
                )
            )
            continue
        try:
            fb = _resolve_mhc_fallback(str(raw_al).strip(), species=species)
        except Exception:
            continue
        fb_cls = fb.mhc_class or mhc_class
        sig = (fb_cls, fb.groove1, fb.groove2)
        if sig in seen_grooves:
            continue
        seen_grooves.add(sig)
        out.append(fb)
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
    control_pathways: dict[str, str] | None = None,
    processing_pathway_label: str = "endogenous_whole_cell_quantitative_contrast",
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
    if control_pathways is not None:
        qmeta["control_pathways"] = dict(control_pathways)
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
            "processing_pathway": processing_pathway_label,
            "measurement_lineage": {
                "namespace": source,
                "measurement_id": obs_id,
                "replicate_id": "",
            },
            QUANT_CONTRAST_KEY: qmeta,
        },
    )


def _read_quant_ms_compat(
    quant_ms_parquet: str | Path,
    needed_cols: list[str],
    *,
    filters: list[tuple[str, str, Any]] | None = None,
) -> pd.DataFrame:
    """Read legacy or Hitlist v12 ``quantitative_ms.parquet`` with canonical column names."""
    pf = pq.ParquetFile(quant_ms_parquet)
    avail = set(pf.schema_arrow.names)
    actual_cols: list[str] = []
    rename_back: dict[str, str] = {}
    for col in needed_cols:
        if col in avail:
            actual_cols.append(col)
        elif col == "quantitative_value" and "measurement_value" in avail:
            actual_cols.append("measurement_value")
            rename_back["measurement_value"] = "quantitative_value"
        elif col == "quantity_kind" and "measurement_kind" in avail:
            actual_cols.append("measurement_kind")
            rename_back["measurement_kind"] = "quantity_kind"
    if filters is not None:
        df = pq.read_table(quant_ms_parquet, filters=filters, columns=actual_cols).to_pandas()
    else:
        df = pd.read_parquet(quant_ms_parquet, columns=actual_cols)
    if rename_back:
        df = df.rename(columns=rename_back)
    return df


def _read_proc_assays_compat(proc_assays_parquet: str | Path) -> pd.DataFrame:
    """Read legacy or Hitlist v12 ``processing_assays.parquet`` with canonical column names."""
    df = pd.read_parquet(proc_assays_parquet)
    ren: dict[str, str] = {}
    cols = set(df.columns)
    if "quant_value" not in cols and "measurement_value" in cols:
        ren["measurement_value"] = "quant_value"
    if "quant_unit" not in cols and "measurement_unit" in cols:
        ren["measurement_unit"] = "quant_unit"
    if "endpoint" not in cols and "measurement_kind" in cols:
        ren["measurement_kind"] = "endpoint"
    return df.rename(columns=ren) if ren else df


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

    read_cols = [
        "condition_id",
        "measured_pool",
        "peptide",
        "parent_protein_raw",
        "quantitative_value",
        "value_status",
        "biological_replicate",
        "quantity_scale",
        "quantity_kind",
    ]
    df = _read_quant_ms_compat(
        quant_ms_parquet,
        read_cols,
        filters=[("dataset_id", "=", "shapiro_2025_hap1")],
    )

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

    wt_med_d = wt_df["med_val"].to_dict()
    wt_rep_d = wt_df["n_reps"].to_dict()

    observations: list[Observation] = []
    per_cond_stats: dict[str, dict[str, Any]] = {}

    for cond_id, gene in sorted(SHAPIRO_KO_MAP.items()):
        ko_df = agg[agg["condition_id"] == cond_id].set_index("pep_clean")
        if ko_df.empty:
            continue
        ko_med_d = ko_df["med_val"].to_dict()
        ko_rep_d = ko_df["n_reps"].to_dict()
        c_stat: Counter[str] = Counter()
        lfc_by_len: dict[int, list[float]] = {}
        all_peps = sorted(str(p) for p in (wt_med_d.keys() | ko_med_d.keys()))

        for pep in all_peps:
            in_wt = pep in wt_med_d
            in_ko = pep in ko_med_d
            accs = pep_accs.get(pep, [])

            # Bulk proteomics adjustment (median across mapped accessions if multiple)
            b_vals = [bulk_lfc_map[(cond_id, a)] for a in accs if (cond_id, a) in bulk_lfc_map]
            bulk_lfc: float | None = float(np.median(b_vals)) if b_vals else None

            if in_wt and in_ko:
                w_v = float(wt_med_d[pep])
                k_v = float(ko_med_d[pep])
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
                if int(ko_rep_d[pep]) < min_censor_reps:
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
                if int(wt_rep_d[pep]) < min_censor_reps:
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

    read_cols = [
        "condition_id",
        "control_condition_id",
        "peptide",
        "quantitative_value",
        "value_status",
        "parent_protein_raw",
        "quantity_scale",
        "quantity_kind",
    ]
    df = _read_quant_ms_compat(
        quant_ms_parquet,
        read_cols,
        filters=[("dataset_id", "=", "stopfer_2020_hipmhc_tmt")],
    )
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
        trt_d = agg.loc[cond_id].to_dict()
        ctrl_d = agg.loc[ctrl_id].to_dict()
        common = sorted(trt_d.keys() & ctrl_d.keys())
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
            tv, cv = float(trt_d[pep]), float(ctrl_d[pep])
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


_EXCLUDED_ELIGIBILITY_STATUSES: frozenset[str] = frozenset(
    {
        "failed_qc",
        "reverse_decoy_flagged",
        "contaminant_flagged",
        "excluded_batch_per_author_legend",
        "calibration_standard",
        "capture_control_iso",
        "capture_control_gap",
        "unresolved_header_alias",
        "exceeds_methods_pep_0_1",
        "source_evidence_not_training_admitted",
    }
)

_SPECIALIZED_V1_DATASETS: frozenset[str] = frozenset(
    {"shapiro_2025_hap1", "stopfer_2020_hipmhc_tmt", "sanz_bravo_2018b_erap2_oe"}
)

_MAPP_DATASETS: frozenset[str] = frozenset(
    {
        "goldberg_2025_mapp",
        "wolf_levy_2018_mapp",
        "wolf_levy_2018_mapp_cytokine_timecourse",
        "wolf_levy_2018_mapp_epoxomicin",
    }
)

# Cell-line fallback HLA-I genotypes when a dataset omits mhc_allele_set on individual rows
_CELL_LINE_ALLELE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "SK-MEL-5": (
        "HLA-A*02:01",
        "HLA-A*11:01",
        "HLA-B*40:01",
        "HLA-C*03:03",
        "HLA-C*03:04",
    ),
}

_TARGETED_ABSOLUTE_DATASETS: frozenset[str] = frozenset(
    {"tsao_2024_erap_hlae", "stopfer_2021_surequant_isomhc", "pollock_2021_tomahaq"}
)

_GENE_CANON_MAP: dict[str, str] = {
    "TAPBPR": "TAPBPR",
    "TAPBPL": "TAPBPR",
    "TAPBP": "TAPBP",
    "ERAP1": "ERAP1",
    "ERAP2": "ERAP2",
    "LNPEP": "LNPEP",
    "IRAP": "LNPEP",
    "MTOR": "MTOR",
    "B2M": "B2M",
    "HLA-E": "HLA-E",
    "HLA-DM": "HLA-DM",
    "HLA-DO": "HLA-DO",
    "H2-DM": "HLA-DM",
    "H2-O": "HLA-DO",
    "PROTEASOME": "proteasome",
}


def _split_semicolon_tokens(raw: Any) -> list[str]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    return [tok.strip() for tok in str(raw).split(";") if tok.strip()]


def _map_perturbation_to_context(
    pert_target: str,
    pert_mode: str,
    cond_id: str,
) -> (
    tuple[
        dict[str, ContextAssertion],
        dict[str, Exposure],
        dict[str, Component],
        dict[str, str],
        dict[str, str],
        dict[str, str] | None,
    ]
    | None
):
    """Map canonical hitlist (perturbation_target, perturbation_mode) to Context + control."""
    mode = str(pert_mode or "").strip().lower()
    targets = _split_semicolon_tokens(pert_target)
    if not targets or mode in ("", "none", "allotype_variant"):
        return None

    interventions: dict[str, ContextAssertion] = {}
    cytokines: dict[str, Exposure] = {}
    components: dict[str, Component] = {}
    ctrl_i: dict[str, str] = {}
    ctrl_c: dict[str, str] = {}
    ctrl_comp: dict[str, str] | None = None

    if mode in ("knockout", "knockdown", "inhibitor", "loss_of_function"):
        prefix = (
            "knockout"
            if mode == "knockout"
            else "knockdown"
            if mode == "knockdown"
            else "loss_of_function"
            if mode == "loss_of_function"
            else "inhibitor"
        )
        for t in targets:
            g = _GENE_CANON_MAP.get(t.upper(), t)
            key = f"{prefix}:{g}"
            interventions[key] = ContextAssertion("present")
            ctrl_i[key] = "absent"
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    if mode in ("overexpression", "transfection", "transduction", "absent_vs_present"):
        ctrl_comp = {}
        for t in targets:
            g = _GENE_CANON_MAP.get(t.upper(), t)
            key = f"transfection:{g}"
            interventions[key] = ContextAssertion("present")
            ctrl_i[key] = "absent"
            components[g] = Component("intact")
            ctrl_comp[g] = "lost"
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    if mode == "cytokine":
        from .biology_sequences import is_canonical_cytokine_token

        # Map immunoproteasome cytokine induction (PSMB8;PSMB9;PSMB10) cleanly to IFNG/TNF
        upper_t = {t.upper() for t in targets}
        if upper_t & {"PSMB8", "PSMB9", "PSMB10"}:
            cid_l = cond_id.lower()
            if "ifng" in cid_l:
                cytokines["IFNG"] = Exposure("present")
                ctrl_c["IFNG"] = "absent"
            if "tnf" in cid_l or not cytokines:
                cytokines["TNF"] = Exposure("present")
                ctrl_c["TNF"] = "absent"
        else:
            for t in targets:
                cyto = t.upper()
                if not is_canonical_cytokine_token(cyto):
                    continue
                cytokines[cyto] = Exposure("present")
                ctrl_c[cyto] = "absent"
        if not cytokines:
            return None
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    if mode in ("drug", "other"):
        tag = "_".join(targets[:2]).lower().replace(" ", "_")
        if tag == "tlr2_amplivant_vs_tlr3_polyic":
            interventions["agonist:TLR2"] = ContextAssertion("present")
            ctrl_i["agonist:TLR2"] = "absent"
            ctrl_i["agonist:TLR3"] = "present"
            return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp
        key = f"drug:{tag}"
        interventions[key] = ContextAssertion("present")
        ctrl_i[key] = "absent"
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    return None


def build_hitlist_quant_ms_generic_contrasts(
    quant_ms_parquet: str | Path,
    resolver: FastGrooveResolver,
    *,
    excluded_il_keys: set[str] | None = None,
    is_protected: Callable[[str, str], bool] | None = None,
    proteome: dict[str, str] | None = None,
    min_censor_reps: int = 2,
    censored_fc_magnitude: float = 3.0,
    source_name: str = "hitlist_quant_apc_v2",
) -> tuple[list[Observation], dict[str, Any]]:
    """Ingest paired-contrast MHC-elution datasets from hitlist 2.109+ quantitative_ms.parquet."""
    excl = excluded_il_keys or set()
    prot_idx = proteome or {}

    needed_cols = [
        "dataset_id",
        "pmid",
        "mhc_class",
        "mhc_allele_set",
        "cell_line_name",
        "condition_id",
        "control_condition_id",
        "perturbation_target",
        "perturbation_mode",
        "peptide",
        "parent_protein_raw",
        "measured_pool",
        "quantity_kind",
        "quantitative_value",
        "value_status",
        "log2_fc_vs_control",
        "eligibility_status",
    ]
    df = _read_quant_ms_compat(quant_ms_parquet, needed_cols)
    df = df[~df["dataset_id"].isin(_SPECIALIZED_V1_DATASETS | _MAPP_DATASETS)]
    df = df[~df["eligibility_status"].isin(_EXCLUDED_ELIGIBILITY_STATUSES)]
    df = df[df["mhc_class"].isin(["I", "II"])].copy()
    df["pep_clean"] = df["peptide"].astype(str).str.strip().str.upper()

    observations: list[Observation] = []
    per_dataset: dict[str, Any] = {}

    for ds_id, g in df.groupby("dataset_id", sort=True):
        ds = str(ds_id)
        stats: Counter[str] = Counter()
        cal_mode = "targeted_absolute" if ds in _TARGETED_ABSOLUTE_DATASETS else "lfq_relative"
        # Prefer direct intensity/area/abundance/psm rows for paired aggregation,
        # and also support pre-computed log2_fold_change rows when no raw intensities exist.
        raw_df = g[g["quantity_kind"] != "log2_fold_change"]
        if raw_df.empty:
            continue

        # Identify distinct (condition_id, control_condition_id, measured_pool) contrast pairs
        cond_meta = (
            raw_df[
                (raw_df["control_condition_id"].fillna("") != "")
                & (raw_df["perturbation_mode"].fillna("") != "allotype_variant")
            ][
                [
                    "condition_id",
                    "control_condition_id",
                    "measured_pool",
                    "mhc_class",
                    "mhc_allele_set",
                    "cell_line_name",
                    "perturbation_target",
                    "perturbation_mode",
                    "pmid",
                ]
            ]
            .drop_duplicates(subset=["condition_id", "control_condition_id", "measured_pool"])
            .sort_values(["condition_id", "measured_pool"])
        )
        if cond_meta.empty:
            continue

        ds_obs_start = len(observations)
        per_cond: dict[str, dict[str, int]] = {}

        for cm in cond_meta.itertuples(index=False):
            cond_id = str(cm.condition_id)
            ctrl_id = str(cm.control_condition_id)
            pool_name = str(cm.measured_pool or "")
            mhc_cls = str(cm.mhc_class)
            cell_line = str(cm.cell_line_name or "").strip()
            pmid = str(cm.pmid or "").strip()

            mapped = _map_perturbation_to_context(
                str(cm.perturbation_target or ""),
                str(cm.perturbation_mode or ""),
                cond_id,
            )
            if mapped is None:
                continue
            interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp = mapped

            alleles = _split_semicolon_tokens(cm.mhc_allele_set)
            if not alleles and cell_line in _CELL_LINE_ALLELE_FALLBACKS:
                alleles = list(_CELL_LINE_ALLELE_FALLBACKS[cell_line])
            mhc_tuple = resolve_mhc_tuple(alleles, resolver, mhc_class=mhc_cls)
            if not mhc_tuple:
                stats["skipped_unresolved_mhc"] += 1
                continue

            sub_pool = raw_df[raw_df["measured_pool"].fillna("") == pool_name]
            trt_df = sub_pool[sub_pool["condition_id"] == cond_id]
            ctrl_df = sub_pool[sub_pool["condition_id"] == ctrl_id]
            if trt_df.empty or ctrl_df.empty:
                continue

            # Precompute protein accessions per peptide
            prot_map = (
                pd.concat(
                    [
                        trt_df[["pep_clean", "parent_protein_raw"]],
                        ctrl_df[["pep_clean", "parent_protein_raw"]],
                    ]
                )
                .dropna(subset=["parent_protein_raw"])
                .groupby("pep_clean")["parent_protein_raw"]
                .first()
                .to_dict()
            )

            trt_obs = trt_df[
                (trt_df["value_status"] == "observed")
                & (trt_df["quantitative_value"].notna())
                & (trt_df["quantitative_value"] > 0)
            ]
            ctrl_obs = ctrl_df[
                (ctrl_df["value_status"] == "observed")
                & (ctrl_df["quantitative_value"].notna())
                & (ctrl_df["quantitative_value"] > 0)
            ]

            trt_med = trt_obs.groupby("pep_clean")["quantitative_value"].median().to_dict()
            trt_cnt = trt_obs.groupby("pep_clean")["quantitative_value"].size().to_dict()
            ctrl_med = ctrl_obs.groupby("pep_clean")["quantitative_value"].median().to_dict()
            ctrl_cnt = ctrl_obs.groupby("pep_clean")["quantitative_value"].size().to_dict()

            trt_unobs = set(
                trt_df[trt_df["value_status"].isin(["zero_reported", "missing"])]["pep_clean"]
            )
            ctrl_unobs = set(
                ctrl_df[ctrl_df["value_status"].isin(["zero_reported", "missing"])]["pep_clean"]
            )

            all_peps = sorted(str(p) for p in (trt_med.keys() | ctrl_med.keys()))
            plex_id = f"{ds}:{cond_id}:{pool_name}" if pool_name else f"{ds}:{cond_id}"
            n_exact = n_gain = n_loss = 0

            for pep in all_peps:
                if not is_valid_peptide(pep, mhc_class=mhc_cls):
                    stats["dropped_invalid_pep"] += 1
                    continue
                if il_norm(pep) in excl or (
                    is_protected is not None and is_protected(pep, mhc_cls)
                ):
                    stats["dropped_val_test_leak"] += 1
                    continue

                in_trt = pep in trt_med
                in_ctrl = pep in ctrl_med
                if in_trt and in_ctrl:
                    tv, cv = float(trt_med[pep]), float(ctrl_med[pep])
                    lfc = math.log2(tv / cv)
                    censor_status = "exact"
                    row_w = 1.0
                    n_exact += 1
                elif (
                    in_trt
                    and not in_ctrl
                    and int(trt_cnt[pep]) >= min_censor_reps
                    and pep in ctrl_unobs
                ):
                    lfc = float(censored_fc_magnitude)
                    censor_status = "right_censored_gain"
                    row_w = 0.65
                    n_gain += 1
                elif (
                    in_ctrl
                    and not in_trt
                    and int(ctrl_cnt[pep]) >= min_censor_reps
                    and pep in trt_unobs
                ):
                    lfc = -float(censored_fc_magnitude)
                    censor_status = "left_censored_loss"
                    row_w = 0.65
                    n_loss += 1
                else:
                    continue

                accs = extract_uniprot_accessions(prot_map.get(pep))
                src_n, src_c, n_term, c_term = lookup_flanks(pep, accs, prot_idx)
                sp_qms = mhc_tuple[0].species1 if mhc_tuple and mhc_tuple[0].species1 else None
                sp_map_qms = {"apc": sp_qms, "mhc1": sp_qms, "mhc2": sp_qms} if sp_qms else {}
                ctx = Context(
                    species=sp_map_qms,
                    source_n=src_n,
                    source_c=src_c,
                    n_terminus=n_term,
                    c_terminus=c_term,
                    cell_type=cell_line or None,
                    delivery="endogenous",
                    interventions=dict(interventions),
                    cytokines=dict(cytokines),
                    components=dict(components),
                )
                obs_id = _stable_obs_id(f"qms2_{ds}", cond_id, pool_name, pep)
                observations.append(
                    _make_quant_observation(
                        obs_id=obs_id,
                        source=source_name,
                        peptide=pep,
                        mhc=mhc_tuple,
                        context=ctx,
                        study_id=ds,
                        plex_id=plex_id,
                        target_log2_fc=lfc,
                        control_interventions=ctrl_i,
                        control_cytokines=ctrl_c,
                        control_components=ctrl_comp,
                        calibration_mode=cal_mode,
                        fc_censor_status=censor_status,
                        weight=row_w,
                        extra_provenance={
                            "pmid": pmid,
                            "dataset_id": ds,
                            "mhc_class": mhc_cls,
                            "condition_id": cond_id,
                            "control_condition_id": ctrl_id,
                            "perturbation_target": str(cm.perturbation_target or ""),
                            "perturbation_mode": str(cm.perturbation_mode or ""),
                        },
                    )
                )
            if n_exact + n_gain + n_loss > 0:
                per_cond[f"{cond_id} ({pool_name})"] = {
                    "exact": n_exact,
                    "right_censored_gain": n_gain,
                    "left_censored_loss": n_loss,
                }

        per_dataset[ds] = {
            "n_observations": len(observations) - ds_obs_start,
            "calibration_mode": cal_mode,
            "filter_stats": dict(stats),
            "per_condition": per_cond,
        }

    return observations, per_dataset


def build_mapp_proteasome_contrasts(
    quant_ms_parquet: str | Path,
    resolver: FastGrooveResolver,
    *,
    excluded_il_keys: set[str] | None = None,
    is_protected: Callable[[str, str], bool] | None = None,
    proteome: dict[str, str] | None = None,
    min_censor_reps: int = 2,
    censored_fc_magnitude: float = 3.0,
    source_name: str = "hitlist_quant_apc_v2",
) -> tuple[list[Observation], dict[str, Any]]:
    """Ingest MHC-free MAPP proteasome-associated contrasts (Wolf-Levy 2018 & Goldberg 2025).

    Uses identical anchor MHC across treated and control arms with composable
    ``processing_pathways`` isolating ``cytosolic_proteasome=present`` (and ``tap=erap=plc=absent``)
    so ``delta_logit = out_trt - out_ctrl`` cancels MHC groove binding identically and routes 100%
    of gradient through proteolytic cleavage / immunoproteasome conditioning.
    """
    excl = excluded_il_keys or set()
    prot_idx = proteome or {}
    anchor_mhc = resolve_mhc_tuple(["HLA-A*02:01"], resolver, mhc_class="I", species="human")
    if not anchor_mhc:
        return [], {"error": "unable to resolve anchor HLA-A*02:01"}

    mapp_pathways = {
        "cytosolic_proteasome": ContextAssertion("present"),
        "tap_transport": ContextAssertion("absent"),
        "erap_trimming": ContextAssertion("absent"),
        "plc_tapasin": ContextAssertion("absent"),
        "tapbpr": ContextAssertion("absent"),
    }
    mapp_pathways_str = {k: v.state for k, v in mapp_pathways.items()}

    needed_cols = [
        "dataset_id",
        "pmid",
        "condition_id",
        "control_condition_id",
        "perturbation_target",
        "perturbation_mode",
        "peptide",
        "parent_protein_raw",
        "measured_pool",
        "quantitative_value",
        "value_status",
        "eligibility_status",
    ]
    df = _read_quant_ms_compat(quant_ms_parquet, needed_cols)
    df = df[df["dataset_id"].isin(_MAPP_DATASETS)]
    df = df[~df["eligibility_status"].isin(_EXCLUDED_ELIGIBILITY_STATUSES)]
    df = df[df["measured_pool"] == "proteasome_associated_peptides"].copy()
    df["pep_clean"] = df["peptide"].astype(str).str.strip().str.upper()

    observations: list[Observation] = []
    per_dataset: dict[str, Any] = {}

    for ds_id, g in df.groupby("dataset_id", sort=True):
        ds = str(ds_id)
        stats: Counter[str] = Counter()
        cond_meta = (
            g[g["control_condition_id"].fillna("") != ""][
                [
                    "condition_id",
                    "control_condition_id",
                    "perturbation_target",
                    "perturbation_mode",
                    "pmid",
                ]
            ]
            .drop_duplicates(subset=["condition_id", "control_condition_id"])
            .sort_values("condition_id")
        )
        ds_start = len(observations)
        per_cond: dict[str, dict[str, int]] = {}
        for cm in cond_meta.itertuples(index=False):
            cond_id = str(cm.condition_id)
            ctrl_id = str(cm.control_condition_id)
            pmid = str(cm.pmid or "").strip()
            mapped = _map_perturbation_to_context(
                str(cm.perturbation_target or ""),
                str(cm.perturbation_mode or ""),
                cond_id,
            )
            if mapped is None:
                continue
            interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp = mapped

            trt_df = g[g["condition_id"] == cond_id]
            ctrl_df = g[g["condition_id"] == ctrl_id]
            if trt_df.empty or ctrl_df.empty:
                continue
            prot_map = (
                pd.concat(
                    [
                        trt_df[["pep_clean", "parent_protein_raw"]],
                        ctrl_df[["pep_clean", "parent_protein_raw"]],
                    ]
                )
                .dropna(subset=["parent_protein_raw"])
                .groupby("pep_clean")["parent_protein_raw"]
                .first()
                .to_dict()
            )
            trt_obs = trt_df[
                (trt_df["value_status"] == "observed")
                & (trt_df["quantitative_value"].notna())
                & (trt_df["quantitative_value"] > 0)
            ]
            ctrl_obs = ctrl_df[
                (ctrl_df["value_status"] == "observed")
                & (ctrl_df["quantitative_value"].notna())
                & (ctrl_df["quantitative_value"] > 0)
            ]
            trt_med = trt_obs.groupby("pep_clean")["quantitative_value"].median().to_dict()
            trt_cnt = trt_obs.groupby("pep_clean")["quantitative_value"].size().to_dict()
            ctrl_med = ctrl_obs.groupby("pep_clean")["quantitative_value"].median().to_dict()
            ctrl_cnt = ctrl_obs.groupby("pep_clean")["quantitative_value"].size().to_dict()
            trt_unobs = set(
                trt_df[trt_df["value_status"].isin(["zero_reported", "missing"])]["pep_clean"]
            )
            ctrl_unobs = set(
                ctrl_df[ctrl_df["value_status"].isin(["zero_reported", "missing"])]["pep_clean"]
            )

            # Wolf-Levy 2018 main table stores log10 median intensity; convert differences cleanly
            is_log10 = ds == "wolf_levy_2018_mapp"
            n_exact = n_gain = n_loss = 0
            for pep in sorted(str(p) for p in (trt_med.keys() | ctrl_med.keys())):
                if not is_valid_peptide(pep, mhc_class="I", min_len=8, max_len=25):
                    stats["dropped_invalid_pep"] += 1
                    continue
                if il_norm(pep) in excl or (
                    is_protected is not None and (is_protected(pep, "I") or is_protected(pep, "II"))
                ):
                    stats["dropped_val_test_leak"] += 1
                    continue
                in_trt = pep in trt_med
                in_ctrl = pep in ctrl_med
                if in_trt and in_ctrl:
                    tv, cv = float(trt_med[pep]), float(ctrl_med[pep])
                    lfc = (tv - cv) * math.log2(10.0) if is_log10 else math.log2(tv / cv)
                    censor_status = "exact"
                    row_w = 0.85
                    n_exact += 1
                elif (
                    in_trt
                    and not in_ctrl
                    and int(trt_cnt[pep]) >= min_censor_reps
                    and pep in ctrl_unobs
                ):
                    lfc = float(censored_fc_magnitude)
                    censor_status = "right_censored_gain"
                    row_w = 0.50
                    n_gain += 1
                elif (
                    in_ctrl
                    and not in_trt
                    and int(ctrl_cnt[pep]) >= min_censor_reps
                    and pep in trt_unobs
                ):
                    lfc = -float(censored_fc_magnitude)
                    censor_status = "left_censored_loss"
                    row_w = 0.50
                    n_loss += 1
                else:
                    continue

                accs = extract_uniprot_accessions(prot_map.get(pep))
                src_n, src_c, n_term, c_term = lookup_flanks(pep, accs, prot_idx)
                ctx = Context(
                    source_n=src_n,
                    source_c=src_c,
                    n_terminus=n_term,
                    c_terminus=c_term,
                    interventions=dict(interventions),
                    cytokines=dict(cytokines),
                    components=dict(components),
                    processing_pathways=dict(mapp_pathways),
                )
                obs_id = _stable_obs_id(f"mapp_{ds}", cond_id, pep)
                observations.append(
                    _make_quant_observation(
                        obs_id=obs_id,
                        source=source_name,
                        peptide=pep,
                        mhc=anchor_mhc,
                        context=ctx,
                        study_id=ds,
                        plex_id=f"mapp:{ds}:{cond_id}",
                        target_log2_fc=lfc,
                        control_interventions=ctrl_i,
                        control_cytokines=ctrl_c,
                        control_components=ctrl_comp,
                        control_pathways=mapp_pathways_str,
                        calibration_mode="mapp_proteasome_relative",
                        fc_censor_status=censor_status,
                        weight=row_w,
                        processing_pathway_label="intracellular_proteasome_mapp",
                        extra_provenance={
                            "pmid": pmid,
                            "dataset_id": ds,
                            "condition_id": cond_id,
                            "control_condition_id": ctrl_id,
                            "perturbation_target": str(cm.perturbation_target or ""),
                            "perturbation_mode": str(cm.perturbation_mode or ""),
                        },
                    )
                )
            if n_exact + n_gain + n_loss > 0:
                per_cond[cond_id] = {
                    "exact": n_exact,
                    "right_censored_gain": n_gain,
                    "left_censored_loss": n_loss,
                }
        per_dataset[ds] = {
            "n_observations": len(observations) - ds_start,
            "filter_stats": dict(stats),
            "per_condition": per_cond,
        }
    return observations, per_dataset


def build_mechanistic_processing_v1(
    *,
    out_parquet: str | Path,
    proc_assays_parquet: str | Path,
    excluded_il_keys_path: str | Path | None = None,
    embargo_dir: str | Path | None = None,
    panels_dir: str | Path | None = None,
    split_v2_dir: str | Path | None = None,
    proteome_parquet: str | Path | None = None,
    source_name: str = "hitlist_mech_proc_v1",
) -> dict[str, Any]:
    """Build mechanistic processing shard from hitlist 2.109+ processing_assays.parquet.

    Directly wires:
      1. ``mcshan_morozov_2021_tapbpr``: Paired quantitative TAPBPR WT vs TAPBPR loss-of-function
         contrasts (``processing_pathways={"tapbpr": "present", ...}`` vs ``{"tapbpr": "absent"}``)
         covering 8-25mer Class I TAPBPR editing without TAP/ERAP/PLC.
      2. ``marijt_2018_teipp_panel``: TAP1-KO ER-signal/TEIPP escape contrasts directly supervising
         ``source_localization="er_lumen_signal"`` under ``knockout:TAP1``.
      3. Full embargo-screened dataset inventory receipt for all 10 processing_assays datasets.
    """
    excl = load_excluded_il_keys(excluded_il_keys_path)
    prot_meta: dict[str, Any] | None = None
    is_protected: Callable[[str, str], bool] | None = None
    if embargo_dir is not None and panels_dir is not None:
        from .corpus_builder import _load_protected

        (protected_idx, prot_meta), _ = _load_protected(
            Path(embargo_dir),
            Path(panels_dir),
            Path(split_v2_dir) if split_v2_dir is not None else None,
        )
        is_protected = lru_cache(200000)(
            lambda pep, cls: bool(protected_idx.is_protected(pep, cls))
        )

    prot_idx = load_proteome_index(proteome_parquet)
    resolver = FastGrooveResolver()
    df = _read_proc_assays_compat(proc_assays_parquet)
    admitted = df[df["eligibility_status"] == "admitted"].copy()

    observations: list[Observation] = []
    receipts: dict[str, Any] = {}
    inventory = {
        str(ds): {
            "total_rows": int(len(g)),
            "admitted_rows": int((g["eligibility_status"] == "admitted").sum()),
            "endpoints": g["endpoint"].value_counts().to_dict(),
        }
        for ds, g in df.groupby("dataset_id", sort=True)
    }

    # 1. McShan / Morozov 2021 TAPBPR WT vs LOF quantitative contrasts (non-ER, TAPBPR-only)
    moro = admitted[admitted["dataset_id"] == "mcshan_morozov_2021_tapbpr"].copy()
    if not moro.empty:
        moro["pep_clean"] = moro["peptide"].astype(str).str.strip().str.upper()
        stats_m: Counter[str] = Counter()
        moro_start = len(observations)
        wt_path = {
            "cytosolic_proteasome": ContextAssertion("absent"),
            "tap_transport": ContextAssertion("absent"),
            "erap_trimming": ContextAssertion("absent"),
            "plc_tapasin": ContextAssertion("absent"),
            "tapbpr": ContextAssertion("present"),
        }
        lof_path_str = {
            "cytosolic_proteasome": "absent",
            "tap_transport": "absent",
            "erap_trimming": "absent",
            "plc_tapasin": "absent",
            "tapbpr": "absent",
        }
        for al_raw, ga in moro.groupby("mhc_allele_set", sort=True):
            alleles = _split_semicolon_tokens(al_raw)
            mhc_tuple = resolve_mhc_tuple(alleles, resolver, mhc_class="I")
            if not mhc_tuple:
                stats_m["skipped_unresolved_mhc"] += len(ga)
                continue
            wt_g = ga[ga["perturbation_mode"].fillna("none") == "none"]
            lof_g = ga[ga["perturbation_mode"].fillna("") == "loss_of_function"]
            wt_med = (
                wt_g[wt_g["quant_value"] > 0].groupby("pep_clean")["quant_value"].median().to_dict()
            )
            lof_med = (
                lof_g[lof_g["quant_value"] > 0]
                .groupby("pep_clean")["quant_value"]
                .median()
                .to_dict()
            )
            for pep in sorted(str(p) for p in (wt_med.keys() & lof_med.keys())):
                if not is_valid_peptide(pep, mhc_class="I", min_len=8, max_len=25):
                    stats_m["dropped_invalid_pep"] += 1
                    continue
                if il_norm(pep) in excl or (is_protected is not None and is_protected(pep, "I")):
                    stats_m["dropped_val_test_leak"] += 1
                    continue
                wv, lv = float(wt_med[pep]), float(lof_med[pep])
                if not (wv > 0 and lv > 0):
                    continue
                lfc = math.log2(wv / lv)
                ctx = Context(
                    processing_pathways=dict(wt_path),
                )
                obs_id = _stable_obs_id("morozov2021_tapbpr", str(al_raw), pep)
                observations.append(
                    _make_quant_observation(
                        obs_id=obs_id,
                        source=source_name,
                        peptide=pep,
                        mhc=mhc_tuple,
                        context=ctx,
                        study_id="mcshan_morozov_2021_tapbpr",
                        plex_id=f"morozov2021_tapbpr:{al_raw}",
                        target_log2_fc=lfc,
                        control_interventions={},
                        control_cytokines={},
                        control_components=None,
                        control_pathways=lof_path_str,
                        calibration_mode="lfq_relative",
                        fc_censor_status="exact",
                        weight=1.0,
                        processing_pathway_label="tapbpr_bound_intermediate",
                        extra_provenance={
                            "pmid": "33568652",
                            "dataset_id": "mcshan_morozov_2021_tapbpr",
                            "mhc_class": "I",
                            "perturbation_target": "TAPBPR",
                            "perturbation_mode": "wt_vs_loss_of_function",
                        },
                    )
                )
        receipts["mcshan_morozov_2021_tapbpr"] = {
            "n_observations": len(observations) - moro_start,
            "filter_stats": dict(stats_m),
        }

    # 2. Marijt 2018 TEIPP panel: ER-lumen / TAP-independent escape under TAP1 KO
    teipp = admitted[admitted["dataset_id"] == "marijt_2018_teipp_panel"].copy()
    if not teipp.empty:
        teipp["pep_clean"] = teipp["peptide"].astype(str).str.strip().str.upper()
        stats_t: Counter[str] = Counter()
        t_start = len(observations)
        for row in teipp.itertuples(index=False):
            pep = str(row.pep_clean)
            if not is_valid_peptide(pep, mhc_class="I", min_len=8, max_len=25):
                stats_t["dropped_invalid_pep"] += 1
                continue
            if il_norm(pep) in excl or (is_protected is not None and is_protected(pep, "I")):
                stats_t["dropped_val_test_leak"] += 1
                continue
            alleles = _split_semicolon_tokens(row.mhc_allele_set)
            mhc_tuple = resolve_mhc_tuple(alleles, resolver, mhc_class="I")
            if not mhc_tuple:
                continue
            accs = extract_uniprot_accessions(getattr(row, "substrate_uniprot", None))
            src_n, src_c, n_term, c_term = lookup_flanks(pep, accs, prot_idx)
            ctx = Context(
                source_n=src_n,
                source_c=src_c,
                n_terminus=n_term,
                c_terminus=c_term,
                interventions={"knockout:TAP1": ContextAssertion("present")},
                source_localization="er_lumen_signal",
            )
            obs_id = _stable_obs_id("marijt2018_teipp", str(row.mhc_allele_set), pep)
            observations.append(
                _make_quant_observation(
                    obs_id=obs_id,
                    source=source_name,
                    peptide=pep,
                    mhc=mhc_tuple,
                    context=ctx,
                    study_id="marijt_2018_teipp_panel",
                    plex_id="marijt_2018_teipp:tap1_ko",
                    target_log2_fc=2.0,
                    control_interventions={},
                    control_cytokines={},
                    control_components=None,
                    calibration_mode="targeted_absolute",
                    fc_censor_status="right_censored_gain",
                    weight=1.0,
                    processing_pathway_label="tap_independent_teipp",
                    extra_provenance={
                        "dataset_id": "marijt_2018_teipp_panel",
                        "mhc_class": "I",
                        "perturbation_target": "TAP1",
                        "perturbation_mode": "knockout",
                    },
                )
            )
        receipts["marijt_2018_teipp_panel"] = {
            "n_observations": len(observations) - t_start,
            "filter_stats": dict(stats_t),
        }

    # Automatically backfill missing source-protein flanks from Hitlist mapping tables / proteome
    from .flank_enrichment import FlankResolver, resolve_default_hitlist_bundle_dir

    flank_stats: dict[str, int] | None = None
    _bdir = Path(proc_assays_parquet).parent if proc_assays_parquet else None
    if _bdir is None or not (_bdir / "peptide_mappings.parquet").is_file():
        _bdir = resolve_default_hitlist_bundle_dir()
    if _bdir is not None and observations:
        _fr = FlankResolver.from_hitlist_dir(
            _bdir,
            target_peptides={o.peptide for o in observations},
        )
        observations, flank_stats = _fr.enrich_observations(observations)

    out_path = Path(out_parquet)
    write_stats = write_observations_parquet(
        out_path,
        observations,
        compact_mhc_catalog=True,
        overwrite=True,
        label_policy="measured",
    )
    full_receipt = {
        "schema": "presto.mechanistic_processing.v1",
        "out_parquet": str(out_path),
        "source_name": source_name,
        "total_observations": len(observations),
        "excluded_il_keys_loaded": len(excl),
        "protected_index": prot_meta,
        "flank_enrichment": flank_stats,
        "test_accessed": False,
        "parquet_write_stats": write_stats,
        "datasets": receipts,
        "hitlist_processing_assays_inventory": inventory,
    }
    out_path.with_suffix(".receipt.json").write_text(
        json.dumps(full_receipt, indent=2, sort_keys=True) + "\n"
    )
    return full_receipt


def _enrich_apc_observations_ms_assay(
    observations: list[Observation],
    quant_ms_parquet: str | Path,
) -> dict[str, Any]:
    """Backfill canonical 10-axis MS instrument metadata onto APC contrast observations.

    Reads lightweight MS protocol columns from Hitlist ``quantitative_ms.parquet``, maps each
    ``dataset_id`` to its dominant canonical ``MSAssay`` via ``canonicalize_ms_assay_context``,
    and attaches it to any APC observation whose ``context.ms_assay`` is empty/all-unknown.
    """
    q_path = Path(quant_ms_parquet)
    if not observations or not q_path.is_file():
        return {"enriched": 0, "total": len(observations), "datasets_covered": 0}

    from collections import defaultdict

    import pyarrow.parquet as pq

    from ..models.ms_assay import canonicalize_ms_assay_context

    schema_names = set(pq.read_schema(q_path).names)
    if "dataset_id" not in schema_names:
        return {"enriched": 0, "total": len(observations), "datasets_covered": 0}

    candidate_cols = [
        "dataset_id",
        "acquisition_mode",
        "instrument",
        "fragmentation",
        "prep_protocol",
        "quantification_method",
        "ion_mobility_mode",
        "search_engine",
        "ms_id_evidence",
        "ms_alkylation_state",
        "ms_labeling",
        "ms_fragmentation_mode",
        "ms_prep_protocol",
        "ms_acquisition_scheme",
        "ms_analyzer_family",
        "ms_ion_mobility",
        "ms_search_mode",
        "ms_rescoring_method",
        "ms_id_evidence_norm",
    ]
    read_cols = [c for c in candidate_cols if c in schema_names]
    if len(read_cols) <= 1:
        return {"enriched": 0, "total": len(observations), "datasets_covered": 0}

    tbl = pq.read_table(q_path, columns=read_cols)
    col_data = {c: tbl[c].to_pylist() for c in read_cols}
    n_q = len(col_data["dataset_id"])

    # Aggregate non-empty values per (dataset_id, raw_col) by sampling up to 200k evenly spaced rows
    step = max(1, n_q // 200_000)
    per_ds_counts: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for i in range(0, n_q, step):
        ds = col_data["dataset_id"][i]
        if not ds:
            continue
        ds_s = str(ds).strip()
        for c in read_cols[1:]:
            val = col_data[c][i]
            if val is None:
                continue
            vs = str(val).strip()
            if vs and vs.lower() not in ("nan", "none", "null", "unknown"):
                per_ds_counts[ds_s][c][vs] += 1

    ds_ms_assay: dict[str, dict[str, str]] = {}
    for ds_s, col_cnts in per_ds_counts.items():
        dom = {c: cnt.most_common(1)[0][0] for c, cnt in col_cnts.items() if cnt}
        raw_map: dict[str, str] = {}
        # Prefer explicit Hitlist v13 canonical ms_* columns when present
        direct_pairs = (
            ("ms_alkylation_state", "alkylation_state"),
            ("ms_labeling", "labeling_chemistry"),
            ("ms_fragmentation_mode", "fragmentation_mode"),
            ("ms_prep_protocol", "prep_protocol"),
            ("ms_acquisition_scheme", "acquisition_scheme"),
            ("ms_analyzer_family", "analyzer_family"),
            ("ms_ion_mobility", "ion_mobility"),
            ("ms_search_mode", "search_mode"),
            ("ms_rescoring_method", "rescoring_method"),
            ("ms_id_evidence_norm", "id_evidence"),
        )
        for src_c, dst_k in direct_pairs:
            if src_c in dom:
                raw_map[dst_k] = dom[src_c]
        # Fallback heuristics from legacy descriptive columns
        if "acquisition_scheme" not in raw_map and "acquisition_mode" in dom:
            raw_map["acquisition_mode"] = dom["acquisition_mode"]
        if "analyzer_family" not in raw_map and "instrument" in dom:
            raw_map["instrument_family"] = dom["instrument"]
        if "fragmentation_mode" not in raw_map and "fragmentation" in dom:
            raw_map["fragmentation_mode"] = dom["fragmentation"]
        if "prep_protocol" not in raw_map and "prep_protocol" in dom:
            raw_map["prep_protocol"] = dom["prep_protocol"]
        if "labeling_chemistry" not in raw_map and "quantification_method" in dom:
            qm = dom["quantification_method"].lower()
            if "tmt" in qm or "itraq" in qm or "tomahaq" in qm:
                raw_map["labeling_chemistry"] = "tmt_itraq"
            elif "silac" in qm or "dimethyl" in qm:
                raw_map["labeling_chemistry"] = "dimethyl_silac"
            else:
                raw_map["labeling_chemistry"] = "label_free"
        if "ion_mobility" not in raw_map and "ion_mobility_mode" in dom:
            raw_map["ion_mobility"] = dom["ion_mobility_mode"]
        if "search_mode" not in raw_map and "search_engine" in dom:
            raw_map["search_engine"] = dom["search_engine"]
        canon = {
            k: v for k, v in canonicalize_ms_assay_context(raw_map).items() if v and v != "unknown"
        }
        if canon:
            ds_ms_assay[ds_s] = canon

    from dataclasses import replace as _dc_replace

    enriched = 0
    covered_ds: set[str] = set()
    for idx, obs in enumerate(observations):
        if obs.context.ms_assay:
            continue
        prov = obs.provenance or {}
        ds_id = str(prov.get("dataset_id") or "").strip()
        if not ds_id:
            apc_meta = prov.get("apc_quantitative_contrast")
            if isinstance(apc_meta, dict):
                ds_id = str(apc_meta.get("dataset_id") or "").strip()
        canon_ms = ds_ms_assay.get(ds_id)
        if canon_ms:
            observations[idx] = _dc_replace(
                obs, context=_dc_replace(obs.context, ms_assay=dict(canon_ms))
            )
            enriched += 1
            covered_ds.add(ds_id)
    return {
        "enriched": int(enriched),
        "total": int(len(observations)),
        "datasets_covered": int(len(covered_ds)),
        "dataset_axes": {ds: sorted(ax.keys()) for ds, ax in sorted(ds_ms_assay.items())},
    }


def build_all_quantitative_apc_contrasts_v2(
    *,
    out_parquet: str | Path,
    quant_ms_parquet: str | Path,
    sanz_bravo_peptides_txt: str | Path | None = None,
    excluded_il_keys_path: str | Path | None = None,
    embargo_dir: str | Path | None = None,
    panels_dir: str | Path | None = None,
    split_v2_dir: str | Path | None = None,
    proteome_parquet: str | Path | None = None,
    include_mapp: bool = True,
    source_name: str = "hitlist_quant_apc_v2",
) -> dict[str, Any]:
    """Build v2 leak-free ZSTD Parquet shard across all paired quant MS & MAPP datasets."""
    excl = load_excluded_il_keys(excluded_il_keys_path)
    prot_meta: dict[str, Any] | None = None
    is_protected_cls: Callable[[str, str], bool] | None = None
    is_protected_i: Callable[[str], bool] | None = None
    if embargo_dir is not None and panels_dir is not None:
        from .corpus_builder import _load_protected

        (protected_idx, prot_meta), _ = _load_protected(
            Path(embargo_dir),
            Path(panels_dir),
            Path(split_v2_dir) if split_v2_dir is not None else None,
        )
        is_protected_cls = lru_cache(200000)(
            lambda pep, cls: bool(protected_idx.is_protected(pep, cls))
        )
        is_protected_i = lambda pep: bool(is_protected_cls(pep, "I"))  # noqa: E731

    prot = load_proteome_index(proteome_parquet)
    resolver = FastGrooveResolver()

    all_obs: list[Observation] = []
    receipts: dict[str, Any] = {}

    if Path(quant_ms_parquet).is_file():
        obs_sh, rec_sh = build_shapiro_2025_hap1_contrasts(
            quant_ms_parquet,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected_i,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_sh)
        receipts["shapiro_2025_hap1"] = rec_sh

        obs_st, rec_st = build_stopfer_2020_hipmhc_contrasts(
            quant_ms_parquet,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected_i,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_st)
        receipts["stopfer_2020_hipmhc_tmt"] = rec_st

        obs_gen, rec_gen = build_hitlist_quant_ms_generic_contrasts(
            quant_ms_parquet,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected_cls,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_gen)
        receipts.update(rec_gen)

        if include_mapp:
            obs_mapp, rec_mapp = build_mapp_proteasome_contrasts(
                quant_ms_parquet,
                resolver,
                excluded_il_keys=excl,
                is_protected=is_protected_cls,
                proteome=prot,
                source_name=source_name,
            )
            all_obs.extend(obs_mapp)
            receipts.update(rec_mapp)

    if sanz_bravo_peptides_txt is not None and Path(sanz_bravo_peptides_txt).is_file():
        obs_sb, rec_sb = build_sanz_bravo_2018b_erap2_oe_contrasts(
            sanz_bravo_peptides_txt,
            resolver,
            excluded_il_keys=excl,
            is_protected=is_protected_i,
            proteome=prot,
            source_name=source_name,
        )
        all_obs.extend(obs_sb)
        receipts["sanz_bravo_2018b_erap2_oe"] = rec_sb

    # Automatically backfill missing source-protein flanks from Hitlist mapping tables / proteome
    from .flank_enrichment import FlankResolver, resolve_default_hitlist_bundle_dir

    flank_stats: dict[str, int] | None = None
    _bdir = Path(quant_ms_parquet).parent if Path(quant_ms_parquet).is_file() else None
    if _bdir is None or not (_bdir / "peptide_mappings.parquet").is_file():
        _bdir = resolve_default_hitlist_bundle_dir()
    _flank_dir = (
        _bdir
        if _bdir is not None
        else (Path(proteome_parquet).parent if proteome_parquet is not None else None)
    )
    if _flank_dir is not None and all_obs:
        _fr = FlankResolver.from_hitlist_dir(
            _flank_dir,
            host_proteome_parquet=proteome_parquet,
            target_peptides={o.peptide for o in all_obs},
        )
        all_obs, flank_stats = _fr.enrich_observations(all_obs)

    # Backfill canonical 10-axis MS instrument metadata from quantitative_ms.parquet onto
    # APC contrast rows (fixes 0/500 sparse ms_assay audit gap while keeping exact 0 at unknown).
    ms_assay_stats = _enrich_apc_observations_ms_assay(all_obs, quant_ms_parquet)

    out_path = Path(out_parquet)
    write_stats = write_observations_parquet(
        out_path,
        all_obs,
        compact_mhc_catalog=True,
        overwrite=True,
        label_policy="measured",
    )
    full_receipt = {
        "schema": "presto.quantitative_apc_contrasts.v2",
        "out_parquet": str(out_path),
        "source_name": source_name,
        "total_observations": len(all_obs),
        "n_datasets": len(receipts),
        "excluded_il_keys_loaded": len(excl),
        "protected_index": prot_meta,
        "proteome_proteins_loaded": len(prot),
        "flank_enrichment": flank_stats,
        "ms_assay_enrichment": ms_assay_stats,
        "test_accessed": False,
        "parquet_write_stats": write_stats,
        "datasets": receipts,
    }
    out_path.with_suffix(".receipt.json").write_text(
        json.dumps(full_receipt, indent=2, sort_keys=True) + "\n"
    )
    return full_receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--quant-ms-parquet",
        type=Path,
        default=Path.home() / ".hitlist/quantitative_ms/quantitative_ms.parquet",
    )
    ap.add_argument(
        "--proc-assays-parquet",
        type=Path,
        default=Path.home() / ".hitlist/processing_assays/processing_assays.parquet",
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
    ap.add_argument("--out-mech-parquet", type=Path, default=None)
    ap.add_argument("--schema-version", choices=("v1", "v2"), default="v2")
    args = ap.parse_args()

    if args.schema_version == "v1":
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
    else:
        rec = build_all_quantitative_apc_contrasts_v2(
            out_parquet=args.out_parquet,
            quant_ms_parquet=args.quant_ms_parquet,
            sanz_bravo_peptides_txt=args.sanz_bravo_peptides_txt,
            excluded_il_keys_path=args.excluded_il_keys,
            embargo_dir=args.embargo_dir,
            panels_dir=args.panels_dir,
            split_v2_dir=args.split_v2_dir,
            proteome_parquet=args.proteome_parquet,
        )
    if args.out_mech_parquet is not None and args.proc_assays_parquet.is_file():
        rec["mechanistic_processing"] = build_mechanistic_processing_v1(
            out_parquet=args.out_mech_parquet,
            proc_assays_parquet=args.proc_assays_parquet,
            excluded_il_keys_path=args.excluded_il_keys,
            embargo_dir=args.embargo_dir,
            panels_dir=args.panels_dir,
            split_v2_dir=args.split_v2_dir,
            proteome_parquet=args.proteome_parquet,
        )
    print(json.dumps(rec, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
