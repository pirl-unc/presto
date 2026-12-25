"""Build leak-free Wave 10 holistic Hitlist 2.126+ orthogonal multi-modality Parquets.

Produces five ZSTD Parquet shards + provenance receipts in ``--out-dir`` so every causal
stage of Presto receives direct, unconfounded, continuous & structured supervision:

  1. ``wave10_yeast_continuous.parquet`` (Q0 intrinsic binding curves, zero MS/processing bias):
     - ``huisman_2023_peptide_display_mhc2`` (215k continuous Class II DP/DR/DQ enrichment)
     - ``huisman_2022_pathogen_scmhc2`` (102k continuous + left-censored ``below_lod`` Class II)
     - ``holec_2025_sct_class1_yeast`` (68k continuous + left-censored ``below_lod`` Class I)
     - ``rappazzo_2020_scmhc2_yeast`` (457k DRB1*04:01/02 round enrichment + 119 exact IC50)
     Each dataset is deduplicated by ``(dataset_id, allele, peptide)`` and standardized using
     STRICTLY training-split mean/std (no validation leakage). Left-censored ``below_lod`` rows
     carry ``qualifier="<"`` at the dataset's lower 5th percentile.

  2. ``wave10_q1_processing_full.parquet`` (Q1 direct cleavage, TAP & ERAP1 kinetics):
     - ``soh2024_digestion`` (208.5k admitted c20S proteasome digests + same-substrate negatives +
       continuous standardized ``log10(peak_area)`` yield)
     - ``invitrospi_2023_proteasome`` (c20S/i20S/c26S/i26S digests + same-substrate negatives)
     - ``zittlau_2025_intact_degradomics`` (intact-protein 20S/i20S degradomics)
     - ``merops_2022_endolysosomal_proteases`` (CatS/CatL/CatB/LGMN mapped to human Ensembl)
     - ``deeptap_2023_tap_classification`` (binary TAP transport)
     - ``peters_2003_tap_affinity`` (continuous ``-log10(tap_ic50_nm)`` + binary ``<=500 nM``)
     - ``maben_2021_erap1_kinetics`` (continuous ERAP1 trimming rate / time-course)

  3. ``wave10_q4_ms1_detect.parquet`` (Q4 pure assay-isolated MS1 detectability, zero MHC):
     - ``proteometools_ms1`` (18.5k admitted synthetic non-tryptic MS1 positives with continuous
       standardized ``log10(peak_intensity)`` + 5.0k ``planned_unobserved_synthesis_or_ms``
       equimolar negatives)

  4. ``wave10_q5_nk_receptors.parquet`` (Q5 sequence-conditioned pMHC x innate receptor):
     - ``huisman_2023_hlae_nkg2x`` (51.5k HLA-E*01:03 x NKG2A_CD94 vs NKG2C_CD94 continuous
       standardized ``log10(1 + ngs_read_count)``)
     - ``lin_2023_hlae_sp_nkg2`` (264 HLA-E*01:03/01:01 x NKG2A_CD94 vs NKG2C_CD94 ``% CD69+``)

  5. ``wave10_q3_quant_abundance.parquet`` (Q3 quantitative surface abundance + HLA-DQ/HLA-G):
     - ``bergseng_2015_dq`` (153.5k admitted HLA-DQ quantitative ``log10(peak_area)``)
     - ``pollock_2021_tomahaq`` (10.4k MC38 H2-K*b;H2-D*b TMT intensity)
     - ``wu_2019_lc_mrm`` (257 H2-D*b/H2-K*b absolute ``copies_per_cell``)
     - ``morales_2025_hlag_hcmv`` (45 HLA-G*01:01 / HLA-E*01:03 capture + stabilization)

All training rows are screened against ``ClassSeparatedProtectedIndex`` (VAL + sealed TEST,
``test_accessed=False``). Strictly excludes held-out cross-species validation species
(``Gallus gallus``, ``Canis lupus familiaris``).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Callable

import numpy as np

from .assay_measurement import AssayMethod
from .build_wave9_q1_and_species import (
    _load_protected_checker,
    _load_proteome_seqs,
    _map_cleavage_enzyme,
    _pick_proteome,
    _protein_split,
)
from .ectodomain import resolve_mhc, resolve_receptor
from .modular import Component, Context, ContextAssertion, MHCInput, Observation
from .modular_quantitative import QuantitativeDomain
from .modular_sources import write_observations_parquet

_AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")

# Only guard perturbation modes that physically alter the MHC groove sequence when the
# allele string lacks an explicit mutation/deletion descriptor (e.g. Mylu ΔMQQPW, #221).
# Do NOT drop canonical WT allotype panels (`allotype_variant`), chaperone +/- arms
# (`absent_vs_present`, e.g. ±HLA-DM), or valency contrasts (`other`).
_SEQ_ALTERING_MHC_PERT_MODES: frozenset[str] = frozenset(
    {
        "loss_of_function",
        "deletion",
        "point_mutation",
        "mutagenesis",
        "truncation",
        "insertion",
    }
)

_MACHINERY_SKIP_TOKENS: frozenset[str] = frozenset({"", "mhc", "none", "nan"})


def _clean_str_field(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null") else s


def _parse_machinery_tokens(raw: Any) -> tuple[str, ...]:
    s = _clean_str_field(raw)
    if not s:
        return ()
    out: list[str] = []
    for tok in re.split(r"[;,|]", s):
        t = tok.strip()
        if not t or t.lower() in _MACHINERY_SKIP_TOKENS:
            continue
        # Skip concrete MHC allele names (already carried directly as sequences in row.mhc)
        if "*" in t:
            continue
        out.append(t)
    return tuple(dict.fromkeys(out))


def _infer_assay_method(
    extraction: str,
    prep: str,
    raw_method: str,
    *,
    dataset_id: str = "",
) -> AssayMethod | None:
    ext = extraction.lower()
    prp = prep.lower()
    rm = raw_method.lower()
    did = dataset_id.lower()

    # Check cellular / yeast-display / pulsing protocols BEFORE "purified" in extraction_method
    # (e.g. rappazzo_2020 labels extraction_method="purified_in_vitro" on yeast display rows).
    if (
        "yeast" in prp
        or "display" in prp
        or "flow_cytometry" in rm
        or "puls" in prp
        or "transfect" in prp
        or "whole_cell" in ext
        or "cell" in ext
    ):
        p_axis = "cellular"
    elif "microsom" in ext or "lysate" in ext:
        p_axis = "lysate"
    elif (
        "purified" in ext
        or "soluble" in ext
        or "soluble" in prp
        or "in_vitro" in ext
        or "recombinant" in prp
    ):
        p_axis = "purified"
    elif "yeast" in did or "display" in did:
        p_axis = "cellular"
    else:
        p_axis = "unknown"

    if "compet" in rm or "peters_2003" in did or "deeptap" in did:
        m_axis = "competitive"
    elif "stabil" in rm or "stabil" in prp:
        m_axis = "stabilization"
    elif "refold" in rm or "refold" in prp:
        m_axis = "refolding"
    elif (
        "digest" in prp
        or "cleavage" in prp
        or "soh2024" in did
        or "proteas" in did
        or "degradom" in did
        or "merops" in did
        or "yeast" in did
        or "rpld" in did
        or "erap" in did
        or "nkg2" in did
        or "kir" in did
        or "tetramer" in prp
        or "spr" in prp
        or "flow_cytometry" in rm
    ):
        m_axis = "direct"
    else:
        m_axis = "unknown"

    if "radio" in rm or "peters_2003" in did or "deeptap" in did:
        d_axis = "radioactivity"
    elif (
        "fluor" in rm
        or "yeast" in prp
        or "yeast" in did
        or "tetramer" in prp
        or "tetramer" in rm
        or "flow_cytometry" in rm
        or "facs" in prp
    ):
        d_axis = "fluorescence"
    elif "elisa" in rm:
        d_axis = "elisa"
    elif "lumin" in rm:
        d_axis = "luminescence"
    else:
        d_axis = "unknown"

    if p_axis == "unknown" and m_axis == "unknown" and d_axis == "unknown":
        return None
    return AssayMethod(
        preparation=p_axis,
        mechanism=m_axis,
        detector=d_axis,
        review_status="database_curated",
    )


def _build_qm_ms_assay(row: Any, *, dataset_id: str) -> dict[str, str]:
    """Map Hitlist ``quantitative_ms`` / IP columns into canonical ``MS_ASSAY_VOCAB`` axes."""
    acq = _clean_str_field(getattr(row, "acquisition_mode", None)).lower()
    qm = _clean_str_field(getattr(row, "quantification_method", None)).lower()
    inst = _clean_str_field(getattr(row, "instrument", None)).lower()
    frag = _clean_str_field(getattr(row, "fragmentation", None)).lower()
    prep = _clean_str_field(getattr(row, "prep_protocol", None)).lower()
    im = _clean_str_field(getattr(row, "ion_mobility_mode", None)).lower()

    out: dict[str, str] = {}

    if "tomahaq" in acq or "tomahaq" in qm:
        out["acquisition_scheme"] = "targeted_ms3"
    elif "mrm" in acq or "prm" in acq or "surequant" in acq or "mrm" in qm:
        out["acquisition_scheme"] = "targeted_ms2"
    elif "dia" in acq:
        out["acquisition_scheme"] = "dia_pasef" if "pasef" in acq else "dia"
    elif "dda" in acq or "dda" in qm or dataset_id == "morales_2025_hlag_hcmv":
        out["acquisition_scheme"] = "dda_pasef" if "pasef" in acq else "dda"

    if "tmt" in qm or "itraq" in qm or "tomahaq" in qm:
        out["labeling_chemistry"] = "tmt_itraq"
    elif "silac" in qm or "dimethyl" in qm:
        out["labeling_chemistry"] = "dimethyl_silac"
    elif qm or dataset_id in ("bergseng_2015_dq", "wu_2019_lc_mrm"):
        out["labeling_chemistry"] = "label_free"

    if "qtrap" in inst or "triple_quad" in inst or "tsq" in inst:
        out["analyzer_family"] = "triple_quad"
    elif "timstof" in inst:
        out["analyzer_family"] = "timstof"
    elif "orbitrap" in inst or "q exactive" in inst or "exploris" in inst or "lumos" in inst:
        out["analyzer_family"] = "orbitrap_high_res"
    elif "tof" in inst:
        out["analyzer_family"] = "qtof_medium_res"

    if "ethcd" in frag or "etd" in frag:
        out["fragmentation_mode"] = "ethcd_etd"
    elif "hcd" in frag:
        out["fragmentation_mode"] = "hcd"
    elif "cid" in frag:
        out["fragmentation_mode"] = "cid"

    if "acid_elution" in prep or "ip_elution" in prep:
        out["prep_protocol"] = "acid_elution_ip"
    elif "mild_acid" in prep:
        out["prep_protocol"] = "mild_acid_surface"
    elif "soluble" in prep:
        out["prep_protocol"] = "soluble_mhc"

    if "pasef" in im or "tims" in im:
        out["ion_mobility"] = "tims_pasef"
    elif "faims" in im:
        out["ion_mobility"] = "faims"
    elif im == "none":
        out["ion_mobility"] = "none"

    return out


def _build_bio_context_and_method(
    row: Any,
    *,
    dataset_id: str,
    enzyme: str | None = None,
    source_n: str | None = None,
    source_c: str | None = None,
    n_terminus: bool | None = None,
    c_terminus: bool | None = None,
    delivery: str = "peptide",
    coreceptor: str = "unknown",
    cell_type: str | None = None,
    ms_assay: dict[str, str] | None = None,
    antigen_species_override: str | None = None,
    mhc_species_fallback: str | None = None,
    include_assay_method: bool = True,
) -> tuple[Context, AssayMethod | None, dict[str, Any]]:
    """Populate species, active/perturbed machinery, pathway gates, & assay covariates.

    Crucial causal invariant for ``PhysiologicalContextEncoder``:
      - ``active_machinery`` tokens are emitted as ``Component(state="intact")`` (exact
        ``0.0`` contribution to ``z_ctx``).
      - Cell-free ``absent_machinery`` tokens (e.g., ``ERAP1;TAP1;TAP2;B2M;proteasome`` on
        test-tube digests or TAP assays) are recorded STRICTLY in ``processing_pathways``
        (``absent``) and NEVER as ``Component(state="lost")``, avoiding training-vs-inference
        ``z_ctx`` domain shift and preventing contamination of real cellular CRISPR KO vectors.
      - ``Component(state="lost")`` is emitted ONLY when ``perturbation_mode`` explicitly
        knocks out/removes a targeted component (e.g., ``absent_vs_present`` for ``±HLA-DM``).
    """
    proc_sp = _clean_str_field(getattr(row, "processing_species", None)) or _clean_str_field(
        getattr(row, "organism_name", None)
    )
    raw_src_org = _clean_str_field(getattr(row, "source_organism", None))
    src_org = antigen_species_override or raw_src_org
    mhc_sp = _clean_str_field(getattr(row, "mhc_species", None)) or (mhc_species_fallback or "")
    b2m_sp = _clean_str_field(getattr(row, "b2m_species", None))
    eff_sp = _clean_str_field(getattr(row, "effector_species", None))

    species_map: dict[str, str] = {}
    if proc_sp:
        species_map["apc"] = proc_sp
    if src_org:
        species_map["antigen"] = src_org
    if mhc_sp:
        species_map["mhc1"] = mhc_sp
        species_map["mhc2"] = b2m_sp or mhc_sp
    if eff_sp:
        species_map["immune"] = eff_sp

    active_toks = _parse_machinery_tokens(getattr(row, "active_machinery", None))
    absent_toks = _parse_machinery_tokens(getattr(row, "absent_machinery", None))
    pert_mode = _clean_str_field(getattr(row, "perturbation_mode", None)).lower()
    pert_targets = {
        t.lower() for t in _parse_machinery_tokens(getattr(row, "perturbation_target", None))
    }

    components: dict[str, Component] = {}
    for tok in active_toks:
        components[tok] = Component(state="intact")
    if pert_mode in ("absent_vs_present", "knockout", "knockdown"):
        for tok in absent_toks:
            t_low = tok.lower()
            if tok not in components and (not pert_targets or t_low in pert_targets):
                components[tok] = Component(state="lost")

    act_low = {t.lower() for t in active_toks}
    abs_low = {t.lower() for t in absent_toks}
    pw_raw = _clean_str_field(getattr(row, "processing_pathway", None)).lower()
    pathways: dict[str, ContextAssertion] = {}
    if any(k in act_low for k in ("proteasome", "psmb5", "psmb8")) or "proteasome" in pw_raw:
        pathways["cytosolic_proteasome"] = ContextAssertion("present")
    elif "proteasome" in abs_low:
        pathways["cytosolic_proteasome"] = ContextAssertion("absent")

    if any(k in act_low for k in ("tap1", "tap2", "tap")) or "tap" in pw_raw:
        pathways["tap_transport"] = ContextAssertion("present")
    elif any(k in abs_low for k in ("tap1", "tap2", "tap")):
        pathways["tap_transport"] = ContextAssertion("absent")

    if any(k in act_low for k in ("erap1", "erap2")) or "erap" in pw_raw:
        pathways["erap_trimming"] = ContextAssertion("present")
    elif any(k in abs_low for k in ("erap1", "erap2")):
        pathways["erap_trimming"] = ContextAssertion("absent")

    if (
        any(k in act_low for k in ("ctsb", "ctsd", "ctse", "ctsg", "ctsk", "ctsl", "ctss", "lgmn"))
        or "endolysosom" in pw_raw
    ):
        pathways["endolysosomal_proteolysis"] = ContextAssertion("present")

    if "hla-dm" in act_low or "hla_dm" in act_low:
        pathways["class2_dm_editing"] = ContextAssertion("present")
    elif "hla-dm" in abs_low or "hla_dm" in abs_low:
        pathways["class2_dm_editing"] = ContextAssertion("absent")

    prep_vals: dict[str, float] = {}
    prep_units: dict[str, str] = {}
    temp_c = _finite_float(getattr(row, "temperature_c", None))
    if temp_c is not None:
        prep_vals["temperature_c"] = temp_c
        prep_units["temperature_c"] = "C"
    ph_v = _finite_float(getattr(row, "ph", None))
    if ph_v is not None:
        prep_vals["ph"] = ph_v
        prep_units["ph"] = "pH"
    inc_min = _finite_float(getattr(row, "incubation_time_min", None))
    if inc_min is not None and inc_min >= 0.0:
        prep_vals["incubation_time_min"] = inc_min
        prep_units["incubation_time_min"] = "min"

    ext_m = _clean_str_field(getattr(row, "extraction_method", None))
    prep_p = _clean_str_field(getattr(row, "prep_protocol", None))
    raw_am = _clean_str_field(getattr(row, "assay_method", None))
    method = (
        _infer_assay_method(ext_m, prep_p, raw_am, dataset_id=dataset_id)
        if include_assay_method
        else None
    )

    ctx = Context(
        species=species_map,
        components=components,
        processing_pathways=pathways,
        source_n=source_n or None,
        source_c=source_c or None,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        cell_type=cell_type or None,
        enzyme=enzyme,
        coreceptor=coreceptor,
        delivery=delivery,
        preparation=prep_vals,
        preparation_units=prep_units,
        ms_assay=dict(ms_assay) if ms_assay else {},
    )
    meta_prov: dict[str, Any] = {}
    if proc_sp:
        meta_prov["processing_species"] = proc_sp
    if raw_src_org:
        meta_prov["source_organism"] = raw_src_org
    if pw_raw:
        meta_prov["processing_pathway"] = pw_raw
    if ext_m:
        meta_prov["extraction_method"] = ext_m
    if prep_p:
        meta_prov["prep_protocol"] = prep_p
    return ctx, method, meta_prov


def _il_key(seq: str) -> str:
    return seq.strip().upper().replace("I", "L")


def _clean_aa(seq: Any, *, min_len: int = 5, max_len: int = 40) -> str | None:
    if not isinstance(seq, str):
        return None
    s = seq.strip().upper()
    if not (min_len <= len(s) <= max_len):
        return None
    if not _AA20_RE.match(s):
        return None
    return s


def _resolve_mhc_cached(
    allele_set: str,
    cache: dict[str, tuple[MHCInput, ...] | None],
) -> tuple[MHCInput, ...] | None:
    key = str(allele_set or "").strip()
    if not key or key.lower() == "nan":
        return None
    if key in cache:
        return cache[key]
    parts = [p.strip() for p in re.split(r"[;,|]", key) if p.strip()]
    resolved: list[MHCInput] = []
    for p in parts:
        try:
            resolved.append(resolve_mhc(p))
        except Exception:
            continue
    out = tuple(resolved) if resolved else None
    cache[key] = out
    return out


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _write_shard(out_parquet: Path, obs_list: list[Observation], receipt: dict[str, Any]) -> dict:
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        out_parquet.unlink()
    w_stats = write_observations_parquet(out_parquet, obs_list)
    full_receipt = {
        "output_parquet": str(out_parquet),
        "n_rows": len(obs_list),
        "test_accessed": False,
        "parquet_write_stats": w_stats,
        **receipt,
    }
    out_parquet.with_suffix(".receipt.json").write_text(
        json.dumps(full_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return full_receipt


def normalize_v12_processing_df(df: Any) -> Any:
    """Normalize Hitlist v12 ``processing_assays.parquet`` columns to Wave 10 names."""
    ren: dict[str, str] = {}
    cols = set(df.columns)
    if "quant_value" not in cols and "measurement_value" in cols:
        ren["measurement_value"] = "quant_value"
    if "quant_unit" not in cols and "measurement_unit" in cols:
        ren["measurement_unit"] = "quant_unit"
    if "endpoint" not in cols and "measurement_kind" in cols:
        ren["measurement_kind"] = "endpoint"
    return df.rename(columns=ren) if ren else df


def normalize_v12_quant_ms_df(df: Any) -> Any:
    """Normalize Hitlist v12 ``quantitative_ms.parquet`` columns to Wave 10 names."""
    ren: dict[str, str] = {}
    cols = set(df.columns)
    if "quantitative_value" not in cols and "measurement_value" in cols:
        ren["measurement_value"] = "quantitative_value"
    if "quantity_kind" not in cols and "measurement_kind" in cols:
        ren["measurement_kind"] = "quantity_kind"
    return df.rename(columns=ren) if ren else df


def build_wave10_yeast_continuous(
    out_parquet: Path,
    pa_df: Any,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
    mhc_cache: dict[str, tuple[MHCInput, ...] | None],
) -> dict[str, Any]:
    """Build continuous + left-censored display/RPLD MHC binding curves (Q0).

    Includes yeast display (Huisman/Holec/Rappazzo) plus Hitlist v12 non-human &
    point-mutant RPLD panels (``wang_2024_bat_mhci_rpld`` Ptal-N*01:01 &
    ``wei_2021_swine_sla1_rpld`` SLA-1 WT + F99Y/R156A mutants); strictly excludes
    held-out cross-species validation species (``Gallus``, ``Canis``).
    """
    pa_df = normalize_v12_processing_df(pa_df)
    yeast_datasets = (
        "huisman_2023_peptide_display_mhc2",
        "huisman_2022_pathogen_scmhc2",
        "holec_2025_sct_class1_yeast",
        "rappazzo_2020_scmhc2_yeast",
        "wang_2024_bat_mhci_rpld",
        "wei_2021_swine_sla1_rpld",
    )
    sub = pa_df[
        (pa_df["dataset_id"].isin(yeast_datasets)) & (pa_df["eligibility_status"] == "admitted")
    ]
    stats: Counter[str] = Counter()
    # Preserve arm identity in the grouping key: `(dataset_id, arm_key, allele_str, peptide)`
    # so distinct constructs sharing an allele string (e.g. Myotis WT vs ΔMQQPW deletion arm,
    # pirl-unc/presto#221) can NEVER merge measurements across arms!
    grouped: dict[tuple[str, str, str, str], tuple[list[float], bool, str, str, Any]] = {}
    ic50_rows: list[tuple[str, str, str, str, float, Any]] = []

    for row in sub.itertuples(index=False):
        did = str(row.dataset_id)
        ep = str(getattr(row, "endpoint", "") or "")
        al_str = str(getattr(row, "mhc_allele_set", "") or "").strip()
        arm_key = str(getattr(row, "arm_id", "") or "").strip()
        pert_mode = str(getattr(row, "perturbation_mode", "") or "").strip().lower()
        b2m_sp = str(getattr(row, "b2m_species", "") or "").strip()
        sp_s = str(getattr(row, "mhc_species", "") or "").lower()
        if "gallus" in sp_s or "chicken" in sp_s or "canis" in sp_s or "dog" in sp_s:
            stats["skipped_holdout_species"] += 1
            continue
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        if pep is None or not al_str:
            stats["skipped_invalid"] += 1
            continue
        # Guard ONLY sequence-altering MHC mutation/deletion constructs whose allele string
        # lacks a mutation/deletion descriptor (e.g. `mylu_b67_01_dmqqpw` sharing WT
        # `MyotisLucifugus-B*67:01`, #221). Keep canonical WT allotype panels, ±HLA-DM arms,
        # and valency contrasts cleanly with their exact active/absent machinery context!
        al_low = al_str.lower()
        has_explicit_seq_variant = ("mutant" in al_low) or ("del" in al_low) or ("(" in al_str)
        if pert_mode in _SEQ_ALTERING_MHC_PERT_MODES and not has_explicit_seq_variant:
            stats[f"skipped_unresolved_construct:{did}:{arm_key or pert_mode}"] += 1
            stats["skipped_unresolved_construct_total"] += 1
            continue
        if _resolve_mhc_cached(al_str, mhc_cache) is None:
            stats[f"skipped_unresolved_mhc:{did}:{al_str}"] += 1
            stats["skipped_unresolved_mhc"] += 1
            continue
        if ep == "mhc_binding_ic50":
            qv = _finite_float(getattr(row, "quant_value", None))
            if qv is not None and qv > 0.0:
                ic50_rows.append((did, arm_key, al_str, pep, qv, row))
            continue

        vs = str(getattr(row, "value_status", "") or "").strip().lower()
        enr = _finite_float(getattr(row, "display_enrichment_score", None))
        qv = _finite_float(getattr(row, "quant_value", None))
        unit = str(getattr(row, "quant_unit", "") or "").strip().lower()
        raw_val: float | None = None
        is_bl = vs in ("below_lod", "zero_reported")
        if vs == "observed":
            if enr is not None:
                raw_val = enr
            elif qv is not None:
                if unit in ("read_count", "ngs_read_count"):
                    raw_val = math.log2(max(qv, 0.0) + 1.0)
                elif unit in ("peak_area", "intensity", "ms1_intensity") and qv > 0.0:
                    raw_val = math.log10(qv)
                elif unit in ("peak_area", "intensity", "ms1_intensity") and qv <= 0.0:
                    is_bl = True
                else:
                    raw_val = qv
        key = (did, arm_key, al_str, pep)
        entry = grouped.get(key)
        if entry is None:
            grouped[key] = ([raw_val] if raw_val is not None else [], is_bl, unit, b2m_sp, row)
        else:
            vals, bl, u0, b0, rep_r = entry
            if raw_val is not None:
                vals.append(raw_val)
            grouped[key] = (vals, bl or is_bl, u0 or unit, b0 or b2m_sp, rep_r)

    # First pass: compute strictly TRAIN-split mean/std and p05 per (dataset_id, arm_key)
    train_vals_by_da: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (did, arm_key, _al_str, pep), (vals, _bl, _u, _b2m, _rep_r) in grouped.items():
        if not vals:
            continue
        split = _protein_split(f"yeast:{_il_key(pep)}")
        if split == "train" and not is_protected(pep):
            train_vals_by_da[(did, arm_key)].append(float(sum(vals) / len(vals)))

    ds_norm: dict[tuple[str, str], tuple[float, float, float]] = {}
    for da_key, vlist in train_vals_by_da.items():
        arr = np.asarray(vlist, dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        if not math.isfinite(sd) or sd < 1e-4:
            sd = 1.0
        p05 = float(np.percentile(arr, 5.0))
        z_lod = max(-3.5, min(-0.5, (p05 - mu) / sd))
        ds_norm[da_key] = (mu, sd, z_lod)

    obs_list: list[Observation] = []
    by_ds_split: Counter[str] = Counter()
    ctx_arm_cache: dict[
        tuple[str, str, str], tuple[Context, AssayMethod | None, dict[str, Any]]
    ] = {}

    for idx, ((did, arm_key, al_str, pep), (vals, bl, unit, b2m_sp, rep_row)) in enumerate(
        sorted(grouped.items())
    ):
        da_key = (did, arm_key)
        if da_key not in ds_norm:
            continue
        split = _protein_split(f"yeast:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_train"] += 1
            continue
        mhc = _resolve_mhc_cached(al_str, mhc_cache)
        if mhc is None:
            continue
        mu, sd, z_lod = ds_norm[da_key]
        if vals:
            raw_m = float(sum(vals) / len(vals))
            z_val = float(max(-5.0, min(5.0, (raw_m - mu) / sd)))
            qual = "="
        elif bl:
            z_val = float(z_lod)
            qual = "<"
        else:
            continue

        norm_scope = f"{did}:{arm_key}" if arm_key else did
        qdom = QuantitativeDomain(
            quantity="yeast_display_enrichment_z",
            unit="z_score",
            transform="identity",
            normalization=f"train_zscore:{norm_scope}",
            reference=norm_scope,
        )
        ctx_key = (did, arm_key, al_str)
        cached_ctx = ctx_arm_cache.get(ctx_key)
        if cached_ctx is None:
            cached_ctx = _build_bio_context_and_method(
                rep_row,
                dataset_id=did,
                delivery="preformed_pmhc",
                mhc_species_fallback=(mhc[0].species1 if mhc and mhc[0].species1 else None),
            )
            ctx_arm_cache[ctx_key] = cached_ctx
        ctx_y, am_y, meta_y = cached_ctx
        prov: dict[str, Any] = {
            "dataset_id": did,
            "raw_unit": unit,
            "yeast_assay": True,
            "n_replicates": len(vals),
            "below_lod": not bool(vals) and bl,
            **meta_y,
        }
        if arm_key:
            prov["arm_id"] = arm_key
        if b2m_sp:
            prov["b2m_species"] = b2m_sp
        obs_list.append(
            Observation(
                observation_id=f"w10y:{norm_scope}:{idx}",
                endpoint=f"pmhc_quantity:{did}",
                source=did,
                peptide=pep,
                mhc=mhc,
                context=ctx_y,
                assay_method=am_y,
                split=split,
                value=z_val,
                unit="z_score",
                qualifier=qual,
                quantity_contract=qdom,
                provenance=prov,
            )
        )
        by_ds_split[f"{norm_scope}__{split}__{qual}"] += 1

    # Preserve Rappazzo 119 exact IC50 measurements as exact ic50 Observations
    for j, (did, arm_key, al_str, pep, qv, rep_row) in enumerate(ic50_rows):
        split = _protein_split(f"yeast:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_ic50"] += 1
            continue
        mhc = _resolve_mhc_cached(al_str, mhc_cache)
        if mhc is None:
            continue
        ctx_i, am_i, meta_i = _build_bio_context_and_method(
            rep_row,
            dataset_id=did,
            delivery="preformed_pmhc",
        )
        prov_i: dict[str, Any] = {"dataset_id": did, "yeast_validation_ic50": True, **meta_i}
        if arm_key:
            prov_i["arm_id"] = arm_key
        obs_list.append(
            Observation(
                observation_id=f"w10y:{did}:ic50:{j}",
                endpoint="ic50",
                source=did,
                peptide=pep,
                mhc=mhc,
                context=ctx_i,
                assay_method=am_i,
                split=split,
                value=float(qv),
                unit="nM",
                qualifier="=",
                provenance=prov_i,
            )
        )
        by_ds_split[f"{did}__ic50__{split}"] += 1

    return _write_shard(
        out_parquet,
        obs_list,
        {
            "by_dataset_split": dict(sorted(by_ds_split.items())),
            "normalization_train_only": {
                (f"{d}:{a}" if a else d): {"mean": v[0], "std": v[1], "z_lod": v[2]}
                for (d, a), v in sorted(ds_norm.items())
            },
            "stats": dict(sorted(stats.items())),
            "protected_meta": prot_meta,
        },
    )


def build_wave10_q1_processing_full(
    out_parquet: Path,
    pa_df: Any,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
    proteome_parquet: Path | None,
    flank_len: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build full Q1 direct-cleavage + TAP + ERAP1 kinetics Parquet (incl. soh2024_digestion!)."""
    pa_df = normalize_v12_processing_df(pa_df)
    rng = random.Random(seed)
    stats: Counter[str] = Counter()
    by_ds_split: Counter[str] = Counter()
    obs_list: list[Observation] = []

    cleave_datasets = (
        "soh2024_digestion",
        "invitrospi_2023_proteasome",
        "zittlau_2025_intact_degradomics",
    )
    # Group positives by (dataset_id, enzyme, substrate_seq) -> pep -> (sn, sc, nt, ct, lys, row)
    grouped: dict[
        tuple[str, str, str], dict[str, tuple[str, str, bool, bool, list[float], Any]]
    ] = defaultdict(dict)
    sub_c = pa_df[
        (pa_df["dataset_id"].isin(cleave_datasets)) & (pa_df["eligibility_status"] == "admitted")
    ]
    for row in sub_c.itertuples(index=False):
        if bool(getattr(row, "is_spliced", False)):
            stats["skipped_spliced"] += 1
            continue
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        sub_seq = _clean_aa(getattr(row, "substrate_sequence", None), min_len=12, max_len=50000)
        if pep is None or sub_seq is None:
            stats["skipped_invalid_seq"] += 1
            continue
        pos = sub_seq.find(pep)
        if pos < 0:
            stats["skipped_unmapped_in_substrate"] += 1
            continue
        did = str(row.dataset_id)
        enz = _map_cleavage_enzyme(did, str(getattr(row, "enzyme_isoform", "") or ""))
        sn = sub_seq[max(0, pos - flank_len) : pos]
        sc = sub_seq[pos + len(pep) : min(len(sub_seq), pos + len(pep) + flank_len)]
        nt = pos == 0
        ct = (pos + len(pep)) == len(sub_seq)
        qv = _finite_float(getattr(row, "quant_value", None))
        ly = (
            math.log10(qv) if (qv is not None and qv > 0.0 and did == "soh2024_digestion") else None
        )
        cur = grouped[(did, enz, sub_seq)].get(pep)
        if cur is None:
            grouped[(did, enz, sub_seq)][pep] = (
                sn,
                sc,
                nt,
                ct,
                [ly] if ly is not None else [],
                row,
            )
        elif ly is not None:
            cur[4].append(ly)

    # Train-only z-scoring for soh2024 log10(peak_area) yield
    soh_train_ly: list[float] = []
    for (did, _enz, sub_seq), pep_map in grouped.items():
        if did != "soh2024_digestion" or _protein_split(sub_seq) != "train":
            continue
        for pep, (_sn, _sc, _nt, _ct, lys, _rep_r) in pep_map.items():
            if lys and not is_protected(pep):
                soh_train_ly.append(float(sum(lys) / len(lys)))
    soh_mu = float(np.mean(soh_train_ly)) if soh_train_ly else 7.9
    soh_sd = float(np.std(soh_train_ly)) if len(soh_train_ly) > 2 else 1.0
    if not math.isfinite(soh_sd) or soh_sd < 1e-4:
        soh_sd = 1.0

    for (did, enz, sub_seq), pep_map in sorted(grouped.items()):
        split = _protein_split(sub_seq)
        obs_il = {_il_key(p) for p in pep_map}
        sub_hash = hashlib.sha256(sub_seq.encode("utf-8")).hexdigest()[:10]
        for j, (pep, (sn, sc, nt, ct, lys, rep_row)) in enumerate(sorted(pep_map.items())):
            if split == "train" and is_protected(pep):
                stats["dropped_protected_train_pos"] += 1
                continue
            lp = len(pep)
            max_st = len(sub_seq) - lp
            neg_tuple: tuple[str, str, str, bool, bool] | None = None
            if max_st >= 1:
                for _ in range(24):
                    st = rng.randint(0, max_st)
                    cand = sub_seq[st : st + lp]
                    if _il_key(cand) in obs_il:
                        continue
                    if split == "train" and is_protected(cand):
                        continue
                    c_sn = sub_seq[max(0, st - flank_len) : st]
                    c_sc = sub_seq[st + lp : min(len(sub_seq), st + lp + flank_len)]
                    neg_tuple = (cand, c_sn, c_sc, st == 0, (st + lp) == len(sub_seq))
                    break
            if neg_tuple is None:
                stats["skipped_no_same_substrate_neg"] += 1
                continue

            ctx_pos, am_pos, meta_pos = _build_bio_context_and_method(
                rep_row,
                dataset_id=did,
                enzyme=enz,
                source_n=sn,
                source_c=sc,
                n_terminus=nt,
                c_terminus=ct,
                delivery="protein",
            )
            prov_pos: dict[str, Any] = {
                "substrate_hash": sub_hash,
                "enzyme": enz,
                "cut_boundary": "both",
                **meta_pos,
            }
            if lys:
                ly_mean = float(sum(lys) / len(lys))
                prov_pos["yield_z"] = float(max(-4.0, min(4.0, (ly_mean - soh_mu) / soh_sd)))
                prov_pos["log10_peak_area"] = ly_mean
            obs_list.append(
                Observation(
                    observation_id=f"w10q1:{did}:{enz}:{sub_hash}:pos:{j}",
                    endpoint="digest_observation",
                    source=did,
                    peptide=pep,
                    mhc=(),
                    context=ctx_pos,
                    assay_method=am_pos,
                    split=split,
                    value=1.0,
                    unit="binary",
                    provenance=prov_pos,
                )
            )
            n_pep, n_sn, n_sc, n_nt, n_ct = neg_tuple
            ctx_neg, am_neg, meta_neg = _build_bio_context_and_method(
                rep_row,
                dataset_id=did,
                enzyme=enz,
                source_n=n_sn,
                source_c=n_sc,
                n_terminus=n_nt,
                c_terminus=n_ct,
                delivery="protein",
            )
            obs_list.append(
                Observation(
                    observation_id=f"w10q1:{did}:{enz}:{sub_hash}:neg:{j}",
                    endpoint="digest_observation",
                    source=did,
                    peptide=n_pep,
                    mhc=(),
                    context=ctx_neg,
                    assay_method=am_neg,
                    split=split,
                    value=0.0,
                    unit="binary",
                    provenance={
                        "substrate_hash": sub_hash,
                        "enzyme": enz,
                        "cut_boundary": "both",
                        **meta_neg,
                    },
                )
            )
            by_ds_split[f"{did}__{enz}__{split}"] += 2

    # Peters 2003 continuous TAP IC50 AND DeepTAP binary TAP transport.
    # Deduplicate each endpoint independently so DeepTAP's binary labels NEVER swallow
    # Peters 2003's continuous quantitative TAP IC50 supervision!
    seen_tap_ic50: set[str] = set()
    sub_peters = pa_df[
        (pa_df["dataset_id"] == "peters_2003_tap_affinity")
        & (pa_df["eligibility_status"] == "admitted")
    ]
    peters_rows: list[tuple[str, float, str, str, Any]] = []
    for row in sub_peters.itertuples(index=False):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        qv = _finite_float(getattr(row, "quant_value", None))
        if pep is None or qv is None or qv <= 0.0:
            continue
        il = _il_key(pep)
        if il in seen_tap_ic50:
            continue
        split = _protein_split(f"tap:{il}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_peters_tap"] += 1
            continue
        seen_tap_ic50.add(il)
        q_raw = _clean_str_field(getattr(row, "measurement_inequality", None)) or "="
        qual = q_raw if q_raw in ("=", "<", "<=", ">", ">=") else "="
        peters_rows.append((pep, float(qv), qual, split, row))

    p_train_v = [-math.log10(qv) for _p, qv, _q, s, _r in peters_rows if s == "train"]
    p_mu = float(np.mean(p_train_v)) if p_train_v else -3.5
    p_sd = float(np.std(p_train_v)) if len(p_train_v) > 2 else 1.0
    for j, (pep, ic50_nm, qual, split, rep_row) in enumerate(peters_rows):
        neg_log_ic50 = -math.log10(ic50_nm)
        ctx_pt, am_pt, meta_pt = _build_bio_context_and_method(
            rep_row,
            dataset_id="peters_2003_tap_affinity",
            enzyme="tap",
            delivery="peptide",
        )
        obs_list.append(
            Observation(
                observation_id=f"w10q1:peters_tap:{j}",
                endpoint="tap_ic50",
                source="peters_2003_tap_affinity",
                peptide=pep,
                mhc=(),
                context=ctx_pt,
                assay_method=am_pt,
                split=split,
                value=float(ic50_nm),
                unit="nM",
                qualifier=qual,
                provenance={
                    "assay": "tap_ic50_continuous",
                    "enzyme": "tap",
                    "ic50_nm": ic50_nm,
                    "yield_z": float(max(-4.0, min(4.0, (neg_log_ic50 - p_mu) / max(p_sd, 1e-4)))),
                    **meta_pt,
                },
            )
        )
        by_ds_split[f"peters_2003_tap_affinity__{split}"] += 1

    seen_tap_bin: set[str] = set()
    sub_tap = pa_df[
        (pa_df["dataset_id"] == "deeptap_2023_tap_classification")
        & (pa_df["eligibility_status"] == "admitted")
    ]
    for j, row in enumerate(sub_tap.itertuples(index=False)):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        if pep is None or _il_key(pep) in seen_tap_bin:
            continue
        qv = _finite_float(getattr(row, "quant_value", None))
        if qv is None or qv not in (0.0, 1.0):
            continue
        split = _protein_split(f"tap:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_tap"] += 1
            continue
        seen_tap_bin.add(_il_key(pep))
        ctx_dt, am_dt, meta_dt = _build_bio_context_and_method(
            row,
            dataset_id="deeptap_2023_tap_classification",
            enzyme="tap",
            delivery="peptide",
        )
        obs_list.append(
            Observation(
                observation_id=f"w10q1:deeptap:{j}",
                endpoint="tap_transport",
                source="deeptap_2023_tap_classification",
                peptide=pep,
                mhc=(),
                context=ctx_dt,
                assay_method=am_dt,
                split=split,
                value=float(qv),
                unit="binary",
                provenance={"assay": "tap_transport_binary", "enzyme": "tap", **meta_dt},
            )
        )
        by_ds_split[f"deeptap_2023_tap_classification__{split}"] += 1

    # Maben 2021 ERAP1 kinetics (continuous trimming rate / % trimmed!)
    sub_erap = pa_df[
        (pa_df["dataset_id"] == "maben_2021_erap1_kinetics")
        & (pa_df["eligibility_status"] == "admitted")
    ]
    erap_grouped: dict[tuple[str, str, str], tuple[list[float], Any]] = {}
    for row in sub_erap.itertuples(index=False):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        ep = str(getattr(row, "endpoint", "") or "")
        qv = _finite_float(getattr(row, "quant_value", None))
        if pep is None or qv is None:
            continue
        pre = _clean_aa(getattr(row, "precursor_sequence", None), min_len=5, max_len=60) or ""
        sn = pre[: pre.find(pep)][-flank_len:] if (pre and pep in pre) else ""
        val = math.log10(max(qv, 1e-4)) if ep == "erap_trimming_rate" else (qv / 100.0)
        ekey = (ep, pep, sn)
        if ekey not in erap_grouped:
            erap_grouped[ekey] = ([val], row)
        else:
            erap_grouped[ekey][0].append(val)
    for ep_k in ("erap_trimming_rate", "erap_time_course"):
        items = [
            (pep, sn, float(sum(vs) / len(vs)), rep_r)
            for (e, pep, sn), (vs, rep_r) in erap_grouped.items()
            if e == ep_k
        ]
        if not items:
            continue
        tr_vals = [
            v
            for pep, _sn, v, _rr in items
            if _protein_split(f"erap:{_il_key(pep)}") == "train" and not is_protected(pep)
        ]
        mu = float(np.mean(tr_vals)) if tr_vals else float(np.mean([v for _, _, v, _ in items]))
        sd = float(np.std(tr_vals)) if len(tr_vals) > 2 else 1.0
        sd = sd if (math.isfinite(sd) and sd > 1e-4) else 1.0
        for j, (pep, sn, v, rep_row) in enumerate(sorted(items, key=lambda x: (x[0], x[1]))):
            split = _protein_split(f"erap:{_il_key(pep)}")
            if split == "train" and is_protected(pep):
                stats["dropped_protected_erap"] += 1
                continue
            z_v = float(max(-4.0, min(4.0, (v - mu) / sd)))
            ctx_er, am_er, meta_er = _build_bio_context_and_method(
                rep_row,
                dataset_id="maben_2021_erap1_kinetics",
                enzyme="erap1",
                source_n=sn or None,
                delivery="peptide",
            )
            obs_list.append(
                Observation(
                    observation_id=f"w10q1:maben_erap1:{ep_k}:{j}",
                    endpoint="digest_observation",
                    source="maben_2021_erap1_kinetics",
                    peptide=pep,
                    mhc=(),
                    context=ctx_er,
                    assay_method=am_er,
                    split=split,
                    value=1.0 if z_v > 0.0 else 0.0,
                    unit="binary",
                    provenance={
                        "assay": ep_k,
                        "enzyme": "erap1",
                        "cut_boundary": "n_term",
                        "yield_z": z_v,
                        **meta_er,
                    },
                )
            )
            by_ds_split[f"maben_2021_erap1_kinetics__{ep_k}__{split}"] += 1

    # MEROPS 2022 endolysosomal protease cleavage sites mapped to human Ensembl proteins
    if proteome_parquet is not None and proteome_parquet.is_file():
        sub_m = pa_df[
            (pa_df["dataset_id"] == "merops_2022_endolysosomal_proteases")
            & (pa_df["eligibility_status"] == "admitted")
        ]
        merops_raw: list[tuple[str, str, str, Any]] = []
        windows_needed: set[str] = set()
        for row in sub_m.itertuples(index=False):
            org_low = (
                _clean_str_field(getattr(row, "processing_species", None))
                or _clean_str_field(getattr(row, "organism_name", None))
            ).lower()
            if any(h in org_low for h in ("gallus", "chicken", "canis", "dog")):
                stats["skipped_merops_holdout_species"] += 1
                continue
            nf = _clean_aa(getattr(row, "n_flank_15", None), min_len=4, max_len=15)
            cf = _clean_aa(getattr(row, "c_flank_15", None), min_len=4, max_len=15)
            if nf is None or cf is None:
                stats["skipped_merops_short_window"] += 1
                continue
            win = nf[-4:] + cf[:4]
            iso = str(getattr(row, "enzyme_isoform", "") or "")
            enz = _map_cleavage_enzyme("merops_2022_endolysosomal_proteases", iso)
            merops_raw.append((enz, iso, win, row))
            windows_needed.add(win)

        if windows_needed:
            by_p = _load_proteome_seqs(proteome_parquet)
            _, human_seqs, _ = _pick_proteome(by_p, "Homo sapiens")
            win_to_site: dict[str, tuple[str, int]] = {}
            for seq in human_seqs:
                if len(seq) < 30:
                    continue
                for i in range(len(seq) - 7):
                    w8 = seq[i : i + 8]
                    if w8 in windows_needed and w8 not in win_to_site:
                        win_to_site[w8] = (seq, i + 4)
                if len(win_to_site) == len(windows_needed):
                    break

            seen_merops: set[tuple[str, str, int]] = set()
            for j, (enz, iso, win, rep_row) in enumerate(merops_raw):
                site = win_to_site.get(win)
                if site is None:
                    stats["skipped_merops_unmapped"] += 1
                    continue
                seq, cut_pos = site
                sub_hash = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:10]
                if (enz, sub_hash, cut_pos) in seen_merops:
                    continue
                seen_merops.add((enz, sub_hash, cut_pos))
                split = _protein_split(seq)
                lp = rng.randint(12, 18)
                if cut_pos >= lp and (len(seq) - cut_pos) >= 4:
                    p_start = cut_pos - lp
                    p_end = cut_pos
                    cut_side = "c_term"
                elif (len(seq) - cut_pos) >= lp and cut_pos >= 4:
                    p_start = cut_pos
                    p_end = cut_pos + lp
                    cut_side = "n_term"
                else:
                    continue
                pep = seq[p_start:p_end]
                if split == "train" and is_protected(pep):
                    stats["dropped_protected_merops"] += 1
                    continue
                sn = seq[max(0, p_start - flank_len) : p_start]
                sc = seq[p_end : min(len(seq), p_end + flank_len)]
                neg_t: tuple[str, str, str, bool, bool] | None = None
                max_st = len(seq) - lp
                for _ in range(24):
                    st = rng.randint(0, max_st)
                    if abs(st - p_start) <= 3 or abs((st + lp) - p_end) <= 3:
                        continue
                    cand = seq[st : st + lp]
                    if split == "train" and is_protected(cand):
                        continue
                    neg_t = (
                        cand,
                        seq[max(0, st - flank_len) : st],
                        seq[st + lp : min(len(seq), st + lp + flank_len)],
                        st == 0,
                        (st + lp) == len(seq),
                    )
                    break
                if neg_t is None:
                    continue
                ctx_mp, am_mp, meta_mp = _build_bio_context_and_method(
                    rep_row,
                    dataset_id="merops_2022_endolysosomal_proteases",
                    enzyme=enz,
                    source_n=sn,
                    source_c=sc,
                    n_terminus=(p_start == 0),
                    c_terminus=(p_end == len(seq)),
                    delivery="protein",
                    antigen_species_override="Homo sapiens",
                )
                obs_list.append(
                    Observation(
                        observation_id=f"w10q1:merops:{enz}:{sub_hash}:pos:{j}",
                        endpoint="digest_observation",
                        source="merops_2022_endolysosomal_proteases",
                        peptide=pep,
                        mhc=(),
                        context=ctx_mp,
                        assay_method=am_mp,
                        split=split,
                        value=1.0,
                        unit="binary",
                        provenance={
                            "substrate_hash": sub_hash,
                            "enzyme": enz,
                            "isoform": iso,
                            "cut_boundary": cut_side,
                            **meta_mp,
                        },
                    )
                )
                n_pep, n_sn, n_sc, n_nt, n_ct = neg_t
                ctx_mn, am_mn, meta_mn = _build_bio_context_and_method(
                    rep_row,
                    dataset_id="merops_2022_endolysosomal_proteases",
                    enzyme=enz,
                    source_n=n_sn,
                    source_c=n_sc,
                    n_terminus=n_nt,
                    c_terminus=n_ct,
                    delivery="protein",
                    antigen_species_override="Homo sapiens",
                )
                obs_list.append(
                    Observation(
                        observation_id=f"w10q1:merops:{enz}:{sub_hash}:neg:{j}",
                        endpoint="digest_observation",
                        source="merops_2022_endolysosomal_proteases",
                        peptide=n_pep,
                        mhc=(),
                        context=ctx_mn,
                        assay_method=am_mn,
                        split=split,
                        value=0.0,
                        unit="binary",
                        provenance={
                            "substrate_hash": sub_hash,
                            "enzyme": enz,
                            "isoform": iso,
                            "cut_boundary": cut_side,
                            **meta_mn,
                        },
                    )
                )
                by_ds_split[f"merops_2022_endolysosomal_proteases__{enz}__{split}"] += 2

    return _write_shard(
        out_parquet,
        obs_list,
        {
            "by_dataset_split": dict(sorted(by_ds_split.items())),
            "soh2024_log10_area_norm": {"mean": soh_mu, "std": soh_sd},
            "stats": dict(sorted(stats.items())),
            "protected_meta": prot_meta,
        },
    )


def build_wave10_q4_ms1_detect(
    out_parquet: Path,
    pa_df: Any,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build pure assay-isolated synthetic non-tryptic MS1 detectability Parquet (Q4)."""
    pa_df = normalize_v12_processing_df(pa_df)
    sub = pa_df[pa_df["dataset_id"] == "proteometools_ms1"]
    stats: Counter[str] = Counter()
    pos_map: dict[str, list[float]] = defaultdict(list)
    neg_set: set[str] = set()

    for row in sub.itertuples(index=False):
        elig = str(getattr(row, "eligibility_status", "") or "")
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        if pep is None:
            stats["skipped_invalid"] += 1
            continue
        if elig == "admitted":
            qv = _finite_float(getattr(row, "quant_value", None))
            if qv is not None and qv > 0.0:
                pos_map[pep].append(math.log10(qv))
        elif elig == "planned_unobserved_synthesis_or_ms":
            neg_set.add(pep)

    pos_il = {_il_key(p) for p in pos_map}
    clean_negs = sorted(p for p in neg_set if _il_key(p) not in pos_il)

    train_vals = [
        float(sum(vs) / len(vs))
        for pep, vs in pos_map.items()
        if _protein_split(f"ms1:{_il_key(pep)}") == "train" and not is_protected(pep)
    ]
    mu = float(np.mean(train_vals)) if train_vals else 8.2
    sd = float(np.std(train_vals)) if len(train_vals) > 2 else 0.7
    sd = sd if (math.isfinite(sd) and sd > 1e-4) else 1.0

    ms_ctx = Context(
        species={"antigen": "synthetic_library"},
        processing_pathways={
            "cytosolic_proteasome": ContextAssertion("absent"),
            "tap_transport": ContextAssertion("absent"),
            "erap_trimming": ContextAssertion("absent"),
        },
        delivery="peptide",
        ms_assay={
            "acquisition_scheme": "dda",
            "analyzer_family": "orbitrap_high_res",
            "ion_mobility": "none",
            "labeling_chemistry": "label_free",
            "fragmentation_mode": "hcd",
            "prep_protocol": "synthetic_assay",
        },
    )
    ms_method = AssayMethod(
        preparation="purified",
        mechanism="direct",
        detector="unknown",
        review_status="database_curated",
    )
    obs_list: list[Observation] = []
    by_split: Counter[str] = Counter()

    for j, (pep, vs) in enumerate(sorted(pos_map.items())):
        split = _protein_split(f"ms1:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_pos"] += 1
            continue
        ly = float(sum(vs) / len(vs))
        z_v = float(max(-4.0, min(4.0, (ly - mu) / sd)))
        obs_list.append(
            Observation(
                observation_id=f"w10q4:proteometools_ms1:pos:{j}",
                endpoint="ms_response",
                source="proteometools_ms1",
                peptide=pep,
                mhc=(),
                context=ms_ctx,
                assay_method=ms_method,
                split=split,
                value=1.0,
                unit="binary",
                provenance={
                    "dataset_id": "proteometools_ms1",
                    "log10_ms1_intensity": ly,
                    "ms1_intensity_z": z_v,
                },
            )
        )
        by_split[f"pos__{split}"] += 1

    for j, pep in enumerate(clean_negs):
        split = _protein_split(f"ms1:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_neg"] += 1
            continue
        obs_list.append(
            Observation(
                observation_id=f"w10q4:proteometools_ms1:neg:{j}",
                endpoint="ms_response",
                source="proteometools_ms1",
                peptide=pep,
                mhc=(),
                context=ms_ctx,
                assay_method=ms_method,
                split=split,
                value=0.0,
                unit="binary",
                provenance={
                    "dataset_id": "proteometools_ms1",
                    "planned_unobserved": True,
                },
            )
        )
        by_split[f"neg__{split}"] += 1

    return _write_shard(
        out_parquet,
        obs_list,
        {
            "by_split": dict(sorted(by_split.items())),
            "log10_ms1_norm": {"mean": mu, "std": sd},
            "stats": dict(sorted(stats.items())),
            "protected_meta": prot_meta,
        },
    )


_UNAMBIGUOUS_KIR_RE = re.compile(
    r"^(?P<gene>kir(?:2dl[123]|2ds[12]|3dl1|3ds1))(?:_(?:wt|(?P<mut>[a-z]\d+[a-z])))?$"
)


def _resolve_nk_receptor_alias(row: Any) -> tuple[str | None, str | None]:
    """Map an NK/KIR assay row to an exact gene-specific receptor alias or explicit skip reason.

    Implements pirl-unc/presto#221:
      - Exact NKG2A/NKG2C heterodimer labels pass cleanly.
      - HLA-C KIR assays use gene-specific ``perturbation_target`` labels (``KIR2DL2``,
        ``KIR2DL3``, ``KIR2DS2`` and verified single-point mutants) resolved via ``mhcseqs``
        — never mapping generic ``"kir"`` to ``KIR3DS1``.
      - Multi-receptor NK panels (``2DL2+2DS2+2DL3-``, etc.), conflicting ``KIR3DL3`` labels
        (tracked by ``pirl-unc/hitlist#1264``), and unresolved receptor sequences are
        explicitly separated and reported in ``stats``.
    """
    rec_fam = str(getattr(row, "effector_receptor_family", "") or "").strip().lower()
    if rec_fam in ("nkg2a_cd94", "nkg2c_cd94"):
        return rec_fam, None
    if rec_fam != "kir":
        return None, "skipped_invalid_receptor_family"

    pt = str(getattr(row, "perturbation_target", "") or "").strip()
    if not pt:
        return None, "skipped_ambiguous_generic_kir"
    if "+" in pt or "-" in pt:
        return None, "skipped_ambiguous_multi_receptor"
    pt_low = pt.lower()
    if pt_low.startswith("kir3dl3"):
        return None, "skipped_conflicting_receptor_label_kir3dl3"
    m = _UNAMBIGUOUS_KIR_RE.match(pt_low)
    if not m:
        return None, f"skipped_ambiguous_receptor_label:{pt_low}"
    gene = m.group("gene")
    mut = m.group("mut")
    alias = f"{gene}_{mut}" if mut else gene
    try:
        resolve_receptor(alias, species="human")
    except ValueError:
        return None, f"skipped_unresolved_receptor_seq:{alias}"
    return alias, None


def build_wave10_q5_nk_receptors(
    out_parquet: Path,
    pa_df: Any,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
    mhc_cache: dict[str, tuple[MHCInput, ...] | None],
) -> dict[str, Any]:
    """Build sequence-conditioned pMHC x innate NK/KIR receptor Parquet (Q5)."""
    pa_df = normalize_v12_processing_df(pa_df)
    nk_datasets = (
        "huisman_2023_hlae_nkg2x",
        "lin_2023_hlae_sp_nkg2",
        "sim_2021_kir2dl2_3_hlac",
        "murakoshi_2025_kir2dl2_hlac12",
    )
    sub = pa_df[
        (pa_df["dataset_id"].isin(nk_datasets)) & (pa_df["eligibility_status"] == "admitted")
    ]
    stats: Counter[str] = Counter()
    grouped: dict[tuple[str, str, str, str], tuple[list[float], Any]] = {}

    for row in sub.itertuples(index=False):
        did = str(row.dataset_id)
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        al_str = str(getattr(row, "mhc_allele_set", "") or "").strip()
        qv = _finite_float(getattr(row, "quant_value", None))
        rec, skip_reason = _resolve_nk_receptor_alias(row)
        if skip_reason is not None or rec is None:
            stats[skip_reason or "skipped_invalid"] += 1
            continue
        if pep is None or not al_str or qv is None:
            stats["skipped_invalid"] += 1
            continue
        if _resolve_mhc_cached(al_str, mhc_cache) is None:
            stats["skipped_unresolved_mhc"] += 1
            continue
        if did == "huisman_2023_hlae_nkg2x":
            val = math.log10(max(qv, 0.0) + 1.0)
        elif did == "lin_2023_hlae_sp_nkg2":
            val = max(qv, 0.0) / 100.0
        else:
            val = float(qv)
        gkey = (did, al_str, rec, pep)
        if gkey not in grouped:
            grouped[gkey] = ([val], row)
        else:
            grouped[gkey][0].append(val)

    # Train-only z-scoring per dataset_id (NOT per receptor!) so cross-receptor affinity
    # ordering (e.g. NKG2A vs NKG2C on the same MFI scale) is preserved cleanly!
    tr_by_ds: dict[str, list[float]] = defaultdict(list)
    for (did, _al, _rec, pep), (vs, _rep_r) in grouped.items():
        if _protein_split(f"nk:{_il_key(pep)}") == "train" and not is_protected(pep):
            tr_by_ds[did].append(float(sum(vs) / len(vs)))
    ds_norm: dict[str, tuple[float, float]] = {}
    for k, vl in tr_by_ds.items():
        mu = float(np.mean(vl))
        sd = float(np.std(vl))
        ds_norm[k] = (mu, sd if (math.isfinite(sd) and sd > 1e-4) else 1.0)

    obs_list: list[Observation] = []
    by_dr_split: Counter[str] = Counter()

    for idx, ((did, al_str, rec, pep), (vs, rep_row)) in enumerate(sorted(grouped.items())):
        if did not in ds_norm:
            continue
        split = _protein_split(f"nk:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_train"] += 1
            continue
        mhc = _resolve_mhc_cached(al_str, mhc_cache)
        if mhc is None:
            continue
        mu, sd = ds_norm[did]
        raw_m = float(sum(vs) / len(vs))
        z_v = float(max(-4.0, min(4.0, (raw_m - mu) / sd)))
        qdom = QuantitativeDomain(
            quantity="nk_receptor_binding_z",
            unit="z_score",
            transform="identity",
            normalization=f"train_zscore:{did}",
            reference=did,
        )
        prep_p = _clean_str_field(getattr(rep_row, "prep_protocol", None)).lower()
        if "endogenous" in prep_p or "transfect" in prep_p:
            nk_deliv = "endogenous"
        elif "puls" in prep_p:
            nk_deliv = "peptide"
        else:
            nk_deliv = "preformed_pmhc"
        ctx_nk, am_nk, meta_nk = _build_bio_context_and_method(
            rep_row,
            dataset_id=did,
            delivery=nk_deliv,
            coreceptor="neither",
            mhc_species_fallback=(mhc[0].species1 if mhc and mhc[0].species1 else None),
        )
        obs_list.append(
            Observation(
                observation_id=f"w10q5:{did}:{rec}:{idx}",
                endpoint=f"pmhc_quantity:nk_{rec}",
                source=did,
                peptide=pep,
                mhc=mhc,
                context=ctx_nk,
                assay_method=am_nk,
                split=split,
                value=z_v,
                unit="z_score",
                qualifier="=",
                quantity_contract=qdom,
                provenance={
                    "dataset_id": did,
                    "receptor": rec,
                    "nk_receptor_assay": True,
                    "raw_value": raw_m,
                    **meta_nk,
                },
            )
        )
        by_dr_split[f"{did}__{rec}__{split}"] += 1

    return _write_shard(
        out_parquet,
        obs_list,
        {
            "by_dataset_receptor_split": dict(sorted(by_dr_split.items())),
            "normalization_train_only": {
                d: {"mean": m, "std": s} for d, (m, s) in sorted(ds_norm.items())
            },
            "stats": dict(sorted(stats.items())),
            "protected_meta": prot_meta,
        },
    )


def build_wave10_q3_quant_abundance(
    out_parquet: Path,
    qm_df: Any,
    pa_df: Any,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
    mhc_cache: dict[str, tuple[MHCInput, ...] | None],
) -> dict[str, Any]:
    """Build calibrated quantitative surface abundance + HLA-DQ/HLA-G Parquet (Q3)."""
    qm_df = normalize_v12_quant_ms_df(qm_df)
    pa_df = normalize_v12_processing_df(pa_df)
    stats: Counter[str] = Counter()
    # Group by (dataset_id, allele_str, peptide) -> (list[log10_val], rep_row)
    grouped: dict[tuple[str, str, str], tuple[list[float], Any]] = {}

    qm_datasets = ("bergseng_2015_dq", "pollock_2021_tomahaq", "wu_2019_lc_mrm")
    sub_q = qm_df[
        (qm_df["dataset_id"].isin(qm_datasets)) & (qm_df["eligibility_status"] == "admitted")
    ]
    for row in sub_q.itertuples(index=False):
        did = str(row.dataset_id)
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        al_str = str(getattr(row, "mhc_allele_set", "") or "").strip()
        qv = _finite_float(getattr(row, "quantitative_value", None))
        if pep is None or not al_str or qv is None or qv <= 0.0:
            stats["skipped_invalid_qm"] += 1
            continue
        if _resolve_mhc_cached(al_str, mhc_cache) is None:
            stats["skipped_unresolved_mhc"] += 1
            continue
        gkey = (did, al_str, pep)
        if gkey not in grouped:
            grouped[gkey] = ([math.log10(qv)], row)
        else:
            grouped[gkey][0].append(math.log10(qv))

    # Train-only z-scoring per dataset
    tr_by_ds: dict[str, list[float]] = defaultdict(list)
    for (did, _al, pep), (vs, _rep_r) in grouped.items():
        if _protein_split(f"q3ab:{_il_key(pep)}") == "train" and not is_protected(pep):
            tr_by_ds[did].append(float(sum(vs) / len(vs)))
    ds_norm: dict[str, tuple[float, float]] = {}
    for did, vl in tr_by_ds.items():
        mu = float(np.mean(vl))
        sd = float(np.std(vl))
        ds_norm[did] = (mu, sd if (math.isfinite(sd) and sd > 1e-4) else 1.0)

    obs_list: list[Observation] = []
    by_ds_split: Counter[str] = Counter()

    for idx, ((did, al_str, pep), (vs, rep_row)) in enumerate(sorted(grouped.items())):
        if did != "wu_2019_lc_mrm" and did not in ds_norm:
            continue
        split = _protein_split(f"q3ab:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_train"] += 1
            continue
        mhc = _resolve_mhc_cached(al_str, mhc_cache)
        if mhc is None:
            continue
        mu, sd = ds_norm.get(did, (0.0, 1.0))
        raw_m = float(sum(vs) / len(vs))
        cell_t = _clean_str_field(getattr(rep_row, "cell_line_name", None)) or _clean_str_field(
            getattr(rep_row, "source_tissue", None)
        )
        ms_a = _build_qm_ms_assay(rep_row, dataset_id=did)
        ctx_q3, _am_q3, meta_q3 = _build_bio_context_and_method(
            rep_row,
            dataset_id=did,
            delivery="endogenous",
            cell_type=cell_t or None,
            ms_assay=ms_a,
            mhc_species_fallback=(mhc[0].species1 if mhc and mhc[0].species1 else None),
            include_assay_method=False,
        )
        if did == "wu_2019_lc_mrm":
            # Preserve true calibrated physical copies/cell (never erase with z-scoring!)
            qdom = QuantitativeDomain(
                quantity="surface_copies_per_cell_log10",
                unit="log10_copies_per_cell",
                transform="identity",
                normalization="none",
                reference=did,
            )
            obs_list.append(
                Observation(
                    observation_id=f"w10q3:{did}:{idx}",
                    endpoint="cellular_quantity:copies_per_cell",
                    source=did,
                    peptide=pep,
                    mhc=mhc,
                    context=ctx_q3,
                    split=split,
                    value=raw_m,
                    unit="log10_copies_per_cell",
                    qualifier="=",
                    quantity_contract=qdom,
                    provenance={
                        "dataset_id": did,
                        "quant_abundance": True,
                        "log10_raw": raw_m,
                        "n_replicates": len(vs),
                        **meta_q3,
                    },
                )
            )
        else:
            z_v = float(max(-4.0, min(4.0, (raw_m - mu) / sd)))
            qdom = QuantitativeDomain(
                quantity="surface_abundance_log10_z",
                unit="z_score",
                transform="identity",
                normalization=f"train_zscore:{did}",
                reference=did,
            )
            obs_list.append(
                Observation(
                    observation_id=f"w10q3:{did}:{idx}",
                    endpoint=f"elution_quantity:{did}",
                    source=did,
                    peptide=pep,
                    mhc=mhc,
                    context=ctx_q3,
                    split=split,
                    value=z_v,
                    unit="z_score",
                    qualifier="=",
                    quantity_contract=qdom,
                    provenance={
                        "dataset_id": did,
                        "quant_abundance": True,
                        "log10_raw": raw_m,
                        "n_replicates": len(vs),
                        **meta_q3,
                    },
                )
            )
        by_ds_split[f"{did}__{split}"] += 1

    # Add Morales 2025 HLA-G / HLA-E positive capture & RMA-S stabilization observations
    sub_hlag = pa_df[
        (pa_df["dataset_id"] == "morales_2025_hlag_hcmv")
        & (pa_df["eligibility_status"] == "admitted")
    ]
    seen_hlag: set[tuple[str, str, str]] = set()
    for j, row in enumerate(sub_hlag.itertuples(index=False)):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        al_str = str(getattr(row, "mhc_allele_set", "") or "").strip()
        prep_p = _clean_str_field(getattr(row, "prep_protocol", None)).lower()
        is_pulsed = ("puls" in prep_p) or (
            "synthetic" in _clean_str_field(getattr(row, "extraction_method", None)).lower()
        )
        h_deliv = "peptide" if is_pulsed else "endogenous"
        if pep is None or not al_str or (al_str, pep, h_deliv) in seen_hlag:
            continue
        mhc = _resolve_mhc_cached(al_str, mhc_cache)
        if mhc is None:
            continue
        split = _protein_split(f"hlag:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_hlag"] += 1
            continue
        seen_hlag.add((al_str, pep, h_deliv))
        ms_a_h = {} if is_pulsed else _build_qm_ms_assay(row, dataset_id="morales_2025_hlag_hcmv")
        ctx_h, am_h, meta_h = _build_bio_context_and_method(
            row,
            dataset_id="morales_2025_hlag_hcmv",
            delivery=h_deliv,
            ms_assay=ms_a_h,
            mhc_species_fallback=(mhc[0].species1 if mhc and mhc[0].species1 else None),
        )
        obs_list.append(
            Observation(
                observation_id=f"w10q3:morales_hlag:{j}",
                endpoint="elution_observation",
                source="morales_2025_hlag_hcmv",
                peptide=pep,
                mhc=mhc,
                context=ctx_h,
                assay_method=am_h,
                split=split,
                value=1.0,
                unit="binary",
                provenance={
                    "dataset_id": "morales_2025_hlag_hcmv",
                    "non_classical_mhc": True,
                    **meta_h,
                },
            )
        )
        by_ds_split[f"morales_2025_hlag_hcmv__{split}"] += 1

    return _write_shard(
        out_parquet,
        obs_list,
        {
            "by_dataset_split": dict(sorted(by_ds_split.items())),
            "normalization_train_only": {
                k: {"mean": m, "std": s} for k, (m, s) in sorted(ds_norm.items())
            },
            "stats": dict(sorted(stats.items())),
            "protected_meta": prot_meta,
        },
    )


def main() -> None:
    import importlib

    hitlist: Any = importlib.import_module("hitlist")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/2026-12-13_wave10-holistic-hitlist"),
    )
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("artifacts/2026-12-06_full-hitlist281-maxdata-parquet"),
    )
    ap.add_argument(
        "--embargo-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--panels-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--split-v2-dir",
        type=Path,
        default=Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    is_prot, prot_meta = _load_protected_checker(
        args.embargo_dir, args.panels_dir, args.split_v2_dir
    )
    pa_df = hitlist.load_processing_assays()
    qm_df = hitlist.load_quantitative_ms()
    mhc_cache: dict[str, tuple[MHCInput, ...] | None] = {}

    summary = {
        "hitlist_version": getattr(hitlist, "__version__", "unknown"),
        "yeast_continuous": build_wave10_yeast_continuous(
            args.out_dir / "wave10_yeast_continuous.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta,
            mhc_cache=mhc_cache,
        ),
        "q1_processing_full": build_wave10_q1_processing_full(
            args.out_dir / "wave10_q1_processing_full.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta,
            proteome_parquet=args.corpus_dir / "host_protein_sequences.parquet",
            seed=args.seed,
        ),
        "q4_ms1_detect": build_wave10_q4_ms1_detect(
            args.out_dir / "wave10_q4_ms1_detect.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta,
        ),
        "q5_nk_receptors": build_wave10_q5_nk_receptors(
            args.out_dir / "wave10_q5_nk_receptors.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta,
            mhc_cache=mhc_cache,
        ),
        "q3_quant_abundance": build_wave10_q3_quant_abundance(
            args.out_dir / "wave10_q3_quant_abundance.parquet",
            qm_df,
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta,
            mhc_cache=mhc_cache,
        ),
    }
    (args.out_dir / "wave10_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: (v.get("n_rows") if isinstance(v, dict) else v) for k, v in summary.items()},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
