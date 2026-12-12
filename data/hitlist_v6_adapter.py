"""Unified Hitlist 2.116.0 multi-modality adapter for Presto v6.

Maps every Hitlist 2.116.0 evidence modality cleanly onto Presto's minimal 4-block
typed ``Observation`` contract (zero runtime ``provenance`` parsing, required 4-domain
MHC ectodomains via ``resolve_mhc`` whenever MHC alleles are present):

  - **Q4 (`ms_response`):** ``proteometools_ms1`` (`PXD021013` synthetic non-tryptic
    LC-MS1 pools — zero MHC or cellular processing confound!) & bulk proteomics
    (`bulk_ms_peptide`, `canine_bulk`).
  - **Q1 (`digest_observation` / `proteasome_observation`):** ``soh2024_digestion``
    (purified 20S constitutive & immunoproteasome time-courses), ``MAPP``
    (`goldberg_2025_mapp`, `wolf_levy_2018_mapp` ± epoxomicin/cytokines),
    ``intact_degradomics`` (`PXD058121`), and ``nanaware_2024_lymph_dc``.
  - **Q0/Q2/Q3 (`elution_observation` / `mhc_binding`):** multi-species human, mouse,
    macaque, cattle, pig, chicken, and ``canine_ligands`` (DLA) with full 4-domain
    ``(groove1, groove2, stalk1, stalk2)`` stalks.
  - **Q5 (`tcell_response`):** offline-curated ``tcell_functional_peptide`` &
    ``tcell_multimer_peptide`` with typed ``delivery``, ``in_vivo_exposure``,
    ``apc_context``, and proteome flanks populated upfront.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from .curate_tcell_context import curate_tcell_observation
from .ectodomain import resolve_mhc
from .modular import Context, ContextAssertion, Exposure, MHCInput, Observation
from .tcell_assay import TCellTrack

_CANONICAL_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def _valid_peptide(seq: Any, *, min_len: int = 5, max_len: int = 50) -> str | None:
    if not isinstance(seq, str):
        return None
    s = seq.strip().upper()
    if not (min_len <= len(s) <= max_len):
        return None
    if not _CANONICAL_AA_RE.match(s):
        return None
    return s


def adapt_proteometools_ms1_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    split: str = "train",
    source: str = "proteometools_ms1_pxd021013",
) -> list[Observation]:
    """Convert Hitlist ``proteometools_ms1`` (`PXD021013`) records to Q4 ``ms_response`` rows.

    Because these are chemically synthesized non-tryptic peptide pools injected directly onto
    LC-MS/MS, ``mhc=()`` cleanly isolates Q4 peptide detectability with ZERO MHC/processing bias.
    """
    out: list[Observation] = []
    for idx, rec in enumerate(records):
        pep = _valid_peptide(rec.get("peptide") or rec.get("sequence"))
        if pep is None:
            continue
        detected = rec.get("detected")
        if detected is None:
            intensity = rec.get("ms1_intensity") or rec.get("intensity")
            detected = 1 if (intensity is not None and float(intensity) > 0.0) else 0
        ms_assay = {
            "alkylation_state": str(rec.get("alkylation_state") or "alkylated"),
            "labeling_chemistry": str(rec.get("labeling_chemistry") or "label_free"),
            "fragmentation_mode": str(rec.get("fragmentation_mode") or "hcd"),
            "acquisition_mode": str(rec.get("acquisition_mode") or "dda_orbitrap"),
            "ms1_resolution_tier": str(rec.get("ms1_resolution_tier") or "high_res"),
            "prep_protocol": "unknown",
            "search_mode": str(rec.get("search_mode") or "database_search"),
        }
        out.append(
            Observation(
                observation_id=str(rec.get("observation_id") or f"pt_ms1:{idx}"),
                endpoint="ms_response",
                source=source,
                peptide=pep,
                mhc=(),
                context=Context(ms_assay=ms_assay),
                split=split,
                value=1 if int(bool(detected)) else 0,
                unit="binary",
            )
        )
    return out


def adapt_proteasome_or_mapp_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    modality: str = "soh2024_digestion",
    split: str = "train",
) -> list[Observation]:
    """Convert ``soh2024_digestion``, ``MAPP``, or ``intact_degradomics`` to Q1 processing rows."""
    if modality == "soh2024_digestion":
        endpoint = "digest_observation"
        default_enzyme = "proteasome_20s"
    elif modality in ("mapp", "goldberg_2025_mapp", "wolf_levy_2018_mapp"):
        endpoint = "proteasome_observation"
        default_enzyme = "proteasome_20s"
    else:
        endpoint = "digest_observation"
        default_enzyme = "none"

    out: list[Observation] = []
    for idx, rec in enumerate(records):
        pep = _valid_peptide(rec.get("peptide") or rec.get("peptide_sequence"))
        if pep is None:
            continue
        sn = _valid_peptide(rec.get("source_n"), min_len=1, max_len=25)
        sc = _valid_peptide(rec.get("source_c"), min_len=1, max_len=25)
        enz = str(rec.get("enzyme") or rec.get("proteasome_type") or default_enzyme).lower()
        interventions: dict[str, ContextAssertion] = {}
        if rec.get("epoxomicin"):
            interventions["epoxomicin"] = ContextAssertion("present")
        cytokines: dict[str, Exposure] = {}
        if rec.get("ifng"):
            cytokines["IFNG"] = Exposure("present")
        detected = rec.get("detected", 1)
        out.append(
            Observation(
                observation_id=str(rec.get("observation_id") or f"{modality}:{idx}"),
                endpoint=endpoint,
                source=modality,
                peptide=pep,
                mhc=(),
                context=Context(
                    source_n=sn,
                    source_c=sc,
                    n_terminus=bool(rec["n_terminus"]) if "n_terminus" in rec else None,
                    c_terminus=bool(rec["c_terminus"]) if "c_terminus" in rec else None,
                    enzyme=enz,
                    interventions=interventions,
                    cytokines=cytokines,
                    delivery="endogenous",
                ),
                split=split,
                value=1 if int(bool(detected)) else 0,
                unit="binary",
            )
        )
    return out


def adapt_multispecies_elution_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    source: str = "canine_ligands",
    default_species: str | None = None,
    split: str = "train",
) -> list[Observation]:
    """Convert multi-species elution rows (e.g. ``canine_ligands`` DLA) with 4-domain MHC stalks."""
    mhc_cache: dict[str, MHCInput | None] = {}
    out: list[Observation] = []
    for idx, rec in enumerate(records):
        pep = _valid_peptide(rec.get("peptide"))
        if pep is None:
            continue
        raw_alleles = rec.get("alleles") or rec.get("mhc_alleles") or ()
        if isinstance(raw_alleles, str):
            raw_alleles = (raw_alleles,)
        mhc_objs: list[MHCInput] = []
        sp = rec.get("species") or default_species
        for al in raw_alleles:
            al_s = str(al).strip()
            if not al_s:
                continue
            if al_s not in mhc_cache:
                try:
                    mhc_cache[al_s] = resolve_mhc(al_s, species=sp, require_4domain=True)
                except Exception:
                    mhc_cache[al_s] = None
            got = mhc_cache[al_s]
            if got is not None:
                mhc_objs.append(got)
        if not mhc_objs:
            continue
        sn = _valid_peptide(rec.get("source_n"), min_len=1, max_len=25)
        sc = _valid_peptide(rec.get("source_c"), min_len=1, max_len=25)
        pws: dict[str, ContextAssertion] = {}
        for k, v in (rec.get("processing_pathways") or {}).items():
            pws[str(k)] = ContextAssertion(str(v))
        out.append(
            Observation(
                observation_id=str(rec.get("observation_id") or f"{source}:{idx}"),
                endpoint="elution_observation",
                source=source,
                peptide=pep,
                mhc=tuple(mhc_objs),
                context=Context(
                    source_n=sn,
                    source_c=sc,
                    n_terminus=bool(rec["n_terminus"]) if "n_terminus" in rec else None,
                    c_terminus=bool(rec["c_terminus"]) if "c_terminus" in rec else None,
                    cell_type=rec.get("cell_type"),
                    source_expression=(
                        float(rec["source_expression"])
                        if rec.get("source_expression") is not None
                        else None
                    ),
                    source_expression_unit=rec.get("source_expression_unit"),
                    source_localization=rec.get("source_localization"),
                    processing_pathways=pws,
                    delivery=str(rec.get("delivery") or "endogenous"),
                    ms_assay=dict(rec.get("ms_assay") or {}),
                ),
                split=split,
                value=1 if int(bool(rec.get("value", 1))) else 0,
                unit="binary",
            )
        )
    return out


def adapt_curated_tcell_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    flank_lookup: Mapping[str, tuple[str, str, bool, bool]] | None = None,
    split: str = "train",
    source: str = "hitlist_tcell",
) -> list[Observation]:
    """Convert Hitlist T-cell records offline into curated 4-domain ``tcell_response`` rows."""
    mhc_cache: dict[str, MHCInput | None] = {}
    out: list[Observation] = []
    for idx, rec in enumerate(records):
        pep = _valid_peptide(rec.get("peptide"))
        if pep is None:
            continue
        al = str(rec.get("mhc_allele") or "").strip()
        if not al:
            continue
        if al not in mhc_cache:
            try:
                mhc_cache[al] = resolve_mhc(al, species=rec.get("species"), require_4domain=True)
            except Exception:
                mhc_cache[al] = None
        mhc_obj = mhc_cache[al]
        if mhc_obj is None:
            continue
        fam = str(rec.get("tcell_family") or "soluble_factor_release")
        resp = str(
            rec.get("tcell_response")
            or ("multimer_binding" if fam == "pmhc_multimer" else "ifng_release")
        )
        meth = str(rec.get("tcell_method") or ("multimer" if fam == "pmhc_multimer" else "elispot"))
        raw_obs = Observation(
            observation_id=str(rec.get("observation_id") or f"tcell:{idx}"),
            endpoint="tcell_response",
            source=source,
            peptide=pep,
            mhc=(mhc_obj,),
            tcell_track=TCellTrack(fam, resp, meth),
            context=Context(
                coreceptor=str(rec.get("coreceptor") or "unknown"),
                cell_type=rec.get("cell_type"),
                delivery=str(rec.get("delivery") or "unknown"),
                in_vivo_exposure=rec.get("in_vivo_exposure"),
                culture_protocol=rec.get("culture_protocol"),
                apc_context=rec.get("apc_context"),
            ),
            provenance={"disease": rec.get("disease")} if rec.get("disease") else {},
            split=split,
            value=1 if int(bool(rec.get("value", 1))) else 0,
            unit="binary",
        )
        out.append(
            curate_tcell_observation(raw_obs, flank_lookup=flank_lookup, enrich_4domain_mhc=False)
        )
    return out
