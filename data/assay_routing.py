"""Single declarative assay-routing registry for Hitlist -> Presto ingestion & dispatch.

Centralizes endpoint admission, detector/pathway disambiguation, quarantine reasons,
and biological-stage routing across ``hitlist_v2_loader.py``, ``arrow_pool.py``,
and ``models/presto_v8.py`` so non-MS assays (fluorescence polarization, yeast display,
flow cytometry) can never accidentally receive mass-spectrometry flyability or
whole-cell processing, and endolysosomal proteases route strictly to the endolysosomal
processing pathway.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

#: Endolysosomal proteases (Class II / endosomal cleavage pathway).
ENDOLYSOSOMAL_ENZYMES: frozenset[str] = frozenset(
    {
        "ctsb",
        "ctsd",
        "ctse",
        "ctsg",
        "ctsk",
        "ctsl",
        "ctss",
        "ctsv",
        "lgmn",
        "cathepsin_b",
        "cathepsin_d",
        "cathepsin_e",
        "cathepsin_g",
        "cathepsin_k",
        "cathepsin_l",
        "cathepsin_s",
        "cathepsin_v",
        "legumain",
    }
)

QUANT_AFFINITY_RAW_ENDPOINTS: frozenset[str] = frozenset(
    {
        "ic50",
        "kd",
        "ec50",
        "kd_ic50",
        "kd_ec50",
        "kd_via_ic50",
        "kd_via_ec50",
        "mhc_binding_ic50",
        "affinity_mixed",
    }
)

STABILITY_RAW_ENDPOINTS: frozenset[str] = frozenset(
    {
        "t_half",
        "half_life",
        "tm",
        "td50",
        "k_off",
        "koff",
        "k_on",
        "kon",
        "association_constant_ka",
    }
)

BINDING_ENDPOINT_MAP: dict[str, str] = {
    "ic50": "ic50",
    "mhc_binding_ic50": "ic50",
    "mixed_molar_affinity": "ic50",
    "affinity_mixed": "affinity_mixed",
    "kd": "kd",
    "ec50": "ec50",
    "kd_ic50": "kd_via_ic50",
    "kd_via_ic50": "kd_via_ic50",
    "kd_approx_ic50": "kd_via_ic50",
    "kd_ec50": "kd_via_ec50",
    "kd_via_ec50": "kd_via_ec50",
    "kd_approx_ec50": "kd_via_ec50",
    "half_life": "half_life",
    "t_half": "half_life",
    "tm": "tm",
    "thermal_stability": "tm",
    "td50": "td50",
    "koff": "koff",
    "k_off": "koff",
    "off_rate": "koff",
    "kon": "kon",
    "k_on": "kon",
    "on_rate": "kon",
    "qualitative_binding": "qualitative_binding",
    "qualitative": "qualitative_binding",
}

TCELL_RAW_ENDPOINTS: frozenset[str] = frozenset(
    {
        "tcell_immunogenicity",
        "soluble_factor_release",
        "th1_cytokine",
        "th2_cytokine",
        "th17_cytokine",
        "treg_regulatory_cytokine",
        "other_cytokine",
        "activation_or_proliferation",
        "proliferation",
        "activation_aim",
        "other_cellular_tcell",
        "cytotoxicity",
        "degranulation",
        "pmhc_multimer",
        "other_tcell_assay",
        "tcr_binding",
        "tcr_response",
        "tcell_response",
    }
)

NK_RAW_ENDPOINTS: frozenset[str] = frozenset(
    {
        "nkg2_cd94_binding",
        "nkg2_cd94_activation",
        "kir_binding",
        "nk_degranulation_ifng",
    }
)

DIRECT_PROCESSING_RAW_ENDPOINTS: frozenset[str] = frozenset(
    {
        "proteasome_cleavage",
        "endolysosomal_cleavage",
        "erap_endpoint_fraction",
        "erap_trimming_rate",
        "erap_time_course",
        "tap_ic50",
        "tap_affinity",
        "tap_transport",
        "class2_cell_free_detection",
    }
)

#: Explicitly quarantined raw endpoints with documented biophysical reasons.
QUARANTINED_RAW_ENDPOINTS: dict[str, str] = {
    # Bashirova 2020 (97 rows): empty peptide="" allele-level MFI ratio (not a peptide-MHC assay).
    "tapasin_dependence_score": "allele_level_no_peptide",
    # Morales 2025 (23 rows): ordinal 0..3 RMA-S stabilization tier (not binary or physical nM).
    "mhc_surface_stabilization": "deferred_cell_free_capture_or_ordinal",
}

_LC_MS_DETECTOR_TOKENS: tuple[str, ...] = (
    "lc_ms",
    "lc-ms",
    "ms_ms",
    "ms/ms",
    "mass_spec",
    "orbitrap",
    "timstof",
    "qtof",
)
_NON_MS_DETECTOR_TOKENS: tuple[str, ...] = (
    "fluorescence",
    "polarization",
    "flow",
    "facs",
    "elisa",
    "spr",
    "radio",
    "scintillation",
    "yeast",
    "ngs",
    "luminesc",
)
_NON_MS_CAPTURE_UNITS: frozenset[str] = frozenset(
    {
        "mp",
        "millipolarization",
        "mfi",
        "rfu",
        "ru",
        "cpm",
        "read_count",
        "ngs_read_count",
        "selection_round",
    }
)


@dataclass(frozen=True)
class AssayRouteDecision:
    """Resolved canonical routing decision for a Hitlist observation row."""

    canonical_endpoint: str | None
    biological_stage: str
    includes_processing: bool = False
    includes_ms_flyability: bool = False
    delivery_override: str | None = None
    binarize_positive: bool = False
    quarantine_reason: str | None = None
    stream_hint: str | None = None


def is_endolysosomal_enzyme(enzyme: str | None) -> bool:
    """Return True when ``enzyme`` is an endolysosomal protease (cathepsin or legumain)."""
    if not enzyme:
        return False
    tok = str(enzyme).strip().lower()
    if tok in ENDOLYSOSOMAL_ENZYMES:
        return True
    return tok.startswith(("cathepsin", "cts", "lgmn", "legumain"))


def is_endolysosomal_observation(row: Any) -> bool:
    """Return True when a direct processing observation belongs to the endolysosomal pathway."""
    ctx = getattr(row, "context", None)
    if ctx is not None and is_endolysosomal_enzyme(getattr(ctx, "enzyme", None)):
        return True
    prov = getattr(row, "provenance", None) or {}
    if isinstance(prov, dict):
        if str(prov.get("hitlist_endpoint") or "").strip().lower() == "endolysosomal_cleavage":
            return True
        if str(prov.get("processing_stage") or "").strip().lower() in (
            "cathepsin",
            "endolysosomal",
            "endolysosomal_cleavage",
        ):
            return True
    return False


def is_lc_ms_detector(
    assay_detector: str | None = None,
    *,
    assay_mechanism: str | None = None,
    raw_unit: str | None = None,
    ms_acquisition_scheme: str | None = None,
) -> bool:
    """Infer whether a capture assay uses LC-MS detection rather than fluorescence/flow/SPR."""
    unit_l = str(raw_unit or "").strip().lower()
    if unit_l in _NON_MS_CAPTURE_UNITS:
        return False
    det_s = f"{assay_detector or ''} {assay_mechanism or ''}".strip().lower()
    if any(tok in det_s for tok in _NON_MS_DETECTOR_TOKENS):
        return False
    if any(tok in det_s for tok in _LC_MS_DETECTOR_TOKENS):
        return True
    acq_l = str(ms_acquisition_scheme or "").strip().lower()
    if acq_l and acq_l not in ("unknown", "none", "na"):
        return True
    return False


def _norm_receptor_gene(raw: str) -> str:
    chars = "abcdefghijklmnopqrstuvwxyz0123456789_"
    s = "".join(ch if ch in chars else "_" for ch in str(raw or "").strip().lower())
    while "__" in s:
        s = s.replace("__", "_")
    s = s.strip("_")
    return s or "nkg2"


def _normalize_unit_token(raw_unit: str) -> str:
    u = str(raw_unit or "").strip().replace("\u00b5", "u").replace("\u03bc", "u")
    return " ".join(u.lower().split())


def resolve_capture_route(
    raw_endpoint: str,
    *,
    raw_unit: str = "",
    assay_detector: str = "",
    assay_mechanism: str = "",
    processing_pathway: str = "",
    ms_acquisition_scheme: str = "",
    perturbation_mode: str = "",
    perturbation_target: str = "",
    is_mhc_mutant: bool = False,
    has_mhc: bool = True,
    value: float | None = None,
    is_class2: bool = False,
) -> AssayRouteDecision:
    """Biophysical routing for ``mhc_capture_detection`` / ``mhc_capture_intensity`` rows.

    Separates three genuinely distinct experimental designs cleanly:
      1. Non-MS cell-free capture (e.g. TAPBPR fluorescence polarization ``mP``):
         routes to exogenous, MS-free ``pmhc_quantity:cell_free_capture``.
      2. Whole-cell endogenous IP-MS (``processing_pathway == 'endogenous_whole_cell'`` +
         LC-MS detector): forces ``delivery='endogenous'`` + binary ``elution_observation``
         so raw search scores (``peaks_minus10lgp``, ``psm_score``) never corrupt BCE.
      3. Cell-free refolding + LC-MS (RPLD, ``processing_pathway == 'purified_mhc_binding'``
         + LC-MS detector): quarantines unmutated MHC deletion constructs (#221) and
         zero-intensity rows, and routes positive WT & sequence-verified mutant detections
         as exogenous ``elution_observation`` (``delivery='peptide'`` -> pure Stage 1
         binding + Stage 4 MS flyability, zero Stage 2 cellular processing).
    """
    if str(raw_endpoint).strip().lower() not in ("mhc_capture_detection", "mhc_capture_intensity"):
        raise ValueError(f"Expected a capture endpoint, got {raw_endpoint!r}")
    pw_l = str(processing_pathway or "").strip().lower()
    pm_l = str(perturbation_mode or "").strip().lower()
    pt_l = str(perturbation_target or "").strip().lower()
    lc_ms = is_lc_ms_detector(
        assay_detector,
        assay_mechanism=assay_mechanism,
        raw_unit=raw_unit,
        ms_acquisition_scheme=ms_acquisition_scheme,
    )

    # Quarantine TAPBPR kinetic dissociation time-courses (e.g. mcshan_morozov_2021_tapbpr:
    # 42 timepoints of one single peptide per sample, not a multi-peptide binding screen).
    if pw_l == "tapbpr_bound_intermediate":
        return AssayRouteDecision(
            canonical_endpoint=None,
            biological_stage="quarantined",
            quarantine_reason="deferred_kinetic_timecourse",
        )

    # Guard #221: sequence-altering MHC deletion whose catalog allele is still wild-type
    if (
        pw_l
        in (
            "purified_mhc_binding",
            "cell_free_pmhc_loading",
            "preformed_pmhc",
            "none_preformed_pmhc",
        )
        and pm_l in ("loss_of_function", "deletion", "knockout")
        and not bool(is_mhc_mutant)
        and ("mqqpw" in pt_l or "insertion" in pt_l or "deletion" in pt_l or "mutant" in pt_l)
    ):
        return AssayRouteDecision(
            canonical_endpoint=None,
            biological_stage="quarantined",
            quarantine_reason="unmutated_mhc_deletion_construct",
        )

    if not lc_ms:
        unit_l = str(raw_unit or "").strip().lower()
        det_s = f"{assay_detector or ''} {assay_mechanism or ''}".strip().lower()
        explicit_non_ms = (
            unit_l in _NON_MS_CAPTURE_UNITS
            or any(tok in det_s for tok in _NON_MS_DETECTOR_TOKENS)
            or pw_l in ("cell_free_chaperone",)
        )
        if not explicit_non_ms:
            return AssayRouteDecision(
                canonical_endpoint=None,
                biological_stage="quarantined",
                quarantine_reason="deferred_cell_free_capture_or_ordinal",
            )
        if not has_mhc:
            return AssayRouteDecision(
                canonical_endpoint=None,
                biological_stage="quarantined",
                quarantine_reason="non_ms_capture_missing_mhc",
            )
        return AssayRouteDecision(
            canonical_endpoint="pmhc_quantity:cell_free_capture",
            biological_stage="pmhc_binding",
            includes_processing=False,
            includes_ms_flyability=False,
            delivery_override="peptide",
            binarize_positive=False,
            stream_hint="yeast_display_binding",
        )

    # LC-MS capture: distinguish cell-free purified refolding vs whole-cell IP-MS (v5 & v6 enums)
    if pw_l in (
        "purified_mhc_binding",
        "cell_free_pmhc_loading",
        "preformed_pmhc",
        "none_preformed_pmhc",
    ):
        if value is not None and (not math.isfinite(float(value)) or float(value) <= 0.0):
            return AssayRouteDecision(
                canonical_endpoint=None,
                biological_stage="quarantined",
                quarantine_reason="rpld_zero_intensity",
            )
        stream_elut = "class2_elution_ms" if is_class2 else "class1_elution_ms"
        return AssayRouteDecision(
            canonical_endpoint="elution_observation" if has_mhc else "untyped_mhc_ms_observation",
            biological_stage="pmhc_binding",
            includes_processing=False,
            includes_ms_flyability=True,
            delivery_override="peptide",
            binarize_positive=True,
            stream_hint=stream_elut if has_mhc else "untyped_elution_ms",
        )

    if pw_l in ("endogenous_whole_cell", "endogenous_mhc_presentation"):
        if value is not None and (not math.isfinite(float(value)) or float(value) <= 0.0):
            return AssayRouteDecision(
                canonical_endpoint=None,
                biological_stage="quarantined",
                quarantine_reason="capture_nonpositive_detection",
            )
        stream_elut = "class2_elution_ms" if is_class2 else "class1_elution_ms"
        return AssayRouteDecision(
            canonical_endpoint="elution_observation" if has_mhc else "untyped_mhc_ms_observation",
            biological_stage="surface_presentation",
            includes_processing=True,
            includes_ms_flyability=True,
            delivery_override="endogenous",
            binarize_positive=True,
            stream_hint=stream_elut if has_mhc else "untyped_elution_ms",
        )

    # Ambiguous capture row lacking an explicit pathway contract -> quarantine rather than guess!
    return AssayRouteDecision(
        canonical_endpoint=None,
        biological_stage="quarantined",
        quarantine_reason="deferred_cell_free_capture_or_ordinal",
    )


def resolve_assay_route(
    modality: str,
    raw_endpoint: str,
    *,
    raw_unit: str = "",
    receptor_gene: str = "",
    assay_detector: str = "",
    assay_mechanism: str = "",
    processing_pathway: str = "",
    ms_acquisition_scheme: str = "",
    perturbation_mode: str = "",
    perturbation_target: str = "",
    is_mhc_mutant: bool = False,
    has_mhc: bool = True,
    has_tcr_aa: bool = False,
    value: float | None = None,
    is_class2: bool = False,
) -> AssayRouteDecision:
    """Single declarative resolver mapping any Hitlist observation onto Presto routing."""
    mod = str(modality or "").strip().lower()
    ep = str(raw_endpoint or "").strip().lower()
    unit_l = _normalize_unit_token(raw_unit)

    if ep in QUARANTINED_RAW_ENDPOINTS:
        return AssayRouteDecision(
            canonical_endpoint=None,
            biological_stage="quarantined",
            quarantine_reason=QUARANTINED_RAW_ENDPOINTS[ep],
        )

    if ep in BINDING_ENDPOINT_MAP:
        canon = BINDING_ENDPOINT_MAP[ep]
        return AssayRouteDecision(
            canonical_endpoint=canon,
            biological_stage="pmhc_binding",
            includes_processing=False,
            includes_ms_flyability=False,
        )

    if ep in ("mhc_capture_detection", "mhc_capture_intensity"):
        return resolve_capture_route(
            ep,
            raw_unit=raw_unit,
            assay_detector=assay_detector,
            assay_mechanism=assay_mechanism,
            processing_pathway=processing_pathway,
            ms_acquisition_scheme=ms_acquisition_scheme,
            perturbation_mode=perturbation_mode,
            perturbation_target=perturbation_target,
            is_mhc_mutant=is_mhc_mutant,
            has_mhc=has_mhc,
            value=value,
            is_class2=is_class2,
        )

    if ep in (
        "elution_observation",
        "elution_processing_observation",
        "untyped_mhc_ms_observation",
        "bulk_observation",
        "ms_response",
        "digest_observation",
        "proteasome_observation",
        "tap_transport",
        "tap_ic50",
        "tcell_response",
        "tcr_binding",
        "tcr_response",
    ):
        # SCHEMA_VERSION >= 6 unifies polyclonal IEDB pMHC multimer rows under
        # endpoint="tcr_binding" without TCR chains -> route to tcell_response (pmhc_multimer).
        eff_ep = ep
        if ep in ("tcr_binding", "tcr_response") and not has_tcr_aa:
            eff_ep = "tcell_response"
        is_ms = eff_ep in (
            "elution_observation",
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
            "bulk_observation",
            "ms_response",
        )
        is_proc = eff_ep in (
            "elution_observation",
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
            "bulk_observation",
            "digest_observation",
            "proteasome_observation",
            "tap_transport",
            "tap_ic50",
        )
        stage = (
            "tcr_recognition"
            if eff_ep in ("tcell_response", "tcr_binding", "tcr_response")
            else (
                "ms_physics"
                if eff_ep == "ms_response"
                else (
                    "cytosolic_processing"
                    if ((is_proc and not is_ms) or eff_ep == "elution_processing_observation")
                    else "surface_presentation"
                )
            )
        )
        return AssayRouteDecision(
            canonical_endpoint=eff_ep,
            biological_stage=stage,
            includes_processing=is_proc,
            includes_ms_flyability=is_ms,
        )

    if ep.startswith(("ms_quantity:", "elution_quantity:", "cellular_quantity:", "pmhc_quantity:")):
        is_ms = ep.startswith(("ms_quantity:", "elution_quantity:"))
        is_proc = ep.startswith(("elution_quantity:", "cellular_quantity:"))
        stage = (
            "ms_physics"
            if ep.startswith("ms_quantity:")
            else (
                "nk_recognition"
                if ep.startswith("pmhc_quantity:nk_")
                else ("pmhc_binding" if ep.startswith("pmhc_quantity:") else "surface_presentation")
            )
        )
        return AssayRouteDecision(
            canonical_endpoint=ep,
            biological_stage=stage,
            includes_processing=is_proc,
            includes_ms_flyability=is_ms,
        )

    if mod == "untyped_elution_ms":
        return AssayRouteDecision(
            canonical_endpoint="untyped_mhc_ms_observation",
            biological_stage="surface_presentation",
            includes_processing=True,
            includes_ms_flyability=True,
        )

    if mod in ("class1_elution_ms", "class2_elution_ms") or ep in (
        "elution_ms",
        "class2_cell_free_detection",
    ):
        is_cf = ep == "class2_cell_free_detection"
        return AssayRouteDecision(
            canonical_endpoint="elution_observation" if has_mhc else "untyped_mhc_ms_observation",
            biological_stage="surface_presentation",
            includes_processing=not is_cf,
            includes_ms_flyability=True,
            delivery_override="peptide" if is_cf else None,
        )

    if mod == "ms_retention_time" or ep == "retention_time_min":
        return AssayRouteDecision(
            canonical_endpoint="ms_quantity:retention_time",
            biological_stage="ms_physics",
            includes_ms_flyability=True,
        )
    if mod == "ms_ion_mobility" or ep == "ion_mobility_inv_k0":
        return AssayRouteDecision(
            canonical_endpoint="ms_quantity:ion_mobility",
            biological_stage="ms_physics",
            includes_ms_flyability=True,
        )
    if mod == "quantitative_ms_abundance":
        return AssayRouteDecision(
            canonical_endpoint="elution_quantity:intensity",
            biological_stage="surface_presentation",
            includes_processing=True,
            includes_ms_flyability=True,
        )
    if mod == "yeast_display_binding" or ep == "yeast_display_mhc_binding":
        return AssayRouteDecision(
            canonical_endpoint="pmhc_quantity:yeast_display",
            biological_stage="pmhc_binding",
            includes_processing=False,
            includes_ms_flyability=False,
            delivery_override="peptide",
        )
    if ep == "peptide_microarray_fluorescence":
        return AssayRouteDecision(
            canonical_endpoint="pmhc_quantity:peptide_microarray",
            biological_stage="pmhc_binding",
            includes_processing=False,
            includes_ms_flyability=False,
            delivery_override="peptide",
        )
    if mod == "nk_receptor_binding" or ep in NK_RAW_ENDPOINTS:
        rg = _norm_receptor_gene(receptor_gene)
        return AssayRouteDecision(
            canonical_endpoint=f"pmhc_quantity:nk_{rg}",
            biological_stage="nk_recognition",
            includes_processing=False,
            includes_ms_flyability=False,
            delivery_override="peptide",
        )
    if mod == "bulk_proteomics" or ep == "bulk_peptide_detection":
        return AssayRouteDecision(
            canonical_endpoint="bulk_observation",
            biological_stage="cytosolic_processing",
            includes_processing=True,
            includes_ms_flyability=True,
        )
    if mod == "tcell_and_tcr" or ep in TCELL_RAW_ENDPOINTS:
        if has_tcr_aa:
            canon_tc = "tcr_binding" if ep == "pmhc_multimer" else "tcr_response"
        else:
            canon_tc = "tcell_response"
        return AssayRouteDecision(
            canonical_endpoint=canon_tc,
            biological_stage="tcr_recognition",
            includes_processing=canon_tc != "tcr_binding",
            includes_ms_flyability=False,
        )
    if ep == "proteasome_cleavage":
        return AssayRouteDecision(
            canonical_endpoint="proteasome_observation",
            biological_stage="cytosolic_processing",
            includes_processing=True,
            includes_ms_flyability=False,
        )
    if ep == "endolysosomal_cleavage":
        return AssayRouteDecision(
            canonical_endpoint="digest_observation",
            biological_stage="endolysosomal_processing",
            includes_processing=True,
            includes_ms_flyability=False,
        )
    if ep in ("erap_endpoint_fraction", "erap_time_course", "erap_trimming_rate"):
        return AssayRouteDecision(
            canonical_endpoint="digest_observation",
            biological_stage="cytosolic_processing",
            includes_processing=True,
            includes_ms_flyability=False,
        )
    if ep == "tap_affinity":
        canon_tap = "tap_ic50" if unit_l in ("nm", "um", "pm", "mm", "m") else "tap_transport"
        return AssayRouteDecision(
            canonical_endpoint=canon_tap,
            biological_stage="cytosolic_processing",
            includes_processing=True,
            includes_ms_flyability=False,
        )
    if ep == "synthetic_ms1_response":
        return AssayRouteDecision(
            canonical_endpoint="ms_response",
            biological_stage="ms_physics",
            includes_processing=False,
            includes_ms_flyability=True,
        )

    return AssayRouteDecision(
        canonical_endpoint=None,
        biological_stage="quarantined",
        quarantine_reason="unsupported_endpoint",
    )
