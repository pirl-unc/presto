"""Single source of truth for Hitlist biological sample context extraction.

Centralizes translation of Hitlist sample metadata (``cell_line_name``, ``source_tissue``,
``active_machinery``, ``absent_machinery``, ``cytokines``, ``perturbation_target``,
``perturbation_mode``, ``digestion_enzyme``, ``delivery_mode``, ``temperature_c``,
``ph``, ``incubation_time_min``) into Presto biological context so single-arm streams
(``arrow_pool.py``), paired comparisons (``corpus_loader.py``), and indirect 2x2
double-differences (``ms_intensity_pairs.py``) share identical semantics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

from .biology_sequences import (
    extract_enzyme_concentration_uM,
    extract_erap1_haplotype_token,
    is_canonical_cytokine_token,
    offline_context_signature,
)
from .modular import Component, ContextAssertion, Exposure

GENE_CANON_MAP: dict[str, str] = {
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

_KO_PERTURBATION_MODES: frozenset[str] = frozenset(
    {"knockout", "knockdown", "ko", "kd", "loss_of_function", "depletion", "absent_vs_present"}
)

_DELIVERY_MAP: dict[str, str] = {
    "endogenous": "endogenous",
    "endogenous_processed": "endogenous",
    "endogenous_mhc_presentation": "endogenous",
    "protein": "protein",
    "whole_protein": "protein",
    "whole_protein_or_organism": "protein",
    "whole_antigen_uptake": "protein",
    "peptide": "peptide",
    "exogenous_peptide": "peptide",
    "exogenous_peptide_loading": "peptide",
    "exogenous": "peptide",
    "synthetic_peptide_library": "peptide",
    "preformed_pmhc": "preformed_pmhc",
    "preformed_pmhc_multimer": "preformed_pmhc",
    "recombinant_pmhc": "preformed_pmhc",
    "single_chain_trimer": "preformed_pmhc",
    "none_preformed_pmhc": "preformed_pmhc",
    "cell_free_pmhc_loading": "preformed_pmhc",
    "covalent_sct_display": "preformed_pmhc",
    "multimer": "preformed_pmhc",
    "tetramer": "preformed_pmhc",
    "other": "unknown",
    "unknown": "unknown",
}

_PROCESSING_PATHWAY_DELIVERY_FALLBACK: dict[str, str] = {
    "endogenous_whole_cell": "endogenous",
    "endogenous_mhc_presentation": "endogenous",
    "exogenous_peptide_loading": "peptide",
    "whole_antigen_uptake": "protein",
    "purified_mhc_binding": "preformed_pmhc",
    "cell_free_pmhc_loading": "preformed_pmhc",
    "preformed_pmhc": "preformed_pmhc",
    "none_preformed_pmhc": "preformed_pmhc",
    "covalent_sct_display": "preformed_pmhc",
}

# Canonical HPA/UniProt -> Presto SOURCE_LOCALIZATIONS (data/modular.py)
_SOURCE_LOCALIZATION_MAP: dict[str, str] = {
    "cytosol": "cytosolic",
    "cytosolic": "cytosolic",
    "cytoplasm": "cytosolic",
    "er": "er_lumen_signal",
    "er_lumen": "er_lumen_signal",
    "er_lumen_signal": "er_lumen_signal",
    "golgi": "er_lumen_signal",
    "plasma_membrane": "transmembrane",
    "er_membrane": "transmembrane",
    "transmembrane": "transmembrane",
    "membrane": "transmembrane",
    "endosome_lysosome": "endosomal",
    "endosomal": "endosomal",
    "endosome": "endosomal",
    "lysosome": "endosomal",
    "secreted": "secreted",
    "extracellular": "secreted",
    "nucleus": "nuclear",
    "nuclear": "nuclear",
    "mitochondria": "mitochondrial",
    "mitochondrial": "mitochondrial",
}


def canonicalize_source_localization(raw: Any) -> str | None:
    """Map Hitlist ``primary_subcellular_localization`` onto Presto ``SOURCE_LOCALIZATIONS``."""
    if not raw:
        return None
    s = str(raw).strip().lower()
    if not s or s in ("unknown", "none", "unspecified"):
        return None
    if s in _SOURCE_LOCALIZATION_MAP:
        return _SOURCE_LOCALIZATION_MAP[s]
    # Handle semicolon-delimited multi-localization strings by taking the first known compartment
    for tok in s.split(";"):
        hit = _SOURCE_LOCALIZATION_MAP.get(tok.strip())
        if hit is not None:
            return hit
    return None


# Canonical physiological cell-type mapping aligned with PrestoV8._CANONICAL_CELL_TYPES
_DIRECT_CELL_TYPE_ALIASES: dict[str, str] = {
    "ebv_lcl": "ebv_lcl",
    "b_lcl": "ebv_lcl",
    "lcl": "ebv_lcl",
    "b_cell": "b_cell",
    "b cell": "b_cell",
    "b-cell": "b_cell",
    "lymphoblast": "ebv_lcl",
    "lymphoblastoid": "ebv_lcl",
    "modc": "modc",
    "dendritic_cell": "modc",
    "dendritic cell": "modc",
    "dc": "modc",
    "macrophage": "macrophage_monocyte",
    "macrophage_monocyte": "macrophage_monocyte",
    "monocyte": "macrophage_monocyte",
    "pbmc": "pbmc_leukocyte",
    "pbmc_leukocyte": "pbmc_leukocyte",
    "mononuclear cell": "pbmc_leukocyte",
    "lymphocyte": "pbmc_leukocyte",
    "plasma cell": "b_cell",
    "t_cell": "t_cell_lineage",
    "t cell": "t_cell_lineage",
    "t_cell_lineage": "t_cell_lineage",
    "t2": "t2_tap_deficient",
    "t2_tap_deficient": "t2_tap_deficient",
    "melanocyte": "melanoma",
    "melanoma": "melanoma",
    "carcinoma": "carcinoma",
    "epithelial cell": "carcinoma",
    "endothelial cell": "healthy_tissue",
    "healthy_tissue": "healthy_tissue",
    "glioma_neural_tumor": "glioma_neural_tumor",
    "sarcoma_stromal_tumor": "sarcoma_stromal_tumor",
    "hematologic_tumor": "hematologic_tumor",
    "tumor_unspecified": "tumor_unspecified",
    "monoallelic_line": "monoallelic_line",
    "tumor_target": "tumor_target",
    "none_multimer": "none_multimer",
}

_CELL_LINE_EXACT_TO_CANONICAL: dict[str, str] = {
    # EBV-transformed B-LCL / B-cell lines
    "jy": "ebv_lcl",
    "c1r": "ebv_lcl",
    "721.221": "ebv_lcl",
    "b721.221": "ebv_lcl",
    "raji": "ebv_lcl",
    "daudi": "ebv_lcl",
    "granta-519": "ebv_lcl",
    "je6.1": "t_cell_lineage",
    "jurkat": "t_cell_lineage",
    "sup-t1": "t_cell_lineage",
    "molt-4": "t_cell_lineage",
    "cem": "t_cell_lineage",
    "t2": "t2_tap_deficient",
    # Myeloid / hematologic lines
    "thp-1": "macrophage_monocyte",
    "thp1": "macrophage_monocyte",
    "u937": "macrophage_monocyte",
    "u-937": "macrophage_monocyte",
    "mutz-3": "modc",
    "k562": "hematologic_tumor",
    "k-562": "hematologic_tumor",
    "hap1": "hematologic_tumor",
    "mv4-11": "hematologic_tumor",
    "hl-60": "hematologic_tumor",
    "p815": "hematologic_tumor",
    "el4": "t_cell_lineage",
    "rma": "t_cell_lineage",
    "rma-s": "t2_tap_deficient",
    "avol-1": "hematologic_tumor",
    # Melanoma lines
    "a375": "melanoma",
    "a2058": "melanoma",
    "sk-mel-28": "melanoma",
    "sk-mel-5": "melanoma",
    "mewo": "melanoma",
    "mel624": "melanoma",
    "fm82": "melanoma",
    "fm93/2": "melanoma",
    "wm266-4": "melanoma",
    "b16": "melanoma",
    "b16-f10": "melanoma",
    # Carcinoma / epithelial lines
    "hela": "carcinoma",
    "hek293": "carcinoma",
    "hek293t": "carcinoma",
    "293t": "carcinoma",
    "a549": "carcinoma",
    "a431": "carcinoma",
    "mcf7": "carcinoma",
    "mcf-7": "carcinoma",
    "mda-mb-231": "carcinoma",
    "hct116": "carcinoma",
    "ht-29": "carcinoma",
    "sw480": "carcinoma",
    "colo205": "carcinoma",
    "pc-3": "carcinoma",
    "lncap": "carcinoma",
    "hepg2": "carcinoma",
    "huh7": "carcinoma",
    "panc-1": "carcinoma",
    "ovcar-3": "carcinoma",
    "sk-ov-3": "carcinoma",
    "rcc": "carcinoma",
    "ct26": "carcinoma",
    "mc38": "carcinoma",
    "4t1": "carcinoma",
    # Glioma / neural
    "u87": "glioma_neural_tumor",
    "u87mg": "glioma_neural_tumor",
    "u251": "glioma_neural_tumor",
    "t98g": "glioma_neural_tumor",
    # Sarcoma / stromal
    "u2os": "sarcoma_stromal_tumor",
    "saos-2": "sarcoma_stromal_tumor",
    "ht1080": "sarcoma_stromal_tumor",
    "nih3t3": "healthy_tissue",
}

_SOURCE_TISSUE_TO_CANONICAL: dict[str, str] = {
    "blood_immune": "pbmc_leukocyte",
    "blood": "pbmc_leukocyte",
    "spleen": "pbmc_leukocyte",
    "lymph_node": "pbmc_leukocyte",
    "bone_marrow": "hematologic_tumor",
    "thymus": "t_cell_lineage",
    "skin": "melanoma",
    "brain_cns": "glioma_neural_tumor",
    "peripheral_nervous": "glioma_neural_tumor",
    "lung": "carcinoma",
    "liver": "carcinoma",
    "kidney": "carcinoma",
    "pancreas": "carcinoma",
    "gi_tract": "carcinoma",
    "breast": "carcinoma",
    "bladder": "carcinoma",
    "endocrine": "carcinoma",
    "upper_aerodigestive": "carcinoma",
    "reproductive_female": "carcinoma",
    "reproductive_male": "carcinoma",
    "reproductive_privileged": "healthy_tissue",
    "heart": "healthy_tissue",
    "muscle": "healthy_tissue",
    "vascular": "healthy_tissue",
    "bone_connective": "sarcoma_stromal_tumor",
}


def split_semicolon_tokens(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x or "").strip()]
    s = str(raw).strip()
    if not s:
        return []
    sep = ";" if ";" in s else ","
    return [tok.strip() for tok in s.split(sep) if tok.strip()]


def canonicalize_cell_type(
    *,
    cell_type: str | None = None,
    cell_line_name: str | None = None,
    source_tissue: str | None = None,
) -> str | None:
    """Map explicit ``cell_type``, ``cell_line_name``, or ``source_tissue`` to canonical labels."""
    for raw in (cell_type, cell_line_name):
        if not raw:
            continue
        s = str(raw).strip().lower()
        if not s or s in ("none", "unknown", "unspecified", "unknown/unspecified", "other"):
            continue
        hit = _DIRECT_CELL_TYPE_ALIASES.get(s) or _CELL_LINE_EXACT_TO_CANONICAL.get(s)
        if hit:
            return hit
        # Prefix / substring heuristics for common cell line families (e.g. "721.221-Cas9", "B-LCL")
        if "721.221" in s or "b-lcl" in s or "blcl" in s or "ebv" in s or "lcl" in s:
            return "ebv_lcl"
        if "melanoma" in s or "sk-mel" in s or s.startswith("mel"):
            return "melanoma"
        if "glioma" in s or "glioblastoma" in s or "gbm" in s:
            return "glioma_neural_tumor"
        if "sarcoma" in s:
            return "sarcoma_stromal_tumor"
        if "leukemia" in s or "lymphoma" in s or "myeloma" in s or "aml" in s or "cll" in s:
            return "hematologic_tumor"
        if "dendritic" in s or "modc" in s:
            return "modc"
        if "macrophage" in s or "monocyte" in s:
            return "macrophage_monocyte"
        if "pbmc" in s:
            return "pbmc_leukocyte"
        if "t cell" in s or "t-cell" in s or "jurkat" in s:
            return "t_cell_lineage"
        if "b cell" in s or "b-cell" in s:
            return "b_cell"
        if "carcinoma" in s or "hela" in s or "hek293" in s or "epithelial" in s:
            return "carcinoma"
    if source_tissue:
        st = str(source_tissue).strip().lower().replace(" ", "_")
        if st in _SOURCE_TISSUE_TO_CANONICAL:
            return _SOURCE_TISSUE_TO_CANONICAL[st]
    return None


def infer_processing_enzyme(
    *,
    raw_enzyme: Any = None,
    active_toks: list[str] | tuple[str, ...] = (),
    dataset_id: str = "",
    run_group_id: str = "",
    processing_pathway: str = "",
    raw_endpoint: str = "",
) -> str | None:
    """Resolve canonical processing protease/transporter name from Hitlist sample metadata."""
    if raw_enzyme and str(raw_enzyme).strip():
        return str(raw_enzyme).strip().lower()
    ds = str(dataset_id or "").lower()
    rg = str(run_group_id or "").lower()
    pw = str(processing_pathway or "").lower()
    ep = str(raw_endpoint or "").lower()
    act = {str(t).strip().lower() for t in active_toks if str(t or "").strip()}
    if ep in ("tap_ic50", "tap_transport", "tap_affinity") or "tap" in pw:
        return "tap"
    for cat in ("ctsb", "ctsd", "ctse", "ctsg", "ctsk", "ctsl", "ctss", "ctsv", "lgmn"):
        if cat in act or cat in rg:
            return cat
    hap_tok = extract_erap1_haplotype_token(rg) or extract_erap1_haplotype_token(ds)
    if hap_tok is not None:
        return hap_tok
    has_e1 = "erap1" in act or "erap1" in rg
    has_e2 = "erap2" in act or "erap2" in rg
    if has_e1 and has_e2 and ("cell_free_erap" in pw or "stamatakis" in ds or "erap" in ep):
        return "erap1_erap2"
    if has_e1:
        return "erap1"
    if has_e2:
        return "erap2"
    if "irap" in act or "lnpep" in act or "irap" in rg:
        return "irap"
    if "erap" in ep or "erap" in ds or "erap" in pw:
        return "erap1"
    if any(k in act for k in ("psmb8", "psmb9", "psmb10", "i20s")) or "i20s" in rg:
        return "i20s"
    if any(k in act for k in ("psmb5", "psmb6", "psmb7", "c20s")) or "c20s" in rg:
        return "c20s"
    if "proteasome" in ep or "proteasome" in pw or "proteasome" in act or "soh2024" in ds:
        return "proteasome"
    for bulk_enz in ("trypsin", "chymotrypsin", "gluc", "lysc", "aspn", "argc"):
        if bulk_enz in rg or bulk_enz in ds:
            return bulk_enz
    return None


def canonicalize_delivery(
    raw_delivery: Any,
    *,
    override: str | None = None,
    processing_pathway: Any = None,
) -> str | None:
    if override:
        return override
    if raw_delivery:
        s = str(raw_delivery).strip().lower()
        mapped = _DELIVERY_MAP.get(s, str(raw_delivery).strip())
        if mapped in ("endogenous", "protein", "peptide", "preformed_pmhc", "unknown"):
            return mapped
    if processing_pathway:
        pw_l = str(processing_pathway).strip().lower()
        fb = _PROCESSING_PATHWAY_DELIVERY_FALLBACK.get(pw_l)
        if fb is not None:
            return fb
    return None


def map_perturbation_to_context(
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
    """Map canonical Hitlist ``(perturbation_target, perturbation_mode)`` to Context + control."""
    mode = str(pert_mode or "").strip().lower()
    targets = split_semicolon_tokens(pert_target)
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
            g = GENE_CANON_MAP.get(t.upper(), t)
            key = f"{prefix}:{g}"
            interventions[key] = ContextAssertion("present")
            ctrl_i[key] = "absent"
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    if mode in ("overexpression", "transfection", "transduction", "absent_vs_present"):
        ctrl_comp = {}
        for t in targets:
            g = GENE_CANON_MAP.get(t.upper(), t)
            key = f"transfection:{g}"
            interventions[key] = ContextAssertion("present")
            ctrl_i[key] = "absent"
            components[g] = Component("intact")
            ctrl_comp[g] = "lost"
        return interventions, cytokines, components, ctrl_i, ctrl_c, ctrl_comp

    if mode == "cytokine":
        # Map immunoproteasome cytokine induction (PSMB8;PSMB9;PSMB10) cleanly to IFNG/TNF
        upper_t = {t.upper() for t in targets}
        if upper_t & {"PSMB8", "PSMB9", "PSMB10"}:
            cid_l = str(cond_id or "").lower()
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


def extract_ms_assay_from_row(row: Mapping[str, Any]) -> dict[str, str]:
    """Extract canonical 10-axis MS protocol dict from nested ``ms_assay`` or flat ``ms_*`` cols."""
    from .arrow_pool import _HITLIST_MS_AXIS_COLUMNS, canonicalize_hitlist_ms_assay_value

    ms_map: dict[str, str] = {}
    raw_ms = row.get("ms_assay")
    if isinstance(raw_ms, Mapping):
        for k, v in raw_ms.items():
            cv = canonicalize_hitlist_ms_assay_value(str(k), v)
            if cv:
                ms_map[str(k)] = cv
    for col_k, axis_k in _HITLIST_MS_AXIS_COLUMNS:
        if col_k in row:
            cv = canonicalize_hitlist_ms_assay_value(axis_k, row.get(col_k))
            if cv:
                ms_map.setdefault(axis_k, cv)
    return ms_map


def extract_ms_assay_by_sample(
    samples_table: Any,
) -> tuple[dict[int, dict[str, str]], dict[int, str]]:
    """Extract canonical 10-axis MS assay dicts and acquisition paradigms keyed by ``sample_id``."""
    from .arrow_pool import _HITLIST_MS_AXIS_COLUMNS
    from .ms_intensity_pairs import infer_ms_paradigm

    ms_by_s: dict[int, dict[str, str]] = {}
    par_by_s: dict[int, str] = {}
    if samples_table is None or int(samples_table.num_rows) == 0:
        return ms_by_s, par_by_s
    names = set(samples_table.schema.names)
    keep_cols = ["sample_id"] + [c for c, _ in _HITLIST_MS_AXIS_COLUMNS if c in names]
    sub = samples_table.select(keep_cols)
    for row in sub.to_pylist():
        sid = int(row["sample_id"])
        amap = extract_ms_assay_from_row(row)
        ms_by_s[sid] = amap
        par_by_s[sid] = infer_ms_paradigm(amap)
    return ms_by_s, par_by_s


@dataclass(frozen=True)
class SampleBiology:
    """Canonical biological state extracted from one Hitlist sample row."""

    components: dict[str, dict[str, Any]] = field(default_factory=dict)
    cytokines: dict[str, dict[str, Any]] = field(default_factory=dict)
    interventions: dict[str, dict[str, Any]] = field(default_factory=dict)
    enzyme: str | None = None
    cell_type: str | None = None
    delivery: str | None = None
    preparation: dict[str, float] = field(default_factory=dict)
    preparation_units: dict[str, str] = field(default_factory=dict)
    processing_pathway: str = ""

    def signature(self) -> tuple[Any, ...]:
        return offline_context_signature(
            interventions=self.interventions,
            cytokines=self.cytokines,
            components=self.components,
            enzyme=self.enzyme,
            preparation=self.preparation,
        )


def extract_sample_biology(
    row: Mapping[str, Any],
    *,
    include_perturbation_mapping: bool = False,
    delivery_override: str | None = None,
) -> SampleBiology:
    """Extract canonical biological state from a Hitlist sample or joined fact row."""
    active_toks = split_semicolon_tokens(row.get("active_machinery"))
    absent_toks = split_semicolon_tokens(row.get("absent_machinery"))

    enzyme = infer_processing_enzyme(
        raw_enzyme=row.get("enzyme") or row.get("digestion_enzyme"),
        active_toks=active_toks,
        dataset_id=str(row.get("dataset_id") or ""),
        run_group_id=str(row.get("run_group_id") or row.get("sample_key") or ""),
        processing_pathway=str(row.get("processing_pathway") or ""),
        raw_endpoint=str(row.get("endpoint") or ""),
    )

    cell_type = canonicalize_cell_type(
        cell_type=row.get("cell_type"),
        cell_line_name=row.get("cell_line_name"),
        source_tissue=row.get("source_tissue"),
    )
    delivery = canonicalize_delivery(
        row.get("delivery") or row.get("delivery_mode"),
        override=delivery_override,
        processing_pathway=row.get("processing_pathway"),
    )

    prep_vals: dict[str, float] = {}
    prep_units: dict[str, str] = {}
    for p_col, p_unit, require_nonneg in (
        ("temperature_c", "C", False),
        ("ph", "pH", False),
        ("incubation_time_min", "min", True),
    ):
        pv_num = row.get(p_col)
        if pv_num is not None:
            try:
                pv_f = float(pv_num)
            except (TypeError, ValueError):
                continue
            if math.isfinite(pv_f) and (not require_nonneg or pv_f >= 0.0):
                prep_vals[p_col] = pv_f
                prep_units[p_col] = p_unit
    conc_um = extract_enzyme_concentration_uM(
        str(row.get("sample_key") or row.get("run_group_id") or "")
    )
    if conc_um is not None and "concentration_uM" not in prep_vals:
        prep_vals["concentration_uM"] = conc_um
        prep_units["concentration_uM"] = "uM"

    comp_map: dict[str, dict[str, Any]] = {}
    raw_comp = row.get("components")
    if isinstance(raw_comp, dict) and raw_comp:
        comp_map.update(
            {
                str(k): (dict(v) if isinstance(v, dict) else {"state": str(v)})
                for k, v in raw_comp.items()
            }
        )

    intervs_map: dict[str, dict[str, Any]] = {}
    raw_int = row.get("interventions")
    if isinstance(raw_int, dict) and raw_int:
        intervs_map.update(
            {
                str(k): (dict(v) if isinstance(v, dict) else {"state": str(v)})
                for k, v in raw_int.items()
            }
        )

    cytos_map: dict[str, dict[str, Any]] = {}
    raw_cyto = row.get("cytokines")
    if isinstance(raw_cyto, dict) and raw_cyto:
        cytos_map.update(
            {
                str(k): (dict(v) if isinstance(v, dict) else {"state": str(v)})
                for k, v in raw_cyto.items()
            }
        )
    else:
        for tok in split_semicolon_tokens(raw_cyto):
            tu = tok.strip().upper()
            if tu and (not include_perturbation_mapping or is_canonical_cytokine_token(tu)):
                cytos_map[tu] = {"state": "present"}

    pmode = str(row.get("perturbation_mode") or "").strip().lower()
    ptarget = str(row.get("perturbation_target") or "").strip()
    skey = str(row.get("sample_key") or "").strip()

    if (
        include_perturbation_mapping
        and pmode
        and pmode not in ("none", "allotype_variant")
        and ptarget
    ):
        eff_target = (
            "MTOR"
            if (pmode == "inhibitor" and "torin" in f"{skey.lower()} {ptarget.lower()}")
            else ptarget
        )
        mapped = map_perturbation_to_context(eff_target, pmode, skey)
        if mapped is not None:
            i_m, cy_m, co_m, _, _, _ = mapped
            for k, v in i_m.items():
                intervs_map[k] = {"state": str(v.state)}
            for k, v in cy_m.items():
                cytos_map[k] = {"state": str(v.state)}
            for k, v in co_m.items():
                comp_map[k] = {"state": str(v.state)}

    pert_targets = {t.lower() for t in split_semicolon_tokens(ptarget)}
    for tok in active_toks:
        comp_map.setdefault(tok, {"state": "intact"})
    if pmode in _KO_PERTURBATION_MODES:
        for tok in absent_toks:
            if tok not in comp_map and (not pert_targets or tok.lower() in pert_targets):
                comp_map[tok] = {"state": "lost"}

    return SampleBiology(
        components=comp_map,
        cytokines=cytos_map,
        interventions=intervs_map,
        enzyme=enzyme,
        cell_type=cell_type,
        delivery=delivery,
        preparation=prep_vals,
        preparation_units=prep_units,
        processing_pathway=str(row.get("processing_pathway") or "").strip(),
    )


def extract_sample_biology_by_id(
    samples_table: Any,
) -> tuple[dict[int, dict[str, Any]], dict[int, tuple[Any, ...]]]:
    """Vectorized per-sample biological state + offline context signature table."""
    bio_by_s: dict[int, dict[str, Any]] = {}
    sig_by_s: dict[int, tuple[Any, ...]] = {}
    if samples_table is None or int(samples_table.num_rows) == 0:
        return bio_by_s, sig_by_s
    names = set(samples_table.schema.names)
    bio_cols = [
        c
        for c in (
            "sample_id",
            "sample_key",
            "dataset_id",
            "perturbation_mode",
            "perturbation_target",
            "active_machinery",
            "absent_machinery",
            "cytokines",
            "cell_line_name",
            "source_tissue",
            "processing_pathway",
            "digestion_enzyme",
            "delivery_mode",
            "temperature_c",
            "ph",
            "incubation_time_min",
        )
        if c in names
    ]
    if "sample_id" not in bio_cols:
        return bio_by_s, sig_by_s

    sub = samples_table.select(bio_cols)
    for row in sub.to_pylist():
        sid = int(row["sample_id"])
        bio = extract_sample_biology(row, include_perturbation_mapping=True)
        intervs_s = {k: str(v.get("state", "present")) for k, v in bio.interventions.items()}
        cytos_s = {k: str(v.get("state", "present")) for k, v in bio.cytokines.items()}
        comps_s = {
            k: str(v.get("state", "intact"))
            for k, v in bio.components.items()
            if str(v.get("state", "intact")) != "intact"
        }
        sig = offline_context_signature(
            interventions=bio.interventions,
            cytokines=bio.cytokines,
            components=bio.components,
            preparation=bio.preparation,
        )
        bio_by_s[sid] = {
            "interventions": intervs_s,
            "cytokines": cytos_s,
            "components": comps_s,
            "cell_type": bio.cell_type,
            "preparation": dict(bio.preparation),
            "preparation_units": dict(bio.preparation_units),
        }
        sig_by_s[sid] = sig
    return bio_by_s, sig_by_s


# ---------------------------------------------------------------------------
# Host APM/HLA perturbation token parsing (merged from modular_context.py)
# ---------------------------------------------------------------------------

PERTURBATION_KINDS = (
    "knockout",
    "knockdown",
    "inhibitor",
    "overexpression",
    "transduction",
    "transfection",
)

HLA_LOCUS_GENES = frozenset({"HLA-A", "HLA-B", "HLA-C", "HLA-E", "HLA-F", "HLA-G"})

APM_HOST_GENES = HLA_LOCUS_GENES | frozenset(
    {
        "B2M",
        "BATF3",
        "CALR",
        "CANX",
        "CD74",
        "CIITA",
        "CTSB",
        "CTSL",
        "CTSS",
        "CYBB",
        "ERAP1",
        "ERAP2",
        "GANAB",
        "HLA-DM",
        "HLA-DO",
        "HLA-DPA1",
        "HLA-DPB1",
        "HLA-DQA1",
        "HLA-DQB1",
        "HLA-DRA",
        "HLA-DRB1",
        "IFI30",
        "IRF2",
        "LGMN",
        "NLRC5",
        "PDIA3",
        "PSMB5",
        "PSMB8",
        "PSMB9",
        "PSMB10",
        "PSME1",
        "PSME2",
        "SEC22B",
        "SEC61",
        "SPPL3",
        "TAP1",
        "TAP2",
        "TAPBP",
        "TAPBPL",
        "TAX1BP1",
    }
)


def canonical_perturbation_gene(raw_gene: str) -> str | None:
    """Return canonical host APM/HLA gene token, or None for non-host constructs."""
    token = raw_gene.strip()
    if not token:
        return None
    upper_hyphen = token.upper().replace("_", "-")
    alias = {
        "TAPBPR": "TAPBPL",
        "ERAAP": "ERAP1",
        "GILT": "IFI30",
    }.get(upper_hyphen, upper_hyphen)
    return alias if alias in APM_HOST_GENES else None


def parse_gene_perturbation(claim_name: str) -> tuple[str, str] | None:
    """Parse ``<kind>:<gene>`` into ``(kind, canonical_gene)`` if it names a host APM/HLA gene."""
    if ":" not in claim_name:
        return None
    kind, rest = claim_name.split(":", 1)
    if kind not in PERTURBATION_KINDS:
        return None
    gene = canonical_perturbation_gene(rest)
    if gene is None:
        return None
    return kind, gene


def supported_perturbation_genes(interventions: Sequence[str]) -> tuple[str, ...]:
    """Return sorted canonical host APM/HLA genes backed by configured interventions."""
    genes = set()
    for item in interventions:
        parsed = parse_gene_perturbation(item)
        if parsed is not None:
            genes.add(parsed[1])
    return tuple(sorted(genes))


def is_supported_gene_perturbation(
    claim_name: str, supported_genes: Sequence[str] | set[str] | frozenset[str]
) -> bool:
    parsed = parse_gene_perturbation(claim_name)
    return parsed is not None and parsed[1] in supported_genes


# ---------------------------------------------------------------------------
# Biological T-cell context mapping (merged from tcell_context_mapping.py)
# ---------------------------------------------------------------------------


def infer_tcell_biological_context(
    *,
    tcell_family: str | None = None,
    antigen_format: str | None = None,
    disease: str | None = None,
    in_vivo_process: str | None = None,
    effector_culture: str | None = None,
    in_vitro_process: str | None = None,
    effector_cell: str | None = None,
    apc_name: str | None = None,
    existing_delivery: str = "unknown",
) -> dict[str, str | None]:
    """Infer canonical biological T-cell context fields from raw Hitlist/IEDB/CEDAR strings."""
    fam = str(tcell_family or "").strip().lower()
    afmt = str(antigen_format or "").strip().lower()
    dis = f"{disease or ''} {in_vivo_process or ''}".strip().lower()
    cult = (
        f"{effector_culture or ''} {in_vitro_process or ''} {effector_cell or ''}".strip().lower()
    )
    apc = str(apc_name or "").strip().lower()

    apc_ctx: str | None = None
    if fam == "pmhc_multimer":
        apc_ctx = "none_multimer"
    elif "t2" in apc:
        apc_ctx = "t2_tap_deficient"
    elif "dendritic" in apc or "modc" in apc or apc == "dc":
        apc_ctx = "modc"
    elif "pbmc" in apc:
        apc_ctx = "pbmc"
    elif any(k in apc for k in ("c1r", "k-562", "k562", "721", "hek293", "tisi", "monoallelic")):
        apc_ctx = "monoallelic_line"
    elif any(k in apc for k in ("b cell", "b_cell", "lcl", "lymphoblast")):
        apc_ctx = "b_lcl"
    elif any(k in apc for k in ("melanoma", "tumor", "carcinoma", "cancer")):
        apc_ctx = "tumor_target"

    delivery = (
        existing_delivery if existing_delivery and existing_delivery != "unknown" else "unknown"
    )
    if delivery == "unknown":
        if fam == "pmhc_multimer":
            delivery = "preformed_pmhc"
        elif any(k in afmt for k in ("peptide", "synthetic")):
            delivery = "peptide"
        elif any(k in afmt for k in ("protein", "lysate", "recombinant")):
            delivery = "protein"
        elif any(k in afmt for k in ("virus", "viral", "mrna", "dna", "organism", "cell", "tumor")):
            delivery = "endogenous"
        elif apc_ctx == "t2_tap_deficient":
            delivery = "peptide"

    exposure: str | None = None
    if dis:
        if any(k in dis for k in ("vaccin", "immuniz", "adjuvant")):
            exposure = "vaccination"
        elif any(
            k in dis
            for k in (
                "melanoma",
                "carcinoma",
                "cancer",
                "tumor",
                "leukemia",
                "lymphoma",
                "sarcoma",
                "glioma",
                "myeloma",
                "neoplasm",
            )
        ):
            exposure = "cancer"
        elif any(
            k in dis
            for k in (
                "diabetes",
                "sclerosis",
                "eae",
                "arthritis",
                "lupus",
                "celiac",
                "narcolepsy",
                "autoimmun",
                "psoriasis",
                "vitiligo",
            )
        ):
            exposure = "autoimmunity"
        elif any(k in dis for k in ("allergy", "pollen", "asthma", "transplant", "graft")):
            exposure = "allergy_or_transplant"
        elif any(
            k in dis
            for k in (
                "covid",
                "sars",
                "hepatitis",
                "hiv",
                "dengue",
                "influenza",
                "ebv",
                "cmv",
                "tuberculosis",
                "chickenpox",
                "zika",
                "malaria",
                "viral",
                "infect",
                "virus",
                "bacter",
            )
        ):
            exposure = "infection"
        elif "healthy" in dis or "naive" in dis or "normal" in dis:
            exposure = "healthy_naive"

    protocol: str | None = None
    if cult:
        if any(k in cult for k in ("direct ex vivo", "ex vivo", "fresh")):
            protocol = "direct_ex_vivo"
        elif any(k in cult for k in ("clone", "hybridoma", "jurkat", "t cell line")):
            protocol = "clone_or_hybridoma"
        elif any(k in cult for k in ("prim", "naive")):
            protocol = "in_vitro_primed"
        elif any(
            k in cult
            for k in ("restimul", "in vitro", "short term", "expanded", "til", "tumor infiltrating")
        ):
            protocol = "in_vitro_restimulated"

    return {
        "delivery": delivery,
        "in_vivo_exposure": exposure,
        "culture_protocol": protocol,
        "apc_context": apc_ctx,
    }


def enrich_tcell_observation_context(
    obs: Any,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Any:
    """Populate biological T-cell context fields without overwriting already-set values."""
    from dataclasses import replace as _dc_replace

    if obs.endpoint != "tcell_response":
        return obs
    prov = dict(obs.provenance or {})
    if extra_meta:
        prov.update(extra_meta)
    inferred = infer_tcell_biological_context(
        tcell_family=obs.tcell_track.family if obs.tcell_track is not None else None,
        antigen_format=prov.get("antigen_format"),
        disease=prov.get("disease"),
        in_vivo_process=prov.get("in_vivo_process"),
        effector_culture=prov.get("effector_culture_condition"),
        in_vitro_process=prov.get("in_vitro_process_type"),
        effector_cell=prov.get("effector_cell_raw") or prov.get("effector_name"),
        apc_name=prov.get("apc_name_raw") or prov.get("apc_name") or obs.context.cell_type,
        existing_delivery=obs.context.delivery,
    )
    new_ctx = _dc_replace(
        obs.context,
        delivery=str(inferred["delivery"] or obs.context.delivery),
        in_vivo_exposure=(
            obs.context.in_vivo_exposure
            if obs.context.in_vivo_exposure is not None
            else inferred["in_vivo_exposure"]
        ),
        culture_protocol=(
            obs.context.culture_protocol
            if obs.context.culture_protocol is not None
            else inferred["culture_protocol"]
        ),
        apc_context=(
            obs.context.apc_context
            if obs.context.apc_context is not None
            else inferred["apc_context"]
        ),
    )
    return _dc_replace(obs, context=new_ctx)
