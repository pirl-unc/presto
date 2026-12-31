"""Source-backed TRAIN-only cross-condition APC selectivity, pair calibration, and yield ordering.

Combines three complementary signals strictly from admitted TRAIN elution observations:
1. Within-study multi-arm repertoire selectivity & BA-matched pair condition contrasts:
       [(logit(x_A | C_1) - logit(x_A | C_2)) - (logit(x_B | C_1) - logit(x_B | C_2))] > 0
   Including:
   - exclusive positive peptides across sibling arms of multi-arm studies,
   - BA-matched (positive, background) pairs under original vs sibling-arm APC (`apc-shuffle`),
   - BA-matched (positive, background) pairs under original vs stripped APC (`apc-unknown`).
   Intrinsic binding and pure condition intercepts cancel identically.
2. Calibrated two-sided hinged counterfactual ordering on configured host APM/HLA gene
   perturbations and cytokines (KO < KD < WT < KO+rescue < OE; IFNG absent < unknown < present).
3. Cross-locus HLA orthogonality (`signed_dir = 0.0`): HLA-A/B/C perturbations have zero effect
   on non-matching Class-I loci (preventing endogenous HLA-A/C KO from penalizing HLA-B rescue).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch.nn import functional as F

from ..data.modular import Component, Context, ContextAssertion, Exposure
from ..data.biological_context import (
    HLA_LOCUS_GENES,
    parse_gene_perturbation,
    supported_perturbation_genes,
)
from .processing_pairs import PAIR_KEY
from .v8_helpers import (
    QUANT_CONTRAST_KEY as QUANT_CONTRAST_KEY,
    apm_gene_direction,
    factor_classes,
    study_of,
)

APC_POOL_CACHE_VERSION = 4

# Biologically validated cytokine -> MHC presentation upregulator scope.
# Excludes IL2 (T-cell proliferation/survival cytokine, not an APC MHC upregulator).
_CYTOKINE_YIELD_CLASSES: dict[str, tuple[str, ...]] = {
    "IFNG": ("I", "II"),
    "TNFA": ("I",),
    "GMCSF": ("II",),
    "IL4": ("II",),
}
# Repertoire trimmers/editors remodel sequence & length specificity rather than collapsing
# uniform bulk surface yield (e.g. ERAP1/2 KO rescues long 10-25mer peptides; TAPBPR edits
# kinetically in non-ER compartments). Supervise them via selectivity & quant FC, not flat yield.
_REPERTOIRE_EDITOR_GENES: frozenset[str] = frozenset({"ERAP1", "ERAP2", "TAPBPL", "TAPBPR"})


def _active_apc_signature(
    context,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Canonical tuple of active (`present` or `absent`) interventions and cytokines."""
    interv = {}
    for k, v in context.interventions.items():
        if v.state == "present":
            interv[k] = "present"
    for k, v in context.intervention_overrides.items():
        if v.state == "present":
            interv[k] = "present"
        else:
            interv.pop(k, None)

    cyto = {}
    for k, v in context.cytokines.items():
        if v.state in ("present", "absent"):
            cyto[k] = v.state
    for k, v in context.cytokine_overrides.items():
        if v.state in ("present", "absent"):
            cyto[k] = v.state
        else:
            cyto.pop(k, None)
    return tuple(sorted(interv.items())), tuple(sorted(cyto.items()))


def _present_only_signature(context) -> tuple[tuple[str, ...], tuple[str, ...]]:
    interv, cyto = _active_apc_signature(context)
    present_i = tuple(k for k, s in interv if s == "present")
    present_c = tuple(k for k, s in cyto if s == "present")
    return present_i, present_c


def _has_any_apc_context(context) -> bool:
    return bool(
        context.cell_type is not None
        or context.cell_type_override is not None
        or context.components
        or context.component_overrides
        or context.cytokines
        or context.cytokine_overrides
        or context.interventions
        or context.intervention_overrides
        or context.processing_pathways
        or context.pathway_overrides
    )


def _strip_all_apc(row):
    return replace(
        row,
        context=replace(
            row.context,
            components={},
            component_overrides={},
            cell_type=None,
            cell_type_override=None,
            cytokines={},
            cytokine_overrides={},
            interventions={},
            intervention_overrides={},
            processing_pathways={},
            pathway_overrides={},
        ),
    )


def _copy_full_apc(row, donor_context):
    return replace(
        row,
        context=replace(
            row.context,
            components=dict(donor_context.components),
            component_overrides=dict(donor_context.component_overrides),
            cell_type=donor_context.cell_type,
            cell_type_override=donor_context.cell_type_override,
            cytokines=dict(donor_context.cytokines),
            cytokine_overrides=dict(donor_context.cytokine_overrides),
            interventions=dict(donor_context.interventions),
            intervention_overrides=dict(donor_context.intervention_overrides),
            processing_pathways=dict(donor_context.processing_pathways),
            pathway_overrides=dict(donor_context.pathway_overrides),
        ),
    )


def _mhc_groove_signature(row) -> tuple[str, str] | None:
    classes = {m.class_override or m.mhc_class for m in row.mhc}
    if len(classes) != 1:
        return None
    cls = next(iter(classes))
    if cls not in ("I", "II"):
        return None
    grooves = sorted({f"{m.groove1}|{m.groove2}" for m in row.mhc})
    if not grooves:
        return None
    digest = hashlib.sha256(";".join(grooves).encode()).hexdigest()[:16]
    return cls, digest


def _single_hla_locus(row) -> str | None:
    """Return `HLA-A`, `HLA-B`, or `HLA-C` if all candidates belong to one Class-I locus."""
    loci = set()
    for m in row.mhc:
        if (m.class_override or m.mhc_class) != "I":
            return None
        alleles = (m.provenance or {}).get("catalog_alleles") or ()
        if not alleles:
            return None
        for allele in alleles:
            for locus in ("HLA-A", "HLA-B", "HLA-C"):
                if allele.startswith(locus + "*"):
                    loci.add(locus)
    return next(iter(loci)) if len(loci) == 1 else None


def _apply_apc_condition(
    row,
    interventions: dict[str, str],
    cytokines: dict[str, str],
    components: dict[str, str] | None = None,
    pathways: dict[str, str] | None = None,
):
    ctx_kwargs: dict = {
        "interventions": {k: ContextAssertion(v) for k, v in interventions.items()},
        "intervention_overrides": {},
        "cytokines": {k: Exposure(v) for k, v in cytokines.items()},
        "cytokine_overrides": {},
    }
    if components is not None:
        ctx_kwargs["components"] = {k: Component(v) for k, v in components.items()}
        ctx_kwargs["component_overrides"] = {}
    if pathways is not None:
        ctx_kwargs["processing_pathways"] = {k: ContextAssertion(v) for k, v in pathways.items()}
        ctx_kwargs["pathway_overrides"] = {}
    return replace(row, context=replace(row.context, **ctx_kwargs))


class APCContrastPool:
    """Deterministic TRAIN-only pool for cross-condition selectivity and yield ordering."""

    _PARQUET_FAST_FILTER_MIN_ROWS = 50_000

    def __init__(self, index, config):
        self.selectivity_buckets: dict[str, list] = defaultdict(list)
        self.yield_buckets: dict[str, list] = defaultdict(list)
        self.quant_buckets: dict[str, list] = defaultdict(list)
        self.auxiliary_indices: set[int] = set()

        by_study: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(list))
        by_groove: dict[tuple[str, str], dict] = defaultdict(lambda: defaultdict(list))
        by_class_unperturbed: dict[str, list[int]] = defaultdict(list)
        by_hla_locus: dict[str, list[int]] = defaultdict(list)
        by_present_claim: dict[tuple[str, str], list[int]] = defaultdict(list)
        train_pos_by_id: dict[str, int] = {}
        pep_by_idx: dict[int, str] = {}
        study_arm_donor_idx: dict[tuple[str, str], dict[tuple, int]] = defaultdict(dict)
        aux_pairs: list[tuple[int, int, str, str | None, tuple]] = []
        keep_pos_by_id = True

        if hasattr(index, "iter_indices") and hasattr(index, "metadata"):
            if hasattr(index, "verify_files"):
                index.verify_files()
            _meta_fn = (
                index.metadata_unchecked if hasattr(index, "metadata_unchecked") else index.metadata
            )
            sel = [
                i
                for i in range(len(index))
                if (m := _meta_fn(i)).split == "train"
                and m.endpoint == "elution_observation"
                and m.source != "hitlist_elution_refresh_v41"
            ]
            # Fast Parquet pre-filter for multi-million-row corpora: avoid hydrating millions
            # of unperturbed rows when only perturbed studies + a balanced unperturbed reservoir
            # contribute to APC contrasts (cuts 5M-row init from ~35 min / 15 GB to ~10 s / 200 MB).
            parquet_rows = getattr(index, "_parquet_rows", None)
            offsets = getattr(index, "offsets", None)
            if len(sel) > self._PARQUET_FAST_FILTER_MIN_ROWS and parquet_rows and offsets:
                perturbed_sel: list[int] = []
                perturbed_studies: set[str] = set()
                has_pair_key = False
                unpert_by_study: dict[str, list[int]] = defaultdict(list)
                unpert_by_cls: dict[str, list[int]] = defaultdict(list)
                for i in sel:
                    path_i, row_idx_i = offsets[i]
                    arr_i = parquet_rows.get(path_i)
                    if arr_i is None:
                        perturbed_sel.append(i)
                        has_pair_key = True
                        continue
                    raw_s = arr_i[row_idx_i].as_py()
                    if PAIR_KEY in raw_s:
                        has_pair_key = True
                        perturbed_sel.append(i)
                        continue
                    is_pert = (
                        QUANT_CONTRAST_KEY in raw_s
                        or (
                            ('"interventions":{' in raw_s and '"interventions":{}' not in raw_s)
                            or (
                                '"interventions": {' in raw_s and '"interventions": {}' not in raw_s
                            )
                        )
                        or (
                            ('"cytokines":{' in raw_s and '"cytokines":{}' not in raw_s)
                            or ('"cytokines": {' in raw_s and '"cytokines": {}' not in raw_s)
                        )
                        or (
                            '"intervention_overrides":{' in raw_s
                            and '"intervention_overrides":{}' not in raw_s
                        )
                        or (
                            '"cytokine_overrides":{' in raw_s
                            and '"cytokine_overrides":{}' not in raw_s
                        )
                    )
                    m_i = _meta_fn(i)
                    if is_pert:
                        perturbed_sel.append(i)
                        if m_i.study:
                            perturbed_studies.add(str(m_i.study))
                    else:
                        if m_i.study:
                            unpert_by_study[str(m_i.study)].append(i)
                        cls_tag = ",".join(sorted(str(c) for c in m_i.mhc_classes if c))
                        unpert_by_cls[cls_tag].append(i)
                if not has_pair_key:
                    keep_pos_by_id = False
                    chosen: set[int] = set(perturbed_sel)
                    # Keep up to 1,024 matched unperturbed rows per perturbed multi-arm study
                    for st_id in perturbed_studies:
                        cand_s = unpert_by_study.get(st_id, ())
                        if len(cand_s) <= 1024:
                            chosen.update(cand_s)
                        else:
                            stride_s = max(1, len(cand_s) // 1024)
                            chosen.update(cand_s[::stride_s][:1024])
                    # Keep a balanced deterministic unperturbed reservoir (8,192 per class)
                    for cand_c in unpert_by_cls.values():
                        if len(cand_c) <= 8192:
                            chosen.update(cand_c)
                        else:
                            stride_c = max(1, len(cand_c) // 8192)
                            chosen.update(cand_c[::stride_c][:8192])
                    sel = sorted(chosen)
            row_iter = index.iter_indices(sel)
        else:
            row_iter = enumerate(index)
        for idx, row in row_iter:
            if row.split != "train":
                continue
            if QUANT_CONTRAST_KEY in row.provenance:
                self.auxiliary_indices.add(idx)
                qmeta = row.provenance[QUANT_CONTRAST_KEY]
                prov = row.provenance or {}
                ds_scope = str(
                    qmeta.get("dataset_id")
                    or prov.get("dataset_id")
                    or qmeta.get("study_id")
                    or prov.get("study_id")
                    or row.source
                    or ""
                ).strip()
                study_scope = str(qmeta.get("study_id") or prov.get("study_id") or "").strip()
                cal_mode = str(qmeta.get("calibration_mode") or "absolute").strip()
                raw_plex = str(qmeta.get("plex_id") or ds_scope or "default_plex").strip()
                plex_id = f"{ds_scope}::{study_scope}::{cal_mode}::{raw_plex}"
                fc = float(qmeta["target_log2_fc"])
                ctrl_i = dict(qmeta.get("control_interventions") or {})
                ctrl_c = dict(qmeta.get("control_cytokines") or {})
                ctrl_comp_raw = qmeta.get("control_components")
                ctrl_path_raw = qmeta.get("control_pathways")
                extra_meta = {
                    "calibration_mode": cal_mode,
                    "dataset_id": ds_scope,
                    "study_id": study_scope,
                    "fc_censor_status": str(qmeta.get("fc_censor_status") or "exact"),
                    "weight": float(qmeta.get("weight", 1.0)),
                    "control_components": (
                        dict(ctrl_comp_raw) if isinstance(ctrl_comp_raw, dict) else None
                    ),
                    "control_pathways": (
                        dict(ctrl_path_raw) if isinstance(ctrl_path_raw, dict) else None
                    ),
                }
                self.quant_buckets[plex_id].append((idx, fc, ctrl_i, ctrl_c, extra_meta))
                continue
            if PAIR_KEY in row.provenance:
                classes = {m.class_override or m.mhc_class for m in row.mhc}
                if len(classes) == 1 and next(iter(classes)) in ("I", "II"):
                    cls = next(iter(classes))
                    study = study_of(row.provenance)
                    cond_key = _active_apc_signature(row.context)
                    aux_pairs.append(
                        (idx, -1, cls, str(study) if study is not None else None, cond_key)
                    )
                continue
            if row.endpoint != "elution_observation" or row.value != 1.0 or row.qualifier != "=":
                continue
            if keep_pos_by_id:
                train_pos_by_id[row.observation_id] = idx
            pep_by_idx[idx] = row.peptide
            gsig = _mhc_groove_signature(row)
            if gsig is None:
                continue
            cls, _ = gsig
            present_i, present_c = _present_only_signature(row.context)
            cond_key = (present_i, present_c)

            study = study_of(row.provenance)
            if study is not None:
                skey = (cls, str(study))
                by_study[skey][cond_key].append(idx)
                active_sig = _active_apc_signature(row.context)
                study_arm_donor_idx[skey].setdefault(active_sig, idx)
            by_groove[gsig][cond_key].append(idx)

            if not present_i and not present_c:
                by_class_unperturbed[cls].append(idx)
                locus = _single_hla_locus(row)
                if locus is not None:
                    by_hla_locus[locus].append(idx)

            for claim in present_i:
                by_present_claim[(cls, f"intervention:{claim}")].append(idx)
            for cyto in present_c:
                by_present_claim[(cls, f"cytokine:{cyto}")].append(idx)

        def _cond_dicts(cond_key):
            pi, pc = cond_key
            return {k: "present" for k in pi}, {k: "present" for k in pc}

        def _pep_of(i: int) -> str:
            p = pep_by_idx.get(i)
            return p if p is not None else index[i].peptide

        def _register_arm_contrasts(arms_map, *, max_pairs_per_arm: int, only_missing: bool):
            conds = sorted(arms_map.keys())
            if len(conds) < 2:
                return
            pep_sets = {c: {_pep_of(i) for i in arms_map[c]} for c in conds}
            for i_a in range(len(conds)):
                for i_b in range(i_a + 1, len(conds)):
                    ca, cb = conds[i_a], conds[i_b]
                    diff_factors = (set(ca[0]) ^ set(cb[0])) | {
                        f"cytokine:{c}" for c in (set(ca[1]) ^ set(cb[1]))
                    }
                    if not diff_factors:
                        continue
                    target_factors = [
                        f
                        for f in sorted(diff_factors)
                        if not (only_missing and self.selectivity_buckets.get(f))
                    ]
                    if not target_factors:
                        continue
                    excl_a = [idx for idx in arms_map[ca] if _pep_of(idx) not in pep_sets[cb]]
                    excl_b = [idx for idx in arms_map[cb] if _pep_of(idx) not in pep_sets[ca]]
                    if not excl_a or not excl_b:
                        continue
                    ia_dict, ca_dict = _cond_dicts(ca)
                    ib_dict, cb_dict = _cond_dicts(cb)
                    n_pairs = min(max(len(excl_a), len(excl_b)), max_pairs_per_arm)
                    pairs = [
                        (
                            "arm_swap",
                            excl_a[k % len(excl_a)],
                            excl_b[k % len(excl_b)],
                            ia_dict,
                            ca_dict,
                            ib_dict,
                            cb_dict,
                        )
                        for k in range(n_pairs)
                    ]
                    for factor in target_factors:
                        self.selectivity_buckets[factor].extend(pairs)

        # Primary: strictly within-study multi-arm contrasts (zero cross-study confounding)
        for _, arms_map in sorted(by_study.items()):
            _register_arm_contrasts(arms_map, max_pairs_per_arm=256, only_missing=False)

        # Fallback ONLY for single-arm factors absent from multi-arm studies (e.g. HLA-DM)
        for _, arms_map in sorted(by_groove.items()):
            unperturbed = ((), ())
            if unperturbed not in arms_map or len(arms_map) < 2:
                continue
            sub_map = {k: v for k, v in arms_map.items() if k == unperturbed or k[0] or k[1]}
            _register_arm_contrasts(sub_map, max_pairs_per_arm=64, only_missing=True)

        # BA-matched TRAIN pair condition contrasts: original > apc-shuffle & original > apc-unknown
        unknown_by_study: dict[tuple[str, str], list] = defaultdict(list)
        shuffle_by_study: dict[tuple[str, str], list] = defaultdict(list)
        for bg_idx, _, cls, study_str, _ in aux_pairs:
            bg_row = index[bg_idx]
            pos_idx = train_pos_by_id.get(bg_row.provenance[PAIR_KEY])
            if pos_idx is None:
                continue
            pos_row = index[pos_idx]
            skey = (cls, study_str or "nostudy")
            if _has_any_apc_context(pos_row.context):
                if len(unknown_by_study[skey]) < 128:
                    unknown_by_study[skey].append(("pair_vs_unknown", pos_idx, bg_idx))
            if study_str is not None:
                arms = study_arm_donor_idx.get((cls, study_str), {})
                if len(arms) >= 2:
                    pos_sig = _active_apc_signature(pos_row.context)
                    for other_sig, donor_idx in sorted(arms.items()):
                        if other_sig != pos_sig and len(shuffle_by_study[skey]) < 192:
                            shuffle_by_study[skey].append(
                                ("pair_vs_sibling", pos_idx, bg_idx, donor_idx)
                            )
        for cls in ("I", "II"):
            unk_items = [
                item
                for (c, _), items in sorted(unknown_by_study.items())
                if c == cls
                for item in items
            ]
            if unk_items:
                self.selectivity_buckets[f"pair_vs_unknown:{cls}"].extend(unk_items)
            shuf_items = [
                item
                for (c, _), items in sorted(shuffle_by_study.items())
                if c == cls
                for item in items
            ]
            if shuf_items:
                self.selectivity_buckets[f"pair_vs_sibling:{cls}"].extend(shuf_items)

        # Signed counterfactual yield buckets + HLA cross-locus orthogonality
        configured_interventions = set(config.interventions)
        exempt_editors = bool(getattr(config, "apc_expressive_asinh", False))
        for claim in config.interventions:
            parsed = parse_gene_perturbation(claim)
            if parsed is None:
                continue
            kind, gene = parsed
            if exempt_editors and gene in _REPERTOIRE_EDITOR_GENES:
                continue
            polarity = apm_gene_direction(gene)
            sign = (-1.0 if kind in ("knockout", "knockdown", "inhibitor") else 1.0) * polarity
            severity = 0.5 if kind in ("knockdown", "inhibitor") else 1.0
            if gene in HLA_LOCUS_GENES:
                pool = by_hla_locus.get(gene, [])
                if not pool and gene == "HLA-B":
                    pool = by_present_claim.get(("I", f"intervention:{claim}"), [])
                for idx in pool[:256]:
                    if kind in ("knockout", "knockdown", "inhibitor"):
                        self.yield_buckets[f"gene:{gene}"].append(
                            (idx, {claim: "present"}, {}, {}, {}, -1.0 * severity)
                        )
                    else:
                        ko_claim = f"knockout:{gene}"
                        self.yield_buckets[f"gene:{gene}"].append(
                            (idx, {claim: "present"}, {}, {}, {}, 1.0)
                        )
                        if ko_claim in configured_interventions:
                            rescue_i = {ko_claim: "present", claim: "present"}
                            self.yield_buckets[f"gene:{gene}:rescue"].append(
                                (idx, rescue_i, {}, {}, {}, 0.6)
                            )
                            self.yield_buckets[f"gene:{gene}:oe_vs_rescue"].append(
                                (idx, {claim: "present"}, {}, rescue_i, {}, 0.4)
                            )
                # Cross-locus orthogonality: non-matching Class-I loci stay invariant
                for other_locus in sorted(HLA_LOCUS_GENES - {gene}):
                    for idx in by_hla_locus.get(other_locus, [])[:128]:
                        self.yield_buckets[f"hla_orth:{gene}_on_{other_locus}"].append(
                            (idx, {claim: "present"}, {}, {}, {}, 0.0)
                        )
                continue

            allowed_classes = factor_classes(gene)
            cfg_mhc_classes = getattr(config, "mhc_classes", ("I", "II"))
            is_tap_gene = gene in ("TAP1", "TAP2")
            for cls in allowed_classes:
                if cls not in cfg_mhc_classes:
                    continue
                claim_rows = by_present_claim.get((cls, f"intervention:{claim}"), [])
                ref_rows = by_class_unperturbed.get(cls, [])
                candidates = (claim_rows[:128] + ref_rows[:128])[:256]
                for idx in candidates:
                    # ER signal-peptide / hydrophobic TEIPP candidates escape TAP1/TAP2 KO;
                    # never enforce a flat negative TAP-KO yield prior on them.
                    if exempt_editors and is_tap_gene and cls == "I":
                        if _looks_like_teipp_or_signal(index[idx]):
                            continue
                    self.yield_buckets[f"gene:{gene}"].append(
                        (idx, {claim: "present"}, {}, {}, {}, sign * severity)
                    )

        # Complete adjacent KO < KD < WT < OE severity ladder inside each gene's yield bucket
        if getattr(config, "elution_shared_processing", False):
            for gene in supported_perturbation_genes(config.interventions):
                if exempt_editors and gene in _REPERTOIRE_EDITOR_GENES:
                    continue
                if gene in HLA_LOCUS_GENES:
                    pool = by_hla_locus.get(gene, [])[:128]
                    for idx in pool:
                        self.yield_buckets[f"gene:{gene}"].append(
                            (
                                idx,
                                {f"knockout:{gene}": "present"},
                                {},
                                {f"knockdown:{gene}": "present"},
                                {},
                                -0.5,
                            )
                        )
                        self.yield_buckets[f"gene:{gene}"].append(
                            (idx, {f"knockdown:{gene}": "present"}, {}, {}, {}, -0.5)
                        )
                        self.yield_buckets[f"gene:{gene}"].append(
                            (idx, {f"overexpression:{gene}": "present"}, {}, {}, {}, 0.8)
                        )
                    continue
                polarity = apm_gene_direction(gene)
                cfg_mhc_classes = getattr(config, "mhc_classes", ("I", "II"))
                is_tap_gene = gene in ("TAP1", "TAP2")
                for cls in factor_classes(gene):
                    if cls not in cfg_mhc_classes:
                        continue
                    for idx in by_class_unperturbed.get(cls, [])[:128]:
                        if exempt_editors and is_tap_gene and cls == "I":
                            if _looks_like_teipp_or_signal(index[idx]):
                                continue
                        self.yield_buckets[f"gene:{gene}"].append(
                            (
                                idx,
                                {f"knockout:{gene}": "present"},
                                {},
                                {f"knockdown:{gene}": "present"},
                                {},
                                -0.5 * polarity,
                            )
                        )
                        self.yield_buckets[f"gene:{gene}"].append(
                            (
                                idx,
                                {f"knockdown:{gene}": "present"},
                                {},
                                {},
                                {},
                                -0.5 * polarity,
                            )
                        )
                        self.yield_buckets[f"gene:{gene}"].append(
                            (
                                idx,
                                {f"overexpression:{gene}": "present"},
                                {},
                                {},
                                {},
                                0.8 * polarity,
                            )
                        )

        # Combined endogenous HLA-A+C KO orthogonality on HLA-B rows
        if {"knockout:HLA-A", "knockout:HLA-C"} <= configured_interventions:
            for idx in by_hla_locus.get("HLA-B", [])[:128]:
                self.yield_buckets["hla_orth:AC_on_HLA-B"].append(
                    (
                        idx,
                        {"knockout:HLA-A": "present", "knockout:HLA-C": "present"},
                        {},
                        {},
                        {},
                        0.0,
                    )
                )

        cfg_mhc_classes = getattr(config, "mhc_classes", ("I", "II"))
        for cytokine in config.cytokines:
            cyto_classes = _CYTOKINE_YIELD_CLASSES.get(cytokine.strip().upper(), ())
            for cls in cfg_mhc_classes:
                if cls not in cyto_classes:
                    continue
                cyto_rows = by_present_claim.get((cls, f"cytokine:{cytokine}"), [])
                ref_rows = by_class_unperturbed.get(cls, [])
                candidates = (cyto_rows[:128] + ref_rows[:128])[:256]
                for idx in candidates:
                    self.yield_buckets[f"cytokine:{cytokine}"].append(
                        (idx, {}, {cytokine: "present"}, {}, {}, 0.65)
                    )
                    self.yield_buckets[f"cytokine:{cytokine}"].append(
                        (idx, {}, {}, {}, {cytokine: "absent"}, 0.35)
                    )

        self.selectivity_keys = tuple(sorted(k for k, v in self.selectivity_buckets.items() if v))
        self.yield_keys = tuple(sorted(k for k, v in self.yield_buckets.items() if v))
        self.quant_keys = tuple(sorted(k for k, v in self.quant_buckets.items() if v))
        self.counts = {
            "selectivity_factors": len(self.selectivity_keys),
            "selectivity_pairs": sum(
                len(self.selectivity_buckets[k]) for k in self.selectivity_keys
            ),
            "yield_factors": len(self.yield_keys),
            "yield_items": sum(len(self.yield_buckets[k]) for k in self.yield_keys),
            "quant_plexes": len(self.quant_keys),
            "quant_items": sum(len(self.quant_buckets[k]) for k in self.quant_keys),
        }

    @staticmethod
    def cache_key(index, config) -> str | None:
        corpus_key = getattr(index, "corpus_cache_key", None)
        if not corpus_key:
            return None
        sig = {
            "version": APC_POOL_CACHE_VERSION,
            "corpus_cache_key": str(corpus_key),
            "mhc_classes": list(getattr(config, "mhc_classes", ())),
            "interventions": sorted(getattr(config, "interventions", ())),
            "cytokines": sorted(getattr(config, "cytokines", ())),
            "elution_shared_processing": bool(getattr(config, "elution_shared_processing", False)),
            "apc_expressive_asinh": bool(getattr(config, "apc_expressive_asinh", False)),
        }
        return hashlib.sha256(
            json.dumps(sig, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def to_cache_dict(self, *, cache_key: str) -> dict[str, Any]:
        return {
            "version": APC_POOL_CACHE_VERSION,
            "cache_key": cache_key,
            "selectivity_buckets": {k: list(v) for k, v in self.selectivity_buckets.items() if v},
            "yield_buckets": {k: list(v) for k, v in self.yield_buckets.items() if v},
            "quant_buckets": {k: list(v) for k, v in self.quant_buckets.items() if v},
            "auxiliary_indices": sorted(self.auxiliary_indices),
        }

    @classmethod
    def from_cache_dict(cls, payload: dict[str, Any], *, expected_key: str) -> APCContrastPool:
        if (
            not isinstance(payload, dict)
            or payload.get("version") != APC_POOL_CACHE_VERSION
            or payload.get("cache_key") != expected_key
        ):
            raise ValueError("APCContrastPool cache key/version mismatch")
        obj = cls.__new__(cls)
        obj.selectivity_buckets = defaultdict(
            list, {k: [tuple(x) for x in v] for k, v in payload["selectivity_buckets"].items()}
        )
        obj.yield_buckets = defaultdict(
            list, {k: [tuple(x) for x in v] for k, v in payload["yield_buckets"].items()}
        )
        obj.quant_buckets = defaultdict(
            list, {k: [tuple(x) for x in v] for k, v in payload["quant_buckets"].items()}
        )
        obj.auxiliary_indices = set(int(x) for x in payload["auxiliary_indices"])
        obj.selectivity_keys = tuple(sorted(k for k, v in obj.selectivity_buckets.items() if v))
        obj.yield_keys = tuple(sorted(k for k, v in obj.yield_buckets.items() if v))
        obj.quant_keys = tuple(sorted(k for k, v in obj.quant_buckets.items() if v))
        obj.counts = {
            "selectivity_factors": len(obj.selectivity_keys),
            "selectivity_pairs": sum(len(obj.selectivity_buckets[k]) for k in obj.selectivity_keys),
            "yield_factors": len(obj.yield_keys),
            "yield_items": sum(len(obj.yield_buckets[k]) for k in obj.yield_keys),
            "quant_plexes": len(obj.quant_keys),
            "quant_items": sum(len(obj.quant_buckets[k]) for k in obj.quant_keys),
        }
        return obj

    @classmethod
    def load_or_build(
        cls,
        index,
        config,
        *,
        cache_dir: str | Path | None = None,
    ) -> APCContrastPool:
        raw_dir = (
            cache_dir
            if cache_dir is not None
            else (os.environ.get("PRESTO_POOL_CACHE_DIR", "").strip() or None)
        )
        key = cls.cache_key(index, config) if raw_dir else None
        cache_file = (
            Path(raw_dir).resolve() / f"apc_pool_{key[:20]}.pt" if (raw_dir and key) else None
        )
        if cache_file is not None and key is not None and cache_file.is_file():
            try:
                payload = torch.load(cache_file, map_location="cpu", weights_only=True)
                return cls.from_cache_dict(payload, expected_key=key)
            except Exception:  # noqa: BLE001
                pass
        pool = cls(index, config)
        if cache_file is not None and key is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=cache_file.parent, prefix=f".{cache_file.name}.", suffix=".tmp"
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                torch.save(pool.to_cache_dict(cache_key=key), tmp_path)
                os.replace(tmp_path, cache_file)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return pool

    def draw(
        self,
        index,
        rng,
        selectivity_per_step: int,
        yield_per_step: int,
        quant_per_step: int = 0,
    ):
        selectivity_draws = []
        if self.selectivity_keys and selectivity_per_step > 0:
            chosen_keys = [rng.choice(self.selectivity_keys) for _ in range(selectivity_per_step)]
            for key in chosen_keys:
                spec = rng.choice(self.selectivity_buckets[key])
                kind = spec[0]
                if kind == "arm_swap":
                    _, ia, ib, ia_d, ca_d, ib_d, cb_d = spec
                    row_a, row_b = index[ia], index[ib]
                    if row_a.split != "train" or row_b.split != "train":
                        raise ValueError("APC contrast draw must be TRAIN only")
                    selectivity_draws.append(
                        (
                            _apply_apc_condition(row_a, ia_d, ca_d),
                            _apply_apc_condition(row_a, ib_d, cb_d),
                            _apply_apc_condition(row_b, ia_d, ca_d),
                            _apply_apc_condition(row_b, ib_d, cb_d),
                        )
                    )
                elif kind == "pair_vs_unknown":
                    _, pos_idx, bg_idx = spec
                    pos_row, bg_row = index[pos_idx], index[bg_idx]
                    if pos_row.split != "train" or bg_row.split != "train":
                        raise ValueError("APC contrast draw must be TRAIN only")
                    selectivity_draws.append(
                        (
                            pos_row,
                            _strip_all_apc(pos_row),
                            bg_row,
                            _strip_all_apc(bg_row),
                        )
                    )
                elif kind == "pair_vs_sibling":
                    _, pos_idx, bg_idx, donor_idx = spec
                    pos_row, bg_row, donor_row = index[pos_idx], index[bg_idx], index[donor_idx]
                    if (
                        pos_row.split != "train"
                        or bg_row.split != "train"
                        or donor_row.split != "train"
                    ):
                        raise ValueError("APC contrast draw must be TRAIN only")
                    selectivity_draws.append(
                        (
                            pos_row,
                            _copy_full_apc(pos_row, donor_row.context),
                            bg_row,
                            _copy_full_apc(bg_row, donor_row.context),
                        )
                    )

        yield_draws = []
        if self.yield_keys and yield_per_step > 0:
            chosen_ykeys = [rng.choice(self.yield_keys) for _ in range(yield_per_step)]
            for key in chosen_ykeys:
                idx, pi, pc, ri, rc, signed_dir = rng.choice(self.yield_buckets[key])
                row = index[idx]
                if row.split != "train":
                    raise ValueError("APC yield draw must be TRAIN only")
                yield_draws.append(
                    (
                        _apply_apc_condition(row, pi, pc),
                        _apply_apc_condition(row, ri, rc),
                        signed_dir,
                    )
                )

        quant_draws = []
        if self.quant_keys and quant_per_step > 0:
            # Sample >= 2 rows per chosen plex so within-plex ranking contrasts are active
            plex_batch = max(1, quant_per_step // 2)
            per_plex = max(2, quant_per_step // plex_batch)
            for _ in range(plex_batch):
                if len(quant_draws) >= quant_per_step:
                    break
                pkey = rng.choice(self.quant_keys)
                bucket = self.quant_buckets[pkey]
                take = min(per_plex, quant_per_step - len(quant_draws))
                for _ in range(take):
                    entry = rng.choice(bucket)
                    if len(entry) == 5:
                        idx, fc, ctrl_i, ctrl_c, q_extra = entry
                    else:
                        idx, fc, ctrl_i, ctrl_c = entry
                        q_extra = {}
                    row = index[idx]
                    if row.split != "train":
                        raise ValueError("APC quantitative draw must be TRAIN only")
                    ctrl_row = _apply_apc_condition(
                        row,
                        ctrl_i,
                        ctrl_c,
                        components=q_extra.get("control_components"),
                        pathways=q_extra.get("control_pathways"),
                    )
                    quant_draws.append((row, ctrl_row, fc, pkey, q_extra))
        return selectivity_draws, yield_draws, quant_draws


def _shared_directional_shift(output) -> torch.Tensor | None:
    """Extract mean `apc_yield_shift + hla_locus_shift` when shared processing is active."""
    candidates = output.diagnostics.get("candidates", ())
    if not candidates:
        return None
    vals = []
    for cand in candidates:
        terms = []
        for reg in cand.get("registers", ()):
            sp = reg.get("elution_terms", {}).get("shared_processing")
            if sp is None:
                return None
            terms.append(reg["class_probability"] * (sp["apc_yield_shift"] + sp["hla_locus_shift"]))
        if not terms:
            return None
        vals.append(torch.stack(terms).sum())
    return torch.stack(vals).mean() if vals else None


def flatten_apc_contrast_rows(selectivity_draws, yield_draws, quant_draws=()) -> list:
    """Flatten APC contrast draws into a single Observation list in canonical order."""
    flat_rows = []
    for quad in selectivity_draws:
        flat_rows.extend(quad)
    for pert_row, ref_row, _ in yield_draws:
        flat_rows.append(pert_row)
        flat_rows.append(ref_row)
    for q_item in quant_draws:
        trt_row, ctrl_row = q_item[0], q_item[1]
        flat_rows.append(trt_row)
        flat_rows.append(ctrl_row)
    return flat_rows


def apc_contrast_loss(
    model,
    selectivity_draws,
    yield_draws,
    *,
    quant_draws=(),
    yield_weight: float = 0.5,
    margin: float = 0.22,
    quant_weight: float = 0.5,
    quant_rank_weight: float = 0.5,
    quant_scale: float = 0.40,
    precomputed_outputs=None,
    defer_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute cross-condition selectivity, hinged yield, and quantitative fold-change loss."""
    sel_split = 4 * len(selectivity_draws)
    yld_split = sel_split + 2 * len(yield_draws)
    total_rows = yld_split + 2 * len(quant_draws)
    if total_rows == 0:
        return None, {}

    if precomputed_outputs is not None:
        outputs = precomputed_outputs
    else:
        flat_rows = flatten_apc_contrast_rows(selectivity_draws, yield_draws, quant_draws)
        outputs = model(flat_rows)
    parts: dict[str, Any] = {}
    total: torch.Tensor | None = None

    if selectivity_draws:
        sel_losses = []
        for offset in range(0, sel_split, 4):
            a_ca, a_cb, b_ca, b_cb = (outputs[offset + k].value for k in range(4))
            double_diff = (a_ca - a_cb) - (b_ca - b_cb)
            sel_losses.append(F.softplus(0.20 - double_diff, beta=4.0))
        sel_term = torch.stack(sel_losses).mean()
        parts["apc_selectivity_loss"] = (
            sel_term.detach() if defer_sync else float(sel_term.detach())
        )
        total = sel_term

    if yield_draws and yield_weight > 0:
        yield_losses = []
        cursor = sel_split
        for _, _, signed_dir in yield_draws:
            out_pert = outputs[cursor]
            out_ref = outputs[cursor + 1]
            cursor += 2
            pert_val = out_pert.value
            ref_val = out_ref.value
            dir_pert = _shared_directional_shift(out_pert)
            dir_ref = _shared_directional_shift(out_ref)
            if signed_dir == 0.0:
                # Cross-locus HLA orthogonality: zero shift on non-matching Class-I loci
                orth = 5.0 * (pert_val - ref_val).square()
                if dir_pert is not None and dir_ref is not None:
                    orth = orth + 5.0 * (dir_pert - dir_ref).square()
                yield_losses.append(orth)
            else:
                direction = 1.0 if signed_dir > 0 else -1.0
                target_margin = margin * abs(signed_dir)
                gap_total = direction * (pert_val - ref_val)
                item_loss = F.relu(target_margin - gap_total) + 0.10 * F.relu(
                    gap_total - 4.5 * target_margin
                )
                if dir_pert is not None and dir_ref is not None:
                    gap_dir = direction * (dir_pert - dir_ref)
                    # Cap direct-gain margin to elution_shared's linear tanh headroom (~0.22)
                    # while `gap_total` enforces the full `target_margin` across all heads.
                    dir_margin = min(target_margin, 0.22 * abs(signed_dir))
                    dir_loss = F.relu(dir_margin - gap_dir) + 0.15 * F.relu(
                        gap_dir - 3.5 * dir_margin
                    )
                    item_loss = 0.5 * item_loss + 0.5 * dir_loss
                yield_losses.append(item_loss)
        yield_term = torch.stack(yield_losses).mean()
        parts["apc_yield_loss"] = yield_term.detach() if defer_sync else float(yield_term.detach())
        total = yield_weight * yield_term if total is None else total + yield_weight * yield_term

    if quant_draws and quant_weight > 0:
        q_reg_losses = []
        q_reg_weights = []
        by_plex: dict[
            tuple[str, str, str, str], list[tuple[torch.Tensor, float, str, str, float]]
        ] = defaultdict(list)
        cursor = yld_split
        for q_item in quant_draws:
            fc = float(q_item[2])
            plex_id = str(q_item[3])
            q_extra = q_item[4] if len(q_item) >= 5 and isinstance(q_item[4], dict) else {}
            cal_mode = str(q_extra.get("calibration_mode") or "absolute").strip()
            ds_id = str(q_extra.get("dataset_id") or "").strip()
            study_id = str(q_extra.get("study_id") or "").strip()
            censor = str(q_extra.get("fc_censor_status") or "exact")
            raw_w = float(q_extra.get("weight", 1.0))
            item_w = raw_w if (math.isfinite(raw_w) and raw_w > 0.0) else 0.0
            delta_logit = outputs[cursor].value - outputs[cursor + 1].value
            cursor += 2
            if item_w <= 0.0:
                continue
            by_plex[(ds_id, study_id, cal_mode, plex_id)].append(
                (delta_logit, fc, cal_mode, censor, item_w)
            )

        for items in by_plex.values():
            # For uncalibrated relative LFQ/DIA-LFQ plexes, weight-mean-center active exact rows
            # within each (dataset_id, study_id, calibration_mode, plex_id) scope so arbitrary
            # MS injection/normalization offsets never distort total yield, while zero-weight
            # entries are strictly excluded from all statistics and gradients.
            rel_exact = [
                (d, max(-4.0, min(4.0, fc)), w)
                for d, fc, cm, cs, w in items
                if w > 0.0
                and cs == "exact"
                and cm in ("lfq_relative", "dia_lfq_relative", "mapp_proteasome_relative")
            ]
            if len(rel_exact) >= 2:
                w_sum = sum(w for _, _, w in rel_exact)
                rel_mean_d = (
                    torch.stack([(w / w_sum) * d for d, _, w in rel_exact]).sum()
                    if w_sum > 0.0
                    else None
                )
                rel_mean_fc = (
                    sum((w / w_sum) * fc for _, fc, w in rel_exact) if w_sum > 0.0 else None
                )
            else:
                rel_mean_d = None
                rel_mean_fc = None
            for delta_logit, fc, cal_mode, censor, item_w in items:
                clamped_fc = max(-4.0, min(4.0, fc))
                if censor == "right_censored_gain":
                    # Peptide undetected in control, strongly detected in perturbed arm (e.g. TEIPP
                    # or ERAP1-KO gain): hinge penalizes only if predicted gain is too small.
                    target_t = delta_logit.new_tensor(quant_scale * clamped_fc)
                    loss_i = F.relu(target_t - delta_logit)
                elif censor == "left_censored_loss":
                    # Peptide detected in control, lost in perturbed arm (TAP/TAPBP/B2M KO):
                    # hinge penalizes only if predicted drop is not sufficiently negative.
                    target_t = delta_logit.new_tensor(quant_scale * clamped_fc)
                    loss_i = F.relu(delta_logit - target_t)
                elif (
                    cal_mode in ("lfq_relative", "dia_lfq_relative", "mapp_proteasome_relative")
                    and rel_mean_d is not None
                    and rel_mean_fc is not None
                ):
                    centered_d = delta_logit - rel_mean_d
                    centered_t = delta_logit.new_tensor(quant_scale * (clamped_fc - rel_mean_fc))
                    loss_i = F.smooth_l1_loss(centered_d, centered_t, beta=0.35)
                else:
                    target_t = delta_logit.new_tensor(quant_scale * clamped_fc)
                    loss_i = F.smooth_l1_loss(delta_logit, target_t, beta=0.35)
                q_reg_losses.append(item_w * loss_i)
                q_reg_weights.append(item_w)

        if q_reg_losses:
            q_term = torch.stack(q_reg_losses).sum() / max(1e-6, sum(q_reg_weights))
            rank_losses = []
            if quant_rank_weight > 0:
                for items in by_plex.values():
                    for i in range(len(items)):
                        for j in range(i + 1, len(items)):
                            d_i, fc_i = items[i][0], items[i][1]
                            d_j, fc_j = items[j][0], items[j][1]
                            if abs(fc_i - fc_j) < 0.5:
                                continue
                            sgn = 1.0 if fc_i > fc_j else -1.0
                            rank_losses.append(F.softplus(0.15 - sgn * (d_i - d_j), beta=4.0))
            if rank_losses:
                q_rank = torch.stack(rank_losses).mean()
                parts["apc_quant_rank_loss"] = (
                    q_rank.detach() if defer_sync else float(q_rank.detach())
                )
                q_term = q_term + quant_rank_weight * q_rank
            parts["apc_quant_loss"] = q_term.detach() if defer_sync else float(q_term.detach())
            total = quant_weight * q_term if total is None else total + quant_weight * q_term

    return total, parts


def _looks_like_teipp_or_signal(row) -> bool:
    """True if row is an ER signal-peptide / hydrophobic TEIPP candidate (TAP-independent)."""
    if getattr(row.context, "n_terminus", False):
        return True
    pep = str(getattr(row, "peptide", "") or "").upper()
    if not pep:
        return False
    hydro = sum(ch in "AILMFWV" for ch in pep)
    if hydro / len(pep) >= 0.78:
        return True
    run = 0
    for ch in pep:
        if ch in "AILMFWV":
            run += 1
            if run >= 5:
                return True
        else:
            run = 0
    return False


def biological_prior_anchor_loss(
    model,
    rows,
    *,
    margin: float = 0.45,
    ifng_margin: float = 0.35,
    max_anchors_per_class: int = 2,
    defer_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Enforce canonical biological APC surface-yield directions strictly on ``apm_state``.

    Evaluates paired neutral vs perturbed ``elution_presentation`` logits on up to
    ``max_anchors_per_class`` Class I and Class II positive elution rows from the current batch
    while temporarily freezing all parameters outside ``model.apm_state``. Because per-row BCE
    with fixed decoy ratios cannot observe total surface-yield changes (e.g., B2M/TAP/CIITA KO
    collapsing total presentation or IFNG/HLA-DM elevating overall yield), this hinge anchor
    keeps ``apm_state`` aligned with canonical immunology without distorting intrinsic binding
    or peptide-specific cleavage selectivity.
    """
    if getattr(model, "apm_state", None) is None:
        return None, {}
    cfg = model.config
    comp_set = set(cfg.components)
    cyt_set = set(cfg.cytokines)
    interv_set = set(cfg.interventions)

    anchors: dict[str, list] = {"I": [], "II": []}
    for row in rows:
        if row.endpoint != "elution_observation" or row.value is None or float(row.value) < 0.5:
            continue
        if not row.mhc:
            continue
        cls_k = row.mhc[0].class_override or row.mhc[0].mhc_class
        if cls_k in anchors and len(anchors[cls_k]) < max_anchors_per_class:
            anchors[cls_k].append(row)
        if (
            len(anchors["I"]) >= max_anchors_per_class
            and len(anchors["II"]) >= max_anchors_per_class
        ):
            break

    probe_rows = []
    # Each spec: (wt_idx, pert_idx, sign, target_margin, is_ifng_class)
    pair_specs: list[tuple[int, int, float, float, str | None]] = []

    def _neutral_ctx(row):
        return Context(
            source_n=row.context.source_n,
            source_c=row.context.source_c,
            n_terminus=row.context.n_terminus,
            c_terminus=row.context.c_terminus,
        )

    for cls_k, cls_rows in anchors.items():
        if not cls_rows:
            continue
        pert_defs: list[tuple[Context, float, float, str | None]] = []
        if cls_k == "I":
            for gene in ("B2M", "TAP1", "TAP2"):
                if gene in comp_set:
                    pert_defs.append(
                        (Context(components={gene: Component("lost")}), -1.0, margin, None)
                    )
                if f"knockout:{gene}" in interv_set:
                    pert_defs.append(
                        (
                            Context(
                                interventions={f"knockout:{gene}": ContextAssertion("present")}
                            ),
                            -1.0,
                            margin,
                            None,
                        )
                    )
            if "IFNG" in cyt_set:
                pert_defs.append(
                    (Context(cytokines={"IFNG": Exposure("present")}), +1.0, ifng_margin, "I")
                )
        else:
            if "CIITA" in comp_set:
                pert_defs.append(
                    (Context(components={"CIITA": Component("lost")}), -1.0, margin, None)
                )
            if "knockout:CIITA" in interv_set:
                pert_defs.append(
                    (
                        Context(interventions={"knockout:CIITA": ContextAssertion("present")}),
                        -1.0,
                        margin,
                        None,
                    )
                )
            if "HLA-DOA" in comp_set:
                pert_defs.append(
                    (Context(components={"HLA-DOA": Component("lost")}), +1.0, ifng_margin, None)
                )
            if "transduction:HLA-DM" in interv_set:
                pert_defs.append(
                    (
                        Context(interventions={"transduction:HLA-DM": ContextAssertion("present")}),
                        +1.0,
                        0.25,
                        None,
                    )
                )
            if "IFNG" in cyt_set:
                pert_defs.append(
                    (Context(cytokines={"IFNG": Exposure("present")}), +1.0, ifng_margin, "II")
                )
        if not pert_defs:
            continue
        for row in cls_rows:
            is_teipp = cls_k == "I" and _looks_like_teipp_or_signal(row)
            base_ctx = _neutral_ctx(row)
            wt_idx = len(probe_rows)
            probe_rows.append(
                replace(
                    row,
                    observation_id=f"bio_anchor:{cls_k}:wt:{wt_idx}",
                    context=base_ctx,
                )
            )
            for p_ctx, sgn, mrg, ifng_cls in pert_defs:
                if is_teipp and (
                    any(g in p_ctx.components for g in ("TAP1", "TAP2"))
                    or any(k in p_ctx.interventions for k in ("knockout:TAP1", "knockout:TAP2"))
                ):
                    continue
                merged_ctx = replace(
                    base_ctx,
                    components=p_ctx.components,
                    cytokines=p_ctx.cytokines,
                    interventions=p_ctx.interventions,
                )
                p_idx = len(probe_rows)
                probe_rows.append(
                    replace(
                        row,
                        observation_id=f"bio_anchor:{cls_k}:p:{p_idx}",
                        context=merged_ctx,
                    )
                )
                pair_specs.append((wt_idx, p_idx, sgn, mrg, ifng_cls))

    if not pair_specs:
        return None, {}

    apc_params = {id(p) for p in model.apm_state.parameters()}
    elut_shared = getattr(model, "elution_shared", None)
    if elut_shared is not None:
        # Also unfreeze pure APC-pathway parameters in SharedProcessingModule (all
        # multiplied by zero-at-WT apc_vec, so neutral-context predictions stay frozen)
        # so IFNG / cytokine yield & AdaLN-SwiGLU perturbations stay anchored.
        for attr in (
            "apc_encoder",
            "apc_film",
            "register_apc_film",
            "yield_theta",
            "pmhc_apc_proj",
            "pmhc_swiglu_gate",
            "pmhc_swiglu_up",
            "pmhc_swiglu_down",
            "pmhc_adaln_alpha",
            "groove_apc_proj",
            "edit_apc",
            "hla_locus_gain",
            "state_film",
        ):
            sub = getattr(elut_shared, attr, None)
            if isinstance(sub, torch.nn.Parameter):
                apc_params.add(id(sub))
            elif isinstance(sub, torch.nn.Module):
                apc_params.update(id(p) for p in sub.parameters())
    saved_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
    prev_fast = getattr(model, "_fast_train_diagnostics", False)
    try:
        for p in model.parameters():
            if id(p) not in apc_params and p.requires_grad:
                saved_req_grad.append((p, True))
                p.requires_grad_(False)
        model._fast_train_diagnostics = False
        outputs = model(probe_rows)
    finally:
        model._fast_train_diagnostics = prev_fast
        for p, orig in saved_req_grad:
            p.requires_grad_(orig)

    def _pres_logit(out):
        return out.components.get("elution_presentation", out.value)

    losses: list[torch.Tensor] = []
    ifng_deltas: dict[str, list[torch.Tensor]] = {"I": [], "II": []}
    for wt_idx, p_idx, sgn, mrg, ifng_cls in pair_specs:
        delta = _pres_logit(outputs[p_idx]) - _pres_logit(outputs[wt_idx])
        if ifng_cls is not None:
            ifng_deltas[ifng_cls].append(delta)
        else:
            losses.append(F.relu(mrg - sgn * delta))
    # Mean-yield constraint for IFNG preserves per-peptide immunoproteasome selectivity
    for cls_k in ("I", "II"):
        if ifng_deltas[cls_k]:
            mean_d = torch.stack(ifng_deltas[cls_k]).mean()
            losses.append(F.relu(ifng_margin - mean_d))

    if not losses:
        return None, {}
    anchor_loss = torch.stack(losses).mean()
    return anchor_loss, {
        "bio_prior_anchor": anchor_loss.detach() if defer_sync else float(anchor_loss.detach())
    }
