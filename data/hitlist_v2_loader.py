"""Native Hitlist v2 (``hitlist.open_release``) pure-PyArrow star-schema loader (#242).

Replaces legacy multi-layout corpus adapters with one clean, zero-JSON, pure-PyArrow loader
directly consuming Hitlist v2 releases (``hitlist >= 2.214.0``, 11 SHA-256 + FK-verified tables:
5 dimensions ``mhc``, ``samples``, ``proteins``, ``peptide_mappings``, ``expression`` + 6
physics-scoped facts ``mhc_ms_peptides``, ``bulk_ms_peptides``, ``pmhc_assays``,
``processing_assays``, ``receptor_assays``, ``contrasts``).

Enforces all five ``pirl-unc/presto#242`` supervision & data-hygiene invariants:
  1. Pure-PyArrow star-schema ingestion (``hitlist.open_release`` with zero-dependency Parquet
     fallback), strict ``test_accessed=False`` guard, strict ``include_unknown_reference_year``
     handling (``pirl-unc/hitlist#1750``), and ``Gallus``/``Canis`` cross-species holdout.
  2. Untargeted DDA missingness hygiene: ``detected == True`` + ``is_primary_precursor == True``
     feeds presentation & uncensored intensity; ``detected == False & lod_basis == "reported_lloq"``
     feeds calibrated left-censored abundance bounds; ``detected == False & lod_basis ==
     "empirical_run_min"`` is NEVER treated as binary ``y = 0`` non-binding negatives (preserved
     for ``contrasts.parquet`` & opt-in asymmetric LoD margin pairs in ``#243``); all charge
     states are preserved for RT and TIMS ``1/K0`` streams.
  3. 77.1% MS overlap deduplication: deduplicates ``(study_id, mhc_ids, peptide_proforma)`` in
     presence classification (``class1_elution_ms``, ``class2_elution_ms``, ``untyped_elution_ms``)
     while keeping full quantitative MS records for abundance/RT/IM/contrasts.
  4. Predicted-restriction separation (``is_predicted_restriction == False`` when column exists).
  5. Forward-compatible ``SCHEMA_VERSION >= 3`` metadata hygiene (``is_monoallelic``,
     ``mhc_allele_set_completeness``, ``allele_pairing_status``, ``mhc_capture_locus``,
     ``fdr_tier``, ``is_potential_contaminant == False``, and row-level ``ms_id_evidence``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Literal
import warnings

import numpy as np

from .arrow_pool import (
    ArrowObservationPool,
    _is_canonical_aa_seq,
    audit_unmapped_hitlist_ms_assay_tokens,
    convert_measurement_to_canonical,
    normalize_qualifier_strict,
)
from .corpus_loader import (
    _PHYSICAL_MEASUREMENT_ENDPOINTS,
    _QUANTITY_CONTRACT_STREAMS,
    HitlistUnifiedExport,
    _build_columnar_arrow_pool,
    _canonical_split_salt_for_modality,
    _compact_arrow_table_lossless,
    _filter_table_by_protected,
    _holdout_species_keep_mask,
    _il_peptide_is_val_mask,
    _normalize_split_request,
)
from .ectodomain import ensure_4domain_mhc
from .hitlist_normalizer import HitlistMSProtocolNormalizer, PeptideFlankHydrator
from .modular import MHCInput
from .source_expression_enrichment import SourceExpressionIndex

_V2_REQUIRED_FILES: tuple[str, ...] = (
    "mhc.parquet",
    "samples.parquet",
    "mhc_ms_peptides.parquet",
)

_SAMPLE_JOIN_COLS: tuple[str, ...] = (
    "study_id",
    "dataset_id",
    "pmid",
    "reference_year",
    "benchmark_partition",
    "split",
    "unseen_study_val",
    "species_apc",
    "species_mhc",
    "species_antigen",
    "cell_line_name",
    "source_tissue",
    "expression_profile_id",
    "mhc_class",
    "mhc_resolution_status",
    "processing_pathway",
    "active_machinery",
    "absent_machinery",
    "cytokines",
    "perturbation_target",
    "perturbation_mode",
    "ms_scope",
    "ms_acquisition_scheme",
    "ms_analyzer_family",
    "ms_ion_mobility",
    "ms_fragmentation_mode",
    "ms_alkylation_state",
    "ms_reduction_reagent",
    "ms_alkylation_timing",
    "ms_labeling_chemistry",
    "ms_prep_protocol",
    "ms_search_mode",
    "ms_rescoring_method",
    "ms_id_evidence",
    "digestion_enzyme",
    "assay_preparation",
    "assay_mechanism",
    "assay_detector",
    "delivery_mode",
    "temperature_c",
    "ph",
    "incubation_time_min",
    # Forward-compatible SCHEMA_VERSION >= 3 sample metadata (pirl-unc/hitlist#1773)
    "is_monoallelic",
    "has_predicted_restriction",
    "mhc_allele_set_completeness",
    "allele_pairing_status",
    "mhc_capture_locus",
    "fdr_tier",
)

_QUANT_AFFINITY_ENDPOINTS: frozenset[str] = frozenset(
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
_STABILITY_ENDPOINTS: frozenset[str] = frozenset(
    {"t_half", "half_life", "tm", "td50", "k_off", "koff", "k_on", "kon", "association_constant_ka"}
)
# Task-specific MS eligibility & role guards (#299)
_DIFFERENTIAL_MS_UNITS: frozenset[str] = frozenset(
    {
        "log2_fold_change",
        "ratio_or_fold_change",
        "fold_change",
        "log2fc",
        "ratio",
        "log_fold_change",
    }
)
_SYNTHETIC_CALIBRATION_SCOPES: frozenset[str] = frozenset(
    {"synthetic_library", "synthetic_assay", "calibration_standard", "technical_standard"}
)
_CALIBRATION_OR_CONTROL_POOLS: frozenset[str] = frozenset(
    {
        "iso18_direct_spike_calibration",
        "iso18_hipmhc_calibration",
        "technical_standard_irt",
        "calibration_standard",
        "background_control",
        "capture_control",
        "isotype_control",
        "mapp_capture_control",
    }
)
_NEGATIVE_PRESENCE_POOLS: frozenset[str] = frozenset({"mhc_elution_negative"})
_DIFFERENTIAL_SUMMARY_POOLS: frozenset[str] = frozenset(
    {
        "hla_class_i_elution_differential_contrast",
        "hla_class_ii_elution_differential_contrast",
    }
)
_EXCLUDED_MS_FLAG_COLS: tuple[str, ...] = (
    "is_decoy",
    "is_reverse_decoy",
    "is_contaminant",
    "is_excluded",
)


def compute_ms_task_eligibility(
    table: Any,
    *,
    table_role: Literal["mhc_ms", "bulk_ms"],
) -> dict[str, Any]:
    """Compute vectorized task-specific MS role & eligibility masks before dedup/routing (#299).

    Applies four orthogonal, release-version-safe guards:
      1. Source ``eligibility_status`` (Hitlist schema >= 12) plus any explicit decoy/contaminant/
         excluded boolean flags. Surfaces ``unverifiable_rows`` explicitly for older releases.
      2. Synthetic/calibration scope separation (``ms_scope`` / ``ms_prep_protocol`` / calibration
         ``measured_pool``) so calibration spikes never enter ``mhc_ms`` elution streams.
      3. Differential summary / fold-change unit separation (``log2_fold_change``,
         ``ratio_or_fold_change``, differential ``measured_pool``) BEFORE presence deduplication.
      4. Negative/control capture pool separation (``mapp_capture_control``,
         ``mhc_elution_negative``, ``background_control``, etc.).
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(table.num_rows)
    names = set(table.schema.names)
    all_true = pa.array([True] * n, type=pa.bool_())
    all_false = pa.array([False] * n, type=pa.bool_())

    def _lower_col(col: str) -> Any:
        return pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table[col].cast(pa.string()), ""))
        )

    # 1. Source eligibility_status (schema >= 12) & explicit exclusion flags
    elig_present = "eligibility_status" in names
    status_counts: dict[str, int] = {}
    if elig_present and n > 0:
        elig_l = _lower_col("eligibility_status")
        elig_admitted = pc.or_(pc.equal(elig_l, "admitted"), pc.equal(elig_l, ""))
        elig_lloq_ok = pc.is_in(
            elig_l,
            value_set=pa.array(["admitted", "", "unobserved_in_run", "retained_non_observed"]),
        )
        unverifiable_rows = int(pc.sum(pc.equal(elig_l, "")).as_py() or 0)
        non_admitted_excluded = int(pc.sum(pc.invert(elig_admitted)).as_py() or 0)
        for item in pc.value_counts(elig_l).to_pylist():
            tok = str(item.get("values") or "") or "<blank>"
            status_counts[tok] = int(item.get("counts") or 0)
    else:
        elig_admitted = all_true
        elig_lloq_ok = all_true
        unverifiable_rows = n
        non_admitted_excluded = 0

    explicit_flag_bad = all_false
    for flag_col in _EXCLUDED_MS_FLAG_COLS:
        if flag_col in names:
            f_m = pc.fill_null(table[flag_col].cast(pa.bool_()), False)
            explicit_flag_bad = pc.or_(explicit_flag_bad, f_m)
    explicit_flag_excluded = int(pc.sum(explicit_flag_bad).as_py() or 0)
    elig_admitted = pc.and_(elig_admitted, pc.invert(explicit_flag_bad))
    elig_lloq_ok = pc.and_(elig_lloq_ok, pc.invert(explicit_flag_bad))

    # 2. Synthetic / calibration scope guard (blocks synthetic calibration from mhc_ms elution)
    is_synth_cal = all_false
    if table_role == "mhc_ms":
        if "ms_scope" in names:
            sc_l = _lower_col("ms_scope")
            is_synth_cal = pc.or_(
                is_synth_cal,
                pc.is_in(sc_l, value_set=pa.array(sorted(_SYNTHETIC_CALIBRATION_SCOPES))),
            )
        if "ms_prep_protocol" in names:
            pr_l = _lower_col("ms_prep_protocol")
            is_synth_cal = pc.or_(
                is_synth_cal,
                pc.is_in(pr_l, value_set=pa.array(["synthetic_library", "synthetic_assay"])),
            )
    if "measured_pool" in names:
        mp_l = _lower_col("measured_pool")
        is_cal_pool = pc.or_(
            pc.is_in(
                mp_l,
                value_set=pa.array(
                    [
                        "iso18_direct_spike_calibration",
                        "iso18_hipmhc_calibration",
                        "technical_standard_irt",
                        "calibration_standard",
                    ]
                ),
            ),
            pc.match_substring_regex(mp_l, "(?:^|_)(?:calibration|technical_standard)(?:$|_)"),
        )
        is_synth_cal = pc.or_(is_synth_cal, is_cal_pool)
    else:
        mp_l = None
    synth_cal_excluded = int(pc.sum(is_synth_cal).as_py() or 0)

    # 3. Differential summary / fold-change guard (must precede presence & deduplication!)
    is_diff = all_false
    if "intensity_unit" in names:
        iu_l = _lower_col("intensity_unit")
        is_diff = pc.or_(
            is_diff, pc.is_in(iu_l, value_set=pa.array(sorted(_DIFFERENTIAL_MS_UNITS)))
        )
    if "quantity_kind" in names:
        qk_l = _lower_col("quantity_kind")
        is_diff = pc.or_(
            is_diff, pc.is_in(qk_l, value_set=pa.array(sorted(_DIFFERENTIAL_MS_UNITS)))
        )
    if mp_l is not None:
        is_diff = pc.or_(
            is_diff,
            pc.or_(
                pc.is_in(mp_l, value_set=pa.array(sorted(_DIFFERENTIAL_SUMMARY_POOLS))),
                pc.match_substring_regex(mp_l, "_differential_contrast$"),
            ),
        )
    diff_excluded = int(pc.sum(is_diff).as_py() or 0)

    # 4. Negative & capture/background control pool guard
    is_ctrl_neg = all_false
    if mp_l is not None:
        ctrl_set = _CALIBRATION_OR_CONTROL_POOLS | _NEGATIVE_PRESENCE_POOLS
        is_ctrl_neg = pc.is_in(mp_l, value_set=pa.array(sorted(ctrl_set)))
    ctrl_neg_excluded = int(pc.sum(is_ctrl_neg).as_py() or 0)

    role_block = pc.or_(is_diff, is_ctrl_neg)
    if table_role == "mhc_ms":
        role_block = pc.or_(role_block, is_synth_cal)
    presence_role_ok = pc.fill_null(pc.and_(elig_admitted, pc.invert(role_block)), False)
    abundance_role_ok = presence_role_ok
    lloq_role_ok = pc.fill_null(pc.and_(elig_lloq_ok, pc.invert(role_block)), False)
    rt_im_role_ok = pc.fill_null(
        pc.and_(elig_admitted, pc.invert(pc.or_(is_ctrl_neg, is_synth_cal))), False
    )

    return {
        "elig_admitted": elig_admitted,
        "elig_lloq_ok": elig_lloq_ok,
        "is_synthetic_calibration": is_synth_cal,
        "is_differential_summary": is_diff,
        "is_control_or_negative": is_ctrl_neg,
        "presence_role_ok": presence_role_ok,
        "abundance_role_ok": abundance_role_ok,
        "lloq_role_ok": lloq_role_ok,
        "rt_im_role_ok": rt_im_role_ok,
        "audit": {
            "eligibility_column_present": elig_present,
            "total_rows": n,
            "unverifiable_rows": unverifiable_rows,
            "non_admitted_excluded": non_admitted_excluded,
            "synthetic_calibration_excluded": synth_cal_excluded,
            "differential_summary_excluded": diff_excluded,
            "control_or_negative_excluded": ctrl_neg_excluded,
            "explicit_flag_excluded": explicit_flag_excluded,
            "status_counts": status_counts,
        },
    }


_PROCESSING_KEEP_ENDPOINTS: frozenset[str] = frozenset(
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
        "mhc_capture_detection",
        "mhc_capture_intensity",
    }
)
_DEFERRED_PROCESSING_CHAPERONE_ENDPOINTS: frozenset[str] = frozenset(
    {
        # Continuous chaperone dependence ratios lack a canonical endpoint in arrow_pool;
        # quarantine explicitly rather than raising ValueError on materialization.
        "tapasin_dependence_score",
    }
)


_V2_IL_HOLDOUT_MODALITY_ALIASES: dict[str, str] = {
    "processing": "antigen_processing",
    "antigen_processing": "antigen_processing",
    "antigen_processing_cleavage": "antigen_processing",
    "yeast": "yeast_display_binding",
    "yeast_display": "yeast_display_binding",
    "yeast_display_binding": "yeast_display_binding",
    "nk": "nk_receptor_binding",
    "nk_receptor": "nk_receptor_binding",
    "nk_receptor_binding": "nk_receptor_binding",
}


def _norm_v2_il_holdout_modalities(modalities: Iterable[str]) -> frozenset[str]:
    out: set[str] = set()
    for m in modalities:
        key = str(m or "").strip().lower()
        if not key:
            continue
        out.add(_V2_IL_HOLDOUT_MODALITY_ALIASES.get(key, key))
    return frozenset(out)


def _apply_v2_il_holdout_filter(
    table: Any,
    *,
    modality: str,
    canon_splits: set[str],
    policy: HitlistV2LoadPolicy,
) -> Any:
    """Enforce deterministic I/L-collapsed peptide-disjoint split for train-only modalities.

    When ``modality`` is enabled in ``policy.il_holdout_modalities``:
      - ``train`` requests drop rows whose I/L-collapsed peptide hashes to the held-out bucket.
      - ``validation`` requests keep ALL rows from native ``samples.split == 'validation'``
        AND keep ONLY rows from ``samples.split == 'train'`` whose I/L-collapsed peptide hashes
        to the held-out bucket (never accessing ``test``).
    Guarantees 0% I/L-peptide overlap across primary loaders AND ``IndirectAssaySampler``.
    """
    if table is None or int(table.num_rows) == 0:
        return table
    enabled = _norm_v2_il_holdout_modalities(policy.il_holdout_modalities)
    mod_norm = _V2_IL_HOLDOUT_MODALITY_ALIASES.get(
        modality.strip().lower(), modality.strip().lower()
    )
    if mod_norm not in enabled or "peptide" not in table.schema.names:
        return table
    want_train = "train" in canon_splits
    want_val = "validation" in canon_splits
    if want_train == want_val:
        return table
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    peps_u = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
    )
    salt = _canonical_split_salt_for_modality(mod_norm)
    is_il_val = _il_peptide_is_val_mask(
        peps_u, salt=salt, val_mod=max(2, int(policy.il_holdout_val_mod))
    )
    if want_train:
        return table.filter(pc.invert(pc.fill_null(is_il_val, False))).combine_chunks()
    if "split" in table.schema.names:
        sp_c = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(table["split"].cast(pa.string()), ""))
        )
        is_native_val = pc.is_in(sp_c, value_set=pa.array(["val", "validation"]))
        keep = pc.or_(pc.fill_null(is_native_val, False), pc.fill_null(is_il_val, False))
    else:
        keep = pc.fill_null(is_il_val, False)
    return table.filter(keep).combine_chunks()


@dataclass(frozen=True)
class HitlistV2LoadPolicy:
    """Declarative loading, filtering, embargo, and supervision-routing policy (#242)."""

    splits: tuple[str, ...] = ("train",)
    allow_test_split: bool = False
    max_reference_year: int | None = None
    include_unknown_reference_year: bool = False
    exclude_benchmark_partitions: tuple[str, ...] = ()
    exclude_pmids: tuple[int, ...] = ()
    exclude_study_ids: tuple[str, ...] = ()
    exclude_dataset_ids: tuple[str, ...] = ()
    exclude_mhc_species: tuple[str, ...] = ("gallus", "canis")
    exclude_predicted_restriction: bool = True
    exclude_contaminants: bool = True
    exclude_partial_subset_from_mil: bool = False
    allowed_fdr_tiers: tuple[str, ...] | None = None
    deduplicate_ms_presence: bool = True
    include_reported_lloq_censored: bool = True
    exclude_non_pmhc_stability_pmids: tuple[int, ...] = (22394599,)
    min_peptide_len: int = 5
    load_contrasts: bool = True
    load_bulk_ms: bool = True
    compute_rank_gauss_scores: bool = False
    il_holdout_modalities: tuple[str, ...] = ()
    il_holdout_val_mod: int = 10
    split_policy: str = "hitlist_native"
    exclude_cdr3fix_failed: bool = True
    exclude_synthetic_phage_tcr: bool = True
    infer_panel_censoring: bool = True
    verify_integrity: bool = True
    verify_manifest_checksums: bool = True
    exclude_modified_pmhc_assays: bool = False


_SOURCE_TABLE_TO_OBS_PREFIX: dict[str, str] = {
    "mhc_ms_peptides": "mhc_ms",
    "mhc_ms": "mhc_ms",
    "bulk_ms_peptides": "bulk_ms",
    "bulk_ms": "bulk_ms",
    "pmhc_assays": "pmhc",
    "pmhc": "pmhc",
    "processing_assays": "proc",
    "proc": "proc",
    "receptor_assays": "rcpt",
    "rcpt": "rcpt",
}


def qualify_contrast_obs_id(
    raw_id: Any,
    source_table: Any | None = None,
    *,
    default_prefix: str = "mhc_ms",
) -> str:
    """Return stable table-qualified observation ID (e.g. ``mhc_ms:12345``) (#308)."""
    if raw_id is None:
        return ""
    s = str(raw_id).strip()
    if not s:
        return ""
    if ":" in s:
        head = s.split(":", 1)[0].strip().lower()
        if head in _SOURCE_TABLE_TO_OBS_PREFIX.values():
            return s
    st = str(source_table or "").strip().lower()
    prefix = _SOURCE_TABLE_TO_OBS_PREFIX.get(st, default_prefix)
    return f"{prefix}:{s}"


def _attach_qualified_contrast_obs_ids(contrasts: Any) -> Any:
    """Attach stable ``qualified_obs_id_a/b`` while preserving raw arm IDs (#308)."""
    if contrasts is None or int(contrasts.num_rows) == 0:
        return contrasts
    import pyarrow as pa

    names = set(contrasts.schema.names)
    out = contrasts
    n = int(out.num_rows)
    for arm in ("a", "b"):
        raw_col = f"obs_id_{arm}"
        qual_col = f"qualified_obs_id_{arm}"
        src_col = f"source_table_{arm}"
        if raw_col not in names or qual_col in names:
            continue
        raw_vals = out[raw_col].to_pylist()
        src_vals = out[src_col].to_pylist() if src_col in names else [None] * n
        q_vals = [
            qualify_contrast_obs_id(r, s, default_prefix="mhc_ms")
            for r, s in zip(raw_vals, src_vals, strict=True)
        ]
        out = out.append_column(qual_col, pa.array(q_vals, type=pa.string()))
    return out


def verify_hitlist_v2_release_integrity(
    release_dir: str | Path,
    *,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Verify declared Hitlist v2 files, Parquet row counts, sizes, and SHA-256 digests (#304).

    Distinguishes undeclared optional tables from declared files that are missing, unreadable,
    malformed, or silently substituted. Works identically whether ``hitlist`` is installed or
    the pure-PyArrow fallback reader is active.
    """
    import pyarrow.parquet as pq

    d = Path(release_dir)
    m_path = d / "manifest.json"
    if not m_path.is_file():
        return {
            "manifest_present": False,
            "manifest_sha256": None,
            "checksums_verified": False,
            "verified_files": [],
            "unhashed_declared_files": [],
        }
    raw_bytes = m_path.read_bytes()
    manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid manifest.json in {m_path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest.json in {m_path}: root must be a JSON object")
    fmt = manifest.get("format")
    if fmt is not None and str(fmt).strip() and str(fmt).strip() != "hitlist-release-v2":
        raise ValueError(
            f"Unsupported Hitlist release manifest format {fmt!r} in {m_path} "
            "(expected 'hitlist-release-v2')"
        )

    files_obj = manifest.get("files")
    if files_obj is not None and not isinstance(files_obj, Mapping):
        raise ValueError(f"Invalid manifest 'files' entry in {m_path}: expected mapping")

    verified_files: list[str] = []
    unhashed_files: list[str] = []
    for fname, meta in (files_obj or {}).items():
        fp = d / str(fname)
        if not fp.is_file():
            raise FileNotFoundError(f"Declared Hitlist v2 release file missing ({fname}): {fp}")
        meta_d = meta if isinstance(meta, Mapping) else {}
        exp_size = meta_d.get("size_bytes")
        if exp_size is not None:
            actual_size = fp.stat().st_size
            if int(actual_size) != int(exp_size):
                raise ValueError(
                    f"Hitlist v2 file size_bytes mismatch for {fp}: "
                    f"expected {int(exp_size)}, got {int(actual_size)}"
                )
        if str(fname).endswith(".parquet"):
            try:
                pf = pq.ParquetFile(fp)
                actual_rows = int(pf.metadata.num_rows)
            except Exception as exc:
                raise ValueError(
                    f"Unreadable or malformed declared Hitlist v2 Parquet file {fp}: {exc}"
                ) from exc
            exp_rows = meta_d.get("n_rows") if "n_rows" in meta_d else meta_d.get("rows")
            if exp_rows is not None and actual_rows != int(exp_rows):
                raise ValueError(
                    f"Hitlist v2 row count mismatch for {fp}: "
                    f"expected {int(exp_rows)}, got {actual_rows}"
                )
        exp_sha = meta_d.get("sha256")
        if exp_sha:
            if verify_checksums:
                with fp.open("rb") as fh:
                    actual_sha = hashlib.file_digest(fh, "sha256").hexdigest()
                if actual_sha.lower() != str(exp_sha).strip().lower():
                    raise ValueError(
                        f"Hitlist v2 SHA-256 checksum mismatch for {fp}: "
                        f"expected {exp_sha}, got {actual_sha}"
                    )
        else:
            unhashed_files.append(str(fname))
        verified_files.append(str(fname))

    return {
        "manifest_present": True,
        "manifest_sha256": manifest_sha,
        "checksums_verified": bool(verify_checksums and not unhashed_files),
        "verified_files": sorted(verified_files),
        "unhashed_declared_files": sorted(unhashed_files),
    }


def is_hitlist_v2_release_dir(path: str | Path) -> bool:
    """Return True if ``path`` is a Hitlist v2 ``open_release`` star-schema directory."""
    d = Path(path)
    if not d.is_dir():
        return False
    return all((d / fn).is_file() for fn in _V2_REQUIRED_FILES)


class _PureArrowV2Release:
    """Zero-dependency PyArrow reader matching ``hitlist.open_release`` for CI / minimal envs."""

    def __init__(self, root: Path) -> None:
        import pyarrow.parquet as pq

        self.root = root
        m_path = root / "manifest.json"
        self.manifest: dict[str, Any] = (
            json.loads(m_path.read_text(encoding="utf-8")) if m_path.is_file() else {}
        )
        fmt = self.manifest.get("format")
        if fmt is not None and str(fmt).strip() and str(fmt).strip() != "hitlist-release-v2":
            raise ValueError(
                f"Unsupported Hitlist release manifest format {fmt!r} in {m_path} "
                "(expected 'hitlist-release-v2')"
            )
        self._pq = pq
        self._cache: dict[str, Any] = {}

    def _read(self, name: str, columns: list[str] | None = None) -> Any:
        p = self.root / f"{name}.parquet"
        if not p.is_file():
            import pyarrow as pa

            return pa.table({})
        if columns is None:
            if name not in self._cache:
                self._cache[name] = self._pq.read_table(p)
            return self._cache[name]
        pf = self._pq.ParquetFile(p)
        avail = set(pf.schema_arrow.names)
        keep_cols = [c for c in columns if c in avail]
        return self._pq.read_table(p, columns=keep_cols)

    @property
    def mhc(self) -> Any:
        return self._read("mhc")

    @property
    def samples(self) -> Any:
        return self._read("samples")

    @property
    def proteins(self) -> Any:
        return self._read("proteins")

    @property
    def peptide_mappings(self) -> Any:
        return self._read("peptide_mappings")

    @property
    def expression(self) -> Any:
        return self._read("expression")

    def mhc_ms_peptides(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        return self._filter_fact("mhc_ms_peptides", sample_ids=sample_ids, columns=columns)

    def bulk_ms_peptides(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        return self._filter_fact("bulk_ms_peptides", sample_ids=sample_ids, columns=columns)

    def pmhc_assays(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        return self._filter_fact("pmhc_assays", sample_ids=sample_ids, columns=columns)

    def processing_assays(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        return self._filter_fact("processing_assays", sample_ids=sample_ids, columns=columns)

    def receptor_assays(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        return self._filter_fact("receptor_assays", sample_ids=sample_ids, columns=columns)

    def contrasts(
        self, *, sample_ids: Any | None = None, columns: list[str] | None = None, **_kw: Any
    ) -> Any:
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        tbl = self._read("contrasts", columns=columns)
        if int(tbl.num_rows) == 0:
            tbl = self._read("paired_comparisons", columns=columns)
        if sample_ids is None or int(tbl.num_rows) == 0:
            return tbl
        if "sample_id_a" in tbl.schema.names and "sample_id_b" in tbl.schema.names:
            m = pc.and_(
                pc.fill_null(pc.is_in(tbl["sample_id_a"], value_set=sample_ids), False),
                pc.fill_null(pc.is_in(tbl["sample_id_b"], value_set=sample_ids), False),
            )
            return tbl.filter(m).combine_chunks()
        return tbl

    def _filter_fact(
        self, name: str, *, sample_ids: Any | None = None, columns: list[str] | None = None
    ) -> Any:
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        tbl = self._read(name, columns=columns)
        if sample_ids is None or int(tbl.num_rows) == 0 or "sample_id" not in tbl.schema.names:
            return tbl
        m = pc.fill_null(pc.is_in(tbl["sample_id"], value_set=sample_ids), False)
        return tbl.filter(m).combine_chunks()


def _open_v2_release(release_dir: Path, *, verify_checksums: bool = True) -> Any:
    verify_hitlist_v2_release_integrity(release_dir, verify_checksums=verify_checksums)
    m_path = release_dir / "manifest.json"
    try:
        hl_mod = importlib.import_module("hitlist")
        open_fn = getattr(hl_mod, "open_release", None)
    except (ImportError, ModuleNotFoundError):
        open_fn = None
    if callable(open_fn) and m_path.is_file():
        # Declared files, sizes, row counts, and SHA-256 digests were already verified once
        # above by verify_hitlist_v2_release_integrity; avoid re-hashing multi-GB tables twice.
        open_kwargs: dict[str, Any] = {}
        try:
            sig = inspect.signature(open_fn)
            if "verify_hashes" in sig.parameters:
                open_kwargs["verify_hashes"] = False
        except (TypeError, ValueError):
            pass
        try:
            return open_fn(release_dir, **open_kwargs)
        except (ImportError, ModuleNotFoundError):
            pass
        except ValueError as exc:
            # Never swallow explicit format/checksum/integrity rejections from hitlist.open_release
            # (#287, #304); only fall back to _PureArrowV2Release for minimal synthetic fixtures
            # lacking optional format metadata.
            msg = str(exc).lower()
            if (
                ("format" in msg and "got none" not in msg)
                or "schema" in msg
                or "unsupported" in msg
                or "sha" in msg
                or "hash" in msg
                or "checksum" in msg
                or "mismatch" in msg
                or "missing" in msg
            ):
                raise
            if m_path.is_file():
                try:
                    m_obj = json.loads(m_path.read_text(encoding="utf-8"))
                    if isinstance(m_obj, dict) and m_obj.get("format"):
                        raise
                except ValueError:
                    raise
    return _PureArrowV2Release(release_dir)


def _manifest_declares_or_exists(rel: Any, filename: str) -> bool:
    files = (getattr(rel, "manifest", None) or {}).get("files") or {}
    if isinstance(files, Mapping) and filename in files:
        return True
    root = getattr(rel, "root", None)
    if root is not None and (Path(root) / filename).is_file():
        return True
    return False


def _read_v2_contrasts(rel: Any, *, sample_ids: Any | None = None) -> Any:
    """Read ``contrasts.parquet`` / ``paired_comparisons.parquet`` across hitlist versions."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    tbl: Any | None = None
    declared_or_present = [
        fn
        for fn in ("contrasts.parquet", "paired_comparisons.parquet")
        if _manifest_declares_or_exists(rel, fn)
    ]

    # hitlist 2.216.0's ``paired_comparisons()`` looks for ``paired_comparisons.parquet``
    # while v15 releases declare ``contrasts.parquet``; try explicit read_table first so
    # both schema eras work seamlessly!
    read_tbl = getattr(rel, "read_table", None)
    if callable(read_tbl):
        for fname in ("contrasts.parquet", "paired_comparisons.parquet"):
            is_expected = fname in declared_or_present
            try:
                cand = read_tbl(fname)
                if cand is not None and int(cand.num_rows) > 0:
                    tbl = cand
                    break
            except KeyError as exc:
                # New Hitlist clients index TABLE_SCHEMAS by the *current* filename.
                # A v4 file can exist and be declared, yet be unknown to the client.
                files = (getattr(rel, "manifest", None) or {}).get("files") or {}
                if (
                    fname == "contrasts.parquet"
                    and exc.args == (fname,)
                    and fname in files
                    and "paired_comparisons.parquet" not in files
                ):
                    import pyarrow.parquet as pq

                    with (Path(rel.root) / fname).open("rb") as fh:
                        exp_sha = (
                            files[fname].get("sha256") if isinstance(files[fname], dict) else None
                        )
                        if exp_sha and hashlib.file_digest(fh, "sha256").hexdigest() != exp_sha:
                            raise ValueError(
                                "Legacy contrast file differs from release manifest"
                            ) from exc
                        fh.seek(0)
                        tbl = pq.read_table(fh)
                    break  # Apply the same two-arm split filter below.
                if is_expected:
                    raise
                continue
            except (FileNotFoundError, ValueError):
                if is_expected:
                    raise
                continue

    if tbl is None:
        for attr, fname in (
            ("contrasts", "contrasts.parquet"),
            ("paired_comparisons", "paired_comparisons.parquet"),
        ):
            is_expected = fname in declared_or_present
            fn = getattr(rel, attr, None)
            if callable(fn):
                try:
                    cand = fn(sample_ids=sample_ids)
                    if cand is not None and int(cand.num_rows) > 0:
                        tbl = cand
                        break
                except (FileNotFoundError, KeyError, ValueError):
                    if is_expected:
                        raise
                    continue

    if tbl is None or int(tbl.num_rows) == 0:
        return pa.table({})
    # Hitlist SCHEMA_VERSION >= 5 renames contrast_type/id -> comparison_type/id;
    # attach canonical aliases so downstream contrast builders work across v4 and v5.
    c_names = set(tbl.schema.names)
    if "contrast_type" not in c_names and "comparison_type" in c_names:
        tbl = tbl.append_column("contrast_type", tbl["comparison_type"])
    if "contrast_id" not in c_names and "comparison_id" in c_names:
        tbl = tbl.append_column("contrast_id", tbl["comparison_id"])
    if (
        sample_ids is not None
        and "sample_id_a" in tbl.schema.names
        and "sample_id_b" in tbl.schema.names
    ):
        m = pc.and_(
            pc.fill_null(pc.is_in(tbl["sample_id_a"], value_set=sample_ids), False),
            pc.fill_null(pc.is_in(tbl["sample_id_b"], value_set=sample_ids), False),
        )
        tbl = tbl.filter(m).combine_chunks()
    return tbl


def _read_v2_fact(rel: Any, method_name: str, *, sample_ids: Any | None = None) -> Any:
    """Read an optional Hitlist v2 fact table, failing loudly if declared/present yet unreadable."""
    import pyarrow as pa

    fname = f"{method_name}.parquet"
    is_expected = _manifest_declares_or_exists(rel, fname)
    fn = getattr(rel, method_name, None)
    if not callable(fn):
        if is_expected:
            raise ValueError(
                f"Declared Hitlist v2 fact table {fname} has no reader method {method_name!r}"
            )
        return pa.table({})
    try:
        return fn(sample_ids=sample_ids)
    except (FileNotFoundError, KeyError, ValueError):
        if is_expected:
            raise
        return pa.table({})


def _read_v2_optional_peptide_mappings(rel: Any) -> Any | None:
    """Read ``peptide_mappings.parquet`` when declared/present, else return None."""
    manifest = getattr(rel, "manifest", None) or {}
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if isinstance(files, dict) and "peptide_mappings.parquet" not in files:
        root = getattr(rel, "root", None)
        if root is None or not (Path(root) / "peptide_mappings.parquet").is_file():
            return None
    return rel.peptide_mappings


def _load_v2_mhc_catalog(
    mhc_table: Any,
) -> tuple[dict[int, MHCInput], tuple[MHCInput, ...], dict[int, int]]:
    """Build ``(mhc_by_id, mhc_tuple, id_to_slot)`` from Hitlist v2 ``mhc.parquet`` (#247)."""
    mhc_by_id: dict[int, MHCInput] = {}
    seen_ids: set[int] = set()
    for row in mhc_table.to_pylist():
        mid = int(row["mhc_id"])
        if mid in seen_ids:
            raise ValueError(
                f"Duplicate mhc_id={mid} detected in Hitlist v2 mhc catalog "
                "(catalog IDs must be strictly unique, #247)."
            )
        seen_ids.add(mid)
        g1 = str(row.get("groove1") or "").strip().upper()
        g2 = str(row.get("groove2") or "").strip().upper()
        if not g1 or not g2:
            continue
        cls_raw = str(row.get("mhc_class") or "I").strip().upper()
        m_cls = "II" if cls_raw in ("II", "2", "CLASS_II") else "I"
        sp = str(row.get("species") or "").strip() or None
        s1 = str(row.get("stalk1") or "").strip().upper() or None
        s2 = str(row.get("stalk2") or "").strip().upper() or None
        prov: dict[str, Any] = {
            "mhc_id": mid,
            "allele": str(row.get("canonical_allele") or "").strip(),
            "gene": str(row.get("gene") or "").strip(),
            "species_category": str(row.get("species_category") or "").strip(),
            "is_mutant": bool(row.get("is_mutant", False)),
        }
        bg = str(row.get("binding_groove") or "").strip().upper()
        gs = str(row.get("groove_surface") or "").strip().upper()
        if bg:
            prov["binding_groove"] = bg
        if gs:
            prov["groove_surface"] = gs
        mhc_by_id[mid] = ensure_4domain_mhc(
            MHCInput(
                groove1=g1,
                groove2=g2,
                stalk1=s1,
                stalk2=s2,
                mhc_class=m_cls,
                species1=sp,
                species2=sp,
                provenance=prov,
            )
        )
    ordered_ids = sorted(mhc_by_id)
    mhc_tuple = tuple(mhc_by_id[i] for i in ordered_ids)
    id_to_slot = {mid: slot for slot, mid in enumerate(ordered_ids)}
    return mhc_by_id, mhc_tuple, id_to_slot


def _filter_samples_table(
    samples: Any,
    policy: HitlistV2LoadPolicy,
    *,
    extra_splits: tuple[str, ...] = (),
) -> Any:
    """Apply split, year-embargo, partition, study, predicted-restriction & FDR filters in C++."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n = int(samples.num_rows)
    if n == 0:
        return samples
    names = set(samples.schema.names)
    if "sample_id" in names:
        sid_col = samples["sample_id"]
        if sid_col.null_count > 0:
            raise ValueError("samples.parquet contains null sample_id entries")
        if int(pc.count_distinct(sid_col).as_py() or 0) != n:
            raise ValueError(
                "samples.parquet contains duplicate sample_id keys; "
                "refusing ambiguous metadata join (#285)"
            )
    mask = pa.array([True] * n, type=pa.bool_())

    canon_splits = {
        _normalize_split_request(s, allow_test_split=bool(policy.allow_test_split))
        for s in (*policy.splits, *extra_splits)
        if str(s).strip()
    }
    if "split" not in names:
        if canon_splits or not policy.allow_test_split:
            raise ValueError(
                "samples.parquet is missing required 'split' column; "
                "refusing unfiltered split load (#286)"
            )
    else:
        sp_c = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(samples["split"].cast(pa.string()), ""))
        )
        if not policy.allow_test_split:
            # Always exclude explicitly sealed test samples unless authorized (#244)
            mask = pc.and_(mask, pc.fill_null(pc.not_equal(sp_c, "test"), False))
        if canon_splits:
            norm_targets = set(canon_splits)
            if "validation" in norm_targets:
                norm_targets.add("val")
            mask = pc.and_(
                mask, pc.fill_null(pc.is_in(sp_c, value_set=pa.array(sorted(norm_targets))), False)
            )

    if policy.max_reference_year is not None and "reference_year" in names:
        yr = samples["reference_year"].cast(pa.int32())
        yr_ok = pc.fill_null(pc.less_equal(yr, int(policy.max_reference_year)), False)
        if policy.include_unknown_reference_year:
            yr_ok = pc.or_(yr_ok, pc.is_null(yr))
        mask = pc.and_(mask, yr_ok)

    if policy.exclude_benchmark_partitions and "benchmark_partition" in names:
        bp = pc.utf8_lower(
            pc.utf8_trim_whitespace(
                pc.fill_null(samples["benchmark_partition"].cast(pa.string()), "")
            )
        )
        excl_bp = [str(x).strip().lower() for x in policy.exclude_benchmark_partitions]
        mask = pc.and_(
            mask, pc.invert(pc.fill_null(pc.is_in(bp, value_set=pa.array(excl_bp)), False))
        )

    if policy.exclude_pmids and "pmid" in names:
        pm = samples["pmid"].cast(pa.int64())
        mask = pc.and_(
            mask,
            pc.invert(
                pc.fill_null(
                    pc.is_in(pm, value_set=pa.array(list(policy.exclude_pmids), type=pa.int64())),
                    False,
                )
            ),
        )

    if policy.exclude_study_ids and "study_id" in names:
        st = pc.fill_null(samples["study_id"].cast(pa.string()), "")
        mask = pc.and_(
            mask,
            pc.invert(
                pc.fill_null(
                    pc.is_in(st, value_set=pa.array(list(policy.exclude_study_ids))), False
                )
            ),
        )

    if policy.exclude_dataset_ids and "dataset_id" in names:
        ds_c = pc.fill_null(samples["dataset_id"].cast(pa.string()), "")
        mask = pc.and_(
            mask,
            pc.invert(
                pc.fill_null(
                    pc.is_in(ds_c, value_set=pa.array(list(policy.exclude_dataset_ids))), False
                )
            ),
        )

    if policy.exclude_predicted_restriction and "has_predicted_restriction" in names:
        hpr = pc.fill_null(samples["has_predicted_restriction"].cast(pa.bool_()), False)
        mask = pc.and_(mask, pc.invert(hpr))

    if policy.allowed_fdr_tiers is not None and "fdr_tier" in names:
        ft = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(samples["fdr_tier"].cast(pa.string()), ""))
        )
        ok_ft = [str(x).strip().lower() for x in policy.allowed_fdr_tiers] + [""]
        mask = pc.and_(mask, pc.fill_null(pc.is_in(ft, value_set=pa.array(ok_ft)), False))

    return samples.filter(pc.fill_null(mask, False)).combine_chunks()


def _join_samples_columns(
    fact: Any,
    samples: Any,
    *,
    sample_id_col: str = "sample_id",
    include_sample_mhc_fallback: bool = True,
) -> Any:
    """Attach selected ``samples.parquet`` columns onto ``fact`` in vectorized C++ PyArrow."""
    if fact is None or int(fact.num_rows) == 0 or int(samples.num_rows) == 0:
        return fact
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    if "sample_id" in samples.schema.names:
        n_s = int(samples.num_rows)
        if int(pc.count_distinct(samples["sample_id"]).as_py() or 0) != n_s:
            raise ValueError(
                "samples.parquet contains duplicate sample_id keys; "
                "refusing ambiguous metadata join (#285)"
            )
    s_idx = pc.index_in(fact[sample_id_col], value_set=samples["sample_id"])
    valid = pc.is_valid(s_idx)
    if not bool(pc.all(valid).as_py()):
        fact = fact.filter(valid).combine_chunks()
        s_idx = pc.index_in(fact[sample_id_col], value_set=samples["sample_id"])
    if int(fact.num_rows) == 0:
        return fact

    fact_names = set(fact.schema.names)
    samp_names = set(samples.schema.names)
    out = fact

    # Resolve mhc_ids: NULL inherits sample default; explicit empty list [] is preserved (#288)
    if include_sample_mhc_fallback and "mhc_ids" in samp_names:
        samp_mids = pc.take(samples["mhc_ids"], s_idx).cast(pa.list_(pa.int32()))
        if "mhc_ids" in fact_names:
            f_mids = fact["mhc_ids"]
            if pa.types.is_null(f_mids.type) or (
                hasattr(f_mids.type, "value_type") and pa.types.is_null(f_mids.type.value_type)
            ):
                eff_mids = samp_mids
            else:
                f_mids_i32 = f_mids.cast(pa.list_(pa.int32()))
                eff_mids = pc.if_else(pc.is_valid(f_mids_i32), f_mids_i32, samp_mids)
            out = out.set_column(out.schema.get_field_index("mhc_ids"), "mhc_ids", eff_mids)
        else:
            out = out.append_column("mhc_ids", samp_mids)

    for col in _SAMPLE_JOIN_COLS:
        if col not in samp_names:
            continue
        if col in fact_names:
            # Prefer non-empty row-level ms_id_evidence when present (SCHEMA_VERSION >= 3)
            if col == "ms_id_evidence":
                f_str = pc.fill_null(out[col].cast(pa.string()), "")
                s_str = pc.fill_null(pc.take(samples[col], s_idx).cast(pa.string()), "")
                merged_c = pc.if_else(pc.greater(pc.utf8_length(f_str), 0), f_str, s_str)
                out = out.set_column(out.schema.get_field_index(col), col, merged_c)
            continue
        out = out.append_column(col, pc.take(samples[col], s_idx))
    return out


_CONTRAST_ARM_B_JOIN_COLS: tuple[str, ...] = (
    "mhc_ids",
    "active_machinery",
    "absent_machinery",
    "cytokines",
    "perturbation_mode",
    "perturbation_target",
    "incubation_time_min",
    "temperature_c",
    "ph",
    "digestion_enzyme",
    "processing_pathway",
    "ms_acquisition_scheme",
    "ms_analyzer_family",
    "ms_ion_mobility",
    "ms_fragmentation_mode",
    "ms_alkylation_state",
    "ms_reduction_reagent",
    "ms_alkylation_timing",
    "ms_labeling_chemistry",
    "ms_prep_protocol",
    "ms_search_mode",
    "ms_rescoring_method",
    "ms_id_evidence",
)


def _join_contrast_arm_b_columns(contrasts: Any, samples: Any) -> Any:
    """Attach Arm-B (``sample_id_b``) biological metadata with prefix ``arm_b_`` in C++ PyArrow.

    Also repairs genetic-loss contrasts (e.g. ``hap1_b2m_ko`` vs ``hap1_wildtype``) where Arm A
    has empty ``mhc_ids`` because surface MHC was knocked out, inheriting Arm B's MHC alleles
    so Stage 3 MHC presentation loss is not mis-routed as an MHC-free Stage 2 assay.
    """
    if (
        contrasts is None
        or int(contrasts.num_rows) == 0
        or samples is None
        or int(samples.num_rows) == 0
        or "sample_id_b" not in contrasts.schema.names
        or "sample_id" not in samples.schema.names
    ):
        return contrasts
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    sb_idx = pc.index_in(contrasts["sample_id_b"], value_set=samples["sample_id"])
    samp_names = set(samples.schema.names)
    out = contrasts
    out_names = set(out.schema.names)
    for col in _CONTRAST_ARM_B_JOIN_COLS:
        if col not in samp_names:
            continue
        b_name = f"arm_b_{col}"
        if b_name in out_names:
            continue
        taken = pc.take(samples[col], sb_idx)
        if col == "mhc_ids":
            taken = taken.cast(pa.list_(pa.int32()))
        out = out.append_column(b_name, taken)
        out_names.add(b_name)

    # Inherit arm_b_mhc_ids when mhc_ids is empty on a genetic loss arm A (e.g. B2M KO)
    if {"mhc_ids", "arm_b_mhc_ids", "perturbation_mode"} <= out_names:
        cur_m = out["mhc_ids"].cast(pa.list_(pa.int32()))
        b_m = out["arm_b_mhc_ids"].cast(pa.list_(pa.int32()))
        cur_empty = pc.equal(pc.fill_null(pc.list_value_length(cur_m), 0), 0)
        b_nonempty = pc.greater(pc.fill_null(pc.list_value_length(b_m), 0), 0)
        pm_l = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(out["perturbation_mode"].cast(pa.string()), ""))
        )
        is_loss_mode = pc.is_in(
            pm_l, value_set=pa.array(["knockout", "knockdown", "inhibitor", "loss_of_function"])
        )
        inherit_m = pc.and_(pc.and_(cur_empty, b_nonempty), is_loss_mode)
        if bool(pc.any(pc.fill_null(inherit_m, False)).as_py()):
            eff_m = pc.if_else(inherit_m, b_m, cur_m)
            out = out.set_column(out.schema.get_field_index("mhc_ids"), "mhc_ids", eff_m)
    return out


def _load_protein_localization_columns(release_dir: Path) -> Any | None:
    """Read only ``(protein_id, primary_subcellular_localization)`` from ``proteins.parquet``."""
    prot_path = release_dir / "proteins.parquet"
    if not prot_path.is_file():
        return None
    import pyarrow.parquet as pq

    names = set(pq.read_schema(prot_path).names)
    loc_col = (
        "primary_subcellular_localization"
        if "primary_subcellular_localization" in names
        else ("subcellular_localization" if "subcellular_localization" in names else None)
    )
    if loc_col is None or "protein_id" not in names:
        return None
    return pq.read_table(prot_path, columns=["protein_id", loc_col])


class _PrimaryMappingIndex:
    """Compact C++ dictionary-join lookup built from ``peptide_mappings.parquet`` (is_primary)."""

    def __init__(self, mapping_table: Any, proteins_loc_table: Any | None = None) -> None:
        self._peps: Any = None
        self._sn: Any = None
        self._sc: Any = None
        self._nt: Any = None
        self._ct: Any = None
        self._pid: Any = None
        self._loc: Any = None
        self._dict_map: dict[str, tuple[str, str, bool, bool]] = {}
        if mapping_table is None or int(mapping_table.num_rows) == 0:
            return
        import pyarrow as pa
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        names = set(mapping_table.schema.names)
        if "peptide" not in names:
            return
        sub = (
            mapping_table.filter(pc.fill_null(mapping_table["is_primary"].cast(pa.bool_()), False))
            if "is_primary" in names
            else mapping_table
        ).combine_chunks()
        if int(sub.num_rows) == 0:
            return
        peps_u = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
        )
        # Deduplicate keeping first occurrence per unique peptide in O(N) NumPy
        d_enc = pc.dictionary_encode(peps_u).combine_chunks()
        idx_arr = d_enc.indices.to_numpy(zero_copy_only=False)
        n_u = len(d_enc.dictionary)
        first_pos = np.full(n_u, -1, dtype=np.int32)
        first_pos[idx_arr[::-1]] = np.arange(len(idx_arr) - 1, -1, -1, dtype=np.int32)
        take_idx = pa.array(first_pos[first_pos >= 0], type=pa.int32())
        dedup = sub.take(take_idx)

        self._peps = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(dedup["peptide"].cast(pa.string()), ""))
        )
        self._sn = (
            pc.utf8_upper(pc.fill_null(dedup["n_flank"].cast(pa.string()), ""))
            if "n_flank" in names
            else pa.array([""] * int(dedup.num_rows), type=pa.string())
        )
        self._sc = (
            pc.utf8_upper(pc.fill_null(dedup["c_flank"].cast(pa.string()), ""))
            if "c_flank" in names
            else pa.array([""] * int(dedup.num_rows), type=pa.string())
        )
        self._nt = (
            pc.fill_null(dedup["n_terminus"].cast(pa.bool_()), False)
            if "n_terminus" in names
            else pa.array([False] * int(dedup.num_rows), type=pa.bool_())
        )
        self._ct = (
            pc.fill_null(dedup["c_terminus"].cast(pa.bool_()), False)
            if "c_terminus" in names
            else pa.array([False] * int(dedup.num_rows), type=pa.bool_())
        )
        self._pid = (
            dedup["protein_id"].cast(pa.int32())
            if "protein_id" in names
            else pa.array([-1] * int(dedup.num_rows), type=pa.int32())
        )
        if proteins_loc_table is not None and int(proteins_loc_table.num_rows) > 0:
            p_names = set(proteins_loc_table.schema.names)
            loc_col = (
                "primary_subcellular_localization"
                if "primary_subcellular_localization" in p_names
                else ("subcellular_localization" if "subcellular_localization" in p_names else None)
            )
            if loc_col is not None and "protein_id" in p_names:
                from .biological_context import canonicalize_source_localization

                p_ids = proteins_loc_table["protein_id"].cast(pa.int32()).combine_chunks()
                raw_loc = pc.fill_null(
                    proteins_loc_table[loc_col].cast(pa.string()), ""
                ).combine_chunks()
                loc_dict = pc.dictionary_encode(raw_loc)
                canon_dict = pa.array(
                    [
                        canonicalize_source_localization(v) or ""
                        for v in loc_dict.dictionary.to_pylist()
                    ],
                    type=pa.string(),
                )
                p_canon_loc = pc.take(canon_dict, loc_dict.indices)
                pid_pos = pc.index_in(self._pid, value_set=p_ids)
                self._loc = pc.fill_null(pc.take(p_canon_loc, pid_pos), "")

    def __len__(self) -> int:
        return int(len(self._peps)) if self._peps is not None else 0

    def attach_to_table(self, table: Any) -> tuple[Any, int]:
        """Attach flanks, termini, ``protein_id``, and ``source_localization``."""
        if table is None or int(table.num_rows) == 0 or self._peps is None:
            return table, 0
        import pyarrow as pa
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        if "peptide" not in table.schema.names:
            return table, 0
        peps_u = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
        )
        pos = pc.index_in(peps_u, value_set=self._peps)
        valid = pc.is_valid(pos)
        n_hit = int(pc.sum(valid).as_py() or 0)
        if n_hit == 0:
            return table, 0

        sn = pc.fill_null(pc.take(self._sn, pos), "")
        sc = pc.fill_null(pc.take(self._sc, pos), "")
        nt = pc.fill_null(pc.take(self._nt, pos), False)
        ct = pc.fill_null(pc.take(self._ct, pos), False)
        pid = pc.fill_null(pc.take(self._pid, pos), -1)

        cols_to_attach: list[tuple[str, Any]] = [
            ("source_n", sn),
            ("source_c", sc),
            ("n_terminus", nt),
            ("c_terminus", ct),
            ("protein_id", pid),
        ]
        if self._loc is not None:
            cols_to_attach.append(
                ("source_localization", pc.fill_null(pc.take(self._loc, pos), ""))
            )

        out = table
        for col_name, arr in cols_to_attach:
            if col_name in out.schema.names:
                out = out.set_column(out.schema.get_field_index(col_name), col_name, arr)
            else:
                out = out.append_column(col_name, arr)
        return out, n_hit

    def lookup(self, peptide: str) -> tuple[str, str, bool, bool] | None:
        """Lazy O(1) peptide lookup compatible with ``PeptideFlankHydrator.lookup``."""
        if self._peps is None:
            return None
        if not self._dict_map:
            for p_s, sn_s, sc_s, nt_b, ct_b in zip(
                self._peps.to_pylist(),
                self._sn.to_pylist(),
                self._sc.to_pylist(),
                self._nt.to_pylist(),
                self._ct.to_pylist(),
                strict=True,
            ):
                if sn_s or sc_s:
                    self._dict_map[str(p_s)] = (str(sn_s), str(sc_s), bool(nt_b), bool(ct_b))
        return self._dict_map.get(str(peptide or "").strip().upper())


@dataclass
class HitlistV2SharedContext:
    """Shared open Hitlist v2 release handle + prebuilt MHC catalog and peptide-mapping index.

    Opens ``mhc.parquet``, ``samples.parquet``, and builds ``_PrimaryMappingIndex`` once so
    train/val primary loaders, ``IndirectMSIntensitySampler``, ``IndirectAssaySampler``, and
    held-out validation bundles reuse the exact same read-only metadata without re-reading or
    re-indexing 2.47M+ peptide mappings repeatedly at startup.
    """

    release_dir: Path
    rel: Any
    manifest: dict[str, Any]
    samples_table: Any
    mhc_by_id: dict[int, MHCInput]
    mhc_tuple: tuple[MHCInput, ...]
    id_to_slot: dict[int, int]
    pmap_idx: _PrimaryMappingIndex
    integrity_receipt: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(
        cls,
        release_dir: str | Path,
        *,
        verify_checksums: bool = True,
    ) -> HitlistV2SharedContext:
        d = Path(release_dir)
        if not is_hitlist_v2_release_dir(d):
            raise FileNotFoundError(
                f"Not a valid Hitlist v2 open_release directory (missing {_V2_REQUIRED_FILES}): {d}"
            )
        integrity_receipt = verify_hitlist_v2_release_integrity(
            d, verify_checksums=verify_checksums
        )
        rel = _open_v2_release(d, verify_checksums=False)
        manifest = dict(getattr(rel, "manifest", {}) or {})
        mhc_by_id, mhc_tuple, id_to_slot = _load_v2_mhc_catalog(rel.mhc)
        samples_table = rel.samples
        pmap_idx = _PrimaryMappingIndex(
            _read_v2_optional_peptide_mappings(rel),
            proteins_loc_table=_load_protein_localization_columns(d),
        )
        return cls(
            release_dir=d,
            rel=rel,
            manifest=manifest,
            samples_table=samples_table,
            mhc_by_id=mhc_by_id,
            mhc_tuple=mhc_tuple,
            id_to_slot=id_to_slot,
            pmap_idx=pmap_idx,
            integrity_receipt=integrity_receipt,
        )

    def close(self) -> None:
        """Release any cached Parquet tables held on the underlying release handle."""
        cache = getattr(self.rel, "_cache", None)
        if isinstance(cache, dict):
            cache.clear()
        close_fn = getattr(self.rel, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:  # noqa: BLE001
                pass


def _filter_canonical_peptides_and_hygiene(
    table: Any,
    *,
    policy: HitlistV2LoadPolicy,
    excluded_mhc_ids: set[int],
    exclude_prefixes: tuple[str, ...],
    protected: Any | None,
    is_val_req: bool,
) -> tuple[Any, dict[str, int]]:
    """Apply canonical 20-AA, predicted-restriction, contaminant, holdout-species & embargo."""
    stats = {"pred_restr_dropped": 0, "contaminant_dropped": 0}
    if table is None or int(table.num_rows) == 0:
        return table, stats
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(table.schema.names)
    peps = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
    )
    keep = pc.and_(
        pc.greater_equal(pc.utf8_length(peps), int(policy.min_peptide_len)),
        pc.match_substring_regex(peps, "^[ACDEFGHIKLMNPQRSTVWY]+$"),
    )
    if policy.exclude_predicted_restriction and "is_predicted_restriction" in names:
        is_pr = pc.fill_null(table["is_predicted_restriction"].cast(pa.bool_()), False)
        stats["pred_restr_dropped"] = int(pc.sum(pc.and_(keep, is_pr)).as_py() or 0)
        keep = pc.and_(keep, pc.invert(is_pr))
    if policy.exclude_contaminants and "is_potential_contaminant" in names:
        is_ct = pc.fill_null(table["is_potential_contaminant"].cast(pa.bool_()), False)
        stats["contaminant_dropped"] = int(pc.sum(pc.and_(keep, is_ct)).as_py() or 0)
        keep = pc.and_(keep, pc.invert(is_ct))
    if exclude_prefixes and not is_val_req:
        keep = pc.and_(
            keep,
            _holdout_species_keep_mask(
                table, excluded_mhc_ids=excluded_mhc_ids, exclude_prefixes=exclude_prefixes
            ),
        )
    if protected is not None and not is_val_req:
        keep = pc.and_(keep, _filter_table_by_protected(table, peps, protected))
    return table.filter(pc.fill_null(keep, False)).combine_chunks(), stats


def audit_modified_pmhc_observations(
    pmhc: Any,
    mhc_by_id: Mapping[int, Any] | None = None,
    *,
    discordant_log10_threshold: float = 0.5,
) -> tuple[Any, dict[str, Any]]:
    """Audit modified ``pmhc_assays`` rows before base-peptide collapse (#297).

    Returns ``(table_with_has_ptm, audit_dict)`` without mutating biological sequence inputs.
    Quantifies modified rows (``peptide_proforma != peptide``) by endpoint/split/class,
    distinct ``(mhc_ids, base_peptide)`` keys carrying multiple distinct peptide forms, and
    colliding keys with incompatible quantitative concentrations or binary/inequality outcomes.
    """
    import math

    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    n_total = int(pmhc.num_rows) if pmhc is not None else 0
    empty_audit: dict[str, Any] = {
        "total_rows": n_total,
        "modified_rows": 0,
        "excluded_modified_rows": 0,
        "modified_by_endpoint": {},
        "modified_by_split": {},
        "modified_by_class": {},
        "colliding_base_keys": 0,
        "discordant_collision_keys": 0,
        "sample_collisions": [],
    }
    if pmhc is None or n_total == 0:
        return pmhc, empty_audit

    names = set(pmhc.schema.names)
    if "peptide" not in names or "peptide_proforma" not in names:
        if "has_ptm" not in names:
            pmhc = pmhc.append_column("has_ptm", pa.array([False] * n_total, type=pa.bool_()))
        return pmhc, empty_audit

    pep = pc.utf8_upper(
        pc.utf8_trim_whitespace(pc.fill_null(pmhc["peptide"].cast(pa.string()), ""))
    )
    prof = pc.utf8_trim_whitespace(pc.fill_null(pmhc["peptide_proforma"].cast(pa.string()), ""))
    prof_upper = pc.utf8_upper(prof)
    is_mod = pc.and_(pc.greater(pc.utf8_length(prof), 0), pc.not_equal(prof_upper, pep))
    is_mod = pc.fill_null(is_mod, False)
    if "has_ptm" not in names:
        pmhc = pmhc.append_column("has_ptm", is_mod)
    else:
        existing_ptm = pc.fill_null(pmhc["has_ptm"].cast(pa.bool_()), False)
        merged_ptm = pc.or_(existing_ptm, is_mod)
        pmhc = pmhc.set_column(pmhc.schema.get_field_index("has_ptm"), "has_ptm", merged_ptm)

    n_mod = int(pc.sum(is_mod).as_py() or 0)
    if n_mod == 0:
        return pmhc, empty_audit

    mod_sub = pmhc.filter(is_mod)
    mod_eps: dict[str, int] = {}
    if "endpoint" in names:
        for e in mod_sub["endpoint"].to_pylist():
            ek = str(e or "unknown").strip().lower() or "unknown"
            mod_eps[ek] = mod_eps.get(ek, 0) + 1
    mod_splits: dict[str, int] = {}
    if "split" in names:
        for s in mod_sub["split"].to_pylist():
            sk = str(s or "unknown").strip().lower() or "unknown"
            mod_splits[sk] = mod_splits.get(sk, 0) + 1
    mod_classes: dict[str, int] = {}
    if mhc_by_id is not None and "mhc_ids" in names:
        has_m, is_c2 = _classify_mhc_class_array(mod_sub, mhc_by_id)
        for hm, c2 in zip(has_m.tolist(), is_c2.tolist(), strict=True):
            ck = ("II" if c2 else "I") if hm else "untyped"
            mod_classes[ck] = mod_classes.get(ck, 0) + 1

    # Focus collision check strictly on base peptides that appear in at least one modified row
    mod_base_peps = pc.unique(
        pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(mod_sub["peptide"].cast(pa.string()), ""))
        )
    )
    rel_mask = pc.fill_null(pc.is_in(pep, value_set=mod_base_peps), False)
    rel = pmhc.filter(rel_mask)
    rel_peps = [str(x or "").strip().upper() for x in rel["peptide"].to_pylist()]
    rel_profs = [str(x or "").strip() for x in rel["peptide_proforma"].to_pylist()]
    rel_mids = (
        rel["mhc_ids"].to_pylist() if "mhc_ids" in names else [[] for _ in range(int(rel.num_rows))]
    )
    rel_eps = (
        [str(x or "").strip().lower() for x in rel["endpoint"].to_pylist()]
        if "endpoint" in names
        else [""] * int(rel.num_rows)
    )
    rel_vals = rel["value"].to_pylist() if "value" in names else [None] * int(rel.num_rows)
    rel_quals = (
        [str(x or "=").strip() for x in rel["qualifier"].to_pylist()]
        if "qualifier" in names
        else ["="] * int(rel.num_rows)
    )

    by_key: dict[tuple[tuple[int, ...], str], dict[str, list[tuple[str, float | None, str]]]] = {}
    for p_s, pf_s, mids, ep_s, val_v, q_s in zip(
        rel_peps, rel_profs, rel_mids, rel_eps, rel_vals, rel_quals, strict=True
    ):
        mk = tuple(sorted(int(m) for m in (mids or []) if m is not None))
        form_s = pf_s if pf_s else p_s
        fv: float | None = None
        if val_v is not None:
            try:
                cand_f = float(val_v)
                if math.isfinite(cand_f):
                    fv = cand_f
            except (TypeError, ValueError):
                fv = None
        by_key.setdefault((mk, p_s), {}).setdefault(form_s, []).append((ep_s, fv, q_s))

    colliding_n = 0
    discordant_n = 0
    disc_samples: list[dict[str, Any]] = []
    conc_samples: list[dict[str, Any]] = []
    for (mk, p_s), form_map in sorted(by_key.items()):
        if len(form_map) < 2:
            continue
        colliding_n += 1
        ep_to_form_vals: dict[str, dict[str, list[tuple[float | None, str]]]] = {}
        for form_s, entries in form_map.items():
            for ep_s, fv, q_s in entries:
                ep_to_form_vals.setdefault(ep_s, {}).setdefault(form_s, []).append((fv, q_s))
        is_disc = False
        disc_detail: dict[str, Any] | None = None
        for ep_s, fm in sorted(ep_to_form_vals.items()):
            if len(fm) < 2:
                continue
            per_form_meds: list[float] = []
            per_form_quals: set[str] = set()
            is_binary_ep = ep_s in ("qualitative_binding", "tcell_response", "tcr_binding")
            for _fs, pairs in fm.items():
                pos_vs = [v for v, _ in pairs if v is not None]
                for _, q_s in pairs:
                    if q_s in ("<", "<=", ">", ">="):
                        per_form_quals.add(q_s[0])
                if is_binary_ep and pos_vs:
                    per_form_meds.append(float(np.median(pos_vs)))
                else:
                    log_vs = [math.log10(v) for v in pos_vs if v > 0.0]
                    if log_vs:
                        per_form_meds.append(float(np.median(log_vs)))
            if is_binary_ep and len(per_form_meds) >= 2:
                if (max(per_form_meds) >= 0.5) != (min(per_form_meds) >= 0.5):
                    is_disc = True
                    disc_detail = {"endpoint": ep_s, "reason": "opposing_binary_calls"}
                    break
            elif len(per_form_meds) >= 2:
                spread = max(per_form_meds) - min(per_form_meds)
                if spread >= float(discordant_log10_threshold):
                    is_disc = True
                    disc_detail = {
                        "endpoint": ep_s,
                        "reason": "concentration_log10_spread",
                        "log10_spread": round(spread, 4),
                    }
                    break
                if "<" in per_form_quals and ">" in per_form_quals:
                    is_disc = True
                    disc_detail = {"endpoint": ep_s, "reason": "opposing_inequalities"}
                    break
        rec_s = {
            "peptide": p_s,
            "mhc_ids": list(mk),
            "forms": sorted(form_map.keys()),
            "discordant": is_disc,
            **(disc_detail or {}),
        }
        if is_disc:
            discordant_n += 1
            if len(disc_samples) < 10:
                disc_samples.append(rec_s)
        elif len(conc_samples) < 10:
            conc_samples.append(rec_s)
    samples = (disc_samples + conc_samples)[:10]

    return pmhc, {
        "total_rows": n_total,
        "modified_rows": n_mod,
        "excluded_modified_rows": 0,
        "modified_by_endpoint": dict(sorted(mod_eps.items())),
        "modified_by_split": dict(sorted(mod_splits.items())),
        "modified_by_class": dict(sorted(mod_classes.items())),
        "colliding_base_keys": colliding_n,
        "discordant_collision_keys": discordant_n,
        "sample_collisions": samples,
    }


def _deduplicate_ms_presence_table(table: Any) -> tuple[Any, int]:
    """Deduplicate ``(study_id, mhc_ids, peptide_proforma)`` in C++/NumPy (#242 Rule 3)."""
    n = int(table.num_rows)
    if n <= 1:
        return table, 0
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(table.schema.names)
    study_col = (
        pc.fill_null(table["study_id"].cast(pa.string()), "")
        if "study_id" in names
        else pa.array([""] * n, type=pa.string())
    )
    pep_col = (
        pc.fill_null(table["peptide_proforma"].cast(pa.string()), "")
        if "peptide_proforma" in names
        else pc.fill_null(table["peptide"].cast(pa.string()), "")
    )
    if "peptide" in names and "peptide_proforma" in names:
        pep_col = pc.if_else(
            pc.greater(pc.utf8_length(pep_col), 0),
            pep_col,
            pc.fill_null(table["peptide"].cast(pa.string()), ""),
        )
    st_enc = pc.dictionary_encode(study_col)
    if hasattr(st_enc, "combine_chunks"):
        st_enc = st_enc.combine_chunks()
    p_enc = pc.dictionary_encode(pep_col)
    if hasattr(p_enc, "combine_chunks"):
        p_enc = p_enc.combine_chunks()
    st_ids = st_enc.indices.to_numpy(zero_copy_only=False)
    p_ids = p_enc.indices.to_numpy(zero_copy_only=False)

    if "mhc_ids" in names:
        m_arr = table["mhc_ids"].combine_chunks()
        offsets = m_arr.offsets.to_numpy(zero_copy_only=False)
        flat = m_arr.values.to_numpy(zero_copy_only=False)
        lens = (offsets[1:] - offsets[:-1]).astype(np.uint64)
        # Vectorized O(M) order-invariant SplitMix64 bag hash (<40ms for 14M rows, zero loop!)
        if len(flat) > 0:
            with np.errstate(over="ignore"):
                z = flat.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
                z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                e_hash = z ^ (z >> np.uint64(31))
                csum = np.empty(len(e_hash) + 1, dtype=np.uint64)
                csum[0] = np.uint64(0)
                np.cumsum(e_hash, out=csum[1:])
                m_hash = (csum[offsets[1:]] - csum[offsets[:-1]]) ^ (
                    lens * np.uint64(0x9E3779B97F4A7C15)
                )
        else:
            m_hash = np.zeros(n, dtype=np.uint64)
    else:
        m_hash = np.zeros(n, dtype=np.uint64)

    # Combine (study_idx, pep_idx, mhc_bag_hash) into a 128-bit structured key for O(N log N) dedup
    key_a = (st_ids.astype(np.uint64) << np.uint64(32)) | (
        p_ids.astype(np.uint64) & np.uint64(0xFFFFFFFF)
    )
    rec = np.empty(n, dtype=[("a", np.uint64), ("b", np.uint64)])
    rec["a"] = key_a
    rec["b"] = m_hash
    _, first_idx = np.unique(rec, return_index=True)
    if len(first_idx) == n:
        return table, 0
    first_idx.sort()
    dedup = table.take(pa.array(first_idx.astype(np.int32), type=pa.int32()))
    return dedup, n - int(dedup.num_rows)


def _compute_within_sample_rank_gauss_column(sample_ids: Any, intensities: Any) -> Any:
    """Vectorized within-sample Rank-Gauss transform ``Phi^-1(rank / (N_s + 1))`` (#243 Obj 3)."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    from .ms_intensity_pairs import compute_within_sample_rank_gauss

    pc: Any = _pc_mod
    if pa.types.is_string(sample_ids.type) or pa.types.is_large_string(sample_ids.type):
        sids = (
            pc.dictionary_encode(sample_ids)
            .combine_chunks()
            .indices.to_numpy(zero_copy_only=False)
            .astype(np.int64, copy=False)
        )
    else:
        sids = np.asarray(sample_ids.to_numpy(zero_copy_only=False), dtype=np.int64)
    vals = np.asarray(
        intensities.cast(pa.float64()).to_numpy(zero_copy_only=False), dtype=np.float64
    )
    return pa.array(
        compute_within_sample_rank_gauss(sids, vals, min_group_size=5), type=pa.float32()
    )


def _normalize_v2_obs_id(table: Any, prefix: str) -> Any:
    """Rename ``obs_id`` -> ``observation_id`` string column cleanly."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    if "observation_id" in table.schema.names:
        return table
    if "obs_id" in table.schema.names:
        oid_col = pc.binary_join_element_wise(
            pa.scalar(f"{prefix}:"), table["obs_id"].cast(pa.string()), pa.scalar("")
        )
        return table.append_column("observation_id", oid_col)
    return table


def _classify_mhc_class_array(
    table: Any, mhc_by_id: Mapping[int, MHCInput]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(has_mhc_bool, is_class2_bool)`` per row directly from ``mhc_ids``/``mhc_class``."""
    n = int(table.num_rows)
    has_mhc = np.zeros(n, dtype=bool)
    is_cls2 = np.zeros(n, dtype=bool)
    if n == 0:
        return has_mhc, is_cls2
    cls2_ids = {int(mid) for mid, m in mhc_by_id.items() if m.mhc_class == "II"}
    names = set(table.schema.names)
    if "mhc_ids" in names:
        m_arr = table["mhc_ids"].combine_chunks()
        offsets = m_arr.offsets.to_numpy(zero_copy_only=False)
        flat = m_arr.values.to_numpy(zero_copy_only=False)
        lens = offsets[1:] - offsets[:-1]
        has_mhc = lens > 0
        if len(flat) > 0 and bool(has_mhc.any()):
            first_mids = flat[offsets[:-1][has_mhc]]
            is_c2_flat = np.isin(first_mids, np.fromiter(cls2_ids, dtype=np.int64))
            is_cls2[has_mhc] = is_c2_flat
    if "mhc_class" in names:
        mc_list = table["mhc_class"].to_pylist()
        for i in range(n):
            if not has_mhc[i] and str(mc_list[i] or "").strip().upper() in ("II", "2"):
                is_cls2[i] = True
    return has_mhc, is_cls2


def load_hitlist_v2_release(
    release_dir: str | Path,
    *,
    policy: HitlistV2LoadPolicy | None = None,
    protected: Any | None = None,
    stream_postprocess: Mapping[str, Any] | None = None,
    shared_ctx: HitlistV2SharedContext | None = None,
    cache_dir: str | Path | None = None,
) -> HitlistUnifiedExport:
    """Load a Hitlist v2 ``open_release`` star-schema directory into ``HitlistUnifiedExport``.

    Returns the exact same ``HitlistUnifiedExport`` container consumed by ``runplz_presto_v6``,
    ``StratifiedCyclicPool``, and ``BatchRecipe`` — with zero JSON inflation and full ``#242``
    hygiene enforcement.
    """
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    d = Path(release_dir)
    if shared_ctx is None and not is_hitlist_v2_release_dir(d):
        raise FileNotFoundError(
            f"Not a valid Hitlist v2 open_release directory (missing {_V2_REQUIRED_FILES}): {d}"
        )
    pol = policy if policy is not None else HitlistV2LoadPolicy()
    canon_splits = {
        _normalize_split_request(s, allow_test_split=bool(pol.allow_test_split))
        for s in pol.splits
        if str(s).strip()
    }
    is_val_req = bool(canon_splits == {"validation"})
    is_test_accessed = bool("test" in canon_splits or (pol.allow_test_split and not canon_splits))

    # Verify declared files, row counts, and SHA-256 checksums BEFORE accepting cache hits (#304)
    if shared_ctx is not None:
        ctx_ir = dict(getattr(shared_ctx, "integrity_receipt", None) or {})
        if pol.verify_manifest_checksums and not bool(ctx_ir.get("checksums_verified", False)):
            integrity_receipt = verify_hitlist_v2_release_integrity(d, verify_checksums=True)
            shared_ctx.integrity_receipt = integrity_receipt
        elif not ctx_ir:
            integrity_receipt = verify_hitlist_v2_release_integrity(
                d, verify_checksums=bool(pol.verify_manifest_checksums)
            )
            shared_ctx.integrity_receipt = integrity_receipt
        else:
            integrity_receipt = ctx_ir
        rel = shared_ctx.rel
        manifest = shared_ctx.manifest
        mhc_by_id = shared_ctx.mhc_by_id
        mhc_tuple = shared_ctx.mhc_tuple
        id_to_slot = shared_ctx.id_to_slot
        samples_raw = shared_ctx.samples_table
        pmap_idx = shared_ctx.pmap_idx
    else:
        integrity_receipt = verify_hitlist_v2_release_integrity(
            d, verify_checksums=bool(pol.verify_manifest_checksums)
        )
        rel = _open_v2_release(d, verify_checksums=False)
        manifest = dict(getattr(rel, "manifest", {}) or {})
        mhc_by_id, mhc_tuple, id_to_slot = _load_v2_mhc_catalog(rel.mhc)
        samples_raw = rel.samples
        pmap_idx = _PrimaryMappingIndex(
            _read_v2_optional_peptide_mappings(rel),
            proteins_loc_table=_load_protein_localization_columns(d),
        )

    eff_cache_dir = Path(cache_dir) if cache_dir is not None else None
    cache_key: str | None = None
    if eff_cache_dir is not None and not is_test_accessed:
        from .hitlist_v2_cache import compute_hitlist_v2_cache_key, try_load_cached_v2_tables

        cache_key = compute_hitlist_v2_cache_key(d, pol, protected=protected)
        cached = try_load_cached_v2_tables(
            eff_cache_dir,
            cache_key,
            require_integrity_verified=bool(pol.verify_integrity),
        )
        if cached is not None:
            c_tables, c_contrasts, c_receipt = cached
            c_receipt["manifest_verification"] = integrity_receipt
            pp_map_c = dict(stream_postprocess or {})
            pools_c: dict[str, ArrowObservationPool] = {}
            total_c = 0
            for sname, tbl in c_tables.items():
                pools_c[sname] = _build_columnar_arrow_pool(
                    tbl,
                    mhc_objs=mhc_tuple,
                    mhc_id_to_slot=id_to_slot,
                    total_in_shard=int(tbl.num_rows),
                    stream_name=sname,
                    postprocess=pp_map_c.get(sname),
                )
                total_c += int(tbl.num_rows)
            proteins_path_c = d / "proteins.parquet"
            return HitlistUnifiedExport(
                export_dir=d,
                manifest=manifest,
                mhc_catalog=mhc_by_id,
                mhc_tuple=mhc_tuple,
                mhc_id_to_slot=id_to_slot,
                streams=pools_c,
                contrasts_table=c_contrasts,
                proteomes_path=proteins_path_c if proteins_path_c.is_file() else None,
                total_loaded_rows=total_c,
                flank_hydrator=None,
                normalization_receipt=c_receipt,
                test_accessed=False,
            )

    excl_pref = tuple(str(s).strip().lower() for s in pol.exclude_mhc_species if str(s).strip())
    excl_mhc_ids = {
        mid
        for mid, m_obj in mhc_by_id.items()
        if any(
            str(m_obj.species1 or "").strip().lower().startswith(p)
            or str(m_obj.species2 or "").strip().lower().startswith(p)
            for p in excl_pref
        )
    }

    samples_filt = _filter_samples_table(samples_raw, pol)
    if (
        not is_test_accessed
        and "split" in samples_filt.schema.names
        and int(samples_filt.num_rows) > 0
    ):
        sp_ret = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(samples_filt["split"].cast(pa.string()), ""))
        )
        if bool(pc.any(pc.equal(sp_ret, "test")).as_py()):
            is_test_accessed = True
    samples_filt, n_alk_remapped = HitlistMSProtocolNormalizer.normalize_alkylation_column(
        samples_filt, stream_name="class1_elution_ms"
    )
    unmapped_ms_tokens = audit_unmapped_hitlist_ms_assay_tokens(samples_filt)
    if unmapped_ms_tokens:
        warnings.warn(
            f"[hitlist_v2] Unmapped MS assay tokens dropped to None: {unmapped_ms_tokens}",
            UserWarning,
            stacklevel=2,
        )
        print(
            f"[hitlist_v2] WARNING: unmapped MS assay tokens dropped to None: {unmapped_ms_tokens}",
            flush=True,
        )
    sample_ids_arr = samples_filt["sample_id"].combine_chunks()
    il_holdout_set = _norm_v2_il_holdout_modalities(pol.il_holdout_modalities)
    # When requesting validation with il_holdout_modalities enabled, train-split samples are
    # scanned ONLY for those modalities and strictly filtered to the 10% IL-val peptide partition.
    samples_il_val = (
        HitlistMSProtocolNormalizer.normalize_alkylation_column(
            _filter_samples_table(samples_raw, pol, extra_splits=("train",)),
            stream_name="class1_elution_ms",
        )[0]
        if (is_val_req and bool(il_holdout_set))
        else samples_filt
    )
    sample_ids_il_val_arr = samples_il_val["sample_id"].combine_chunks()

    # Every v2 table already receives flanks via C++ pmap_idx.attach_to_table(); pass None for
    # eager Python dict hydrator to avoid inflating a redundant 2.47M-entry Python dict at load!
    flank_hydrator: PeptideFlankHydrator | None = None

    quarantine_counts: dict[str, int] = {
        "unsupported_endpoint": 0,
        "deferred_cell_free_capture_or_ordinal": 0,
        "deferred_ordinal_surface_stabilization": 0,
        "deferred_kinetic_timecourse": 0,
        "unmutated_mhc_deletion_construct": 0,
        "unmutated_receptor_variant": 0,
        "rpld_zero_intensity": 0,
        "allele_level_no_peptide": 0,
        "deferred_chaperone_score": 0,
        "untyped_mhc_skipped": 0,
        "nonpositive_log_target": 0,
        "null_value_not_below_lod": 0,
        "merops_short_c_flank": 0,
        "cdr3fix_qc_failed": 0,
        "synthetic_phage_tcr_library": 0,
        "unsupported_unit": 0,
        "operator_conflict": 0,
        "eligibility_status_filtered": 0,
        "synthetic_calibration_excluded_from_elution": 0,
        "differential_summary_excluded_from_presence": 0,
        "control_or_negative_ms_excluded": 0,
        "unsupported_qualifier": 0,
        "missing_quantity_reference": 0,
        "relative_ratio_in_intensity": 0,
    }
    receipt: dict[str, Any] = {
        "loader": "hitlist_v2_open_release",
        "schema_version": manifest.get("schema_version", 2),
        "test_accessed": is_test_accessed,
        "samples_loaded": int(samples_filt.num_rows),
        "mhc_catalog_size": len(mhc_by_id),
        "primary_peptide_mappings": len(pmap_idx),
        "alkylation_remapped_samples": int(n_alk_remapped),
        "unmapped_ms_assay_tokens": unmapped_ms_tokens,
        "dedup_dropped_ms_presence_rows": 0,
        "dda_empirical_missing_excluded_from_presence": 0,
        "reported_lloq_censored_kept": 0,
        "predicted_restriction_dropped": 0,
        "contaminants_dropped": 0,
        "ms_eligibility_audit": {},
        "flanks_joined_rows": {},
        "stream_row_counts": {},
        "quarantined_rows": {},
    }

    stream_tables: dict[str, list[Any]] = {}

    def _stamp_run_group_id(tbl: Any) -> Any:
        if tbl is None or int(tbl.num_rows) == 0:
            return tbl
        t_names = set(tbl.schema.names)
        if "run_group_id" not in t_names and "sample_id" in t_names:
            s_str = pc.binary_join_element_wise(
                pa.scalar("sample_"),
                pc.fill_null(tbl["sample_id"].cast(pa.string()), "0"),
                pa.scalar(""),
            )
            tbl = tbl.append_column("run_group_id", s_str)
        return tbl

    def _add_stream(sname: str, tbl: Any) -> None:
        if tbl is None or int(tbl.num_rows) == 0:
            return
        tbl = _stamp_run_group_id(tbl)
        # Quarantine quantitative rows lacking BOTH dataset_id and study_id (#274)
        if sname in _QUANTITY_CONTRACT_STREAMS:
            t_names = set(tbl.schema.names)
            n_t = int(tbl.num_rows)
            ds_ok = (
                pc.greater(
                    pc.utf8_length(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(tbl["dataset_id"].cast(pa.string()), "")
                        )
                    ),
                    0,
                )
                if "dataset_id" in t_names
                else pa.array([False] * n_t, type=pa.bool_())
            )
            st_ok = (
                pc.greater(
                    pc.utf8_length(
                        pc.utf8_trim_whitespace(pc.fill_null(tbl["study_id"].cast(pa.string()), ""))
                    ),
                    0,
                )
                if "study_id" in t_names
                else pa.array([False] * n_t, type=pa.bool_())
            )
            has_ref = pc.or_(ds_ok, st_ok)
            n_ok = int(pc.sum(pc.fill_null(has_ref, False)).as_py() or 0)
            if n_ok < n_t:
                quarantine_counts["missing_quantity_reference"] += n_t - n_ok
                tbl = tbl.filter(pc.fill_null(has_ref, False))
                if int(tbl.num_rows) == 0:
                    return
        stream_tables.setdefault(sname, []).append(_compact_arrow_table_lossless(tbl))

    # 1. mhc_ms_peptides -> presence (I/II/untyped), quantitative abundance, RT, IM
    mhc_ms_raw = rel.mhc_ms_peptides(sample_ids=sample_ids_arr)
    if mhc_ms_raw is not None and int(mhc_ms_raw.num_rows) > 0:
        mhc_ms = _join_samples_columns(mhc_ms_raw, samples_filt)
        mhc_ms = _normalize_v2_obs_id(mhc_ms, "mhc_ms")
        mhc_ms, h_st = _filter_canonical_peptides_and_hygiene(
            mhc_ms,
            policy=pol,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            is_val_req=is_val_req,
        )
        receipt["predicted_restriction_dropped"] += h_st["pred_restr_dropped"]
        receipt["contaminants_dropped"] += h_st["contaminant_dropped"]
        mhc_ms, n_flk = pmap_idx.attach_to_table(mhc_ms)
        receipt["flanks_joined_rows"]["mhc_ms_peptides"] = n_flk

        if int(mhc_ms.num_rows) > 0:
            ms_names = set(mhc_ms.schema.names)
            # Apply task-specific role & eligibility checks BEFORE deduplication and routing (#299)
            ms_elig = compute_ms_task_eligibility(mhc_ms, table_role="mhc_ms")
            ms_audit = ms_elig["audit"]
            receipt["ms_eligibility_audit"]["mhc_ms_peptides"] = ms_audit
            n_elig_drop = int(ms_audit["non_admitted_excluded"])
            quarantine_counts["eligibility_status_filtered"] = (
                quarantine_counts.get("eligibility_status_filtered", 0) + n_elig_drop
            )
            receipt["eligibility_status_filtered"] = int(
                quarantine_counts["eligibility_status_filtered"]
            )
            quarantine_counts["synthetic_calibration_excluded_from_elution"] += int(
                ms_audit["synthetic_calibration_excluded"]
            )
            quarantine_counts["differential_summary_excluded_from_presence"] += int(
                ms_audit["differential_summary_excluded"]
            )
            quarantine_counts["control_or_negative_ms_excluded"] += int(
                ms_audit["control_or_negative_excluded"]
            )
            det_m = (
                pc.fill_null(mhc_ms["detected"].cast(pa.bool_()), True)
                if "detected" in ms_names
                else pa.array([True] * int(mhc_ms.num_rows), type=pa.bool_())
            )
            prim_m = (
                pc.fill_null(mhc_ms["is_primary_precursor"].cast(pa.bool_()), True)
                if "is_primary_precursor" in ms_names
                else pa.array([True] * int(mhc_ms.num_rows), type=pa.bool_())
            )
            lod_basis_l = (
                pc.utf8_lower(
                    pc.utf8_trim_whitespace(pc.fill_null(mhc_ms["lod_basis"].cast(pa.string()), ""))
                )
                if "lod_basis" in ms_names
                else pa.array([""] * int(mhc_ms.num_rows), type=pa.string())
            )
            # Track DDA empirical_run_min missing rows safely excluded from binary negatives (#242)
            emp_miss = pc.and_(pc.invert(det_m), pc.equal(lod_basis_l, "empirical_run_min"))
            receipt["dda_empirical_missing_excluded_from_presence"] = int(
                pc.sum(emp_miss).as_py() or 0
            )

            # 1a. Presence classification: detected & primary & role/eligibility admitted BEFORE
            # deduplication so a rejected row can never shadow an eligible row (#299)
            pres_mask = pc.and_(pc.and_(det_m, prim_m), ms_elig["presence_role_ok"])
            if pol.exclude_partial_subset_from_mil and "mhc_allele_set_completeness" in ms_names:
                comp_c = pc.utf8_lower(
                    pc.fill_null(mhc_ms["mhc_allele_set_completeness"].cast(pa.string()), "")
                )
                pres_mask = pc.and_(pres_mask, pc.not_equal(comp_c, "partial_subset"))
            pres_tbl = mhc_ms.filter(pres_mask).combine_chunks()
            if pol.deduplicate_ms_presence and int(pres_tbl.num_rows) > 0:
                pres_tbl, n_dup = _deduplicate_ms_presence_table(pres_tbl)
                receipt["dedup_dropped_ms_presence_rows"] = int(n_dup)

            if int(pres_tbl.num_rows) > 0:
                has_mhc_a, is_c2_a = _classify_mhc_class_array(pres_tbl, mhc_by_id)
                idx_c1 = np.flatnonzero(has_mhc_a & ~is_c2_a)
                idx_c2 = np.flatnonzero(has_mhc_a & is_c2_a)
                idx_un = np.flatnonzero(~has_mhc_a)
                for sname, ep_name, idxs in (
                    ("class1_elution_ms", "elution_observation", idx_c1),
                    ("class2_elution_ms", "elution_observation", idx_c2),
                    ("untyped_elution_ms", "untyped_mhc_ms_observation", idx_un),
                ):
                    if len(idxs) == 0:
                        continue
                    sub_t = pres_tbl.take(pa.array(idxs.astype(np.int32), type=pa.int32()))
                    n_s = int(sub_t.num_rows)
                    sub_t = sub_t.append_column(
                        "endpoint", pa.array([ep_name] * n_s, type=pa.string())
                    )
                    sub_t = sub_t.append_column("value", pa.array([1.0] * n_s, type=pa.float64()))
                    sub_t = sub_t.append_column(
                        "unit", pa.array(["binary"] * n_s, type=pa.string())
                    )
                    sub_t = sub_t.append_column(
                        "qualifier", pa.array(["="] * n_s, type=pa.string())
                    )
                    if "is_below_lod" in sub_t.schema.names:
                        sub_t = sub_t.set_column(
                            sub_t.schema.get_field_index("is_below_lod"),
                            "is_below_lod",
                            pa.array([False] * n_s, type=pa.bool_()),
                        )
                    _add_stream(sname, sub_t)

            # 1b. Quantitative MS abundance: detected+positive intensity & reported_lloq bounds
            if "intensity" in ms_names:
                int_f = mhc_ms["intensity"].cast(pa.float64())
                det_pos_int = pc.and_(
                    pc.and_(pc.and_(det_m, prim_m), ms_elig["elig_admitted"]),
                    pc.fill_null(pc.and_(pc.is_finite(int_f), pc.greater(int_f, 0.0)), False),
                )
                quarantine_counts["relative_ratio_in_intensity"] += int(
                    pc.sum(pc.and_(det_pos_int, ms_elig["is_differential_summary"])).as_py() or 0
                )
                det_int = pc.and_(det_pos_int, ms_elig["abundance_role_ok"])
                if pol.include_reported_lloq_censored and "lod_value" in ms_names:
                    lod_f = mhc_ms["lod_value"].cast(pa.float64())
                    rep_lloq = pc.and_(
                        pc.and_(pc.and_(pc.invert(det_m), prim_m), ms_elig["lloq_role_ok"]),
                        pc.and_(
                            pc.equal(lod_basis_l, "reported_lloq"),
                            pc.fill_null(
                                pc.and_(pc.is_finite(lod_f), pc.greater(lod_f, 0.0)), False
                            ),
                        ),
                    )
                    receipt["reported_lloq_censored_kept"] = int(pc.sum(rep_lloq).as_py() or 0)
                    qms_mask = pc.or_(det_int, rep_lloq)
                else:
                    qms_mask = det_int
                qms_tbl = mhc_ms.filter(pc.fill_null(qms_mask, False)).combine_chunks()
                if int(qms_tbl.num_rows) > 0:
                    has_mhc_q, _ = _classify_mhc_class_array(qms_tbl, mhc_by_id)
                    n_q_raw = int(qms_tbl.num_rows)
                    n_q_mhc = int(np.count_nonzero(has_mhc_q))
                    if n_q_mhc < n_q_raw:
                        quarantine_counts["untyped_mhc_skipped"] += n_q_raw - n_q_mhc
                        qms_tbl = qms_tbl.take(
                            pa.array(np.flatnonzero(has_mhc_q).astype(np.int32), type=pa.int32())
                        )
                if int(qms_tbl.num_rows) > 0:
                    if (
                        str(pol.split_policy).strip().lower() == "presto_canonical_embargo"
                        and not is_test_accessed
                        and "peptide" in qms_tbl.schema.names
                    ):
                        from .corpus_loader import (
                            _CANONICAL_MS_SPLIT_SALT,
                            _il_peptide_is_val_mask,
                        )

                        q_peps = pc.utf8_upper(
                            pc.utf8_trim_whitespace(
                                pc.fill_null(qms_tbl["peptide"].cast(pa.string()), "")
                            )
                        )
                        is_val_m = _il_peptide_is_val_mask(q_peps, salt=_CANONICAL_MS_SPLIT_SALT)
                        q_keep = is_val_m if is_val_req else pc.invert(is_val_m)
                        qms_tbl = qms_tbl.filter(pc.fill_null(q_keep, False)).combine_chunks()
                if int(qms_tbl.num_rows) > 0:
                    n_q = int(qms_tbl.num_rows)
                    q_det = pc.fill_null(qms_tbl["detected"].cast(pa.bool_()), True)
                    q_val = pc.if_else(
                        q_det,
                        qms_tbl["intensity"].cast(pa.float64()),
                        qms_tbl["lod_value"].cast(pa.float64())
                        if "lod_value" in qms_tbl.schema.names
                        else qms_tbl["intensity"].cast(pa.float64()),
                    )
                    q_qual = pc.if_else(q_det, "=", "<")
                    q_unit = (
                        pc.fill_null(
                            qms_tbl["intensity_unit"].cast(pa.string()), "arbitrary_intensity"
                        )
                        if "intensity_unit" in qms_tbl.schema.names
                        else pa.array(["arbitrary_intensity"] * n_q, type=pa.string())
                    )
                    qms_tbl = qms_tbl.append_column(
                        "endpoint", pa.array(["elution_quantity:intensity"] * n_q, type=pa.string())
                    )
                    qms_tbl = qms_tbl.append_column("value", q_val)
                    qms_tbl = qms_tbl.append_column("unit", q_unit)
                    qms_tbl = qms_tbl.append_column("qualifier", q_qual)
                    qms_tbl = qms_tbl.append_column(
                        "value_status", pc.if_else(q_det, "observed", "below_lloq")
                    )
                    # Scope quantitative MS run_group_id by (sample_id, intensity_unit) so samples
                    # reporting multiple intensity scales (e.g. peak_area + arbitrary_intensity)
                    # never mix scales inside within-run ranking/correlation/Rank-Gauss!
                    if (
                        "run_group_id" not in qms_tbl.schema.names
                        and "sample_id" in qms_tbl.schema.names
                    ):
                        q_rg = pc.binary_join_element_wise(
                            pa.scalar("sample_"),
                            pc.fill_null(qms_tbl["sample_id"].cast(pa.string()), "0"),
                            pa.scalar(":"),
                            q_unit,
                            pa.scalar(""),
                        )
                        qms_tbl = qms_tbl.append_column("run_group_id", q_rg)
                    if pol.compute_rank_gauss_scores:
                        rg_key = (
                            qms_tbl["run_group_id"]
                            if "run_group_id" in qms_tbl.schema.names
                            else qms_tbl["sample_id"]
                        )
                        rg_col = _compute_within_sample_rank_gauss_column(
                            rg_key,
                            pc.if_else(
                                q_det,
                                qms_tbl["intensity"].cast(pa.float64()),
                                pa.scalar(None, type=pa.float64()),
                            ),
                        )
                        qms_tbl = qms_tbl.append_column("ms1_rank_gauss", rg_col)
                    _add_stream("quantitative_ms_abundance", qms_tbl)

            # 1c. Retention Time & TIMS Ion Mobility (all charge states kept, strictly detected!)
            has_rt_col = "retention_time_min" in ms_names
            has_irt_col = "irt" in ms_names
            if has_rt_col or has_irt_col:
                rt_v = (
                    mhc_ms["irt"].cast(pa.float64())
                    if has_irt_col
                    else pa.array([None] * int(mhc_ms.num_rows), type=pa.float64())
                )
                if has_rt_col:
                    rt_min = mhc_ms["retention_time_min"].cast(pa.float64())
                    rt_v = pc.if_else(pc.fill_null(pc.is_finite(rt_v), False), rt_v, rt_min)
                rt_ok = pc.and_(
                    pc.and_(det_m, ms_elig["rt_im_role_ok"]),
                    pc.fill_null(pc.is_finite(rt_v), False),
                )
                rt_tbl = mhc_ms.filter(rt_ok).combine_chunks()
                if int(rt_tbl.num_rows) > 0:
                    rt_vals = rt_v.filter(rt_ok)
                    n_r = int(rt_tbl.num_rows)
                    rt_tbl = rt_tbl.append_column(
                        "endpoint", pa.array(["ms_quantity:retention_time"] * n_r, type=pa.string())
                    )
                    rt_tbl = rt_tbl.append_column("value", rt_vals)
                    rt_tbl = rt_tbl.append_column("unit", pa.array(["min"] * n_r, type=pa.string()))
                    rt_tbl = rt_tbl.append_column(
                        "qualifier", pa.array(["="] * n_r, type=pa.string())
                    )
                    if "is_below_lod" in rt_tbl.schema.names:
                        rt_tbl = rt_tbl.set_column(
                            rt_tbl.schema.get_field_index("is_below_lod"),
                            "is_below_lod",
                            pa.array([False] * n_r, type=pa.bool_()),
                        )
                    _add_stream("ms_retention_time", rt_tbl)

            if "ion_mobility_inv_k0" in ms_names:
                im_v = mhc_ms["ion_mobility_inv_k0"].cast(pa.float64())
                im_ok = pc.and_(
                    pc.and_(det_m, ms_elig["rt_im_role_ok"]),
                    pc.fill_null(pc.and_(pc.is_finite(im_v), pc.greater(im_v, 0.0)), False),
                )
                im_tbl = mhc_ms.filter(im_ok).combine_chunks()
                if int(im_tbl.num_rows) > 0:
                    n_im = int(im_tbl.num_rows)
                    im_tbl = im_tbl.append_column(
                        "endpoint", pa.array(["ms_quantity:ion_mobility"] * n_im, type=pa.string())
                    )
                    im_tbl = im_tbl.append_column(
                        "value", im_tbl["ion_mobility_inv_k0"].cast(pa.float64())
                    )
                    im_tbl = im_tbl.append_column(
                        "unit", pa.array(["1/K0"] * n_im, type=pa.string())
                    )
                    im_tbl = im_tbl.append_column(
                        "qualifier", pa.array(["="] * n_im, type=pa.string())
                    )
                    if "is_below_lod" in im_tbl.schema.names:
                        im_tbl = im_tbl.set_column(
                            im_tbl.schema.get_field_index("is_below_lod"),
                            "is_below_lod",
                            pa.array([False] * n_im, type=pa.bool_()),
                        )
                    _add_stream("ms_ion_mobility", im_tbl)

    # 2. bulk_ms_peptides -> clean 3-way biological split (all strictly MHC-free):
    #    (a) ms_prep_protocol == "synthetic_library" (ProteomeTools MS1, SureQuant):
    #        -> stream "ms1_detectability" (endpoint="ms_response", pos & neg!)
    #    (b) ms_prep_protocol == "mapp" (endogenous cellular 20S proteasome IP):
    #        -> stream "mapp_proteasome_ms" (elution_processing_observation, proteasome)
    #    (c) ms_prep_protocol in ("enzymatic_digest", "unknown", "") (lab digests):
    #        -> stream "bulk_proteomics_digests" (endpoint="bulk_observation")
    if pol.load_bulk_ms:
        bulk_raw = _read_v2_fact(rel, "bulk_ms_peptides", sample_ids=sample_ids_arr)
        if bulk_raw is not None and int(bulk_raw.num_rows) > 0:
            bulk = _join_samples_columns(bulk_raw, samples_filt, include_sample_mhc_fallback=False)
            bulk = _normalize_v2_obs_id(bulk, "bulk_ms")
            bulk, h_st = _filter_canonical_peptides_and_hygiene(
                bulk,
                policy=pol,
                excluded_mhc_ids=set(),
                exclude_prefixes=(),
                protected=protected,
                is_val_req=is_val_req,
            )
            receipt["contaminants_dropped"] += h_st["contaminant_dropped"]
            bulk, n_bflk = pmap_idx.attach_to_table(bulk)
            receipt["flanks_joined_rows"]["bulk_ms_peptides"] = n_bflk
            if int(bulk.num_rows) > 0:
                n_all_b = int(bulk.num_rows)
                # Enforce schema-12 eligibility_status, decoy/contaminant, control-pool, and
                # differential-summary guards on bulk_ms_peptides BEFORE routing (#299)
                bulk_elig = compute_ms_task_eligibility(bulk, table_role="bulk_ms")
                bulk_audit = bulk_elig["audit"]
                receipt["ms_eligibility_audit"]["bulk_ms_peptides"] = bulk_audit
                quarantine_counts["eligibility_status_filtered"] = quarantine_counts.get(
                    "eligibility_status_filtered", 0
                ) + int(bulk_audit["non_admitted_excluded"])
                receipt["eligibility_status_filtered"] = int(
                    quarantine_counts["eligibility_status_filtered"]
                )
                quarantine_counts["differential_summary_excluded_from_presence"] += int(
                    bulk_audit["differential_summary_excluded"]
                )
                quarantine_counts["control_or_negative_ms_excluded"] += int(
                    bulk_audit["control_or_negative_excluded"]
                )

                b_det = (
                    pc.fill_null(bulk["detected"].cast(pa.bool_()), True)
                    if "detected" in bulk.schema.names
                    else pa.array([True] * n_all_b, type=pa.bool_())
                )
                b_prim = (
                    pc.fill_null(bulk["is_primary_precursor"].cast(pa.bool_()), True)
                    if "is_primary_precursor" in bulk.schema.names
                    else pa.array([True] * n_all_b, type=pa.bool_())
                )
                prep_l = (
                    pc.utf8_lower(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(bulk["ms_prep_protocol"].cast(pa.string()), "")
                        )
                    )
                    if "ms_prep_protocol" in bulk.schema.names
                    else pa.array([""] * n_all_b, type=pa.string())
                )
                is_synth = pc.is_in(
                    prep_l, value_set=pa.array(["synthetic_library", "synthetic_assay"])
                )
                is_mapp = pc.is_in(prep_l, value_set=pa.array(["mapp", "mapp_proteasome_ip"]))
                is_lab_bulk = pc.and_(pc.invert(is_synth), pc.invert(is_mapp))

                def _set_or_append_col(tbl_in: Any, name: str, arr: Any) -> Any:
                    if name in tbl_in.schema.names:
                        return tbl_in.set_column(tbl_in.schema.get_field_index(name), name, arr)
                    return tbl_in.append_column(name, arr)

                # (a) Synthetic peptide libraries -> pure MS flyability (ms_response, pos + neg!)
                synth_tbl = bulk.filter(
                    pc.and_(pc.and_(b_prim, is_synth), bulk_elig["presence_role_ok"])
                ).combine_chunks()
                n_synth_pos = 0
                n_synth_neg = 0
                if int(synth_tbl.num_rows) > 0:
                    ns = int(synth_tbl.num_rows)
                    s_det_b = (
                        pc.fill_null(synth_tbl["detected"].cast(pa.bool_()), True)
                        if "detected" in synth_tbl.schema.names
                        else pa.array([True] * ns, type=pa.bool_())
                    )
                    s_vals = pc.if_else(s_det_b, pa.scalar(1.0), pa.scalar(0.0)).cast(pa.float64())
                    n_synth_pos = int(pc.sum(s_det_b).as_py() or 0)
                    n_synth_neg = ns - n_synth_pos
                    synth_tbl = _set_or_append_col(
                        synth_tbl, "endpoint", pa.array(["ms_response"] * ns, type=pa.string())
                    )
                    synth_tbl = _set_or_append_col(synth_tbl, "value", s_vals)
                    synth_tbl = _set_or_append_col(
                        synth_tbl, "unit", pa.array(["binary"] * ns, type=pa.string())
                    )
                    synth_tbl = _set_or_append_col(
                        synth_tbl, "qualifier", pa.array(["="] * ns, type=pa.string())
                    )
                    synth_tbl = _set_or_append_col(
                        synth_tbl, "is_below_lod", pa.array([False] * ns, type=pa.bool_())
                    )
                    _add_stream("ms1_detectability", synth_tbl)

                # (b) Endogenous MAPP 20S proteasome IP -> cytosolic proteasome + MS detectability
                mapp_tbl = bulk.filter(
                    pc.and_(pc.and_(pc.and_(b_det, b_prim), is_mapp), bulk_elig["presence_role_ok"])
                ).combine_chunks()
                n_mapp = int(mapp_tbl.num_rows)
                if n_mapp > 0:
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl,
                        "endpoint",
                        pa.array(["elution_processing_observation"] * n_mapp, type=pa.string()),
                    )
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl,
                        "digestion_enzyme",
                        pa.array(["proteasome"] * n_mapp, type=pa.string()),
                    )
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl, "value", pa.array([1.0] * n_mapp, type=pa.float64())
                    )
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl, "unit", pa.array(["binary"] * n_mapp, type=pa.string())
                    )
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl, "qualifier", pa.array(["="] * n_mapp, type=pa.string())
                    )
                    mapp_tbl = _set_or_append_col(
                        mapp_tbl, "is_below_lod", pa.array([False] * n_mapp, type=pa.bool_())
                    )
                    _add_stream("mapp_proteasome_ms", mapp_tbl)

                # (c) Laboratory protease digests -> LabDigestionHead + MS detectability
                b_keep = bulk.filter(
                    pc.and_(
                        pc.and_(pc.and_(b_det, b_prim), is_lab_bulk),
                        bulk_elig["presence_role_ok"],
                    )
                ).combine_chunks()
                nb = int(b_keep.num_rows)
                if nb > 0:
                    b_keep = _set_or_append_col(
                        b_keep, "endpoint", pa.array(["bulk_observation"] * nb, type=pa.string())
                    )
                    b_keep = _set_or_append_col(
                        b_keep, "value", pa.array([1.0] * nb, type=pa.float64())
                    )
                    b_keep = _set_or_append_col(
                        b_keep, "unit", pa.array(["binary"] * nb, type=pa.string())
                    )
                    b_keep = _set_or_append_col(
                        b_keep, "qualifier", pa.array(["="] * nb, type=pa.string())
                    )
                    b_keep = _set_or_append_col(
                        b_keep, "is_below_lod", pa.array([False] * nb, type=pa.bool_())
                    )
                    _add_stream("bulk_proteomics_digests", b_keep)

                receipt["bulk_ms_protocol_split"] = {
                    "lab_enzymatic_digests": nb,
                    "mapp_proteasome_ms": n_mapp,
                    "synthetic_ms1_pos": n_synth_pos,
                    "synthetic_ms1_neg": n_synth_neg,
                }

    # 3. pmhc_assays -> quant affinity (I/II), qual binding (I/II), stability, yeast display
    use_il_yeast = is_val_req and ("yeast_display_binding" in il_holdout_set)
    pmhc_samples = samples_il_val if use_il_yeast else samples_filt
    pmhc_sids = sample_ids_il_val_arr if use_il_yeast else sample_ids_arr
    pmhc_raw = _read_v2_fact(rel, "pmhc_assays", sample_ids=pmhc_sids)
    if pmhc_raw is not None and int(pmhc_raw.num_rows) > 0:
        pmhc = _join_samples_columns(pmhc_raw, pmhc_samples)
        pmhc = _normalize_v2_obs_id(pmhc, "pmhc")
        pmhc, h_st = _filter_canonical_peptides_and_hygiene(
            pmhc,
            policy=pol,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            is_val_req=is_val_req,
        )
        receipt["predicted_restriction_dropped"] += h_st["pred_restr_dropped"]
        if int(pmhc.num_rows) > 0:
            # Exclude PMID 22394599 non-pMHC stability rows (#1718)
            if pol.exclude_non_pmhc_stability_pmids and "pmid" in pmhc.schema.names:
                ep_l = pc.utf8_lower(pc.fill_null(pmhc["endpoint"].cast(pa.string()), ""))
                is_stab = pc.is_in(ep_l, value_set=pa.array(sorted(_STABILITY_ENDPOINTS)))
                is_bad_pmid = pc.fill_null(
                    pc.is_in(
                        pmhc["pmid"].cast(pa.int64()),
                        value_set=pa.array(
                            list(pol.exclude_non_pmhc_stability_pmids), type=pa.int64()
                        ),
                    ),
                    False,
                )
                pmhc = pmhc.filter(pc.invert(pc.and_(is_stab, is_bad_pmid))).combine_chunks()

            if int(pmhc.num_rows) > 0:
                # Schema >= 11 native measurement_relation / value_lower / value_upper support:
                #   - Quarantine measurement_relation == "conflict" fail-closed.
                #   - Normalize reviewed interval/ordinal rows (value=None, qualifier in
                #     {"interval", "ordinal"}) into canonical (value, qualifier, value_low,
                #     value_high) BEFORE strict qualifier & censoring checks so zero reviewed
                #     intervals are dropped and log-scale zero lower bounds become left-open "<=".
                pm_cols_cur = set(pmhc.schema.names)
                if "measurement_relation" in pm_cols_cur:
                    rel_l = pc.utf8_lower(
                        pc.utf8_trim_whitespace(
                            pc.fill_null(pmhc["measurement_relation"].cast(pa.string()), "")
                        )
                    )
                    is_conflict = pc.equal(rel_l, "conflict")
                    n_conf = int(pc.sum(is_conflict).as_py() or 0)
                    if n_conf > 0:
                        quarantine_counts["operator_conflict"] += n_conf
                        pmhc = pmhc.filter(pc.invert(is_conflict)).combine_chunks()
                        pm_cols_cur = set(pmhc.schema.names)
                if (
                    int(pmhc.num_rows) > 0
                    and "measurement_relation" in pm_cols_cur
                    and ("value_lower" in pm_cols_cur or "value_upper" in pm_cols_cur)
                ):
                    n_pm_i = int(pmhc.num_rows)
                    rel_list = [
                        str(x or "").strip().lower()
                        for x in pmhc["measurement_relation"].to_pylist()
                    ]
                    if any(r in ("interval", "ordinal") for r in rel_list):
                        v_list = (
                            list(pmhc["value"].to_pylist())
                            if "value" in pm_cols_cur
                            else [None] * n_pm_i
                        )
                        q_list = (
                            list(pmhc["qualifier"].to_pylist())
                            if "qualifier" in pm_cols_cur
                            else [""] * n_pm_i
                        )
                        lo_raw = (
                            pmhc["value_lower"].to_pylist()
                            if "value_lower" in pm_cols_cur
                            else [None] * n_pm_i
                        )
                        hi_raw = (
                            pmhc["value_upper"].to_pylist()
                            if "value_upper" in pm_cols_cur
                            else [None] * n_pm_i
                        )
                        lo_out = (
                            list(pmhc["value_low"].to_pylist())
                            if "value_low" in pm_cols_cur
                            else [None] * n_pm_i
                        )
                        hi_out = (
                            list(pmhc["value_high"].to_pylist())
                            if "value_high" in pm_cols_cur
                            else [None] * n_pm_i
                        )
                        res_out = (
                            list(pmhc["measurement_resolution"].to_pylist())
                            if "measurement_resolution" in pm_cols_cur
                            else [""] * n_pm_i
                        )
                        ep_list_i = [
                            str(x or "").strip().lower() for x in pmhc["endpoint"].to_pylist()
                        ]
                        n_native_int = 0
                        for idx_i, r_tok in enumerate(rel_list):
                            if r_tok not in ("interval", "ordinal"):
                                continue
                            vl = lo_raw[idx_i]
                            vh = hi_raw[idx_i]
                            vl_f = (
                                float(vl) if (vl is not None and math.isfinite(float(vl))) else None
                            )
                            vh_f = (
                                float(vh) if (vh is not None and math.isfinite(float(vh))) else None
                            )
                            is_log_ep = ep_list_i[idx_i] not in ("tm", "td50")
                            if is_log_ep and vl_f is not None and vl_f <= 0.0:
                                vl_f = None
                            if is_log_ep and vh_f is not None and vh_f <= 0.0:
                                vh_f = None
                            if vl_f is not None and vh_f is not None and vl_f <= vh_f:
                                lo_out[idx_i] = vl_f
                                hi_out[idx_i] = vh_f
                                v_list[idx_i] = (
                                    math.sqrt(vl_f * vh_f) if is_log_ep else 0.5 * (vl_f + vh_f)
                                )
                                q_list[idx_i] = "="
                                res_out[idx_i] = r_tok
                                n_native_int += 1
                            elif vl_f is not None and vh_f is None:
                                lo_out[idx_i] = vl_f
                                hi_out[idx_i] = None
                                v_list[idx_i] = vl_f
                                q_list[idx_i] = ">="
                                res_out[idx_i] = r_tok
                                n_native_int += 1
                            elif vh_f is not None and vl_f is None:
                                lo_out[idx_i] = None
                                hi_out[idx_i] = vh_f
                                v_list[idx_i] = vh_f
                                q_list[idx_i] = "<="
                                res_out[idx_i] = r_tok
                                n_native_int += 1
                        if n_native_int > 0:
                            for cname, arr_v in (
                                ("value", pa.array(v_list, type=pa.float64())),
                                ("qualifier", pa.array(q_list, type=pa.string())),
                                ("value_low", pa.array(lo_out, type=pa.float64())),
                                ("value_high", pa.array(hi_out, type=pa.float64())),
                                ("measurement_resolution", pa.array(res_out, type=pa.string())),
                            ):
                                if cname in pmhc.schema.names:
                                    pmhc = pmhc.set_column(
                                        pmhc.schema.get_field_index(cname), cname, arr_v
                                    )
                                else:
                                    pmhc = pmhc.append_column(cname, arr_v)
                            receipt["native_interval_ordinal_admitted"] = n_native_int

                # Quarantine unsupported qualifiers (#262) before dispatch
                if "qualifier" in pmhc.schema.names:
                    q_enc = pc.dictionary_encode(
                        pc.fill_null(pmhc["qualifier"].cast(pa.string()), "")
                    )
                    if hasattr(q_enc, "combine_chunks"):
                        q_enc = q_enc.combine_chunks()
                    q_ok_u = [
                        normalize_qualifier_strict(u) is not None
                        for u in q_enc.dictionary.to_pylist()
                    ]
                    if not all(q_ok_u):
                        q_row_ok = pc.take(pa.array(q_ok_u, type=pa.bool_()), q_enc.indices)
                        n_q_bad = int(pmhc.num_rows) - int(
                            pc.sum(pc.fill_null(q_row_ok, False)).as_py() or 0
                        )
                        quarantine_counts["unsupported_qualifier"] += n_q_bad
                        pmhc = pmhc.filter(pc.fill_null(q_row_ok, False)).combine_chunks()

            if int(pmhc.num_rows) > 0:
                pmhc, mod_audit = audit_modified_pmhc_observations(pmhc, mhc_by_id=mhc_by_id)
                if pol.exclude_modified_pmhc_assays and mod_audit["modified_rows"] > 0:
                    unmod_mask = pc.invert(pc.fill_null(pmhc["has_ptm"].cast(pa.bool_()), False))
                    n_mod_drop = int(pmhc.num_rows) - int(pc.sum(unmod_mask).as_py() or 0)
                    quarantine_counts["modified_pmhc_excluded"] = (
                        quarantine_counts.get("modified_pmhc_excluded", 0) + n_mod_drop
                    )
                    mod_audit["excluded_modified_rows"] = n_mod_drop
                    pmhc = pmhc.filter(unmod_mask).combine_chunks()
                receipt["modified_pmhc_audit"] = mod_audit

            if int(pmhc.num_rows) > 0 and pol.infer_panel_censoring and not is_val_req:
                from .measurement_curation import screen_v2_pmhc_censoring

                pmhc, censor_summary = screen_v2_pmhc_censoring(pmhc)
                receipt["inferred_panel_censoring"] = censor_summary

            if int(pmhc.num_rows) > 0:
                from .assay_routing import resolve_assay_route

                has_mhc_pm, is_c2_pm = _classify_mhc_class_array(pmhc, mhc_by_id)
                eps_pm = [str(x or "").strip().lower() for x in pmhc["endpoint"].to_pylist()]
                units_pm = (
                    [str(x or "").strip() for x in pmhc["unit"].to_pylist()]
                    if "unit" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                splits_pm = (
                    [str(x or "").strip().lower() for x in pmhc["split"].to_pylist()]
                    if (use_il_yeast and "split" in pmhc.schema.names)
                    else [""] * int(pmhc.num_rows)
                )
                vals_pm = (
                    pmhc["value"].to_pylist()
                    if "value" in pmhc.schema.names
                    else [None] * int(pmhc.num_rows)
                )
                blod_pm = (
                    [bool(x) if x is not None else False for x in pmhc["is_below_lod"].to_pylist()]
                    if "is_below_lod" in pmhc.schema.names
                    else [False] * int(pmhc.num_rows)
                )
                lod_pm = (
                    pmhc["lod_value"].to_pylist()
                    if "lod_value" in pmhc.schema.names
                    else [None] * int(pmhc.num_rows)
                )
                det_pm = (
                    [str(x or "") for x in pmhc["assay_detector"].to_pylist()]
                    if "assay_detector" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                mech_pm = (
                    [str(x or "") for x in pmhc["assay_mechanism"].to_pylist()]
                    if "assay_mechanism" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                pw_pm = (
                    [str(x or "") for x in pmhc["processing_pathway"].to_pylist()]
                    if "processing_pathway" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                acq_pm = (
                    [str(x or "") for x in pmhc["ms_acquisition_scheme"].to_pylist()]
                    if "ms_acquisition_scheme" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                pmode_pm = (
                    [str(x or "") for x in pmhc["perturbation_mode"].to_pylist()]
                    if "perturbation_mode" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                ptarg_pm = (
                    [str(x or "") for x in pmhc["perturbation_target"].to_pylist()]
                    if "perturbation_target" in pmhc.schema.names
                    else [""] * int(pmhc.num_rows)
                )
                mids_pm = (
                    pmhc["mhc_ids"].to_pylist()
                    if "mhc_ids" in pmhc.schema.names
                    else [None] * int(pmhc.num_rows)
                )
                unit_cache: dict[tuple[str, str], bool] = {}
                by_s: dict[str, list[int]] = {}
                rpld_elut_by_s: dict[str, list[int]] = {}
                for i, (ep_s, u_s) in enumerate(zip(eps_pm, units_pm, strict=True)):
                    if not has_mhc_pm[i]:
                        quarantine_counts["untyped_mhc_skipped"] += 1
                        continue
                    row_mids = mids_pm[i] or ()
                    row_is_mut = any(
                        bool((mhc_by_id[int(mid)].provenance or {}).get("is_mutant", False))
                        for mid in row_mids
                        if int(mid) in mhc_by_id
                    )
                    dec = resolve_assay_route(
                        "binding_and_stability",
                        ep_s,
                        raw_unit=u_s,
                        assay_detector=det_pm[i],
                        assay_mechanism=mech_pm[i],
                        processing_pathway=pw_pm[i],
                        ms_acquisition_scheme=acq_pm[i],
                        perturbation_mode=pmode_pm[i],
                        perturbation_target=ptarg_pm[i],
                        is_mhc_mutant=row_is_mut,
                        has_mhc=bool(row_mids),
                        value=vals_pm[i],
                        is_class2=bool(is_c2_pm[i]),
                    )
                    if dec.canonical_endpoint is None:
                        q_key = dec.quarantine_reason or "unsupported_endpoint"
                        quarantine_counts[q_key] = quarantine_counts.get(q_key, 0) + 1
                        continue
                    ep_canon = dec.canonical_endpoint
                    # Resolve destination stream BEFORE applying train-vs-val I/L holdout gating so
                    # microarray & cell-free capture rows routed to yeast_display_binding stay
                    # consistently partitioned across train & validation (#302)!
                    dest_rpld: str | None = None
                    dest_stream: str | None = None
                    if (
                        ep_s in ("mhc_capture_intensity", "mhc_capture_detection")
                        and dec.binarize_positive
                    ):
                        dest_rpld = dec.stream_hint or (
                            "class2_elution_ms" if is_c2_pm[i] else "class1_elution_ms"
                        )
                    elif (
                        ep_canon
                        in (
                            "pmhc_quantity:cell_free_capture",
                            "pmhc_quantity:peptide_microarray",
                        )
                        or ep_s == "yeast_display_mhc_binding"
                    ):
                        dest_stream = "yeast_display_binding"
                    elif ep_s == "qualitative_binding":
                        dest_stream = (
                            "class2_qualitative_binding"
                            if is_c2_pm[i]
                            else "class1_qualitative_binding"
                        )
                    elif ep_s in _STABILITY_ENDPOINTS:
                        dest_stream = "peptide_mhc_stability"
                    elif ep_s in _QUANT_AFFINITY_ENDPOINTS:
                        dest_stream = (
                            "class2_quantitative_affinity"
                            if is_c2_pm[i]
                            else "class1_quantitative_affinity"
                        )
                    else:
                        quarantine_counts["unsupported_endpoint"] += 1
                        continue

                    if use_il_yeast and dest_stream != "yeast_display_binding":
                        if splits_pm[i] not in ("val", "validation"):
                            continue

                    if ep_canon in _PHYSICAL_MEASUREMENT_ENDPOINTS:
                        v_i = vals_pm[i]
                        v_fin = v_i is not None and math.isfinite(float(v_i))
                        if not v_fin:
                            l_i = lod_pm[i]
                            if blod_pm[i] and l_i is not None and math.isfinite(float(l_i)):
                                v_i = l_i
                            else:
                                quarantine_counts["null_value_not_below_lod"] += 1
                                continue
                        if (
                            ep_canon
                            in (
                                "ic50",
                                "kd",
                                "ec50",
                                "kd_via_ic50",
                                "kd_via_ec50",
                                "affinity_mixed",
                                "koff",
                                "kon",
                            )
                            and float(v_i) <= 0.0
                        ) or (ep_canon == "half_life" and float(v_i) < 0.0):
                            quarantine_counts["nonpositive_log_target"] = (
                                quarantine_counts.get("nonpositive_log_target", 0) + 1
                            )
                            continue
                        ukey = (ep_canon, u_s)
                        uok = unit_cache.get(ukey)
                        if uok is None:
                            try:
                                convert_measurement_to_canonical(ep_canon, 1.0, u_s)
                                uok = True
                            except ValueError:
                                uok = False
                            unit_cache[ukey] = uok
                        if not uok:
                            quarantine_counts["unsupported_unit"] += 1
                            continue
                    else:
                        v_i = vals_pm[i]
                        v_fin = v_i is not None and math.isfinite(float(v_i))
                        if (not v_fin) and (not blod_pm[i]):
                            quarantine_counts["null_value_not_below_lod"] += 1
                            continue
                    if dest_rpld is not None:
                        rpld_elut_by_s.setdefault(dest_rpld, []).append(i)
                    elif dest_stream is not None:
                        by_s.setdefault(dest_stream, []).append(i)
                pmhc_raw_ep_counts: dict[str, dict[str, int]] = {}
                for sn, idxs in by_s.items():
                    sub_pmhc = pmhc.take(pa.array(idxs, type=pa.int32()))
                    if sn == "yeast_display_binding":
                        sub_pmhc = _apply_v2_il_holdout_filter(
                            sub_pmhc,
                            modality="yeast_display_binding",
                            canon_splits=canon_splits,
                            policy=pol,
                        )
                    if int(sub_pmhc.num_rows) > 0 and "endpoint" in sub_pmhc.schema.names:
                        ep_cnts: dict[str, int] = {}
                        for item in pc.value_counts(
                            pc.utf8_lower(
                                pc.utf8_trim_whitespace(
                                    pc.fill_null(sub_pmhc["endpoint"].cast(pa.string()), "")
                                )
                            )
                        ).to_pylist():
                            ep_cnts[str(item.get("values") or "")] = int(item.get("counts") or 0)
                        pmhc_raw_ep_counts[sn] = ep_cnts
                    _add_stream(sn, sub_pmhc)
                if pmhc_raw_ep_counts:
                    receipt["pmhc_stream_raw_endpoint_counts"] = pmhc_raw_ep_counts
                for sn_cap, idxs in rpld_elut_by_s.items():
                    sub_rpld = pmhc.take(pa.array(idxs, type=pa.int32()))
                    n_rp = int(sub_rpld.num_rows)
                    if n_rp > 0:
                        for cname, arr_v in (
                            (
                                "endpoint",
                                pa.array(["elution_observation"] * n_rp, type=pa.string()),
                            ),
                            ("value", pa.array([1.0] * n_rp, type=pa.float64())),
                            ("unit", pa.array(["binary"] * n_rp, type=pa.string())),
                            ("qualifier", pa.array(["="] * n_rp, type=pa.string())),
                            ("delivery_mode", pa.array(["peptide"] * n_rp, type=pa.string())),
                        ):
                            if cname in sub_rpld.schema.names:
                                sub_rpld = sub_rpld.set_column(
                                    sub_rpld.schema.get_field_index(cname), cname, arr_v
                                )
                            else:
                                sub_rpld = sub_rpld.append_column(cname, arr_v)
                        _add_stream(sn_cap, sub_rpld)

    # 4. processing_assays -> antigen_processing_cleavage (+ whole-cell LC-MS & non-MS capture)
    use_il_proc = is_val_req and ("antigen_processing" in il_holdout_set)
    use_il_proc_or_yeast = use_il_proc or use_il_yeast
    proc_samples = samples_il_val if use_il_proc_or_yeast else samples_filt
    proc_sids = sample_ids_il_val_arr if use_il_proc_or_yeast else sample_ids_arr
    proc_raw = _read_v2_fact(rel, "processing_assays", sample_ids=proc_sids)
    if proc_raw is not None and int(proc_raw.num_rows) > 0:
        proc = _join_samples_columns(proc_raw, proc_samples)
        proc = _normalize_v2_obs_id(proc, "proc")
        proc, _ = _filter_canonical_peptides_and_hygiene(
            proc,
            policy=pol,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            is_val_req=is_val_req,
        )
        proc, n_pflk = pmap_idx.attach_to_table(proc)
        receipt["flanks_joined_rows"]["processing_assays"] = n_pflk
        if int(proc.num_rows) > 0 and "endpoint" in proc.schema.names:
            from .assay_routing import resolve_assay_route

            _, is_c2_pr = _classify_mhc_class_array(proc, mhc_by_id)
            eps_pr = [str(x or "").strip().lower() for x in proc["endpoint"].to_pylist()]
            units_pr = (
                [str(x or "").strip() for x in proc["unit"].to_pylist()]
                if "unit" in proc.schema.names
                else [""] * int(proc.num_rows)
            )
            vals_pr = (
                proc["value"].to_pylist()
                if "value" in proc.schema.names
                else [None] * int(proc.num_rows)
            )
            blod_pr = (
                [bool(x) if x is not None else False for x in proc["is_below_lod"].to_pylist()]
                if "is_below_lod" in proc.schema.names
                else [False] * int(proc.num_rows)
            )
            det_pr = (
                [str(x or "") for x in proc["assay_detector"].to_pylist()]
                if "assay_detector" in proc.schema.names
                else [""] * int(proc.num_rows)
            )
            mech_pr = (
                [str(x or "") for x in proc["assay_mechanism"].to_pylist()]
                if "assay_mechanism" in proc.schema.names
                else [""] * int(proc.num_rows)
            )
            pw_pr = (
                [str(x or "") for x in proc["processing_pathway"].to_pylist()]
                if "processing_pathway" in proc.schema.names
                else [""] * int(proc.num_rows)
            )
            acq_pr = (
                [str(x or "") for x in proc["ms_acquisition_scheme"].to_pylist()]
                if "ms_acquisition_scheme" in proc.schema.names
                else [""] * int(proc.num_rows)
            )
            mids_pr = (
                proc["mhc_ids"].to_pylist()
                if "mhc_ids" in proc.schema.names
                else [None] * int(proc.num_rows)
            )
            splits_pr = (
                [str(x or "").strip().lower() for x in proc["split"].to_pylist()]
                if (use_il_proc_or_yeast and "split" in proc.schema.names)
                else [""] * int(proc.num_rows)
            )
            direct_proc_idxs: list[int] = []
            elut_cap_by_s: dict[str, list[int]] = {}
            cf_elut_by_s: dict[str, list[int]] = {}
            nonms_cap_idxs: list[int] = []
            for i, (ep_s, u_s) in enumerate(zip(eps_pr, units_pr, strict=True)):
                if ep_s in ("mhc_capture_detection", "mhc_capture_intensity"):
                    dec = resolve_assay_route(
                        "antigen_processing",
                        ep_s,
                        raw_unit=u_s,
                        assay_detector=det_pr[i],
                        assay_mechanism=mech_pr[i],
                        processing_pathway=pw_pr[i],
                        ms_acquisition_scheme=acq_pr[i],
                        has_mhc=bool(mids_pr[i]),
                        value=vals_pr[i],
                        is_class2=bool(is_c2_pr[i]),
                    )
                    if dec.canonical_endpoint is None:
                        q_key = dec.quarantine_reason or "unsupported_endpoint"
                        quarantine_counts[q_key] = quarantine_counts.get(q_key, 0) + 1
                    elif not dec.includes_ms_flyability:
                        # Destination stream is yeast_display_binding: enforce destination-stream
                        # I/L holdout gating rather than antigen_processing split gating!
                        if use_il_proc_or_yeast and not use_il_yeast:
                            if splits_pr[i] not in ("val", "validation"):
                                continue
                        v_i = vals_pr[i]
                        if (v_i is None or not math.isfinite(float(v_i))) and not blod_pr[i]:
                            quarantine_counts["null_value_not_below_lod"] += 1
                            continue
                        nonms_cap_idxs.append(i)
                    else:
                        if use_il_proc_or_yeast and splits_pr[i] not in ("val", "validation"):
                            continue
                        sn_el = dec.stream_hint or (
                            "class2_elution_ms" if is_c2_pr[i] else "class1_elution_ms"
                        )
                        elut_cap_by_s.setdefault(sn_el, []).append(i)
                elif ep_s == "class2_cell_free_detection":
                    if use_il_proc_or_yeast and splits_pr[i] not in ("val", "validation"):
                        continue
                    if not mids_pr[i]:
                        quarantine_counts["untyped_mhc_skipped"] += 1
                        continue
                    sn_cf = "class2_elution_ms" if is_c2_pr[i] else "class1_elution_ms"
                    cf_elut_by_s.setdefault(sn_cf, []).append(i)
                elif ep_s in _DEFERRED_PROCESSING_CHAPERONE_ENDPOINTS:
                    quarantine_counts["allele_level_no_peptide"] += 1
                elif ep_s in _PROCESSING_KEEP_ENDPOINTS:
                    if use_il_proc_or_yeast and not use_il_proc:
                        if splits_pr[i] not in ("val", "validation"):
                            continue
                    v_i = vals_pr[i]
                    v_fin = v_i is not None and math.isfinite(float(v_i))
                    if (not v_fin) and (not blod_pr[i]):
                        quarantine_counts["null_value_not_below_lod"] += 1
                        continue
                    if ep_s == "tap_ic50" and (not v_fin or float(v_i) <= 0.0):
                        quarantine_counts["nonpositive_log_target"] += 1
                        continue
                    direct_proc_idxs.append(i)
                else:
                    quarantine_counts["unsupported_endpoint"] += 1

            if direct_proc_idxs:
                sub_pr = proc.take(pa.array(direct_proc_idxs, type=pa.int32()))
                # 4a. Hydrate experimental synthetic precursor_peptide flanks (ERAP/proteasome),
                #     align MEROPS 8-mer P4..P1|P1'..P4' scissile bonds to N-term cut junction,
                #     and stamp explicit cut_boundary for proc_n_boundary_proj/proc_c_boundary_proj!
                n_sp = int(sub_pr.num_rows)
                p_names = set(sub_pr.schema.names)
                pep_l = [str(x or "").strip().upper() for x in sub_pr["peptide"].to_pylist()]
                ep_l = [str(x or "").strip().lower() for x in sub_pr["endpoint"].to_pylist()]
                prec_l = (
                    [str(x or "").strip().upper() for x in sub_pr["precursor_peptide"].to_pylist()]
                    if "precursor_peptide" in p_names
                    else [""] * n_sp
                )
                sn_l = (
                    [str(x or "").strip().upper() for x in sub_pr["source_n"].to_pylist()]
                    if "source_n" in p_names
                    else [""] * n_sp
                )
                sc_l = (
                    [str(x or "").strip().upper() for x in sub_pr["source_c"].to_pylist()]
                    if "source_c" in p_names
                    else [""] * n_sp
                )
                nt_l = (
                    [bool(x) if x is not None else False for x in sub_pr["n_terminus"].to_pylist()]
                    if "n_terminus" in p_names
                    else [False] * n_sp
                )
                ct_l = (
                    [bool(x) if x is not None else False for x in sub_pr["c_terminus"].to_pylist()]
                    if "c_terminus" in p_names
                    else [False] * n_sp
                )
                new_pep: list[str] = []
                new_sn: list[str] = []
                new_sc: list[str] = []
                new_nt: list[bool] = []
                new_ct: list[bool] = []
                new_cb: list[str] = []
                keep_pr_rows: list[int] = []
                for idx_p in range(n_sp):
                    ep_p = ep_l[idx_p]
                    pep_p = pep_l[idx_p]
                    sn_p = sn_l[idx_p]
                    sc_p = sc_l[idx_p]
                    nt_p = nt_l[idx_p]
                    ct_p = ct_l[idx_p]
                    prec_p = prec_l[idx_p]
                    cb_p = ""
                    if ep_p == "endolysosomal_cleavage":
                        # MEROPS 8-mer is P4-P3-P2-P1 | P1'-P2'-P3'-P4' (scissile bond at idx 4).
                        # Shift so the exact scissile bond sits at the N-terminal junction (P1|P1').
                        if len(pep_p) == 8:
                            if len(sc_p) >= 4:
                                sn_p = (sn_p + pep_p[:4])[-15:]
                                pep_p = pep_p[4:] + sc_p[:8]
                                sc_p = sc_p[8:23]
                                nt_p = False
                                cb_p = "n_term"
                            else:
                                quarantine_counts["merops_short_c_flank"] += 1
                                continue
                        elif len(pep_p) < int(pol.min_peptide_len):
                            quarantine_counts["merops_short_c_flank"] += 1
                            continue
                    else:
                        if prec_p and len(prec_p) > len(pep_p):
                            pos_sub = prec_p.find(pep_p)
                            if pos_sub >= 0 and _is_canonical_aa_seq(prec_p):
                                sn_p = prec_p[max(0, pos_sub - 15) : pos_sub]
                                end_sub = pos_sub + len(pep_p)
                                sc_p = prec_p[end_sub : min(len(prec_p), end_sub + 15)]
                                nt_p = pos_sub == 0
                                ct_p = end_sub == len(prec_p)
                        if ep_p in (
                            "erap_endpoint_fraction",
                            "erap_trimming_rate",
                            "erap_time_course",
                        ):
                            cb_p = "n_term"
                        elif ep_p == "proteasome_cleavage":
                            cb_p = "both"
                    keep_pr_rows.append(idx_p)
                    new_pep.append(pep_p)
                    new_sn.append(sn_p)
                    new_sc.append(sc_p)
                    new_nt.append(nt_p)
                    new_ct.append(ct_p)
                    new_cb.append(cb_p)
                if keep_pr_rows:
                    if len(keep_pr_rows) < n_sp:
                        sub_pr = sub_pr.take(pa.array(keep_pr_rows, type=pa.int32()))
                    for cname, arr_v in (
                        ("peptide", pa.array(new_pep, type=pa.string())),
                        ("source_n", pa.array(new_sn, type=pa.string())),
                        ("source_c", pa.array(new_sc, type=pa.string())),
                        ("n_terminus", pa.array(new_nt, type=pa.bool_())),
                        ("c_terminus", pa.array(new_ct, type=pa.bool_())),
                        ("cut_boundary", pa.array(new_cb, type=pa.string())),
                    ):
                        if cname in sub_pr.schema.names:
                            sub_pr = sub_pr.set_column(
                                sub_pr.schema.get_field_index(cname), cname, arr_v
                            )
                        else:
                            sub_pr = sub_pr.append_column(cname, arr_v)
                    sub_pr = _apply_v2_il_holdout_filter(
                        sub_pr,
                        modality="antigen_processing",
                        canon_splits=canon_splits,
                        policy=pol,
                    )
                    _add_stream("antigen_processing_cleavage", sub_pr)
            for sn_cf, idxs in cf_elut_by_s.items():
                sub_cf = proc.take(pa.array(idxs, type=pa.int32()))
                n_cf = int(sub_cf.num_rows)
                if n_cf > 0:
                    for cname, arr_v in (
                        ("endpoint", pa.array(["elution_observation"] * n_cf, type=pa.string())),
                        ("value", pa.array([1.0] * n_cf, type=pa.float64())),
                        ("unit", pa.array(["binary"] * n_cf, type=pa.string())),
                        ("qualifier", pa.array(["="] * n_cf, type=pa.string())),
                        ("delivery_mode", pa.array(["peptide"] * n_cf, type=pa.string())),
                    ):
                        if cname in sub_cf.schema.names:
                            sub_cf = sub_cf.set_column(
                                sub_cf.schema.get_field_index(cname), cname, arr_v
                            )
                        else:
                            sub_cf = sub_cf.append_column(cname, arr_v)
                    _add_stream(sn_cf, sub_cf)
            for sn_el, idxs in elut_cap_by_s.items():
                sub_el = proc.take(pa.array(idxs, type=pa.int32()))
                n_el = int(sub_el.num_rows)
                if n_el > 0:
                    for cname, arr_v in (
                        ("endpoint", pa.array(["elution_observation"] * n_el, type=pa.string())),
                        ("value", pa.array([1.0] * n_el, type=pa.float64())),
                        ("unit", pa.array(["binary"] * n_el, type=pa.string())),
                        ("qualifier", pa.array(["="] * n_el, type=pa.string())),
                        ("delivery_mode", pa.array(["endogenous"] * n_el, type=pa.string())),
                    ):
                        if cname in sub_el.schema.names:
                            sub_el = sub_el.set_column(
                                sub_el.schema.get_field_index(cname), cname, arr_v
                            )
                        else:
                            sub_el = sub_el.append_column(cname, arr_v)
                    _add_stream(sn_el, sub_el)
            if nonms_cap_idxs:
                sub_nm = proc.take(pa.array(nonms_cap_idxs, type=pa.int32()))
                n_nm = int(sub_nm.num_rows)
                if n_nm > 0:
                    for cname, arr_v in (
                        (
                            "endpoint",
                            pa.array(["pmhc_quantity:cell_free_capture"] * n_nm, type=pa.string()),
                        ),
                        ("delivery_mode", pa.array(["peptide"] * n_nm, type=pa.string())),
                    ):
                        if cname in sub_nm.schema.names:
                            sub_nm = sub_nm.set_column(
                                sub_nm.schema.get_field_index(cname), cname, arr_v
                            )
                        else:
                            sub_nm = sub_nm.append_column(cname, arr_v)
                    sub_nm = _apply_v2_il_holdout_filter(
                        sub_nm,
                        modality="yeast_display_binding",
                        canon_splits=canon_splits,
                        policy=pol,
                    )
                    _add_stream("yeast_display_binding", sub_nm)

    # 5. receptor_assays -> class1/2 tcell_response, paired_tcr_recognition, nk_receptor_binding
    use_il_nk = is_val_req and ("nk_receptor_binding" in il_holdout_set)
    rec_samples = samples_il_val if use_il_nk else samples_filt
    rec_sids = sample_ids_il_val_arr if use_il_nk else sample_ids_arr
    rec_raw = _read_v2_fact(rel, "receptor_assays", sample_ids=rec_sids)
    if rec_raw is not None and int(rec_raw.num_rows) > 0:
        rec = _join_samples_columns(rec_raw, rec_samples)
        rec = _normalize_v2_obs_id(rec, "rec")
        # Normalize assay_family -> tcell_assay_family for _ColumnarArrowRowStore parity
        if "assay_family" in rec.schema.names and "tcell_assay_family" not in rec.schema.names:
            rec = rec.append_column("tcell_assay_family", rec["assay_family"])
        rec, _ = _filter_canonical_peptides_and_hygiene(
            rec,
            policy=pol,
            excluded_mhc_ids=excl_mhc_ids,
            exclude_prefixes=excl_pref,
            protected=protected,
            is_val_req=is_val_req,
        )
        rec, n_rflk = pmap_idx.attach_to_table(rec)
        receipt["flanks_joined_rows"]["receptor_assays"] = n_rflk
        if int(rec.num_rows) > 0:
            has_mhc_rc, is_c2_rc = _classify_mhc_class_array(rec, mhc_by_id)
            rf_list = (
                [str(x or "").strip().lower() for x in rec["receptor_family"].to_pylist()]
                if "receptor_family" in rec.schema.names
                else [""] * int(rec.num_rows)
            )
            ta_list = (
                rec["tcr_alpha"].to_pylist()
                if "tcr_alpha" in rec.schema.names
                else [None] * int(rec.num_rows)
            )
            tb_list = (
                rec["tcr_beta"].to_pylist()
                if "tcr_beta" in rec.schema.names
                else [None] * int(rec.num_rows)
            )
            splits_rc = (
                [str(x or "").strip().lower() for x in rec["split"].to_pylist()]
                if (use_il_nk and "split" in rec.schema.names)
                else [""] * int(rec.num_rows)
            )
            pmode_rc = (
                [str(x or "").strip().lower() for x in rec["perturbation_mode"].to_pylist()]
                if "perturbation_mode" in rec.schema.names
                else [""] * int(rec.num_rows)
            )
            units_rc = (
                [str(x or "").strip().lower() for x in rec["unit"].to_pylist()]
                if "unit" in rec.schema.names
                else [""] * int(rec.num_rows)
            )
            vals_rc = (
                rec["value"].to_pylist()
                if "value" in rec.schema.names
                else [None] * int(rec.num_rows)
            )
            blod_rc = (
                [bool(x) if x is not None else False for x in rec["is_below_lod"].to_pylist()]
                if "is_below_lod" in rec.schema.names
                else [False] * int(rec.num_rows)
            )
            rorig_rc = (
                [str(x or "").strip().lower() for x in rec["receptor_origin"].to_pylist()]
                if "receptor_origin" in rec.schema.names
                else [""] * int(rec.num_rows)
            )
            evid_rc = (
                rec["evidence_criteria"].to_pylist()
                if "evidence_criteria" in rec.schema.names
                else [None] * int(rec.num_rows)
            )
            by_rc: dict[str, list[int]] = {}
            for i, rf in enumerate(rf_list):
                if not has_mhc_rc[i]:
                    quarantine_counts["untyped_mhc_skipped"] += 1
                    continue
                v_r = vals_rc[i]
                if (v_r is None or not math.isfinite(float(v_r))) and not blod_rc[i]:
                    quarantine_counts["null_value_not_below_lod"] += 1
                    continue
                evid_i = evid_rc[i]
                if pol.exclude_cdr3fix_failed and evid_i:
                    if any(str(tok) == "qc:cdr3fix_failed" for tok in evid_i):
                        quarantine_counts["cdr3fix_qc_failed"] += 1
                        continue
                if pol.exclude_synthetic_phage_tcr and rorig_rc[i] in (
                    "phage_display_library",
                    "phage_display_mutagenesis_library",
                ):
                    quarantine_counts["synthetic_phage_tcr_library"] += 1
                    continue
                if rf in ("nkg2a_cd94", "nkg2c_cd94", "kir"):
                    # Generalized #221 guard: quarantine point-mutant innate receptors whose
                    # catalog receptor_gene still points to the wild-type sequence (and their
                    # constant 1.0 normalized_binding_vs_wt single-peptide WT reference controls).
                    if pmode_rc[i] == "allotype_variant" or (
                        units_rc[i] == "normalized_binding_vs_wt"
                    ):
                        quarantine_counts["unmutated_receptor_variant"] += 1
                        continue
                    by_rc.setdefault("nk_receptor_binding", []).append(i)
                elif use_il_nk and splits_rc[i] not in ("val", "validation"):
                    continue
                elif _is_canonical_aa_seq(ta_list[i], min_len=6) or _is_canonical_aa_seq(
                    tb_list[i], min_len=6
                ):
                    by_rc.setdefault("paired_tcr_recognition", []).append(i)
                elif rf == "tcr_cd4" or is_c2_rc[i]:
                    by_rc.setdefault("class2_tcell_response", []).append(i)
                else:
                    by_rc.setdefault("class1_tcell_response", []).append(i)
            for sn, idxs in by_rc.items():
                sub_rc = rec.take(pa.array(idxs, type=pa.int32()))
                if sn == "nk_receptor_binding":
                    sub_rc = _apply_v2_il_holdout_filter(
                        sub_rc,
                        modality="nk_receptor_binding",
                        canon_splits=canon_splits,
                        policy=pol,
                    )
                _add_stream(sn, sub_rc)

    # 6. contrasts.parquet (join both sample_id_a and sample_id_b biological metadata)
    contrasts_table: Any | None = None
    if pol.load_contrasts:
        c_raw = _read_v2_contrasts(rel, sample_ids=sample_ids_arr)
        if c_raw is not None and int(c_raw.num_rows) > 0:
            contrasts_table = _join_samples_columns(
                c_raw, samples_filt, sample_id_col="sample_id_a", include_sample_mhc_fallback=True
            )
            contrasts_table = _join_contrast_arm_b_columns(contrasts_table, samples_filt)
            contrasts_table = _attach_qualified_contrast_obs_ids(contrasts_table)
            contrasts_table, n_cflk = pmap_idx.attach_to_table(contrasts_table)
            receipt["flanks_joined_rows"]["contrasts"] = n_cflk

    # Wrap all streams into zero-JSON ArrowObservationPool objects
    pools: dict[str, ArrowObservationPool] = {}
    merged_tables: dict[str, Any] = {}
    pp_map = dict(stream_postprocess or {})
    total_loaded = 0
    for sname, tbl_list in stream_tables.items():
        merged = (
            tbl_list[0]
            if len(tbl_list) == 1
            else pa.concat_tables(tbl_list, promote_options="default")
        )
        merged_tables[sname] = merged
        pools[sname] = _build_columnar_arrow_pool(
            merged,
            mhc_objs=mhc_tuple,
            mhc_id_to_slot=id_to_slot,
            total_in_shard=int(merged.num_rows),
            stream_name=sname,
            postprocess=pp_map.get(sname),
        )
        receipt["stream_row_counts"][sname] = int(merged.num_rows)
        total_loaded += int(merged.num_rows)

    receipt["manifest_verification"] = integrity_receipt
    receipt["quarantined_rows"] = {k: v for k, v in quarantine_counts.items() if v > 0}
    if pol.verify_integrity:
        from .integrity_gates import audit_pool_label_parity, audit_within_sample_groups

        receipt["integrity_audit"] = {
            "label_parity": audit_pool_label_parity(pools),
            "within_sample_groups": audit_within_sample_groups(pools),
        }
    if eff_cache_dir is not None and cache_key and not is_test_accessed:
        from .hitlist_v2_cache import save_cached_v2_tables

        saved_c = save_cached_v2_tables(
            eff_cache_dir,
            cache_key,
            merged_tables,
            contrasts_table,
            receipt,
            integrity_verified=bool(pol.verify_integrity),
        )
        receipt["disk_cache_hit"] = False
        receipt["disk_cache_written"] = bool(saved_c)
        receipt["disk_cache_key"] = cache_key
    proteins_path = d / "proteins.parquet"
    return HitlistUnifiedExport(
        export_dir=d,
        manifest=manifest,
        mhc_catalog=mhc_by_id,
        mhc_tuple=mhc_tuple,
        mhc_id_to_slot=id_to_slot,
        streams=pools,
        contrasts_table=contrasts_table,
        proteomes_path=proteins_path if proteins_path.is_file() else None,
        total_loaded_rows=total_loaded,
        flank_hydrator=flank_hydrator,
        normalization_receipt=receipt,
        test_accessed=is_test_accessed,
    )


def load_hitlist_v2_proteome_dict(
    release_dir: str | Path,
    *,
    default_background_only: bool = True,
    species: Iterable[str] | None = None,
    shared_ctx: HitlistV2SharedContext | None = None,
) -> dict[str, str]:
    """Load ``{protein_id_str -> sequence}`` directly from Hitlist v2 ``proteins.parquet``."""
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    rel = shared_ctx.rel if shared_ctx is not None else _open_v2_release(Path(release_dir))
    tbl = rel.proteins
    if tbl is None or int(tbl.num_rows) == 0:
        return {}
    names = set(tbl.schema.names)
    mask = pa.array([True] * int(tbl.num_rows), type=pa.bool_())
    if default_background_only and "is_default_background" in names:
        mask = pc.and_(mask, pc.fill_null(tbl["is_default_background"].cast(pa.bool_()), False))
    if species is not None and "species" in names:
        sp_set = sorted({str(s).strip().lower() for s in species if str(s).strip()})
        sp_c = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(tbl["species"].cast(pa.string()), ""))
        )
        mask = pc.and_(mask, pc.fill_null(pc.is_in(sp_c, value_set=pa.array(sp_set)), False))
    sub = tbl.filter(pc.fill_null(mask, False)).combine_chunks()
    pids = sub["protein_id"].to_pylist()
    seqs = sub["sequence"].to_pylist()
    out: dict[str, str] = {}
    for pid, seq in zip(pids, seqs, strict=True):
        s = str(seq or "").strip().upper()
        if s:
            out[str(pid)] = s
    return out


def load_hitlist_v2_expression_index(
    release_dir: str | Path,
    *,
    shared_ctx: HitlistV2SharedContext | None = None,
) -> SourceExpressionIndex:
    """Build a ``SourceExpressionIndex`` directly from Hitlist v2 ``expression.parquet``."""
    d = Path(release_dir)
    rel = shared_ctx.rel if shared_ctx is not None else _open_v2_release(d)
    expr = rel.expression
    p2g = SourceExpressionIndex.build_protein_to_gene_map(d / "proteins.parquet")
    if expr is None or int(expr.num_rows) == 0:
        return SourceExpressionIndex({}, protein_to_gene=p2g)
    by_line_gene: dict[str, dict[str, float]] = {}
    names = set(expr.schema.names)
    if not {"expression_profile_id", "tpm"} <= names:
        return SourceExpressionIndex({}, protein_to_gene=p2g)
    cols = ["expression_profile_id", "tpm"]
    if "gene_name" in names:
        cols.append("gene_name")
    if "gene_id" in names:
        cols.append("gene_id")
    sub = expr.select(cols)
    for batch in sub.to_batches(max_chunksize=65_536):
        l_col = batch["expression_profile_id"].to_pylist()
        t_col = batch["tpm"].to_pylist()
        gn_col = batch["gene_name"].to_pylist() if "gene_name" in cols else [None] * len(l_col)
        gi_col = batch["gene_id"].to_pylist() if "gene_id" in cols else [None] * len(l_col)
        for lk, tv, gn, gi in zip(l_col, t_col, gn_col, gi_col, strict=True):
            if not lk or tv is None:
                continue
            tf = float(tv)
            if not math.isfinite(tf) or tf < 0.0:
                continue
            lk_s = str(lk).strip().upper()
            g_map = by_line_gene.setdefault(lk_s, {})
            if gn:
                g_map[str(gn).strip().upper()] = tf
            if gi:
                g_map[str(gi).strip().upper()] = tf
    return SourceExpressionIndex(by_line_gene, protein_to_gene=p2g)


@dataclass(frozen=True)
class StructuralRegisterRecord:
    """Experimental PDB crystal binding register from Hitlist ``structural_registers.parquet``."""

    register_id: int
    pdb_id: str
    mhc_id: int | None
    mhc_class: str
    species: str
    mhc_allele: str
    mhc: MHCInput
    peptide: str
    core_start: int
    core_9mer: str
    binding_span: str
    p2_pos: int | None
    p_omega_pos: int | None
    bulge_len: int | None
    n_pfr_len: int
    c_pfr_len: int
    is_tethered: bool
    resolution_a: float | None
    split: str


def load_hitlist_v2_structural_registers(
    release_dir: str | Path,
    *,
    splits: Iterable[str] = ("validation",),
    allow_test_split: bool = False,
    non_tethered_only: bool = False,
    shared_ctx: HitlistV2SharedContext | None = None,
) -> list[StructuralRegisterRecord]:
    """Load experimental PDB crystal registers from Hitlist v16+ ``structural_registers.parquet``.

    Enforces fail-closed sealed-TEST protection (raises ``PermissionError`` if ``"test"`` is
    requested while ``allow_test_split=False``). Returns an empty list on pre-v16 releases that
    do not ship ``structural_registers.parquet``.
    """
    req_splits = tuple(str(s).strip().lower() for s in splits)
    if "test" in req_splits and not bool(allow_test_split):
        raise PermissionError(
            "Refusing to load 'test' split from structural_registers.parquet while "
            "allow_test_split=False (canonical TEST is strictly sealed)."
        )
    p = Path(release_dir) / "structural_registers.parquet"
    if not p.is_file():
        return []
    import pyarrow.parquet as pq

    tbl = pq.read_table(p)
    if int(tbl.num_rows) == 0:
        return []
    mhc_by_id: dict[int, MHCInput] = dict(shared_ctx.mhc_by_id) if shared_ctx is not None else {}
    out: list[StructuralRegisterRecord] = []
    for row in tbl.to_pylist():
        sp = str(row.get("split") or "").strip().lower()
        if sp not in req_splits:
            continue
        is_teth = bool(row.get("is_tethered") or False)
        if non_tethered_only and is_teth:
            continue
        pep = str(row.get("peptide") or "").strip().upper()
        g1 = str(row.get("groove1") or "").strip().upper()
        g2 = str(row.get("groove2") or "").strip().upper()
        m_cls = str(row.get("mhc_class") or "").strip().upper()
        if not pep or not g1 or not g2 or m_cls not in ("I", "II"):
            continue
        mid_raw = row.get("mhc_id")
        mid = int(mid_raw) if mid_raw is not None else None
        mhc_obj = mhc_by_id.get(mid) if mid is not None else None
        if mhc_obj is None:
            mhc_obj = MHCInput(
                mhc_class=m_cls,
                groove1=g1,
                groove2=g2,
                grooves_on_same_chain=(m_cls == "I"),
                species1=str(row.get("species") or "") or None,
                species2=str(row.get("species") or "") or None,
            )
        p2_raw = row.get("p2_pos")
        po_raw = row.get("p_omega_pos")
        bl_raw = row.get("bulge_len")
        res_raw = row.get("resolution_a")
        out.append(
            StructuralRegisterRecord(
                register_id=int(row.get("register_id") or 0),
                pdb_id=str(row.get("pdb_id") or ""),
                mhc_id=mid,
                mhc_class=m_cls,
                species=str(row.get("species") or ""),
                mhc_allele=str(row.get("mhc_allele") or ""),
                mhc=mhc_obj,
                peptide=pep,
                core_start=int(row.get("core_start") or 0),
                core_9mer=str(row.get("core_9mer") or "").strip().upper(),
                binding_span=str(row.get("binding_span") or "").strip().upper(),
                p2_pos=int(p2_raw) if p2_raw is not None else None,
                p_omega_pos=int(po_raw) if po_raw is not None else None,
                bulge_len=int(bl_raw) if bl_raw is not None else None,
                n_pfr_len=int(row.get("n_pfr_len") or 0),
                c_pfr_len=int(row.get("c_pfr_len") or 0),
                is_tethered=is_teth,
                resolution_a=float(res_raw) if res_raw is not None else None,
                split=sp,
            )
        )
    return out


def extract_nonoverlapping_val_observations(
    pool: Any | None,
    *,
    excluded_tool_tags: Iterable[str] = ("netmhciipan_4_3",),
    max_rows: int = 4_096,
) -> list[Any]:
    """Extract held-out validation observations with zero overlap against external tool tag(s).

    Reads Hitlist v2's ``training_set_overlap`` list column directly from the underlying Arrow
    table when available (falling back to ``obs.provenance["training_set_overlap"]``), enabling
    genuinely out-of-sample external baseline comparisons (e.g. Class II BA with zero
    ``netmhciipan_4_3`` training-set overlap, or ``"*"`` for zero overlap with any tool).
    """
    if pool is None or len(pool) == 0:
        return []
    excl = {str(t).strip().lower() for t in excluded_tool_tags if str(t or "").strip()}

    def _hits_excl(raw: Any) -> bool:
        if not excl or raw is None:
            return False
        if isinstance(raw, str):
            tags = [
                t.strip().lower()
                for t in raw.split(",")
                if t.strip() and t.strip().lower() not in ("none", "no_overlap", "disjoint")
            ]
        elif isinstance(raw, Iterable):
            tags = [
                str(t).strip().lower()
                for t in raw
                if str(t).strip()
                and str(t).strip().lower() not in ("none", "no_overlap", "disjoint")
            ]
        else:
            return False
        if not tags:
            return False
        return ("*" in excl) or any(t in excl for t in tags)

    store = getattr(pool, "_row_store", None)
    tbl = getattr(store, "_table", None)
    raw_idxs = getattr(pool, "_indices", None)
    out: list[Any] = []
    if tbl is not None:
        if excl and "training_set_overlap" not in tbl.schema.names:
            raise ValueError(
                "Cannot filter external training_set_overlap: Arrow table is missing "
                "'training_set_overlap' column (failing closed rather than treating unchecked "
                "rows as disjoint)."
            )
        if "training_set_overlap" in tbl.schema.names:
            ov_col = tbl["training_set_overlap"].to_pylist()
            idx_iter = raw_idxs.tolist() if raw_idxs is not None else list(range(int(tbl.num_rows)))
            keep_pos: list[int] = []
            for pos, ri in enumerate(idx_iter):
                if _hits_excl(ov_col[int(ri)]):
                    continue
                keep_pos.append(pos)
                if len(keep_pos) >= int(max_rows) * 2:
                    break
            cand_rows = (
                list(pool.view(keep_pos)) if hasattr(pool, "view") else [pool[p] for p in keep_pos]
            )
            for r in cand_rows:
                if (
                    getattr(r, "value", None) is not None
                    and getattr(r, "mhc", ())
                    and len(r.peptide) >= 5
                ):
                    out.append(r)
                    if len(out) >= int(max_rows):
                        break
            return out
    for r in pool:
        prov = getattr(r, "provenance", None) or {}
        if excl and "training_set_overlap" not in prov:
            raise ValueError(
                "Cannot filter external training_set_overlap: observation provenance is missing "
                "'training_set_overlap' (failing closed)."
            )
        if _hits_excl(prov.get("training_set_overlap")):
            continue
        if getattr(r, "value", None) is not None and getattr(r, "mhc", ()) and len(r.peptide) >= 5:
            out.append(r)
            if len(out) >= int(max_rows):
                break
    return out


def verify_loaded_overlap_sources(
    release_dir: str | Path,
    required_tags: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Fail closed if any requested external-predictor overlap archive was not loaded.

    Reads ``manifest.json["training_set_overlap_sources"]`` from a Hitlist v2 release directory
    and verifies every tag in ``required_tags`` (skipping wildcard ``"*"``) has
    ``status == "loaded"`` and ``n_unique_peptides > 0``. Prevents silently treating unfetched
    or unaudited predictors (e.g. ``mhcprime``, ``bigmhc_im``, ``prime``) as 0%-overlap disjoint.
    """
    tags = sorted(
        {
            str(t).strip().lower()
            for t in required_tags
            if str(t or "").strip() and str(t).strip() != "*"
        }
    )
    if not tags:
        return {}
    manifest_p = Path(release_dir) / "manifest.json"
    if not manifest_p.is_file():
        raise ValueError(
            f"Cannot verify training_set_overlap_sources: {manifest_p} not found (failing closed)."
        )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    sources = manifest.get("training_set_overlap_sources")
    if not isinstance(sources, Mapping):
        raise ValueError(
            f"Cannot verify training_set_overlap_sources in {manifest_p}: "
            "manifest lacks 'training_set_overlap_sources' mapping (failing closed)."
        )
    norm_sources = {str(k).strip().lower(): v for k, v in sources.items()}
    unavailable: list[str] = []
    verified: dict[str, dict[str, Any]] = {}
    for tag in tags:
        entry = norm_sources.get(tag)
        if not isinstance(entry, Mapping):
            unavailable.append(f"{tag} (not in manifest)")
            continue
        status = str(entry.get("status") or "").strip().lower()
        n_peps = int(entry.get("n_unique_peptides") or 0)
        if status != "loaded" or n_peps <= 0:
            unavailable.append(f"{tag} (status={status!r}, n_unique_peptides={n_peps})")
            continue
        verified[tag] = dict(entry)
    if unavailable:
        raise ValueError(
            "Requested external-predictor exclusion tag(s) were NOT loaded in Hitlist release "
            f"{release_dir}: {', '.join(unavailable)} (failing closed so unaudited rows are "
            "never misrepresented as externally disjoint)."
        )
    return verified


__all__ = [
    "HitlistV2LoadPolicy",
    "HitlistV2SharedContext",
    "StructuralRegisterRecord",
    "extract_nonoverlapping_val_observations",
    "is_hitlist_v2_release_dir",
    "load_hitlist_v2_expression_index",
    "load_hitlist_v2_proteome_dict",
    "load_hitlist_v2_release",
    "load_hitlist_v2_structural_registers",
    "verify_loaded_overlap_sources",
]
