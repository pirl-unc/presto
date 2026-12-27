"""Declarative Hitlist 4-table export normalizer, flank hydrator, and contrast curation policy.

Consolidates upstream-export normalization into four self-retiring, schema-driven components
(tracked upstream in ``pirl-unc/hitlist#1771``):

  1. ``HitlistMSProtocolNormalizer``: Detects exports that emit ``0`` ``"unalkylated"`` MS rows
     and instead route standard unalkylated immunopeptidomics into ``"open_cysteinylation"``
     (Hitlist ``2.211.0``), mapping them cleanly to ``"unalkylated"`` in vectorized C++ PyArrow
     (auto-retiring once upstream emits explicit ``"unalkylated"``).
  2. ``PeptideFlankHydrator``: Builds a compact ``{peptide -> (source_n, source_c, n_t, c_t)}``
     index from already-loaded flank-bearing Arrow tables (zero extra disk I/O) and hydrates
     missing flanks on ``quantitative_ms_abundance``, ``contrasts``, and ``tcell_and_tcr``.
  3. ``ContrastCurationPolicy``: Unified contrast censoring & contamination-guard policy shared
     across ``contrasts.parquet`` ingestion (restoring left/right-censored ``presence_delta``
     B2M/TAP1/HLA-DO contrasts and enforcing the B2M-KO IP-background contaminant guard).
  4. ``tcell_pool_needs_curated_supplement``: Schema-driven check detecting when Hitlist's
     ``tcell_and_tcr.parquet`` lacks ``delivery`` or flanks so curated supplemental T-cell
     shards can overlay cleanly until ``pirl-unc/hitlist#1771`` lands.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from typing import Any

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
_LOG2_OF_10 = 3.321928094887362


def _clean_flank(raw: Any) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    s = raw.strip().upper()
    return s if (s and _AA20.issuperset(s)) else ""


class HitlistMSProtocolNormalizer:
    """Vectorized C++ normalizer for Hitlist 4-table MS protocol axes (self-retiring)."""

    IMMUNO_MS_STREAMS: frozenset[str] = frozenset(
        {
            "class1_elution_ms",
            "class2_elution_ms",
            "untyped_elution_ms",
            "quantitative_ms_abundance",
        }
    )

    @classmethod
    def normalize_alkylation_column(
        cls,
        table: Any,
        *,
        stream_name: str,
    ) -> tuple[Any, int]:
        """Map ``open_cysteinylation`` -> ``unalkylated`` ONLY when ``unalkylated`` count == 0.

        Returns ``(normalized_table, n_remapped_rows)``. Automatically performs a zero-cost no-op
        once Hitlist ``2.212+`` (``hitlist#1771``) emits explicit ``"unalkylated"`` labels.
        """
        if stream_name not in cls.IMMUNO_MS_STREAMS or int(table.num_rows) == 0:
            return table, 0
        names = set(table.schema.names)
        if "ms_alkylation_state" not in names:
            return table, 0
        import pyarrow as pa
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        raw_col = table["ms_alkylation_state"]
        str_col = pc.utf8_lower(
            pc.utf8_trim_whitespace(pc.fill_null(raw_col.cast(pa.string()), ""))
        )
        n_unalk = int(pc.sum(pc.equal(str_col, "unalkylated")).as_py() or 0)
        if n_unalk > 0:
            return table, 0
        is_open_cys = pc.equal(str_col, "open_cysteinylation")
        n_open_cys = int(pc.sum(is_open_cys).as_py() or 0)
        if n_open_cys == 0:
            return table, 0

        # Restrict remap to immunopeptidomics / unknown prep (never touch synthetic libraries)
        if "ms_prep_protocol" in names:
            prep_col = pc.utf8_lower(
                pc.utf8_trim_whitespace(
                    pc.fill_null(table["ms_prep_protocol"].cast(pa.string()), "")
                )
            )
            remap_mask = pc.and_(
                is_open_cys,
                pc.not_equal(prep_col, "synthetic_library"),
            )
        else:
            remap_mask = is_open_cys
        n_remapped = int(pc.sum(remap_mask).as_py() or 0)
        if n_remapped == 0:
            return table, 0

        new_col = pc.if_else(remap_mask, "unalkylated", str_col)
        if pa.types.is_dictionary(raw_col.type):
            new_col = pc.dictionary_encode(new_col)
        col_idx = table.schema.get_field_index("ms_alkylation_state")
        return table.set_column(col_idx, "ms_alkylation_state", new_col), n_remapped


class PeptideFlankHydrator:
    """Compact peptide -> canonical flank lookup built from flank-bearing Arrow tables.

    Eliminates the ``0.0%`` flank gap on Hitlist ``2.211.0`` ``quantitative_ms_abundance``,
    ``contrasts.parquet``, and ``tcell_and_tcr`` using C++ dictionary-encoded unique-peptide
    joins (zero extra disk reads, auto-skips tables that already carry flanks).
    """

    def __init__(self) -> None:
        # peptide_upper -> (source_n, source_c, n_terminus, c_terminus)
        self._flanks: dict[str, tuple[str, str, bool, bool]] = {}

    def __len__(self) -> int:
        return len(self._flanks)

    def register_arrow_table(self, table: Any) -> int:
        """Harvest non-empty canonical flanks from ``table`` via C++ unique-peptide filtering."""
        if table is None or int(table.num_rows) == 0:
            return 0
        names = set(table.schema.names)
        if "peptide" not in names or ("source_n" not in names and "source_c" not in names):
            return 0
        import pyarrow as pa
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        has_sn = "source_n" in names
        has_sc = "source_c" in names
        sn_col = (
            pc.fill_null(table["source_n"].cast(pa.string()), "")
            if has_sn
            else pa.array([""] * int(table.num_rows), type=pa.string())
        )
        sc_col = (
            pc.fill_null(table["source_c"].cast(pa.string()), "")
            if has_sc
            else pa.array([""] * int(table.num_rows), type=pa.string())
        )
        has_any = pc.or_(
            pc.greater(pc.utf8_length(sn_col), 0),
            pc.greater(pc.utf8_length(sc_col), 0),
        )
        n_any = int(pc.sum(has_any).as_py() or 0)
        if n_any == 0:
            return 0

        sub_cols = ["peptide"]
        if has_sn:
            sub_cols.append("source_n")
        if has_sc:
            sub_cols.append("source_c")
        if "n_terminus" in names:
            sub_cols.append("n_terminus")
        if "c_terminus" in names:
            sub_cols.append("c_terminus")
        sub = table.select(sub_cols).filter(has_any).combine_chunks()
        peps_d = pc.dictionary_encode(
            pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
            )
        ).combine_chunks()
        uniq_peps = peps_d.dictionary.to_pylist()
        idx_arr = peps_d.indices.to_numpy(zero_copy_only=False)
        # Keep first occurrence index per unique peptide in O(N) NumPy
        import numpy as np

        n_u = len(uniq_peps)
        first_pos = np.full(n_u, -1, dtype=np.int32)
        # Reverse order so earliest index overwrites later ones (deterministic!)
        rev_idx = idx_arr[::-1]
        rev_pos = np.arange(len(idx_arr) - 1, -1, -1, dtype=np.int32)
        first_pos[rev_idx] = rev_pos
        take_idx = first_pos[first_pos >= 0]
        dedup = sub.take(pa.array(take_idx, type=pa.int32()))

        p_list = dedup["peptide"].cast(pa.string()).to_pylist()
        sn_list = dedup["source_n"].cast(pa.string()).to_pylist() if has_sn else [""] * len(p_list)
        sc_list = dedup["source_c"].cast(pa.string()).to_pylist() if has_sc else [""] * len(p_list)
        nt_list = (
            dedup["n_terminus"].to_pylist()
            if "n_terminus" in dedup.schema.names
            else [False] * len(p_list)
        )
        ct_list = (
            dedup["c_terminus"].to_pylist()
            if "c_terminus" in dedup.schema.names
            else [False] * len(p_list)
        )
        added = 0
        for p_raw, sn_raw, sc_raw, nt_raw, ct_raw in zip(
            p_list, sn_list, sc_list, nt_list, ct_list, strict=True
        ):
            p_u = str(p_raw or "").strip().upper()
            if not p_u or p_u in self._flanks:
                continue
            sn = _clean_flank(sn_raw)
            sc = _clean_flank(sc_raw)
            if sn or sc:
                self._flanks[p_u] = (sn, sc, bool(nt_raw), bool(ct_raw))
                added += 1
        return added

    def lookup(self, peptide: str) -> tuple[str, str, bool, bool] | None:
        """Return ``(source_n, source_c, n_terminus, c_terminus)`` or ``None``."""
        return self._flanks.get(str(peptide or "").strip().upper())

    def hydrate_arrow_table(
        self,
        table: Any,
        *,
        skip_if_fill_rate_ge: float = 0.50,
    ) -> tuple[Any, int]:
        """Hydrate missing ``source_n``/``source_c`` columns on ``table`` via unique-peptide join.

        Zero-cost no-op if ``table`` already has ``>= skip_if_fill_rate_ge`` flank coverage.
        Returns ``(hydrated_table, n_hydrated_rows)``.
        """
        if table is None or int(table.num_rows) == 0 or not self._flanks:
            return table, 0
        names = set(table.schema.names)
        if "peptide" not in names:
            return table, 0
        import pyarrow as pa
        import pyarrow.compute as _pc_mod

        pc: Any = _pc_mod
        n = int(table.num_rows)
        has_sn = "source_n" in names
        has_sc = "source_c" in names
        if has_sn:
            sn_existing = pc.fill_null(table["source_n"].cast(pa.string()), "")
            sn_fill = float(pc.sum(pc.greater(pc.utf8_length(sn_existing), 0)).as_py() or 0) / n
        else:
            sn_existing = None
            sn_fill = 0.0
        if has_sc:
            sc_existing = pc.fill_null(table["source_c"].cast(pa.string()), "")
            sc_fill = float(pc.sum(pc.greater(pc.utf8_length(sc_existing), 0)).as_py() or 0) / n
        else:
            sc_existing = None
            sc_fill = 0.0
        if max(sn_fill, sc_fill) >= float(skip_if_fill_rate_ge):
            return table, 0

        pep_norm = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(table["peptide"].cast(pa.string()), ""))
        )
        dict_arr = pc.dictionary_encode(pep_norm).combine_chunks()
        uniq_peps = dict_arr.dictionary.to_pylist()
        u_sn: list[str] = []
        u_sc: list[str] = []
        u_nt: list[bool] = []
        u_ct: list[bool] = []
        u_hit: list[bool] = []
        flanks_map = self._flanks
        for p in uniq_peps:
            got = flanks_map.get(str(p or ""))
            if got is None:
                u_sn.append("")
                u_sc.append("")
                u_nt.append(False)
                u_ct.append(False)
                u_hit.append(False)
            else:
                u_sn.append(got[0])
                u_sc.append(got[1])
                u_nt.append(got[2])
                u_ct.append(got[3])
                u_hit.append(True)

        row_hit = pc.take(pa.array(u_hit, type=pa.bool_()), dict_arr.indices)
        n_hit = int(pc.sum(row_hit).as_py() or 0)
        if n_hit == 0:
            return table, 0

        new_sn = pc.take(pa.array(u_sn, type=pa.string()), dict_arr.indices)
        new_sc = pc.take(pa.array(u_sc, type=pa.string()), dict_arr.indices)
        new_nt = pc.take(pa.array(u_nt, type=pa.bool_()), dict_arr.indices)
        new_ct = pc.take(pa.array(u_ct, type=pa.bool_()), dict_arr.indices)

        if sn_existing is not None:
            new_sn = pc.if_else(pc.greater(pc.utf8_length(sn_existing), 0), sn_existing, new_sn)
        if sc_existing is not None:
            new_sc = pc.if_else(pc.greater(pc.utf8_length(sc_existing), 0), sc_existing, new_sc)

        out = table
        for col_name, col_arr in (
            ("source_n", new_sn),
            ("source_c", new_sc),
            ("n_terminus", new_nt),
            ("c_terminus", new_ct),
        ):
            if col_name in out.schema.names:
                out = out.set_column(out.schema.get_field_index(col_name), col_name, col_arr)
            else:
                out = out.append_column(col_name, col_arr)
        return out, n_hit


@dataclass(frozen=True)
class CuratedContrast:
    """Normalized quantitative/censored APC perturbation contrast ready for training."""

    target_log2_fc: float
    fc_censor_status: str  # "exact" | "left_censored_loss" | "right_censored_gain"
    calibration_mode: str  # "hipmhc_absolute" | "dia_lfq_relative" | "mapp_proteasome_relative"
    weight: float


@dataclass(frozen=True)
class ContrastCurationPolicy:
    """Shared APC contrast censoring & B2M-KO background-contaminant policy.

    Aligns ``contrasts.parquet`` ingestion identically with ``quantitative_processing_ingestion``:
      - Recovers ``presence_delta < 0`` as ``left_censored_loss`` (``-3.0``, weight ``0.75``)
        and ``presence_delta > 0`` as ``right_censored_gain`` (``+3.0``, weight ``0.75``).
      - Guards against B2M-KO non-specific IP background contaminants (drops positive B2M gains
        and ``raw_lfc > b2m_survivor_max_lfc`` survivors).
      - Preserves ``hipmhc_absolute`` calibration and MAPP proteasome routing.
    """

    censored_fc_magnitude: float = 3.0
    censored_weight: float = 0.75
    exact_weight: float = 1.0
    b2m_survivor_max_lfc: float = 0.5

    def curate(
        self,
        *,
        perturbation_target: str,
        perturbation_mode: str,
        delta_value: float | None,
        delta_unit: str,
        dataset_id: str,
        contrast_type: str,
        has_mhc: bool,
        value_a: float | None = None,
        value_b: float | None = None,
    ) -> CuratedContrast | None:
        du = str(delta_unit or "").strip().lower()
        if du == "enrichment_delta":
            return None

        gene_u = str(perturbation_target or "").strip().upper()
        is_b2m_ko = gene_u == "B2M" and str(perturbation_mode or "").strip().lower() in (
            "knockout",
            "knockdown",
        )
        ctype = str(contrast_type or "").strip().lower()
        ds_low = str(dataset_id or "").strip().lower()
        cal_mode = (
            "mapp_proteasome_relative"
            if (ctype == "proteasome_isoform" or not has_mhc)
            else ("hipmhc_absolute" if "hipmhc" in ds_low else "dia_lfq_relative")
        )

        if du == "presence_delta":
            direction = 0
            if delta_value is not None and math.isfinite(float(delta_value)):
                dv_f = float(delta_value)
                if dv_f < -1e-6:
                    direction = -1
                elif dv_f > 1e-6:
                    direction = 1
            if direction == 0:
                a_det = (
                    value_a is not None and math.isfinite(float(value_a)) and float(value_a) > 0.0
                )
                b_det = (
                    value_b is not None and math.isfinite(float(value_b)) and float(value_b) > 0.0
                )
                if b_det and not a_det:
                    direction = -1
                elif a_det and not b_det:
                    direction = 1
            if direction < 0:
                return CuratedContrast(
                    target_log2_fc=-float(self.censored_fc_magnitude),
                    fc_censor_status="left_censored_loss",
                    calibration_mode=cal_mode,
                    weight=float(self.censored_weight),
                )
            if direction > 0:
                if is_b2m_ko:
                    # Non-specific IP background appearing when Class I surface MHC is absent!
                    return None
                return CuratedContrast(
                    target_log2_fc=float(self.censored_fc_magnitude),
                    fc_censor_status="right_censored_gain",
                    calibration_mode=cal_mode,
                    weight=float(self.censored_weight),
                )
            return None

        if delta_value is None or not math.isfinite(float(delta_value)):
            return None
        d_f = float(delta_value)
        if "log10" in du:
            d_f *= _LOG2_OF_10
        if is_b2m_ko and d_f > float(self.b2m_survivor_max_lfc):
            return None
        return CuratedContrast(
            target_log2_fc=d_f,
            fc_censor_status="exact",
            calibration_mode=cal_mode,
            weight=float(self.exact_weight),
        )


def tcell_pool_needs_curated_supplement(
    pools: Iterable[Any],
    *,
    min_flank_fraction: float = 0.05,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if Hitlist T-cell streams lack ``delivery`` or flanks (#1771).

    Auto-retires (returns ``(False, 'complete')``) once Hitlist ``2.212+`` populates both
    ``delivery`` and ``source_n``/``source_c`` on ``tcell_and_tcr.parquet``.
    """
    active = [p for p in pools if p is not None and len(p) > 0]
    if not active:
        return True, "empty_hitlist_tcell_pools"
    has_delivery_col = False
    max_flank_frac = 0.0
    for p in active:
        store = getattr(p, "_row_store", None)
        tbl = getattr(store, "_table", None)
        if tbl is None:
            # Legacy JSON-backed pool -> assume already curated
            return False, "legacy_curated_pool"
        names = set(tbl.schema.names)
        if "delivery" in names or "delivery_mode" in names:
            has_delivery_col = True
        if "source_n" in names and int(tbl.num_rows) > 0:
            import pyarrow as pa
            import pyarrow.compute as _pc_mod

            pc: Any = _pc_mod
            sn = pc.fill_null(tbl["source_n"].cast(pa.string()), "")
            frac = float(pc.sum(pc.greater(pc.utf8_length(sn), 0)).as_py() or 0) / int(tbl.num_rows)
            max_flank_frac = max(max_flank_frac, frac)
    if not has_delivery_col:
        return True, "missing_delivery_column"
    if max_flank_frac < float(min_flank_fraction):
        return True, f"low_flank_coverage({100.0 * max_flank_frac:.1f}%)"
    return False, "complete"


__all__ = [
    "ContrastCurationPolicy",
    "CuratedContrast",
    "HitlistMSProtocolNormalizer",
    "PeptideFlankHydrator",
    "tcell_pool_needs_curated_supplement",
]
