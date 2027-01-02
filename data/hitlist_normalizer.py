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
    """Source-scoped, order-invariant peptide -> canonical flank lookup (#248, #249).

    Eliminates the ``0.0%`` flank gap on Hitlist ``2.211.0`` ``quantitative_ms_abundance``,
    ``contrasts.parquet``, and ``tcell_and_tcr`` while enforcing two strict invariants:
      - **Source-protein scoping & order invariance (#249):** Donor contexts are keyed by
        ``(peptide, source_protein)``. Targets with a known ``source_protein`` match ONLY that
        same source protein; targets without ``source_protein`` hydrate ONLY when all donors
        for that peptide agree on a single unambiguous flank context (preserving missingness
        when multiple proteins/contexts conflict, independent of donor row order).
      - **Non-destructive hydration (#248):** Existing non-empty flanks and non-null terminal
        flags are never overwritten, lookup misses leave every column untouched, and nullable
        ``n_terminus``/``c_terminus`` flags are never coerced from ``None`` to ``False``.
    """

    def __init__(self) -> None:
        # (peptide_upper, source_protein_norm) -> set of (sn, sc, nt_or_none, ct_or_none)
        self._by_pep_prot: dict[
            tuple[str, str], set[tuple[str, str, bool | None, bool | None]]
        ] = {}
        # peptide_upper -> set of all distinct (sn, sc, nt_or_none, ct_or_none) across donors
        self._by_pep_all: dict[str, set[tuple[str, str, bool | None, bool | None]]] = {}
        self.last_ambiguous_count: int = 0

    def __len__(self) -> int:
        return len(self._by_pep_all)

    def register_arrow_table(self, table: Any) -> int:
        """Harvest all distinct canonical flank contexts from ``table`` (order-invariant)."""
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
        has_prot = "source_protein" in names
        if has_prot:
            sub_cols.append("source_protein")
        sub = table.select(sub_cols).filter(has_any).combine_chunks()

        # Deduplicate exact (peptide, source_protein, sn, sc, nt, ct) rows in C++ before Python
        # so multi-million-row tables collapse to unique contexts with ZERO order dependence!
        p_norm = pc.utf8_upper(
            pc.utf8_trim_whitespace(pc.fill_null(sub["peptide"].cast(pa.string()), ""))
        )
        sn_s = (
            pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(sub["source_n"].cast(pa.string()), ""))
            )
            if has_sn
            else pa.array([""] * int(sub.num_rows), type=pa.string())
        )
        sc_s = (
            pc.utf8_upper(
                pc.utf8_trim_whitespace(pc.fill_null(sub["source_c"].cast(pa.string()), ""))
            )
            if has_sc
            else pa.array([""] * int(sub.num_rows), type=pa.string())
        )
        prot_s = (
            pc.utf8_trim_whitespace(pc.fill_null(sub["source_protein"].cast(pa.string()), ""))
            if has_prot
            else pa.array([""] * int(sub.num_rows), type=pa.string())
        )
        nt_s = (
            pc.if_else(
                pc.is_null(sub["n_terminus"]),
                "N",
                pc.if_else(sub["n_terminus"].cast(pa.bool_()), "T", "F"),
            )
            if "n_terminus" in sub.schema.names
            else pa.array(["N"] * int(sub.num_rows), type=pa.string())
        )
        ct_s = (
            pc.if_else(
                pc.is_null(sub["c_terminus"]),
                "N",
                pc.if_else(sub["c_terminus"].cast(pa.bool_()), "T", "F"),
            )
            if "c_terminus" in sub.schema.names
            else pa.array(["N"] * int(sub.num_rows), type=pa.string())
        )
        sig = pc.binary_join_element_wise(p_norm, prot_s, sn_s, sc_s, nt_s, ct_s, pa.scalar("\x1f"))
        uniq_sigs = pc.unique(sig).to_pylist()
        added = 0
        for raw_sig in uniq_sigs:
            if not raw_sig:
                continue
            parts = str(raw_sig).split("\x1f")
            if len(parts) != 6:
                continue
            p_u, prot_v, sn_raw, sc_raw, nt_code, ct_code = parts
            if not p_u:
                continue
            sn = _clean_flank(sn_raw)
            sc = _clean_flank(sc_raw)
            if not sn and not sc:
                continue
            nt_val: bool | None = True if nt_code == "T" else (False if nt_code == "F" else None)
            ct_val: bool | None = True if ct_code == "T" else (False if ct_code == "F" else None)
            ctx_t = (sn, sc, nt_val, ct_val)
            all_set = self._by_pep_all.setdefault(p_u, set())
            if ctx_t not in all_set:
                all_set.add(ctx_t)
                added += 1
            if prot_v:
                self._by_pep_prot.setdefault((p_u, prot_v), set()).add(ctx_t)
        return added

    def lookup(
        self,
        peptide: str,
        *,
        source_protein: str | None = None,
    ) -> tuple[str, str, bool | None, bool | None] | None:
        """Return unambiguous ``(source_n, source_c, n_terminus, c_terminus)`` or ``None``."""
        p_u = str(peptide or "").strip().upper()
        if not p_u:
            return None
        prot_s = str(source_protein or "").strip()
        if prot_s:
            cands = self._by_pep_prot.get((p_u, prot_s))
            if cands and len(cands) == 1:
                return next(iter(cands))
            return None
        cands_all = self._by_pep_all.get(p_u)
        if cands_all and len(cands_all) == 1:
            return next(iter(cands_all))
        return None

    def hydrate_arrow_table(
        self,
        table: Any,
        *,
        skip_if_fill_rate_ge: float = 0.50,
    ) -> tuple[Any, int]:
        """Hydrate missing ``source_n``/``source_c`` (and null terminal flags) non-destructively.

        - Scoped by ``source_protein`` when present (#249); ambiguous contexts stay missing.
        - Preserves existing flanks & terminal flags; lookup misses leave all fields untouched
          (#248).
        - Returns ``(hydrated_table, n_actually_updated_rows)``.
        """
        self.last_ambiguous_count = 0
        if table is None or int(table.num_rows) == 0 or not self._by_pep_all:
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
        has_prot = "source_protein" in names
        if has_prot:
            prot_norm = pc.utf8_trim_whitespace(
                pc.fill_null(table["source_protein"].cast(pa.string()), "")
            )
            key_arr = pc.binary_join_element_wise(pep_norm, prot_norm, pa.scalar("\x1f"))
        else:
            key_arr = pep_norm
        dict_arr = pc.dictionary_encode(key_arr)
        if hasattr(dict_arr, "combine_chunks"):
            dict_arr = dict_arr.combine_chunks()
        uniq_keys = dict_arr.dictionary.to_pylist()
        u_sn: list[str] = []
        u_sc: list[str] = []
        u_nt: list[bool | None] = []
        u_ct: list[bool | None] = []
        u_hit: list[bool] = []
        u_ambig: list[bool] = []
        for raw_k in uniq_keys:
            ks = str(raw_k or "")
            if has_prot and "\x1f" in ks:
                p_u, prot_v = ks.split("\x1f", 1)
            else:
                p_u, prot_v = ks, ""
            got = self.lookup(p_u, source_protein=prot_v)
            if got is None:
                u_sn.append("")
                u_sc.append("")
                u_nt.append(None)
                u_ct.append(None)
                u_hit.append(False)
                is_amb = (
                    len(self._by_pep_prot.get((p_u, prot_v), ())) > 1
                    if prot_v
                    else len(self._by_pep_all.get(p_u, ())) > 1
                )
                u_ambig.append(is_amb)
            else:
                u_sn.append(got[0])
                u_sc.append(got[1])
                u_nt.append(got[2])
                u_ct.append(got[3])
                u_hit.append(True)
                u_ambig.append(False)

        row_ambig = pc.take(pa.array(u_ambig, type=pa.bool_()), dict_arr.indices)
        self.last_ambiguous_count = int(pc.sum(row_ambig).as_py() or 0)
        row_hit = pc.take(pa.array(u_hit, type=pa.bool_()), dict_arr.indices)
        if int(pc.sum(row_hit).as_py() or 0) == 0:
            return table, 0

        cand_sn = pc.take(pa.array(u_sn, type=pa.string()), dict_arr.indices)
        cand_sc = pc.take(pa.array(u_sc, type=pa.string()), dict_arr.indices)
        cand_nt = pc.take(pa.array(u_nt, type=pa.bool_()), dict_arr.indices)
        cand_ct = pc.take(pa.array(u_ct, type=pa.bool_()), dict_arr.indices)

        # Fill ONLY missing values on matched rows; preserve ALL existing values & misses untouched!
        if sn_existing is not None:
            fill_sn = pc.and_(
                row_hit,
                pc.and_(
                    pc.equal(pc.utf8_length(sn_existing), 0), pc.greater(pc.utf8_length(cand_sn), 0)
                ),
            )
            new_sn = pc.if_else(fill_sn, cand_sn, table["source_n"].cast(pa.string()))
        else:
            fill_sn = pc.and_(row_hit, pc.greater(pc.utf8_length(cand_sn), 0))
            new_sn = cand_sn

        if sc_existing is not None:
            fill_sc = pc.and_(
                row_hit,
                pc.and_(
                    pc.equal(pc.utf8_length(sc_existing), 0), pc.greater(pc.utf8_length(cand_sc), 0)
                ),
            )
            new_sc = pc.if_else(fill_sc, cand_sc, table["source_c"].cast(pa.string()))
        else:
            fill_sc = pc.and_(row_hit, pc.greater(pc.utf8_length(cand_sc), 0))
            new_sc = cand_sc

        has_nt = "n_terminus" in names
        if has_nt:
            nt_orig = table["n_terminus"].cast(pa.bool_())
            fill_nt = pc.and_(row_hit, pc.and_(pc.is_null(nt_orig), pc.is_valid(cand_nt)))
            new_nt = pc.if_else(fill_nt, cand_nt, nt_orig)
        else:
            fill_nt = pc.and_(row_hit, pc.is_valid(cand_nt))
            new_nt = cand_nt

        has_ct = "c_terminus" in names
        if has_ct:
            ct_orig = table["c_terminus"].cast(pa.bool_())
            fill_ct = pc.and_(row_hit, pc.and_(pc.is_null(ct_orig), pc.is_valid(cand_ct)))
            new_ct = pc.if_else(fill_ct, cand_ct, ct_orig)
        else:
            fill_ct = pc.and_(row_hit, pc.is_valid(cand_ct))
            new_ct = cand_ct

        any_updated = pc.or_(pc.or_(fill_sn, fill_sc), pc.or_(fill_nt, fill_ct))
        n_updated = int(pc.sum(pc.fill_null(any_updated, False)).as_py() or 0)
        if n_updated == 0:
            return table, 0

        out = table
        col_updates: list[tuple[str, Any]] = [
            ("source_n", new_sn),
            ("source_c", new_sc),
        ]
        # Only append new nullable terminal columns if they already existed or donor supplied values
        if has_nt or int(pc.sum(pc.fill_null(fill_nt, False)).as_py() or 0) > 0:
            col_updates.append(("n_terminus", new_nt))
        if has_ct or int(pc.sum(pc.fill_null(fill_ct, False)).as_py() or 0) > 0:
            col_updates.append(("c_terminus", new_ct))
        for col_name, col_arr in col_updates:
            if col_name in out.schema.names:
                out = out.set_column(out.schema.get_field_index(col_name), col_name, col_arr)
            else:
                out = out.append_column(col_name, col_arr)
        return out, n_updated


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
            # Ordinal yeast selection-round / raw read-count deltas are not log2 fold-changes.
            return None

        gene_u = str(perturbation_target or "").strip().upper()
        is_b2m_ko = gene_u == "B2M" and str(perturbation_mode or "").strip().lower() in (
            "knockout",
            "knockdown",
        )
        ctype = str(contrast_type or "").strip().lower()
        pmode_low = str(perturbation_mode or "").strip().lower()
        pt_low = str(perturbation_target or "").strip().lower()
        ds_low = str(dataset_id or "").strip().lower()
        if (
            pmode_low in ("thermal_ramp", "thermal", "temperature", "thermostability")
            or any(k in ctype for k in ("thermal", "therm", "melt", "cetsa", "temperature"))
            or any(k in pt_low for k in ("thermal", "thermostab", "melt", "cetsa"))
        ):
            # Thermal melt curves drop globally at high T -> NEVER plex-center to zero mean!
            cal_mode = "thermal_melt_survival"
        elif ctype == "proteasome_isoform" or not has_mhc:
            cal_mode = "mapp_proteasome_relative"
        elif "hipmhc" in ds_low:
            cal_mode = "hipmhc_absolute"
        elif any(k in ds_low for k in ("surequant_isomhc", "tsao_2024_erap_hlae")):
            cal_mode = "targeted_absolute"
        else:
            cal_mode = "dia_lfq_relative"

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


def _single_tcell_pool_completeness(
    pool: Any,
    *,
    min_flank_fraction: float = 0.05,
    min_delivery_fraction: float = 0.01,
) -> tuple[bool, str]:
    """Check usable delivery & flank coverage on a SINGLE active T-cell pool (#272)."""
    if pool is None or len(pool) == 0:
        return True, "empty_pool"
    store = getattr(pool, "_row_store", None)
    tbl = getattr(store, "_table", None)
    if tbl is None:
        return False, "legacy_curated_pool"
    n = int(tbl.num_rows)
    if n == 0:
        return True, "empty_pool"
    import pyarrow as pa
    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    names = set(tbl.schema.names)

    # Check non-blank, non-null usable delivery values (never accept an all-blank column!)
    deliv_frac = 0.0
    for dcol in ("delivery", "delivery_mode"):
        if dcol in names:
            d_s = pc.utf8_trim_whitespace(pc.fill_null(tbl[dcol].cast(pa.string()), ""))
            d_ok = pc.and_(
                pc.greater(pc.utf8_length(d_s), 0),
                pc.not_equal(pc.utf8_lower(d_s), "unknown"),
            )
            deliv_frac = max(deliv_frac, float(pc.sum(d_ok).as_py() or 0) / n)
    if deliv_frac < float(min_delivery_fraction):
        if "delivery" not in names and "delivery_mode" not in names:
            return True, "missing_delivery_column"
        return True, f"empty_delivery_values({100.0 * deliv_frac:.1f}%)"

    # Check non-blank flanks (either source_n or source_c)
    flank_frac = 0.0
    if "source_n" in names or "source_c" in names:
        sn = (
            pc.utf8_trim_whitespace(pc.fill_null(tbl["source_n"].cast(pa.string()), ""))
            if "source_n" in names
            else pa.array([""] * n, type=pa.string())
        )
        sc = (
            pc.utf8_trim_whitespace(pc.fill_null(tbl["source_c"].cast(pa.string()), ""))
            if "source_c" in names
            else pa.array([""] * n, type=pa.string())
        )
        has_f = pc.or_(pc.greater(pc.utf8_length(sn), 0), pc.greater(pc.utf8_length(sc), 0))
        flank_frac = float(pc.sum(has_f).as_py() or 0) / n
    if flank_frac < float(min_flank_fraction):
        return True, f"low_flank_coverage({100.0 * flank_frac:.1f}%)"
    return False, "complete"


def audit_tcell_pool_completeness(
    pools_by_name: dict[str, Any],
    *,
    min_flank_fraction: float = 0.05,
    min_delivery_fraction: float = 0.01,
) -> dict[str, tuple[bool, str]]:
    """Evaluate delivery & flank completeness independently for each named T-cell pool (#272)."""
    return {
        str(name): _single_tcell_pool_completeness(
            pool,
            min_flank_fraction=min_flank_fraction,
            min_delivery_fraction=min_delivery_fraction,
        )
        for name, pool in pools_by_name.items()
    }


def tcell_pool_needs_curated_supplement(
    pools: Iterable[Any],
    *,
    min_flank_fraction: float = 0.05,
    min_delivery_fraction: float = 0.01,
) -> tuple[bool, str]:
    """Return ``(True, reason)`` if ANY active T-cell pool lacks usable delivery or flanks (#272).

    Evaluates each active pool independently (never letting one pool's delivery column mask
    another pool's missing delivery or low flank coverage).
    """
    active = [p for p in pools if p is not None and len(p) > 0]
    if not active:
        return True, "empty_hitlist_tcell_pools"
    reasons: list[str] = []
    for idx, p in enumerate(active):
        needs, reason = _single_tcell_pool_completeness(
            p,
            min_flank_fraction=min_flank_fraction,
            min_delivery_fraction=min_delivery_fraction,
        )
        if needs:
            reasons.append(f"pool[{idx}]:{reason}")
    if reasons:
        return True, "; ".join(reasons)
    return False, "complete"


__all__ = [
    "ContrastCurationPolicy",
    "CuratedContrast",
    "HitlistMSProtocolNormalizer",
    "PeptideFlankHydrator",
    "audit_tcell_pool_completeness",
    "tcell_pool_needs_curated_supplement",
]
