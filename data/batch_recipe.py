"""Plain-English declarative batch recipe and unified ``StratifiedCyclicPool`` engine (#227).

Replaces six overlapping samplers (``_draw_seq``, ``_sample_stratified``,
``_sample_sqrt_stratified``, ``_sample_wave11_runs``, ``SqrtStratifiedSampler``,
and non-cyclic pair samplers) with one cohesive, exogenous-safe, block-sorted
ZSTD-friendly cyclic without-replacement sampler and declarative ``BatchRecipe``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
import math
import random
from typing import Any, Generic, TypeVar

import numpy as np

_T = TypeVar("_T")

# Plain-English canonical stream names (zero cryptic abbreviations).
CANONICAL_STREAM_NAMES: frozenset[str] = frozenset(
    {
        "class1_elution_ms",
        "class2_elution_ms",
        "untyped_elution_ms",
        "class1_quantitative_affinity",
        "class2_quantitative_affinity",
        "class1_qualitative_binding",
        "class2_qualitative_binding",
        "peptide_mhc_stability",
        "class1_tcell_response",
        "class2_tcell_response",
        "paired_tcr_recognition",
        "antigen_processing_cleavage",
        "bulk_proteomics_digests",
        "apc_perturbation_contrasts",
        "yeast_display_binding",
        "nk_receptor_binding",
        "quantitative_ms_abundance",
        "ms_retention_time",
        "ms_ion_mobility",
        "paired_dia_vs_dda_ms",
        "class2_nested_set_pairs",
        "cross_allele_affinity_pairs",
        "pdb_crystal_registers",
    }
)

# Stratifying on conditional target/qualifier/length fields distorts P(y | mhc)
# and P(length | mhc) prevalence (lessons F4/F6); forbid them by construction.
FORBIDDEN_ENDOGENOUS_STRATIFY_KEYS: frozenset[str] = frozenset(
    {
        "value",
        "qualifier",
        "is_exact",
        "is_positive",
        "is_pos",
        "peptide_len",
        "peptide_length",
        "len_bin",
        "length_bin",
        "target",
        "label",
    }
)


@dataclass(frozen=True)
class BatchStreamConfig:
    """Declarative plain-English configuration for one training stream."""

    stream_name: str
    stratify_by: str | tuple[str, ...] | None = None
    stratum_temperature: float = 0.70
    examples_per_stratum_block: int = 1
    batch_fraction: float = 0.0
    cyclic_without_replacement: bool = True
    min_rows_per_step: int = 0
    max_target_epochs: float | None = None
    allow_legacy_endogenous_stratification: bool = False

    def __post_init__(self) -> None:
        if self.stream_name not in CANONICAL_STREAM_NAMES:
            raise ValueError(
                f"Unknown stream_name {self.stream_name!r}; must be one of "
                f"{sorted(CANONICAL_STREAM_NAMES)}"
            )
        if not (0.0 <= float(self.stratum_temperature) <= 1.0):
            raise ValueError(
                f"stratum_temperature must be in [0.0, 1.0], got {self.stratum_temperature!r}"
            )
        if int(self.examples_per_stratum_block) < 1:
            raise ValueError(
                f"examples_per_stratum_block must be >= 1, got {self.examples_per_stratum_block!r}"
            )
        if float(self.batch_fraction) < 0.0:
            raise ValueError(f"batch_fraction must be >= 0.0, got {self.batch_fraction!r}")
        if int(self.min_rows_per_step) < 0:
            raise ValueError(f"min_rows_per_step must be >= 0, got {self.min_rows_per_step!r}")
        if self.max_target_epochs is not None and float(self.max_target_epochs) <= 0.0:
            raise ValueError(
                f"max_target_epochs must be > 0.0 when set, got {self.max_target_epochs!r}"
            )
        if self.stratify_by is not None and not self.allow_legacy_endogenous_stratification:
            keys = (
                (self.stratify_by,)
                if isinstance(self.stratify_by, str)
                else tuple(self.stratify_by)
            )
            bad = [k for k in keys if str(k).strip().lower() in FORBIDDEN_ENDOGENOUS_STRATIFY_KEYS]
            if bad:
                raise ValueError(
                    f"Stream {self.stream_name!r} refuses endogenous stratify_by key(s) {bad!r}: "
                    "stratify strictly on exogenous conditioning covariates to preserve "
                    "conditional P(y | mhc) and P(length | mhc) calibration."
                )


def _materialize_sequence_indices(seq: Sequence[_T], indices: np.ndarray) -> list[_T]:
    """Materialize ``indices`` using block-sorted ZSTD reads when supported."""
    if indices.size == 0:
        return []
    mat_fn = getattr(seq, "materialize_indices", None)
    if callable(mat_fn):
        return list(mat_fn(indices))
    return [seq[int(i)] for i in indices.tolist()]


class StratifiedCyclicPool(Generic[_T]):
    """Unified temperature-stratified cyclic without-replacement pool.

    Works identically for primary pools, auxiliary pools, whole-run MS physics pools,
    and pair pools:
      - Draws strata with probability proportional to ``len(stratum) ** stratum_temperature``
        (``1.0`` = natural prevalence, ``0.70`` = calibration-safe rare-stratum boost,
        ``0.0`` = uniform across strata).
      - Within every stratum, maintains an independent shuffled ``np.int32`` permutation
        deck (``~4 bytes/row``), guaranteeing 100.0% unique row coverage before any repeat
        within each stratum.
      - Uses block-sorted ZSTD batch materialization when backed by ``ArrowObservationPool``
        or ``ArrowPoolView``.
      - Exposes rich per-stratum epoch & unique-coverage telemetry via ``coverage_telemetry()``.
    """

    def __init__(
        self,
        strata: Sequence[Sequence[_T]],
        *,
        stream_name: str = "unnamed_stream",
        stratum_temperature: float = 0.70,
        examples_per_stratum_block: int = 1,
        cyclic_without_replacement: bool = True,
        seed: int = 42,
    ) -> None:
        self.stream_name = str(stream_name)
        self.stratum_temperature = float(stratum_temperature)
        self.examples_per_stratum_block = max(1, int(examples_per_stratum_block))
        self.cyclic_without_replacement = bool(cyclic_without_replacement)
        self._strata: tuple[Sequence[_T], ...] = tuple(s for s in strata if len(s) > 0)
        self._stratum_sizes: tuple[int, ...] = tuple(len(s) for s in self._strata)
        self._total_rows = sum(self._stratum_sizes)
        self._stratum_ids: list[int] = list(range(len(self._strata)))
        weights = [float(n) ** self.stratum_temperature for n in self._stratum_sizes]
        self._cum_weights: list[float] = list(accumulate(weights)) if weights else []
        self._np_rng = np.random.default_rng(int(seed))
        self._perms: list[np.ndarray | None] = [None] * len(self._strata)
        self._cursors: list[int] = [0] * len(self._strata)
        self._stratum_draws: list[int] = [0] * len(self._strata)
        first_pool = getattr(self._strata[0], "_pool", None) if self._strata else None
        raw_arrays = [getattr(s, "_raw_indices", None) for s in self._strata]
        if (
            first_pool is not None
            and hasattr(first_pool, "materialize_many_sorted")
            and all(
                getattr(s, "_pool", None) is first_pool and isinstance(r, np.ndarray)
                for s, r in zip(self._strata, raw_arrays, strict=True)
            )
        ):
            self._shared_arrow_pool: Any | None = first_pool
            self._shared_arrow_raw: tuple[np.ndarray, ...] = tuple(
                r for r in raw_arrays if isinstance(r, np.ndarray)
            )
        else:
            self._shared_arrow_pool = None
            self._shared_arrow_raw = ()

    @classmethod
    def from_flat(
        cls,
        items: Sequence[_T],
        *,
        stream_name: str = "unnamed_stream",
        cyclic_without_replacement: bool = True,
        seed: int = 42,
    ) -> StratifiedCyclicPool[_T]:
        strata: tuple[Sequence[_T], ...] = (items,) if len(items) > 0 else ()
        return cls(
            strata,
            stream_name=stream_name,
            stratum_temperature=1.0,
            examples_per_stratum_block=1,
            cyclic_without_replacement=cyclic_without_replacement,
            seed=seed,
        )

    def __len__(self) -> int:
        return self._total_rows

    @property
    def num_strata(self) -> int:
        return len(self._strata)

    def _draw_indices_from_stratum(self, si: int, k: int, rng: random.Random) -> np.ndarray:
        n = self._stratum_sizes[si]
        if n <= 0 or k <= 0:
            return np.zeros((0,), dtype=np.int32)
        if not self.cyclic_without_replacement:
            if k <= n:
                out_idx = np.asarray(rng.sample(range(n), k), dtype=np.int32)
            else:
                out_idx = np.asarray([rng.randrange(n) for _ in range(k)], dtype=np.int32)
            self._stratum_draws[si] += int(k)
            return out_idx

        perm = self._perms[si]
        if perm is None or perm.size != n:
            perm = np.arange(n, dtype=np.int32)
            self._np_rng.shuffle(perm)
            self._perms[si] = perm
            self._cursors[si] = 0

        pos = self._cursors[si]
        chunks: list[np.ndarray] = []
        rem = int(k)
        while rem > 0:
            avail = n - pos
            if avail <= 0:
                self._np_rng.shuffle(perm)
                pos = 0
                avail = n
            take = min(rem, avail)
            chunks.append(perm[pos : pos + take].copy())
            pos += take
            rem -= take
        self._cursors[si] = pos
        self._stratum_draws[si] += int(k)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def sample(
        self,
        rng: random.Random,
        n_examples: int,
        *,
        examples_per_stratum_block: int | None = None,
    ) -> list[_T]:
        """Sample ``n_examples`` rows using exogenous stratum weights + cyclic decks."""
        n_req = int(n_examples)
        if not self._strata or n_req <= 0:
            return []
        block_sz = (
            self.examples_per_stratum_block
            if examples_per_stratum_block is None
            else max(1, int(examples_per_stratum_block))
        )
        counts: dict[int, int] = {}
        if block_sz <= 1:
            chosen = rng.choices(self._stratum_ids, cum_weights=self._cum_weights, k=n_req)
            for si in chosen:
                counts[si] = counts.get(si, 0) + 1
        else:
            n_blocks = max(1, (n_req + block_sz - 1) // block_sz)
            chosen = rng.choices(self._stratum_ids, cum_weights=self._cum_weights, k=n_blocks)
            rem = n_req
            for si in chosen:
                take = min(block_sz, rem)
                if take <= 0:
                    break
                counts[si] = counts.get(si, 0) + take
                rem -= take

        if self._shared_arrow_pool is not None:
            raw_chunks: list[np.ndarray] = []
            for si, k in counts.items():
                idxs = self._draw_indices_from_stratum(si, k, rng)
                if idxs.size > 0:
                    raw_chunks.append(self._shared_arrow_raw[si][idxs])
            if not raw_chunks:
                return []
            all_raw = raw_chunks[0] if len(raw_chunks) == 1 else np.concatenate(raw_chunks, axis=0)
            return list(self._shared_arrow_pool.materialize_many_sorted(all_raw))

        out: list[_T] = []
        for si, k in counts.items():
            idxs = self._draw_indices_from_stratum(si, k, rng)
            out.extend(_materialize_sequence_indices(self._strata[si], idxs))
        return out

    def sample_blocks(
        self, rng: random.Random, n_examples: int, *, block_size: int = 4
    ) -> list[_T]:
        """Compatibility alias matching ``SqrtStratifiedSampler.sample_blocks``."""
        return self.sample(rng, n_examples, examples_per_stratum_block=block_size)

    def coverage_telemetry(self) -> dict[str, float | int | str]:
        """Return exact per-stratum epoch and unique coverage telemetry for this stream."""
        total_draws = int(sum(self._stratum_draws))
        if self._total_rows <= 0 or not self._strata:
            return {
                "stream_name": self.stream_name,
                "total_rows": 0,
                "num_strata": 0,
                "total_draws": 0,
                "overall_epochs": 0.0,
                "unique_coverage_pct": 0.0,
                "min_stratum_epochs": 0.0,
                "median_stratum_epochs": 0.0,
                "max_stratum_epochs": 0.0,
            }
        epochs = [
            float(d) / float(n) for d, n in zip(self._stratum_draws, self._stratum_sizes) if n > 0
        ]
        unique_seen = sum(min(d, n) for d, n in zip(self._stratum_draws, self._stratum_sizes))
        epochs_sorted = sorted(epochs)
        mid = len(epochs_sorted) // 2
        median_ep = (
            epochs_sorted[mid]
            if len(epochs_sorted) % 2 == 1
            else 0.5 * (epochs_sorted[mid - 1] + epochs_sorted[mid])
        )
        return {
            "stream_name": self.stream_name,
            "total_rows": int(self._total_rows),
            "num_strata": int(len(self._strata)),
            "total_draws": total_draws,
            "overall_epochs": round(float(total_draws) / float(self._total_rows), 4),
            "unique_coverage_pct": round(100.0 * float(unique_seen) / float(self._total_rows), 2),
            "min_stratum_epochs": round(min(epochs_sorted), 4),
            "median_stratum_epochs": round(median_ep, 4),
            "max_stratum_epochs": round(max(epochs_sorted), 4),
        }


@dataclass(frozen=True)
class BatchRecipe:
    """Declarative multi-stream batch allocation and Step-0 epoch coverage projector."""

    streams: tuple[BatchStreamConfig, ...]
    primary_streams: tuple[str, ...] = (
        "class1_elution_ms",
        "class2_elution_ms",
        "untyped_elution_ms",
        "class1_quantitative_affinity",
        "class1_qualitative_binding",
        "class2_quantitative_affinity",
        "class2_qualitative_binding",
        "peptide_mhc_stability",
        "class1_tcell_response",
        "class2_tcell_response",
        "antigen_processing_cleavage",
        "bulk_proteomics_digests",
    )

    def __post_init__(self) -> None:
        names = [s.stream_name for s in self.streams]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate stream_name entries in BatchRecipe: {names}")

    def get(self, stream_name: str) -> BatchStreamConfig:
        for s in self.streams:
            if s.stream_name == stream_name:
                return s
        raise KeyError(f"Stream {stream_name!r} not found in BatchRecipe")

    def has(self, stream_name: str) -> bool:
        return any(s.stream_name == stream_name for s in self.streams)

    @classmethod
    def default_multipass_recipe(
        cls,
        *,
        protected_core_famo: bool = True,
        boost_class2_affinity: bool = False,
        include_untyped_elution_ms: bool = True,
        include_wave10: bool = True,
        include_wave11: bool = True,
        stratum_temperature: float = 0.70,
        class2_affinity_block_size: int = 4,
    ) -> BatchRecipe:
        """Canonical plain-English multi-pass Hitlist v14 batch recipe (#226, #227).

        Rebalances previously starved large pools (``class1_elution_ms``,
        ``class2_qualitative_binding``, ``untyped_elution_ms``, ``yeast_display_binding``)
        while preventing small T-cell / stability pools from over-epoching at large
        ``batch_size`` (`1024-2048`).
        """
        t_prim = float(stratum_temperature)
        c2_blk = max(1, int(class2_affinity_block_size))
        if protected_core_famo:
            # Core-protected multi-pass fractions sum to ~1.00 of base batch_size
            elut1_f = 0.25 if boost_class2_affinity else 0.28
            elut2_f = 0.20 if boost_class2_affinity else 0.21
            untyped_f = 0.04 if include_untyped_elution_ms else 0.0
            aff_q1_f = 0.11
            aff_l1_f = 0.02
            aff_q2_f = 0.17 if boost_class2_affinity else 0.13
            aff_l2_f = 0.05
            stab_f = 0.04
            tc1_f = 0.035
            tc2_f = 0.025
            proc_f = 0.03
            bulk_f = max(
                0.01,
                round(
                    1.0
                    - (
                        elut1_f
                        + elut2_f
                        + untyped_f
                        + aff_q1_f
                        + aff_l1_f
                        + aff_q2_f
                        + aff_l2_f
                        + stab_f
                        + tc1_f
                        + tc2_f
                        + proc_f
                    ),
                    4,
                ),
            )
        else:
            elut1_f = 0.24
            elut2_f = 0.20
            untyped_f = 0.04 if include_untyped_elution_ms else 0.0
            aff_q1_f = 0.10
            aff_l1_f = 0.03
            aff_q2_f = 0.12
            aff_l2_f = 0.05
            stab_f = 0.05
            tc1_f = 0.055
            tc2_f = 0.045
            proc_f = 0.04
            bulk_f = 0.03

        configs: list[BatchStreamConfig] = [
            BatchStreamConfig(
                stream_name="class1_elution_ms",
                stratify_by="mhc_allele",
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=elut1_f,
            ),
            BatchStreamConfig(
                stream_name="class2_elution_ms",
                stratify_by="mhc_allele",
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=elut2_f,
            ),
            BatchStreamConfig(
                stream_name="untyped_elution_ms",
                stratify_by="study_id",
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=untyped_f,
            ),
            BatchStreamConfig(
                stream_name="class1_quantitative_affinity",
                stratify_by=("mhc_allele", "endpoint"),
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=aff_q1_f,
            ),
            BatchStreamConfig(
                stream_name="class1_qualitative_binding",
                stratify_by="mhc_allele",
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=aff_l1_f,
            ),
            BatchStreamConfig(
                stream_name="class2_quantitative_affinity",
                stratify_by=("mhc_allele", "endpoint"),
                stratum_temperature=t_prim,
                examples_per_stratum_block=c2_blk,
                batch_fraction=aff_q2_f,
            ),
            BatchStreamConfig(
                stream_name="class2_qualitative_binding",
                stratify_by="mhc_allele",
                stratum_temperature=t_prim,
                examples_per_stratum_block=1,
                batch_fraction=aff_l2_f,
            ),
            BatchStreamConfig(
                stream_name="peptide_mhc_stability",
                stratify_by=("mhc_class", "endpoint", "detector"),
                stratum_temperature=0.75,
                examples_per_stratum_block=1,
                batch_fraction=stab_f,
                max_target_epochs=20.0,
            ),
            BatchStreamConfig(
                stream_name="class1_tcell_response",
                stratify_by="tcell_assay_family",
                stratum_temperature=0.70,
                examples_per_stratum_block=1,
                batch_fraction=tc1_f,
                max_target_epochs=15.0,
            ),
            BatchStreamConfig(
                stream_name="class2_tcell_response",
                stratify_by="tcell_assay_family",
                stratum_temperature=0.70,
                examples_per_stratum_block=1,
                batch_fraction=tc2_f,
                max_target_epochs=15.0,
            ),
            BatchStreamConfig(
                stream_name="paired_tcr_recognition",
                stratify_by=None,
                stratum_temperature=1.0,
                examples_per_stratum_block=1,
                batch_fraction=0.015,
            ),
            BatchStreamConfig(
                stream_name="antigen_processing_cleavage",
                stratify_by=("source", "enzyme"),
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=proc_f,
            ),
            BatchStreamConfig(
                stream_name="bulk_proteomics_digests",
                stratify_by="enzyme",
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=bulk_f,
            ),
            BatchStreamConfig(
                stream_name="apc_perturbation_contrasts",
                stratify_by=("mhc_class", "dataset_id", "perturbation_target"),
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=0.06,
                min_rows_per_step=16,
            ),
            BatchStreamConfig(
                stream_name="pdb_crystal_registers",
                stratify_by=None,
                stratum_temperature=1.0,
                examples_per_stratum_block=1,
                batch_fraction=0.02,
                min_rows_per_step=8,
            ),
            BatchStreamConfig(
                stream_name="class2_nested_set_pairs",
                stratify_by="mhc_allele",
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=0.047,
                min_rows_per_step=16,
            ),
            BatchStreamConfig(
                stream_name="cross_allele_affinity_pairs",
                stratify_by="pair_difficulty",
                stratum_temperature=0.65,
                examples_per_stratum_block=1,
                batch_fraction=0.07,
                min_rows_per_step=24,
            ),
        ]
        if include_wave10:
            configs.extend(
                [
                    BatchStreamConfig(
                        stream_name="yeast_display_binding",
                        stratify_by=("source", "mhc_allele"),
                        stratum_temperature=0.50,
                        examples_per_stratum_block=1,
                        batch_fraction=0.14,
                        min_rows_per_step=32,
                    ),
                    BatchStreamConfig(
                        stream_name="nk_receptor_binding",
                        stratify_by=("source", "endpoint"),
                        stratum_temperature=0.50,
                        examples_per_stratum_block=1,
                        batch_fraction=0.025,
                        min_rows_per_step=8,
                    ),
                    BatchStreamConfig(
                        stream_name="quantitative_ms_abundance",
                        stratify_by="ms_run_group",
                        stratum_temperature=0.50,
                        examples_per_stratum_block=16,
                        batch_fraction=0.0625,
                        min_rows_per_step=16,
                    ),
                ]
            )
        if include_wave11:
            configs.extend(
                [
                    BatchStreamConfig(
                        stream_name="ms_retention_time",
                        stratify_by="ms_run_group",
                        stratum_temperature=0.50,
                        examples_per_stratum_block=16,
                        batch_fraction=0.0625,
                        min_rows_per_step=16,
                    ),
                    BatchStreamConfig(
                        stream_name="ms_ion_mobility",
                        stratify_by="ms_run_group",
                        stratum_temperature=0.50,
                        examples_per_stratum_block=16,
                        batch_fraction=0.0625,
                        min_rows_per_step=16,
                    ),
                    BatchStreamConfig(
                        stream_name="paired_dia_vs_dda_ms",
                        stratify_by=None,
                        stratum_temperature=1.0,
                        examples_per_stratum_block=1,
                        batch_fraction=0.04,
                        min_rows_per_step=16,
                    ),
                ]
            )
        return cls(streams=tuple(configs))

    def compute_step_counts(
        self,
        batch_size: int,
        *,
        available_streams: Mapping[str, int] | None = None,
        total_steps: int | None = None,
    ) -> dict[str, int]:
        """Compute exact per-step draw counts scaled cleanly with ``batch_size``."""
        bs = max(1, int(batch_size))
        steps_i = int(total_steps) if (total_steps is not None and int(total_steps) > 0) else None
        out: dict[str, int] = {}
        for cfg in self.streams:
            avail = (
                None
                if available_streams is None
                else int(available_streams.get(cfg.stream_name, 0))
            )
            if avail is not None and avail <= 0:
                out[cfg.stream_name] = 0
                continue
            if cfg.batch_fraction <= 0.0 and cfg.min_rows_per_step <= 0:
                out[cfg.stream_name] = 0
                continue
            raw_n = int(round(bs * float(cfg.batch_fraction)))
            n_draw = max(int(cfg.min_rows_per_step), raw_n)
            if cfg.batch_fraction > 0.0 and n_draw == 0:
                n_draw = 1
            if avail is not None:
                n_draw = min(n_draw, avail)
                if steps_i is not None and cfg.max_target_epochs is not None:
                    cap_float = float(avail) * float(cfg.max_target_epochs) / float(steps_i)
                    max_per_step = max(1, int(math.floor(cap_float)))
                    n_draw = min(n_draw, max_per_step)
            out[cfg.stream_name] = n_draw
        return out

    def project_epoch_coverage(
        self,
        pool_sizes: Mapping[str, int],
        *,
        batch_size: int,
        total_steps: int,
        over_epoch_warn_threshold: float = 30.0,
    ) -> list[dict[str, Any]]:
        """Project exact per-stream epochs across ``total_steps`` at Step 0 (#226)."""
        counts = self.compute_step_counts(
            batch_size, available_streams=pool_sizes, total_steps=total_steps
        )
        rows: list[dict[str, Any]] = []
        steps_i = max(1, int(total_steps))
        for cfg in self.streams:
            n_pool = int(pool_sizes.get(cfg.stream_name, 0))
            per_step = int(counts.get(cfg.stream_name, 0))
            total_draws = per_step * steps_i
            epochs = (float(total_draws) / float(n_pool)) if n_pool > 0 else 0.0
            status = "ok"
            if n_pool <= 0 or per_step <= 0:
                status = "inactive"
            elif epochs < 1.0:
                status = "under_1_epoch"
            elif epochs > float(over_epoch_warn_threshold):
                status = "high_repeat_warning"
            rows.append(
                {
                    "stream_name": cfg.stream_name,
                    "pool_rows": n_pool,
                    "draws_per_step": per_step,
                    "projected_total_draws": total_draws,
                    "projected_epochs": round(epochs, 2),
                    "stratify_by": cfg.stratify_by,
                    "stratum_temperature": cfg.stratum_temperature,
                    "status": status,
                }
            )
        return rows

    def format_projected_epoch_table(
        self,
        pool_sizes: Mapping[str, int],
        *,
        batch_size: int,
        total_steps: int,
        over_epoch_warn_threshold: float = 30.0,
    ) -> str:
        """Render a concise Step-0 projected epoch table for logs & summaries."""
        proj = self.project_epoch_coverage(
            pool_sizes,
            batch_size=batch_size,
            total_steps=total_steps,
            over_epoch_warn_threshold=over_epoch_warn_threshold,
        )
        lines = [
            f"[BatchRecipe] Projected epoch coverage (bs={batch_size}, steps={total_steps}):",
            (
                f"  {'stream_name':32s} {'pool_rows':>10s} {'per_step':>8s} "
                f"{'epochs':>8s} {'temp':>5s} {'status':>20s}"
            ),
        ]
        for r in proj:
            if r["pool_rows"] == 0 and r["draws_per_step"] == 0:
                continue
            lines.append(
                f"  {str(r['stream_name']):32s} {int(r['pool_rows']):10,d} "
                f"{int(r['draws_per_step']):8d} {float(r['projected_epochs']):8.2f} "
                f"{float(r['stratum_temperature']):5.2f} {str(r['status']):>20s}"
            )
        return "\n".join(lines)


def build_stratified_cyclic_pool_from_arrow(
    pool: Any,
    *,
    stream_name: str,
    key_fn: Any = None,
    col_names: Sequence[str] | None = None,
    stratum_temperature: float = 0.70,
    examples_per_stratum_block: int = 1,
    cyclic_without_replacement: bool = True,
    min_bucket_size: int = 1,
    seed: int = 42,
) -> StratifiedCyclicPool[Any]:
    """Build a zero-RAM ``StratifiedCyclicPool`` directly from an ``ArrowObservationPool``."""
    if col_names is not None:
        strata = pool.group_views_by_columns(col_names, min_bucket_size=min_bucket_size)
    elif key_fn is not None:
        strata = pool.group_views_by_key(key_fn, min_bucket_size=min_bucket_size)
    else:
        strata = [pool] if len(pool) > 0 else []
    return StratifiedCyclicPool(
        strata,
        stream_name=stream_name,
        stratum_temperature=stratum_temperature,
        examples_per_stratum_block=examples_per_stratum_block,
        cyclic_without_replacement=cyclic_without_replacement,
        seed=seed,
    )


def summarize_stream_telemetry(
    pools: Mapping[str, StratifiedCyclicPool[Any] | Any],
) -> dict[str, dict[str, float | int | str]]:
    """Collect ``coverage_telemetry()`` from every active stream/pair pool."""
    out: dict[str, dict[str, float | int | str]] = {}
    for name, p in pools.items():
        if p is None:
            continue
        fn = getattr(p, "coverage_telemetry", None)
        if callable(fn):
            out[name] = dict(fn())
    return out


__all__ = [
    "CANONICAL_STREAM_NAMES",
    "FORBIDDEN_ENDOGENOUS_STRATIFY_KEYS",
    "BatchRecipe",
    "BatchStreamConfig",
    "StratifiedCyclicPool",
    "build_stratified_cyclic_pool_from_arrow",
    "summarize_stream_telemetry",
]
