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

from presto.data import sampler_state as snapshot

_T = TypeVar("_T")


def curriculum_counts(
    n_short: int,
    n_long: int,
    requested: int,
    *,
    step: int,
    warmup_steps: int,
    start_short_frac: float = 0.65,
) -> tuple[int, int]:
    """Interpolate from the warmup quota to the actual pool proportions."""
    if requested <= 0 or n_short + n_long == 0:
        return 0, 0
    if n_short == 0 or n_long == 0:
        return (requested, 0) if n_short else (0, requested)
    progress = min(1.0, max(0, step) / max(1, warmup_steps))
    fraction = start_short_frac * (1.0 - progress) + n_short / (n_short + n_long) * progress
    short = max(0, min(requested, round(requested * fraction)))
    return short, requested - short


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
        "mapp_proteasome_ms",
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
        self._seen_masks: list[np.ndarray | None] = [None] * len(self._strata)
        self._seen_unique_counts: list[int] = [0] * len(self._strata)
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
            if self._seen_unique_counts[si] < n:
                mask = self._seen_masks[si]
                if mask is None:
                    mask = np.zeros(n, dtype=np.bool_)
                    self._seen_masks[si] = mask
                uniq_idx = np.unique(out_idx)
                newly_seen = int(np.count_nonzero(~mask[uniq_idx]))
                if newly_seen > 0:
                    mask[uniq_idx] = True
                    self._seen_unique_counts[si] += newly_seen
                    if self._seen_unique_counts[si] >= n:
                        self._seen_masks[si] = None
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

    def state_dict(self) -> dict[str, Any]:
        """Capture exact stratum decks, cursors, and RNG state for resumption (#310)."""
        return {
            "stream_name": self.stream_name,
            "stratum_sizes": list(self._stratum_sizes),
            "cyclic_without_replacement": bool(self.cyclic_without_replacement),
            "np_rng_state": self._np_rng.bit_generator.state,
            "perms": [None if p is None else p.copy() for p in self._perms],
            "cursors": list(self._cursors),
            "stratum_draws": list(self._stratum_draws),
            "seen_masks": [None if m is None else m.copy() for m in self._seen_masks],
            "seen_unique_counts": list(self._seen_unique_counts),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore exact stratum decks, cursors, and RNG state, failing fast on mismatch (#310)."""
        sizes = self._stratum_sizes
        if [snapshot.count(x) for x in snapshot.vector(state, "stratum_sizes", len(sizes))] != list(
            sizes
        ):
            raise ValueError(
                f"StratifiedCyclicPool({self.stream_name!r}) stratum size mismatch on resume"
            )
        cyclic = self.cyclic_without_replacement
        if (
            state.get("stream_name") != self.stream_name
            or state.get("cyclic_without_replacement") is not cyclic
        ):
            raise ValueError("Sampler stream name or cyclic mode mismatch")
        rng = snapshot.generator(state)
        draws, unique, masks = snapshot.coverage(state, sizes, cyclic, "stratum_draws")
        cursors = [snapshot.count(x) for x in snapshot.vector(state, "cursors", len(sizes))]
        perms = snapshot.vector(state, "perms", len(sizes))
        for i, n in enumerate(sizes):
            if cyclic and draws[i]:
                perms[i] = snapshot.permutation(perms[i], n, cursors[i], draws[i])
            elif perms[i] is not None or cursors[i]:
                raise ValueError("Unexpected sampler permutation or cursor")
        self._np_rng, self._perms, self._cursors = rng, perms, cursors
        self._stratum_draws, self._seen_unique_counts, self._seen_masks = draws, unique, masks

    def coverage_telemetry(self) -> dict[str, float | int | str]:
        """Return exact per-stratum epoch exposure and distinct unique coverage telemetry."""
        total_draws = int(sum(self._stratum_draws))
        if self._total_rows <= 0 or not self._strata:
            return {
                "stream_name": self.stream_name,
                "total_rows": 0,
                "num_strata": 0,
                "total_draws": 0,
                "unique_rows_seen": 0,
                "overall_epochs": 0.0,
                "unique_coverage_pct": 0.0,
                "min_stratum_epochs": 0.0,
                "median_stratum_epochs": 0.0,
                "max_stratum_epochs": 0.0,
            }
        epochs = [
            float(d) / float(n)
            for d, n in zip(self._stratum_draws, self._stratum_sizes, strict=True)
            if n > 0
        ]
        if self.cyclic_without_replacement:
            unique_seen = sum(
                min(d, n) for d, n in zip(self._stratum_draws, self._stratum_sizes, strict=True)
            )
        else:
            unique_seen = sum(self._seen_unique_counts)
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
            "unique_rows_seen": int(unique_seen),
            "overall_epochs": round(float(total_draws) / float(self._total_rows), 4),
            "unique_coverage_pct": round(100.0 * float(unique_seen) / float(self._total_rows), 2),
            "min_stratum_epochs": round(min(epochs_sorted), 4),
            "median_stratum_epochs": round(median_ep, 4),
            "max_stratum_epochs": round(max(epochs_sorted), 4),
        }


def scheduled_draws_for_step(total_budget: int, total_steps: int, step: int) -> int:
    """Distribute ``total_budget`` draws across ``total_steps`` 1-indexed steps exactly.

    Guarantees ``sum(scheduled_draws_for_step(B, T, s) for s in range(1, T + 1)) == B``
    and keeps every per-step draw within ``{B // T, ceil(B / T)}``:
      - ``B <= 0`` or ``step > T``: ``0``
      - Exact multiple (``B % T == 0``): ``B // T`` on every step
      - Sub-one rate (``0 < B < T``): front-loaded integer Bresenham so step 1 draws ``1``
        and exactly ``B`` evenly spaced steps draw ``1`` (the other ``T - B`` draw ``0``)
      - Fractional rate ``> 1`` (``B > T``): floor integer Bresenham so step 1 draws ``B // T``
        and exactly ``B % T`` evenly spaced steps draw ``B // T + 1``
    """
    steps_i = int(total_steps)
    step_i = int(step)
    budget_i = int(total_budget)
    if steps_i <= 0:
        raise ValueError(f"total_steps must be >= 1, got {total_steps!r}")
    if step_i < 1:
        raise ValueError(f"step must be >= 1, got {step!r}")
    if budget_i <= 0 or step_i > steps_i:
        return 0
    q, r = divmod(budget_i, steps_i)
    if r == 0:
        return q
    if q == 0:
        cum_cur = (step_i * budget_i + steps_i - 1) // steps_i
        cum_prev = ((step_i - 1) * budget_i + steps_i - 1) // steps_i if step_i > 1 else 0
        return cum_cur - cum_prev
    cum_cur = (step_i * budget_i) // steps_i
    cum_prev = ((step_i - 1) * budget_i) // steps_i
    return cum_cur - cum_prev


@dataclass(frozen=True)
class StreamBudgetPlan:
    """Resolved run-wide draw budget and explicit-minimum conflict diagnostics for one stream."""

    stream_name: str
    pool_rows: int | None
    desired_per_step: int
    eligible_steps: int | None
    total_budget: int | None
    max_total_draws: int | None
    min_rows_per_step: int
    min_conflict: bool = False
    conflict_reason: str | None = None
    override_applied: bool = False

    def draws_at(self, step: int) -> int:
        """Resolve this plan at a one-based eligible step."""
        if self.total_budget is not None and self.eligible_steps:
            return scheduled_draws_for_step(self.total_budget, self.eligible_steps, step)
        return self.desired_per_step


PRIMARY_STREAMS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class BatchRecipe:
    """Declarative multi-stream batch allocation and Step-0 epoch coverage projector."""

    streams: tuple[BatchStreamConfig, ...]
    primary_streams: tuple[str, ...] = PRIMARY_STREAMS

    def __post_init__(self) -> None:
        if len(set(self.primary_streams)) != len(self.primary_streams) or not set(
            self.primary_streams
        ).issubset(PRIMARY_STREAMS):
            raise ValueError("primary_streams must contain distinct primary stream names")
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
                max_target_epochs=5.0,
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
                max_target_epochs=5.0,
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
                max_target_epochs=5.0,
            ),
            BatchStreamConfig(
                stream_name="class1_tcell_response",
                stratify_by="tcell_assay_family",
                stratum_temperature=0.70,
                examples_per_stratum_block=1,
                batch_fraction=tc1_f,
                max_target_epochs=4.0,
            ),
            BatchStreamConfig(
                stream_name="class2_tcell_response",
                stratify_by="tcell_assay_family",
                stratum_temperature=0.70,
                examples_per_stratum_block=1,
                batch_fraction=tc2_f,
                max_target_epochs=4.0,
            ),
            BatchStreamConfig(
                stream_name="paired_tcr_recognition",
                stratify_by=None,
                stratum_temperature=1.0,
                examples_per_stratum_block=1,
                batch_fraction=16.0 / 512.0,
                min_rows_per_step=16,
                max_target_epochs=6.0,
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
                min_rows_per_step=16,
            ),
            BatchStreamConfig(
                stream_name="apc_perturbation_contrasts",
                stratify_by=("mhc_class", "dataset_id", "perturbation_target"),
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=32.0 / 512.0,
                min_rows_per_step=32,
            ),
            BatchStreamConfig(
                stream_name="pdb_crystal_registers",
                stratify_by=None,
                stratum_temperature=1.0,
                examples_per_stratum_block=1,
                batch_fraction=0.0,
                min_rows_per_step=16,
                max_target_epochs=25.0,
            ),
            BatchStreamConfig(
                stream_name="class2_nested_set_pairs",
                stratify_by="mhc_allele",
                stratum_temperature=0.50,
                examples_per_stratum_block=1,
                batch_fraction=24.0 / 512.0,
                min_rows_per_step=24,
            ),
            BatchStreamConfig(
                stream_name="cross_allele_affinity_pairs",
                stratify_by="pair_difficulty",
                stratum_temperature=0.65,
                examples_per_stratum_block=1,
                batch_fraction=36.0 / 512.0,
                min_rows_per_step=36,
            ),
        ]
        if include_wave10:
            nk_base = 24 if protected_core_famo else 32
            qa_base = 16 if protected_core_famo else 24
            configs.extend(
                [
                    BatchStreamConfig(
                        stream_name="yeast_display_binding",
                        stratify_by=("source", "mhc_allele"),
                        stratum_temperature=0.50,
                        examples_per_stratum_block=1,
                        batch_fraction=72.0 / 512.0,
                        min_rows_per_step=72,
                    ),
                    BatchStreamConfig(
                        stream_name="nk_receptor_binding",
                        stratify_by=("source", "endpoint"),
                        stratum_temperature=0.50,
                        examples_per_stratum_block=1,
                        batch_fraction=float(nk_base) / 512.0,
                        min_rows_per_step=nk_base,
                        max_target_epochs=5.0,
                    ),
                    BatchStreamConfig(
                        stream_name="quantitative_ms_abundance",
                        stratify_by="ms_run_group",
                        stratum_temperature=0.50,
                        examples_per_stratum_block=16,
                        batch_fraction=float(qa_base) / 512.0,
                        min_rows_per_step=qa_base,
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
                        batch_fraction=32.0 / 512.0,
                        min_rows_per_step=32,
                    ),
                    BatchStreamConfig(
                        stream_name="ms_ion_mobility",
                        stratify_by="ms_run_group",
                        stratum_temperature=0.50,
                        examples_per_stratum_block=16,
                        batch_fraction=32.0 / 512.0,
                        min_rows_per_step=32,
                    ),
                    BatchStreamConfig(
                        stream_name="paired_dia_vs_dda_ms",
                        stratify_by=None,
                        stratum_temperature=1.0,
                        examples_per_stratum_block=1,
                        batch_fraction=64.0 / 512.0,
                        min_rows_per_step=64,
                    ),
                ]
            )
        return cls(streams=tuple(configs))

    def resolve_stream_budgets(
        self,
        batch_size: int,
        *,
        available_streams: Mapping[str, int] | None = None,
        total_steps: int | None = None,
        stream_overrides: Mapping[str, int] | None = None,
        eligible_steps_by_stream: Mapping[str, int] | None = None,
    ) -> dict[str, StreamBudgetPlan]:
        """Resolve exact run-wide draw budgets and explicit-minimum conflicts per stream."""
        bs = max(1, int(batch_size))
        default_steps = (
            int(total_steps) if (total_steps is not None and int(total_steps) > 0) else None
        )
        plans: dict[str, StreamBudgetPlan] = {}
        for cfg in self.streams:
            avail = (
                None
                if available_streams is None
                else max(0, int(available_streams.get(cfg.stream_name, 0)))
            )
            if eligible_steps_by_stream is not None and cfg.stream_name in eligible_steps_by_stream:
                elig_steps: int | None = max(0, int(eligible_steps_by_stream[cfg.stream_name]))
            else:
                elig_steps = default_steps

            override_applied = stream_overrides is not None and cfg.stream_name in stream_overrides
            if (
                (avail is not None and avail <= 0)
                or (elig_steps is not None and elig_steps <= 0)
                or (
                    cfg.stream_name in PRIMARY_STREAMS
                    and cfg.stream_name not in self.primary_streams
                )
            ):
                desired_per_step = 0
            elif override_applied:
                assert stream_overrides is not None
                desired_per_step = max(0, int(stream_overrides[cfg.stream_name]))
                if avail is not None:
                    desired_per_step = min(desired_per_step, avail)
            elif cfg.batch_fraction <= 0.0 and cfg.min_rows_per_step <= 0:
                desired_per_step = 0
            else:
                raw_n = int(round(bs * float(cfg.batch_fraction)))
                desired_per_step = max(int(cfg.min_rows_per_step), raw_n)
                if cfg.batch_fraction > 0.0 and desired_per_step == 0:
                    desired_per_step = 1
                if avail is not None:
                    desired_per_step = min(desired_per_step, avail)

            max_total_draws: int | None = None
            min_conflict = False
            conflict_reason: str | None = None
            if (
                avail is not None
                and avail > 0
                and elig_steps is not None
                and elig_steps > 0
                and cfg.max_target_epochs is not None
            ):
                max_total_draws = int(
                    math.floor(float(avail) * float(cfg.max_target_epochs) + 1e-12)
                )
                desired_total = desired_per_step * elig_steps
                eff_min = (
                    min(int(cfg.min_rows_per_step), avail)
                    if (desired_per_step > 0 and int(cfg.min_rows_per_step) > 0)
                    else 0
                )
                if eff_min > 0 and eff_min * elig_steps > max_total_draws:
                    min_conflict = True
                    conflict_reason = (
                        f"min_rows_per_step={eff_min} x {elig_steps} steps "
                        f"({eff_min * elig_steps} draws) exceeds "
                        f"max_target_epochs={cfg.max_target_epochs} budget "
                        f"({max_total_draws} draws for {avail} rows); enforcing cap"
                    )
                total_budget: int | None = min(desired_total, max_total_draws)
            else:
                total_budget = (desired_per_step * elig_steps) if elig_steps is not None else None

            plans[cfg.stream_name] = StreamBudgetPlan(
                stream_name=cfg.stream_name,
                pool_rows=avail,
                desired_per_step=desired_per_step,
                eligible_steps=elig_steps,
                total_budget=total_budget,
                max_total_draws=max_total_draws,
                min_rows_per_step=int(cfg.min_rows_per_step),
                min_conflict=min_conflict,
                conflict_reason=conflict_reason,
                override_applied=override_applied,
            )
        return plans

    def find_budget_conflicts(
        self,
        pool_sizes: Mapping[str, int],
        *,
        batch_size: int,
        total_steps: int,
        stream_overrides: Mapping[str, int] | None = None,
        eligible_steps_by_stream: Mapping[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Report all streams whose explicit ``min_rows_per_step`` exceeds ``max_target_epochs``."""
        plans = self.resolve_stream_budgets(
            batch_size,
            available_streams=pool_sizes,
            total_steps=total_steps,
            stream_overrides=stream_overrides,
            eligible_steps_by_stream=eligible_steps_by_stream,
        )
        return [
            {
                "stream_name": p.stream_name,
                "pool_rows": p.pool_rows,
                "min_rows_per_step": p.min_rows_per_step,
                "eligible_steps": p.eligible_steps,
                "max_total_draws": p.max_total_draws,
                "conflict_reason": p.conflict_reason,
            }
            for p in plans.values()
            if p.min_conflict
        ]

    def compute_step_counts(
        self,
        batch_size: int,
        *,
        available_streams: Mapping[str, int] | None = None,
        total_steps: int | None = None,
        step: int | None = None,
        stream_overrides: Mapping[str, int] | None = None,
        eligible_steps_by_stream: Mapping[str, int] | None = None,
    ) -> dict[str, int]:
        """Compute exact per-step draw counts enforcing run-wide ``max_target_epochs`` caps.

        When ``total_steps`` is provided, streams capped by ``max_target_epochs`` use exact
        integer Bresenham scheduling across 1-indexed ``step`` values (defaulting to step ``1``
        when ``step is None``), permitting zero-draw steps whenever the run-wide budget allows
        fewer than one row per step.
        """
        if step is not None and int(step) < 1:
            raise ValueError(f"step must be >= 1, got {step!r}")
        plans = self.resolve_stream_budgets(
            batch_size,
            available_streams=available_streams,
            total_steps=total_steps,
            stream_overrides=stream_overrides,
            eligible_steps_by_stream=eligible_steps_by_stream,
        )
        eff_step = 1 if step is None else int(step)
        return {name: plan.draws_at(eff_step) for name, plan in plans.items()}

    def project_epoch_coverage(
        self,
        pool_sizes: Mapping[str, int],
        *,
        batch_size: int,
        total_steps: int,
        over_epoch_warn_threshold: float = 30.0,
        stream_overrides: Mapping[str, int] | None = None,
        eligible_steps_by_stream: Mapping[str, int] | None = None,
        unprojectable_streams: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """Project exact per-stream epochs across ``total_steps`` at Step 0 (#226, #255, #256)."""
        steps_i = max(1, int(total_steps))
        plans = self.resolve_stream_budgets(
            batch_size,
            available_streams=pool_sizes,
            total_steps=steps_i,
            stream_overrides=stream_overrides,
            eligible_steps_by_stream=eligible_steps_by_stream,
        )
        rows: list[dict[str, Any]] = []
        for cfg in self.streams:
            plan = plans[cfg.stream_name]
            n_pool = int(pool_sizes.get(cfg.stream_name, 0))
            unproj_reason = (unprojectable_streams or {}).get(cfg.stream_name)
            projectable = unproj_reason is None
            total_draws = int(plan.total_budget or 0)
            per_step: int | float = (
                (total_draws // steps_i)
                if (total_draws % steps_i == 0)
                else round(float(total_draws) / float(steps_i), 4)
            )
            epochs = (float(total_draws) / float(n_pool)) if n_pool > 0 else 0.0
            status = "ok"
            if not projectable:
                status = "unprojectable"
            elif n_pool <= 0 or total_draws <= 0:
                status = "inactive"
            elif plan.min_conflict:
                status = "min_rows_cap_conflict"
            elif epochs < 1.0:
                status = "under_1_epoch"
            elif epochs > float(over_epoch_warn_threshold):
                status = "high_repeat_warning"
            rows.append(
                {
                    "stream_name": cfg.stream_name,
                    "pool_rows": n_pool,
                    "draws_per_step": None if not projectable else per_step,
                    "projected_total_draws": None if not projectable else total_draws,
                    "projected_epochs": None if not projectable else round(epochs, 2),
                    "stratify_by": cfg.stratify_by,
                    "stratum_temperature": cfg.stratum_temperature,
                    "status": status,
                    "projectable": projectable,
                    "unprojectable_reason": unproj_reason,
                    "min_rows_conflict": bool(plan.min_conflict),
                    "conflict_reason": plan.conflict_reason,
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
        stream_overrides: Mapping[str, int] | None = None,
        eligible_steps_by_stream: Mapping[str, int] | None = None,
        unprojectable_streams: Mapping[str, str] | None = None,
        projected_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Render a concise Step-0 projected epoch table for logs & summaries."""
        proj: Sequence[Mapping[str, Any]] = (
            projected_rows
            if projected_rows is not None
            else self.project_epoch_coverage(
                pool_sizes,
                batch_size=batch_size,
                total_steps=total_steps,
                over_epoch_warn_threshold=over_epoch_warn_threshold,
                stream_overrides=stream_overrides,
                eligible_steps_by_stream=eligible_steps_by_stream,
                unprojectable_streams=unprojectable_streams,
            )
        )
        lines = [
            f"[BatchRecipe] Projected epoch coverage (bs={batch_size}, steps={total_steps}):",
            (
                f"  {'stream_name':32s} {'pool_rows':>10s} {'per_step':>8s} "
                f"{'epochs':>8s} {'temp':>5s} {'status':>22s}"
            ),
        ]
        notes: list[str] = []
        for r in proj:
            n_pool = int(r["pool_rows"])
            dps = r["draws_per_step"]
            ep_val = r["projected_epochs"]
            if n_pool == 0 and (dps is None or float(dps) == 0.0):
                continue
            if dps is None:
                dps_str = f"{'n/a':>8s}"
            elif isinstance(dps, int):
                dps_str = f"{dps:8d}"
            else:
                dps_str = f"{float(dps):8.2f}"
            ep_str = f"{'n/a':>8s}" if ep_val is None else f"{float(ep_val):8.2f}"
            lines.append(
                f"  {str(r['stream_name']):32s} {n_pool:10,d} "
                f"{dps_str} {ep_str} "
                f"{float(r['stratum_temperature']):5.2f} {str(r['status']):>22s}"
            )
            if r.get("conflict_reason"):
                notes.append(f"  [conflict] {r['stream_name']}: {r['conflict_reason']}")
            if r.get("unprojectable_reason"):
                notes.append(f"  [unprojectable] {r['stream_name']}: {r['unprojectable_reason']}")
        lines.extend(notes)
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
    "StreamBudgetPlan",
    "build_stratified_cyclic_pool_from_arrow",
    "scheduled_draws_for_step",
    "summarize_stream_telemetry",
]
