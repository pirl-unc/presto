"""Composition-resilient synthetic negative layering for modular Presto training.

Implements the empirically selected ``cosine_decay`` schedule from
``experiments/2026-12-01_1420_antigravity_synthetic-negative-layering-ablation``:

- High early floor (``hi = avg_fraction / 0.70`` for the first 25% of steps)
  followed by smooth cosine decay to ``lo = 0.20 * hi`` over the remaining 75%
  of steps, preserving exact mean ``avg_fraction`` while allowing the late low-LR
  phase to recalibrate cleanly on real measurements.
- Intentionally avoids fine per-assay magic quotas: allocates each step's
  synthetic budget evenly across whichever of the three core families
  (non-MS binding negatives, cross-class MHC swaps, and vocabulary-gated
  biological KO/OE counterfactuals with Tier-3 sparing) are applicable to the
  current real batch.
"""

from __future__ import annotations

from collections import Counter
import math
import random
import threading
from typing import Iterable, Sequence

from ..data.binding_negatives import BindingNegativeConfig, generate_binding_negatives
from ..data.biological_prior_negatives import (
    CrossClassSwapConfig,
    collect_mhc_pools_by_class,
    generate_apc_perturbation_counterfactuals,
    generate_cross_class_mhc_swaps,
)
from ..data.modular import MHCInput, Observation

SYNTHETIC_SCHEDULES: tuple[str, ...] = ("cosine_decay", "constant")

_BINDING_ENDPOINTS = frozenset(
    {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"}
)


def scheduled_synthetic_fraction(
    step: int,
    total_steps: int,
    avg_fraction: float,
    schedule: str = "cosine_decay",
) -> float:
    """Return active synthetic-to-real batch ratio for ``step`` in ``[0, total_steps)``."""
    frac = float(avg_fraction)
    if frac <= 0.0:
        return 0.0
    if schedule == "constant":
        return frac
    if schedule == "cosine_decay":
        # Mean over [0, 1]: 0.25*hi + 0.75*0.5*(hi + 0.20*hi) = 0.70*hi == avg_fraction.
        hi = frac / 0.70
        lo = hi * 0.20
        progress = min(1.0, max(0.0, step / max(1, int(total_steps))))
        if progress < 0.25:
            return hi
        t = (progress - 0.25) / 0.75
        return lo + 0.5 * (hi - lo) * (1.0 + math.cos(math.pi * t))
    raise ValueError(
        f"unsupported synthetic negative schedule {schedule!r}; expected one of "
        f"{SYNTHETIC_SCHEDULES}"
    )


class SyntheticNegativeLayerer:
    """Self-adapting per-step synthetic negative generator for ``modular_run``."""

    def __init__(
        self,
        train_rows: Iterable[Observation] = (),
        *,
        mhc_catalog: Iterable[MHCInput] | None = None,
        supported_interventions: Sequence[str] = (),
        avg_fraction: float = 0.15,
        schedule: str = "cosine_decay",
        include_tier2_ko: bool = True,
        include_invariance: bool = True,
        seed: int = 42,
    ) -> None:
        if schedule not in SYNTHETIC_SCHEDULES:
            raise ValueError(
                f"unsupported synthetic negative schedule {schedule!r}; expected one of "
                f"{SYNTHETIC_SCHEDULES}"
            )
        self.avg_fraction = float(avg_fraction)
        self.schedule = str(schedule)
        self.include_tier2_ko = bool(include_tier2_ko)
        self.include_invariance = bool(include_invariance)
        self.seed = int(seed)
        self.supported_interventions = tuple(supported_interventions)
        if mhc_catalog is not None:
            pools: dict[str, list[MHCInput]] = {"I": [], "II": []}
            seen: set[tuple[str, str, str]] = set()
            for m in mhc_catalog:
                cls_k = str(m.class_override or m.mhc_class or "").upper()
                if cls_k not in ("I", "II") or not m.groove1 or not m.groove2:
                    continue
                key = (cls_k, m.groove1, m.groove2)
                if key not in seen:
                    seen.add(key)
                    pools[cls_k].append(m)
            self.mhc_pools = pools
        else:
            self.mhc_pools = collect_mhc_pools_by_class(list(train_rows))
        self.counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()

    def augment_batch(
        self,
        real_rows: Sequence[Observation],
        *,
        step: int,
        total_steps: int,
        rng: random.Random,
    ) -> tuple[list[Observation], Counter[str]]:
        """Return ``[*real_rows, *synth_rows]`` and per-kind counts for this step."""
        step_counts: Counter[str] = Counter()
        if not real_rows or self.avg_fraction <= 0.0:
            return list(real_rows), step_counts

        active_frac = scheduled_synthetic_fraction(
            step, total_steps, self.avg_fraction, self.schedule
        )
        n_budget = int(round(len(real_rows) * active_frac))
        if n_budget <= 0:
            return list(real_rows), step_counts

        binding_rows = [r for r in real_rows if r.endpoint in _BINDING_ENDPOINTS]
        has_both_classes = bool(self.mhc_pools.get("I")) and bool(self.mhc_pools.get("II"))
        has_ko_vocab = bool(self.supported_interventions)

        families: list[str] = []
        if binding_rows:
            families.append("binding")
        if has_both_classes:
            families.append("cross_class_swap")
        if has_ko_vocab:
            families.append("ko_prior")
        if not families:
            return list(real_rows), step_counts

        # Even split across whichever families apply to the current real batch.
        base_quota = n_budget // len(families)
        rem = n_budget - base_quota * len(families)
        quotas = {fam: base_quota + (1 if idx < rem else 0) for idx, fam in enumerate(families)}

        synth_rows: list[Observation] = []

        if quotas.get("binding", 0) > 0:
            q_bind = quotas["binding"]
            b_rand, _ = generate_binding_negatives(
                binding_rows,
                config=BindingNegativeConfig(
                    proteome_random_per_pos=0.0,
                    uniform_random_per_pos=1.0,
                    pocket_scrambled_per_strong_binder=0.0,
                    distant_mhc_per_strong_binder=0.0,
                    match_training_aa_distribution=True,
                    seed=self.seed + 101,
                ),
                epoch=step,
            )
            b_scram, _ = generate_binding_negatives(
                binding_rows,
                config=BindingNegativeConfig(
                    proteome_random_per_pos=0.0,
                    uniform_random_per_pos=0.0,
                    pocket_scrambled_per_strong_binder=1.0,
                    distant_mhc_per_strong_binder=0.0,
                    pocket_scramble_mode="empirical_column",
                    seed=self.seed + 202,
                ),
                epoch=step,
            )
            rng.shuffle(b_rand)
            rng.shuffle(b_scram)
            n_scram = min(len(b_scram), q_bind // 2)
            n_rand = min(len(b_rand), q_bind - n_scram)
            chosen_bind = b_rand[:n_rand] + b_scram[:n_scram]
            synth_rows.extend(chosen_bind)
            step_counts["binding_random"] += n_rand
            step_counts["binding_pocket_scrambled"] += n_scram

        if quotas.get("cross_class_swap", 0) > 0:
            q_xcls = quotas["cross_class_swap"]
            x_rows, _ = generate_cross_class_mhc_swaps(
                real_rows,
                rng,
                mhc_pool_by_class=self.mhc_pools,
                config=CrossClassSwapConfig(swaps_per_positive=1),
                epoch=step,
            )
            rng.shuffle(x_rows)
            chosen_x = x_rows[:q_xcls]
            synth_rows.extend(chosen_x)
            step_counts["cross_class_mhc_swap"] += len(chosen_x)

        if quotas.get("ko_prior", 0) > 0:
            q_ko = quotas["ko_prior"]
            ko_rows, _ = generate_apc_perturbation_counterfactuals(
                real_rows,
                rng,
                include_conditional=self.include_tier2_ko,
                include_invariance=self.include_invariance,
                allowed_interventions=self.supported_interventions,
                epoch=step,
            )
            rng.shuffle(ko_rows)
            chosen_ko = ko_rows[:q_ko]
            synth_rows.extend(chosen_ko)
            for row in chosen_ko:
                kind = str(row.provenance.get("negative_prior", "ko_prior"))
                step_counts[f"ko:{kind}"] += 1

        if step_counts:
            with self._counts_lock:
                self.counts.update(step_counts)
        return [*real_rows, *synth_rows], step_counts
