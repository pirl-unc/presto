"""The handoff between CPU prefetch, a single optimizer update and checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from ..models.execution_policy import TrainingExecutionPlan, is_out_of_memory
from .helpers import AdaptiveMicrobatchController
from .step import GradientOverflow, IncompleteUpdate

if TYPE_CHECKING:
    from ..data.indirect_assay_pairs import IndirectAssayBatch
    from ..data.modular import Observation
    from ..data.ms_intensity_pairs import IndirectMSIntensityBatch
    from ..data.tensor_batch import CollatedV8Batch
    from .allele_swap import AlleleSwapGroup
    from .shared_bank_negatives import CollatedSharedBankDecoys


@dataclass(frozen=True)
class StepSnapshot:
    """CPU state at the end of the consumed step, before prefetch advances."""

    rng: Mapping[str, Any]
    samplers: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class PreparedStep:
    step: int
    snapshot: StepSnapshot
    rows: list[Observation]
    collated_batch: CollatedV8Batch | None
    shared_bank_batch: CollatedSharedBankDecoys | None
    allele_swap_groups: Sequence[AlleleSwapGroup]
    hard_groups: Sequence[tuple[str, list[Observation]]]
    hard_mine_parents: Sequence[Observation]
    hard_cache_parents: Sequence[Observation]
    eff_k_hard: int
    apc_contrast_rows: Sequence[Observation]
    apc_cswap_collated: CollatedV8Batch | None
    neg_focal_gamma: float
    dia_dda_pairs: Sequence[tuple[Any, ...]]
    nested_sister_pairs: Sequence[tuple[Observation, Observation]]
    quant_allele_diff_pairs: Sequence[tuple[Observation, Observation]]
    indirect_ms_batch: IndirectMSIntensityBatch | None
    indirect_assay_batch: IndirectAssayBatch | None
    fast_peptide_ms_rows: Sequence[Observation]
    fast_peptide_ms_collated: CollatedV8Batch | None
    aux_weight_mult: float
    fast_ms_raw_n: int
    fast_ms_aug_added: int


def run_with_backoff(
    update: Callable[[int, TrainingExecutionPlan], dict[str, float]],
    *,
    step: int,
    batch_rows: int,
    controller: AdaptiveMicrobatchController,
    plan: TrainingExecutionPlan,
    optimizer: torch.optim.Optimizer,
) -> dict[str, float]:
    """Retry the same prepared inputs. Only completed updates reach the caller."""
    hardware = plan.hardware
    attempts = 6
    for attempt in range(attempts):
        if hardware.device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(hardware.device_index)
        cap = controller.micro_cap
        level = controller.oom_backoff_level
        execution = plan.backoff_for_oom(level) if level else plan
        skip_budget = controller.sb_skip_ckpt_budget
        execution = execution.with_sb_skip_ckpt_budget(skip_budget)
        try:
            return update(cap, execution)
        except GradientOverflow as exc:
            if attempt + 1 == attempts:
                raise
            print(f"[v6] FP16 overflow at step={step}. {exc}. Retrying batch.", flush=True)
            continue
        except RuntimeError as exc:
            if (
                isinstance(exc, IncompleteUpdate)
                or not is_out_of_memory(exc)
                or attempt + 1 == attempts
            ):
                raise
            new_cap = controller.on_oom(batch_rows=batch_rows, in_warmup=step <= 20)
            next_level = controller.oom_backoff_level
            if (
                min(new_cap, batch_rows) == min(cap, batch_rows)
                and level == next_level
                and controller.sb_skip_ckpt_budget == skip_budget
            ):
                raise
        # Release the failed traceback before recycling CUDA memory.
        optimizer.zero_grad(set_to_none=True)
        if hardware.device_type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[v6] OOM at step={step} micro_cap={cap}->{new_cap} "
            f"backoff={level}->{next_level} (oom_count={controller.oom_count})",
            flush=True,
        )
    raise RuntimeError(f"Exhausted all training retries at step {step}")
