"""Physics-matched statistical supervision & training engine for ``PrestoV8``.

Modular implementation split across:
  - ``presto.training.v8_losses``    : Tobit/interval NLL, batch plan, atomic chunk loss, fast MS
  - ``presto.training.v8_contrasts`` : APC, binding, coreceptor, TCR, enzyme, DIA/DDA & evals
  - ``presto.training.v8_optimizer`` : AdamW / Muon+AdamW param groups, LR schedule, grad norms
  - ``presto.training.v8_step``      : ``train_step_v8`` and progressive stage helpers
"""

from __future__ import annotations

from .v8_contrasts import (
    _compute_v8_fused_binding_contrasts as _compute_v8_fused_binding_contrasts,
    _prepare_apc_contrast_pairs as _prepare_apc_contrast_pairs,
    _prepare_coreceptor_swap_rows as _prepare_coreceptor_swap_rows,
    _score_allele_swap_kd as _score_allele_swap_kd,
    _score_apc_contrast_from_batch as _score_apc_contrast_from_batch,
    _score_coreceptor_swap_from_batch as _score_coreceptor_swap_from_batch,
    _score_nested_consistency_kd as _score_nested_consistency_kd,
    _score_quant_allele_diff_kd as _score_quant_allele_diff_kd,
    compute_v8_allele_swap_loss as compute_v8_allele_swap_loss,
    compute_v8_apc_contrast_loss as compute_v8_apc_contrast_loss,
    compute_v8_coreceptor_swap_loss as compute_v8_coreceptor_swap_loss,
    compute_v8_dia_dda_contrast_loss as compute_v8_dia_dda_contrast_loss,
    compute_v8_enzyme_contrast_loss as compute_v8_enzyme_contrast_loss,
    compute_v8_nested_consistency_loss as compute_v8_nested_consistency_loss,
    compute_v8_quant_allele_diff_loss as compute_v8_quant_allele_diff_loss,
    compute_v8_tcr_infonce_loss as compute_v8_tcr_infonce_loss,
    evaluate_v8_apc_contrast_suite as evaluate_v8_apc_contrast_suite,
    evaluate_v8_cysteine_debiasing_gate as evaluate_v8_cysteine_debiasing_gate,
    evaluate_v8_structural_registers as evaluate_v8_structural_registers,
)
from .v8_losses import (
    UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY as UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY,
    _V8BatchPlan as _V8BatchPlan,
    _build_v8_plan as _build_v8_plan,
    _compute_shared_bank_elution_terms as _compute_shared_bank_elution_terms,
    _compute_v8_chunk as _compute_v8_chunk,
    _implied_lod_margin_terms as _implied_lod_margin_terms,
    _pack_v8_atomic_microbatches as _pack_v8_atomic_microbatches,
    _row_precision_weight as _row_precision_weight,
    _within_study_pearson_terms as _within_study_pearson_terms,
    _yeast_arm_group_key as _yeast_arm_group_key,
    _yeast_xal_group_key as _yeast_xal_group_key,
    compute_v8_fast_peptide_ms_loss as compute_v8_fast_peptide_ms_loss,
    heteroscedastic_tobit_loss as heteroscedastic_tobit_loss,
)
from .v8_optimizer import (
    CompositeMuonAdamW as CompositeMuonAdamW,
    _classify_v8_param as _classify_v8_param,
    build_v8_muon_adamw_param_groups as build_v8_muon_adamw_param_groups,
    build_v8_optimizer as build_v8_optimizer,
    build_v8_param_groups as build_v8_param_groups,
    compute_v8_lr as compute_v8_lr,
    v8_stage_grad_norms as v8_stage_grad_norms,
)
from .v8_step import (
    StageAnchorRegularizer as StageAnchorRegularizer,
    backward_v8_loss as backward_v8_loss,
    compute_v8_mhc_pretrain_loss as compute_v8_mhc_pretrain_loss,
    resolve_v8_progressive_stage as resolve_v8_progressive_stage,
    train_step_v8 as train_step_v8,
)

__all__ = [
    "CompositeMuonAdamW",
    "StageAnchorRegularizer",
    "UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY",
    "backward_v8_loss",
    "build_v8_muon_adamw_param_groups",
    "build_v8_optimizer",
    "build_v8_param_groups",
    "compute_v8_allele_swap_loss",
    "compute_v8_apc_contrast_loss",
    "compute_v8_coreceptor_swap_loss",
    "compute_v8_dia_dda_contrast_loss",
    "compute_v8_enzyme_contrast_loss",
    "compute_v8_fast_peptide_ms_loss",
    "compute_v8_lr",
    "compute_v8_mhc_pretrain_loss",
    "compute_v8_nested_consistency_loss",
    "compute_v8_quant_allele_diff_loss",
    "compute_v8_tcr_infonce_loss",
    "evaluate_v8_apc_contrast_suite",
    "evaluate_v8_cysteine_debiasing_gate",
    "evaluate_v8_structural_registers",
    "heteroscedastic_tobit_loss",
    "resolve_v8_progressive_stage",
    "train_step_v8",
    "v8_stage_grad_norms",
]
