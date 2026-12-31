"""Full multi-modal optimizer step (`train_step_v8`) and progressive stage helpers for PrestoV8."""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.ectodomain import ReceptorInput, resolve_receptor
from ..data.modular import Observation
from ..models.execution_policy import HardwareRuntimePlanner, TrainingExecutionPlan
from ..models.presto_v8 import PrestoV8
from .allele_swap import AlleleSwapGroup, flatten_allele_swap_pairs
from .famo import FAMOBalancer
from .teacher_distill import TeacherDistillRecord, compute_v8_teacher_distill_loss
from .v8_contrasts import (
    _compute_v8_fused_binding_contrasts,
    _prepare_apc_contrast_pairs,
    _prepare_coreceptor_swap_rows,
    _score_apc_contrast_from_batch,
    _score_coreceptor_swap_from_batch,
    _select_tcr_infonce_inputs,
    compute_v8_allele_swap_loss,
    compute_v8_dia_dda_contrast_loss,
    compute_v8_enzyme_contrast_loss,
    compute_v8_nested_consistency_loss,
    compute_v8_quant_allele_diff_loss,
    compute_v8_tcr_infonce_loss,
)
from .v8_losses import (
    _build_v8_plan,
    _compute_shared_bank_elution_terms,
    _compute_v8_chunk,
    _pack_v8_atomic_microbatches,
    _plan_family_weight,
    compute_v8_fast_peptide_ms_loss,
)
from .v8_optimizer import v8_stage_grad_norms


def compute_v8_mhc_pretrain_loss(
    model: PrestoV8,
    mhc_inputs: Sequence[Any],
    *,
    species_labels: Sequence[str | None] | None = None,
    class_labels: Sequence[str | None] | None = None,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Stage 1B MHC-only structural pretraining (strictly output-only auxiliary heads!).

    Trains the shared ``SequenceEncoder`` + 4-domain MHC projection on:
      1. ``mhc_class`` (I vs II) strictly as an OUTPUT from ``(g1, g2)`` (never an input!),
      2. ``mhc_species`` (vertebrate species vocabulary) from ``g1`` & ``g2``,
      3. ``mhc_pairing`` (real matched ``(g1, g2)`` vs cross-shuffled mismatched pairs),
      4. ``CD8`` vs ``CD4`` stalk docking (when Class I/II labels & stalks are available).
    """
    if not mhc_inputs or model.identity_heads is None:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    d = model.config.d_model

    seqs: list[str] = []
    cd8_rec = resolve_receptor("CD8")
    cd4_rec = resolve_receptor("CD4")
    for rr in (cd8_rec, cd4_rec):
        if rr.chain1:
            seqs.append(rr.chain1)
        if rr.chain2:
            seqs.append(rr.chain2)
    for m in mhc_inputs:
        seqs.extend((m.groove1, m.groove2))
        if m.stalk1:
            seqs.append(m.stalk1)
        if m.stalk2:
            seqs.append(m.stalk2)
    enc_pooled, _ = model._encode_all((), aux_seqs=seqs)

    g1 = torch.stack([enc_pooled[m.groove1] for m in mhc_inputs], dim=0)
    g2 = torch.stack([enc_pooled[m.groove2] for m in mhc_inputs], dim=0)
    g_cat = torch.cat([g1, g2], dim=-1)
    n = len(mhc_inputs)
    parts: list[torch.Tensor] = []
    met: dict[str, float] = {}

    # 1. Output-only MHC class (I=0, II=1)
    cls_idx: list[int] = []
    cls_y: list[int] = []
    for i, m in enumerate(mhc_inputs):
        cl = (
            class_labels[i]
            if (class_labels is not None and class_labels[i] is not None)
            else (m.class_override or m.mhc_class)
        )
        if cl in ("I", "II"):
            cls_idx.append(i)
            cls_y.append(0 if cl == "I" else 1)
    if cls_idx and "mhc_class" in model.identity_heads:
        ii = torch.tensor(cls_idx, dtype=torch.long, device=dev)
        y_c = torch.tensor(cls_y, dtype=torch.long, device=dev)
        l_cls = F.cross_entropy(model.identity_heads["mhc_class"](g_cat.index_select(0, ii)), y_c)
        parts.append(l_cls)
        met["loss_stage1b_mhc_class"] = float(l_cls.detach().item())

    # 2. Output-only MHC species (accept both Latin binomials and canonical common names!)
    sp_vocab = {s.lower(): idx for idx, s in enumerate(model.config.species_vocab)}
    _sp_common_aliases = {
        "human": "homo sapiens",
        "mouse": "mus musculus",
        "macaque": "macaca mulatta",
        "rhesus": "macaca mulatta",
        "cattle": "bos taurus",
        "bovine": "bos taurus",
        "cow": "bos taurus",
        "pig": "sus scrofa",
        "swine": "sus scrofa",
        "chicken": "gallus gallus",
        "dog": "canis lupus familiaris",
        "canine": "canis lupus familiaris",
    }
    other_idx = sp_vocab.get("other", len(model.config.species_vocab) - 1)
    sp_idx: list[int] = []
    sp_y: list[int] = []
    for i, m in enumerate(mhc_inputs):
        sp = (
            species_labels[i]
            if (species_labels is not None and species_labels[i] is not None)
            else (m.species1 or m.species2)
        )
        if sp:
            sp_idx.append(i)
            sp_key = str(sp).strip().lower()
            sp_canon = _sp_common_aliases.get(sp_key, sp_key)
            sp_y.append(sp_vocab.get(sp_canon, other_idx))
    if sp_idx and "mhc_species" in model.identity_heads:
        ii = torch.tensor(sp_idx, dtype=torch.long, device=dev)
        y_s = torch.tensor(sp_y, dtype=torch.long, device=dev)
        logits_s = 0.5 * (
            model.identity_heads["mhc_species"](g1.index_select(0, ii))
            + model.identity_heads["mhc_species"](g2.index_select(0, ii))
        )
        l_sp = F.cross_entropy(logits_s, y_s)
        parts.append(l_sp)
        met["loss_stage1b_mhc_species"] = float(l_sp.detach().item())

    # 3. Real matched (g1, g2) vs rolled mismatched (g1, g2_other) pairing
    if n >= 2 and "mhc_pairing" in model.identity_heads:
        g2_shuf = torch.roll(g2, shifts=1, dims=0)
        keep_neg = [i for i in range(n) if mhc_inputs[i].groove2 != mhc_inputs[(i - 1) % n].groove2]
        if keep_neg:
            ni = torch.tensor(keep_neg, dtype=torch.long, device=dev)
            pos_logits = model.identity_heads["mhc_pairing"](g_cat)
            neg_logits = model.identity_heads["mhc_pairing"](
                torch.cat([g1.index_select(0, ni), g2_shuf.index_select(0, ni)], dim=-1)
            )
            l_pair = 0.5 * (
                F.cross_entropy(pos_logits, torch.ones(n, dtype=torch.long, device=dev))
                + F.cross_entropy(
                    neg_logits, torch.zeros(len(keep_neg), dtype=torch.long, device=dev)
                )
            )
            parts.append(l_pair)
            met["loss_stage1b_mhc_pairing"] = float(l_pair.detach().item())

    # 4. CD8 vs CD4 stalk docking on 4D MHC ectodomain
    if cls_idx:
        ii = torch.tensor(cls_idx, dtype=torch.long, device=dev)
        z_mhc = model.mhc_g_proj(g_cat)
        zero_d = torch.zeros((d,), device=dev, dtype=dt)
        if any(m.stalk1 for m in mhc_inputs):
            s1 = torch.stack(
                [enc_pooled[m.stalk1] if m.stalk1 else zero_d for m in mhc_inputs], dim=0
            )
            hs1 = torch.tensor(
                [1.0 if m.stalk1 else 0.0 for m in mhc_inputs], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs1 * model.mhc_s1_proj(s1)
        if any(m.stalk2 for m in mhc_inputs):
            s2 = torch.stack(
                [enc_pooled[m.stalk2] if m.stalk2 else zero_d for m in mhc_inputs], dim=0
            )
            hs2 = torch.tensor(
                [1.0 if m.stalk2 else 0.0 for m in mhc_inputs], device=dev, dtype=dt
            ).unsqueeze(-1)
            z_mhc = z_mhc + hs2 * model.mhc_s2_proj(s2)
        z_m_sub = z_mhc.index_select(0, ii)
        z0 = torch.zeros_like(z_m_sub)
        z_pop = (
            model.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(len(cls_idx), -1)
        )
        e_dock = (
            model.output_types.embed_canonical("receptor_docking", device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(len(cls_idx), -1)
        )
        rv8 = model._encode_receptor_pair(
            enc_pooled[cd8_rec.chain1] if cd8_rec.chain1 else None,
            enc_pooled[cd8_rec.chain2] if cd8_rec.chain2 else None,
            device=dev,
            dtype=dt,
        )
        rv4 = model._encode_receptor_pair(
            enc_pooled[cd4_rec.chain1] if cd4_rec.chain1 else None,
            enc_pooled[cd4_rec.chain2] if cd4_rec.chain2 else None,
            device=dev,
            dtype=dt,
        )
        l8, _ = model.readout(
            model.recog_interact(z0, z_m_sub, rv8.unsqueeze(0).expand(len(cls_idx), -1), z_pop),
            e_dock,
        )
        l4, _ = model.readout(
            model.recog_interact(z0, z_m_sub, rv4.unsqueeze(0).expand(len(cls_idx), -1), z_pop),
            e_dock,
        )
        y8 = torch.tensor([1.0 if y == 0 else 0.0 for y in cls_y], device=dev, dtype=dt)
        l_dock = 0.5 * (
            F.binary_cross_entropy_with_logits(l8, y8)
            + F.binary_cross_entropy_with_logits(l4, 1.0 - y8)
        )
        parts.append(l_dock)
        met["loss_stage1b_docking"] = float(l_dock.detach().item())

    if not parts:
        return None, {}
    loss = torch.stack(parts).mean()
    met["loss_stage1b_total"] = float(loss.detach().item())
    return loss, met


def resolve_v8_progressive_stage(
    step: int,
    total_steps: int,
    *,
    stage_fracs: tuple[float, float, float, float, float] = (0.05, 0.17, 0.54, 0.12, 0.12),
    stage1b_mhc_weight: float = 0.0,
) -> dict[str, Any]:
    """Map optimizer step -> active stage of Presto V8.5e 5-stage progressive curriculum.

    Stages (with full replay & targeted Q1/Q4_ms LR dampening, zero hard freezes):
      1. ``stage1_identifiability``: Stage 1A (MHC-free Q1+Q4_ms+DIA/DDA pre-anchoring);
         optional Stage 1B MHC-only class/species aux is strictly opt-in (default ``0.0``
         because coarse MHC class/species pretraining before Q0 collapses intra-class
         Class II pocket polymorphism in controlled Exp 1 micro-ablations).
      2. ``stage2_q0_binding``: Unlock Q0 ``poly_grid_geom_attn`` (binding + stability +
         yeast + crystals + allele_swap) + gentle Stage 1A replay.
      3. ``stage3_q3_elution_ms``: Unlock Q3 presentation + MS elution + APC KOs + Wave 11
         DIA/DDA intensities, dampening Q1/Q4_ms LR to ``0.2x`` to prevent MS-bias drift!
      4. ``stage4_q5a_immunogenicity``: Unlock 4-way Q5 coreceptor + population T-cell & NK
         + counterfactual ``CD8 <-> CD4`` ``coreceptor_swap`` negatives + Stages 1-3 replay.
      5. ``stage5_q5b_tcr_polish``: Unlock localized TCR ``_LocalizedTCRAttention`` +
         symmetric ``tcr_infonce`` + full 11-family Protected-Core FAMO joint polish.
    """
    tot = max(5, int(total_steps))
    s = max(1, min(int(step), tot))
    f1, f2, f3, f4, _ = stage_fracs
    b1 = max(1, int(round(tot * f1)))
    b2 = max(b1 + 1, int(round(tot * (f1 + f2))))
    b3 = max(b2 + 1, int(round(tot * (f1 + f2 + f3))))
    b4 = max(b3 + 1, int(round(tot * (f1 + f2 + f3 + f4))))
    m_w = max(0.0, float(stage1b_mhc_weight))

    if s <= b1:
        return {
            "stage_id": 1,
            "stage_name": "stage1_identifiability",
            "q14_lr_scale": 1.0,
            "ms_dedicated_lr_scale": 1.0,
            "mhc_pretrain_weight": m_w,
            "dia_dda_weight": 0.25,
            "enable_q0": False,
            "enable_elution": False,
            "enable_wave11_intensity": False,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": 1,
            "stage_end": b1,
            "elution_stage_start": b2 + 1,
        }
    if s <= b2:
        return {
            "stage_id": 2,
            "stage_name": "stage2_q0_binding",
            "q14_lr_scale": 0.5,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.25 * m_w,
            "dia_dda_weight": 0.10,
            "enable_q0": True,
            "enable_elution": False,
            "enable_wave11_intensity": False,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": b1 + 1,
            "stage_end": b2,
            "elution_stage_start": b2 + 1,
        }
    if s <= b3:
        return {
            "stage_id": 3,
            "stage_name": "stage3_q3_elution_ms",
            "q14_lr_scale": 0.2,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.10 * m_w,
            "dia_dda_weight": 0.10,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": True,
            "enable_tcell": False,
            "enable_tcr": False,
            "stage_start": b2 + 1,
            "stage_end": b3,
            "elution_stage_start": b2 + 1,
        }
    if s <= b4:
        return {
            "stage_id": 4,
            "stage_name": "stage4_q5a_immunogenicity",
            "q14_lr_scale": 0.2,
            "ms_dedicated_lr_scale": 0.5,
            "mhc_pretrain_weight": 0.05 * m_w,
            "dia_dda_weight": 0.08,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": True,
            "enable_tcell": True,
            "enable_tcr": False,
            "stage_start": b3 + 1,
            "stage_end": b4,
            "elution_stage_start": b2 + 1,
        }
    return {
        "stage_id": 5,
        "stage_name": "stage5_q5b_tcr_polish",
        "q14_lr_scale": 0.2,
        "ms_dedicated_lr_scale": 0.5,
        "mhc_pretrain_weight": 0.05 * m_w,
        "dia_dda_weight": 0.08,
        "enable_q0": True,
        "enable_elution": True,
        "enable_wave11_intensity": True,
        "enable_tcell": True,
        "enable_tcr": True,
        "stage_start": b4 + 1,
        "stage_end": tot,
        "elution_stage_start": b2 + 1,
    }


class StageAnchorRegularizer:
    """Elastic Weight Consolidation (EWC) / quadratic anchor across progressive stages.

    Snapshots selected parameter groups (e.g. Stage-2 ``Q0`` binding/stability parameters)
    before Stage 3 unlocks, optionally accumulating empirical diagonal Fisher importance
    from Stage-2 batches so downstream stages can sharpen unseen alleles without drifting
    Stage-2 binding/stability directions.
    """

    DEFAULT_Q0_PREFIXES: tuple[str, ...] = (
        "q0_",
        "groove_",
        "binding_readout_mlp.",
    )

    def __init__(self, prefixes: Sequence[str] | None = None) -> None:
        self.prefixes: tuple[str, ...] = tuple(prefixes or self.DEFAULT_Q0_PREFIXES)
        self.anchor_params: dict[str, torch.Tensor] = {}
        self.fisher_diag: dict[str, torch.Tensor] = {}
        self._fisher_steps: int = 0
        self._finalized: bool = False

    def snapshot(self, model: PrestoV8) -> int:
        """Record current parameter values as the stage anchor."""
        self.anchor_params.clear()
        self.fisher_diag.clear()
        self._fisher_steps = 0
        self._finalized = False
        n_tensors = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(self.prefixes):
                self.anchor_params[name] = p.detach().float().clone()
                n_tensors += 1
        return n_tensors

    def accumulate_fisher(self, model: PrestoV8) -> None:
        """Accumulate squared gradients into empirical diagonal Fisher importance."""
        if not self.anchor_params:
            return
        any_grad = False
        for name, p in model.named_parameters():
            if name not in self.anchor_params or p.grad is None:
                continue
            g2 = p.grad.detach().float().pow(2)
            if name not in self.fisher_diag:
                self.fisher_diag[name] = g2.clone()
            else:
                self.fisher_diag[name].add_(g2)
            any_grad = True
        if any_grad:
            self._fisher_steps += 1
            self._finalized = False

    def finalize_fisher(self) -> None:
        """Normalize diagonal Fisher weights to unit mean (clamped ``[0.1, 10.0]``)."""
        if not self.fisher_diag or self._fisher_steps <= 0:
            self._finalized = True
            return
        total_sum = 0.0
        total_numel = 0
        for f in self.fisher_diag.values():
            total_sum += float(f.sum().item())
            total_numel += int(f.numel())
        mean_f = total_sum / max(1, total_numel)
        if mean_f <= 1e-12:
            self.fisher_diag.clear()
            self._finalized = True
            return
        inv_mean = 1.0 / mean_f
        for name in list(self.fisher_diag.keys()):
            self.fisher_diag[name] = (self.fisher_diag[name] * inv_mean).clamp(0.1, 10.0)
        self._finalized = True

    def penalty(self, model: PrestoV8) -> torch.Tensor | None:
        """Return mean-normalized Fisher-weighted quadratic drift penalty."""
        if not self.anchor_params:
            return None
        if self.fisher_diag and not self._finalized:
            self.finalize_fisher()
        dev = next(model.parameters()).device
        dt = next(model.parameters()).dtype
        total = torch.zeros((), device=dev, dtype=torch.float32)
        numel = 0
        for name, p in model.named_parameters():
            anc = self.anchor_params.get(name)
            if anc is None or not p.requires_grad:
                continue
            diff2 = (p.float() - anc.to(device=dev)).pow(2)
            f_w = self.fisher_diag.get(name)
            if f_w is not None:
                diff2 = diff2 * f_w.to(device=dev)
            total = total + diff2.sum()
            numel += int(p.numel())
        if numel <= 0:
            return None
        return (total / float(numel)).to(dtype=dt)


def backward_v8_loss(loss: torch.Tensor, *, grad_scaler: Any | None = None) -> None:
    """Accumulate one loss in the trainer or in an isolated phase profile."""
    if grad_scaler is not None:
        loss = grad_scaler.scale(loss)
    loss.backward()


def train_step_v8(
    model: PrestoV8,
    optimizer: torch.optim.Optimizer,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = ("CD8", "CD4", "coreceptor_independent"),
    neg_focal_gamma: float = 1.5,
    elution_listwise_weight: float = 0.25,
    quant_pairwise_weight: float = 0.35,
    docking_loss_weight: float = 0.25,
    tcell_rank_weight: float = 0.15,
    core_align_weight: float = 0.0,
    pres_residual_l2_weight: float = 0.0,
    binder_reg_entropy_weight: float = 0.0,
    binder_reg_entropy_open_only: bool = False,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    ms_physics_direct_weight: float = 0.0,
    tcell_mod_l2_weight: float = 0.0,
    aff_offset_l2_weight: float = 0.0,
    enzyme_contrast_weight: float = 0.0,
    nested_sister_pairs: Sequence[tuple[Observation, Observation]] = (),
    nested_consistency_weight: float = 0.0,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    quant_allele_diff_pairs: Sequence[tuple[Observation, Observation]] = (),
    quant_allele_diff_weight: float = 0.0,
    quant_allele_diff_beta: float = 0.5,
    quant_allele_diff_rank_weight: float = 0.30,
    teacher_distill_records: Sequence[TeacherDistillRecord] = (),
    teacher_distill_weight: float = 0.0,
    teacher_ba_weight: float = 1.0,
    teacher_el_weight: float = 1.0,
    teacher_core_weight: float = 1.0,
    teacher_proc_weight: float = 0.5,
    apc_contrast_rows: Sequence[Observation] = (),
    apc_contrast_weight: float = 0.25,
    allele_swap_groups: Sequence[AlleleSwapGroup] = (),
    allele_swap_weight: float = 0.0,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    coreceptor_swap_weight: float = 0.08,
    tcr_infonce_weight: float = 0.15,
    tcr_infonce_temperature: float = 0.25,
    mhc_pretrain_inputs: Sequence[Any] = (),
    mhc_pretrain_weight: float = 0.0,
    dia_dda_pairs: Sequence[tuple[str, float]] = (),
    dia_dda_weight: float = 0.0,
    indirect_ms_batch: Any | None = None,
    indirect_ms_config: Any | None = None,
    indirect_assay_batch: Any | None = None,
    indirect_assay_config: Any | None = None,
    fast_peptide_ms_rows: Sequence[Observation] = (),
    fast_peptide_ms_collated: Any | None = None,
    fast_peptide_ms_weight: float = 0.35,
    apc_cswap_collated: Any | None = None,
    stage_anchor: StageAnchorRegularizer | None = None,
    stage_anchor_weight: float = 0.0,
    max_grad_norm: float = 5.0,
    micro_batch_max_rows: int = 0,
    use_bf16: bool = False,
    use_fp16: bool = False,
    grad_scaler: Any | None = None,
    famo_balancer: FAMOBalancer | None = None,
    collated_batch: Any | None = None,
    shared_bank_batch: Any | None = None,
    shared_bank_engine: Any | None = None,
    fuse_aux_passes: bool = True,
    fuse_shared_bank_phase_a: bool | None = None,
    execution_plan: TrainingExecutionPlan | None = None,
) -> dict[str, float]:
    """Execute one exact-parity microbatched V8 gradient step with unified FAMO & bf16/fp16 AMP."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    model_dev = HardwareRuntimePlanner.model_device(model)
    dev_type = model_dev.type
    exec_plan = (
        execution_plan
        if execution_plan is not None
        else HardwareRuntimePlanner.plan_training(
            model,
            device=model_dev,
            uses_shared_bank=(shared_bank_batch is not None),
        )
    )
    amp_enabled = bool(use_bf16 or use_fp16) and dev_type == "cuda"
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_ctx: Any = (
        torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
        if amp_enabled
        else nullcontext()
    )
    use_scaler = bool(grad_scaler is not None and use_fp16 and not use_bf16 and dev_type == "cuda")

    has_grad = False

    def _backward(loss_t: torch.Tensor) -> None:
        nonlocal has_grad
        has_grad = True
        backward_v8_loss(loss_t, grad_scaler=grad_scaler if use_scaler else None)

    use_tcr = bool(rows and tcr_infonce_weight > 0.0)
    tcr_sel: list[Observation] = []
    tcr_seq_bag: list[str] = []
    tcr_aux_bag: list[str] = []
    if use_tcr:
        tcr_sel, tcr_seq_bag, tcr_aux_bag, _ = _select_tcr_infonce_inputs(model, rows)
        use_tcr = bool(tcr_sel)

    plan = _build_v8_plan(
        rows,
        famo_balancer=famo_balancer,
        split_affinity_by_class=bool(split_affinity_by_class),
        has_tcr_infonce=use_tcr,
        shared_bank_batch=shared_bank_batch,
    )
    chunks = _pack_v8_atomic_microbatches(rows, micro_batch_max_rows)
    agg: dict[str, float] = {}
    deferred_gpu: dict[str, torch.Tensor] = {}
    deferred_total_terms: list[torch.Tensor] = []

    def _record_aux_metrics(m_dict: dict[str, Any]) -> None:
        for mk, mv in m_dict.items():
            if isinstance(mv, torch.Tensor):
                deferred_gpu[mk] = mv.detach().float().reshape(())
            else:
                agg[mk] = float(mv)

    def _collect_step_regularizers() -> list[torch.Tensor]:
        reg_terms: list[torch.Tensor] = []
        if stage_anchor is not None and stage_anchor_weight > 0.0:
            anc_l = stage_anchor.penalty(model)
            if anc_l is not None:
                w_anc = (float(stage_anchor_weight) * anc_l).float()
                reg_terms.append(w_anc)
                deferred_gpu["loss_stage_anchor"] = anc_l.detach().float().reshape(())
                deferred_total_terms.append(w_anc.detach().float().reshape(()))

        if float(tcell_mod_l2_weight) > 0.0:
            ot = model.output_types
            tc_reg_params: list[torch.Tensor] = [ot.exogenous_emb]
            for attr_name in ("tcell_proto_emb", "tcell_mod"):
                tc_mod = getattr(ot, attr_name, None)
                if isinstance(tc_mod, torch.nn.Module):
                    tc_reg_params.extend(p for p in tc_mod.parameters() if p.requires_grad)
            if float(getattr(model.config, "recog_pep_surface_bound", 0.0)) > 0.0:
                for attr_name in ("recog_pep_proj", "recog_pep_aa_emb"):
                    rp_mod = getattr(model, attr_name, None)
                    if isinstance(rp_mod, torch.nn.Module):
                        tc_reg_params.extend(p for p in rp_mod.parameters() if p.requires_grad)
            tc_l2 = torch.stack([p.float().pow(2).mean() for p in tc_reg_params]).mean()
            w_tc = (float(tcell_mod_l2_weight) * tc_l2).float()
            reg_terms.append(w_tc)
            deferred_gpu["loss_tcell_mod_l2"] = tc_l2.detach().float().reshape(())
            deferred_total_terms.append(w_tc.detach().float().reshape(()))

        if float(aff_offset_l2_weight) > 0.0:
            aff_reg_terms: list[torch.Tensor] = []
            for attr_name in ("aff_assay_offset", "aff_assay_offset_open", "aff_assay_pep_offset"):
                mod_a = getattr(model, attr_name, None)
                if isinstance(mod_a, torch.nn.Module):
                    for p in mod_a.parameters():
                        if p.requires_grad:
                            aff_reg_terms.append(p.float().pow(2).mean())
            mixed_lv_p = getattr(model, "mixed_affinity_log_var_delta", None)
            if isinstance(mixed_lv_p, torch.nn.Parameter) and mixed_lv_p.requires_grad:
                # Regularize mixed-affinity nuisance dispersion gently toward its -2.0 prior
                aff_reg_terms.append((mixed_lv_p.float() + 2.0).pow(2).mean())
            if aff_reg_terms:
                aff_l2 = torch.stack(aff_reg_terms).mean()
                w_aff = (float(aff_offset_l2_weight) * aff_l2).float()
                reg_terms.append(w_aff)
                deferred_gpu["loss_aff_offset_l2"] = aff_l2.detach().float().reshape(())
                deferred_total_terms.append(w_aff.detach().float().reshape(()))
        loc_reg = getattr(model, "_last_locus_prior_reg", None)
        if isinstance(loc_reg, torch.Tensor) and loc_reg.requires_grad:
            w_loc = loc_reg.float() * 0.05
            reg_terms.append(w_loc)
            deferred_gpu["loss_locus_prior_center"] = loc_reg.detach().float().reshape(())
            deferred_total_terms.append(w_loc.detach().float().reshape(()))
        return reg_terms

    sb_pair_chunk_sz = int(exec_plan.sb_pair_chunk_size)
    sb_pres_chunk_sz = int(exec_plan.sb_pres_chunk_size)
    sb_cand_budget_sz = int(exec_plan.sb_cand_budget)
    sb_skip_ckpt_sz = int(exec_plan.sb_skip_ckpt_budget)

    w_elut_sb = _plan_family_weight(plan, "elution") if shared_bank_batch is not None else 0.0
    can_fuse_sb = shared_bank_batch is not None and len(chunks) == 1 and w_elut_sb > 0.0
    if fuse_shared_bank_phase_a is None:
        fuse_sb_in_a = (
            can_fuse_sb
            and bool(fuse_aux_passes)
            and exec_plan.should_fuse_shared_bank_phase_a(len(rows), len(chunks))
        )
    else:
        fuse_sb_in_a = can_fuse_sb and bool(fuse_shared_bank_phase_a)

    want_phase_a_tcr = bool(fuse_aux_passes and len(chunks) == 1 and use_tcr)
    want_phase_a_enz = bool(
        fuse_aux_passes and len(chunks) == 1 and rows and enzyme_contrast_weight > 0.0
    )
    tcr_done_in_phase_a = False
    enzyme_done_in_phase_a = False
    regs_done_in_phase_a = False
    fast_ms_done_in_phase_a = False
    sb_scores_phase_a: list[torch.Tensor] = []

    # Phase A: Main batch micro-chunks (+ fused Shared-Bank, TCR InfoNCE, enzyme contrast,
    # fast-peptide-MS, and L2 regularizers when single-chunk & VRAM-safe!)
    for ch_idx, ch in enumerate(chunks):
        is_single_chunk = len(chunks) == 1 and ch_idx == 0
        is_last_chunk = ch_idx == len(chunks) - 1
        if is_single_chunk:
            use_coll = collated_batch
        elif collated_batch is not None:
            from ..data.tensor_batch import collate_observations_to_v8_batch

            use_coll = collate_observations_to_v8_batch(
                ch,
                model,
                receptors=receptors,
                compute_receptors=True,
                training=model.training,
                pin_memory=False,
            )
        else:
            use_coll = None
        need_aux_cache = is_single_chunk and (want_phase_a_tcr or want_phase_a_enz)
        main_out_ref: list[dict[str, Any]] | None = [] if need_aux_cache else None
        with amp_ctx:
            lc, mc = _compute_v8_chunk(
                model,
                ch,
                plan,
                receptors=receptors,
                neg_focal_gamma=neg_focal_gamma,
                elution_listwise_weight=elution_listwise_weight,
                quant_pairwise_weight=quant_pairwise_weight,
                docking_loss_weight=docking_loss_weight,
                tcell_rank_weight=tcell_rank_weight,
                core_align_weight=core_align_weight,
                pres_residual_l2_weight=pres_residual_l2_weight,
                binder_reg_entropy_weight=binder_reg_entropy_weight,
                binder_reg_entropy_open_only=binder_reg_entropy_open_only,
                tobit_beta_nll=tobit_beta_nll,
                ms_physics_direct_weight=ms_physics_direct_weight,
                collated_batch=use_coll,
                shared_bank_batch=shared_bank_batch if (is_single_chunk and fuse_sb_in_a) else None,
                sb_scores_out=sb_scores_phase_a if (is_single_chunk and fuse_sb_in_a) else None,
                sb_pair_chunk_size=sb_pair_chunk_sz,
                sb_pres_chunk_size=sb_pres_chunk_sz,
                sb_cand_budget=sb_cand_budget_sz,
                sb_skip_ckpt_budget=sb_skip_ckpt_sz,
                execution_plan=exec_plan,
                return_aux_cache=need_aux_cache,
                main_out_ref=main_out_ref,
            )
            phase_a_extra: list[torch.Tensor] = []
            if main_out_ref:
                b_main = main_out_ref[0]
                if want_phase_a_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        precomputed_main_out=b_main,
                        defer_metric_sync=True,
                    )
                    tcr_done_in_phase_a = True
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        phase_a_extra.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                if want_phase_a_enz:
                    ezl, ezm = compute_v8_enzyme_contrast_loss(
                        model,
                        rows,
                        precomputed_main_out=b_main,
                        defer_metric_sync=True,
                    )
                    enzyme_done_in_phase_a = True
                    if ezl is not None:
                        w_ezl = (float(enzyme_contrast_weight) * ezl).float()
                        phase_a_extra.append(w_ezl)
                        _record_aux_metrics(ezm)
                        deferred_total_terms.append(w_ezl.detach().float().reshape(()))
                main_out_ref.clear()
                del b_main
            if is_last_chunk and fuse_aux_passes:
                phase_a_extra.extend(_collect_step_regularizers())
                regs_done_in_phase_a = True
                if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0:
                    fp_l, fp_m = compute_v8_fast_peptide_ms_loss(
                        model,
                        fast_peptide_ms_rows,
                        collated=fast_peptide_ms_collated,
                        defer_metric_sync=True,
                    )
                    fast_ms_done_in_phase_a = True
                    if fp_l is not None:
                        w_fp = (float(fast_peptide_ms_weight) * fp_l).float()
                        phase_a_extra.append(w_fp)
                        _record_aux_metrics(fp_m)
                        deferred_total_terms.append(w_fp.detach().float().reshape(()))
            if phase_a_extra:
                lc = lc.float() + torch.stack(phase_a_extra).sum()
        _backward(lc)
        for k, v in mc.items():
            agg[k] = agg.get(k, 0.0) + v

    if fuse_sb_in_a and shared_bank_batch is not None:
        agg["sb_k_neg"] = float(shared_bank_batch.k_neg)
        agg["sb_u_pair"] = float(len(shared_bank_batch.binding.unique_pairs))
        agg["sb_u_pres"] = float(shared_bank_batch.pres_pair_idx.numel())
        if shared_bank_engine is not None and sb_scores_phase_a:
            n_pushed = int(
                shared_bank_engine.update_hard_cache_from_scores(
                    shared_bank_batch, sb_scores_phase_a[0]
                )
            )
            agg["sb_hard_pushed"] = float(n_pushed)
            agg["sb_hard_assigned"] = float(shared_bank_batch.n_hard_assigned)
            agg["sb_fresh_assigned"] = float(shared_bank_batch.n_fresh_assigned)

    # Phase B: Decoupled chunk-safe 50:1/64:1 Shared-Bank elution pass (runs for L_15M,
    # bs=4096, multi-chunk microbatches, or whenever Phase-A fusion is disabled!)
    if shared_bank_batch is not None and not fuse_sb_in_a:
        if w_elut_sb > 0.0:
            with amp_ctx:
                if getattr(shared_bank_batch, "pos_collated", None) is not None:
                    pos_out_sb = model.forward_collated(
                        shared_bank_batch.pos_collated,
                        return_shared_bank_cache=True,
                    )
                else:
                    pos_rows_sb = [
                        rows[int(i)]
                        for i in shared_bank_batch.pos_row_indices.detach().cpu().tolist()
                    ]
                    pos_out_sb = model.forward_batch(
                        pos_rows_sb,
                        compute_receptors=False,
                        return_shared_bank_cache=True,
                    )
                sb_out = model.forward_shared_bank_decoys(
                    shared_bank_batch,
                    main_out=pos_out_sb,
                    cache_indexed_by_pos_slot=True,
                    pair_chunk_size=sb_pair_chunk_sz,
                    pres_chunk_size=sb_pres_chunk_sz,
                    cand_budget=sb_cand_budget_sz,
                    skip_ckpt_budget=sb_skip_ckpt_sz,
                    execution_plan=exec_plan,
                )
                pos_mu_sb: torch.Tensor = pos_out_sb["primary_mu"].float()
                sb_neg_bce_sum, sb_infonce_val = _compute_shared_bank_elution_terms(
                    pos_mu_sb,
                    sb_out,
                    neg_focal_gamma=neg_focal_gamma,
                    elution_listwise_weight=elution_listwise_weight,
                )
                eff_denom_sb = max(1e-6, float(plan.elut_w_eff))
                sb_elut_loss = sb_neg_bce_sum / eff_denom_sb
                if sb_infonce_val is not None:
                    sb_elut_loss = sb_elut_loss + float(elution_listwise_weight) * sb_infonce_val
                sb_weighted = float(w_elut_sb) * sb_elut_loss
            _backward(sb_weighted)
            agg["loss_elution"] = agg.get("loss_elution", 0.0) + float(sb_elut_loss.detach().item())
            agg["loss_total"] = agg.get("loss_total", 0.0) + float(sb_weighted.detach().item())
            if sb_infonce_val is not None:
                agg["loss_sb_infonce"] = float(sb_infonce_val.detach().item())
            agg["sb_k_neg"] = float(shared_bank_batch.k_neg)
            agg["sb_u_pair"] = float(len(shared_bank_batch.binding.unique_pairs))
            agg["sb_u_pres"] = float(shared_bank_batch.pres_pair_idx.numel())
            if shared_bank_engine is not None:
                n_pushed = int(
                    shared_bank_engine.update_hard_cache_from_scores(
                        shared_bank_batch, sb_out["pair_max_pres_logit"]
                    )
                )
                agg["sb_hard_pushed"] = float(n_pushed)
                agg["sb_hard_assigned"] = float(shared_bank_batch.n_hard_assigned)
                agg["sb_fresh_assigned"] = float(shared_bank_batch.n_fresh_assigned)

    # Phase 1: Fused collated binding contrasts across QAD, nested-set, and allele-swap
    # (+ fallback TCR InfoNCE only when Phase A was multi-chunked or fusion was disabled!)
    use_qad = bool(quant_allele_diff_pairs and quant_allele_diff_weight > 0.0)
    use_nest = bool(nested_sister_pairs and nested_consistency_weight > 0.0)
    use_aswap = bool(allele_swap_groups and allele_swap_weight > 0.0)
    need_p1_tcr = bool(use_tcr and not tcr_done_in_phase_a)

    if use_qad or use_nest or use_aswap or need_p1_tcr:
        if fuse_aux_passes:
            with amp_ctx:
                p1_losses: list[torch.Tensor] = []
                if use_qad or use_nest or use_aswap:
                    fc_losses, fc_mets = _compute_v8_fused_binding_contrasts(
                        model,
                        quant_allele_diff_pairs=quant_allele_diff_pairs,
                        quant_allele_diff_weight=quant_allele_diff_weight,
                        quant_allele_diff_beta=float(quant_allele_diff_beta),
                        quant_allele_diff_rank_weight=float(quant_allele_diff_rank_weight),
                        nested_sister_pairs=nested_sister_pairs,
                        nested_consistency_weight=nested_consistency_weight,
                        nested_kd_weight=float(nested_kd_weight),
                        nested_register_kl_weight=float(nested_register_kl_weight),
                        allele_swap_groups=allele_swap_groups,
                        allele_swap_weight=allele_swap_weight,
                        allele_swap_temperature=allele_swap_temperature,
                        allele_swap_margin=allele_swap_margin,
                        defer_metric_sync=True,
                    )
                    for wl, wm in zip(fc_losses, fc_mets, strict=True):
                        p1_losses.append(wl)
                        _record_aux_metrics(wm)
                        deferred_total_terms.append(wl.detach().float().reshape(()))
                if need_p1_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        defer_metric_sync=True,
                    )
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        p1_losses.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                shared_aux_total = torch.stack(p1_losses).sum() if p1_losses else None
            if shared_aux_total is not None:
                _backward(shared_aux_total)
        else:
            shared_peps: list[str] = []
            shared_aux: list[str] = []
            need_mhc_aux = model.groove_surface_encoder is None
            if use_qad:
                for oa, ob in quant_allele_diff_pairs:
                    if not oa.mhc or not ob.mhc or oa.value is None or ob.value is None:
                        continue
                    shared_peps.extend((oa.peptide, ob.peptide))
                    if need_mhc_aux:
                        shared_aux.extend(
                            (
                                oa.mhc[0].groove1,
                                oa.mhc[0].groove2,
                                ob.mhc[0].groove1,
                                ob.mhc[0].groove2,
                            )
                        )
            if use_nest:
                for oa, ob in nested_sister_pairs:
                    if not oa.mhc or not ob.mhc:
                        continue
                    shared_peps.extend((oa.peptide, ob.peptide))
                    if need_mhc_aux:
                        shared_aux.extend(
                            (
                                oa.mhc[0].groove1,
                                oa.mhc[0].groove2,
                                ob.mhc[0].groove1,
                                ob.mhc[0].groove2,
                            )
                        )
            if use_aswap:
                as_flat, _ = flatten_allele_swap_pairs(allele_swap_groups)
                for pep, mhc, _ in as_flat:
                    shared_peps.append(pep)
                    if need_mhc_aux:
                        shared_aux.extend((mhc.groove1, mhc.groove2))
            if need_p1_tcr:
                shared_peps.extend(tcr_seq_bag)
                shared_aux.extend(tcr_aux_bag)

            with amp_ctx:
                shared_enc: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = (
                    model._encode_all(shared_peps, aux_seqs=shared_aux)
                    if (shared_peps or shared_aux)
                    else None
                )
                shared_losses: list[torch.Tensor] = []
                if use_qad:
                    qdl, qdm = compute_v8_quant_allele_diff_loss(
                        model,
                        quant_allele_diff_pairs,
                        huber_beta=float(quant_allele_diff_beta),
                        rank_weight=float(quant_allele_diff_rank_weight),
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if qdl is not None:
                        w_qdl = (float(quant_allele_diff_weight) * qdl).float()
                        shared_losses.append(w_qdl)
                        _record_aux_metrics(qdm)
                        deferred_total_terms.append(w_qdl.detach().float().reshape(()))
                if use_nest:
                    nl, nm = compute_v8_nested_consistency_loss(
                        model,
                        nested_sister_pairs,
                        kd_weight=float(nested_kd_weight),
                        register_kl_weight=float(nested_register_kl_weight),
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if nl is not None:
                        w_nl = (float(nested_consistency_weight) * nl).float()
                        shared_losses.append(w_nl)
                        _record_aux_metrics(nm)
                        deferred_total_terms.append(w_nl.detach().float().reshape(()))
                if use_aswap:
                    al, am = compute_v8_allele_swap_loss(
                        model,
                        allele_swap_groups,
                        temperature=allele_swap_temperature,
                        margin=allele_swap_margin,
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if al is not None:
                        w_al = (float(allele_swap_weight) * al).float()
                        shared_losses.append(w_al)
                        _record_aux_metrics(am)
                        deferred_total_terms.append(w_al.detach().float().reshape(()))
                if need_p1_tcr:
                    til, tim = compute_v8_tcr_infonce_loss(
                        model,
                        rows,
                        temperature=tcr_infonce_temperature,
                        preencoded=shared_enc,
                        defer_metric_sync=True,
                    )
                    if til is not None:
                        w_til = (float(tcr_infonce_weight) * til).float()
                        shared_losses.append(w_til)
                        _record_aux_metrics(tim)
                        deferred_total_terms.append(w_til.detach().float().reshape(()))
                shared_aux_total = torch.stack(shared_losses).sum() if shared_losses else None
            if shared_aux_total is not None:
                _backward(shared_aux_total)

    if teacher_distill_records and teacher_distill_weight > 0.0:
        with amp_ctx:
            tdl, tdm = compute_v8_teacher_distill_loss(
                model,
                teacher_distill_records,
                ba_weight=float(teacher_ba_weight),
                el_weight=float(teacher_el_weight),
                core_weight=float(teacher_core_weight),
                proc_weight=float(teacher_proc_weight),
            )
        if tdl is not None:
            w_tdl = float(teacher_distill_weight) * tdl
            _backward(w_tdl)
            _record_aux_metrics(tdm)
            deferred_total_terms.append(w_tdl.detach().float().reshape(()))

    # Phase 2: Coalesce APC contrast + coreceptor swap into ONE collated forward and sum with
    # DIA/DDA, indirect objectives, and any unfused fallback terms into ONE single backward!
    phase2_losses: list[torch.Tensor] = []
    apc_pert: list[Observation] = []
    apc_ctrl: list[Observation] = []
    apc_metas: list[dict[str, Any]] = []
    if apc_contrast_rows and apc_contrast_weight > 0.0:
        apc_pert, apc_ctrl, apc_metas = _prepare_apc_contrast_pairs(apc_contrast_rows)
    cswap_rows: list[Observation] = (
        _prepare_coreceptor_swap_rows(rows) if (rows and coreceptor_swap_weight > 0.0) else []
    )
    with amp_ctx:
        if apc_pert or cswap_rows:
            comb_rows = apc_pert + apc_ctrl + cswap_rows
            if apc_cswap_collated is not None and len(
                getattr(apc_cswap_collated, "rows", ())
            ) == len(comb_rows):
                comb_out = model.forward_collated(apc_cswap_collated)
            elif fuse_aux_passes:
                from ..data.tensor_batch import collate_observations_to_v8_batch

                comb_coll = collate_observations_to_v8_batch(
                    comb_rows,
                    model,
                    compute_receptors=False,
                    training=model.training,
                    pin_memory=False,
                )
                comb_out = model.forward_collated(comb_coll)
            else:
                comb_out = model.forward_batch(comb_rows, compute_receptors=False)
            if apc_pert:
                cl, cm = _score_apc_contrast_from_batch(
                    comb_out, apc_pert, apc_metas, offset=0, defer_metric_sync=True
                )
                if cl is not None:
                    ew = (
                        float(plan.fixed_famo_weights["apc_contrast"])
                        if (
                            plan.fixed_famo_weights is not None
                            and "apc_contrast" in plan.fixed_famo_weights
                        )
                        else float(apc_contrast_weight)
                    )
                    w_cl = (ew * cl).float()
                    phase2_losses.append(w_cl)
                    _record_aux_metrics(cm)
                    deferred_total_terms.append(w_cl.detach().float().reshape(()))
            if cswap_rows:
                csl, csm = _score_coreceptor_swap_from_batch(
                    comb_out,
                    len(cswap_rows),
                    offset=2 * len(apc_pert),
                    defer_metric_sync=True,
                )
                if csl is not None:
                    w_csl = (float(coreceptor_swap_weight) * csl).float()
                    phase2_losses.append(w_csl)
                    _record_aux_metrics(csm)
                    deferred_total_terms.append(w_csl.detach().float().reshape(()))

        if rows and enzyme_contrast_weight > 0.0 and not enzyme_done_in_phase_a:
            ezl, ezm = compute_v8_enzyme_contrast_loss(model, rows, defer_metric_sync=True)
            if ezl is not None:
                w_ezl = (float(enzyme_contrast_weight) * ezl).float()
                phase2_losses.append(w_ezl)
                _record_aux_metrics(ezm)
                deferred_total_terms.append(w_ezl.detach().float().reshape(()))

        if mhc_pretrain_inputs and mhc_pretrain_weight > 0.0:
            ml, mm = compute_v8_mhc_pretrain_loss(model, mhc_pretrain_inputs)
            if ml is not None:
                w_ml = (float(mhc_pretrain_weight) * ml).float()
                phase2_losses.append(w_ml)
                _record_aux_metrics(mm)
                deferred_total_terms.append(w_ml.detach().float().reshape(()))

        if dia_dda_pairs and dia_dda_weight > 0.0:
            dl, dm = compute_v8_dia_dda_contrast_loss(
                model,
                [p for p, _ in dia_dda_pairs],
                [d for _, d in dia_dda_pairs],
                defer_metric_sync=True,
            )
            if dl is not None:
                w_dl = (float(dia_dda_weight) * dl).float()
                phase2_losses.append(w_dl)
                _record_aux_metrics(dm)
                deferred_total_terms.append(w_dl.detach().float().reshape(()))

        if (
            indirect_ms_batch is not None
            and indirect_ms_config is not None
            and getattr(indirect_ms_config, "any_enabled", False)
        ):
            from .indirect_ms_intensity import compute_v8_indirect_ms_intensity_loss

            il, im = compute_v8_indirect_ms_intensity_loss(
                model,
                indirect_ms_batch,
                indirect_ms_config,
                defer_metric_sync=True,
            )
            if il is not None:
                il_f = il.float()
                phase2_losses.append(il_f)
                _record_aux_metrics(im)
                deferred_total_terms.append(il_f.detach().float().reshape(()))

        if (
            indirect_assay_batch is not None
            and indirect_assay_config is not None
            and getattr(indirect_assay_config, "any_enabled", False)
        ):
            from .indirect_assay_objectives import compute_v8_indirect_assay_loss

            ial, iam = compute_v8_indirect_assay_loss(
                model,
                indirect_assay_batch,
                indirect_assay_config,
                defer_metric_sync=True,
            )
            if ial is not None:
                ial_f = ial.float()
                phase2_losses.append(ial_f)
                _record_aux_metrics(iam)
                deferred_total_terms.append(ial_f.detach().float().reshape(()))

        if not regs_done_in_phase_a:
            phase2_losses.extend(_collect_step_regularizers())

        phase2_total = torch.stack(phase2_losses).sum() if phase2_losses else None
    if phase2_total is not None:
        _backward(phase2_total)

    if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0 and not fast_ms_done_in_phase_a:
        with amp_ctx:
            fp_l, fp_m = compute_v8_fast_peptide_ms_loss(
                model,
                fast_peptide_ms_rows,
                collated=fast_peptide_ms_collated,
                defer_metric_sync=True,
            )
            w_fp = (float(fast_peptide_ms_weight) * fp_l) if fp_l is not None else None
        if w_fp is not None:
            _backward(w_fp)
            _record_aux_metrics(fp_m)
            deferred_total_terms.append(w_fp.detach().float().reshape(()))

    if use_scaler and has_grad and grad_scaler is not None:
        grad_scaler.unscale_(optimizer)
    agg.update(v8_stage_grad_norms(model))
    gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    # Reuse the existing metric transfer to validate unscaled steps before any
    # optimizer state changes. FP16 GradScaler retains its own overflow handling.
    deferred_gpu["gnorm"] = gnorm_t.detach().float().reshape(())
    if deferred_total_terms:
        deferred_gpu["_aux_total_add"] = torch.stack(deferred_total_terms).sum()
    if deferred_gpu:
        d_keys = list(deferred_gpu.keys())
        d_vals = torch.stack([deferred_gpu[k] for k in d_keys]).cpu().tolist()
        for dk, dv in zip(d_keys, d_vals, strict=True):
            if dk == "_aux_total_add":
                agg["loss_total"] = agg.get("loss_total", 0.0) + float(dv)
            else:
                agg[dk] = float(dv)

    if has_grad:
        if use_scaler and grad_scaler is not None:
            grad_scaler.step(optimizer)
            grad_scaler.update()
        else:
            if not math.isfinite(agg["gnorm"]) or not math.isfinite(agg.get("loss_total", 0.0)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"Nonfinite training step before optimizer update "
                    f"(loss={agg.get('loss_total')}, gradient norm={agg['gnorm']})"
                )
            optimizer.step()

    if famo_balancer is not None:
        fl = {fam: agg[f"loss_{fam}"] for fam in famo_balancer.families if f"loss_{fam}" in agg}
        if fl:
            famo_balancer.update(fl)

    agg["micro_batches"] = float(len(chunks))
    agg.setdefault("loss_total", 0.0)
    return agg
