"""Optimizer builders (AdamW & Muon+AdamW), LR schedule, and stage gradient norms for PrestoV8."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import math
from typing import Any

import torch

from ..models.execution_policy import HardwareRuntimePlanner
from ..models.presto import Presto as PrestoV8


def stage_grad_norms(model: PrestoV8) -> dict[str, float]:
    """Per-stage L2 gradient norms across all causal stages (for InteractionNode benchmarks)."""
    stage_prefixes = {
        "encoder": ("encoder.",),
        "binding": (
            "groove_",
            "q0_",
            "mhc_",
            "hl_kd_",
            "td50_hl_",
            "thermal_melt_",
        ),
        "processing": (
            "flank_",
            "proc_",
            "junc_",
            "ctx_encoder.",
            "default_enzyme_",
            "erap_kinetics.",
        ),
        "lab_digestion": ("lab_digestion_head.",),
        "presentation": (
            "pres_interact.",
            "pres_ctx_mod.",
            "pres_ctx_mod_open.",
            "pres_kd_",
            "pres_proc_",
            "presentation_",
            "reg_pres_",
            "allele_locus_expr_prior.",
        ),
        "ms_obs": (
            "ms_backbone.",
            "ms_adapter.",
            "ms_seq_encoder.",
            "ms_biophys_layer.",
            "ms_int_pres_slope_raw.",
        ),
        "recognition": (
            "missing_rec",
            "rec_pair_proj.",
            "unspecified_coreceptor",
            "no_coreceptor",
            "tcr_attn.",
            "tcr_pep_",
            "tcr_core_surf_",
            "nk_pep_",
            "nk_binding_out_emb",
            "q5_rim_encoder.",
            "recog_interact.",
            "recog_core_rel_pos.",
            "recog_kd_",
            "recog_proc_",
            "tcell_ordinal_head.",
        ),
        "readout": ("output_types.", "readout."),
    }
    sums = {k: 0.0 for k in stage_prefixes}
    grad_tensors: list[torch.Tensor] = []
    grad_stages: list[str] = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        matched: str | None = None
        for st, prefs in stage_prefixes.items():
            if name.startswith(prefs):
                matched = st
                break
        if matched is not None:
            grad_tensors.append(p.grad.detach())
            grad_stages.append(matched)
    if grad_tensors:
        # Single fused CUDA _foreach_norm + 1 bulk D2H transfer (0 per-param .item() stalls!)
        norms = torch._foreach_norm(grad_tensors, ord=2)
        sq_vals = torch.stack([n.float().pow(2) for n in norms]).cpu().tolist()
        for st, sq in zip(grad_stages, sq_vals, strict=True):
            sums[st] += float(sq)
    return {f"grad_{k}": round(math.sqrt(v), 4) for k, v in sums.items()}


def compute_lr(
    step: int,
    *,
    total_steps: int,
    lr: float,
    warmup_steps: int,
    lr_schedule: str = "cosine",
    min_lr_ratio: float = 0.05,
    wsd_decay_frac: float = 0.25,
) -> float:
    """Compute scalar learning rate for ``cosine`` or ``wsd`` (Warmup-Stable-Decay) schedules."""
    step_i = max(1, int(step))
    tot_i = max(1, int(total_steps))
    wu_i = max(1, int(warmup_steps))
    min_r = max(0.0, min(1.0, float(min_lr_ratio)))
    if step_i <= wu_i:
        return float(lr) * float(step_i) / float(wu_i)
    sched = str(lr_schedule or "cosine").strip().lower()
    if sched == "cosine":
        prog = min(1.0, max(0.0, float(step_i - wu_i) / float(max(1, tot_i - wu_i))))
        return float(lr) * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    if sched == "wsd":
        decay_f = max(0.01, min(0.80, float(wsd_decay_frac)))
        decay_steps = max(1, int(round(float(tot_i) * decay_f)))
        decay_start = max(wu_i, tot_i - decay_steps)
        if step_i <= decay_start:
            return float(lr)
        prog = min(1.0, max(0.0, float(step_i - decay_start) / float(max(1, tot_i - decay_start))))
        return float(lr) * (min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    raise ValueError(f"Unsupported lr_schedule={lr_schedule!r}; expected 'cosine' or 'wsd'")


def _classify_v8_param(
    model: PrestoV8,
    name: str,
    p: torch.nn.Parameter,
    *,
    decouple_bilinear: bool = False,
) -> tuple[str, bool]:
    """Return ``(bucket_tag, no_wd)`` for a trainable ``PrestoV8`` parameter."""
    q0_prefixes = (
        "q0_",
        "groove_",
    )
    ms_ded_prefixes = (
        "ms_backbone.",
        "ms_adapter.",
        "ms_seq_encoder.",
        "lab_digestion_head.",
        "ms_biophys_layer.",
    )
    has_ms_dedicated_bucket = bool(model.config.has_ms_adapter_or_dedicated)
    q14_prefixes = (
        "flank_",
        "proc_",
        "junc_",
        "dual_proc_gate.",
    ) + (() if has_ms_dedicated_bucket else ms_ded_prefixes)
    scalar_keys = (
        "pres_kd_slope",
        "pres_kd_center",
        "pres_proc_scale",
        "presentation_background_floor_logit",
        "presentation_basal_logit",
        "hl_kd_slope",
        "hl_kd_center",
        "td50_hl_slope",
        "td50_hl_center",
        "thermal_melt_tau",
        "recog_kd_slope",
        "recog_kd_center",
        "recog_proc_lift_scale",
        "endog_proc_weights_raw",
        "endog_proc_res_scale",
    )
    if any(k in name for k in scalar_keys):
        return ("scalar", True)
    if decouple_bilinear and "direct_bilinear." in name:
        return ("bilinear", True)
    is_ms_axis = name.startswith(
        ("output_types.ms_axis_emb.", "output_types.ms_axis_proj.", "ms_biophys_layer.weights.")
    )
    is_structural_prior = any(tok in name for tok in ("core_groove_gate", "allele_gate_v"))
    no_wd = (not is_ms_axis) and (
        p.ndim < 2
        or is_structural_prior
        or name.endswith(".bias")
        or "norm" in name.lower()
        or "emb" in name.lower()
        or name.startswith("output_types.")
    )
    if name.startswith(q0_prefixes):
        return ("q0", no_wd)
    if has_ms_dedicated_bucket and name.startswith(ms_ded_prefixes):
        return ("ms_dedicated", no_wd)
    if name.startswith(q14_prefixes):
        return ("q14_anchor", no_wd)
    return ("core", no_wd)


# Structural lookup tables & zero-init 2D residual/FiLM/log-var gates excluded from Muon
# (name-based so optimizer param-group partitioning is 100% invariant across checkpoint resumes).
_MUON_EXCLUDED_SUBSTRS: tuple[str, ...] = (
    "core_groove_gate",
    "allele_gate_u",
    "allele_gate_v",
    "mhc_s1_proj",
    "mhc_s2_proj",
    "n_exp_hbond_fuse.3",
    "c_exp_hbond_fuse.3",
    "film_gamma",
    "film_beta",
    "q5_rim_encoder.summary_mlp.4",
    "q5_rim_encoder.attn_out",
    "to_w_lv",
    "mod_w_lv",
)


def _is_muon_eligible(name: str, p: torch.nn.Parameter, bucket_tag: str, no_wd: bool) -> bool:
    """True for 2D hidden linear/attention matrices suited to Newton-Schulz orthogonalization.

    Excludes embeddings, norms, biases, 1D/3D+ tensors, bilinear lookup projections, output-type
    tables, sparse binding assay-offset calibration MLPs, structural contact-logit lookup tables,
    zero-initialized residual/FiLM/log-var gates, and narrow terminal heads
    (``min(shape) < 8``, whose scalar outputs would be distorted by unit-norm orthogonalization).
    """
    if no_wd or bucket_tag in ("scalar", "bilinear"):
        return False
    if p.ndim != 2 or min(p.shape) < 8:
        return False
    low = name.lower()
    if "emb" in low or "norm" in low or "rbf" in low or name.endswith(".bias"):
        return False
    if name.startswith(("output_types.", "aff_assay_offset", "aff_assay_pep_offset")):
        return False
    if any(tok in name for tok in _MUON_EXCLUDED_SUBSTRS):
        return False
    return True


def build_param_groups(
    model: PrestoV8,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    bilinear_lr_mult: float | None = None,
    bilinear_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build clean AdamW parameter groups for PrestoV8 (zero WD on norms/biases/scalars/embs)."""
    decouple_bilin = bilinear_lr_mult is not None
    buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        btag, no_wd = _classify_v8_param(model, name, p, decouple_bilinear=decouple_bilin)
        buckets[(btag, no_wd)].append(p)

    lr_mult_map = {
        "scalar": float(scalar_lr_mult),
        "bilinear": float(bilinear_lr_mult) if bilinear_lr_mult is not None else float(q0_lr_mult),
        "q0": float(q0_lr_mult),
        "q14_anchor": 1.0,
        "ms_dedicated": 1.0,
        "core": 1.0,
    }
    order = (
        ("scalar", True),
        ("bilinear", True),
        ("q0", False),
        ("q0", True),
        ("q14_anchor", False),
        ("q14_anchor", True),
        ("ms_dedicated", False),
        ("ms_dedicated", True),
        ("core", False),
        ("core", True),
    )
    groups: list[dict[str, Any]] = []
    for btag, no_wd in order:
        params = buckets.get((btag, no_wd))
        if not params:
            continue
        lm = lr_mult_map[btag]
        wd = (
            float(bilinear_weight_decay)
            if btag == "bilinear"
            else (0.0 if no_wd else float(weight_decay))
        )
        groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": wd,
            }
        )
    return groups


def build_muon_adamw_param_groups(
    model: PrestoV8,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    bilinear_lr_mult: float = 2.5,
    bilinear_weight_decay: float = 0.0,
    muon_lr_mult: float = 1.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition ``PrestoV8`` trainable parameters into ``(muon_groups, adamw_groups)``."""
    muon_buckets: dict[str, list[torch.nn.Parameter]] = defaultdict(list)
    adam_buckets: dict[tuple[str, bool], list[torch.nn.Parameter]] = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        btag, no_wd = _classify_v8_param(model, name, p, decouple_bilinear=True)
        if _is_muon_eligible(name, p, btag, no_wd):
            muon_buckets[btag].append(p)
        else:
            adam_buckets[(btag, no_wd)].append(p)

    lr_mult_map = {
        "scalar": float(scalar_lr_mult),
        "bilinear": float(bilinear_lr_mult),
        "q0": float(q0_lr_mult),
        "q14_anchor": 1.0,
        "ms_dedicated": 1.0,
        "core": 1.0,
    }
    muon_groups: list[dict[str, Any]] = []
    for btag in ("q0", "q14_anchor", "ms_dedicated", "core"):
        params = muon_buckets.get(btag)
        if not params:
            continue
        lm = lr_mult_map[btag] * float(muon_lr_mult)
        muon_groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": float(weight_decay),
            }
        )

    adamw_groups: list[dict[str, Any]] = []
    for btag, no_wd in (
        ("scalar", True),
        ("bilinear", True),
        ("q0", False),
        ("q0", True),
        ("q14_anchor", False),
        ("q14_anchor", True),
        ("ms_dedicated", False),
        ("ms_dedicated", True),
        ("core", False),
        ("core", True),
    ):
        params = adam_buckets.get((btag, no_wd))
        if not params:
            continue
        lm = lr_mult_map[btag]
        wd = (
            float(bilinear_weight_decay)
            if btag == "bilinear"
            else (0.0 if no_wd else float(weight_decay))
        )
        adamw_groups.append(
            {
                "params": params,
                "lr": float(lr) * lm,
                "lr_mult": lm,
                "group_tag": btag,
                "weight_decay": wd,
            }
        )
    return muon_groups, adamw_groups


class CompositeMuonAdamW(torch.optim.Optimizer):
    """Unified optimizer combining ``torch.optim.Muon`` (2D hidden matrices) and ``AdamW``.

    Shares the exact underlying ``param_groups`` dict references so LR schedulers,
    ``torch.amp.GradScaler``, ``zero_grad``, ``step``, and continuation ``state_dict`` /
    ``load_state_dict`` work identically to a standard single PyTorch optimizer.
    """

    def __init__(
        self,
        muon: torch.optim.Optimizer,
        adamw: torch.optim.Optimizer,
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.defaults = {}
        self.state = defaultdict(dict)
        self.param_groups = [*muon.param_groups, *adamw.param_groups]
        self._optimizer_step_pre_hooks = OrderedDict()
        self._optimizer_step_post_hooks = OrderedDict()
        self._optimizer_state_dict_pre_hooks = OrderedDict()
        self._optimizer_state_dict_post_hooks = OrderedDict()
        self._optimizer_load_state_dict_pre_hooks = OrderedDict()
        self._optimizer_load_state_dict_post_hooks = OrderedDict()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "composite_type": "muon_adamw",
            "muon": self.muon.state_dict(),
            "adamw": self.adamw.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("composite_type") != "muon_adamw":
            raise ValueError(
                f"Expected composite_type='muon_adamw', got {state_dict.get('composite_type')!r}"
            )
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])

    def summary(self) -> dict[str, int]:
        muon_t = sum(len(g["params"]) for g in self.muon.param_groups)
        muon_p = sum(p.numel() for g in self.muon.param_groups for p in g["params"])
        adam_t = sum(len(g["params"]) for g in self.adamw.param_groups)
        adam_p = sum(p.numel() for g in self.adamw.param_groups for p in g["params"])
        return {
            "muon_tensors": int(muon_t),
            "muon_params": int(muon_p),
            "adamw_tensors": int(adam_t),
            "adamw_params": int(adam_p),
        }


def build_optimizer(
    model: PrestoV8,
    *,
    optimizer_type: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    q0_lr_mult: float = 1.5,
    scalar_lr_mult: float = 4.0,
    adam_beta2: float = 0.999,
    bilinear_lr_mult: float | None = None,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    muon_adjust_lr_fn: str = "match_rms_adamw",
    fused_adamw: bool | None = None,
) -> torch.optim.Optimizer:
    """Build ``Presto`` optimizer (``adamw`` or hybrid ``muon_adamw``)."""
    opt_kind = str(optimizer_type or "adamw").strip().lower()
    use_fused = (
        HardwareRuntimePlanner.supports_fused_adamw_for_model(model)
        if fused_adamw is None
        else bool(fused_adamw)
    )
    betas = (0.9, float(adam_beta2))
    if opt_kind == "adamw":
        groups = build_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            q0_lr_mult=q0_lr_mult,
            scalar_lr_mult=scalar_lr_mult,
            bilinear_lr_mult=bilinear_lr_mult,
            bilinear_weight_decay=bilinear_weight_decay,
        )
        return torch.optim.AdamW(groups, betas=betas, fused=use_fused)
    if opt_kind == "muon_adamw":
        muon_cls: Any = getattr(torch.optim, "Muon", None)
        if muon_cls is None:
            raise RuntimeError(
                f"optimizer_type='muon_adamw' requires PyTorch with torch.optim.Muon "
                f"(found torch=={torch.__version__})"
            )
        eff_bilin_lm = 2.5 if bilinear_lr_mult is None else float(bilinear_lr_mult)
        muon_groups, adamw_groups = build_muon_adamw_param_groups(
            model,
            lr=lr,
            weight_decay=weight_decay,
            q0_lr_mult=q0_lr_mult,
            scalar_lr_mult=scalar_lr_mult,
            bilinear_lr_mult=eff_bilin_lm,
            bilinear_weight_decay=bilinear_weight_decay,
            muon_lr_mult=muon_lr_mult,
        )
        if not muon_groups:
            return torch.optim.AdamW(adamw_groups, betas=betas, fused=use_fused)
        muon_opt = muon_cls(
            muon_groups,
            lr=float(lr),
            weight_decay=float(weight_decay),
            momentum=float(muon_momentum),
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn=str(muon_adjust_lr_fn),
        )
        adamw_opt = torch.optim.AdamW(adamw_groups, betas=betas, fused=use_fused)
        return CompositeMuonAdamW(muon_opt, adamw_opt)
    raise ValueError(
        f"Unsupported optimizer_type={optimizer_type!r}; expected 'adamw' or 'muon_adamw'"
    )


# Backward-compatibility aliases
v8_stage_grad_norms = stage_grad_norms
compute_v8_lr = compute_lr
build_v8_param_groups = build_param_groups
build_v8_muon_adamw_param_groups = build_muon_adamw_param_groups
build_v8_optimizer = build_optimizer
