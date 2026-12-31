"""Coherent stage-organized training recipe API (`TrainConfig`) for Presto V9.

Pairs ``PrestoConfig`` (6-stage model architecture) with 4 orthogonal training configs
(``RunConfig``, ``OptimizerConfig``, ``SamplingConfig``, ``LossWeightsConfig``) whose
defaults match the canonical Presto V9 H100 recipe (Muon+AdamW, WSD schedule, 50:1 shared-bank
negatives, uncapped cyclic stratified pools, tensor collation, protected-core FAMO, structural
priors).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from ..models.v8_config import (
    MODEL_SIZE_PRESETS,
    PrestoConfig,
    _SIZE_PRESET_ALIASES,
)


@dataclass(frozen=True)
class RunConfig:
    """Execution, data-source, checkpointing, and hardware runtime knobs."""

    run_name: str = "presto_v9"
    size_preset: str = "M"
    hitlist_export_dir: str = ""
    local_data_dir: str = ""
    protected_embargo_file: str = ""
    steps: int = 1000
    batch_size: int = 4096
    eval_every_steps: int = 500
    seed: int = 42
    resume_from: str = ""
    auto_resume: bool = True
    warm_start_from: str = ""
    sync_volume: bool = True
    use_fp16_amp: bool = True
    use_torch_compile: bool = True
    torch_compile_mode: str = "default"
    disable_cudnn_sdpa: bool = True
    init_structural_priors: bool = True


@dataclass(frozen=True)
class OptimizerConfig:
    """Muon+AdamW optimizer and WSD/cosine learning-rate schedule parameters."""

    optimizer_type: str = "muon_adamw"
    lr: float = 8.0e-4
    warmup_steps: int = 100
    lr_schedule: str = "wsd"
    wsd_decay_frac: float = 0.30
    adam_beta2: float = 0.95
    bilinear_lr_mult: float = 2.5
    bilinear_weight_decay: float = 0.0
    muon_momentum: float = 0.95
    muon_lr_mult: float = 1.0


@dataclass(frozen=True)
class SamplingConfig:
    """Corpus sampling, shared-bank 50:1 negatives, auxiliary batching, and hygiene."""

    pool_cap_mode: str = "uncapped"
    cyclic_epoch_sampling: bool = True
    stratified_primary_sampling: bool = True
    primary_stratify_mode: str = "exogenous"
    primary_stratify_power: float = 0.70
    class1_quant_stratify_power: float = 0.80
    elut_i_mono_frac: float = 0.35
    scale_aux_with_batch_size: bool = True
    use_untyped_elution_ms: bool = True
    use_multipass_recipe: bool = True
    use_tensor_collation: bool = True
    use_shared_bank_negatives: bool = True
    shared_bank_k_neg: int = 50
    shared_bank_hard_k: int = 8
    shared_bank_size: int = 56
    shared_bank_disjoint_sets: int = 500
    fast_peptide_ms_batch_size: int = 2048
    aux_every_k_steps: int = 2
    flank_dropout_p: float = 0.25
    apc_batch_size: int = 32
    apc_stratify_by_target: bool = True
    tcr_paired_batch_size: int = 16
    use_class2_short_curriculum: bool = True
    monoallelic_cls2_warmup_frac: float = 0.30
    class2_parent_length_fraction: float = 0.65
    use_crystal_registers: bool = True
    use_source_expression: bool = False
    source_expression_matched_dropout: float = 0.50
    exclude_predicted_restriction: bool = True
    max_reference_year: int = 0
    include_unknown_reference_year: bool = False
    exact_ligand_batch_size: int = 0


@dataclass(frozen=True)
class LossWeightsConfig:
    """Active multi-task loss weights, FAMO balancing, and contrast regularizers."""

    unified_famo: bool = True
    protected_core_famo: bool = True
    split_affinity_by_class: bool = False
    tobit_beta_nll: float = 0.5
    fast_peptide_ms_weight: float = 0.35
    ms_physics_direct_weight: float = 0.25
    core_align_weight: float = 0.10
    binder_reg_entropy_weight: float = 0.020
    binder_reg_entropy_start_frac: float = 0.35
    binder_reg_entropy_open_only: bool = True
    nested_consistency_weight: float = 0.15
    nested_kd_weight: float = 1.0
    nested_register_kl_weight: float = 1.0
    nested_batch_pairs: int = 24
    quant_allele_diff_weight: float = 0.20
    quant_allele_diff_pairs_i: int = 12
    quant_allele_diff_pairs_ii: int = 24
    quant_allele_diff_hard_frac: float = 0.65
    allele_swap_weight: float = 0.08
    allele_swap_temperature: float = 0.50
    allele_swap_margin: float = 1.5
    coreceptor_swap_weight: float = 0.08
    enzyme_contrast_weight: float = 0.10
    tcr_infonce_weight: float = 0.15
    quant_pairwise_weight: float = 0.35
    aff_offset_l2_weight: float = 0.02
    pres_residual_l2_weight: float = 0.02
    tcell_mod_l2_weight: float = 0.03


_TRAIN_SECTION_TYPES: dict[str, type[Any]] = {
    "run": RunConfig,
    "optimizer": OptimizerConfig,
    "sampling": SamplingConfig,
    "losses": LossWeightsConfig,
}


@dataclass(frozen=True)
class TrainConfig:
    """Complete, self-documenting Presto V9 training recipe (`model` + 4 training stages)."""

    model: PrestoConfig = field(default_factory=PrestoConfig)
    run: RunConfig = field(default_factory=RunConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    losses: LossWeightsConfig = field(default_factory=LossWeightsConfig)

    @classmethod
    def preset(cls, size: str = "M", **overrides: Any) -> TrainConfig:
        """Create a modern V9 ``TrainConfig`` sized to ``XS``/``S``/``M``/``L``/``XL``."""
        norm = _SIZE_PRESET_ALIASES.get(str(size), str(size))
        if norm not in MODEL_SIZE_PRESETS:
            valid = ", ".join(sorted(MODEL_SIZE_PRESETS))
            raise ValueError(f"Unknown size preset {size!r}; choose from: {valid}")
        base = cls(
            model=PrestoConfig.preset(norm),
            run=RunConfig(size_preset=norm),
        )
        return base.with_updates(**overrides) if overrides else base

    def with_updates(self, **overrides: Any) -> TrainConfig:
        """Update sections or flat parameters cleanly across model and training sub-configs."""
        if not overrides:
            return self
        section_fields: dict[str, set[str]] = {
            name: {f.name for f in fields(cls_t)} for name, cls_t in _TRAIN_SECTION_TYPES.items()
        }
        top_updates: dict[str, Any] = {}
        sec_updates: dict[str, dict[str, Any]] = {}
        model_updates: dict[str, Any] = {}
        for k, v in overrides.items():
            if k == "model":
                if not isinstance(v, PrestoConfig):
                    raise TypeError(f"Expected PrestoConfig for 'model', got {type(v).__name__}")
                top_updates["model"] = v
            elif k in _TRAIN_SECTION_TYPES:
                if not isinstance(v, _TRAIN_SECTION_TYPES[k]):
                    raise TypeError(
                        f"Expected {_TRAIN_SECTION_TYPES[k].__name__} for {k!r}, "
                        f"got {type(v).__name__}"
                    )
                top_updates[k] = v
            else:
                matched_sec = next((s for s, fset in section_fields.items() if k in fset), None)
                if matched_sec is not None:
                    sec_updates.setdefault(matched_sec, {})[k] = v
                else:
                    model_updates[k] = v
        if model_updates:
            base_m = top_updates.get("model", self.model)
            top_updates["model"] = base_m.with_updates(**model_updates)
        for sec_name, fld_dict in sec_updates.items():
            base_s = top_updates.get(sec_name, getattr(self, sec_name))
            top_updates[sec_name] = replace(base_s, **fld_dict)
        return replace(self, **top_updates)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a clean JSON-compatible nested dict."""
        return {
            "schema_version": 2,
            "model": self.model.to_dict(),
            "run": asdict(self.run),
            "optimizer": asdict(self.optimizer),
            "sampling": asdict(self.sampling),
            "losses": asdict(self.losses),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        """Reconstruct ``TrainConfig`` from ``to_dict()`` output."""
        kwargs: dict[str, Any] = {}
        if isinstance(data.get("model"), Mapping):
            kwargs["model"] = PrestoConfig.from_dict(data["model"])
        elif isinstance(data.get("model"), PrestoConfig):
            kwargs["model"] = data["model"]
        for sec_name, sec_cls in _TRAIN_SECTION_TYPES.items():
            raw_s = data.get(sec_name)
            if isinstance(raw_s, sec_cls):
                kwargs[sec_name] = raw_s
            elif isinstance(raw_s, Mapping):
                valid_f = {f.name for f in fields(sec_cls)}
                kwargs[sec_name] = sec_cls(**{k: v for k, v in raw_s.items() if k in valid_f})
        return cls(**kwargs)

    def to_runner_kwargs(self) -> dict[str, Any]:
        """Flatten into kwargs accepted directly by ``scripts.runplz_presto_v6.run_presto_v6``."""
        bb = self.model.backbone
        bc = self.model.binding
        pc = self.model.processing
        prc = self.model.presentation
        msc = self.model.mass_spec
        rc = self.model.recognition
        out: dict[str, Any] = {
            **asdict(self.run),
            **asdict(self.optimizer),
            **asdict(self.sampling),
            **asdict(self.losses),
            # Explicit model design knobs
            "d_model": bb.d_model,
            "n_layers": bb.n_layers,
            "n_heads": bb.n_heads,
            "d_ff": bb.d_ff,
            "dropout": bb.dropout,
            "sequence_pos_encoding": bb.pos_encoding,
            "conformer_kernel_size": bb.conformer_kernel_size,
            "use_qk_norm": bb.use_qk_norm,
            "use_rmsnorm": bb.use_rmsnorm,
            "groove_grid_mode": bc.groove_grid_mode,
            "pfr_pos_mode": bc.pfr_pos_mode,
            "groove_3d_contact_bias": bc.groove_3d_contact_bias,
            "direct_bilinear_rank": bc.direct_bilinear_rank,
            "boltzmann_kd_residual_bound": bc.kd_residual_bound,
            "half_life_kinetic_residual_bound": bc.half_life_residual_bound,
            "thermodynamic_thermal_anchor": bc.thermal_anchor,
            "thermal_residual_bound": bc.thermal_residual_bound,
            "groove_topology_dropout_p": bc.groove_topology_dropout_p,
            "aff_fluor_open_bound": bc.aff_fluor_open_bound,
            "use_mechanistic_erap_module": pc.mechanistic_erap,
            "bag_agg_mode": prc.bag_agg_mode,
            "register_preserving_presentation": prc.register_preserving,
            "pres_wt_delta_bound": prc.wt_delta_bound,
            "loading_half_max_kd_nm_init": prc.loading_half_max_kd_nm,
            "ms_encoder_mode": msc.encoder_mode,
            "core_relative_recognition": rc.core_relative,
            "tcr_pep_surface_mode": rc.tcr_surface_mode,
        }
        return out

    def to_cli_args(self, *, include_defaults: bool = False) -> list[str]:
        """Emit concise CLI flags for ``runplz_presto_v6.py`` (diffed against defaults)."""
        cur = self.to_runner_kwargs()
        ref = TrainConfig.preset(self.run.size_preset).to_runner_kwargs()
        args: list[str] = []
        for k, v in cur.items():
            if not include_defaults and k != "size_preset" and v == ref.get(k):
                continue
            flag = "--" + k.replace("_", "-")
            if isinstance(v, bool):
                args.append(flag if v else "--no-" + k.replace("_", "-"))
            elif v != "":
                args.extend([flag, str(v)])
        return args


__all__ = [
    "LossWeightsConfig",
    "OptimizerConfig",
    "RunConfig",
    "SamplingConfig",
    "TrainConfig",
]
