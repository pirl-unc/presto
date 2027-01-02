"""Authoritative stage-organized training recipe API (`TrainConfig`) for Presto V9 (#300/#306).

Pairs ``PrestoConfig`` (6-stage model architecture) with 4 orthogonal training configs
(``RunConfig``, ``OptimizerConfig``, ``SamplingConfig``, ``LossWeightsConfig``) whose
defaults match the canonical Presto V9 H100 recipe 1-to-1 across Python, CLI, local, and
remote execution backends.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
import math
from typing import Any

from ..models.config import (
    MODEL_SIZE_PRESETS,
    PrestoConfig,
    _SIZE_PRESET_ALIASES,
    _STAGE_TYPES,
)


@dataclass(frozen=True)
class RunConfig:
    """Execution, data-source, checkpointing, and hardware runtime knobs."""

    run_name: str = "presto_v9"
    size_preset: str = "M"
    hitlist_export_dir: str = ""
    local_data_dir: str = ""
    protected_embargo_file: str = ""
    comparison_panels: str = "auto"
    steps: int = 1000
    batch_size: int = 4096
    eval_every_steps: int = 500
    seed: int = 42
    resume_from: str = ""
    auto_resume: bool = False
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
    aux_every_k_steps: int = 1
    flank_dropout_p: float = 0.25
    apc_batch_size: int = 32
    apc_stratify_by_target: bool = True
    tcr_paired_batch_size: int = 16
    use_class2_short_curriculum: bool = True
    monoallelic_cls2_warmup_frac: float = 0.30
    class2_parent_length_fraction: float = 0.65
    parent_length_fraction: float = 0.55
    use_crystal_registers: bool = True
    k_uniform_decoys: int = 6
    k_uniform_final_decoys: int = 6
    hard_pool_size: int = 24
    k_hard_final: int = 2
    k_hard_cls2_max: int = -1
    hard_decoy_every_k_steps: int = 4
    hard_decoy_shared_bank_size: int = 128
    hard_decoy_prefilter_topk: int = 24
    exact_ligand_batch_size: int = 0
    use_source_expression: bool = False
    source_expression_matched_dropout: float = 0.50
    exclude_predicted_restriction: bool = True
    max_reference_year: int = 0
    include_unknown_reference_year: bool = False
    boost_cls2_ba: bool = False
    aff_qii_block_size: int = 0


@dataclass(frozen=True)
class LossWeightsConfig:
    """Active multi-task loss weights, FAMO balancing, contrast & indirect objectives."""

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
    # Opt-in scale-free indirect objectives
    indirect_ms_offset_tobit_weight: float = 0.0
    indirect_ms_bulk_same_protein_weight: float = 0.0
    indirect_ms_mhc_same_protein_weight: float = 0.0
    indirect_ms_rank_weight: float = 0.0
    indirect_ms_huber_weight: float = 0.0
    indirect_ms_rank_gauss_weight: float = 0.0
    indirect_ms_double_diff_weight: float = 0.0
    indirect_ms_asymmetric_lod_weight: float = 0.0
    indirect_proc_same_substrate_weight: float = 0.0
    indirect_proc_rank_weight: float = 0.0
    indirect_proc_rank_gauss_weight: float = 0.0
    indirect_proc_double_diff_weight: float = 0.0
    indirect_yeast_offset_weight: float = 0.0
    indirect_yeast_rank_weight: float = 0.0
    indirect_yeast_rank_gauss_weight: float = 0.0
    indirect_yeast_double_diff_weight: float = 0.0
    indirect_nk_rank_weight: float = 0.0
    indirect_nk_rank_gauss_weight: float = 0.0
    indirect_nk_double_diff_weight: float = 0.0
    dedup_indirect_raw_streams: bool = True


_TRAIN_SECTION_TYPES: dict[str, type[Any]] = {
    "run": RunConfig,
    "optimizer": OptimizerConfig,
    "sampling": SamplingConfig,
    "losses": LossWeightsConfig,
}

# Retired flags rejected cleanly with actionable migration hints (#306)
RETIRED_TRAIN_FLAGS: dict[str, str] = {
    "q0_arch": "Presto V9 uses sliding_softpocket_fixed unconditionally; remove --q0-arch.",
    "enable_identity_heads": "Identity heads were retired in Presto V9; remove this flag.",
    "teacher_distill_weight": "Teacher distillation was retired in Presto V9; remove this flag.",
    "mixed_affinity_dispersion": "Retired in Presto V9; remove --mixed-affinity-dispersion.",
    "topology_split_presentation": "Defeated in Wave L/M and retired; remove this flag.",
    "use_wave10_shards": "Always on for Hitlist v2 releases; remove --use-wave10-shards.",
    "use_wave11_shards": "Always on for Hitlist v2 releases; remove --use-wave11-shards.",
    "balanced_wave11_phys": "Always on for Hitlist v2 releases; remove --balanced-wave11-phys.",
    "separate_lab_digestion": "LabDigestionHead is always on in Presto V9; remove this flag.",
    "physical_mz_im": "PhysicalIonMobilityHead is always on in Presto V9; remove this flag.",
    "q5_tcr_kir_rim": "Q5RimEncoder is always on in Presto V9; remove this flag.",
    "direct_pocket_bilinear": "Always on in Presto V9; adjust --direct-bilinear-rank instead.",
    "dedicated_ms_encoder": (
        "Use --ms-encoder-mode {dedicated,shared,shared_rope_adapter,"
        "shared_rope_adapter_detach_fly}."
    ),
}


def _reject_retired_or_unknown(key: str) -> None:
    if key in RETIRED_TRAIN_FLAGS:
        raise ValueError(f"Retired training parameter {key!r}: {RETIRED_TRAIN_FLAGS[key]}")
    raise ValueError(f"Unknown TrainConfig parameter {key!r}")


def _checked_scalars(section: str, value: Any, section_type: type[Any]) -> Any:
    """Match the CLI's scalar schema. Accept JSON integers for floats and store them as floats."""
    if not isinstance(value, section_type):
        raise TypeError(
            f"Expected {section_type.__name__} for {section}, got {type(value).__name__}"
        )
    updates: dict[str, float] = {}
    for f in fields(value):
        expected = type(f.default)
        raw = getattr(value, f.name)
        if expected is float and type(raw) is int:
            raw = updates[f.name] = float(raw)
        if type(raw) is not expected:
            raise TypeError(
                f"Invalid TrainConfig field {section}.{f.name}: expected {expected.__name__}, "
                f"got {type(raw).__name__}"
            )
        if expected is float and not math.isfinite(raw):
            raise ValueError(f"Invalid TrainConfig field {section}.{f.name}: expected finite float")
    return replace(value, **updates) if updates else value


@dataclass(frozen=True)
class TrainConfig:
    """Complete, authoritative Presto V9 training recipe (`model` + 4 training stages)."""

    model: PrestoConfig = field(default_factory=PrestoConfig)
    run: RunConfig = field(default_factory=RunConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    losses: LossWeightsConfig = field(default_factory=LossWeightsConfig)

    def __post_init__(self) -> None:
        for name, cls in _TRAIN_SECTION_TYPES.items():
            object.__setattr__(self, name, _checked_scalars(name, getattr(self, name), cls))
        if not isinstance(self.model, PrestoConfig):
            raise TypeError("Expected PrestoConfig for model")
        stages = {}
        for name, cls in _STAGE_TYPES.items():
            stage = getattr(self.model, name)
            checked = _checked_scalars(f"model.{name}", stage, cls)
            if checked is not stage:
                stages[name] = checked
        if stages:
            object.__setattr__(self, "model", replace(self.model, **stages))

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
                if k in RETIRED_TRAIN_FLAGS:
                    _reject_retired_or_unknown(k)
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
            "schema_version": TRAIN_CONFIG_SCHEMA_VERSION,
            "model": self.model.to_dict(),
            "run": asdict(self.run),
            "optimizer": asdict(self.optimizer),
            "sampling": asdict(self.sampling),
            "losses": asdict(self.losses),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        """Reconstruct ``TrainConfig`` strictly, enforcing schema version & section types (#320)."""
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected Mapping for TrainConfig, got {type(data).__name__}")
        if "schema_version" in data:
            raw_sv = data["schema_version"]
            if (
                isinstance(raw_sv, bool)
                or not isinstance(raw_sv, int)
                or raw_sv not in SUPPORTED_TRAIN_CONFIG_SCHEMA_VERSIONS
            ):
                raise ValueError(
                    f"Unsupported TrainConfig schema_version={raw_sv!r}; "
                    f"supported versions: {sorted(SUPPORTED_TRAIN_CONFIG_SCHEMA_VERSIONS)}."
                )
        allowed_top = {"schema_version", "model", *_TRAIN_SECTION_TYPES.keys()}
        unknown_top = sorted(str(k) for k in data if k not in allowed_top)
        if unknown_top:
            raise ValueError(f"Unknown TrainConfig top-level keys: {unknown_top}")
        kwargs: dict[str, Any] = {}
        if "model" in data:
            raw_m = data["model"]
            if isinstance(raw_m, PrestoConfig):
                kwargs["model"] = raw_m
            elif isinstance(raw_m, Mapping):
                try:
                    kwargs["model"] = PrestoConfig.from_dict(raw_m)
                except (TypeError, ValueError) as exc:
                    raise type(exc)(f"Invalid TrainConfig section 'model': {exc}") from exc
            else:
                raise TypeError(
                    f"Invalid TrainConfig section 'model': expected mapping or PrestoConfig, "
                    f"got {type(raw_m).__name__}"
                )
        for sec_name, sec_cls in _TRAIN_SECTION_TYPES.items():
            if sec_name not in data:
                continue
            raw_s = data[sec_name]
            if isinstance(raw_s, sec_cls):
                kwargs[sec_name] = raw_s
            elif isinstance(raw_s, Mapping):
                valid_f = {f.name for f in fields(sec_cls)}
                for k in raw_s:
                    ks = str(k)
                    if ks not in valid_f:
                        if ks in RETIRED_TRAIN_FLAGS:
                            raise ValueError(
                                f"Retired TrainConfig field '{sec_name}.{ks}': "
                                f"{RETIRED_TRAIN_FLAGS[ks]}"
                            )
                        raise ValueError(f"Unknown TrainConfig field '{sec_name}.{ks}'")
                kwargs[sec_name] = sec_cls(**dict(raw_s))
            else:
                raise TypeError(
                    f"Invalid TrainConfig section '{sec_name}': expected mapping or "
                    f"{sec_cls.__name__}, got {type(raw_s).__name__}"
                )
        return cls(**kwargs)

    def validate_for_launch(self) -> None:
        """Side-effect-free launch validator shared by CLI, preflight, and worker (#319).

        Does not touch the local filesystem so remote-only release specs remain valid.
        """
        release_spec = str(self.run.hitlist_export_dir or "").strip().rstrip("/")
        if not release_spec:
            raise ValueError(
                "Missing required --hitlist-export-dir pointing to a Hitlist v2 release "
                "(--local-data-dir is only an optional search root, not a release path)."
            )
        if str(self.run.resume_from or "").strip() and str(self.run.warm_start_from or "").strip():
            raise ValueError(
                "Pass at most one of --resume-from (full continuation) or "
                "--warm-start-from (weights-only)."
            )
        if self.run.steps < 1:
            raise ValueError(f"--steps must be >= 1, got {self.run.steps!r}")
        if self.run.batch_size < 1:
            raise ValueError(f"--batch-size must be >= 1, got {self.run.batch_size!r}")
        if self.run.eval_every_steps < 1:
            raise ValueError(
                f"--eval-every-steps must be >= 1 (positive evaluation interval required), "
                f"got {self.run.eval_every_steps!r}"
            )
        if bool(self.sampling.stratified_primary_sampling):
            strat_mode = str(self.sampling.primary_stratify_mode or "exogenous").strip().lower()
            if strat_mode not in ("exogenous", "legacy"):
                raise ValueError(
                    "primary_stratify_mode must be 'exogenous' or 'legacy', "
                    f"got {self.sampling.primary_stratify_mode!r}"
                )
        if self.sampling.exact_ligand_batch_size < 0:
            raise ValueError(
                f"--exact-ligand-batch-size must be >= 0, "
                f"got {self.sampling.exact_ligand_batch_size!r}"
            )
        if self.sampling.exact_ligand_batch_size:
            if (
                self.sampling.use_shared_bank_negatives
                or self.sampling.pool_cap_mode != "uncapped"
                or self.sampling.k_hard_cls2_max >= 0
                or (
                    self.sampling.k_uniform_decoys,
                    self.sampling.k_uniform_final_decoys,
                    self.sampling.k_hard_final,
                    self.sampling.hard_decoy_every_k_steps,
                )
                != (6, 6, 2, 1)
            ):
                raise ValueError(
                    "Exact ligand traversal requires uncapped Hitlist V8, no listwise bank, "
                    "and fixed 6+2+2 decoys mined every step"
                )

    @classmethod
    def from_runner_kwargs(cls, kwargs: Mapping[str, Any]) -> TrainConfig:
        """Construct a validated ``TrainConfig`` from flat runner kwargs (strict)."""
        size = kwargs.get("size_preset", "M")
        if not isinstance(size, str):
            raise TypeError(f"Invalid run.size_preset: expected str, got {type(size).__name__}")
        base = cls.preset(size)
        updates: dict[str, Any] = {}
        dim_keys = {"d_model", "n_layers", "n_heads", "d_ff", "d_ctx"}
        for k, v in kwargs.items():
            if k == "size_preset":
                continue
            if k in dim_keys and type(v) is int and v <= 0:
                continue  # 0 means inherit from size_preset
            if k == "bilinear_lr_mult" and v is None:
                updates[k] = 0.0
                continue
            updates[k] = v
        return base.with_updates(**updates)

    def to_runner_kwargs(self) -> dict[str, Any]:
        """Flatten 1-to-1 into kwargs accepted by ``scripts.runplz_presto_v6.run_presto_v6``."""
        bb = self.model.backbone
        bc = self.model.binding
        pc = self.model.processing
        prc = self.model.presentation
        msc = self.model.mass_spec
        rc = self.model.recognition
        return {
            **asdict(self.run),
            **asdict(self.optimizer),
            **asdict(self.sampling),
            **asdict(self.losses),
            # Complete Stage 0..5 model knobs (zero dropped fields!)
            "d_model": bb.d_model,
            "n_layers": bb.n_layers,
            "n_heads": bb.n_heads,
            "d_ff": bb.d_ff,
            "d_ctx": bb.d_ctx,
            "max_length": bb.max_length,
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
            "mod_bound": bc.mod_bound,
            "use_mechanistic_erap_module": pc.mechanistic_erap,
            "erap_max_precursor_ext": pc.erap_max_precursor_ext,
            "flank_window": pc.flank_window,
            "bag_agg_mode": prc.bag_agg_mode,
            "register_preserving_presentation": prc.register_preserving,
            "pres_wt_delta_bound": prc.wt_delta_bound,
            "loading_half_max_kd_nm_init": prc.loading_half_max_kd_nm,
            "ms_encoder_mode": msc.encoder_mode,
            "charge_dropout_p": msc.charge_dropout_p,
            "core_relative_recognition": rc.core_relative,
            "tcr_pep_surface_mode": rc.tcr_surface_mode,
            "n_tcr_slots": rc.n_tcr_slots,
        }

    def to_cli_args(self, *, include_defaults: bool = False) -> list[str]:
        """Emit concise CLI flags for ``presto train`` / ``runplz_presto_v6.py``."""
        cur = self.to_runner_kwargs()
        ref = TrainConfig.preset(self.run.size_preset).to_runner_kwargs()
        args: list[str] = []
        for k, v in cur.items():
            if not include_defaults and k != "size_preset" and v == ref.get(k):
                continue
            flag = "--" + k.replace("_", "-")
            if isinstance(v, bool):
                args.append(flag if v else "--no-" + k.replace("_", "-"))
            elif v != "" or include_defaults:
                args.extend([flag, str(v)])
        return args

    @classmethod
    def build_arg_parser(
        cls,
        *,
        prog: str = "presto train",
        add_backend_option: bool = False,
        add_preflight_option: bool = False,
    ) -> argparse.ArgumentParser:
        """Build an authoritative ``ArgumentParser`` directly from ``TrainConfig``'s schema."""
        parser = argparse.ArgumentParser(
            prog=prog,
            description=(
                "Train Presto V9 on a Hitlist v2 release. Ordinary usage requires only "
                "--hitlist-export-dir, --size-preset, --steps, --seed, and --run-name; "
                "all stage design overrides are exposed explicitly below."
            ),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        if add_backend_option:
            parser.add_argument(
                "--backend",
                choices=("auto", "remote", "local"),
                default="auto",
                help=(
                    "Execution backend: 'remote' dispatches via runplz/Modal (.remote), "
                    "'local' runs in-process, 'auto' uses remote if available else local."
                ),
            )
        if add_preflight_option:
            parser.add_argument(
                "--preflight",
                action="store_true",
                default=False,
                help=(
                    "Verify the Hitlist v2 release, split protection, and requested comparison "
                    "panels locally, print the resolved config manifest, and exit cleanly."
                ),
            )

        defaults = cls.preset("M").to_runner_kwargs()
        for k, default_val in defaults.items():
            flag = "--" + k.replace("_", "-")
            if isinstance(default_val, bool):
                parser.add_argument(
                    flag,
                    dest=k,
                    action=argparse.BooleanOptionalAction,
                    default=argparse.SUPPRESS,
                    help=f"(default: {default_val})",
                )
            elif isinstance(default_val, int):
                parser.add_argument(
                    flag,
                    dest=k,
                    type=int,
                    default=argparse.SUPPRESS,
                    help=f"(default: {default_val})",
                )
            elif isinstance(default_val, float):
                parser.add_argument(
                    flag,
                    dest=k,
                    type=float,
                    default=argparse.SUPPRESS,
                    help=f"(default: {default_val})",
                )
            else:
                parser.add_argument(
                    flag,
                    dest=k,
                    type=str,
                    default=argparse.SUPPRESS,
                    help=f"(default: {default_val!r})",
                )
        return parser

    @classmethod
    def parse_cli_args(
        cls,
        argv: Sequence[str],
        *,
        prog: str = "presto train",
        add_backend_option: bool = False,
        add_preflight_option: bool = False,
    ) -> tuple[TrainConfig, dict[str, Any], argparse.ArgumentParser]:
        """Single shared CLI parser -> ``(TrainConfig, extra_opts, parser)`` (#300, #319)."""
        parser = cls.build_arg_parser(
            prog=prog,
            add_backend_option=add_backend_option,
            add_preflight_option=add_preflight_option,
        )
        # Give actionable migration errors before argparse rejects retired flags generically
        for tok in argv:
            if tok.startswith("--"):
                raw_name = tok[2:].split("=", 1)[0]
                if raw_name.startswith("no-"):
                    raw_name = raw_name[3:]
                key = raw_name.replace("-", "_")
                if key in RETIRED_TRAIN_FLAGS:
                    raise ValueError(f"Retired flag --{raw_name}: {RETIRED_TRAIN_FLAGS[key]}")
        ns = parser.parse_args(list(argv))
        supplied = dict(vars(ns))
        extras: dict[str, Any] = {}
        if add_backend_option:
            extras["backend"] = str(supplied.pop("backend", "auto"))
        if add_preflight_option:
            extras["preflight"] = bool(supplied.pop("preflight", False))
        size = str(supplied.get("size_preset") or "M")
        overrides = {k: v for k, v in supplied.items() if k != "size_preset"}
        cfg = cls.preset(size, **overrides)
        return cfg, extras, parser

    @classmethod
    def from_cli_args(
        cls,
        argv: Sequence[str],
        *,
        prog: str = "presto train",
    ) -> TrainConfig:
        """Parse CLI arguments strictly into a validated ``TrainConfig`` (zero dispatch)."""
        cfg, _, _ = cls.parse_cli_args(argv, prog=prog)
        return cfg


TRAIN_CONFIG_SCHEMA_VERSION: int = 2
SUPPORTED_TRAIN_CONFIG_SCHEMA_VERSIONS: frozenset[int] = frozenset({2})


__all__ = [
    "LossWeightsConfig",
    "OptimizerConfig",
    "RETIRED_TRAIN_FLAGS",
    "RunConfig",
    "SUPPORTED_TRAIN_CONFIG_SCHEMA_VERSIONS",
    "SamplingConfig",
    "TRAIN_CONFIG_SCHEMA_VERSION",
    "TrainConfig",
]
