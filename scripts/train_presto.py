"""Presto Backend-Agnostic Training & Full Held-Out Validation Runner (via ``runplz``).

Trains the 6-stage, zero-sidecar ``Presto`` (model_version='9.0') from scratch across any
``runplz>=5.0.0`` backend or locally via ``presto train``:

  - CLI:          ``presto train --hitlist-export-dir PATH --size-preset M --steps 2400``
  - Google Colab: ``PRESTO_GPU=L4 runplz colab scripts/train_presto.py ...``
  - Modal GPU:    ``PRESTO_GPU=H100! runplz modal scripts/train_presto.py ...``
  - Local Docker: ``runplz local scripts/train_presto.py ...``

Supports built-in scaling presets (``XS``, ``S``, ``M``, ``L``, ``XL``) via ``TrainConfig``
plus immutable run identities (#212), collision-safe full-state name-keyed continuation
resume vs. weights-only warm-start (#211, #310), canonical unit-aware & method-aware
evaluation (#203, #205, #209, #210), and explicit corpus/holdout manifests (#213).
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
import gzip
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import TYPE_CHECKING, Any, Sequence

from presto.training.runner_allocation import (
    RunnerBatchAllocationConfig as RunnerBatchAllocationConfig,
    RunnerBatchAllocator as RunnerBatchAllocator,
    StepStreamAllocation as StepStreamAllocation,
    _training_attention as _training_attention,
    compute_aux_batch_scale as compute_aux_batch_scale,
    resolve_pool_cap_limits as resolve_pool_cap_limits,
    sample_auxiliary_streams_for_step as sample_auxiliary_streams_for_step,
    sample_fast_peptide_ms_for_step as sample_fast_peptide_ms_for_step,
    summarize_batch_input_output_coverage as summarize_batch_input_output_coverage,
)
from presto.training.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION as CHECKPOINT_SCHEMA_VERSION,
    CORPUS_MODE as CORPUS_MODE,
    EXP_NAME as EXP_NAME,
    PPV_EXP_NAME as PPV_EXP_NAME,
    SIZE_PRESETS as SIZE_PRESETS,
    VAL_PARQUET_VOL_DIR as VAL_PARQUET_VOL_DIR,
    VOLUME_NAME as VOLUME_NAME,
    WAVE9B_VOL_DIR as WAVE9B_VOL_DIR,
    WAVE11_VOL_DIR as WAVE11_VOL_DIR,
    CheckpointLookupError as CheckpointLookupError,
    VolumeUnavailableError as VolumeUnavailableError,
    _detect_backend as _detect_backend,
    determine_pending_eval_step as determine_pending_eval_step,
    fetch_volume_file_safe as fetch_volume_file_safe,
    init_modal_volume as init_modal_volume,
    resolve_auto_resume_checkpoint as resolve_auto_resume_checkpoint,
    resolve_model_config as resolve_model_config,
    resolve_run_identity as resolve_run_identity,
    resolve_v6_model_config as resolve_v6_model_config,
    restore_checkpoint as restore_checkpoint,
    restore_v6_checkpoint as restore_v6_checkpoint,
    run_durable_evaluation_step as run_durable_evaluation_step,
    save_checkpoint as save_checkpoint,
    save_v6_checkpoint as save_v6_checkpoint,
    upsert_val_trajectory_record as upsert_val_trajectory_record,
)
from presto.training.eval_suites import (
    _canonicalize_stability_value_unit as _canonicalize_stability_value_unit,
    _catalog_mhc as _catalog_mhc,
    _load_wave11_phys_val_fallback as _load_wave11_phys_val_fallback,
    _sortable_identity_token as _sortable_identity_token,
    evaluate_suites as evaluate_suites,
    evaluate_v6_suites as evaluate_v6_suites,
    merge_stability_supplements as merge_stability_supplements,
    resolve_part_b_inputs as resolve_part_b_inputs,
    stability_record_identity_keys as stability_record_identity_keys,
    validate_part_b_suite as validate_part_b_suite,
)

_CANONICAL_SAVE_CHECKPOINT = save_checkpoint


def _load_runplz_bindings() -> tuple[Any, Any, Any, Any]:
    try:
        mod = importlib.import_module("runplz")
        return mod.App, mod.ColabConfig, mod.Image, mod.ModalConfig
    except ModuleNotFoundError:

        class _StubBuilder:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def __getattr__(self, _name: str) -> Any:
                return lambda *_a, **_kw: self

        class _StubApp(_StubBuilder):
            def function(self, *_args: Any, **_kwargs: Any) -> Any:
                return lambda fn: fn

            def local_entrypoint(self, *_args: Any, **_kwargs: Any) -> Any:
                return lambda fn: fn

        class _StubImage(_StubBuilder):
            @classmethod
            def from_registry(cls, *_args: Any, **_kwargs: Any) -> _StubImage:
                return cls()

        return _StubApp, _StubBuilder, _StubImage, _StubBuilder


App, ColabConfig, Image, ModalConfig = _load_runplz_bindings()

if TYPE_CHECKING:
    from presto.data.modular import MHCInput

REQUESTED_GPU = (
    os.environ.get("PRESTO_GPU")
    or os.environ.get("PRESTO_MODAL_GPU")
    or os.environ.get("PRESTO_COLAB_GPU")
    or "L4"
)
_GPU_UPPER = REQUESTED_GPU.upper()
_MIN_VRAM_GB = (
    75
    if ("H100" in _GPU_UPPER or "H200" in _GPU_UPPER or "A100-80" in _GPU_UPPER)
    else (38 if "A100" in _GPU_UPPER else (14 if "T4" in _GPU_UPPER else 20))
)
_COLAB_HIGH_MEM = "A100" not in _GPU_UPPER and "H100" not in _GPU_UPPER

_REPO_EXCLUDES = (
    ".git",
    ".claude",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "artifacts",
    "experiments",
    "modal_runs",
    "brev_runs",
    "out",
    "output",
    "figures",
    "tasks",
    "tests",
    "docs",
    "site",
    "build",
    "data/iedb",
    "data/vdjdb",
    "data/imgt",
    "data/ipd_mhc",
    "data/10x",
    "data/mcpas",
    "data/stcrdab",
    "data/joint-apc-*",
    "data/shared-presentation-*",
    "data/presentation-*",
    "data/reference",
    "*.pt",
    "*.ckpt",
    "*.npz",
    "*.parquet",
    "*.jsonl",
    "*.jsonl.gz",
    "*.tsv",
    "*.zip",
    "*.tar.gz",
    "*.png",
    "*.pdf",
    "*.svg",
)


def _resolve_local_modal_env() -> dict[str, str]:
    tid = os.environ.get("MODAL_TOKEN_ID", "").strip()
    tsec = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if tid and tsec:
        return {"MODAL_TOKEN_ID": tid, "MODAL_TOKEN_SECRET": tsec}
    cfg = Path.home() / ".modal.toml"
    if not cfg.exists():
        return {}
    if sys.version_info < (3, 11):
        return {}
    try:
        import tomllib

        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
        for prof in data.values():
            if isinstance(prof, dict) and prof.get("token_id") and prof.get("token_secret"):
                if prof.get("active"):
                    return {
                        "MODAL_TOKEN_ID": str(prof["token_id"]),
                        "MODAL_TOKEN_SECRET": str(prof["token_secret"]),
                    }
        for prof in data.values():
            if isinstance(prof, dict) and prof.get("token_id") and prof.get("token_secret"):
                return {
                    "MODAL_TOKEN_ID": str(prof["token_id"]),
                    "MODAL_TOKEN_SECRET": str(prof["token_secret"]),
                }
    except Exception:
        return {}
    return {}


_BASE_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PRESTO_MODAL_VOLUME": VOLUME_NAME,
    "PRESTO_GPU": REQUESTED_GPU,
    "PRESTO_MODAL_GPU": REQUESTED_GPU,
    "PRESTO_COLAB_GPU": REQUESTED_GPU,
    **_resolve_local_modal_env(),
}

image = (
    Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .apt_install("g++")
    .pip_install(
        "runplz>=5.0.0",
        "modal>=1.1,<2",
        "pyyaml",
        "orjson",
        "pyarrow",
        "mhcgnomes>=3.107.2",
        "mhcseqs>=2.63.0",
        "scipy",
        "scikit-learn",
        "psutil",
    )
    .run_commands("mhcseqs data install catalog")
    .pip_install_local_dir(".", editable=True)
)

app = App(
    "presto-unified-causal-dag",
    modal_config=ModalConfig(
        detach=False,
        exclude=_REPO_EXCLUDES,
    ),
    colab_config=ColabConfig(
        auth="oauth2",
        high_mem=_COLAB_HIGH_MEM,
        fallback_to_standard_mem=True,
        on_finish="stop",
        max_runtime_seconds=36000,
        exclude=_REPO_EXCLUDES,
    ),
)


_USE_MODAL_VOLUME_MOUNT = os.environ.get("PRESTO_MOUNT_VOLUME", "").strip().lower() in (
    "1",
    "true",
    "yes",
) or ("modal" in sys.argv[:3] and "colab" not in sys.argv[:3])
_VOLUMES = {"/out": VOLUME_NAME} if _USE_MODAL_VOLUME_MOUNT else None

_RUN_ID_NON_HPARAM_KEYS: frozenset[str] = frozenset(
    {
        "run_name",
        "size_preset",
        "seed",
        "d_model",
        "n_layers",
        "n_heads",
        "d_ff",
        "d_ctx",
        "local_data_dir",
        "comparison_panels",
        "sync_volume",
        "resume_from",
        "auto_resume",
        "warm_start_from",
        "eval_every_steps",
        "use_torch_compile",
        "torch_compile_mode",
        "use_fp16_amp",
        "hitlist_export_dir",
    }
)
_RUN_ID_ALWAYS_KEYS: tuple[str, ...] = (
    "pool_cap_mode",
    "steps",
    "batch_size",
    "lr",
    "warmup_steps",
    "allele_swap_weight",
    "allele_swap_temperature",
    "allele_swap_margin",
)


def _run_presto_v6_defaults() -> dict[str, Any]:
    raw_fn = getattr(run_presto_v6, "fn", getattr(run_presto_v6, "__wrapped__", run_presto_v6))
    return {
        name: param.default
        for name, param in inspect.signature(raw_fn).parameters.items()
        if param.default is not inspect.Parameter.empty
    }


def build_run_id_extra_config(
    params: Mapping[str, Any],
    *,
    v8_q0_arch: str = "sliding_softpocket_fixed",
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build collision-safe run-identity config by diffing ALL hyperparameters against defaults.

    Automatically hashes every non-default training/model/loss/data flag of ``run_presto_v6``
    (excluding only infra/runtime/eval knobs in ``_RUN_ID_NON_HPARAM_KEYS``) so adding a new
    experimental flag can never silently collide with an existing ``run_id``.
    """
    ref_defaults = _run_presto_v6_defaults() if defaults is None else defaults
    cfg: dict[str, Any] = {
        "corpus_mode": CORPUS_MODE,
        "v8_q0_arch": str(v8_q0_arch),
        "v8_param_groups": "v9",
    }
    for k in _RUN_ID_ALWAYS_KEYS:
        if k in params:
            cfg[k] = params[k]
    for k, default_v in ref_defaults.items():
        if k in _RUN_ID_NON_HPARAM_KEYS or k in cfg or k not in params:
            continue
        val = params[k]
        if isinstance(default_v, bool):
            if bool(val) != default_v:
                cfg[k] = bool(val)
        elif isinstance(default_v, int):
            if int(val) != default_v:
                cfg[k] = int(val)
        elif isinstance(default_v, float):
            if abs(float(val) - default_v) > 1e-9:
                cfg[k] = round(float(val), 6)
        elif isinstance(default_v, str):
            norm_v = str(val or "").strip()
            if norm_v != default_v.strip():
                cfg[k] = norm_v
        elif val != default_v:
            cfg[k] = val
    norm_hl = str(params.get("hitlist_export_dir") or "").strip().rstrip("/")
    if norm_hl:
        cfg["hitlist_export_dir"] = norm_hl
    return cfg


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=48 if _MIN_VRAM_GB >= 75 else 24,
    timeout=86400,
    env=_BASE_ENV,
    volumes=_VOLUMES,
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 30},
)
def run_presto(
    # --- Run & data identity ---
    run_name: str = "presto_v9",
    size_preset: str = "M",
    steps: int = 1000,
    batch_size: int = 4096,
    eval_every_steps: int = 500,
    seed: int = 42,
    local_data_dir: str = "",
    hitlist_export_dir: str = "",
    protected_embargo_file: str = "",
    comparison_panels: str = "auto",
    sync_volume: bool = True,
    resume_from: str = "",
    auto_resume: bool = False,
    warm_start_from: str = "",
    use_fp16_amp: bool = True,
    use_torch_compile: bool = True,
    torch_compile_mode: str = "default",
    disable_cudnn_sdpa: bool = True,
    init_structural_priors: bool = True,
    # --- Stage 0: Backbone (PrestoConfig.backbone) ---
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    d_ctx: int = 0,
    max_length: int = 512,
    dropout: float = 0.1,
    sequence_pos_encoding: str = "rope",
    conformer_kernel_size: int = 0,
    use_qk_norm: bool = False,
    use_rmsnorm: bool = False,
    # --- Stage 1: Binding (PrestoConfig.binding) ---
    groove_grid_mode: str = "binding_groove",
    pfr_pos_mode: str = "default",
    groove_3d_contact_bias: bool = False,
    direct_bilinear_rank: int = 16,
    boltzmann_kd_residual_bound: float = 0.0,
    half_life_kinetic_residual_bound: float = 0.45,
    thermodynamic_thermal_anchor: bool = False,
    thermal_residual_bound: float = 15.0,
    groove_topology_dropout_p: float = 0.15,
    aff_fluor_open_bound: float = 0.5,
    mod_bound: float = 0.5,
    # --- Stage 2: Processing (PrestoConfig.processing) ---
    use_mechanistic_erap_module: bool = False,
    erap_max_precursor_ext: int = 8,
    flank_window: int = 12,
    # --- Stage 3: Presentation (PrestoConfig.presentation) ---
    bag_agg_mode: str = "logmeanexp",
    register_preserving_presentation: bool = True,
    pres_wt_delta_bound: float = 1.5,
    loading_half_max_kd_nm_init: float = 500.0,
    # --- Stage 4: Mass Spec (PrestoConfig.mass_spec) ---
    ms_encoder_mode: str = "dedicated",
    charge_dropout_p: float = 0.25,
    # --- Stage 5: Recognition (PrestoConfig.recognition) ---
    core_relative_recognition: bool = True,
    tcr_pep_surface_mode: str = "default",
    n_tcr_slots: int = 16,
    # --- Optimizer & LR schedule (OptimizerConfig) ---
    optimizer_type: str = "muon_adamw",
    lr: float = 8.0e-4,
    warmup_steps: int = 100,
    lr_schedule: str = "wsd",
    wsd_decay_frac: float = 0.30,
    adam_beta2: float = 0.95,
    bilinear_lr_mult: float = 2.5,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    # --- Sampling, negatives & corpus hygiene (SamplingConfig) ---
    pool_cap_mode: str = "uncapped",
    cyclic_epoch_sampling: bool = True,
    stratified_primary_sampling: bool = True,
    primary_stratify_mode: str = "exogenous",
    primary_stratify_power: float = 0.70,
    class1_quant_stratify_power: float = 0.80,
    elut_i_mono_frac: float = 0.35,
    scale_aux_with_batch_size: bool = True,
    use_untyped_elution_ms: bool = True,
    use_multipass_recipe: bool = True,
    use_tensor_collation: bool = True,
    use_shared_bank_negatives: bool = True,
    shared_bank_k_neg: int = 50,
    shared_bank_hard_k: int = 8,
    shared_bank_size: int = 56,
    shared_bank_disjoint_sets: int = 500,
    fast_peptide_ms_batch_size: int = 2048,
    aux_every_k_steps: int = 1,
    flank_dropout_p: float = 0.25,
    apc_batch_size: int = 32,
    apc_stratify_by_target: bool = True,
    tcr_paired_batch_size: int = 16,
    use_class2_short_curriculum: bool = True,
    monoallelic_cls2_warmup_frac: float = 0.30,
    class2_parent_length_fraction: float = 0.65,
    parent_length_fraction: float = 0.55,
    use_crystal_registers: bool = True,
    k_uniform_decoys: int = 6,
    k_uniform_final_decoys: int = 6,
    hard_pool_size: int = 24,
    k_hard_final: int = 2,
    k_hard_cls2_max: int = -1,
    hard_decoy_every_k_steps: int = 4,
    hard_decoy_shared_bank_size: int = 128,
    hard_decoy_prefilter_topk: int = 24,
    exact_ligand_batch_size: int = 0,
    use_source_expression: bool = False,
    source_expression_matched_dropout: float = 0.50,
    exclude_predicted_restriction: bool = True,
    max_reference_year: int = 0,
    include_unknown_reference_year: bool = False,
    boost_cls2_ba: bool = False,
    aff_qii_block_size: int = 0,
    # --- Losses, FAMO & contrast weights (LossWeightsConfig) ---
    unified_famo: bool = True,
    protected_core_famo: bool = True,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    fast_peptide_ms_weight: float = 0.35,
    ms_physics_direct_weight: float = 0.25,
    core_align_weight: float = 0.10,
    binder_reg_entropy_weight: float = 0.020,
    binder_reg_entropy_start_frac: float = 0.35,
    binder_reg_entropy_open_only: bool = True,
    nested_consistency_weight: float = 0.15,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    nested_batch_pairs: int = 24,
    quant_allele_diff_weight: float = 0.20,
    quant_allele_diff_pairs_i: int = 12,
    quant_allele_diff_pairs_ii: int = 24,
    quant_allele_diff_hard_frac: float = 0.65,
    allele_swap_weight: float = 0.08,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    coreceptor_swap_weight: float = 0.08,
    enzyme_contrast_weight: float = 0.10,
    tcr_infonce_weight: float = 0.15,
    quant_pairwise_weight: float = 0.35,
    aff_offset_l2_weight: float = 0.02,
    pres_residual_l2_weight: float = 0.02,
    tcell_mod_l2_weight: float = 0.03,
    # --- Indirect / scale-free auxiliary objectives ---
    indirect_ms_offset_tobit_weight: float = 0.0,
    indirect_ms_bulk_same_protein_weight: float = 0.0,
    indirect_ms_mhc_same_protein_weight: float = 0.0,
    indirect_ms_rank_weight: float = 0.0,
    indirect_ms_huber_weight: float = 0.0,
    indirect_ms_rank_gauss_weight: float = 0.0,
    indirect_ms_double_diff_weight: float = 0.0,
    indirect_ms_asymmetric_lod_weight: float = 0.0,
    indirect_proc_same_substrate_weight: float = 0.0,
    indirect_proc_rank_weight: float = 0.0,
    indirect_proc_rank_gauss_weight: float = 0.0,
    indirect_proc_double_diff_weight: float = 0.0,
    indirect_yeast_offset_weight: float = 0.0,
    indirect_yeast_rank_weight: float = 0.0,
    indirect_yeast_rank_gauss_weight: float = 0.0,
    indirect_yeast_double_diff_weight: float = 0.0,
    indirect_nk_rank_weight: float = 0.0,
    indirect_nk_rank_gauss_weight: float = 0.0,
    indirect_nk_double_diff_weight: float = 0.0,
    dedup_indirect_raw_streams: bool = True,
) -> dict[str, Any]:
    call_params = dict(locals())
    import gc

    import numpy as np
    import torch

    from presto.data.arrow_pool import (
        ArrowNestedSetSampler,
        ArrowObservationPool,
        ArrowPoolView,
        ArrowQuantAlleleDiffSampler,
        ConcatPoolView,
        CyclicDeckRegistry,
        SqrtStratifiedSampler,
        StepPrefetcher,
        build_binding_diversity_samplers,
        build_elut_i_diversity_samplers,
        build_elut_ii_diversity_samplers,
        build_nested_set_sister_sampler,
        build_quant_allele_diff_sampler,
        sample_class2_curriculum_stratified,
    )
    from presto.data.batch_recipe import (
        BatchRecipe,
        StratifiedCyclicPool,
        summarize_stream_telemetry,
    )
    from presto.data.corpus_loader import (
        assert_complete_partition,
        assert_no_cross_partition_contrast_leaks,
        build_apc_contrast_pool_from_contrasts,
        empty_arrow_pool,
        extract_dia_vs_dda_pairs_from_contrasts,
        is_hitlist_unified_export_dir,
        load_hitlist_unified_export,
        load_protected_embargo_sidecar,
    )
    from presto.data.biological_context import enrich_tcell_observation_context
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import Observation
    from presto.data.modular_sources import read_observations_parquet
    from presto.models.execution_policy import HardwareRuntimePlanner
    from presto.models.presto import (
        Presto as PrestoV8,
        compile_submodules as compile_v8_submodules,
        initialize_structural_priors as initialize_v8_structural_priors,
    )
    from presto.training.train_config import TrainConfig
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.batch_negatives import (
        CausalCrossEndpointNegativeGenerator,
        CausalNegativeConfig,
        SyntheticNegativeLayerer,
    )
    from presto.training.class2_core_bootstrap import (
        load_crystal_register_observations,
        sample_class2_curriculum,
    )
    from presto.training.famo import FAMOBalancer
    from presto.training.helpers import (
        EMA,
        QUANT_CONTRAST_KEY,
        UNIFIED_FAMO_FAMILIES,
        AdaptiveMicrobatchController,
        is_unit_suspect_stability_row,
    )
    from presto.training.losses import UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.optimizer import (
        CompositeMuonAdamW,
        build_optimizer as build_v8_optimizer,
        compute_lr as compute_v8_lr,
    )
    from presto.training.sota_scoreboard import (
        compute_biological_causality_scorecard,
        compute_sota_scoreboard,
        compute_stage_interference_report,
        format_sota_summary_line,
    )
    from presto.training.step import train_step as train_step_v8

    train_cfg = TrainConfig.from_runner_kwargs(call_params)
    train_cfg.validate_for_launch()
    model_cfg = train_cfg.model

    torch.manual_seed(seed)
    device = HardwareRuntimePlanner.resolve_device("auto")
    hw_profile = HardwareRuntimePlanner.probe_hardware(device)
    if hw_profile.supports_tf32:
        torch.set_float32_matmul_precision("high")
    np.random.seed(seed)
    rng = random.Random(seed)
    gpu_name = hw_profile.device_name
    vram_gb = hw_profile.total_vram_gb
    backend = _detect_backend()
    arch_dims = {
        "d_model": int(model_cfg.backbone.d_model),
        "n_layers": int(model_cfg.backbone.n_layers),
        "n_heads": int(model_cfg.backbone.n_heads),
        "d_ff": int(model_cfg.backbone.d_ff),
        "d_ctx": int(model_cfg.backbone.d_ctx),
    }
    extra_id_cfg = build_run_id_extra_config(call_params)
    run_id = resolve_run_identity(
        run_name,
        size_preset,
        arch_dims,
        seed,
        warm_start_from=warm_start_from,
        extra_config=extra_id_cfg,
    )
    print(
        f"[v6] Starting run_id={run_id} backend={backend} "
        f"corpus_mode={CORPUS_MODE} preset={size_preset} dims={arch_dims} steps={steps} "
        f"bs={batch_size} lr={lr} requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} "
        f"({vram_gb:.2f} GB)",
        flush=True,
    )

    mounted_vol = Path("/volume") if Path("/volume").is_dir() else Path("/out")
    local_root = Path(local_data_dir) if local_data_dir else None
    compile_cache_dir = HardwareRuntimePlanner.configure_persistent_compile_cache(
        hw_profile, volume_root=mounted_vol
    )
    from presto.data.hitlist_v2_cache import (
        commit_mounted_cache_dir,
        load_or_build_npz_index_cache,
        resolve_default_pool_cache_dir,
    )

    pool_cache_dir = resolve_default_pool_cache_dir(mounted_vol)
    if compile_cache_dir is not None or pool_cache_dir is not None:
        print(
            f"[v6] Persistent caches: compile={compile_cache_dir} pool={pool_cache_dir}",
            flush=True,
        )
    vol: Any | None = None
    _remote_vol_configured = bool(sync_volume) and (
        backend == "modal"
        or "modal" in sys.modules
        or importlib.util.find_spec("modal") is not None
    )

    def _get_modal_volume(*, required: bool = False) -> Any | None:
        nonlocal vol
        if vol is not None:
            return vol
        try:
            vol = init_modal_volume(VOLUME_NAME, required=required)
            return vol
        except VolumeUnavailableError:
            if required:
                raise
            print(
                f"[v6] Modal volume {VOLUME_NAME!r} unavailable; staying local-only.",
                flush=True,
            )
            return None

    stage = Path("/tmp/presto_v6_stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_root = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto_v6_out"))
    out_dir = (out_root / EXP_NAME / run_id) if str(out_root) == "/out" else (out_root / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_out_prefix = f"{EXP_NAME}/{run_id}"

    # Prevent unrelated writes from silently overwriting a different run_id (#212)
    existing_summary = out_dir / "summary.json"
    if existing_summary.is_file() and not resume_from:
        prev = json.loads(existing_summary.read_text(encoding="utf-8"))
        if prev.get("run_id") and prev.get("run_id") != run_id:
            raise FileExistsError(
                f"Refusing to overwrite output directory {out_dir} owned by {prev.get('run_id')!r}"
            )

    def _fetch(
        rel: str,
        dst_rel: str | None = None,
        *,
        force_refresh: bool = False,
        require_volume: bool = False,
    ) -> Path:
        return fetch_volume_file_safe(
            _get_modal_volume(required=require_volume),
            VOLUME_NAME,
            rel,
            stage,
            local_root=local_root,
            mounted_vol=mounted_vol,
            dst_rel=dst_rel,
            force_refresh=force_refresh,
            require_volume=require_volume,
        )

    def _sync(files: list[Path]) -> None:
        if not sync_volume:
            return
        valid = [p for p in files if p.is_file() and p.stat().st_size > 0]
        if not valid:
            return
        v = _get_modal_volume()
        if v is None:
            return
        try:
            with v.batch_upload(force=True) as batch:
                for p in valid:
                    batch.put_file(str(p), f"{vol_out_prefix}/{p.name}")
        except Exception as exc:
            print(f"[v6] Warning: volume sync failed ({exc}); local outputs intact.", flush=True)

    def _sync_cache_dir(local_dir: Path | None) -> None:
        """Persist freshly populated compile/pool caches on a mounted Modal Volume safely."""
        if not sync_volume or local_dir is None or not local_dir.is_dir():
            return
        t_c = time.monotonic()
        ok, status = commit_mounted_cache_dir(_get_modal_volume(), local_dir, mounted_vol)
        if ok:
            print(
                f"[v6] Committed mounted volume cache: {status} ({time.monotonic() - t_c:.2f}s)",
                flush=True,
            )
        elif status not in ("inactive", "outside_mounted_volume"):
            print(f"[v6] Note: cache volume commit skipped ({status})", flush=True)

    t0 = time.monotonic()
    # Hitlist v2 open_release is the sole training/eval corpus contract (legacy v12/v14 retired).
    hl_export_spec = str(hitlist_export_dir or "").strip().rstrip("/")
    if not hl_export_spec:
        raise ValueError(
            "--hitlist-export-dir pointing to a Hitlist v2 open_release directory is required "
            "(legacy v12/v14 shard directories are retired)."
        )
    from presto.data.biology_sequences import verify_training_catalog

    biology_catalog_receipt = verify_training_catalog()
    print(
        f"[v6] Bundled biology_sequences.json verified: "
        f"entries={biology_catalog_receipt['n_entries']} "
        f"sha256={str(biology_catalog_receipt['sha256'])[:12]} "
        f"controls={biology_catalog_receipt['resolved_controls']}",
        flush=True,
    )
    hl_staged_dir: Path | None = None
    paths: dict[str, Path] = {}
    for cand_hl in (
        Path(hl_export_spec),
        (local_root / hl_export_spec) if local_root is not None else None,
        mounted_vol / hl_export_spec,
    ):
        if cand_hl is not None and is_hitlist_unified_export_dir(cand_hl):
            hl_staged_dir = cand_hl
            break
    if hl_staged_dir is None:
        hl_staged_dir = stage / hl_export_spec
        hl_staged_dir.mkdir(parents=True, exist_ok=True)
        mf_p = _fetch(f"{hl_export_spec}/manifest.json", f"{hl_export_spec}/manifest.json")
        mf_data = json.loads(mf_p.read_text(encoding="utf-8"))
        files_meta = mf_data.get("files") or {}
        hl_rel_files = sorted(str(k) for k in files_meta if str(k).endswith(".parquet"))
        if not hl_rel_files:
            raise ValueError(f"Manifest at {mf_p} has no Hitlist v2 parquet entries under 'files'.")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(
                pool.map(
                    lambda rel_f: _fetch(f"{hl_export_spec}/{rel_f}", f"{hl_export_spec}/{rel_f}"),
                    hl_rel_files,
                )
            )
    from presto.training.preflight import (
        format_stream_supervision_status,
        resolve_external_comparison_panels,
    )

    ext_paths, ext_panels_manifest, ext_missing = resolve_external_comparison_panels(
        comparison_panels,
        release_dir=hl_staged_dir,
        local_root=local_root,
        mounted_vol=mounted_vol,
        fetch_fn=(lambda rel: _fetch(rel, None)) if _get_modal_volume() is not None else None,
        release_export_spec=hl_export_spec,
    )
    if ext_missing:
        raise FileNotFoundError(
            "Missing explicitly requested comparison panel resource(s) (#311):\n  - "
            + "\n  - ".join(ext_missing)
        )
    paths = dict(ext_paths)
    if (hl_staged_dir / "proteins.parquet").is_file():
        paths["proteome"] = hl_staged_dir / "proteins.parquet"
    elif (hl_staged_dir / "proteomes.parquet").is_file():
        paths["proteome"] = hl_staged_dir / "proteomes.parquet"
    if str(protected_embargo_file or "").strip():
        ep_raw = Path(protected_embargo_file)
        paths["embargo_sidecar"] = (
            ep_raw if ep_raw.is_file() else _fetch(str(protected_embargo_file).strip(), None)
        )
    elif (hl_staged_dir / "protected_embargo_peptides.json.gz").is_file():
        paths["embargo_sidecar"] = hl_staged_dir / "protected_embargo_peptides.json.gz"
    else:
        try:
            paths["embargo_sidecar"] = _fetch(
                f"{hl_export_spec}/protected_embargo_peptides.json.gz",
                f"{hl_export_spec}/protected_embargo_peptides.json.gz",
            )
        except Exception:  # noqa: BLE001
            pass
    print(f"[v6] Using Hitlist v2 open_release: {hl_staged_dir}", flush=True)
    exp_stab_val_rows: list[Observation] = []
    if "exp_stab_val" in paths:
        exp_stab_val_rows = read_observations_parquet(paths["exp_stab_val"])
        print(
            f"[v6] Loaded expanded stability validation panel: "
            f"{len(exp_stab_val_rows):,} rows (from {paths['exp_stab_val']})",
            flush=True,
        )
    _aux_asset_dirs: list[str] = []
    for _cand_dir in (
        hl_export_spec,
        "2026-12-25_presto-v14b-uncapped",
    ):
        _cs = str(_cand_dir or "").strip()
        if _cs and _cs not in _aux_asset_dirs:
            _aux_asset_dirs.append(_cs)
    source_expr_idx = None
    if bool(use_source_expression):
        from presto.data.hitlist_v2_loader import (
            is_hitlist_v2_release_dir,
            load_hitlist_v2_expression_index,
        )
        from presto.data.source_expression_enrichment import SourceExpressionIndex

        if hl_staged_dir is not None and is_hitlist_v2_release_dir(hl_staged_dir):
            try:
                source_expr_idx = load_hitlist_v2_expression_index(hl_staged_dir)
                print(
                    f"[v6] Loaded Hitlist v2 expression.parquet index: "
                    f"{source_expr_idx.num_lines} profiles "
                    f"(from {hl_staged_dir.name}, "
                    f"matched_dropout={float(source_expression_matched_dropout):.2f})",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[v6] Note: Hitlist v2 expression.parquet load failed ({exc}); "
                    "checking legacy source_expression_index.json.gz fallback.",
                    flush=True,
                )
        if source_expr_idx is None:
            for _ad in _aux_asset_dirs:
                try:
                    p_expr = _fetch(f"{_ad}/source_expression_index.json.gz", None)
                    source_expr_idx = SourceExpressionIndex.load_compact(p_expr)
                    print(
                        f"[v6] Loaded compact source_expression_index: "
                        f"{source_expr_idx.num_lines} cell lines (from {_ad}, "
                        f"matched_dropout={float(source_expression_matched_dropout):.2f})",
                        flush=True,
                    )
                    break
                except Exception:  # noqa: BLE001
                    continue
        if source_expr_idx is None:
            print(
                "[v6] WARNING: --use-source-expression enabled but index unavailable; "
                "proceeding without decoy expression lookup.",
                flush=True,
            )
    print(f"[v6] Staged all shards & val suites in {time.monotonic() - t0:.1f}s", flush=True)

    # Validate Part B schema upfront when staged (#203, #311)
    allele_cat: dict[str, Any] | None = None
    ppv_suite: dict[str, Any] | None = None
    ppv_mhc_sha256: str | None = None
    if "allele_cat" in paths and "ppv_suite" in paths:
        allele_cat = json.loads(paths["allele_cat"].read_text(encoding="utf-8"))
        with gzip.open(paths["ppv_suite"], "rt", encoding="utf-8") as fh:
            ppv_suite = json.load(fh)
        assert allele_cat is not None and ppv_suite is not None
        part_b_check = validate_part_b_suite(ppv_suite, allele_cat, include_999=True)
        _, ppv_mhc_sha256 = resolve_part_b_inputs(ppv_suite, allele_cat)
        print(f"[v6] Verified Part B suite: {part_b_check} MHC sha256={ppv_mhc_sha256}", flush=True)
    else:
        print(
            f"[v6] Historical Part B panel not staged (comparison_panels={comparison_panels!r}); "
            "running with native Hitlist v2 evaluation.",
            flush=True,
        )

    # Load stratified training pools with explicit loaded/skipped/stalk-coverage telemetry (#213)
    # Enrich unique MHC entries ONCE per shard with 4-domain stalks + species metadata.
    pool_stats: dict[str, dict[str, Any]] = {}
    _mhc_4d_cache: dict[tuple[Any, ...], MHCInput] = {}

    def _enrich_mhc_4d(m: MHCInput) -> MHCInput:
        if m.stalk1 and m.stalk2:
            return m
        prov_al = (
            m.provenance.get("allele")
            or m.provenance.get("resolved_allele")
            or m.provenance.get("mhc_allele")
        )
        ckey = (m.groove1, m.groove2, m.mhc_class, m.species1, str(prov_al or ""))
        hit = _mhc_4d_cache.get(ckey)
        if hit is None:
            hit = ensure_4domain_mhc(m)
            _mhc_4d_cache[ckey] = hit
        return hit

    def _curate_tc_fn(obs: Observation) -> Observation:
        return enrich_tcell_observation_context(obs)

    t_load = time.monotonic()
    try:
        sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except Exception:  # noqa: BLE001
        sys_ram_gb = 32.0
    is_uncapped = str(pool_cap_mode or "auto").strip().lower() in ("uncapped", "full_uncapped")
    tight_ram = False if is_uncapped else (sys_ram_gb < 16.0)
    very_tight_ram = False if is_uncapped else (sys_ram_gb < 10.0)
    cap_limits = resolve_pool_cap_limits(pool_cap_mode, sys_ram_gb)
    qual_bind_i: ArrowObservationPool | None = None
    qual_bind_ii: ArrowObservationPool | None = None
    _aff_q_eps = frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"))
    _aff_q_method_matched_eps = frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"))
    xsp_val_rows = read_observations_parquet(paths["xsp_val"]) if "xsp_val" in paths else []

    assert hl_staged_dir is not None
    from presto.data.embargo import ClassSeparatedProtectedIndex
    from presto.data.hitlist_v2_loader import (
        HitlistV2SharedContext,
        extract_nonoverlapping_val_observations,
        load_hitlist_v2_structural_registers,
        verify_loaded_overlap_sources,
    )
    from presto.training.isolated_assay_eval import (
        DISJOINT_CLASS1_ELUTION_EXCL,
        DISJOINT_CLASS1_TCELL_EXCL,
        DISJOINT_CLASS2_BA_EXCL,
        DISJOINT_CLASS2_ELUTION_EXCL,
        DISJOINT_CLASS2_TCELL_EXCL,
    )

    if "embargo_sidecar" in paths:
        hl_protected = load_protected_embargo_sidecar(paths["embargo_sidecar"])
        print(
            f"[v6] Loaded label-free class-separated embargo sidecar "
            f"(cls1={len(hl_protected.cls1.exact):,}, cls2={len(hl_protected.cls2.exact):,})",
            flush=True,
        )
    else:
        c1_val_peps: set[str] = set()
        c2_val_peps: set[str] = set()
        _runtime_val_obs: list[Observation] = list(xsp_val_rows) + list(exp_stab_val_rows)
        for _vk in ("aff_val", "hl_val", "tc_val"):
            if _vk in paths:
                _runtime_val_obs.extend(read_observations_parquet(paths[_vk]))
        for v_obs in _runtime_val_obs:
            cls_v = (
                (v_obs.mhc[0].class_override or v_obs.mhc[0].mhc_class or "I") if v_obs.mhc else "I"
            )
            if str(cls_v).upper() == "II":
                c2_val_peps.add(v_obs.peptide.upper())
            else:
                c1_val_peps.add(v_obs.peptide.upper())
        if ppv_suite is not None:
            for cls_k, entries in (ppv_suite.get("classes") or {}).items():
                dst_s = c2_val_peps if str(cls_k).upper() == "II" else c1_val_peps
                for ent in (entries or {}).values():
                    for p_s in ent.get("positives") or ():
                        dst_s.add(str(p_s).upper())
        hl_protected = ClassSeparatedProtectedIndex(
            cls1_peptides=c1_val_peps,
            cls2_peptides=c2_val_peps,
        )
        print(
            f"[v6] Built runtime val-panel embargo for Hitlist v2 release "
            f"(cls1={len(c1_val_peps):,}, cls2={len(c2_val_peps):,})",
            flush=True,
        )

    hl_pp = {
        "class1_tcell_response": _curate_tc_fn,
        "class2_tcell_response": _curate_tc_fn,
        "paired_tcr_recognition": _curate_tc_fn,
    }
    _v2_il_holdout_mods: tuple[str, ...] = (
        "antigen_processing",
        "yeast_display_binding",
        "nk_receptor_binding",
    )
    t_ctx = time.monotonic()
    hl_v2_shared_ctx = HitlistV2SharedContext.open(hl_staged_dir)
    print(
        f"[v6] Opened shared Hitlist v2 context once in {time.monotonic() - t_ctx:.1f}s "
        f"(mhc={len(hl_v2_shared_ctx.mhc_by_id):,}, "
        f"samples={int(hl_v2_shared_ctx.samples_table.num_rows):,}, "
        f"peptide_mappings={len(hl_v2_shared_ctx.pmap_idx):,})",
        flush=True,
    )
    hl_train = load_hitlist_unified_export(
        hl_staged_dir,
        split="train",
        min_peptide_len=5,
        enrich_mhc_fn=_enrich_mhc_4d,
        protected=hl_protected,
        stream_postprocess=hl_pp,
        split_policy="presto_canonical_embargo",
        exclude_mhc_species=("Gallus", "Canis"),
        exclude_predicted_restriction=bool(exclude_predicted_restriction),
        max_reference_year=(int(max_reference_year) if int(max_reference_year) > 0 else None),
        include_unknown_reference_year=bool(include_unknown_reference_year),
        il_holdout_modalities=_v2_il_holdout_mods,
        shared_ctx=hl_v2_shared_ctx,
        cache_dir=pool_cache_dir,
    )
    hl_val = load_hitlist_unified_export(
        hl_staged_dir,
        split="validation",
        min_peptide_len=5,
        enrich_mhc_fn=_enrich_mhc_4d,
        stream_postprocess=hl_pp,
        split_policy="presto_canonical_embargo",
        load_contrasts=True,
        exclude_predicted_restriction=bool(exclude_predicted_restriction),
        max_reference_year=(int(max_reference_year) if int(max_reference_year) > 0 else None),
        include_unknown_reference_year=bool(include_unknown_reference_year),
        il_holdout_modalities=_v2_il_holdout_mods,
        shared_ctx=hl_v2_shared_ctx,
        cache_dir=pool_cache_dir,
    )
    for s_k, s_pool in hl_train.streams.items():
        pool_stats[s_k] = dict(s_pool.stats)
    pool_cache_written = bool(
        (hl_train.normalization_receipt or {}).get("disk_cache_written")
        or (hl_val.normalization_receipt or {}).get("disk_cache_written")
    )

    elut_i = hl_train.streams.get("class1_elution_ms") or empty_arrow_pool("class1_elution_ms")
    elut_ii = hl_train.streams.get("class2_elution_ms") or empty_arrow_pool("class2_elution_ms")
    elut_untyped = (
        hl_train.streams.get("untyped_elution_ms") if bool(use_untyped_elution_ms) else None
    )
    bind_i = hl_train.streams.get("class1_quantitative_affinity") or empty_arrow_pool(
        "class1_quantitative_affinity"
    )
    aff_quant_i = bind_i.view(list(range(len(bind_i))))
    hl_qual_i = hl_train.streams.get("class1_qualitative_binding")
    aff_qual_i = (
        hl_qual_i.view(list(range(len(hl_qual_i))))
        if (hl_qual_i is not None and len(hl_qual_i) > 0)
        else empty_arrow_pool("class1_qualitative_binding").view([])
    )
    if hl_qual_i is not None and len(hl_qual_i) > 0:
        qual_bind_i = hl_qual_i
    bind_ii = hl_train.streams.get("class2_quantitative_affinity") or empty_arrow_pool(
        "class2_quantitative_affinity"
    )
    aff_quant_ii = bind_ii.view(list(range(len(bind_ii))))
    hl_qual_ii = hl_train.streams.get("class2_qualitative_binding")
    aff_qual_ii = (
        hl_qual_ii.view(list(range(len(hl_qual_ii))))
        if (hl_qual_ii is not None and len(hl_qual_ii) > 0)
        else empty_arrow_pool("class2_qualitative_binding").view([])
    )
    if hl_qual_ii is not None and len(hl_qual_ii) > 0:
        qual_bind_ii = hl_qual_ii
    stab_pool_raw = hl_train.streams.get("peptide_mhc_stability")
    stab_all = list(stab_pool_raw) if stab_pool_raw is not None else []
    stab_rows = [r for r in stab_all if not is_unit_suspect_stability_row(r)]
    n_stab_quarantined = len(stab_all) - len(stab_rows)
    stab_merge_receipt: dict[str, Any] = {
        "native_input_rows": len(stab_all),
        "supplement_input_rows": 0,
        "unit_suspect_quarantined_rows": n_stab_quarantined,
        "final_clean_rows": len(stab_rows),
    }

    tcell_i = hl_train.streams.get("class1_tcell_response") or empty_arrow_pool(
        "class1_tcell_response"
    )
    tcell_ii = hl_train.streams.get("class2_tcell_response") or empty_arrow_pool(
        "class2_tcell_response"
    )
    if hl_train.normalization_receipt:
        print(
            f"[v6] Hitlist v2 normalization receipt: {hl_train.normalization_receipt}",
            flush=True,
        )
    bulk_rows = hl_train.streams.get("bulk_proteomics_digests") or empty_arrow_pool(
        "bulk_proteomics_digests"
    )
    mapp_rows = hl_train.streams.get("mapp_proteasome_ms") or empty_arrow_pool("mapp_proteasome_ms")
    apc_from_ctr = build_apc_contrast_pool_from_contrasts(
        hl_train.contrasts_table,
        mhc_by_id=hl_train.mhc_catalog,
        mhc_tuple=hl_train.mhc_tuple,
        id_to_slot=hl_train.mhc_id_to_slot,
        split="train",
        protected=hl_protected,
        max_rows=cap_limits["quant_apc"],
        split_policy="presto_canonical_embargo",
        exclude_mhc_species=("Gallus", "Canis"),
        flank_hydrator=hl_train.flank_hydrator,
    )
    apc_val_from_ctr = (
        build_apc_contrast_pool_from_contrasts(
            hl_val.contrasts_table,
            mhc_by_id=hl_val.mhc_catalog,
            mhc_tuple=hl_val.mhc_tuple,
            id_to_slot=hl_val.mhc_id_to_slot,
            split="validation",
            max_rows=4_096,
            split_policy="hitlist_native",
            flank_hydrator=hl_val.flank_hydrator,
            allow_test_split=False,
        )
        if hl_val.contrasts_table is not None
        else None
    )
    apc_contrast_val: list[Observation] = (
        list(apc_val_from_ctr)
        if (apc_val_from_ctr is not None and len(apc_val_from_ctr) > 0)
        else []
    )
    # Fail closed at Step 0 if any external-SoTA overlap archive wasn't loaded in Hitlist
    verify_loaded_overlap_sources(
        hl_staged_dir,
        (
            *DISJOINT_CLASS1_ELUTION_EXCL,
            *DISJOINT_CLASS2_ELUTION_EXCL,
            *DISJOINT_CLASS2_BA_EXCL,
            *DISJOINT_CLASS1_TCELL_EXCL,
            *DISJOINT_CLASS2_TCELL_EXCL,
        ),
    )

    structural_registers_val = load_hitlist_v2_structural_registers(
        hl_staged_dir,
        splits=("validation",),
        allow_test_split=False,
        shared_ctx=hl_v2_shared_ctx,
    )
    _v16_stab_va_p = hl_val.streams.get("peptide_mhc_stability")
    v16_native_stability_val: list[Observation] = (
        [
            r
            for r in _v16_stab_va_p.view(list(range(min(len(_v16_stab_va_p), 8_000))))
            if not is_unit_suspect_stability_row(r)
        ]
        if (_v16_stab_va_p is not None and len(_v16_stab_va_p) > 0)
        else []
    )
    v16_nonoverlap_cls2_ba_val: list[Observation] = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_quantitative_affinity"),
        excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL,
        max_rows=4_096,
    )
    _a1_va_p = hl_val.streams.get("class1_quantitative_affinity")
    _a2_va_p = hl_val.streams.get("class2_quantitative_affinity")
    _v16_elut_i_va_p = hl_val.streams.get("class1_elution_ms")
    _v16_elut_ii_va_p = hl_val.streams.get("class2_elution_ms")
    v16_native_cls1_ba_val: list[Observation] = (
        list(_a1_va_p.view(list(range(min(len(_a1_va_p), 4_096)))))
        if (_a1_va_p is not None and len(_a1_va_p) > 0)
        else []
    )
    v16_native_cls2_ba_val: list[Observation] = (
        list(_a2_va_p.view(list(range(min(len(_a2_va_p), 4_096)))))
        if (_a2_va_p is not None and len(_a2_va_p) > 0)
        else []
    )

    def _sample_native_tcell(pool_tc: Any, max_rows: int = 3_000) -> list[Observation]:
        if pool_tc is None or len(pool_tc) == 0:
            return []
        if len(pool_tc) <= max_rows:
            return list(pool_tc)
        step_tc = max(1, len(pool_tc) // max_rows)
        return list(pool_tc.view(list(range(0, len(pool_tc), step_tc))[:max_rows]))

    v16_native_tcell_i_val: list[Observation] = _sample_native_tcell(
        hl_val.streams.get("class1_tcell_response"), max_rows=3_000
    )
    v16_native_tcell_ii_val: list[Observation] = _sample_native_tcell(
        hl_val.streams.get("class2_tcell_response"), max_rows=3_000
    )
    v16_disjoint_tcell_i_val: list[Observation] = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class1_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL,
        max_rows=4_096,
    )
    v16_disjoint_tcell_ii_val: list[Observation] = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_tcell_response"),
        excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL,
        max_rows=8_192,
    )
    if (
        v16_native_stability_val
        or v16_nonoverlap_cls2_ba_val
        or v16_native_cls1_ba_val
        or v16_native_tcell_i_val
    ):
        print(
            f"[v6] Hitlist native Large-N val panels staged: "
            f"cls1_ba={len(v16_native_cls1_ba_val):,} "
            f"cls2_ba={len(v16_native_cls2_ba_val):,} "
            f"nonoverlap_cls2_ba={len(v16_nonoverlap_cls2_ba_val):,} (0% NetMHCIIpan4.3) "
            f"stability={len(v16_native_stability_val):,} "
            f"tcell_I={len(v16_native_tcell_i_val):,} "
            f"tcell_II={len(v16_native_tcell_ii_val):,}",
            flush=True,
        )
    cys_gate_binders_val: list[Observation] = []
    if _a1_va_p is not None and len(_a1_va_p) > 0:
        _cys_cand = [
            r
            for r in _a1_va_p.view(list(range(min(len(_a1_va_p), 20_000))))
            if r.value is not None
            and float(r.value) <= 500.0
            and r.qualifier in ("=", "<", "<=")
            and r.mhc
        ]
        cys_gate_binders_val = _cys_cand[:2_000]
    quant_apc_rows = (
        apc_from_ctr
        if (apc_from_ctr is not None and len(apc_from_ctr) > 0)
        else empty_arrow_pool("apc_perturbation_contrasts")
    )
    mech_proc_rows = empty_arrow_pool("mechanistic_processing")
    apc_contrast_pool = ConcatPoolView([quant_apc_rows, mech_proc_rows])

    q1_proc_train = hl_train.streams.get("antigen_processing_cleavage") or empty_arrow_pool(
        "antigen_processing_cleavage"
    )
    q1_va_pool = hl_val.streams.get("antigen_processing_cleavage")
    q1_proc_val = (
        list(q1_va_pool.view(list(range(min(len(q1_va_pool), 16_000)))))
        if q1_va_pool is not None
        else []
    )
    gc.collect()

    # Stratify every output sub-family so EVERY minibatch supervises all heads cleanly
    def _group_buckets(rows_in: list[Observation], key_fn: Any) -> list[list[Observation]]:
        by_k: dict[Any, list[Observation]] = {}
        for r in rows_in:
            by_k.setdefault(key_fn(r), []).append(r)
        return [v for v in by_k.values() if v]

    cyclic_decks: CyclicDeckRegistry | None = (
        CyclicDeckRegistry(seed=int(seed) + 7919) if bool(cyclic_epoch_sampling) else None
    )
    aux_scale = compute_aux_batch_scale(int(batch_size), bool(scale_aux_with_batch_size))

    def _draw_seq(
        seq: Sequence[Any],
        n_req: int,
        sample_rng: random.Random = rng,
        *,
        name: str = "",
    ) -> list[Any]:
        if not seq or n_req <= 0:
            return []
        if cyclic_decks is not None:
            return cyclic_decks.draw(seq, n_req, name=name)
        return sample_rng.sample(seq, min(n_req, len(seq)))

    stab_buckets: list[Sequence[Observation]] = list(
        _group_buckets(
            stab_rows,
            lambda r: (
                (r.mhc[0].class_override or r.mhc[0].mhc_class) if r.mhc else "U",
                r.endpoint,
                r.assay_method.detector if r.assay_method else "unknown",
            ),
        )
    )

    def _tcell_fam_key(_i: int, d: dict[str, Any]) -> str:
        tt = d.get("tcell_track")
        if isinstance(tt, dict) and tt.get("family"):
            return str(tt["family"])
        return "soluble_factor_release"

    def _tcell_paired_key(_i: int, d: dict[str, Any]) -> int | None:
        return 1 if (d.get("tcr_a") or d.get("tcr_b")) else None

    tc_i_buckets: list[Sequence[Observation]] = list(tcell_i.group_views_by_key(_tcell_fam_key))
    tc_ii_buckets: list[Sequence[Observation]] = list(tcell_ii.group_views_by_key(_tcell_fam_key))
    tc_paired_parts: list[Sequence[Observation]] = [
        *tcell_i.group_views_by_key(_tcell_paired_key),
        *tcell_ii.group_views_by_key(_tcell_paired_key),
    ]
    hl_paired_pool = hl_train.streams.get("paired_tcr_recognition")
    if hl_paired_pool is not None and len(hl_paired_pool) > 0:
        tc_paired_parts.append(hl_paired_pool)
    tc_paired_rows = ConcatPoolView(tc_paired_parts)
    q1_buckets: list[Sequence[Observation]] = list(
        q1_proc_train.group_views_by_key(
            lambda _i, d: (
                str(d.get("source") or ""),
                str((d.get("context") or {}).get("enzyme") or "none").lower(),
                1 if (d.get("value") is not None and float(d["value"]) >= 0.5) else 0,
            )
        )
    )

    def _apc_bucket_key(_i: int, d: dict[str, Any]) -> Any:
        c = (d.get("provenance") or {}).get(QUANT_CONTRAST_KEY) or {}
        ds = str(c.get("dataset_id") or d.get("source") or "")
        mhcs = d.get("mhc") or ()
        m_cls = str(mhcs[0].get("mhc_class") or "I").upper() if mhcs else "U"
        if apc_stratify_by_target:
            tgt = str(c.get("perturbation_target") or c.get("condition_id") or "default")
            return (m_cls, ds, tgt)
        return (m_cls, ds)

    if quant_apc_rows.has_column("perturbation_target"):
        _apc_cols = (
            ("mhc_class", "source", "perturbation_target")
            if apc_stratify_by_target
            else ("mhc_class", "source")
        )
        apc_buckets: Sequence[Sequence[Observation]] = list(
            quant_apc_rows.group_views_by_columns(_apc_cols)
        ) + list(mech_proc_rows.group_views_by_key(_apc_bucket_key))
    else:
        apc_buckets = list(quant_apc_rows.group_views_by_key(_apc_bucket_key)) + list(
            mech_proc_rows.group_views_by_key(_apc_bucket_key)
        )

    # Optional Wave 10 holistic multi-modality pools (lazy Arrow pools -> ~0.3 GB RAM!)
    w10_yeast_buckets: list[Sequence[Observation]] = []
    w10_yeast_val: list[Observation] = []
    w10_ms1_pos: Sequence[Observation] = ()
    w10_ms1_neg: Sequence[Observation] = ()
    w10_ms1_val: list[Observation] = []
    w10_nk_buckets: list[Sequence[Observation]] = []
    w10_nk_val: list[Observation] = []
    w10_qabund_buckets: list[Sequence[Observation]] = []
    w10_qabund_val: list[Observation] = []

    def _cap_val_obs(pool_v: ArrowObservationPool | None, cap_n: int | None) -> list[Observation]:
        if pool_v is None or len(pool_v) == 0:
            return []
        if cap_n is not None and len(pool_v) > cap_n:
            return list(pool_v.view(list(range(cap_n))))
        return list(pool_v)

    w10_yv_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else None)
    y_tr = hl_train.streams.get("yeast_display_binding") or empty_arrow_pool(
        "yeast_display_binding"
    )
    w10_yeast_val = _cap_val_obs(hl_val.streams.get("yeast_display_binding"), w10_yv_cap)
    if len(y_tr) > 0:
        w10_yeast_buckets = (
            list(y_tr.group_views_by_columns(("source", "run_group_id", "unit", "first_mhc_id")))
            if all(y_tr.has_column(c) for c in ("source", "run_group_id", "unit", "first_mhc_id"))
            else (
                list(y_tr.group_views_by_columns(("source", "first_mhc_id", "qualifier")))
                if y_tr.has_column("first_mhc_id")
                else list(
                    y_tr.group_views_by_key(
                        lambda _i, d: (
                            str(d.get("source") or ""),
                            str((d.get("provenance") or {}).get("run_group_id") or ""),
                            str(d.get("unit") or ""),
                            str((d.get("mhc_ids") or [None])[0])
                            if "mhc_ids" in d
                            else (str((d.get("mhc") or [{}])[0].get("groove1", ""))[:16]),
                        )
                    )
                )
            )
        )
    m_tr = hl_train.streams.get("ms1_detectability") or empty_arrow_pool("ms1_detectability")
    w10_ms1_val = _cap_val_obs(hl_val.streams.get("ms1_detectability"), 12_000)
    if len(m_tr) > 0:
        m_vals = m_tr.column_numpy("value", dtype=np.float64)
        m_fin = np.isfinite(m_vals)
        w10_ms1_pos = m_tr.filter_view(m_fin & (m_vals >= 0.5))
        w10_ms1_neg = m_tr.filter_view(m_fin & (m_vals < 0.5))
    nk_tr = hl_train.streams.get("nk_receptor_binding") or empty_arrow_pool("nk_receptor_binding")
    w10_nk_val = _cap_val_obs(hl_val.streams.get("nk_receptor_binding"), 12_000)
    if len(nk_tr) > 0:
        w10_nk_buckets = (
            list(nk_tr.group_views_by_columns(("source", "run_group_id", "endpoint")))
            if nk_tr.has_column("run_group_id")
            else list(nk_tr.group_views_by_columns(("source", "endpoint")))
        )
    # Keep w10_qabund_buckets empty because quantitative_ms_abundance is owned by ONE
    # unified run-grouped pool in Hitlist v2 (#306).
    qa_tr = hl_train.streams.get("quantitative_ms_abundance") or empty_arrow_pool(
        "quantitative_ms_abundance"
    )
    print(
        f"[v6] Hitlist v2 holistic pools loaded: "
        f"yeast={len(y_tr):,}/{len(w10_yeast_val):,} ({len(w10_yeast_buckets)} strata) "
        f"ms1_pos/neg={len(w10_ms1_pos):,}/{len(w10_ms1_neg):,} (val={len(w10_ms1_val):,}) "
        f"nk={len(nk_tr):,}/{len(w10_nk_val):,} "
        f"qabund_w10={len(w10_qabund_buckets)}b/{len(w10_qabund_val):,} "
        f"(qms_total={len(qa_tr):,}, run_grouped_via_w11=True)",
        flush=True,
    )

    # Pre-split each quantitative MS run bucket into (full_view, obs_view, lod_view)
    w11_run_buckets: list[tuple[ArrowPoolView, ArrowPoolView, ArrowPoolView]] = []
    w11_val_obs: list[Observation] = []
    w11_phys_buckets: list[ArrowPoolView] = []
    w11_rt_buckets: list[ArrowPoolView] = []
    w11_im_buckets: list[ArrowPoolView] = []
    w11_phys_val: list[Observation] = []
    w11_diadda_train: list[tuple[Any, ...]] = []
    w11_diadda_val: list[tuple[Any, ...]] = []
    w11_va_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else 24_000)
    w11_tr = hl_train.streams.get("quantitative_ms_abundance") or empty_arrow_pool(
        "quantitative_ms_abundance"
    )
    w11_val_obs = _cap_val_obs(hl_val.streams.get("quantitative_ms_abundance"), w11_va_cap)
    if len(w11_tr) > 0:
        w11_quals = w11_tr.column_pylist("qualifier")
        w11_views = (
            w11_tr.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
            if w11_tr.has_column("run_group_id")
            else w11_tr.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                ),
                min_bucket_size=4,
            )
        )
        for rb in w11_views:
            r_idxs = rb._raw_indices
            obs_i = np.asarray([i for i in r_idxs.tolist() if w11_quals[i] == "="], dtype=np.int32)
            lod_i = np.asarray([i for i in r_idxs.tolist() if w11_quals[i] != "="], dtype=np.int32)
            w11_run_buckets.append((rb, ArrowPoolView(w11_tr, obs_i), ArrowPoolView(w11_tr, lod_i)))
    rt_pool = hl_train.streams.get("ms_retention_time")
    im_pool = hl_train.streams.get("ms_ion_mobility")
    if rt_pool is not None and len(rt_pool) > 0:
        w11_rt_buckets = (
            rt_pool.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
            if rt_pool.has_column("run_group_id")
            else rt_pool.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                ),
                min_bucket_size=4,
            )
        )
    if im_pool is not None and len(im_pool) > 0:
        w11_im_buckets = (
            im_pool.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
            if im_pool.has_column("run_group_id")
            else im_pool.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                ),
                min_bucket_size=4,
            )
        )
    w11_phys_buckets = list(w11_rt_buckets) + list(w11_im_buckets)
    phys_v_cap = 4_000 if very_tight_ram else 24_000
    w11_phys_val = _cap_val_obs(hl_val.streams.get("ms_retention_time"), phys_v_cap) + (
        _cap_val_obs(hl_val.streams.get("ms_ion_mobility"), phys_v_cap)
    )
    w11_phys_val_src = "hitlist_native"
    if not w11_phys_val:
        try:
            _w11_fb_path = _fetch(
                f"{WAVE11_VOL_DIR}/wave11_ms_physics_observations.parquet",
                None,
            )
            w11_phys_val = _load_wave11_phys_val_fallback(
                _w11_fb_path,
                max_val=phys_v_cap * 2,
            )
            if w11_phys_val:
                w11_phys_val_src = "wave11_canonical_val_fallback"
        except Exception as exc:  # noqa: BLE001
            print(
                f"[v6] Note: Wave 11 RT/IM val fallback unavailable ({exc})",
                flush=True,
            )
    w11_diadda_train = extract_dia_vs_dda_pairs_from_contrasts(
        hl_train.contrasts_table,
        split="train",
        protected=hl_protected,
        split_policy="hitlist_native",
        include_ms_assay=True,
    )
    hl_val_ctr = hl_val.contrasts_table
    # Fail fast with table-qualified IDs if any native validation DIA/DDA comparison references
    # a training qMS observation (#271, #308). Never fall back to carving training contrasts!
    _w11_tr_store_tbl = getattr(getattr(w11_tr, "_row_store", None), "_table", None)
    _tr_obs_ids: list[str] = []
    if (
        _w11_tr_store_tbl is not None
        and "observation_id" in _w11_tr_store_tbl.schema.names
        and int(_w11_tr_store_tbl.num_rows) > 0
    ):
        _tr_obs_ids = _w11_tr_store_tbl["observation_id"].to_pylist()
        if hl_val_ctr is not None:
            assert_no_cross_partition_contrast_leaks(
                _tr_obs_ids,
                hl_val_ctr,
                contrast_split="validation",
                contrast_types=("dia_vs_dda",),
                split_policy="hitlist_native",
            )
    w11_diadda_val_src = "hitlist_native"
    w11_diadda_val = (
        extract_dia_vs_dda_pairs_from_contrasts(
            hl_val_ctr,
            split="validation",
            split_policy="hitlist_native",
            allow_test_split=False,
            forbidden_obs_ids=_tr_obs_ids,
            include_ms_assay=True,
        )
        if hl_val_ctr is not None
        else []
    )
    if not w11_diadda_val:
        w11_diadda_val_src = "unavailable_no_disjoint_val"
    dia_vs_dda_audit = {
        "selected_validation_source": w11_diadda_val_src,
        "train_pairs": len(w11_diadda_train),
        "val_pairs": len(w11_diadda_val),
        "train_qms_ids_checked": len(_tr_obs_ids),
        "val_raw_arm_ids_sample": (
            [
                {
                    "obs_id_a": str(a or ""),
                    "obs_id_b": str(b or ""),
                    "qualified_obs_id_a": str(qa or ""),
                    "qualified_obs_id_b": str(qb or ""),
                }
                for a, b, qa, qb in list(
                    zip(
                        hl_val_ctr["obs_id_a"].to_pylist()[:5],
                        hl_val_ctr["obs_id_b"].to_pylist()[:5],
                        hl_val_ctr["qualified_obs_id_a"].to_pylist()[:5],
                        hl_val_ctr["qualified_obs_id_b"].to_pylist()[:5],
                        strict=False,
                    )
                )
            ]
            if (
                hl_val_ctr is not None
                and int(hl_val_ctr.num_rows) > 0
                and {"obs_id_a", "obs_id_b", "qualified_obs_id_a", "qualified_obs_id_b"}
                <= set(hl_val_ctr.schema.names)
            )
            else []
        ),
    }
    # Release validation export & contrasts table now that all extracts are built
    hl_val = None
    hl_train.contrasts_table = None
    gc.collect()
    print(
        f"[v6] Hitlist v2 MS physics & qMS pools loaded: "
        f"run_obs={len(w11_tr):,}/{len(w11_val_obs):,} ({len(w11_run_buckets)} runs>=4) "
        f"rt_runs={len(w11_rt_buckets)} im_runs={len(w11_im_buckets)} "
        f"(phys_val={len(w11_phys_val):,} [{w11_phys_val_src}]) "
        f"paired_dia_vs_dda={len(w11_diadda_train):,}/{len(w11_diadda_val):,} "
        f"[{w11_diadda_val_src}]",
        flush=True,
    )

    from presto.training.indirect_ms_intensity import IndirectMSIntensityConfig

    indirect_ms_cfg = IndirectMSIntensityConfig(
        offset_tobit_weight=float(indirect_ms_offset_tobit_weight),
        bulk_same_protein_weight=float(indirect_ms_bulk_same_protein_weight),
        mhc_same_protein_weight=float(indirect_ms_mhc_same_protein_weight),
        within_sample_rank_weight=float(indirect_ms_rank_weight),
        within_sample_huber_weight=float(indirect_ms_huber_weight),
        rank_gauss_weight=float(indirect_ms_rank_gauss_weight),
        double_diff_weight=float(indirect_ms_double_diff_weight),
        asymmetric_lod_weight=float(indirect_ms_asymmetric_lod_weight),
    )
    if hl_staged_dir is not None and hl_v2_shared_ctx is None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2SharedContext,
            is_hitlist_v2_release_dir,
        )

        if is_hitlist_v2_release_dir(hl_staged_dir):
            hl_v2_shared_ctx = HitlistV2SharedContext.open(hl_staged_dir)

    indirect_ms_sampler: Any | None = None
    if indirect_ms_cfg.any_enabled and hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )
        from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler

        if is_hitlist_v2_release_dir(hl_staged_dir):
            _ims_pol = HitlistV2LoadPolicy(
                splits=("train",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=("gallus", "canis"),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
            )
            indirect_ms_sampler = IndirectMSIntensitySampler.from_hitlist_v2_release(
                hl_staged_dir,
                policy=_ims_pol,
                protected=hl_protected,
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Indirect MS intensity sampler (#243) active: "
                f"{indirect_ms_sampler.summary()}",
                flush=True,
            )

    from presto.training.indirect_assay_objectives import IndirectAssayObjectivesConfig

    indirect_assay_cfg = IndirectAssayObjectivesConfig(
        processing_same_substrate_weight=float(indirect_proc_same_substrate_weight),
        processing_rank_weight=float(indirect_proc_rank_weight),
        processing_rank_gauss_weight=float(indirect_proc_rank_gauss_weight),
        processing_double_diff_weight=float(indirect_proc_double_diff_weight),
        yeast_offset_weight=float(indirect_yeast_offset_weight),
        yeast_rank_weight=float(indirect_yeast_rank_weight),
        yeast_rank_gauss_weight=float(indirect_yeast_rank_gauss_weight),
        yeast_double_diff_weight=float(indirect_yeast_double_diff_weight),
        nk_rank_weight=float(indirect_nk_rank_weight),
        nk_rank_gauss_weight=float(indirect_nk_rank_gauss_weight),
        nk_double_diff_weight=float(indirect_nk_double_diff_weight),
    )
    indirect_assay_sampler: Any | None = None
    _v2_indirect_holdout_mods: tuple[str, ...] = (
        "antigen_processing",
        "yeast_display_binding",
        "nk_receptor_binding",
    )
    if indirect_assay_cfg.any_enabled and hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )
        from presto.data.indirect_assay_pairs import IndirectAssaySampler

        if is_hitlist_v2_release_dir(hl_staged_dir):
            _ias_pol = HitlistV2LoadPolicy(
                splits=("train",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=("gallus", "canis"),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                il_holdout_modalities=_v2_indirect_holdout_mods,
            )
            indirect_assay_sampler = IndirectAssaySampler.from_hitlist_v2_release(
                hl_staged_dir,
                policy=_ias_pol,
                protected=hl_protected,
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Indirect assay sampler (#278: proc/yeast/NK) active: "
                f"{indirect_assay_sampler.summary()}",
                flush=True,
            )

    # Always build held-out #243 & #278 validation bundles on Hitlist v2 releases (even on
    # Anchor I0 where all #243/#278 weights are 0.0) so every arm logs identical val metrics!
    indirect_ms_val_bundle: Any | None = None
    indirect_assay_val_bundle: Any | None = None
    if hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )

        if is_hitlist_v2_release_dir(hl_staged_dir):
            from presto.training.indirect_assay_objectives import build_indirect_assay_val_bundle
            from presto.training.indirect_ms_intensity import build_indirect_ms_val_bundle

            _ims_val_pol = HitlistV2LoadPolicy(
                splits=("validation",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=(),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                load_bulk_ms=False,
                load_contrasts=True,
            )
            indirect_ms_val_bundle = build_indirect_ms_val_bundle(
                hl_staged_dir,
                policy=_ims_val_pol,
                seed=int(seed),
                shared_ctx=hl_v2_shared_ctx,
            )
            _ias_val_pol = HitlistV2LoadPolicy(
                splits=("validation",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=(),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                il_holdout_modalities=_v2_indirect_holdout_mods,
            )
            indirect_assay_val_bundle = build_indirect_assay_val_bundle(
                hl_staged_dir,
                policy=_ias_val_pol,
                seed=int(seed),
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Held-out #243/#278 val bundles ready: "
                f"ms={indirect_ms_val_bundle.summary()} "
                f"assays={indirect_assay_val_bundle.summary()}",
                flush=True,
            )
    if hl_v2_shared_ctx is not None:
        hl_v2_shared_ctx.close()
        hl_v2_shared_ctx = None
        gc.collect()
    e2_lens = elut_ii.column_numpy("peptide_len")
    e2_nals = elut_ii.column_numpy("n_alleles")
    elut_ii_short = elut_ii.filter_view(e2_lens <= 14)
    elut_ii_long = elut_ii.filter_view(e2_lens >= 15)
    elut_ii_mono = elut_ii.filter_view(e2_nals == 1)
    elut_ii_mono_short = elut_ii.filter_view((e2_nals == 1) & (e2_lens <= 14))
    elut_ii_mono_long = elut_ii.filter_view((e2_nals == 1) & (e2_lens >= 15))
    assert_complete_partition(
        "class2_elution_ms",
        len(elut_ii),
        {"length_le_14": len(elut_ii_short), "length_ge_15": len(elut_ii_long)},
    )
    assert_complete_partition(
        "class2_elution_ms_mono",
        len(elut_ii_mono),
        {"length_le_14": len(elut_ii_mono_short), "length_ge_15": len(elut_ii_mono_long)},
    )
    bulk_buckets: list[Sequence[Observation]] = list(
        bulk_rows.group_views_by_columns(["digestion_enzyme"])
        if bulk_rows.has_column("digestion_enzyme")
        else bulk_rows.group_views_by_key(
            lambda _i, d: str((d.get("context") or {}).get("enzyme") or "none").lower()
        )
    )
    # Unified StratifiedCyclicPool registry across aux, physics, and untyped streams (#227)
    _cyc = bool(cyclic_epoch_sampling)
    untyped_elut_pool: StratifiedCyclicPool[Observation] | None = (
        StratifiedCyclicPool(
            elut_untyped.group_views_by_columns(["study_id"])
            if elut_untyped.has_column("study_id")
            else elut_untyped.group_views_by_key(
                lambda _i, d: str(
                    (d.get("provenance") or {}).get("study_id") or d.get("source") or "unknown"
                )
            ),
            stream_name="untyped_elution_ms",
            stratum_temperature=float(primary_stratify_power),
            cyclic_without_replacement=_cyc,
            seed=int(seed) + 501,
        )
        if elut_untyped is not None and len(elut_untyped) > 0
        else None
    )
    stab_pool = StratifiedCyclicPool(
        stab_buckets,
        stream_name="peptide_mhc_stability",
        stratum_temperature=0.75,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 502,
    )
    tc_i_pool = StratifiedCyclicPool(
        tc_i_buckets,
        stream_name="class1_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 503,
    )
    tc_ii_pool = StratifiedCyclicPool(
        tc_ii_buckets,
        stream_name="class2_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 504,
    )
    tc_paired_pool = StratifiedCyclicPool.from_flat(
        tc_paired_rows,
        stream_name="paired_tcr_recognition",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 507,
    )
    q1_proc_pool = StratifiedCyclicPool(
        q1_buckets,
        stream_name="antigen_processing_cleavage",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 508,
    )
    bulk_pool = StratifiedCyclicPool(
        bulk_buckets if bulk_buckets else ([bulk_rows] if len(bulk_rows) > 0 else []),
        stream_name="bulk_proteomics_digests",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 509,
    )
    mapp_buckets: list[Sequence[Observation]] = (
        list(mapp_rows.group_views_by_columns(["source"]))
        if (len(mapp_rows) > 0 and mapp_rows.has_column("source"))
        else ([mapp_rows] if len(mapp_rows) > 0 else [])
    )
    mapp_pool: StratifiedCyclicPool[Observation] | None = (
        StratifiedCyclicPool(
            mapp_buckets,
            stream_name="mapp_proteasome_ms",
            stratum_temperature=0.50,
            cyclic_without_replacement=_cyc,
            seed=int(seed) + 518,
        )
        if mapp_buckets
        else None
    )
    apc_pool = StratifiedCyclicPool(
        apc_buckets,
        stream_name="apc_perturbation_contrasts",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 510,
    )
    # Targeted observation-ID deduplication against active indirect comparison groups (#307).
    # Unrelated endpoints (e.g. peptide microarrays), singletons, and censored-only samples
    # are NEVER dropped just because an indirect weight is nonzero.
    from presto.data.indirect_assay_pairs import (
        deduplicate_direct_pool_against_indirect,
        deduplicate_run_buckets_against_indirect,
    )

    indirect_dedup_reconciliation: dict[str, Any] = {}
    if bool(dedup_indirect_raw_streams):
        if indirect_assay_sampler is not None:
            _y_cov = indirect_assay_sampler.covered_yeast_observation_ids(
                groups=bool(
                    float(indirect_yeast_offset_weight) > 0.0
                    or float(indirect_yeast_rank_gauss_weight) > 0.0
                ),
                within_sample=bool(float(indirect_yeast_rank_weight) > 0.0),
                double_diff=bool(float(indirect_yeast_double_diff_weight) > 0.0),
            )
            w10_yeast_buckets, indirect_dedup_reconciliation["yeast_display_binding"] = (
                deduplicate_run_buckets_against_indirect(
                    w10_yeast_buckets, _y_cov, stream_name="yeast_display_binding"
                )
            )
            _nk_cov = indirect_assay_sampler.covered_nk_observation_ids(
                groups=bool(float(indirect_nk_rank_gauss_weight) > 0.0),
                within_sample=bool(float(indirect_nk_rank_weight) > 0.0),
                double_diff=bool(float(indirect_nk_double_diff_weight) > 0.0),
            )
            w10_nk_buckets, indirect_dedup_reconciliation["nk_receptor_binding"] = (
                deduplicate_run_buckets_against_indirect(
                    w10_nk_buckets, _nk_cov, stream_name="nk_receptor_binding"
                )
            )
        if indirect_ms_sampler is not None:
            _qms_cov = indirect_ms_sampler.covered_mhc_observation_ids(
                groups=bool(
                    float(indirect_ms_offset_tobit_weight) > 0.0
                    or float(indirect_ms_rank_gauss_weight) > 0.0
                ),
                same_protein=bool(float(indirect_ms_mhc_same_protein_weight) > 0.0),
                within_sample=bool(
                    float(indirect_ms_rank_weight) > 0.0 or float(indirect_ms_huber_weight) > 0.0
                ),
                double_diff=bool(float(indirect_ms_double_diff_weight) > 0.0),
                asymmetric_lod=bool(float(indirect_ms_asymmetric_lod_weight) > 0.0),
            )
            w10_qabund_buckets, indirect_dedup_reconciliation["qabund_w10"] = (
                deduplicate_run_buckets_against_indirect(
                    w10_qabund_buckets, _qms_cov, stream_name="quantitative_ms_abundance_w10"
                )
            )
            if _qms_cov and w11_run_buckets:
                _dedup_w11_runs: list[tuple[ArrowPoolView, ArrowPoolView, ArrowPoolView]] = []
                _qms_b_before = sum(len(rb) for rb, _, _ in w11_run_buckets)
                _qms_b_removed = 0
                for rb, obs_r, lod_r in w11_run_buckets:
                    rb_f, rec_rb = deduplicate_direct_pool_against_indirect(
                        rb, _qms_cov, stream_name="quantitative_ms_abundance"
                    )
                    _qms_b_removed += int(rec_rb["removed_overlap"])
                    if len(rb_f) > 0:
                        obs_f, _ = deduplicate_direct_pool_against_indirect(
                            obs_r, _qms_cov, stream_name="quantitative_ms_abundance_obs"
                        )
                        lod_f, _ = deduplicate_direct_pool_against_indirect(
                            lod_r, _qms_cov, stream_name="quantitative_ms_abundance_lod"
                        )
                        _dedup_w11_runs.append((rb_f, obs_f, lod_f))
                w11_run_buckets = _dedup_w11_runs
                indirect_dedup_reconciliation["quantitative_ms_abundance"] = {
                    "stream": "quantitative_ms_abundance",
                    "before": _qms_b_before,
                    "covered_ids_provided": len(_qms_cov),
                    "removed_overlap": _qms_b_removed,
                    "retained_direct": sum(len(rb) for rb, _, _ in w11_run_buckets),
                    "buckets_after": len(w11_run_buckets),
                }

    yeast_pool = StratifiedCyclicPool(
        w10_yeast_buckets,
        stream_name="yeast_display_binding",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 511,
    )
    nk_pool = StratifiedCyclicPool(
        w10_nk_buckets,
        stream_name="nk_receptor_binding",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 512,
    )
    qabund_pool = StratifiedCyclicPool(
        w10_qabund_buckets,
        stream_name="quantitative_ms_abundance",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 513,
    )
    w11_rt_pool = StratifiedCyclicPool(
        w11_rt_buckets,
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 514,
    )
    w11_im_pool = StratifiedCyclicPool(
        w11_im_buckets,
        stream_name="ms_ion_mobility",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 515,
    )
    w11_phys_all_pool = StratifiedCyclicPool(
        w11_phys_buckets,
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 516,
    )
    w11_diadda_pool = StratifiedCyclicPool.from_flat(
        w11_diadda_train,
        stream_name="paired_dia_vs_dda_ms",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 517,
    )
    w11_run_deck_pool = StratifiedCyclicPool.from_flat(
        w11_run_buckets,
        stream_name="quantitative_ms_abundance",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 518,
    )
    crystal_rows: list[Observation] = []
    if use_crystal_registers:
        if hl_staged_dir is not None and (hl_staged_dir / "structural_registers.parquet").is_file():
            from presto.data.hitlist_v2_loader import load_hitlist_v2_structural_registers
            from presto.data.modular import Context

            v16_tr_regs = load_hitlist_v2_structural_registers(
                hl_staged_dir,
                splits=("train",),
                allow_test_split=False,
                shared_ctx=hl_v2_shared_ctx,
            )
            for rec in v16_tr_regs:
                core_s = rec.core_9mer or rec.binding_span
                if not core_s or len(core_s) < 5:
                    continue
                crystal_rows.append(
                    Observation(
                        observation_id=f"v16_sreg:{rec.register_id}:{rec.pdb_id}",
                        endpoint="qualitative_binding",
                        source="hitlist_v16_structural_registers",
                        peptide=rec.peptide,
                        mhc=(_enrich_mhc_4d(rec.mhc),),
                        value=1.0,
                        unit="binary",
                        split="train",
                        context=Context(delivery="peptide"),
                        provenance={
                            "crystal_register": {
                                "core_start": int(rec.core_start),
                                "core_9mer": rec.core_9mer,
                                "core": core_s,
                                "pdb_id": rec.pdb_id,
                            }
                        },
                    )
                )
            print(
                f"[v6] Loaded {len(crystal_rows)} leak-free TRAIN PDB crystal registers from "
                f"{hl_staged_dir / 'structural_registers.parquet'} (val/test strictly held out)",
                flush=True,
            )
        else:
            crys_rel = (
                "2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh"
                "/prepared/crystal-registers-v41.jsonl.gz"
            )
            crys_candidates = [
                mounted_vol / crys_rel,
                Path("artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"),
            ]
            if local_root is not None:
                crys_candidates.insert(0, local_root / "crystal-registers-v41.jsonl.gz")
            cp_found = next((p for p in crys_candidates if p.is_file()), None)
            if cp_found is None:
                try:
                    cp_found = _fetch(crys_rel)
                except Exception as exc:
                    print(
                        f"[v6] Warning: could not fetch crystal registers {crys_rel} ({exc})",
                        flush=True,
                    )
            if cp_found is not None and cp_found.is_file():
                crystal_rows = [
                    replace(r, mhc=tuple(_enrich_mhc_4d(m) for m in r.mhc)) if r.mhc else r
                    for r in load_crystal_register_observations(cp_found)
                ]
                print(
                    f"[v6] Loaded {len(crystal_rows)} PDB crystal registers from {cp_found}",
                    flush=True,
                )

    hl_train_cache_tag = str((hl_train.normalization_receipt or {}).get("disk_cache_key") or "")
    nested_sampler: ArrowNestedSetSampler | None = None
    if float(nested_consistency_weight) > 0.0:
        t_ns = time.monotonic()
        if hl_train_cache_tag and pool_cache_dir is not None:
            ns_key = f"nested_{hl_train_cache_tag}_n{len(elut_ii)}"
            ns_arrs, ns_hit = load_or_build_npz_index_cache(
                pool_cache_dir,
                ns_key,
                lambda: {
                    f"b{i}": arr
                    for i, arr in enumerate(
                        build_nested_set_sister_sampler(
                            elut_ii,
                            power=0.5,
                            cyclic=bool(cyclic_epoch_sampling),
                            seed=int(seed) + 601,
                        )._buckets
                    )
                },
            )
            ordered_b = [ns_arrs[f"b{i}"] for i in range(len(ns_arrs))]
            nested_sampler = ArrowNestedSetSampler(
                elut_ii,
                ordered_b,
                power=0.5,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 601,
            )
            ns_src = "cache" if ns_hit else "built"
        else:
            nested_sampler = build_nested_set_sister_sampler(
                elut_ii, power=0.5, cyclic=bool(cyclic_epoch_sampling), seed=int(seed) + 601
            )
            ns_src = "built"
        print(
            f"[v6] Loaded Class II nested-set sister sampler ({ns_src}) in "
            f"{time.monotonic() - t_ns:.1f}s: {len(nested_sampler):,} exact-substring "
            f"pairs across {nested_sampler.num_alleles} monoallelic alleles",
            flush=True,
        )

    qad_sampler_i: ArrowQuantAlleleDiffSampler | None = None
    qad_sampler_ii: ArrowQuantAlleleDiffSampler | None = None
    if float(quant_allele_diff_weight) > 0.0:
        t_qad = time.monotonic()
        qad_srcs: list[str] = []
        if int(quant_allele_diff_pairs_i) > 0:
            if hl_train_cache_tag and pool_cache_dir is not None:
                q1_key = f"qad_i_{hl_train_cache_tag}_n{len(bind_i)}"

                def _mk_q1() -> dict[str, np.ndarray]:
                    s1 = build_quant_allele_diff_sampler(
                        bind_i,
                        quant_endpoints=_aff_q_method_matched_eps,
                        cyclic=bool(cyclic_epoch_sampling),
                        seed=int(seed) + 602,
                    )
                    return {"hard": s1._hard, "general": s1._general}

                q1_arrs, q1_hit = load_or_build_npz_index_cache(pool_cache_dir, q1_key, _mk_q1)
                qad_sampler_i = ArrowQuantAlleleDiffSampler(
                    bind_i,
                    q1_arrs["hard"],
                    q1_arrs["general"],
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 602,
                )
                qad_srcs.append("I:cache" if q1_hit else "I:built")
            else:
                qad_sampler_i = build_quant_allele_diff_sampler(
                    bind_i,
                    quant_endpoints=_aff_q_method_matched_eps,
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 602,
                )
                qad_srcs.append("I:built")
        if int(quant_allele_diff_pairs_ii) > 0:
            if hl_train_cache_tag and pool_cache_dir is not None:
                q2_key = f"qad_ii_{hl_train_cache_tag}_n{len(bind_ii)}"

                def _mk_q2() -> dict[str, np.ndarray]:
                    s2 = build_quant_allele_diff_sampler(
                        bind_ii,
                        quant_endpoints=_aff_q_method_matched_eps,
                        cyclic=bool(cyclic_epoch_sampling),
                        seed=int(seed) + 603,
                    )
                    return {"hard": s2._hard, "general": s2._general}

                q2_arrs, q2_hit = load_or_build_npz_index_cache(pool_cache_dir, q2_key, _mk_q2)
                qad_sampler_ii = ArrowQuantAlleleDiffSampler(
                    bind_ii,
                    q2_arrs["hard"],
                    q2_arrs["general"],
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 603,
                )
                qad_srcs.append("II:cache" if q2_hit else "II:built")
            else:
                qad_sampler_ii = build_quant_allele_diff_sampler(
                    bind_ii,
                    quant_endpoints=_aff_q_method_matched_eps,
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 603,
                )
                qad_srcs.append("II:built")
        print(
            f"[v6] Loaded quant AlleleDiff samplers ({','.join(qad_srcs)}) in "
            f"{time.monotonic() - t_qad:.1f}s: "
            f"ClsI={qad_sampler_i.counts if qad_sampler_i is not None else 'off'} "
            f"ClsII={qad_sampler_ii.counts if qad_sampler_ii is not None else 'off'}",
            flush=True,
        )
    if pool_cache_dir is not None and (
        bool(locals().get("pool_cache_written", False))
        or bool(locals().get("ns_src", "") == "built")
        or any("built" in s for s in locals().get("qad_srcs", ()))
    ):
        _sync_cache_dir(pool_cache_dir)

    print(
        f"[v6] Loaded pools in {time.monotonic() - t_load:.1f}s (sys_ram={sys_ram_gb:.1f}GB): "
        f"elut_I={len(elut_i):,} elut_II={len(elut_ii):,} "
        f"affQ_I={len(aff_quant_i):,} affQual_I={len(aff_qual_i):,} "
        f"affQ_II={len(aff_quant_ii):,} affQual_II={len(aff_qual_ii):,} "
        f"stab_clean={len(stab_rows):,} ({len(stab_buckets)} strata, "
        f"quarantined_1014192_194={n_stab_quarantined:,}) "
        f"tc_I={len(tcell_i):,} ({len(tc_i_buckets)} fams) "
        f"tc_II={len(tcell_ii):,} ({len(tc_ii_buckets)} fams) "
        f"bulk={len(bulk_rows):,} "
        f"apc_contrasts={len(apc_contrast_pool):,}/{len(apc_contrast_val):,} "
        f"({len(apc_buckets)} studies) "
        f"q1_proc={len(q1_proc_train):,}/{len(q1_proc_val):,} xsp_val={len(xsp_val_rows):,}",
        flush=True,
    )

    aff_qi_div: SqrtStratifiedSampler | None = None
    aff_li_div: SqrtStratifiedSampler | None = None
    aff_qii_div: SqrtStratifiedSampler | None = None
    aff_lii_div: SqrtStratifiedSampler | None = None
    elut_i_mono_div: SqrtStratifiedSampler | None = None
    elut_i_multi_div: SqrtStratifiedSampler | None = None
    elut_ii_div: dict[str, SqrtStratifiedSampler] | None = None
    if bool(stratified_primary_sampling):
        t_div = time.monotonic()
        p_pow = float(primary_stratify_power)
        c1q_pow = (
            float(class1_quant_stratify_power)
            if float(class1_quant_stratify_power) > 0.0
            else p_pow
        )
        strat_mode_norm = str(primary_stratify_mode or "exogenous").strip().lower()
        exo_only = strat_mode_norm == "exogenous"
        aff_qi_div, aff_li_div = build_binding_diversity_samplers(
            bind_i,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            quant_power=c1q_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 101,
        )
        if aff_li_div.num_buckets == 0 and qual_bind_i is not None:
            _, aff_li_div = build_binding_diversity_samplers(
                qual_bind_i,
                quant_endpoints=_aff_q_eps,
                power=p_pow,
                exogenous_only=exo_only,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 101,
            )
        aff_qii_div, aff_lii_div = build_binding_diversity_samplers(
            bind_ii,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 202,
        )
        if aff_lii_div.num_buckets == 0 and qual_bind_ii is not None:
            _, aff_lii_div = build_binding_diversity_samplers(
                qual_bind_ii,
                quant_endpoints=_aff_q_eps,
                power=p_pow,
                exogenous_only=exo_only,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 202,
            )
        elut_i_mono_div, elut_i_multi_div = build_elut_i_diversity_samplers(
            elut_i,
            power=p_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 303,
        )
        elut_ii_div = build_elut_ii_diversity_samplers(
            elut_ii, power=p_pow, cyclic=bool(cyclic_epoch_sampling), seed=int(seed) + 404
        )
        print(
            f"[v6] Built zero-RAM primary diversity samplers in {time.monotonic() - t_div:.1f}s "
            f"(mode={strat_mode_norm}, power={p_pow:.2f}, e1_mono={float(elut_i_mono_frac):.2f}): "
            f"affQ_I={aff_qi_div.num_buckets}b affQual_I={aff_li_div.num_buckets}b "
            f"affQ_II={aff_qii_div.num_buckets}b affQual_II={aff_lii_div.num_buckets}b "
            f"elut_I={elut_i_mono_div.num_buckets}m/{elut_i_multi_div.num_buckets}p "
            f"elut_II={elut_ii_div['mono_any'].num_buckets}m/{elut_ii_div['all_any'].num_buckets}all",
            flush=True,
        )
    elif int(aff_qii_block_size) > 1:
        t_div = time.monotonic()
        p_pow = float(primary_stratify_power)
        aff_qii_div, _ = build_binding_diversity_samplers(
            bind_ii,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            exogenous_only=True,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 202,
        )
        print(
            f"[v6] Built exogenous Class II IC50 allele-block sampler in "
            f"{time.monotonic() - t_div:.1f}s (power={p_pow:.2f}, "
            f"block_size={int(aff_qii_block_size)}, buckets={aff_qii_div.num_buckets})",
            flush=True,
        )

    xsp_cohort_meta: dict[str, dict[str, Any]] = {}
    for xr in xsp_val_rows:
        xp = xr.provenance or {}
        cname = str(xp.get("cohort") or xr.source)
        if cname not in xsp_cohort_meta:
            xsp_cohort_meta[cname] = {
                "species": xp.get("species"),
                "decoy_proteome_id": xp.get("decoy_proteome_id"),
                "holdout_type": xp.get("holdout_type") or "unseen_peptide",
                "train_mhc_groove_overlap_rows": xp.get("train_mhc_groove_overlap_rows"),
            }

    corpus_manifest: dict[str, Any] = {
        "run_id": run_id,
        "ppv_mhc_sha256": ppv_mhc_sha256,
        "biology_sequence_catalog": biology_catalog_receipt,
        "external_comparison_panels": ext_panels_manifest,
        "dia_vs_dda_audit": dia_vs_dda_audit,
        "indirect_dedup_reconciliation": indirect_dedup_reconciliation,
        "corpus_mode": CORPUS_MODE,
        "exact_microbatch_parity": True,
        "stability_quarantine_enabled": True,
        "stability_clean_rows": len(stab_rows),
        "stability_quarantined_1014192_194": n_stab_quarantined,
        "stability_merge_receipt": stab_merge_receipt,
        "staged_pools": pool_stats,
        "stream_supervision_reconciliation": {},
        "holdout_coverage": {
            "part_b_proteome_decoy_ppv": (
                "pending" if ppv_suite is not None else "disabled_not_staged"
            ),
            "affinity_validation_isolated": (
                "pending" if "aff_val" in paths else "disabled_not_staged"
            ),
            "purified_half_life_clean74": (
                "pending" if "hl_val" in paths else "disabled_not_staged"
            ),
            "tcell_validation_isolated": (
                "pending" if "tc_val" in paths else "disabled_not_staged"
            ),
            "mechanistic_ko_and_cys_audit": (
                "pending" if ppv_suite is not None else "disabled_not_staged"
            ),
            "out_of_protein_holdout": "pending" if len(q1_proc_val) > 0 else "empty",
            "cross_species_holdout": (
                {"status": "pending", "cohorts": xsp_cohort_meta}
                if xsp_val_rows
                else "disabled_not_staged"
            ),
            "paired_dia_vs_dda_val": ("pending" if len(w11_diadda_val) > 0 else w11_diadda_val_src),
            "out_of_lab_holdout": "not_implemented",
        },
    }

    crystal_pool = StratifiedCyclicPool.from_flat(
        crystal_rows,
        stream_name="pdb_crystal_registers",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 519,
    )
    batch_recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=bool(protected_core_famo),
        boost_class2_affinity=bool(boost_cls2_ba),
        include_untyped_elution_ms=bool(untyped_elut_pool is not None),
        include_wave10=True,
        include_wave11=True,
        stratum_temperature=float(primary_stratify_power),
        class2_affinity_block_size=max(1, int(aff_qii_block_size) or 4),
    )
    _pool_sizes_for_proj: dict[str, int] = {
        "class1_elution_ms": len(elut_i),
        "class2_elution_ms": len(elut_ii),
        "untyped_elution_ms": len(untyped_elut_pool) if untyped_elut_pool is not None else 0,
        "class1_quantitative_affinity": len(aff_quant_i),
        "class1_qualitative_binding": len(aff_qual_i),
        "class2_quantitative_affinity": len(aff_quant_ii),
        "class2_qualitative_binding": len(aff_qual_ii),
        "peptide_mhc_stability": len(stab_pool),
        "class1_tcell_response": len(tc_i_pool),
        "class2_tcell_response": len(tc_ii_pool),
        "paired_tcr_recognition": len(tc_paired_pool),
        "antigen_processing_cleavage": len(q1_proc_pool),
        "mapp_proteasome_ms": len(mapp_pool) if mapp_pool is not None else 0,
        "bulk_proteomics_digests": len(bulk_pool),
        "apc_perturbation_contrasts": len(apc_pool),
        "yeast_display_binding": len(yeast_pool),
        "nk_receptor_binding": len(nk_pool),
        "quantitative_ms_abundance": len(qabund_pool)
        + sum(len(rb) for rb, _, _ in w11_run_buckets),
        "ms_retention_time": len(w11_rt_pool),
        "ms_ion_mobility": len(w11_im_pool),
        "paired_dia_vs_dda_ms": len(w11_diadda_pool),
        "class2_nested_set_pairs": len(nested_sampler) if nested_sampler is not None else 0,
        "cross_allele_affinity_pairs": (
            (len(qad_sampler_i) if qad_sampler_i is not None else 0)
            + (len(qad_sampler_ii) if qad_sampler_ii is not None else 0)
        ),
        "pdb_crystal_registers": len(crystal_pool),
    }
    step_allocator = RunnerBatchAllocator(
        batch_recipe,
        _pool_sizes_for_proj,
        RunnerBatchAllocationConfig(
            batch_size=int(batch_size),
            total_steps=int(steps),
            use_multipass_recipe=bool(use_multipass_recipe),
            protected_core_famo=bool(protected_core_famo),
            boost_cls2_ba=bool(boost_cls2_ba),
            is_v8=True,
            use_untyped_elution_ms=bool(untyped_elut_pool is not None),
            use_wave10_shards=True,
            use_wave11_shards=True,
            balanced_wave11_phys=True,
            scale_aux_with_batch_size=bool(scale_aux_with_batch_size),
            apc_batch_size=int(apc_batch_size),
            tcr_paired_batch_size=int(tcr_paired_batch_size),
            nested_consistency_weight=float(nested_consistency_weight),
            nested_batch_pairs=int(nested_batch_pairs),
            quant_allele_diff_weight=float(quant_allele_diff_weight),
            quant_allele_diff_pairs_i=int(quant_allele_diff_pairs_i),
            quant_allele_diff_pairs_ii=int(quant_allele_diff_pairs_ii),
            enzyme_contrast_weight=float(enzyme_contrast_weight),
            q1_num_buckets=len(q1_buckets),
            qabund_w10_rows=len(qabund_pool),
            w11_run_count=len(w11_run_deck_pool),
            w11_run_row_lengths=tuple(len(rb) for rb, _, _ in w11_run_buckets),
            w11_phys_all_rows=len(w11_phys_all_pool),
            w11_phys_bucket_count=len(w11_phys_buckets),
            qad_i_rows=len(qad_sampler_i) if qad_sampler_i is not None else 0,
            qad_ii_rows=len(qad_sampler_ii) if qad_sampler_ii is not None else 0,
            suppress_raw_yeast=False,
            suppress_raw_nk=False,
            suppress_raw_qms=False,
            aux_every_k_steps=int(aux_every_k_steps),
            fast_peptide_ms_batch_size=int(fast_peptide_ms_batch_size),
            fast_peptide_ms_weight=float(fast_peptide_ms_weight),
            w10_ms1_pos_rows=len(w10_ms1_pos),
            w10_ms1_neg_rows=len(w10_ms1_neg),
        ),
        exact_ligand_batch_size=exact_ligand_batch_size,
    )
    projected_epochs = step_allocator.project_epoch_coverage()
    print(
        step_allocator.format_projected_epoch_table(),
        flush=True,
    )
    corpus_manifest["projected_epoch_coverage"] = projected_epochs
    corpus_manifest["untyped_elution_ms_rows"] = (
        len(untyped_elut_pool) if untyped_elut_pool is not None else 0
    )

    # ONE shared class-agnostic 5..40 OTF decoy sampler with parent-length matching
    # + gentle same-length online hard-negative mining (k_uniform: default 4 for 2x real rows!)
    eff_k_unif = max(1, int(k_uniform_decoys))
    eff_k_unif_final = max(1, min(eff_k_unif, int(k_uniform_final_decoys)))
    _otf_extra_excl_il: frozenset[str] = frozenset()
    if paths.get("excl") is None and hl_protected is not None:
        # Standalone Hitlist v2 without legacy excl file: guarantee OTF decoys NEVER synthesize
        # any held-out VAL or sealed TEST peptide from the class-separated embargo index!
        _prot_peps: set[str] = set()
        for _sub_idx in (
            getattr(hl_protected, "cls1", None),
            getattr(hl_protected, "cls2", None),
            hl_protected,
        ):
            if _sub_idx is not None and hasattr(_sub_idx, "exact"):
                for _p_ex in _sub_idx.exact:
                    _prot_peps.add(str(_p_ex).strip().upper().replace("I", "L"))
        _otf_extra_excl_il = frozenset(_prot_peps)
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=paths["proteome"],
        excluded_il_keys_path=paths.get("excl"),
        excluded_il_keys=_otf_extra_excl_il,
        k_uniform=eff_k_unif,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=float(parent_length_fraction),
        class2_parent_length_fraction=float(class2_parent_length_fraction),
        hard_pool_size=int(hard_pool_size),
        k_hard=int(k_hard_final) if exact_ligand_batch_size else 0,
        k_uniform_final=eff_k_unif_final,
        k_hard_final=int(k_hard_final),
        k_hard_cls2_max=(int(k_hard_cls2_max) if int(k_hard_cls2_max) >= 0 else None),
        curriculum_start_frac=0.20,
        hard_negative_weight=0.80 if protected_core_famo else 0.75,
        decoy_loss_weight=0.85,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.50,
        mirror_parent_flank_missingness=True,
        matched_flank_dropout_p=float(flank_dropout_p),
        source_expression_index=source_expr_idx,
        matched_expression_dropout_p=float(source_expression_matched_dropout),
        apply_to_all_elution_positives=True,
    )

    sb_engine: Any | None = None
    if bool(use_shared_bank_negatives):
        from presto.training.shared_bank_negatives import (
            SharedBankNegativeEngine,
            build_known_allele_positive_il_index,
        )

        t_pos_idx = time.monotonic()
        known_al_pos = build_known_allele_positive_il_index((elut_i, elut_ii))
        sb_engine = SharedBankNegativeEngine(
            otf,
            k_neg=int(shared_bank_k_neg),
            k_hard=int(shared_bank_hard_k),
            bank_size_per_class=int(shared_bank_size),
            n_disjoint_sets=int(shared_bank_disjoint_sets),
            known_allele_pos_il=known_al_pos,
        )
        print(
            f"[v6] Async Shared-Bank Negative Engine ENABLED: "
            f"k_neg={shared_bank_k_neg} (k_hard={shared_bank_hard_k} semi-hard replay, "
            f"ring={sb_engine.hard_cache.ring_size}), bank_size={shared_bank_size}/class, "
            f"disjoint_sets={shared_bank_disjoint_sets}, "
            f"known_pos_excl={len(known_al_pos)} alleles ({time.monotonic() - t_pos_idx:.1f}s)",
            flush=True,
        )

    # Large-N unseen-study v16 elution validation suites (1:99 + top-0.1%, test_accessed=False)
    v16_largen_elut_i_suite: list[dict[str, Any]] = []
    v16_largen_elut_ii_suite: list[dict[str, Any]] = []
    v16_ma_elut_i_suite: list[dict[str, Any]] = []
    v16_ma_elut_ii_suite: list[dict[str, Any]] = []
    v16_disjoint_elut_i_suite: list[dict[str, Any]] = []
    v16_disjoint_elut_ii_suite: list[dict[str, Any]] = []
    v16_disjoint_ma_elut_i_suite: list[dict[str, Any]] = []
    v16_disjoint_ma_elut_ii_suite: list[dict[str, Any]] = []
    if _v16_elut_i_va_p is not None or _v16_elut_ii_va_p is not None:
        from presto.training.isolated_assay_eval import (
            DISJOINT_ELUTION_SUITE_SPECS,
            build_v16_largen_elution_suite,
            build_v16_multiallele_elution_suite,
        )

        v16_largen_elut_i_suite = build_v16_largen_elution_suite(
            _v16_elut_i_va_p,
            otf,
            max_alleles=15,
            max_pos_per_allele=120,
            k_neg=99,
            seed=int(seed) + 101,
        )
        v16_largen_elut_ii_suite = build_v16_largen_elution_suite(
            _v16_elut_ii_va_p,
            otf,
            max_alleles=15,
            max_pos_per_allele=120,
            k_neg=99,
            seed=int(seed) + 202,
        )
        v16_ma_elut_i_suite = build_v16_multiallele_elution_suite(
            _v16_elut_i_va_p,
            otf,
            max_bags=12,
            max_pos_per_bag=100,
            min_pos_per_bag=30,
            k_neg=99,
            seed=int(seed) + 303,
        )
        v16_ma_elut_ii_suite = build_v16_multiallele_elution_suite(
            _v16_elut_ii_va_p,
            otf,
            max_bags=8,
            max_pos_per_bag=100,
            min_pos_per_bag=20,
            k_neg=99,
            seed=int(seed) + 404,
        )
        v16_disjoint_elut_i_suite = build_v16_largen_elution_suite(
            _v16_elut_i_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_i"]
        )
        v16_disjoint_elut_ii_suite = build_v16_largen_elution_suite(
            _v16_elut_ii_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_ii"]
        )
        v16_disjoint_ma_elut_i_suite = build_v16_multiallele_elution_suite(
            _v16_elut_i_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_i"]
        )
        v16_disjoint_ma_elut_ii_suite = build_v16_multiallele_elution_suite(
            _v16_elut_ii_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_ii"]
        )
        _v16_elut_i_va_p = None
        _v16_elut_ii_va_p = None
        gc.collect()
        if v16_disjoint_elut_i_suite or v16_disjoint_elut_ii_suite:
            print(
                f"[v6] Staged Disjoint v16 SA elution val suites (0% ext-SoTA, 1:99): "
                f"Class I={sum(len(x['positives']) for x in v16_disjoint_elut_i_suite):,} pos/"
                f"{len(v16_disjoint_elut_i_suite)}al, "
                f"Class II={sum(len(x['positives']) for x in v16_disjoint_elut_ii_suite):,} pos/"
                f"{len(v16_disjoint_elut_ii_suite)}al",
                flush=True,
            )
        if v16_disjoint_ma_elut_i_suite or v16_disjoint_ma_elut_ii_suite:
            print(
                f"[v6] Staged Disjoint v16 MA elution val suites (0% ext-SoTA, 1:99): "
                f"Class I={sum(len(x['positives']) for x in v16_disjoint_ma_elut_i_suite):,} pos/"
                f"{len(v16_disjoint_ma_elut_i_suite)}bags, "
                f"Class II={sum(len(x['positives']) for x in v16_disjoint_ma_elut_ii_suite):,} pos/"
                f"{len(v16_disjoint_ma_elut_ii_suite)}bags",
                flush=True,
            )
        if v16_largen_elut_i_suite or v16_largen_elut_ii_suite:
            n_p1 = sum(len(x["positives"]) for x in v16_largen_elut_i_suite)
            n_p2 = sum(len(x["positives"]) for x in v16_largen_elut_ii_suite)
            print(
                f"[v6] Staged Large-N v16 unseen-study elution val suites (1:99): "
                f"Class I={n_p1:,} pos/{len(v16_largen_elut_i_suite)} alleles, "
                f"Class II={n_p2:,} pos/{len(v16_largen_elut_ii_suite)} alleles",
                flush=True,
            )
        if v16_ma_elut_i_suite or v16_ma_elut_ii_suite:
            n_ma1 = sum(len(x["positives"]) for x in v16_ma_elut_i_suite)
            n_ma2 = sum(len(x["positives"]) for x in v16_ma_elut_ii_suite)
            print(
                f"[v6] Staged Multi-Allele v16 unseen-study elution val suites (1:99): "
                f"Class I={n_ma1:,} pos/{len(v16_ma_elut_i_suite)} bags, "
                f"Class II={n_ma2:,} pos/{len(v16_ma_elut_ii_suite)} bags",
                flush=True,
            )

    # Smart biologically grounded negatives (cosine-decayed ratios, zero train-pos conflict):
    # 1. Causal cross-endpoint biophysical negatives (balanced across ClsI/ClsII/Stab + BS-scaled!)
    _elut_pos_pairs = elut_i.extract_positive_pair_keys(
        frozenset(("elution_observation",))
    ) | elut_ii.extract_positive_pair_keys(frozenset(("elution_observation",)))
    _tc_pos_pairs = tcell_i.extract_positive_pair_keys(
        frozenset(("tcell_response", "tcr_response", "tcr_binding"))
    ) | tcell_ii.extract_positive_pair_keys(
        frozenset(("tcell_response", "tcr_response", "tcr_binding"))
    )
    eff_causal_cap = max(24, int(round((24 if protected_core_famo else 48) * aux_scale)))
    causal_neg_gen = CausalCrossEndpointNegativeGenerator(
        positive_elution_pairs=_elut_pos_pairs,
        positive_tcell_pairs=_tc_pos_pairs,
        config=CausalNegativeConfig(
            enable_quant_nonbinder=True,
            quant_min_nm=20000.0,
            quant_elution_weight=0.25,
            quant_tcell_weight=0.20,
            enable_qual_nonbinder=False,
            enable_unstable_half_life=True,
            unstable_max_min=5.0,
            unstable_elution_weight=0.15,
            unstable_tcell_weight=0.15,
            emit_elution=True,
            emit_tcell=True,
            max_emitted_per_step=eff_causal_cap,
            schedule="cosine_decay",
            min_weight_scale=0.20,
        ),
        excluded_il_keys=otf.excluded_il_keys,
    )
    # 2. Full-catalog MHC pools in O(1) (0 MB RAM, 100% of studies instead of [:20_000] slice!)
    _full_mhc_seen: dict[tuple[str, str], MHCInput] = {}
    for _pool_m in (bind_i, bind_ii, elut_i, elut_ii):
        for _m0 in _pool_m.unique_mhc_catalog():
            _k0 = (_m0.groove1, _m0.groove2)
            if _k0 not in _full_mhc_seen:
                _full_mhc_seen[_k0] = _m0
    full_mhc_catalog: list[MHCInput] = list(_full_mhc_seen.values())
    synth_layerer = SyntheticNegativeLayerer(
        mhc_catalog=full_mhc_catalog,
        avg_fraction=0.05 if protected_core_famo else 0.10,
        schedule="cosine_decay",
        seed=seed,
    )
    # 3. Cross-allele MS-eluted binding InfoNCE pool with full-corpus false-negative exclusion
    #    and per-allele balanced reservoir (#229)
    allele_swap_pool = AlleleSwapPool(
        max_buffer_per_class=max(1024, int(round(1024 * aux_scale))),
        max_per_allele=32,
        positive_elution_pairs=_elut_pos_pairs,
    )
    allele_swap_pool.observe_batch(
        _draw_seq(elut_i, min(512, len(elut_i)), rng, name="as_seed_i")
        + _draw_seq(elut_ii, min(512, len(elut_ii)), rng, name="as_seed_ii")
    )

    aff_val = read_observations_parquet(paths["aff_val"]) if "aff_val" in paths else []
    hl_val = read_observations_parquet(paths["hl_val"]) if "hl_val" in paths else []
    tc_val = (
        [enrich_tcell_observation_context(r) for r in read_observations_parquet(paths["tc_val"])]
        if "tc_val" in paths
        else []
    )

    model: Any = PrestoV8(model_cfg).to(device)
    # Resolved PrestoConfig including groove_grid_slots & q5_rim_slots (#305)
    model_cfg = model.config
    opt: Any = build_v8_optimizer(
        model,
        optimizer_type=str(optimizer_type),
        lr=lr,
        weight_decay=1e-2,
        q0_lr_mult=1.5,
        scalar_lr_mult=1.5,
        adam_beta2=float(adam_beta2),
        bilinear_lr_mult=(
            float(bilinear_lr_mult)
            if (bilinear_lr_mult is not None and float(bilinear_lr_mult) > 0.0)
            else None
        ),
        bilinear_weight_decay=float(bilinear_weight_decay),
        muon_momentum=float(muon_momentum),
        muon_lr_mult=float(muon_lr_mult),
        fused_adamw=torch.cuda.is_available(),
    )
    if isinstance(opt, CompositeMuonAdamW):
        s_opt = opt.summary()
        print(
            f"[v6] Optimizer=CompositeMuonAdamW (lr_sched={lr_schedule}, "
            f"beta2={float(adam_beta2)}, muon_mom={float(muon_momentum)}, "
            f"muon={s_opt['muon_tensors']}t/{s_opt['muon_params']:,}p, "
            f"adamw={s_opt['adamw_tensors']}t/{s_opt['adamw_params']:,}p)",
            flush=True,
        )
    n_params = sum(p.numel() for p in model.parameters())
    ema = EMA(model, decay=0.995)
    if unified_famo and protected_core_famo:
        # 2-Tier Protected-Core FAMO:
        #   Tier 1 (Primary benchmark pillars): >=82% protected budget (elut/aff/stab/tc/proc)
        #   Tier 2 (Auxiliary Wave 10 mechanistic pins): <=18% capped (never starves Q0/Q3!)
        if bool(split_affinity_by_class):
            famo_fams: tuple[str, ...] = UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY
            famo_priors = {
                "elution": 0.36,
                "affinity_i": 0.11,
                "affinity_ii": 0.15,
                "stability": 0.11,
                "tcell": 0.09,
                "processing": 0.05,
                "yeast_continuous": 0.05,
                "apc_contrast": 0.03,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.010,
                "docking": 0.010,
            }
            famo_mins = {
                "elution": 0.34,
                "affinity_i": 0.09,
                "affinity_ii": 0.13,
                "stability": 0.10,
                "tcell": 0.08,
                "processing": 0.04,
                "yeast_continuous": 0.015,
                "apc_contrast": 0.010,
                "ms_detect": 0.008,
                "quant_abundance": 0.005,
                "nk_receptor": 0.005,
                "docking": 0.005,
            }
            famo_maxs = {
                "elution": 0.46,
                "affinity_i": 0.17,
                "affinity_ii": 0.21,
                "stability": 0.16,
                "tcell": 0.14,
                "processing": 0.08,
                "yeast_continuous": 0.08,
                "apc_contrast": 0.035,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.015,
                "docking": 0.015,
            }
        else:
            famo_fams = UNIFIED_FAMO_FAMILIES
            famo_priors = {
                "elution": 0.35,
                "affinity": 0.26,
                "stability": 0.11,
                "tcell": 0.09,
                "processing": 0.05,
                "yeast_continuous": 0.05,
                "apc_contrast": 0.03,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.010,
                "docking": 0.010,
            }
            famo_mins = {
                "elution": 0.34,
                "affinity": 0.24,
                "stability": 0.10,
                "tcell": 0.08,
                "processing": 0.04,
                "yeast_continuous": 0.015,
                "apc_contrast": 0.010,
                "ms_detect": 0.008,
                "quant_abundance": 0.005,
                "nk_receptor": 0.005,
                "docking": 0.005,
            }
            famo_maxs = {
                "elution": 0.46,
                "affinity": 0.34,
                "stability": 0.16,
                "tcell": 0.14,
                "processing": 0.08,
                "yeast_continuous": 0.08,
                "apc_contrast": 0.035,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.015,
                "docking": 0.015,
            }
        famo = FAMOBalancer(
            families=famo_fams,
            prior_weights=famo_priors,
            lr=0.06,
            gamma=0.01,
            min_weight=0.005,
            max_weight=0.48,
            min_weights=famo_mins,
            max_weights=famo_maxs,
        )
    elif unified_famo:
        famo_priors = {
            "elution": 0.25,
            "affinity": 0.20,
            "yeast_continuous": 0.11,
            "stability": 0.13,
            "tcell": 0.08,
            "apc_contrast": 0.07,
            "processing": 0.06,
            "ms_detect": 0.04,
            "quant_abundance": 0.02,
            "nk_receptor": 0.02,
            "docking": 0.02,
        }
        famo = FAMOBalancer(
            families=UNIFIED_FAMO_FAMILIES,
            prior_weights=famo_priors,
            lr=0.10,
            gamma=0.005,
            min_weight=0.015,
            max_weight=0.45,
        )
    else:
        famo = FAMOBalancer(
            prior_weights={"elution": 0.44, "affinity": 0.28, "stability": 0.16, "tcell": 0.12},
            lr=0.10,
            gamma=0.005,
            min_weight=0.12,
            max_weight=0.58,
        )

    train_exec_plan = HardwareRuntimePlanner.plan_training(
        model,
        hardware=hw_profile,
        allow_fp16=bool(use_fp16_amp),
        uses_shared_bank=bool(use_shared_bank_negatives),
    )
    can_bf16 = bool(train_exec_plan.use_bf16)
    use_fp16_cuda = bool(train_exec_plan.use_fp16)
    grad_scaler = torch.amp.GradScaler("cuda") if train_exec_plan.use_grad_scaler else None
    amp_mode_str = "bf16" if can_bf16 else ("fp16+GradScaler" if use_fp16_cuda else "fp32")

    from presto.data.hitlist_v2_cache import _hash_protected_embargo
    import hashlib as _hashlib

    _manifest_p_fp = hl_staged_dir / "manifest.json"
    _manifest_digest_fp = (
        _hashlib.sha256(_manifest_p_fp.read_bytes()).hexdigest()
        if _manifest_p_fp.is_file()
        else "missing"
    )
    _embargo_digest_fp = _hash_protected_embargo(hl_protected)
    # Strip volatile execution/path keys from train_config["run"] so explicit --resume-from,
    # alternate VM mount paths, or extended step budgets pass continuation verification (#310).
    _fp_train_cfg = train_cfg.to_dict()
    _fp_run = dict(_fp_train_cfg.get("run") or {})
    for _vol_k in (
        "resume_from",
        "auto_resume",
        "warm_start_from",
        "local_data_dir",
        "steps",
        "eval_every_steps",
        "sync_volume",
    ):
        _fp_run.pop(_vol_k, None)
    _fp_train_cfg["run"] = _fp_run
    continuation_fingerprint: dict[str, Any] = {
        "run_id": run_id,
        "manifest_sha256": _manifest_digest_fp,
        "embargo_sha256": _embargo_digest_fp,
        "model_config": model.config.to_dict(),
        "train_config": _fp_train_cfg,
    }

    _stateful_samplers: dict[str, Any] = {
        "cyclic_decks": cyclic_decks,
        "elut_i_mono_div": elut_i_mono_div,
        "elut_i_multi_div": elut_i_multi_div,
        "aff_qi_div": aff_qi_div,
        "aff_li_div": aff_li_div,
        "aff_qii_div": aff_qii_div,
        "aff_lii_div": aff_lii_div,
        "untyped_elut_pool": untyped_elut_pool,
        "stab_pool": stab_pool,
        "tc_i_pool": tc_i_pool,
        "tc_ii_pool": tc_ii_pool,
        "tc_paired_pool": tc_paired_pool,
        "q1_proc_pool": q1_proc_pool,
        "mapp_pool": mapp_pool,
        "bulk_pool": bulk_pool,
        "apc_pool": apc_pool,
        "yeast_pool": yeast_pool,
        "nk_pool": nk_pool,
        "qabund_pool": qabund_pool,
        "w11_rt_pool": w11_rt_pool,
        "w11_im_pool": w11_im_pool,
        "w11_phys_all_pool": w11_phys_all_pool,
        "w11_diadda_pool": w11_diadda_pool,
        "w11_run_deck_pool": w11_run_deck_pool,
        "crystal_pool": crystal_pool,
        "nested_sampler": nested_sampler,
        "qad_sampler_i": qad_sampler_i,
        "qad_sampler_ii": qad_sampler_ii,
        "indirect_ms_sampler": indirect_ms_sampler,
        "indirect_assay_sampler": indirect_assay_sampler,
    }
    if elut_ii_div is not None:
        for _ek, _ev in elut_ii_div.items():
            _stateful_samplers[f"elut_ii_div.{_ek}"] = _ev

    def _capture_sampler_states() -> dict[str, Any]:
        out_s: dict[str, Any] = {}
        for _sk, _so in _stateful_samplers.items():
            if _so is not None and callable(getattr(_so, "state_dict", None)):
                out_s[_sk] = _so.state_dict()
        return out_s

    _schema_upgrade_aux_samplers = frozenset({"w11_diadda_pool"})

    def _restore_sampler_states(saved_s: Mapping[str, Any]) -> None:
        for _sk, _sd in saved_s.items():
            _so = _stateful_samplers.get(_sk)
            if _so is not None and callable(getattr(_so, "load_state_dict", None)):
                try:
                    _so.load_state_dict(_sd)
                except ValueError as _se:
                    if _sk in _schema_upgrade_aux_samplers:
                        print(
                            f"[presto] Resetting auxiliary sampler {_sk!r} cursor after "
                            f"schema upgrade ({_se})",
                            flush=True,
                        )
                    else:
                        raise

    start_step = 0
    val_hist: list[dict[str, Any]] = []
    restored_ckpt_meta: dict[str, Any] = {}
    eff_resume_from, _, did_auto_resume = resolve_auto_resume_checkpoint(
        out_dir=out_dir,
        vol_out_prefix=vol_out_prefix,
        fetch_fn=(
            (lambda rel: _fetch(rel, force_refresh=True, require_volume=True))
            if _remote_vol_configured
            else None
        ),
        resume_from=resume_from,
        auto_resume=bool(auto_resume),
        require_remote_backend=_remote_vol_configured,
    )
    if did_auto_resume:
        print(
            f"[v6] auto_resume: found existing checkpoint {eff_resume_from} for run_id={run_id}",
            flush=True,
        )
    elif bool(auto_resume) and not resume_from:
        print(
            f"[v6] auto_resume: no checkpoint at {vol_out_prefix}/last.pt; starting fresh.",
            flush=True,
        )

    if eff_resume_from:
        ckpt_file = (
            Path(eff_resume_from)
            if Path(eff_resume_from).is_file()
            else _fetch(eff_resume_from, force_refresh=True, require_volume=_remote_vol_configured)
        )
        restored_samplers: dict[str, Any] = {}
        start_step, val_hist, prev_rid = restore_v6_checkpoint(
            ckpt_file,
            model=model,
            optimizer=opt,
            famo=famo,
            rng=rng,
            device=device,
            ema=ema,
            expected_fingerprint=continuation_fingerprint,
            scaler=grad_scaler,
            sampler_state_out=restored_samplers,
            ckpt_meta_out=restored_ckpt_meta,
        )
        if restored_samplers:
            _restore_sampler_states(restored_samplers)
        if did_auto_resume:
            for _sync_fname in ("telemetry.jsonl", "val_trajectory.jsonl"):
                _local_f = out_dir / _sync_fname
                if not _local_f.is_file() and _remote_vol_configured:
                    try:
                        _pulled_f = _fetch(f"{vol_out_prefix}/{_sync_fname}", force_refresh=True)
                        if _pulled_f.is_file() and _pulled_f.stat().st_size > 0:
                            _local_f.write_bytes(_pulled_f.read_bytes())
                    except Exception:
                        pass
        print(
            f"[v6] Full continuation resume from {eff_resume_from} (prev_run_id={prev_rid}) "
            f"at step={start_step} (restored {len(val_hist)} val checkpoints, "
            f"{len(restored_samplers)} stateful samplers)",
            flush=True,
        )
    elif warm_start_from:
        ckpt_file = (
            Path(warm_start_from)
            if Path(warm_start_from).is_file()
            else _fetch(warm_start_from, force_refresh=True)
        )
        _, _, prev_rid = restore_v6_checkpoint(
            ckpt_file,
            model=model,
            optimizer=None,
            famo=None,
            rng=None,
            device=device,
            ema=ema,
            weights_only_warm_start=True,
        )
        print(
            f"[v6] Weights-only warm start from {warm_start_from} (source_run_id={prev_rid}) "
            f"under fresh run_id={run_id} (EMA reset to loaded weights, updates=0)",
            flush=True,
        )

    arch_lbl = (
        f"PrestoV9(pos={model_cfg.backbone.pos_encoding}/"
        f"pfr={model_cfg.binding.pfr_pos_mode}/"
        f"bag={model_cfg.presentation.bag_agg_mode}/"
        f"ms={model_cfg.mass_spec.encoder_mode})"
    )
    print(
        f"[v6] Built {arch_lbl} preset={size_preset} ({n_params:,} params, zero sidecars)",
        flush=True,
    )
    print(f"[v6] Execution plan: {train_exec_plan.summary()}", flush=True)
    print(
        f"[v6] AMP precision={amp_mode_str} wave11=True",
        flush=True,
    )
    # Build unique 4-domain MHC catalog in O(1) directly from Arrow shard metadata!
    mhc_catalog: list[MHCInput] = []
    if bool(init_structural_priors) and start_step == 0:
        seen_m_cat: dict[tuple[str, str], MHCInput] = {}
        for pool_src in (bind_i, bind_ii, elut_i, elut_ii):
            for m0 in pool_src.unique_mhc_catalog():
                k0 = (m0.groove1, m0.groove2)
                if k0 not in seen_m_cat:
                    seen_m_cat[k0] = m0
        mhc_catalog = list(seen_m_cat.values())
    if (
        bool(init_structural_priors)
        and start_step == 0
        and not eff_resume_from
        and not warm_start_from
    ):
        init_rec = initialize_v8_structural_priors(model, mhc_catalog)
        ema = EMA(model, decay=0.995)
        print(
            f"[v6] Applied zero-sidecar pre-training structural priors ({len(mhc_catalog)} MHC): "
            f"{init_rec}",
            flush=True,
        )
    # Compile pure-tensor hot submodules AFTER structural prior init & checkpoint restore (#231).
    # EMA uses canonical uncompiled keys, so both fresh and --auto-resume runs stay 100% synced.
    if bool(use_torch_compile) and train_exec_plan.allow_torch_compile:
        compiled_mods = compile_v8_submodules(model, mode=str(torch_compile_mode or "default"))
        print(
            f"[v6] torch.compile enabled (mode={torch_compile_mode}): compiled {compiled_mods}",
            flush=True,
        )

    def _sample_wave11_runs(
        n_runs: int = 2, max_per_run: int = 16, sample_rng: random.Random = rng
    ) -> list[Observation]:
        if len(w11_run_deck_pool) == 0:
            return []
        chosen = w11_run_deck_pool.sample(sample_rng, min(n_runs, len(w11_run_deck_pool)))
        out_r: list[Observation] = []
        for rb, obs_r, lod_r in chosen:
            if len(rb) <= max_per_run:
                out_r.extend(rb)
            elif len(obs_r) > 0 and len(lod_r) > 0:
                n_lod = min(len(lod_r), max(2, max_per_run // 4))
                n_obs = min(len(obs_r), max_per_run - n_lod)
                out_r.extend(_draw_seq(obs_r, n_obs, sample_rng, name="w11_run_obs"))
                out_r.extend(_draw_seq(lod_r, n_lod, sample_rng, name="w11_run_lod"))
            else:
                out_r.extend(_draw_seq(rb, max_per_run, sample_rng, name="w11_run_all"))
        return out_r

    init_cap = int(train_exec_plan.initial_micro_cap)
    sb_skip_max = (
        max(int(train_exec_plan.sb_skip_ckpt_budget) * 4, 262144)
        if (bool(use_shared_bank_negatives) and hw_profile.total_vram_gb >= 70.0)
        else (
            max(int(train_exec_plan.sb_skip_ckpt_budget) * 2, 65536)
            if (bool(use_shared_bank_negatives) and hw_profile.total_vram_gb >= 35.0)
            else 0
        )
    )
    micro_ctrl = AdaptiveMicrobatchController(
        init_cap,
        min_cap=64,
        max_cap=16384,
        target_low=float(train_exec_plan.aimd_target_low),
        target_high=float(train_exec_plan.aimd_target_high),
        sb_skip_ckpt_budget=int(train_exec_plan.sb_skip_ckpt_budget),
        sb_skip_ckpt_max=int(sb_skip_max),
        max_oom_backoff_level=2,
    )
    micro_cap = micro_ctrl.micro_cap
    telem_path = out_dir / "telemetry.jsonl"
    val_path = out_dir / "val_trajectory.jsonl"

    # Preserve restored val_history in val_trajectory.jsonl if resuming into a fresh local dir
    if val_hist and not val_path.is_file():
        for prev_rec in val_hist:
            upsert_val_trajectory_record(val_path, prev_rec, run_id=run_id)

    t_train = time.monotonic()

    ligand_epoch = None
    if exact_ligand_batch_size:
        from presto.training.ligand_epoch import LigandEpoch

        ligand_epoch = LigandEpoch(
            (len(elut_i), len(elut_ii)),
            exact_ligand_batch_size,
            seed,
            out_dir / "ligand_epoch.jsonl",
            start_step=start_step,
        )
        if steps != ligand_epoch.steps:
            raise ValueError(
                f"Expected {ligand_epoch.steps} steps for "
                f"{ligand_epoch.sizes} typed ligand rows, got {steps}"
            )
        print(f"[v6] Exact ligand traversal {ligand_epoch.report()}", flush=True)

    def _build_cpu_step(step: int) -> dict[str, Any]:
        """Pure-CPU step assembly executed on the background prefetch worker."""
        alloc = step_allocator.step_allocation(step)
        stg = alloc.stage
        ac = alloc.counts
        elut_step = max(1, step - int(stg["elution_stage_start"]) + 1)
        elut_total = max(1, steps - int(stg["elution_stage_start"]) + 1)
        hard_groups: list[tuple[str, list[Observation]]] = []
        hard_mine_parents: list[Observation] = []
        hard_cache_parents: list[Observation] = []
        eff_k_hard = 0

        aux_k = max(1, int(aux_every_k_steps))
        run_aux_step = (aux_k <= 1) or (((step - 1) % aux_k) == 0)
        aux_draws = sample_auxiliary_streams_for_step(
            alloc,
            rng=rng,
            tc_paired_pool=tc_paired_pool,
            yeast_pool=yeast_pool,
            nk_pool=nk_pool,
            qabund_pool=qabund_pool,
            w11_run_sampler=_sample_wave11_runs,
            w11_rt_pool=w11_rt_pool,
            w11_im_pool=w11_im_pool,
            w11_phys_all_pool=w11_phys_all_pool,
            w11_phys_buckets=w11_phys_buckets,
            crystal_pool=crystal_pool,
            apc_pool=apc_pool,
            w11_diadda_pool=w11_diadda_pool,
            nested_sampler=nested_sampler,
            qad_sampler_i=qad_sampler_i,
            qad_sampler_ii=qad_sampler_ii,
            w10_ms1_pos=w10_ms1_pos,
            w10_ms1_neg=w10_ms1_neg,
            mapp_pool=mapp_pool,
            draw_seq_fn=_draw_seq,
            quant_allele_diff_hard_frac=float(quant_allele_diff_hard_frac),
            sample_aux_contrasts=run_aux_step,
        )
        apc_batch: list[Observation] = aux_draws["apc_batch"]
        dia_dda_batch = aux_draws["dia_dda_batch"]
        nested_batch: list[tuple[Observation, Observation]] = aux_draws["nested_batch"]
        qad_batch: list[tuple[Observation, Observation]] = aux_draws["qad_batch"]

        # Joint multi-modal batch assembly
        n_elut_i = ac["class1_elution_ms"]
        n_elut_ii = ac["class2_elution_ms"]
        n_elut_untyped = ac["untyped_elution_ms"]
        n_aff_qi = ac["class1_quantitative_affinity"]
        n_aff_li = ac["class1_qualitative_binding"]
        n_aff_qii = ac["class2_quantitative_affinity"]
        n_aff_lii = ac["class2_qualitative_binding"]
        n_stab = ac["peptide_mhc_stability"]
        n_tc_i = ac["class1_tcell_response"]
        n_tc_ii = ac["class2_tcell_response"]
        n_proc = ac["antigen_processing_cleavage"]
        n_bulk = ac["bulk_proteomics_digests"]
        n_e2_req = 0 if ligand_epoch else min(n_elut_ii, len(elut_ii))
        mono_e2_warmup_steps = min(300, int(float(monoallelic_cls2_warmup_frac) * elut_total))
        use_mono_e2 = (
            float(monoallelic_cls2_warmup_frac) > 0.0
            and len(elut_ii_mono) >= max(32, n_e2_req)
            and elut_step < mono_e2_warmup_steps
        )
        if n_e2_req <= 0:
            elut_ii_batch: list[Observation] = []
        elif elut_ii_div is not None:
            if use_mono_e2:
                prog_m = float(elut_step) / float(max(1, mono_e2_warmup_steps))
                mono_frac = 0.80 - 0.30 * prog_m  # 80% -> 50% mono-allelic over warmup
                n_mono = min(len(elut_ii_mono), max(1, int(round(n_e2_req * mono_frac))))
                n_rest = max(0, n_e2_req - n_mono)
                e2_mono_part = (
                    sample_class2_curriculum_stratified(
                        elut_ii_div["mono_short"],
                        elut_ii_div["mono_long"],
                        n_mono,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                    )
                    if (
                        use_class2_short_curriculum
                        and len(elut_ii_div["mono_short"]) > 0
                        and len(elut_ii_div["mono_long"]) > 0
                    )
                    else elut_ii_div["mono_any"].sample(rng, n_mono)
                )
                e2_rest_part = (
                    sample_class2_curriculum_stratified(
                        elut_ii_div["all_short"],
                        elut_ii_div["all_long"],
                        n_rest,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                    )
                    if (
                        n_rest > 0
                        and use_class2_short_curriculum
                        and len(elut_ii_div["all_short"]) > 0
                        and len(elut_ii_div["all_long"]) > 0
                    )
                    else (elut_ii_div["all_any"].sample(rng, n_rest) if n_rest > 0 else [])
                )
                elut_ii_batch = e2_mono_part + e2_rest_part
            else:
                elut_ii_batch = (
                    sample_class2_curriculum_stratified(
                        elut_ii_div["all_short"],
                        elut_ii_div["all_long"],
                        n_e2_req,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                    )
                    if (
                        use_class2_short_curriculum
                        and len(elut_ii_div["all_short"]) > 0
                        and len(elut_ii_div["all_long"]) > 0
                    )
                    else elut_ii_div["all_any"].sample(rng, n_e2_req)
                )
        elif use_mono_e2:
            prog_m = float(elut_step) / float(
                max(1, int(float(monoallelic_cls2_warmup_frac) * elut_total))
            )
            mono_frac = 0.80 - 0.30 * prog_m  # 80% -> 50% mono-allelic over warmup
            n_mono = min(len(elut_ii_mono), max(1, int(round(n_e2_req * mono_frac))))
            n_rest = max(0, n_e2_req - n_mono)
            _e2_draw_fn = (
                (lambda s, k: cyclic_decks.draw(s, k, name="elut_ii_curric"))
                if cyclic_decks is not None
                else None
            )
            e2_mono_part = (
                sample_class2_curriculum(
                    elut_ii_mono_short,
                    elut_ii_mono_long,
                    n_mono,
                    rng,
                    step=elut_step,
                    warmup_steps=max(1, int(0.40 * elut_total)),
                    start_short_frac=0.65,
                    draw_fn=_e2_draw_fn,
                )
                if (use_class2_short_curriculum and elut_ii_mono_short and elut_ii_mono_long)
                else _draw_seq(elut_ii_mono, n_mono, rng, name="elut_ii_mono")
            )
            e2_rest_part = (
                sample_class2_curriculum(
                    elut_ii_short,
                    elut_ii_long,
                    n_rest,
                    rng,
                    step=elut_step,
                    warmup_steps=max(1, int(0.40 * elut_total)),
                    start_short_frac=0.65,
                    draw_fn=_e2_draw_fn,
                )
                if (n_rest > 0 and use_class2_short_curriculum and elut_ii_short and elut_ii_long)
                else (_draw_seq(elut_ii, n_rest, rng, name="elut_ii") if n_rest > 0 else [])
            )
            elut_ii_batch = e2_mono_part + e2_rest_part
        else:
            _e2_draw_fn = (
                (lambda s, k: cyclic_decks.draw(s, k, name="elut_ii_curric"))
                if cyclic_decks is not None
                else None
            )
            elut_ii_batch = (
                sample_class2_curriculum(
                    elut_ii_short,
                    elut_ii_long,
                    n_e2_req,
                    rng,
                    step=elut_step,
                    warmup_steps=max(1, int(0.40 * elut_total)),
                    start_short_frac=0.65,
                    draw_fn=_e2_draw_fn,
                )
                if (use_class2_short_curriculum and elut_ii_short and elut_ii_long)
                else _draw_seq(elut_ii, n_e2_req, rng, name="elut_ii")
            )
        bulk_batch = bulk_pool.sample(rng, n_bulk) if n_bulk > 0 else []
        untyped_batch = (
            untyped_elut_pool.sample(rng, n_elut_untyped)
            if (untyped_elut_pool is not None and n_elut_untyped > 0)
            else []
        )
        n_e1_req = 0 if ligand_epoch else min(n_elut_i, len(elut_i))
        if n_e1_req <= 0:
            elut_i_batch: list[Observation] = []
        elif elut_i_mono_div is not None and elut_i_multi_div is not None:
            if len(elut_i_mono_div) > 0 and len(elut_i_multi_div) > 0:
                n_e1_m = max(1, min(n_e1_req, int(round(n_e1_req * float(elut_i_mono_frac)))))
                n_e1_p = max(0, n_e1_req - n_e1_m)
                elut_i_batch = elut_i_mono_div.sample(rng, n_e1_m) + elut_i_multi_div.sample(
                    rng, n_e1_p
                )
            elif len(elut_i_mono_div) > 0:
                elut_i_batch = elut_i_mono_div.sample(rng, n_e1_req)
            else:
                elut_i_batch = elut_i_multi_div.sample(rng, n_e1_req)
        else:
            elut_i_batch = _draw_seq(elut_i, n_e1_req, rng, name="elut_i")
        if ligand_epoch:
            idx_i, idx_ii = ligand_epoch.indices(step)
            elut_i_batch = elut_i.materialize_indices(idx_i)
            elut_ii_batch = elut_ii.materialize_indices(idx_ii)
        raw_batch = (
            elut_i_batch
            + elut_ii_batch
            + untyped_batch
            + (
                (
                    aff_qi_div.sample(rng, min(n_aff_qi, len(aff_qi_div)))
                    if aff_qi_div is not None and len(aff_qi_div) > 0
                    else _draw_seq(aff_quant_i, n_aff_qi, rng, name="aff_quant_i")
                )
                if n_aff_qi > 0
                else []
            )
            + (
                (
                    aff_li_div.sample(rng, min(n_aff_li, len(aff_li_div)))
                    if aff_li_div is not None and len(aff_li_div) > 0
                    else _draw_seq(aff_qual_i, n_aff_li, rng, name="aff_qual_i")
                )
                if n_aff_li > 0
                else []
            )
            + (
                (
                    (
                        aff_qii_div.sample_blocks(
                            rng,
                            min(n_aff_qii, len(aff_qii_div)),
                            block_size=(
                                int(aff_qii_block_size)
                                if int(aff_qii_block_size) > 0
                                else (4 if bool(use_multipass_recipe) else 1)
                            ),
                        )
                        if (int(aff_qii_block_size) > 1 or bool(use_multipass_recipe))
                        else aff_qii_div.sample(rng, min(n_aff_qii, len(aff_qii_div)))
                    )
                    if aff_qii_div is not None and len(aff_qii_div) > 0
                    else _draw_seq(aff_quant_ii, n_aff_qii, rng, name="aff_quant_ii")
                )
                if n_aff_qii > 0
                else []
            )
            + (
                (
                    aff_lii_div.sample(rng, min(n_aff_lii, len(aff_lii_div)))
                    if aff_lii_div is not None and len(aff_lii_div) > 0
                    else _draw_seq(aff_qual_ii, n_aff_lii, rng, name="aff_qual_ii")
                )
                if n_aff_lii > 0
                else []
            )
            + (stab_pool.sample(rng, n_stab) if n_stab > 0 else [])
            + (tc_i_pool.sample(rng, n_tc_i) if n_tc_i > 0 else [])
            + (tc_ii_pool.sample(rng, n_tc_ii) if n_tc_ii > 0 else [])
            + (q1_proc_pool.sample(rng, n_proc) if n_proc > 0 else [])
            + bulk_batch
            + aux_draws["raw_aux"]
        )
        # Smart cross-allele MS binding InfoNCE groups (pure Q0 pocket specificity).
        # Always observe positives on even steps so aux_every_k_steps=2 never misses 50% of data.
        as_anchors = max(16, int(round(24 * aux_scale))) if batch_size >= 512 else 16
        as_negs = 20 if batch_size >= 512 else 16
        if run_aux_step:
            as_groups = allele_swap_pool.sample_groups(
                raw_batch, rng, anchors_per_class=as_anchors, negatives_per_anchor=as_negs
            )
        else:
            allele_swap_pool.observe_batch(raw_batch)
            as_groups = []
        # Smart biologically grounded negatives: OTF proteome + balanced causal +
        # full-catalog pocket-scrambled binding & cross-class swaps (all cosine-decayed!)
        synth_aug, _ = synth_layerer.augment_batch(
            raw_batch, step=elut_step, total_steps=elut_total, rng=rng
        )
        synth_only = [r for r in synth_aug[len(raw_batch) :] if len(r.peptide) >= 5]
        batch = otf.augment_batch(
            raw_batch,
            rng,
            step=elut_step,
            total_steps=elut_total,
            include_uniform_elution=(sb_engine is None),
        )
        matched_parents = batch[: len(raw_batch)]
        batch, _ = causal_neg_gen.augment_batch(
            batch, step=elut_step, total_steps=elut_total, rng=rng
        )
        batch.extend(synth_only)
        if sb_engine is not None:
            eff_k_hard = 0
        else:
            _, eff_k_hard = otf.effective_counts(step=elut_step, total_steps=elut_total)
            hnm_every = max(1, int(hard_decoy_every_k_steps))
            do_mine_hard = (hnm_every <= 1) or (((step - 1) % hnm_every) == 0)
            if eff_k_hard > 0:
                if do_mine_hard:
                    if int(hard_decoy_shared_bank_size) > 0:
                        hard_mine_parents = list(matched_parents)
                    else:
                        hard_groups = otf.sample_hard_candidates(
                            matched_parents, rng, step=elut_step, total_steps=elut_total
                        )
                else:
                    hard_cache_parents = list(matched_parents)
        focal_g = 0.0 if elut_step < int(0.30 * elut_total) else 1.5

        indirect_ms_batch = (
            indirect_ms_sampler.sample_bundle(rng)
            if (run_aux_step and indirect_ms_sampler is not None and stg["enable_elution"])
            else None
        )
        indirect_assay_batch = (
            indirect_assay_sampler.sample_bundle(rng)
            if (run_aux_step and indirect_assay_sampler is not None and stg["enable_q0"])
            else None
        )
        fp_out = sample_fast_peptide_ms_for_step(
            alloc,
            rng=rng,
            bulk_pool=bulk_pool,
            w11_rt_pool=w11_rt_pool,
            w11_im_pool=w11_im_pool,
            w10_ms1_pos=w10_ms1_pos,
            w10_ms1_neg=w10_ms1_neg,
            draw_seq_fn=_draw_seq,
            augment_bulk_fn=lambda rows_b: otf.augment_batch(
                rows_b, rng, step=elut_step, total_steps=elut_total
            ),
        )
        fast_peptide_ms_rows: list[Observation] = list(fp_out["rows"])
        shared_bank_cpu = (
            sb_engine.build_collated_bank(
                batch,
                model,
                random.Random(int(seed) * 1_000_039 + int(step)),
                step=step,
                total_steps=steps,
                pin_memory=train_exec_plan.pin_memory,
                training=True,
            )
            if (sb_engine is not None and stg["enable_elution"])
            else None
        )
        collated_batch_cpu = None
        fast_peptide_ms_collated_cpu = None
        apc_cswap_collated_cpu = None
        if bool(use_tensor_collation):
            from presto.data.tensor_batch import collate_observations_to_v8_batch

            # When not mining new hard decoys on GPU this step, fold cached hard decoys right
            # inside the CPU worker and pre-collate the entire batch asynchronously!
            if eff_k_hard > 0 and hard_cache_parents and not hard_mine_parents and not hard_groups:
                cached_decoys_cpu, _ = otf.sample_cached_hard_decoys(
                    hard_cache_parents,
                    random.Random(int(seed) * 1_000_003 + int(step)),
                    k_hard_override=eff_k_hard,
                )
                batch.extend(cached_decoys_cpu)
                hard_cache_parents = []
            if not hard_mine_parents and not hard_groups:
                collated_batch_cpu = collate_observations_to_v8_batch(
                    batch,
                    model,
                    receptors=("CD8", "CD4", "coreceptor_independent"),
                    compute_receptors=True,
                    training=True,
                    pin_memory=train_exec_plan.pin_memory,
                    rng=random.Random(int(seed) * 1_000_043 + int(step)),
                )
            if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0:
                fast_peptide_ms_collated_cpu = collate_observations_to_v8_batch(
                    fast_peptide_ms_rows,
                    model,
                    receptors=(),
                    compute_receptors=False,
                    training=True,
                    pin_memory=train_exec_plan.pin_memory,
                    rng=random.Random(int(seed) * 1_000_051 + int(step)),
                )
            if run_aux_step:
                from presto.training.contrasts import (
                    _prepare_apc_contrast_pairs,
                    _prepare_coreceptor_swap_rows,
                )

                apc_p_cpu, apc_c_cpu, _ = (
                    _prepare_apc_contrast_pairs(apc_batch) if apc_batch else ([], [], [])
                )
                csw_cpu = (
                    _prepare_coreceptor_swap_rows(batch)
                    if (
                        stg["enable_tcell"]
                        and float(coreceptor_swap_weight) > 0.0
                        and not hard_mine_parents
                        and not hard_groups
                    )
                    else []
                )
                comb_cpu = apc_p_cpu + apc_c_cpu + csw_cpu
                if comb_cpu:
                    apc_cswap_collated_cpu = collate_observations_to_v8_batch(
                        comb_cpu,
                        model,
                        receptors=(),
                        compute_receptors=False,
                        training=True,
                        pin_memory=train_exec_plan.pin_memory,
                    )
        return {
            "stg": stg,
            "batch": batch,
            "collated_batch": collated_batch_cpu,
            "shared_bank_batch": shared_bank_cpu,
            "as_groups": as_groups,
            "hard_groups": hard_groups,
            "hard_mine_parents": hard_mine_parents,
            "hard_cache_parents": hard_cache_parents,
            "eff_k_hard": int(eff_k_hard),
            "apc_batch": apc_batch,
            "apc_cswap_collated": apc_cswap_collated_cpu,
            "focal_g": float(focal_g),
            "dia_dda_batch": dia_dda_batch,
            "nested_batch": nested_batch,
            "qad_batch": qad_batch,
            "indirect_ms_batch": indirect_ms_batch,
            "indirect_assay_batch": indirect_assay_batch,
            "fast_peptide_ms_rows": fast_peptide_ms_rows,
            "fast_peptide_ms_collated": fast_peptide_ms_collated_cpu,
            "run_aux_step": bool(run_aux_step),
            "aux_weight_mult": float(min(aux_k, 4)) if run_aux_step else 0.0,
            "fast_ms_raw_n": len(fp_out["raw_rows"]),
            "fast_ms_aug_added": int(fp_out["augmented_rows_added"]),
            "rng_state": rng.getstate(),
            "committed_rng_state": {
                "py": rng.getstate(),
                "np": np.random.get_state(),
            },
            "committed_sampler_state": _capture_sampler_states(),
        }

    supervised_step_counts: dict[str, int] = {
        "total_batches": 0,
        "raw_batch_rows": 0,
        "apc_rows": 0,
        "fast_ms_raw_rows": 0,
        "fast_ms_augmented_rows": 0,
    }

    def _run_gpu_step(step: int, payload: dict[str, Any], wait_ms: float) -> None:
        nonlocal micro_cap
        stg = payload["stg"]
        batch = payload["batch"]
        collated_batch = payload.get("collated_batch")
        shared_bank_batch = payload.get("shared_bank_batch")
        as_groups = payload["as_groups"]
        hard_groups = payload["hard_groups"]
        hard_mine_parents = payload.get("hard_mine_parents") or []
        hard_cache_parents = payload.get("hard_cache_parents") or []
        eff_k_hard = int(payload["eff_k_hard"])
        apc_batch = payload["apc_batch"]
        apc_cswap_collated = payload.get("apc_cswap_collated")
        focal_g = float(payload["focal_g"])
        dia_dda_batch = payload["dia_dda_batch"]
        nested_batch = payload["nested_batch"]
        qad_batch = payload["qad_batch"]
        indirect_ms_batch = payload.get("indirect_ms_batch")
        indirect_assay_batch = payload.get("indirect_assay_batch")
        fast_peptide_ms_rows = payload.get("fast_peptide_ms_rows") or []
        fast_peptide_ms_collated = payload.get("fast_peptide_ms_collated")
        aux_w_mult = float(payload.get("aux_weight_mult", 1.0))
        step_rng_state = payload["rng_state"]
        committed_rng_state = payload.get("committed_rng_state")
        committed_sampler_state = payload.get("committed_sampler_state")
        supervised_step_counts["total_batches"] += 1
        supervised_step_counts["raw_batch_rows"] += len(batch)
        supervised_step_counts["apc_rows"] += len(apc_batch)
        if float(fast_peptide_ms_weight) > 0.0 and fast_peptide_ms_rows:
            supervised_step_counts["fast_ms_raw_rows"] += int(payload.get("fast_ms_raw_n", 0))
            supervised_step_counts["fast_ms_augmented_rows"] += int(
                payload.get("fast_ms_aug_added", 0)
            )

        if step == start_step + 1:
            from presto.data.integrity_gates import (
                audit_assembled_batch_integrity,
                format_step0_endpoint_truth_table,
            )

            cov = summarize_batch_input_output_coverage(
                batch,
                apc_rows=apc_batch,
                indirect_ms_batch=indirect_ms_batch,
                indirect_assay_batch=indirect_assay_batch,
            )
            corpus_manifest["step1_input_output_coverage"] = cov
            active_in = {k: v for k, v in cov["input_coverage"].items() if v > 0}
            inactive_in = [k for k, v in cov["input_coverage"].items() if v == 0]
            print(
                f"[v6] Step-{step} Input/Output Coverage Receipt: "
                f"rows={cov['total_rows']} endpoints={len(cov['endpoint_counts'])} "
                f"active_inputs={active_in} zero_inputs={inactive_in} "
                f"indirect={cov['indirect_batches']}",
                flush=True,
            )
            step_audit = audit_assembled_batch_integrity(
                batch,
                has_tcr_infonce=bool(float(tcr_infonce_weight) > 0.0 and stg["enable_tcr"]),
                strict_bce_negatives=True,
                strict_scale_free_groups=False,
            )
            corpus_manifest["step1_label_integrity"] = step_audit
            print(format_step0_endpoint_truth_table(step_audit), flush=True)

        cur_lr = compute_v8_lr(
            step,
            total_steps=steps,
            lr=lr,
            warmup_steps=warmup_steps,
            lr_schedule=str(lr_schedule),
            min_lr_ratio=0.05,
            wsd_decay_frac=float(wsd_decay_frac),
        )
        for pg in opt.param_groups:
            gtag = pg.get("group_tag")
            if gtag == "q14_anchor":
                tag_scale = float(stg["q14_lr_scale"])
            elif gtag == "ms_dedicated":
                tag_scale = float(stg.get("ms_dedicated_lr_scale", stg["q14_lr_scale"]))
            else:
                tag_scale = 1.0
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0)) * tag_scale

        eff_cswap_w = (float(coreceptor_swap_weight) * aux_w_mult) if stg["enable_tcell"] else 0.0
        eff_tcr_w = (float(tcr_infonce_weight) * aux_w_mult) if stg["enable_tcr"] else 0.0
        if float(binder_reg_entropy_weight) > 0.0:
            frac_s = float(step) / float(max(1, steps))
            ent_sf = max(0.0, min(0.95, float(binder_reg_entropy_start_frac)))
            ent_ramp = min(1.0, max(0.0, (frac_s - ent_sf) / 0.35))
            eff_bind_ent_w = float(binder_reg_entropy_weight) * ent_ramp
        else:
            eff_bind_ent_w = 0.0

        t_s = time.monotonic()
        if eff_k_hard > 0 and hard_mine_parents and int(hard_decoy_shared_bank_size) > 0:
            hard_decoys, _ = otf.select_hard_decoys_shared_bank(
                model,
                hard_mine_parents,
                random.Random(int(seed) * 1_000_033 + int(step)),
                shared_bank_size=int(hard_decoy_shared_bank_size),
                prefilter_topk=int(hard_decoy_prefilter_topk),
                amp_bfloat16=can_bf16,
                amp_float16=use_fp16_cuda,
                chunk_size=micro_cap,
                k_hard_override=eff_k_hard,
            )
            batch.extend(hard_decoys)
        elif eff_k_hard > 0 and hard_groups:
            hard_decoys, _ = otf.select_hard_decoys(
                model,
                hard_groups,
                amp_bfloat16=can_bf16,
                amp_float16=use_fp16_cuda,
                chunk_size=micro_cap,
                k_hard_override=eff_k_hard,
            )
            batch.extend(hard_decoys)
        elif eff_k_hard > 0 and hard_cache_parents:
            cached_decoys, _ = otf.sample_cached_hard_decoys(
                hard_cache_parents,
                random.Random(int(seed) * 1_000_003 + int(step)),
                k_hard_override=eff_k_hard,
            )
            batch.extend(cached_decoys)
        ligand_counts = (
            ligand_epoch.verify(step, batch, otf.excluded_il_keys) if ligand_epoch else None
        )
        if bool(use_tensor_collation) and collated_batch is None:
            from presto.data.tensor_batch import collate_observations_to_v8_batch

            collated_batch = collate_observations_to_v8_batch(
                batch,
                model,
                receptors=("CD8", "CD4", "coreceptor_independent"),
                compute_receptors=True,
                training=True,
                pin_memory=train_exec_plan.pin_memory,
                rng=random.Random(int(seed) * 1_000_043 + int(step)),
            )
        in_warmup_step = bool(step <= 20)
        tcr_infonce_is_configured = bool(float(tcr_infonce_weight) > 0.0 and stg["enable_tcr"])
        metrics: dict[str, float] = {}
        for _oom_try in range(6):
            # Reset peak VRAM INSIDE the retry loop so a successful retry never reads the
            # failed attempt's stale 78 GB peak and permanently traps micro_ctrl in mb=2!
            if hw_profile.device_type == "cuda":
                torch.cuda.reset_peak_memory_stats(hw_profile.device_index)
            micro_cap = micro_ctrl.micro_cap
            eff_backoff = int(micro_ctrl.oom_backoff_level)
            step_exec_plan = (
                train_exec_plan.with_sb_skip_ckpt_budget(micro_ctrl.sb_skip_ckpt_budget)
                if eff_backoff == 0
                else train_exec_plan.backoff_for_oom(eff_backoff).with_sb_skip_ckpt_budget(
                    micro_ctrl.sb_skip_ckpt_budget
                )
            )
            try:
                metrics = train_step_v8(
                    model,
                    opt,
                    batch,
                    neg_focal_gamma=focal_g,
                    elution_listwise_weight=0.25,
                    quant_pairwise_weight=float(quant_pairwise_weight),
                    docking_loss_weight=0.25,
                    tcell_rank_weight=0.15,
                    core_align_weight=float(core_align_weight),
                    pres_residual_l2_weight=float(pres_residual_l2_weight),
                    binder_reg_entropy_weight=eff_bind_ent_w,
                    binder_reg_entropy_open_only=bool(binder_reg_entropy_open_only),
                    split_affinity_by_class=bool(split_affinity_by_class),
                    tobit_beta_nll=float(tobit_beta_nll),
                    ms_physics_direct_weight=float(ms_physics_direct_weight),
                    tcell_mod_l2_weight=float(tcell_mod_l2_weight),
                    aff_offset_l2_weight=float(aff_offset_l2_weight),
                    enzyme_contrast_weight=float(enzyme_contrast_weight) * aux_w_mult,
                    nested_sister_pairs=nested_batch,
                    nested_consistency_weight=float(nested_consistency_weight) * aux_w_mult,
                    nested_kd_weight=float(nested_kd_weight),
                    nested_register_kl_weight=float(nested_register_kl_weight),
                    quant_allele_diff_pairs=qad_batch,
                    quant_allele_diff_weight=float(quant_allele_diff_weight) * aux_w_mult,
                    apc_contrast_rows=apc_batch,
                    apc_contrast_weight=0.30 * aux_w_mult,
                    allele_swap_groups=as_groups,
                    allele_swap_weight=allele_swap_weight * aux_w_mult,
                    allele_swap_temperature=allele_swap_temperature,
                    allele_swap_margin=allele_swap_margin,
                    coreceptor_swap_weight=eff_cswap_w,
                    tcr_infonce_weight=eff_tcr_w,
                    tcr_infonce_configured=tcr_infonce_is_configured,
                    aux_weight_mult=aux_w_mult,
                    dia_dda_pairs=dia_dda_batch,
                    dia_dda_weight=float(stg["dia_dda_weight"]) * aux_w_mult,
                    indirect_ms_batch=indirect_ms_batch,
                    indirect_ms_config=(indirect_ms_cfg if indirect_ms_cfg.any_enabled else None),
                    indirect_assay_batch=indirect_assay_batch,
                    indirect_assay_config=(
                        indirect_assay_cfg if indirect_assay_cfg.any_enabled else None
                    ),
                    fast_peptide_ms_rows=fast_peptide_ms_rows,
                    fast_peptide_ms_collated=fast_peptide_ms_collated,
                    fast_peptide_ms_weight=float(fast_peptide_ms_weight),
                    apc_cswap_collated=apc_cswap_collated,
                    micro_batch_max_rows=micro_cap,
                    use_bf16=can_bf16,
                    use_fp16=use_fp16_cuda,
                    grad_scaler=grad_scaler,
                    famo_balancer=famo if stg["enable_elution"] else None,
                    collated_batch=collated_batch,
                    shared_bank_batch=shared_bank_batch,
                    shared_bank_engine=sb_engine,
                    execution_plan=step_exec_plan,
                )
                break
            except (torch.OutOfMemoryError, RuntimeError) as _oom_ex:
                if (
                    not isinstance(_oom_ex, torch.OutOfMemoryError)
                    and "out of memory" not in str(_oom_ex).lower()
                ):
                    raise
                opt.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                prev_cap = micro_cap
                prev_bo = micro_ctrl.oom_backoff_level
                new_cap = micro_ctrl.on_oom(batch_rows=len(batch), in_warmup=in_warmup_step)
                next_bo = int(micro_ctrl.oom_backoff_level)
                next_sb_pair = (
                    train_exec_plan.sb_pair_chunk_size
                    if next_bo == 0
                    else train_exec_plan.backoff_for_oom(next_bo).sb_pair_chunk_size
                )
                print(
                    f"[v6] OOM at step={step} micro_cap={prev_cap}->{new_cap} "
                    f"backoff={prev_bo}->{micro_ctrl.oom_backoff_level} "
                    f"(oom_count={micro_ctrl.oom_count}, sb_pair={next_sb_pair})",
                    flush=True,
                )
                if (
                    new_cap == prev_cap
                    and micro_ctrl.oom_backoff_level == prev_bo
                    and _oom_try >= 2
                ):
                    raise
        else:
            raise RuntimeError(f"Exhausted all OOM retries at step {step}")
        step_vram_pk = (
            torch.cuda.max_memory_allocated(hw_profile.device_index) / (1024**3)
            if hw_profile.device_type == "cuda"
            else 0.0
        )
        prev_cap = micro_ctrl.micro_cap
        prev_sb_skip = micro_ctrl.sb_skip_ckpt_budget
        micro_cap = micro_ctrl.on_step_ok(
            peak_vram_gb=step_vram_pk,
            total_vram_gb=vram_gb,
            batch_rows=len(batch),
            micro_batches=int(metrics.get("micro_batches", 1.0)),
            in_warmup=in_warmup_step,
        )
        if micro_cap != prev_cap or micro_ctrl.sb_skip_ckpt_budget != prev_sb_skip:
            print(
                f"[v6] AIMD micro_cap {prev_cap}->{micro_cap} "
                f"sb_skip_ckpt {prev_sb_skip}->{micro_ctrl.sb_skip_ckpt_budget} "
                f"(peak_vram={step_vram_pk:.1f}/{vram_gb:.1f}GB, rows={len(batch)})",
                flush=True,
            )
        ema.update(model)
        dt_s = time.monotonic() - t_s
        if ligand_epoch and ligand_counts is not None:
            if not metrics.get("gnorm", 0.0) > 0:
                raise RuntimeError(f"Missing gradient at exact ligand step {step}")
            ligand_epoch.commit(step, ligand_counts, dt_s)

        if step == 1 or step % 25 == 0 or step == steps:
            vram_pk = step_vram_pk
            t_rec = {
                "run_id": run_id,
                "step": step,
                "stage": stg["stage_name"],
                "lr": round(cur_lr, 7),
                "s_per_step": round(dt_s, 2),
                "prefetch_wait_ms": round(wait_ms, 1),
                "batch_rows": len(batch),
                "micro_cap": int(micro_cap),
                "vram_gb": round(vram_pk, 2),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
            with telem_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(t_rec) + "\n")
            if step in (1, 10, 25) or step % 100 == 0 or step == steps:
                fw = famo.weights()
                fw_aff = (
                    fw.get("affinity_i", 0.0) + fw.get("affinity_ii", 0.0)
                    if "affinity_ii" in fw
                    else fw.get("affinity", 0.0)
                )
                sb_str = (
                    f" sb={int(metrics['sb_k_neg'])}:1"
                    f"(Up={int(metrics.get('sb_u_pair', 0))},"
                    f"Upr={int(metrics.get('sb_u_pres', 0))},"
                    f"nce={metrics.get('loss_sb_infonce', 0.0):.2f},"
                    f"h={int(metrics.get('sb_hard_assigned', 0))})"
                    if metrics.get("sb_k_neg", 0.0) > 0.0
                    else ""
                )
                print(
                    f"[v6] step={step:4d}/{steps} [{stg['stage_name']}] "
                    f"loss={metrics['loss_total']:.4f} "
                    f"elut={metrics.get('loss_elution', 0.0):.4f} "
                    f"aff={metrics.get('loss_affinity', 0.0):.4f} "
                    f"stab={metrics.get('loss_stability', 0.0):.4f} "
                    f"tc={metrics.get('loss_tcell', 0.0):.4f} "
                    f"dd={metrics.get('loss_dia_dda_contrast', 0.0):.3f} "
                    f"asI={metrics.get('loss_allele_swap_I', 0.0):.3f} "
                    f"asII={metrics.get('loss_allele_swap_II', 0.0):.3f} "
                    f"fw(e/a/s/t)={fw.get('elution', 0):.2f}/{fw_aff:.2f}/"
                    f"{fw.get('stability', 0):.2f}/{fw.get('tcell', 0):.2f}"
                    f"{sb_str} "
                    f"s/step={dt_s:.2f} wait={wait_ms:.0f}ms "
                    f"rows={len(batch)} vram={vram_pk:.1f}GB",
                    flush=True,
                )

        if step == start_step + 1 and compile_cache_dir is not None and bool(use_torch_compile):
            # Persist fresh Inductor/Triton compile cache on Modal Volume right after Step 1
            # so sibling or follow-up containers skip the ~3 min cold compile!
            _sync_cache_dir(compile_cache_dir)

        # Periodic Spot/preemption safety checkpoint every 100 steps (in addition to eval steps)
        if step % 100 == 0 and step % eval_every_steps != 0 and step != steps:
            _save_and_sync_ckpt(
                step,
                step_rng_state,
                sampler_state_snap=committed_sampler_state,
                committed_rng_snap=committed_rng_state,
                pending_eval_step=None,
            )

        if step % eval_every_steps == 0 or step == steps:
            run_durable_evaluation_step(
                step=step,
                run_id=run_id,
                val_history=val_hist,
                val_path=val_path,
                save_checkpoint_fn=lambda st_n, pend_st, inc_v: _save_and_sync_ckpt(
                    st_n,
                    step_rng_state,
                    sampler_state_snap=committed_sampler_state,
                    committed_rng_snap=committed_rng_state,
                    include_val=inc_v,
                    pending_eval_step=pend_st,
                ),
                evaluate_fn=_evaluate_step,
                already_saved_pending=False,
                on_result_fn=_finalize_eval_rec,
            )

    def _save_and_sync_ckpt(
        step_num: int,
        rng_state_snap: Any,
        *,
        sampler_state_snap: Mapping[str, Any] | None,
        committed_rng_snap: Mapping[str, Any] | None,
        include_val: bool = False,
        pending_eval_step: int | None = None,
    ) -> None:
        ckpt_p = out_dir / "last.pt"
        ckpt_rng = random.Random()
        ckpt_rng.setstate(rng_state_snap)
        save_fn = (
            save_v6_checkpoint
            if save_v6_checkpoint is not _CANONICAL_SAVE_CHECKPOINT
            else save_checkpoint
        )
        save_fn(
            ckpt_p,
            step=step_num,
            run_id=run_id,
            run_name=run_name,
            size_preset=size_preset,
            model_config=model.config.to_dict(),
            model=model,
            optimizer=opt,
            famo=famo,
            rng=ckpt_rng,
            val_history=val_hist,
            ema=ema,
            sampler_state=sampler_state_snap,
            scaler=grad_scaler,
            continuation_fingerprint=continuation_fingerprint,
            committed_rng_state=committed_rng_snap,
            pending_eval_step=pending_eval_step,
        )
        _sync([telem_path, val_path, ckpt_p] if include_val else [telem_path, ckpt_p])

    def _evaluate_step(step: int) -> dict[str, Any]:
        opt.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _eval_amp_ctx: Any = (
            torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=True,
                cache_enabled=False,
            )
            if can_bf16
            else nullcontext()
        )
        with ema.swap(model), torch.no_grad(), _eval_amp_ctx:
            v_rec = evaluate_v6_suites(
                model,
                aff_val=aff_val,
                hl_val=hl_val,
                tc_val=tc_val,
                ppv_suite=ppv_suite,
                allele_cat=allele_cat,
                step_num=step,
                include_999=(step % 2000 == 0 or step == steps),
                chunk_size=128,
                q1_proc_val=q1_proc_val,
                cross_species_val=xsp_val_rows,
                expanded_stability_val=exp_stab_val_rows,
                val_history=val_hist,
                corpus_manifest=corpus_manifest,
                use_bf16=can_bf16,
            )
            if True:
                from presto.training.isolated_assay_eval import _safe_auroc, _safe_spearman

                w10_probes: dict[str, Any] = {}
                model.eval()
                with torch.no_grad():

                    def _score_val_rows(vrows: list[Observation], cap: int = 1024) -> list[float]:
                        sub = vrows[:cap]
                        preds_out: list[float] = []
                        for i0 in range(0, len(sub), 256):
                            ch = sub[i0 : i0 + 256]
                            fb = model.forward_batch(ch, compute_receptors=False)
                            preds_out.extend(fb["primary_values"].detach().float().cpu().tolist())
                        return preds_out

                    if w10_ms1_val:
                        m_sub = w10_ms1_val[:1024]
                        m_p = _score_val_rows(m_sub, cap=1024)
                        m_y = [float(r.value or 0.0) for r in m_sub]
                        au = _safe_auroc(np.asarray(m_y), np.asarray(m_p))
                        if au is not None:
                            w10_probes["ms1_val_auroc"] = round(float(au), 4)
                        obs_idx = [
                            i
                            for i, r in enumerate(m_sub)
                            if (r.provenance or {}).get("ms1_intensity_z") is not None
                        ]
                        if len(obs_idx) >= 10:
                            sp_m = _safe_spearman(
                                np.asarray(
                                    [
                                        float((m_sub[i].provenance or {})["ms1_intensity_z"])
                                        for i in obs_idx
                                    ]
                                ),
                                np.asarray([m_p[i] for i in obs_idx]),
                            )
                            if sp_m is not None:
                                w10_probes["ms1_val_intensity_spearman"] = round(float(sp_m), 4)
                    if w10_yeast_val:
                        y_ex = [
                            r for r in w10_yeast_val if r.qualifier == "=" and r.value is not None
                        ]
                        for cls_tag, ds_list in (
                            ("I", ("holec_2025_sct_class1_yeast",)),
                            (
                                "II",
                                (
                                    "huisman_2023_peptide_display_mhc2",
                                    "huisman_2022_pathogen_scmhc2",
                                ),
                            ),
                        ):
                            y_sub = [r for r in y_ex if r.source in ds_list][:1024]
                            if len(y_sub) >= 10:
                                yp = _score_val_rows(y_sub, cap=1024)
                                yy = [float(r.value or 0.0) for r in y_sub]
                                sp_y = _safe_spearman(np.asarray(yy), np.asarray(yp))
                                if sp_y is not None:
                                    w10_probes[f"yeast_{cls_tag}_spearman"] = round(float(sp_y), 4)
                    if w10_nk_val:
                        for rec_eps, tag in (
                            (
                                ("pmhc_quantity:nk_nkg2a_cd94", "pmhc_quantity:nk_klrc1_klrd1"),
                                "nkg2a",
                            ),
                            (
                                ("pmhc_quantity:nk_nkg2c_cd94", "pmhc_quantity:nk_klrc2_klrd1"),
                                "nkg2c",
                            ),
                        ):
                            n_sub = [r for r in w10_nk_val if r.endpoint in rec_eps][:1024]
                            if len(n_sub) >= 10:
                                np_p = _score_val_rows(n_sub, cap=1024)
                                np_y = [float(r.value or 0.0) for r in n_sub]
                                sp_n = _safe_spearman(np.asarray(np_y), np.asarray(np_p))
                                if sp_n is not None:
                                    w10_probes[f"nk_{tag}_spearman"] = round(float(sp_n), 4)
                    _qa_val_src = w10_qabund_val or w11_val_obs
                    if _qa_val_src:
                        qa_sub = [
                            r for r in _qa_val_src if r.endpoint.startswith("elution_quantity:")
                        ][:1024]
                        if len(qa_sub) >= 10:
                            qp = _score_val_rows(qa_sub, cap=1024)
                            qy = [float(r.value or 0.0) for r in qa_sub]
                            sp_q = _safe_spearman(np.asarray(qy), np.asarray(qp))
                            if sp_q is not None:
                                w10_probes["qabund_val_spearman"] = round(float(sp_q), 4)
                v_rec["wave10_probes"] = w10_probes
                print(f"[v6] step={step} Wave10 probes: {w10_probes}", flush=True)
            if w11_diadda_val or w11_phys_val:
                from presto.training.isolated_assay_eval import _safe_spearman

                w11_probes: dict[str, Any] = {}
                model.eval()
                with torch.no_grad():
                    if w11_diadda_val:
                        va_sub = w11_diadda_val[:1024]
                        default_dia_m = {
                            "acquisition_scheme": "dia",
                            "analyzer_family": "orbitrap_high_res",
                            "ion_mobility": "none",
                            "fragmentation_mode": "hcd",
                            "search_mode": "spectral_library_dia",
                        }
                        default_dda_m = {
                            "acquisition_scheme": "dda",
                            "analyzer_family": "orbitrap_high_res",
                            "ion_mobility": "none",
                            "fragmentation_mode": "hcd",
                            "search_mode": "hybrid",
                        }
                        va_by_mod: dict[
                            tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]],
                            list[tuple[int, str, float]],
                        ] = {}
                        for idx_v, item_v in enumerate(va_sub):
                            p_v = str(item_v[0])
                            d_v = float(item_v[1])
                            dm_v = (
                                dict(item_v[2])
                                if (len(item_v) >= 4 and item_v[2])
                                else default_dia_m
                            )
                            am_v = (
                                dict(item_v[3])
                                if (len(item_v) >= 4 and item_v[3])
                                else default_dda_m
                            )
                            k_v = (tuple(sorted(dm_v.items())), tuple(sorted(am_v.items())))
                            va_by_mod.setdefault(k_v, []).append((idx_v, p_v, d_v))
                        dd_preds_arr = np.zeros((len(va_sub),), dtype=np.float64)
                        va_tgts_arr = np.zeros((len(va_sub),), dtype=np.float64)
                        for (ka_v, kb_v), grp_v in va_by_mod.items():
                            dm_g = dict(ka_v)
                            am_g = dict(kb_v)
                            g_peps = [x[1] for x in grp_v]
                            g_preds: list[float] = []
                            for i0 in range(0, len(g_peps), 256):
                                ch_p = g_peps[i0 : i0 + 256]
                                md, _ = model.predict_ms_intensity_component(
                                    ch_p, paradigm="dia", ms_assay=dm_g
                                )
                                ma, _ = model.predict_ms_intensity_component(
                                    ch_p, paradigm="dda", ms_assay=am_g
                                )
                                g_preds.extend((md - ma).detach().float().cpu().tolist())
                            g_preds_np = np.asarray(g_preds, dtype=np.float64)
                            g_tgts_np = np.asarray([x[2] for x in grp_v], dtype=np.float64)
                            # Center within each modality pair when multiple DIA/DDA
                            # instrument pairs are evaluated together (cancels run gain).
                            if len(va_by_mod) > 1 and len(grp_v) >= 2:
                                g_preds_np = g_preds_np - float(np.mean(g_preds_np))
                                g_tgts_np = g_tgts_np - float(np.mean(g_tgts_np))
                            for (orig_i, _, _), pv_i, tv_i in zip(
                                grp_v, g_preds_np, g_tgts_np, strict=True
                            ):
                                dd_preds_arr[orig_i] = float(pv_i)
                                va_tgts_arr[orig_i] = float(tv_i)
                        sp_dd = _safe_spearman(va_tgts_arr, dd_preds_arr)
                        if sp_dd is not None:
                            w11_probes["paired_dia_vs_dda_val_spearman"] = round(float(sp_dd), 4)
                    from dataclasses import replace as _dc_replace

                    for ep_p, tag_p in (
                        ("ms_quantity:retention_time", "rt_val_within_run_spearman"),
                        ("ms_quantity:ion_mobility", "im_val_within_run_spearman"),
                    ):
                        by_r: dict[str, list[Observation]] = {}
                        by_r_unseen: dict[str, list[Observation]] = {}
                        for xr in w11_phys_val:
                            if xr.endpoint == ep_p:
                                prov_x = xr.provenance or {}
                                rg_k = str(prov_x.get("run_group_id") or xr.source)
                                by_r.setdefault(rg_k, []).append(xr)
                                if prov_x.get("unseen_study_val"):
                                    by_r_unseen.setdefault(rg_k, []).append(xr)
                        run_sps: list[float] = []
                        im_sq_errs: list[float] = []
                        im_nc_sps: list[float] = []
                        im_nc_sq_errs: list[float] = []
                        for r_rows in list(by_r.values())[:24]:
                            if len(r_rows) < 10:
                                continue
                            r_sub = r_rows[:256]
                            fb_p = model.forward_batch(r_sub, compute_receptors=False)
                            pv = fb_p["primary_mu"].detach().float().cpu().numpy()
                            yv = np.asarray([float(x.value or 0.0) for x in r_sub])
                            sp_r = _safe_spearman(yv, pv)
                            if sp_r is not None:
                                run_sps.append(float(sp_r))
                            if ep_p == "ms_quantity:ion_mobility":
                                im_sq_errs.extend(((pv - yv) ** 2).tolist())
                                # Also measure missing-charge generalization on identical rows!
                                r_nc = [
                                    _dc_replace(
                                        x,
                                        provenance={
                                            k: v
                                            for k, v in (x.provenance or {}).items()
                                            if k != "precursor_charge"
                                        },
                                    )
                                    for x in r_sub
                                ]
                                pv_nc = (
                                    model.forward_batch(r_nc, compute_receptors=False)["primary_mu"]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .numpy()
                                )
                                sp_nc = _safe_spearman(yv, pv_nc)
                                if sp_nc is not None:
                                    im_nc_sps.append(float(sp_nc))
                                im_nc_sq_errs.extend(((pv_nc - yv) ** 2).tolist())
                        if run_sps:
                            w11_probes[tag_p] = round(float(np.mean(run_sps)), 4)
                        if im_sq_errs:
                            w11_probes["im_val_rmse_inv_k0"] = round(
                                float(np.sqrt(np.mean(im_sq_errs))), 4
                            )
                        if im_nc_sps:
                            w11_probes["im_val_no_charge_spearman"] = round(
                                float(np.mean(im_nc_sps)), 4
                            )
                        if im_nc_sq_errs:
                            w11_probes["im_val_no_charge_rmse_inv_k0"] = round(
                                float(np.sqrt(np.mean(im_nc_sq_errs))), 4
                            )
                        if ep_p == "ms_quantity:retention_time" and by_r_unseen:
                            uns_sps: list[float] = []
                            for r_rows in list(by_r_unseen.values())[:24]:
                                if len(r_rows) < 10:
                                    continue
                                r_sub = r_rows[:256]
                                pv = (
                                    model.forward_batch(r_sub, compute_receptors=False)[
                                        "primary_mu"
                                    ]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .numpy()
                                )
                                yv = np.asarray([float(x.value or 0.0) for x in r_sub])
                                sp_u = _safe_spearman(yv, pv)
                                if sp_u is not None:
                                    uns_sps.append(float(sp_u))
                            if uns_sps:
                                w11_probes["rt_unseen_study_val_spearman"] = round(
                                    float(np.mean(uns_sps)), 4
                                )
                v_rec["wave11_probes"] = w11_probes
                print(f"[v6] step={step} Wave11 probes: {w11_probes}", flush=True)
            if indirect_ms_val_bundle is not None and not indirect_ms_val_bundle.is_empty:
                from presto.training.indirect_ms_intensity import (
                    evaluate_v8_indirect_ms_suite,
                )

                ims_eval = evaluate_v8_indirect_ms_suite(
                    model, indirect_ms_val_bundle, chunk_size=256
                )
                v_rec["indirect_ms_val"] = ims_eval
                _ws = ims_eval.get("within_sample") or {}
                _pd = ims_eval.get("perturbation_delta") or {}
                _mp = ims_eval.get("monoallelic_presentation") or {}
                print(
                    f"[v6] step={step} #243 indirect MS val: "
                    f"ws_rho={_ws.get('median_spearman', float('nan')):.4f} "
                    f"ndcg20={_ws.get('median_ndcg@20', float('nan')):.4f} "
                    f"(n={_ws.get('n_samples', 0)}) "
                    f"pert_rho={_pd.get('spearman', float('nan')):.4f} "
                    f"(n={_pd.get('n_pairs', 0)}) "
                    f"mono_auc={_mp.get('auroc', float('nan')):.4f}",
                    flush=True,
                )
            if indirect_assay_val_bundle is not None and not indirect_assay_val_bundle.is_empty:
                from presto.training.indirect_assay_objectives import (
                    evaluate_v8_indirect_assay_suite,
                )

                ias_eval = evaluate_v8_indirect_assay_suite(
                    model, indirect_assay_val_bundle, chunk_size=256
                )
                v_rec["indirect_assay_val"] = ias_eval
                _pr_dd = (ias_eval.get("processing") or {}).get("double_diff") or {}
                _pr_sub = (ias_eval.get("processing") or {}).get("same_substrate") or {}
                _ye_ws = (ias_eval.get("yeast_display") or {}).get("within_sample") or {}
                _ye_dd = (ias_eval.get("yeast_display") or {}).get("double_diff") or {}
                _nk_ws = (ias_eval.get("nk_receptor") or {}).get("within_sample") or {}
                _nk_dd = (ias_eval.get("nk_receptor") or {}).get("double_diff") or {}
                print(
                    f"[v6] step={step} #278 indirect assay val: "
                    f"proc(sub_rho={_pr_sub.get('spearman', float('nan')):.3f}, "
                    f"dd_rho={_pr_dd.get('spearman', float('nan')):.3f}) "
                    f"yeast(ws_rho={_ye_ws.get('median_spearman', float('nan')):.3f}, "
                    f"dd_rho={_ye_dd.get('spearman', float('nan')):.3f}) "
                    f"nk(ws_rho={_nk_ws.get('median_spearman', float('nan')):.3f}, "
                    f"dd_rho={_nk_dd.get('spearman', float('nan')):.3f})",
                    flush=True,
                )
            if apc_contrast_val:
                from presto.training.contrasts import evaluate_v8_apc_contrast_suite

                apc_val_res = evaluate_v8_apc_contrast_suite(
                    model, apc_contrast_val, max_rows=4_096, batch_size=256
                )
                v_rec["apc_contrast_val"] = apc_val_res
                _p2_auroc = apc_val_res.get("p2_pro_vs_ala_auroc")
                _p2_gap = apc_val_res.get("p2_ala_minus_pro_pred_gap")
                _p2_str = (
                    f" p2_a_vs_p_auroc={_p2_auroc:.4f} p2_gap={_p2_gap:+.4f}"
                    if _p2_auroc is not None and _p2_gap is not None
                    else ""
                )
                print(
                    f"[v6] step={step} held-out APC contrast val: "
                    f"n={apc_val_res.get('n_pairs', 0)} "
                    f"rho={apc_val_res.get('spearman', float('nan')):.4f} "
                    f"r={apc_val_res.get('pearson', float('nan')):.4f} "
                    f"rmse={apc_val_res.get('rmse_log2_fc', float('nan')):.4f} "
                    f"sign={apc_val_res.get('sign_accuracy_ge_0_5', float('nan')):.3f} "
                    f"nonzero={apc_val_res.get('frac_nonzero_pred_delta', float('nan')):.3f}"
                    f"{_p2_str}",
                    flush=True,
                )
            if hasattr(model, "presentation_physics_summary"):
                phys_sum = model.presentation_physics_summary()
                v_rec["presentation_physics"] = phys_sum
                print(
                    f"[v6] step={step} presentation loading physics (nM): {phys_sum}",
                    flush=True,
                )
            if v_rec.get("expanded_stability_val"):
                print(
                    f"[v6] step={step} expanded stability val (n>100): "
                    f"{v_rec['expanded_stability_val']}",
                    flush=True,
                )
            if v16_native_stability_val:
                from presto.training.isolated_assay_eval import evaluate_native_stability_panel

                ns_res = evaluate_native_stability_panel(
                    model, v16_native_stability_val, batch_size=256
                )
                if ns_res:
                    v_rec["v16_native_stability_val"] = ns_res
                    print(
                        f"[v6] step={step} v16 native stability val: {ns_res}",
                        flush=True,
                    )
            if v16_nonoverlap_cls2_ba_val:
                from presto.training.isolated_assay_eval import (
                    evaluate_nonoverlap_binding_panel,
                )

                no_c2 = evaluate_nonoverlap_binding_panel(
                    model, v16_nonoverlap_cls2_ba_val, batch_size=256
                )
                if no_c2:
                    v_rec["v16_nonoverlap_cls2_ba_val"] = no_c2
                    print(
                        f"[v6] step={step} v16 non-overlap Class II BA "
                        f"(0% NetMHCIIpan4.3, n_exact={no_c2.get('n_exact', 0)}, "
                        f"peps={no_c2.get('n_unique_peptides_exact', 0)}): "
                        f"rho={no_c2.get('spearman')} rmse={no_c2.get('rmse_log10_nm')} "
                        f"auroc500={no_c2.get('auroc_500nm')} "
                        f"auprc500={no_c2.get('auprc_500nm')}",
                        flush=True,
                    )
            if v16_native_cls1_ba_val or v16_native_cls2_ba_val:
                from presto.training.isolated_assay_eval import (
                    evaluate_nonoverlap_binding_panel,
                )

                if v16_native_cls1_ba_val:
                    nat_c1 = evaluate_nonoverlap_binding_panel(
                        model, v16_native_cls1_ba_val, batch_size=256
                    )
                    if nat_c1:
                        v_rec["v16_native_cls1_ba_val"] = nat_c1
                        print(
                            f"[v6] step={step} v16 Large-N Class I BA "
                            f"(n_exact={nat_c1.get('n_exact', 0)}, "
                            f"alleles={nat_c1.get('n_unique_alleles_exact', 0)}): "
                            f"rho={nat_c1.get('spearman')} rmse={nat_c1.get('rmse_log10_nm')} "
                            f"auroc500={nat_c1.get('auroc_500nm')}",
                            flush=True,
                        )
                if v16_native_cls2_ba_val:
                    nat_c2 = evaluate_nonoverlap_binding_panel(
                        model, v16_native_cls2_ba_val, batch_size=256
                    )
                    if nat_c2:
                        v_rec["v16_native_cls2_ba_val"] = nat_c2
                        print(
                            f"[v6] step={step} v16 Large-N Class II BA "
                            f"(n_exact={nat_c2.get('n_exact', 0)}, "
                            f"alleles={nat_c2.get('n_unique_alleles_exact', 0)}): "
                            f"rho={nat_c2.get('spearman')} rmse={nat_c2.get('rmse_log10_nm')} "
                            f"auroc500={nat_c2.get('auroc_500nm')}",
                            flush=True,
                        )
            if v16_native_tcell_i_val or v16_native_tcell_ii_val:
                from presto.training.isolated_assay_eval import evaluate_native_tcell_panel

                if v16_native_tcell_i_val:
                    tc1_nat = evaluate_native_tcell_panel(
                        model, v16_native_tcell_i_val, batch_size=256
                    )
                    if tc1_nat:
                        v_rec["v16_native_tcell_i_val"] = tc1_nat
                        print(
                            f"[v6] step={step} v16 Large-N Class I T-cell "
                            f"(n={tc1_nat.get('n_total', 0)}, "
                            f"fams={tc1_nat.get('n_families', 0)}): "
                            f"macro_auroc={tc1_nat.get('macro_auroc')} "
                            f"macro_auprc={tc1_nat.get('macro_auprc')}",
                            flush=True,
                        )
                if v16_native_tcell_ii_val:
                    tc2_nat = evaluate_native_tcell_panel(
                        model, v16_native_tcell_ii_val, batch_size=256
                    )
                    if tc2_nat:
                        v_rec["v16_native_tcell_ii_val"] = tc2_nat
                        print(
                            f"[v6] step={step} v16 Large-N Class II T-cell "
                            f"(n={tc2_nat.get('n_total', 0)}, "
                            f"fams={tc2_nat.get('n_families', 0)}): "
                            f"macro_auroc={tc2_nat.get('macro_auroc')} "
                            f"macro_auprc={tc2_nat.get('macro_auprc')}",
                            flush=True,
                        )
            if v16_largen_elut_i_suite or v16_largen_elut_ii_suite:
                from presto.training.isolated_assay_eval import evaluate_largen_elution_suite

                if v16_largen_elut_i_suite:
                    el1_nat = evaluate_largen_elution_suite(
                        model, v16_largen_elut_i_suite, batch_size=1024
                    )
                    if el1_nat:
                        v_rec["v16_largen_elution_i_val"] = el1_nat
                        print(
                            f"[v6] step={step} v16 Large-N Class I Elution 1:99 "
                            f"(n_pos={el1_nat.get('n_pos', 0)}/"
                            f"{el1_nat.get('n_alleles', 0)}al): "
                            f"ppv99={el1_nat.get('ppv_1to99_pres')} "
                            f"top0.1%={el1_nat.get('ppv_top0_1pct_pres')} "
                            f"auprc={el1_nat.get('auprc_pres')} "
                            f"phys={el1_nat.get('ppv_1to99_physics')}",
                            flush=True,
                        )
                if v16_largen_elut_ii_suite:
                    el2_nat = evaluate_largen_elution_suite(
                        model, v16_largen_elut_ii_suite, batch_size=1024
                    )
                    if el2_nat:
                        v_rec["v16_largen_elution_ii_val"] = el2_nat
                        print(
                            f"[v6] step={step} v16 Large-N Class II Elution 1:99 "
                            f"(n_pos={el2_nat.get('n_pos', 0)}/"
                            f"{el2_nat.get('n_alleles', 0)}al): "
                            f"ppv99={el2_nat.get('ppv_1to99_pres')} "
                            f"top0.1%={el2_nat.get('ppv_top0_1pct_pres')} "
                            f"auprc={el2_nat.get('auprc_pres')} "
                            f"phys={el2_nat.get('ppv_1to99_physics')}",
                            flush=True,
                        )
            if v16_ma_elut_i_suite or v16_ma_elut_ii_suite:
                from presto.training.isolated_assay_eval import (
                    evaluate_multiallele_elution_suite,
                )

                if v16_ma_elut_i_suite:
                    ma1_nat = evaluate_multiallele_elution_suite(
                        model, v16_ma_elut_i_suite, batch_size=512
                    )
                    if ma1_nat:
                        v_rec["v16_multiallele_elution_i_val"] = ma1_nat
                        print(
                            f"[v6] step={step} v16 Multi-Allele Class I Elution 1:99 "
                            f"(n_pos={ma1_nat.get('n_pos', 0)}/"
                            f"{ma1_nat.get('n_bags', 0)}bags): "
                            f"ppv99={ma1_nat.get('ppv_1to99_pres')} "
                            f"top0.1%={ma1_nat.get('ppv_top0_1pct_pres')} "
                            f"auprc={ma1_nat.get('auprc_pres')} "
                            f"pos_mu={ma1_nat.get('mean_pos_pres_logit')} "
                            f"w1={ma1_nat.get('mean_top1_allele_resp')} "
                            f"loc={ma1_nat.get('locus_resp_share')}",
                            flush=True,
                        )
                if v16_ma_elut_ii_suite:
                    ma2_nat = evaluate_multiallele_elution_suite(
                        model, v16_ma_elut_ii_suite, batch_size=512
                    )
                    if ma2_nat:
                        v_rec["v16_multiallele_elution_ii_val"] = ma2_nat
                        print(
                            f"[v6] step={step} v16 Multi-Allele Class II Elution 1:99 "
                            f"(n_pos={ma2_nat.get('n_pos', 0)}/"
                            f"{ma2_nat.get('n_bags', 0)}bags): "
                            f"ppv99={ma2_nat.get('ppv_1to99_pres')} "
                            f"top0.1%={ma2_nat.get('ppv_top0_1pct_pres')} "
                            f"auprc={ma2_nat.get('auprc_pres')} "
                            f"pos_mu={ma2_nat.get('mean_pos_pres_logit')} "
                            f"w1={ma2_nat.get('mean_top1_allele_resp')} "
                            f"loc={ma2_nat.get('locus_resp_share')}",
                            flush=True,
                        )
            if v16_disjoint_tcell_i_val or v16_disjoint_tcell_ii_val:
                from presto.training.isolated_assay_eval import evaluate_native_tcell_panel

                if v16_disjoint_tcell_i_val:
                    tc1_disj = evaluate_native_tcell_panel(
                        model, v16_disjoint_tcell_i_val, batch_size=256
                    )
                    if tc1_disj:
                        v_rec["v16_disjoint_tcell_i_val"] = tc1_disj
                if v16_disjoint_tcell_ii_val:
                    tc2_disj = evaluate_native_tcell_panel(
                        model, v16_disjoint_tcell_ii_val, batch_size=256
                    )
                    if tc2_disj:
                        v_rec["v16_disjoint_tcell_ii_val"] = tc2_disj
            if v16_disjoint_elut_i_suite or v16_disjoint_elut_ii_suite:
                from presto.training.isolated_assay_eval import evaluate_largen_elution_suite

                if v16_disjoint_elut_i_suite:
                    el1_disj = evaluate_largen_elution_suite(
                        model, v16_disjoint_elut_i_suite, batch_size=1024
                    )
                    if el1_disj:
                        v_rec["v16_disjoint_elution_i_val"] = el1_disj
                if v16_disjoint_elut_ii_suite:
                    el2_disj = evaluate_largen_elution_suite(
                        model, v16_disjoint_elut_ii_suite, batch_size=1024
                    )
                    if el2_disj:
                        v_rec["v16_disjoint_elution_ii_val"] = el2_disj
            if v16_disjoint_ma_elut_i_suite or v16_disjoint_ma_elut_ii_suite:
                from presto.training.isolated_assay_eval import (
                    evaluate_multiallele_elution_suite,
                )

                if v16_disjoint_ma_elut_i_suite:
                    ma1_disj = evaluate_multiallele_elution_suite(
                        model, v16_disjoint_ma_elut_i_suite, batch_size=512
                    )
                    if ma1_disj:
                        v_rec["v16_disjoint_multiallele_elution_i_val"] = ma1_disj
                if v16_disjoint_ma_elut_ii_suite:
                    ma2_disj = evaluate_multiallele_elution_suite(
                        model, v16_disjoint_ma_elut_ii_suite, batch_size=512
                    )
                    if ma2_disj:
                        v_rec["v16_disjoint_multiallele_elution_ii_val"] = ma2_disj
            if structural_registers_val:
                from presto.training.contrasts import evaluate_v8_structural_registers

                sreg_res = evaluate_v8_structural_registers(
                    model, structural_registers_val, batch_size=128
                )
                v_rec["v16_structural_registers_val"] = sreg_res
                print(
                    f"[v6] step={step} v16 held-out PDB registers: "
                    f"n={sreg_res.get('n_total', 0)} "
                    f"combined={sreg_res.get('combined_exact_acc', 0.0):.4f} "
                    f"cls1={sreg_res.get('class1_exact_acc')} "
                    f"(n={sreg_res.get('class1_n', 0)}) "
                    f"cls2={sreg_res.get('class2_exact_acc')} "
                    f"cls2_nt={sreg_res.get('class2_nontethered_exact_acc')} "
                    f"(n={sreg_res.get('class2_nontethered_n', 0)})",
                    flush=True,
                )
            if cys_gate_binders_val:
                from presto.training.contrasts import evaluate_v8_cysteine_debiasing_gate

                cys_res = evaluate_v8_cysteine_debiasing_gate(
                    model, cys_gate_binders_val, batch_size=256
                )
                v_rec["cysteine_debiasing_gate"] = cys_res
                _pn = cys_res.get("pres_neutrality") or {}
                print(
                    f"[v6] step={step} #282 Cysteine gate (n={cys_res.get('n_binders', 0)}, "
                    f"cys={cys_res.get('n_cys', 0)}): "
                    f"Pres_inv={cys_res.get('pres_protocol_invariance_max_abs_diff', 0.0):.1e} "
                    f"Pres_ratio={_pn.get('cys_top25_enrichment_ratio')} "
                    f"Pres_auroc={_pn.get('cys_auroc')} "
                    f"MS_unalk_vs_tcep={cys_res.get('ms_obs_unalk_minus_alk_tcep_cys_delta')} "
                    f"MS_unalk_vs_lysis={cys_res.get('ms_obs_unalk_minus_alk_lysis_cys_delta')}",
                    flush=True,
                )
        v_rec["stage_name"] = step_allocator.step_allocation(step).stage["stage_name"]
        v_rec["amp_mode"] = amp_mode_str
        v_rec["eval_ema"] = True
        v_rec["run_id"] = run_id
        v_rec["run_name"] = run_name
        v_rec["arch_variant"] = arch_lbl
        v_rec["seed"] = seed
        v_rec["size_preset"] = size_preset
        v_rec["params"] = n_params
        v_rec["backend"] = backend
        v_rec["observed_gpu"] = gpu_name
        v_rec["sota_scoreboard"] = compute_sota_scoreboard(v_rec)
        v_rec["biological_causality"] = compute_biological_causality_scorecard(v_rec)
        return v_rec

    def _finalize_eval_rec(v_rec: dict[str, Any]) -> None:
        # Update holdout_coverage strictly from completed evaluation metrics (#311)
        hc = corpus_manifest["holdout_coverage"]
        if v_rec.get("ppv_1to99_I_pres") is not None or v_rec.get("ppv_1to99_II_pres") is not None:
            hc["part_b_proteome_decoy_ppv"] = "evaluated"
        if v_rec.get("isolated_binding"):
            hc["affinity_validation_isolated"] = "evaluated"
        if v_rec.get("isolated_half_life"):
            hc["purified_half_life_clean74"] = "evaluated"
        if v_rec.get("isolated_tcell"):
            hc["tcell_validation_isolated"] = "evaluated"
        if v_rec.get("mechanistic_audit"):
            hc["mechanistic_ko_and_cys_audit"] = "evaluated"
        if v_rec.get("q1_direct_cleavage_val"):
            hc["out_of_protein_holdout"] = "evaluated"
        if v_rec.get("cross_species_val"):
            hc["cross_species_holdout"] = {"status": "evaluated", "cohorts": xsp_cohort_meta}
        if (v_rec.get("wave11_probes") or {}).get("dia_dda_val_spearman") is not None:
            hc["paired_dia_vs_dda_val"] = "evaluated"
        if "sota_scoreboard" in v_rec and "biological_causality" in v_rec:
            v_rec["stage_interference"] = compute_stage_interference_report(val_hist)
            print(
                format_sota_summary_line(
                    v_rec["sota_scoreboard"],
                    v_rec["stage_interference"],
                    v_rec["biological_causality"],
                ),
                flush=True,
            )

    # Recover any unfinished evaluation from a resumed pre-evaluation checkpoint (#318)
    pending_eval_on_resume = determine_pending_eval_step(
        start_step,
        val_hist,
        pending_eval_step=restored_ckpt_meta.get("pending_eval_step"),
        has_explicit_marker=bool(restored_ckpt_meta.get("has_pending_eval_marker")),
        eval_every_steps=eval_every_steps,
        total_steps=steps,
    )
    if eff_resume_from and pending_eval_on_resume is not None:
        resumed_rng_snap = rng.getstate()
        resumed_sampler_snap = _capture_sampler_states()
        resumed_committed_rng: dict[str, Any] = {
            "py": resumed_rng_snap,
            "np": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            resumed_committed_rng["torch_cuda"] = torch.cuda.get_rng_state_all()
        print(
            f"[v6] Recovering pending evaluation for resumed step={pending_eval_on_resume} "
            f"(before advancing past step={start_step}/{steps})",
            flush=True,
        )
        run_durable_evaluation_step(
            step=pending_eval_on_resume,
            run_id=run_id,
            val_history=val_hist,
            val_path=val_path,
            save_checkpoint_fn=lambda st_n, pend_st, inc_v: _save_and_sync_ckpt(
                st_n,
                resumed_rng_snap,
                sampler_state_snap=resumed_sampler_snap,
                committed_rng_snap=resumed_committed_rng,
                include_val=inc_v,
                pending_eval_step=pend_st,
            ),
            evaluate_fn=_evaluate_step,
            already_saved_pending=True,
            on_result_fn=_finalize_eval_rec,
        )

    with (
        _training_attention(disable_cudnn_sdpa=disable_cudnn_sdpa),
        StepPrefetcher(range(start_step + 1, steps + 1), _build_cpu_step, maxsize=2) as prefetcher,
    ):
        for step, payload, wait_ms in prefetcher:
            _run_gpu_step(step, payload, wait_ms)

    stream_cov = summarize_stream_telemetry(
        {
            "class1_elution_ms_mono": elut_i_mono_div,
            "class1_elution_ms_multi": elut_i_multi_div,
            "class2_elution_ms": elut_ii_div["all_any"] if elut_ii_div is not None else None,
            "class2_elution_ms_mono_short": (
                elut_ii_div["mono_short"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_mono_long": (
                elut_ii_div["mono_long"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_all_short": (
                elut_ii_div["all_short"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_all_long": (
                elut_ii_div["all_long"] if elut_ii_div is not None else None
            ),
            "class1_quantitative_affinity": aff_qi_div,
            "class1_qualitative_binding": aff_li_div,
            "class2_quantitative_affinity": aff_qii_div,
            "class2_qualitative_binding": aff_lii_div,
            "untyped_elution_ms": untyped_elut_pool,
            "peptide_mhc_stability": stab_pool,
            "class1_tcell_response": tc_i_pool,
            "class2_tcell_response": tc_ii_pool,
            "paired_tcr_recognition": tc_paired_pool,
            "antigen_processing_cleavage": q1_proc_pool,
            "mapp_proteasome_ms": mapp_pool,
            "bulk_proteomics_digests": bulk_pool,
            "apc_perturbation_contrasts": apc_pool,
            "yeast_display_binding": yeast_pool,
            "nk_receptor_binding": nk_pool,
            "quantitative_ms_abundance": (
                qabund_pool if len(qabund_pool) > 0 else w11_run_deck_pool
            ),
            "ms_retention_time": w11_rt_pool,
            "ms_ion_mobility": w11_im_pool,
            "paired_dia_vs_dda_ms": w11_diadda_pool,
            "pdb_crystal_registers": crystal_pool,
            "class2_nested_set_pairs": nested_sampler,
            "cross_allele_affinity_pairs_i": qad_sampler_i,
            "cross_allele_affinity_pairs_ii": qad_sampler_ii,
        }
    )
    distinct_row_coverage: dict[str, dict[str, float | int]] = {}
    if elut_i_mono_div is not None and elut_i_multi_div is not None:
        m_cov = stream_cov.get("class1_elution_ms_mono") or {}
        p_cov = stream_cov.get("class1_elution_ms_multi") or {}
        tot_r = int(m_cov.get("total_rows", 0)) + int(p_cov.get("total_rows", 0))
        tot_d = int(m_cov.get("total_draws", 0)) + int(p_cov.get("total_draws", 0))
        uniq_r = int(m_cov.get("unique_rows_seen", 0)) + int(p_cov.get("unique_rows_seen", 0))
        distinct_row_coverage["class1_elution_ms"] = {
            "pool_rows": tot_r,
            "total_draws": tot_d,
            "unique_rows_seen": uniq_r,
            "overall_epochs": round(float(tot_d) / float(tot_r), 4) if tot_r > 0 else 0.0,
            "unique_coverage_pct": (
                round(100.0 * float(uniq_r) / float(tot_r), 2) if tot_r > 0 else 0.0
            ),
        }
    if elut_ii_div is not None:
        e2_tot = len(elut_ii_div["all_any"])
        e2_draws = sum(
            int((stream_cov.get(k) or {}).get("total_draws", 0))
            for k in (
                "class2_elution_ms",
                "class2_elution_ms_mono_short",
                "class2_elution_ms_mono_long",
                "class2_elution_ms_all_short",
                "class2_elution_ms_all_long",
            )
        )
        e2_uniq = elut_ii_div["all_any"].shared_unique_rows_seen()
        if e2_uniq is None:
            e2_uniq = min(
                e2_tot,
                sum(
                    int((stream_cov.get(k) or {}).get("unique_rows_seen", 0))
                    for k in ("class2_elution_ms_all_short", "class2_elution_ms_all_long")
                ),
            )
        distinct_row_coverage["class2_elution_ms"] = {
            "pool_rows": int(e2_tot),
            "total_draws": int(e2_draws),
            "unique_rows_seen": int(e2_uniq),
            "overall_epochs": round(float(e2_draws) / float(e2_tot), 4) if e2_tot > 0 else 0.0,
            "unique_coverage_pct": (
                round(100.0 * float(e2_uniq) / float(e2_tot), 2) if e2_tot > 0 else 0.0
            ),
        }
    for _sk, _sv in stream_cov.items():
        if _sk.startswith(("class1_elution_ms_", "class2_elution_ms")):
            continue
        _tr = int(_sv.get("total_rows", 0))
        _td = int(_sv.get("total_draws", 0))
        if _tr <= 0 and _td <= 0:
            continue
        _ur = int(_sv.get("unique_rows_seen", 0))
        distinct_row_coverage[_sk] = {
            "pool_rows": _tr,
            "total_draws": _td,
            "unique_rows_seen": _ur,
            "overall_epochs": float(_sv.get("overall_epochs", 0.0)),
            "unique_coverage_pct": float(_sv.get("unique_coverage_pct", 0.0)),
        }
    if ligand_epoch:
        distinct_row_coverage.update(ligand_epoch.stream_coverage())
    if distinct_row_coverage:
        _cov_brief = " | ".join(
            (
                f"{k}={v['unique_rows_seen']:,}/{v['pool_rows']:,}"
                f"({v['unique_coverage_pct']:.1f}%, {v['total_draws']:,}d)"
            )
            for k, v in distinct_row_coverage.items()
            if k
            in (
                "class1_elution_ms",
                "class2_elution_ms",
                "class1_quantitative_affinity",
                "class2_quantitative_affinity",
                "peptide_mhc_stability",
                "bulk_proteomics_digests",
            )
        )
        print(f"[v6] Distinct-row coverage: {_cov_brief}", flush=True)

    # Derive honest per-stream staged/drawn/supervised reconciliation (#311)
    _stream_rec: dict[str, Any] = {}
    for _sname, _staged_n in _pool_sizes_for_proj.items():
        _drawn_n = int((distinct_row_coverage.get(_sname) or {}).get("total_draws", 0))
        _sup_n = _drawn_n if supervised_step_counts["total_batches"] > 0 else 0
        _stream_rec[_sname] = format_stream_supervision_status(
            staged_rows=_staged_n,
            drawn_rows=_drawn_n,
            supervised_rows=_sup_n,
        )
    corpus_manifest["stream_supervision_reconciliation"] = _stream_rec
    corpus_manifest["supervised_step_counts"] = supervised_step_counts
    if not val_hist:
        for _hk, _hv in list(corpus_manifest["holdout_coverage"].items()):
            if _hv == "pending":
                corpus_manifest["holdout_coverage"][_hk] = "interrupted_before_eval"
            elif isinstance(_hv, dict) and _hv.get("status") == "pending":
                _hv["status"] = "interrupted_before_eval"

    summary = {
        "run_id": run_id,
        "run_name": run_name,
        "arch_variant": arch_lbl,
        "corpus_manifest": corpus_manifest,
        "backend": backend,
        "requested_gpu": REQUESTED_GPU,
        "observed_gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "size_preset": size_preset,
        "model_config": model.config.to_dict(),
        "train_config": train_cfg.to_dict(),
        "arch_dims": arch_dims,
        "params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "micro_cap": micro_cap,
        "auto_resumed_from_step": start_step if did_auto_resume else 0,
        **({"ligand_epoch": ligand_epoch.report()} if ligand_epoch else {}),
        "cyclic_epoch_sampling": bool(cyclic_epoch_sampling),
        "scale_aux_with_batch_size": bool(scale_aux_with_batch_size),
        "aux_batch_scale": round(aux_scale, 3),
        "cyclic_deck_coverage": cyclic_decks.summary() if cyclic_decks is not None else None,
        "stream_coverage_telemetry": stream_cov,
        "distinct_row_coverage": distinct_row_coverage,
        "elapsed_sec": round(time.monotonic() - t_train, 1),
        "final_val": val_hist[-1] if val_hist else None,
        "val_history": val_hist,
    }
    sum_p = out_dir / "summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _sync([telem_path, val_path, sum_p, out_dir / "last.pt"])
    return summary


@app.local_entrypoint()
def main(
    run_name: str = "presto_v9",
    size_preset: str = "M",
    steps: int = 1000,
    batch_size: int = 4096,
    eval_every_steps: int = 500,
    seed: int = 42,
    local_data_dir: str = "",
    hitlist_export_dir: str = "",
    protected_embargo_file: str = "",
    comparison_panels: str = "auto",
    sync_volume: bool = True,
    resume_from: str = "",
    auto_resume: bool = False,
    warm_start_from: str = "",
    use_fp16_amp: bool = True,
    use_torch_compile: bool = True,
    torch_compile_mode: str = "default",
    disable_cudnn_sdpa: bool = True,
    init_structural_priors: bool = True,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    d_ctx: int = 0,
    max_length: int = 512,
    dropout: float = 0.1,
    sequence_pos_encoding: str = "rope",
    conformer_kernel_size: int = 0,
    use_qk_norm: bool = False,
    use_rmsnorm: bool = False,
    groove_grid_mode: str = "binding_groove",
    pfr_pos_mode: str = "default",
    groove_3d_contact_bias: bool = False,
    direct_bilinear_rank: int = 16,
    boltzmann_kd_residual_bound: float = 0.0,
    half_life_kinetic_residual_bound: float = 0.45,
    thermodynamic_thermal_anchor: bool = False,
    thermal_residual_bound: float = 15.0,
    groove_topology_dropout_p: float = 0.15,
    aff_fluor_open_bound: float = 0.5,
    mod_bound: float = 0.5,
    use_mechanistic_erap_module: bool = False,
    erap_max_precursor_ext: int = 8,
    flank_window: int = 12,
    bag_agg_mode: str = "logmeanexp",
    register_preserving_presentation: bool = True,
    pres_wt_delta_bound: float = 1.5,
    loading_half_max_kd_nm_init: float = 500.0,
    ms_encoder_mode: str = "dedicated",
    charge_dropout_p: float = 0.25,
    core_relative_recognition: bool = True,
    tcr_pep_surface_mode: str = "default",
    n_tcr_slots: int = 16,
    optimizer_type: str = "muon_adamw",
    lr: float = 8.0e-4,
    warmup_steps: int = 100,
    lr_schedule: str = "wsd",
    wsd_decay_frac: float = 0.30,
    adam_beta2: float = 0.95,
    bilinear_lr_mult: float = 2.5,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    pool_cap_mode: str = "uncapped",
    cyclic_epoch_sampling: bool = True,
    stratified_primary_sampling: bool = True,
    primary_stratify_mode: str = "exogenous",
    primary_stratify_power: float = 0.70,
    class1_quant_stratify_power: float = 0.80,
    elut_i_mono_frac: float = 0.35,
    scale_aux_with_batch_size: bool = True,
    use_untyped_elution_ms: bool = True,
    use_multipass_recipe: bool = True,
    use_tensor_collation: bool = True,
    use_shared_bank_negatives: bool = True,
    shared_bank_k_neg: int = 50,
    shared_bank_hard_k: int = 8,
    shared_bank_size: int = 56,
    shared_bank_disjoint_sets: int = 500,
    fast_peptide_ms_batch_size: int = 2048,
    aux_every_k_steps: int = 1,
    flank_dropout_p: float = 0.25,
    apc_batch_size: int = 32,
    apc_stratify_by_target: bool = True,
    tcr_paired_batch_size: int = 16,
    use_class2_short_curriculum: bool = True,
    monoallelic_cls2_warmup_frac: float = 0.30,
    class2_parent_length_fraction: float = 0.65,
    parent_length_fraction: float = 0.55,
    use_crystal_registers: bool = True,
    k_uniform_decoys: int = 6,
    k_uniform_final_decoys: int = 6,
    hard_pool_size: int = 24,
    k_hard_final: int = 2,
    k_hard_cls2_max: int = -1,
    hard_decoy_every_k_steps: int = 4,
    hard_decoy_shared_bank_size: int = 128,
    hard_decoy_prefilter_topk: int = 24,
    exact_ligand_batch_size: int = 0,
    use_source_expression: bool = False,
    source_expression_matched_dropout: float = 0.50,
    exclude_predicted_restriction: bool = True,
    max_reference_year: int = 0,
    include_unknown_reference_year: bool = False,
    boost_cls2_ba: bool = False,
    aff_qii_block_size: int = 0,
    unified_famo: bool = True,
    protected_core_famo: bool = True,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    fast_peptide_ms_weight: float = 0.35,
    ms_physics_direct_weight: float = 0.25,
    core_align_weight: float = 0.10,
    binder_reg_entropy_weight: float = 0.020,
    binder_reg_entropy_start_frac: float = 0.35,
    binder_reg_entropy_open_only: bool = True,
    nested_consistency_weight: float = 0.15,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    nested_batch_pairs: int = 24,
    quant_allele_diff_weight: float = 0.20,
    quant_allele_diff_pairs_i: int = 12,
    quant_allele_diff_pairs_ii: int = 24,
    quant_allele_diff_hard_frac: float = 0.65,
    allele_swap_weight: float = 0.08,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    coreceptor_swap_weight: float = 0.08,
    enzyme_contrast_weight: float = 0.10,
    tcr_infonce_weight: float = 0.15,
    quant_pairwise_weight: float = 0.35,
    aff_offset_l2_weight: float = 0.02,
    pres_residual_l2_weight: float = 0.02,
    tcell_mod_l2_weight: float = 0.03,
    indirect_ms_offset_tobit_weight: float = 0.0,
    indirect_ms_bulk_same_protein_weight: float = 0.0,
    indirect_ms_mhc_same_protein_weight: float = 0.0,
    indirect_ms_rank_weight: float = 0.0,
    indirect_ms_huber_weight: float = 0.0,
    indirect_ms_rank_gauss_weight: float = 0.0,
    indirect_ms_double_diff_weight: float = 0.0,
    indirect_ms_asymmetric_lod_weight: float = 0.0,
    indirect_proc_same_substrate_weight: float = 0.0,
    indirect_proc_rank_weight: float = 0.0,
    indirect_proc_rank_gauss_weight: float = 0.0,
    indirect_proc_double_diff_weight: float = 0.0,
    indirect_yeast_offset_weight: float = 0.0,
    indirect_yeast_rank_weight: float = 0.0,
    indirect_yeast_rank_gauss_weight: float = 0.0,
    indirect_yeast_double_diff_weight: float = 0.0,
    indirect_nk_rank_weight: float = 0.0,
    indirect_nk_rank_gauss_weight: float = 0.0,
    indirect_nk_double_diff_weight: float = 0.0,
    dedup_indirect_raw_streams: bool = True,
) -> None:
    # Bind ONLY declared main() arguments before importing helpers (#334).
    raw_kwargs = dict(locals())
    from presto.training.train_config import TrainConfig

    train_cfg = TrainConfig.from_runner_kwargs(raw_kwargs)
    train_cfg.validate_for_launch()
    kwargs = train_cfg.to_runner_kwargs()
    if kwargs["bilinear_lr_mult"] <= 0.0:
        kwargs["bilinear_lr_mult"] = None
    res = run_presto.remote(**kwargs)
    print(json.dumps(res, indent=2))


# Backward-compatibility alias for pre-de-versioning launchers & tests
_CANONICAL_RUN_PRESTO = run_presto
run_presto_v6 = run_presto
