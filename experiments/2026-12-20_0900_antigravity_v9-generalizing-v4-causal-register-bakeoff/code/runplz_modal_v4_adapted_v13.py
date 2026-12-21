"""Presto V9 Generalizing Bakeoff — Arm A1: Adapted V4.9 B2 on Hitlist v13 (Zero Sidecars).

Warm-starts from the previous best single checkpoint (`V4.9 B2_topo_k12_c2core/last.pt`,
93.8% of Dec 18 selected references) and adapts it end-to-end on the latest Hitlist v13
unified corpus (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`, `test_accessed=False`)
with V4's non-generalizing sidecars and inference hacks explicitly stripped:

  - `tcell_thymic_tolerance = False`  (removes human-only `human_thymic_index_v1.npz` sidecar
    cleanly via `allow_interaction_expansion=True` migration!)
  - `allow_runtime_provenance_enrichment = False`  (zero inference-time provenance sniffing!)
  - `tcell_unknown_track_fallback = True`  (never crashes on unseen T-cell assay tracks)
  - `bio_prior_anchor_weight = 0.10`  (preserves causal KO/IFNG/HLA-DM polarity)
  - Clean 1:12 OTF decoys (`k_uniform=10, k_same_protein=2, k_hard=0`, `c2_core=0.50`)

Evaluates every 500 steps and at completion on the exact canonical Dec 18 matched 6-metric
scoreboard (`compute_sota_scoreboard`, `clean_hl74_correlation`, `tcell_family_macro_auc`),
plus 1:99 & 1:999 Part B PPV, exact IC50 I/II, APC/Expanded/Rank-Matched cohorts,
biological-prior KO/IFNG/HLA-DM probes, and compressed `.npz` per-example validation dumps.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

from runplz import App, ColabConfig, Image, ModalConfig

EXP_NAME = "2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-20_presto-v13-unified"
VAL_EXTRAS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
V49_EXP_DIR = "2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"
REQUESTED_GPU = (
    os.environ.get("PRESTO_GPU")
    or os.environ.get("PRESTO_MODAL_GPU")
    or os.environ.get("PRESTO_COLAB_GPU")
    or "A100"
)
_GPU_UPPER = REQUESTED_GPU.upper()
_MIN_VRAM_GB = (
    75
    if ("H100" in _GPU_UPPER or "H200" in _GPU_UPPER or "A100-80" in _GPU_UPPER)
    else (38 if "A100" in _GPU_UPPER else (14 if "T4" in _GPU_UPPER else 20))
)
_COLAB_HIGH_MEM = "A100" not in _GPU_UPPER and "H100" not in _GPU_UPPER

ARM_PRESETS: dict[str, dict[str, Any]] = {
    "A1_v4_adapted_v13": {
        "seed": 42,
        "parent_ckpt": f"{V49_EXP_DIR}/fits/B2_topo_k12_c2core/last.pt",
        "k_uniform": 10,
        "k_same_protein": 2,
        "hard_pool_size": 0,
        "k_hard": 0,
        "hard_negative_weight": 1.0,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.10,
        "tcell_thymic_tolerance": False,
        "allow_runtime_provenance_enrichment": False,
    },
    "B1_a1plus_trackreg_cls2_khard": {
        "seed": 42,
        "exp_name": "2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus",
        "parent_ckpt": f"{EXP_NAME}/fits/A1_v4_adapted_v13/last.pt",
        "k_uniform": 8,
        "k_same_protein": 2,
        "hard_pool_size": 64,
        "k_hard": 2,
        "hard_negative_weight": 0.50,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.12,
        "tcell_thymic_tolerance": False,
        "allow_runtime_provenance_enrichment": False,
        "tcell_track_bias_l2_weight": 0.50,
        "elution_listwise_weight": 0.25,
        "quant_pairwise_rank_weight": 0.30,
        "tcell_ranking_weight": 0.25,
        "ema_decay": 0.995,
        "cls2_binding_weight_mult": 2.0,
        "tcell_weight_mult": 3.0,
        "allele_swap_weight": 0.0,
        "allele_diff_weight": 0.0,
    },
    "B2_a1plus_trackreg_cls2_khard_alleleswap": {
        "seed": 42,
        "exp_name": "2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus",
        "parent_ckpt": f"{EXP_NAME}/fits/A1_v4_adapted_v13/last.pt",
        "k_uniform": 8,
        "k_same_protein": 2,
        "hard_pool_size": 64,
        "k_hard": 2,
        "hard_negative_weight": 0.50,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.12,
        "tcell_thymic_tolerance": False,
        "allow_runtime_provenance_enrichment": False,
        "tcell_track_bias_l2_weight": 0.50,
        "elution_listwise_weight": 0.25,
        "quant_pairwise_rank_weight": 0.30,
        "tcell_ranking_weight": 0.25,
        "ema_decay": 0.995,
        "cls2_binding_weight_mult": 2.0,
        "tcell_weight_mult": 3.0,
        "allele_swap_weight": 0.12,
        "allele_diff_weight": 0.25,
    },
    "B3_a1plus_union58_allelediff": {
        "seed": 42,
        "exp_name": "2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus",
        "parent_ckpt": f"{EXP_NAME}/fits/A1_v4_adapted_v13/last.pt",
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "k_uniform": 8,
        "k_same_protein": 2,
        "hard_pool_size": 64,
        "k_hard": 2,
        "hard_negative_weight": 0.50,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.12,
        "tcell_thymic_tolerance": False,
        "allow_runtime_provenance_enrichment": False,
        "tcell_track_bias_l2_weight": 0.50,
        "elution_listwise_weight": 0.25,
        "quant_pairwise_rank_weight": 0.30,
        "tcell_ranking_weight": 0.25,
        "ema_decay": 0.995,
        "cls2_binding_weight_mult": 2.0,
        "tcell_weight_mult": 3.0,
        "allele_swap_weight": 0.12,
        "allele_diff_weight": 0.25,
    },
    "B4_a1plus_groove91_alleleswap": {
        "seed": 42,
        "exp_name": "2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff",
        "parent_ckpt": f"{EXP_NAME}/fits/A1_v4_adapted_v13/last.pt",
        "imgt_pocket_slot_scheme": "mhcseqs_groove91",
        "k_uniform": 8,
        "k_same_protein": 2,
        "hard_pool_size": 64,
        "k_hard": 2,
        "hard_negative_weight": 0.50,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.12,
        "tcell_thymic_tolerance": False,
        "allow_runtime_provenance_enrichment": False,
        "tcell_track_bias_l2_weight": 0.50,
        "elution_listwise_weight": 0.25,
        "quant_pairwise_rank_weight": 0.30,
        "tcell_ranking_weight": 0.25,
        "ema_decay": 0.995,
        "cls2_binding_weight_mult": 2.0,
        "tcell_weight_mult": 3.0,
        "allele_swap_weight": 0.12,
        "allele_diff_weight": 0.0,
    },
}

_REPO_EXCLUDES = (
    ".git",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "artifacts",
    "experiments",
    "modal_runs",
    "brev_runs",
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
    "data/mhc_index.csv",
    "*.pt",
    "*.ckpt",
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

image = (
    Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
    .apt_install("g++")
    .pip_install(
        "runplz",
        "modal>=1.1,<2",
        "pyyaml",
        "orjson",
        "pyarrow",
        "mhcgnomes>=3.103.4",
        "mhcseqs>=2.49.0",
        "scipy",
        "scikit-learn",
        "psutil",
    )
    .pip_install_local_dir(".", editable=True)
)


def _resolve_local_modal_env() -> dict[str, str]:
    tid = os.environ.get("MODAL_TOKEN_ID", "").strip()
    tsec = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if tid and tsec:
        return {"MODAL_TOKEN_ID": tid, "MODAL_TOKEN_SECRET": tsec}
    cfg = Path.home() / ".modal.toml"
    if not cfg.exists():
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


def _make_modal_config() -> ModalConfig:
    try:
        return ModalConfig(detach=True, exclude=_REPO_EXCLUDES)
    except TypeError:
        return ModalConfig(detach=True)


app = App(
    "presto-v9-bakeoff-a1-v4-adapted-v13",
    modal_config=_make_modal_config(),
    colab_config=ColabConfig(
        auth="oauth2",
        high_mem=_COLAB_HIGH_MEM,
        fallback_to_standard_mem=True,
        on_finish="stop",
        max_runtime_seconds=36000,
        exclude=_REPO_EXCLUDES,
    ),
)


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=64,
    timeout=36000,
    env=_BASE_ENV,
    volumes={"/volume": VOLUME_NAME, "/out": "presto-runplz-out"}
    if os.environ.get("PRESTO_MOUNT_VOLUME") == "1"
    else {},
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 25},
)
def train_and_eval_arm(
    arm_name: str = "A1_v4_adapted_v13",
    steps: int = 3500,
    batch_size: int = 192,
    lr: float = 1.0e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    resume_from_volume: bool = False,
) -> dict[str, Any]:
    from dataclasses import asdict
    import modal
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    import torch

    from presto.data.modular import (
        Component,
        Context,
        ContextAssertion,
        Exposure,
        MHCInput,
        Observation,
        endpoint_spec,
    )
    from presto.data.modular_context import project_apc_context
    from presto.data.modular_sources import (
        CANONICAL_CORPUS_SHARDS,
        MANIFEST_VERSION,
        ObservationIndex,
        compute_joint_class_stratum_weights,
        discover_corpus_sources,
        file_sha256,
    )
    from presto.models.defaults import (
        default_model_config,
        default_training_config,
        populate_manifest_vocab_from_index,
    )
    from presto.training.isolated_assay_eval import (
        compute_isolated_half_life_metrics,
        compute_isolated_tcell_metrics,
    )
    from presto.training.modular import load_checkpoint
    from presto.training.modular_run import fit_index
    from presto.training.modular_sampling import index_stratum
    from presto.training.sota_scoreboard import (
        clean_hl74_correlation,
        compute_sota_scoreboard,
        tcell_family_macro_auc,
    )

    if arm_name not in ARM_PRESETS:
        raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {sorted(ARM_PRESETS)}")
    preset = dict(ARM_PRESETS[arm_name])
    seed = int(preset["seed"])
    parent_ckpt_rel = str(preset["parent_ckpt"])
    k_uniform = int(preset["k_uniform"])
    k_same_protein = int(preset["k_same_protein"])
    hard_pool_size = int(preset["hard_pool_size"])
    k_hard = int(preset["k_hard"])
    hard_neg_weight = float(preset["hard_negative_weight"])
    bio_anchor_w = float(preset["bio_prior_anchor_weight"])
    c2_core_frac = float(preset["class2_core_fraction"])
    use_topo = bool(preset["groove_topology_embedding"])
    assay_head_mode = str(preset["assay_head_mode"])
    untyped_budget = float(preset["untyped_mhc_budget"])
    include_untyped = untyped_budget > 0.0
    use_thymic = bool(preset["tcell_thymic_tolerance"])
    allow_prov_enrich = bool(preset["allow_runtime_provenance_enrichment"])
    eff_exp_name = str(preset.get("exp_name") or EXP_NAME)
    pocket_scheme_override = preset.get("imgt_pocket_slot_scheme")

    focal_gamma = 1.50
    proc_max_scale = 0.65
    ms_max_scale = 1.50
    ms_l2_weight = 0.05
    tcell_tb_l2 = float(preset.get("tcell_track_bias_l2_weight", 0.02))
    elut_listwise_w = float(preset.get("elution_listwise_weight", 0.0))
    quant_rank_w = float(preset.get("quant_pairwise_rank_weight", 0.0))
    tcell_rank_w = float(preset.get("tcell_ranking_weight", 0.0))
    ema_decay_v = preset.get("ema_decay")
    cls2_ba_mult = float(preset.get("cls2_binding_weight_mult", 1.0))
    tcell_w_mult = float(preset.get("tcell_weight_mult", 1.0))
    allele_swap_w = float(preset.get("allele_swap_weight", 0.0))
    allele_diff_w = float(preset.get("allele_diff_weight", 0.0))
    stab_grad_scale = 0.10

    n_steps = int(steps)
    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[v9-a1] arm={arm_name} steps={n_steps} bs={batch_size} lr={lr} seed={seed} "
        f"thymic={use_thymic} prov_enrich={allow_prov_enrich} bio_w={bio_anchor_w} "
        f"k_unif={k_uniform} k_same={k_same_protein} k_hard={k_hard} topo={use_topo} "
        f"corpus={CORPUS_VOL_DIR} requested_gpu={REQUESTED_GPU} "
        f"observed_gpu={gpu_name} ({gpu_mem_gb} GB)",
        flush=True,
    )

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto-v9-a1-stage")
    stage.mkdir(parents=True, exist_ok=True)
    work_fit = Path("/tmp/presto-v9-a1-fit") / arm_name
    raw_out = work_fit / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto-out")) / eff_exp_name / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(rel: str) -> Path:
        dst = stage / rel
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_vol = Path("/volume") / rel
        if src_vol.is_file() and src_vol.stat().st_size > 0:
            shutil.copy2(src_vol, dst)
            return dst
        with dst.open("wb") as fh:
            for chunk in vol.read_file(rel):
                fh.write(chunk)
        return dst

    # 1. Stage V4.9 B2 parent + Hitlist v13 unified corpus + canonical sealed VAL suites
    t_stage = time.monotonic()
    parent_src = _fetch(parent_ckpt_rel)
    parent_local = work_fit / "v49_parent.pt"
    shutil.copy2(parent_src, parent_local)
    parent_sha = file_sha256(parent_local)
    parent_model_cpu, _parent_scales, _parent_payload = load_checkpoint(
        parent_local, device="cpu"
    )
    parent_cfg_dict = asdict(parent_model_cpu.config)
    parent_had_thymic = bool(parent_cfg_dict.get("tcell_thymic_tolerance", False))
    parent_pocket_scheme = str(
        parent_cfg_dict.get("imgt_pocket_slot_scheme", "mhcseqs_union46")
    )
    pocket_scheme = str(pocket_scheme_override or parent_pocket_scheme)
    del parent_model_cpu

    receipt_p = _fetch(f"{CORPUS_VOL_DIR}/unified_corpus_receipt.json")
    receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    proteome_p = _fetch(f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet")
    excl_p = _fetch(f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz")
    for fname, _, _, _ in CANONICAL_CORPUS_SHARDS:
        if not include_untyped and "untyped" in fname:
            continue
        try:
            _fetch(f"{CORPUS_VOL_DIR}/{fname}")
        except Exception:
            pass

    corpus_local_dir = stage / CORPUS_VOL_DIR
    sources, target_otf_sources = discover_corpus_sources(
        corpus_local_dir,
        classes=("I", "II"),
        include_untyped_mhc=include_untyped,
        population=f"hitlist_v13_{arm_name}",
    )

    cat_p = _fetch(f"{PPV_EXP_NAME}/inputs/allele_catalog.json")
    pb_p = _fetch(f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz")
    aff_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/affinity-validation.jsonl")
    apc_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/apc-validation.jsonl")
    exp_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/expanded-validation.jsonl")
    rm_p = _fetch(f"{PROC_EXP}/inputs/rank-matched-validation.jsonl")
    hl_p = _fetch(f"{VAL_EXTRAS_VOL_DIR}/val_extras/purified-half_life-validation.jsonl")
    tc_p = _fetch(f"{VAL_EXTRAS_VOL_DIR}/val_extras/tcell-val.jsonl")

    cat_raw = json.loads(cat_p.read_text(encoding="utf-8"))
    with gzip.open(pb_p, "rt", encoding="utf-8") as gz_f:
        part_b = json.load(gz_f)

    def _load_jsonl(p: Path) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    aff_raw = _load_jsonl(aff_p)
    hl_raw = _load_jsonl(hl_p)
    tc_raw = _load_jsonl(tc_p)
    cohort_raw = {
        "apc": _load_jsonl(apc_p),
        "expanded": _load_jsonl(exp_p),
        "rank-matched": _load_jsonl(rm_p),
    }

    mhc_map: dict[str, dict[str, MHCInput]] = {"I": {}, "II": {}}
    for cls_k in ("I", "II"):
        for al_name, m_d in cat_raw[cls_k].items():
            mhc_map[cls_k][al_name] = MHCInput(
                groove1=m_d["groove1"],
                groove2=m_d["groove2"],
                mhc_class=m_d.get("mhc_class"),
                class_override=m_d.get("class_override"),
                species1=m_d.get("species1"),
                species2=m_d.get("species2"),
                provenance=m_d.get("provenance") or {},
            )

    print(
        f"[v9-a1] Staged {len(sources)} v13 shards + B2 parent ({parent_sha[:12]}) "
        f"+ canonical val suites in {time.monotonic() - t_stage:.1f}s "
        f"(hl_ver={receipt.get('hitlist_version')}, test_accessed={receipt.get('test_accessed')}, "
        f"hl_val={len(hl_raw)}, tc_val={len(tc_raw)})",
        flush=True,
    )

    # 2. Build warm-started V4 manifest with generalization killers stripped
    model_cfg = default_model_config(
        elution_neg_focal_gamma=focal_gamma,
        elution_proc_gate_max_scale=proc_max_scale,
        elution_ms_gate_max_scale=ms_max_scale,
        elution_stability_positive=True,
        elution_stability_grad_scale=stab_grad_scale,
        tcell_shared_tcr_trunk=True,
        tcell_unknown_track_fallback=True,
        tcell_thymic_tolerance=use_thymic,
        allow_runtime_provenance_enrichment=allow_prov_enrich,
        monotonic_discrete_apm_gate=True,
        groove_topology_embedding=use_topo,
        assay_head_mode=assay_head_mode,
        imgt_pocket_slot_scheme=pocket_scheme,
    )
    training_cfg = default_training_config(
        steps=n_steps,
        batch_size=int(batch_size),
        learning_rate=float(lr),
        seed=int(seed),
        proteome_parquet=str(proteome_p.resolve()),
        excluded_il_keys_path=str(excl_p.resolve()),
        target_otf_sources=target_otf_sources,
        ms_response_elution_l2_weight=ms_l2_weight,
        tcell_track_bias_l2_weight=tcell_tb_l2,
        bio_prior_anchor_weight=bio_anchor_w,
        apc_contrast_training={
            "weight": 0.15,
            "selectivity_per_step": 4,
            "yield_per_step": 4,
            "yield_weight": 0.5,
            "margin": 0.5,
        },
        lr_schedule={
            "warmup_steps": int(warmup_steps),
            "decay": "cosine",
            "min_lr_fraction": 0.05,
        },
        checkpoint_every_steps=int(eval_every_steps),
        coverage_exception_reason=(
            f"Presto V9 Bakeoff {arm_name}: adapted V4.9 B2 on Hitlist v13 with thymic sidecar "
            "and runtime provenance enrichment stripped (test_accessed=False)."
        ),
    )
    training_cfg["on_the_fly_elution_decoys"]["k_uniform"] = k_uniform
    training_cfg["on_the_fly_elution_decoys"]["k_same_protein"] = k_same_protein
    training_cfg["on_the_fly_elution_decoys"]["class2_core_lengths"] = list(range(13, 20))
    training_cfg["on_the_fly_elution_decoys"]["class2_core_fraction"] = c2_core_frac
    if k_hard > 0:
        training_cfg["on_the_fly_elution_decoys"]["hard_pool_size"] = hard_pool_size
        training_cfg["on_the_fly_elution_decoys"]["k_hard"] = k_hard
        training_cfg["on_the_fly_elution_decoys"]["hard_negative_weight"] = hard_neg_weight
        training_cfg["on_the_fly_elution_decoys"]["hard_score_chunk_size"] = 512
    if allele_swap_w > 0.0:
        training_cfg["allele_swap_training"] = {
            "weight": float(allele_swap_w),
            "anchors_per_class": 12,
            "negatives_per_anchor": 16,
            "temperature": 0.5,
            "max_buffer": 512,
        }
    if allele_diff_w > 0.0:
        training_cfg["allele_diff_training"] = {
            "weight": float(allele_diff_w),
            "pairs_per_class": 24,
            "hard_close_fraction": 0.60,
            "beta": 0.5,
            "min_diff_log10": 0.15,
            "close_identity_threshold": 0.78,
            "max_pairs_per_group": 12,
        }
    if elut_listwise_w > 0.0:
        training_cfg["elution_listwise_weight"] = float(elut_listwise_w)
        training_cfg["elution_listwise_target"] = "presentation"
    if quant_rank_w > 0.0:
        training_cfg["quant_pairwise_rank_weight"] = float(quant_rank_w)
    if tcell_rank_w > 0.0:
        training_cfg["tcell_ranking_weight"] = float(tcell_rank_w)
    if ema_decay_v is not None:
        training_cfg["ema_decay"] = float(ema_decay_v)

    manifest_path = work_fit / "manifest.json"
    manifest: dict[str, Any] = {
        "schema": MANIFEST_VERSION,
        "sources": sources,
        "model": model_cfg,
        "training": training_cfg,
        "pretrained": {
            "path": "v49_parent.pt",
            "sha256": parent_sha,
            "allow_interaction_expansion": bool(
                (parent_had_thymic != use_thymic) or (pocket_scheme != parent_pocket_scheme)
            ),
            "allow_apc_vocab_expansion": False,
            "allow_task_removal": False,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    t_idx = time.monotonic()
    index = ObservationIndex(manifest_path)
    populate_manifest_vocab_from_index(manifest, index)

    # Preserve superset of parent + newly observed APC vocabs so existing APC slots stay aligned
    apc_vocab_expanded = False
    for vk in ("cell_types", "cytokines", "interventions"):
        old_vals = list(parent_cfg_dict.get(vk) or ())
        new_vals = list(manifest["model"].get(vk) or ())
        merged = sorted(set(old_vals) | set(new_vals))
        manifest["model"][vk] = merged
        if set(merged) != set(old_vals):
            apc_vocab_expanded = True
    for tk in ("assay_tracks", "tcell_tracks"):
        old_ts = list(parent_cfg_dict.get(tk) or ())
        new_ts = list(manifest["model"].get(tk) or ())
        seen_t: dict[tuple[tuple[str, Any], ...], dict[str, Any]] = {}
        for item in (*old_ts, *new_ts):
            key_t = tuple(sorted(item.items()))
            seen_t.setdefault(key_t, dict(item))
        manifest["model"][tk] = [seen_t[k] for k in sorted(seen_t)]

    removed_eps = set(parent_cfg_dict.get("endpoints") or ()) - set(
        manifest["model"].get("endpoints") or ()
    )
    manifest["pretrained"]["allow_apc_vocab_expansion"] = bool(apc_vocab_expanded)
    manifest["pretrained"]["allow_task_removal"] = bool(removed_eps)
    index.manifest["model"] = manifest["model"]
    index.manifest["pretrained"] = manifest["pretrained"]

    train_idx = index.partitions.get("train:assay", [])
    obs_strata = Counter(index_stratum(index, i, ["endpoint", "mhc_class"]) for i in train_idx)
    stratum_weights = compute_joint_class_stratum_weights(
        obs_strata, classes=("I", "II"), untyped_mhc_budget=untyped_budget
    )
    if cls2_ba_mult != 1.0 or tcell_w_mult != 1.0:
        boosted = []
        for entry in stratum_weights:
            e_copy = dict(entry)
            vals = e_copy.get("values") or []
            ep_k = vals[0] if len(vals) >= 1 else ""
            cls_k = vals[1] if len(vals) >= 2 else ""
            if cls2_ba_mult != 1.0 and cls_k == "II" and ep_k in (
                "ic50",
                "kd",
                "ec50",
                "kd_via_ic50",
                "kd_via_ec50",
            ):
                e_copy["weight"] = float(e_copy["weight"]) * cls2_ba_mult
            if tcell_w_mult != 1.0 and ep_k == "tcell_response":
                e_copy["weight"] = float(e_copy["weight"]) * tcell_w_mult
            boosted.append(e_copy)
        tot_w = sum(float(e["weight"]) for e in boosted)
        if tot_w > 0:
            for e in boosted:
                e["weight"] = round(float(e["weight"]) / tot_w, 8)
        stratum_weights = boosted
    manifest["training"]["stratum_weights"] = stratum_weights
    index.manifest["training"]["stratum_weights"] = stratum_weights
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[v9-a1] ObservationIndex loaded {len(index):,} rows in {time.monotonic() - t_idx:.1f}s "
        f"| strata={len(stratum_weights)} | apc_vocab_expanded={apc_vocab_expanded} "
        f"| allow_interaction_expansion={manifest['pretrained']['allow_interaction_expansion']}",
        flush=True,
    )

    final_cfg_d = manifest["model"]

    def _project_obs(item: dict[str, Any]) -> Observation:
        vocab = {
            name: tuple(final_cfg_d.get(name, ()))
            for name in ("cell_types", "cytokines", "processing_pathways", "interventions")
        }
        allowed_comps = tuple(final_cfg_d.get("components", ()))
        allowed_set = set(allowed_comps)
        shared_genes = bool(final_cfg_d.get("elution_shared_processing", False))
        it = dict(item)
        if isinstance(it.get("context"), dict):
            ctx = dict(it["context"])
            if ctx.get("cell_type") == "Dendritic cell":
                ctx["cell_type"] = "moDC"
            if ctx.get("components"):
                ctx["components"] = {
                    k: v for k, v in ctx["components"].items() if k in allowed_set
                }
            it["context"] = ctx
        obs = Observation.from_dict(it)
        projected = project_apc_context(
            obs.context,
            **vocab,
            components=allowed_comps,
            shared_gene_perturbations=shared_genes,
        )
        return Observation.from_dict({**obs.to_dict(), "context": asdict(projected)})

    def _neutral_row(oid: str, r: dict[str, Any], mhc_in: MHCInput) -> Observation:
        return Observation(
            observation_id=oid,
            source="part_b",
            endpoint="elution_observation",
            peptide=r["peptide"],
            mhc=(mhc_in,),
            value=None,
            unit="binary",
            qualifier="=",
            split="validation",
            context=Context(
                source_n=r.get("source_n") or None,
                source_c=r.get("source_c") or None,
                n_terminus=r.get("n_terminus"),
                c_terminus=r.get("c_terminus"),
            ),
        )

    aff_obs_cached = [_project_obs(r) for r in aff_raw]
    hl_obs_cached = [_project_obs(r) for r in hl_raw]
    tc_obs_cached = [_project_obs(r) for r in tc_raw]
    cohort_obs_cached = {
        cname: [_project_obs(r) for r in crows] for cname, crows in cohort_raw.items()
    }
    part_b_pos_obs: dict[str, list[Observation]] = {}
    part_b_pos_by_a: dict[str, dict[str, list[int]]] = {}
    part_b_dec_obs_99: dict[str, dict[str, list[Observation]]] = {"I": {}, "II": {}}
    for cls_k in ("I", "II"):
        alleles_k = part_b[f"class_{cls_k}_alleles"]
        pos_list_k = part_b["positives"][cls_k]
        dec_pool_k = part_b["decoy_pools"][cls_k]
        part_b_pos_by_a[cls_k] = {
            a: [i for i, r in enumerate(pos_list_k) if r["allele"] == a] for a in alleles_k
        }
        part_b_pos_obs[cls_k] = [
            _neutral_row(f"p:{cls_k}:{i}", r, mhc_map[cls_k][r["allele"]])
            for i, r in enumerate(pos_list_k)
        ]
        for a in alleles_k:
            n_pos = len(part_b_pos_by_a[cls_k][a])
            part_b_dec_obs_99[cls_k][a] = [
                _neutral_row(f"d:{cls_k}:{a}:{j}", dec_pool_k[j], mhc_map[cls_k][a])
                for j in range(n_pos * 99)
            ]

    def _eval_heldout(
        eval_model: Any,
        eval_scales: dict[str, Any],
        *,
        include_1to999: bool = False,
        collect_arrays: bool = False,
        include_tcell_and_priors: bool = False,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        was_training = eval_model.training
        prev_fd = bool(getattr(eval_model, "_fast_train_diagnostics", False))
        eval_model.eval()
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        amp_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        )

        def _score_elut(obs_list: list[Observation], bs: int = 512) -> np.ndarray:
            arr = np.empty((len(obs_list), 4), dtype=np.float32)
            eval_model._fast_train_diagnostics = False
            with torch.inference_mode(), amp_ctx:
                for st in range(0, len(obs_list), bs):
                    preds = eval_model(obs_list[st : st + bs])
                    for j, pr in enumerate(preds):
                        obs_v = float(pr.value)
                        pres_v = float(pr.components.get("elution_presentation", obs_v))
                        cands = pr.diagnostics.get("candidates") or ()
                        b_vals, p_vals = [], []
                        for cand in cands:
                            regs = cand.get("registers") or ()
                            if not regs:
                                continue
                            b_vals.append(
                                sum(
                                    float(r["class_probability"])
                                    * float((r.get("elution_terms") or {}).get("binding", 0.0))
                                    for r in regs
                                )
                            )
                            p_vals.append(
                                sum(
                                    float(r["class_probability"])
                                    * float((r.get("elution_terms") or {}).get("processing", 0.0))
                                    for r in regs
                                )
                            )
                        b_v = sum(b_vals) / len(b_vals) if b_vals else 0.0
                        p_v = sum(p_vals) / len(p_vals) if p_vals else 0.0
                        arr[st + j] = (obs_v, pres_v, b_v, p_v)
            return arr

        def _score_scalar(obs_list: list[Observation], bs: int = 256) -> np.ndarray:
            arr = np.empty(len(obs_list), dtype=np.float32)
            eval_model._fast_train_diagnostics = True
            with torch.inference_mode(), amp_ctx:
                for st in range(0, len(obs_list), bs):
                    preds = eval_model(obs_list[st : st + bs])
                    for j, pr in enumerate(preds):
                        arr[st + j] = float(pr.value)
            return arr

        arrays: dict[str, np.ndarray] = {}
        metrics: dict[str, Any] = {}
        try:
            # 1. Binding affinity (IC50 I/II exact + incl. censored)
            raw_aff = _score_scalar(aff_obs_cached)
            phys_aff = np.empty_like(raw_aff)
            for i, r in enumerate(aff_raw):
                ep = r["endpoint"]
                sc = eval_scales.get(ep)
                if endpoint_spec(ep).quantitative or sc is None:
                    phys_aff[i] = float(raw_aff[i])
                else:
                    phys_aff[i] = float(sc.decode(float(raw_aff[i])))
            if collect_arrays:
                arrays["aff_phys"] = phys_aff

            aff_metrics: dict[str, Any] = {}
            for cls_k in ("I", "II"):
                for subset in ("ic50", "all", "ic50_incl_censored"):
                    idxs = [
                        i
                        for i, r in enumerate(aff_raw)
                        if r.get("value") is not None
                        and float(r["value"]) > 0
                        and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                        and (
                            (subset == "ic50" and r["endpoint"] == "ic50" and r.get("qualifier") == "=")
                            or (subset == "all" and r.get("qualifier") == "=")
                            or (subset == "ic50_incl_censored" and r["endpoint"] == "ic50")
                        )
                    ]
                    if len(idxs) < 5:
                        continue
                    if subset == "ic50_incl_censored":
                        y_true = np.array(
                            [math.log10(min(50000.0, float(aff_raw[i]["value"]))) for i in idxs]
                        )
                        y_pred = np.array(
                            [min(math.log10(50000.0), float(phys_aff[i])) for i in idxs]
                        )
                    else:
                        y_true = np.array([math.log10(float(aff_raw[i]["value"])) for i in idxs])
                        y_pred = np.array([float(phys_aff[i]) for i in idxs])
                    y_bin = (y_true <= math.log10(500.0)).astype(int)
                    p_bin = (y_pred <= math.log10(500.0)).astype(int)
                    entry: dict[str, Any] = {
                        "n": len(idxs),
                        "spearman": float(spearmanr(y_true, y_pred).statistic),
                        "pearson": float(pearsonr(y_true, y_pred).statistic),
                        "rmse_log10_nm": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
                    }
                    if len(np.unique(y_bin)) == 2:
                        entry.update(
                            {
                                "auroc_500nm": float(roc_auc_score(y_bin, -y_pred)),
                                "auprc_500nm": float(average_precision_score(y_bin, -y_pred)),
                                "accuracy_500nm": float(accuracy_score(y_bin, p_bin)),
                                "balanced_accuracy_500nm": float(
                                    balanced_accuracy_score(y_bin, p_bin)
                                ),
                                "precision_500nm": float(
                                    precision_score(y_bin, p_bin, zero_division=0)
                                ),
                                "recall_500nm": float(recall_score(y_bin, p_bin, zero_division=0)),
                                "f1_500nm": float(f1_score(y_bin, p_bin, zero_division=0)),
                            }
                        )
                    aff_metrics[f"{subset}_cls{cls_k}"] = entry
            metrics["affinity"] = aff_metrics

            # 2. Purified half-life stability validation (pooled + canonical Clean HL74!)
            raw_hl = _score_scalar(hl_obs_cached)
            sc_hl = eval_scales.get("half_life")
            phys_hl = np.array(
                [float(sc_hl.decode(float(v))) if sc_hl is not None else float(v) for v in raw_hl],
                dtype=np.float32,
            )
            if collect_arrays:
                arrays["hl_phys"] = phys_hl
            hl_exact_idxs = [
                i
                for i, r in enumerate(hl_raw)
                if r.get("value") is not None
                and float(r["value"]) > 0
                and r.get("qualifier") == "="
            ]
            hl_clean_rho = None
            if len(hl_exact_idxs) >= 5:
                y_hl = np.array([math.log10(float(hl_raw[i]["value"])) for i in hl_exact_idxs])
                p_hl = np.array([float(phys_hl[i]) for i in hl_exact_idxs])
                iso_hl = compute_isolated_half_life_metrics(
                    [hl_obs_cached[i] for i in hl_exact_idxs], p_hl
                )
                hl_clean_rho = clean_hl74_correlation(iso_hl, "spearman")
                metrics["half_life_clsI"] = {
                    "n": len(hl_exact_idxs),
                    "spearman": float(spearmanr(y_hl, p_hl).statistic),
                    "pearson": float(pearsonr(y_hl, p_hl).statistic),
                    "rmse_log10_min": float(np.sqrt(np.mean((y_hl - p_hl) ** 2))),
                    "hl_clean74_rho": hl_clean_rho,
                    "isolated_half_life": iso_hl,
                }

            # 3. APC / Expanded / Rank-Matched MS cohorts
            cohort_metrics: dict[str, Any] = {}
            for cname in ("apc", "expanded", "rank-matched"):
                crows = cohort_raw[cname]
                arr = _score_elut(cohort_obs_cached[cname])
                if collect_arrays:
                    arrays[f"cohort__{cname}"] = arr
                for cls_k in ("I", "II"):
                    idxs = [
                        i
                        for i, r in enumerate(crows)
                        if ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                    ]
                    if not idxs:
                        continue
                    y = np.array([int(float(crows[i]["value"]) >= 0.5) for i in idxs])
                    if len(np.unique(y)) < 2:
                        continue
                    cohort_metrics[f"{cname}_cls{cls_k}"] = {
                        "n": len(idxs),
                        "ms_obs_auroc": float(roc_auc_score(y, arr[idxs, 0])),
                        "pres_auroc": float(roc_auc_score(y, arr[idxs, 1])),
                        "aff_auroc": float(roc_auc_score(y, arr[idxs, 2])),
                        "proc_auroc": float(roc_auc_score(y, arr[idxs, 3])),
                        "pres_auprc": float(average_precision_score(y, arr[idxs, 1])),
                    }
            metrics["cohorts"] = cohort_metrics

            # 4. Part B Proteome Decoy PPV (1:99 and optional 1:999)
            ppv_metrics: dict[str, Any] = {}
            for cls_k in ("I", "II"):
                alleles_k = part_b[f"class_{cls_k}_alleles"]
                dec_pool_k = part_b["decoy_pools"][cls_k]
                pos_by_a = part_b_pos_by_a[cls_k]
                pos_arr = _score_elut(part_b_pos_obs[cls_k])
                if collect_arrays:
                    arrays[f"pos_{cls_k}"] = pos_arr

                per_allele_99: dict[str, dict[str, float]] = {}
                per_allele_999: dict[str, dict[str, float]] = {}
                for a in alleles_k:
                    p_idx = pos_by_a[a]
                    n_pos = len(p_idx)
                    if include_1to999:
                        dec_obs = [
                            _neutral_row(f"d:{cls_k}:{a}:{j}", dec_pool_k[j], mhc_map[cls_k][a])
                            for j in range(n_pos * 999)
                        ]
                        dec_arr = _score_elut(dec_obs)
                        if collect_arrays:
                            arrays[f"dec__{cls_k}||{a}"] = dec_arr
                        ratios = (
                            ("1:99", n_pos * 99, per_allele_99),
                            ("1:999", n_pos * 999, per_allele_999),
                        )
                    else:
                        dec_arr = _score_elut(part_b_dec_obs_99[cls_k][a])
                        ratios = (("1:99", n_pos * 99, per_allele_99),)
                    p_sub = pos_arr[p_idx]
                    for _ratio, n_d, target_dict in ratios:
                        d_sub = dec_arr[:n_d]
                        al_res: dict[str, float] = {}
                        for col_i, col_name in ((0, "ms_obs"), (1, "pres"), (2, "aff")):
                            scores = np.concatenate([p_sub[:, col_i], d_sub[:, col_i]])
                            order = np.argsort(-scores, kind="mergesort")
                            top_k = order[:n_pos]
                            al_res[col_name] = float(np.mean(top_k < n_pos))
                        target_dict[a] = al_res

                ppv_metrics[f"cls{cls_k}_1to99"] = {
                    "mean_ms_obs": float(np.mean([v["ms_obs"] for v in per_allele_99.values()])),
                    "mean_pres": float(np.mean([v["pres"] for v in per_allele_99.values()])),
                    "mean_aff": float(np.mean([v["aff"] for v in per_allele_99.values()])),
                    "per_allele": per_allele_99,
                }
                if include_1to999:
                    ppv_metrics[f"cls{cls_k}_1to999"] = {
                        "mean_ms_obs": float(
                            np.mean([v["ms_obs"] for v in per_allele_999.values()])
                        ),
                        "mean_pres": float(np.mean([v["pres"] for v in per_allele_999.values()])),
                        "mean_aff": float(np.mean([v["aff"] for v in per_allele_999.values()])),
                        "per_allele": per_allele_999,
                    }
            metrics["part_b_ppv"] = ppv_metrics

            # 5. Full T-cell validation (CD8+ & CD4+, pooled + canonical macro-family AUROC!)
            cd8_macro_auc = None
            cd4_macro_auc = None
            cd8_pooled_auc = None
            cd4_pooled_auc = None
            if include_tcell_and_priors:
                tc_arr = np.empty((len(tc_obs_cached), 2), dtype=np.float32)
                eval_model._fast_train_diagnostics = False
                n_fb = 0
                with torch.inference_mode(), amp_ctx:
                    for st in range(0, len(tc_obs_cached), 256):
                        preds = eval_model(tc_obs_cached[st : st + 256])
                        for j, pr in enumerate(preds):
                            trk_v = float(pr.value)
                            rec_v = float(pr.components.get("tcell_recognition", trk_v))
                            tc_arr[st + j] = (rec_v, trk_v)
                            if (pr.diagnostics.get("tcell_measurement") or {}).get(
                                "unknown_track_fallback"
                            ):
                                n_fb += 1
                if collect_arrays:
                    arrays["tcell_scores"] = tc_arr
                tc_valid_idx = [
                    i
                    for i, r in enumerate(tc_obs_cached)
                    if r.value is not None and r.mhc and len(r.peptide) >= 5
                ]
                iso_tc = compute_isolated_tcell_metrics(
                    [tc_obs_cached[i] for i in tc_valid_idx],
                    tc_arr[tc_valid_idx, 0],
                    tc_arr[tc_valid_idx, 1],
                )
                cd8_macro_auc = tcell_family_macro_auc(iso_tc, "I")
                cd4_macro_auc = tcell_family_macro_auc(iso_tc, "II")
                tc_metrics: dict[str, Any] = {
                    "n_unknown_track_fallback": n_fb,
                    "cd8_macro_auc": cd8_macro_auc,
                    "cd4_macro_auc": cd4_macro_auc,
                    "isolated_tcell": iso_tc,
                }
                for cls_k in ("I", "II"):
                    idxs = [
                        i
                        for i, r in enumerate(tc_raw)
                        if r.get("value") is not None
                        and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                    ]
                    if not idxs:
                        continue
                    y = np.array([int(float(tc_raw[i]["value"]) >= 0.5) for i in idxs])
                    if len(np.unique(y)) == 2:
                        rec_auc = float(roc_auc_score(y, tc_arr[idxs, 0]))
                        trk_auc = float(roc_auc_score(y, tc_arr[idxs, 1]))
                        if cls_k == "I":
                            cd8_pooled_auc = trk_auc
                        else:
                            cd4_pooled_auc = trk_auc
                        tc_metrics[f"cls{cls_k}"] = {
                            "n": len(idxs),
                            "n_pos": int(y.sum()),
                            "recog_auroc": rec_auc,
                            "track_auroc": trk_auc,
                            "recog_auprc": float(average_precision_score(y, tc_arr[idxs, 0])),
                        }
                metrics["tcell"] = tc_metrics

                # Biological-prior intervention sign probes
                mhc_a2 = mhc_map["I"].get("HLA-A*02:01") or next(iter(mhc_map["I"].values()))
                mhc_dp = mhc_map["II"].get("HLA-DPA1*02:01/DPB1*11:01") or next(
                    iter(mhc_map["II"].values())
                )

                def _probe(cls_k: str, pep: str, mhc_obj: MHCInput, ctx: Context) -> float:
                    obs = Observation(
                        observation_id=f"probe_{cls_k}",
                        source="probe",
                        endpoint="elution_observation",
                        peptide=pep,
                        mhc=(mhc_obj,),
                        context=ctx,
                    )
                    eval_model._fast_train_diagnostics = False
                    with torch.inference_mode(), amp_ctx:
                        pr = eval_model([obs])[0]
                    return float(pr.components.get("elution_presentation", pr.value))

                base_i = _probe("I", "NLVPMVATV", mhc_a2, Context())
                base_ii = _probe("II", "PKYVKQNTLKLAT", mhc_dp, Context())
                priors: dict[str, float] = {
                    "dPres_I_B2M_KO": _probe(
                        "I", "NLVPMVATV", mhc_a2, Context(components={"B2M": Component("lost")})
                    )
                    - base_i,
                    "dPres_II_B2M_KO": _probe(
                        "II",
                        "PKYVKQNTLKLAT",
                        mhc_dp,
                        Context(components={"B2M": Component("lost")}),
                    )
                    - base_ii,
                    "dPres_I_TAP1_KO": _probe(
                        "I", "NLVPMVATV", mhc_a2, Context(components={"TAP1": Component("lost")})
                    )
                    - base_i,
                    "dPres_I_TAP2_KO": _probe(
                        "I", "NLVPMVATV", mhc_a2, Context(components={"TAP2": Component("lost")})
                    )
                    - base_i,
                    "dPres_II_CIITA_KO": _probe(
                        "II",
                        "PKYVKQNTLKLAT",
                        mhc_dp,
                        Context(components={"CIITA": Component("lost")}),
                    )
                    - base_ii,
                    "dPres_II_HLA_DOA_KO": _probe(
                        "II",
                        "PKYVKQNTLKLAT",
                        mhc_dp,
                        Context(components={"HLA-DOA": Component("lost")}),
                    )
                    - base_ii,
                    "dPres_I_IFNG": _probe(
                        "I", "NLVPMVATV", mhc_a2, Context(cytokines={"IFNG": Exposure("present")})
                    )
                    - base_i,
                    "dPres_II_IFNG": _probe(
                        "II",
                        "PKYVKQNTLKLAT",
                        mhc_dp,
                        Context(cytokines={"IFNG": Exposure("present")}),
                    )
                    - base_ii,
                }
                if "transduction:HLA-DM" in final_cfg_d.get("interventions", ()):
                    priors["dPres_II_HLADM_transduction"] = (
                        _probe(
                            "II",
                            "PKYVKQNTLKLAT",
                            mhc_dp,
                            Context(
                                interventions={"transduction:HLA-DM": ContextAssertion("present")}
                            ),
                        )
                        - base_ii
                    )
                metrics["bio_priors"] = {k: round(v, 5) for k, v in priors.items()}

            # 6. Canonical Dec 18 6-metric matched scoreboard (identical units to Arms A2-A4!)
            flat_rec = {
                "ppv_1to99_I_pres": ppv_metrics["clsI_1to99"]["mean_pres"],
                "ppv_1to99_II_pres": ppv_metrics["clsII_1to99"]["mean_pres"],
                "ic50_i": aff_metrics.get("ic50_clsI", {}).get("spearman"),
                "ic50_ii": aff_metrics.get("ic50_clsII", {}).get("spearman"),
                "hl_clean74_rho": hl_clean_rho,
                "cd8_macro_auc": cd8_macro_auc,
                "cd8_auc": cd8_pooled_auc,
                "cd4_macro_auc": cd4_macro_auc,
                "cd4_auc": cd4_pooled_auc,
            }
            if include_1to999:
                flat_rec["ppv_1to999_I_pres"] = ppv_metrics["clsI_1to999"]["mean_pres"]
                flat_rec["ppv_1to999_II_pres"] = ppv_metrics["clsII_1to999"]["mean_pres"]
            metrics["sota_scoreboard"] = compute_sota_scoreboard(flat_rec)
        finally:
            eval_model._fast_train_diagnostics = prev_fd
            eval_model.train(was_training)
        return metrics, arrays

    # 3. Durable Modal Volume sync (works on both mounted Modal /volume AND Colab batch_upload!)
    vol_prefix = f"{eff_exp_name}/fits/{arm_name}"
    mounted_vol = Path("/volume") if Path("/volume").is_dir() else None

    def _sync_files(files: list[Path]) -> None:
        valid = [p for p in files if p.is_file() and p.stat().st_size > 0]
        if not valid:
            return
        if mounted_vol is not None:
            dst_dir = mounted_vol / vol_prefix
            dst_dir.mkdir(parents=True, exist_ok=True)
            for p in valid:
                shutil.copy2(p, dst_dir / p.name)
            vol.commit()
            return
        try:
            with vol.batch_upload(force=True) as batch:
                for p in valid:
                    batch.put_file(str(p), f"{vol_prefix}/{p.name}")
        except Exception as exc:
            print(f"[v9-a1] Warning: volume sync failed ({exc}); local outputs intact.", flush=True)

    _sync_files([manifest_path])

    val_traj_path = raw_out / "val_trajectory.jsonl"
    evaluated_steps: set[int] = set()
    if resume_from_volume:
        for fn in (
            "resume.pt",
            "initial.pt",
            "admission.json",
            "resolved-config.json",
            "host-history.jsonl",
            "telemetry.jsonl",
            "val_trajectory.jsonl",
        ):
            dst_r = raw_out / fn
            try:
                tmp_r = dst_r.with_suffix(dst_r.suffix + ".part")
                with tmp_r.open("wb") as fh:
                    for chunk in vol.read_file(f"{vol_prefix}/{fn}"):
                        fh.write(chunk)
                tmp_r.replace(dst_r)
                print(
                    f"[v9-a1-resume:{arm_name}] Restored {fn} ({dst_r.stat().st_size:,} B)",
                    flush=True,
                )
            except Exception as exc:
                if fn in ("resume.pt", "initial.pt", "admission.json", "resolved-config.json"):
                    raise RuntimeError(f"Missing required resume artifact {vol_prefix}/{fn}") from exc
                print(f"[v9-a1-resume:{arm_name}] Optional artifact {fn} not found ({exc})", flush=True)
        if val_traj_path.is_file():
            for line in val_traj_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    evaluated_steps.add(int(json.loads(line)["step"]))
            print(
                f"[v9-a1-resume:{arm_name}] Restored evaluated_steps={sorted(evaluated_steps)}",
                flush=True,
            )

    def _on_checkpoint(fit_dir: Path, step_num: int, live_model: Any, live_scales: Any) -> None:
        to_sync: list[Path] = []
        sync_names = ["resume.pt", "last.pt", "selected.pt", "history.json", "telemetry.jsonl"]
        if step_num == 0:
            sync_names.extend(["initial.pt", "admission.json", "resolved-config.json", "host-history.jsonl"])
        for fn in sync_names:
            src = fit_dir / fn
            if src.is_file() and src.stat().st_size > 0:
                to_sync.append(src)
                if fn in ("telemetry.jsonl", "history.json"):
                    shutil.copy2(src, out_dir / fn)
        if to_sync:
            _sync_files(to_sync)
            print(
                f"[v9-a1-ckpt:{arm_name}] Synced {[p.name for p in to_sync]} "
                f"at step={step_num} -> {vol_prefix}",
                flush=True,
            )
        if (
            eval_every_steps > 0
            and step_num > 0
            and step_num < n_steps
            and step_num % eval_every_steps == 0
            and step_num not in evaluated_steps
        ):
            evaluated_steps.add(step_num)
            t_ev = time.monotonic()
            val_m, _ = _eval_heldout(
                live_model,
                live_scales,
                include_1to999=False,
                collect_arrays=False,
                include_tcell_and_priors=True,
            )
            ev_s = round(time.monotonic() - t_ev, 1)
            snap = {
                "step": int(step_num),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "eval_seconds": ev_s,
                "metrics": val_m,
            }
            with val_traj_path.open("a", encoding="utf-8") as vf:
                vf.write(json.dumps(snap, sort_keys=True) + "\n")
            shutil.copy2(val_traj_path, out_dir / "val_trajectory.jsonl")
            _sync_files([val_traj_path])
            p1 = val_m["part_b_ppv"]["clsI_1to99"]
            p2 = val_m["part_b_ppv"]["clsII_1to99"]
            af = val_m["affinity"]
            hl_m = val_m.get("half_life_clsI", {})
            tc_m = val_m.get("tcell", {})
            sb = val_m.get("sota_scoreboard", {})
            print(
                f"[v9-a1-val:{arm_name}] step={step_num:4d} ({ev_s:.1f}s) | "
                f"PPV 1:99 I={p1['mean_pres']:.4f} II={p2['mean_pres']:.4f} | "
                f"IC50 I={af.get('ic50_clsI', {}).get('spearman', 0.0):.4f} "
                f"II={af.get('ic50_clsII', {}).get('spearman', 0.0):.4f} "
                f"HL74={hl_m.get('hl_clean74_rho')} | "
                f"CD8_mac={tc_m.get('cd8_macro_auc')} CD4_mac={tc_m.get('cd4_macro_auc')} | "
                f"Matched6={sb.get('matched_6metric_avg_pct')}%",
                flush=True,
            )

    t_fit = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    summary = fit_index(
        index, raw_out, device=device, resume=bool(resume_from_volume), on_checkpoint=_on_checkpoint
    )
    fit_seconds = time.monotonic() - t_fit
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[v9-a1] {arm_name} training complete in {fit_seconds:.1f}s "
        f"({fit_seconds / max(1, n_steps):.3f} s/step, peak_vram={peak_vram_gb:.2f} GB)",
        flush=True,
    )

    ckpt_src = raw_out / "last.pt"
    end_sync: list[Path] = [ckpt_src, manifest_path]
    for fn in ("summary.json", "history.json", "coverage.json", "telemetry.jsonl"):
        if (raw_out / fn).is_file():
            shutil.copy2(raw_out / fn, out_dir / fn)
            end_sync.append(raw_out / fn)
    shutil.copy2(manifest_path, out_dir / "manifest.json")
    _sync_files(end_sync)

    # 4. Final full held-out validation + 1:99 & 1:999 PPV + Clean HL74 + T-cell + bio-priors + .npz
    t_eval = time.monotonic()
    model, scales, _payload = load_checkpoint(ckpt_src, device=device)
    metrics, arrays = _eval_heldout(
        model, scales, include_1to999=True, collect_arrays=True, include_tcell_and_priors=True
    )
    eval_seconds = round(time.monotonic() - t_eval, 1)

    final_snap = {
        "step": n_steps,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "eval_seconds": eval_seconds,
        "metrics": metrics,
    }
    with val_traj_path.open("a", encoding="utf-8") as vf:
        vf.write(json.dumps(final_snap, sort_keys=True) + "\n")
    shutil.copy2(val_traj_path, out_dir / "val_trajectory.jsonl")

    npz_path = out_dir / f"{arm_name}_scores.npz"
    np.savez_compressed(npz_path, **arrays)

    result = {
        "exp_name": eff_exp_name,
        "arm_name": arm_name,
        "preset": preset,
        "parent_checkpoint": parent_ckpt_rel,
        "parent_sha256": parent_sha,
        "steps": n_steps,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "warmup_steps": int(warmup_steps),
        "seed": int(seed),
        "requested_gpu": REQUESTED_GPU,
        "observed_gpu": gpu_name,
        "observed_gpu_mem_gb": gpu_mem_gb,
        "peak_vram_gb": peak_vram_gb,
        "fit_seconds": round(fit_seconds, 1),
        "sec_per_step": round(fit_seconds / max(1, n_steps), 3),
        "eval_seconds": eval_seconds,
        "total_seconds": round(time.monotonic() - t0, 1),
        "n_train_rows": len(index),
        "test_accessed": False,
        "hitlist_version": receipt.get("hitlist_version"),
        "corpus_vol_dir": CORPUS_VOL_DIR,
        "stratum_weights": stratum_weights,
        "on_the_fly_elution_decoys": summary.get("on_the_fly_elution_decoys"),
        "metrics": metrics,
    }
    res_path = out_dir / f"{arm_name}_results.json"
    res_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    _sync_files([val_traj_path, npz_path, res_path])

    ppv = metrics["part_b_ppv"]
    af = metrics["affinity"]
    hl = metrics.get("half_life_clsI", {})
    tc = metrics.get("tcell", {})
    sb = metrics.get("sota_scoreboard", {})
    print(
        f"[v9-a1] {arm_name} DONE | Matched6={sb.get('matched_6metric_avg_pct')}% | "
        f"1:99 I={ppv['clsI_1to99']['mean_pres']:.4f} 1:999 I={ppv['clsI_1to999']['mean_pres']:.4f} | "
        f"1:99 II={ppv['clsII_1to99']['mean_pres']:.4f} 1:999 II={ppv['clsII_1to999']['mean_pres']:.4f} | "
        f"IC50 I={af.get('ic50_clsI', {}).get('spearman', 0.0):.4f} "
        f"II={af.get('ic50_clsII', {}).get('spearman', 0.0):.4f} "
        f"HL74={hl.get('hl_clean74_rho')} | "
        f"CD8_mac={tc.get('cd8_macro_auc')} CD4_mac={tc.get('cd4_macro_auc')}",
        flush=True,
    )
    return result


@app.local_entrypoint()
def main(
    arm_name: str = "A1_v4_adapted_v13",
    steps: int = 3500,
    batch_size: int = 192,
    lr: float = 1.0e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
) -> None:
    train_and_eval_arm.remote(
        arm_name=arm_name,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        warmup_steps=warmup_steps,
        eval_every_steps=eval_every_steps,
    )
