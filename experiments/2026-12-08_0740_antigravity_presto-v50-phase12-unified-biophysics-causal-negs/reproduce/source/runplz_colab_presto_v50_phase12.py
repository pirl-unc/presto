"""Presto v5.0 Phase 1+2 Validation Ablation — UnifiedPocketBilinearBasis,
PMHCBiophysicsCore (exact vs. soft thermodynamic/kinetic identities + kon 1e9 fix),
and Causal Cross-Endpoint Negatives on Google Colab A100 (or Modal fallback).

Controlled 4-arm ablation warm-started from Presto v4.9 `B3_topo_monotone186/last.pt`
on the max-data Hitlist 2.81.0 + NetMHCstabpan + mhcseqs 2.49.0 v2 ZSTD Parquet corpus
with kon-unit-fixed binding shards (`2026-12-07_hitlist281-konfixed-binding/`, `test_accessed=False`):

  - V0_ctrl_monotone_legacy : Legacy 3 pocket bilinears + decoupled kinetic heads + TEIPP guard + ifng_margin=0.35
  - V1_uni_biophys_hard     : UnifiedPocketBilinearBasis (grad_scale=0.25) + PMHCBiophysicsCore (soft_coop=False)
  - V2_uni_biophys_soft     : UnifiedPocketBilinearBasis (grad_scale=0.25) + PMHCBiophysicsCore (soft_coop=True)
  - V3_uni_biophys_cneg     : V1 + CausalCrossEndpointNegativeGenerator (C1a quant>=20k nM + C2 half_life<=5 min)

Every arm runs 2,000 steps x bs=128 (lr=1.5e-4 cosine, 150-step warmup), logs 25-step
telemetry, evaluates held-out 1:99 VAL trajectories every 500 steps, syncs checkpoints and
results immediately to Modal Volume `presto-checkpoints`, and closes with full 1:99 + 1:999 PPV,
exact-only IC50 I/II (overall + rare-allele slice), half_life, cohorts (APC/Expanded/Rank-Matched),
CD8+/CD4+ T-cell (Recog + Track), 9/9 bio_priors, 6/6 sequence/allele-specific KO motif probes,
biophysical identity verification, and compressed .npz score dumps.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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

EXP_NAME = "2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
KONFIXED_VOL_DIR = "2026-12-07_hitlist281-konfixed-binding"
QUANT_APC_VOL_DIR = "2026-12-08_hitlist286-quant-apc-contrasts"
QUANT_APC_V2_VOL_DIR = "2026-12-10_hitlist2109-quant-and-mech"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
V49_EXP_DIR = "2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"
PARENT_CKPT_REL = f"{V49_EXP_DIR}/fits/B3_topo_monotone186/last.pt"

REQUESTED_GPU = os.environ.get("PRESTO_MODAL_GPU") or os.environ.get("PRESTO_COLAB_GPU", "A100")
_USE_MODAL_VOL = bool(os.environ.get("PRESTO_MODAL_GPU"))
_MIN_VRAM_GB = (
    70 if "H100" in REQUESTED_GPU.upper() else 38 if "A100" in REQUESTED_GPU.upper() else 20
)
_MIN_MEM_GB = 64 if "H100" in REQUESTED_GPU.upper() else 12
_COLAB_HIGH_MEM = "A100" not in REQUESTED_GPU.upper()

ARM_PRESETS: dict[str, dict[str, Any]] = {
    "V0_ctrl_monotone_legacy": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": "Matched legacy control (3 pocket bilinears + decoupled kinetics + TEIPP guard)",
    },
    "V1_uni_biophys_hard": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": False,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": "UnifiedPocketBilinearBasis (0.25) + PMHCBiophysicsCore (exact Kd=koff/kon, t1/2=ln2/koff)",
    },
    "V2_uni_biophys_soft": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": "UnifiedPocketBilinearBasis (0.25) + PMHCBiophysicsCore (soft L2-shrunk delta_coop)",
    },
    "V3_uni_biophys_cneg": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": False,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
        },
        "bio_prior_anchor_weight": 0.05,
        "description": "V1 + CausalCrossEndpointNegativeGenerator (C1a quant>=20k nM + C2 half_life<=5 min)",
    },
    "V4_uni_biophys_qapc": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": False,
        "causal_cross_endpoint_negatives": None,
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "V1 + 201.9k quantitative APC contrasts (Shapiro 11-KO bulk-adj + "
            "Stopfer hipMHC abs + Sanz-Bravo ERAP2-OE)"
        ),
    },
    "V1_warm_biophys_hard": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": False,
        "pmhc_biophysics_mlp_koff": True,
        "new_module_lr_scale": 2.5,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Warm-transferred UnifiedPocketBilinearBasis + MLP koff_head PMHCBiophysicsCore "
            "(hard Kd=koff/kon, zero step-0 shock, 2.5x new-module LR)"
        ),
    },
    "V2_warm_biophys_soft": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "new_module_lr_scale": 2.5,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Warm-transferred UnifiedPocketBilinearBasis + MLP koff_head PMHCBiophysicsCore "
            "(soft L2-shrunk delta_coop, zero step-0 shock, 2.5x new-module LR)"
        ),
    },
    "V3_warm_biophys_cneg": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "new_module_lr_scale": 2.5,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
        },
        "bio_prior_anchor_weight": 0.05,
        "description": "V2_warm + CausalCrossEndpointNegativeGenerator (C1a>=20k nM + C2<=5 min)",
    },
    "V4_warm_biophys_qapc": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "new_module_lr_scale": 2.5,
        "causal_cross_endpoint_negatives": None,
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": "V2_warm + 201.9k quantitative APC contrasts",
    },
    "L1_lowlr_ema": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 1.50,
        "causal_cross_endpoint_negatives": None,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Phase 2b: V2_warm + gentler backbone lr=6e-5 (4x new-module LR) + "
            "EMA(0.995) + expressive non-saturating asinh APC/chaperone pathways"
        ),
    },
    "L2_otfnorm_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 1.50,
        "decoy_loss_weight": 2.0 / 13.0,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.06,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Phase 2b: L1 + OTF decoy weight normalization (2/13 -> 0.06 cosine decay) + "
            "cosine-decayed causal negatives + 201.9k quant APC contrasts"
        ),
    },
    "L3_otfnorm_focal_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 2.0 / 13.0,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.06,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Phase 2b: L2 + stronger negative focal gamma=2.50 to concentrate gradient "
            "on hard 1:999 false-positive elution tail"
        ),
    },
    "W2A_legacy_otfnorm_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 1.50,
        "decoy_loss_weight": 2.0 / 13.0,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.06,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 2A: Proven v4.9 separate pocket bilinears + decoupled kinetics + "
            "asinh APC/proofreading + 40x/10x gate LR + OTF cosine decay + EMA(0.995) + quant APC"
        ),
    },
    "W2B_legacy_per_endpoint_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 1.50,
        "decoy_loss_weight": 0.25,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.10,
        "loss_normalization": "per_endpoint",
        "endpoint_loss_weights": {
            "elution_observation": 4.0,
            "ic50": 1.5,
            "kd": 1.0,
            "ec50": 0.8,
            "kd_via_ic50": 0.8,
            "kd_via_ec50": 0.6,
            "qualitative_binding": 0.6,
            "half_life": 1.5,
            "koff": 0.5,
            "kon": 0.5,
            "td50": 0.5,
            "tcell_response": 1.2,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 2B: W2A + true multi-modal per_endpoint loss balancing "
            "(guaranteed gradient share for IC50, half_life, kinetics, T-cell, elution)"
        ),
    },
    "W2C_legacy_focal25_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 2.0 / 13.0,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.06,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 2C: W2A + hard-negative focal gamma=2.50 targeting 1:999 false-positive tail"
        ),
    },
    "W2D_v5fix_per_endpoint_asinh": {
        "seed": 42,
        "unified_pocket_bilinear": True,
        "unified_pocket_class_residual": True,
        "unified_pocket_elution_grad_scale": 0.50,
        "pmhc_biophysics_core": True,
        "pmhc_biophysics_soft_coop": True,
        "pmhc_biophysics_mlp_koff": True,
        "apc_expressive_asinh": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 1.50,
        "decoy_loss_weight": 0.25,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.10,
        "loss_normalization": "per_endpoint",
        "endpoint_loss_weights": {
            "elution_observation": 4.0,
            "ic50": 1.5,
            "kd": 1.0,
            "ec50": 0.8,
            "kd_via_ic50": 0.8,
            "kd_via_ec50": 0.6,
            "qualitative_binding": 0.6,
            "half_life": 1.5,
            "koff": 0.5,
            "kon": 0.5,
            "td50": 0.5,
            "tcell_response": 1.2,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 2D: Fixed v5.0 UnifiedPocketBilinear (class AA residual + 0.50 elut grad) + "
            "PMHCBiophysicsCore (soft_coop) matched head-to-head against W2B per_endpoint"
        ),
    },
    "W3A_famo_adaln_swiglu": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.025,
            "gamma": 0.01,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 3A: O(1) FAMO coarse-family adaptive balancing (with <4-row variance guard + "
            "effective-weight denominator) + DiT AdaLN-Zero SwiGLU + focal=2.50 + asinh + EMA(0.995)"
        ),
    },
    "W3B_wmean_adaln_focal25": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 3B: Fixed true-weighted-mean obs_mean (sum(w*l)/sum(w), decoy 0.35->0.15) + "
            "DiT AdaLN-Zero SwiGLU + focal=2.50 + asinh + EMA(0.995)"
        ),
    },
    "W3C_famo_adaln_longlen": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "class1_long_lengths": list(range(16, 26)),
            "class1_long_fraction": 0.12,
            "class1_parent_length_fraction": 0.25,
            "class2_lengths": list(range(11, 43)),
            "class2_parent_length_fraction": 0.25,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.025,
            "gamma": 0.01,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 3C: W3A + full empirical Class I (8-25mer) & Class II (11-42mer) OTF decoy "
            "length coverage for Morozov/TAP-free/ERAP-free broad-length repertoires"
        ),
    },
    "W4A_famo_contlen_emplen": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union46",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 4A: FAMO(lr=0.10) + AdaLN-SwiGLU + ERAP1/2/TAPBPL monotonic-gate exemption + "
            "TEIPP TAP1/2 guard + exogenous loading bypass + continuous Fourier/log-length "
            "encoders + empirical data-driven OTF decoy lengths (union46)"
        ),
    },
    "W4B_famo_contlen_union58": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 4B: W4A + lossless mhcseqs_union58 pocket expansion (+5 MHCflurry 2.5.38 "
            "Class I slots -> 39/39 full coverage + 7 polymorphic Class II P1/P9/flank slots)"
        ),
    },
    "W4C_wmean_focal25_union58": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 4C: True weighted-mean focal-2.5 + ALL Wave 4 upgrades (continuous length, "
            "ERAP/TAP TEIPP/exogenous biology, empirical OTF lengths, mhcseqs_union58)"
        ),
    },
    "W5A_w4b_infonce_rank": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.30,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 5A: W4B (FAMO + union58 + continuous length + AdaLN-SwiGLU) + metric-aligned "
            "In-Bag Listwise InfoNCE (w=0.30, Pres logit) + within-allele IC50/half_life pairwise "
            "ranking (w=0.25) + IFNG elution_shared anchor fix (clean ablation, k_hard=0)"
        ),
    },
    "W5B_w4b_infonce_rank_curr": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.30,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 5B: W5A + real-data decoy curriculum (k_uniform: 10->4, k_hard: 0->2 from "
            "hard_pool_size=32 starting at 40% of training, scoring Pres logit)"
        ),
    },
    "W5C_w4c_wmean_infonce_curr": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.30,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.05,
        "description": (
            "Wave 5C: W4C (true weighted-mean focal-2.5 + union58 + continuous length) + In-Bag "
            "Listwise InfoNCE + within-allele IC50/half_life pairwise rank + real-data decoy "
            "curriculum (k_uniform 10->4, k_hard 0->2) + IFNG anchor fix"
        ),
    },
    "W6A_w5b_scoped_lowinfonce": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": False,
        "source_context_abundance": False,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 6A: W5B (FAMO + union58 + decoy curriculum 10->4, hard 0->2) + same-assay "
            "scoped IC50 pairwise ranking + light InfoNCE (w=0.08) + stronger bio_prior anchor "
            "(w=0.12) targeting 1:99 II recovery, IC50 II recovery, and 9/9 bio_priors"
        ),
    },
    "W6B_w5c_scoped_lowinfonce": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": False,
        "source_context_abundance": False,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 6B: W5C (weighted-mean focal-2.5 + union58 + decoy curriculum) + same-assay "
            "scoped IC50 pairwise ranking + light InfoNCE (w=0.08) + bio_prior anchor (w=0.12)"
        ),
    },
    "W6C_w6a_composable_sourcectx": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_per_step": 16,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 6C: Full Wave 6 PR1+PR2+PR3 stack (W6A + composable_processing_pathways + "
            "source_context_abundance for Morozov TAPBPR & TEIPP/abundance conditioning)"
        ),
    },
    "W7A_w6c_hitlist2109_v2_mech": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 7A: Full Wave 7 PR1+PR2+PR3 stack (W6C + Hitlist 2.109.0 20-dataset quant MS v2 "
            "+ MAPP + Morozov/TEIPP mechanistic processing + delivery-gated T-cell bio context)"
        ),
    },
    "W7S_scale_d384_L6_4k": {
        "seed": 42,
        "from_scratch": True,
        "steps": 4000,
        "warmup_steps": 300,
        "d_model": 384,
        "n_layers": 6,
        "n_heads": 12,
        "d_ff": 1536,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 2e-4,
        "new_module_lr_scale": 1.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 7S Scaling Frontier: d_model=384, n_layers=6, n_heads=12, d_ff=1536 (~26M params) "
            "from scratch for 4,000 steps with full Wave 7 stack on Google Colab GPU"
        ),
    },
    "W7B1_datadriven_structural_priors": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "monotonic_discrete_apm_gate": False,
        "class2_register_temp": 1.0,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "elution_listwise_target": "ms_observation",
        "ms_response_elution_l2_weight": 0.002,
        "ms_elution_delta_l2_weight": 0.002,
        "processing_bulk_decorr_weight": 0.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "include_untyped_mhc": True,
        "include_bulk_proteomics": True,
        "untyped_mhc_budget": 0.04,
        "bulk_budget": 0.05,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.0,
        "description": (
            "Wave 7B1 (Data-Driven Structural Priors): MS_Obs = Pres + MS_Bias anchored by "
            "4-protease bulk proteomics + untyped MHC MS, InfoNCE on MS_Obs, bio_prior_anchor=0.0, "
            "monotonic_discrete_apm_gate=False (pure DAG + multi-modal data)"
        ),
    },
    "W7B2_hybrid_ms_bulk_priors": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "monotonic_discrete_apm_gate": True,
        "class2_register_temp": 0.55,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "elution_listwise_target": "ms_observation",
        "ms_response_elution_l2_weight": 0.002,
        "ms_elution_delta_l2_weight": 0.002,
        "processing_bulk_decorr_weight": 0.05,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "include_untyped_mhc": True,
        "include_bulk_proteomics": True,
        "untyped_mhc_budget": 0.04,
        "bulk_budget": 0.05,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.08,
        "description": (
            "Wave 7B2 (Hybrid MS+Bulk+Soft Priors): MS_Obs = Pres + MS_Bias anchored by "
            "4-protease bulk + untyped MHC MS, InfoNCE on MS_Obs, processing_bulk_decorr=0.05, "
            "class2_register_temp=0.55, bio_prior_anchor=0.08, monotonic_discrete_apm_gate=True"
        ),
    },
    "W7B3_strong_decorr_sharpreg_priors": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "monotonic_discrete_apm_gate": True,
        "class2_register_temp": 0.40,
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "elution_listwise_target": "ms_observation",
        "ms_response_elution_l2_weight": 0.0,
        "ms_elution_delta_l2_weight": 0.005,
        "processing_bulk_decorr_weight": 0.12,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "include_untyped_mhc": True,
        "include_bulk_proteomics": True,
        "untyped_mhc_budget": 0.04,
        "bulk_budget": 0.05,
        "quant_per_step": 24,
        "quant_weight": 0.50,
        "quant_rank_weight": 0.20,
        "bio_prior_anchor_weight": 0.08,
        "description": (
            "Wave 7B3 (Strong MS Decorr + Sharp Class II Register + Heavy Perturbation Contrasts): "
            "ms_response_l2=0.0, processing_bulk_decorr=0.12, class2_register_temp=0.40, "
            "quant_weight=0.50, quant_per_step=24"
        ),
    },
    "W8A1_unified_groove_topo": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "unified_groove_geometry": True,
        "groove_geometry_use_topology": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 8A1: W7A winning stack (99.3%-flanked quant_apc_v2) + Unified Groove Geometry "
            "(class-agnostic bulge+N/C overhang+sliding registers, allele-learned open_n/open_c/"
            "pref_len/bulge_stiffness/reg_beta, openness-gated PFRs, gentle topology init)"
        ),
    },
    "W8A2_unified_groove_seqonly": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "unified_groove_geometry": True,
        "groove_geometry_use_topology": False,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_same_assay": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "empirical_length_range": True,
            "empirical_min_count": 5,
            "class1_long_fraction": 0.0,
            "class1_parent_length_fraction": 0.35,
            "class2_core_fraction": 0.0,
            "class2_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 8A2 (Pure Sequence-Only Groove Openness): Identical to W8A1 with ZERO "
            "topology/class hint on open_n/open_c — must discover groove openness & bulge "
            "stiffness 100% from MHC groove sequence + data"
        ),
    },
    "W8B1_groovev2_unified_len": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "include_bulk_4protease": True,
        "monotonic_discrete_apm_gate": False,
        "class2_register_temp": 1.0,
        "unified_groove_geometry": True,
        "groove_geometry_use_topology": True,
        "groove_geometry_v2": True,
        "receptor_docking": False,
        "mhc_trafficking": False,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_scope_ic50": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "unified_length_range": True,
            "empirical_min_count": 5,
            "unified_pad_below_min": 2,
            "unified_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 8B1: GrooveGeometry v2 (asymmetric stretch vs bulge + _GAP_ID Mode A/B/C short "
            "cores + sliding 8-mer/9-mer cores) + ONE unified class-agnostic 5..42 OTF decoy "
            "distribution + 4-domain receptor_docking & mhc_trafficking"
        ),
    },
    "W8B2_groovev2_seqonly_dag": {
        "seed": 42,
        "unified_pocket_bilinear": False,
        "unified_pocket_elution_grad_scale": 0.25,
        "pmhc_biophysics_core": False,
        "pmhc_biophysics_soft_coop": False,
        "apc_expressive_asinh": True,
        "apc_adaln_swiglu": True,
        "continuous_length_encoder": True,
        "exogenous_loading_bypass": True,
        "composable_processing_pathways": True,
        "source_context_abundance": True,
        "tcell_bio_context": True,
        "include_bulk_4protease": True,
        "monotonic_discrete_apm_gate": False,
        "class2_register_temp": 1.0,
        "unified_groove_geometry": True,
        "groove_geometry_use_topology": False,
        "groove_geometry_v2": True,
        "receptor_docking": False,
        "mhc_trafficking": False,
        "imgt_pocket_slot_scheme": "mhcseqs_union58",
        "learning_rate": 6e-5,
        "new_module_lr_scale": 4.0,
        "ema_decay": 0.995,
        "elution_neg_focal_gamma": 2.50,
        "elution_listwise_weight": 0.08,
        "elution_listwise_temp": 1.0,
        "quant_pairwise_rank_weight": 0.25,
        "quant_pairwise_min_diff": 0.50,
        "quant_pairwise_scope_ic50": True,
        "decoy_loss_weight": 0.50,
        "decoy_weight_schedule": "cosine_decay",
        "decoy_min_weight": 0.35,
        "otf_extra": {
            "unified_length_range": True,
            "empirical_min_count": 5,
            "unified_pad_below_min": 2,
            "unified_parent_length_fraction": 0.35,
            "k_uniform_final": 4,
            "k_hard": 0,
            "k_hard_final": 2,
            "hard_pool_size": 32,
            "hard_negative_weight": 0.75,
            "curriculum_start_frac": 0.40,
        },
        "loss_normalization": "famo",
        "famo_options": {
            "prior_weights": {"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
            "lr": 0.10,
            "gamma": 0.005,
            "min_weight": 0.08,
            "max_weight": 0.62,
        },
        "causal_cross_endpoint_negatives": {
            "enable_quant_nonbinder": True,
            "quant_min_nm": 20000.0,
            "quant_elution_weight": 0.25,
            "quant_tcell_weight": 0.20,
            "enable_qual_nonbinder": False,
            "enable_unstable_half_life": True,
            "unstable_max_min": 5.0,
            "unstable_elution_weight": 0.15,
            "unstable_tcell_weight": 0.15,
            "max_emitted_per_step": 96,
            "schedule": "cosine_decay",
            "min_weight_scale": 0.25,
        },
        "include_quant_apc": True,
        "quant_apc_version": "v2",
        "include_mechanistic_processing": True,
        "quant_per_step": 20,
        "quant_weight": 0.35,
        "quant_rank_weight": 0.15,
        "bio_prior_anchor_weight": 0.12,
        "description": (
            "Wave 8B2 (Pure Sequence-Only Wave 8B): Identical to W8B1 with ZERO topology hint "
            "on GrooveGeometry v2 — learns all openness, stretch/bulge, and 5..42 length cliffs "
            "purely from sequence + data"
        ),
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
    "out",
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
    "data/mhc_index.csv",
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
    try:
        import tomllib

        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
        for prof in data.values():
            if (
                isinstance(prof, dict)
                and prof.get("active")
                and prof.get("token_id")
                and prof.get("token_secret")
            ):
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
    "PRESTO_COLAB_GPU": REQUESTED_GPU,
    **({"PRESTO_MODAL_GPU": REQUESTED_GPU} if _USE_MODAL_VOL else {}),
    **_resolve_local_modal_env(),
}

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


def _make_modal_config() -> ModalConfig:
    try:
        return ModalConfig(detach=True, exclude=_REPO_EXCLUDES)
    except TypeError:
        return ModalConfig(detach=True)


app = App(
    "presto-v50-phase12-unified-biophysics-causal-negs",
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
    min_memory=_MIN_MEM_GB,
    timeout=36000,
    env=_BASE_ENV,
    **({"volumes": {"/volume": VOLUME_NAME, "/out": "presto-runplz-out"}} if _USE_MODAL_VOL else {}),
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 25},
)
def run_v50_phase12_suite(
    arms_csv: str = "V0_ctrl_monotone_legacy,V1_uni_biophys_hard,V2_uni_biophys_soft,V3_uni_biophys_cneg",
    steps: int = 1500,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    warmup_steps: int = 150,
    eval_every_steps: int = 500,
    resume_skip_done: bool = True,
) -> dict[str, Any]:
    from dataclasses import asdict
    import logging
    import modal
    import numpy as np

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s %(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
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
    from presto.evaluation.ko_motif_probes import run_ko_motif_probes
    from presto.inference.modular import ModularPredictor
    from presto.models.defaults import (
        default_model_config,
        default_training_config,
        populate_manifest_vocab_from_index,
    )
    from presto.models.kinetics_latent import LOG10_LN2_OVER_60
    from presto.training.modular import load_checkpoint
    from presto.training.modular_run import fit_index
    from presto.training.modular_sampling import index_stratum

    requested_arms = [a.strip() for a in arms_csv.split(",") if a.strip()]
    for a in requested_arms:
        if a not in ARM_PRESETS:
            raise ValueError(f"Unknown arm={a!r}; expected subset of {sorted(ARM_PRESETS)}")

    t_suite = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[v50-p12] Starting suite arms={requested_arms} steps={steps} bs={batch_size} lr={lr} "
        f"requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} ({gpu_mem_gb} GB)",
        flush=True,
    )

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto-v50-stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_root = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto-out")) / EXP_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    has_vol_mount = Path("/volume").is_dir() and any(Path("/volume").iterdir())

    def _fetch_one(rel_src: str, dst_rel: str | None = None) -> Path:
        dst = stage / (dst_rel or rel_src)
        if dst.exists() and dst.stat().st_size > 0:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_vol = Path("/volume") / rel_src
        if has_vol_mount and src_vol.is_file() and src_vol.stat().st_size > 0:
            shutil.copy2(src_vol, dst)
            return dst
        for attempt in range(1, 4):
            tmp = dst.with_suffix(dst.suffix + f".part.{attempt}")
            try:
                with tmp.open("wb") as fh:
                    for chunk in vol.read_file(rel_src):
                        fh.write(chunk)
                tmp.replace(dst)
                return dst
            except Exception:
                tmp.unlink(missing_ok=True)
                if attempt == 3:
                    raise
                time.sleep(2 * attempt)
        raise RuntimeError(f"Failed to fetch {rel_src}")

    def _vol_exists(rel: str) -> bool:
        if has_vol_mount:
            return (Path("/volume") / rel).is_file()
        try:
            entries = vol.listdir(str(Path(rel).parent))
            return any(e.path.lstrip("/") == rel.lstrip("/") for e in entries)
        except Exception:
            return False

    def _sync_files_to_volume(file_pairs: list[tuple[Path, str]]) -> None:
        valid = [(src, rel) for src, rel in file_pairs if src.is_file() and src.stat().st_size > 0]
        if not valid:
            return
        if has_vol_mount:
            for src, rel in valid:
                dst = Path("/volume") / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            vol.commit()
        else:
            with vol.batch_upload(force=True) as batch:
                for src, rel in valid:
                    batch.put_file(str(src), rel.lstrip("/"))

    # 1. Stage shared corpus (with kon-fixed binding shards) + parent ckpt + val suites ONCE
    t_stage = time.monotonic()
    stage_jobs: list[tuple[str, str | None]] = [
        (PARENT_CKPT_REL, None),
        (f"{CORPUS_VOL_DIR}/corpus_receipt.json", None),
        (f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet", None),
        (f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz", None),
        (f"{CORPUS_VOL_DIR}/human_thymic_index_v1.npz", None),
        (f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
        (f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
        (f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/apc-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/expanded-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/rank-matched-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
    ]
    needs_untyped_mhc = any(
        bool(ARM_PRESETS[a].get("include_untyped_mhc")) for a in requested_arms
    )
    needs_bulk_prot = any(
        bool(ARM_PRESETS[a].get("include_bulk_proteomics")) for a in requested_arms
    )
    for fname, _, _, _ in CANONICAL_CORPUS_SHARDS:
        if "untyped" in fname and not needs_untyped_mhc:
            continue
        if fname in ("binding_and_stability_cls1.parquet", "binding_and_stability_cls2.parquet"):
            stage_jobs.append((f"{KONFIXED_VOL_DIR}/{fname}", f"{CORPUS_VOL_DIR}/{fname}"))
        else:
            stage_jobs.append((f"{CORPUS_VOL_DIR}/{fname}", None))
    needs_quant_apc = any(bool(ARM_PRESETS[a].get("include_quant_apc")) for a in requested_arms)
    needs_quant_v2 = any(
        str(ARM_PRESETS[a].get("quant_apc_version", "v1")) == "v2" for a in requested_arms
    )
    needs_mech_proc = any(
        bool(ARM_PRESETS[a].get("include_mechanistic_processing")) for a in requested_arms
    )
    if needs_quant_apc:
        if needs_quant_v2:
            stage_jobs.append(
                (
                    f"{QUANT_APC_V2_VOL_DIR}/quantitative_apc_contrasts_v2.parquet",
                    f"{CORPUS_VOL_DIR}/quantitative_apc_contrasts_v2.parquet",
                )
            )
        else:
            stage_jobs.append(
                (
                    f"{QUANT_APC_VOL_DIR}/quantitative_apc_contrasts_v1.parquet",
                    f"{CORPUS_VOL_DIR}/quantitative_apc_contrasts_v1.parquet",
                )
            )
    if needs_mech_proc:
        stage_jobs.append(
            (
                f"{QUANT_APC_V2_VOL_DIR}/mechanistic_processing_v1.parquet",
                f"{CORPUS_VOL_DIR}/mechanistic_processing_v1.parquet",
            )
        )
    if needs_bulk_prot:
        stage_jobs.append(
            (
                f"{QUANT_APC_V2_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet",
                f"{CORPUS_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet",
            )
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: _fetch_one(item[0], item[1]), stage_jobs))

    corpus_local_dir = stage / CORPUS_VOL_DIR
    parent_src = stage / PARENT_CKPT_REL
    parent_sha = file_sha256(parent_src)
    parent_model_cpu, _parent_scales, _parent_payload = load_checkpoint(parent_src, device="cpu")
    parent_cfg_dict = asdict(parent_model_cpu.config)
    del parent_model_cpu

    receipt = json.loads((corpus_local_dir / "corpus_receipt.json").read_text(encoding="utf-8"))
    proteome_p = corpus_local_dir / "host_protein_sequences.parquet"
    excl_p = corpus_local_dir / "excluded_ms_and_protected_il_keys.txt.gz"
    thymic_p = corpus_local_dir / "human_thymic_index_v1.npz"
    os.environ["PRESTO_THYMIC_INDEX_PATH"] = str(thymic_p.resolve())
    cache_local_dir = corpus_local_dir / "_cache"
    cache_local_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PRESTO_INDEX_CACHE_DIR"] = str(cache_local_dir)
    os.environ["PRESTO_POOL_CACHE_DIR"] = str(cache_local_dir)
    # Pull any previously built ObservationIndex / APCContrastPool caches from Modal Volume
    vol_cache_prefix = f"{CORPUS_VOL_DIR}/_cache"
    try:
        if has_vol_mount:
            v_cache_dir = Path("/volume") / vol_cache_prefix
            if v_cache_dir.is_dir():
                for fp in v_cache_dir.glob("*.pt"):
                    shutil.copy2(fp, cache_local_dir / fp.name)
        else:
            for entry in vol.listdir(vol_cache_prefix):
                ep = entry.path.lstrip("/")
                if ep.endswith(".pt"):
                    _fetch_one(ep, f"{CORPUS_VOL_DIR}/_cache/{Path(ep).name}")
    except Exception:
        pass
    synced_cache_files: set[str] = {fp.name for fp in cache_local_dir.glob("*.pt")}
    shared_pools: dict[str, Any] = {}

    def _sync_new_cache_files() -> None:
        new_pairs: list[tuple[Path, str]] = []
        for fp in cache_local_dir.glob("*.pt"):
            if fp.name not in synced_cache_files:
                new_pairs.append((fp, f"{vol_cache_prefix}/{fp.name}"))
                synced_cache_files.add(fp.name)
        if new_pairs:
            with contextlib.suppress(Exception):
                _sync_files_to_volume(new_pairs)
                print(
                    f"[v50-p12] Synced {len(new_pairs)} index/pool cache file(s) to Modal Volume: "
                    f"{[p.name for p, _ in new_pairs]}",
                    flush=True,
                )

    from presto.data.modular_sources import load_observations_file as _load_obs_file

    def _load_obs_dicts(p: Path) -> list[dict]:
        return [o.to_dict() for o in _load_obs_file(p)]

    val_pq_dir = stage / VAL_PARQUET_VOL_DIR
    cat_raw = json.loads(
        (stage / PPV_EXP_NAME / "inputs/allele_catalog.json").read_text(encoding="utf-8")
    )
    with gzip.open(
        stage / PPV_EXP_NAME / "inputs/part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
    ) as gz_f:
        part_b = json.load(gz_f)
    aff_raw = _load_obs_dicts(val_pq_dir / "affinity-validation.parquet")
    hl_raw = _load_obs_dicts(val_pq_dir / "purified-half_life-validation.parquet")
    tc_raw = _load_obs_dicts(val_pq_dir / "tcell-val.parquet")
    cohort_raw = {
        "apc": _load_obs_dicts(val_pq_dir / "apc-validation.parquet"),
        "expanded": _load_obs_dicts(val_pq_dir / "expanded-validation.parquet"),
        "rank-matched": _load_obs_dicts(val_pq_dir / "rank-matched-validation.parquet"),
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
        f"[v50-p12] Staged corpus + kon-fixed binding + B3 parent ({parent_sha[:12]}) + val suites "
        f"in {time.monotonic() - t_stage:.1f}s (hl_ver={receipt.get('hitlist_version')})",
        flush=True,
    )

    # Build shared ObservationIndex per source-mode tuple so earlier arms stay bit-for-bit untouched
    shared_sources_cache: dict[tuple[bool, bool, bool, bool], tuple[list[dict[str, Any]], list[str]]] = {}
    shared_indices: dict[tuple[bool, bool, bool, bool], ObservationIndex] = {}

    def _get_arm_sources(
        use_qapc: bool, use_mech: bool, use_untyped: bool, use_bulk: bool
    ) -> tuple[list[dict[str, Any]], list[str]]:
        key = (use_qapc, use_mech, use_untyped, use_bulk)
        if key not in shared_sources_cache:
            shared_sources_cache[key] = discover_corpus_sources(
                corpus_local_dir,
                classes=("I", "II"),
                include_untyped_mhc=use_untyped,
                include_quant_apc=use_qapc,
                include_mechanistic_processing=use_mech,
                include_bulk_proteomics=use_bulk,
                population="hitlist281_v50_p12",
            )
        return shared_sources_cache[key]

    suite_results: dict[str, Any] = {}

    for arm_name in requested_arms:
        vol_arm_prefix = f"{EXP_NAME}/fits/{arm_name}"
        if resume_skip_done and _vol_exists(f"{vol_arm_prefix}/metrics.json"):
            print(f"[v50-p12] Skipping {arm_name}: already completed on volume.", flush=True)
            m_local = _fetch_one(f"{vol_arm_prefix}/metrics.json", f"completed/{arm_name}.json")
            suite_results[arm_name] = json.loads(m_local.read_text(encoding="utf-8"))
            continue

        preset = dict(ARM_PRESETS[arm_name])
        seed = int(preset["seed"])
        t0 = time.monotonic()
        work_fit = Path("/tmp/presto-v50-fit") / arm_name
        if work_fit.exists():
            shutil.rmtree(work_fit)
        raw_out = work_fit / "raw"
        raw_out.mkdir(parents=True, exist_ok=True)
        out_dir = out_root / arm_name
        out_dir.mkdir(parents=True, exist_ok=True)
        parent_local = work_fit / "v49_parent.pt"
        shutil.copy2(parent_src, parent_local)

        use_qapc = bool(preset.get("include_quant_apc", False))
        use_mech = bool(preset.get("include_mechanistic_processing", False))
        use_untyped = bool(preset.get("include_untyped_mhc", False))
        use_bulk = bool(preset.get("include_bulk_proteomics", False))
        arm_sources, arm_target_otf = _get_arm_sources(use_qapc, use_mech, use_untyped, use_bulk)

        model_overrides: dict[str, Any] = {}
        if use_bulk:
            from presto.models.defaults import CANONICAL_ENDPOINTS

            eps = list(CANONICAL_ENDPOINTS)
            if "bulk_observation" not in eps:
                eps.append("bulk_observation")
            model_overrides["endpoints"] = eps
            model_overrides["bulk_digest_boundary_only"] = True
            model_overrides["bulk_digest_missed_cleavage"] = True
            model_overrides["enzymes"] = ["chymotrypsin", "gluc", "lysc", "trypsin"]

        model_cfg = default_model_config(
            d_model=int(preset.get("d_model", 256)),
            n_layers=int(preset.get("n_layers", 4)),
            n_heads=int(preset.get("n_heads", 8)),
            d_ff=int(preset.get("d_ff", 1024)),
            elution_neg_focal_gamma=float(preset.get("elution_neg_focal_gamma", 1.50)),
            elution_proc_gate_max_scale=0.65,
            elution_ms_gate_max_scale=1.50,
            elution_stability_positive=True,
            elution_stability_grad_scale=0.10,
            tcell_shared_tcr_trunk=True,
            tcell_unknown_track_fallback=True,
            monotonic_discrete_apm_gate=bool(preset.get("monotonic_discrete_apm_gate", True)),
            class2_register_temp=float(preset.get("class2_register_temp", 1.0)),
            unified_groove_geometry=bool(preset.get("unified_groove_geometry", False)),
            groove_geometry_use_topology=bool(preset.get("groove_geometry_use_topology", True)),
            groove_geometry_v2=bool(preset.get("groove_geometry_v2", False)),
            receptor_docking=bool(preset.get("receptor_docking", False)),
            mhc_trafficking=bool(preset.get("mhc_trafficking", False)),
            groove_topology_embedding=True,
            assay_head_mode="monotone_calibrated",
            unified_pocket_bilinear=bool(preset["unified_pocket_bilinear"]),
            unified_pocket_elution_grad_scale=float(preset["unified_pocket_elution_grad_scale"]),
            unified_pocket_class_residual=bool(preset.get("unified_pocket_class_residual", False)),
            pmhc_biophysics_core=bool(preset["pmhc_biophysics_core"]),
            pmhc_biophysics_soft_coop=bool(preset["pmhc_biophysics_soft_coop"]),
            pmhc_biophysics_mlp_koff=bool(preset.get("pmhc_biophysics_mlp_koff", False)),
            apc_expressive_asinh=bool(preset.get("apc_expressive_asinh", False)),
            apc_adaln_swiglu=bool(preset.get("apc_adaln_swiglu", False)),
            continuous_length_encoder=bool(preset.get("continuous_length_encoder", False)),
            exogenous_loading_bypass=bool(preset.get("exogenous_loading_bypass", False)),
            composable_processing_pathways=bool(preset.get("composable_processing_pathways", False)),
            source_context_abundance=bool(preset.get("source_context_abundance", False)),
            tcell_bio_context=bool(preset.get("tcell_bio_context", False)),
            imgt_pocket_slot_scheme=str(preset.get("imgt_pocket_slot_scheme", "mhcseqs_union46")),
            **model_overrides,
        )
        arm_lr = float(preset.get("learning_rate", lr))
        arm_steps = int(preset.get("steps", steps))
        arm_warmup = int(preset.get("warmup_steps", warmup_steps))
        training_cfg = default_training_config(
            steps=arm_steps,
            batch_size=int(batch_size),
            learning_rate=arm_lr,
            seed=seed,
            proteome_parquet=str(proteome_p.resolve()),
            excluded_il_keys_path=str(excl_p.resolve()),
            target_otf_sources=arm_target_otf,
            ms_response_elution_l2_weight=float(preset.get("ms_response_elution_l2_weight", 0.05)),
            ms_elution_delta_l2_weight=float(preset.get("ms_elution_delta_l2_weight", 0.002)),
            processing_bulk_decorr_weight=float(preset.get("processing_bulk_decorr_weight", 0.0)),
            tcell_track_bias_l2_weight=0.02,
            bio_prior_anchor_weight=float(preset["bio_prior_anchor_weight"]),
            apc_contrast_training={
                "weight": 0.15,
                "selectivity_per_step": 4,
                "yield_per_step": 4,
                "yield_weight": 0.5,
                "margin": 0.5,
                "quant_per_step": int(preset.get("quant_per_step", 0)),
                "quant_weight": float(preset.get("quant_weight", 0.35)),
                "quant_rank_weight": float(preset.get("quant_rank_weight", 0.15)),
            },
            lr_schedule={
                "warmup_steps": arm_warmup,
                "decay": "cosine",
                "min_lr_fraction": 0.05,
            },
            checkpoint_every_steps=min(250, int(eval_every_steps)) if int(eval_every_steps) > 0 else 250,
            coverage_exception_reason=(
                f"Presto v5.0 Phase 1+2 arm {arm_name} on kon-fixed Hitlist 2.81.0 + "
                "NetMHCstabpan v2 corpus (test_accessed=False)."
            ),
        )
        training_cfg["on_the_fly_elution_decoys"]["k_uniform"] = 10
        training_cfg["on_the_fly_elution_decoys"]["k_same_protein"] = 2
        training_cfg["on_the_fly_elution_decoys"]["class2_core_lengths"] = list(range(13, 20))
        training_cfg["on_the_fly_elution_decoys"]["class2_core_fraction"] = 0.50
        if preset.get("decoy_loss_weight") is not None:
            training_cfg["on_the_fly_elution_decoys"]["decoy_loss_weight"] = float(
                preset["decoy_loss_weight"]
            )
        if preset.get("decoy_weight_schedule") is not None:
            training_cfg["on_the_fly_elution_decoys"]["decoy_weight_schedule"] = str(
                preset["decoy_weight_schedule"]
            )
        if preset.get("decoy_min_weight") is not None:
            training_cfg["on_the_fly_elution_decoys"]["decoy_min_weight"] = float(
                preset["decoy_min_weight"]
            )
        if preset.get("otf_extra"):
            training_cfg["on_the_fly_elution_decoys"].update(dict(preset["otf_extra"]))
        if preset.get("famo_options") is not None:
            training_cfg["famo_options"] = dict(preset["famo_options"])
        if preset.get("ema_decay") is not None:
            training_cfg["ema_decay"] = float(preset["ema_decay"])
        if preset.get("causal_cross_endpoint_negatives") is not None:
            training_cfg["causal_cross_endpoint_negatives"] = dict(
                preset["causal_cross_endpoint_negatives"]
            )
        if preset.get("new_module_lr_scale") is not None:
            training_cfg["new_module_lr_scale"] = float(preset["new_module_lr_scale"])
        if preset.get("elution_listwise_weight") is not None:
            training_cfg["elution_listwise_weight"] = float(preset["elution_listwise_weight"])
        if preset.get("elution_listwise_temp") is not None:
            training_cfg["elution_listwise_temp"] = float(preset["elution_listwise_temp"])
        if preset.get("elution_listwise_target") is not None:
            training_cfg["elution_listwise_target"] = str(preset["elution_listwise_target"])
        if preset.get("quant_pairwise_rank_weight") is not None:
            training_cfg["quant_pairwise_rank_weight"] = float(preset["quant_pairwise_rank_weight"])
        if preset.get("quant_pairwise_min_diff") is not None:
            training_cfg["quant_pairwise_min_diff"] = float(preset["quant_pairwise_min_diff"])
        if preset.get("quant_pairwise_same_assay") is not None:
            training_cfg["quant_pairwise_same_assay"] = bool(preset["quant_pairwise_same_assay"])
        training_cfg["gradient_checkpointing"] = "auto"
        training_cfg["compile_hot_modules"] = False
        training_cfg["pool_cache_dir"] = str(cache_local_dir)

        is_arch_upgrade = (
            bool(preset["unified_pocket_bilinear"])
            or bool(preset["pmhc_biophysics_core"])
            or bool(preset.get("apc_adaln_swiglu", False))
            or bool(preset.get("continuous_length_encoder", False))
            or bool(preset.get("exogenous_loading_bypass", False))
            or bool(preset.get("composable_processing_pathways", False))
            or bool(preset.get("source_context_abundance", False))
            or bool(preset.get("tcell_bio_context", False))
            or use_bulk
            or not bool(preset.get("monotonic_discrete_apm_gate", True))
            or abs(float(preset.get("class2_register_temp", 1.0)) - 1.0) > 1e-9
            or bool(preset.get("unified_groove_geometry", False))
            or bool(preset.get("groove_geometry_v2", False))
            or bool(preset.get("receptor_docking", False))
            or bool(preset.get("mhc_trafficking", False))
            or str(preset.get("imgt_pocket_slot_scheme", "mhcseqs_union46")) != "mhcseqs_union46"
        )
        from_scratch = bool(preset.get("from_scratch", False))
        manifest_path = work_fit / "manifest.json"
        manifest: dict[str, Any] = {
            "schema": MANIFEST_VERSION,
            "sources": arm_sources,
            "model": model_cfg,
            "training": training_cfg,
        }
        if not from_scratch:
            manifest["pretrained"] = {
                "path": "v49_parent.pt",
                "sha256": parent_sha,
                "allow_interaction_expansion": is_arch_upgrade,
                "allow_apc_vocab_expansion": False,
                "allow_task_removal": False,
            }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        t_idx = time.monotonic()
        src_key = (use_qapc, use_mech, use_untyped, use_bulk)
        if src_key not in shared_indices:
            shared_indices[src_key] = ObservationIndex(manifest_path, cache_dir=cache_local_dir)
            print(
                f"[v50-p12] Loaded shared ObservationIndex(qapc={use_qapc},mech={use_mech},"
                f"untyped={use_untyped},bulk={use_bulk})="
                f"{len(shared_indices[src_key]):,} rows in {time.monotonic() - t_idx:.1f}s "
                f"(cached={shared_indices[src_key].loaded_from_cache})",
                flush=True,
            )
            _sync_new_cache_files()
        index = shared_indices[src_key]
        index.manifest_path = manifest_path
        index.manifest = manifest
        populate_manifest_vocab_from_index(manifest, index)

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
        if not from_scratch and "pretrained" in manifest:
            manifest["pretrained"]["allow_apc_vocab_expansion"] = bool(apc_vocab_expanded)
            manifest["pretrained"]["allow_task_removal"] = bool(removed_eps)
            index.manifest["pretrained"] = manifest["pretrained"]
        else:
            index.manifest.pop("pretrained", None)
        index.manifest["model"] = manifest["model"]

        train_idx = index.partitions.get("train:assay", [])
        index.verify_files()
        obs_strata = Counter(
            index_stratum(index, i, ["endpoint", "mhc_class"], verified=True) for i in train_idx
        )
        stratum_weights = compute_joint_class_stratum_weights(
            obs_strata,
            classes=("I", "II"),
            untyped_mhc_budget=float(preset.get("untyped_mhc_budget", 0.04))
            if use_untyped
            else 0.0,
            bulk_budget=float(preset.get("bulk_budget", 0.05)) if use_bulk else 0.0,
        )
        manifest["training"]["stratum_weights"] = stratum_weights
        index.manifest["training"]["stratum_weights"] = stratum_weights
        if preset.get("loss_normalization") is not None:
            manifest["training"]["loss_normalization"] = str(preset["loss_normalization"])
            index.manifest["training"]["loss_normalization"] = str(preset["loss_normalization"])
        if preset.get("endpoint_loss_weights"):
            active_eps = set(manifest["model"].get("endpoints") or ())
            ep_w = {
                k: float(v)
                for k, v in dict(preset["endpoint_loss_weights"]).items()
                if k in active_eps
            }
            manifest["training"]["endpoint_loss_weights"] = ep_w
            index.manifest["training"]["endpoint_loss_weights"] = ep_w
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        index.manifest_sha256 = file_sha256(manifest_path)
        print(
            f"[v50-p12:{arm_name}] Ready Index={len(index):,} rows ({time.monotonic() - t_idx:.1f}s) | "
            f"upb={preset['unified_pocket_bilinear']} pbc={preset['pmhc_biophysics_core']} "
            f"soft_coop={preset['pmhc_biophysics_soft_coop']} "
            f"cneg={preset['causal_cross_endpoint_negatives'] is not None}",
            flush=True,
        )

        final_cfg_d = manifest["model"]

        def _project_obs(item: dict) -> Observation:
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

        def _neutral_row(oid: str, r: dict, mhc_in: MHCInput) -> Observation:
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
            ckpt_path_for_ko_probes: Path | None = None,
        ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
            was_training = eval_model.training
            prev_fd = bool(getattr(eval_model, "_fast_train_diagnostics", False))
            eval_model.eval()
            use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )

            def _extract_elut_terms(pr: Any, fallback_aff: float) -> tuple[float, float]:
                cands = (pr.diagnostics or {}).get("candidates") or ()
                aff_vals: list[float] = []
                proc_vals: list[float] = []
                for cand in cands:
                    regs = cand.get("registers") or ()
                    c_aff = 0.0
                    c_proc = 0.0
                    seen_r = False
                    for reg in regs:
                        et = reg.get("elution_terms")
                        if not isinstance(et, dict):
                            continue
                        w_c = float(reg.get("class_probability", 1.0))
                        if "binding" in et:
                            c_aff += w_c * float(et["binding"])
                            seen_r = True
                        if "processing" in et:
                            c_proc += w_c * float(et["processing"])
                            seen_r = True
                    if seen_r:
                        aff_vals.append(c_aff)
                        proc_vals.append(c_proc)
                if not aff_vals:
                    return fallback_aff, 0.0
                return float(max(aff_vals)), float(max(proc_vals))

            def _score_elut(obs_list: list[Observation], bs: int = 256) -> np.ndarray:
                arr = np.empty((len(obs_list), 4), dtype=np.float32)
                eval_model._fast_train_diagnostics = False
                with torch.inference_mode(), amp_ctx:
                    for st in range(0, len(obs_list), bs):
                        preds = eval_model(obs_list[st : st + bs])
                        for j, pr in enumerate(preds):
                            c = pr.components
                            ms_v = float(pr.value)
                            pres_v = float(c.get("elution_presentation", ms_v))
                            aff_v, proc_v = _extract_elut_terms(pr, pres_v)
                            arr[st + j] = (ms_v, pres_v, aff_v, proc_v)
                return arr

            def _score_quant(obs_list: list[Observation], bs: int = 256) -> np.ndarray:
                vals = np.empty(len(obs_list), dtype=np.float32)
                eval_model._fast_train_diagnostics = False
                with torch.inference_mode(), amp_ctx:
                    for st in range(0, len(obs_list), bs):
                        batch = obs_list[st : st + bs]
                        preds = eval_model(batch)
                        for j, (ob, pr) in enumerate(zip(batch, preds, strict=True)):
                            sc = eval_scales.get(ob.endpoint)
                            v = float(pr.value)
                            vals[st + j] = sc.decode(v) if sc is not None else v
                return vals

            metrics: dict[str, Any] = {}
            arrays: dict[str, np.ndarray] = {}
            try:
                # 1. Held-out Affinity (exact-only IC50 I/II + rare-allele slice)
                aff_pred_log10 = _score_quant(aff_obs_cached)
                if collect_arrays:
                    arrays["aff_pred_log10"] = aff_pred_log10
                aff_metrics: dict[str, Any] = {}
                from presto.data.assay_measurement import observation_method as _obs_method

                def _aff_entry(idxs_a: list[int]) -> dict[str, Any]:
                    yt = np.array([math.log10(float(aff_raw[i]["value"])) for i in idxs_a])
                    yp = aff_pred_log10[idxs_a]
                    y_bin = (yt <= math.log10(500.0)).astype(int)
                    p_bin = (yp <= math.log10(500.0)).astype(int)
                    ent: dict[str, Any] = {
                        "n": len(idxs_a),
                        "spearman": float(spearmanr(yt, yp).statistic),
                        "pearson": float(pearsonr(yt, yp).statistic),
                        "rmse_log10_nm": float(np.sqrt(np.mean((yt - yp) ** 2))),
                        "bias_log10_nm": float(np.mean(yp - yt)),
                        "acc_500nm": float(accuracy_score(y_bin, p_bin)),
                        "bal_acc_500nm": float(balanced_accuracy_score(y_bin, p_bin)),
                        "precision_500nm": float(precision_score(y_bin, p_bin, zero_division=0)),
                        "recall_500nm": float(recall_score(y_bin, p_bin, zero_division=0)),
                        "f1_500nm": float(f1_score(y_bin, p_bin, zero_division=0)),
                    }
                    if len(np.unique(y_bin)) == 2:
                        ent["auroc_500nm"] = float(roc_auc_score(y_bin, -yp))
                        ent["auprc_500nm"] = float(average_precision_score(y_bin, -yp))
                    return ent

                for cls_k in ("I", "II"):
                    idxs = [
                        i
                        for i, r in enumerate(aff_raw)
                        if r.get("endpoint") == "ic50"
                        and r.get("qualifier", "=") == "="
                        and r.get("value") is not None
                        and float(r["value"]) > 0
                        and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                    ]
                    if len(idxs) < 5:
                        continue
                    aff_metrics[f"ic50_cls{cls_k}"] = _aff_entry(idxs)
                    for det_k in ("radioactivity", "fluorescence"):
                        det_idxs = [
                            i for i in idxs if _obs_method(aff_obs_cached[i]).detector == det_k
                        ]
                        if len(det_idxs) >= 5:
                            aff_metrics[f"ic50_cls{cls_k}_{det_k}"] = _aff_entry(det_idxs)
                metrics["affinity"] = aff_metrics
                from presto.training.isolated_assay_eval import (
                    compute_isolated_affinity_metrics,
                    compute_isolated_half_life_metrics,
                    compute_isolated_tcell_metrics,
                )

                metrics["isolated_affinity"] = compute_isolated_affinity_metrics(
                    aff_obs_cached, aff_pred_log10
                )

                # 2. Held-out Half-Life (pure Class I + clean non-1014192/194 slice + Class II + legacy pooled)
                hl_pred_log10 = _score_quant(hl_obs_cached)
                if collect_arrays:
                    arrays["hl_pred_log10"] = hl_pred_log10

                def _hl_cls(r_hl: dict[str, Any]) -> str:
                    m0 = (r_hl.get("mhc") or [{}])[0]
                    return str(m0.get("class_override") or m0.get("mhc_class") or "")

                def _is_suspect_101419x(r_hl: dict[str, Any]) -> bool:
                    p_str = str(r_hl.get("provenance") or "")
                    return "1014192" in p_str or "1014194" in p_str

                def _hl_summary(idxs_s: list[int]) -> dict[str, Any]:
                    yt_s = np.array([math.log10(float(hl_raw[i]["value"])) for i in idxs_s])
                    yp_s = hl_pred_log10[idxs_s]
                    return {
                        "n": len(idxs_s),
                        "spearman": float(spearmanr(yt_s, yp_s).statistic),
                        "pearson": float(pearsonr(yt_s, yp_s).statistic),
                        "rmse_log10_min": float(np.sqrt(np.mean((yt_s - yp_s) ** 2))),
                    }

                hl_all_idxs = [
                    i
                    for i, r in enumerate(hl_raw)
                    if r.get("qualifier", "=") == "="
                    and r.get("value") is not None
                    and float(r["value"]) > 0
                ]
                hl_c1_idxs = [i for i in hl_all_idxs if _hl_cls(hl_raw[i]) == "I"]
                hl_c1_clean = [i for i in hl_c1_idxs if not _is_suspect_101419x(hl_raw[i])]
                hl_c2_idxs = [i for i in hl_all_idxs if _hl_cls(hl_raw[i]) == "II"]
                if len(hl_c1_idxs) >= 5:
                    metrics["half_life_clsI"] = _hl_summary(hl_c1_idxs)
                if len(hl_c1_clean) >= 5:
                    metrics["half_life_clsI_clean74"] = _hl_summary(hl_c1_clean)
                if len(hl_c2_idxs) >= 5:
                    metrics["half_life_clsII"] = _hl_summary(hl_c2_idxs)
                if len(hl_all_idxs) >= 5:
                    metrics["half_life_pooled_all"] = _hl_summary(hl_all_idxs)
                metrics["isolated_half_life"] = compute_isolated_half_life_metrics(
                    hl_obs_cached, hl_pred_log10
                )

                # 3. Presentation Cohorts (APC, Expanded, Rank-Matched)
                cohort_metrics: dict[str, Any] = {}
                for cname, cobs in cohort_obs_cached.items():
                    craw = cohort_raw[cname]
                    arr = _score_elut(cobs)
                    if collect_arrays:
                        arrays[f"cohort_{cname}"] = arr
                    for cls_k in ("I", "II"):
                        idxs = [
                            i
                            for i, r in enumerate(craw)
                            if r.get("value") is not None
                            and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
                        ]
                        if not idxs:
                            continue
                        y = np.array([int(float(craw[i]["value"]) >= 0.5) for i in idxs])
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
                        "mean_ms_obs": float(
                            np.mean([v["ms_obs"] for v in per_allele_99.values()])
                        ),
                        "mean_pres": float(np.mean([v["pres"] for v in per_allele_99.values()])),
                        "mean_aff": float(np.mean([v["aff"] for v in per_allele_99.values()])),
                        "per_allele": per_allele_99,
                    }
                    if include_1to999:
                        ppv_metrics[f"cls{cls_k}_1to999"] = {
                            "mean_ms_obs": float(
                                np.mean([v["ms_obs"] for v in per_allele_999.values()])
                            ),
                            "mean_pres": float(
                                np.mean([v["pres"] for v in per_allele_999.values()])
                            ),
                            "mean_aff": float(np.mean([v["aff"] for v in per_allele_999.values()])),
                            "per_allele": per_allele_999,
                        }
                metrics["part_b_ppv"] = ppv_metrics

                # 5. Full T-cell + Bio-priors + Biophysical identity check + 6/6 KO motif probes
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
                    tc_metrics: dict[str, Any] = {
                        "n_unknown_track_fallback": n_fb,
                        "isolated_by_family": compute_isolated_tcell_metrics(
                            tc_obs_cached, tc_arr[:, 0], tc_arr[:, 1]
                        ),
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
                            tc_metrics[f"cls{cls_k}"] = {
                                "n": len(idxs),
                                "n_pos": int(y.sum()),
                                "recog_auroc": float(roc_auc_score(y, tc_arr[idxs, 0])),
                                "track_auroc": float(roc_auc_score(y, tc_arr[idxs, 1])),
                                "recog_auprc": float(average_precision_score(y, tc_arr[idxs, 0])),
                            }
                    metrics["tcell"] = tc_metrics

                    # Biophysical thermodynamic/kinetic identity audit on held-out half_life peptides
                    sample_hl_peps = hl_obs_cached[:128]
                    ep_vals: dict[str, np.ndarray] = {}
                    for k_ep, k_unit in (
                        ("kd", "nM"),
                        ("koff", "1/s"),
                        ("kon", "1/(M*s)"),
                        ("half_life", "min"),
                        ("td50", "C"),
                    ):
                        if k_ep in eval_scales:
                            k_rows = [
                                Observation(
                                    observation_id=f"bio_{k_ep}_{idx}",
                                    source="bio_audit",
                                    endpoint=k_ep,
                                    peptide=ob.peptide,
                                    mhc=ob.mhc,
                                    unit=k_unit,
                                    split="validation",
                                )
                                for idx, ob in enumerate(sample_hl_peps)
                            ]
                            ep_vals[k_ep] = _score_quant(k_rows)
                    if all(k in ep_vals for k in ("kd", "koff", "kon", "half_life")):
                        kd_err = np.abs(ep_vals["kd"] - (ep_vals["koff"] - ep_vals["kon"] + 9.0))
                        hl_err = np.abs(
                            ep_vals["half_life"] - (LOG10_LN2_OVER_60 - ep_vals["koff"])
                        )
                        metrics["biophysics_audit"] = {
                            "n_peptides": len(sample_hl_peps),
                            "kd_vs_koff_kon_mae_log10": float(np.mean(kd_err)),
                            "hl_vs_koff_mae_log10": float(np.mean(hl_err)),
                            "kd_hl_spearman": float(
                                spearmanr(ep_vals["kd"], ep_vals["half_life"]).statistic
                            ),
                            "td50_hl_spearman": float(
                                spearmanr(ep_vals["td50"], ep_vals["half_life"]).statistic
                            )
                            if "td50" in ep_vals
                            else None,
                            "kon_mean_log10": float(np.mean(ep_vals["kon"])),
                            "kon_min_log10": float(np.min(ep_vals["kon"])),
                            "kon_max_log10": float(np.max(ep_vals["kon"])),
                        }

                    # 9/9 Biological-prior intervention sign probes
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
                            "I",
                            "NLVPMVATV",
                            mhc_a2,
                            Context(components={"B2M": Component("lost")}),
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
                            "I",
                            "NLVPMVATV",
                            mhc_a2,
                            Context(components={"TAP1": Component("lost")}),
                        )
                        - base_i,
                        "dPres_I_TAP2_KO": _probe(
                            "I",
                            "NLVPMVATV",
                            mhc_a2,
                            Context(components={"TAP2": Component("lost")}),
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
                            "I",
                            "NLVPMVATV",
                            mhc_a2,
                            Context(cytokines={"IFNG": Exposure("present")}),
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
                                    interventions={
                                        "transduction:HLA-DM": ContextAssertion("present")
                                    }
                                ),
                            )
                            - base_ii
                        )
                    metrics["bio_priors"] = {k: round(v, 5) for k, v in priors.items()}

                    # 6/6 Sequence- and allele-specific KO motif probes
                    if ckpt_path_for_ko_probes is not None and ckpt_path_for_ko_probes.is_file():
                        ko_pred = ModularPredictor(ckpt_path_for_ko_probes, device=device)
                        metrics["ko_motif_probes"] = run_ko_motif_probes(ko_pred, use_mhcseqs=True)

                # 4-point MS-bias separation audit (runs at every eval checkpoint)
                from presto.training.isolated_assay_eval import (
                    compute_groove_geometry_audit,
                    compute_ms_bias_audit,
                )

                metrics["ms_bias_audit"] = compute_ms_bias_audit(
                    eval_model,
                    elution_rows=cohort_obs_cached.get("apc", ()),
                    tcell_rows=tc_obs_cached,
                    aff_rows=aff_obs_cached,
                    max_elution=800 if include_tcell_and_priors else 400,
                    max_tcell=800 if include_tcell_and_priors else 400,
                    max_aff=600 if include_tcell_and_priors else 300,
                )
                if getattr(eval_model.config, "unified_groove_geometry", False):
                    metrics["groove_geometry_audit"] = compute_groove_geometry_audit(
                        eval_model,
                        allele_catalog=mhc_map,
                        elution_rows=[
                            *cohort_obs_cached.get("apc", ()),
                            *cohort_obs_cached.get("expanded", ()),
                        ],
                    )
            finally:
                eval_model._fast_train_diagnostics = prev_fd
                eval_model.train(was_training)
            return metrics, arrays

        _sync_files_to_volume([(manifest_path, f"{vol_arm_prefix}/manifest.json")])
        val_traj_path = raw_out / "val_trajectory.jsonl"
        evaluated_steps: set[int] = set()
        synced_initial_artifacts = False

        def _on_checkpoint(
            fit_dir: Path, step_num: int, live_model: Any, live_scales: Any
        ) -> None:
            nonlocal synced_initial_artifacts
            sync_pairs = []
            if not synced_initial_artifacts:
                init_names = ("initial.pt", "admission.json", "resolved-config.json")
                init_pairs = [
                    (fit_dir / fn, f"{vol_arm_prefix}/{fn}")
                    for fn in init_names
                    if (fit_dir / fn).is_file() and (fit_dir / fn).stat().st_size > 0
                ]
                if len(init_pairs) == len(init_names):
                    sync_pairs.extend(init_pairs)
                    synced_initial_artifacts = True
            for fn in ("resume.pt", "last.pt", "selected.pt", "history.json", "telemetry.jsonl"):
                if fn == "resume.pt" and int(step_num) <= 0:
                    continue
                src = fit_dir / fn
                if src.is_file() and src.stat().st_size > 0:
                    sync_pairs.append((src, f"{vol_arm_prefix}/{fn}"))
                    if fn in ("telemetry.jsonl", "history.json"):
                        shutil.copy2(src, out_dir / fn)
            _sync_files_to_volume(sync_pairs)
            _sync_new_cache_files()
            if (
                eval_every_steps > 0
                and step_num > 0
                and step_num < arm_steps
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
                    include_tcell_and_priors=False,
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
                _sync_files_to_volume([(val_traj_path, f"{vol_arm_prefix}/val_trajectory.jsonl")])
                p1 = val_m["part_b_ppv"]["clsI_1to99"]
                p2 = val_m["part_b_ppv"]["clsII_1to99"]
                af = val_m["affinity"]
                hl_r = val_m.get("half_life_clsI", {}).get("spearman", 0.0)
                msb_e = (val_m.get("ms_bias_audit") or {}).get("elution") or {}
                msb_std = msb_e.get("ms_minus_pres_std")
                msb_cys = msb_e.get("delta_cys_ms_response")
                msb_s = (
                    f" | dMS={msb_std:.3f} dCys={msb_cys:+.3f}"
                    if (msb_std is not None and msb_cys is not None)
                    else ""
                )
                print(
                    f"[v50-val:{arm_name}] step={step_num:4d} ({ev_s:.1f}s) | "
                    f"1:99 I={p1['mean_pres']:.4f} (MS={p1['mean_ms_obs']:.4f}) | "
                    f"II={p2['mean_pres']:.4f} (MS={p2['mean_ms_obs']:.4f}) | "
                    f"IC50 I={af.get('ic50_clsI', {}).get('spearman', 0.0):.4f} "
                    f"II={af.get('ic50_clsII', {}).get('spearman', 0.0):.4f} HL={hl_r:.4f}{msb_s}",
                    flush=True,
                )

        eval_only_saved_last = bool(
            resume_skip_done and _vol_exists(f"{vol_arm_prefix}/last.pt")
        )
        resume_arm = False
        if not eval_only_saved_last and resume_skip_done and _vol_exists(f"{vol_arm_prefix}/resume.pt"):
            try:
                res_p = _fetch_one(f"{vol_arm_prefix}/resume.pt", f"resume/{arm_name}/resume.pt")
                res_hdr = torch.load(res_p, map_location="cpu", weights_only=True)
                res_meta = (res_hdr.get("metadata") or {}).get("resume") or {}
                res_state = res_meta.get("state") or {}
                res_steps = int(res_state.get("steps", 0))
                req_init = list((res_state.get("initial_artifacts") or {}).keys())
                if res_steps > 0 and all(_vol_exists(f"{vol_arm_prefix}/{fn}") for fn in req_init):
                    shutil.copy2(res_p, raw_out / "resume.pt")
                    for fn in req_init:
                        init_p = _fetch_one(f"{vol_arm_prefix}/{fn}", f"resume/{arm_name}/{fn}")
                        shutil.copy2(init_p, raw_out / fn)
                    for aux_fn in ("telemetry.jsonl", "val_trajectory.jsonl", "history.json"):
                        if _vol_exists(f"{vol_arm_prefix}/{aux_fn}"):
                            aux_p = _fetch_one(
                                f"{vol_arm_prefix}/{aux_fn}", f"resume/{arm_name}/{aux_fn}"
                            )
                            shutil.copy2(aux_p, raw_out / aux_fn)
                    if val_traj_path.is_file():
                        for line in val_traj_path.read_text(encoding="utf-8").splitlines():
                            if line.strip():
                                with contextlib.suppress(Exception):
                                    evaluated_steps.add(int(json.loads(line)["step"]))
                    synced_initial_artifacts = True
                    resume_arm = True
                    print(
                        f"[v50-p12:{arm_name}] Resuming from saved Modal Volume resume.pt "
                        f"at step={res_steps}/{steps}!",
                        flush=True,
                    )
            except Exception as exc:
                for fn in ("resume.pt", "initial.pt", "admission.json", "resolved-config.json", "history.json"):
                    (raw_out / fn).unlink(missing_ok=True)
                print(
                    f"[v50-p12:{arm_name}] Ignoring unreadable remote resume.pt ({exc}); "
                    "starting fresh.",
                    flush=True,
                )

        summary: dict[str, Any] = {}
        fit_seconds = 0.0
        peak_vram_gb = 0.0
        if eval_only_saved_last:
            last_p = _fetch_one(f"{vol_arm_prefix}/last.pt", f"resume/{arm_name}/last.pt")
            shutil.copy2(last_p, raw_out / "last.pt")
            for aux_fn in ("telemetry.jsonl", "val_trajectory.jsonl", "history.json"):
                if _vol_exists(f"{vol_arm_prefix}/{aux_fn}"):
                    aux_p = _fetch_one(
                        f"{vol_arm_prefix}/{aux_fn}", f"resume/{arm_name}/{aux_fn}"
                    )
                    shutil.copy2(aux_p, raw_out / aux_fn)
                    if aux_fn in ("telemetry.jsonl", "val_trajectory.jsonl", "history.json"):
                        shutil.copy2(aux_p, out_dir / aux_fn)
            if (raw_out / "telemetry.jsonl").is_file():
                t_lines = [
                    json.loads(ln)
                    for ln in (raw_out / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if t_lines:
                    fit_seconds = float(t_lines[-1].get("elapsed_s", 0.0))
                    peak_vram_gb = float(
                        max(float(r.get("vram_peak_gb", r.get("vram_gb", 0.0))) for r in t_lines)
                    )
            print(
                f"[v50-p12:{arm_name}] Found completed last.pt on Modal Volume — "
                f"skipping training and running final held-out eval directly!",
                flush=True,
            )
        else:
            t_fit = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                summary = fit_index(
                    index,
                    raw_out,
                    device=device,
                    resume=resume_arm,
                    on_checkpoint=_on_checkpoint,
                    shared_pools=shared_pools,
                )
                _sync_new_cache_files()
            except Exception:
                import traceback

                tb_txt = traceback.format_exc()
                print(f"[v50-p12:{arm_name}] FATAL ERROR:\n{tb_txt}", flush=True)
                err_p = out_dir / "error.txt"
                err_p.write_text(tb_txt, encoding="utf-8")
                sync_err = [(err_p, f"{vol_arm_prefix}/error.txt")]
                if (raw_out / "telemetry.jsonl").is_file():
                    shutil.copy2(raw_out / "telemetry.jsonl", out_dir / "telemetry.jsonl")
                    sync_err.append(
                        (raw_out / "telemetry.jsonl", f"{vol_arm_prefix}/telemetry.jsonl")
                    )
                with contextlib.suppress(Exception):
                    _sync_files_to_volume(sync_err)
                raise
            fit_seconds = time.monotonic() - t_fit
            peak_vram_gb = (
                round(torch.cuda.max_memory_allocated() / (1024**3), 2)
                if torch.cuda.is_available()
                else 0.0
            )

        ckpt_src = raw_out / "last.pt"
        t_eval = time.monotonic()
        model, scales, _payload = load_checkpoint(ckpt_src, device=device)
        n_params = sum(p.numel() for p in model.parameters())
        # Module-group weight-movement audit (||w_final - w_init|| / (||w_init|| + 1e-6))
        grad_flow_audit: dict[str, dict[str, float]] = {}
        try:
            init_ckpt = raw_out / "initial.pt"
            if init_ckpt.is_file():
                init_sd = torch.load(init_ckpt, map_location="cpu", weights_only=True).get(
                    "state_dict", {}
                )
                groups_def = (
                    ("encoder", lambda n: n.startswith("encoder.")),
                    ("interaction_self_attn", lambda n: "interaction_self_attn" in n),
                    ("scalar_gates", lambda n: n.endswith("_self_gate") or "yield_theta" in n or "hla_locus_gain" in n),
                    ("pocket_bilinear", lambda n: "pocket_bilinear" in n),
                    ("assay_layer", lambda n: n.startswith("assay_layer.")),
                    ("biophysics_core", lambda n: n.startswith("biophysics_core.")),
                    ("elution_shared", lambda n: n.startswith("elution_shared.") and "yield_theta" not in n and "hla_locus_gain" not in n),
                    ("apm_state", lambda n: n.startswith("apm_state.")),
                    ("heads_half_life", lambda n: n.startswith("heads.half_life.")),
                    ("tcell", lambda n: "tcell" in n),
                )
                for gname, pred_fn in groups_def:
                    sq_d, sq_0, n_el = 0.0, 0.0, 0
                    for pname, p in model.named_parameters():
                        if pred_fn(pname) and pname in init_sd and init_sd[pname].shape == p.shape:
                            p_cur = p.detach().float().cpu()
                            p_0 = init_sd[pname].float()
                            sq_d += float((p_cur - p_0).square().sum().item())
                            sq_0 += float(p_0.square().sum().item())
                            n_el += int(p.numel())
                    if n_el > 0:
                        nd, n0 = math.sqrt(sq_d), math.sqrt(sq_0)
                        grad_flow_audit[gname] = {
                            "n_params": float(n_el),
                            "delta_norm": round(nd, 4),
                            "init_norm": round(n0, 4),
                            "rel_update": round(nd / (n0 + 1e-6), 5),
                        }
                print(
                    f"[grad-flow:{arm_name}] "
                    + " | ".join(
                        f"{k}={v['rel_update']:.4f}" for k, v in grad_flow_audit.items()
                    ),
                    flush=True,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[grad-flow:{arm_name}] audit skipped: {exc}", flush=True)
        metrics, arrays = _eval_heldout(
            model,
            scales,
            include_1to999=True,
            collect_arrays=True,
            include_tcell_and_priors=True,
            ckpt_path_for_ko_probes=ckpt_src,
        )
        if grad_flow_audit:
            metrics["grad_flow_audit"] = grad_flow_audit
        eval_seconds = round(time.monotonic() - t_eval, 1)

        final_snap = {
            "step": arm_steps,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "eval_seconds": eval_seconds,
            "metrics": metrics,
        }
        with val_traj_path.open("a", encoding="utf-8") as vf:
            vf.write(json.dumps(final_snap, sort_keys=True) + "\n")

        npz_path = out_dir / "heldout_scores.npz"
        np.savez_compressed(npz_path, **arrays)

        result_payload = {
            "experiment": EXP_NAME,
            "arm_name": arm_name,
            "preset": preset,
            "parent_ckpt": PARENT_CKPT_REL,
            "parent_sha256": parent_sha,
            "steps": arm_steps,
            "batch_size": int(batch_size),
            "lr": arm_lr,
            "n_params": int(n_params),
            "requested_gpu": REQUESTED_GPU,
            "observed_gpu": gpu_name,
            "observed_vram_gb": gpu_mem_gb,
            "peak_vram_gb": peak_vram_gb,
            "fit_seconds": round(fit_seconds, 1),
            "sec_per_step": round(fit_seconds / max(1, arm_steps), 3),
            "eval_seconds": eval_seconds,
            "total_seconds": round(time.monotonic() - t0, 1),
            "test_accessed": False,
            "training_summary": summary,
            "metrics": metrics,
        }
        metrics_path = out_dir / "metrics.json"
        metrics_path.write_text(json.dumps(result_payload, indent=2, sort_keys=True) + "\n")
        shutil.copy2(val_traj_path, out_dir / "val_trajectory.jsonl")
        shutil.copy2(manifest_path, out_dir / "manifest.json")

        sync_list = [
            (ckpt_src, f"{vol_arm_prefix}/last.pt"),
            (metrics_path, f"{vol_arm_prefix}/metrics.json"),
            (val_traj_path, f"{vol_arm_prefix}/val_trajectory.jsonl"),
            (npz_path, f"{vol_arm_prefix}/heldout_scores.npz"),
            (manifest_path, f"{vol_arm_prefix}/manifest.json"),
        ]
        for fn in ("summary.json", "history.json", "coverage.json", "telemetry.jsonl"):
            if (raw_out / fn).is_file():
                shutil.copy2(raw_out / fn, out_dir / fn)
                sync_list.append((raw_out / fn, f"{vol_arm_prefix}/{fn}"))
        _sync_files_to_volume(sync_list)

        p1_99 = metrics["part_b_ppv"]["clsI_1to99"]["mean_pres"]
        p1_999 = metrics["part_b_ppv"]["clsI_1to999"]["mean_pres"]
        p2_99 = metrics["part_b_ppv"]["clsII_1to99"]["mean_pres"]
        p2_999 = metrics["part_b_ppv"]["clsII_1to999"]["mean_pres"]
        ic1 = metrics["affinity"]["ic50_clsI"]["spearman"]
        ic2 = metrics["affinity"]["ic50_clsII"]["spearman"]
        hl1 = metrics.get("half_life_clsI", {}).get("spearman", 0.0)
        cd8 = metrics.get("tcell", {}).get("clsI", {}).get("recog_auroc", 0.0)
        cd4 = metrics.get("tcell", {}).get("clsII", {}).get("recog_auroc", 0.0)
        print(
            f"[v50-DONE:{arm_name}] params={n_params:,} fit={fit_seconds:.0f}s "
            f"({fit_seconds / max(1, arm_steps):.3f}s/st, {peak_vram_gb:.1f}GB) | "
            f"1:99={p1_99:.4f}/{p2_99:.4f} 1:999={p1_999:.4f}/{p2_999:.4f} | "
            f"IC50={ic1:.4f}/{ic2:.4f} HL={hl1:.4f} CD8={cd8:.4f} CD4={cd4:.4f}",
            flush=True,
        )
        suite_results[arm_name] = result_payload

        # Free GPU memory cleanly between arms
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    suite_summary_path = out_root / "suite_summary.json"
    suite_summary_path.write_text(json.dumps(suite_results, indent=2, sort_keys=True) + "\n")
    _sync_files_to_volume([(suite_summary_path, f"{EXP_NAME}/suite_summary.json")])
    print(
        f"[v50-p12] All {len(requested_arms)} arms finished in {time.monotonic() - t_suite:.1f}s!",
        flush=True,
    )
    return suite_results


@app.local_entrypoint()
def main(
    arms: str = "V0_ctrl_monotone_legacy,V1_uni_biophys_hard,V2_uni_biophys_soft,V3_uni_biophys_cneg",
    steps: int = 1500,
    batch_size: int = 128,
    lr: float = 1.5e-4,
    warmup_steps: int = 150,
    eval_every_steps: int = 500,
    resume_skip_done: bool = True,
) -> None:
    res = run_v50_phase12_suite.remote(
        arms_csv=arms,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        warmup_steps=warmup_steps,
        eval_every_steps=eval_every_steps,
        resume_skip_done=resume_skip_done,
    )
    if isinstance(res, dict):
        exp_results_dir = Path("experiments") / EXP_NAME / "results"
        exp_results_dir.mkdir(parents=True, exist_ok=True)
        (exp_results_dir / "suite_summary.json").write_text(
            json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"[local] Saved suite_summary.json -> {exp_results_dir / 'suite_summary.json'}")
    else:
        print(f"[local] Detached launch submitted: {res}")
