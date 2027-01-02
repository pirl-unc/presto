"""Presto v4.9 — Max-Data Hitlist v2.81 + NetMHCstabpan, Deep 1:12 Class-II-Core OTF,
Biological-Prior Connectivity Fixes, grooves_on_same_chain Topology & #186 Monotone Ablation.

Launches 4 parallel detached Modal H100! arms warm-started from Presto v4.8 (`A2`/`A3` `last.pt`)
on the max-data Hitlist 2.81.0 + NetMHCstabpan + mhcseqs 2.49.0 v2 ZSTD Parquet corpus
(`test_accessed = False`):

  - B1_base_k12_c2core    (seed=42, from v4.8 A2): 1:12 OTF (k_unif=10, k_same=2, c2_core=0.50),
      all 6 bio-prior fixes + thymic index + apc_contrast_training, topology=False, nonlinear
  - B2_topo_k12_c2core    (seed=43, from v4.8 A2): exact B1 + groove_topology_embedding=True
  - B3_topo_monotone186   (seed=44, from v4.8 A2): exact B2 + assay_head_mode="monotone_calibrated"
  - B4_topo_fromA3_u2     (seed=45, from v4.8 A3): exact B2 from A3 (0.2116 Cls I 1:999) + untyped=0.02

Every arm runs 3,500 steps x bs=256 (lr=1.5e-4 cosine w/ 200-step warmup), logs 25-step
telemetry.jsonl, commits durable checkpoints + held-out 1:99 VAL trajectories every 500 steps
to Modal Volume `presto-checkpoints`, and finishes with full 1:99 + 1:999 PPV + IC50 I/II +
half_life + CD8+/CD4+ T-cell (Recog + Track on 100% of rows) + biological-prior KO/IFNG/HLA-DM
probes + compressed .npz prediction dumps.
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

from runplz import App, Image, ModalConfig

EXP_NAME = "2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening"
VOLUME_NAME = "presto-checkpoints"
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
V49_EXP_DIR = "2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"
REQUESTED_GPU = os.environ.get("PRESTO_MODAL_GPU", "H100!")

ARM_PRESETS: dict[str, dict[str, Any]] = {
    "C1_ctrl_bioanchor_fromB4": {
        "seed": 42,
        "parent_ckpt": f"{V49_EXP_DIR}/fits/B4_topo_fromA3_u2/last.pt",
        "k_uniform": 10,
        "k_same_protein": 2,
        "hard_pool_size": 0,
        "k_hard": 0,
        "hard_negative_weight": 1.0,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.02,
        "bio_prior_anchor_weight": 0.05,
    },
    "C2_hnm40_k4_fromB4": {
        "seed": 43,
        "parent_ckpt": f"{V49_EXP_DIR}/fits/B4_topo_fromA3_u2/last.pt",
        "k_uniform": 4,
        "k_same_protein": 2,
        "hard_pool_size": 40,
        "k_hard": 4,
        "hard_negative_weight": 0.75,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.02,
        "bio_prior_anchor_weight": 0.05,
    },
    "C3_hnm48_k6_fromB2": {
        "seed": 44,
        "parent_ckpt": f"{V49_EXP_DIR}/fits/B2_topo_k12_c2core/last.pt",
        "k_uniform": 4,
        "k_same_protein": 2,
        "hard_pool_size": 48,
        "k_hard": 6,
        "hard_negative_weight": 0.75,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "nonlinear",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.05,
    },
    "C4_hnm40_k4_mono186_fromB3": {
        "seed": 45,
        "parent_ckpt": f"{V49_EXP_DIR}/fits/B3_topo_monotone186/last.pt",
        "k_uniform": 4,
        "k_same_protein": 2,
        "hard_pool_size": 40,
        "k_hard": 4,
        "hard_negative_weight": 0.75,
        "class2_core_fraction": 0.50,
        "groove_topology_embedding": True,
        "assay_head_mode": "monotone_calibrated",
        "untyped_mhc_budget": 0.0,
        "bio_prior_anchor_weight": 0.05,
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


def _make_modal_config() -> ModalConfig:
    try:
        return ModalConfig(detach=True, exclude=_REPO_EXCLUDES)
    except TypeError:
        return ModalConfig(detach=True)


app = App("presto-v410-online-hnm-bio-prior-hardening", modal_config=_make_modal_config())


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=64,
    timeout=36000,
    env={
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PRESTO_MODAL_VOLUME": VOLUME_NAME,
    },
    volumes={"/volume": VOLUME_NAME, "/out": "presto-runplz-out"},
)
def train_and_eval_arm(
    arm_name: str = "C1_ctrl_bioanchor_fromB4",
    steps: int = 3500,
    batch_size: int = 192,
    lr: float = 1.0e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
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
    from presto.training.modular import load_checkpoint
    from presto.training.modular_run import fit_index
    from presto.training.modular_sampling import index_stratum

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

    focal_gamma = 1.50
    proc_max_scale = 0.65
    ms_max_scale = 1.50
    ms_l2_weight = 0.05
    tcell_tb_l2 = 0.02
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
        f"[v410-train] arm={arm_name} steps={n_steps} bs={batch_size} lr={lr} "
        f"seed={seed} k_unif={k_uniform} k_same={k_same_protein} "
        f"hnm={hard_pool_size}->{k_hard}(w={hard_neg_weight}) bio_w={bio_anchor_w} c2_core={c2_core_frac} "
        f"topo={use_topo} assay_head={assay_head_mode} untyped={untyped_budget} "
        f"requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} ({gpu_mem_gb} GB)",
        flush=True,
    )

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto-v410-stage")
    stage.mkdir(parents=True, exist_ok=True)
    work_fit = Path("/tmp/presto-v410-fit") / arm_name
    raw_out = work_fit / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto-out")) / EXP_NAME / arm_name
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

    # 1. Stage v4.9 parent checkpoint + v2.81 max-data corpus + thymic index + val suites
    t_stage = time.monotonic()
    parent_src = _fetch(parent_ckpt_rel)
    parent_local = work_fit / "v49_parent.pt"
    shutil.copy2(parent_src, parent_local)
    parent_sha = file_sha256(parent_local)
    parent_model_cpu, _parent_scales, _parent_payload = load_checkpoint(
        parent_local, device="cpu"
    )
    parent_cfg_dict = asdict(parent_model_cpu.config)
    del parent_model_cpu

    receipt_p = _fetch(f"{CORPUS_VOL_DIR}/corpus_receipt.json")
    receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
    proteome_p = _fetch(f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet")
    excl_p = _fetch(f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz")
    thymic_p = _fetch(f"{CORPUS_VOL_DIR}/human_thymic_index_v1.npz")
    os.environ["PRESTO_THYMIC_INDEX_PATH"] = str(thymic_p.resolve())
    for fname, _, _, _ in CANONICAL_CORPUS_SHARDS:
        if not include_untyped and "untyped" in fname:
            continue
        src_vol = Path("/volume") / CORPUS_VOL_DIR / fname
        if src_vol.is_file():
            _fetch(f"{CORPUS_VOL_DIR}/{fname}")

    corpus_local_dir = stage / CORPUS_VOL_DIR
    sources, target_otf_sources = discover_corpus_sources(
        corpus_local_dir,
        classes=("I", "II"),
        include_untyped_mhc=include_untyped,
        population=f"hitlist281_v410_{arm_name}",
    )

    cat_p = _fetch(f"{PPV_EXP_NAME}/inputs/allele_catalog.json")
    pb_p = _fetch(f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz")
    aff_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/affinity-validation.jsonl")
    apc_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/apc-validation.jsonl")
    exp_p = _fetch(f"{ORIG_PARENT_REL}/validation-inputs/expanded-validation.jsonl")
    rm_p = _fetch(f"{PROC_EXP}/inputs/rank-matched-validation.jsonl")
    hl_p = _fetch(f"{CORPUS_VOL_DIR}/val_extras/purified-half_life-validation.jsonl")
    tc_p = _fetch(f"{CORPUS_VOL_DIR}/val_extras/tcell-val.jsonl")

    cat_raw = json.loads(cat_p.read_text(encoding="utf-8"))
    with gzip.open(pb_p, "rt", encoding="utf-8") as gz_f:
        part_b = json.load(gz_f)

    def _load_jsonl(p: Path) -> list[dict]:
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
        f"[v410-train] Staged {len(sources)} shards + v4.9 parent ({parent_sha[:12]}) "
        f"+ thymic ({thymic_p.stat().st_size / 1e6:.1f} MB) + val suites in "
        f"{time.monotonic() - t_stage:.1f}s "
        f"(hl_ver={receipt.get('hitlist_version')}, "
        f"hl_val={len(hl_raw)}, tc_val={len(tc_raw)})",
        flush=True,
    )

    # 2. Build warm-started v4.9 manifest with biological-prior fixes & topology/monotone ablations
    model_cfg = default_model_config(
        elution_neg_focal_gamma=focal_gamma,
        elution_proc_gate_max_scale=proc_max_scale,
        elution_ms_gate_max_scale=ms_max_scale,
        elution_stability_positive=True,
        elution_stability_grad_scale=stab_grad_scale,
        tcell_shared_tcr_trunk=True,
        tcell_unknown_track_fallback=True,
        monotonic_discrete_apm_gate=True,
        groove_topology_embedding=use_topo,
        assay_head_mode=assay_head_mode,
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
            f"Presto v4.10 warm-start arm {arm_name} on max-data Hitlist 2.81.0 + "
            "NetMHCstabpan v2 corpus with bio-prior fixes & topology ablation (test_accessed=False)."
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

    manifest_path = work_fit / "manifest.json"
    manifest: dict[str, Any] = {
        "schema": MANIFEST_VERSION,
        "sources": sources,
        "model": model_cfg,
        "training": training_cfg,
        "pretrained": {
            "path": "v49_parent.pt",
            "sha256": parent_sha,
            "allow_interaction_expansion": False,
            "allow_apc_vocab_expansion": False,
            "allow_task_removal": False,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    t_idx = time.monotonic()
    index = ObservationIndex(manifest_path)
    populate_manifest_vocab_from_index(manifest, index)

    # Preserve superset of parent + newly observed APC vocabs (so transduction:HLA-DM is kept!)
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
    manifest["training"]["stratum_weights"] = stratum_weights
    index.manifest["training"]["stratum_weights"] = stratum_weights
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[v410-train] ObservationIndex loaded {len(index):,} rows in "
        f"{time.monotonic() - t_idx:.1f}s | strata={len(stratum_weights)} "
        f"| apc_vocab_expanded={apc_vocab_expanded} "
        f"| interventions={len(manifest['model']['interventions'])}",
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

            # 2. Purified half-life stability validation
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
            if len(hl_exact_idxs) >= 5:
                y_hl = np.array([math.log10(float(hl_raw[i]["value"])) for i in hl_exact_idxs])
                p_hl = np.array([float(phys_hl[i]) for i in hl_exact_idxs])
                metrics["half_life_clsI"] = {
                    "n": len(hl_exact_idxs),
                    "spearman": float(spearmanr(y_hl, p_hl).statistic),
                    "pearson": float(pearsonr(y_hl, p_hl).statistic),
                    "rmse_log10_min": float(np.sqrt(np.mean((y_hl - p_hl) ** 2))),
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

            # 5. Full T-cell validation (CD8+ Class I & CD4+ Class II, 100% rows via fallback)
            #    + Biological-prior sign probes (B2M/TAP1/TAP2/CIITA/HLA-DOA/IFNG/HLA-DM)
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
                tc_metrics: dict[str, Any] = {"n_unknown_track_fallback": n_fb}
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
        finally:
            eval_model._fast_train_diagnostics = prev_fd
            eval_model.train(was_training)
        return metrics, arrays

    # 3. Durable Modal Volume sync + periodic mid-training validation trajectory
    vol_fit_dir = Path("/volume") / EXP_NAME / "fits" / arm_name
    vol_fit_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_path, vol_fit_dir / "manifest.json")
    vol.commit()

    val_traj_path = raw_out / "val_trajectory.jsonl"
    evaluated_steps: set[int] = set()

    def _on_checkpoint(fit_dir: Path, step_num: int, live_model: Any, live_scales: Any) -> None:
        copied = []
        for fn in ("resume.pt", "last.pt", "selected.pt", "history.json", "telemetry.jsonl"):
            src = fit_dir / fn
            if src.is_file() and src.stat().st_size > 0:
                shutil.copy2(src, vol_fit_dir / fn)
                if fn in ("telemetry.jsonl", "history.json"):
                    shutil.copy2(src, out_dir / fn)
                copied.append(fn)
        if copied:
            vol.commit()
            print(
                f"[v410-ckpt:{arm_name}] Committed {copied} at step={step_num} -> {vol_fit_dir}",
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
            shutil.copy2(val_traj_path, vol_fit_dir / "val_trajectory.jsonl")
            shutil.copy2(val_traj_path, out_dir / "val_trajectory.jsonl")
            vol.commit()
            p1 = val_m["part_b_ppv"]["clsI_1to99"]
            p2 = val_m["part_b_ppv"]["clsII_1to99"]
            af = val_m["affinity"]
            co = val_m["cohorts"]
            hl_r = val_m.get("half_life_clsI", {}).get("spearman", 0.0)
            print(
                f"[v410-val:{arm_name}] step={step_num:4d} ({ev_s:.1f}s) | "
                f"PPV 1:99 I Pres={p1['mean_pres']:.4f} MS={p1['mean_ms_obs']:.4f} | "
                f"II Pres={p2['mean_pres']:.4f} Aff={p2['mean_aff']:.4f} | "
                f"IC50 I={af.get('ic50_clsI', {}).get('spearman', 0.0):.4f} "
                f"II={af.get('ic50_clsII', {}).get('spearman', 0.0):.4f} "
                f"HL={hl_r:.4f} | "
                f"RM Proc I={co.get('rank-matched_clsI', {}).get('proc_auroc', 0.0):.4f} "
                f"II={co.get('rank-matched_clsII', {}).get('proc_auroc', 0.0):.4f}",
                flush=True,
            )

    t_fit = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    summary = fit_index(index, raw_out, device=device, on_checkpoint=_on_checkpoint)
    fit_seconds = time.monotonic() - t_fit
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[v410-train] {arm_name} training complete in {fit_seconds:.1f}s "
        f"({fit_seconds / max(1, n_steps):.3f} s/step, peak_vram={peak_vram_gb:.2f} GB)",
        flush=True,
    )

    ckpt_src = raw_out / "last.pt"
    shutil.copy2(ckpt_src, vol_fit_dir / "last.pt")
    for fn in ("summary.json", "history.json", "coverage.json", "telemetry.jsonl"):
        if (raw_out / fn).is_file():
            shutil.copy2(raw_out / fn, vol_fit_dir / fn)
            shutil.copy2(raw_out / fn, out_dir / fn)
    shutil.copy2(manifest_path, out_dir / "manifest.json")
    vol.commit()

    # 4. Final full held-out validation + 1:99 & 1:999 PPV + half_life + T-cell + bio-priors + .npz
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
    shutil.copy2(val_traj_path, vol_fit_dir / "val_trajectory.jsonl")
    shutil.copy2(val_traj_path, out_dir / "val_trajectory.jsonl")

    npz_path = out_dir / f"{arm_name}_scores.npz"
    np.savez_compressed(npz_path, **arrays)
    shutil.copy2(npz_path, vol_fit_dir / f"{arm_name}_scores.npz")

    result = {
        "exp_name": EXP_NAME,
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
        "censoring_summary": receipt.get("binding_and_stability", {}).get("censoring"),
        "corpus_vol_dir": CORPUS_VOL_DIR,
        "stratum_weights": stratum_weights,
        "on_the_fly_elution_decoys": summary.get("on_the_fly_elution_decoys"),
        "metrics": metrics,
    }
    res_path = out_dir / f"{arm_name}_results.json"
    res_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    shutil.copy2(res_path, vol_fit_dir / f"{arm_name}_results.json")
    vol.commit()

    ppv = metrics["part_b_ppv"]
    af = metrics["affinity"]
    co = metrics["cohorts"]
    hl = metrics.get("half_life_clsI", {})
    tc = metrics.get("tcell", {})
    print(
        f"[v410-train] {arm_name} DONE | "
        f"1:99 I={ppv['clsI_1to99']['mean_pres']:.4f} 1:999 I={ppv['clsI_1to999']['mean_pres']:.4f} | "
        f"1:99 II={ppv['clsII_1to99']['mean_pres']:.4f} 1:999 II={ppv['clsII_1to999']['mean_pres']:.4f} | "
        f"IC50 I={af.get('ic50_clsI', {}).get('spearman', 0.0):.4f} "
        f"II={af.get('ic50_clsII', {}).get('spearman', 0.0):.4f} HL={hl.get('spearman', 0.0):.4f} | "
        f"RM Proc I={co.get('rank-matched_clsI', {}).get('proc_auroc', 0.0):.4f} "
        f"II={co.get('rank-matched_clsII', {}).get('proc_auroc', 0.0):.4f} | "
        f"TCell CD8={tc.get('clsI', {}).get('recog_auroc', 0.0):.4f}/"
        f"{tc.get('clsI', {}).get('track_auroc', 0.0):.4f} "
        f"CD4={tc.get('clsII', {}).get('recog_auroc', 0.0):.4f}/"
        f"{tc.get('clsII', {}).get('track_auroc', 0.0):.4f}",
        flush=True,
    )
    return result


@app.local_entrypoint()
def main(
    arm_name: str = "C1_ctrl_bioanchor_fromB4",
    steps: int = 3500,
    batch_size: int = 192,
    lr: float = 1.0e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
) -> None:
    if arm_name == "all":
        handles = [
            train_and_eval_arm.spawn(
                arm_name=name,
                steps=steps,
                batch_size=batch_size,
                lr=lr,
                warmup_steps=warmup_steps,
                eval_every_steps=eval_every_steps,
            )
            for name in ARM_PRESETS
        ]
        for h in handles:
            h.get()
    else:
        train_and_eval_arm.remote(
            arm_name=arm_name,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=warmup_steps,
            eval_every_steps=eval_every_steps,
        )
