"""Presto v6 Backend-Agnostic Training & Full Held-Out Validation Runner (via ``runplz``).

Trains the 6-module, zero-sidecar ``PrestoV6`` from scratch across any ``runplz`` backend:

  - Google Colab: ``PRESTO_GPU=L4 runplz colab scripts/runplz_presto_v6.py ...``
  - Modal GPU:    ``PRESTO_GPU=H100! runplz modal scripts/runplz_presto_v6.py ...``
  - Local Docker: ``runplz local scripts/runplz_presto_v6.py ...``

Supports built-in scaling presets (``S_2.6M``, ``M_5.3M``, ``L_15M``, ``XL_32M``) plus
custom architecture overrides and logs full ``(size_preset, params, step, val_metrics)``
trajectories for ``scripts/plot_v6_scaling.py``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

from runplz import App, ColabConfig, Image, ModalConfig

EXP_NAME = "2026-12-12_presto-v6-unified-causal-dag"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
KONFIXED_VOL_DIR = "2026-12-07_hitlist281-konfixed-binding"
QUANT_APC_V2_VOL_DIR = "2026-12-10_hitlist2109-quant-and-mech"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"

SIZE_PRESETS: dict[str, dict[str, int]] = {
    "S_2.6M": {
        "d_model": 192,
        "n_layers": 3,
        "n_heads": 6,
        "d_ff": 768,
        "pocket_rank": 24,
        "pocket_hidden": 128,
    },
    "M_5.3M": {
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 8,
        "d_ff": 1024,
        "pocket_rank": 32,
        "pocket_hidden": 192,
    },
    "L_15M": {
        "d_model": 384,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 1536,
        "pocket_rank": 48,
        "pocket_hidden": 256,
    },
    "XL_32M": {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 2048,
        "pocket_rank": 64,
        "pocket_hidden": 384,
    },
}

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
    else (38 if "A100" in _GPU_UPPER else 20)
)
_COLAB_HIGH_MEM = "A100" not in _GPU_UPPER and "H100" not in _GPU_UPPER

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

app = App(
    "presto-v6-unified-causal-dag",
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


def resolve_v6_model_config(
    size_preset: str = "M_5.3M",
    *,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
) -> dict[str, int]:
    """Resolve a named ``PrestoV6`` size preset plus optional positive integer overrides."""
    if size_preset not in SIZE_PRESETS:
        valid = ", ".join(sorted(SIZE_PRESETS))
        raise ValueError(f"Unknown size_preset {size_preset!r}; choose from: {valid}")
    cfg = dict(SIZE_PRESETS[size_preset])
    overrides = {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "pocket_rank": pocket_rank,
        "pocket_hidden": pocket_hidden,
    }
    for k, v in overrides.items():
        if v > 0:
            cfg[k] = int(v)
    return cfg


def _detect_backend() -> str:
    if Path("/volume").is_dir() and os.environ.get("MODAL_TASK_ID"):
        return "modal"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    if os.environ.get("RUNPLZ_OUT"):
        return "runplz_other"
    return "local"


_USE_MODAL_VOLUME_MOUNT = os.environ.get("PRESTO_MOUNT_VOLUME", "").strip().lower() in (
    "1",
    "true",
    "yes",
) or ("modal" in sys.argv[:3] and "colab" not in sys.argv[:3])
_VOLUMES = {"/volume": VOLUME_NAME} if _USE_MODAL_VOLUME_MOUNT else None


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=16,
    timeout=36000,
    env=_BASE_ENV,
    volumes=_VOLUMES,
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 25},
)
def run_presto_v6(
    run_name: str = "V6_unified_6mod_scratch",
    size_preset: str = "M_5.3M",
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
    local_data_dir: str = "",
    sync_volume: bool = True,
    resume_from: str = "",
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    import torch

    from presto.data.curate_tcell_context import curate_tcell_observation
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import Context, MHCInput, Observation
    from presto.data.modular_sources import (
        PARQUET_MHC_CATALOG_KEY,
        _inflate_parquet_row,
        _loads_json,
        read_observations_parquet,
    )
    from presto.models.presto_v6 import PrestoV6, PrestoV6Config
    from presto.training.famo import FAMOBalancer
    from presto.training.isolated_assay_eval import (
        compute_isolated_affinity_metrics,
        compute_isolated_half_life_metrics,
        compute_isolated_tcell_metrics,
    )
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.train_v6 import build_v6_param_groups, train_step_v6

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    backend = _detect_backend()
    arch_dims = resolve_v6_model_config(
        size_preset,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        pocket_rank=pocket_rank,
        pocket_hidden=pocket_hidden,
    )
    print(
        f"[v6] Starting {run_name} backend={backend} preset={size_preset} "
        f"dims={arch_dims} steps={steps} bs={batch_size} lr={lr} "
        f"requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} ({vram_gb:.2f} GB)",
        flush=True,
    )

    mounted_vol = Path("/volume")
    local_root = Path(local_data_dir) if local_data_dir else None
    vol: Any | None = None

    def _get_modal_volume() -> Any | None:
        nonlocal vol
        if vol is not None:
            return vol
        try:
            import modal

            vol = modal.Volume.from_name(VOLUME_NAME)
            return vol
        except Exception as exc:
            print(f"[v6] Modal volume unavailable ({exc}); staying local-only.", flush=True)
            return None

    stage = Path("/tmp/presto_v6_stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_root = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto_v6_out"))
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_out_prefix = f"{EXP_NAME}/{run_name}"

    def _fetch(rel: str, dst_rel: str | None = None) -> Path:
        if local_root is not None:
            cand = local_root / rel
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        mounted_cand = mounted_vol / rel
        if mounted_cand.is_file() and mounted_cand.stat().st_size > 0:
            return mounted_cand
        dst = stage / (dst_rel or rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size > 0:
            return dst
        v = _get_modal_volume()
        if v is None:
            raise FileNotFoundError(
                f"Could not find {rel!r} locally, in /volume, or via Modal Volume {VOLUME_NAME!r}"
            )
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in v.read_file(rel):
                fh.write(chunk)
        tmp.replace(dst)
        return dst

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

    t0 = time.monotonic()
    stage_jobs = [
        ("proteome", f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet", None),
        ("excl", f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz", None),
        (
            "bind1",
            f"{KONFIXED_VOL_DIR}/binding_and_stability_cls1.parquet",
            f"{CORPUS_VOL_DIR}/bind1.parquet",
        ),
        (
            "bind2",
            f"{KONFIXED_VOL_DIR}/binding_and_stability_cls2.parquet",
            f"{CORPUS_VOL_DIR}/bind2.parquet",
        ),
        ("elut1", f"{CORPUS_VOL_DIR}/elution_ms_positives_cls1.parquet", None),
        ("elut2", f"{CORPUS_VOL_DIR}/elution_ms_positives_cls2.parquet", None),
        ("tc1", f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls1.parquet", None),
        ("tc2", f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls2.parquet", None),
        ("bulk", f"{QUANT_APC_V2_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet", None),
        ("allele_cat", f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
        ("ppv_suite", f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
        ("aff_val", f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
        ("hl_val", f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
        ("tc_val", f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = list(pool.map(lambda x: (x[0], _fetch(x[1], x[2])), stage_jobs))
    paths = dict(fetched)
    print(f"[v6] Staged all shards & val suites in {time.monotonic() - t0:.1f}s", flush=True)

    # Load stratified training pools quickly (sample row indices BEFORE JSON parsing!)
    def _load_pool(
        path: Path, max_rows: int | None = None, curate_tc: bool = False
    ) -> list[Observation]:
        pf = pq.ParquetFile(path)
        schema_meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
        mhc_cat = (
            _loads_json(schema_meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
            if PARQUET_MHC_CATALOG_KEY in schema_meta
            else None
        )
        tbl = pf.read(columns=["row_json"])
        raw_col = tbl["row_json"]
        n_tot = len(raw_col)
        idxs = (
            sorted(rng.sample(range(n_tot), max_rows))
            if (max_rows is not None and n_tot > max_rows)
            else range(n_tot)
        )
        rows: list[Observation] = []
        for idx in idxs:
            raw_s = raw_col[idx].as_py()
            d = _inflate_parquet_row(_loads_json(raw_s), mhc_cat)
            obs = Observation.from_dict(d)
            if obs.split == "train" and len(obs.peptide) >= 5:
                rows.append(curate_tcell_observation(obs) if curate_tc else obs)
        return rows

    t_load = time.monotonic()
    elut_i = _load_pool(paths["elut1"], max_rows=400_000)
    elut_ii = _load_pool(paths["elut2"], max_rows=300_000)
    bind_i = _load_pool(paths["bind1"])
    bind_ii = _load_pool(paths["bind2"])
    tcell_i = _load_pool(paths["tc1"], curate_tc=True)
    tcell_ii = _load_pool(paths["tc2"], curate_tc=True)
    bulk_rows = _load_pool(paths["bulk"], max_rows=100_000)

    stab_rows = [
        r for r in (bind_i + bind_ii) if r.endpoint in ("half_life", "koff", "kon", "tm", "td50")
    ]
    aff_i = [r for r in bind_i if r.endpoint not in ("half_life", "koff", "kon", "tm", "td50")]
    aff_ii = [r for r in bind_ii if r.endpoint not in ("half_life", "koff", "kon", "tm", "td50")]
    print(
        f"[v6] Loaded pools in {time.monotonic() - t_load:.1f}s: "
        f"elut_I={len(elut_i):,} elut_II={len(elut_ii):,} "
        f"aff_I={len(aff_i):,} aff_II={len(aff_ii):,} "
        f"stab={len(stab_rows):,} tc_I={len(tcell_i):,} tc_II={len(tcell_ii):,} "
        f"bulk={len(bulk_rows):,}",
        flush=True,
    )

    # ONE shared class-agnostic 5..40 OTF decoy sampler (zero per-class length splitting!)
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=paths["proteome"],
        excluded_il_keys_path=paths["excl"],
        k_uniform=10,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=0.40,
        k_uniform_final=6,
        decoy_loss_weight=0.85,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.50,
        apply_to_all_elution_positives=True,
    )

    # Load held-out validation suites (identical to v5.x apples-to-apples!)
    aff_val = read_observations_parquet(paths["aff_val"])
    hl_val = read_observations_parquet(paths["hl_val"])
    tc_val = [curate_tcell_observation(r) for r in read_observations_parquet(paths["tc_val"])]
    allele_cat = json.loads(paths["allele_cat"].read_text())
    with gzip.open(paths["ppv_suite"], "rt") as fh:
        ppv_suite = json.load(fh)

    def _mhc_from_cat(cls_k: str, al: str) -> MHCInput | None:
        info = allele_cat.get(cls_k, {}).get(al)
        if not info:
            return None
        return ensure_4domain_mhc(
            MHCInput(
                groove1=info["groove1"],
                groove2=info["groove2"],
                mhc_class=cls_k,
                provenance={"allele": al},
            )
        )

    @torch.no_grad()
    def _eval_v6(model: PrestoV6, step_num: int, *, include_999: bool = False) -> dict[str, Any]:
        model.eval()
        t_ev = time.monotonic()

        def _score_batches(obs_list: list[Observation], chunk: int = 256) -> dict[str, np.ndarray]:
            pres_l, ms_l, prim_l, hl_l, mm_l, fn_l = [], [], [], [], [], []
            for i in range(0, len(obs_list), chunk):
                sub = obs_list[i : i + chunk]
                b = model.forward_batch(sub, compute_receptors=False)
                pres_l.append(b["row_log_n_surface"].float().cpu().numpy())
                ms_l.append(b["q4"]["ms_observation"].float().cpu().numpy())
                prim_l.append(b["primary_values"].float().cpu().numpy())
                q0_p = b["q0_pairs"]
                q5_c = b["q5_cands"]
                rb = b["row_best_cand"]
                cp = b["cand_pair_ids"]
                hl_arr = np.array(
                    [float(q0_p["log10_half_life"][cp[bc]].item()) if bc >= 0 else 0.0 for bc in rb]
                )
                mm_arr = np.array(
                    [
                        float(q5_c["tcell_multimer_binding"][bc].item()) if bc >= 0 else 0.0
                        for bc in rb
                    ]
                )
                fn_arr = np.array(
                    [
                        float(q5_c["tcell_functional_endogenous"][bc].item()) if bc >= 0 else 0.0
                        for bc in rb
                    ]
                )
                hl_l.append(hl_arr)
                mm_l.append(mm_arr)
                fn_l.append(fn_arr)
            return {
                "pres": np.concatenate(pres_l) if pres_l else np.array([]),
                "ms": np.concatenate(ms_l) if ms_l else np.array([]),
                "ic50": np.concatenate(prim_l) if prim_l else np.array([]),
                "hl": np.concatenate(hl_l) if hl_l else np.array([]),
                "mm": np.concatenate(mm_l) if mm_l else np.array([]),
                "fn": np.concatenate(fn_l) if fn_l else np.array([]),
            }

        # 1. Exact + isolated binding assay metrics (radioactivity vs. fluorescence, IC50 I/II)
        aff_valid = [r for r in aff_val if r.mhc and len(r.peptide) >= 5]
        s_aff_all = _score_batches(aff_valid)["ic50"] if aff_valid else np.array([])
        iso_bind = compute_isolated_affinity_metrics(aff_valid, s_aff_all) if aff_valid else {}
        ic_i_idx = [
            i
            for i, r in enumerate(aff_valid)
            if r.endpoint == "ic50"
            and r.qualifier == "="
            and r.value is not None
            and r.mhc[0].mhc_class == "I"
        ]
        ic_ii_idx = [
            i
            for i, r in enumerate(aff_valid)
            if r.endpoint == "ic50"
            and r.qualifier == "="
            and r.value is not None
            and r.mhc[0].mhc_class == "II"
        ]
        ic50_i_sp = (
            float(
                spearmanr(
                    [math.log10(max(float(aff_valid[i].value or 0.0), 1e-6)) for i in ic_i_idx],
                    s_aff_all[ic_i_idx],
                ).statistic
            )
            if ic_i_idx
            else 0.0
        )
        ic50_ii_sp = (
            float(
                spearmanr(
                    [math.log10(max(float(aff_valid[i].value or 0.0), 1e-6)) for i in ic_ii_idx],
                    s_aff_all[ic_ii_idx],
                ).statistic
            )
            if ic_ii_idx
            else 0.0
        )

        def _iso_sp(prefix: str) -> float | None:
            vals = [
                (float(v["n_exact"]), float(v["spearman"]))
                for k, v in iso_bind.items()
                if k.startswith(prefix)
                and v.get("spearman") is not None
                and int(v.get("n_exact", 0)) > 0
            ]
            if not vals:
                return None
            tot = sum(n for n, _ in vals)
            return round(sum(n * sp for n, sp in vals) / max(tot, 1.0), 4)

        ic50_i_radio = _iso_sp("I__ic50__competitive__radioactivity")
        ic50_i_fluor = _iso_sp("I__ic50__competitive__fluorescence")
        ic50_ii_radio = _iso_sp("II__ic50__competitive__radioactivity")
        ic50_ii_fluor = _iso_sp("II__ic50__competitive__fluorescence")

        # 2. Half-life Spearman (pooled + Clean HL74 excluding unit-suspect 1014192/1014194)
        hl_ex = [
            r
            for r in hl_val
            if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
        ]
        s_hl = _score_batches(hl_ex)["hl"] if hl_ex else np.array([])
        iso_hl = compute_isolated_half_life_metrics(hl_ex, s_hl) if hl_ex else {}
        hl_sp = (
            float(
                spearmanr(
                    [math.log10(max(float(r.value or 0.0), 1e-6)) for r in hl_ex],
                    s_hl,
                ).statistic
            )
            if hl_ex
            else 0.0
        )
        clean_hl_entries = [
            v for k, v in iso_hl.items() if k.startswith("I__") and k.endswith("__clean")
        ]
        if clean_hl_entries:
            tot_c = sum(int(v["n"]) for v in clean_hl_entries)
            hl_clean_rho = round(
                sum(int(v["n"]) * float(v["spearman"] or 0.0) for v in clean_hl_entries)
                / max(1, tot_c),
                4,
            )
            hl_clean_pr = round(
                sum(int(v["n"]) * float(v["pearson"] or 0.0) for v in clean_hl_entries)
                / max(1, tot_c),
                4,
            )
        else:
            hl_clean_rho, hl_clean_pr = round(hl_sp, 4), None

        # 3. Part B Proteome Decoy PPV (1:99 and optional 1:999) for Class I & II (Pres & MS_Obs)
        ppv_res: dict[str, float] = {}
        ratios = ((99, "1to99"), (999, "1to999")) if include_999 else ((99, "1to99"),)
        for cls_k in ("I", "II"):
            alleles_k = list(ppv_suite.get(f"class_{cls_k}_alleles") or [])
            pos_list_k = list((ppv_suite.get("positives") or {}).get(cls_k) or [])
            dec_pool_k = list((ppv_suite.get("decoy_pools") or {}).get(cls_k) or [])
            mhc_by_al: dict[str, MHCInput] = {}
            for al in alleles_k:
                m_i = _mhc_from_cat(cls_k, al)
                if m_i is not None:
                    mhc_by_al[al] = m_i
            valid_pos = [
                r
                for r in pos_list_k
                if r["allele"] in mhc_by_al and len(str(r.get("peptide", ""))) >= 5
            ]
            pos_obs = [
                Observation(
                    observation_id=f"p:{cls_k}:{j}",
                    source="val",
                    endpoint="elution_observation",
                    peptide=r["peptide"],
                    mhc=(mhc_by_al[r["allele"]],),
                    context=Context(source_n=r.get("source_n"), source_c=r.get("source_c")),
                    split="validation",
                )
                for j, r in enumerate(valid_pos)
            ]
            pos_sc = (
                _score_batches(pos_obs) if pos_obs else {"pres": np.array([]), "ms": np.array([])}
            )
            pos_by_a = {
                al: [j for j, r in enumerate(valid_pos) if r["allele"] == al] for al in alleles_k
            }
            for mult, ratio_key in ratios:
                pres_ppvs, ms_ppvs = [], []
                for al_name in alleles_k:
                    m_obj = mhc_by_al.get(al_name)
                    p_idxs = pos_by_a.get(al_name) or []
                    n_pos = len(p_idxs)
                    if m_obj is None or n_pos <= 0:
                        continue
                    n_dec = min(len(dec_pool_k), n_pos * mult)
                    dec_obs = [
                        Observation(
                            observation_id=f"d:{ratio_key}:{al_name}:{j}",
                            source="val",
                            endpoint="elution_observation",
                            peptide=dec_pool_k[j]["peptide"],
                            mhc=(m_obj,),
                            context=Context(
                                source_n=dec_pool_k[j].get("source_n"),
                                source_c=dec_pool_k[j].get("source_c"),
                            ),
                            split="validation",
                        )
                        for j in range(n_dec)
                        if len(str(dec_pool_k[j].get("peptide", ""))) >= 5
                    ]
                    if not dec_obs:
                        continue
                    dec_sc = _score_batches(dec_obs)
                    labels = np.concatenate(
                        [np.ones(n_pos, dtype=np.float64), np.zeros(len(dec_obs), dtype=np.float64)]
                    )
                    for mode_k, arr_out in (("pres", pres_ppvs), ("ms", ms_ppvs)):
                        scores = np.concatenate([pos_sc[mode_k][p_idxs], dec_sc[mode_k]])
                        top_idx = np.argsort(-scores)[:n_pos]
                        arr_out.append(float(labels[top_idx].mean()))
                ppv_res[f"ppv_{ratio_key}_{cls_k}_pres"] = (
                    float(np.mean(pres_ppvs)) if pres_ppvs else 0.0
                )
                ppv_res[f"ppv_{ratio_key}_{cls_k}_ms"] = float(np.mean(ms_ppvs)) if ms_ppvs else 0.0

        # 4. T-cell AUROC (pooled CD8/CD4 + pure assay families: multimer, soluble, act, cyto)
        tc_valid = [r for r in tc_val if r.value is not None and r.mhc and len(r.peptide) >= 5]
        sc_tc = _score_batches(tc_valid) if tc_valid else {"mm": np.array([]), "fn": np.array([])}
        tc_track_sc = np.array(
            [
                sc_tc["mm"][i]
                if (
                    r.tcell_track is not None
                    and getattr(r.tcell_track, "family", "") == "pmhc_multimer"
                )
                else sc_tc["fn"][i]
                for i, r in enumerate(tc_valid)
            ],
            dtype=np.float64,
        )
        iso_tc = (
            compute_isolated_tcell_metrics(tc_valid, sc_tc["mm"], tc_track_sc) if tc_valid else {}
        )
        cd8_idx = [i for i, r in enumerate(tc_valid) if r.mhc[0].mhc_class == "I"]
        cd4_idx = [i for i, r in enumerate(tc_valid) if r.mhc[0].mhc_class == "II"]
        cd8_auc = (
            float(
                roc_auc_score([int(tc_valid[i].value or 0) for i in cd8_idx], tc_track_sc[cd8_idx])
            )
            if cd8_idx
            else 0.0
        )
        cd4_auc = (
            float(
                roc_auc_score([int(tc_valid[i].value or 0) for i in cd4_idx], tc_track_sc[cd4_idx])
            )
            if cd4_idx
            else 0.0
        )

        def _tc_fam(key: str) -> float | None:
            ent = iso_tc.get(key)
            if not ent or ent.get("track_auroc") is None:
                return None
            return round(float(ent["track_auroc"]), 4)

        # 5. GrooveGeometry audit (Class I vs Class II learned openness & stretch/bulge stiffness)
        gg_audit: dict[str, dict[str, float]] = {}
        for cls_k, al_list in (
            ("I", ("HLA-A*02:01", "HLA-B*07:02", "HLA-A*11:01")),
            ("II", ("HLA-DRB1*01:01", "HLA-DRB1*04:01")),
        ):
            for al in al_list:
                m_obj = _mhc_from_cat(cls_k, al)
                if m_obj is None:
                    continue
                ep, _ = model._encode_all([m_obj.groove1, m_obj.groove2])
                gp = model.groove_physics.geometry.predict_allele_params(
                    ep[m_obj.groove1].unsqueeze(0), ep[m_obj.groove2].unsqueeze(0)
                )
                gg_audit[al] = {k: round(float(v.item()), 4) for k, v in gp.items()}

        rec = {
            "step": step_num,
            "eval_sec": round(time.monotonic() - t_ev, 1),
            "ic50_i": round(ic50_i_sp, 4),
            "ic50_i_radio": ic50_i_radio,
            "ic50_i_fluor": ic50_i_fluor,
            "ic50_ii": round(ic50_ii_sp, 4),
            "ic50_ii_radio": ic50_ii_radio,
            "ic50_ii_fluor": ic50_ii_fluor,
            "hl_rho": round(hl_sp, 4),
            "hl_clean74_rho": hl_clean_rho,
            "hl_clean74_pr": hl_clean_pr,
            "cd8_auc": round(cd8_auc, 4),
            "cd8_multimer_auc": _tc_fam("I__pmhc_multimer"),
            "cd8_soluble_auc": _tc_fam("I__soluble_factor_release"),
            "cd8_act_auc": _tc_fam("I__activation_or_proliferation"),
            "cd8_cyto_auc": _tc_fam("I__cytotoxicity"),
            "cd4_auc": round(cd4_auc, 4),
            "cd4_multimer_auc": _tc_fam("II__pmhc_multimer"),
            "cd4_soluble_auc": _tc_fam("II__soluble_factor_release"),
            "cd4_act_auc": _tc_fam("II__activation_or_proliferation"),
            **{k: round(v, 4) for k, v in ppv_res.items()},
            "isolated_binding": iso_bind,
            "isolated_half_life": iso_hl,
            "isolated_tcell": iso_tc,
            "groove_geometry": gg_audit,
        }
        print(
            f"[v6-val] step={step_num:4d} ({rec['eval_sec']}s) | "
            f"1:99 I={rec['ppv_1to99_I_pres']:.4f} (MS={rec['ppv_1to99_I_ms']:.4f}) | "
            f"II={rec['ppv_1to99_II_pres']:.4f} (MS={rec['ppv_1to99_II_ms']:.4f}) | "
            f"IC50 I={rec['ic50_i']:.4f} II={rec['ic50_ii']:.4f} | "
            f"HL74={rec['hl_clean74_rho']:.4f} | "
            f"CD8={rec['cd8_auc']:.4f} (MM={rec['cd8_multimer_auc']}) "
            f"CD4={rec['cd4_auc']:.4f} (MM={rec['cd4_multimer_auc']})",
            flush=True,
        )
        return rec

    v6_cfg = PrestoV6Config(
        d_model=arch_dims["d_model"],
        n_layers=arch_dims["n_layers"],
        n_heads=arch_dims["n_heads"],
        d_ff=arch_dims["d_ff"],
        pocket_rank=arch_dims["pocket_rank"],
        pocket_hidden=arch_dims["pocket_hidden"],
    )
    model = PrestoV6(v6_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    start_step = 0
    if resume_from:
        ckpt_file = (
            Path(resume_from)
            if Path(resume_from).is_file()
            else _fetch(resume_from, f"resume/{Path(resume_from).name}")
        )
        ckpt_obj = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
        start_step = int(ckpt_obj.get("step", 0))
        print(f"[v6] Resumed from {resume_from} at step={start_step}", flush=True)
    print(
        f"[v6] Built PrestoV6 preset={size_preset} "
        f"({n_params:,} params across 6 zero-sidecar modules)",
        flush=True,
    )

    opt = torch.optim.AdamW(build_v6_param_groups(model, lr=lr, weight_decay=1e-2))
    famo = FAMOBalancer(
        prior_weights={"elution": 0.48, "affinity": 0.28, "stability": 0.14, "tcell": 0.10},
        lr=0.10,
        gamma=0.005,
        min_weight=0.08,
        max_weight=0.62,
    )
    # VRAM- and width-aware microbatch cap so S/M/L/XL all fit cleanly across L4/A100/H100
    width_scale = (256.0 / float(max(128, v6_cfg.d_model))) ** 1.5
    base_cap = 1024 if vram_gb >= 70.0 else (768 if vram_gb >= 35.0 else 512)
    micro_cap = max(64, int(round(base_cap * width_scale / 32.0)) * 32)
    telem_path = out_dir / "telemetry.jsonl"
    val_path = out_dir / "val_trajectory.jsonl"
    val_hist: list[dict[str, Any]] = []

    t_train = time.monotonic()
    for step in range(start_step + 1, steps + 1):
        # Cosine LR schedule with linear warmup, preserving per-group scalar/pocket multipliers
        if step <= warmup_steps:
            cur_lr = lr * float(step) / float(max(1, warmup_steps))
        else:
            prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        # Balanced Class I / Class II multi-modality real batch + unified 5..40 OTF decoys
        n_elut_i = max(1, int(round(batch_size * 0.22)))
        n_elut_ii = max(1, int(round(batch_size * 0.20)))
        n_aff_i = max(1, int(round(batch_size * 0.16)))
        n_aff_ii = max(1, int(round(batch_size * 0.14)))
        n_stab = max(1, int(round(batch_size * 0.08)))
        n_tc_i = max(1, int(round(batch_size * 0.07)))
        n_tc_ii = max(1, int(round(batch_size * 0.07)))
        n_bulk = max(
            1, batch_size - n_elut_i - n_elut_ii - n_aff_i - n_aff_ii - n_stab - n_tc_i - n_tc_ii
        )
        raw_batch = (
            rng.sample(elut_i, min(n_elut_i, len(elut_i)))
            + rng.sample(elut_ii, min(n_elut_ii, len(elut_ii)))
            + rng.sample(aff_i, min(n_aff_i, len(aff_i)))
            + rng.sample(aff_ii, min(n_aff_ii, len(aff_ii)))
            + rng.sample(stab_rows, min(n_stab, len(stab_rows)))
            + rng.sample(tcell_i, min(n_tc_i, len(tcell_i)))
            + rng.sample(tcell_ii, min(n_tc_ii, len(tcell_ii)))
            + rng.sample(bulk_rows, min(n_bulk, len(bulk_rows)))
        )
        batch = otf.augment_batch(raw_batch, rng, step=step, total_steps=steps)

        # Warm up focal gamma: 0.0 for first 30% so decoys collapse cleanly, then 1.5 for hard tail
        focal_g = 0.0 if step < int(0.30 * steps) else 1.5
        t_s = time.monotonic()
        metrics = train_step_v6(
            model,
            opt,
            batch,
            neg_focal_gamma=focal_g,
            elution_listwise_weight=0.25,
            quant_pairwise_weight=0.35,
            docking_loss_weight=0.25,
            micro_batch_max_rows=micro_cap,
            use_bf16=torch.cuda.is_available(),
            famo_balancer=famo,
        )
        dt_s = time.monotonic() - t_s

        if step == 1 or step % 25 == 0 or step == steps:
            vram_pk = (
                torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
            )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t_rec = {
                "step": step,
                "lr": round(cur_lr, 7),
                "s_per_step": round(dt_s, 2),
                "batch_rows": len(batch),
                "vram_gb": round(vram_pk, 2),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
            with telem_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(t_rec) + "\n")
            if step in (1, 10, 25) or step % 100 == 0 or step == steps:
                print(
                    f"[v6] step={step:4d}/{steps} loss={metrics['loss_total']:.4f} "
                    f"elut={metrics.get('loss_elution', 0.0):.4f} "
                    f"aff={metrics.get('loss_affinity', 0.0):.4f} "
                    f"stab={metrics.get('loss_stability', 0.0):.4f} "
                    f"tc={metrics.get('loss_tcell', 0.0):.4f} "
                    f"dock={metrics.get('loss_docking', 0.0):.4f} "
                    f"s/step={dt_s:.2f} rows={len(batch)} vram={vram_pk:.1f}GB",
                    flush=True,
                )

        if step % eval_every_steps == 0 or step == steps:
            v_rec = _eval_v6(model, step, include_999=(step % 2000 == 0 or step == steps))
            v_rec["run_name"] = run_name
            v_rec["size_preset"] = size_preset
            v_rec["params"] = n_params
            v_rec["backend"] = backend
            v_rec["observed_gpu"] = gpu_name
            val_hist.append(v_rec)
            with val_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(v_rec) + "\n")
            ckpt_p = out_dir / "last.pt"
            torch.save(
                {
                    "step": step,
                    "size_preset": size_preset,
                    "model_config": asdict(v6_cfg),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_p,
            )
            _sync([telem_path, val_path, ckpt_p])

    summary = {
        "run_name": run_name,
        "backend": backend,
        "requested_gpu": REQUESTED_GPU,
        "observed_gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "size_preset": size_preset,
        "model_config": arch_dims,
        "params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "micro_cap": micro_cap,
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
    run_name: str = "V6_unified_6mod_scratch",
    size_preset: str = "M_5.3M",
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
    local_data_dir: str = "",
    sync_volume: bool = True,
    resume_from: str = "",
) -> None:
    res = run_presto_v6.remote(
        run_name=run_name,
        size_preset=size_preset,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        warmup_steps=warmup_steps,
        eval_every_steps=eval_every_steps,
        seed=seed,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        pocket_rank=pocket_rank,
        pocket_hidden=pocket_hidden,
        local_data_dir=local_data_dir,
        sync_volume=sync_volume,
        resume_from=resume_from,
    )
    print(json.dumps(res, indent=2))
