"""Presto v6 From-Scratch Colab Training & Full Held-Out Validation Runner.

Trains the 6-module, zero-sidecar ``PrestoV6`` (5.29M params) from scratch on Google Colab
(A100 or L4, zero Modal GPU spend) across the full multi-modality Hitlist + NetMHCstabpan
corpus with ONE shared class-agnostic ``5..40`` OTF decoy pool, FAMO, In-Bag Listwise
InfoNCE, scoped pairwise ranking, and live sequence-conditioned ``ReceptorDockingModule``
supervision — evaluated apples-to-apples on our exact held-out 1:99 / 1:999 PPV, IC50 I/II,
Clean HL74, CD8/CD4 T-cell, and continuous GrooveGeometry benchmarks.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

from runplz import App, ColabConfig, Image

EXP_NAME = "2026-12-12_presto-v6-unified-causal-dag"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
KONFIXED_VOL_DIR = "2026-12-07_hitlist281-konfixed-binding"
QUANT_APC_V2_VOL_DIR = "2026-12-10_hitlist2109-quant-and-mech"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"

REQUESTED_GPU = os.environ.get("PRESTO_COLAB_GPU", "L4")
_MIN_VRAM_GB = 38 if "A100" in REQUESTED_GPU.upper() else 20
_COLAB_HIGH_MEM = "A100" not in REQUESTED_GPU.upper()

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
    min_memory=12,
    timeout=36000,
    env=_BASE_ENV,
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 25},
)
def run_presto_v6(
    run_name: str = "V6_unified_6mod_scratch",
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    import modal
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
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.train_v6 import train_step_v6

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
    print(
        f"[v6] Starting {run_name} steps={steps} bs={batch_size} lr={lr} "
        f"gpu={gpu_name} ({vram_gb:.2f} GB)",
        flush=True,
    )

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto_v6_stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/tmp/presto_v6_out") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_out_prefix = f"{EXP_NAME}/{run_name}"

    def _fetch(rel: str, dst_rel: str | None = None) -> Path:
        dst = stage / (dst_rel or rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size > 0:
            return dst
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("wb") as fh:
            for chunk in vol.read_file(rel):
                fh.write(chunk)
        tmp.replace(dst)
        return dst

    def _sync(files: list[Path]) -> None:
        valid = [p for p in files if p.is_file() and p.stat().st_size > 0]
        if not valid:
            return
        with vol.batch_upload(force=True) as batch:
            for p in valid:
                batch.put_file(str(p), f"{vol_out_prefix}/{p.name}")

    t0 = time.monotonic()
    stage_jobs = [
        (f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet", None),
        (f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz", None),
        (
            f"{KONFIXED_VOL_DIR}/binding_and_stability_cls1.parquet",
            f"{CORPUS_VOL_DIR}/bind1.parquet",
        ),
        (
            f"{KONFIXED_VOL_DIR}/binding_and_stability_cls2.parquet",
            f"{CORPUS_VOL_DIR}/bind2.parquet",
        ),
        (f"{CORPUS_VOL_DIR}/elution_ms_positives_cls1.parquet", None),
        (f"{CORPUS_VOL_DIR}/elution_ms_positives_cls2.parquet", None),
        (f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls1.parquet", None),
        (f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls2.parquet", None),
        (f"{QUANT_APC_V2_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet", None),
        (f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
        (f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
        (f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
        (f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x: _fetch(x[0], x[1]), stage_jobs))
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
    elut_i = _load_pool(
        stage / CORPUS_VOL_DIR / "elution_ms_positives_cls1.parquet", max_rows=250_000
    )
    elut_ii = _load_pool(
        stage / CORPUS_VOL_DIR / "elution_ms_positives_cls2.parquet", max_rows=200_000
    )
    bind_i = _load_pool(stage / CORPUS_VOL_DIR / "bind1.parquet")
    bind_ii = _load_pool(stage / CORPUS_VOL_DIR / "bind2.parquet")
    tcell_i = _load_pool(stage / CORPUS_VOL_DIR / "tcell_and_tcr_cls1.parquet", curate_tc=True)
    tcell_ii = _load_pool(stage / CORPUS_VOL_DIR / "tcell_and_tcr_cls2.parquet", curate_tc=True)
    bulk_rows = _load_pool(
        stage / QUANT_APC_V2_VOL_DIR / "bulk_proteomics_4enzyme_v1.parquet", max_rows=100_000
    )

    stab_rows = [
        r for r in (bind_i + bind_ii) if r.endpoint in ("half_life", "koff", "kon", "tm", "td50")
    ]
    aff_rows = [
        r
        for r in (bind_i + bind_ii)
        if r.endpoint not in ("half_life", "koff", "kon", "tm", "td50")
    ]
    tcell_rows = tcell_i + tcell_ii
    print(
        f"[v6] Loaded pools in {time.monotonic() - t_load:.1f}s: "
        f"elut_I={len(elut_i):,} elut_II={len(elut_ii):,} aff={len(aff_rows):,} "
        f"stab={len(stab_rows):,} tcell={len(tcell_rows):,} bulk={len(bulk_rows):,}",
        flush=True,
    )

    # ONE shared class-agnostic 5..40 OTF decoy sampler (zero per-class length splitting!)
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=stage / CORPUS_VOL_DIR / "host_protein_sequences.parquet",
        excluded_il_keys_path=stage / CORPUS_VOL_DIR / "excluded_ms_and_protected_il_keys.txt.gz",
        k_uniform=8,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=0.35,
        k_uniform_final=4,
        decoy_loss_weight=0.50,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.35,
        apply_to_all_elution_positives=True,
    )

    # Load held-out validation suites (identical to v5.x apples-to-apples!)
    aff_val = read_observations_parquet(stage / VAL_PARQUET_VOL_DIR / "affinity-validation.parquet")
    hl_val = read_observations_parquet(
        stage / VAL_PARQUET_VOL_DIR / "purified-half_life-validation.parquet"
    )
    tc_val = [
        curate_tcell_observation(r)
        for r in read_observations_parquet(stage / VAL_PARQUET_VOL_DIR / "tcell-val.parquet")
    ]
    allele_cat = json.loads((stage / PPV_EXP_NAME / "inputs/allele_catalog.json").read_text())
    with gzip.open(stage / PPV_EXP_NAME / "inputs/part_b_proteome_decoy_suite.json.gz", "rt") as fh:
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
            pres_l, ms_l, kd_l, hl_l, mm_l, fn_l = [], [], [], [], [], []
            for i in range(0, len(obs_list), chunk):
                sub = obs_list[i : i + chunk]
                b = model.forward_batch(sub, compute_receptors=False)
                pres_l.append(b["row_log_n_surface"].float().cpu().numpy())
                ms_l.append(b["q4"]["ms_observation"].float().cpu().numpy())
                q0_p = b["q0_pairs"]
                q5_c = b["q5_cands"]
                rb = b["row_best_cand"]
                cp = b["cand_pair_ids"]
                kd_arr = np.array(
                    [
                        float(q0_p["binding_assays"]["ic50"][cp[bc]].item()) if bc >= 0 else 0.0
                        for bc in rb
                    ]
                )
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
                kd_l.append(kd_arr)
                hl_l.append(hl_arr)
                mm_l.append(mm_arr)
                fn_l.append(fn_arr)
            return {
                "pres": np.concatenate(pres_l) if pres_l else np.array([]),
                "ms": np.concatenate(ms_l) if ms_l else np.array([]),
                "ic50": np.concatenate(kd_l) if kd_l else np.array([]),
                "hl": np.concatenate(hl_l) if hl_l else np.array([]),
                "mm": np.concatenate(mm_l) if mm_l else np.array([]),
                "fn": np.concatenate(fn_l) if fn_l else np.array([]),
            }

        # 1. Exact IC50 I & II Spearman
        ic_i = [
            r
            for r in aff_val
            if r.endpoint == "ic50"
            and r.qualifier == "="
            and r.mhc
            and r.mhc[0].mhc_class == "I"
            and len(r.peptide) >= 5
        ]
        ic_ii = [
            r
            for r in aff_val
            if r.endpoint == "ic50"
            and r.qualifier == "="
            and r.mhc
            and r.mhc[0].mhc_class == "II"
            and len(r.peptide) >= 5
        ]
        s_i = _score_batches(ic_i)["ic50"]
        s_ii = _score_batches(ic_ii)["ic50"]
        ic50_i_sp = (
            float(spearmanr([math.log10(max(float(r.value), 1e-6)) for r in ic_i], s_i).statistic)
            if ic_i
            else 0.0
        )
        ic50_ii_sp = (
            float(spearmanr([math.log10(max(float(r.value), 1e-6)) for r in ic_ii], s_ii).statistic)
            if ic_ii
            else 0.0
        )

        # 2. Half-life Spearman
        hl_ex = [r for r in hl_val if r.qualifier == "=" and r.mhc and len(r.peptide) >= 5]
        s_hl = _score_batches(hl_ex)["hl"]
        hl_sp = (
            float(spearmanr([math.log10(max(float(r.value), 1e-6)) for r in hl_ex], s_hl).statistic)
            if hl_ex
            else 0.0
        )

        # 3. 1:99 (and optional 1:999) PPV for Class I & II (both Pres and MS_Obs)
        ppv_res: dict[str, float] = {}
        for ratio_key in ("1to99", "1to999") if include_999 else ("1to99",):
            suite_r = ppv_suite.get(ratio_key) or {}
            for cls_k in ("I", "II"):
                per_al = suite_r.get(cls_k) or {}
                pres_ppvs, ms_ppvs = [], []
                for al_name, items in per_al.items():
                    m_obj = _mhc_from_cat(cls_k, al_name)
                    if m_obj is None:
                        continue
                    obs_al = [
                        Observation(
                            observation_id=f"{ratio_key}:{al_name}:{j}",
                            source="val",
                            endpoint="elution_observation",
                            peptide=it["peptide"],
                            mhc=(m_obj,),
                            context=Context(
                                source_n=it.get("source_n"),
                                source_c=it.get("source_c"),
                            ),
                            split="validation",
                        )
                        for j, it in enumerate(items)
                        if len(str(it.get("peptide", ""))) >= 5
                    ]
                    labels = np.array(
                        [int(it["label"]) for it in items if len(str(it.get("peptide", ""))) >= 5]
                    )
                    n_pos = int(labels.sum())
                    if n_pos <= 0:
                        continue
                    sc = _score_batches(obs_al)
                    for mode_k, arr_out in (("pres", pres_ppvs), ("ms", ms_ppvs)):
                        top_idx = np.argsort(-sc[mode_k])[:n_pos]
                        arr_out.append(float(labels[top_idx].mean()))
                ppv_res[f"ppv_{ratio_key}_{cls_k}_pres"] = (
                    float(np.mean(pres_ppvs)) if pres_ppvs else 0.0
                )
                ppv_res[f"ppv_{ratio_key}_{cls_k}_ms"] = float(np.mean(ms_ppvs)) if ms_ppvs else 0.0

        # 4. T-cell AUROC (CD8+ vs CD4+)
        tc_cd8 = [r for r in tc_val if r.mhc and r.mhc[0].mhc_class == "I" and len(r.peptide) >= 5]
        tc_cd4 = [r for r in tc_val if r.mhc and r.mhc[0].mhc_class == "II" and len(r.peptide) >= 5]
        sc_8 = _score_batches(tc_cd8)
        sc_4 = _score_batches(tc_cd4)
        cd8_auc = (
            float(roc_auc_score([int(r.value) for r in tc_cd8], sc_8["fn"])) if tc_cd8 else 0.0
        )
        cd4_auc = (
            float(roc_auc_score([int(r.value) for r in tc_cd4], sc_4["fn"])) if tc_cd4 else 0.0
        )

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
            "ic50_ii": round(ic50_ii_sp, 4),
            "hl_rho": round(hl_sp, 4),
            "cd8_auc": round(cd8_auc, 4),
            "cd4_auc": round(cd4_auc, 4),
            **{k: round(v, 4) for k, v in ppv_res.items()},
            "groove_geometry": gg_audit,
        }
        print(
            f"[v6-val] step={step_num:4d} ({rec['eval_sec']}s) | "
            f"1:99 I={rec['ppv_1to99_I_pres']:.4f} (MS={rec['ppv_1to99_I_ms']:.4f}) | "
            f"II={rec['ppv_1to99_II_pres']:.4f} (MS={rec['ppv_1to99_II_ms']:.4f}) | "
            f"IC50 I={rec['ic50_i']:.4f} II={rec['ic50_ii']:.4f} | "
            f"HL={rec['hl_rho']:.4f} | CD8={rec['cd8_auc']:.4f} CD4={rec['cd4_auc']:.4f}",
            flush=True,
        )
        return rec

    model = PrestoV6(PrestoV6Config()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v6] Built PrestoV6 ({n_params:,} params across 6 zero-sidecar modules)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    famo = FAMOBalancer(
        prior_weights={"elution": 0.50, "affinity": 0.25, "stability": 0.15, "tcell": 0.10},
        lr=0.10,
        gamma=0.005,
        min_weight=0.08,
        max_weight=0.62,
    )
    micro_cap = 512 if vram_gb >= 35.0 else 256
    telem_path = out_dir / "telemetry.jsonl"
    val_path = out_dir / "val_trajectory.jsonl"
    val_hist: list[dict[str, Any]] = []

    t_train = time.monotonic()
    for step in range(1, steps + 1):
        # Cosine LR schedule with linear warmup
        if step <= warmup_steps:
            cur_lr = lr * float(step) / float(max(1, warmup_steps))
        else:
            prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Balanced multi-modality real batch + unified 5..40 OTF decoys
        n_elut_i = max(1, batch_size // 4)
        n_elut_ii = max(1, batch_size // 5)
        n_aff = max(1, batch_size // 4)
        n_stab = max(1, batch_size // 10)
        n_tc = max(1, batch_size // 10)
        n_bulk = max(1, batch_size - n_elut_i - n_elut_ii - n_aff - n_stab - n_tc)
        raw_batch = (
            rng.sample(elut_i, n_elut_i)
            + rng.sample(elut_ii, n_elut_ii)
            + rng.sample(aff_rows, n_aff)
            + rng.sample(stab_rows, n_stab)
            + rng.sample(tcell_rows, n_tc)
            + rng.sample(bulk_rows, n_bulk)
        )
        batch = otf.augment_batch(raw_batch, rng, step=step, total_steps=steps)

        t_s = time.monotonic()
        metrics = train_step_v6(
            model,
            opt,
            batch,
            neg_focal_gamma=2.5,
            elution_listwise_weight=0.08,
            quant_pairwise_weight=0.25,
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
            v_rec = _eval_v6(model, step, include_999=(step == steps))
            val_hist.append(v_rec)
            with val_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(v_rec) + "\n")
            ckpt_p = out_dir / "last.pt"
            torch.save({"step": step, "model_state_dict": model.state_dict()}, ckpt_p)
            _sync([telem_path, val_path, ckpt_p])

    summary = {
        "run_name": run_name,
        "gpu": gpu_name,
        "params": n_params,
        "steps": steps,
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
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
) -> None:
    res = run_presto_v6.remote(
        run_name=run_name,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        warmup_steps=warmup_steps,
        eval_every_steps=eval_every_steps,
        seed=seed,
    )
    print(json.dumps(res, indent=2))
