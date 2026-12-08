"""Full held-out validation evaluator for all 4 saved Presto v4.10 checkpoints (C1..C4).

Evaluates C1 (`last.pt`, step 3500), C2 (`resume.pt`, step 3000), C3 (`resume.pt`, step 2500),
and C4 (`resume.pt`, step 3000) sequentially on one H100! in ~4 minutes total, producing full
1:99 + 1:999 PPV, exact IC50 I/II, half_life, APC/Expanded/RM cohorts, CD8+/CD4+ T-cell
(Recog + Track), 9/9 biological-prior KO/IFNG/HLA-DM probes, and compressed `.npz` score dumps
for ensembling (`test_accessed = False`).
"""

from __future__ import annotations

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
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"
REQUESTED_GPU = os.environ.get("PRESTO_MODAL_GPU", "H100!")

SAVED_ARMS: tuple[tuple[str, str, int], ...] = (
    ("C1_ctrl_bioanchor_fromB4", "last.pt", 3500),
    ("C2_hnm40_k4_fromB4", "resume.pt", 3000),
    ("C3_hnm48_k6_fromB2", "resume.pt", 2500),
    ("C4_hnm40_k4_mono186_fromB3", "resume.pt", 3000),
)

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


app = App("presto-v410-eval-saved", modal_config=_make_modal_config())


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=32,
    timeout=3600,
    env={
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PRESTO_MODAL_VOLUME": VOLUME_NAME,
    },
    volumes={"/volume": VOLUME_NAME, "/out": "presto-runplz-out"},
)
def eval_all_saved(only_arm: str = "") -> dict[str, Any]:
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
    from presto.evaluation.ko_motif_probes import run_ko_motif_probes
    from presto.inference.modular import ModularPredictor
    from presto.training.modular import load_checkpoint

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_mem_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[v410-eval] GPU={gpu_name} ({gpu_mem_gb} GB) | device={device}", flush=True)

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto-v410-eval-stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_root = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto-out")) / EXP_NAME / "eval_saved"
    out_root.mkdir(parents=True, exist_ok=True)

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

    thymic_p = _fetch(f"{CORPUS_VOL_DIR}/human_thymic_index_v1.npz")
    os.environ["PRESTO_THYMIC_INDEX_PATH"] = str(thymic_p.resolve())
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

    part_b_pos_obs: dict[str, list[Observation]] = {}
    part_b_pos_by_a: dict[str, dict[str, list[int]]] = {}
    for cls_k in ("I", "II"):
        alleles_k = part_b[f"class_{cls_k}_alleles"]
        pos_list_k = part_b["positives"][cls_k]
        part_b_pos_by_a[cls_k] = {
            a: [i for i, r in enumerate(pos_list_k) if r["allele"] == a] for a in alleles_k
        }
        part_b_pos_obs[cls_k] = [
            _neutral_row(f"p:{cls_k}:{i}", r, mhc_map[cls_k][r["allele"]])
            for i, r in enumerate(pos_list_k)
        ]

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
    )

    all_results: dict[str, Any] = {}
    selected_arms = tuple(a for a in SAVED_ARMS if not only_arm or a[0] == only_arm)
    for arm_name, ckpt_fname, expected_step in selected_arms:
        t_arm = time.monotonic()
        ckpt_rel = f"{EXP_NAME}/fits/{arm_name}/{ckpt_fname}"
        ckpt_local = _fetch(ckpt_rel)
        raw_payload = torch.load(ckpt_local, map_location="cpu", weights_only=True)
        # Reconcile pre-fix exposed_features from biological_prior_anchor_loss (audited explicitly)
        missing_exposed: dict[str, list[int]] = {}
        tf = raw_payload.get("trained_features")
        ef = raw_payload.get("exposed_features")
        if isinstance(tf, dict) and isinstance(ef, dict):
            for k, t_idx in tf.items():
                e_set = set(ef.get(k, []))
                diff = sorted(set(t_idx) - e_set)
                if diff:
                    missing_exposed[k] = diff
                    ef[k] = sorted(e_set | set(t_idx))
        patched_ckpt = stage / f"{arm_name}_patched.pt"
        torch.save(raw_payload, patched_ckpt)
        model, scales, payload = load_checkpoint(patched_ckpt, device=device)
        model.eval()
        actual_step = int(
            (payload.get("state") or {}).get("steps")
            or payload.get("step")
            or expected_step
        )
        cfg_d = model.config.to_dict()
        print(
            f"[v410-eval] Loaded {arm_name}/{ckpt_fname} step={actual_step} "
            f"(patched_missing_exposed={missing_exposed})",
            flush=True,
        )

        def _project_obs(item: dict, final_cfg_d=cfg_d) -> Observation:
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

        aff_obs = [_project_obs(r) for r in aff_raw]
        hl_obs = [_project_obs(r) for r in hl_raw]
        tc_obs = [_project_obs(r) for r in tc_raw]
        cohort_obs = {cn: [_project_obs(r) for r in cr] for cn, cr in cohort_raw.items()}

        def _score_elut(obs_list: list[Observation], bs: int = 512) -> np.ndarray:
            arr = np.empty((len(obs_list), 4), dtype=np.float32)
            model._fast_train_diagnostics = False
            with torch.inference_mode(), amp_ctx:
                for st in range(0, len(obs_list), bs):
                    preds = model(obs_list[st : st + bs])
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
            model._fast_train_diagnostics = True
            with torch.inference_mode(), amp_ctx:
                for st in range(0, len(obs_list), bs):
                    preds = model(obs_list[st : st + bs])
                    for j, pr in enumerate(preds):
                        arr[st + j] = float(pr.value)
            return arr

        arrays: dict[str, np.ndarray] = {}
        metrics: dict[str, Any] = {}

        # 1. Affinity
        raw_aff = _score_scalar(aff_obs)
        phys_aff = np.empty_like(raw_aff)
        for i, r in enumerate(aff_raw):
            ep = r["endpoint"]
            sc = scales.get(ep)
            phys_aff[i] = (
                float(raw_aff[i])
                if (endpoint_spec(ep).quantitative or sc is None)
                else float(sc.decode(float(raw_aff[i])))
            )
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
                    y_pred = np.array([min(math.log10(50000.0), float(phys_aff[i])) for i in idxs])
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
                            "balanced_accuracy_500nm": float(balanced_accuracy_score(y_bin, p_bin)),
                            "precision_500nm": float(precision_score(y_bin, p_bin, zero_division=0)),
                            "recall_500nm": float(recall_score(y_bin, p_bin, zero_division=0)),
                            "f1_500nm": float(f1_score(y_bin, p_bin, zero_division=0)),
                        }
                    )
                aff_metrics[f"{subset}_cls{cls_k}"] = entry
        metrics["affinity"] = aff_metrics

        # 2. Half-life
        raw_hl = _score_scalar(hl_obs)
        sc_hl = scales.get("half_life")
        phys_hl = np.array(
            [float(sc_hl.decode(float(v))) if sc_hl is not None else float(v) for v in raw_hl],
            dtype=np.float32,
        )
        arrays["hl_phys"] = phys_hl
        hl_idxs = [
            i
            for i, r in enumerate(hl_raw)
            if r.get("value") is not None and float(r["value"]) > 0 and r.get("qualifier") == "="
        ]
        y_hl = np.array([math.log10(float(hl_raw[i]["value"])) for i in hl_idxs])
        p_hl = np.array([float(phys_hl[i]) for i in hl_idxs])
        metrics["half_life_clsI"] = {
            "n": len(hl_idxs),
            "spearman": float(spearmanr(y_hl, p_hl).statistic),
            "pearson": float(pearsonr(y_hl, p_hl).statistic),
            "rmse_log10_min": float(np.sqrt(np.mean((y_hl - p_hl) ** 2))),
        }

        # 3. Cohorts
        cohort_metrics: dict[str, Any] = {}
        for cname in ("apc", "expanded", "rank-matched"):
            crows = cohort_raw[cname]
            arr = _score_elut(cohort_obs[cname])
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

        # 4. Part B 1:99 and 1:999 PPV
        ppv_metrics: dict[str, Any] = {}
        for cls_k in ("I", "II"):
            alleles_k = part_b[f"class_{cls_k}_alleles"]
            dec_pool_k = part_b["decoy_pools"][cls_k]
            pos_by_a = part_b_pos_by_a[cls_k]
            pos_arr = _score_elut(part_b_pos_obs[cls_k])
            arrays[f"pos_{cls_k}"] = pos_arr
            per_99: dict[str, dict[str, float]] = {}
            per_999: dict[str, dict[str, float]] = {}
            for a in alleles_k:
                p_idx = pos_by_a[a]
                n_pos = len(p_idx)
                dec_obs = [
                    _neutral_row(f"d:{cls_k}:{a}:{j}", dec_pool_k[j], mhc_map[cls_k][a])
                    for j in range(n_pos * 999)
                ]
                dec_arr = _score_elut(dec_obs)
                arrays[f"dec__{cls_k}||{a}"] = dec_arr
                p_sub = pos_arr[p_idx]
                for n_d, target_dict in ((n_pos * 99, per_99), (n_pos * 999, per_999)):
                    d_sub = dec_arr[:n_d]
                    al_res: dict[str, float] = {}
                    for col_i, col_name in ((0, "ms_obs"), (1, "pres"), (2, "aff")):
                        scores = np.concatenate([p_sub[:, col_i], d_sub[:, col_i]])
                        order = np.argsort(-scores, kind="mergesort")
                        al_res[col_name] = float(np.mean(order[:n_pos] < n_pos))
                    target_dict[a] = al_res
            ppv_metrics[f"cls{cls_k}_1to99"] = {
                "mean_ms_obs": float(np.mean([v["ms_obs"] for v in per_99.values()])),
                "mean_pres": float(np.mean([v["pres"] for v in per_99.values()])),
                "mean_aff": float(np.mean([v["aff"] for v in per_99.values()])),
                "per_allele": per_99,
            }
            ppv_metrics[f"cls{cls_k}_1to999"] = {
                "mean_ms_obs": float(np.mean([v["ms_obs"] for v in per_999.values()])),
                "mean_pres": float(np.mean([v["pres"] for v in per_999.values()])),
                "mean_aff": float(np.mean([v["aff"] for v in per_999.values()])),
                "per_allele": per_999,
            }
        metrics["part_b_ppv"] = ppv_metrics

        # 5. T-cell + Biological-prior sign probes
        tc_arr = np.empty((len(tc_obs), 2), dtype=np.float32)
        model._fast_train_diagnostics = False
        n_fb = 0
        with torch.inference_mode(), amp_ctx:
            for st in range(0, len(tc_obs), 256):
                preds = model(tc_obs[st : st + 256])
                for j, pr in enumerate(preds):
                    trk_v = float(pr.value)
                    rec_v = float(pr.components.get("tcell_recognition", trk_v))
                    tc_arr[st + j] = (rec_v, trk_v)
                    if (pr.diagnostics.get("tcell_measurement") or {}).get(
                        "unknown_track_fallback"
                    ):
                        n_fb += 1
        arrays["tcell_scores"] = tc_arr
        tc_metrics: dict[str, Any] = {"n_unknown_track_fallback": n_fb}
        for cls_k in ("I", "II"):
            idxs = [
                i
                for i, r in enumerate(tc_raw)
                if r.get("value") is not None
                and ((r.get("mhc") or [{}])[0].get("mhc_class") == cls_k)
            ]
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
            model._fast_train_diagnostics = False
            with torch.inference_mode(), amp_ctx:
                pr = model([obs])[0]
            return float(pr.components.get("elution_presentation", pr.value))

        base_i = _probe("I", "NLVPMVATV", mhc_a2, Context())
        base_ii = _probe("II", "PKYVKQNTLKLAT", mhc_dp, Context())
        priors: dict[str, float] = {
            "dPres_I_B2M_KO": _probe(
                "I", "NLVPMVATV", mhc_a2, Context(components={"B2M": Component("lost")})
            )
            - base_i,
            "dPres_II_B2M_KO": _probe(
                "II", "PKYVKQNTLKLAT", mhc_dp, Context(components={"B2M": Component("lost")})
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
                "II", "PKYVKQNTLKLAT", mhc_dp, Context(components={"CIITA": Component("lost")})
            )
            - base_ii,
            "dPres_II_HLA_DOA_KO": _probe(
                "II", "PKYVKQNTLKLAT", mhc_dp, Context(components={"HLA-DOA": Component("lost")})
            )
            - base_ii,
            "dPres_I_IFNG": _probe(
                "I", "NLVPMVATV", mhc_a2, Context(cytokines={"IFNG": Exposure("present")})
            )
            - base_i,
            "dPres_II_IFNG": _probe(
                "II", "PKYVKQNTLKLAT", mhc_dp, Context(cytokines={"IFNG": Exposure("present")})
            )
            - base_ii,
        }
        if "transduction:HLA-DM" in cfg_d.get("interventions", ()):
            priors["dPres_II_HLADM_transduction"] = (
                _probe(
                    "II",
                    "PKYVKQNTLKLAT",
                    mhc_dp,
                    Context(interventions={"transduction:HLA-DM": ContextAssertion("present")}),
                )
                - base_ii
            )
        metrics["bio_priors"] = {k: round(v, 5) for k, v in priors.items()}
        try:
            ko_res = run_ko_motif_probes(ModularPredictor(model, scales))
            metrics["ko_motif_probes"] = ko_res
        except Exception as exc:
            metrics["ko_motif_probes"] = {"error": str(exc)}

        eval_s = round(time.monotonic() - t_arm, 1)
        arm_res = {
            "exp_name": EXP_NAME,
            "arm_name": arm_name,
            "checkpoint": ckpt_fname,
            "evaluated_step": actual_step,
            "requested_gpu": REQUESTED_GPU,
            "observed_gpu": gpu_name,
            "observed_gpu_mem_gb": gpu_mem_gb,
            "eval_seconds": eval_s,
            "patched_missing_exposed_features": missing_exposed,
            "test_accessed": False,
            "metrics": metrics,
        }
        all_results[arm_name] = arm_res

        vol_fit_dir = Path("/volume") / EXP_NAME / "fits" / arm_name
        npz_path = out_root / f"{arm_name}_scores.npz"
        np.savez_compressed(npz_path, **arrays)
        shutil.copy2(npz_path, vol_fit_dir / f"{arm_name}_scores.npz")
        res_path = out_root / f"{arm_name}_results.json"
        res_path.write_text(json.dumps(arm_res, indent=2, sort_keys=True), encoding="utf-8")
        shutil.copy2(res_path, vol_fit_dir / f"{arm_name}_results.json")
        vol.commit()

        print(
            f"[v410-eval] {arm_name} (step={actual_step}, {eval_s:.1f}s) | "
            f"I 1:99={ppv_metrics['clsI_1to99']['mean_pres']:.4f} "
            f"1:999={ppv_metrics['clsI_1to999']['mean_pres']:.4f} | "
            f"II 1:99={ppv_metrics['clsII_1to99']['mean_pres']:.4f} "
            f"1:999={ppv_metrics['clsII_1to999']['mean_pres']:.4f} | "
            f"IC50 I={aff_metrics['ic50_clsI']['spearman']:.4f} "
            f"II={aff_metrics['ic50_clsII']['spearman']:.4f} "
            f"HL={metrics['half_life_clsI']['spearman']:.4f} | "
            f"TCell CD8={tc_metrics['clsI']['recog_auroc']:.4f}/{tc_metrics['clsI']['track_auroc']:.4f} "
            f"CD4={tc_metrics['clsII']['recog_auroc']:.4f}/{tc_metrics['clsII']['track_auroc']:.4f} | "
            f"bio_priors={metrics['bio_priors']}",
            flush=True,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    combined_p = out_root / "v410_all_arms_eval.json"
    combined_p.write_text(json.dumps(all_results, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[v410-eval] ALL 4 ARMS DONE in {time.monotonic() - t0:.1f}s", flush=True)
    return all_results


@app.local_entrypoint()
def main(only_arm: str = "") -> None:
    eval_all_saved.remote(only_arm=only_arm)
