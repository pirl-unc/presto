"""Run all 4 full-model Presto V9 bakeoff arms in parallel on a 4-GPU GCP VM.

Pre-stages the Hitlist v13 unified corpus (`2026-12-20_presto-v13-unified`), V4.9 B2 parent
checkpoint, and sealed canonical validation suites ONCE onto local SSD so all 4 GPUs read
from local NVMe/SSD with zero redundant network downloads:

  - GPU 0: A1_v4_adapted_v13                (V4.9 B2 warm-start, zero thymic sidecar, 3500 x 192)
  - GPU 1: A2_v9_dense_scan_dualproc        (PrestoV8 dense 1-aa scan + dual-proc, 3000 x 512)
  - GPU 2: A3_v9_sliding_xattn_dualproc     (PrestoV8 sliding-core xattn + dual-proc, 3000 x 512)
  - GPU 3: A4_v9_sliding_softpocket_dualproc (PrestoV8 sliding 9x64 softpocket + dual-proc, 3000 x 512)

Every arm syncs durable checkpoints, validation trajectories, and final summaries back to
Modal Volume `presto-checkpoints` (storage-only, zero Modal GPU compute).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

EXP_NAME = "2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-20_presto-v13-unified"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
VAL_EXTRAS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
V49_EXP_DIR = "2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"

STAGE_FILES = [
    f"{CORPUS_VOL_DIR}/unified_corpus_receipt.json",
    f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet",
    f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz",
    f"{CORPUS_VOL_DIR}/elution_ms_positives_cls1.parquet",
    f"{CORPUS_VOL_DIR}/elution_ms_positives_cls2.parquet",
    f"{CORPUS_VOL_DIR}/binding_and_stability_cls1.parquet",
    f"{CORPUS_VOL_DIR}/binding_and_stability_cls2.parquet",
    f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls1.parquet",
    f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls2.parquet",
    f"{CORPUS_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet",
    f"{CORPUS_VOL_DIR}/quantitative_apc_contrasts_v2.parquet",
    f"{CORPUS_VOL_DIR}/mechanistic_processing_v1.parquet",
    f"{CORPUS_VOL_DIR}/wave10_q1_processing_full.parquet",
    f"{CORPUS_VOL_DIR}/wave10_yeast_continuous.parquet",
    f"{CORPUS_VOL_DIR}/wave10_q4_ms1_detect.parquet",
    f"{CORPUS_VOL_DIR}/wave10_q5_nk_receptors.parquet",
    f"{CORPUS_VOL_DIR}/wave10_q3_quant_abundance.parquet",
    f"{CORPUS_VOL_DIR}/wave11_dia_dda_observations.parquet",
    f"{CORPUS_VOL_DIR}/wave11_paired_dia_vs_dda.parquet",
    f"{CORPUS_VOL_DIR}/wave11_ms_physics_observations.parquet",
    f"{PPV_EXP_NAME}/inputs/allele_catalog.json",
    f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz",
    f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet",
    f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet",
    f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet",
    f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v2.parquet",
    f"{V49_EXP_DIR}/fits/B2_topo_k12_c2core/last.pt",
    f"{ORIG_PARENT_REL}/validation-inputs/affinity-validation.jsonl",
    f"{ORIG_PARENT_REL}/validation-inputs/apc-validation.jsonl",
    f"{ORIG_PARENT_REL}/validation-inputs/expanded-validation.jsonl",
    f"{PROC_EXP}/inputs/rank-matched-validation.jsonl",
    f"{VAL_EXTRAS_VOL_DIR}/val_extras/purified-half_life-validation.jsonl",
    f"{VAL_EXTRAS_VOL_DIR}/val_extras/tcell-val.jsonl",
]


def stage_shared_volume(stage_root: Path) -> None:
    import modal

    stage_root.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(VOLUME_NAME)

    def _dl(rel: str) -> tuple[str, int]:
        dst = stage_root / rel
        if dst.exists() and dst.stat().st_size > 0:
            return (rel, dst.stat().st_size)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with tmp.open("wb") as fh:
            for chunk in vol.read_file(rel):
                fh.write(chunk)
        tmp.replace(dst)
        return (rel, dst.stat().st_size)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_dl, STAGE_FILES))
    tot_mb = sum(sz for _, sz in results) / (1024 * 1024)
    print(
        f"[gcp-stage] Staged {len(results)} files ({tot_mb:.1f} MB) into {stage_root} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def run_worker(
    arm: str,
    stage_root: Path,
    out_root: Path,
    v4_steps: int,
    v9_steps: int,
    *,
    resume_from_volume: bool = False,
) -> None:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    is_l4 = vram_gb < 30.0
    v9_bs = 256 if is_l4 else 512
    v9_lr = 3.5e-4 if is_l4 else 4.5e-4
    print(
        f"[gcp-worker:{arm}] gpu={gpu_name} ({vram_gb:.1f} GB) v9_bs={v9_bs} v9_lr={v9_lr}",
        flush=True,
    )
    os.environ["RUNPLZ_OUT"] = str(out_root)
    os.environ["PRESTO_GPU"] = "L4" if is_l4 else "A100"
    os.environ["PRESTO_MODAL_GPU"] = "L4" if is_l4 else "A100"

    if arm == "A1_v4_adapted_v13":
        # Reuse pre-staged files by symlinking /tmp/presto-v9-a1-stage -> stage_root
        a1_stage = Path("/tmp/presto-v9-a1-stage")
        if not a1_stage.exists():
            a1_stage.symlink_to(stage_root)
        from importlib import util as _iu

        mod_p = Path(
            f"experiments/{EXP_NAME}/code/runplz_modal_v4_adapted_v13.py"
        ).resolve()
        spec = _iu.spec_from_file_location("runplz_modal_v4_adapted_v13", mod_p)
        assert spec is not None and spec.loader is not None
        mod = _iu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.train_and_eval_arm.fn(
            arm_name="A1_v4_adapted_v13",
            steps=v4_steps,
            batch_size=192,
            lr=1.0e-4,
            warmup_steps=200,
            eval_every_steps=500,
            resume_from_volume=bool(resume_from_volume),
        )
        print(f"[gcp-worker:{arm}] FINISHED: {json.dumps(res.get('metrics', {}).get('sota_scoreboard', {}))}", flush=True)
        return

    from importlib import util as _iu_v6

    v6_p = Path("scripts/runplz_presto_v6.py").resolve()
    spec_v6 = _iu_v6.spec_from_file_location("runplz_presto_v6", v6_p)
    assert spec_v6 is not None and spec_v6.loader is not None
    mod_v6 = _iu_v6.module_from_spec(spec_v6)
    spec_v6.loader.exec_module(mod_v6)
    run_presto_v6 = mod_v6.run_presto_v6

    common = dict(
        size_preset="M_5.3M",
        steps=v9_steps,
        batch_size=v9_bs,
        lr=v9_lr,
        warmup_steps=200,
        eval_every_steps=250,
        seed=42,
        local_data_dir=str(stage_root),
        sync_volume=True,
        pool_cap_mode="full_corpus",
        unified_corpus_dir=CORPUS_VOL_DIR,
        use_wave10_shards=True,
        use_wave11_shards=True,
        use_fp16_amp=True,
        unified_famo=True,
        protected_core_famo=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        groove_topology_dropout_p=0.15,
        init_structural_priors=True,
        pres_wt_delta_bound=2.0,
        pres_residual_l2_weight=0.02,
        enzyme_contrast_weight=0.15,
        stage_anchor_weight=0.0,
        parent_length_fraction=0.85,
        class2_parent_length_fraction=1.0,
        hard_pool_size=64,
        k_hard_final=8,
        k_hard_cls2_max=2,
        monoallelic_cls2_warmup_frac=0.35,
        apc_batch_size=48,
        apc_stratify_by_target=True,
        allele_swap_weight=0.12,
        coreceptor_swap_weight=0.08,
        tcr_infonce_weight=0.15,
        tcr_paired_batch_size=48,
        use_class2_short_curriculum=True,
        use_crystal_registers=True,
        core_align_weight=0.12,
    )
    if arm == "A2_v9_dense_scan_dualproc":
        extra = dict(
            run_name="A2_v9_dense_scan_dualproc_s42",
            arch_variant="v8_poly_grid_geom_attn__add_proj",
            use_core_groove_contact=True,
            use_dense_shift_scan=True,
            groove_conditioned_contact=True,
            max_scan_shifts=24,
        )
    elif arm == "A3_v9_sliding_xattn_dualproc":
        extra = dict(
            run_name="A3_v9_sliding_xattn_dualproc_s42",
            arch_variant="v8_sliding_xattn__add_proj",
        )
    elif arm == "A4_v9_sliding_softpocket_dualproc":
        extra = dict(
            run_name="A4_v9_sliding_softpocket_dualproc_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    resume_vol_map = {
        "A2_v9_dense_scan_dualproc": "2026-12-12_presto-v6-unified-causal-dag/A2_v9_dense_scan_dualproc_s42__M_5.3M__s42__3cd68fbd/last.pt",
        "A3_v9_sliding_xattn_dualproc": "2026-12-12_presto-v6-unified-causal-dag/A3_v9_sliding_xattn_dualproc_s42__M_5.3M__s42__4f4d933d/last.pt",
        "A4_v9_sliding_softpocket_dualproc": "2026-12-12_presto-v6-unified-causal-dag/A4_v9_sliding_softpocket_dualproc_s42__M_5.3M__s42__e71344a1/last.pt",
    }
    if resume_from_volume and arm in resume_vol_map:
        extra["resume_from"] = resume_vol_map[arm]

    res = run_presto_v6.fn(**common, **extra)
    print(f"[gcp-worker:{arm}] FINISHED run_id={res.get('run_id')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage-dir", default=str(Path.home() / "presto_v9_run" / "stage"))
    p.add_argument("--out-dir", default=str(Path.home() / "presto_v9_run" / "out"))
    p.add_argument("--log-dir", default=str(Path.home() / "presto_v9_run" / "logs"))
    p.add_argument("--v4-steps", type=int, default=3500)
    p.add_argument("--v9-steps", type=int, default=3000)
    p.add_argument(
        "--arms",
        default="A1_v4_adapted_v13,A2_v9_dense_scan_dualproc,A3_v9_sliding_xattn_dualproc,A4_v9_sliding_softpocket_dualproc",
        help="Comma-separated arms to run in parallel across GPUs 0..K-1",
    )
    p.add_argument("--worker", default="", help="Internal single-arm worker mode")
    p.add_argument("--resume-from-volume", action="store_true")
    p.add_argument("--poweroff-when-done", action="store_true")
    args = p.parse_args()

    stage_root = Path(args.stage_dir)
    out_root = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        run_worker(
            args.worker,
            stage_root,
            out_root,
            args.v4_steps,
            args.v9_steps,
            resume_from_volume=bool(args.resume_from_volume),
        )
        return

    stage_shared_volume(stage_root)
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    arms = [(str(idx), arm) for idx, arm in enumerate(arm_list)]
    procs = []
    fhs = []
    for gpu_id, arm in arms:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        log_f = (log_dir / f"{arm}.log").open("w", encoding="utf-8")
        fhs.append(log_f)
        cmd = [
            sys.executable,
            __file__,
            "--stage-dir",
            str(stage_root),
            "--out-dir",
            str(out_root),
            "--log-dir",
            str(log_dir),
            "--v4-steps",
            str(args.v4_steps),
            "--v9-steps",
            str(args.v9_steps),
            "--worker",
            arm,
            *(["--resume-from-volume"] if args.resume_from_volume else []),
        ]
        print(f"[gcp-orchestrator] Launching {arm} on GPU {gpu_id} -> {log_dir / (arm + '.log')}", flush=True)
        procs.append((arm, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)))

    rcs = {}
    for arm, proc in procs:
        rcs[arm] = proc.wait()
        print(f"[gcp-orchestrator] {arm} exited rc={rcs[arm]}", flush=True)
    for fh in fhs:
        fh.close()
    print(f"[gcp-orchestrator] ALL DONE: {rcs}", flush=True)
    if args.poweroff_when_done and all(rc == 0 for rc in rcs.values()):
        time.sleep(15)
        subprocess.run(["sudo", "poweroff"], check=False)


if __name__ == "__main__":
    main()
