"""GCP A100 runner for the 2026-12-20 Follow-Up Full-Model Experiment Matrix.

Runs any subset of the 4 controlled follow-up arms on dedicated GCP `a2-highgpu-1g`
(NVIDIA A100-SXM4-40GB) VMs using Hitlist v13 (`2026-12-20_presto-v13-unified`,
`test_accessed = False`, zero sidecars, zero Modal GPU compute):

  Track 2 (From-scratch zero-IMGT V9 causal DAG + MS physics):
    - A5_v9_anchor_bulge_softpocket_physIM  (M_5.3M ~11.4M, 3000 x 512, lr=4.5e-4)
    - A6_v9_anchor_bulge_L18M_physIM        (d=320, L=5 ~18M, 3500 x 512, lr=3.5e-4)

  Track 1 (A1+ refinement from converged A1 Step 3,500 checkpoint):
    - B1_a1plus_trackreg_cls2_khard              (12.18M, 2000 x 192, lr=5e-5 cosine)
    - B2_a1plus_trackreg_cls2_khard_alleleswap   (12.18M, 2000 x 192, lr=5e-5 cosine)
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

BASE_EXP_NAME = "2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff"
EXP_NAME = "2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-20_presto-v13-unified"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
VAL_EXTRAS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
ORIG_PARENT_REL = (
    "2026-11-17_1155_codex_shared-presentation-expansion/fits/expanded-state-sqrt-s42-n6000"
)
PROC_EXP = "2026-11-17_2330_codex_affinity-conditioned-processing"

COMMON_STAGE_FILES = [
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
]

A1PLUS_EXTRA_STAGE_FILES = [
    f"{BASE_EXP_NAME}/fits/A1_v4_adapted_v13/last.pt",
    f"{ORIG_PARENT_REL}/validation-inputs/affinity-validation.jsonl",
    f"{ORIG_PARENT_REL}/validation-inputs/apc-validation.jsonl",
    f"{ORIG_PARENT_REL}/validation-inputs/expanded-validation.jsonl",
    f"{PROC_EXP}/inputs/rank-matched-validation.jsonl",
    f"{VAL_EXTRAS_VOL_DIR}/val_extras/purified-half_life-validation.jsonl",
    f"{VAL_EXTRAS_VOL_DIR}/val_extras/tcell-val.jsonl",
]


def stage_files(stage_root: Path, files: list[str]) -> None:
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
        results = list(pool.map(_dl, files))
    tot_mb = sum(sz for _, sz in results) / (1024 * 1024)
    print(
        f"[gcp-followup-stage] Staged {len(results)} files ({tot_mb:.1f} MB) into {stage_root} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def run_worker(arm: str, stage_root: Path, out_root: Path) -> None:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[gcp-followup:{arm}] gpu={gpu_name} ({vram_gb:.1f} GB)", flush=True)
    os.environ["RUNPLZ_OUT"] = str(out_root)
    os.environ["PRESTO_GPU"] = "A100"
    os.environ["PRESTO_MODAL_GPU"] = "A100"

    if arm in (
        "B1_a1plus_trackreg_cls2_khard",
        "B2_a1plus_trackreg_cls2_khard_alleleswap",
        "B3_a1plus_union58_allelediff",
    ):
        a1_stage = Path("/tmp/presto-v9-a1-stage")
        if not a1_stage.exists():
            a1_stage.symlink_to(stage_root)
        from importlib import util as _iu

        mod_p = Path(
            f"experiments/{BASE_EXP_NAME}/code/runplz_modal_v4_adapted_v13.py"
        ).resolve()
        spec = _iu.spec_from_file_location("runplz_modal_v4_adapted_v13", mod_p)
        assert spec is not None and spec.loader is not None
        mod = _iu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.train_and_eval_arm.fn(
            arm_name=arm,
            steps=2500,
            batch_size=192,
            lr=5.0e-5,
            warmup_steps=150,
            eval_every_steps=500,
        )
        print(
            f"[gcp-followup:{arm}] FINISHED: "
            f"{json.dumps(res.get('metrics', {}).get('sota_scoreboard', {}))}",
            flush=True,
        )
        return

    from importlib import util as _iu_v6

    v6_p = Path("scripts/runplz_presto_v6.py").resolve()
    spec_v6 = _iu_v6.spec_from_file_location("runplz_presto_v6", v6_p)
    assert spec_v6 is not None and spec_v6.loader is not None
    mod_v6 = _iu_v6.module_from_spec(spec_v6)
    spec_v6.loader.exec_module(mod_v6)
    run_presto_v6 = mod_v6.run_presto_v6

    common = dict(
        batch_size=512,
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
        anchor_pinned_bulge=True,
        physical_mz_im=True,
        balanced_wave11_phys=True,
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
    if arm == "A5_v9_anchor_bulge_softpocket_physIM":
        extra = dict(
            run_name="A5_v9_anchor_bulge_softpocket_physIM_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            size_preset="M_5.3M",
            steps=3000,
            lr=4.5e-4,
        )
    elif arm == "A6_v9_anchor_bulge_L18M_physIM":
        extra = dict(
            run_name="A6_v9_anchor_bulge_L18M_physIM_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            size_preset="L_15M",
            d_model=320,
            n_layers=5,
            n_heads=8,
            d_ff=1280,
            steps=3500,
            lr=3.5e-4,
        )
    elif arm == "A7_v9_unified_prior_96grid":
        extra = dict(
            run_name="A7_v9_unified_prior_96grid_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            size_preset="M_5.3M",
            unified_register_priors=True,
            groove_grid_per_chain=48,
            steps=3000,
            lr=4.5e-4,
        )
    else:
        raise ValueError(f"Unknown follow-up arm: {arm}")

    res = run_presto_v6.fn(**common, **extra)
    print(f"[gcp-followup:{arm}] FINISHED run_id={res.get('run_id')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage-dir", default=str(Path.home() / "presto_v9_run" / "stage"))
    p.add_argument("--out-dir", default=str(Path.home() / "presto_v9_run" / "out"))
    p.add_argument("--log-dir", default=str(Path.home() / "presto_v9_run" / "logs"))
    p.add_argument("--arm", required=True)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--poweroff-when-done", action="store_true")
    args = p.parse_args()

    stage_root = Path(args.stage_dir)
    out_root = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        run_worker(args.arm, stage_root, out_root)
        return

    files = list(COMMON_STAGE_FILES)
    if args.arm.startswith("B"):
        files.extend(A1PLUS_EXTRA_STAGE_FILES)
    stage_files(stage_root, files)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    log_p = log_dir / f"{args.arm}.log"
    with log_p.open("w", encoding="utf-8") as log_f:
        cmd = [
            sys.executable,
            __file__,
            "--stage-dir",
            str(stage_root),
            "--out-dir",
            str(out_root),
            "--log-dir",
            str(log_dir),
            "--arm",
            args.arm,
            "--worker",
        ]
        print(f"[gcp-followup] Launching {args.arm} -> {log_p}", flush=True)
        rc = subprocess.call(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    print(f"[gcp-followup] {args.arm} exited rc={rc}", flush=True)
    if args.poweroff_when_done and rc == 0:
        time.sleep(15)
        subprocess.run(["sudo", "poweroff"], check=False)
    sys.exit(rc)


if __name__ == "__main__":
    main()
