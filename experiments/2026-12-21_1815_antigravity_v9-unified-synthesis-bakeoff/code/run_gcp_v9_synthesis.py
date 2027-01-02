"""GCP Spot A100 runner for the Presto V9 Unified Synthesis & Open-Decision Bakeoff.

Runs any of the 4 controlled V9 synthesis arms on dedicated GCP Spot `a2-highgpu-1g`
(NVIDIA A100-SXM4-40GB) VMs strictly on Hitlist v13 (`2026-12-20_presto-v13-unified`,
`test_accessed = False`, `mhcseqs==2.61.0`, zero sidecars, zero `run_id` tables, zero
Modal GPU compute):

  - V9_A_surface98_L18M                 (18.87M, imgt_surface98, sliding_softpocket)
  - V9_B_core61_L18M                    (18.79M, imgt_core61,    sliding_softpocket)
  - V9_C_surface98_L18M_direct_bilinear (19.17M, imgt_surface98, sliding_softpocket + direct 9x98 bilinear + ClsII BA boost)
  - V9_D_surface98_L18M_dense_scan      (23.78M, imgt_surface98, poly_grid_geom_attn dense_scan + direct 9x98 bilinear + ClsII BA boost)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

EXP_NAME = "2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-20_presto-v13-unified"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"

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
        f"[gcp-v9-synthesis-stage] Staged {len(results)} files ({tot_mb:.1f} MB) into {stage_root} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def run_worker(arm: str, stage_root: Path, out_root: Path) -> None:
    import mhcseqs
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[gcp-v9-synthesis:{arm}] mhcseqs={mhcseqs.__version__} gpu={gpu_name} ({vram_gb:.1f} GB)",
        flush=True,
    )
    os.environ["RUNPLZ_OUT"] = str(out_root)
    os.environ["PRESTO_GPU"] = "A100"
    os.environ["PRESTO_MODAL_GPU"] = "A100"

    from importlib import util as _iu_v6

    v6_p = Path("scripts/runplz_presto_v6.py").resolve()
    spec_v6 = _iu_v6.spec_from_file_location("runplz_presto_v6", v6_p)
    assert spec_v6 is not None and spec_v6.loader is not None
    mod_v6 = _iu_v6.module_from_spec(spec_v6)
    spec_v6.loader.exec_module(mod_v6)
    run_presto_v6 = mod_v6.run_presto_v6

    common = dict(
        batch_size=512,
        steps=3500,
        lr=3.5e-4,
        warmup_steps=200,
        eval_every_steps=250,
        seed=42,
        size_preset="L_15M",
        d_model=320,
        n_layers=5,
        n_heads=8,
        d_ff=1280,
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
        unified_register_priors=True,
        physical_mz_im=True,
        balanced_wave11_phys=True,
        groove_topology_dropout_p=0.15,
        init_structural_priors=True,
        pres_wt_delta_bound=2.0,
        pres_residual_l2_weight=0.02,
        tcell_mod_l2_weight=0.02,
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

    if arm == "V9_A_surface98_L18M":
        extra = dict(
            run_name="V9_A_surface98_L18M_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            groove_grid_mode="imgt_surface98",
            direct_pocket_bilinear=False,
            boost_cls2_ba=False,
            quant_pairwise_weight=0.35,
        )
    elif arm == "V9_B_core61_L18M":
        extra = dict(
            run_name="V9_B_core61_L18M_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            groove_grid_mode="imgt_core61",
            direct_pocket_bilinear=False,
            boost_cls2_ba=False,
            quant_pairwise_weight=0.35,
        )
    elif arm == "V9_C_surface98_L18M_direct_bilinear":
        extra = dict(
            run_name="V9_C_surface98_L18M_direct_bilinear_s42",
            arch_variant="v8_sliding_softpocket__add_proj",
            groove_grid_mode="imgt_surface98",
            direct_pocket_bilinear=True,
            boost_cls2_ba=True,
            quant_pairwise_weight=0.45,
        )
    elif arm == "V9_D_surface98_L18M_dense_scan":
        extra = dict(
            run_name="V9_D_surface98_L18M_dense_scan_s42",
            arch_variant="v8_poly_grid_geom_attn__add_proj",
            groove_grid_mode="imgt_surface98",
            direct_pocket_bilinear=True,
            boost_cls2_ba=True,
            quant_pairwise_weight=0.45,
            use_core_groove_contact=True,
            use_dense_shift_scan=True,
            groove_conditioned_contact=True,
            max_scan_shifts=24,
        )
    else:
        raise ValueError(f"Unknown V9 synthesis arm: {arm}")

    res = run_presto_v6.fn(**common, **extra)
    print(f"[gcp-v9-synthesis:{arm}] FINISHED run_id={res.get('run_id')}", flush=True)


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

    stage_files(stage_root, list(COMMON_STAGE_FILES))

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
        print(f"[gcp-v9-synthesis] Launching {args.arm} -> {log_p}", flush=True)
        rc = subprocess.call(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    print(f"[gcp-v9-synthesis] {args.arm} exited rc={rc}", flush=True)
    if args.poweroff_when_done and rc == 0:
        time.sleep(15)
        subprocess.run(["sudo", "poweroff"], check=False)
    sys.exit(rc)


if __name__ == "__main__":
    main()
