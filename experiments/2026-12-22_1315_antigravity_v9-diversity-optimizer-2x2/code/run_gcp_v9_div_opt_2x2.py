"""GCP Spot A100 Tier-1 Fast Screen 2x2 runner: Primary-Pool Diversity x Muon+WSD Optimizer.

Strict 2x2 factorial ablation against frozen anchor `F0_anchor_surface100` (running in
`2026-12-22_1115_antigravity_v9-forensics-fast-screen` on identical seed=42, M11M,
`imgt_surface100`, `mhcseqs==2.63.0`, Hitlist v13, `test_accessed=False`, zero sidecars):

  - F0_anchor_surface100 (0,0) : raw rng.sample + AdamW(beta2=0.999) + cosine
  - F4_diverse_batch     (1,0) : F0 + stratified_primary_sampling=True (6-pool sqrt diversity)
  - F5_muon_opt          (0,1) : F0 + CompositeMuonAdamW(match_rms_adamw, beta2=0.95, bilinear 2.5x/wd=0) + WSD
  - F6_diverse_muon      (1,1) : F0 + BOTH stratified_primary_sampling=True AND Muon+WSD (interaction test)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

EXP_NAME = "2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2"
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
        f"[gcp-v9-2x2-stage] Staged {len(results)} files ({tot_mb:.1f} MB) into {stage_root} "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


def run_worker(arm: str, stage_root: Path, out_root: Path, *, auto_resume: bool = True) -> None:
    import mhcseqs
    import torch

    ver_parts = tuple(int(x) for x in mhcseqs.__version__.split(".")[:2])
    if ver_parts < (2, 63):
        raise RuntimeError(f"Expected mhcseqs>=2.63.0, found {mhcseqs.__version__}")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[gcp-v9-2x2:{arm}] mhcseqs={mhcseqs.__version__} torch={torch.__version__} "
        f"auto_resume={auto_resume} gpu={gpu_name} ({vram_gb:.1f} GB)",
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

    # Exact F0_anchor_surface100 frozen anchor contract
    common = dict(
        batch_size=512,
        steps=1500,
        lr=3.5e-4,
        warmup_steps=150,
        eval_every_steps=250,
        seed=42,
        size_preset="M_5.3M",
        d_model=256,
        n_layers=4,
        n_heads=8,
        d_ff=1024,
        local_data_dir=str(stage_root),
        sync_volume=True,
        auto_resume=bool(auto_resume),
        pool_cap_mode="full_corpus",
        unified_corpus_dir=CORPUS_VOL_DIR,
        arch_variant="v8_sliding_softpocket__add_proj",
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
        direct_pocket_bilinear=True,
        physical_mz_im=True,
        balanced_wave11_phys=True,
        groove_topology_dropout_p=0.15,
        init_structural_priors=True,
        pres_wt_delta_bound=2.0,
        pres_residual_l2_weight=0.02,
        tcell_mod_l2_weight=0.02,
        boost_cls2_ba=False,
        quant_pairwise_weight=0.35,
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
        allele_swap_weight=0.05,
        coreceptor_swap_weight=0.08,
        tcr_infonce_weight=0.15,
        tcr_paired_batch_size=48,
        use_class2_short_curriculum=True,
        use_crystal_registers=True,
        core_align_weight=0.12,
        groove_grid_mode="imgt_surface100",
        topology_split_presentation=False,
        pres_wt_delta_bound_open=0.0,
        topology_gated_aff_offset=False,
        aff_fluor_open_bound=0.5,
        aff_offset_l2_weight=0.0,
        stratified_primary_sampling=False,
        primary_stratify_power=0.5,
        elut_i_mono_frac=0.35,
        optimizer_type="adamw",
        adam_beta2=0.999,
        bilinear_lr_mult=None,
        bilinear_weight_decay=0.0,
        muon_momentum=0.95,
        muon_lr_mult=1.0,
        lr_schedule="cosine",
        wsd_decay_frac=0.25,
    )

    if arm == "F4_diverse_batch":
        extra = dict(
            run_name="F4_diverse_batch_s42",
            stratified_primary_sampling=True,
            primary_stratify_power=0.5,
            elut_i_mono_frac=0.35,
        )
    elif arm == "F5_muon_opt":
        extra = dict(
            run_name="F5_muon_opt_s42",
            optimizer_type="muon_adamw",
            adam_beta2=0.95,
            bilinear_lr_mult=2.5,
            bilinear_weight_decay=0.0,
            muon_momentum=0.95,
            muon_lr_mult=1.0,
            lr_schedule="wsd",
            wsd_decay_frac=0.25,
        )
    elif arm == "F6_diverse_muon":
        extra = dict(
            run_name="F6_diverse_muon_s42",
            stratified_primary_sampling=True,
            primary_stratify_power=0.5,
            elut_i_mono_frac=0.35,
            optimizer_type="muon_adamw",
            adam_beta2=0.95,
            bilinear_lr_mult=2.5,
            bilinear_weight_decay=0.0,
            muon_momentum=0.95,
            muon_lr_mult=1.0,
            lr_schedule="wsd",
            wsd_decay_frac=0.25,
        )
    else:
        raise ValueError(f"Unknown 2x2 Tier-1 arm: {arm}")

    res = run_presto_v6.fn(**{**common, **extra})
    print(f"[gcp-v9-2x2:{arm}] FINISHED run_id={res.get('run_id')}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage-dir", default=str(Path.home() / "presto_v9_fast" / "stage"))
    p.add_argument("--out-dir", default=str(Path.home() / "presto_v9_fast" / "out"))
    p.add_argument("--log-dir", default=str(Path.home() / "presto_v9_fast" / "logs"))
    p.add_argument("--arm", required=True)
    p.add_argument("--no-auto-resume", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--poweroff-when-done", action="store_true")
    args = p.parse_args()

    stage_root = Path(args.stage_dir)
    out_root = Path(args.out_dir)
    log_dir = Path(args.log_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        run_worker(args.arm, stage_root, out_root, auto_resume=not args.no_auto_resume)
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
        if args.no_auto_resume:
            cmd.append("--no-auto-resume")
        print(f"[gcp-v9-2x2] Launching {args.arm} -> {log_p}", flush=True)
        rc = subprocess.call(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    print(f"[gcp-v9-2x2] {args.arm} exited rc={rc}", flush=True)
    if args.poweroff_when_done and rc == 0:
        time.sleep(15)
        subprocess.run(["sudo", "poweroff"], check=False)
    sys.exit(rc)


if __name__ == "__main__":
    main()
