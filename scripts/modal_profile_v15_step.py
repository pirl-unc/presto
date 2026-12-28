"""Live Modal H100! step-time profiler for standalone Hitlist v15 training.

Measures exact per-phase CUDA-synced wall ms (Python prep inside ``forward_batch``,
sequence encoding, binding head, presentation, recognition, main backward, hard-decoy
mining, Phase-1/Phase-2 aux passes, fast peptide-only MS pass, optimizer step), peak VRAM,
and TorchDynamo recompile counts across Baseline (``bs=1024``) vs. Option B (``bs=2048/4096``,
fixed Dynamo, ``hnm_every=4``, ``aux_every=4``, ``separate_lab_digestion``, fast peptide MS).

Usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU=H100! \\
        modal run scripts/modal_profile_v15_step.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import time
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
GPU_SPEC = os.environ.get("PRESTO_MODAL_GPU", "H100!")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0",
        "pyarrow>=16.0.0",
        "orjson>=3.10.0",
        "mhcseqs>=2.58",
        "scipy>=1.11.0",
    )
    .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/presto/data")
    .add_local_dir(str(REPO_ROOT / "models"), remote_path="/app/presto/models")
    .add_local_dir(str(REPO_ROOT / "training"), remote_path="/app/presto/training")
    .add_local_dir(str(REPO_ROOT / "inference"), remote_path="/app/presto/inference")
    .add_local_file(str(REPO_ROOT / "__init__.py"), remote_path="/app/presto/__init__.py")
)

app = modal.App("presto-v15-step-profiler")
ckpt_vol = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)


def _sync_ms(t0: float) -> float:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


@app.function(
    image=image,
    gpu=GPU_SPEC,
    timeout=1800,
    memory=65536,
    volumes={"/checkpoints": ckpt_vol},
)
def profile_v15_configs(
    v15_subdir: str = "2026-12-27_hitlist-v15-open-release",
    n_warmup: int = 3,
    n_timed: int = 8,
    include_collated: bool = False,
    shared_bank_only: bool = False,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/app")
    import torch

    from presto.data.batch_recipe import StratifiedCyclicPool
    from presto.data.hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        HitlistV2SharedContext,
        load_hitlist_v2_proteome_dict,
        load_hitlist_v2_release,
    )
    from presto.models.presto_v8 import (
        PrestoV8,
        PrestoV8Config,
        compile_v8_submodules,
    )
    from presto.data.corpus_loader import build_apc_contrast_pool_from_contrasts
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.train_v8 import (
        backward_v8_loss,
        build_v8_optimizer,
        compute_v8_fast_peptide_ms_loss,
        train_step_v8,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[prof] GPU={gpu_name} ({vram_total} GB) torch={torch.__version__}", flush=True)

    rel_dir = Path("/checkpoints") / v15_subdir
    t_ld = time.perf_counter()
    shared_ctx = HitlistV2SharedContext.open(rel_dir)
    pol = HitlistV2LoadPolicy(
        splits=("train",),
        load_bulk_ms=True,
        load_contrasts=True,
        verify_integrity=False,
    )
    hl = load_hitlist_v2_release(rel_dir, policy=pol, shared_ctx=shared_ctx)
    proteome = load_hitlist_v2_proteome_dict(rel_dir, shared_ctx=shared_ctx)
    apc_pool_raw = build_apc_contrast_pool_from_contrasts(
        hl.contrasts_table,
        mhc_by_id=hl.mhc_catalog,
        mhc_tuple=hl.mhc_tuple,
        id_to_slot=hl.mhc_id_to_slot,
        split="train",
        max_rows=50_000,
        flank_hydrator=hl.flank_hydrator,
    )
    shared_ctx.close()
    print(
        f"[prof] Loaded standalone v15 in {time.perf_counter() - t_ld:.1f}s | "
        f"bulk_split={hl.normalization_receipt.get('bulk_ms_protocol_split')}",
        flush=True,
    )

    streams = hl.streams
    e1 = streams["class1_elution_ms"]
    e2 = streams["class2_elution_ms"]
    a1 = streams["class1_quantitative_affinity"]
    a2 = streams["class2_quantitative_affinity"]
    stab = streams["peptide_mhc_stability"]
    tc1 = streams["class1_tcell_response"]
    tc2 = streams["class2_tcell_response"]
    proc = streams["antigen_processing_cleavage"]
    bulk = streams["bulk_proteomics_digests"]
    mapp = streams.get("mapp_proteasome_ms")
    rt = streams["ms_retention_time"]
    im = streams["ms_ion_mobility"]
    ms1 = streams.get("ms1_detectability")
    yeast = streams["yeast_display_binding"]
    nk = streams["nk_receptor_binding"]
    tcr_p = streams["paired_tcr_recognition"]

    bulk_pool = StratifiedCyclicPool(
        list(
            bulk.group_views_by_columns(["digestion_enzyme"])
            if bulk.has_column("digestion_enzyme")
            else bulk.group_views_by_key(
                lambda _i, d: str((d.get("context") or {}).get("enzyme") or "none").lower()
            )
        ),
        stream_name="bulk_proteomics_digests",
        stratum_temperature=0.50,
        seed=42,
    )
    rt_pool = StratifiedCyclicPool(
        list(
            rt.group_views_by_columns(["source", "run_group_id"], min_bucket_size=4)
            if rt.has_column("run_group_id")
            else rt.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                ),
                min_bucket_size=4,
            )
        ),
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=43,
    )
    im_pool = StratifiedCyclicPool(
        list(
            im.group_views_by_columns(["source", "run_group_id"], min_bucket_size=4)
            if im.has_column("run_group_id")
            else im.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                ),
                min_bucket_size=4,
            )
        ),
        stream_name="ms_ion_mobility",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=44,
    )
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=proteome,
        k_uniform=6,
        k_same_protein=2,
        k_hard=2,
        hard_pool_size=24,
        apply_to_all_elution_positives=True,
    )
    as_pool = AlleleSwapPool(max_buffer_per_class=512)
    _seed_rng = random.Random(7)
    as_pool.observe_batch(
        [e1[_seed_rng.randrange(len(e1))] for _ in range(256)]
        + [e2[_seed_rng.randrange(len(e2))] for _ in range(256)]
    )

    def _sample_v15_batch(
        rng: random.Random, bs: int, *, include_uniform_elution: bool = True
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        n_e1 = max(1, int(round(bs * 0.25)))
        n_e2 = max(1, int(round(bs * 0.23)))
        n_a1 = max(1, int(round(bs * 0.14)))
        n_a2 = max(1, int(round(bs * 0.16)))
        n_st = max(1, int(round(bs * 0.06)))
        n_t1 = max(1, int(round(bs * 0.04)))
        n_t2 = max(1, int(round(bs * 0.03)))
        n_pr = max(1, int(round(bs * 0.03)))
        n_bk = max(16, int(round(bs * 0.03)))
        raw = (
            [e1[rng.randrange(len(e1))] for _ in range(n_e1)]
            + [e2[rng.randrange(len(e2))] for _ in range(n_e2)]
            + [a1[rng.randrange(len(a1))] for _ in range(n_a1)]
            + [a2[rng.randrange(len(a2))] for _ in range(n_a2)]
            + [stab[rng.randrange(len(stab))] for _ in range(n_st)]
            + [tc1[rng.randrange(len(tc1))] for _ in range(n_t1)]
            + [tc2[rng.randrange(len(tc2))] for _ in range(n_t2)]
            + [proc[rng.randrange(len(proc))] for _ in range(n_pr)]
            + ([mapp[rng.randrange(len(mapp))] for _ in range(8)] if mapp and len(mapp) > 0 else [])
            + bulk_pool.sample(rng, n_bk)
            + [yeast[rng.randrange(len(yeast))] for _ in range(48)]
            + [nk[rng.randrange(len(nk))] for _ in range(24)]
            + [tcr_p[rng.randrange(len(tcr_p))] for _ in range(24)]
            + rt_pool.sample(rng, 24)
            + im_pool.sample(rng, 24)
        )
        as_pool.observe_batch(raw)
        as_grps = as_pool.sample_groups(raw, rng, anchors_per_class=24, negatives_per_anchor=20)
        aug = otf.augment_batch(
            raw,
            rng,
            step=10,
            total_steps=1000,
            include_uniform_elution=include_uniform_elution,
        )
        parents = aug[: len(raw)]
        apc_b = (
            [apc_pool_raw[rng.randrange(len(apc_pool_raw))] for _ in range(32)]
            if apc_pool_raw is not None and len(apc_pool_raw) > 0
            else []
        )
        return aug, parents, as_grps, apc_b

    def _sample_fast_pms(rng: random.Random, n_fp: int) -> list[Any]:
        if n_fp <= 0:
            return []
        out_r: list[Any] = []
        n_bpos = max(1, int(round(n_fp * 0.14)))
        out_r.extend(
            otf.augment_batch(bulk_pool.sample(rng, n_bpos), rng, step=10, total_steps=1000)
        )
        out_r.extend(rt_pool.sample(rng, max(16, int(round(n_fp * 0.24)))))
        out_r.extend(im_pool.sample(rng, max(16, int(round(n_fp * 0.24)))))
        if ms1 is not None and len(ms1) > 0:
            out_r.extend(
                [ms1[rng.randrange(len(ms1))] for _ in range(max(16, int(round(n_fp * 0.10))))]
            )
        return out_r

    def _bench_one(
        tag: str,
        *,
        bs: int,
        hnm_every: int,
        aux_every: int,
        sep_lab: bool,
        fast_pms_bs: int,
        use_collation: bool = False,
        use_shared_bank: bool = False,
        sb_k_neg: int = 50,
        sb_k_hard: int = 8,
        sb_bank_size: int = 56,
    ) -> dict[str, Any]:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        cfg = PrestoV8Config(
            d_model=256,
            n_layers=4,
            n_heads=8,
            d_ff=1024,
            dropout=0.1,
            q0_arch="sliding_softpocket",
            groove_grid_mode="imgt_groove87",
            use_streamlined_groove_surface=True,
            dedicated_ms_encoder=True,
            detach_q5_upstream=True,
            distinct_binding_assay_heads=True,
            use_dual_processing=True,
            q5_tcr_kir_rim=True,
            direct_pocket_bilinear=True,
            physical_mz_im=True,
            topology_split_presentation=True,
            openness_gated_pres_ctx=True,
            thermodynamic_half_life_anchor=True,
            recog_supply_anchor=True,
            recog_peptide_tcr_surface=True,
            separate_lab_digestion=sep_lab,
            enable_identity_heads=False,
        )
        model = PrestoV8(cfg).to(device)
        compiled_mods = compile_v8_submodules(model, mode="default", dynamic=True)
        opt = build_v8_optimizer(model, optimizer_type="adamw", lr=4e-4)
        rng = random.Random(42)

        # Verify forward_peptide_ms_batch and forward_collated parity once
        pms_parity = None
        coll_parity = None
        if fast_pms_bs > 0:
            model.eval()
            p_sample = _sample_fast_pms(random.Random(99), 64)
            with torch.no_grad():
                o1 = model.forward_batch(p_sample, compute_receptors=False)["primary_mu"]
                o2 = model.forward_peptide_ms_batch(p_sample)["primary_mu"]
            pms_parity = float((o1 - o2).abs().max().item())
            model.train()
        if use_collation:
            from presto.data.tensor_batch import collate_observations_to_v8_batch

            model.eval()
            c_sample, _, _, _ = _sample_v15_batch(random.Random(101), min(bs, 128))
            c_coll = collate_observations_to_v8_batch(
                c_sample, model, compute_receptors=True, training=False, pin_memory=True
            )
            with torch.no_grad():
                o_ref = model.forward_batch(c_sample, compute_receptors=True)["primary_mu"]
                o_col = model.forward_collated(c_coll)["primary_mu"]
            coll_parity = float((o_ref - o_col).abs().max().item())
            model.train()

        sb_engine = None
        if use_shared_bank:
            from presto.training.shared_bank_negatives import SharedBankNegativeEngine

            sb_engine = SharedBankNegativeEngine(
                otf,
                k_neg=sb_k_neg,
                k_hard=sb_k_hard,
                bank_size_per_class=sb_bank_size,
                n_disjoint_sets=500,
            )

        # Pre-generate steps on CPU (simulating overlapped StepPrefetcher!)
        total_iters = n_warmup + n_timed
        steps_data = []
        for s_i in range(1, total_iters + 1):
            aug, parents, as_grps, apc_b = _sample_v15_batch(
                rng, bs, include_uniform_elution=(not use_shared_bank)
            )
            fp_rows = _sample_fast_pms(rng, fast_pms_bs)
            steps_data.append((s_i, aug, parents, as_grps, apc_b, fp_rows))

        hnm_ms_l: list[float] = []
        collate_ms_l: list[float] = []
        gpu_train_ms_l: list[float] = []
        overlapped_total_ms_l: list[float] = []
        pms_only_ms_l: list[float] = []
        vram_l: list[float] = []
        frames_after_warmup = 0
        rows_per_step_l: list[int] = []
        sb_unique_pairs_l: list[int] = []
        sb_hard_assigned_l: list[int] = []
        micro_cap = 0

        for idx, (s_i, aug, parents, as_grps, apc_b, fp_rows) in enumerate(steps_data):
            if idx == n_warmup:
                frames_after_warmup = int(torch._dynamo.utils.counters["frames"].get("total", 0))
            do_hnm = (not use_shared_bank) and ((hnm_every <= 1) or (((s_i - 1) % hnm_every) == 0))
            do_aux = (aux_every <= 1) or (((s_i - 1) % aux_every) == 0)
            aux_m = float(min(aux_every, 4)) if do_aux else 0.0

            torch.cuda.reset_peak_memory_stats()

            # 1. HNM (0 ms under SharedBankNegativeEngine; sync GPU otherwise)
            t_h = time.perf_counter()
            batch_use = list(aug)
            if not use_shared_bank:
                if do_hnm:
                    h_dec, _ = otf.select_hard_decoys_shared_bank(
                        model,
                        parents,
                        random.Random(1000 + s_i),
                        shared_bank_size=128,
                        prefilter_topk=0,
                        amp_bfloat16=True,
                        k_hard_override=2,
                    )
                    batch_use.extend(h_dec)
                else:
                    c_dec, _ = otf.sample_cached_hard_decoys(
                        parents, random.Random(1000 + s_i), k_hard_override=2
                    )
                    batch_use.extend(c_dec)
            dt_hnm = _sync_ms(t_h) if do_hnm else 0.0

            # Optional isolated fast-pms micro-timing on last timed iter
            if idx == total_iters - 1 and fp_rows:
                t_fp = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    fl, _ = compute_v8_fast_peptide_ms_loss(model, fp_rows, defer_metric_sync=True)
                if fl is not None:
                    backward_v8_loss(fl)
                opt.zero_grad(set_to_none=True)
                pms_only_ms_l.append(_sync_ms(t_fp))

            # 2. CPU collation + SharedBank assembly (100% overlapped on CPU when no sync HNM!)
            coll_b = None
            sb_b = None
            dt_coll = 0.0
            if use_collation or use_shared_bank:
                from presto.data.tensor_batch import collate_observations_to_v8_batch

                t_c = time.perf_counter()
                if use_shared_bank and sb_engine is not None:
                    sb_b = sb_engine.build_collated_bank(
                        batch_use,
                        model,
                        random.Random(2000 + s_i),
                        step=s_i,
                        total_steps=1000,
                        pin_memory=True,
                        training=True,
                    )
                if use_collation:
                    coll_b = collate_observations_to_v8_batch(
                        batch_use,
                        model,
                        receptors=("CD8", "CD4", "coreceptor_independent"),
                        compute_receptors=True,
                        training=True,
                        pin_memory=True,
                    )
                dt_coll = (time.perf_counter() - t_c) * 1000.0

            # 3. Full train_step_v8 on GPU (with OOM micro-batch fallback)
            t_tr = time.perf_counter()
            coll_arg = coll_b
            sb_arg = sb_b
            for _oom_try in range(3):
                try:
                    train_step_v8(
                        model,
                        opt,
                        batch_use,
                        neg_focal_gamma=0.0,
                        elution_listwise_weight=0.25,
                        quant_pairwise_weight=0.35,
                        docking_loss_weight=0.25,
                        tcell_rank_weight=0.15,
                        split_affinity_by_class=True,
                        enzyme_contrast_weight=0.10 * aux_m,
                        apc_contrast_rows=apc_b if do_aux else (),
                        apc_contrast_weight=0.30 * aux_m,
                        allele_swap_groups=as_grps if do_aux else (),
                        allele_swap_weight=0.25 * aux_m,
                        coreceptor_swap_weight=0.08 * aux_m,
                        tcr_infonce_weight=0.15 * aux_m,
                        fast_peptide_ms_rows=fp_rows,
                        fast_peptide_ms_weight=0.35,
                        micro_batch_max_rows=micro_cap,
                        use_bf16=True,
                        collated_batch=coll_arg,
                        shared_bank_batch=sb_arg,
                        shared_bank_engine=sb_engine if sb_arg is not None else None,
                    )
                    break
                except torch.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    micro_cap = max(4096, len(batch_use) // 2) if micro_cap == 0 else micro_cap // 2
                    coll_arg = None
                    sb_arg = None
                    print(
                        f"[prof] {tag} OOM -> micro_batch_max_rows={micro_cap}",
                        flush=True,
                    )
            dt_tr = _sync_ms(t_tr)
            # On non-HNM steps (100% of steps under SharedBank!), StepPrefetcher overlaps CPU!
            eff_coll = dt_coll if do_hnm else max(0.0, dt_coll - dt_tr)
            dt_tot = dt_hnm + eff_coll + dt_tr
            pk = torch.cuda.max_memory_allocated() / (1024**3)
            if idx >= n_warmup:
                hnm_ms_l.append(dt_hnm)
                collate_ms_l.append(dt_coll)
                gpu_train_ms_l.append(dt_tr)
                overlapped_total_ms_l.append(dt_tot)
                vram_l.append(pk)
                rows_per_step_l.append(len(batch_use) + len(fp_rows))
                if sb_b is not None:
                    sb_unique_pairs_l.append(int(sb_b.binding.n_cands))
                    sb_hard_assigned_l.append(int(sb_b.n_hard_assigned))

        frames_end = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        avg_tot = sum(overlapped_total_ms_l) / max(1, len(overlapped_total_ms_l))
        avg_hnm = sum(hnm_ms_l) / max(1, len(hnm_ms_l))
        avg_coll = sum(collate_ms_l) / max(1, len(collate_ms_l))
        avg_tr = sum(gpu_train_ms_l) / max(1, len(gpu_train_ms_l))
        n_elut1_per_step = int(round(bs * 0.25))
        steps_1ep_e1 = int(round(len(e1) / max(1, n_elut1_per_step)))
        hrs_1ep = (steps_1ep_e1 * (avg_tot / 1000.0)) / 3600.0
        res = {
            "tag": tag,
            "bs": bs,
            "hnm_every": hnm_every,
            "aux_every": aux_every,
            "separate_lab_digestion": sep_lab,
            "fast_pms_bs": fast_pms_bs,
            "use_collation": use_collation,
            "use_shared_bank": use_shared_bank,
            "sb_k_neg": sb_k_neg if use_shared_bank else 10,
            "sb_avg_unique_pairs": (
                round(sum(sb_unique_pairs_l) / len(sb_unique_pairs_l), 1)
                if sb_unique_pairs_l
                else 0.0
            ),
            "sb_avg_hard_assigned": (
                round(sum(sb_hard_assigned_l) / len(sb_hard_assigned_l), 1)
                if sb_hard_assigned_l
                else 0.0
            ),
            "micro_cap_used": micro_cap,
            "avg_overlapped_step_ms": round(avg_tot, 1),
            "avg_hnm_gpu_ms": round(avg_hnm, 1),
            "avg_cpu_collate_ms": round(avg_coll, 1),
            "avg_gpu_train_ms": round(avg_tr, 1),
            "fast_pms_fwd_bwd_ms": round(pms_only_ms_l[0], 1) if pms_only_ms_l else 0.0,
            "peak_vram_gb": round(max(vram_l), 2),
            "avg_total_rows_per_step": round(
                sum(rows_per_step_l) / max(1, len(rows_per_step_l)), 1
            ),
            "dynamo_frames_warmup": frames_after_warmup,
            "dynamo_frames_post_warmup_delta": frames_end - frames_after_warmup,
            "steps_for_1_class1_epoch": steps_1ep_e1,
            "est_hours_1_class1_epoch": round(hrs_1ep, 2),
            "est_h100_dollars_1_epoch": round(hrs_1ep * 3.95, 2),
            "pms_parity_max_abs_err": pms_parity,
            "coll_parity_max_abs_err": coll_parity,
            "compiled_mods": compiled_mods,
        }
        print(f"[prof] {json.dumps(res)}", flush=True)
        return res

    results = []
    if shared_bank_only:
        results.append(
            _bench_one(
                "optD_sb50x_bs1024_matched",
                bs=1024,
                hnm_every=0,
                aux_every=1,
                sep_lab=True,
                fast_pms_bs=0,
                use_collation=True,
                use_shared_bank=True,
                sb_k_neg=50,
                sb_k_hard=8,
                sb_bank_size=56,
            )
        )
        results.append(
            _bench_one(
                "optD_sb50x_bs2048_cadence4_pms1024",
                bs=2048,
                hnm_every=0,
                aux_every=4,
                sep_lab=True,
                fast_pms_bs=1024,
                use_collation=True,
                use_shared_bank=True,
                sb_k_neg=50,
                sb_k_hard=8,
                sb_bank_size=56,
            )
        )
        results.append(
            _bench_one(
                "optD_sb50x_bs4096_cadence4_pms2048",
                bs=4096,
                hnm_every=0,
                aux_every=4,
                sep_lab=True,
                fast_pms_bs=2048,
                use_collation=True,
                use_shared_bank=True,
                sb_k_neg=50,
                sb_k_hard=8,
                sb_bank_size=56,
            )
        )
        return {"gpu": gpu_name, "vram_gb": vram_total, "results": results}

    results.append(
        _bench_one(
            "baseline_I0_bs1024",
            bs=1024,
            hnm_every=1,
            aux_every=1,
            sep_lab=False,
            fast_pms_bs=0,
        )
    )
    if include_collated:
        results.append(
            _bench_one(
                "optC_collated_bs1024_matched",
                bs=1024,
                hnm_every=1,
                aux_every=1,
                sep_lab=True,
                fast_pms_bs=0,
                use_collation=True,
            )
        )
    results.append(
        _bench_one(
            "optB_bs2048_cadence4_pms1024",
            bs=2048,
            hnm_every=4,
            aux_every=4,
            sep_lab=True,
            fast_pms_bs=1024,
        )
    )
    if include_collated:
        results.append(
            _bench_one(
                "optC_collated_bs2048_cadence4_pms1024",
                bs=2048,
                hnm_every=4,
                aux_every=4,
                sep_lab=True,
                fast_pms_bs=1024,
                use_collation=True,
            )
        )
    results.append(
        _bench_one(
            "optB_bs4096_cadence4_pms2048",
            bs=4096,
            hnm_every=4,
            aux_every=4,
            sep_lab=True,
            fast_pms_bs=2048,
        )
    )
    if include_collated:
        results.append(
            _bench_one(
                "optC_collated_bs4096_cadence4_pms2048",
                bs=4096,
                hnm_every=4,
                aux_every=4,
                sep_lab=True,
                fast_pms_bs=2048,
                use_collation=True,
            )
        )
    return {"gpu": gpu_name, "vram_gb": vram_total, "results": results}


_DEFAULT_OUT_JSON = (
    "experiments/2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/"
    "h100_live_benchmark.json"
)


@app.local_entrypoint()
def main(
    include_collated: bool = False,
    shared_bank_only: bool = False,
    out_json: str = _DEFAULT_OUT_JSON,
) -> None:
    out = profile_v15_configs.remote(
        include_collated=include_collated, shared_bank_only=shared_bank_only
    )
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[prof] Saved live H100! benchmark to {p}", flush=True)
    print("\n=== SUMMARY ===")
    print(json.dumps(out, indent=2))
