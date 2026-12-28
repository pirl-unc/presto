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
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.apc_contrasts import build_apc_contrast_pool_from_contrasts
    from presto.training.on_the_fly_decoys import OnTheFlyProteomeDecoyGenerator
    from presto.training.train_v8 import (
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
            bulk.group_views_by_key(
                lambda _i, d: str((d.get("context") or {}).get("enzyme") or "none").lower()
            )
        ),
        stream_name="bulk_proteomics_digests",
        stratum_temperature=0.50,
        seed=42,
    )
    rt_pool = StratifiedCyclicPool(
        list(rt.group_views_by_columns(["source", "run_group_id"])),
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=43,
    )
    im_pool = StratifiedCyclicPool(
        list(im.group_views_by_columns(["source", "run_group_id"])),
        stream_name="ms_ion_mobility",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=44,
    )
    otf = OnTheFlyProteomeDecoyGenerator(
        proteome,
        k_uniform=8,
        k_hard=2,
        apply_to_all_elution_positives=True,
    )
    as_pool = AlleleSwapPool(e1, e2, seed=42)

    def _sample_v15_batch(
        rng: random.Random, bs: int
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
        as_grps = as_pool.sample_groups(raw, rng, anchors_per_class=24, negatives_per_anchor=20)
        aug = otf.augment_batch(raw, rng, step=10, total_steps=1000)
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

        # Verify forward_peptide_ms_batch parity once
        pms_parity = None
        if fast_pms_bs > 0:
            model.eval()
            p_sample = _sample_fast_pms(random.Random(99), 64)
            with torch.no_grad():
                o1 = model.forward_batch(p_sample, compute_receptors=False)["primary_mu"]
                o2 = model.forward_peptide_ms_batch(p_sample)["primary_mu"]
            pms_parity = float((o1 - o2).abs().max().item())
            model.train()

        # Pre-generate steps on CPU (simulating overlapped StepPrefetcher!)
        total_iters = n_warmup + n_timed
        steps_data = []
        for s_i in range(1, total_iters + 1):
            aug, parents, as_grps, apc_b = _sample_v15_batch(rng, bs)
            fp_rows = _sample_fast_pms(rng, fast_pms_bs)
            steps_data.append((s_i, aug, parents, as_grps, apc_b, fp_rows))

        hnm_ms_l: list[float] = []
        step_ms_l: list[float] = []
        pms_only_ms_l: list[float] = []
        vram_l: list[float] = []
        frames_after_warmup = 0
        rows_per_step_l: list[int] = []

        for idx, (s_i, aug, parents, as_grps, apc_b, fp_rows) in enumerate(steps_data):
            if idx == n_warmup:
                frames_after_warmup = int(torch._dynamo.utils.counters["frames"].get("total", 0))
            do_hnm = (hnm_every <= 1) or (((s_i - 1) % hnm_every) == 0)
            do_aux = (aux_every <= 1) or (((s_i - 1) % aux_every) == 0)
            aux_m = float(min(aux_every, 4)) if do_aux else 0.0

            torch.cuda.reset_peak_memory_stats()

            # 1. HNM
            t_h = time.perf_counter()
            batch_use = list(aug)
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
            dt_hnm = _sync_ms(t_h)

            # Optional isolated fast-pms micro-timing on last timed iter
            if idx == total_iters - 1 and fp_rows:
                t_fp = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    fl, _ = compute_v8_fast_peptide_ms_loss(model, fp_rows, defer_metric_sync=True)
                if fl is not None:
                    fl.backward()
                opt.zero_grad(set_to_none=True)
                pms_only_ms_l.append(_sync_ms(t_fp))

            # 2. Full train_step_v8
            t_tr = time.perf_counter()
            coll_b = None
            if use_collation:
                from presto.data.tensor_batch import collate_observations_to_v8_batch

                coll_b = collate_observations_to_v8_batch(batch_use, model, pin_memory=True)
            extra_coll = {"collated_batch": coll_b} if coll_b is not None else {}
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
                use_bf16=True,
                **extra_coll,
            )
            dt_tr = _sync_ms(t_tr)
            dt_tot = dt_hnm + dt_tr
            pk = torch.cuda.max_memory_allocated() / (1024**3)
            if idx >= n_warmup:
                hnm_ms_l.append(dt_hnm)
                step_ms_l.append(dt_tot)
                vram_l.append(pk)
                rows_per_step_l.append(len(batch_use) + len(fp_rows))

        frames_end = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        avg_ms = sum(step_ms_l) / max(1, len(step_ms_l))
        avg_hnm = sum(hnm_ms_l) / max(1, len(hnm_ms_l))
        n_elut1_per_step = int(round(bs * 0.25))
        steps_1ep_e1 = int(round(len(e1) / max(1, n_elut1_per_step)))
        hrs_1ep = (steps_1ep_e1 * (avg_ms / 1000.0)) / 3600.0
        res = {
            "tag": tag,
            "bs": bs,
            "hnm_every": hnm_every,
            "aux_every": aux_every,
            "separate_lab_digestion": sep_lab,
            "fast_pms_bs": fast_pms_bs,
            "use_collation": use_collation,
            "avg_total_ms": round(avg_ms, 1),
            "avg_hnm_ms": round(avg_hnm, 1),
            "avg_train_ms": round(avg_ms - avg_hnm, 1),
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
            "compiled_mods": compiled_mods,
        }
        print(f"[prof] {json.dumps(res)}", flush=True)
        return res

    results = []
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


@app.local_entrypoint()
def main(include_collated: bool = False) -> None:
    out = profile_v15_configs.remote(include_collated=include_collated)
    print("\n=== SUMMARY ===")
    print(json.dumps(out, indent=2))
