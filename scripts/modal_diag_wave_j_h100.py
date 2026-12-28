"""Live Modal H100! performance, occupancy, throughput & gradient-flow diagnostic on Hitlist v16.

Runs a short (~5 min) live diagnostic on standalone ``SCHEMA_VERSION = 8`` Hitlist ``v16``
(``2026-12-28_hitlist-v16-open-release``, canonical ``TEST`` strictly sealed) comparing exact
Wave J configs (``J0_fast`` 10:1 collated vs. ``J1_v4`` 50:1 Shared-Bank fixed vs. ``J5_L15M``
33.5M vs. ``J7_bs4096`` full-epoch scale) and measuring:

1. Real H100! hardware occupancy via 50 ms ``nvidia-smi`` polling (SM utilization %, idle % <20%,
   HBM3 bandwidth utilization %, power draw W / 700W TDP, SM clock MHz, peak/steady VRAM GB).
2. ``torch.profiler`` CPU+CUDA kernel audit on a steady-state ``J1_v4`` step (true CUDA busy ratio,
   top CUDA ops by self-CUDA time) plus exact per-subphase CUDA-synced breakdown of Phase A,
   Phase B (pos_collated, decoy encode, groove surface, length-sorted binding chunks, Stage-3
   presentation chunks, Stage-4 MS, backward), fast peptide-MS, aux losses, and MuonAdamW step.
3. Exact throughput (s/step, primary examples/s, supervised rows/s, projected 2k-step & 1-epoch
   hours/dollars, ``U_decoys`` / ``U_pair`` / ``U_pres``, Dynamo post-warmup recompiles).
4. Full 16-module gradient flow audit (L2 norm, max abs, % nonzero, grad/param ratio, NaN/Inf)
   plus Phase-A vs. Phase-B elution gradient norm ratio & cosine similarity and 15-step loss curve.

Usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 PRESTO_MODAL_GPU=H100! \\
        modal run scripts/modal_diag_wave_j_h100.py
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
GPU_SPEC = os.environ.get("PRESTO_MODAL_GPU", "H100!")
DEFAULT_OUT_JSON = (
    REPO_ROOT
    / "experiments"
    / "2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen"
    / "h100_diag_v16.json"
)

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

app = modal.App("presto-v16-wave-j-h100-diag")
ckpt_vol = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)


def _sync_ms(t0: float) -> float:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


class _NvidiaSmiPoller:
    """50 ms hardware GPU telemetry sampler (SM util %, HBM util %, power W, SM clock MHz)."""

    def __init__(self, interval_ms: int = 50) -> None:
        self.interval_ms = max(20, int(interval_ms))
        self.samples: list[tuple[float, float, float, float, float]] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self.samples.clear()
        self._stop.clear()
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used,clocks.current.sm",
            "--format=csv,noheader,nounits",
            f"-lms={self.interval_ms}",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError:
            self._proc = None
            return

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            for line in self._proc.stdout:
                if self._stop.is_set():
                    break
                parts = [p.strip() for p in line.strip().split(",")]
                if len(parts) != 5:
                    continue
                try:
                    self.samples.append(
                        (
                            float(parts[0]),
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )
                    )
                except ValueError:
                    continue

        self._thread = threading.Thread(target=_reader, daemon=True)
        self._thread.start()

    def stop_and_summarize(self, *, tdp_watts: float = 700.0) -> dict[str, Any]:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if not self.samples:
            return {"n_samples": 0}
        sm = [s[0] for s in self.samples]
        mem = [s[1] for s in self.samples]
        pwr = [s[2] for s in self.samples]
        used_gb = [s[3] / 1024.0 for s in self.samples]
        clk = [s[4] for s in self.samples]

        def _p(vals: list[float], q: float) -> float:
            sv = sorted(vals)
            return sv[min(len(sv) - 1, int(q * len(sv)))]

        return {
            "n_samples": len(self.samples),
            "sm_util_mean_pct": round(statistics.mean(sm), 1),
            "sm_util_p50_pct": round(statistics.median(sm), 1),
            "sm_util_p90_pct": round(_p(sm, 0.90), 1),
            "sm_idle_lt20_pct": round(100.0 * sum(x < 20.0 for x in sm) / len(sm), 1),
            "sm_high_ge80_pct": round(100.0 * sum(x >= 80.0 for x in sm) / len(sm), 1),
            "hbm_util_mean_pct": round(statistics.mean(mem), 1),
            "hbm_util_p90_pct": round(_p(mem, 0.90), 1),
            "power_mean_w": round(statistics.mean(pwr), 1),
            "power_p90_w": round(_p(pwr, 0.90), 1),
            "power_pct_tdp": round(100.0 * statistics.mean(pwr) / tdp_watts, 1),
            "vram_smi_max_gb": round(max(used_gb), 2),
            "sm_clock_mean_mhz": round(statistics.mean(clk), 0),
        }


def _classify_param_module(name: str) -> str:
    clean = name.replace("._orig_mod.", ".")
    if clean.startswith("encoder."):
        return "encoder"
    if clean.startswith("groove_surface_encoder."):
        return "groove_surface_encoder"
    if "direct_bilinear" in clean:
        return "direct_bilinear"
    if clean.startswith(("q0_sliding_head.", "q0_raw_aa_proj.", "groove_")):
        return "binding_sliding_head"
    if clean.startswith(("lab_digestion",)):
        return "lab_digestion"
    if clean.startswith(("proc_endo", "dual_proc_gate")):
        return "proc_endolysosomal"
    if clean.startswith(("proc_", "flank_", "junc_")):
        return "proc_cytosolic"
    if clean.startswith("ctx_encoder."):
        if any(k in clean for k in ("cell_emb", "loc_emb")):
            return "ctx_cell_and_loc"
        return "ctx_perturb_cytokine"
    if clean.startswith(("pres_kd_", "pres_proc_scale")):
        return "pres_physics_scalars"
    if clean.startswith(("pres_ctx_mod",)):
        return "pres_ctx_modulators"
    if clean.startswith(("pres_",)):
        return "pres_interact"
    if clean.startswith(("im_phys", "rt_")):
        return "ms_physics_rt_im"
    if clean.startswith(("ms_",)):
        return "ms_backbone_flyability"
    if clean.startswith(("recog_", "tcr_", "dock_", "nk_", "coreceptor_")):
        return "receptor_recognition"
    if clean.startswith(("readout.", "output_types.")):
        return "assay_readout"
    return "other"


def _collect_grad_flow(model: Any) -> dict[str, Any]:
    import math

    import torch

    by_mod: dict[str, dict[str, Any]] = {}
    total_nan = 0
    total_inf = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        bucket = _classify_param_module(name)
        st = by_mod.setdefault(
            bucket,
            {
                "n_tensors": 0,
                "n_params": 0,
                "n_with_grad": 0,
                "n_nonzero_grad": 0,
                "grad_sq_sum": 0.0,
                "param_sq_sum": 0.0,
                "max_abs_grad": 0.0,
                "nan_tensors": 0,
                "inf_tensors": 0,
            },
        )
        st["n_tensors"] += 1
        st["n_params"] += int(p.numel())
        p_f = p.detach().float()
        st["param_sq_sum"] += float((p_f * p_f).sum().item())
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        st["n_with_grad"] += 1
        has_nan = bool(torch.isnan(g).any().item())
        has_inf = bool(torch.isinf(g).any().item())
        if has_nan:
            st["nan_tensors"] += 1
            total_nan += 1
        if has_inf:
            st["inf_tensors"] += 1
            total_inf += 1
        if not has_nan and not has_inf:
            g_max = float(g.abs().max().item())
            if g_max > 0.0:
                st["n_nonzero_grad"] += 1
            st["max_abs_grad"] = max(st["max_abs_grad"], g_max)
            st["grad_sq_sum"] += float((g * g).sum().item())

    out: dict[str, Any] = {}
    for mod, st in sorted(by_mod.items()):
        g_norm = math.sqrt(st["grad_sq_sum"])
        p_norm = math.sqrt(max(1e-12, st["param_sq_sum"]))
        out[mod] = {
            "n_params": st["n_params"],
            "tensors_with_grad": f"{st['n_with_grad']}/{st['n_tensors']}",
            "tensors_nonzero": f"{st['n_nonzero_grad']}/{st['n_tensors']}",
            "grad_l2": round(g_norm, 4),
            "max_abs_grad": round(st["max_abs_grad"], 4),
            "grad_to_param_ratio": round(g_norm / p_norm, 6),
            "nan_or_inf": st["nan_tensors"] + st["inf_tensors"],
        }
    return {"total_nan": total_nan, "total_inf": total_inf, "modules": out}


@app.function(
    image=image,
    gpu=GPU_SPEC,
    timeout=1800,
    memory=65536,
    volumes={"/checkpoints": ckpt_vol},
)
def run_v16_h100_diagnostic(
    v16_subdir: str = "2026-12-28_hitlist-v16-open-release",
    n_warmup: int = 3,
    n_timed: int = 8,
    n_timed_j1: int = 12,
    quick_j1_only: bool = False,
    compare_fused_aux: bool = False,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/app")
    import torch
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile as torch_profile

    from presto.data.batch_recipe import StratifiedCyclicPool
    from presto.data.corpus_loader import build_apc_contrast_pool_from_contrasts
    from presto.data.hitlist_v2_loader import (
        HitlistV2LoadPolicy,
        HitlistV2SharedContext,
        load_hitlist_v2_proteome_dict,
        load_hitlist_v2_release,
    )
    from presto.data.tensor_batch import collate_observations_to_v8_batch
    from presto.models.presto_v8 import (
        PrestoV8,
        PrestoV8Config,
        compile_v8_submodules,
    )
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.shared_bank_negatives import SharedBankNegativeEngine
    from presto.training.train_v8 import (
        backward_v8_loss,
        build_v8_optimizer,
        compute_v8_fast_peptide_ms_loss,
        train_step_v8,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[diag] GPU={gpu_name} ({vram_total} GB) torch={torch.__version__}", flush=True)

    rel_dir = Path("/checkpoints") / v16_subdir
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
        f"[diag] Loaded standalone v16 in {time.perf_counter() - t_ld:.1f}s | "
        f"test_accessed={hl.test_accessed}",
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
        list(bulk.group_views_by_columns(["digestion_enzyme"])),
        stream_name="bulk_proteomics_digests",
        stratum_temperature=0.50,
        seed=42,
    )
    rt_pool = StratifiedCyclicPool(
        list(rt.group_views_by_columns(["source", "run_group_id"], min_bucket_size=4)),
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=43,
    )
    im_pool = StratifiedCyclicPool(
        list(im.group_views_by_columns(["source", "run_group_id"], min_bucket_size=4)),
        stream_name="ms_ion_mobility",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        seed=44,
    )
    # Exact Wave J v16 OTF contract (unified 5..40 + 55% parent-length match + 25% flank drop)
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=proteome,
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=0.55,
        k_hard=2,
        hard_pool_size=24,
        mirror_parent_flank_missingness=True,
        matched_flank_dropout_p=0.25,
        apply_to_all_elution_positives=True,
    )
    as_pool = AlleleSwapPool(max_buffer_per_class=512)
    _seed_rng = random.Random(7)
    as_pool.observe_batch(
        [e1[_seed_rng.randrange(len(e1))] for _ in range(256)]
        + [e2[_seed_rng.randrange(len(e2))] for _ in range(256)]
    )

    def _sample_v16_batch(
        rng: random.Random, bs: int, *, include_uniform_elution: bool = True
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        aux_scale = max(1.0, float(bs) / 512.0)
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
            + (
                [mapp[rng.randrange(len(mapp))] for _ in range(16)]
                if mapp and len(mapp) > 0
                else []
            )
            + bulk_pool.sample(rng, n_bk)
            + [yeast[rng.randrange(len(yeast))] for _ in range(int(48 * aux_scale))]
            + [nk[rng.randrange(len(nk))] for _ in range(int(24 * aux_scale))]
            + [tcr_p[rng.randrange(len(tcr_p))] for _ in range(int(16 * aux_scale))]
            + rt_pool.sample(rng, int(32 * aux_scale))
            + im_pool.sample(rng, int(32 * aux_scale))
        )
        as_pool.observe_batch(raw)
        as_grps = as_pool.sample_groups(raw, rng, anchors_per_class=24, negatives_per_anchor=20)
        aug = otf.augment_batch(
            raw,
            rng,
            step=10,
            total_steps=2000,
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
            otf.augment_batch(bulk_pool.sample(rng, n_bpos), rng, step=10, total_steps=2000)
        )
        out_r.extend(rt_pool.sample(rng, max(16, int(round(n_fp * 0.24)))))
        out_r.extend(im_pool.sample(rng, max(16, int(round(n_fp * 0.24)))))
        if ms1 is not None and len(ms1) > 0:
            out_r.extend(
                [ms1[rng.randrange(len(ms1))] for _ in range(max(16, int(round(n_fp * 0.10))))]
            )
        return out_r

    def _build_wave_j_model(size_preset: str) -> PrestoV8:
        if size_preset == "L_15M":
            d_m, n_l, n_h, d_ff = 384, 6, 8, 1536
        else:
            d_m, n_l, n_h, d_ff = 256, 4, 8, 1024
        cfg = PrestoV8Config(
            d_model=d_m,
            n_layers=n_l,
            n_heads=n_h,
            d_ff=d_ff,
            dropout=0.1,
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="binding_groove",
            use_streamlined_groove_surface=True,
            dedicated_ms_encoder=True,
            detach_q5_upstream=True,
            distinct_binding_assay_heads=True,
            topology_gated_aff_offset=True,
            aff_fluor_open_bound=0.5,
            use_dual_processing=True,
            q5_tcr_kir_rim=True,
            direct_pocket_bilinear=True,
            direct_bilinear_rank=16,
            anchor_pinned_bulge=True,
            unified_register_priors=True,
            register_free_energy_mode="occupancy_weighted_pocket_energy",
            boltzmann_kd_residual_bound=0.0,
            physical_mz_im=True,
            topology_split_presentation=True,
            openness_gated_pres_ctx=True,
            thermodynamic_half_life_anchor=True,
            half_life_kinetic_residual_bound=0.45,
            recog_supply_anchor=True,
            recog_peptide_tcr_surface=True,
            separate_lab_digestion=True,
            enable_identity_heads=False,
        )
        return PrestoV8(cfg).to(device)

    def _diag_one(
        tag: str,
        *,
        size_preset: str,
        bs: int,
        use_shared_bank: bool,
        hnm_every: int,
        aux_every: int,
        fast_pms_bs: int,
        micro_cap_init: int,
        timed_steps: int,
        deep_profile: bool = False,
        audit_grads: bool = False,
        fuse_aux_passes: bool = True,
        fuse_shared_bank_phase_a: bool | None = None,
        k_neg: int = 50,
        k_hard: int = 8,
        bank_size: int = 56,
        include_qad_nested: bool = False,
    ) -> dict[str, Any]:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        model = _build_wave_j_model(size_preset)
        n_params = sum(p.numel() for p in model.parameters())
        compiled_mods = compile_v8_submodules(model, mode="default", dynamic=True)
        opt = build_v8_optimizer(
            model,
            optimizer_type="muon_adamw",
            lr=5.6e-4 if bs == 2048 else 8.0e-4,
            adam_beta2=0.95,
            muon_momentum=0.95,
            bilinear_lr_mult=2.5,
            bilinear_weight_decay=0.0,
        )
        rng = random.Random(42)

        sb_engine = (
            SharedBankNegativeEngine(
                otf,
                k_neg=k_neg,
                k_hard=k_hard,
                bank_size_per_class=bank_size,
                n_disjoint_sets=500,
                n_sub_banks=2,
            )
            if use_shared_bank
            else None
        )

        # Build synthetic-free real v16 QAD (12 Cls I + 24 Cls II) & nested (24 Cls II) pairs
        # when benchmarking full Wave J aux parity!
        qad_pool_pairs: list[tuple[Any, Any]] = []
        nest_pool_pairs: list[tuple[Any, Any]] = []
        if include_qad_nested:
            for st_a, n_need in ((a1, 48), (a2, 96)):
                by_p: dict[str, list[Any]] = {}
                for _k in range(min(len(st_a), 8000)):
                    ob = st_a[rng.randrange(len(st_a))]
                    if ob.mhc and ob.value is not None:
                        by_p.setdefault(ob.peptide, []).append(ob)
                for obs_l in by_p.values():
                    if len(obs_l) >= 2 and obs_l[0].mhc[0].groove1 != obs_l[1].mhc[0].groove1:
                        qad_pool_pairs.append((obs_l[0], obs_l[1]))
                        if len(qad_pool_pairs) >= n_need:
                            break
            e2_sample = [e2[rng.randrange(len(e2))] for _ in range(min(len(e2), 4000))]
            e2_by_al: dict[str, list[Any]] = {}
            for ob in e2_sample:
                if ob.mhc and len(ob.mhc) == 1:
                    e2_by_al.setdefault(ob.mhc[0].groove2, []).append(ob)
            for obs_l in e2_by_al.values():
                obs_s = sorted(obs_l, key=lambda x: len(x.peptide))
                for i_s in range(min(len(obs_s), 60)):
                    sh = obs_s[i_s]
                    if len(sh.peptide) < 11:
                        continue
                    for j_l in range(i_s + 1, min(len(obs_s), 120)):
                        lg = obs_s[j_l]
                        if len(lg.peptide) > len(sh.peptide) and sh.peptide in lg.peptide:
                            nest_pool_pairs.append((sh, lg))
                            break
                    if len(nest_pool_pairs) >= 96:
                        break
                if len(nest_pool_pairs) >= 96:
                    break
            print(
                f"[diag] {tag} sampled real v16 qad_pool={len(qad_pool_pairs)} "
                f"nest_pool={len(nest_pool_pairs)}",
                flush=True,
            )

        total_iters = n_warmup + timed_steps
        steps_data = []
        for s_i in range(1, total_iters + 1):
            aug, parents, as_grps, apc_b = _sample_v16_batch(
                rng, bs, include_uniform_elution=(not use_shared_bank)
            )
            fp_rows = _sample_fast_pms(rng, fast_pms_bs)
            steps_data.append((s_i, aug, parents, as_grps, apc_b, fp_rows))

        hnm_ms_l: list[float] = []
        cpu_coll_ms_l: list[float] = []
        gpu_train_ms_l: list[float] = []
        overlapped_ms_l: list[float] = []
        vram_alloc_l: list[float] = []
        vram_res_l: list[float] = []
        main_rows_l: list[int] = []
        sup_rows_l: list[int] = []
        sb_upair_l: list[int] = []
        sb_upres_l: list[int] = []
        sb_udec_l: list[int] = []
        sb_hard_l: list[int] = []
        bkt_gather_hits = 0
        bkt_gather_total = 0
        loss_trace: list[dict[str, float]] = []
        frames_after_warmup = 0
        micro_cap = micro_cap_init
        poller = _NvidiaSmiPoller(interval_ms=50)
        poller_summary: dict[str, Any] | None = None
        grad_report: dict[str, Any] | None = None
        phase_ab_align: dict[str, Any] | None = None
        subphase_breakdown: dict[str, Any] | None = None
        profiler_report: dict[str, Any] | None = None

        # Real overlapped async CPU prefetcher (matches production StepPrefetcher!)
        def _prep_step_cpu(
            s_i: int,
            aug_r: list[Any],
            parents_r: list[Any],
            do_hnm_flag: bool,
        ) -> tuple[list[Any], Any, Any, float]:
            t_c = time.perf_counter()
            b_use = list(aug_r)
            if not use_shared_bank and not do_hnm_flag:
                c_dec, _ = otf.sample_cached_hard_decoys(
                    parents_r, random.Random(1000 + s_i), k_hard_override=2
                )
                b_use.extend(c_dec)
            sb_out_c = (
                sb_engine.build_collated_bank(
                    b_use,
                    model,
                    random.Random(2000 + s_i),
                    step=s_i,
                    total_steps=2000,
                    pin_memory=True,
                    training=True,
                )
                if (use_shared_bank and sb_engine is not None)
                else None
            )
            coll_out_c = (
                collate_observations_to_v8_batch(
                    b_use,
                    model,
                    receptors=("CD8", "CD4", "coreceptor_independent"),
                    compute_receptors=True,
                    training=True,
                    pin_memory=True,
                )
                if (use_shared_bank or not do_hnm_flag)
                else None
            )
            return b_use, sb_out_c, coll_out_c, (time.perf_counter() - t_c) * 1000.0

        prefetch_wait_ms_l: list[float] = []
        pool_exec = ThreadPoolExecutor(max_workers=1)
        pending_fut: Future[tuple[list[Any], Any, Any, float]] | None = None

        def _submit_next(next_idx: int) -> Future[tuple[list[Any], Any, Any, float]] | None:
            if next_idx >= len(steps_data):
                return None
            ns_i, n_aug, n_par, _, _, _ = steps_data[next_idx]
            n_hnm = (not use_shared_bank) and ((hnm_every <= 1) or (((ns_i - 1) % hnm_every) == 0))
            if not use_shared_bank and n_hnm:
                return None
            return pool_exec.submit(_prep_step_cpu, ns_i, n_aug, n_par, n_hnm)

        pending_fut = _submit_next(0)
        try:
            for idx, (s_i, aug, parents, as_grps, apc_b, fp_rows) in enumerate(steps_data):
                if idx == n_warmup:
                    frames_after_warmup = int(
                        torch._dynamo.utils.counters["frames"].get("total", 0)
                    )
                    poller.start()

                do_aux = (aux_every <= 1) or (((s_i - 1) % aux_every) == 0)
                aux_m = float(min(aux_every, 4)) if do_aux else 0.0
                torch.cuda.reset_peak_memory_stats()

                t_step_wall = time.perf_counter()
                dt_hnm = 0.0
                dt_wait = 0.0
                if pending_fut is not None:
                    t_w0 = time.perf_counter()
                    batch_use, sb_b, coll_b, dt_coll = pending_fut.result()
                    dt_wait = (time.perf_counter() - t_w0) * 1000.0
                    pending_fut = None
                else:
                    # Sync HNM step (legacy J0 only)
                    t_h = time.perf_counter()
                    batch_use = list(aug)
                    h_dec, _ = otf.select_hard_decoys_shared_bank(
                        model,
                        parents,
                        random.Random(1000 + s_i),
                        shared_bank_size=128,
                        prefilter_topk=24,
                        amp_bfloat16=True,
                        k_hard_override=2,
                    )
                    batch_use.extend(h_dec)
                    dt_hnm = _sync_ms(t_h)
                    t_c = time.perf_counter()
                    sb_b = None
                    coll_b = collate_observations_to_v8_batch(
                        batch_use,
                        model,
                        receptors=("CD8", "CD4", "coreceptor_independent"),
                        compute_receptors=True,
                        training=True,
                        pin_memory=True,
                    )
                    dt_coll = (time.perf_counter() - t_c) * 1000.0

                # Kick off next step CPU prep in parallel with THIS GPU step!
                if idx + 1 < len(steps_data):
                    pending_fut = _submit_next(idx + 1)

                # Stop hardware poller right before post-loop diagnostic audits
                t_tr = time.perf_counter()
                step_m: dict[str, float] = {}
                for _oom_try in range(3):
                    try:
                        step_m = train_step_v8(
                            model,
                            opt,
                            batch_use,
                            neg_focal_gamma=0.0,
                            elution_listwise_weight=0.25,
                            quant_pairwise_weight=0.35,
                            docking_loss_weight=0.25,
                            tcell_rank_weight=0.15,
                            split_affinity_by_class=True,
                            tcell_mod_l2_weight=0.03 if include_qad_nested else 0.0,
                            aff_offset_l2_weight=0.02 if include_qad_nested else 0.0,
                            enzyme_contrast_weight=0.10 * aux_m,
                            nested_sister_pairs=(
                                nest_pool_pairs[:24] if (include_qad_nested and do_aux) else ()
                            ),
                            nested_consistency_weight=0.15 * aux_m if include_qad_nested else 0.0,
                            quant_allele_diff_pairs=(
                                qad_pool_pairs[:36] if (include_qad_nested and do_aux) else ()
                            ),
                            quant_allele_diff_weight=0.20 * aux_m if include_qad_nested else 0.0,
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
                            collated_batch=coll_b,
                            shared_bank_batch=sb_b,
                            shared_bank_engine=sb_engine,
                            fuse_aux_passes=fuse_aux_passes,
                            fuse_shared_bank_phase_a=fuse_shared_bank_phase_a,
                        )
                        break
                    except torch.OutOfMemoryError:
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        micro_cap = (
                            max(4096, len(batch_use) // 2) if micro_cap == 0 else micro_cap // 2
                        )
                        print(f"[diag] {tag} OOM -> micro_cap={micro_cap}", flush=True)
                dt_tr = _sync_ms(t_tr)
                dt_tot = (time.perf_counter() - t_step_wall) * 1000.0
                pk_alloc = torch.cuda.max_memory_allocated() / (1024**3)
                pk_res = torch.cuda.max_memory_reserved() / (1024**3)

                if use_shared_bank:
                    bkt_gather_total += 1
                    if getattr(model, "_last_bind_used_bkt_gather", False):
                        bkt_gather_hits += 1

                loss_trace.append(
                    {
                        "step": float(s_i),
                        "loss_total": round(float(step_m.get("loss_total", 0.0)), 4),
                        "loss_elution": round(float(step_m.get("loss_elution", 0.0)), 4),
                        "loss_sb_infonce": round(float(step_m.get("loss_sb_infonce", 0.0)), 4),
                        "loss_affinity": round(float(step_m.get("loss_affinity", 0.0)), 4),
                        "loss_stability": round(float(step_m.get("loss_stability", 0.0)), 4),
                        "loss_tcell": round(float(step_m.get("loss_tcell", 0.0)), 4),
                        "loss_fast_pms": round(float(step_m.get("loss_fast_peptide_ms", 0.0)), 4),
                        "sb_hard_pushed": float(step_m.get("sb_hard_pushed", 0.0)),
                        "gpu_ms": round(dt_tr, 1),
                        "wait_ms": round(dt_wait, 1),
                        "vram_gb": round(pk_alloc, 2),
                    }
                )

                if idx >= n_warmup:
                    hnm_ms_l.append(dt_hnm)
                    cpu_coll_ms_l.append(dt_coll)
                    prefetch_wait_ms_l.append(dt_wait)
                    gpu_train_ms_l.append(dt_tr)
                    overlapped_ms_l.append(dt_tot)
                    vram_alloc_l.append(pk_alloc)
                    vram_res_l.append(pk_res)
                    main_rows_l.append(len(batch_use))
                    n_sb_slots = int(sb_b.pos_neg_valid.sum().item()) if sb_b is not None else 0
                    sup_rows_l.append(len(batch_use) + len(fp_rows) + n_sb_slots)
                    if sb_b is not None:
                        sb_upair_l.append(int(sb_b.binding.n_cands))
                        sb_upres_l.append(int(sb_b.pres_pair_idx.numel()))
                        sb_udec_l.append(len(sb_b.unique_decoys))
                        sb_hard_l.append(int(sb_b.n_hard_assigned))

                if idx == total_iters - 1:
                    poller_summary = poller.stop_and_summarize()
                    if audit_grads:

                        class _NoOpOpt(torch.optim.Optimizer):
                            def __init__(self, params: Any) -> None:
                                super().__init__(params, {})

                            def step(self, closure: Any = None) -> Any:
                                return None

                        noop_opt = _NoOpOpt(model.parameters())
                        model.zero_grad(set_to_none=True)
                        _orig_zg = noop_opt.zero_grad
                        _zg_calls = [0]

                        def _keep_grads_zg(
                            *args: Any,
                            _calls: list[int] = _zg_calls,
                            _orig: Any = _orig_zg,
                            **kwargs: Any,
                        ) -> None:
                            _calls[0] += 1
                            if _calls[0] == 1:
                                _orig(*args, **kwargs)

                        noop_opt.zero_grad = _keep_grads_zg  # type: ignore[method-assign]
                        train_step_v8(
                            model,
                            noop_opt,
                            batch_use,
                            neg_focal_gamma=0.0,
                            elution_listwise_weight=0.25,
                            quant_pairwise_weight=0.35,
                            docking_loss_weight=0.25,
                            tcell_rank_weight=0.15,
                            split_affinity_by_class=True,
                            enzyme_contrast_weight=0.10,
                            apc_contrast_rows=apc_b,
                            apc_contrast_weight=0.30,
                            allele_swap_groups=as_grps,
                            allele_swap_weight=0.25,
                            coreceptor_swap_weight=0.08,
                            tcr_infonce_weight=0.15,
                            fast_peptide_ms_rows=fp_rows,
                            fast_peptide_ms_weight=0.35,
                            micro_batch_max_rows=micro_cap,
                            use_bf16=True,
                            collated_batch=coll_b,
                            shared_bank_batch=sb_b,
                            shared_bank_engine=None,
                        )
                        grad_report = _collect_grad_flow(model)
                        model.zero_grad(set_to_none=True)

                        if use_shared_bank and sb_b is not None and sb_b.pos_collated is not None:
                            target_mods = (
                                "encoder",
                                "groove_surface_encoder",
                                "binding_sliding_head",
                                "pres_interact",
                                "ms_backbone_flyability",
                            )

                            def _snap_mod_vecs(
                                _mods: tuple[str, ...] = target_mods,
                            ) -> dict[str, torch.Tensor]:
                                vecs: dict[str, list[torch.Tensor]] = {m: [] for m in _mods}
                                for nm, pm in model.named_parameters():
                                    cm = _classify_param_module(nm)
                                    if cm in vecs and pm.grad is not None:
                                        vecs[cm].append(pm.grad.detach().float().reshape(-1))
                                return {
                                    m: (torch.cat(v) if v else torch.zeros(1, device=device))
                                    for m, v in vecs.items()
                                }

                            model.zero_grad(set_to_none=True)
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                pos_out = model.forward_collated(
                                    sb_b.pos_collated, return_shared_bank_cache=True
                                )
                                pos_mu = pos_out["primary_mu"]
                                loss_a = F.binary_cross_entropy_with_logits(
                                    pos_mu, torch.ones_like(pos_mu)
                                )
                            backward_v8_loss(loss_a)
                            vecs_a = _snap_mod_vecs()

                            model.zero_grad(set_to_none=True)
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                                pos_out2 = model.forward_collated(
                                    sb_b.pos_collated, return_shared_bank_cache=True
                                )
                                sb_out2 = model.forward_shared_bank_decoys(
                                    sb_b,
                                    main_out=pos_out2,
                                    cache_indexed_by_pos_slot=True,
                                    pair_chunk_size=8192,
                                    pres_chunk_size=131072,
                                )
                                neg_mu = sb_out2["neg_obs_logits"]
                                val_sb = sb_out2["pos_neg_valid"]
                                k_sb = max(1, int(neg_mu.size(1)))
                                w_eff = (
                                    sb_out2["pos_neg_weight"].to(dtype=neg_mu.dtype)
                                    * val_sb.to(dtype=neg_mu.dtype)
                                    * (8.0 / max(8.0, float(k_sb)))
                                )
                                loss_b_bce = (
                                    F.binary_cross_entropy_with_logits(
                                        neg_mu, torch.zeros_like(neg_mu), reduction="none"
                                    )
                                    * w_eff
                                ).sum() / max(
                                    1.0, float(pos_mu.numel()) + float(w_eff.sum().item())
                                )
                                all_l = torch.cat(
                                    [
                                        pos_out2["primary_mu"].unsqueeze(1),
                                        neg_mu.masked_fill(~val_sb, -1e4),
                                    ],
                                    dim=1,
                                )
                                loss_b_nce = F.cross_entropy(
                                    all_l.float(),
                                    torch.zeros(all_l.size(0), dtype=torch.long, device=device),
                                )
                                loss_b = loss_b_bce + 0.25 * loss_b_nce
                            backward_v8_loss(loss_b)
                            vecs_b = _snap_mod_vecs()
                            model.zero_grad(set_to_none=True)

                            phase_ab_align = {}
                            for m in target_mods:
                                va, vb = vecs_a[m], vecs_b[m]
                                na = float(va.norm().item())
                                nb = float(vb.norm().item())
                                cos = (
                                    float(
                                        F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item()
                                    )
                                    if (na > 0 and nb > 0)
                                    else 0.0
                                )
                                phase_ab_align[m] = {
                                    "norm_pos_phaseA": round(na, 4),
                                    "norm_sb_phaseB": round(nb, 4),
                                    "ratio_B_over_A": round(nb / max(1e-8, na), 3),
                                    "cos_sim_A_vs_B": round(cos, 4),
                                }

                    if deep_profile and sb_b is not None and sb_b.pos_collated is not None:
                        model.zero_grad(set_to_none=True)
                        t0 = time.perf_counter()
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            o_main = model.forward_collated(coll_b)
                        ms_phase_a_fwd = _sync_ms(t0)
                        t0 = time.perf_counter()
                        backward_v8_loss(o_main["primary_mu"].sum())
                        ms_phase_a_bwd = _sync_ms(t0)
                        model.zero_grad(set_to_none=True)

                        t0 = time.perf_counter()
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            o_pos = model.forward_collated(
                                sb_b.pos_collated, return_shared_bank_cache=True
                            )
                        ms_sb_pos_fwd = _sync_ms(t0)

                        t0 = time.perf_counter()
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            o_sb = model.forward_shared_bank_decoys(
                                sb_b,
                                main_out=o_pos,
                                cache_indexed_by_pos_slot=True,
                                pair_chunk_size=8192,
                                pres_chunk_size=131072,
                            )
                        ms_sb_fwd = _sync_ms(t0)
                        t0 = time.perf_counter()
                        backward_v8_loss(o_sb["neg_obs_logits"].sum() + o_pos["primary_mu"].sum())
                        ms_sb_bwd = _sync_ms(t0)

                        # Measure exact MuonAdamW optimizer step latency (with live gradients!)
                        t0 = time.perf_counter()
                        opt.step()
                        ms_opt_step = _sync_ms(t0)
                        model.zero_grad(set_to_none=True)

                        sl_h = getattr(model, "q0_sliding_head", None)
                        db_m = getattr(sl_h, "direct_bilinear", None) if sl_h is not None else None
                        used_gmm_sp = bool(getattr(sl_h, "_last_softpocket_used_grouped_mm", False))
                        used_gmm_db = bool(getattr(db_m, "_last_used_grouped_mm", False))

                        t0 = time.perf_counter()
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            fl_pms, _ = compute_v8_fast_peptide_ms_loss(
                                model, fp_rows, defer_metric_sync=True
                            )
                        if fl_pms is not None:
                            backward_v8_loss(fl_pms)
                        ms_fast_pms = _sync_ms(t0)
                        model.zero_grad(set_to_none=True)

                        u_pairs = sb_b.binding.unique_pairs
                        chunk_info = []
                        for s0 in range(0, len(u_pairs), 8192):
                            sl = u_pairs[s0 : s0 + 8192]
                            ls = [len(p[0]) for p in sl]
                            chunk_info.append(
                                {
                                    "n": len(sl),
                                    "min_p": min(ls),
                                    "max_p": max(ls),
                                    "windows": max(1, max(ls) - 8),
                                }
                            )

                        subphase_breakdown = {
                            "cpu_async_build_sb_and_collate_ms": round(dt_coll, 1),
                            "phase_a_main_fwd_ms": round(ms_phase_a_fwd, 1),
                            "phase_a_main_bwd_ms": round(ms_phase_a_bwd, 1),
                            "phase_b_pos_fwd_ms": round(ms_sb_pos_fwd, 1),
                            "phase_b_sb_fwd_ms": round(ms_sb_fwd, 1),
                            "phase_b_sb_bwd_ms": round(ms_sb_bwd, 1),
                            "fast_pms_fwd_bwd_ms": round(ms_fast_pms, 1),
                            "muon_adamw_opt_step_ms": round(ms_opt_step, 1),
                            "softpocket_used_grouped_mm": used_gmm_sp,
                            "direct_bilinear_used_grouped_mm": used_gmm_db,
                            "sb_binding_chunks": chunk_info,
                        }

                        torch.cuda.synchronize()
                        t_pw0 = time.perf_counter()
                        with torch_profile(
                            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            record_shapes=False,
                            profile_memory=False,
                        ) as prof:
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
                                enzyme_contrast_weight=0.0,
                                apc_contrast_rows=(),
                                allele_swap_groups=(),
                                coreceptor_swap_weight=0.0,
                                tcr_infonce_weight=0.0,
                                fast_peptide_ms_rows=fp_rows,
                                fast_peptide_ms_weight=0.35,
                                micro_batch_max_rows=micro_cap,
                                use_bf16=True,
                                collated_batch=coll_b,
                                shared_bank_batch=sb_b,
                                shared_bank_engine=None,
                            )
                        prof_wall_ms = _sync_ms(t_pw0)
                        k_avgs = prof.key_averages()
                        total_self_cuda_ms = (
                            sum(float(e.self_device_time_total) for e in k_avgs) / 1000.0
                        )
                        total_self_cpu_ms = (
                            sum(float(e.self_cpu_time_total) for e in k_avgs) / 1000.0
                        )
                        top_cuda = sorted(
                            k_avgs, key=lambda e: float(e.self_device_time_total), reverse=True
                        )[:14]
                        profiler_report = {
                            "profiled_wall_ms": round(prof_wall_ms, 1),
                            "sum_self_cuda_ms": round(total_self_cuda_ms, 1),
                            "sum_self_cpu_ms": round(total_self_cpu_ms, 1),
                            "cuda_busy_ratio_pct": round(
                                100.0 * total_self_cuda_ms / max(1.0, prof_wall_ms), 1
                            ),
                            "top_cuda_ops": [
                                {
                                    "op": str(e.key)[:64],
                                    "calls": int(e.count),
                                    "self_cuda_ms": round(
                                        float(e.self_device_time_total) / 1000.0, 2
                                    ),
                                    "pct_cuda": round(
                                        100.0
                                        * (float(e.self_device_time_total) / 1000.0)
                                        / max(1e-3, total_self_cuda_ms),
                                        1,
                                    ),
                                    "self_cpu_ms": round(float(e.self_cpu_time_total) / 1000.0, 2),
                                }
                                for e in top_cuda
                            ],
                        }
        finally:
            pool_exec.shutdown(wait=False)

        if poller_summary is None:
            poller_summary = poller.stop_and_summarize()

        frames_end = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        avg_ov = statistics.mean(overlapped_ms_l)
        med_ov = statistics.median(overlapped_ms_l)
        avg_gpu = statistics.mean(gpu_train_ms_l)
        avg_cpu = statistics.mean(cpu_coll_ms_l)
        avg_hnm = statistics.mean(hnm_ms_l)
        n_e1_step = max(1, int(round(bs * 0.25)))
        steps_1ep = int(round(len(e1) / n_e1_step))
        hrs_2k = (2000 * (avg_ov / 1000.0)) / 3600.0
        hrs_1ep = (steps_1ep * (avg_ov / 1000.0)) / 3600.0

        res = {
            "tag": tag,
            "size_preset": size_preset,
            "params": n_params,
            "bs": bs,
            "use_shared_bank": use_shared_bank,
            "micro_cap_final": micro_cap,
            "avg_overlapped_step_ms": round(avg_ov, 1),
            "med_overlapped_step_ms": round(med_ov, 1),
            "avg_gpu_step_ms": round(avg_gpu, 1),
            "avg_cpu_collate_ms": round(avg_cpu, 1),
            "avg_prefetch_wait_ms": round(statistics.mean(prefetch_wait_ms_l), 1),
            "avg_sync_hnm_ms": round(avg_hnm, 1),
            "cpu_hidden_margin_ms": round(avg_gpu - avg_cpu, 1),
            "primary_examples_per_sec": round(bs / (avg_ov / 1000.0), 1),
            "supervised_rows_per_sec": round(statistics.mean(sup_rows_l) / (avg_ov / 1000.0), 1),
            "avg_main_rows": round(statistics.mean(main_rows_l), 1),
            "avg_supervised_rows": round(statistics.mean(sup_rows_l), 1),
            "sb_avg_u_decoys": round(statistics.mean(sb_udec_l), 1) if sb_udec_l else 0.0,
            "sb_avg_u_pair": round(statistics.mean(sb_upair_l), 1) if sb_upair_l else 0.0,
            "sb_avg_u_pres": round(statistics.mean(sb_upres_l), 1) if sb_upres_l else 0.0,
            "sb_avg_hard_assigned": round(statistics.mean(sb_hard_l), 1) if sb_hard_l else 0.0,
            "sb_bkt_gather_hits": f"{bkt_gather_hits}/{bkt_gather_total}",
            "peak_vram_alloc_gb": round(max(vram_alloc_l), 2),
            "peak_vram_reserved_gb": round(max(vram_res_l), 2),
            "peak_vram_pct": round(100.0 * max(vram_res_l) / max(1.0, vram_total), 1),
            "dynamo_frames_warmup": frames_after_warmup,
            "dynamo_post_warmup_delta": frames_end - frames_after_warmup,
            "est_hrs_2k_steps": round(hrs_2k, 2),
            "est_usd_2k_steps": round(hrs_2k * 3.95, 2),
            "steps_1_class1_ep": steps_1ep,
            "est_hrs_1_class1_ep": round(hrs_1ep, 2),
            "est_usd_1_class1_ep": round(hrs_1ep * 3.95, 2),
            "gpu_hardware_occupancy": poller_summary,
            "compiled_mods": compiled_mods,
            "loss_trace": loss_trace if deep_profile else loss_trace[-4:],
            "grad_flow": grad_report,
            "phase_ab_grad_alignment": phase_ab_align,
            "subphase_breakdown": subphase_breakdown,
            "torch_profiler": profiler_report,
        }
        print(
            f"[diag] {tag}: step={res['avg_overlapped_step_ms']}ms "
            f"(gpu={res['avg_gpu_step_ms']}ms, cpu_async={res['avg_cpu_collate_ms']}ms, "
            f"hnm={res['avg_sync_hnm_ms']}ms) | vram={res['peak_vram_alloc_gb']}/{vram_total}GB "
            f"(res={res['peak_vram_reserved_gb']}GB) | "
            f"SM={poller_summary.get('sm_util_mean_pct')}% "
            f"HBM={poller_summary.get('hbm_util_mean_pct')}% "
            f"Pwr={poller_summary.get('power_mean_w')}W | "
            f"sup_rows/s={res['supervised_rows_per_sec']} | "
            f"2k={res['est_hrs_2k_steps']}h (${res['est_usd_2k_steps']}) | "
            f"1ep={res['est_hrs_1_class1_ep']}h (${res['est_usd_1_class1_ep']}) | "
            f"bkt={res['sb_bkt_gather_hits']} dynamo_delta={res['dynamo_post_warmup_delta']}",
            flush=True,
        )
        return res

    if compare_fused_aux:
        results = [
            _diag_one(
                "J1_v7_hopper_fused",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=10240,
                timed_steps=10,
                deep_profile=True,
                audit_grads=True,
                fuse_aux_passes=True,
                fuse_shared_bank_phase_a=True,
                include_qad_nested=True,
            ),
            _diag_one(
                "J2_v7_64x_hopper_fused",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=10240,
                timed_steps=8,
                deep_profile=False,
                audit_grads=False,
                fuse_aux_passes=True,
                fuse_shared_bank_phase_a=True,
                k_neg=64,
                k_hard=10,
                bank_size=70,
                include_qad_nested=True,
            ),
            _diag_one(
                "J5_v7_L15M_hopper_fused",
                size_preset="L_15M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=5568,
                timed_steps=8,
                deep_profile=False,
                audit_grads=False,
                fuse_aux_passes=True,
                fuse_shared_bank_phase_a=False,
                include_qad_nested=True,
            ),
        ]
    elif quick_j1_only:
        results = [
            _diag_one(
                "J0_fast_10x_bs2048",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=False,
                hnm_every=4,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=14336,
                timed_steps=6,
                deep_profile=False,
                audit_grads=False,
            ),
            _diag_one(
                "J1_v5_sb50x_bs2048",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=10240,
                timed_steps=8,
                deep_profile=True,
                audit_grads=False,
            ),
        ]
    else:
        results = [
            _diag_one(
                "J0_fast_10x_bs2048",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=False,
                hnm_every=4,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=10240,
                timed_steps=n_timed,
                deep_profile=False,
                audit_grads=True,
            ),
            _diag_one(
                "J1_v4_sb50x_bs2048",
                size_preset="M_5.3M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=10240,
                timed_steps=n_timed_j1,
                deep_profile=True,
                audit_grads=True,
            ),
            _diag_one(
                "J5_L15M_sb50x_bs2048",
                size_preset="L_15M",
                bs=2048,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=1024,
                micro_cap_init=5568,
                timed_steps=n_timed,
                deep_profile=False,
                audit_grads=False,
            ),
            _diag_one(
                "J7_sb50x_bs4096",
                size_preset="M_5.3M",
                bs=4096,
                use_shared_bank=True,
                hnm_every=0,
                aux_every=4,
                fast_pms_bs=2048,
                micro_cap_init=10240,
                timed_steps=n_timed,
                deep_profile=False,
                audit_grads=False,
            ),
        ]
    return {
        "gpu": gpu_name,
        "vram_total_gb": vram_total,
        "dataset": v16_subdir,
        "test_accessed": bool(hl.test_accessed),
        "n_elut_i_train": len(e1),
        "results": results,
    }


@app.local_entrypoint()
def main(
    v16_subdir: str = "2026-12-28_hitlist-v16-open-release",
    out_json: str = str(DEFAULT_OUT_JSON),
    n_warmup: int = 3,
    n_timed: int = 8,
    n_timed_j1: int = 12,
    quick_j1_only: bool = False,
    compare_fused_aux: bool = False,
) -> None:
    payload = run_v16_h100_diagnostic.remote(
        v16_subdir=v16_subdir,
        n_warmup=n_warmup,
        n_timed=n_timed,
        n_timed_j1=n_timed_j1,
        quick_j1_only=quick_j1_only,
        compare_fused_aux=compare_fused_aux,
    )
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[diag] Saved full H100! diagnostic report to {out_p}", flush=True)
