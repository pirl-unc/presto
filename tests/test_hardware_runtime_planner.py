"""Comprehensive multi-hardware planner, edge-case correctness, and inference parity tests."""

from __future__ import annotations

from dataclasses import asdict, replace
import math
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.inference.v9_unified import (
    CellState,
    PrestoV9Unified,
    Question,
    Sample,
    V9_OUTPUT_UNITS,
)
from presto.models.execution_policy import (
    HardwareProfile,
    HardwareRuntimePlanner,
    ModelWorkloadSpec,
    resolve_binding_compute_policy,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine
from presto.training.v8_helpers import AdaptiveMicrobatchController
from presto.training.train_v8 import build_v8_optimizer, train_step_v8

_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_DR1_A = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_B = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGV"
    "GESFTVQRRV"
)
_TCR_A = (
    "KQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLC"
    "AVRPTSGGSYIPTFGRGTSLIVHP"
)
_TCR_B = (
    "GVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCA"
    "SSYVGNTGELFFGEGSRLTVL"
)


def _hw(
    name: str,
    *,
    device_type: Literal["cuda", "mps", "cpu"] = "cuda",
    sm: tuple[int, int] = (9, 0),
    vram_gb: float = 80.0,
    cpu_count: int = 16,
) -> HardwareProfile:
    is_cuda = device_type == "cuda"
    sm_maj, sm_min = sm if is_cuda else (0, 0)
    bf16 = is_cuda and sm_maj >= 8
    fp16 = is_cuda and sm_maj >= 7
    return HardwareProfile(
        device_type=device_type,
        device_index=0 if is_cuda else None,
        device_name=name,
        sm_major=sm_maj,
        sm_minor=sm_min,
        total_vram_gb=vram_gb,
        cpu_count=cpu_count,
        supports_bf16=bf16,
        supports_fp16=fp16,
        supports_tf32=is_cuda and sm_maj >= 8,
        supports_grouped_mm=is_cuda and sm_maj >= 8,
        supports_fused_adamw=is_cuda,
        supports_pin_memory=is_cuda,
        supports_torch_compile=is_cuda and sm_maj >= 7,
    )


def _mhc_a2() -> MHCInput:
    return MHCInput(groove1=_A2_G1, groove2=_A2_G2, mhc_class="I", species1="human")


def _mhc_dr1() -> MHCInput:
    return MHCInput(groove1=_DR1_A, groove2=_DR1_B, mhc_class="II", species1="human")


def _small_v8(q0_arch: str = "sliding_softpocket_fixed", seed: int = 17) -> PrestoV8:
    torch.manual_seed(seed)
    cfg = PrestoV8Config.from_flat(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        groove_topology_dropout_p=0.0,
        dedicated_ms_encoder=True,
        groove_grid_mode="imgt_surface98",
    )
    return PrestoV8(cfg)


def test_hardware_planner_matrix_monotonicity_and_precision_gating() -> None:
    """Planner scales monotonically across 7 hardware profiles x 4 model widths with zero cliffs."""
    profiles = {
        "cpu": _hw("CPU", device_type="cpu", vram_gb=0.0, cpu_count=8),
        "mps": _hw("Apple M3 Max", device_type="mps", vram_gb=16.0, cpu_count=12),
        "t4": _hw("Tesla T4", sm=(7, 5), vram_gb=16.0, cpu_count=8),
        "l4": _hw("NVIDIA L4", sm=(8, 9), vram_gb=24.0, cpu_count=8),
        "a100_40": _hw("A100-SXM4-40GB", sm=(8, 0), vram_gb=40.0, cpu_count=12),
        "h100": _hw("NVIDIA H100 80GB HBM3", sm=(9, 0), vram_gb=80.0, cpu_count=16),
        "h200": _hw("NVIDIA H200 141GB HBM3e", sm=(9, 0), vram_gb=141.0, cpu_count=24),
    }
    workloads = {
        "S_2.6M": ModelWorkloadSpec(d_model=128, n_layers=2, d_ff=512),
        "M_5.3M": ModelWorkloadSpec(d_model=256, n_layers=4, d_ff=1024),
        "L_15M": ModelWorkloadSpec(d_model=384, n_layers=6, d_ff=1536),
        "XL_32M": ModelWorkloadSpec(d_model=512, n_layers=8, d_ff=2048),
    }

    # 1. Precision & feature gating across all hardware profiles
    for pname, hw in profiles.items():
        tr = HardwareRuntimePlanner.plan_training(hardware=hw, workload=workloads["M_5.3M"])
        inf = HardwareRuntimePlanner.plan_inference(hardware=hw, workload=workloads["M_5.3M"])
        assert tr.summary() and inf.summary()
        if pname in ("l4", "a100_40", "h100", "h200"):
            assert tr.amp_mode == "bf16" and tr.use_bf16 and not tr.use_grad_scaler
            assert inf.amp_mode == "bf16" and inf.use_autocast
            assert tr.use_fused_adamw and tr.pin_memory and tr.allow_torch_compile
        elif pname == "t4":
            assert tr.amp_mode == "fp16" and tr.use_fp16 and tr.use_grad_scaler
            assert inf.amp_mode == "fp16" and inf.use_autocast
            assert tr.use_fused_adamw and tr.pin_memory and tr.allow_torch_compile
            tr_nofp16 = HardwareRuntimePlanner.plan_training(
                hardware=hw, workload=workloads["M_5.3M"], allow_fp16=False
            )
            assert tr_nofp16.amp_mode == "fp32" and not tr_nofp16.use_grad_scaler
        else:  # cpu, mps
            assert tr.amp_mode == "fp32" and not tr.use_bf16 and not tr.use_fp16
            assert not tr.use_grad_scaler and not tr.use_fused_adamw
            assert not tr.pin_memory and not tr.allow_torch_compile
            assert inf.amp_mode == "fp32" and not inf.use_autocast and not inf.pin_memory

    # 2. Monotonic scaling with CUDA VRAM for every model preset
    cuda_order = ("t4", "l4", "a100_40", "h100", "h200")
    for wname, wl in workloads.items():
        tr_plans = [
            HardwareRuntimePlanner.plan_training(hardware=profiles[p], workload=wl)
            for p in cuda_order
        ]
        inf_plans = [
            HardwareRuntimePlanner.plan_inference(hardware=profiles[p], workload=wl)
            for p in cuda_order
        ]
        for a, b in zip(tr_plans[:-1], tr_plans[1:], strict=True):
            assert b.initial_micro_cap >= a.initial_micro_cap, (wname, a, b)
            assert b.sb_pair_chunk_size >= a.sb_pair_chunk_size, (wname, a, b)
            assert b.sb_cand_budget >= a.sb_cand_budget, (wname, a, b)
            assert b.binding.sliding_pocket_chunk_train >= a.binding.sliding_pocket_chunk_train
        for a, b in zip(inf_plans[:-1], inf_plans[1:], strict=True):
            assert b.row_batch_size >= a.row_batch_size, (wname, a, b)
            assert b.panel_batch_size >= a.panel_batch_size, (wname, a, b)

    # 3. Inverse monotonic scaling with model width on every CUDA GPU
    width_order = ("S_2.6M", "M_5.3M", "L_15M", "XL_32M")
    for pname in cuda_order:
        tr_w = [
            HardwareRuntimePlanner.plan_training(hardware=profiles[pname], workload=workloads[w])
            for w in width_order
        ]
        for small_p, large_p in zip(tr_w[:-1], tr_w[1:], strict=True):
            assert small_p.initial_micro_cap >= large_p.initial_micro_cap, (pname, small_p, large_p)
            assert small_p.sb_cand_budget >= large_p.sb_cand_budget, (pname, small_p, large_p)
            assert (
                small_p.binding.sliding_pocket_chunk_train
                >= large_p.binding.sliding_pocket_chunk_train
            )

    # 4. Exact H100 v7 sweet-spot anchors & H100-L / H200 unlock
    h100_m = HardwareRuntimePlanner.plan_training(
        hardware=profiles["h100"], workload=replace(workloads["M_5.3M"], uses_shared_bank=True)
    )
    assert h100_m.binding.sliding_pocket_chunk_train == 16384
    assert h100_m.binding.sliding_ffn_chunk_train == 32768
    assert h100_m.sb_pair_chunk_size == 8192
    assert h100_m.sb_cand_budget == 49152
    assert h100_m.sb_skip_ckpt_budget == 65536
    assert h100_m.fuse_shared_bank_phase_a_max_rows == 12288
    assert h100_m.should_fuse_shared_bank_phase_a(5866, 1)
    assert h100_m.should_fuse_shared_bank_phase_a(11476, 1)
    assert not h100_m.should_fuse_shared_bank_phase_a(14000, 1)
    assert not h100_m.should_fuse_shared_bank_phase_a(2048, 2)
    assert h100_m.initial_micro_cap == 12288
    assert h100_m.aimd_target_high == 0.92

    h100_l = HardwareRuntimePlanner.plan_training(
        hardware=profiles["h100"], workload=replace(workloads["L_15M"], uses_shared_bank=True)
    )
    assert h100_l.should_fuse_shared_bank_phase_a(5866, 1)
    assert not h100_l.should_fuse_shared_bank_phase_a(8000, 1)
    assert h100_l.sb_skip_ckpt_budget == 24576
    assert h100_l.sb_cand_budget == 32768
    assert h100_l.initial_micro_cap >= 5738

    h200_l = HardwareRuntimePlanner.plan_training(
        hardware=profiles["h200"], workload=workloads["L_15M"]
    )
    assert h200_l.should_fuse_shared_bank_phase_a(11500, 1)
    assert h200_l.sb_cand_budget == 49152
    h200_m = HardwareRuntimePlanner.plan_training(
        hardware=profiles["h200"], workload=workloads["M_5.3M"]
    )
    assert h200_m.should_fuse_shared_bank_phase_a(16000, 1)

    # 5. Architecture overhead awareness
    wl_g1 = ModelWorkloadSpec(d_model=256, n_layers=4, binding_arch="sliding_softpocket_fixed")
    wl_g2 = ModelWorkloadSpec(d_model=256, n_layers=4, binding_arch="sliding_bidirectional")
    wl_g3 = ModelWorkloadSpec(d_model=256, n_layers=4, binding_arch="pairformer_monotone_dp")
    assert (
        wl_g3.effective_memory_scale > wl_g2.effective_memory_scale > wl_g1.effective_memory_scale
    )

    # 6. Geometric OOM backoff disables skip-ckpt at L1, preserves Phase-A fusion at L1,
    #    and disables Phase-A fusion at L2 while monotonically tightening chunk budgets.
    b1 = h100_m.backoff_for_oom(1)
    b2 = h100_m.backoff_for_oom(2)
    assert b1.should_fuse_shared_bank_phase_a(1024, 1)
    assert not b2.should_fuse_shared_bank_phase_a(1024, 1)
    assert b1.sb_skip_ckpt_budget == 0
    assert b2.sb_pair_chunk_size <= b1.sb_pair_chunk_size < h100_m.sb_pair_chunk_size
    assert b2.sb_cand_budget <= b1.sb_cand_budget < h100_m.sb_cand_budget
    assert (
        b2.binding.sliding_pocket_chunk_train
        <= b1.binding.sliding_pocket_chunk_train
        < h100_m.binding.sliding_pocket_chunk_train
    )
    inf_h100 = HardwareRuntimePlanner.plan_inference(
        hardware=profiles["h100"], workload=workloads["M_5.3M"]
    )
    inf_b1 = inf_h100.backoff_for_oom(1)
    assert inf_b1.row_batch_size < inf_h100.row_batch_size
    assert inf_b1.panel_batch_size < inf_h100.panel_batch_size


def test_build_v8_optimizer_cpu_model_never_crashes_when_cuda_available() -> None:
    """CPU models must never pass fused=True to AdamW even on a CUDA-capable host."""
    model = _small_v8()
    with patch("torch.cuda.is_available", return_value=True):
        assert not HardwareRuntimePlanner.supports_fused_adamw_for_model(model)
        opt_adam = build_v8_optimizer(model, optimizer_type="adamw", lr=1e-3)
        assert not opt_adam.param_groups[0].get("fused", False)
        loss = torch.stack([p.sum() for p in model.parameters()]).sum() * 0.0
        loss.backward()
        opt_adam.step()
        opt_adam.zero_grad(set_to_none=True)

        if getattr(torch.optim, "Muon", None) is not None:
            opt_muon = build_v8_optimizer(model, optimizer_type="muon_adamw", lr=1e-3)
            adam_sub = getattr(opt_muon, "adamw", opt_muon)
            assert not adam_sub.param_groups[0].get("fused", False)


def test_adaptive_microbatch_controller_single_retry_oom_backoff() -> None:
    """When micro_cap >= batch_rows OOMs, on_oom(batch_rows=...) must split on the first retry."""
    ctrl = AdaptiveMicrobatchController(10240, min_cap=64, max_cap=16384)
    new_cap = ctrl.on_oom(batch_rows=2048)
    assert new_cap == 1024 and new_cap < 2048
    assert ctrl.max_safe_cap == 1024

    # Backward-compatible call without batch_rows still halves micro_cap
    ctrl_legacy = AdaptiveMicrobatchController(10240, min_cap=64, max_cap=16384)
    assert ctrl_legacy.on_oom() == 5120


def test_v9_unified_collated_chunked_parity_receptor_gating_and_oom_backoff(
    tmp_path: Path,
) -> None:
    """PrestoV9Unified.batch() matches forward_batch, gates receptors, and survives OOM."""
    model = _small_v8().eval()
    v9 = PrestoV9Unified(model, checkpoint_id="planner_test@001")
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()

    s_bio_i = Sample(
        "s1",
        peptide="GILGFVFTL",
        mhc=(a2,),
        coreceptor="CD8",
        cell_state=CellState(cell_type="monoallelic_b_cell", delivery="endogenous"),
    )
    s_bio_ii = Sample("s2", peptide="PKYVKQNTLKLAT", mhc=(dr1,), coreceptor="CD4")
    s_tcr = Sample(
        "s3", peptide="GILGFVFTL", mhc=(a2,), coreceptor="CD8", tcr_a=_TCR_A, tcr_b=_TCR_B
    )

    all_reqs: list[tuple[Sample, Question]] = [
        (s_bio_i, Question(ep)) for ep in V9_OUTPUT_UNITS
    ] + [
        (s_bio_ii, Question("ic50")),
        (s_bio_ii, Question("binding_register")),
        (s_bio_ii, Question("surface_presentation")),
        (s_tcr, Question("tcr_binding")),
        (s_tcr, Question("individual_response")),
    ]

    ref_uncollated = v9.batch(all_reqs, batch_size=256, use_collated=False, use_autocast=False)
    got_collated_chunked = v9.batch(all_reqs, batch_size=4, use_collated=True, use_autocast=False)
    assert len(ref_uncollated) == len(got_collated_chunked) == len(all_reqs)

    for a_ref, a_got in zip(ref_uncollated, got_collated_chunked, strict=True):
        assert a_ref.status == a_got.status and a_ref.endpoint == a_got.endpoint
        if a_ref.value is None:
            assert a_got.value is None
        else:
            assert a_got.value is not None
            assert math.isclose(a_ref.value, a_got.value, abs_tol=1e-4, rel_tol=1e-4), (
                a_ref.endpoint,
                a_ref.value,
                a_got.value,
            )
        if a_ref.endpoint == "binding_register":
            assert a_ref.metadata["core"] == a_got.metadata["core"]

    # Receptor gating: pure non-receptor queries must pass compute_receptors=False
    non_rec_reqs = [
        (s_bio_i, Question("ic50")),
        (s_bio_i, Question("surface_presentation")),
        (s_bio_i, Question("apc_ms_observation")),
        (s_bio_i, Question("retention_time")),
        (s_bio_ii, Question("binding_register")),
    ]
    seen_rec_flags: list[bool] = []
    orig_fc = model.forward_collated

    def _spy_fc(coll: Any, **kw: Any) -> dict[str, Any]:
        seen_rec_flags.append(bool(coll.compute_receptors))
        return orig_fc(coll, **kw)

    with patch.object(model, "forward_collated", side_effect=_spy_fc):
        ans_nr = v9.batch(non_rec_reqs, batch_size=16, use_collated=True)
    assert seen_rec_flags == [False]
    ref_nr = v9.batch(non_rec_reqs, batch_size=16, use_collated=False)
    for x, y in zip(ans_nr, ref_nr, strict=True):
        assert x.value is not None and y.value is not None
        assert abs(x.value - y.value) < 1e-4

    # Simulated OOM backoff recovers transparently and yields identical answers
    oom_calls: list[int] = []

    def _oom_above_2(coll: Any, **kw: Any) -> dict[str, Any]:
        n_rows = len(coll.rows)
        oom_calls.append(n_rows)
        if n_rows > 2:
            raise torch.OutOfMemoryError("simulated OOM")
        return orig_fc(coll, **kw)

    with patch.object(model, "forward_collated", side_effect=_oom_above_2):
        ans_oom = v9.batch(non_rec_reqs, batch_size=5, use_collated=True)
    assert oom_calls[0] == 5 and max(oom_calls[-2:]) <= 2
    for x, y in zip(ans_oom, ans_nr, strict=True):
        assert x.value is not None and y.value is not None
        assert abs(x.value - y.value) < 1e-5

    # Checkpoint round-trip with device="auto" + CPU enable_compile() hardware gating
    ckpt_p = tmp_path / "planner_auto.pt"
    torch.save(
        {
            "run_id": "planner_auto",
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
        },
        ckpt_p,
    )
    v9_cpu = PrestoV9Unified.from_checkpoint(ckpt_p, device="cpu")
    assert v9_cpu.execution_plan.hardware.device_type == "cpu"
    assert v9_cpu.enable_compile() == []


def test_predict_panel_chunked_parity_and_oom_backoff() -> None:
    """PrestoV8.predict_panel chunks cleanly with <1e-4 parity and automatic OOM recovery."""
    model = _small_v8().eval()
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    rows = [
        Observation(
            observation_id=f"p{i}",
            source="test",
            split="val",
            endpoint="elution_observation",
            peptide=pep,
            mhc=(a2 if len(pep) <= 10 else dr1,),
            context=Context(coreceptor="CD8" if len(pep) <= 10 else "CD4"),
        )
        for i, pep in enumerate(["GILGFVFTL", "SIINFEKL", "PKYVKQNTLKLAT", "AAYVKQNTLKLATAA"])
    ]
    ref = model.predict_panel(rows, batch_size=16)
    chunked = model.predict_panel(rows, batch_size=2)
    assert len(ref) == len(chunked) == len(rows)
    for r0, r1 in zip(ref, chunked, strict=True):
        assert abs(r0["binding"]["canonical_kd"][0] - r1["binding"]["canonical_kd"][0]) < 1e-4
        p0 = r0["presentation"]["surface_presentation"][0]
        p1 = r1["presentation"]["surface_presentation"][0]
        assert abs(p0 - p1) < 1e-4
        assert r0["binding_register"]["core"] == r1["binding_register"]["core"]

    # Simulated OOM backoff in predict_panel
    orig_body = model._predict_panel_with_batch
    seen_sizes: list[int] = []

    def _oom_panel(sub_rows: Any, **kw: Any) -> Any:
        seen_sizes.append(len(sub_rows))
        if len(sub_rows) > 2:
            raise torch.OutOfMemoryError("simulated panel OOM")
        return orig_body(sub_rows, **kw)

    with patch.object(model, "_predict_panel_with_batch", side_effect=_oom_panel):
        recovered = model.predict_panel(rows, batch_size=4)
    assert seen_sizes[0] == 4 and max(seen_sizes[1:]) <= 2
    for r0, r2 in zip(ref, recovered, strict=True):
        assert abs(r0["binding"]["canonical_kd"][0] - r2["binding"]["canonical_kd"][0]) < 1e-5


@pytest.mark.parametrize(
    "q0_arch",
    ["sliding_softpocket", "sliding_softpocket_fixed"],
)
def test_sliding_bucketed_widths_mixed_lengths_and_gradients(q0_arch: str) -> None:
    """Sliding softpocket architectures maintain pos_w shape, collated parity, and finite grads."""
    from presto.data.tensor_batch import collate_observations_to_v8_batch

    model = _small_v8(q0_arch=q0_arch, seed=31)
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    peps = [
        "SIINFEKL",  # 8 (<=16)
        "GILGFVFTL",  # 9 (<=16)
        "FLPSDFFPSVK",  # 11 (<=16)
        "PKYVKQNTLKLATAA",  # 15 (<=16)
        "AAAPKYVKQNTLKLATAAAAA",  # 21 (<=24)
        "AAAAAPKYVKQNTLKLATAAAAAAAAAAAAAAA",  # 33 (<=40)
    ]
    rows = [
        Observation(
            observation_id=f"b{i}",
            source="test",
            split="train",
            endpoint="ic50",
            peptide=p,
            mhc=(a2 if len(p) <= 11 else dr1,),
            value=2.0,
        )
        for i, p in enumerate(peps)
    ]
    max_raw = max(len(p) for p in peps)

    model.eval()
    out_raw = model.forward_batch(rows, compute_receptors=False)
    coll = collate_observations_to_v8_batch(rows, model, compute_receptors=False, training=False)
    out_coll = model.forward_collated(coll)
    assert out_raw["q0"]["pos_w"].shape == (len(peps), max_raw)
    assert out_coll["q0"]["pos_w"].shape == (len(peps), max_raw)
    assert torch.allclose(out_raw["primary_mu"], out_coll["primary_mu"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_raw["q0"]["pos_w"], out_coll["q0"]["pos_w"], atol=1e-4, rtol=1e-4)

    # Verify padding positions receive exact 0.0 pos_w and valid positions sum to 1.0
    pw = out_coll["q0"]["pos_w"]
    for i, p in enumerate(peps):
        assert abs(float(pw[i, : len(p)].sum().item()) - 1.0) < 1e-4
        if len(p) < max_raw:
            assert float(pw[i, len(p) :].abs().max().item()) < 1e-6

    # Verify finite backward gradients
    model.train()
    coll_tr = collate_observations_to_v8_batch(rows, model, compute_receptors=False, training=True)
    out_tr = model.forward_collated(coll_tr)
    loss = out_tr["primary_mu"].pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_train_step_v8_execution_plan_backoff_math_parity() -> None:
    """Running train_step_v8 under plan vs plan.backoff_for_oom(1) is mathematically equivalent."""
    import random

    m1 = _small_v8(seed=41)
    m2 = _small_v8(seed=41)
    m2.load_state_dict(m1.state_dict())

    a2 = _mhc_a2()
    rows = [
        Observation(
            observation_id=f"e{i}",
            source="test",
            split="train",
            endpoint="elution_observation",
            peptide=pep,
            mhc=(a2,),
            value=1.0,
            unit="binary",
            provenance={"elution_group": f"g{i % 2}"},
        )
        for i, pep in enumerate(["GILGFVFTL", "SIINFEKL", "NLVPMVATV", "GLCTLVAML"])
    ]
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={
            "P1": "MAAAAAGILGFVFTLGGGGGSIINFEKLKKKKKNLVPMVATVRRRRRGLCTLVAMLTTTTTYLEPGPVTAQQQQQ",
            "P2": "MPKYVKQNTLKLATGGGGGALAKAAAAVLLLLLKLQCVDLHVSSSSSFLPSDFFPSVEEEEELMNPQRSTVWY",
        },
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    sb_eng = SharedBankNegativeEngine(
        otf=otf,
        k_neg=4,
        k_hard=0,
        bank_size_per_class=12,
    )
    sb_batch = sb_eng.build_collated_bank(rows, m1, random.Random(7), step=1, total_steps=10)
    assert sb_batch is not None

    plan_base = HardwareRuntimePlanner.plan_training(m1, uses_shared_bank=True)
    plan_oom = plan_base.backoff_for_oom(2)
    assert plan_base.should_fuse_shared_bank_phase_a(len(rows), 1)
    assert not plan_oom.should_fuse_shared_bank_phase_a(len(rows), 1)

    opt1 = build_v8_optimizer(m1, optimizer_type="adamw", lr=1e-3)
    opt2 = build_v8_optimizer(m2, optimizer_type="adamw", lr=1e-3)
    met1 = train_step_v8(m1, opt1, rows, shared_bank_batch=sb_batch, execution_plan=plan_base)
    met2 = train_step_v8(m2, opt2, rows, shared_bank_batch=sb_batch, execution_plan=plan_oom)
    assert abs(met1["loss_total"] - met2["loss_total"]) < 1e-4
    for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        if p1.grad is not None and p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-6, rtol=1e-5), n1
        assert torch.allclose(p1.detach(), p2.detach(), atol=2e-4, rtol=1e-4), n1


def test_resolve_binding_compute_policy_backward_compat_and_width_scaling() -> None:
    """1-arg and width-aware resolve_binding_compute_policy both work cleanly."""
    p_cpu_1arg = resolve_binding_compute_policy("cpu")
    p_cpu_wide = resolve_binding_compute_policy("cpu", d_model=384, n_layers=6)
    assert p_cpu_1arg.sliding_pocket_chunk_train == p_cpu_wide.sliding_pocket_chunk_train == 1024
    assert p_cpu_1arg.sdpa_align_multiple == 8


def test_grouped_mm_tiled_above_1024_groups_exact_parity() -> None:
    """Both direct_bilinear and softpocket tile grouped_mm cleanly whenever total_groups > 1024."""
    from presto.models import presto_v8 as pv8
    from presto.models import v8_binding as v8b

    def _ref_grouped_mm(
        mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        assert offs.numel() <= pv8.CUDA_GROUPED_MM_MAX_GROUPS < 1024, (
            f"Exceeded grouped_mm limit ({pv8.CUDA_GROUPED_MM_MAX_GROUPS}): {offs.numel()}"
        )
        out_parts: list[torch.Tensor] = []
        prev = 0
        for g_i, end_t in enumerate(offs.tolist()):
            end = int(end_t)
            if end > prev:
                out_parts.append(mat_a[prev:end] @ mat_b[g_i])
            prev = end
        return torch.cat(out_parts, dim=0)

    torch.manual_seed(99)
    # 300 alleles (>256 -> 4*300=1200 > 1024 in softpocket and 9*300=2700 > 1024 in bilinear!)
    n_al = 300
    n_pairs = 600
    max_p = 10
    d = 32
    n_grid = 87

    # 1. DirectPocketBilinearModule tiled vs eager parity
    db = pv8._DirectPocketBilinearModule(d, n_core_slots=9, n_grid=n_grid, rank=16).eval()
    core_w = torch.softmax(torch.randn(n_pairs, 9, max_p), dim=-1)
    p_raw = torch.randint(1, 21, (n_pairs, max_p))
    g_aa = torch.randint(0, 21, (n_al, n_grid))
    pair_idx = torch.arange(n_pairs, dtype=torch.long)
    al_idx = torch.arange(n_pairs, dtype=torch.long) % n_al
    # Leave some alleles empty too to exercise empty-group tiling!
    al_idx[al_idx == 0] = 1
    al_idx[al_idx == 150] = 151
    al_idx[al_idx == 299] = 298

    with torch.no_grad():
        z_eager, e_eager = db(core_w, p_raw, g_aa, pair_idx, al_idx)
        assert not db._last_used_grouped_mm
        with (
            patch.object(v8b, "_can_use_cuda_grouped_mm", return_value=True),
            patch.object(v8b, "_call_grouped_mm", side_effect=_ref_grouped_mm),
        ):
            z_gmm, e_gmm = db(core_w, p_raw, g_aa, pair_idx, al_idx)
            assert db._last_used_grouped_mm
    assert torch.allclose(z_eager, z_gmm, atol=1e-5, rtol=1e-4)
    assert torch.allclose(e_eager, e_gmm, atol=1e-5, rtol=1e-4)

    # 2. _SlidingRegisterBindingHead softpocket tiled vs eager parity
    sl = pv8._SlidingRegisterBindingHead(
        d_model=d,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        n_grid=n_grid,
        n_ch=4,
        direct_bilinear_rank=16,
    ).eval()
    peptides = ["GILGFVFTL"] * n_pairs
    p_bank = torch.randn(n_pairs, max_p, d)
    g_ctx = torch.randn(n_al, 2 * d)
    g_grid = torch.randn(n_al, n_grid, d)
    beta_p = torch.ones(n_pairs)
    with torch.no_grad():
        out_eager = sl(
            peptides,
            p_bank,
            g_ctx,
            g_grid,
            al_idx,
            beta_p,
            p_raw_ids=p_raw,
            g_aa_ids=g_aa,
        )
        assert not sl._last_softpocket_used_grouped_mm
        with (
            patch.object(v8b, "_can_use_cuda_grouped_mm", return_value=True),
            patch.object(v8b, "_call_grouped_mm", side_effect=_ref_grouped_mm),
        ):
            out_gmm = sl(
                peptides,
                p_bank,
                g_ctx,
                g_grid,
                al_idx,
                beta_p,
                p_raw_ids=p_raw,
                g_aa_ids=g_aa,
            )
            assert sl._last_softpocket_used_grouped_mm
    assert torch.allclose(out_eager["z_bind"], out_gmm["z_bind"], atol=1e-5, rtol=1e-4)
    assert torch.allclose(out_eager["boltzmann_fe"], out_gmm["boltzmann_fe"], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("bank", [False, True])
def test_h100_pressure_targets_active_workload(bank: bool) -> None:
    """Replay the GCP step-6 measurement, with and without a shared-bank backward pass."""
    hw = _hw("NVIDIA H100 80GB HBM3", sm=(9, 0), vram_gb=79.2, cpu_count=16)
    workload = ModelWorkloadSpec(d_model=256, n_layers=4, d_ff=1024, uses_shared_bank=bank)
    plan = HardwareRuntimePlanner.plan_training(hardware=hw, workload=workload)
    ctrl = AdaptiveMicrobatchController(
        initial_cap=14848,
        target_high=plan.aimd_target_high,
        sb_skip_ckpt_budget=plan.sb_skip_ckpt_budget,
        sb_skip_ckpt_max=262144 if bank else 0,
    )
    cap = ctrl.on_step_ok(peak_vram_gb=73.6, total_vram_gb=79.2, batch_rows=14659, micro_batches=1)
    if bank:
        assert cap == 14848
        assert ctrl.sb_skip_ckpt_budget == 49152
    else:
        assert cap < 14659
        assert ctrl.sb_skip_ckpt_budget == ctrl.max_safe_sb_skip_ckpt == 0


@pytest.mark.parametrize("endpoint", ["retention_time", "ion_mobility"])
def test_calibration_only_commits_finite_paired_anchors(endpoint: str) -> None:
    from presto.inference.predictor import Measurement

    model = _small_v8()
    predictor = PrestoV9Unified(model)
    calibrate = (
        predictor.calibrate_run_rt if endpoint == "retention_time" else predictor.calibrate_run_im
    )
    peptides = ["SIINFEKL", "GILGFVFTL"]
    q = Question(endpoint, Measurement(run_id="run"))
    with patch.object(model, "forward_batch") as forward:
        forward.return_value = {"primary_mu": torch.tensor([0.0, 2.0])}
        assert calibrate("run", peptides, [1.0, 7.0]) == pytest.approx((3, 1))
        for invalid in ("", "  "):
            with pytest.raises(ValueError, match="run_id"):
                calibrate(invalid, peptides, [1.0, 7.0])
        for bad in (math.inf, math.nan, -math.inf):
            with pytest.raises(ValueError, match="finite observations"):
                calibrate("run", peptides, [1.0, bad])
            forward.return_value = {"primary_mu": torch.tensor([0.0, bad])}
            with pytest.raises(ValueError, match="finite predictions"):
                calibrate("run", peptides, [1.0, 7.0])
        forward.return_value = {"primary_mu": torch.tensor([2.0, 2.0])}
        with pytest.raises(ValueError, match="distinct"):
            calibrate("run", peptides, [2.0, 10.0])
        with pytest.raises(ValueError, match="valid raw"):
            calibrate("run", [peptides[0], ""], [2.0, 10.0])
        answer = predictor.batch([(Sample("ok", peptides[0]), q)])[0]
        assert answer.status == "calibrated" and answer.value == pytest.approx(7.0)


def test_panel_has_unique_requested_keys_and_batch_preserves_duplicates() -> None:
    from presto.inference.predictor import Measurement

    predictor = PrestoV9Unified(_small_v8())
    sample = Sample("one", "SIINFEKL")
    q1, q2 = [Question("retention_time", Measurement(run_id=k)) for k in ("one", "two")]
    with patch.object(predictor, "batch") as batch:
        for second in (q1, q2):
            with pytest.raises(ValueError, match="batch"):
                predictor.panel(sample, [q1, second])
        batch.assert_not_called()
    results = predictor.panel(sample, [Question("tm"), Question("thermostability")])
    assert list(results) == ["tm", "thermostability"]
    assert all(a.status == "missing_context" for a in results.values())
    with patch.object(
        predictor.model, "forward_batch", return_value={"primary_mu": torch.tensor([1.0, 2.0])}
    ):
        answers = predictor.batch(
            [(sample, q1), (Sample("missing", ""), q1), (sample, q2)], use_collated=False
        )
    assert [a.value for a in answers] == [1.0, None, 2.0]


@pytest.mark.parametrize("panel", [False, True])
@pytest.mark.parametrize(
    "limit,n,fail_from,expected", [(128, 3, 0, [3, 1, 1, 1]), (6, 9, 6, [6, 3, 1, 1, 1])]
)
def test_oom_retry_shrinks_actual_slice_and_preserves_order(panel, limit, n, fail_from, expected):
    model = _small_v8()
    predictor = PrestoV9Unified(model)
    requests = [(Sample(str(i), "SIINFEKL"), Question("retention_time")) for i in range(n)]
    calls = []

    def evaluate(rows, **kwargs):
        calls.append(len(rows))
        ids = [int(r.observation_id) for r in rows]
        if ids[0] >= fail_from and len(rows) > 1:
            raise torch.OutOfMemoryError("simulated")
        if panel:
            return [{"id": i} for i in ids], {}
        return {"primary_mu": torch.tensor(ids)}

    def predict(size):
        if panel:
            rows = [
                Observation(
                    observation_id=str(i),
                    source="fake",
                    peptide="SIINFEKL",
                    endpoint="retention_time",
                )
                for i in range(size)
            ]
            return [d["id"] for d in model.predict_panel(rows, batch_size=limit)]
        return [
            a.value for a in predictor.batch(requests[:size], batch_size=limit, use_collated=False)
        ]

    method = "_predict_panel_with_batch" if panel else "forward_batch"
    with patch.object(model, method, side_effect=evaluate):
        assert predict(n) == list(range(n))
    assert calls == expected
    for error, size in [(torch.OutOfMemoryError("single"), 1), (RuntimeError("unrelated"), n)]:
        with patch.object(model, method, side_effect=error) as broken:
            with pytest.raises(type(error), match=str(error)):
                predict(size)
            broken.assert_called_once()
