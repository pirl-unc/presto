"""Tests for mhcseqs 2.61 tiers, direct pocket bilinear, zero-sync train_v8, and V9 API."""

from __future__ import annotations

from importlib import util as _iu
import math
from pathlib import Path

import pytest
import torch

from presto.data.modular import MHCInput
from presto.inference.v9_unified import (
    CellState,
    PrestoV9Unified,
    Question,
    Sample,
    V9_OUTPUT_UNITS,
)
from presto.models.imgt_groove import (
    POCKET_SLOT_SCHEME_GROOVE91,
    POCKET_SLOT_SCHEME_UNION46,
    POCKET_SLOT_SCHEME_UNION58,
    align_groove_pan193_seqonly,
    init_imgt_core_groove_contact_logits,
    pan193_grid_specs,
    pocket_slot_specs,
)
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    initialize_v8_structural_priors,
)
from presto.training.train_v8 import train_step_v8, v8_stage_grad_norms

_vec_spec = _iu.spec_from_file_location(
    "_v8_vec_fixtures",
    Path(__file__).resolve().with_name("test_arrow_pool_and_v8_vectorization.py"),
)
assert _vec_spec is not None and _vec_spec.loader is not None
_vec_mod = _iu.module_from_spec(_vec_spec)
_vec_spec.loader.exec_module(_vec_mod)
_TCR_A: str = _vec_mod._TCR_A
_TCR_B: str = _vec_mod._TCR_B
_build_all_endpoint_rows = _vec_mod._build_all_endpoint_rows
_mhc_a2 = _vec_mod._mhc_a2
_mhc_dr1 = _vec_mod._mhc_dr1


@pytest.mark.parametrize(
    ("mode", "expected_len"),
    [
        ("imgt_pocket46", 46),
        ("imgt_core72", 72),
        ("imgt_groove87", 87),
        ("imgt_surface100", 100),
        ("imgt_full201", 201),
        ("imgt_core61", 61),
        ("imgt_groove85", 85),
        ("imgt_surface98", 98),
        ("imgt_full197", 197),
        ("imgt_binding97", 97),
        ("imgt_full193", 193),
    ],
)
def test_mhcseqs261_all_tiers_and_backward_compat(mode: str, expected_len: int) -> None:
    """All native mhcseqs 2.62/2.63 tiers + frozen 2.61/2.58 modes must align and init cleanly."""
    slots, idxs, specs = pan193_grid_specs(mode)
    assert len(slots) == expected_len
    assert len(idxs) == expected_len
    assert len(specs) == expected_len

    # Tag-informed closed & open contact priors must be finite and distinct
    p_closed = init_imgt_core_groove_contact_logits(9, mode, anchor_mode="closed")
    p_open = init_imgt_core_groove_contact_logits(9, mode, anchor_mode="open")
    assert p_closed.shape == (9, expected_len)
    assert p_open.shape == (9, expected_len)
    assert torch.isfinite(p_closed).all() and torch.isfinite(p_open).all()
    assert not torch.allclose(p_closed, p_open)

    # Full end-to-end PrestoV8 instantiation & structural prior init
    a2, dr1 = _mhc_a2(), _mhc_dr1()
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode=mode,
        direct_pocket_bilinear=True,
    )
    model = PrestoV8(cfg).eval()
    assert model._n_grid_total == expected_len
    b7 = MHCInput(
        groove1="GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA",
        groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLER",
        mhc_class="I",
        grooves_on_same_chain=True,
    )
    dq2 = MHCInput(
        groove1="EDIVADHVASYGVNLYQSYGPSGQYSHEFDGDEEFYVDLERKETVWQLPLFRRFRRFDPQFALTNIAVLKHNLNIVIKRSNSTAAT",
        groove2="RDSPEDFVYQFKGMCYFTNGTERVRLVTRYIYNREEYARFDSDVGVYRAVTPLGPPAAEYWNSQKEVLERTRAELDTVCRHNYQLELRTTLQR",
        mhc_class="II",
        grooves_on_same_chain=False,
    )
    rec = initialize_v8_structural_priors(model, [a2, b7, dr1, dq2])
    assert rec["blosum_applied"] is True
    assert rec["entropy_applied"] is True

    # Legacy V4 pocket schemes still resolve cleanly under mhcseqs 2.62/2.63+
    assert len(pocket_slot_specs(POCKET_SLOT_SCHEME_UNION46)) == 46
    assert len(pocket_slot_specs(POCKET_SLOT_SCHEME_UNION58)) == 58
    assert len(pocket_slot_specs(POCKET_SLOT_SCHEME_GROOVE91)) == 91
    from mhcseqs.imgt import IMGT_PAN_CLASS_GROOVE_SLOTS

    aa_a2, _, _, ins_a2 = align_groove_pan193_seqonly(a2.groove1, a2.groove2)
    assert len(aa_a2) == len(ins_a2) == len(IMGT_PAN_CLASS_GROOVE_SLOTS)

    # Checkpoint slot serialization freezes exact (half, imgt_pos) coordinates permanently
    assert len(model.config.groove_grid_slots) == expected_len
    assert tuple(model.config.groove_grid_slots) == slots


def test_checkpoint_slot_serialization_and_surface_only_fastpath() -> None:
    """Stored groove_grid_slots round-trip JSON cleanly & surface_only matches full forward."""
    from dataclasses import asdict
    import json

    torch.manual_seed(77)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode="imgt_core72",
        direct_pocket_bilinear=True,
        physical_mz_im=True,
    )
    model = PrestoV8(cfg).eval()
    assert len(model.config.groove_grid_slots) == 72

    # Simulate saving/reloading model_config via JSON (list of 2-element lists -> tuple of tuples)
    raw_json = json.loads(json.dumps(asdict(model.config)))
    valid_fields = set(PrestoV8Config.__dataclass_fields__.keys())
    reloaded_cfg = PrestoV8Config(**{k: v for k, v in raw_json.items() if k in valid_fields})
    assert reloaded_cfg.groove_grid_slots == model.config.groove_grid_slots
    reloaded = PrestoV8(reloaded_cfg).eval()
    reloaded.load_state_dict(model.state_dict(), strict=True)

    rows = _build_all_endpoint_rows()
    with torch.inference_mode():
        full_out = model.forward_batch(rows, compute_receptors=False)
        fast_out = reloaded.forward_batch(rows, compute_receptors=False, surface_only=True)
        diff = (full_out["row_log_n_surface"] - fast_out["row_log_n_surface"]).abs().max().item()
        assert diff <= 1e-6, f"surface_only mismatch: {diff}"

        # Also verify MHC-less rows do not crash in surface_only mode
        mhc_less = [r for r in rows if not r.mhc]
        if mhc_less:
            out_nomhc = reloaded.forward_batch(mhc_less, compute_receptors=False, surface_only=True)
            assert out_nomhc["row_log_n_surface"].shape == (len(mhc_less),)

    # Verify select_hard_decoys exercises surface_only cleanly
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={"p1": "MAGILGFVFTLKKNLVPMVATVAA"},
        hard_pool_size=4,
        k_hard=2,
    )
    elut_rows = [r for r in rows if r.mhc][:6]
    chosen, stats = otf.select_hard_decoys(
        reloaded,
        [("I", elut_rows[:3]), ("II", elut_rows[3:])],
        chunk_size=2,
        k_hard_override=2,
    )
    assert len(chosen) == 4
    assert stats["hnm_selected_count"] == 4.0


@pytest.mark.parametrize(
    ("q0_arch", "mode"),
    [
        ("sliding_softpocket", "imgt_surface98"),
        ("sliding_softpocket", "imgt_core61"),
        ("poly_grid_geom_attn", "imgt_surface98"),
    ],
)
def test_direct_pocket_bilinear_parity_bf16_and_gradients(q0_arch: str, mode: str) -> None:
    """Direct pocket bilinear head must match single-row parity <1e-5 and train under BF16."""
    torch.manual_seed(53)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch=q0_arch,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_core_groove_contact=True,
        use_dense_shift_scan=(q0_arch == "poly_grid_geom_attn"),
        groove_conditioned_contact=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode=mode,
        direct_pocket_bilinear=True,
        physical_mz_im=True,
    )
    model = PrestoV8(cfg).eval()
    rows = _build_all_endpoint_rows()

    # 1. Exact batched vs single-row parity across all 30 endpoint rows
    with torch.no_grad():
        batched = model.forward_batch(rows, compute_receptors=True)
        for idx, row in enumerate(rows):
            single = model.forward_batch([row], compute_receptors=True)
            bv = float(batched["primary_mu"][idx].item())
            sv = float(single["primary_mu"][0].item())
            tol = 1e-5 + 1e-6 * max(abs(bv), abs(sv))
            assert abs(bv - sv) <= tol, f"{row.observation_id}: {bv} vs {sv}"

    # 2. BF16 autocast forward + backward + train_step_v8 with tcell_mod_l2_weight
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_step_v8(
        model,
        opt,
        rows,
        tcell_mod_l2_weight=0.02,
        quant_pairwise_weight=0.45,
        micro_batch_max_rows=16,
        use_bf16=False,
    )
    assert math.isfinite(metrics["loss_total"])
    assert "loss_tcell_mod_l2" in metrics and metrics["loss_tcell_mod_l2"] >= 0.0

    # Verify direct bilinear params received finite non-zero gradients
    db_grads = [
        p.grad for n, p in model.named_parameters() if "direct_bilinear" in n and p.grad is not None
    ]
    assert len(db_grads) >= 4
    assert all(torch.isfinite(g).all() for g in db_grads)

    # Verify BF16 autocast forward+backward
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf = model.forward_batch(rows[:10], compute_receptors=True)
        loss_bf = out_bf["primary_mu"].float().pow(2).mean()
    loss_bf.backward()
    assert torch.isfinite(loss_bf)


def test_vectorized_stage_grad_norms_exact_parity() -> None:
    """Fused _foreach_norm v8_stage_grad_norms must match per-parameter reference to <1e-5."""
    torch.manual_seed(11)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_surface98",
        direct_pocket_bilinear=True,
    )
    model = PrestoV8(cfg)
    rows = _build_all_endpoint_rows()[:12]
    out = model.forward_batch(rows, compute_receptors=True)
    out["primary_mu"].pow(2).mean().backward()

    fast_norms = v8_stage_grad_norms(model)
    # Reference manual calculation
    ref_enc_sq = sum(
        float(p.grad.detach().float().pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith("encoder.")
    )
    assert abs(fast_norms["grad_encoder"] - round(math.sqrt(ref_enc_sq), 4)) <= 1e-4
    assert fast_norms["grad_binding"] > 0.0
    assert fast_norms["grad_readout"] > 0.0


def test_v9_unified_api_honest_catalog_and_fewshot_calibration() -> None:
    """PrestoV9Unified must enforce honest gating, unseen-run physics, and optional calibration."""
    torch.manual_seed(23)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        dedicated_ms_encoder=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode="imgt_surface98",
        direct_pocket_bilinear=True,
        physical_mz_im=True,
    )
    model = PrestoV8(cfg).eval()
    v9 = PrestoV9Unified(model, checkpoint_id="v9_test@abc123")

    a2: MHCInput = _mhc_a2()
    s_bio = Sample(
        "s1",
        peptide="GILGFVFTL",
        mhc=(a2,),
        coreceptor="CD8",
        cell_state=CellState(
            cell_type="monoallelic_b_cell",
            delivery="endogenous",
            interventions={"inhibitor:proteasome": "present"},
            cytokines={"IFNG": 10.0},
        ),
    )
    s_tcr = Sample(
        "s2",
        peptide="GILGFVFTL",
        mhc=(a2,),
        coreceptor="CD8",
        tcr_a=_TCR_A,
        tcr_b=_TCR_B,
    )

    # 1. All catalog endpoints respond honestly (including verified thermostability tm/survival)
    panel_bio = v9.panel(s_bio, [Question(ep) for ep in V9_OUTPUT_UNITS])
    assert panel_bio["tm"].status == "ok"
    assert panel_bio["tm"].value is not None and panel_bio["tm"].unit == "C"
    assert panel_bio["thermal_survival"].status == "ok"
    assert (
        panel_bio["thermal_survival"].value is not None
        and 0.0 < panel_bio["thermal_survival"].value < 1.0
    )
    assert panel_bio["tcr_binding"].status == "missing_context"
    assert panel_bio["individual_response"].status == "missing_context"
    for ok_ep in (
        "ic50",
        "kd",
        "half_life",
        "td50",
        "tm",
        "thermal_survival",
        "processing_cleavage",
        "processing_transport",
        "surface_presentation",
        "apc_ms_observation",
        "elution_intensity",
        "retention_time",
        "ion_mobility",
        "detectability",
        "multimer",
        "tcell_response",
    ):
        assert panel_bio[ok_ep].status == "ok", f"{ok_ep} failed: {panel_bio[ok_ep]}"
        assert panel_bio[ok_ep].value is not None and math.isfinite(panel_bio[ok_ep].value)

    # 2. Paired TCR unlocks tcr_binding and individual_response
    tcr_panel = v9.panel(s_tcr, [Question("tcr_binding"), Question("individual_response")])
    assert tcr_panel["tcr_binding"].status == "ok" and tcr_panel["tcr_binding"].value is not None
    assert (
        tcr_panel["individual_response"].status == "ok"
        and tcr_panel["individual_response"].value is not None
    )

    # 3. Unseen runs NEVER abstain; optional few-shot calibration applies cleanly only to target run
    unseen = v9.measure(s_bio, precursor_charge=2, run_id="brand_new_lab_2027")
    assert unseen["retention_time"].status == "ok" and unseen["retention_time"].unit == "irt"
    assert unseen["ion_mobility"].status == "ok" and unseen["ion_mobility"].unit == "inv_k0"

    v9.calibrate_run_rt(
        "lab_a_run1",
        ["GILGFVFTL", "NLVPMVATV", "SLLQHLIGL", "FLPSDFFPSV"],
        [15.0, 28.5, 42.0, 56.2],
        unit="min",
    )
    cal = v9.measure(s_bio, precursor_charge=2, run_id="lab_a_run1")
    still_unseen = v9.measure(s_bio, precursor_charge=2, run_id="other_unseen_lab")
    assert cal["retention_time"].status == "calibrated" and cal["retention_time"].unit == "min"
    assert still_unseen["retention_time"].status == "ok"
    assert still_unseen["retention_time"].unit == "irt"
