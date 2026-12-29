"""Tests for #282 MS chemistry axes, v16 structural registers & Cysteine de-biasing gate."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from presto.data.biological_context import extract_ms_assay_from_row
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    HitlistV2SharedContext,
    load_hitlist_v2_release,
    load_hitlist_v2_structural_registers,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.models.ms_assay import MS_ASSAY_VOCAB, MSAssayLayer
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import (
    evaluate_v8_cysteine_debiasing_gate,
    evaluate_v8_structural_registers,
)


def _tiny_v8() -> PrestoV8:
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_groove87",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        direct_pocket_bilinear=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        openness_gated_pres_ctx=True,
        thermodynamic_half_life_anchor=True,
        separate_lab_digestion=True,
        enable_identity_heads=False,
    )
    return PrestoV8(cfg).eval()


def test_ms_chemistry_mixed_reduction_timing_and_strict_backward_ckpt_compat() -> None:
    """New #282/v16 chemistry values route cleanly and load legacy checkpoints under strict=True."""
    assert "mixed" in MS_ASSAY_VOCAB["alkylation_state"]
    assert {"none", "tcep", "dtt", "unknown"} <= set(MS_ASSAY_VOCAB["reduction_reagent"])
    assert {"none", "lysis_only", "post_elution", "unknown"} <= set(
        MS_ASSAY_VOCAB["alkylation_timing"]
    )

    row_d = {
        "ms_alkylation_state": "mixed",
        "ms_reduction_reagent": "tcep",
        "ms_alkylation_timing": "post_elution_reduced_alkylated",
        "ms_acquisition_scheme": "dia",
    }
    parsed = extract_ms_assay_from_row(row_d)
    assert parsed["alkylation_state"] == "mixed"
    assert parsed["reduction_reagent"] == "tcep"
    assert parsed["alkylation_timing"] == "post_elution"
    assert parsed["acquisition_scheme"] == "dia"

    # Simulate a legacy 10-axis MSAssayLayer + PrestoV8 state dict missing the new keys
    layer = MSAssayLayer()
    legacy_ms_sd = {
        k: v.clone()
        for k, v in layer.state_dict().items()
        if "mixed" not in k and "reduction_reagent" not in k and "alkylation_timing" not in k
    }
    layer2 = MSAssayLayer()
    layer2.load_state_dict(legacy_ms_sd, strict=True)
    assert (
        float(
            layer2.forward("ACDEFGHIK", parsed, device=torch.device("cpu"), dtype=torch.float32)
            .detach()
            .item()
        )
        == 0.0
    )

    torch.manual_seed(7)
    m1 = _tiny_v8()
    legacy_v8_sd = {
        k: v.clone()
        for k, v in m1.state_dict().items()
        if "alkylation_state__mixed" not in k
        and "reduction_reagent__" not in k
        and "alkylation_timing__" not in k
    }
    m2 = _tiny_v8()
    m2.load_state_dict(legacy_v8_sd, strict=True)

    # Zero-init new chemistry axes produce 0.0 drift vs unknown on legacy checkpoints
    g1 = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2 = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
        "QRTD"
    )
    mhc = MHCInput(mhc_class="I", groove1=g1, groove2=g2, grooves_on_same_chain=True)
    obs_unk = Observation(
        observation_id="o_unk",
        endpoint="elution_observation",
        source="t",
        peptide="ACDEFGHIK",
        mhc=(mhc,),
        value=1.0,
        unit="binary",
        context=Context(ms_assay={"acquisition_scheme": "dia"}),
    )
    obs_new = Observation(
        observation_id="o_new",
        endpoint="elution_observation",
        source="t",
        peptide="ACDEFGHIK",
        mhc=(mhc,),
        value=1.0,
        unit="binary",
        context=Context(ms_assay=parsed),
    )
    with torch.no_grad():
        o1 = m2.forward_batch([obs_unk], compute_receptors=False)
        o2 = m2.forward_batch([obs_new], compute_receptors=False)
    assert float((o1["row_obs_mu"] - o2["row_obs_mu"]).abs().max().item()) == 0.0


def test_cysteine_debiasing_gate_invariance_and_protocol_readouts() -> None:
    """Cysteine gate guarantees 0.0 Pres protocol invariance and reports all 5 MS protocols."""
    torch.manual_seed(13)
    model = _tiny_v8()
    g1 = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2 = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
        "QRTD"
    )
    mhc = MHCInput(mhc_class="I", groove1=g1, groove2=g2, grooves_on_same_chain=True)
    binders = [
        Observation(
            observation_id=f"b_{i}",
            endpoint="kd",
            source="t",
            peptide=pep,
            mhc=(mhc,),
            value=50.0,
            unit="nM",
        )
        for i, pep in enumerate(
            [
                "CLGGLLTMV",
                "GILCFVFTL",
                "YLQPRTFCL",
                "KLCGDVFTL",
                "GILGFVFTL",
                "NLVPMVATV",
                "ELAGIGILTV",
                "FMYSDFHFI",
            ]
        )
    ]
    res = evaluate_v8_cysteine_debiasing_gate(model, binders)
    assert res["n_binders"] == 8
    assert res["n_cys"] == 4
    assert res["n_non_cys"] == 4
    assert res["pres_protocol_invariance_max_abs_diff"] == 0.0
    assert set(res["ms_obs_by_protocol"].keys()) == {
        "unalkylated",
        "alkylated_lysis_only",
        "alkylated_post_elution_tcep",
        "open_cysteinylation",
        "mixed",
    }


def test_live_hitlist_v16_structural_registers_and_chemistry(tmp_path: Path) -> None:
    """Verify live ~/.hitlist/releases/v16 structural_registers (0 I/L leak) + MS chemistry."""
    v16 = Path.home() / ".hitlist" / "releases" / "v16"
    if not (v16 / "structural_registers.parquet").is_file():
        pytest.skip("Local ~/.hitlist/releases/v16 not present")

    # 1. Fail-closed TEST protection on structural_registers.parquet
    with pytest.raises(PermissionError):
        load_hitlist_v2_structural_registers(v16, splits=("test",), allow_test_split=False)

    # 2. Load train & validation experimental PDB registers and verify 0 I/L peptide overlap
    tr_recs = load_hitlist_v2_structural_registers(v16, splits=("train",), allow_test_split=False)
    va_recs = load_hitlist_v2_structural_registers(
        v16, splits=("validation",), allow_test_split=False
    )
    assert len(tr_recs) == 463
    assert len(va_recs) == 102
    assert sum(1 for r in va_recs if r.mhc_class == "I") == 70
    assert sum(1 for r in va_recs if r.mhc_class == "II") == 32
    assert sum(1 for r in va_recs if r.mhc_class == "II" and not r.is_tethered) == 27
    tr_il = {r.peptide.replace("I", "L") for r in tr_recs}
    va_il = {r.peptide.replace("I", "L") for r in va_recs}
    assert tr_il.isdisjoint(va_il)

    # 3. End-to-end PrestoV8 register evaluation on all 102 held-out validation crystal complexes
    model = _tiny_v8()
    reg_metrics = evaluate_v8_structural_registers(model, va_recs, batch_size=64)
    assert reg_metrics["n_total"] == 102
    assert reg_metrics["class1_n"] == 70
    assert reg_metrics["class2_n"] == 32
    assert reg_metrics["class2_nontethered_n"] == 27
    assert 0.0 <= float(reg_metrics["combined_exact_acc"]) <= 1.0

    # 4. Verify v16 validation MS physics (RT/IM) & preserved mixed/reduction/timing chemistry
    from presto.tests.live_ms_release import ms_releases

    seen_alk: set[str] = set()
    seen_red: set[str] = set()
    seen_tim: set[str] = set()
    rt = im = 0
    for ms_release in ms_releases(v16, tmp_path, bulk=False):
        ctx = HitlistV2SharedContext.open(ms_release)
        try:
            hl_val = load_hitlist_v2_release(
                ms_release,
                policy=HitlistV2LoadPolicy(
                    splits=("validation",),
                    load_bulk_ms=False,
                    load_contrasts=False,
                    verify_integrity=False,
                ),
                shared_ctx=ctx,
            )
        finally:
            ctx.close()
        assert hl_val.test_accessed is False
        rt += len(hl_val.streams.get("ms_retention_time", ()))
        im += len(hl_val.streams.get("ms_ion_mobility", ()))
        assert hl_val.normalization_receipt["alkylation_remapped_samples"] == 0
        el1 = hl_val.streams.get("class1_elution_ms", ())
        step_s = max(1, len(el1) // 400)
        for idx in range(0, len(el1), step_s):
            ms_a = el1[idx].context.ms_assay or {}
            if "alkylation_state" in ms_a:
                seen_alk.add(ms_a["alkylation_state"])
            if "reduction_reagent" in ms_a:
                seen_red.add(ms_a["reduction_reagent"])
            if "alkylation_timing" in ms_a:
                seen_tim.add(ms_a["alkylation_timing"])
        del el1, hl_val
    assert rt > 500_000
    assert im > 400_000
    assert "unalkylated" in seen_alk
    assert "open_cysteinylation" in seen_alk
    assert "none" in seen_red
    assert "none" in seen_tim or "lysis_only" in seen_tim
