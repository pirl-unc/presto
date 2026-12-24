"""Unit tests for V9 Tier-2 upgrades: detached-geom Boltzmann, Class II IC50, and open physics."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import pytest
import torch

from presto.data.arrow_pool import (
    ArrowObservationPool,
    SqrtStratifiedSampler,
    build_quant_allele_diff_sampler,
)
from presto.data.modular import AssayMethod, MHCInput, Observation
from presto.data.modular_sources import write_observations_parquet
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    initialize_v8_structural_priors,
)
from presto.training.famo import FAMOBalancer
from presto.training.train_v8 import (
    UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY,
    build_v8_optimizer,
    compute_v8_quant_allele_diff_loss,
    train_step_v8,
)

_A0201_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A0201_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_B0702_G1 = (
    "GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA"
)
_B0702_G2 = (
    "GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLERA"
)
_DRB1_0101_G1 = (
    "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
)
_DRB1_0101_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRR"
)
_DRB1_0401_G2 = (
    "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQRR"
)
_DRB1_0405_G2 = (
    "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPSAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQRR"
)


def _mhc_i(g1: str = _A0201_G1, g2: str = _A0201_G2) -> MHCInput:
    return MHCInput(
        mhc_class="I",
        groove1=g1,
        groove2=g2,
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_ii(g2: str = _DRB1_0101_G2) -> MHCInput:
    return MHCInput(
        mhc_class="II",
        groove1=_DRB1_0101_G1,
        groove2=g2,
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _tiny_cfg(**overrides: Any) -> PrestoV8Config:
    base: dict[str, Any] = {
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 4,
        "d_ff": 64,
        "n_q0_layers": 1,
        "q0_arch": "sliding_softpocket",
        "groove_grid_mode": "binding_groove",
        "q5_tcr_kir_rim": True,
        "anchor_pinned_bulge": True,
        "unified_register_priors": True,
        "direct_pocket_bilinear": True,
        "distinct_binding_assay_heads": True,
        "topology_gated_aff_offset": True,
        "coupled_boltzmann_kd": True,
        "boltzmann_detached_geom": True,
        "direct_bilinear_rank": 32,
        "openness_gated_direct_bilinear": True,
        "topology_split_presentation": True,
        "topology_gated_stab_offset": True,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "dropout": 0.0,
    }
    base.update(overrides)
    return PrestoV8Config(**base)


def _ridge_catalog() -> list[MHCInput]:
    return [
        _mhc_i(_A0201_G1, _A0201_G2),
        _mhc_i(_B0702_G1, _B0702_G2),
        _mhc_ii(_DRB1_0101_G2),
        _mhc_ii(_DRB1_0401_G2),
    ]


def test_boltzmann_detached_geom_zero_leak_and_uncapped_openness() -> None:
    torch.manual_seed(7)
    model = PrestoV8(_tiny_cfg()).eval()
    initialize_v8_structural_priors(model, _ridge_catalog())

    obs = [
        Observation(
            observation_id="c1_12",
            source="test",
            endpoint="ic50",
            peptide="GILGFVFTLAAA",
            mhc=(_mhc_i(),),
            value=100.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="c2_15",
            source="test",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(_mhc_ii(),),
            value=50.0,
            unit="nM",
            qualifier="=",
        ),
    ]
    model.zero_grad(set_to_none=True)
    fb = model.forward_batch(obs, compute_receptors=False)
    op = fb["q0"]["pair_open_prob"].detach()
    assert float(op[0]) < 0.08, f"Expected closed Class I openness < 0.08, got {float(op[0])}"
    assert float(op[1]) > 0.90, f"Expected open Class II openness > 0.90, got {float(op[1])}"

    # Differentiate boltzmann_fe directly: ZERO leak into steric penalty (w0/gamma_short/gamma_long)
    # and ZERO leak into groove_beta_mlp; NON-ZERO EM gradients into pocket energy heads!
    bfe = fb["q0"]["boltzmann_fe"].sum()
    bfe.backward()
    sh = model.q0_sliding_head
    assert sh is not None and sh.direct_bilinear is not None
    geom_out = sh.groove_geom_mlp[-1]
    assert isinstance(geom_out, torch.nn.Linear)
    assert geom_out.bias.grad is None or float(geom_out.bias.grad[2:5].abs().max().item()) == 0.0
    for p in model.groove_beta_mlp.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0
    assert sh.cand_energy_head.weight.grad is not None
    assert float(sh.cand_energy_head.weight.grad.abs().max().item()) > 0.0
    assert sh.direct_bilinear.energy_head.weight.grad is not None
    assert float(sh.direct_bilinear.energy_head.weight.grad.abs().max().item()) > 0.0
    assert sh.direct_bilinear.energy_head_open is not None
    assert sh.direct_bilinear.energy_head_open.weight.grad is not None
    assert float(sh.direct_bilinear.energy_head_open.weight.grad.abs().max().item()) > 0.0


def test_openness_gated_direct_bilinear_pfr_zero_at_closed_and_panel_parity() -> None:
    torch.manual_seed(11)
    model = PrestoV8(_tiny_cfg()).eval()
    initialize_v8_structural_priors(model, _ridge_catalog())
    sh = model.q0_sliding_head
    assert sh is not None and sh.pfr_energy_head is not None
    # Give pfr_energy_head and stab_head_bias_open non-zero weights to test exact gating & parity
    with torch.no_grad():
        sh.pfr_energy_head.weight.fill_(0.15)
        assert model.stab_head_bias_open is not None
        model.stab_head_bias_open["half_life_fluor"].fill_(0.42)
        assert model.stab_head_emb_open is not None
        model.stab_head_emb_open["half_life_fluor"].fill_(0.10)

    obs = [
        Observation(
            observation_id="hl_c1",
            source="test",
            endpoint="half_life",
            peptide="GILGFVFT",
            mhc=(_mhc_i(),),
            assay_method=AssayMethod(detector="fluorescence"),
            value=60.0,
            unit="min",
            qualifier="=",
        ),
        Observation(
            observation_id="hl_c2",
            source="test",
            endpoint="half_life",
            peptide="PKYVKQNTLKLATAA",
            mhc=(_mhc_ii(),),
            assay_method=AssayMethod(detector="fluorescence"),
            value=180.0,
            unit="min",
            qualifier="=",
        ),
    ]
    with torch.inference_mode():
        fb = model.forward_batch(obs, compute_receptors=False)
        panels = model.predict_panel(obs)

    for i, r in enumerate(obs):
        b_mu = float(fb["primary_mu"][i].item())
        p_mu = float(panels[i]["stability"]["half_life"][0].item())
        pf_mu = float(panels[i]["stability"]["half_life_fluor"][0].item())
        assert abs(b_mu - p_mu) < 1e-5, f"Row {r.observation_id}: {b_mu} vs {p_mu}"
        assert abs(b_mu - pf_mu) < 1e-5, f"Row {r.observation_id}: {b_mu} vs {pf_mu}"

    # Verify pfr_energy_head gets EXACT 0 gradient on a 9-mer closed Class I peptide (0 overhang)
    model.zero_grad(set_to_none=True)
    fb_c1 = model.forward_batch([obs[0]], compute_receptors=False)
    fb_c1["q0"]["boltzmann_fe"].sum().backward()
    assert (
        sh.pfr_energy_head.weight.grad is None
        or float(sh.pfr_energy_head.weight.grad.abs().max().item()) == 0.0
    )

    # Verify pfr_energy_head gets NON-ZERO gradient on a 15-mer open Class II peptide
    model.zero_grad(set_to_none=True)
    fb_c2 = model.forward_batch([obs[1]], compute_receptors=False)
    fb_c2["q0"]["boltzmann_fe"].sum().backward()
    assert sh.pfr_energy_head.weight.grad is not None
    assert float(sh.pfr_energy_head.weight.grad.abs().max().item()) > 0.0


def test_quant_allele_diff_sampler_and_zero_assay_offset_shortcut(tmp_path: Path) -> None:
    m1 = _mhc_ii(_DRB1_0101_G2)
    m41 = _mhc_ii(_DRB1_0401_G2)
    m45 = _mhc_ii(_DRB1_0405_G2)
    am_rad = AssayMethod(preparation="purified", mechanism="competitive", detector="radioactivity")
    am_fl = AssayMethod(preparation="purified", mechanism="competitive", detector="fluorescence")

    rows = [
        Observation(
            observation_id="r0",
            source="s1",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m41,),
            assay_method=am_rad,
            value=20.0,
            unit="nM",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="r1",
            source="s1",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m45,),
            assay_method=am_rad,
            value=2000.0,
            unit="nM",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="r2",
            source="s1",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m1,),
            assay_method=am_fl,  # different detector -> MUST NOT pair with radioactivity!
            value=5000.0,
            unit="nM",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="r3",
            source="s1",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m1,),
            assay_method=am_rad,
            value=50000.0,
            unit="nM",
            qualifier=">",  # censored -> MUST be ignored!
            split="train",
        ),
    ]
    pq_path = tmp_path / "bind2.parquet"
    write_observations_parquet(pq_path, rows)
    pool = ArrowObservationPool.from_parquet(pq_path, split="train", min_peptide_len=5)
    sampler = build_quant_allele_diff_sampler(pool, close_identity_threshold=0.78)
    assert sampler.counts["hard_close"] == 1
    assert sampler.counts["general"] == 0

    pairs = sampler.sample(random.Random(0), 4, hard_close_fraction=0.65)
    assert len(pairs) == 4
    for oa, ob in pairs:
        assert oa.peptide == ob.peptide == "PKYVKQNTLKLAT"
        assert oa.assay_method == ob.assay_method == am_rad
        assert oa.mhc[0].groove2 != ob.mhc[0].groove2

    # Verify SqrtStratifiedSampler.sample_blocks draws exact count in multi-row blocks
    b1 = [rows[0]] * 8
    b2 = [rows[1]] * 8
    bsamp = SqrtStratifiedSampler([b1, b2], power=0.70)
    blk = bsamp.sample_blocks(random.Random(1), 10, block_size=4)
    assert len(blk) == 10

    # Verify compute_v8_quant_allele_diff_loss pushes gradients into direct_bilinear &
    # ZERO gradient into aff_assay_offset (no allele-MLP shortcut!)
    torch.manual_seed(3)
    model = PrestoV8(_tiny_cfg()).train()
    model.zero_grad(set_to_none=True)
    loss, met = compute_v8_quant_allele_diff_loss(model, pairs[:2])
    assert loss is not None and torch.isfinite(loss)
    assert "loss_quant_allele_diff_II" in met
    loss.backward()
    sh = model.q0_sliding_head
    assert sh is not None and sh.direct_bilinear is not None
    assert sh.direct_bilinear.slot_w.grad is not None
    assert float(sh.direct_bilinear.slot_w.grad.abs().max().item()) > 0.0
    assert model.aff_assay_offset is not None
    for p in model.aff_assay_offset.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0


def test_split_affinity_famo_microbatch_parity_and_open_only_binder_entropy(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = _tiny_cfg()
    m_full = PrestoV8(cfg).train()
    initialize_v8_structural_priors(m_full, _ridge_catalog())
    m_mb = PrestoV8(cfg).train()
    m_mb.load_state_dict(m_full.state_dict())

    am_rad = AssayMethod(preparation="purified", mechanism="competitive", detector="radioactivity")
    rows = [
        Observation(
            observation_id="a1_1",
            source="s1",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(_mhc_i(),),
            assay_method=am_rad,
            value=15.0,
            unit="nM",
            qualifier="=",
            provenance={"study_id": "st1"},
        ),
        Observation(
            observation_id="a1_2",
            source="s1",
            endpoint="ic50",
            peptide="GILGFVFTLAA",
            mhc=(_mhc_i(),),
            assay_method=am_rad,
            value=200.0,
            unit="nM",
            qualifier="=",
            provenance={"study_id": "st1"},
        ),
        Observation(
            observation_id="a2_1",
            source="s2",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(_mhc_ii(_DRB1_0401_G2),),
            assay_method=am_rad,
            value=40.0,
            unit="nM",
            qualifier="=",
            provenance={"study_id": "st2"},
        ),
        Observation(
            observation_id="a2_2",
            source="s2",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLA",
            mhc=(_mhc_ii(_DRB1_0405_G2),),
            assay_method=am_rad,
            value=1800.0,
            unit="nM",
            qualifier="=",
            provenance={"study_id": "st2"},
        ),
        Observation(
            observation_id="hl2",
            source="s3",
            endpoint="half_life",
            peptide="PKYVKQNTLKLAT",
            mhc=(_mhc_ii(),),
            assay_method=AssayMethod(detector="fluorescence"),
            value=120.0,
            unit="min",
            qualifier="=",
        ),
    ]
    priors = {
        f: 1.0 / len(UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY)
        for f in UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY
    }
    famo_full = FAMOBalancer(families=UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY, prior_weights=priors)
    famo_mb = FAMOBalancer(families=UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY, prior_weights=priors)
    opt_full = build_v8_optimizer(
        m_full, optimizer_type="muon_adamw", lr=1e-3, bilinear_lr_mult=2.5
    )
    opt_mb = build_v8_optimizer(m_mb, optimizer_type="muon_adamw", lr=1e-3, bilinear_lr_mult=2.5)

    m1 = train_step_v8(
        m_full,
        opt_full,
        rows,
        split_affinity_by_class=True,
        tobit_beta_nll=0.85,
        binder_reg_entropy_weight=0.02,
        binder_reg_entropy_open_only=True,
        quant_allele_diff_pairs=[(rows[2], rows[3])],
        quant_allele_diff_weight=0.25,
        micro_batch_max_rows=0,
        famo_balancer=famo_full,
    )
    m2 = train_step_v8(
        m_mb,
        opt_mb,
        rows,
        split_affinity_by_class=True,
        tobit_beta_nll=0.85,
        binder_reg_entropy_weight=0.02,
        binder_reg_entropy_open_only=True,
        quant_allele_diff_pairs=[(rows[2], rows[3])],
        quant_allele_diff_weight=0.25,
        micro_batch_max_rows=2,
        famo_balancer=famo_mb,
    )
    assert "loss_affinity_i" in m1 and "loss_affinity_ii" in m1
    assert abs(m1["loss_affinity_i"] - m2["loss_affinity_i"]) < 1e-4
    assert abs(m1["loss_affinity_ii"] - m2["loss_affinity_ii"]) < 1e-4
    assert abs(m1["loss_total"] - m2["loss_total"]) < 1e-4
    assert m1["loss_binder_reg_entropy"] > 0.0

    # Open-only binder entropy on closed Class I 11-mer alone must be EXACT 0.0!
    m_closed_only = train_step_v8(
        m_full,
        opt_full,
        [rows[1]],
        binder_reg_entropy_weight=0.02,
        binder_reg_entropy_open_only=True,
    )
    assert m_closed_only["loss_binder_reg_entropy"] == pytest.approx(0.0, abs=1e-7)

    # Checkpoint save/load round-trip with strict=True
    ck_p = tmp_path / "t4.pt"
    torch.save(
        {"model_config": m_full.config.__dict__, "model_state_dict": m_full.state_dict()},
        ck_p,
    )
    loaded = torch.load(ck_p, map_location="cpu", weights_only=False)
    m_re = PrestoV8(PrestoV8Config(**loaded["model_config"])).eval()
    m_re.load_state_dict(loaded["model_state_dict"], strict=True)
    with torch.inference_mode():
        out_a = m_full.eval().forward_batch(rows, compute_receptors=False)["primary_mu"]
        out_b = m_re.forward_batch(rows, compute_receptors=False)["primary_mu"]
    assert torch.allclose(out_a, out_b, atol=1e-6)
