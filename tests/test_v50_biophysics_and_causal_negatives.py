"""Unit tests for Presto v5.0 PMHCBiophysicsCore and CausalCrossEndpointNegativeGenerator."""

from __future__ import annotations

import math

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation, TargetScale
from presto.models.kinetics_latent import LOG10_LN2_OVER_60, PMHCBiophysicsCore
from presto.training.causal_negatives import (
    CausalCrossEndpointNegativeGenerator,
    CausalNegativeConfig,
)


def _sample_mhc(cls_k: str = "I") -> MHCInput:
    if cls_k == "I":
        return MHCInput(
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
            mhc_class="I",
        )
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQR",
        mhc_class="II",
    )


def test_biophysics_core_exact_identities_and_target_scale_roundtrip():
    torch.manual_seed(0)
    core = PMHCBiophysicsCore(d_model=32, soft_coop=False, use_study_offset=True)
    scales = {
        "ic50": TargetScale(2.31, 1.42, 1000),
        "kd": TargetScale(2.10, 1.35, 500),
        "koff": TargetScale(-3.20, 1.15, 42),
        "kon": TargetScale(3.85, 0.95, 26),
        "half_life": TargetScale(1.98, 0.88, 21000),
        "td50": TargetScale(51.7, 9.8, 520),
    }
    core.set_target_scales(scales)
    core.eval()

    with torch.no_grad():
        hidden = torch.randn(6, 32)
        direct_dg = torch.randn(6) * 0.5
        stab_pb = torch.randn(6) * 0.3
        lat = core.intrinsic_latents(hidden, direct_dg=direct_dg, stability_pb=stab_pb)

        # 1. kon strictly bounded in [1.5, 7.5] even for huge inputs
        big_lat = core.intrinsic_latents(torch.randn(4, 32) * 500.0)
        assert float(big_lat["log10_kon"].min()) >= 1.5 - 1e-5
        assert float(big_lat["log10_kon"].max()) <= 7.5 + 1e-5

        # 2. Exact physical identities preserved through TargetScale encode -> decode
        pred_koff = core.predict_kinetic_encoded("koff", lat, "I", include_assay_offset=False)
        pred_kon = core.predict_kinetic_encoded("kon", lat, "I", include_assay_offset=False)
        pred_hl = core.predict_kinetic_encoded("half_life", lat, "I", include_assay_offset=False)
        pred_kd = core.encode_physical("kd", lat["log10_kd"])

        for i in range(6):
            koff_phys = scales["koff"].decode(float(pred_koff[i]))
            kon_phys = scales["kon"].decode(float(pred_kon[i]))
            hl_phys = scales["half_life"].decode(float(pred_hl[i]))
            kd_phys = scales["kd"].decode(float(pred_kd[i]))
            assert hl_phys == pytest.approx(LOG10_LN2_OVER_60 - koff_phys, abs=1e-5)
            assert kd_phys == pytest.approx(koff_phys - kon_phys + 9.0, abs=1e-5)
            # Check physical half-life vs koff in linear units: t1/2(min) == ln(2) / (60 * koff)
            assert 10.0**hl_phys == pytest.approx(
                math.log(2.0) / (60.0 * (10.0**koff_phys)), rel=1e-4
            )


def test_biophysics_core_bidirectional_gradients_and_eval_zero_study_offset():
    torch.manual_seed(1)
    core = PMHCBiophysicsCore(d_model=16, soft_coop=False, use_study_offset=True)
    with torch.no_grad():
        core.study_offset.weight.fill_(0.75)

    hidden = torch.randn(3, 16, requires_grad=True)
    direct_dg = torch.randn(3, requires_grad=True)
    row = Observation(
        observation_id="hl1",
        source="iedb",
        endpoint="half_life",
        peptide="SIINFEKL",
        mhc=(_sample_mhc("I"),),
        value=60.0,
        unit="min",
        split="train",
        provenance={"study_id": "PMID:12345"},
    )

    core.train()
    lat_tr = core.intrinsic_latents(hidden, direct_dg=direct_dg)
    out_tr = core.predict_kinetic_encoded("half_life", lat_tr, "I", row=row)
    # Study offset must be active during training and exact 0.0 during eval
    core.eval()
    out_ev = core.predict_kinetic_encoded("half_life", lat_tr, "I", row=row)
    assert float((out_tr - out_ev).detach().abs().mean()) > 0.1

    # Half-life loss must backpropagate directly into direct_dg and koff_head (bidirectional!)
    core.train()
    out_tr.sum().backward()
    assert direct_dg.grad is not None and float(direct_dg.grad.abs().sum()) > 0.0
    assert core.koff_head.weight.grad is not None
    assert float(core.koff_head.weight.grad.abs().sum()) > 0.0

    # Td50 loss must backpropagate into both koff_head and kon_head
    core.zero_grad(set_to_none=True)
    lat2 = core.intrinsic_latents(torch.randn(3, 16))
    td = core.predict_kinetic_encoded("td50", lat2, "I")
    td.sum().backward()
    assert core.kon_head.weight.grad is not None
    assert float(core.kon_head.weight.grad.abs().sum()) > 0.0


def test_causal_cross_endpoint_negatives_rules_and_guardrails():
    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")
    # Existing positive MS observation with I/L equivalent peptide ("NLVPMVATV" vs "NIVPMVATV")
    train_pos = [
        Observation(
            observation_id="pos_elut",
            source="ms",
            endpoint="elution_observation",
            peptide="NIVPMVATV",
            mhc=(mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        ),
    ]
    gen = CausalCrossEndpointNegativeGenerator(
        train_pos,
        config=CausalNegativeConfig(
            enable_quant_nonbinder=True,
            enable_qual_nonbinder=True,
            enable_unstable_half_life=True,
        ),
    )

    batch = [
        # Eligible C1a quant non-binder (Class I) -> emits elution + CD8+ tcell
        Observation(
            observation_id="nb_q1",
            source="iedb",
            endpoint="ic50",
            peptide="AAAAAAAAA",
            mhc=(mhc_i,),
            value=50000.0,
            qualifier=">",
            unit="nM",
            split="train",
        ),
        # Excluded from elution because I/L-equivalent pair was observed positive in MS!
        Observation(
            observation_id="nb_collision",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(mhc_i,),
            value=50000.0,
            qualifier=">",
            unit="nM",
            split="train",
        ),
        # Multi-allele bag must be skipped
        Observation(
            observation_id="nb_multi",
            source="iedb",
            endpoint="ic50",
            peptide="CCCCCCCCC",
            mhc=(mhc_i, mhc_i),
            value=50000.0,
            qualifier=">",
            unit="nM",
            split="train",
        ),
        # Eligible C2 ultra-unstable Class I half-life (<= 5 min)
        Observation(
            observation_id="hl_fast",
            source="stab",
            endpoint="half_life",
            peptide="DDDDDDDDD",
            mhc=(mhc_i,),
            value=1.5,
            qualifier="=",
            unit="min",
            split="train",
        ),
        # Eligible C1b Class II HT qualitative non-binder (downweighted to 0.10)
        Observation(
            observation_id="nb_ht2",
            source="ht_multiplexed_binding",
            endpoint="qualitative_binding",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=0.0,
            qualifier="=",
            unit="binary",
            split="train",
        ),
        # Biologically INVALID reverse cases: negative T-cell & negative elution MUST emit nothing
        Observation(
            observation_id="neg_tc",
            source="iedb",
            endpoint="tcell_response",
            peptide="EEEEEEEEE",
            mhc=(mhc_i,),
            value=0.0,
            unit="binary",
            split="train",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="neg_elut",
            source="ms",
            endpoint="elution_observation",
            peptide="FFFFFFFFF",
            mhc=(mhc_i,),
            value=0.0,
            unit="binary",
            split="train",
        ),
    ]

    augmented, counts = gen.augment_batch(batch)
    emitted = augmented[len(batch) :]
    ids = {r.observation_id for r in emitted}

    assert "cneg_elut:nb_q1" in ids and "cneg_tc:nb_q1" in ids
    # Collision skipped for elution, still allowed for tcell
    assert "cneg_elut:nb_collision" not in ids and "cneg_tc:nb_collision" in ids
    # Multi-allele skipped completely
    assert "cneg_elut:nb_multi" not in ids and "cneg_tc:nb_multi" not in ids
    # Ultra-unstable half_life emits both
    assert "cneg_elut:hl_fast" in ids and "cneg_tc:hl_fast" in ids
    # HT Class II qualitative non-binder gets downweighted 0.10
    ht_elut = next(r for r in emitted if r.observation_id == "cneg_elut:nb_ht2")
    assert ht_elut.provenance["loss_weight"] == pytest.approx(0.10)
    ht_tc = next(r for r in emitted if r.observation_id == "cneg_tc:nb_ht2")
    assert ht_tc.context.coreceptor == "CD4"
    # Reverse invalid sources emitted nothing
    assert not any(oid.endswith(":neg_tc") or oid.endswith(":neg_elut") for oid in ids)
    assert counts["c1a_quant_nonbinder:elution"] == 1
    assert counts["c2_unstable_hl:elution"] == 1


def test_unified_pocket_bilinear_param_savings_parity_and_grad_scaling():
    from presto.models.imgt_groove import DirectPocketBilinearHead, UnifiedPocketBilinearBasis

    torch.manual_seed(7)
    old_params = (
        sum(
            p.numel()
            for p in DirectPocketBilinearHead(
                ("I", "II"), d_rank=24, d_hidden=192, shared_factor=True
            ).parameters()
        )
        + sum(
            p.numel()
            for p in DirectPocketBilinearHead(
                ("I", "II"), d_rank=24, d_hidden=192, shared_factor=True
            ).parameters()
        )
        + sum(
            p.numel()
            for p in DirectPocketBilinearHead(
                ("I", "II"), d_rank=16, d_hidden=128, shared_factor=True
            ).parameters()
        )
    )
    uni = UnifiedPocketBilinearBasis(
        ("I", "II"), d_rank=32, d_hidden=96, elution_basis_grad_scale=0.0
    )
    uni_params = sum(p.numel() for p in uni.parameters())
    assert uni_params < old_params * 0.55, (
        f"expected >45% param savings: {uni_params} vs {old_params}"
    )

    uni.eval()
    core_ids = torch.randint(0, 20, (4, 9))
    pan_ids = torch.randint(0, 20, (4, 202))
    pfr = torch.tensor([[0.0, 0.0, math.log1p(9.0)]] * 4)
    a_all, e_all, s_all = uni.forward_all(core_ids, pan_ids, pfr, "I", same_chain=True)
    assert torch.allclose(
        a_all, uni.forward_task("affinity", core_ids, pan_ids, pfr, "I", same_chain=True), atol=1e-6
    )
    assert torch.allclose(
        e_all, uni.forward_task("elution", core_ids, pan_ids, pfr, "I", same_chain=True), atol=1e-6
    )
    assert torch.allclose(
        s_all,
        uni.forward_task("stability", core_ids, pan_ids, pfr, "I", same_chain=True),
        atol=1e-6,
    )

    # With elution_basis_grad_scale=0.0, elution loss must produce exact 0.0 grad on shared_mhc_v
    uni.train()
    uni.zero_grad(set_to_none=True)
    with torch.no_grad():
        uni.task_readouts["elution"].shared_linear.weight.fill_(0.05)
    e_out = uni.forward_task("elution", core_ids, pan_ids, pfr, "I", same_chain=True)
    e_out.sum().backward()
    assert uni.shared_mhc_v.grad is None or float(uni.shared_mhc_v.grad.abs().sum()) == 0.0


def test_full_modular_presto_v50_unified_biophysics_end_to_end_and_warmstart(tmp_path):
    from presto.models.defaults import default_model_config
    from presto.models.presto import Presto, PrestoConfig
    from presto.training.modular import (
        initialize_from_checkpoint,
        load_checkpoint,
        save_checkpoint,
        train_step,
    )

    torch.manual_seed(11)
    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")
    base_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
        unified_pocket_bilinear=True,
        unified_pocket_elution_grad_scale=0.25,
        pmhc_biophysics_core=True,
        pmhc_biophysics_soft_coop=False,
    )
    cfg = PrestoConfig.from_dict(base_d)
    model = Presto(cfg)

    # Confirm 3 legacy pocket bilinears & 4 disconnected kinetic heads are deleted!
    assert hasattr(model, "unified_pocket_bilinear")
    assert hasattr(model, "biophysics_core")
    assert not hasattr(model, "direct_pocket_bilinear")
    assert not hasattr(model, "elution_pocket_bilinear")
    assert not hasattr(model, "stability_pocket_bilinear")
    for k_ep in ("half_life", "koff", "kon", "td50"):
        assert k_ep not in model.heads
    assert model.assay_layer.decoder is None

    scales = {
        ep: TargetScale(mean, std, 100)
        for ep, (mean, std) in {
            "ic50": (2.5, 1.4),
            "ec50": (2.5, 1.4),
            "kd": (2.4, 1.3),
            "kd_via_ic50": (2.4, 1.3),
            "kd_via_ec50": (2.4, 1.3),
            "half_life": (2.0, 0.9),
            "koff": (-3.5, 1.1),
            "kon": (4.0, 0.8),
            "td50": (52.0, 9.0),
        }.items()
    }
    model.biophysics_core.set_target_scales(scales)

    rows = [
        Observation(
            "r_ic50", "iedb", "ic50", "NLVPMVATV", (mhc_i,), value=120.0, unit="nM", split="train"
        ),
        Observation(
            "r_hl",
            "stab",
            "half_life",
            "NLVPMVATV",
            (mhc_i,),
            value=240.0,
            unit="min",
            split="train",
        ),
        Observation(
            "r_koff", "iedb", "koff", "NLVPMVATV", (mhc_i,), value=5e-5, unit="1/s", split="train"
        ),
        Observation(
            "r_kon", "iedb", "kon", "NLVPMVATV", (mhc_i,), value=1e4, unit="1/(M*s)", split="train"
        ),
        Observation(
            "r_td50", "iedb", "td50", "NLVPMVATV", (mhc_i,), value=58.0, unit="C", split="train"
        ),
        Observation(
            "r_qb",
            "iedb",
            "qualitative_binding",
            "PKYVKQNTLKLAT",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "r_elut_p",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "r_elut_n",
            "ms",
            "elution_observation",
            "AAAAAAAAA",
            (mhc_i,),
            value=0.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "r_tc",
            "iedb",
            "tcell_response",
            "NLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(coreceptor="CD8"),
            tcell_track=cfg.tcell_tracks[0],
        ),
    ]

    # Check vectorized vs non-vectorized exact parity
    model.eval()
    with torch.no_grad():
        model._disable_batch_vectorization = False
        out_vec = model(rows)
        model._disable_batch_vectorization = True
        out_seq = model(rows)
        model._disable_batch_vectorization = False
    for pv, ps in zip(out_vec, out_seq, strict=True):
        assert float(pv.value) == pytest.approx(float(ps.value), abs=1e-4)

    # Run train_step + save_checkpoint -> load_checkpoint round-trip
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    res = train_step(model, opt, rows, scales, bio_prior_anchor_weight=0.05)
    assert math.isfinite(float(res["loss"]))
    ckpt_v5 = tmp_path / "v50.pt"
    save_checkpoint(ckpt_v5, model, scales)
    reloaded, _, _ = load_checkpoint(ckpt_v5)
    assert hasattr(reloaded, "unified_pocket_bilinear") and hasattr(reloaded, "biophysics_core")
    from presto.models.modular_dependencies import staged_elution_parameters

    elut_deps = staged_elution_parameters(reloaded)
    assert not any("kinetic_method_offset" in p for p in elut_deps)
    assert not any("tm0_" in p or "td50_" in p for p in elut_deps)

    # Warm-start migration from legacy v4.10 checkpoint -> v5.0 unified biophysics model
    v410_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        assay_head_mode="nonlinear",
        groove_topology_embedding=True,
    )
    v410_model = Presto(PrestoConfig.from_dict(v410_d))
    ckpt_v4 = tmp_path / "v410_parent.pt"
    save_checkpoint(ckpt_v4, v410_model, scales)

    v5_fresh = Presto(cfg)
    migration = initialize_from_checkpoint(v5_fresh, ckpt_v4, allow_interaction_expansion=True)
    assert len(migration["inherited_parameters"]) > 20

    # Also verify pmhc_biophysics_soft_coop=True works end-to-end with finite loss & regularization
    soft_d = dict(base_d)
    soft_d["pmhc_biophysics_soft_coop"] = True
    soft_model = Presto(PrestoConfig.from_dict(soft_d))
    soft_model.biophysics_core.set_target_scales(scales)
    soft_opt = torch.optim.AdamW(soft_model.parameters(), lr=1e-3)
    soft_res = train_step(soft_model, soft_opt, rows, scales, bio_prior_anchor_weight=0.05)
    assert math.isfinite(float(soft_res["loss"]))


def test_teipp_guard_skips_tap_ko_anchors_on_signal_peptides():
    from presto.training.apc_contrasts import _looks_like_teipp_or_signal

    mhc_i = _sample_mhc("I")
    sig_row = Observation(
        "s1",
        "ms",
        "elution_observation",
        "LLALLLVLL",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(n_terminus=True),
    )
    hydro_row = Observation(
        "s2",
        "ms",
        "elution_observation",
        "MLAVVLLLA",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    cyto_row = Observation(
        "c1",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    assert _looks_like_teipp_or_signal(sig_row) is True
    assert _looks_like_teipp_or_signal(hydro_row) is True
    assert _looks_like_teipp_or_signal(cyto_row) is False


def test_v50_warm_start_transfers_decoder_and_pocket_bilinear_with_low_step0_shock(tmp_path):
    """Migrating legacy v4 monotone_calibrated -> v5 MLP-koff + UnifiedPocketBilinear matches."""
    from presto.models.defaults import default_model_config
    from presto.models.presto import Presto, PrestoConfig
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    torch.manual_seed(77)
    mhc_i = _sample_mhc("I")
    scales = {
        ep: TargetScale(mean, std, 100)
        for ep, (mean, std) in {
            "ic50": (2.5, 1.4),
            "ec50": (2.5, 1.4),
            "kd": (2.4, 1.3),
            "kd_via_ic50": (2.4, 1.3),
            "kd_via_ec50": (2.4, 1.3),
            "half_life": (2.0, 0.9),
            "koff": (-3.5, 1.1),
            "kon": (4.0, 0.8),
            "td50": (52.0, 9.0),
        }.items()
    }
    legacy_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
    )
    legacy_m = Presto(PrestoConfig.from_dict(legacy_d))
    # Give direct_pocket_bilinear zero MLP so linear/bilinear transfer is testable directly
    with torch.no_grad():
        for cls in ("I", "II"):
            nn_mod = legacy_m.direct_pocket_bilinear.by_class[cls]
            nn_mod.mlp[-1].weight.zero_()
            nn_mod.mlp[-1].bias.zero_()
            # Make I and II factors identical so shared average is exact
            nn_mod.pep_u.copy_(legacy_m.direct_pocket_bilinear.by_class["I"].pep_u)
            nn_mod.mhc_v.copy_(legacy_m.direct_pocket_bilinear.by_class["I"].mhc_v)
            nn_mod.pep_bias.copy_(legacy_m.direct_pocket_bilinear.by_class["I"].pep_bias)
            nn_mod.mhc_bias.copy_(legacy_m.direct_pocket_bilinear.by_class["I"].mhc_bias)
    ckpt_v4 = tmp_path / "legacy_b3.pt"
    save_checkpoint(ckpt_v4, legacy_m, scales)

    v5_d = dict(legacy_d)
    v5_d["unified_pocket_bilinear"] = True
    v5_d["pmhc_biophysics_core"] = True
    v5_d["pmhc_biophysics_soft_coop"] = True
    v5_d["pmhc_biophysics_mlp_koff"] = True
    v5_m = Presto(PrestoConfig.from_dict(v5_d))
    mig = initialize_from_checkpoint(v5_m, ckpt_v4, allow_interaction_expansion=True)
    assert "biophysics_core.koff_head<-assay_layer.decoder" in mig["v50_warm_transferred"]
    assert "unified_pocket_bilinear<-direct_pocket_bilinear" in mig["v50_warm_transferred"]

    probe = [
        Observation(
            "ic1", "iedb", "ic50", "NLVPMVATV", (mhc_i,), value=100.0, unit="nM", split="train"
        ),
        Observation(
            "ic2", "iedb", "ic50", "GILGFVFTL", (mhc_i,), value=5000.0, unit="nM", split="train"
        ),
    ]
    legacy_m.eval()
    v5_m.eval()
    with torch.no_grad():
        out_old = legacy_m(probe)
        out_new = v5_m(probe)
    for po, pn in zip(out_old, out_new, strict=True):
        assert float(pn.value) == pytest.approx(float(po.value), abs=1e-2)

    # Warm-start with unified_pocket_class_residual=True preserves distinct Class I & II factors
    torch.manual_seed(88)
    mhc_ii = _sample_mhc("II")
    with torch.no_grad():
        legacy_m.direct_pocket_bilinear.by_class["II"].pep_u.normal_(0.0, 0.3)
        legacy_m.direct_pocket_bilinear.by_class["II"].mhc_v.normal_(0.0, 0.3)
        legacy_m.direct_pocket_bilinear.by_class["II"].pep_bias.normal_(0.0, 0.2)
        legacy_m.direct_pocket_bilinear.by_class["II"].mhc_bias.normal_(0.0, 0.2)
    ckpt_v4_cls = tmp_path / "legacy_b3_cls.pt"
    save_checkpoint(ckpt_v4_cls, legacy_m, scales)
    v5_cls_d = dict(v5_d)
    v5_cls_d["unified_pocket_class_residual"] = True
    v5_cls_m = Presto(PrestoConfig.from_dict(v5_cls_d))
    initialize_from_checkpoint(v5_cls_m, ckpt_v4_cls, allow_interaction_expansion=True)
    probe_both = [
        Observation(
            "ic1", "iedb", "ic50", "NLVPMVATV", (mhc_i,), value=100.0, unit="nM", split="train"
        ),
        Observation(
            "ic2", "iedb", "ic50", "PKYVKQNTLKLAT", (mhc_ii,), value=500.0, unit="nM", split="train"
        ),
    ]
    legacy_m.eval()
    v5_cls_m.eval()
    with torch.no_grad():
        out_old2 = legacy_m(probe_both)
        out_new2 = v5_cls_m(probe_both)
    for po, pn in zip(out_old2, out_new2, strict=True):
        assert float(pn.value) == pytest.approx(float(po.value), abs=1e-2)


def test_negative_schedules_and_biological_apc_yield_priors():
    """Verify cosine decay schedules for causal/OTF negatives & biologically scoped APC priors."""
    import random

    from presto.models.defaults import default_model_config
    from presto.models.presto import PrestoConfig
    from presto.training.apc_contrasts import APCContrastPool
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")

    # 1. CausalCrossEndpointNegativeGenerator cosine decay schedule + tcell_track train_step check
    cfg_tc_d = default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    cfg_tc = PrestoConfig.from_dict(cfg_tc_d)
    assert len(cfg_tc.tcell_tracks) > 0
    gen = CausalCrossEndpointNegativeGenerator(
        config=CausalNegativeConfig(
            quant_elution_weight=0.40,
            quant_tcell_weight=0.20,
            schedule="cosine_decay",
            min_weight_scale=0.20,
        ),
        default_tcell_track=cfg_tc.tcell_tracks[0],
    )
    assert gen.weight_scale(0, 1000) == pytest.approx(1.0)
    assert gen.weight_scale(500, 1000) == pytest.approx(0.60)
    assert gen.weight_scale(1000, 1000) == pytest.approx(0.20)
    nb_row = Observation(
        "nb1", "iedb", "ic50", "AAAAAAAAA", (mhc_i,), value=50000.0, unit="nM", split="train"
    )
    aug_start, _ = gen.augment_batch([nb_row], step=0, total_steps=1000)
    aug_end, _ = gen.augment_batch([nb_row], step=1000, total_steps=1000)
    w_start = [r.provenance["loss_weight"] for r in aug_start if r.provenance.get("causal_neg")]
    w_end = [r.provenance["loss_weight"] for r in aug_end if r.provenance.get("causal_neg")]
    assert w_start == pytest.approx([0.40, 0.20])
    assert w_end == pytest.approx([0.08, 0.04])
    tc_emitted = [r for r in aug_start if r.endpoint == "tcell_response"]
    assert len(tc_emitted) == 1 and tc_emitted[0].tcell_track == cfg_tc.tcell_tracks[0]
    from presto.models.presto import Presto
    from presto.training.modular import train_step

    tc_model = Presto(cfg_tc)
    tc_opt = torch.optim.AdamW(tc_model.parameters(), lr=1e-3)
    tc_res = train_step(
        tc_model,
        tc_opt,
        aug_start,
        {"ic50": TargetScale(2.5, 1.4, 100)},
    )
    assert math.isfinite(float(tc_res["loss"]))

    # 2. OnTheFlyElutionDecoySampler decoy_loss_weight + cosine decay schedule
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id={"P1": "M" + "ACDEFGHIKLMNPQRSTVWY" * 4},
        k_uniform=2,
        k_same_protein=0,
        apply_to_all_elution_positives=True,
        decoy_loss_weight=0.50,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.10,
    )
    assert sampler.effective_decoy_weight(step=0, total_steps=1000) == pytest.approx(0.50)
    assert sampler.effective_decoy_weight(step=500, total_steps=1000) == pytest.approx(0.30)
    assert sampler.effective_decoy_weight(step=1000, total_steps=1000) == pytest.approx(0.10)
    elut_pos = Observation(
        "e1",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    dec_end = sampler.augment_batch([elut_pos], random.Random(0), step=1000, total_steps=1000)
    assert len(dec_end) == 3
    for d in dec_end[1:]:
        assert d.provenance["loss_weight"] == pytest.approx(0.10)

    # 3. Biologically scoped APC yield priors exclude IL2 and ambiguous TAX1BP1
    cfg_d = default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    cfg_d["cytokines"] = ["IFNG", "TNFA", "IL2", "GMCSF", "IL4"]
    cfg_d["interventions"] = ["knockout:TAP1", "knockdown:TAX1BP1"]
    cfg = PrestoConfig.from_dict(cfg_d)
    rows_apc = [
        Observation(
            "a1",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            "a2",
            "ms",
            "elution_observation",
            "PKYVKQNTLKLAT",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
        ),
    ]
    pool = APCContrastPool(rows_apc, cfg)
    assert "cytokine:IFNG" in pool.yield_buckets
    assert "cytokine:TNFA" in pool.yield_buckets
    assert "cytokine:GMCSF" in pool.yield_buckets
    assert "cytokine:IL4" in pool.yield_buckets
    assert "cytokine:IL2" not in pool.yield_buckets
    assert "gene:TAP1" in pool.yield_buckets


def test_apc_expressive_asinh_parity_gradients_editor_exemption_and_prefetch_subset():
    """Verify apc_expressive_asinh parity, non-vanishing grads, editor exemption & prefetch."""
    from presto.data.modular import ContextAssertion
    from presto.models.defaults import default_model_config
    from presto.models.presto import Presto, PrestoConfig
    from presto.training.apc_contrasts import APCContrastPool

    torch.manual_seed(123)
    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")
    cfg_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
        unified_pocket_bilinear=True,
        pmhc_biophysics_core=True,
        pmhc_biophysics_soft_coop=True,
        pmhc_biophysics_mlp_koff=True,
        apc_expressive_asinh=True,
    )
    cfg_d["interventions"] = [
        "knockout:TAP1",
        "knockout:TAPBP",
        "knockout:ERAP1",
        "knockout:ERAP2",
        "knockout:TAPBPR",
        "knockout:HLA-DM",
    ]
    cfg = PrestoConfig.from_dict(cfg_d)
    assert cfg.to_dict()["apc_expressive_asinh"] is True
    model = Presto(cfg)
    model.biophysics_core.set_target_scales(
        {
            "ic50": TargetScale(2.5, 1.4, 100),
            "half_life": TargetScale(2.0, 0.9, 100),
            "koff": TargetScale(-3.5, 1.1, 100),
            "kon": TargetScale(4.0, 0.8, 100),
            "td50": TargetScale(52.0, 9.0, 100),
        }
    )

    # Give non-zero weights to zero-initialized residual/edit/APC projections so parity is strict
    with torch.no_grad():
        for name, p in model.named_parameters():
            if (
                any(
                    k in name
                    for k in (
                        "elution_shared.",
                        "apm_state.",
                        "elution_pmhc_mlp",
                    )
                )
                and p.ndim >= 2
            ):
                p.normal_(0.0, 0.25)

    rows = [
        Observation(
            "wt1",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(source_n="KLMNP", source_c="QRSTV"),
        ),
        Observation(
            "tapbp_ko",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(
                source_n="KLMNP",
                source_c="QRSTV",
                interventions={"knockout:TAPBP": ContextAssertion("present")},
            ),
        ),
        Observation(
            "erap1_ko",
            "ms",
            "elution_observation",
            "ANLVPMVATV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(
                source_n="KLMNP",
                source_c="QRSTV",
                interventions={"knockout:ERAP1": ContextAssertion("present")},
            ),
        ),
        Observation(
            "tap1_ko",
            "ms",
            "elution_observation",
            "NLVPMVATV",
            (mhc_i,),
            value=0.0,
            unit="binary",
            split="train",
            context=Context(interventions={"knockout:TAP1": ContextAssertion("present")}),
        ),
        Observation(
            "dm_ko_ii",
            "ms",
            "elution_observation",
            "PKYVKQNTLKLAT",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(interventions={"knockout:HLA-DM": ContextAssertion("present")}),
        ),
    ]

    # 1. Exact vectorized vs non-vectorized parity under apc_expressive_asinh + biophysics_core
    model.eval()
    with torch.no_grad():
        model._disable_batch_vectorization = False
        out_vec = model(rows)
        model._disable_batch_vectorization = True
        out_seq = model(rows)
        model._disable_batch_vectorization = False
    for pv, ps in zip(out_vec, out_seq, strict=True):
        assert float(pv.value) == pytest.approx(float(ps.value), abs=1e-4)

    # 2. Non-vanishing asinh gradient vs saturating tanh at large pre-activation (z=5.0)
    z_asinh = torch.tensor(5.0, requires_grad=True)
    torch.asinh(z_asinh).backward()
    z_tanh = torch.tensor(5.0, requires_grad=True)
    torch.tanh(z_tanh).backward()
    assert float(z_asinh.grad) > 100.0 * float(z_tanh.grad)

    # 3. Repertoire trimmers/editors (ERAP1/ERAP2/TAPBPR) exempted from flat yield_buckets
    pool = APCContrastPool(rows, cfg)
    assert "gene:TAP1" in pool.yield_buckets
    assert "gene:ERAP1" not in pool.yield_buckets
    assert "gene:ERAP2" not in pool.yield_buckets
    assert "gene:TAPBPR" not in pool.yield_buckets

    # 4. Prefetcher subset hit in _encode(): subset of >=16 & >=50% prepacked rows reuses cache
    from presto.training.cuda_prefetch import prepack_batch_cpu, prepared_batch_context

    aa = "ACDEFGHIKLMNPQRSTVWY"
    many_rows = [
        Observation(
            f"p{i}",
            "ms",
            "elution_observation",
            f"NLVPMVA{aa[i % 20]}{aa[(i * 3) % 20]}",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        )
        for i in range(20)
    ]
    prepacked = prepack_batch_cpu(many_rows, config=cfg, pin_memory=False, warm_caches=False)
    subset_rows = many_rows[:18]
    with prepared_batch_context(model, prepacked), torch.no_grad():
        encoded_sub, _ = model._encode(subset_rows)
    # Reusing the prepacked batch encodes all 20 unique peptides in one pass (including p19)
    assert many_rows[19].peptide in encoded_sub
    assert encoded_sub[subset_rows[0].peptide].shape == (cfg.d_model,)


def test_wave3_famo_balancer_vectorized_per_endpoint_and_adaln_swiglu_parity(tmp_path):
    """Verify Wave 3 FAMO adaptive multi-modal balancing & AdaLN-Zero SwiGLU exact parity."""
    from presto.data.modular import ContextAssertion
    from presto.models.defaults import default_model_config
    from presto.models.presto import Presto, PrestoConfig
    from presto.training.famo import FAMOBalancer
    from presto.training.modular import (
        batch_loss,
        initialize_from_checkpoint,
        save_checkpoint,
        train_step,
    )

    torch.manual_seed(321)
    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")

    # 1. FAMO upweights slower-improving families and respects [min_weight, max_weight] clamps
    bal = FAMOBalancer(lr=0.25, gamma=0.0, ema_beta=0.5, min_weight=0.08, max_weight=0.55)
    w0 = bal.weights()
    assert sum(w0.values()) == pytest.approx(1.0)
    bal.update({"elution": 0.50, "affinity": 1.00, "stability": 1.00, "tcell": 0.60})
    for _ in range(10):
        # Elution drops fast, stability stalls -> FAMO boosts stability vs elution
        bal.update({"elution": 0.15, "affinity": 0.70, "stability": 1.00, "tcell": 0.45})
    w1 = bal.weights()
    assert w1["stability"] > w0["stability"]
    assert all(0.08 - 1e-6 <= v <= 0.55 + 1e-6 for v in w1.values())
    st = bal.state_dict()
    bal2 = FAMOBalancer()
    bal2.load_state_dict(st)
    assert bal2.weights() == pytest.approx(w1)

    # 2. AdaLN-Zero + SwiGLU APC conditioning: exact 0 at WT/step-0 & vectorized==scalar parity
    cfg_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
    )
    cfg_d["interventions"] = ["knockout:TAPBP", "knockout:ERAP1", "knockout:TAP1"]
    cfg = PrestoConfig.from_dict(cfg_d)
    assert cfg.to_dict()["apc_adaln_swiglu"] is True
    model = Presto(cfg)

    wt_row = Observation(
        "wt",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    ko_row = Observation(
        "ko",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(interventions={"knockout:TAPBP": ContextAssertion("present")}),
    )
    ko_row2 = Observation(
        "ko2",
        "ms",
        "elution_observation",
        "ANLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(interventions={"knockout:ERAP1": ContextAssertion("present")}),
    )
    ic_row = Observation(
        "ic1", "iedb", "ic50", "NLVPMVATV", (mhc_i,), value=50.0, unit="nM", split="train"
    )
    hl_row = Observation(
        "hl1", "iedb", "half_life", "NLVPMVATV", (mhc_i,), value=120.0, unit="min", split="train"
    )
    tc_row = Observation(
        "tc1",
        "iedb",
        "tcell_response",
        "PKYVKQNTLKLAT",
        (mhc_ii,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(coreceptor="CD4"),
        tcell_track=cfg.tcell_tracks[0],
    )

    # Exact step-0 invariance (pmhc_adaln_alpha == 0) + exact WT invariance (apc_vec == 0)
    with torch.no_grad():
        model.elution_shared.pmhc_adaln_alpha.fill_(0.75)
        model.elution_shared.pmhc_swiglu_down.weight.normal_(0.0, 0.5)
        # On WT row, apc_vec is 0 -> AdaLN SwiGLU delta must be exactly 0.0
        zero_apc = torch.zeros(model.elution_shared.apc_dim)
        h_dummy = torch.randn(3, cfg.d_model)
        assert torch.allclose(
            model.elution_shared.compute_adaln_swiglu_pmhc(h_dummy, zero_apc),
            torch.zeros(3),
            atol=1e-7,
        )

    batch = [wt_row, ko_row, ko_row2, ic_row, hl_row, tc_row]
    model.eval()
    with torch.no_grad():
        model._disable_batch_vectorization = False
        out_v = model(batch)
        model._disable_batch_vectorization = True
        out_s = model(batch)
        model._disable_batch_vectorization = False
    for pv, ps in zip(out_v, out_s, strict=True):
        assert float(pv.value) == pytest.approx(float(ps.value), abs=1e-4)

    # 3. Vectorized per_endpoint & FAMO train_step run cleanly with finite loss & famo_w_* logs
    scales = {"ic50": TargetScale(2.5, 1.4, 100), "half_life": TargetScale(2.0, 0.9, 100)}
    l_pe, _ = batch_loss(
        model,
        batch,
        out_v,
        scales,
        normalization="per_endpoint",
        endpoint_weights={"elution_observation": 3.0, "ic50": 1.5, "half_life": 1.5},
    )
    assert math.isfinite(float(l_pe.detach()))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    res = train_step(
        model,
        opt,
        batch,
        scales,
        normalization="famo",
        famo_balancer=bal,
    )
    assert math.isfinite(float(res["loss"]))
    assert "famo_w_elution" in res["loss_parts"]
    assert "famo_w_stability" in res["loss_parts"]

    # 4. Warm-start migration from apc_adaln_swiglu=False -> True succeeds cleanly
    from presto.data.modular import endpoint_spec

    full_scales = {
        ep: TargetScale(2.5, 1.4, 100) for ep in cfg.endpoints if not endpoint_spec(ep).binary
    }
    parent_d = dict(cfg_d)
    parent_d["apc_adaln_swiglu"] = False
    parent_m = Presto(PrestoConfig.from_dict(parent_d))
    ckpt_p = tmp_path / "parent_no_adaln.pt"
    save_checkpoint(ckpt_p, parent_m, full_scales)
    child_m = Presto(cfg)
    mig = initialize_from_checkpoint(child_m, ckpt_p, allow_interaction_expansion=True)
    assert len(mig["inherited_parameters"]) > 20
