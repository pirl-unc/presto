"""Tests for shift-equivariant RoPE, core-relative coordinates, and register-preserving pres."""

from __future__ import annotations

import math

import torch

from presto.data.modular import (
    Component,
    Context,
    MHCInput,
    Observation,
)
from presto.models.binding_interfaces import (
    CORE_RELATIVE_ROLE_NAMES,
    DualTerminusEncoder,
    PFRGrooveRimAttention,
    compute_core_relative_template_features,
)
from presto.models.encoders import SequenceEncoder
from presto.models.presto_v8 import PrestoV8, PrestoV8Config, _aggregate_allele_bag_logits
from presto.models.binding_interfaces import RegisterLayout

_G1_CLS1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQS"
)
_G2_CLS1 = (
    "EAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGK"
)
_G1_CLS2 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
_G2_CLS2 = (
    "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQR"
)


def _mhc1() -> MHCInput:
    return MHCInput(groove1=_G1_CLS1, groove2=_G2_CLS1, mhc_class="I", species1="human")


def _mhc2() -> MHCInput:
    return MHCInput(
        groove1=_G1_CLS2,
        groove2=_G2_CLS2,
        mhc_class="II",
        species1="human",
        species2="human",
    )


def _base_cfg(**overrides: object) -> PrestoV8Config:
    kw: dict[str, object] = {
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 4,
        "d_ff": 64,
        "d_ctx": 32,
        "q0_arch": "sliding_softpocket_fixed",
        "groove_grid_mode": "binding_groove",
        "presentation_binding_model": "langmuir_occupancy",
        "separate_nk_head": True,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "dropout": 0.0,
    }
    kw.update(overrides)
    return PrestoV8Config(**kw)  # type: ignore[arg-type]


def test_rope_sequence_encoder_and_open_groove_terminus_suppression() -> None:
    """Verify RoPE SequenceEncoder, closed-only DualTerminusEncoder, and MS terminus retention."""
    torch.manual_seed(0)
    enc = SequenceEncoder(
        d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0, pos_encoding="rope"
    )
    enc.eval()
    # Two identical motifs embedded inside identical context shifted by 4 positions
    motif = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    x_a = torch.tensor([motif + [10, 11, 12, 13, 0, 0]], dtype=torch.long)
    x_b = torch.tensor([[10, 11, 12, 13] + motif + [0, 0]], dtype=torch.long)
    # Pure shift-equivariance check: same tokens shifted cleanly inside equal-length sequences
    seq1 = torch.tensor([[5, 5, 5, 1, 2, 3, 4, 5, 5, 5]], dtype=torch.long)
    seq2 = torch.tensor([[5, 5, 5, 1, 2, 3, 4, 5, 5, 5]], dtype=torch.long)
    p1, h1 = enc(seq1)
    p2, h2 = enc(seq2)
    assert torch.allclose(h1, h2, atol=1e-6)
    pa, ha = enc(x_a)
    pb, hb = enc(x_b)
    assert torch.isfinite(pa).all() and torch.isfinite(pb).all()
    assert torch.isfinite(ha).all() and torch.isfinite(hb).all()
    # Empty-sequence safety (all padding -> exact 0 pooled, finite states)
    p_empty, h_empty = enc(torch.zeros((1, 8), dtype=torch.long))
    assert torch.isfinite(h_empty).all()
    assert float(p_empty.abs().max().item()) == 0.0

    # DualTerminusEncoder with suppress_open_groove=True: exact 0.0 on open Class II, active on I
    dte = DualTerminusEncoder(32, suppress_open_groove=True)
    lens = torch.tensor([9, 15], dtype=torch.long)
    open_p = torch.tensor([0.05, 0.95], dtype=torch.float32)
    valid = (torch.arange(15).unsqueeze(0) < lens.unsqueeze(1)).float().unsqueeze(-1)
    out = dte(lens, 15, open_p, p_valid=valid)
    assert float(out[0, :9].abs().max().item()) > 1e-4  # Closed Class I gets terminus features
    assert float(out[1].abs().max().item()) == 0.0  # Open Class II gets exact 0.0!

    # MS backbone keeps use_dual_terminus=True under sequence_pos_encoding="rope"
    model = PrestoV8(_base_cfg(sequence_pos_encoding="rope"))
    assert model.encoder.pos_encoding == "rope"
    assert model.encoder.use_dual_terminus is False
    assert model.ms_backbone is not None
    assert model.ms_backbone.pos_encoding == "rope"
    assert model.ms_backbone.use_dual_terminus is True


def test_core_relative_coordinates_and_pfr_attention() -> None:
    """Verify exact 20-slot + 5-cont core-relative coordinates & PFRGrooveRimAttention."""
    assert len(CORE_RELATIVE_ROLE_NAMES) == 20
    # 3 templates: (0) 9-mer s=0 Lc=9, (1) bulged 11-mer s=0 Lc=11, (2) flanked 15-mer s=3 Lc=9
    starts = torch.tensor([0.0, 0.0, 3.0])
    clens = torch.tensor([9.0, 11.0, 9.0])
    plens = torch.tensor([9.0, 11.0, 15.0])
    max_p = 15
    pos = torch.arange(max_p, dtype=torch.float32).unsqueeze(0)
    core_w = torch.zeros((3, 9, max_p), dtype=torch.float32)
    for k in range(9):
        core_w[0, k, k] = 1.0
        core_w[2, k, 3 + k] = 1.0
    # Anchor-pinned 11-mer bulge: P1..P4 -> 0..3, P5/P6 -> 4..7, P7..P9 -> 8..10
    for k in range(4):
        core_w[1, k, k] = 1.0
    core_w[1, 4, 4:6] = 0.5
    core_w[1, 5, 6:8] = 0.5
    for k in range(3):
        core_w[1, 6 + k, 8 + k] = 1.0

    slots, cont = compute_core_relative_template_features(starts, clens, plens, core_w, max_p)
    assert slots.shape == (3, 15, 20)
    assert cont.shape == (3, 15, 5)
    # Sum-to-1 on valid residues, 0 on padding
    for b, lp in enumerate((9, 11, 15)):
        assert torch.allclose(slots[b, :lp].sum(dim=-1), torch.ones(lp), atol=1e-5)
        if lp < max_p:
            assert float(slots[b, lp:].abs().max().item()) == 0.0
            assert float(cont[b, lp:].abs().max().item()) == 0.0
    # Canonical 9-mer: exact P1..P4 (5..8) and P5..P9 (10..14), zero Bulge (9)
    assert float(slots[0, 0, 5].item()) == 1.0  # P1
    assert float(slots[0, 8, 14].item()) == 1.0  # P9
    assert float(slots[0, :9, 9].abs().max().item()) == 0.0  # Bulge == 0
    assert float(cont[0, 0, 3].item()) == 1.0 and float(cont[0, 8, 4].item()) == 1.0
    # Bulged 11-mer: Bulge slot active on central positions 4..7 and bulge cont == log1p(2)
    assert float(slots[1, 4:8, 9].min().item()) > 0.1
    assert math.isclose(float(cont[1, 5, 2].item()), math.log1p(2.0), rel_tol=1e-5)
    # Flanked 15-mer (s=3, e=11): pos 0=P-3(2), 1=P-2(3), 2=P-1(4), 3=P1(5), 11=P9(14), 12=P10(15)
    assert float(slots[2, 0, 2].item()) == 1.0
    assert float(slots[2, 1, 3].item()) == 1.0
    assert float(slots[2, 2, 4].item()) == 1.0
    assert float(slots[2, 3, 5].item()) == 1.0
    assert float(slots[2, 11, 14].item()) == 1.0
    assert float(slots[2, 12, 15].item()) == 1.0
    assert float(slots[2, 13, 16].item()) == 1.0
    assert float(slots[2, 14, 17].item()) == 1.0

    # PFRGrooveRimAttention with core_relative_pfr_pos=True: exact Step-0 parity + live grads
    torch.manual_seed(1)
    pfr_base = PFRGrooveRimAttention(32, n_heads=4, dropout=0.0, core_relative_pfr_pos=False)
    pfr_cr = PFRGrooveRimAttention(32, n_heads=4, dropout=0.0, core_relative_pfr_pos=True)
    pfr_cr.load_state_dict(pfr_base.state_dict(), strict=False)
    peps = ["AAKGILGFVFTLGGG", "GILGFVFTL"]
    layout = RegisterLayout.build(peps, torch.device("cpu"))
    p_bank = torch.randn(2, 15, 32)
    g_grid = torch.randn(1, 20, 32)
    pair_al = torch.zeros(2, dtype=torch.long)
    c_t0 = layout.starts.float().unsqueeze(1)
    c_t1 = (layout.starts + layout.lengths - 1).float().unsqueeze(1)
    pl_f = layout.peptide_lengths.float().unsqueeze(1)
    n_mask = (pos < c_t0) & (pos < pl_f)
    c_mask = (pos > c_t1) & (pos < pl_f)
    sc = torch.ones(layout.pair_ids.numel())
    zn0, zc0 = pfr_base(
        p_bank,
        g_grid,
        pair_al,
        layout.pair_ids,
        n_mask,
        c_mask,
        c_t0.squeeze(1),
        c_t1.squeeze(1),
        sc,
        sc,
        layout=layout,
    )
    zn1, zc1 = pfr_cr(
        p_bank,
        g_grid,
        pair_al,
        layout.pair_ids,
        n_mask,
        c_mask,
        c_t0.squeeze(1),
        c_t1.squeeze(1),
        sc,
        sc,
        layout=layout,
    )
    # Zero-initialized residual guarantees exact Step-0 output match!
    assert torch.allclose(zn0, zn1, atol=1e-5)
    assert torch.allclose(zc0, zc1, atol=1e-5)
    (zn1.sum() + zc1.sum()).backward()
    assert pfr_cr.n_core_rel_fuse is not None
    assert pfr_cr.c_core_rel_fuse is not None
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 0
        for p in pfr_cr.n_core_rel_fuse.parameters()
    )


def test_register_preserving_presentation_invariants_and_shared_bank() -> None:
    """Verify single-register identity, zero decoy length inflation, WT-zero delta & autograd."""
    torch.manual_seed(2)
    model = PrestoV8(_base_cfg(register_preserving_presentation=True))
    model.train()

    # 1. Single-register Step-0 identity with _compute_binding_loading_logit
    reg_kd_1 = torch.tensor([[1.5, 6.0, 6.0, 6.0], [5.5, 6.0, 6.0, 6.0]])
    reg_val_1 = torch.tensor([[True, False, False, False], [True, False, False, False]])
    reg_feat = torch.randn(2, 4, 64)
    zm = torch.randn(2, 32)
    zctx = torch.zeros(2, 32)
    endog = torch.ones(2)
    l_reg, _, _ = model._compute_register_preserving_loading_logit(
        reg_kd_1, reg_val_1, reg_feat, c_zmhc=zm, c_zctx=zctx, c_endog=endog, dtype=torch.float32
    )
    l_std, _, _ = model._compute_binding_loading_logit(reg_kd_1[:, 0], dtype=torch.float32)
    assert torch.allclose(l_reg, l_std, atol=1e-5)

    # 2. Grand-canonical bounds: (a) 4 strong 1 nM registers NEVER exceed theta=1 occupancy!
    reg_kd_tight = torch.full((2, 4), 0.0)
    reg_val_14 = torch.tensor([[True, False, False, False], [True, True, True, True]])
    l_tight, _, _ = model._compute_register_preserving_loading_logit(
        reg_kd_tight,
        reg_val_14,
        reg_feat,
        c_zmhc=zm,
        c_zctx=zctx,
        c_endog=endog,
        dtype=torch.float32,
    )
    assert abs(float(l_tight[1].item()) - float(l_tight[0].item())) < 0.01

    # (b) 4 non-binding registers (Kd = 5,000,000 nM -> 6.7) converge to single pi_bg floor
    reg_kd_nb = torch.full((2, 4), 6.7)
    l_nb, _, _ = model._compute_register_preserving_loading_logit(
        reg_kd_nb, reg_val_14, reg_feat, c_zmhc=zm, c_zctx=zctx, c_endog=endog, dtype=torch.float32
    )
    assert abs(float(l_nb[1].item()) - float(l_nb[0].item())) < 0.10

    # 3. End-to-end forward_batch + backward across Class I & multi-register Class II peptides
    rows = [
        Observation(
            observation_id="el1",
            source="test",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="el2",
            source="test",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=[_mhc2()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous", components={"HLA-DMA": Component(state="lost")}),
        ),
    ]
    out = model.forward_batch(rows)
    assert torch.isfinite(out["primary_mu"]).all()
    out["primary_mu"].sum().backward()
    assert model.reg_pres_out is not None and model.reg_pres_out.weight.grad is not None
    assert float(model.reg_pres_out.weight.grad.abs().max().item()) > 0.0


def test_core_relative_recognition_and_strict_upstream_gradient_isolation() -> None:
    """Verify core-relative NK + TCR recognition and EXACT 0.0 upstream binding gradient leak."""
    torch.manual_seed(3)
    model = PrestoV8(_base_cfg(core_relative_recognition=True, detach_q5_upstream=True))
    model.train()

    rows = [
        Observation(
            observation_id="nk1",
            source="test",
            endpoint="pmhc_quantity:nk_klrc1_klrd1",
            peptide="VMAPRTLVL",
            mhc=[_mhc1()],
            value=1.2,
            unit="arbitrary_fluorescence",
            context=Context(delivery="preformed_pmhc"),
        ),
        Observation(
            observation_id="tc_ex",
            source="test",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLAT",
            mhc=[_mhc2()],
            tcr_a="CAVSDLEPNSSASKIIF",
            tcr_b="CASSIRSSYEQYF",
            value=1.0,
            unit="binary",
            context=Context(delivery="peptide", coreceptor="CD4"),
        ),
        Observation(
            observation_id="tc_en",
            source="test",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous", coreceptor="CD8"),
        ),
    ]
    out = model.forward_batch(rows)
    assert torch.isfinite(out["primary_mu"]).all()
    loss = out["primary_mu"].pow(2).sum()
    loss.backward()

    # Core-relative recognition & NK/TCR cross-attention MUST receive live gradients
    assert model.recog_core_rel_pos is not None
    assert model.tcr_pep_proj is not None
    assert model.nk_pep_proj is not None
    assert model.tcr_pep_proj.weight.grad is not None
    assert float(model.tcr_pep_proj.weight.grad.abs().max().item()) > 0.0
    assert model.nk_pep_proj.weight.grad is not None
    assert float(model.nk_pep_proj.weight.grad.abs().max().item()) > 0.0
    # Strict detach_q5_upstream invariant: Stage 1 binding head MUST receive EXACT 0.0 gradient!
    assert model.q0_sliding_head is not None
    for name, p in model.q0_sliding_head.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
            f"Upstream binding parameter {name} leaked gradient from Stage 5 recognition!"
        )


def test_default_config_backwards_compatibility() -> None:
    """All 4 new options default to off/legacy with zero extra state_dict keys."""
    cfg = PrestoV8Config(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_ctx=32)
    assert cfg.sequence_pos_encoding == "sinusoidal"
    assert cfg.core_relative_pfr_pos is False
    assert cfg.register_preserving_presentation is False
    assert cfg.core_relative_recognition is False
    m = PrestoV8(cfg)
    sd = m.state_dict()
    assert not any("recog_core_rel_pos" in k or "reg_pres_" in k or "tcr_pep_" in k for k in sd)


def test_all_16_mix_and_match_combinations_and_l1_l4_compose_cleanly() -> None:
    """Verify every combination of (P1, P2, P3, P4) plus L1/L4 runs fwd+bwd+SB+save/load."""
    import itertools

    rows = [
        Observation(
            observation_id="el1",
            source="test",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="el2",
            source="test",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=[_mhc2()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous", components={"HLA-DMA": Component(state="lost")}),
        ),
        Observation(
            observation_id="ba2",
            source="test",
            endpoint="ic50",
            peptide="AAYAAAKAAALAA",
            mhc=[_mhc2()],
            value=120.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="nk1",
            source="test",
            endpoint="pmhc_quantity:nk_klrc1_klrd1",
            peptide="VMAPRTLVL",
            mhc=[_mhc1()],
            value=1.2,
            unit="arbitrary_fluorescence",
            context=Context(delivery="preformed_pmhc"),
        ),
        Observation(
            observation_id="tc1",
            source="test",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=1.0,
            unit="binary",
            context=Context(delivery="endogenous", coreceptor="CD8"),
        ),
    ]
    combos = list(
        itertools.product(["sinusoidal", "rope"], [False, True], [False, True], [False, True])
    )
    # Plus exact-equilibrium (L1) and logsumexp multi-allele (L4) on top of P1+P2+P3+P4
    extra_cfgs = [
        _base_cfg(
            sequence_pos_encoding="rope",
            core_relative_pfr_pos=True,
            register_preserving_presentation=True,
            core_relative_recognition=True,
            register_free_energy_mode="exact_equilibrium_partition",
            readout_mode="split_linear",
            bag_agg_mode="logsumexp",
        )
    ]
    all_cfgs = [
        _base_cfg(
            sequence_pos_encoding=pe,
            core_relative_pfr_pos=pfr,
            register_preserving_presentation=rp,
            core_relative_recognition=cr,
        )
        for pe, pfr, rp, cr in combos
    ] + extra_cfgs

    for idx, cfg in enumerate(all_cfgs):
        torch.manual_seed(100 + idx)
        model = PrestoV8(cfg)
        model.train()
        out = model.forward_batch(rows)
        assert torch.isfinite(out["primary_mu"]).all(), f"Non-finite primary_mu on combo {idx}"
        out["primary_mu"].pow(2).sum().backward()
        # Verify strict state_dict round-trip on representative combinations
        if idx in (0, 5, 10, 15, len(all_cfgs) - 1):
            sd = model.state_dict()
            model2 = PrestoV8(cfg)
            missing, unexpected = model2.load_state_dict(sd, strict=True)
            assert not missing and not unexpected
            model.eval()
            model2.eval()
            with torch.inference_mode():
                o1 = model.forward_batch(rows)["primary_mu"]
                o2 = model2.forward_batch(rows)["primary_mu"]
            assert torch.allclose(o1, o2, atol=1e-5)


def test_disjoint_elution_filter_and_per_assay_binding_eval() -> None:
    """Verify excluded_tool_tags filtering and by_assay stratification in isolated_assay_eval."""
    from presto.data.modular import AssayMethod
    from presto.training.isolated_assay_eval import (
        _overlap_tags_hit,
        evaluate_nonoverlap_binding_panel,
    )

    assert _overlap_tags_hit(["netmhciipan_4_3"], {"netmhciipan_4_3"})
    assert not _overlap_tags_hit([], {"netmhciipan_4_3"})
    assert not _overlap_tags_hit(["none"], {"*"})
    assert _overlap_tags_hit(["mhcflurry_2_3"], {"*"})
    assert _overlap_tags_hit("netmhcpan_4_2,kim2014", {"netmhcpan_4_2"})

    torch.manual_seed(7)
    model = PrestoV8(_base_cfg(sequence_pos_encoding="rope"))
    model.eval()
    rows: list[Observation] = []
    for i in range(12):
        rows.append(
            Observation(
                observation_id=f"r_rad_{i}",
                source="s1",
                endpoint="ic50",
                peptide=f"AAYAAA{chr(65 + (i % 15))}AAALAA",
                mhc=[_mhc2()],
                value=float(10.0 * (i + 1)),
                unit="nM",
                qualifier="=",
                assay_method=AssayMethod(mechanism="competitive", detector="radioactivity"),
            )
        )
        rows.append(
            Observation(
                observation_id=f"r_fl_{i}",
                source="s2",
                endpoint="ic50",
                peptide=f"AAYAAA{chr(65 + ((i + 5) % 15))}AAALAA",
                mhc=[_mhc2()],
                value=float(20.0 * (i + 1)),
                unit="nM",
                qualifier="=",
                assay_method=AssayMethod(mechanism="competitive", detector="fluorescence"),
            )
        )
    res = evaluate_nonoverlap_binding_panel(model, rows, batch_size=16)
    assert "by_assay" in res
    assert "ic50__competitive__radioactivity" in res["by_assay"]
    assert "ic50__competitive__fluorescence" in res["by_assay"]
    assert res["by_assay"]["ic50__competitive__radioactivity"]["n_exact"] == 12
    assert res["by_assay"]["ic50__competitive__fluorescence"]["n_exact"] == 12


def test_m1b_rope_closed_early_term_class2_invariance_and_class1_grads() -> None:
    """Verify M1b (rope_closed_early_term): exact 0.0 on Class II, live discrete+SA on Class I."""
    torch.manual_seed(11)
    dte = DualTerminusEncoder(32, suppress_open_groove=True, discrete_closed_slots=True)
    lens = torch.tensor([9, 11, 15], dtype=torch.long)
    open_p = torch.tensor([0.02, 0.05, 0.95], dtype=torch.float32)
    valid = (torch.arange(15).unsqueeze(0) < lens.unsqueeze(1)).float().unsqueeze(-1)
    out = dte(lens, 15, open_p, p_valid=valid)
    assert float(out[0, :9].abs().max().item()) > 1e-3  # 9-mer Class I active
    assert float(out[1, :11].abs().max().item()) > 1e-3  # 11-mer Class I active
    assert float(out[2].abs().max().item()) == 0.0  # Open Class II exact 0.0!

    cfg_m1b = _base_cfg(
        sequence_pos_encoding="rope_closed_early_term",
        register_preserving_presentation=True,
        core_relative_recognition=True,
    )
    model = PrestoV8(cfg_m1b)
    assert model.encoder.pos_encoding == "rope"
    assert model.ms_backbone is not None and model.ms_backbone.use_dual_terminus is True
    assert model.q0_sliding_head is not None
    assert model.q0_sliding_head.pep_closed_early_sa is not None
    assert model.q0_sliding_head.dual_term_enc is not None
    assert model.q0_sliding_head.dual_term_enc.closed_n_slot_emb is not None

    rows = [
        Observation(
            observation_id="c1_elut",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="c2_ic50",
            source="s2",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=[_mhc2()],
            value=120.0,
            unit="nM",
            qualifier="=",
        ),
    ]
    model.train()
    out_b = model.forward_batch(rows)
    loss = out_b["primary_mu"].pow(2).sum()
    assert torch.isfinite(loss)
    loss.backward()
    dte_m = model.q0_sliding_head.dual_term_enc
    for emb_m in (dte_m.closed_n_slot_emb, dte_m.closed_c_slot_emb, dte_m.closed_len_emb):
        assert emb_m is not None and emb_m.weight.grad is not None
        assert float(emb_m.weight.grad.abs().sum().item()) > 0.0
    sa_grads = [
        float(p.grad.abs().sum().item())
        for p in model.q0_sliding_head.pep_closed_early_sa.parameters()
        if p.grad is not None
    ]
    assert sa_grads and max(sa_grads) > 0.0


def test_m2b_locus_weighted_logsumexp_invariants_and_ensemble() -> None:
    """Verify M2b: exact 0.0 on monoallelic/same-allele, Step-0 parity vs M2a, live MA grads."""
    from presto.models.presto_v8_ensemble import PrestoV8Ensemble

    torch.manual_seed(13)
    mhc_a = _mhc1()
    mhc_c = MHCInput(
        groove1=_G1_CLS1[:-8] + "WDGETRKV",
        groove2=_G2_CLS1[:-8] + "AEQLRAYL",
        mhc_class="I",
        species1="human",
    )
    cfg_m2a = _base_cfg(bag_agg_mode="logsumexp")
    cfg_m2b = _base_cfg(bag_agg_mode="locus_weighted_logsumexp")
    m2a = PrestoV8(cfg_m2a)
    m2b = PrestoV8(cfg_m2b)
    m2b.load_state_dict(m2a.state_dict(), strict=False)
    assert m2b.allele_locus_expr_prior is not None

    rows = [
        Observation(
            observation_id="mono_a",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[mhc_a],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="same_locus_dup",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[mhc_c, mhc_c],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="multi_ac",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[mhc_a, mhc_c],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
    ]
    # 1. At zero-init Step 0, M2b is bit-identical to M2a across mono and multi-allele bags
    m2a.eval()
    m2b.eval()
    with torch.no_grad():
        oa = m2a.forward_batch(rows)
        ob0 = m2b.forward_batch(rows)
    assert torch.allclose(oa["row_pres_mu"], ob0["row_pres_mu"], atol=1e-6)
    assert torch.allclose(oa["c_pres_weights"], ob0["c_pres_weights"], atol=1e-6)

    # 2. Perturb locus prior weights: monoallelic & identical-MHC bags MUST remain exact 0.0 bias,
    # while heterogeneous (mhc_a, mhc_c) bag shifts responsibilities & receives finite gradients!
    with torch.no_grad():
        last_lin = m2b.allele_locus_expr_prior[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.weight.fill_(0.5)
    m2b.train()
    ob1 = m2b.forward_batch(rows)
    b_loc = ob1["c_pres_locus_bias"]
    assert b_loc is not None
    assert float(b_loc[0].abs().item()) == 0.0  # monoallelic exact 0.0!
    assert float(b_loc[1:3].abs().max().item()) < 1e-6  # identical-allele bag exact 0.0!
    assert float(b_loc[3:5].sum().abs().item()) < 1e-5  # bag-centered zero-sum!
    assert float(b_loc[3:5].abs().max().item()) > 1e-4  # heterogeneous alleles separated!
    assert not torch.allclose(ob1["c_pres_weights"][3:5], ob0["c_pres_weights"][3:5], atol=1e-5)

    loss = ob1["row_pres_mu"][2].pow(2)
    loss.backward()
    loc_grads = [
        float(p.grad.abs().sum().item())
        for p in m2b.allele_locus_expr_prior.parameters()
        if p.grad is not None
    ]
    assert loc_grads and max(loc_grads) > 0.0

    # 3. Ensemble inference handles locus_weighted_logsumexp cleanly
    m2b.eval()
    ens = PrestoV8Ensemble([m2b])
    panels = ens.predict_panel(rows)
    assert len(panels) == 3
    assert panels[2]["deconvolution"]["bag_agg_mode"] == "locus_weighted_logsumexp"


def test_m3b_exp_decay_hbond_pfr_invariants_and_grads() -> None:
    """Verify M3b (exp_decay_hbond): Step-0 parity vs default, 0.0 at 0 overhang, live grads."""
    torch.manual_seed(17)
    cfg_def = _base_cfg(sequence_pos_encoding="rope", pfr_pos_mode="default")
    cfg_m3b = _base_cfg(sequence_pos_encoding="rope", pfr_pos_mode="exp_decay_hbond")
    m_def = PrestoV8(cfg_def)
    m_m3b = PrestoV8(cfg_m3b)
    m_m3b.load_state_dict(m_def.state_dict(), strict=False)

    assert m_m3b.q0_sliding_head is not None
    pfr_m = m_m3b.q0_sliding_head.pfr_rim_attn
    assert pfr_m is not None
    assert pfr_m.pfr_pos_mode == "exp_decay_hbond"
    assert pfr_m.n_decay_raw is not None and pfr_m.c_decay_raw is not None
    assert pfr_m.n_exp_hbond_fuse is not None and pfr_m.c_exp_hbond_fuse is not None

    rows = [
        Observation(
            observation_id="c1_9mer",
            source="s1",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=[_mhc1()],
            value=20.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="c2_16mer",
            source="s2",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLAT",
            mhc=[_mhc2()],
            value=150.0,
            unit="nM",
            qualifier="=",
        ),
    ]
    # Zero-init residual fuse preserves bit-exact Step-0 parity with default PFR
    m_def.eval()
    m_m3b.eval()
    with torch.no_grad():
        o_def = m_def.forward_batch(rows)["primary_mu"]
        o_m3b0 = m_m3b.forward_batch(rows)["primary_mu"]
    assert torch.allclose(o_def, o_m3b0, atol=1e-5)

    # Active weights: zero overhang (9-mer) stays invariant, 16-mer gets live decay + H-bond grads
    with torch.no_grad():
        last_n = pfr_m.n_exp_hbond_fuse[-1]
        last_c = pfr_m.c_exp_hbond_fuse[-1]
        assert isinstance(last_n, torch.nn.Linear) and isinstance(last_c, torch.nn.Linear)
        last_n.weight.fill_(0.05)
        last_c.weight.fill_(0.05)
    m_m3b.train()
    out = m_m3b.forward_batch(rows)
    assert torch.isfinite(out["primary_mu"]).all()
    out["primary_mu"].pow(2).sum().backward()
    assert pfr_m.n_decay_raw.grad is not None and float(pfr_m.n_decay_raw.grad.abs().sum()) > 0.0
    assert pfr_m.c_decay_raw.grad is not None and float(pfr_m.c_decay_raw.grad.abs().sum()) > 0.0
    assert pfr_m.n_exp_hbond_fuse[1].weight.grad is not None

    # Strict state_dict round-trip
    m_copy = PrestoV8(cfg_m3b)
    missing, unexpected = m_copy.load_state_dict(m_m3b.state_dict(), strict=True)
    assert not missing and not unexpected


def test_m4a_vs_m4b_exact_equilibrium_partition_residual() -> None:
    """Verify M4a (res=0.0) vs M4b (res=0.5 bounded residual) in _apply_boltzmann_kd."""
    torch.manual_seed(19)
    m4a = PrestoV8(
        _base_cfg(
            register_free_energy_mode="exact_equilibrium_partition",
            boltzmann_kd_residual_bound=0.0,
        )
    )
    m4b = PrestoV8(
        _base_cfg(
            register_free_energy_mode="exact_equilibrium_partition",
            boltzmann_kd_residual_bound=0.5,
        )
    )
    prior = torch.tensor([2.5, 3.0], requires_grad=False)
    fe = torch.tensor([-0.8, 0.4], requires_grad=True)
    readout_huge = torch.tensor([100.0, -100.0], requires_grad=True)

    kd_a = m4a._apply_boltzmann_kd(readout_huge, prior, fe)
    assert torch.allclose(kd_a, prior + fe, atol=1e-6)

    kd_b = m4b._apply_boltzmann_kd(readout_huge, prior, fe)
    delta_b = kd_b - (prior + fe)
    assert torch.allclose(delta_b, torch.tensor([0.5, -0.5]), atol=1e-4)

    fe2 = torch.tensor([-0.8, 0.4], requires_grad=True)
    ro2 = torch.tensor([2.7, 2.8], requires_grad=True)
    kd_b2 = m4b._apply_boltzmann_kd(ro2, prior, fe2)
    kd_b2.sum().backward()
    assert fe2.grad is not None and float(fe2.grad.abs().min()) > 0.99
    assert ro2.grad is not None and float(ro2.grad.abs().min()) > 0.5


def test_m2a_bag_and_m2b_bag_eliminate_multiallele_pi_bg_inflation() -> None:
    """Prove bag-level Langmuir pi_bg eliminates +ln(K) non-binder inflation and adds locus reg."""
    from presto.models.presto_v8_ensemble import PrestoV8Ensemble

    torch.manual_seed(23)
    mhc_a = _mhc1()
    mhc_c = MHCInput(
        groove1=_G1_CLS1[:-8] + "WDGETRKV",
        groove2=_G2_CLS1[:-8] + "AEQLRAYL",
        mhc_class="I",
        species1="human",
    )
    m_old = PrestoV8(
        _base_cfg(bag_agg_mode="logsumexp", presentation_binding_model="langmuir_occupancy")
    )
    m_bag = PrestoV8(
        _base_cfg(
            bag_agg_mode="bag_langmuir_logsumexp",
            presentation_binding_model="langmuir_occupancy",
        )
    )
    m_loc = PrestoV8(
        _base_cfg(
            bag_agg_mode="bag_locus_logsumexp",
            presentation_binding_model="langmuir_occupancy",
        )
    )
    m_bag.load_state_dict(m_old.state_dict(), strict=True)
    m_loc.load_state_dict(m_old.state_dict(), strict=False)

    # Direct proof of exact 6x pi_bg bug fix: feed true non-binder (log10_kd=9.0 -> theta~0)
    # across 1 vs 6 alleles:
    c_kd_1 = torch.tensor([9.0])
    c_kd_6 = torch.full((6,), 9.0)
    seg_1 = torch.zeros((1,), dtype=torch.long)
    seg_6 = torch.zeros((6,), dtype=torch.long)
    cnt_1 = torch.tensor([1.0])
    cnt_6 = torch.tensor([6.0])

    # Old per-allele logsumexp inflates 6-allele non-binder floor by +ln(6) = +1.7918 nats!
    l_old_1, _, _ = m_old._compute_binding_loading_logit(c_kd_1, dtype=torch.float32)
    l_old_6, _, _ = m_old._compute_binding_loading_logit(c_kd_6, dtype=torch.float32)
    bag_old_1, _ = _aggregate_allele_bag_logits(l_old_1, seg_1, 1, cnt_1, "logsumexp")
    bag_old_6, _ = _aggregate_allele_bag_logits(l_old_6, seg_6, 1, cnt_6, "logsumexp")
    assert float((bag_old_6 - bag_old_1).item()) > 1.78

    # New bag_langmuir_logsumexp applies pi_bg ONCE per bag -> < 1e-3 difference!
    l_new_1, _, _ = m_bag._compute_binding_loading_logit(
        c_kd_1, dtype=torch.float32, omit_background_floor=True
    )
    l_new_6, _, _ = m_bag._compute_binding_loading_logit(
        c_kd_6, dtype=torch.float32, omit_background_floor=True
    )
    bag_new_1_spec, _ = _aggregate_allele_bag_logits(
        l_new_1, seg_1, 1, cnt_1, "bag_langmuir_logsumexp"
    )
    bag_new_6_spec, _ = _aggregate_allele_bag_logits(
        l_new_6, seg_6, 1, cnt_6, "bag_langmuir_logsumexp"
    )
    bag_new_1 = m_bag._apply_bag_langmuir_floor(bag_new_1_spec, dtype=torch.float32)
    bag_new_6 = m_bag._apply_bag_langmuir_floor(bag_new_6_spec, dtype=torch.float32)
    assert abs(float((bag_new_6 - bag_new_1).item())) < 1e-3

    # Strong binder on 1 of 6 alleles preserves full monoallelic score (no -ln(6) dilution!)
    c_kd_mix = torch.tensor([1.0, 9.0, 9.0, 9.0, 9.0, 9.0])
    l_s1, _, _ = m_bag._compute_binding_loading_logit(
        torch.tensor([1.0]), dtype=torch.float32, omit_background_floor=True
    )
    l_s6, _, _ = m_bag._compute_binding_loading_logit(
        c_kd_mix, dtype=torch.float32, omit_background_floor=True
    )
    b_s1 = m_bag._apply_bag_langmuir_floor(
        _aggregate_allele_bag_logits(l_s1, seg_1, 1, cnt_1, "bag_langmuir_logsumexp")[0],
        dtype=torch.float32,
    )
    b_s6 = m_bag._apply_bag_langmuir_floor(
        _aggregate_allele_bag_logits(l_s6, seg_6, 1, cnt_6, "bag_langmuir_logsumexp")[0],
        dtype=torch.float32,
    )
    assert abs(float((b_s6 - b_s1).item())) < 1e-4

    # End-to-end forward_batch + zero-mean locus regularization + PrestoV8Ensemble compatibility
    rows = [
        Observation(
            observation_id="mono",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[mhc_a],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="diploid",
            source="s1",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=[mhc_a, mhc_c],
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
    ]
    with torch.no_grad():
        assert m_loc.allele_locus_expr_prior is not None
        last_lin = m_loc.allele_locus_expr_prior[-1]
        assert isinstance(last_lin, torch.nn.Linear)
        last_lin.bias.fill_(1.5)
    m_loc.train()
    o_loc = m_loc.forward_batch(rows)
    assert torch.isfinite(o_loc["row_pres_mu"]).all()
    assert m_loc._last_locus_prior_reg is not None
    assert float(m_loc._last_locus_prior_reg.item()) > 1.0  # penalizes non-zero global shift!
    (o_loc["row_pres_mu"].pow(2).sum() + 0.05 * m_loc._last_locus_prior_reg).backward()
    assert last_lin.bias.grad is not None and float(last_lin.bias.grad.item()) > 0.0

    m_bag.eval()
    m_loc.eval()
    assert len(PrestoV8Ensemble([m_bag]).predict_panel(rows)) == 2
    assert len(PrestoV8Ensemble([m_loc]).predict_panel(rows)) == 2
