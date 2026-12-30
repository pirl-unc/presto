"""Unit tests for Wave D audit-driven architectural directions (Dir A, B, C, D)."""

from __future__ import annotations

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.binding_interfaces import (
    build_imgt_groove_3d_tensors,
    load_imgt_groove_3d_template,
)
from presto.models.imgt_groove import mhc_groove_grid_specs
from presto.models.presto_v8 import PrestoV8, PrestoV8Config

_HLA_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_HLA_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_HLA_DR_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_HLA_DR_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQ"
)

_MHC_I = MHCInput(
    groove1=_HLA_A2_G1,
    groove2=_HLA_A2_G2,
    mhc_class="I",
    grooves_on_same_chain=True,
)
_MHC_II = MHCInput(
    groove1=_HLA_DR_G1,
    groove2=_HLA_DR_G2,
    mhc_class="II",
    grooves_on_same_chain=False,
)


def _base_cfg(**overrides: object) -> PrestoV8Config:
    kw: dict[str, object] = {
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "q0_arch": "sliding_softpocket_fixed",
        "groove_grid_mode": "binding_groove",
        "unified_register_priors": True,
        "direct_pocket_bilinear": True,
        "direct_bilinear_rank": 8,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "physical_mz_im": True,
        "sequence_pos_encoding": "rope",
        "register_preserving_presentation": True,
        "core_relative_recognition": True,
        "separate_nk_head": True,
        "presentation_binding_model": "langmuir_occupancy",
    }
    kw.update(overrides)
    return PrestoV8Config(**kw)  # type: ignore[arg-type]


def _make_sample_rows() -> list[Observation]:
    ctx_ms = Context(
        source_n="AAAA",
        source_c="GGGG",
        ms_assay={"acquisition": "dda", "charge": 2, "alkylation": "carbamidomethyl"},
    )
    ctx_tc = Context(delivery="peptide")
    return [
        Observation(
            observation_id="o1",
            source="test",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(_MHC_I,),
            value=1.0,
            context=Context(),
        ),
        Observation(
            observation_id="o2",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(_MHC_II,),
            value=2.0,
            context=Context(),
        ),
        Observation(
            observation_id="o3",
            source="test",
            endpoint="elution_observation",
            peptide="GLCTLVAML",
            mhc=(_MHC_I,),
            value=1.0,
            context=ctx_ms,
        ),
        Observation(
            observation_id="o4",
            source="test",
            endpoint="ms_quantity:retention_time",
            peptide="NLVPMVATV",
            mhc=(),
            value=0.4,
            context=ctx_ms,
        ),
        Observation(
            observation_id="o5",
            source="test",
            endpoint="ms_quantity:ion_mobility",
            peptide="NLVPMVATV",
            mhc=(),
            value=0.9,
            context=ctx_ms,
        ),
        Observation(
            observation_id="o6",
            source="test",
            endpoint="ms_response",
            peptide="YLQPRTFLL",
            mhc=(),
            value=1.0,
            context=ctx_ms,
        ),
        Observation(
            observation_id="o7",
            source="test",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(_MHC_I,),
            value=1.0,
            assay_method="soluble_factor_release",
            context=ctx_tc,
        ),
        Observation(
            observation_id="o8",
            source="test",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLAT",
            mhc=(_MHC_II,),
            value=0.0,
            assay_method="soluble_factor_release",
            context=ctx_tc,
        ),
    ]


def test_dir_a_discrete_terminus_class1_and_ms_invariance() -> None:
    torch.manual_seed(11)
    m_a1 = PrestoV8(_base_cfg(discrete_terminus_mode="class1"))
    m_a2 = PrestoV8(_base_cfg(discrete_terminus_mode="class1_and_ms"))
    assert m_a1.q0_sliding_head is not None
    assert m_a1.q0_sliding_head.pep_closed_early_sa is None  # Strictly NO extra SA block!
    assert m_a1.q0_sliding_head.dual_term_enc is not None
    assert m_a1.q0_sliding_head.dual_term_enc.closed_n_slot_emb is not None
    assert m_a1.ms_backbone is not None and m_a1.ms_backbone.dual_term_enc is not None
    assert m_a1.ms_backbone.dual_term_enc.closed_n_slot_emb is None
    assert m_a2.ms_backbone is not None and m_a2.ms_backbone.dual_term_enc is not None
    assert m_a2.ms_backbone.dual_term_enc.closed_n_slot_emb is not None
    assert m_a2.proc_n_disc_proj is not None and m_a2.proc_c_disc_proj is not None

    # Open-groove Class II (open_prob = 0.95) gets exact 0.0 from discrete DualTerminusEncoder
    dte = m_a1.q0_sliding_head.dual_term_enc
    lens = torch.tensor([13, 15], dtype=torch.long)
    p_val = torch.ones((2, 15, 1), dtype=torch.float32)
    open_out = dte(lens, 15, torch.tensor([0.95, 0.99]), p_valid=p_val)
    closed_out = dte(lens, 15, torch.tensor([0.05, 0.10]), p_valid=p_val)
    assert float(open_out.abs().max().item()) == 0.0
    assert float(closed_out.abs().max().item()) > 1e-4

    # Forward + collated parity on both A1 and A2
    rows = _make_sample_rows()
    for mdl in (m_a1, m_a2):
        mdl.eval()
        out_raw = mdl.forward_batch(rows)
        coll = collate_observations_to_v8_batch(rows, mdl, pin_memory=False)
        out_col = mdl.forward_collated(coll)
        diff = float((out_raw["primary_mu"] - out_col["primary_mu"]).abs().max().item())
        assert diff < 1e-4, f"Collated parity drift {diff}"


def test_dir_b_shared_rope_adapter_and_detach_fly_grad_routing() -> None:
    torch.manual_seed(22)
    m_b2 = PrestoV8(_base_cfg(ms_encoder_mode="shared_rope_adapter"))
    m_b3 = PrestoV8(_base_cfg(ms_encoder_mode="shared_rope_adapter_detach_fly"))
    assert m_b2.ms_backbone is None and m_b2.ms_adapter is not None
    assert m_b3.ms_backbone is None and m_b3.ms_adapter is not None

    rows = _make_sample_rows()
    # Collated vs uncollated parity on BOTH forward_batch and forward_peptide_ms_batch
    ms_rows = [r for r in rows if r.endpoint.startswith("ms_")]
    for mdl in (m_b2, m_b3):
        mdl.eval()
        o1 = mdl.forward_batch(rows)
        c1 = collate_observations_to_v8_batch(rows, mdl, pin_memory=False)
        o2 = mdl.forward_collated(c1)
        assert float((o1["primary_mu"] - o2["primary_mu"]).abs().max().item()) < 1e-4

        p1 = mdl.forward_peptide_ms_batch(ms_rows)
        cp = collate_observations_to_v8_batch(ms_rows, mdl, pin_memory=False)
        p2 = mdl.forward_peptide_ms_batch(ms_rows, collated=cp)
        assert float((p1["primary_mu"] - p2["primary_mu"]).abs().max().item()) < 1e-4

    # Gradient routing check:
    # Under B2: ms_response (flyability) produces NON-ZERO gradients in self.encoder
    # Under B3: ms_response gives EXACT 0.0 grad in self.encoder (and >0 in ms_adapter),
    #           while RT/IM produces NON-ZERO gradients in self.encoder!
    fly_only = [r for r in ms_rows if r.endpoint == "ms_response"]
    phys_only = [r for r in ms_rows if r.endpoint.startswith("ms_quantity:")]

    m_b2.train()
    m_b2.zero_grad(set_to_none=True)
    m_b2.forward_peptide_ms_batch(fly_only)["primary_mu"].sum().backward()
    enc_grad_b2_fly = sum(
        float(p.grad.abs().sum().item()) for p in m_b2.encoder.parameters() if p.grad is not None
    )
    assert enc_grad_b2_fly > 0.0

    m_b3.train()
    m_b3.zero_grad(set_to_none=True)
    m_b3.forward_peptide_ms_batch(fly_only)["primary_mu"].sum().backward()
    enc_grad_b3_fly = sum(
        float(p.grad.abs().sum().item()) for p in m_b3.encoder.parameters() if p.grad is not None
    )
    adp_grad_b3_fly = sum(
        float(p.grad.abs().sum().item()) for p in m_b3.ms_adapter.parameters() if p.grad is not None
    )
    assert enc_grad_b3_fly == 0.0, f"Flyability leaked into shared encoder: {enc_grad_b3_fly}"
    assert adp_grad_b3_fly > 0.0

    m_b3.zero_grad(set_to_none=True)
    m_b3.forward_peptide_ms_batch(phys_only)["primary_mu"].sum().backward()
    enc_grad_b3_phys = sum(
        float(p.grad.abs().sum().item()) for p in m_b3.encoder.parameters() if p.grad is not None
    )
    assert enc_grad_b3_phys > 0.0, "RT/IM physical gradients did not reach shared encoder in D_B3!"


def test_dir_c_3d_groove_contact_bias_and_transformer_hygiene() -> None:
    tpl = load_imgt_groove_3d_template()
    bg_slots, _, _ = mhc_groove_grid_specs("binding_groove")
    assert len(bg_slots) == 87
    for h, p in bg_slots:
        key = f"{h}:{p}"
        assert key in tpl["slot_cb_xyz_angstrom"]
        assert key in tpl["class_i_cb_dist_angstrom"]
        assert key in tpl["class_ii_cb_dist_angstrom"]

    # Inference-before-training cached 3D tensor safety
    with torch.inference_mode():
        g3d = build_imgt_groove_3d_tensors(
            len(bg_slots), bg_slots, device=torch.device("cpu"), dtype=torch.float32
        )
    assert g3d["dist_i"].shape == (9, 87)
    assert g3d["dist_ii"].shape == (9, 87)
    assert g3d["dist_pair"].shape == (87, 87)

    rows = _make_sample_rows()
    for cfg in (
        _base_cfg(groove_3d_contact_bias=True),
        _base_cfg(groove_3d_contact_bias=True, groove_cross_layers=2),
        _base_cfg(use_qk_norm=True, use_rmsnorm=True, dropout=0.02),
        _base_cfg(use_qk_norm=True, use_rmsnorm=True, dropout=0.02, conformer_kernel_size=3),
    ):
        torch.manual_seed(33)
        mdl = PrestoV8(cfg)
        # First run under inference_mode, then train backward to verify zero inference-tensor leak
        mdl.eval()
        with torch.inference_mode():
            _ = mdl.forward_batch(rows)
        mdl.train()
        mdl.zero_grad(set_to_none=True)
        out = mdl.forward_batch(rows)
        assert torch.isfinite(out["primary_mu"]).all()
        out["primary_mu"].sum().backward()
        if cfg.groove_3d_contact_bias:
            assert mdl.q0_sliding_head is not None
            assert mdl.q0_sliding_head.pocket_3d_rbf_closed is not None
            g_c = mdl.q0_sliding_head.pocket_3d_rbf_closed.proj.weight.grad
            assert g_c is not None and float(g_c.abs().sum().item()) > 0.0
        if cfg.groove_cross_layers > 1:
            assert mdl.groove_cross_blocks is not None and len(mdl.groove_cross_blocks) == 2
            gc_g = sum(
                float(p.grad.abs().sum().item())
                for p in mdl.groove_cross_blocks.parameters()
                if p.grad is not None
            )
            assert gc_g > 0.0


def test_dir_d_unpaired_tcell_surface_and_strict_upstream_detachment() -> None:
    rows = [r for r in _make_sample_rows() if r.endpoint == "tcell_response"]
    for mode in ("core_rel_surface", "core_rel_surface_physchem"):
        torch.manual_seed(44)
        mdl = PrestoV8(_base_cfg(tcr_pep_surface_mode=mode))
        assert mdl.tcr_pep_proj is not None
        assert float(mdl.tcr_pep_proj.weight.abs().max().item()) > 0.0
        assert mdl.tcr_core_surf_proj is not None

        mdl.train()
        mdl.zero_grad(set_to_none=True)
        out = mdl.forward_batch(rows)
        assert torch.isfinite(out["primary_mu"]).all()
        out["primary_mu"].sum().backward()

        # Verify immediate Step-1 gradients into BOTH tcr_pep_attn and tcr_core_surf_proj
        assert mdl.tcr_pep_attn is not None
        attn_g = sum(
            float(p.grad.abs().sum().item())
            for p in mdl.tcr_pep_attn.parameters()
            if p.grad is not None
        )
        surf_g = sum(
            float(p.grad.abs().sum().item())
            for p in mdl.tcr_core_surf_proj.parameters()
            if p.grad is not None
        )
        assert attn_g > 0.0, f"tcr_pep_attn starved on Step 1 under {mode}"
        assert surf_g > 0.0, f"tcr_core_surf_proj starved on Step 1 under {mode}"

        # CRITICAL: ZERO upstream gradient leak into Stage 0/1 sequence or binding encoders!
        assert mdl.q0_sliding_head is not None
        bind_g = sum(
            float(p.grad.abs().sum().item())
            for p in mdl.q0_sliding_head.parameters()
            if p.grad is not None
        )
        enc_g = sum(
            float(p.grad.abs().sum().item()) for p in mdl.encoder.parameters() if p.grad is not None
        )
        assert bind_g == 0.0, f"T-cell leaked grad into q0_sliding_head: {bind_g}"
        assert enc_g == 0.0, f"T-cell leaked grad into SequenceEncoder: {enc_g}"
