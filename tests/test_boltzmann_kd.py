"""Unit tests for Coupled Boltzmann Free-Energy Kd (F7_boltzmann_kd)."""

from __future__ import annotations

import torch

from presto.data.modular import SCHEMA, AssayMethod, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.train_v8 import compute_v8_allele_swap_loss


def _make_model(*, coupled_boltzmann_kd: bool) -> PrestoV8:
    torch.manual_seed(123)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_core72",
        direct_pocket_bilinear=True,
        distinct_binding_assay_heads=True,
        dedicated_ms_encoder=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        pres_wt_delta_bound_open=0.35,
        topology_gated_aff_offset=True,
        aff_fluor_open_bound=0.5,
        coupled_boltzmann_kd=coupled_boltzmann_kd,
        boltzmann_kd_residual_bound=0.75,
    )
    return PrestoV8(cfg)


def _cls2_mhc() -> MHCInput:
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRR",
        mhc_class="II",
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _cls1_mhc() -> MHCInput:
    return MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGS",
        groove2="HTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD",
        mhc_class="I",
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _obs(oid: str, ep: str, pep: str, mhc: MHCInput, det: str = "radioactivity") -> Observation:
    return Observation(
        schema=SCHEMA,
        observation_id=oid,
        split="validation",
        endpoint=ep,
        source="test",
        peptide=pep,
        value=2.0 if ep != "elution_observation" else 1.0,
        qualifier="=",
        mhc=(mhc,),
        assay_method=AssayMethod(
            preparation="purified",
            mechanism="competitive",
            detector=det,
        )
        if ep in ("ic50", "kd", "ec50", "kon")
        else None,
    )


def test_boltzmann_kd_first_order_register_gradient_and_panel_parity() -> None:
    m_on = _make_model(coupled_boltzmann_kd=True)
    m_on.eval()
    c1, c2 = _cls1_mhc(), _cls2_mhc()
    rows = [
        _obs("r1", "ic50", "PKYVKQNTLKLATGMRNV", c2, "radioactivity"),
        _obs("r2", "ic50", "PKYVKQNTLKLATGMRNV", c2, "fluorescence"),
        _obs("r3", "kd", "GILGFVFTL", c1, "radioactivity"),
        _obs("r4", "kon", "PKYVKQNTLKLATGMRNV", c2, "radioactivity"),
        _obs("r5", "elution_observation", "PKYVKQNTLKLATGMRNV", c2),
    ]

    # 1. Exact forward_batch vs predict_panel parity (< 1e-5) across coupled endpoints
    with torch.no_grad():
        fb = m_on.forward_batch(rows)
        panels = m_on.predict_panel(rows)
    assert abs(float(fb["primary_mu"][0] - panels[0]["binding"]["ic50"][0])) < 1e-5
    assert abs(float(fb["primary_mu"][1] - panels[1]["binding"]["ic50"][0])) < 1e-5
    assert abs(float(fb["primary_mu"][2] - panels[2]["binding"]["kd"][0])) < 1e-5
    assert abs(float(fb["primary_mu"][3] - panels[3]["stability"]["kon"][0])) < 1e-5
    assert abs(float(fb["q0"]["log10_kd"][0] - panels[0]["binding"]["canonical_kd"][0])) < 1e-5
    assert torch.isfinite(fb["primary_mu"]).all()

    # 2. Direct first-order gradient flows into cand_energy_head AND direct_bilinear.energy_head
    # from BOTH Class II IC50 AND Class II elution_observation!
    for r in (rows[0], rows[4]):
        m_on.zero_grad(set_to_none=True)
        out = m_on.forward_batch([r])
        out["primary_mu"].sum().backward()
        assert m_on.q0_sliding_head is not None
        g_ce = m_on.q0_sliding_head.cand_energy_head.bias.grad
        assert g_ce is not None and float(g_ce.abs().item()) > 0.1
        assert m_on.q0_sliding_head.direct_bilinear is not None
        g_db = m_on.q0_sliding_head.direct_bilinear.energy_head.bias.grad
        assert g_db is not None and float(g_db.abs().item()) > 0.1

    # 3. Compare cand_energy_head.bias grad magnitude vs disconnected baseline (where softmax is
    # shift-invariant, so cand_energy_head.bias receives EXACTLY 0.0 gradient!)
    m_off = _make_model(coupled_boltzmann_kd=False)
    m_off.eval()
    m_off.zero_grad(set_to_none=True)
    m_off.forward_batch([rows[0]])["primary_mu"].sum().backward()
    assert m_off.q0_sliding_head is not None
    g_off = m_off.q0_sliding_head.cand_energy_head.bias.grad
    assert g_off is not None and float(g_off.abs().item()) < 1e-6


def test_boltzmann_kd_seqonly_invariance_and_allele_swap_grad() -> None:
    m = _make_model(coupled_boltzmann_kd=True)
    m.eval()
    c2_labeled = _cls2_mhc()
    c2_unlabeled = MHCInput(
        groove1=c2_labeled.groove1,
        groove2=c2_labeled.groove2,
        mhc_class=None,
        class_override=None,
        grooves_on_same_chain=None,
    )
    with torch.no_grad():
        r_lab = m.forward_batch([_obs("a", "ic50", "PKYVKQNTLKLATGMR", c2_labeled)])
        r_unl = m.forward_batch([_obs("b", "ic50", "PKYVKQNTLKLATGMR", c2_unlabeled)])
    assert float((r_lab["primary_mu"] - r_unl["primary_mu"]).abs().max().item()) < 1e-6

    # AlleleSwap loss also flows directly through coupled Boltzmann Kd into cand_energy_head!
    grp = AlleleSwapGroup(
        mhc_class="II",
        mhc=c2_labeled,
        positive_peptide="PKYVKQNTLKLATGMR",
        negative_peptides=("GILGFVFTLAAAKKK", "NLVPMVATVDDDGGG"),
    )
    m.zero_grad(set_to_none=True)
    loss, _ = compute_v8_allele_swap_loss(m, [grp])
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert m.q0_sliding_head is not None
    g_w = m.q0_sliding_head.cand_energy_head.weight.grad
    assert g_w is not None and float(g_w.norm().item()) > 1e-4
