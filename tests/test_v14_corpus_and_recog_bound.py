"""Unit tests for v14 corpus enrichments (#1708/#1709/#1718/#1242/#1243) and bounded TCR core."""

from __future__ import annotations

from typing import Any

import torch

from presto.data.embargo import ClassSeparatedProtectedIndex
from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.v8_helpers import is_unit_suspect_stability_row
from presto.training.train_v8 import train_step_v8


def test_is_unit_suspect_stability_row_covers_1243_half_life_and_koff() -> None:
    m1 = MHCInput(groove1="A" * 90, groove2="C" * 90, mhc_class="I")
    r_koff_bad = Observation(
        observation_id="k1",
        source="test",
        endpoint="koff",
        peptide="NLVPMVATV",
        mhc=(m1,),
        value=0.002,
        provenance={"unit_review_status": "unit_suspect_rate_scale_conflict"},
    )
    r_hl_bad = Observation(
        observation_id="h1",
        source="test",
        endpoint="half_life",
        peptide="GELIGILNAAKVPAD",
        mhc=(m1,),
        value=12.0,
        provenance={"unit_review_status": "unit_suspect_header_vs_deposit_conflict"},
    )
    r_hl_ok = Observation(
        observation_id="h2",
        source="test",
        endpoint="half_life",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=120.0,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_tm_bad = Observation(
        observation_id="t1_bad",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=336.5,
        provenance={"unit_review_status": "unit_suspect_kelvin_vs_celsius"},
    )
    r_tm_ok = Observation(
        observation_id="t1",
        source="test",
        endpoint="td50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=63.4,
        provenance={"unit_review_status": "verified_ok"},
    )
    r_ic50_non_stab = Observation(
        observation_id="b1",
        source="test",
        endpoint="ic50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=50.0,
        provenance={"unit_review_status": "unit_suspect_irrelevant"},
    )
    assert is_unit_suspect_stability_row(r_koff_bad) is True
    assert is_unit_suspect_stability_row(r_hl_bad) is True
    assert is_unit_suspect_stability_row(r_hl_ok) is False
    assert is_unit_suspect_stability_row(r_tm_bad) is True
    assert is_unit_suspect_stability_row(r_tm_ok) is False
    assert is_unit_suspect_stability_row(r_ic50_non_stab) is False


def test_class_separated_protected_index_blocks_exact_and_hamming1() -> None:
    idx = ClassSeparatedProtectedIndex(
        cls1_peptides={"GILGFVFTL"},
        cls2_peptides={"PKYVKQNTLKLAT"},
    )
    assert idx.is_protected("GILGFVFTL", "I") is True
    assert idx.is_protected("GILGFVFTA", "I") is True  # Hamming-1
    assert idx.is_protected("PKYVKQNTLKLAT", "II") is True
    assert idx.is_protected("AAAAAAAAA", "I") is False


def test_bounded_recog_peptide_tcr_surface_parity_and_l2_grad() -> None:
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        detach_q5_upstream=True,
        recog_supply_anchor=True,
        recog_peptide_tcr_surface=True,
        recog_pep_surface_bound=0.5,
    )
    model = PrestoV8(cfg)
    assert model.recog_pep_proj is not None
    # Inflate weights strongly to prove hard tanh bound
    with torch.no_grad():
        for p in model.recog_pep_proj.parameters():
            p.fill_(2.5)
    pos_w = torch.ones((2, 9), dtype=torch.float32) / 9.0
    out = model._encode_recog_peptide_tcr_surface(
        ["GILGFVFTL", "NLVPMVATV"], pos_w, device=torch.device("cpu"), dtype=torch.float32
    )
    assert float(out.abs().max().item()) <= 0.5 + 1e-6

    # Check forward_batch vs predict_panel parity and strict L2 gradient on recog_pep_proj
    m1 = MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ",
        stalk1="A" * 90,
        stalk2="C" * 90,
        mhc_class="I",
    )
    obs = Observation(
        observation_id="tc1",
        source="test",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD8"),
    )
    model.eval()
    with torch.no_grad():
        fb = model.forward_batch([obs])
        panel = model.predict_panel([obs])[0]
    fb_val = float(fb["primary_values"][0].item())
    pan_val = float(panel["receptors"]["innate_immunogenicity"]["soluble_factor_release"][0].item())
    assert abs(fb_val - pan_val) < 1e-5

    # Verify tcell_mod_l2_weight produces finite gradient on recog_pep_proj without leaking upstream
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics: dict[str, Any] = train_step_v8(
        model,
        opt,
        [obs],
        tcell_mod_l2_weight=0.05,
    )
    assert metrics["loss_tcell_mod_l2"] > 0.0
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.recog_pep_proj.parameters()
    )
