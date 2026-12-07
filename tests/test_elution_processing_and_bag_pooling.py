"""Unit tests for class-aware allele-less elution_processing_observation and bag pooling modes."""

from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation, SourceJunction
from presto.data.modular_sources import ObservationMetadata
from presto.models.presto import Presto, PrestoConfig
from presto.training.modular import batch_loss
from presto.training.modular_sampling import stratum


def _staged_model(**overrides) -> Presto:
    cfg = PrestoConfig(
        endpoints=("ic50", "half_life", "elution_observation", "elution_processing_observation"),
        mhc_classes=("I", "II"),
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        source_context=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pathway_conditioning=True,
        elution_flank_cnn_w12=True,
        **overrides,
    )
    return Presto(cfg)


def test_elution_processing_observation_validation_and_metadata():
    valid_c1 = Observation(
        observation_id="ep:1",
        source="test",
        endpoint="elution_processing_observation",
        peptide="GILGFVFTL",
        value=1.0,
        unit="binary",
        context=Context(
            source_n="AAAAAAAAAAAAAAA",
            source_c="CCCCCCCCCCCCCCC",
            n_terminus=False,
            c_terminus=False,
        ),
        provenance={"processing_mhc_class": "I"},
    )
    valid_c1.validate()
    meta = ObservationMetadata.from_observation(valid_c1)
    assert meta.mhc_classes == frozenset({"I"})
    assert stratum(valid_c1, ("endpoint", "mhc_class")) == ("elution_processing_observation", "I")
    assert stratum(meta, ("endpoint", "mhc_class")) == ("elution_processing_observation", "I")

    valid_c2 = replace(
        valid_c1,
        observation_id="ep:2",
        peptide="PKYVKQNTLKLAT",
        provenance={"processing_mhc_class": "II"},
    )
    valid_c2.validate()
    assert stratum(valid_c2, ("endpoint", "mhc_class")) == ("elution_processing_observation", "II")

    # Missing processing_mhc_class fails validation
    with pytest.raises(ValueError, match="processing_mhc_class"):
        replace(valid_c1, provenance={}).validate()

    # Supplying MHC grooves on allele-less endpoint fails validation
    with pytest.raises(ValueError, match="forbids MHC grooves"):
        replace(valid_c1, mhc=(MHCInput("AAAAAAAA", "CCCCCCCC", "I"),)).validate()


@pytest.mark.parametrize("mhc_class,peptide", [("I", "GILGFVFTL"), ("II", "PKYVKQNTLKLAT")])
def test_elution_processing_updates_cleavage_and_ms_with_exact_zero_binding_gradient(
    mhc_class: str, peptide: str
):
    model = _staged_model(candidate_junction_mode="mil")
    model.train()
    pos = Observation(
        observation_id=f"ep:{mhc_class}:pos",
        source="test",
        endpoint="elution_processing_observation",
        peptide=peptide,
        value=1.0,
        unit="binary",
        context=Context(
            source_n=None,
            source_c=None,
            n_terminus=None,
            c_terminus=None,
            candidate_junctions=(
                SourceJunction("AAAAAGGGGGPPPPP", "KKKKKRRRRRDDDDD", False, False),
                SourceJunction("LLLLLMMMMMNNNNN", "VVVVVWWWWWYYYYY", False, False),
            ),
        ),
        provenance={"processing_mhc_class": mhc_class},
    )
    neg = Observation(
        observation_id=f"ep:{mhc_class}:neg",
        source="test",
        endpoint="elution_processing_observation",
        peptide="DEADFEEF" if mhc_class == "I" else "ACDEFGHIKLMNP",
        value=0.0,
        unit="binary",
        context=Context(
            source_n="QQQQQSSSSSTTTTT",
            source_c="EEEEEDDDDDFFFFF",
            n_terminus=False,
            c_terminus=False,
        ),
        provenance={"processing_mhc_class": mhc_class},
    )
    outputs = model([pos, neg])
    loss, counts = batch_loss(model, [pos, neg], outputs, {})
    assert counts == {"elution_processing_observation": 2}
    model.zero_grad()
    loss.backward()

    # Processing and MS heads MUST receive non-zero gradient
    proc_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(("elution_processing.", "elution_flank_cnn."))
    )
    ms_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(("ms_fusion.", "ms_score."))
    )
    assert proc_grad > 0.0
    assert ms_grad > 0.0

    # Shared sequence encoder, binding, and stability heads MUST have exact 0.0 gradient
    forbidden_prefixes = (
        "encoder.",
        "pmhc_fusion.",
        "assay_layer.",
        "heads.half_life.",
        "direct_pocket_bilinear.",
        "stability_pocket_bilinear.",
    )
    for name, param in model.named_parameters():
        if name.startswith(forbidden_prefixes):
            assert param.grad is None or param.grad.abs().max().item() == 0.0, name


@pytest.mark.parametrize("mhc_class,peptide", [("I", "GILGFVFTL"), ("II", "PKYVKQNTLKLAT")])
def test_untyped_mhc_ms_updates_ms_bias_with_exact_zero_processing_and_binding_gradient(
    mhc_class: str, peptide: str
):
    cfg = PrestoConfig(
        endpoints=("ic50", "half_life", "elution_observation", "untyped_mhc_ms_observation"),
        mhc_classes=("I", "II"),
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        source_context=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pathway_conditioning=True,
        elution_flank_cnn_w12=True,
        ms_elution_alkylation_delta=True,
        ms_assay_layer=True,
    )
    model = Presto(cfg)
    model.train()
    pos = Observation(
        observation_id=f"um:{mhc_class}:pos",
        source="hitlist273_ms_untyped_mhc",
        endpoint="untyped_mhc_ms_observation",
        peptide=peptide,
        value=1.0,
        unit="binary",
        context=Context(
            source_n="AAAAAGGGGGPPPPP",
            source_c="KKKKKRRRRRDDDDD",
            n_terminus=False,
            c_terminus=False,
            ms_assay={"alkylation_state": "unalkylated", "fragmentation_mode": "hcd"},
        ),
        provenance={"processing_mhc_class": mhc_class},
    )
    neg = Observation(
        observation_id=f"um:{mhc_class}:neg",
        source="hitlist273_ms_untyped_mhc",
        endpoint="untyped_mhc_ms_observation",
        peptide="CEACDEFGH" if mhc_class == "I" else "CEACDEFGHIKLM",
        value=0.0,
        unit="binary",
        context=Context(
            source_n="QQQQQSSSSSTTTTT",
            source_c="EEEEEDDDDDFFFFF",
            n_terminus=False,
            c_terminus=False,
            ms_assay={"alkylation_state": "unalkylated", "fragmentation_mode": "hcd"},
        ),
        provenance={"processing_mhc_class": mhc_class},
    )
    outputs = model([pos, neg])
    loss, counts = batch_loss(model, [pos, neg], outputs, {})
    assert counts == {"untyped_mhc_ms_observation": 2}
    model.zero_grad()
    loss.backward()

    # MS bias + protocol + alkylation + nuisance MUST receive non-zero gradient
    ms_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(("ms_fusion.", "ms_score."))
    )
    ms_assay_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith("ms_assay.")
    )
    alk_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith("ms_elution_alkylation.")
    )
    nuis_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith("untyped_mhc_nuisance.")
    )
    assert ms_grad > 0.0
    assert ms_assay_grad > 0.0
    assert alk_grad > 0.0
    assert nuis_grad > 0.0

    # Processing, binding, stability, and encoder MUST ALL have exact 0.0 gradient!
    forbidden_prefixes = (
        "encoder.",
        "elution_processing.",
        "elution_flank_cnn.",
        "elution_junction.",
        "elution_shared.",
        "pmhc_fusion.",
        "assay_layer.",
        "heads.half_life.",
        "direct_pocket_bilinear.",
        "stability_pocket_bilinear.",
    )
    for name, param in model.named_parameters():
        if name.startswith(forbidden_prefixes):
            assert param.grad is None or param.grad.abs().max().item() == 0.0, name


def test_bag_pooling_modes_exact_invariance_and_dilution_properties():
    # Default config omits bag pooling keys from to_dict() for legacy digest compatibility
    default_cfg = PrestoConfig(endpoints=("elution_observation",), mhc_classes=("I",))
    d = default_cfg.to_dict()
    assert "elution_bag_pooling" not in d and "elution_bag_norm_power" not in d

    # Direct mathematical verification on _candidate_mean
    m_lme = Presto(PrestoConfig(endpoints=("elution_observation",), mhc_classes=("I",)))
    m_pow0 = Presto(
        PrestoConfig(
            endpoints=("elution_observation",),
            mhc_classes=("I",),
            elution_bag_pooling="power_norm",
            elution_bag_norm_power=0.0,
        )
    )
    m_pow05 = Presto(
        PrestoConfig(
            endpoints=("elution_observation",),
            mhc_classes=("I",),
            elution_bag_pooling="power_norm",
            elution_bag_norm_power=0.5,
        )
    )
    m_nor = Presto(
        PrestoConfig(
            endpoints=("elution_observation",),
            mhc_classes=("I",),
            elution_bag_pooling="noisy_or",
        )
    )

    # K == 1: noisy_or is an EXACT identity for any score
    for s_val in (-6.0, -1.5, 0.0, 2.5, 8.0, 30.0):
        t = torch.tensor([s_val])
        assert m_nor._candidate_mean("elution_observation", t).item() == pytest.approx(
            s_val, abs=1e-5
        )

    # 1 strong binder (+5) + 5 non-binders (-5):
    # logmeanexp suffers -ln(6) = -1.79 dilution; noisy_or stays ~ +5.03 (no dilution!)
    six = torch.tensor([5.0, -5.0, -5.0, -5.0, -5.0, -5.0])
    lme_val = m_lme._candidate_mean("elution_observation", six).item()
    nor_val = m_nor._candidate_mean("elution_observation", six).item()
    pow0_val = m_pow0._candidate_mean("elution_observation", six).item()
    pow05_val = m_pow05._candidate_mean("elution_observation", six).item()
    assert lme_val == pytest.approx(5.0 - math.log(6.0), abs=1e-3)
    assert nor_val > 4.99
    assert pow0_val == pytest.approx(torch.logsumexp(six, 0).item(), abs=1e-5)
    assert pow05_val == pytest.approx(
        torch.logsumexp(six, 0).item() - 0.5 * math.log(6.0), abs=1e-5
    )

    # End-to-end permutation & duplicate-candidate invariance under noisy_or and power_norm
    m1 = MHCInput("AAAAAAAA", "CCCCCCCC", "I")
    m2 = MHCInput("VVVVVVVV", "YYYYYYYY", "I")
    obs_fwd = Observation(
        observation_id="bag:1",
        source="test",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(m1, m2),
        value=1.0,
        unit="binary",
    )
    obs_rev = replace(obs_fwd, mhc=(m2, m1))
    obs_dup = replace(obs_fwd, mhc=(m1, m2, m1))
    for net in (m_nor, m_pow05):
        net.eval()
        v_fwd = net([obs_fwd])[0].value
        v_rev = net([obs_rev])[0].value
        v_dup = net([obs_dup])[0].value
        torch.testing.assert_close(v_fwd, v_rev, atol=1e-6, rtol=0.0)
        torch.testing.assert_close(v_fwd, v_dup, atol=1e-6, rtol=0.0)
