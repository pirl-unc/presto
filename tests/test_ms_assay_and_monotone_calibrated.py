"""Unit tests for parameterized MSAssayLayer (#185) and monotone_calibrated assays (#186)."""

from __future__ import annotations

import pytest
import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.modular import AssayMethod, Context, MHCInput, Observation
from presto.models.assay_measurement import AssayMeasurementLayer
from presto.models.ms_assay import MSAssayLayer
from presto.models.presto import Presto, PrestoConfig

GROOVE_A = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQS"
)
GROOVE_B = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKET"
)


def _sample_tracks() -> tuple[AssayTrack, ...]:
    return (
        AssayTrack("ic50", "purified", "competitive", "radioactivity"),
        AssayTrack("ic50", "purified", "competitive", "fluorescence"),
        AssayTrack("kd", "purified", "direct", "fluorescence"),
        AssayTrack("qualitative_binding", "purified", "direct", "fluorescence"),
    )


def test_ms_assay_layer_zero_at_unknown_and_protocol_specific_shift():
    layer = MSAssayLayer()
    dev, dt = torch.device("cpu"), torch.float32

    # Zero-initialized: exact 0.0 at init for any protocol and for unknown
    assert layer("SIINFEKL", None, device=dev, dtype=dt).item() == 0.0
    assert (
        layer(
            "SIINFEKL",
            {"alkylation_state": "unknown", "labeling_chemistry": "unknown"},
            device=dev,
            dtype=dt,
        ).item()
        == 0.0
    )
    assert (
        layer(
            "SCINFEKL",
            {"alkylation_state": "unalkylated", "labeling_chemistry": "tmt_itraq"},
            device=dev,
            dtype=dt,
        ).item()
        == 0.0
    )

    # Set distinct Cys penalty for unalkylated vs zero for unknown
    with torch.no_grad():
        layer.weights["alkylation_state"]["unalkylated"][20] = -2.0  # Cys count slot
        layer.biases["labeling_chemistry"]["tmt_itraq"].fill_(0.5)

    # Unknown stays exact 0.0 even after training!
    assert layer("SCINFEKL", {"alkylation_state": "unknown"}, device=dev, dtype=dt).item() == 0.0
    cys_delta = layer("SCINFEKL", {"alkylation_state": "unalkylated"}, device=dev, dtype=dt).item()
    no_cys_delta = layer(
        "SIINFEKL", {"alkylation_state": "unalkylated"}, device=dev, dtype=dt
    ).item()
    assert cys_delta < no_cys_delta
    assert layer.l2_penalty().item() > 0.0


def test_context_ms_assay_validation_and_legacy_serialization_parity():
    obs_plain = Observation(
        observation_id="el-1",
        source="hitlist",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=1.0,
        unit="binary",
    )
    d = obs_plain.to_dict()
    assert "ms_assay" not in d["context"]
    assert Observation.from_dict(d) == obs_plain

    obs_proto = Observation(
        observation_id="el-2",
        source="hitlist",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=1.0,
        unit="binary",
        context=Context(
            ms_assay={
                "alkylation_state": "unalkylated",
                "labeling_chemistry": "tmt_itraq",
                "prep_protocol": "acid_elution_ip",
            }
        ),
    )
    obs_proto.validate()
    assert Observation.from_dict(obs_proto.to_dict()) == obs_proto

    bad = Observation(
        observation_id="el-bad",
        source="hitlist",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=1.0,
        unit="binary",
        context=Context(ms_assay={"alkylation_state": "not_a_protocol"}),
    )
    with pytest.raises(ValueError, match="invalid ms_assay"):
        bad.validate()


def test_monotone_calibrated_strict_monotonicity_and_cheng_prusoff_invariance():
    torch.manual_seed(0)
    tracks = _sample_tracks()
    layer = AssayMeasurementLayer(
        width=16,
        endpoints=("ic50", "kd", "qualitative_binding"),
        tracks=tracks,
        head_mode="monotone_calibrated",
        allele_width=16,
    )
    # Populate non-zero scale, bias, allele-method, and peptide artifact weights
    with torch.no_grad():
        layer.scale_factors["detector"]["fluorescence"].fill_(0.3)
        layer.bias_factors["detector"]["fluorescence"].fill_(0.2)
        layer.allele_method_weights["mechanism"]["competitive"].fill_(0.1)
        layer.pep_artifact_weights["detector"]["fluorescence"].fill_(0.05)

    h = torch.randn(4, 16)
    allele = torch.randn(16)
    dg_low = torch.tensor([-2.0, -1.0, 0.0, 1.0])
    dg_high = dg_low + 0.5

    # Strictly increasing in dg for IC50, strictly decreasing (negated polarity) for qual_binding
    t_ic50 = tracks[1]
    t_qb = tracks[3]
    y_ic50_lo = layer.score(
        h, "ic50", t_ic50, direct_dg=dg_low, allele_repr=allele, peptide="SIINFEKL"
    )
    y_ic50_hi = layer.score(
        h, "ic50", t_ic50, direct_dg=dg_high, allele_repr=allele, peptide="SIINFEKL"
    )
    assert torch.all(y_ic50_hi > y_ic50_lo)

    y_qb_lo = layer.score(
        h, "qualitative_binding", t_qb, direct_dg=dg_low, allele_repr=allele, peptide="SIINFEKL"
    )
    y_qb_hi = layer.score(
        h, "qualitative_binding", t_qb, direct_dg=dg_high, allele_repr=allele, peptide="SIINFEKL"
    )
    assert torch.all(y_qb_hi < y_qb_lo)

    # Cheng-Prusoff allele x method offset shifts all peptides equally (zero rank distortion)
    allele2 = allele + 2.0
    y_a1 = layer.score(h, "ic50", t_ic50, direct_dg=dg_low, allele_repr=allele, peptide="SIINFEKL")
    y_a2 = layer.score(h, "ic50", t_ic50, direct_dg=dg_low, allele_repr=allele2, peptide="SIINFEKL")
    diffs = y_a2 - y_a1
    assert torch.allclose(diffs, diffs[0].expand_as(diffs), atol=1e-6)
    assert layer.artifact_l2_penalty().item() > 0.0


def test_presto_end_to_end_ms_assay_and_monotone_calibrated():
    torch.manual_seed(0)
    tracks = _sample_tracks()
    cfg = PrestoConfig(
        endpoints=("ic50", "kd", "qualitative_binding", "elution_observation"),
        assay_tracks=tracks,
        mhc_classes=("I",),
        species=("human",),
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        ms_assay_layer=True,
        assay_head_mode="monotone_calibrated",
        direct_dg_polarity_aligned=True,
        elution_affinity_grad_scale=0.2,
    )
    # Config serialization roundtrip
    assert PrestoConfig.from_dict(cfg.to_dict()) == cfg

    # Legacy defaults remain omitted from to_dict()
    legacy_cfg = PrestoConfig(endpoints=("ic50",), mhc_classes=("I",), species=("human",))
    legacy_d = legacy_cfg.to_dict()
    for k in (
        "ms_assay_layer",
        "assay_head_mode",
        "direct_dg_polarity_aligned",
        "elution_affinity_grad_scale",
    ):
        assert k not in legacy_d

    model = Presto(cfg)
    obs_el = Observation(
        observation_id="el-1",
        source="hitlist",
        endpoint="elution_observation",
        peptide="SCINFEKL",
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=1.0,
        unit="binary",
        context=Context(
            ms_assay={"alkylation_state": "unalkylated", "prep_protocol": "acid_elution_ip"}
        ),
    )
    obs_ba = Observation(
        observation_id="ba-1",
        source="iedb",
        endpoint="ic50",
        peptide="SIINFEKL",
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=50.0,
        unit="nM",
        assay_method=AssayMethod("purified", "competitive", "fluorescence", "verified"),
    )
    preds = model([obs_el, obs_ba])
    assert len(preds) == 2
    loss = preds[0].value.square() + preds[1].value.square()
    loss.backward()
    # Both MSAssayLayer and monotone_calibrated weights receive gradients
    assert model.ms_assay.weights["alkylation_state"]["unalkylated"].grad is not None
    assert model.assay_layer.pep_artifact_weights["detector"]["fluorescence"].grad is not None
    assert model.assay_layer.allele_method_weights["mechanism"]["competitive"].grad is not None
