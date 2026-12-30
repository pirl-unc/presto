"""Unit tests for parameterized MSAssayLayer (#185)."""

from __future__ import annotations

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.models.ms_assay import MSAssayLayer

GROOVE_A = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQS"
)
GROOVE_B = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKET"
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
