"""End-to-end tests for modular Presto-Omni #181/#183 MS equivalence integration."""

from __future__ import annotations

import pytest
import torch

from presto.data.modular import (
    Context,
    MHCInput,
    Observation,
    PeptideCandidateSpec,
    observation_with_ms_equivalence_policy,
)
from presto.evaluation.presentation import (
    audit_modular_il_split_disjointness,
    unambiguous_il_bearing_metrics,
)
from presto.models.presto import Presto, PrestoConfig
from presto.training.modular import observation_loss

GROOVE_A = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQS"
)
GROOVE_B = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKET"
)


def _make_model() -> Presto:
    cfg = PrestoConfig(
        endpoints=("ic50", "elution_observation"),
        mhc_classes=("I",),
        species=("human",),
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        source_context=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
    )
    return Presto(cfg)


def _make_elution_obs(
    obs_id: str = "ms-1",
    peptide: str = "SIINFEKL",
    value: float = 1.0,
    peptide_candidates: tuple[PeptideCandidateSpec, ...] = (),
    sample_weight: float = 1.0,
) -> Observation:
    return Observation(
        observation_id=obs_id,
        source="hitlist",
        endpoint="elution_observation",
        peptide=peptide,
        mhc=(MHCInput(groove1=GROOVE_A, groove2=GROOVE_B, mhc_class="I"),),
        value=value,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(source_n="ACDEF", source_c="GHIKL"),
        peptide_candidates=peptide_candidates,
        sample_weight=sample_weight,
    )


def test_observation_legacy_dict_parity_and_candidate_roundtrip():
    plain = _make_elution_obs()
    d_plain = plain.to_dict()
    assert "peptide_candidates" not in d_plain
    assert "sample_weight" not in d_plain
    assert Observation.from_dict(d_plain) == plain

    bag = _make_elution_obs(
        peptide_candidates=(
            PeptideCandidateSpec(
                peptide="SIINFEKL", source_n="AAAAA", source_c="CCCCC", match_kind="exact"
            ),
            PeptideCandidateSpec(
                peptide="SLLNFEKL", source_n="DDDDD", source_c="EEEEE", match_kind="isobaric_il"
            ),
        ),
        sample_weight=0.25,
    )
    d_bag = bag.to_dict()
    assert len(d_bag["peptide_candidates"]) == 2
    assert d_bag["sample_weight"] == 0.25
    assert Observation.from_dict(d_bag) == bag


def test_policy_preserves_per_candidate_flanks_and_low_res_weight():
    base = _make_elution_obs()
    raw_cands = [
        {
            "peptide": "SIINFEKL",
            "flank_n": "AAAAA",
            "flank_c": "CCCCC",
            "match_kind": "exact",
            "position": 20,
        },
        {
            "peptide": "SLLNFEKL",
            "flank_n": "DDDDD",
            "flank_c": "EEEEE",
            "match_kind": "isobaric_il",
            "position": 35,
        },
    ]
    out = observation_with_ms_equivalence_policy(
        base,
        raw_candidates=raw_cands,
        ms1_resolution_tier="low_res",
        low_res_weight=0.25,
    )
    assert out is not None
    assert out.sample_weight == pytest.approx(0.25)
    assert len(out.peptide_candidates) == 2
    assert out.peptide_candidates[0].peptide == "SIINFEKL"
    assert out.peptide_candidates[0].source_n == "AAAAA"
    assert out.peptide_candidates[1].peptide == "SLLNFEKL"
    assert out.peptide_candidates[1].source_n == "DDDDD"

    dropped = observation_with_ms_equivalence_policy(
        base,
        raw_candidates=raw_cands,
        ms1_resolution_tier="low_res",
        low_res_weight=0.0,
    )
    assert dropped is None


def test_forward_multi_peptide_bag_order_invariant_and_weighted_loss():
    torch.manual_seed(0)
    model = _make_model()
    model.eval()
    c1 = PeptideCandidateSpec(
        peptide="SIINFEKL", source_n="AAAAA", source_c="CCCCC", match_kind="exact"
    )
    c2 = PeptideCandidateSpec(
        peptide="SLLNFEKL", source_n="DDDDD", source_c="EEEEE", match_kind="isobaric_il"
    )
    row_ab = _make_elution_obs("bag-ab", peptide_candidates=(c1, c2), sample_weight=1.0)
    row_ba = _make_elution_obs("bag-ba", peptide_candidates=(c2, c1), sample_weight=0.25)

    preds = model([row_ab, row_ba])
    assert len(preds) == 2
    # Candidate order invariance
    assert preds[0].value.item() == pytest.approx(preds[1].value.item(), abs=1e-5)
    assert len(preds[0].diagnostics["peptide_candidates"]) == 2
    assert preds[0].diagnostics["peptide_candidates"][0]["source_n"] == "AAAAA"
    assert preds[0].diagnostics["peptide_candidates"][1]["source_n"] == "DDDDD"

    # Weighted loss scales cleanly and backprops
    loss_full = observation_loss(preds[0], row_ab, {})
    loss_quarter = observation_loss(preds[1], row_ba, {})
    assert loss_full is not None and loss_quarter is not None
    assert loss_quarter.item() == pytest.approx(0.25 * loss_full.item(), abs=1e-5)
    loss_full.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def test_il_split_audit_and_unambiguous_il_bearing_metrics():
    tr = [_make_elution_obs("t1", peptide="SIINFEKL")]
    va_leaked = [_make_elution_obs("v1", peptide="SLLNFEKL")]
    va_clean = [_make_elution_obs("v2", peptide="YVLDHLIVV")]

    audit_bad = audit_modular_il_split_disjointness(tr, va_leaked)
    assert audit_bad["disjoint"] is False
    assert audit_bad["n_leaked_il_keys"] == 1

    audit_ok = audit_modular_il_split_disjointness(tr, va_clean)
    assert audit_ok["disjoint"] is True

    # Unambiguous I/L metric requires exactly 1 resolved candidate (excludes 0-cand & 2-cand)
    records = [
        {
            "endpoint": "elution_observation",
            "peptide": "SIINFEKL",
            "target": 1.0,
            "prediction": 2.0,
            "observation": {"peptide_candidates": [{"peptide": "SIINFEKL"}]},
        },
        {
            "endpoint": "elution_observation",
            "peptide": "GLCTLVAML",
            "target": 0.0,
            "prediction": -1.0,
            "observation": {"peptide_candidates": [{"peptide": "GLCTLVAML"}]},
        },
        # Unmapped I-bearing row (0 candidates): MUST NOT count as unambiguous!
        {
            "endpoint": "elution_observation",
            "peptide": "GILGFVFTL",
            "target": 1.0,
            "prediction": 0.5,
            "observation": {},
        },
        # Ambiguous I/L bag (2 candidates): excluded from unambiguous slice
        {
            "endpoint": "elution_observation",
            "peptide": "SIINFEKL",
            "target": 1.0,
            "prediction": 1.5,
            "observation": {
                "peptide_candidates": [{"peptide": "SIINFEKL"}, {"peptide": "SLLNFEKL"}]
            },
        },
    ]
    res = unambiguous_il_bearing_metrics(records)
    assert res["n_total_ms"] == 4
    assert res["n_il_bearing_ms"] == 4
    assert res["n_unambiguous_il_bearing"] == 2
    assert res["auroc"] == pytest.approx(1.0)
