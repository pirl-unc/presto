"""Unit tests for pMHC multi-allele bags (serotypes/haplotypes/single-chain DP/DQ)
and mhcseqs>=2.22.0 AlleleCatalog.resolve_pair / resolve_bag integration.
"""

from __future__ import annotations

import math

import pytest
import torch

from presto.data.assay_measurement import AssayMethod, AssayTrack
from presto.data.hitlist_binding_expansion import FastGrooveResolver
from presto.data.modular import (
    Context,
    MHCInput,
    Observation,
    TargetScale,
)
from presto.models.presto import Presto, PrestoConfig
from presto.training.modular import observation_loss_parts, train_step


def _tiny_pmhc_model() -> tuple[Presto, dict[str, TargetScale]]:
    cfg = PrestoConfig(
        endpoints=("ic50", "qualitative_binding", "elution_observation"),
        mhc_classes=("I", "II"),
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        assay_tracks=(AssayTrack("ic50", "purified", "competitive", "radioactivity"),),
    )
    model = Presto(cfg)
    scales = {"ic50": TargetScale(mean=2.5, scale=1.0, exact_count=100)}
    return model, scales


def _dummy_mhc(tag: str) -> MHCInput:
    g1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    # Vary pocket residues by tag so each candidate has a distinct groove2
    g2_base = list(
        "RFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQRR"
    )
    if tag == "0404":
        g2_base[66] = "R"
        g2_base[81] = "V"
    elif tag == "0405":
        g2_base[52] = "S"
        g2_base[66] = "R"
    return MHCInput(groove1=g1, groove2="".join(g2_base), mhc_class="II")


def test_pmhc_bag_validation_and_marginal_mixture_loss():
    model, scales = _tiny_pmhc_model()
    model.eval()

    m1, m2, m3 = _dummy_mhc("0401"), _dummy_mhc("0404"), _dummy_mhc("0405")
    method = AssayMethod("purified", "competitive", "radioactivity", "source_tag_unreviewed")

    # Single-allele row should NOT emit pmhc_candidate_values
    single_row = Observation(
        observation_id="ic50:single",
        endpoint="ic50",
        source="test",
        peptide="PKYVKQNTLKLAT",
        mhc=(m1,),
        context=Context(),
        value=100.0,
        unit="nM",
        qualifier="=",
        assay_method=method,
        split="train",
    )
    single_row.validate()
    out_single = model([single_row])[0]
    assert "pmhc_candidate_values" not in out_single.diagnostics

    # Multi-allele serotype bag (e.g. HLA-DR4 -> 3 alleles)
    bag_row = Observation(
        observation_id="ic50:dr4_bag",
        endpoint="ic50",
        source="test",
        peptide="PKYVKQNTLKLAT",
        mhc=(m1, m2, m3),
        context=Context(),
        value=100.0,
        unit="nM",
        qualifier="=",
        assay_method=method,
        split="train",
    )
    bag_row.validate()
    out_bag = model([bag_row])[0]
    cands = out_bag.diagnostics["pmhc_candidate_values"]
    assert isinstance(cands, torch.Tensor) and cands.shape == (3,)
    # Exact match to analytical marginal mixture NLL: 2 * (-logsumexp(-0.5 * r^2) + log(3))
    target_val = math.log10(100.0)
    r_sq = (cands - scales["ic50"].encode(target_val)).square()
    expected = 2.0 * (-torch.logsumexp(-0.5 * r_sq, dim=0) + math.log(3.0))
    got = observation_loss_parts(out_bag, bag_row, scales)["primary"]
    assert torch.allclose(got, expected, atol=1e-6)

    # Censored non-binder (>50,000 nM) bag also computes finite marginal loss
    cens_row = Observation(
        observation_id="ic50:dr4_cens",
        endpoint="ic50",
        source="test",
        peptide="PKYVKQNTLKLAT",
        mhc=(m1, m2, m3),
        context=Context(),
        value=50000.0,
        unit="nM",
        qualifier=">",
        assay_method=method,
        split="train",
    )
    out_cens = model([cens_row])[0]
    loss_cens = observation_loss_parts(out_cens, cens_row, scales)["primary"]
    assert torch.isfinite(loss_cens) and float(loss_cens) >= 0.0

    # Binary qualitative_binding bag runs cleanly through MIL + train_step
    qual_bag = Observation(
        observation_id="qual:dr4_bag",
        endpoint="qualitative_binding",
        source="test",
        peptide="PKYVKQNTLKLAT",
        mhc=(m1, m2, m3),
        context=Context(),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
    )
    qual_bag.validate()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    res = train_step(model, opt, [bag_row, cens_row, qual_bag], scales)
    assert math.isfinite(res["loss"]) and res["loss"] > 0.0

    # Identity still strictly forbids multi-MHC bags
    bad_id = Observation(
        observation_id="id:bad",
        endpoint="identity",
        source="test",
        peptide="PKYVKQNTLKLAT",
        mhc=(m1, m2),
        context=Context(),
        split="train",
    )
    with pytest.raises(ValueError, match="one molecular input"):
        bad_id.validate()


def test_fast_groove_resolver_mhcseqs222_and_bags():
    try:
        resolver = FastGrooveResolver()
    except (ImportError, FileNotFoundError):
        pytest.skip("mhcseqs catalog not installed in this environment")

    # Serotype bag expansion
    dr4_bag = resolver.resolve_bag("HLA-DR4", "II")
    assert len(dr4_bag) >= 3
    assert all(len(g1) > 40 and len(g2) > 40 for _, g1, g2 in dr4_bag)

    # Single-chain DPB1 & DQB1 bag expansion
    dp_bag = resolver.resolve_bag("HLA-DPB1*04:01", "II")
    assert len(dp_bag) >= 2
    dq_bag = resolver.resolve_bag("HLA-DQB1*03:01", "II")
    assert len(dq_bag) >= 2

    # Exact allele stays singleton (K == 1)
    exact_bag = resolver.resolve_bag("HLA-DRB1*01:01", "II")
    assert len(exact_bag) == 1

    # mhcseqs >= 2.26.0: resolve_pair, inline construct mutants, H2-Eb1*g7,
    # and strictly order-preserving pan-class alignments.
    wt = resolver.resolve("HLA-DRA*01:01/DRB1*01:01", "II")
    mut = resolver.resolve("HLA-DRA*01:01/DRB1*01:01 C30S mutant", "II")
    assert wt is not None and mut is not None
    assert wt[0] == mut[0]
    assert wt[1][29] == "C" and mut[1][29] == "S"
    a2_mut = resolver.resolve("HLA-A*02:01 K66A mutant", "I")
    assert a2_mut is not None and len(a2_mut[0]) > 40 and len(a2_mut[1]) > 40
    for al in (
        "H2-AA*d/AB*g7",
        "H2-EA*d/EB*d",
        "H2-Ea*k/Eb1*g7",
        "RT1-Ba*l/Bb*l",
        "Mamu-DRB*W002:01",
    ):
        g = resolver.resolve(al, "II")
        assert g is not None and len(g[0]) > 40 and len(g[1]) > 40
        from presto.models.imgt_groove import _align_groove_cached

        s1, s2, _ = _align_groove_cached(g[0], g[1], "II")
        valid1 = [x for x in s1 if x < 202]
        valid2 = [x for x in s2 if x < 202]
        assert valid1 == sorted(valid1) and len(valid1) == len(set(valid1))
        assert valid2 == sorted(valid2) and len(valid2) == len(set(valid2))
