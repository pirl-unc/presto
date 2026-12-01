"""Tests for Hitlist-synced MS candidate peptide sets, MIL bags, and decoy exclusion (#181)."""

from __future__ import annotations

import math

import pandas as pd
import pytest
import torch
import torch.nn as nn

from presto.data.collate import PrestoCollator, PrestoSample
from presto.data.frozen_partitions import _components
from presto.data.loaders import (
    BindingRecord,
    ElutionRecord,
    PrestoDataset,
    peptide_grouped_split_indices,
    peptide_grouped_three_way_split_indices,
)
from presto.data.ms_equivalence import (
    DEAMIDATION_DISPOSITION_VALUES,
    MATCH_KIND_VALUES,
    MS1_RESOLUTION_TIER_VALUES,
    PREP_PROTOCOL_VALUES,
    PTM_DISPOSITION_VALUES,
    SEARCH_MODE_VALUES,
    MSEquivalenceExclusionIndex,
    PeptideCandidate,
    il_key,
    ms_observation_training_policy,
    select_mil_peptide_candidates,
)
from presto.data.tokenizer import Tokenizer
from presto.training.holdout_eval import summarize_unambiguous_il_holdout
from presto.training.mil import (
    MIL_TASKS,
    get_mil_channel,
    predict_mil_channel,
    resolve_mil_targets,
)


class _DummyILFlankModel(nn.Module):
    """Minimal differentiable model sensitive to exact I vs L tokens and flanks."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        super().__init__()
        vocab = len(tokenizer.aa_to_idx)
        self.pep_weight = nn.Embedding(vocab, 1)
        self.flank_weight = nn.Embedding(vocab, 1)
        self.mhc_weight = nn.Embedding(vocab, 1)
        with torch.no_grad():
            self.pep_weight.weight.zero_()
            self.flank_weight.weight.zero_()
            self.mhc_weight.weight.zero_()
            # Make L strongly preferred over I and K-flank preferred over D-flank
            self.pep_weight.weight[tokenizer.aa_to_idx["L"]] = 0.8
            self.pep_weight.weight[tokenizer.aa_to_idx["I"]] = -0.8
            self.flank_weight.weight[tokenizer.aa_to_idx["K"]] = 0.5
            self.flank_weight.weight[tokenizer.aa_to_idx["D"]] = -0.5
            self.mhc_weight.weight[tokenizer.aa_to_idx["A"]] = 0.3
            self.mhc_weight.weight[tokenizer.aa_to_idx["G"]] = -0.2

    def forward(
        self,
        *,
        pep_tok,
        mhc_a_tok,
        mhc_b_tok,
        mhc_class=None,
        species=None,
        flank_n_tok=None,
        flank_c_tok=None,
        flank_n_is_terminus=None,
        flank_c_is_terminus=None,
        machinery=None,
        provenance=None,
    ):
        score = self.pep_weight(pep_tok).squeeze(-1).sum(dim=1)
        score = score + self.mhc_weight(mhc_a_tok).squeeze(-1).mean(dim=1)
        if flank_n_tok is not None:
            score = score + self.flank_weight(flank_n_tok).squeeze(-1).sum(dim=1)
        if flank_c_tok is not None:
            score = score + self.flank_weight(flank_c_tok).squeeze(-1).sum(dim=1)
        return {
            "elution_logit": score,
            "presentation_logit": score,
            "ms_logit": score,
        }


def test_tokenizer_preserves_distinct_i_and_l_tokens() -> None:
    tok = Tokenizer()
    assert tok.aa_to_idx["I"] != tok.aa_to_idx["L"]
    assert il_key("GILGFVFTL") == il_key("GLLGFVFTI") == "GLLGFVFTL"


def test_hitlist_1037_1038_schema_constants_and_candidate_parsing() -> None:
    assert "ngly1_deamidated" in MATCH_KIND_VALUES
    assert "isobaric_il_reference_match" in MATCH_KIND_VALUES
    assert "low_res_kq" in MATCH_KIND_VALUES
    assert "p1_p2_inversion" in MATCH_KIND_VALUES
    assert "prep_artifact_likely" in PTM_DISPOSITION_VALUES
    assert "ngly1_high_confidence" in DEAMIDATION_DISPOSITION_VALUES
    assert "low_res" in MS1_RESOLUTION_TIER_VALUES
    assert "acid_elution_ip" in PREP_PROTOCOL_VALUES
    assert "database_search" in SEARCH_MODE_VALUES

    # Parse Hitlist resolve_ms_peptide_candidates dict directly
    cand_term = PeptideCandidate.from_hitlist_dict(
        {
            "peptide": "siinfekl",
            "n_flank": "MK",
            "c_flank": "AAAAABBBBBCCCCC",
            "gene_id": "ENSG1",
            "gene_name": "OVA",
            "protein_id": "ENSP1",
            "position": 2,
            "match_kind": "exact",
        }
    )
    assert cand_term.peptide == "SIINFEKL"
    assert cand_term.flank_n == "MK"
    assert cand_term.flank_n_is_terminus is True
    assert cand_term.flank_c_is_terminus is False

    # Unmapped / low_res / p1_p2_inversion excluded from MIL bags
    filtered = select_mil_peptide_candidates(
        [
            {"peptide": "GILGFVFTL", "n_flank": "KKK", "c_flank": "AAA", "match_kind": "exact"},
            {
                "peptide": "GLLGFVFTL",
                "n_flank": "DDD",
                "c_flank": "AAA",
                "match_kind": "isobaric_il",
            },
            {
                "peptide": "GILGFVFTQ",
                "n_flank": "AAA",
                "c_flank": "AAA",
                "match_kind": "low_res_kq",
            },
            {
                "peptide": "IGLGFVFTL",
                "n_flank": "AAA",
                "c_flank": "AAA",
                "match_kind": "p1_p2_inversion",
            },
            {
                "peptide": "GILGFVFTN",
                "n_flank": "AAA",
                "c_flank": "AAA",
                "match_kind": "deamidation_wt_candidate",
            },
            {
                "peptide": "ZZZZZZZZZ",
                "n_flank": "",
                "c_flank": "",
                "match_kind": "observed_unmapped",
            },
        ]
    )
    assert [c.peptide for c in filtered] == ["GILGFVFTL", "GLLGFVFTL"]

    # Opt-in deamidation WT candidate inclusion
    filtered_wt = select_mil_peptide_candidates(
        [
            {"peptide": "GILGFVFTD", "match_kind": "exact"},
            {"peptide": "GILGFVFTN", "match_kind": "deamidation_wt_candidate"},
        ],
        include_deamidation_wt=True,
    )
    assert [c.peptide for c in filtered_wt] == ["GILGFVFTD", "GILGFVFTN"]


def test_ms_observation_training_policy_ptm_and_ms1_resolution() -> None:
    # 1. NGLY1 high-confidence MHC-I D-ligand retained as biological D-sequence
    d_ngly1 = ms_observation_training_policy(
        peptide="SIINFEKLD",
        candidates=[
            {
                "peptide": "SIINFEKLD",
                "n_flank": "AAA",
                "c_flank": "AST",
                "match_kind": "ngly1_deamidated",
            },
        ],
        ptm_disposition="biological_enzymatic",
        deamidation_disposition="ngly1_high_confidence",
        ms1_resolution_tier="high_res",
    )
    assert d_ngly1.include is True
    assert d_ngly1.weight == 1.0
    assert d_ngly1.presented_peptide == "SIINFEKLD"
    assert [c.match_kind for c in d_ngly1.mil_candidates] == ["ngly1_deamidated"]

    # 2. Non-NGLY1 biological PTM (e.g. PHOS) deferred from unmodified MS elution
    d_phos = ms_observation_training_policy(
        peptide="GILGFVFTL",
        ptm_disposition="biological_enzymatic",
        deamidation_disposition="not_applicable",
    )
    assert d_phos.include is False
    assert d_phos.reason == "biological_ptm_deferred"

    # 3. low_res MS1 filtered by default or downweighted when low_res_weight > 0
    d_low_drop = ms_observation_training_policy(
        peptide="GILGFVFTL",
        ptm_disposition="unmodified",
        ms1_resolution_tier="low_res",
        low_res_weight=0.0,
    )
    assert d_low_drop.include is False
    d_low_down = ms_observation_training_policy(
        peptide="GILGFVFTL",
        candidates=[
            {"peptide": "GILGFVFTL", "match_kind": "exact"},
            {"peptide": "GILGFVFTQ", "match_kind": "low_res_kq"},
        ],
        ptm_disposition="unmodified",
        ms1_resolution_tier="low_res",
        low_res_weight=0.25,
    )
    assert d_low_down.include is True
    assert d_low_down.weight == pytest.approx(0.25)
    assert [c.peptide for c in d_low_down.mil_candidates] == ["GILGFVFTL"]

    # 4. Prep-artifact chemical deamidation hotspot recovers WT N candidate
    d_chem = ms_observation_training_policy(
        peptide="AADGSVFTL",
        candidates=[
            {"peptide": "AANGSVFTL", "match_kind": "deamidation_wt_candidate"},
        ],
        ptm_disposition="prep_artifact_likely",
        deamidation_disposition="chemical_deamidation_hotspot",
    )
    assert d_chem.include is True
    assert d_chem.presented_peptide == "AANGSVFTL"


def test_decoy_exclusion_blocks_il_twins_and_ptm_bare_but_preserves_synthetic_negatives() -> None:
    pos_il = ElutionRecord(
        peptide="ILGFVFTLI",
        alleles=["HLA-A*02:01"],
        detected=True,
        peptide_candidates=(
            PeptideCandidate("ILGFVFTLI", match_kind="exact"),
            PeptideCandidate("LLGFVFTLL", match_kind="isobaric_il"),
        ),
    )
    pos_oxm = ElutionRecord(
        peptide="NLVPMVATV",
        alleles=["HLA-A*02:01"],
        detected=True,
        ptm_disposition="prep_artifact_likely",
        peptide_candidates=(PeptideCandidate("NLVPMVATV", match_kind="met_ox_bare"),),
    )
    pos_deam = ElutionRecord(
        peptide="YMDGTMSQV",
        alleles=["HLA-A*02:01"],
        detected=True,
        deamidation_disposition="ngly1_high_confidence",
        wt_peptide="YMNGTMSQV",
        peptide_candidates=(PeptideCandidate("YMDGTMSQV", match_kind="ngly1_deamidated"),),
    )
    pos_chem = ElutionRecord(
        peptide="AADGSVFTL",
        alleles=["HLA-A*02:01"],
        detected=True,
        deamidation_disposition="chemical_deamidation_hotspot",
        peptide_candidates=(PeptideCandidate("AANGSVFTL", match_kind="deamidation_wt_candidate"),),
    )
    idx = MSEquivalenceExclusionIndex.from_elution_records([pos_il, pos_oxm, pos_deam, pos_chem])

    # Multi-site I/L twin (Hamming distance 3!) is excluded
    assert idx.is_excluded("LIGFVFTIL", alleles=["HLA-A*02:01"]) is True
    # Different allele is not excluded when match_allele=True, but IS excluded globally
    assert idx.is_excluded("LIGFVFTIL", alleles=["HLA-B*07:02"], match_allele=True) is False
    assert idx.is_excluded("LIGFVFTIL", alleles=["HLA-B*07:02"], match_allele=False) is True
    # OX:M bare sequence, chemical deamidation WT, and NGLY1 WT precursor all excluded
    assert idx.is_excluded("NLVPMVATV", alleles=["HLA-A*02:01"]) is True
    assert idx.is_excluded("AANGSVFTL", alleles=["HLA-A*02:01"]) is True
    assert idx.is_excluded("YMNGTMSQV", alleles=["HLA-A*02:01"]) is True
    # Unrelated peptide is allowed
    assert idx.is_excluded("SIINFEKL", alleles=["HLA-A*02:01"]) is False

    # filter_ms_decoys removes colliding MS decoys while keeping synthetic BindingRecord negatives.
    ms_decoy_twin = ElutionRecord(peptide="LIGFVFTIL", alleles=["HLA-A*02:01"], detected=False)
    ms_decoy_clean = ElutionRecord(peptide="SIINFEKL", alleles=["HLA-A*02:01"], detected=False)
    synth_binding_neg = BindingRecord(
        peptide="LIGFVFTIL",
        mhc_allele="HLA-A*02:01",
        value=50000.0,
        qualifier=1,
    )
    kept, n_dropped = idx.filter_ms_decoys(
        [pos_il, ms_decoy_twin, ms_decoy_clean, synth_binding_neg],
        match_allele=True,
    )
    assert n_dropped == 1
    assert pos_il in kept
    assert ms_decoy_clean in kept
    assert synth_binding_neg in kept
    assert ms_decoy_twin not in kept


def test_joint_peptide_allele_mil_collation_zero_bag_size_bias_and_chunk_parity() -> None:
    tok = Tokenizer()
    collator = PrestoCollator(tokenizer=tok)
    model = _DummyILFlankModel(tok)

    # Bag 0: singleton |P|=1 (exact parity check against legacy peptide_candidates=None)
    sample_legacy = PrestoSample(
        peptide="GLLGFVFTL",
        flank_n="KKK",
        flank_c="AAA",
        mhc_a="AAAAAA",
        mhc_b="VVVVVV",
        mhc_class="I",
        elution_label=1.0,
        mil_mhc_a_list=["AAAAAA", "GGGGGG"],
        mil_mhc_b_list=["VVVVVV", "VVVVVV"],
        mil_mhc_class_list=["I", "I"],
        sample_id="bag_legacy",
    )
    sample_singleton = PrestoSample(
        peptide="GLLGFVFTL",
        flank_n="KKK",
        flank_c="AAA",
        mhc_a="AAAAAA",
        mhc_b="VVVVVV",
        mhc_class="I",
        elution_label=1.0,
        mil_mhc_a_list=["AAAAAA", "GGGGGG"],
        mil_mhc_b_list=["VVVVVV", "VVVVVV"],
        mil_mhc_class_list=["I", "I"],
        mil_peptide_candidates=[
            PeptideCandidate("GLLGFVFTL", flank_n="KKK", flank_c="AAA", match_kind="exact")
        ],
        sample_id="bag_singleton",
    )
    b_leg = collator([sample_legacy])
    b_sing = collator([sample_singleton])
    assert b_leg.mil_instance_peptide_group is None
    assert b_sing.mil_instance_peptide_group is None
    ch_leg = get_mil_channel(b_leg, "mil")
    ch_sing = get_mil_channel(b_sing, "mil")
    p_leg = predict_mil_channel(
        model, channel=ch_leg, targets=resolve_mil_targets(ch_leg, MIL_TASKS["mil"]), device="cpu"
    )["elution"]
    p_sing = predict_mil_channel(
        model, channel=ch_sing, targets=resolve_mil_targets(ch_sing, MIL_TASKS["mil"]), device="cpu"
    )["elution"]
    assert torch.allclose(p_leg.probabilities, p_sing.probabilities, atol=1e-7)

    # Zero bag-size inflation: |P|=2 identical-scoring isomers == |P|=1 under logmeanexp.
    sample_mid_sing = PrestoSample(
        peptide="AAAAAVVVV",
        flank_n="AAA",
        flank_c="AAA",
        mhc_a="AAAAAA",
        mhc_b="VVVVVV",
        mhc_class="I",
        elution_label=1.0,
        mil_mhc_a_list=["AAAAAA", "GGGGGG"],
        mil_mhc_b_list=["VVVVVV", "VVVVVV"],
        mil_mhc_class_list=["I", "I"],
        mil_peptide_candidates=[
            PeptideCandidate(
                "AAAAAVVVV",
                flank_n="AAA",
                flank_c="AAA",
                flank_c_is_terminus=False,
                match_kind="exact",
            )
        ],
        sample_id="bag_mid_sing",
    )
    sample_dup = PrestoSample(
        peptide="AAAAAVVVV",
        flank_n="AAA",
        flank_c="AAA",
        mhc_a="AAAAAA",
        mhc_b="VVVVVV",
        mhc_class="I",
        elution_label=1.0,
        mil_mhc_a_list=["AAAAAA", "GGGGGG"],
        mil_mhc_b_list=["VVVVVV", "VVVVVV"],
        mil_mhc_class_list=["I", "I"],
        mil_peptide_candidates=[
            # Different flank_c_is_terminus so both pass dedup while having identical model logits
            PeptideCandidate(
                "AAAAAVVVV",
                flank_n="AAA",
                flank_c="AAA",
                flank_c_is_terminus=False,
                match_kind="exact",
            ),
            PeptideCandidate(
                "AAAAAVVVV",
                flank_n="AAA",
                flank_c="AAA",
                flank_c_is_terminus=True,
                match_kind="isobaric_il",
            ),
        ],
        sample_id="bag_dup",
    )
    b_mid_sing = collator([sample_mid_sing])
    ch_mid_sing = get_mil_channel(b_mid_sing, "mil")
    p_mid_sing = predict_mil_channel(
        model,
        channel=ch_mid_sing,
        targets=resolve_mil_targets(ch_mid_sing, MIL_TASKS["mil"]),
        device="cpu",
    )["elution"]
    b_dup = collator([sample_dup])
    assert b_dup.mil_pep_tok.shape[0] == 4  # 2 peptides x 2 alleles
    assert b_dup.mil_instance_peptide_group.tolist() == [0, 0, 1, 1]
    ch_dup = get_mil_channel(b_dup, "mil")
    t_dup = resolve_mil_targets(ch_dup, MIL_TASKS["mil"])
    p_dup_lme = predict_mil_channel(
        model, channel=ch_dup, targets=t_dup, device="cpu", peptide_pooling="logmeanexp"
    )["elution"]
    p_dup_nor = predict_mil_channel(
        model, channel=ch_dup, targets=t_dup, device="cpu", peptide_pooling="noisy_or"
    )["elution"]
    assert torch.allclose(p_dup_lme.probabilities, p_mid_sing.probabilities, atol=1e-6)
    # By contrast, raw noisy_or inflates bag probability for |P|=2
    assert float(p_dup_nor.probabilities.item()) > float(p_mid_sing.probabilities.item()) + 0.05

    # Distinct I/L isomers with distinct flanks + exact chunking parity + deconvolution gradient
    sample_il_pair = PrestoSample(
        peptide="GILGFVFTL",
        flank_n="DDD",
        flank_c="AAA",
        mhc_a="AAAAAA",
        mhc_b="VVVVVV",
        mhc_class="I",
        elution_label=1.0,
        mil_mhc_a_list=["AAAAAA", "GGGGGG"],
        mil_mhc_b_list=["VVVVVV", "VVVVVV"],
        mil_mhc_class_list=["I", "I"],
        mil_peptide_candidates=[
            PeptideCandidate("GLLGFVFTL", flank_n="KKK", flank_c="AAA", match_kind="isobaric_il"),
            PeptideCandidate("GIIGFVFTI", flank_n="DDD", flank_c="AAA", match_kind="exact"),
        ],
        sample_id="bag_il_pair",
    )
    b_mix = collator([sample_legacy, sample_il_pair])
    ch_mix = get_mil_channel(b_mix, "mil")
    # 2 instances from bag 0 + 4 instances from bag 1
    assert ch_mix["pep_tok"].shape[0] == 6
    assert ch_mix["instance_peptide_group"].tolist() == [0, 0, 0, 0, 1, 1]
    # Per-isomer flanks are distinct tokens in the collated MIL batch
    assert not torch.equal(ch_mix["flank_n_tok"][2], ch_mix["flank_n_tok"][4])
    assert not torch.equal(ch_mix["pep_tok"][2], ch_mix["pep_tok"][4])

    t_mix = resolve_mil_targets(ch_mix, MIL_TASKS["mil"])
    full_pred = predict_mil_channel(
        model, channel=ch_mix, targets=t_mix, device="cpu", chunk_size=0
    )["elution"]
    chunk_pred = predict_mil_channel(
        model, channel=ch_mix, targets=t_mix, device="cpu", chunk_size=1
    )["elution"]
    assert torch.allclose(full_pred.probabilities, chunk_pred.probabilities, atol=1e-6)
    loss = full_pred.loss()
    loss.backward()
    assert model.pep_weight.weight.grad is not None
    assert math.isfinite(float(loss.item()))

    # Bag weights scale MIL loss properly (for downweighted low_res bags)
    b_mix.mil_bag_weight = torch.tensor([1.0, 0.25], dtype=torch.float32)
    ch_w = get_mil_channel(b_mix, "mil")
    t_w = resolve_mil_targets(ch_w, MIL_TASKS["mil"])
    pred_w = predict_mil_channel(model, channel=ch_w, targets=t_w, device="cpu")["elution"]
    expected_w = (pred_w.losses[0] * 1.0 + pred_w.losses[1] * 0.25) / 1.25
    assert torch.allclose(pred_w.loss(), expected_w, atol=1e-6)


def test_il_key_disjoint_splits_and_frozen_partitions() -> None:
    samples = [
        PrestoSample(peptide="ILGFVFTLI", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="LIGFVFTIL", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="SIINFEKL", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="SLLNFEKI", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="NLVPMVATV", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="YLQPRTFLL", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
        PrestoSample(peptide="KVAELVHFL", mhc_a="AAA", mhc_b="VVV", mhc_class="I"),
    ]
    tr, va = peptide_grouped_split_indices(samples, val_fraction=0.35, seed=7, group_by="il_key")
    tr_keys = {il_key(samples[i].peptide) for i in tr}
    va_keys = {il_key(samples[i].peptide) for i in va}
    assert tr_keys.isdisjoint(va_keys)

    tr3, va3, te3 = peptide_grouped_three_way_split_indices(
        samples, val_fraction=0.25, test_fraction=0.25, seed=11, group_by="il_key"
    )
    k_tr = {il_key(samples[i].peptide) for i in tr3}
    k_va = {il_key(samples[i].peptide) for i in va3}
    k_te = {il_key(samples[i].peptide) for i in te3}
    assert k_tr.isdisjoint(k_va)
    assert k_tr.isdisjoint(k_te)
    assert k_va.isdisjoint(k_te)

    # Frozen partition component builder joins multi-site I/L twins under il_key_disjoint
    identities = pd.DataFrame(
        [
            {"evidence_row_id": "row:1", "peptide": "ILGFVFTLI", "provenance_id": "p1"},
            {"evidence_row_id": "row:2", "peptide": "LIGFVFTIL", "provenance_id": "p2"},
            {"evidence_row_id": "row:3", "peptide": "SIINFEKL", "provenance_id": "p3"},
        ]
    )
    from hitlist.lineage import SCHEMA_VERSION

    contributors = pd.DataFrame(columns=["provenance_id", "source_dataset", "source_record_id"])
    registry = {"schema_version": SCHEMA_VERSION, "entities": [], "relations": []}
    comps = _components(identities, contributors, registry=registry, policy="il_key_disjoint")
    assert sorted(comps) == [["row:1", "row:2"], ["row:3"]]


def test_unambiguous_il_holdout_evaluation() -> None:
    rows = [
        # Unambiguous |P_IL|=1 MS positive & negative (strong I/L signal)
        {
            "peptide": "GLLGFVFTL",
            "assay_modality": "ms",
            "is_il_ambiguous_in_proteome": False,
            "n_proteome_il_candidates": 1,
            "y_true": 1.0,
            "y_pred": 2.5,
        },
        {
            "peptide": "GIIGFVFTI",
            "assay_modality": "ms",
            "is_il_ambiguous_in_proteome": False,
            "n_proteome_il_candidates": 1,
            "y_true": 0.0,
            "y_pred": -2.0,
        },
        # Synthetic binding assay is always unambiguous even if proteome has >=2 I/L twins
        {
            "peptide": "KLQCVDLHV",
            "assay_modality": "mhc_binding",
            "is_il_ambiguous_in_proteome": True,
            "n_proteome_il_candidates": 3,
            "y_true": 1.0,
            "y_pred": 1.8,
        },
        # Ambiguous |P_IL|>=2 MS rows must be excluded from primary unambiguous metrics
        {
            "peptide": "ILGFVFTLI",
            "assay_modality": "ms",
            "is_il_ambiguous_in_proteome": True,
            "n_proteome_il_candidates": 2,
            "y_true": 1.0,
            "y_pred": -3.0,
        },
        {
            "peptide": "LIGFVFTIL",
            "assay_modality": "ms",
            "is_il_ambiguous_in_proteome": True,
            "n_proteome_il_candidates": 2,
            "y_true": 0.0,
            "y_pred": 3.0,
        },
    ]
    summary = summarize_unambiguous_il_holdout(rows, loss_type="bce")
    assert summary["n_total"] == 5
    assert summary["n_unambiguous"] == 3
    assert summary["n_ambiguous_ms_excluded"] == 2
    assert summary["unambiguous_auroc"] == pytest.approx(1.0)
    assert summary["unambiguous_il_auroc"] == pytest.approx(1.0)
    assert summary["ambiguous_ms_auroc"] == pytest.approx(0.0)


def test_presto_dataset_carries_elution_peptide_candidates() -> None:
    rec = ElutionRecord(
        peptide="GILGFVFTL",
        alleles=["HLA-A*02:01"],
        detected=True,
        mhc_class="I",
        peptide_candidates=(
            PeptideCandidate("GILGFVFTL", flank_n="KKK", flank_c="AAA", match_kind="exact"),
            PeptideCandidate("GLLGFVFTL", flank_n="DDD", flank_c="AAA", match_kind="isobaric_il"),
        ),
        is_il_ambiguous_in_proteome=True,
        n_proteome_il_candidates=2,
    )
    ds = PrestoDataset(
        elution_records=[rec],
        mhc_sequences={"HLA-A*02:01": "ACDEFGHIKLMNPQRSTVWY" * 10},
    )
    assert len(ds) == 1
    sample = ds[0]
    assert sample.is_il_ambiguous_in_proteome is True
    assert sample.n_proteome_il_candidates == 2
    assert len(sample.mil_peptide_candidates or []) == 2
