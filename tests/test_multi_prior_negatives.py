"""Unit tests for multi-prior negative generation and leave-no-entry-behind v4.2 builder."""

from __future__ import annotations

import random


from presto.data.multi_prior_negatives import (
    CLASS_I_UNIFORM_LENGTHS,
    CLASS_II_UNIFORM_LENGTHS,
    DEFAULT_MAPPED_ELUTION_RECIPE,
    V45_MAPPED_ELUTION_RECIPE,
    BulkMSNegativeIndex,
    ProteomeSamplingIndex,
    all_occurrences,
    generate_cleavage_shift_candidates,
    sample_composition_matched_disjoint,
    sample_multi_prior_group,
)


def test_multi_prior_generators_enforce_disjointness_composition_and_causal_routes():
    p1 = (
        "MAAAAAGGGGGPPPPP"
        "GILGFVFTL"
        "KKKKKKKKKKKKKKKK"
        "RRRRRRRRRRRRRRRR"
        "DDDDDEEEEEFFFFF"
        "LLLLLMMMMMNNNNN"
        "VVVVVWWWWWYYYYY"
        "ACDEFGHIKLMNPQRSTVWY"
        "QHGFEDCVALKJIHGF"
    )
    p2 = (
        "MTTTTTSSSSSQQQQQ"
        "WWWWYYYYFFFFAAAA"
        "CCCCDDDDGGGGHHHH"
        "IIIIKKKKLLLLMMMM"
        "NNNNPPPPQQQQRRRR"
        "SSSSVVVVWWWWYYYY"
        "FGHIKLMNPQRSTVWY"
    )
    pidx = ProteomeSamplingIndex(
        {"Homo sapiens": {"P1": p1, "P2": p2}},
        protein_expression_rank={"P1": 5, "P2": 5},
    )
    bulk_pep = p2[16:25]
    bidx = BulkMSNegativeIndex.from_bulk_peptides(
        [(bulk_pep, "GENE2")],
        gene_to_proteins={"GENE2": [("P2", p2)]},
        observed={"GILGFVFTL"},
        blocked=lambda _: False,
    )
    assert bidx.total_entries == 1

    starts = all_occurrences(p1, "GILGFVFTL")
    assert len(starts) == 1
    negs = sample_multi_prior_group(
        positive_peptide="GILGFVFTL",
        mhc_class="I",
        proteome_id="Homo sapiens",
        protein_id="P1",
        protein_seq=p1,
        pos_starts=starts,
        recipe=DEFAULT_MAPPED_ELUTION_RECIPE,
        proteome_index=pidx,
        bulk_index=bidx,
        observed={"GILGFVFTL"},
        blocked=lambda _: False,
        rng=random.Random(7),
    )
    assert len(negs) == 6
    assert len({n.peptide for n in negs}) == 6
    methods = [n.method for n in negs]
    assert "local_disjoint" in methods
    assert "whole_protein_disjoint" in methods
    assert "expr_matched_proteome" in methods
    assert "length_prior_decoy" in methods
    assert "ms_detectable_non_eluted" in methods
    # Length-prior decoy has a different length; all others match positive length 9
    for n in negs:
        if n.method == "length_prior_decoy":
            assert len(n.peptide) != 9
        else:
            assert len(n.peptide) == 9
        if n.protein_id == "P1" and n.offset is not None:
            assert n.offset + len(n.peptide) <= starts[0] or n.offset >= starts[0] + 9

    # N9 composition-matched decoy
    comp = sample_composition_matched_disjoint(
        protein_seq=p1,
        protein_id="P1",
        proteome_id="Homo sapiens",
        positive_peptide="GILGFVFTL",
        pos_starts=starts,
        seen={"GILGFVFTL"},
        observed={"GILGFVFTL"},
        blocked=lambda _: False,
        rng=random.Random(11),
    )
    assert comp is not None and comp.method == "composition_matched_decoy"
    assert comp.offset is not None and abs(comp.offset - starts[0]) >= 9

    # N4 cleavage-shift decoys carry detached_processing_pair causal route
    shifts = generate_cleavage_shift_candidates(
        protein_seq=p1,
        protein_id="P1",
        proteome_id="Homo sapiens",
        pos_start=starts[0],
        length=9,
        observed={"GILGFVFTL"},
        blocked=lambda _: False,
    )
    assert len(shifts) == 6
    assert all(s.causal_route == "detached_processing_pair" for s in shifts)


def test_v45_uniform_length_proteome_recipe_samples_across_full_length_range():
    p1 = (
        "MAAAAAGGGGGPPPPP"
        "GILGFVFTL"
        "KKKKKKKKKKKKKKKK"
        "RRRRRRRRRRRRRRRR"
        "DDDDDEEEEEFFFFF"
        "LLLLLMMMMMNNNNN"
        "VVVVVWWWWWYYYYY"
        "ACDEFGHIKLMNPQRSTVWY"
        "QHGFEDCVALKJIHGF"
    )
    p2 = (
        "MTTTTTSSSSSQQQQQ"
        "WWWWYYYYFFFFAAAA"
        "CCCCDDDDGGGGHHHH"
        "IIIIKKKKLLLLMMMM"
        "NNNNPPPPQQQQRRRR"
        "SSSSVVVVWWWWYYYY"
        "FGHIKLMNPQRSTVWY"
        "ACDEFGHIKLMNPQRSTVWY"
    )
    pidx = ProteomeSamplingIndex(
        {"Homo sapiens": {"P1": p1, "P2": p2}},
        protein_expression_rank={"P1": 5, "P2": 5},
    )
    bulk_pep = p2[16:25]
    bidx = BulkMSNegativeIndex.from_bulk_peptides(
        [(bulk_pep, "GENE2")],
        gene_to_proteins={"GENE2": [("P2", p2)]},
        observed={"GILGFVFTL"},
        blocked=lambda _: False,
    )
    starts = all_occurrences(p1, "GILGFVFTL")
    c1_lengths = set()
    for trial in range(40):
        negs = sample_multi_prior_group(
            positive_peptide="GILGFVFTL",
            mhc_class="I",
            proteome_id="Homo sapiens",
            protein_id="P1",
            protein_seq=p1,
            pos_starts=starts,
            recipe=V45_MAPPED_ELUTION_RECIPE,
            proteome_index=pidx,
            bulk_index=bidx,
            observed={"GILGFVFTL"},
            blocked=lambda _: False,
            rng=random.Random(100 + trial),
        )
        assert len(negs) == 6
        unif = [n for n in negs if n.method == "uniform_length_proteome"]
        assert len(unif) == 3
        for n in unif:
            assert len(n.peptide) in CLASS_I_UNIFORM_LENGTHS
            c1_lengths.add(len(n.peptide))
    # All 8 Class I lengths (8..15) must be sampled across uniform draws
    assert CLASS_I_UNIFORM_LENGTHS == tuple(range(8, 16))
    assert c1_lengths == set(CLASS_I_UNIFORM_LENGTHS)

    # Class II uniform lengths span 11..30 (full Class II ligand range)
    assert CLASS_II_UNIFORM_LENGTHS == tuple(range(11, 31))
    c2_lengths = set()
    for trial in range(120):
        negs = sample_multi_prior_group(
            positive_peptide="GILGFVFTLKKKKKK",
            mhc_class="II",
            proteome_id="Homo sapiens",
            protein_id="P1",
            protein_seq=p1,
            pos_starts=all_occurrences(p1, "GILGFVFTLKKKKKK"),
            recipe=V45_MAPPED_ELUTION_RECIPE,
            proteome_index=pidx,
            bulk_index=None,
            observed={"GILGFVFTLKKKKKK"},
            blocked=lambda _: False,
            rng=random.Random(500 + trial),
        )
        assert len(negs) == 6
        for n in negs:
            if n.method == "uniform_length_proteome":
                assert len(n.peptide) in CLASS_II_UNIFORM_LENGTHS
                c2_lengths.add(len(n.peptide))
    assert c2_lengths == set(CLASS_II_UNIFORM_LENGTHS)
