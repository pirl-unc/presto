"""Aggregate reporting must reject overlapping and unidentified evaluation rows."""

from presto.scripts.validation_membership import PanelCounts, audit_membership
from presto.training.isolated_assay_eval import HEADLINE_MIN_SAMPLES


def test_match_requires_peptide_and_both_chains_and_counts_bags_once():
    known = ("a", "b", "c")
    other = ("a", "b", "d")
    rows = [
        (known,),
        (other, known),
        (other,),
        (other,),
        (("z", "b", "c"),),
        (("a", "", "c"),),
        (),
        (("x", "b", "c"),),
    ]
    counts = audit_membership(rows, {known}, unresolved_peptides={"x"})
    assert counts == PanelCounts(8, 3, 2, 3, 2)
    assert not counts.verified(exhaustive=True, minimum=1)


def test_sample_threshold_and_original_cohort_are_both_required():
    for n in (100, 101):
        cohort = [(("row", "first", "second"),)] * n
        counts = audit_membership(cohort, set())
        assert counts.remaining_pairs == 1
        assert counts.verified(exhaustive=True, minimum=HEADLINE_MIN_SAMPLES) == (n == 101)
        assert not counts.verified(exhaustive=False, minimum=HEADLINE_MIN_SAMPLES)
        contaminated = audit_membership(cohort + [(("a", "b", "c"),)], {("a", "b", "c")})
        assert not contaminated.verified(exhaustive=True, minimum=HEADLINE_MIN_SAMPLES)


def test_bounds_do_not_assume_sampled_rows_are_disjoint():
    parent = PanelCounts(
        observations=150, unresolved=2, overlapping=28, remaining=120, remaining_pairs=134
    )
    assert parent.remaining_bounds(105) == (75, 105)
    assert parent.remaining_bounds(150) == (120, 120)
    assert parent.remaining_bounds(12) == (0, 12)
