"""Wave A (#223) unit tests: flank-missingness zero-leakage hygiene & evaluation guards."""

from __future__ import annotations

import random

import torch

from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation, SourceJunction
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.sota_scoreboard import compute_biological_causality_scorecard
from presto.training.v6_release_gates import (
    evaluate_cross_species_suite,
    run_v6_mechanistic_audit,
)


def _mini_proteins() -> dict[str, str]:
    rng = random.Random(17)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    prots = {f"P{i:03d}": "".join(rng.choice(aa) for _ in range(140)) for i in range(25)}
    prots["P000"] = prots["P000"][:30] + "NLVPMVATV" + prots["P000"][39:]
    return prots


def _make_pos(
    oid: str,
    peptide: str = "NLVPMVATV",
    *,
    source_n: str | None = "ALVSKGQEFRTL",
    source_c: str | None = "GQNLKYQEFFWD",
    n_terminus: bool = False,
    c_terminus: bool = False,
    candidate_junctions: tuple[SourceJunction, ...] = (),
) -> Observation:
    a02 = resolve_mhc("HLA-A*02:01")
    return Observation(
        observation_id=oid,
        source="hitlist_elution",
        endpoint="elution_observation",
        peptide=peptide,
        mhc=(a02,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(
            delivery="endogenous",
            source_n=source_n,
            source_c=source_c,
            n_terminus=n_terminus,
            c_terminus=c_terminus,
            candidate_junctions=candidate_junctions,
        ),
        provenance={
            "source_protein": "P000",
            "requires_on_the_fly_decoys": True,
        },
    )


def test_decoy_mirrors_parent_flank_missingness_preserves_termini_and_clears_junctions() -> None:
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=_mini_proteins(),
        k_uniform=4,
        k_same_protein=2,
        mirror_parent_flank_missingness=True,
        matched_flank_dropout_p=0.0,
        apply_to_all_elution_positives=True,
    )
    rng = random.Random(42)

    # 1. Unmapped missing N and C flanks -> decoys MUST mirror None/False on both sides
    p_missing = _make_pos("p_miss", source_n=None, source_c=None)
    aug_m = sampler.augment_batch([p_missing], rng)
    decs_m = aug_m[1:]
    assert len(decs_m) == 6
    assert all(d.context.source_n is None and not d.context.n_terminus for d in decs_m)
    assert all(d.context.source_c is None and not d.context.c_terminus for d in decs_m)

    # 2. One-sided missing C-flank -> N populated, C strictly mirrored None
    p_one = _make_pos("p_one", source_n="ALVSKGQEFRTL", source_c=None)
    aug_o = sampler.augment_batch([p_one], rng)
    decs_o = aug_o[1:]
    assert len(decs_o) == 6
    assert any(d.context.source_n for d in decs_o)
    assert all(d.context.source_c is None and not d.context.c_terminus for d in decs_o)

    # 3. Genuine annotated N-terminus (source_n="", n_terminus=True) is NOT missing (#179)
    p_nterm = _make_pos("p_nterm", source_n="", source_c="GQNLKYQEFFWD", n_terminus=True)
    aug_nt = sampler.augment_batch([p_nterm], rng)
    decs_nt = aug_nt[1:]
    assert any(bool(d.context.source_n) for d in decs_nt)
    assert any(bool(d.context.source_c) for d in decs_nt)

    # 4. Parent candidate_junctions MUST NEVER bleed onto decoys!
    junc = (SourceJunction(source_n="MAAAG", source_c="KKKLL", n_terminus=False, c_terminus=False),)
    p_junc = _make_pos("p_junc", source_n=None, source_c=None, candidate_junctions=junc)
    aug_j = sampler.augment_batch([p_junc], rng)
    decs_j = aug_j[1:]
    assert all(len(d.context.candidate_junctions) == 0 for d in decs_j)
    # Parent had mapped flanks inside candidate_junctions, so decoys keep their own proteome flanks
    assert any(bool(d.context.source_n) for d in decs_j)


def test_matched_flank_dropout_exact_symmetry_across_uniform_and_hard_decoys() -> None:
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=_mini_proteins(),
        k_uniform=4,
        k_same_protein=2,
        hard_pool_size=6,
        k_hard=2,
        mirror_parent_flank_missingness=True,
        matched_flank_dropout_p=0.50,
        apply_to_all_elution_positives=True,
    )
    rng = random.Random(123)
    parents = [_make_pos(f"p_{i}") for i in range(40)]
    aug = sampler.augment_batch(parents, rng)
    matched_parents = aug[: len(parents)]
    decoys = aug[len(parents) :]

    # Original parent corpus objects MUST NEVER be mutated in-place
    assert all(
        p.context.source_n == "ALVSKGQEFRTL" and p.context.source_c == "GQNLKYQEFFWD"
        for p in parents
    )

    # Some parents must have been dropped (p=0.50 across 40 rows)
    n_dropped_parents = sum(
        1 for p in matched_parents if (p.context.source_n is None or p.context.source_c is None)
    )
    assert 5 <= n_dropped_parents <= 35

    # Every decoy (uniform, same-protein, AND hard-mined) must match its parent's exact missingness!
    parent_by_id = {p.observation_id: p for p in matched_parents}
    for d in decoys:
        p = parent_by_id[str(d.provenance["parent_observation_id"])]
        if p.context.source_n is None:
            assert d.context.source_n is None and not d.context.n_terminus
        if p.context.source_c is None:
            assert d.context.source_c is None and not d.context.c_terminus

    hard_groups = sampler.sample_hard_candidates(matched_parents, rng)
    assert len(hard_groups) == len(matched_parents)
    for _cls, cands in hard_groups:
        for c in cands:
            p = parent_by_id[str(c.provenance["parent_observation_id"])]
            if p.context.source_n is None:
                assert c.context.source_n is None and not c.context.n_terminus
            if p.context.source_c is None:
                assert c.context.source_c is None and not c.context.c_terminus


def test_cross_species_evaluator_headlines_zero_flank_on_asymmetric_cohorts_and_gate4_canary() -> (
    None
):
    torch.manual_seed(7)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    model = PrestoV8(cfg).eval()
    a02 = resolve_mhc("HLA-A*02:01")
    dr1 = resolve_mhc("HLA-DRB1*01:01")

    # Asymmetric cohort (0% pos flanks vs 100% neg flanks, like chicken_clsII_BLB_02_01)
    asym_rows: list[Observation] = []
    pos_peps = ("PKYVKQNTLKLAT", "KPLLIIAEDVEGEY", "GELIGILNAAKVPAD", "AAYSDQATPLLLSPR")
    neg_peps = (
        "MNVQTKLSDFGHP",
        "QRSTVWYACDEFG",
        "LKPQMNVCXZASD",
        "TYUIOPASDFGHJ",
        "QWERTYUIOPASD",
        "ZXCVBNMASDFGH",
    )
    for i, p in enumerate(pos_peps):
        asym_rows.append(
            Observation(
                observation_id=f"asym_p:{i}",
                source="xsp",
                endpoint="elution_observation",
                peptide=p,
                mhc=(dr1,),
                value=1.0,
                context=Context(delivery="endogenous"),
                provenance={"cohort": "avian_asym", "species": "Gallus gallus"},
            )
        )
    for i, p in enumerate(neg_peps):
        asym_rows.append(
            Observation(
                observation_id=f"asym_n:{i}",
                source="xsp",
                endpoint="elution_observation",
                peptide=p,
                mhc=(dr1,),
                value=0.0,
                context=Context(
                    delivery="endogenous", source_n="ALVSKGQEFRTL", source_c="GQNLKYQEFFWD"
                ),
                provenance={"cohort": "avian_asym", "species": "Gallus gallus"},
            )
        )

    res = evaluate_cross_species_suite(model, asym_rows, chunk_size=16)
    co = res["avian_asym"]
    assert co["flank_eval_mode"] == "matched_zero_flank"
    assert co["pos_n_flank_rate"] == 0.0
    assert co["neg_n_flank_rate"] == 1.0
    assert co["flank_rate_gap"] == 1.0
    # Canonical headline metrics MUST match zero-flank scores when asymmetric!
    assert co["auroc_pres"] == co["auroc_pres_zero_flank"]
    assert co["ppv_pres"] == co["ppv_pres_zero_flank"]
    assert co["auroc_physics"] == co["auroc_physics_zero_flank"]
    assert co["flank_shortcut_delta_pres"] is not None

    # Gate 4 mechanistic audit includes flank_missingness_shortcut canary and causality check
    mech = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1, chunk_size=16)
    flk = mech["flank_missingness_shortcut"]
    assert "max_abs_shift" in flk and "pass" in flk
    caus = compute_biological_causality_scorecard({"mechanistic_audit": mech})
    assert "flank_missingness_no_shortcut" in caus["checks"]
