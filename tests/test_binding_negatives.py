"""Unit tests for non-MS MHC binding negatives and IMGT pocket-only MHC scrambling."""

from __future__ import annotations

import math
import random

import pytest
import torch

from presto.data.assay_measurement import AssayMethod
from presto.training.batch_negatives import (
    BindingNegativeConfig,
    build_empirical_pocket_distributions,
    generate_binding_negatives,
    pocket_hamming_distance,
    scramble_mhc_pockets,
)
from presto.data.ectodomain import resolve_mhc
from presto.data.embargo import ProtectedIdentityIndex
from presto.data.modular import Context, MHCInput, Observation
from presto.models.imgt_groove import _align_groove_cached, canonical_class_pocket_slot_indices
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import train_step_v8


@pytest.fixture(scope="module")
def real_mhcs() -> dict[str, MHCInput]:
    out = {}
    for name, _cls in (
        ("HLA-A*02:01", "I"),
        ("HLA-B*07:02", "I"),
        ("HLA-B*27:05", "I"),
        ("HLA-DRB1*01:01", "II"),
        ("HLA-DQA1*03:01/DQB1*03:02", "II"),
    ):
        m = resolve_mhc(name)
        out[name] = MHCInput(
            m.groove1, m.groove2, m.mhc_class, provenance={"reported_restriction": name}
        )
    return out


@pytest.mark.parametrize("mode", ["permute_pockets", "empirical_column", "uniform_pockets"])
@pytest.mark.parametrize("allele", ["HLA-A*02:01", "HLA-DRB1*01:01"])
def test_pocket_only_scramble_preserves_framework_and_imgt_alignment(real_mhcs, mode, allele):
    mhc = real_mhcs[allele]
    cls = mhc.mhc_class or "I"
    emp = build_empirical_pocket_distributions(list(real_mhcs.values()))
    s1_orig, s2_orig, _ = _align_groove_cached(mhc.groove1, mhc.groove2, cls)
    pocket_slots = set(canonical_class_pocket_slot_indices(cls))

    scr = scramble_mhc_pockets(mhc, random.Random(42), mode=mode, empirical_slot_aas=emp)
    assert len(scr.groove1) == len(mhc.groove1)
    assert len(scr.groove2) == len(mhc.groove2)
    assert scr.provenance["pocket_scrambled"] is True
    assert scr.provenance["pocket_residues_changed"] >= 8

    # 100% of conserved non-pocket framework residues MUST remain untouched
    for i, slot in enumerate(s1_orig):
        if slot not in pocket_slots:
            assert scr.groove1[i] == mhc.groove1[i]
    for j, slot in enumerate(s2_orig):
        if slot not in pocket_slots:
            assert scr.groove2[j] == mhc.groove2[j]

    # Scrambled groove MUST still align cleanly onto valid IMGT coordinates
    s1_new, s2_new, _ = _align_groove_cached(scr.groove1, scr.groove2, cls)
    assert len(s1_new) == len(s1_orig)
    assert len(s2_new) == len(s2_orig)
    assert pocket_hamming_distance(mhc, scr) >= 8


def test_generate_binding_negatives_all_four_families_and_train_step(real_mhcs):
    p1 = (
        "MAAAAAGGGGGPPPPPKKKKKKKKKKKKKKKKRRRRRRRRRRRRRRRR"
        "DDDDDEEEEEFFFFFLLLLLMMMMMNNNNNVVVVVWWWWWYYYYY"
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    )

    class _StubSample:
        def __init__(self, peptide: str) -> None:
            self.peptide = peptide

    class _StubProteomeIdx:
        def sample_cross_protein(
            self, *, length: int, seen: set[str], observed: set[str], blocked, rng, **_kw
        ):
            for _ in range(32):
                s0 = rng.randint(0, len(p1) - length)
                cand = p1[s0 : s0 + length]
                if cand not in seen and cand not in observed and not blocked(cand):
                    seen.add(cand)
                    return _StubSample(cand)
            return None

    pidx = _StubProteomeIdx()
    method = AssayMethod("purified", "competitive", "radioactivity", "source_tag_unreviewed")

    measured = [
        Observation(
            observation_id="ic50:1",
            source="iedb",
            split="train",
            group_id="g:1",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(real_mhcs["HLA-A*02:01"],),
            value=15.0,
            unit="nM",
            qualifier="=",
            assay_method=method,
            context=Context(),
            provenance={"mhc_species": "Homo sapiens"},
        ),
        Observation(
            observation_id="ic50:2",
            source="iedb",
            split="train",
            group_id="g:2",
            endpoint="ic50",
            peptide="RPHERNGFTVL",
            mhc=(real_mhcs["HLA-B*07:02"],),
            value=25.0,
            unit="nM",
            qualifier="=",
            assay_method=method,
            context=Context(),
            provenance={"mhc_species": "Homo sapiens"},
        ),
        Observation(
            observation_id="ic50:weak",
            source="iedb",
            split="train",
            group_id="g:3",
            endpoint="ic50",
            peptide="DDDDDDDDD",
            mhc=(real_mhcs["HLA-B*27:05"],),
            value=50000.0,
            unit="nM",
            qualifier=">",
            assay_method=method,
            context=Context(),
            provenance={"mhc_species": "Homo sapiens"},
        ),
        Observation(
            observation_id="qual:1",
            source="iedb",
            split="train",
            group_id="g:4",
            endpoint="qualitative_binding",
            peptide="PKYVKQNTLKLAT",
            mhc=(real_mhcs["HLA-DRB1*01:01"],),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(),
            provenance={"mhc_species": "Homo sapiens"},
        ),
        Observation(
            observation_id="qual:2",
            source="iedb",
            split="train",
            group_id="g:5",
            endpoint="qualitative_binding",
            peptide="AAYSDQATPLLLSPR",
            mhc=(real_mhcs["HLA-DQA1*03:01/DQB1*03:02"],),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(),
            provenance={"mhc_species": "Homo sapiens"},
        ),
    ]

    protected = ProtectedIdentityIndex({"SIINFEKLA"})
    cfg = BindingNegativeConfig(
        proteome_random_per_pos=1.0,
        uniform_random_per_pos=1.0,
        pocket_scrambled_per_strong_binder=1.0,
        distant_mhc_per_strong_binder=1.0,
        min_distant_pocket_hamming=8,
    )
    negs_e0, counts_e0 = generate_binding_negatives(
        measured,
        proteome_index=pidx,
        blocked=protected.is_protected,
        config=cfg,
        epoch=0,
    )
    negs_e1, _ = generate_binding_negatives(
        measured,
        proteome_index=pidx,
        blocked=protected.is_protected,
        config=cfg,
        epoch=1,
    )
    # Resampling across epochs changes synthetic peptides
    assert {r.peptide for r in negs_e0} != {r.peptide for r in negs_e1}

    assert counts_e0["proteome_random_peptide"] == 5
    assert counts_e0["uniform_random_peptide"] == 5
    # 4 strong binders (ic50:weak is >50,000 nM so skipped for B3/B4)
    assert counts_e0["pocket_scrambled_mhc"] == 4
    assert counts_e0["distant_mhc_mismatch"] == 4

    for r in negs_e0:
        r.validate()
        assert not protected.is_protected(r.peptide)
        assert r.provenance["synthetic"] is True
        if r.endpoint == "ic50":
            assert r.qualifier == ">"
            assert 20000.0 <= float(r.value) <= 50000.0
        else:
            assert r.endpoint == "qualitative_binding"
            assert r.value == 0.0 and r.qualifier == "="

    # End-to-end PrestoV8 + train_step_v8 compatibility with right-censored > negatives
    model = PrestoV8(
        PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            dropout=0.0,
            groove_grid_mode="binding_groove",
            direct_pocket_bilinear=True,
        )
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    res = train_step_v8(model, opt, [*measured, *negs_e0])
    assert math.isfinite(res["loss_total"]) and res["loss_total"] >= 0.0
