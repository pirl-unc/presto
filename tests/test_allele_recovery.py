"""Unit tests for 5-tier MHC allele recovery, cell-line registry, and PTM classification."""

from __future__ import annotations

import pytest

from presto.data.allele_recovery import (
    CellLineHLARegistry,
    MultiTierAlleleRecovery,
    build_pmid_cell_line_index,
    classify_ptm_tokens,
)
from presto.data.hitlist_binding_expansion import FastGrooveResolver


@pytest.fixture(scope="module")
def recovery() -> MultiTierAlleleRecovery:
    return MultiTierAlleleRecovery(FastGrooveResolver(None), max_alleles=32)


def test_ptm_classification_separates_ms_artifacts_from_biological_ptms():
    assert classify_ptm_tokens("") == ("none", ())
    assert classify_ptm_tokens(None) == ("none", ())
    assert classify_ptm_tokens("OX:M9") == ("ms_artifact_only", ("OX:M",))
    assert classify_ptm_tokens("OX:M3;SCM:C7") == ("ms_artifact_only", ("OX:M", "SCM:C"))
    assert classify_ptm_tokens("OX(M13)") == ("ms_artifact_only", ("OX(M",))
    assert classify_ptm_tokens("PHOS:S4") == ("biological_ptm", ("PHOS:S",))
    assert classify_ptm_tokens("OX:M2;PHOS:S6") == ("biological_ptm", ("OX:M", "PHOS:S"))
    assert classify_ptm_tokens("CITR:R5") == ("biological_ptm", ("CITR:R",))


def test_tier1_oversized_bags_and_nonclassical_and_honest_monoallelic(
    recovery: MultiTierAlleleRecovery,
):
    # 14-allele Class I pool (previously dropped by max_alleles=12) is now recovered
    big_pool = ";".join(
        [
            "HLA-A*01:01",
            "HLA-A*02:01",
            "HLA-A*03:01",
            "HLA-A*11:01",
            "HLA-A*24:02",
            "HLA-B*07:02",
            "HLA-B*08:01",
            "HLA-B*15:01",
            "HLA-B*35:01",
            "HLA-B*40:01",
            "HLA-B*44:02",
            "HLA-C*03:04",
            "HLA-C*05:01",
            "HLA-C*07:02",
        ]
    )
    res_big = recovery.resolve_observation(
        mhc_class="I", mhc_species="Homo sapiens", mhc_allele_set=big_pool
    )
    assert len(res_big.bag) == 14
    assert res_big.tier == "tier1_oversized_recovered"
    assert not res_big.is_verified_monoallelic

    # Non-classical Class Ib resolves cleanly and carries is_nonclassical=True
    res_nc = recovery.resolve_observation(
        mhc_class="non-classical",
        mhc_species="Homo sapiens",
        mhc_allele_set="HLA-G*01:01",
        is_monoallelic=True,
    )
    assert len(res_nc.bag) == 1
    assert res_nc.mhc_class == "I"
    assert res_nc.is_nonclassical is True
    assert res_nc.tier == "tier1_nonclassical"
    assert res_nc.is_verified_monoallelic is True

    # Partially unresolved 1-candidate bag MUST NOT be marked is_verified_monoallelic
    res_partial = recovery.resolve_observation(
        mhc_class="I",
        mhc_species="Homo sapiens",
        mhc_allele_set="HLA-A*02:01;BOGUS-ALLELE*99:99",
        is_monoallelic=True,
    )
    assert len(res_partial.bag) == 1
    assert res_partial.unresolved_tokens == 1
    assert res_partial.is_verified_monoallelic is False


def test_tier2_host_mhc_types_and_class_filtering(recovery: MultiTierAlleleRecovery):
    # Recovers from host_mhc_types when mhc_allele_set is empty
    res_c1 = recovery.resolve_observation(
        mhc_class="I",
        mhc_species="Homo sapiens",
        mhc_restriction="HLA class I",
        host_mhc_types="HLA-A1;HLA-A11;HLA-DR15",
    )
    assert res_c1.tier == "tier2_host_mhc_types"
    assert len(res_c1.bag) >= 2
    assert all("DR" not in name for name, _, _ in res_c1.bag)

    # Class II does NOT pull Class I tokens from host_mhc_types
    res_c2 = recovery.resolve_observation(
        mhc_class="II",
        mhc_species="Homo sapiens",
        mhc_restriction="HLA class II",
        host_mhc_types="HLA-A2;HLA-B7",
    )
    assert res_c2.bag == ()
    assert res_c2.tier == "tier5_allele_less_processing"


def test_tier3_cell_line_registry_and_blocklists(recovery: MultiTierAlleleRecovery):
    # HAP1 recovers haploid HLA-A*02:01 / B*40:01 / C*03:04 (including CALR KO)
    res_hap1 = recovery.resolve_observation(
        mhc_class="I",
        mhc_species="Homo sapiens",
        mhc_restriction="HLA class I",
        cell_line_name="HAP1",
        cell_name="HAP1 CALR KO",
    )
    assert res_hap1.tier == "tier3_cell_line_registry"
    assert {n for n, _, _ in res_hap1.bag} == {"HLA-A*02:01", "HLA-B*40:01", "HLA-C*03:04"}

    # HeLa Class I recovers endogenous genotype, but HeLa Class II stays allele-less
    res_hela1 = recovery.resolve_observation(
        mhc_class="I",
        mhc_species="Homo sapiens",
        cell_line_name="HeLa cell (epithelial cell)",
    )
    assert res_hela1.tier == "tier3_cell_line_registry"
    assert len(res_hela1.bag) == 4

    res_hela2 = recovery.resolve_observation(
        mhc_class="II",
        mhc_species="Homo sapiens",
        cell_line_name="HeLa cell (epithelial cell)",
    )
    assert res_hela2.bag == ()
    assert res_hela2.tier == "tier5_allele_less_processing"

    # Transfected hosts (C1R, K562) and generic tissue/lineage strings are NEVER propagated
    reg = CellLineHLARegistry()
    for blocked in (
        "HMy2.C1R cell (B cell)",
        "K562",
        "721.221",
        "B cell",
        "PBMC",
        "fibroblast",
        "cell found in tissue",
    ):
        assert reg.is_blocked_for_propagation(blocked), blocked

    # Within-PMID propagation works ONLY for unambiguous clonal cell lines
    pmid_idx = build_pmid_cell_line_index(
        [
            {
                "pmid": 99999,
                "cell_line_name": "CustomMelLine-1",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01;HLA-B*07:02",
            },
            # Conflicting sets on another line in same PMID -> must NOT propagate
            {
                "pmid": 99999,
                "cell_line_name": "AmbigLine",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*01:01",
            },
            {
                "pmid": 99999,
                "cell_line_name": "AmbigLine",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
            },
            # Generic lineage -> must NOT propagate
            {
                "pmid": 99999,
                "cell_line_name": "B cell",
                "mhc_class": "I",
                "mhc_allele_set": "HLA-A*02:01",
            },
        ],
        reg,
    )
    assert (99999, "custommelline-1", "I") in pmid_idx
    assert (99999, "ambigline", "I") not in pmid_idx
    assert (99999, "b cell", "I") not in pmid_idx

    rec_with_pmid = MultiTierAlleleRecovery(
        FastGrooveResolver(None), registry=reg, pmid_line_index=pmid_idx
    )
    got = rec_with_pmid.resolve_observation(
        mhc_class="I",
        mhc_species="Homo sapiens",
        cell_line_name="CustomMelLine-1",
        pmid=99999,
    )
    assert got.tier == "tier3_pmid_cell_line"
    assert {n for n, _, _ in got.bag} == {"HLA-A*02:01", "HLA-B*07:02"}
