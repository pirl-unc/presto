"""Unit tests for Hitlist v12 corpus builder upgrades (Kim 2014, stability QC, sample metadata)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from presto.data.assay_measurement import AssayMethod
from presto.data.corpus_builder import (
    _NETMHCSTABPAN_FLOOR_MIN,
    ClassSeparatedProtectedIndex,
    _build_binding_and_other_shards,
    _build_sample_context_cache,
)
from presto.data.modular import Observation
from presto.data.modular_sources import read_observations_parquet
from presto.models.presto_v8 import resolve_binding_output_head
from presto.training.v8_helpers import is_unit_suspect_stability_row


class _FakeResolver:
    def resolve_bag(self, allele: str, cls: str) -> list[tuple[str, str, str]]:
        a = str(allele or "").strip()
        if not a:
            return []
        if "C67S" in a:
            return [(a, "A" * 66 + "S" + "A" * 23, "G" * 90)]
        return [(a, "A" * 66 + "C" + "A" * 23, "G" * 90)]

    def verify_mutant_resolved(
        self, restriction: str, cls: str, bag: list[tuple[str, str, str]]
    ) -> bool:
        return "BROKEN" not in restriction and any(
            g1 != ("A" * 66 + "C" + "A" * 23) for _, g1, _ in bag
        )


def test_v12_binding_kim2014_mutant_stability_and_qc_enrichment(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    v12 = tmp_path / "v12"
    out = tmp_path / "out"
    bundle.mkdir()
    v12.mkdir()
    out.mkdir()

    # Minimal synthetic binding.parquet exercising all v12 branches
    bd_rows: list[dict[str, Any]] = [
        # 1. Kim 2014 brand-new row -> ADMITTED as kd_via_ic50
        {
            "source": "kim2014",
            "peptide": "SIINFEKL",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_species": "Homo sapiens",
            "response_measured": "molar binding affinity (mixed IC50/EC50/KD)",
            "quantitative_value": 125.0,
            "measurement_units": "nM",
            "measurement_inequality": ">",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/mixed/affinity benchmark",
            "assay_iri": "kim:1",
            "reference_iri": "ref:kim",
            "assay_comments": "",
            "pmid": 25017736,
            "has_ptm": False,
            "is_mutant_mhc": False,
            "iedb_overlap_status": "no_iedb_nm_overlap",
            "stability_value_status": "",
            "provenance_id": "prov_kim_new",
        },
        # 2. Kim 2014 overlapping IEDB row -> DROPPED (no double counting)
        {
            "source": "kim2014",
            "peptide": "GILGFVFTL",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_species": "Homo sapiens",
            "response_measured": "molar binding affinity (mixed IC50/EC50/KD)",
            "quantitative_value": 12.0,
            "measurement_units": "nM",
            "measurement_inequality": "=",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/mixed/affinity benchmark",
            "assay_iri": "kim:2",
            "reference_iri": "ref:kim",
            "assay_comments": "",
            "pmid": 25017736,
            "has_ptm": False,
            "is_mutant_mhc": False,
            "iedb_overlap_status": "iedb_pmhc_different_value_or_operator",
            "stability_value_status": "",
            "provenance_id": "prov_kim_dup",
        },
        # 3. NetMHCstabpan C67S mutant MHC -> ADMITTED with mutated groove!
        {
            "source": "netmhcstabpan",
            "peptide": "NLVPMVATV",
            "mhc_class": "I",
            "mhc_restriction": "HLA-B*14:02 C67S mutant",
            "mhc_species": "Homo sapiens",
            "response_measured": "half life",
            "quantitative_value": 4.5,
            "measurement_units": "h",
            "measurement_inequality": "",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/direct/radioactivity",
            "assay_iri": "stab:mut",
            "reference_iri": "ref:stab",
            "assay_comments": "",
            "pmid": 27226515,
            "has_ptm": False,
            "is_mutant_mhc": True,
            "iedb_overlap_status": "no_iedb_half_life_overlap",
            "stability_value_status": "positive_within_48h_window",
            "provenance_id": "prov_stab_mut",
        },
        # 3b. Unverified mutant MHC falling back silently to WT -> DROPPED
        {
            "source": "netmhcstabpan",
            "peptide": "CLGGLLTMV",
            "mhc_class": "I",
            "mhc_restriction": "HLA-B*14:02 BROKEN mutant",
            "mhc_species": "Homo sapiens",
            "response_measured": "half life",
            "quantitative_value": 4.5,
            "measurement_units": "h",
            "measurement_inequality": "",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/direct/radioactivity",
            "assay_iri": "stab:mut_bad",
            "reference_iri": "ref:stab",
            "assay_comments": "",
            "pmid": 27226515,
            "has_ptm": False,
            "is_mutant_mhc": True,
            "iedb_overlap_status": "no_iedb_half_life_overlap",
            "stability_value_status": "positive_within_48h_window",
            "provenance_id": "prov_stab_mut_bad",
        },
        # 4. NetMHCstabpan 0h subthreshold -> ADMITTED left-censored < 6.0 min
        {
            "source": "netmhcstabpan",
            "peptide": "YLQPRTFLL",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_species": "Homo sapiens",
            "response_measured": "half life",
            "quantitative_value": 0.0,
            "measurement_units": "h",
            "measurement_inequality": "",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/direct/radioactivity",
            "assay_iri": "stab:zero",
            "reference_iri": "ref:stab",
            "assay_comments": "",
            "pmid": 27226515,
            "has_ptm": False,
            "is_mutant_mhc": False,
            "iedb_overlap_status": "no_iedb_half_life_overlap",
            "stability_value_status": "zero_hour_nondetection_or_subthreshold",
            "provenance_id": "prov_stab_zero",
        },
        # 5. IEDB half_life with v12 unit_qc_flag + temperature_c + pH
        {
            "source": "iedb",
            "peptide": "LLWNGPMAV",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_species": "Homo sapiens",
            "response_measured": "half life",
            "quantitative_value": 12.0,
            "measurement_units": "min",
            "measurement_inequality": "=",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/direct/radioactivity",
            "assay_iri": "http://www.iedb.org/assay/999",
            "reference_iri": "http://www.iedb.org/reference/999",
            "assay_comments": "",
            "pmid": None,
            "has_ptm": False,
            "is_mutant_mhc": None,
            "iedb_overlap_status": None,
            "stability_value_status": "",
            "provenance_id": "prov_stab_qc",
        },
        # 6. IEDB IC50 with v12 source_detector_conflict -> protocol_citation_conflict
        {
            "source": "iedb",
            "peptide": "KVAELVHFL",
            "mhc_class": "I",
            "mhc_restriction": "HLA-A*02:01",
            "mhc_species": "Homo sapiens",
            "response_measured": "half maximal inhibitory concentration (IC50)",
            "quantitative_value": 42.0,
            "measurement_units": "nM",
            "measurement_inequality": "=",
            "qualitative_measurement": "",
            "assay_method": "purified MHC/competitive/fluorescence",
            "assay_iri": "http://www.iedb.org/assay/1000",
            "reference_iri": "http://www.iedb.org/reference/1019353",
            "assay_comments": "",
            "pmid": None,
            "has_ptm": False,
            "is_mutant_mhc": None,
            "iedb_overlap_status": None,
            "stability_value_status": "",
            "provenance_id": "prov_aff_conflict",
        },
    ]
    pd.DataFrame(bd_rows).to_parquet(bundle / "binding.parquet", index=False)

    pd.DataFrame(
        [
            {
                "provenance_id": "prov_aff_conflict",
                "method_review_status": "source_detector_conflict_submission_scope",
                "reviewed_preparation": "purified_recombinant_mhc_class_i",
                "reviewed_mechanism": "direct_refolding_assembly_ec50_approx_kd",
                "reviewed_detector": "conflicting_reported_fluorescence_vs_cited_elisa",
                "unit_qc_flag": "",
            }
        ]
    ).to_parquet(v12 / "binding_affinity.parquet", index=False)

    pd.DataFrame(
        [
            {
                "provenance_id": "prov_stab_qc",
                "unit_qc_flag": "unit_suspect_hours_as_minutes",
                "assay_protocol": "spa_37c",
                "assay_temperature_c": 37.0,
                "assay_ph": 7.4,
            }
        ]
    ).to_parquet(v12 / "pmhc_stability.parquet", index=False)

    protected = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    res = _build_binding_and_other_shards(
        bundle_dir=bundle,
        out_dir=out,
        protected=protected,
        resolver=_FakeResolver(),
        v12_corpus_dir=v12,
    )
    c = res["counts"]
    assert c["drop_kim2014_iedb_overlap"] == 1
    assert c["admitted_mutant_mhc"] == 1
    assert c["drop_unverified_mutant_mhc"] == 1
    assert c["flagged_v12_method_conflict"] == 1
    assert c["admitted_clsI:kd_via_ic50:kim2014_mixed_affinity"] == 1
    assert c["admitted_clsI:half_life:stability_half_life_subthreshold"] == 1

    obs = read_observations_parquet(out / "binding_and_stability_cls1.parquet")
    by_pep = {o.peptide: o for o in obs}
    assert set(by_pep) == {"SIINFEKL", "NLVPMVATV", "YLQPRTFLL", "LLWNGPMAV", "KVAELVHFL"}
    assert by_pep["NLVPMVATV"].mhc[0].groove1[66] == "S"
    assert by_pep["NLVPMVATV"].provenance.get("is_mutant_mhc") is True

    # Kim 2014 row
    o_kim = by_pep["SIINFEKL"]
    assert o_kim.endpoint == "kd_via_ic50"
    assert o_kim.qualifier == ">"
    assert o_kim.value == 125.0
    assert o_kim.assay_method is not None
    assert o_kim.assay_method.preparation == "purified"
    assert resolve_binding_output_head(o_kim.endpoint, o_kim.assay_method) == "ic50_radio_purified"

    # Subthreshold 0h stability row
    o_zero = by_pep["YLQPRTFLL"]
    assert o_zero.endpoint == "half_life"
    assert o_zero.qualifier == "<"
    assert o_zero.value == _NETMHCSTABPAN_FLOOR_MIN
    assert o_zero.assay_method is not None
    assert o_zero.assay_method.detector == "radioactivity"

    # Unit-suspect QC stability row + temperature_c/pH propagation
    o_qc = by_pep["LLWNGPMAV"]
    assert o_qc.provenance.get("unit_qc_flag") == "unit_suspect_hours_as_minutes"
    assert o_qc.provenance.get("assay_protocol") == "spa_37c"
    assert o_qc.context.observation.get("temperature_c") == 37.0
    assert o_qc.context.observation.get("ph") == 7.4
    assert is_unit_suspect_stability_row(o_qc) is True

    # Method-conflict IC50 row does NOT route to ic50_fluor_purified!
    o_conf = by_pep["KVAELVHFL"]
    assert o_conf.assay_method is not None
    assert o_conf.assay_method.review_status == "protocol_citation_conflict"
    assert (
        resolve_binding_output_head(o_conf.endpoint, o_conf.assay_method) == "ic50_radio_purified"
    )
    # Confirm non-conflicted fluorescence still routes to ic50_fluor_purified
    clean_fluor = AssayMethod("purified", "competitive", "fluorescence", "verified")
    assert resolve_binding_output_head("ic50", clean_fluor) == "ic50_fluor_purified"


def test_sample_context_cache_loads_genetic_variants_and_search_engine(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame(
        [
            {
                "sample_id": "S1",
                "line_key": "L1",
                "cell_line_name": "K562",
                "condition_genetic_variants": "ERAP1_K528R",
                "search_engine": "FragPipe + MS2Rescore",
                "acquisition_mode": "DIA",
                "instrument": "Orbitrap Exploris 480",
            }
        ]
    ).to_parquet(bundle / "samples.parquet", index=False)

    cache = _build_sample_context_cache(bundle, {})
    assert "S1" in cache
    assert "genetic_variant:ERAP1_K528R" in cache["S1"]["interventions"]
    assert cache["S1"]["ms_assay"].get("rescoring_method") == "dl_neural_rescore"
    assert cache["S1"]["ms_assay"].get("acquisition_scheme") == "dia"

    # Also ensure Observation.from_dict round-trip works for unit_qc_flag detection
    dummy = Observation(
        observation_id="x",
        source="s",
        endpoint="half_life",
        peptide="SIINFEKL",
        value=10.0,
        unit="min",
        provenance={"unit_qc_flag": "unit_suspect_hours_as_minutes"},
    )
    assert is_unit_suspect_stability_row(dummy) is True


def test_fast_groove_resolver_mhcgnomes_alias_and_safe_one_field() -> None:
    from presto.data.hitlist_binding_expansion import FastGrooveResolver

    res = FastGrooveResolver(None)
    # Exact mhcgnomes canonical aliases (Kim 2014 macaque & cattle)
    assert res.resolve("Mamu-A*01", "I") == res.resolve("Mamu-A1*001:01", "I")
    assert res.resolve("Mamu-A*01", "I") is not None
    assert res.resolve("BoLA-HD6", "I") == res.resolve("BoLA-6*013:01", "I")
    # Safe unique-groove 1-field resolution (Mamu-B*003 / Mamu-B*008)
    assert res.resolve("Mamu-B*003", "I") is not None
    assert res.resolve("Mamu-B*008", "I") is not None
    # Ambiguous 1-field alleles (multiple distinct grooves) must NOT be fabricated
    assert res.resolve("Mamu-B*017", "I") is None
    # The literal historical spelling retains its curated, specific meaning.
    assert res.resolve("Mamu-B*017:01", "I") is not None
    assert res.resolve("Mamu-B*17", "I") == res.resolve("Mamu-B*017:01", "I")

    # Mutant MHC verification: real mhcseqs mutations pass; silent WT fallback is rejected!
    bag_c67s = res.resolve_bag("HLA-B*14:02 C67S mutant", "I")
    assert bag_c67s and bag_c67s[0][1][66] == "S"
    assert res.verify_mutant_resolved("HLA-B*14:02 C67S mutant", "I", bag_c67s) is True
    bag_wt = res.resolve_bag("HLA-B*14:02", "I")
    assert res.verify_mutant_resolved("HLA-B*14:02 C67S mutant", "I", bag_wt) is False
    # Alpha-chain Class II mutant also verified natively by mhcseqs
    bag_dra = res.resolve_bag("HLA-DRA*01:01 F54C mutant/DRB1*01:01", "II")
    assert res.verify_mutant_resolved("HLA-DRA*01:01 F54C mutant/DRB1*01:01", "II", bag_dra) is True


def test_unified_v12_wave10_bat_swine_mutants_and_runner_dirs(tmp_path: Path) -> None:
    from presto.data.build_wave10_holistic_hitlist import (
        build_wave10_q4_ms1_detect,
        build_wave10_yeast_continuous,
    )
    from presto.scripts.runplz_presto_v6 import resolve_training_shard_dirs

    # 1. Unified single-directory runner resolution (#219)
    uni = resolve_training_shard_dirs(unified_corpus_dir="2026-12-17_presto-v12-unified")
    assert uni["is_unified"] is True
    assert {uni["corpus"], uni["binding"], uni["quant_apc"], uni["wave10"], uni["wave11"]} == {
        "2026-12-17_presto-v12-unified"
    }
    legacy = resolve_training_shard_dirs()
    assert legacy["is_unified"] is False
    assert legacy["corpus"] != legacy["quant_apc"]

    # 2. v12 processing_assays schema + bat/swine mutants + holdout-species guard
    pa_df = pd.DataFrame(
        [
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "Ptal-N*01:01",
                "mhc_species": "Pteropus alecto",
                "peptide": "AAAFEGELL",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e6,
                "measurement_unit": "peak_area",
            },
            {
                "dataset_id": "wei_2021_swine_sla1_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_detection",
                "mhc_allele_set": "SLA-1*04:01 R156A mutant",
                "mhc_species": "Sus scrofa",
                "peptide": "AAAKLKVTF",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 92.0,
                "measurement_unit": "percent",
            },
            # Holdout species (Gallus gallus) must be excluded even if present
            {
                "dataset_id": "wei_2021_swine_sla1_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_detection",
                "mhc_allele_set": "SLA-1*04:01",
                "mhc_species": "Gallus gallus",
                "peptide": "GGGGGGGGG",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 80.0,
                "measurement_unit": "percent",
            },
            {
                "dataset_id": "proteometools_ms1",
                "eligibility_status": "admitted",
                "measurement_kind": "synthetic_ms1_response",
                "mhc_allele_set": "",
                "mhc_species": "",
                "peptide": "SIINFEKLA",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e8,
                "measurement_unit": "intensity",
            },
        ]
    )
    mhc_cache: dict[str, Any] = {}
    y_rec = build_wave10_yeast_continuous(
        tmp_path / "yeast.parquet",
        pa_df,
        is_protected=lambda _p: False,
        prot_meta={"test_accessed": False},
        mhc_cache=mhc_cache,
    )
    assert y_rec["stats"]["skipped_holdout_species"] == 1
    assert y_rec["n_rows"] == 2
    y_obs = read_observations_parquet(tmp_path / "yeast.parquet")
    assert {o.source for o in y_obs} == {"wang_2024_bat_mhci_rpld", "wei_2021_swine_sla1_rpld"}

    ms1_rec = build_wave10_q4_ms1_detect(
        tmp_path / "ms1.parquet",
        pa_df,
        is_protected=lambda _p: False,
        prot_meta={"test_accessed": False},
    )
    assert ms1_rec["n_rows"] == 1
    ms1_obs = read_observations_parquet(tmp_path / "ms1.parquet")
    assert ms1_obs[0].context.ms_assay.get("acquisition_scheme") == "dda"


def test_presto_221_myotis_arm_separation_and_gene_specific_kir2d(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Verify pirl-unc/presto#221: distinct RPLD arms, gene-specific KIR2D, explicit exclusions."""
    from types import SimpleNamespace

    import pytest

    from presto.data.build_wave10_holistic_hitlist import (
        build_wave10_q5_nk_receptors,
        build_wave10_yeast_continuous,
    )
    from presto.data.ectodomain import resolve_receptor
    from presto.data.modular import MHCInput

    # 1. Generic "kir" must NEVER silently map to KIR3DS1
    with pytest.raises(ValueError, match="Unknown or unresolved receptor alias"):
        resolve_receptor("kir")

    # 2. Repeated peptide across WT + deletion arm & across two distinct resolved arms
    #    Pre-populate mhc_cache with a synthetic WT MyotisLucifugus-B*67:01 groove so we test
    #    both WT retention and deletion-arm exclusion independent of installed mhcseqs version.
    myo_mhc = (MHCInput(groove1="A" * 95, groove2="G" * 93, mhc_class="I"),)
    ptal_mhc = (MHCInput(groove1="C" * 93, groove2="D" * 93, mhc_class="I"),)
    mhc_cache: dict[str, Any] = {
        "MyotisLucifugus-B*67:01": myo_mhc,
        "Ptal-N*01:01": ptal_mhc,
    }
    rpld_df = pd.DataFrame(
        [
            # Same peptide "SHAREDPEP" in WT arm and ΔMQQPW deletion arm (same allele string!)
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "MyotisLucifugus-B*67:01",
                "mhc_species": "Myotis lucifugus",
                "b2m_species": "Myotis lucifugus",
                "arm_id": "mylu_b67_01_wt",
                "perturbation_mode": "none",
                "peptide": "AAAFEGELL",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e7,
                "measurement_unit": "peak_area",
            },
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "MyotisLucifugus-B*67:01",
                "mhc_species": "Myotis lucifugus",
                "b2m_species": "Myotis lucifugus",
                "arm_id": "mylu_b67_01_wt",
                "perturbation_mode": "none",
                "peptide": "AAAKLKVTF",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e5,
                "measurement_unit": "peak_area",
            },
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "MyotisLucifugus-B*67:01",
                "mhc_species": "Myotis lucifugus",
                "b2m_species": "Myotis lucifugus",
                "arm_id": "mylu_b67_01_dmqqpw",
                "perturbation_mode": "loss_of_function",
                "peptide": "AAAFEGELL",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e3,
                "measurement_unit": "peak_area",
            },
            # Two distinct WT arms sharing exact (dataset, allele, peptide) must stay separate!
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "Ptal-N*01:01",
                "mhc_species": "Pteropus alecto",
                "b2m_species": "Pteropus alecto",
                "arm_id": "ptal_arm_a",
                "perturbation_mode": "none",
                "peptide": "AAAFEGELL",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e7,
                "measurement_unit": "peak_area",
            },
            {
                "dataset_id": "wang_2024_bat_mhci_rpld",
                "eligibility_status": "admitted",
                "measurement_kind": "mhc_capture_intensity",
                "mhc_allele_set": "Ptal-N*01:01",
                "mhc_species": "Pteropus alecto",
                "b2m_species": "Pteropus alecto",
                "arm_id": "ptal_arm_b",
                "perturbation_mode": "none",
                "peptide": "AAAFEGELL",
                "value_status": "observed",
                "display_enrichment_score": None,
                "measurement_value": 1e4,
                "measurement_unit": "peak_area",
            },
        ]
    )
    r_rec = build_wave10_yeast_continuous(
        tmp_path / "bat_arms.parquet",
        rpld_df,
        is_protected=lambda _p: False,
        prot_meta={"test_accessed": False},
        mhc_cache=mhc_cache,
    )
    assert (
        r_rec["stats"]["skipped_unresolved_construct:wang_2024_bat_mhci_rpld:mylu_b67_01_dmqqpw"]
        == 1
    )
    assert r_rec["stats"]["skipped_unresolved_construct_total"] == 1
    bat_obs = read_observations_parquet(tmp_path / "bat_arms.parquet")
    # AAAFEGELL on Myotis only from WT arm (never merged with dmqqpw); Ptal arm_a/b stay distinct
    myo_shared = [
        o
        for o in bat_obs
        if o.peptide == "AAAFEGELL" and o.provenance.get("b2m_species") == "Myotis lucifugus"
    ]
    assert len(myo_shared) == 1
    assert myo_shared[0].provenance["arm_id"] == "mylu_b67_01_wt"
    ptal_rep = [
        o
        for o in bat_obs
        if o.peptide == "AAAFEGELL" and o.provenance.get("b2m_species") == "Pteropus alecto"
    ]
    assert len(ptal_rep) == 2
    assert {o.provenance["arm_id"] for o in ptal_rep} == {"ptal_arm_a", "ptal_arm_b"}

    # 3. Gene-specific human KIR2DL2 / KIR2DL3 / KIR2DS2 + verified point mutant vs ambiguous labels
    import mhcseqs

    fake_seqs = {
        "KIR2DL2": ("P43627", "M" * 43 + "K" + "A" * 160),
        "KIR2DL3": ("P43628", "M" * 43 + "K" + "C" * 160),
        "KIR2DS2": ("P43631", "M" * 43 + "K" + "D" * 160),
    }

    def _fake_lookup_coreceptor(gene: str, species: str | None = None) -> Any:
        if gene in fake_seqs:
            acc, seq = fake_seqs[gene]
            return SimpleNamespace(
                ectodomain_sequence=seq,
                sequence=seq,
                uniprot_accession=acc,
                species="Homo sapiens",
            )
        return None

    monkeypatch.setattr(mhcseqs, "lookup_coreceptor", _fake_lookup_coreceptor)
    r_2dl2 = resolve_receptor("kir2dl2")
    r_2dl3 = resolve_receptor("kir2dl3")
    r_2ds2 = resolve_receptor("kir2ds2")
    assert r_2dl2.name == "human_KIR2DL2" and r_2dl2.chain1 != r_2dl3.chain1
    assert r_2ds2.name == "human_KIR2DS2" and r_2ds2.chain1 != r_2dl2.chain1
    r_k44a = resolve_receptor("kir2dl2_k44a")
    assert r_k44a.name == "human_KIR2DL2_K44A"
    assert r_k44a.chain1 is not None and r_k44a.chain1[43] == "A"
    # Mismatched reference residue at position 44 must fail cleanly
    with pytest.raises(ValueError, match="mismatch|expected|residue|44"):
        resolve_receptor("kir2dl2_r44a")

    hlac_mhc = (MHCInput(groove1="E" * 90, groove2="F" * 90, mhc_class="I"),)
    kir_df = pd.DataFrame(
        [
            # Unambiguous WT KIR2DL2
            {
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "KIR2DL2",
                "mhc_allele_set": "HLA-C*12:02",
                "peptide": "ILKEPVHGAY",
                "measurement_value": 12.5,
            },
            # Unambiguous WT KIR2DS2
            {
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "KIR2DS2",
                "mhc_allele_set": "HLA-C*12:02",
                "peptide": "ILKEPVHGAY",
                "measurement_value": 4.2,
            },
            # Unambiguous KIR2DL2_K44A verified receptor point mutant
            {
                "dataset_id": "sim_2021_kir2dl2_3_hlac",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "KIR2DL2_K44A",
                "mhc_allele_set": "HLA-C*03:04",
                "peptide": "GAVDPLLAL",
                "measurement_value": 0.12,
            },
            # Multi-receptor NK observation -> skipped_ambiguous_multi_receptor
            {
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "2DL2+2DS2+2DL3-",
                "mhc_allele_set": "HLA-C*12:02",
                "peptide": "ILKEPVHGAY",
                "measurement_value": 33.0,
            },
            # Conflicting KIR3DL3 label (pirl-unc/hitlist#1264) -> skipped separately
            {
                "dataset_id": "murakoshi_2025_kir2dl2_hlac12",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "KIR3DL3",
                "mhc_allele_set": "HLA-C*12:02",
                "peptide": "ILKEPVHGAY",
                "measurement_value": 1.0,
            },
            # Generic ambiguous KIR with empty target -> skipped separately
            {
                "dataset_id": "sim_2021_kir2dl2_3_hlac",
                "eligibility_status": "admitted",
                "effector_receptor_family": "kir",
                "perturbation_target": "",
                "mhc_allele_set": "HLA-C*03:04",
                "peptide": "GAVDPLLAL",
                "measurement_value": 0.9,
            },
        ]
    )
    nk_rec = build_wave10_q5_nk_receptors(
        tmp_path / "kir_nk.parquet",
        kir_df,
        is_protected=lambda _p: False,
        prot_meta={"test_accessed": False},
        mhc_cache={"HLA-C*12:02": hlac_mhc, "HLA-C*03:04": hlac_mhc},
    )
    assert nk_rec["stats"]["skipped_ambiguous_multi_receptor"] == 1
    assert nk_rec["stats"]["skipped_conflicting_receptor_label_kir3dl3"] == 1
    assert nk_rec["stats"]["skipped_ambiguous_generic_kir"] == 1
    nk_obs = read_observations_parquet(tmp_path / "kir_nk.parquet")
    assert {o.endpoint for o in nk_obs} == {
        "pmhc_quantity:nk_kir2dl2",
        "pmhc_quantity:nk_kir2ds2",
        "pmhc_quantity:nk_kir2dl2_k44a",
    }
