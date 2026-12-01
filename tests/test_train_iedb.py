"""Tests for IEDB training utilities."""

import argparse
import csv
import json
import random
from pathlib import Path

import pytest
import torch

import presto.legacy.scripts.train_iedb as train_iedb_module
from presto.data import PrestoDataset
from presto.data.collate import PrestoBatch
from presto.data.cross_source_dedup import UnifiedRecord
from presto.data.mhc_index import AUGMENTED_INDEX_FIELDS
from presto.data.mhc_sequence_resolver import ExactMHCInput
from presto.data.loaders import (
    BindingRecord,
    ElutionRecord,
    KineticsRecord,
    MIN_MHC_CHAIN_LENGTH,
    ProcessingRecord,
    StabilityRecord,
    TCellRecord,
)
from presto.legacy.scripts.train_iedb import (
    _PROP_CHARGED_NEG,
    _PROP_CHARGED_POS,
    _PROP_HYDROPHOBIC,
    _PROP_POLAR,
    _audit_mhc_sequence_coverage,
    _collect_unique_alleles,
    _effective_mhc_augmentation_sample_limit,
    _exclude_sparse_record_targets,
    _filter_records_to_resolved_mhc,
    _force_opposite_anchors,
    _generate_mhc_only_samples,
    _opposite_residues,
    _resolve_run_args,
    _resolve_synthetic_negative_ratios,
    _scramble_peptide_with_anchor_changes,
    _write_mhc_sequence_coverage_report,
    audit_loaded_mhc_sequence_quality,
    _evaluate_pmhc_information_flow,
    _merge_records_with_limit,
    augment_binding_records_with_synthetic_negatives,
    bootstrap_missing_modalities_for_canary,
    cascade_binding_negatives_to_downstream,
    augment_elution_records_with_synthetic_negatives,
    augment_processing_records_with_synthetic_negatives,
    find_iedb_export_file,
    load_binding_records_for_alleles_from_merged_tsv,
    load_iedb_binding_and_elution_records,
    load_probe_allele_binding_bootstrap_from_merged_tsv,
    load_records_from_merged_tsv,
    load_iedb_tcell_records,
    resolve_mhc_sequences_from_index,
    run,
)


def test_synthetic_negative_ratios_keep_legacy_defaults_but_allow_independent_overrides():
    assert _resolve_synthetic_negative_ratios(1.0) == (1.0, 0.5, 0.5, 0.5)
    assert _resolve_synthetic_negative_ratios(
        0.0,
        elution_ratio=1.0,
        cascade_elution_ratio=0.0,
        cascade_tcell_ratio=0.0,
    ) == (0.0, 1.0, 0.0, 0.0)
    assert _resolve_synthetic_negative_ratios(-1.0, elution_ratio=-2.0) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_exclude_sparse_record_targets_preserves_supported_values_and_drops_empty_rows():
    kinetics = [
        KineticsRecord("SIINFEKL", "HLA-A*02:01", kon=1.5, koff=0.02),
        KineticsRecord("GILGFVFTL", "HLA-A*02:01", koff=0.03),
    ]
    stability = [
        StabilityRecord("SIINFEKL", "HLA-A*02:01", t_half=2.0, tm=55.0),
        StabilityRecord("GILGFVFTL", "HLA-A*02:01", tm=60.0),
    ]

    kept_kinetics, kept_stability, removed = _exclude_sparse_record_targets(
        kinetics,
        stability,
        ["koff", "tm"],
    )

    assert len(kept_kinetics) == 1
    assert kept_kinetics[0].kon == 1.5
    assert kept_kinetics[0].koff is None
    assert len(kept_stability) == 1
    assert kept_stability[0].t_half == 2.0
    assert kept_stability[0].tm is None
    assert removed == {"koff": 2, "tm": 2}


def test_exclude_sparse_record_targets_rejects_unknown_names():
    with pytest.raises(ValueError, match="only supports sparse quantitative targets"):
        _exclude_sparse_record_targets([], [], ["elution"])


def test_downstream_cascade_does_not_create_a_synthetic_only_task():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50_000.0,
            source="synthetic_negative_peptide_scramble",
        )
    ]

    elution, tcell, stats = cascade_binding_negatives_to_downstream(
        binding_records=binding,
        elution_records=[],
        tcell_records=[],
        elution_ratio=1.0,
        tcell_ratio=1.0,
        seed=7,
    )

    assert elution == []
    assert tcell == []
    assert stats == {"elution_added": 0, "tcell_added": 0}


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class _PeptideOnlyFlowModel(torch.nn.Module):
    def forward(
        self,
        pep_tok,
        mhc_a_tok,
        mhc_b_tok,
        mhc_class=None,
        species=None,
        flank_n_tok=None,
        flank_c_tok=None,
        tcell_context=None,
    ):
        pep_signal = pep_tok.float().sum(dim=1)
        binding = pep_signal
        return {
            "binding_logit": binding,
            "binding_prob": torch.sigmoid(binding),
            "presentation_logit": (0.5 * binding).unsqueeze(-1),
            "presentation_prob": torch.sigmoid(0.5 * binding).unsqueeze(-1),
            "processing_logit": (0.1 * binding).unsqueeze(-1),
            "assays": {"KD_nM": (3.0 - 0.05 * binding).unsqueeze(-1)},
        }


class _InteractionFlowModel(torch.nn.Module):
    def forward(
        self,
        pep_tok,
        mhc_a_tok,
        mhc_b_tok,
        mhc_class=None,
        species=None,
        flank_n_tok=None,
        flank_c_tok=None,
        tcell_context=None,
    ):
        pep_signal = pep_tok.float().sum(dim=1)
        mhc_signal = mhc_a_tok.float().sum(dim=1) + mhc_b_tok.float().sum(dim=1)
        binding = 0.05 * pep_signal * mhc_signal
        return {
            "binding_logit": binding,
            "binding_prob": torch.sigmoid(binding),
            "presentation_logit": (0.25 * binding).unsqueeze(-1),
            "presentation_prob": torch.sigmoid(0.25 * binding).unsqueeze(-1),
            "processing_logit": (0.1 * pep_signal).unsqueeze(-1),
            "assays": {"KD_nM": (4.0 - 0.1 * binding).unsqueeze(-1)},
        }


def _make_flow_probe_batch() -> PrestoBatch:
    return PrestoBatch(
        pep_tok=torch.tensor(
            [
                [1, 2, 0],
                [3, 1, 0],
                [2, 2, 0],
                [4, 1, 0],
            ],
            dtype=torch.long,
        ),
        mhc_a_tok=torch.tensor(
            [
                [2, 2, 0],
                [1, 1, 0],
                [3, 3, 0],
                [1, 2, 0],
            ],
            dtype=torch.long,
        ),
        mhc_b_tok=torch.tensor(
            [
                [1, 0],
                [2, 0],
                [3, 0],
                [4, 0],
            ],
            dtype=torch.long,
        ),
        mhc_class=["I", "I", "I", "I"],
        processing_species=["human", "human", "human", "human"],
    )


def test_resolve_run_args_canary_profile_applies_fast_caps():
    args = argparse.Namespace(profile="canary", config=None)
    resolved = _resolve_run_args(args)
    assert resolved.profile == "canary"
    assert resolved.epochs == 1
    assert resolved.max_binding == 512
    assert resolved.max_elution == 512
    assert resolved.max_tcell == 512
    assert resolved.max_vdjdb == 256
    assert resolved.cap_sampling == "reservoir"
    assert resolved.supervised_loss_aggregation == "task_mean"
    assert resolved.binding_contrastive_weight == pytest.approx(1.0)
    assert resolved.binding_contrastive_target_gap_cap == pytest.approx(2.0)
    assert resolved.probe_family_bootstrap_records == 256
    assert resolved.probe_family_bootstrap_peptides == 128
    assert resolved.track_pmhc_flow is True
    assert resolved.pmhc_flow_batches == 2
    assert resolved.pmhc_flow_max_samples == 512


def test_load_probe_allele_binding_bootstrap_from_merged_tsv_selects_multi_allele_probe_families(
    tmp_path: Path,
):
    merged_tsv = tmp_path / "merged.tsv"
    fieldnames = [
        "peptide",
        "mhc_allele",
        "mhc_class",
        "source",
        "record_type",
        "value",
        "value_type",
        "qualifier",
        "response",
        "assay_type",
        "assay_method",
        "apc_name",
        "effector_culture_condition",
        "apc_culture_condition",
        "in_vitro_process_type",
        "in_vitro_responder_cell",
        "in_vitro_stimulator_cell",
        "cdr3_alpha",
        "cdr3_beta",
        "trav",
        "trbv",
        "species",
        "antigen_species",
    ]
    rows = [
        {
            "peptide": "SIINFEKL",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "50",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "SIINFEKL",
            "mhc_allele": "HLA-A*24:02",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "5000",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "80",
            "value_type": "dissociation constant kd (~ic50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*24:02",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "8000",
            "value_type": "dissociation constant kd (~ic50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "100",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
    ]
    with merged_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            full = {key: "" for key in fieldnames}
            full.update(row)
            writer.writerow(full)

    records, stats = load_probe_allele_binding_bootstrap_from_merged_tsv(
        merged_tsv,
        probe_alleles=["HLA-A*02:01", "HLA-A*24:02"],
        max_records=4,
        max_peptides=2,
        max_rows_per_peptide=2,
        sampling_seed=7,
    )

    assert stats["eligible_peptides"] == 2
    assert stats["selected_peptides"] == 2
    assert stats["records_added"] == 4
    assert {record.peptide for record in records} == {"SIINFEKL", "GILGFVFTL"}
    assert {record.mhc_allele for record in records} == {"HLA-A*02:01", "HLA-A*24:02"}


def test_load_binding_records_for_alleles_from_merged_tsv_filters_quantitative_subset(
    tmp_path: Path,
):
    merged_tsv = tmp_path / "merged.tsv"
    fieldnames = [
        "peptide",
        "mhc_allele",
        "mhc_class",
        "source",
        "record_type",
        "value",
        "value_type",
        "qualifier",
        "response",
        "assay_type",
        "assay_method",
        "apc_name",
        "effector_culture_condition",
        "apc_culture_condition",
        "in_vitro_process_type",
        "in_vitro_responder_cell",
        "in_vitro_stimulator_cell",
        "cdr3_alpha",
        "cdr3_beta",
        "trav",
        "trbv",
        "species",
        "antigen_species",
    ]
    rows = [
        {
            "peptide": "SLLQHLIGL",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "45",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "SLLQHLIGL",
            "mhc_allele": "HLA-A*24:02",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "5000",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "GLCTLVAML",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "90",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "GLCTLVAML",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "2",
            "value_type": "half life",
            "qualifier": "0",
            "species": "human",
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-B*07:02",
            "mhc_class": "I",
            "source": "iedb",
            "record_type": "binding",
            "value": "75",
            "value_type": "half maximal inhibitory concentration (IC50)",
            "qualifier": "0",
            "species": "human",
        },
    ]
    with merged_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            full = {key: "" for key in fieldnames}
            full.update(row)
            writer.writerow(full)

    records, stats = load_binding_records_for_alleles_from_merged_tsv(
        merged_tsv,
        alleles=["HLA-A*02:01", "HLA-A*24:02"],
    )

    assert len(records) == 3
    assert {record.mhc_allele for record in records} == {"HLA-A*02:01", "HLA-A*24:02"}
    assert stats["rows_by_allele"] == {"HLA-A*02:01": 2, "HLA-A*24:02": 1}
    assert stats["unique_peptides_by_allele"] == {"HLA-A*02:01": 2, "HLA-A*24:02": 1}
    assert stats["shared_peptides"] == 1
    assert stats["shared_rows"] == 2


def test_scramble_peptide_with_anchor_changes_changes_p1_p2_and_last():
    peptide = "SLLQHLIGL"
    scrambled = _scramble_peptide_with_anchor_changes(random.Random(7), peptide)

    assert len(scrambled) == len(peptide)
    assert scrambled != peptide
    assert scrambled[0] != peptide[0]
    assert scrambled[1] != peptide[1]
    assert scrambled[-1] != peptide[-1]


def test_scramble_peptide_with_anchor_opposite_forces_charged_anchors():
    """With anchor_opposite=True, P2 and PΩ must be biophysically opposite."""
    peptide = "SLLQHLIGL"  # L at P2 (hydrophobic), L at PΩ (hydrophobic)
    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG

    for seed in range(20):
        scrambled = _scramble_peptide_with_anchor_changes(
            random.Random(seed),
            peptide,
            anchor_opposite=True,
        )
        assert len(scrambled) == len(peptide)
        assert scrambled != peptide
        assert scrambled[1] in charged, f"P2={scrambled[1]} not in charged (seed={seed})"
        assert scrambled[-1] in charged, f"PΩ={scrambled[-1]} not in charged (seed={seed})"


def test_scramble_peptide_anchor_opposite_false_does_not_force_charged():
    """Without anchor_opposite, P2/PΩ can be any non-original residue."""
    peptide = "SLLQHLIGL"
    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    any_non_charged = False
    for seed in range(50):
        scrambled = _scramble_peptide_with_anchor_changes(
            random.Random(seed),
            peptide,
            anchor_opposite=False,
        )
        if scrambled[1] not in charged or scrambled[-1] not in charged:
            any_non_charged = True
            break
    assert any_non_charged, "Expected at least one non-charged P2/PΩ without anchor_opposite"


def test_opposite_residues_all_standard_aas():
    """Every standard AA maps to a non-empty opposite pool disjoint from its group."""
    all_aas = set("ACDEFGHIKLMNPQRSTVWY")
    for aa in all_aas:
        opp = _opposite_residues(aa)
        assert len(opp) > 0, f"Empty opposite pool for {aa}"
        # Determine which group aa belongs to
        if aa in _PROP_HYDROPHOBIC:
            assert opp.isdisjoint(_PROP_HYDROPHOBIC), f"{aa} opposite overlaps hydrophobic"
        elif aa in _PROP_POLAR:
            assert opp.isdisjoint(_PROP_POLAR), f"{aa} opposite overlaps polar"
        elif aa in _PROP_CHARGED_POS:
            assert opp.isdisjoint(_PROP_CHARGED_POS), f"{aa} opposite overlaps charged+"
        elif aa in _PROP_CHARGED_NEG:
            assert opp.isdisjoint(_PROP_CHARGED_NEG), f"{aa} opposite overlaps charged-"


def test_opposite_residues_specific_mappings():
    """Verify specific property group mappings."""
    charged_all = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    # Hydrophobic -> all charged
    for aa in "AILMFWVP":
        assert _opposite_residues(aa) == charged_all
    # Polar -> all charged
    for aa in "STNQCYG":
        assert _opposite_residues(aa) == charged_all
    # Charged+ -> charged-
    for aa in "RKH":
        assert _opposite_residues(aa) == _PROP_CHARGED_NEG
    # Charged- -> charged+
    for aa in "DE":
        assert _opposite_residues(aa) == _PROP_CHARGED_POS


def test_force_opposite_anchors_mutates_p2_and_pomega():
    """_force_opposite_anchors sets P2 and PΩ to opposite-property residues."""
    rng = random.Random(42)
    original = "SLLQHLIGL"
    chars = list("AAAAAAAAA")
    _force_opposite_anchors(rng, chars, original)
    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    assert chars[1] in charged  # L at P2 is hydrophobic -> charged
    assert chars[-1] in charged  # L at PΩ is hydrophobic -> charged


def test_resolve_run_args_profile_does_not_override_explicit_cli_destinations():
    args = argparse.Namespace(
        profile="canary",
        config=None,
        cap_sampling="head",
        _explicit_cli_dests={"cap_sampling"},
    )
    resolved = _resolve_run_args(args)
    assert resolved.cap_sampling == "head"


def test_collect_unique_alleles_includes_default_dra_for_drb_inputs():
    alleles = _collect_unique_alleles(
        binding_records=[],
        kinetics_records=[],
        stability_records=[],
        processing_records=[],
        elution_records=[],
        tcell_records=[
            TCellRecord(
                peptide="AGFKGEQGPKGEPG",
                mhc_allele="HLA-DRB1*01:01",
                response=1.0,
                mhc_class="II",
                species="human",
                source="iedb",
            )
        ],
        vdjdb_records=[],
    )
    assert "HLA-DRB1*01:01" in alleles
    assert "HLA-DRA*01:01" in alleles


def test_resolve_run_args_full_profile_filters_unresolved_mhc_by_default():
    args = argparse.Namespace(profile="full", config=None)
    resolved = _resolve_run_args(args)
    assert resolved.profile == "full"
    assert resolved.filter_unresolved_mhc is True
    assert resolved.strict_mhc_resolution is True


def test_resolve_run_args_diagnostic_profile_enables_richer_diagnostics():
    args = argparse.Namespace(profile="diagnostic", config=None)
    resolved = _resolve_run_args(args)
    assert resolved.profile == "diagnostic"
    assert resolved.track_probe_affinity is True
    assert resolved.track_pmhc_flow is True
    assert resolved.track_output_latent_stats is True
    assert resolved.pmhc_flow_batches == 8
    assert resolved.pmhc_flow_max_samples == 2048
    assert resolved.output_latent_stats_batches == 8
    assert resolved.output_latent_stats_max_samples == 2048
    assert resolved.filter_unresolved_mhc is True
    assert resolved.strict_mhc_resolution is True


def test_call_train_epoch_compat_forwards_scheduler(monkeypatch):
    seen = {}

    def _fake_train_epoch(model, train_loader, optimizer, device, scheduler=None, **kwargs):
        seen["scheduler"] = scheduler
        return 0.25, {"loss_binding": 0.1}

    scheduler = object()
    monkeypatch.setattr(train_iedb_module, "train_epoch", _fake_train_epoch)

    loss, metrics = train_iedb_module._call_train_epoch_compat(
        model=None,
        train_loader=[],
        optimizer=None,
        device="cpu",
        scheduler=scheduler,
        uncertainty_weighting=None,
        pcgrad=None,
    )

    assert loss == pytest.approx(0.25)
    assert metrics == {"loss_binding": 0.1}
    assert seen["scheduler"] is scheduler


def test_pmhc_information_flow_detects_peptide_dominant_behavior():
    metrics = _evaluate_pmhc_information_flow(
        model=_PeptideOnlyFlowModel(),
        val_loader=[_make_flow_probe_batch()],
        device="cpu",
        n_batches=1,
        max_samples=64,
        non_blocking_transfer=False,
    )
    assert metrics["pmhc_flow_samples"] == 4.0
    assert metrics["pmhc_flow_binding_logit_delta_mhc_abs"] < 1e-7
    assert metrics["pmhc_flow_binding_logit_delta_peptide_abs"] > 0.1
    assert metrics["pmhc_flow_status_code"] == 1.0


def test_pmhc_information_flow_detects_joint_interaction_signal():
    metrics = _evaluate_pmhc_information_flow(
        model=_InteractionFlowModel(),
        val_loader=[_make_flow_probe_batch()],
        device="cpu",
        n_batches=1,
        max_samples=64,
        non_blocking_transfer=False,
    )
    assert metrics["pmhc_flow_samples"] == 4.0
    assert metrics["pmhc_flow_binding_logit_delta_mhc_abs"] > 0.05
    assert metrics["pmhc_flow_binding_logit_delta_peptide_abs"] > 0.05
    assert metrics["pmhc_flow_binding_logit_interaction_abs"] > 0.01
    assert metrics["pmhc_flow_status_code"] in {2.0, 3.0}


def test_audit_loaded_mhc_sequence_quality_flags_noncanonical_x_nucleotide_and_short():
    quality = audit_loaded_mhc_sequence_quality(
        {
            "HLA-A*02:01": "A" * 181,
            "HLA-A*24:02": ("A" * 170) + "X",
            "HLA-B*07:02": ("A" * 110) + "J",
            "Mamu-A1*001:01": "ACG" * 366,
            "HLA-C*04:01": "C" * (MIN_MHC_CHAIN_LENGTH - 1),
        }
    )

    assert quality["total_sequences"] == 5
    assert quality["x_sequence_count"] == 1
    assert quality["x_residue_total"] == 1
    assert quality["noncanonical_count"] == 1
    assert quality["nucleotide_like_count"] == 1
    assert quality["short_count"] == 1
    assert any(example[0] == "HLA-B*07:02" for example in quality["noncanonical_examples"])
    assert any(example[0] == "Mamu-A1*001:01" for example in quality["nucleotide_like_examples"])
    assert any(example[0] == "HLA-C*04:01" for example in quality["short_examples"])


def test_audit_loaded_mhc_sequence_quality_accepts_groove_length_fragments():
    quality = audit_loaded_mhc_sequence_quality(
        {
            "HLA-A*02:01": "A" * MIN_MHC_CHAIN_LENGTH,
            "HLA-A*24:02": "C" * (MIN_MHC_CHAIN_LENGTH + 12),
        }
    )

    assert quality["noncanonical_count"] == 0
    assert quality["nucleotide_like_count"] == 0
    assert quality["short_count"] == 0


def test_generate_mhc_only_samples_filters_short_and_nucleotide_like_sequences(tmp_path):
    index_csv = tmp_path / "mhc_index.csv"
    groove_half_1 = "A" * 90
    groove_half_2 = "C" * 90
    with index_csv.open("w", newline="", encoding="utf-8") as f:
        writer = train_iedb_module.csv.DictWriter(f, fieldnames=AUGMENTED_INDEX_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "allele_raw": "HLA-A*02:01",
                "normalized": "HLA-A*02:01",
                "gene": "A",
                "mhc_class": "I",
                "species": "human",
                "source": "imgt",
                "seq_len": "181",
                "sequence": "A" * 181,
                "mature_start": "",
                "groove_half_1": groove_half_1,
                "groove_half_2": groove_half_2,
                "groove_status": "ok",
                "is_null": "False",
                "is_questionable": "False",
                "is_pseudogene": "False",
                "is_functional": "True",
            }
        )
        writer.writerow(
            {
                "allele_raw": "Mamu-A1*001:01",
                "normalized": "Mamu-A1*001:01",
                "gene": "A1",
                "mhc_class": "I",
                "species": "Macaca mulatta",
                "source": "ipd_mhc",
                "seq_len": "1098",
                "sequence": "ACG" * 366,
                "mature_start": "",
                "groove_half_1": "",
                "groove_half_2": "",
                "groove_status": "",
                "is_null": "False",
                "is_questionable": "False",
                "is_pseudogene": "False",
                "is_functional": "True",
            }
        )
        writer.writerow(
            {
                "allele_raw": "HLA-DRB1*01:01",
                "normalized": "HLA-DRB1*01:01",
                "gene": "DRB1",
                "mhc_class": "II",
                "species": "human",
                "source": "imgt",
                "seq_len": "69",
                "sequence": "A" * 69,
                "mature_start": "",
                "groove_half_1": "",
                "groove_half_2": "",
                "groove_status": "",
                "is_null": "False",
                "is_questionable": "False",
                "is_pseudogene": "False",
                "is_functional": "True",
            }
        )

    samples = _generate_mhc_only_samples(str(index_csv), max_samples=10, seed=13)

    assert len(samples) == 1
    assert samples[0].primary_allele == "HLA-A*02:01"
    assert samples[0].mhc_a == groove_half_1
    assert samples[0].mhc_b == groove_half_2
    assert samples[0].sample_source == "mhc_augmentation"


def test_generate_mhc_only_samples_defaults_to_mhcseqs_catalog(monkeypatch):
    record = ExactMHCInput(
        allele="HLA-A*02:01",
        sequence="A" * 181,
        groove1="C" * 90,
        groove2="D" * 93,
        mhc_class="I",
        chain="alpha",
        source="mhcseqs",
    )
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.load_mhcseqs_catalog_inputs",
        lambda: {record.allele: record},
    )

    samples = _generate_mhc_only_samples(index_csv=None, max_samples=10, seed=13)

    assert len(samples) == 1
    assert samples[0].primary_allele == "HLA-A*02:01"
    assert samples[0].mhc_a == "C" * 90
    assert samples[0].mhc_b == "D" * 93
    assert samples[0].sample_id == "mhc_aug:HLA-A*02:01"


def test_resolve_run_args_canary_keeps_explicit_caps():
    args = argparse.Namespace(profile="canary", config=None, max_binding=33, epochs=2)
    resolved = _resolve_run_args(args)
    assert resolved.epochs == 2
    assert resolved.max_binding == 33
    assert resolved.max_tcell == 512


def test_resolve_run_args_prefers_train_unified_config(tmp_path):
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        "train:\n"
        "  unified:\n"
        "    epochs: 3\n"
        "    max_binding: 777\n"
        "  iedb:\n"
        "    epochs: 9\n"
        "    max_binding: 42\n",
        encoding="utf-8",
    )
    args = argparse.Namespace(config=str(cfg), profile="full")
    resolved = _resolve_run_args(args)
    assert resolved.epochs == 3
    assert resolved.max_binding == 777


def test_resolve_run_args_falls_back_to_train_iedb_config(tmp_path):
    cfg = tmp_path / "train.yaml"
    cfg.write_text(
        "train:\n  iedb:\n    epochs: 6\n    max_binding: 123\n",
        encoding="utf-8",
    )
    args = argparse.Namespace(config=str(cfg), profile="full")
    resolved = _resolve_run_args(args)
    assert resolved.epochs == 6
    assert resolved.max_binding == 123


def test_resolve_run_args_merges_all_data_integrity_options_from_config(tmp_path):
    cfg = tmp_path / "train.json"
    cfg.write_text(
        json.dumps(
            {
                "train": {
                    "unified": {
                        "data_seed": 91,
                        "exclude_target": ["kon", "tm"],
                        "synthetic_elution_negative_ratio": 0.75,
                        "synthetic_cascade_elution_negative_ratio": 0.0,
                        "synthetic_cascade_tcell_negative_ratio": 0.25,
                        "require_split_target": ["KD_nM", "elution"],
                        "require_all_active_target_support": True,
                        "require_binary_balance_target": ["elution"],
                        "require_all_active_binary_balance": True,
                        "min_split_target_support": 3,
                        "require_traceable_lineage": True,
                        "forbid_fake_null_sequences": True,
                        "expected_split_support_sha256": "a" * 64,
                        "data_preflight_only": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    resolved = _resolve_run_args(argparse.Namespace(config=str(cfg), profile="full"))

    assert resolved.data_seed == 91
    assert resolved.exclude_target == ["kon", "tm"]
    assert resolved.synthetic_elution_negative_ratio == 0.75
    assert resolved.synthetic_cascade_elution_negative_ratio == 0.0
    assert resolved.synthetic_cascade_tcell_negative_ratio == 0.25
    assert resolved.require_split_target == ["KD_nM", "elution"]
    assert resolved.require_all_active_target_support is True
    assert resolved.require_binary_balance_target == ["elution"]
    assert resolved.require_all_active_binary_balance is True
    assert resolved.min_split_target_support == 3
    assert resolved.require_traceable_lineage is True
    assert resolved.forbid_fake_null_sequences is True
    assert resolved.expected_split_support_sha256 == "a" * 64
    assert resolved.data_preflight_only is True


def test_canary_bootstrap_backfills_missing_modalities():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
        )
    ]
    kinetics, stability, processing, stats = bootstrap_missing_modalities_for_canary(
        binding_records=binding,
        kinetics_records=[],
        stability_records=[],
        processing_records=[],
        seed=13,
        max_per_modality=4,
    )
    assert len(kinetics) == 4
    assert len(stability) == 4
    assert len(processing) == 4
    assert stats == {"kinetics": 4, "stability": 4, "processing": 4}
    assert all(rec.source == "canary_bootstrap" for rec in kinetics)
    assert all(rec.source == "canary_bootstrap" for rec in stability)
    assert all(rec.source == "canary_bootstrap" for rec in processing)


def test_canary_bootstrap_keeps_existing_modalities():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
        )
    ]
    existing_processing = [
        ProcessingRecord(
            peptide="SIINFEKL",
            flank_n="AAAAAAAAAA",
            flank_c="CCCCCCCCCC",
            label=1.0,
            mhc_allele="HLA-A*02:01",
            mhc_class="I",
            source="iedb",
        )
    ]
    _, _, processing, stats = bootstrap_missing_modalities_for_canary(
        binding_records=binding,
        kinetics_records=[],
        stability_records=[],
        processing_records=existing_processing,
        seed=7,
        max_per_modality=3,
    )
    assert len(processing) == 1
    assert processing[0].source == "iedb"
    assert stats["processing"] == 0


def test_find_iedb_export_file_prefers_keyword_match_and_size(tmp_path):
    root = tmp_path / "iedb"
    _write_text(root / "other.csv", "a,b\n1,2\n")
    _write_text(root / "sub" / "tcell_small.tsv", "x\ty\n1\t2\n")
    largest = root / "nested" / "tcell_full_v3.csv"
    _write_text(largest, "h1,h2\n" + ("1,2\n" * 40))

    selected = find_iedb_export_file(root, keywords=("tcell",))
    assert selected == largest


def test_find_iedb_export_file_requires_keywords_for_cedar_selection(tmp_path):
    root = tmp_path / "iedb"
    non_cedar = root / "mhc_ligand_full.csv"
    cedar = root / "cedar_mhc_ligand_full.csv"
    _write_text(non_cedar, "h1,h2\n" + ("1,2\n" * 100))
    _write_text(cedar, "h1,h2\n1,2\n")

    selected = find_iedb_export_file(
        root,
        keywords=("mhc", "ligand"),
        required_keywords=("cedar",),
    )
    assert selected == cedar


def test_find_iedb_export_file_required_keywords_missing_raises(tmp_path):
    root = tmp_path / "iedb"
    _write_text(root / "mhc_ligand_full.csv", "h1,h2\n1,2\n")

    with pytest.raises(FileNotFoundError, match="(?i)required keywords"):
        find_iedb_export_file(
            root,
            keywords=("mhc", "ligand"),
            required_keywords=("cedar",),
        )


def test_merge_records_with_limit_caps_total_across_groups():
    merged = _merge_records_with_limit(
        record_lists=[
            ["a1", "a2", "a3"],
            ["b1", "b2", "b3"],
        ],
        max_records=4,
        seed=7,
    )
    assert len(merged) == 4
    assert set(merged).issubset({"a1", "a2", "a3", "b1", "b2", "b3"})


def test_resolve_mhc_sequences_from_index_maps_input_alleles(tmp_path, monkeypatch):
    index_csv = tmp_path / "mhc_index.csv"
    index_csv.write_text(
        (
            "allele_raw,normalized,gene,mhc_class,species,source,seq_len,sequence\n"
            "HLA-A*02:01,HLA-A*02:01,A,I,human,imgt,4,AAAA\n"
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.resolve_exact_mhc_sequences",
        lambda alleles, index_csv, prefer_mhcseqs: (
            {"HLA-A*02:01": "AAAA"},
            {
                "total": 2,
                "resolved": 1,
                "resolved_mhcseqs": 1,
                "resolved_index": 0,
                "missing": 1,
            },
        ),
    )

    mapping, stats = resolve_mhc_sequences_from_index(
        index_csv=str(index_csv),
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
    )

    assert mapping["HLA-A*02:01"] == "AAAA"
    assert "HLA-B*07:02" not in mapping
    assert stats["resolved"] == 1
    assert stats["total"] == 2


def test_probe_specs_resolve_missing_alleles_from_mhcseqs_without_index(monkeypatch):
    calls = []

    valid_class1_groove = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
    )

    def _resolve(*, index_csv, alleles):
        calls.append((index_csv, tuple(alleles)))
        return (
            {"HLA-A*02:01": valid_class1_groove},
            {
                "total": 1,
                "resolved": 1,
                "resolved_mhcseqs": 1,
                "resolved_index": 0,
                "missing": 0,
            },
        )

    monkeypatch.setattr(train_iedb_module, "resolve_mhc_sequences_from_index", _resolve)

    specs = train_iedb_module._resolve_probe_specs(
        probe_peptide="SIINFEKL",
        probe_alleles=["HLA-A*02:01"],
        mhc_sequences={},
        index_csv=None,
        device="cpu",
    )

    assert calls == [(None, ("HLA-A*02:01",))]
    assert len(specs) == 1
    assert specs[0]["allele"] == "HLA-A*02:01"


def test_audit_mhc_sequence_coverage_reports_resolved_missing_and_species_buckets():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
            species="human",
            source="iedb",
        ),
        BindingRecord(
            peptide="GILGFVFTL",
            mhc_allele="HLA-A*99:99",
            value=5000.0,
            mhc_class="I",
            species="human",
            source="iedb",
        ),
    ]
    processing = [
        ProcessingRecord(
            peptide="SSYRRPVGI",
            flank_n="AAAAAAAAAA",
            flank_c="CCCCCCCCCC",
            label=1.0,
            mhc_allele="H2-K*b",
            mhc_class="I",
            species="mouse",
            source="iedb",
        )
    ]
    elution = [
        ElutionRecord(
            peptide="SSYRRPVGI",
            alleles=["H2-K*b", "H2-K*zzz"],
            source_alleles=("H2-K*b", "H2-K*zzz"),
            detected=True,
            mhc_class="I",
            species="mouse",
            source="iedb",
        )
    ]
    tcell = [
        TCellRecord(
            peptide="NLVPMVATV",
            mhc_allele="MAMU-A1*001",
            response=1.0,
            mhc_class="I",
            species="macaque",
            source="iedb",
        )
    ]
    mhc_sequences = {
        "HLA-A*02:01": "AAAA",
        "H2-K*b": "BBBB",
    }
    coverage = _audit_mhc_sequence_coverage(
        binding_records=binding,
        kinetics_records=[],
        stability_records=[],
        processing_records=processing,
        elution_records=elution,
        tcell_records=tcell,
        vdjdb_records=[],
        mhc_sequences=mhc_sequences,
    )

    overall = coverage["overall"]
    assert overall["rows_considered"] == 6
    assert overall["resolved_rows"] == 3
    assert overall["missing_rows"] == 3
    assert coverage["species_by_state"]["resolved"] == {
        "human": 1,
        "murine": 2,
        "nhp": 0,
        "other": 0,
        "unknown": 0,
    }
    assert coverage["species_by_state"]["missing"] == {
        "human": 1,
        "murine": 1,
        "nhp": 1,
        "other": 0,
        "unknown": 0,
    }
    assert coverage["by_modality"]["binding"]["resolved_rows"] == 1
    assert coverage["by_modality"]["binding"]["missing_rows"] == 1


def test_write_mhc_sequence_coverage_report_persists_json_and_csv(tmp_path):
    coverage = {
        "overall": {
            "rows_considered": 10,
            "resolved_rows": 7,
            "missing_rows": 3,
            "resolved_fraction": 0.7,
            "missing_fraction": 0.3,
        },
        "species_by_state": {
            "resolved": {"human": 5, "murine": 2, "nhp": 0, "other": 0},
            "missing": {"human": 1, "murine": 1, "nhp": 1, "other": 0},
        },
        "by_modality": {},
        "by_modality_species": {},
    }
    paths = _write_mhc_sequence_coverage_report(run_dir=tmp_path, coverage=coverage)
    json_path = paths["json"]
    csv_path = paths["csv"]
    assert json_path is not None and json_path.exists()
    assert csv_path is not None and csv_path.exists()
    assert '"rows_considered": 10' in json_path.read_text(encoding="utf-8")
    header = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert (
        header == "scope,modality,state,species,count,fraction_of_total_rows,fraction_within_scope"
    )


def test_filter_records_to_resolved_mhc_drops_unresolved_and_trims_elution_alleles():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
            source="iedb",
        ),
        BindingRecord(
            peptide="GILGFVFTL",
            mhc_allele="HLA-A*99:99",
            value=5000.0,
            mhc_class="I",
            source="iedb",
        ),
    ]
    elution = [
        ElutionRecord(
            peptide="SSYRRPVGI",
            alleles=["H2-K*b", "H2-K*zzz"],
            detected=True,
            mhc_class="I",
            species="mouse",
            source="iedb",
        )
    ]
    tcell = [
        TCellRecord(
            peptide="NLVPMVATV",
            mhc_allele="MAMU-A1*001",
            response=1.0,
            mhc_class="I",
            source="iedb",
        )
    ]
    mhc_sequences = {"HLA-A*02:01": "AAAA", "H2-K*b": "BBBB"}

    (
        binding_out,
        kinetics_out,
        stability_out,
        processing_out,
        elution_out,
        tcell_out,
        vdjdb_out,
        stats,
    ) = _filter_records_to_resolved_mhc(
        binding_records=binding,
        kinetics_records=[],
        stability_records=[],
        processing_records=[],
        elution_records=elution,
        tcell_records=tcell,
        vdjdb_records=[],
        mhc_sequences=mhc_sequences,
    )

    assert len(binding_out) == 1
    assert len(kinetics_out) == 0
    assert len(stability_out) == 0
    assert len(processing_out) == 0
    assert len(elution_out) == 1
    assert elution_out[0].alleles == ["H2-K*b"]
    assert elution_out[0].source_alleles == ("H2-K*b", "H2-K*zzz")
    valid_class1_groove = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
    )
    dataset = PrestoDataset(
        elution_records=elution_out,
        mhc_sequences={"H2-K*b": valid_class1_groove},
        strict_mhc_resolution=False,
    )
    assert dataset[0].source_mhc_alleles == ("H2-K*b", "H2-K*zzz")
    assert dataset[0].resolved_mhc_alleles == ("H2-K*b",)
    assert len(tcell_out) == 0
    assert len(vdjdb_out) == 0
    assert stats["binding_dropped"] == 1
    assert stats["elution_alleles_dropped"] == 1
    assert stats["elution_rows_dropped"] == 0
    assert stats["tcell_dropped"] == 1


def test_load_iedb_binding_and_elution_records_fallback_parser(monkeypatch, tmp_path):
    data_file = tmp_path / "mhc.csv"
    data_file.write_text("unused\n", encoding="utf-8")

    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_binding", lambda _: iter([]))
    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_elution", lambda _: iter([]))
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.parse_iedb_binding",
        lambda _: iter(
            [
                UnifiedRecord(
                    peptide="SIINFEKL",
                    mhc_allele="HLA-A*02:01",
                    mhc_class="I",
                    source="iedb",
                    record_type="binding",
                    value=50.0,
                    qualifier=0,
                    value_type="IC50",
                ),
                UnifiedRecord(
                    peptide="GILGFVFTL",
                    mhc_allele="HLA-B*07:02",
                    mhc_class="I",
                    source="iedb",
                    record_type="binding",
                    value=None,
                    qualifier=0,
                ),
            ]
        ),
    )

    binding, elution = load_iedb_binding_and_elution_records(
        data_file,
        max_binding=10,
        max_elution=10,
    )
    assert len(binding) == 1
    assert len(elution) == 1
    assert binding[0].mhc_allele == "HLA-A*02:01"
    assert elution[0].alleles == ["HLA-B*07:02"]


def test_load_iedb_binding_and_elution_records_zero_limit_means_unlimited(monkeypatch, tmp_path):
    data_file = tmp_path / "mhc.csv"
    data_file.write_text("unused\n", encoding="utf-8")

    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_binding", lambda _: iter([]))
    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_elution", lambda _: iter([]))
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.parse_iedb_binding",
        lambda _: iter(
            [
                UnifiedRecord(
                    peptide="SIINFEKL",
                    mhc_allele="HLA-A*02:01",
                    mhc_class="I",
                    source="iedb",
                    record_type="binding",
                    value=50.0,
                    qualifier=0,
                    value_type="IC50",
                ),
                UnifiedRecord(
                    peptide="GILGFVFTL",
                    mhc_allele="HLA-B*07:02",
                    mhc_class="I",
                    source="iedb",
                    record_type="binding",
                    value=None,
                    qualifier=0,
                ),
            ]
        ),
    )

    binding, elution = load_iedb_binding_and_elution_records(
        data_file,
        max_binding=0,
        max_elution=0,
    )
    assert len(binding) == 1
    assert len(elution) == 1


def test_load_iedb_tcell_records_fallback_parser(monkeypatch, tmp_path):
    data_file = tmp_path / "tcell.csv"
    data_file.write_text("unused\n", encoding="utf-8")

    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_tcell", lambda _: iter([]))
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.parse_iedb_tcell",
        lambda _: iter(
            [
                UnifiedRecord(
                    peptide="SIINFEKL",
                    mhc_allele="HLA-A*02:01",
                    mhc_class="I",
                    source="iedb",
                    record_type="tcell",
                    response="positive-high",
                ),
                UnifiedRecord(
                    peptide="GILGFVFTL",
                    mhc_allele="HLA-B*07:02",
                    mhc_class="I",
                    source="iedb",
                    record_type="tcell",
                    response="0",
                ),
                UnifiedRecord(
                    peptide="QLSPFPFDL",
                    mhc_allele="HLA-A*03:01",
                    mhc_class="I",
                    source="iedb",
                    record_type="tcell",
                    response="unknown",
                ),
            ]
        ),
    )

    records = load_iedb_tcell_records(data_file, max_tcell=10)
    assert len(records) == 2
    assert records[0].response == 1.0
    assert records[1].response == 0.0


def test_load_iedb_tcell_records_zero_limit_means_unlimited(monkeypatch, tmp_path):
    data_file = tmp_path / "tcell.csv"
    data_file.write_text("unused\n", encoding="utf-8")

    monkeypatch.setattr("presto.legacy.scripts.train_iedb.load_iedb_tcell", lambda _: iter([]))
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.parse_iedb_tcell",
        lambda _: iter(
            [
                UnifiedRecord(
                    peptide="SIINFEKL",
                    mhc_allele="HLA-A*02:01",
                    mhc_class="I",
                    source="iedb",
                    record_type="tcell",
                    response="positive",
                ),
                UnifiedRecord(
                    peptide="GILGFVFTL",
                    mhc_allele="HLA-B*07:02",
                    mhc_class="I",
                    source="iedb",
                    record_type="tcell",
                    response="negative",
                ),
            ]
        ),
    )

    records = load_iedb_tcell_records(data_file, max_tcell=0)
    assert len(records) == 2


def test_load_records_from_merged_tsv_maps_assays_and_tcell_context(tmp_path):
    merged = tmp_path / "merged_deduped.tsv"
    merged.write_text(
        (
            "peptide\tmhc_allele\tmhc_class\tpmid\tdoi\treference_text\tsource\trecord_type\t"
            "value\tvalue_type\tqualifier\tresponse\tassay_type\tassay_method\tapc_name\t"
            "effector_culture_condition\tapc_culture_condition\tin_vitro_process_type\t"
            "in_vitro_responder_cell\tin_vitro_stimulator_cell\tcdr3_alpha\tcdr3_beta\ttrav\ttrbv\tspecies\n"
            "SIINFEKL\tHLA-A*02:01\tI\t\t\t\tiedb\tbinding\t42\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "GILGFVFTL\tHLA-A*02:01\tI\t\t\t\tiedb\tbinding\t\t"
            "ligand presentation\t0\tpositive"
            "\t\tmass spectrometry\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "NLVPMVATV\tHLA-A*02:01\tI\t\t\t\tiedb\ttcell\t\t\t0\t"
            "positive\tIFNg release\tELISPOT\tPBMC\t"
            "Direct ex vivo\tNA\tNA\tNA\tNA\t\t\t\t\thuman\n"
            "GLCTLVAML\tHLA-A*02:01\tI\t\t\t\tvdjdb\ttcr\t\t\t0\t\t\t\t\t\t\t\t\t\tCAVRDSNYQLIW\tCASSIRSSYEQYF\tTRAV12-2\tTRBV7-9\thuman\n"
        ),
        encoding="utf-8",
    )

    (
        binding,
        kinetics,
        stability,
        processing,
        elution,
        tcell,
        tcr_evidence,
        stats,
    ) = load_records_from_merged_tsv(
        merged,
        max_binding=0,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
    )

    assert len(binding) == 1
    assert len(kinetics) == 0
    assert len(stability) == 0
    assert len(processing) == 0
    assert len(elution) == 1
    assert len(tcell) == 1
    assert len(tcr_evidence) == 1
    assert tcr_evidence[0].evidence_label == pytest.approx(1.0)
    assert tcell[0].assay_method == "ELISPOT"
    assert tcell[0].assay_type == "IFNg release"
    assert tcell[0].apc_name == "PBMC"
    assert "binding_affinity" in stats["rows_by_assay"]
    assert "elution_ms" in stats["rows_by_assay"]
    assert "tcell_response" in stats["rows_by_assay"]


def test_load_records_from_merged_tsv_preserves_bagged_mhc_restrictions(tmp_path):
    merged = tmp_path / "merged_deduped.tsv"
    merged.write_text(
        (
            "peptide\tmhc_allele\tmhc_allele_set\tmhc_allele_provenance\tmhc_allele_bag_size\tmhc_class\tpmid\tdoi\treference_text\tsource\trecord_type\t"
            "value\tvalue_type\tqualifier\tresponse\tassay_type\tassay_method\tapc_name\t"
            "effector_culture_condition\tapc_culture_condition\tin_vitro_process_type\t"
            "in_vitro_responder_cell\tin_vitro_stimulator_cell\tcdr3_alpha\tcdr3_beta\ttrav\ttrbv\tspecies\n"
            "SIINFEKL\tHLA-A2\tHLA-A*02:01;HLA-A*02:02\tserotype_expanded\t2\tI\t\t\t\tiedb\tbinding\t42\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "GILGFVFTL\tHLA-A2\tHLA-A*02:01;HLA-A*02:02\tserotype_expanded\t2\t"
            "I\t\t\t\tiedb\tbinding\t\tligand presentation\t0\tpositive"
            "\t\tmass spectrometry\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "NLVPMVATV\tH2-b class I\tH2-D*b;H2-K*b\thaplotype_expanded\t2\t"
            "I\t\t\t\tiedb\ttcell\t\t\t0\tpositive\tIFNg release\tELISPOT\tPBMC\t"
            "Direct ex vivo\tNA\tNA\tNA\tNA\t\t\t\t\thuman\n"
        ),
        encoding="utf-8",
    )

    (
        binding,
        kinetics,
        stability,
        processing,
        elution,
        tcell,
        tcr_evidence,
        stats,
    ) = load_records_from_merged_tsv(
        merged,
        max_binding=0,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
    )

    assert len(binding) == 1
    assert binding[0].mhc_allele == "HLA-A2"
    assert binding[0].alleles == ["HLA-A*02:01", "HLA-A*02:02"]
    assert len(elution) == 1
    assert elution[0].alleles == ["HLA-A*02:01", "HLA-A*02:02"]
    assert elution[0].source_alleles == ("HLA-A*02:01", "HLA-A*02:02")
    assert len(tcell) == 1
    assert tcell[0].mhc_allele == "H2-b class I"
    assert tcell[0].alleles == ["H2-D*b", "H2-K*b"]
    assert len(tcr_evidence) == 0


def test_load_records_from_merged_tsv_drops_invalid_peptides_and_sanitizes_optional_sequences(
    tmp_path,
):
    merged = tmp_path / "merged_deduped.tsv"
    merged.write_text(
        (
            "peptide\tmhc_allele\tmhc_class\tpmid\tdoi\treference_text\tsource\trecord_type\t"
            "value\tvalue_type\tqualifier\tresponse\tassay_type\tassay_method\tapc_name\t"
            "effector_culture_condition\tapc_culture_condition\tin_vitro_process_type\t"
            "in_vitro_responder_cell\tin_vitro_stimulator_cell\tcdr3_alpha\tcdr3_beta\ttrav\ttrbv\tspecies\n"
            "SIINFEKL\tHLA-A*02:01\tI\t\t\t\tiedb\tbinding\t42\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "PKYVKQNTLKLAT + BIOT(P1)\tHLA-A*02:01\tI\t\t\t\tiedb\tbinding\t"
            "120\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
            "GILGFVFTL\tHLA-A*02:01\tI\t\t\t\tvdjdb\ttcr\t\t\t0\t\t\t\t\t\t\t\t\t\tNA\tCASSIRSSYEQYF\tTRAV12-2\tTRBV7-9\thuman\n"
        ),
        encoding="utf-8",
    )

    (
        binding,
        kinetics,
        stability,
        processing,
        elution,
        tcell,
        tcr_evidence,
        stats,
    ) = load_records_from_merged_tsv(
        merged,
        max_binding=0,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
    )

    assert len(binding) == 1
    assert len(kinetics) == 0
    assert len(stability) == 0
    assert len(processing) == 0
    assert len(elution) == 0
    assert len(tcell) == 0
    assert len(tcr_evidence) == 1
    assert stats["rows_dropped_invalid_peptide"] == 1
    assert stats["rows_sanitized_optional_sequences"] >= 1
    assert stats["counts_before_cap"] == {
        "binding": 1,
        "kinetics": 0,
        "stability": 0,
        "processing": 0,
        "elution": 0,
        "tcell": 0,
        "tcr_evidence": 1,
    }
    assert stats["rows_dropped_by_cap"] == {name: 0 for name in stats["counts_before_cap"]}
    assert stats["skipped_invalid_peptide"] == 1


def test_load_records_from_merged_tsv_cap_sampling_modes(tmp_path):
    merged = tmp_path / "merged_deduped.tsv"
    header = (
        "peptide\tmhc_allele\tmhc_class\tpmid\tdoi\treference_text\tsource\trecord_type\t"
        "value\tvalue_type\tqualifier\tresponse\tassay_type\tassay_method\tapc_name\t"
        "effector_culture_condition\tapc_culture_condition\tin_vitro_process_type\t"
        "in_vitro_responder_cell\tin_vitro_stimulator_cell\tcdr3_alpha\tcdr3_beta\ttrav\ttrbv\tspecies\n"
    )
    rows = []
    # First 10 rows are one allele; remaining rows are another allele.
    for i in range(10):
        rows.append(
            "SIINFEKL\tHLA-A*02:01\tI\t\t\t\tiedb\tbinding\t"
            f"{50 + i}\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
        )
    for i in range(90):
        rows.append(
            "SIINFEKL\tHLA-B*07:02\tI\t\t\t\tiedb\tbinding\t"
            f"{500 + i}\tIC50\t0\t\t\t\t\t\t\t\t\t\t\t\t\t\thuman\n"
        )
    merged.write_text(header + "".join(rows), encoding="utf-8")

    # Head mode preserves first-N bias.
    (
        binding_head,
        *_,
        stats_head,
    ) = load_records_from_merged_tsv(
        merged,
        max_binding=10,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
        cap_sampling="head",
        sampling_seed=7,
    )
    assert len(binding_head) == 10
    assert all(rec.mhc_allele == "HLA-A*02:01" for rec in binding_head)
    assert stats_head["cap_sampling"] == "head"
    assert stats_head["counts_before_cap"]["binding"] == 100
    assert stats_head["rows_dropped_by_cap"]["binding"] == 90

    # Reservoir mode should pull a representative capped sample.
    (
        binding_reservoir,
        *_,
        stats_reservoir,
    ) = load_records_from_merged_tsv(
        merged,
        max_binding=10,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
        cap_sampling="reservoir",
        sampling_seed=7,
    )
    assert len(binding_reservoir) == 10
    # With deterministic seed and 90% B*07:02 prevalence, capped sample includes B*07:02.
    assert any(rec.mhc_allele == "HLA-B*07:02" for rec in binding_reservoir)
    assert stats_reservoir["cap_sampling"] == "reservoir"
    assert stats_reservoir["counts_before_cap"]["binding"] == 100
    assert stats_reservoir["rows_dropped_by_cap"]["binding"] == 90


def test_merged_loader_stats_populate_common_data_funnel(tmp_path):
    merged = tmp_path / "merged_deduped.tsv"
    merged.write_text(
        "peptide\tmhc_allele\tmhc_class\tsource\trecord_type\tvalue\tvalue_type\n"
        "SIINFEKL\tHLA-A*02:01\tI\tiedb\tbinding\t42\tIC50\n"
        "GILGFVFTL\tHLA-A*02:01\tI\tiedb\tbinding\t43\tIC50\n"
        "NOT_A_PEPTIDE\tHLA-A*02:01\tI\tiedb\tbinding\t44\tIC50\n",
        encoding="utf-8",
    )
    *_, stats = load_records_from_merged_tsv(
        merged,
        max_binding=1,
        max_kinetics=0,
        max_stability=0,
        max_processing=0,
        max_elution=0,
        max_tcell=0,
        max_vdjdb=0,
        cap_sampling="reservoir",
    )
    funnel = {"stages": {}, "drop_reasons": {}}

    train_iedb_module._record_source_loader_funnel(funnel, stats)

    assert funnel["stages"]["loaded_pre_cap"]["binding"] == 2
    assert funnel["drop_reasons"]["caps"]["binding"] == 1
    assert funnel["drop_reasons"]["source_ingest"]["skipped_invalid_peptide"] == 1


def test_hitlist_flank_filter_stats_populate_common_data_funnel(tmp_path):
    funnel = {"stages": {}, "drop_reasons": {}}
    stats = {"mapping_ambiguity": {"rows_dropped_unresolved_flank": {"binding": 4, "ms": 235}}}

    train_iedb_module._record_source_loader_funnel(funnel, stats)

    assert funnel["drop_reasons"]["unresolved_flank"] == {"binding": 4, "ms": 235}

    from presto.training.data_support import write_data_funnel_artifacts

    paths = write_data_funnel_artifacts(tmp_path, funnel)
    payload = json.loads(paths["json"].read_text())
    assert payload["drop_reasons"]["unresolved_flank"] == {"binding": 4, "ms": 235}
    rows = list(csv.DictReader(paths["csv"].open()))
    assert {(row["kind"], row["stage"], row["name"], row["count"]) for row in rows} == {
        ("drop_reasons", "unresolved_flank", "binding", "4"),
        ("drop_reasons", "unresolved_flank", "ms", "235"),
    }


def test_augment_binding_records_with_synthetic_negatives_range_and_modes():
    base = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
            source="iedb",
        ),
        BindingRecord(
            peptide="GILGFVFTL",
            mhc_allele="HLA-B*07:02",
            value=100.0,
            mhc_class="I",
            source="iedb",
        ),
    ]
    mhc_sequences = {"HLA-A*02:01": "AAAA", "HLA-B*07:02": "BBBB"}

    augmented, stats = augment_binding_records_with_synthetic_negatives(
        binding_records=base,
        mhc_sequences=mhc_sequences,
        negative_ratio=1.5,
        weak_value_min_nM=50000.0,
        weak_value_max_nM=50000.0,
        seed=13,
    )

    assert len(augmented) == len(base) + 3
    assert stats["added"] == 3
    assert stats["added_general"] == 3
    assert stats["no_mhc_beta"] == 0
    assert (
        stats["peptide_scramble"]
        + stats["peptide_random"]
        + stats["mhc_scramble"]
        + stats["mhc_random"]
        + stats["no_mhc_alpha"]
        + stats["no_mhc_beta"]
    ) == 3

    synthetic = [rec for rec in augmented if rec.source.startswith("synthetic_negative_")]
    assert len(synthetic) == 3
    for rec in synthetic:
        assert rec.value == pytest.approx(50000.0)
        assert rec.measurement_type == "IC50"
        assert rec.assay_type == rec.source
        assert rec.unit == "nM"
        assert rec.mhc_allele in mhc_sequences
        assert rec.peptide


def test_augment_binding_records_adds_class_i_no_mhc_beta_negatives():
    base = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            mhc_class="I",
            species="human",
            source="iedb",
        ),
        BindingRecord(
            peptide="KPVSKMRMATPLLMQALPM",
            mhc_allele="HLA-DRB1*04:01",
            value=500.0,
            mhc_class="II",
            species="human",
            source="iedb",
        ),
    ]
    mhc_sequences = {"HLA-A*02:01": "AAAA", "HLA-DRB1*04:01": "DDDD"}

    augmented, stats = augment_binding_records_with_synthetic_negatives(
        binding_records=base,
        mhc_sequences=mhc_sequences,
        negative_ratio=0.0,
        weak_value_min_nM=50000.0,
        weak_value_max_nM=50000.0,
        seed=5,
        class_i_no_mhc_beta_ratio=1.0,
    )

    assert stats["added_general"] == 0
    assert stats["no_mhc_beta"] == 1
    assert stats["added"] == 1

    synthetic = [rec for rec in augmented if rec.source == "synthetic_negative_no_mhc_beta"]
    assert len(synthetic) == 1
    rec = synthetic[0]
    assert rec.mhc_class == "I"
    assert rec.mhc_allele == "HLA-A*02:01"
    assert rec.measurement_type == "IC50"
    assert rec.assay_type == "synthetic_negative_no_mhc_beta"


def test_synthetic_binding_negatives_stay_in_parent_binding_task_group():
    base = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=50.0,
            measurement_type="IC50",
            mhc_class="I",
            source="iedb",
        ),
    ]
    mhc_sequences = {"HLA-A*02:01": "A" * 181}

    augmented, _ = augment_binding_records_with_synthetic_negatives(
        binding_records=base,
        mhc_sequences=mhc_sequences,
        negative_ratio=1.0,
        weak_value_min_nM=50000.0,
        weak_value_max_nM=50000.0,
        seed=11,
    )
    dataset = PrestoDataset(
        binding_records=augmented,
        mhc_sequences=mhc_sequences,
    )

    synthetic_samples = [
        sample
        for sample in dataset.samples
        if (sample.sample_source or "").startswith("synthetic_negative_")
    ]
    assert synthetic_samples
    assert all(sample.assay_group == "binding_ic50" for sample in synthetic_samples)
    assert all(
        (sample.synthetic_kind or "").startswith("synthetic_negative_")
        for sample in synthetic_samples
    )


def test_augment_binding_peptide_scramble_forces_anchor_changes():
    base = [
        BindingRecord(
            peptide="SLLQHLIGL",
            mhc_allele="HLA-A*02:01",
            value=45.0,
            measurement_type="IC50",
            mhc_class="I",
            source="iedb",
        ),
    ]

    augmented, stats = augment_binding_records_with_synthetic_negatives(
        binding_records=base,
        mhc_sequences={"HLA-A*02:01": "A" * 181},
        negative_ratio=1.0,
        weak_value_min_nM=50000.0,
        weak_value_max_nM=50000.0,
        seed=3,
        class_i_anchor_strategy="property_opposite",
    )

    assert stats["peptide_scramble"] == 1
    synthetic = [rec for rec in augmented if rec.source == "synthetic_negative_peptide_scramble"]
    assert len(synthetic) == 1
    scrambled = synthetic[0].peptide
    assert len(scrambled) == len(base[0].peptide)
    assert scrambled[0] != base[0].peptide[0]
    assert scrambled[1] != base[0].peptide[1]
    assert scrambled[-1] != base[0].peptide[-1]
    # Strong class I binder (45 nM) -> anchor-opposite should apply
    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    assert scrambled[1] in charged, f"P2={scrambled[1]} should be charged for strong binder"
    assert scrambled[-1] in charged, f"PΩ={scrambled[-1]} should be charged for strong binder"


def test_augment_binding_default_anchor_strategy_skips_anchor_opposite():
    """Default augmentation should not silently force anchor-opposite negatives."""
    base = [
        BindingRecord(
            peptide="SLLQHLIGL",
            mhc_allele="HLA-A*02:01",
            value=45.0,
            measurement_type="IC50",
            mhc_class="I",
            source="iedb",
        ),
    ]

    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    any_non_charged = False
    for seed in range(50):
        augmented, _ = augment_binding_records_with_synthetic_negatives(
            binding_records=base,
            mhc_sequences={"HLA-A*02:01": "A" * 181},
            negative_ratio=1.0,
            weak_value_min_nM=50000.0,
            weak_value_max_nM=50000.0,
            seed=seed,
        )
        scramble_recs = [
            rec for rec in augmented if rec.source == "synthetic_negative_peptide_scramble"
        ]
        if scramble_recs:
            s = scramble_recs[0].peptide
            if s[1] not in charged or s[-1] not in charged:
                any_non_charged = True
                break
    assert any_non_charged, "default anchor strategy should not force charged anchors"


def test_augment_binding_weak_binder_skips_anchor_opposite():
    """Weak binders (>500 nM) should NOT get anchor-opposite treatment."""
    base = [
        BindingRecord(
            peptide="SLLQHLIGL",
            mhc_allele="HLA-A*02:01",
            value=5000.0,  # weak binder
            measurement_type="IC50",
            mhc_class="I",
            source="iedb",
        ),
    ]

    charged = _PROP_CHARGED_POS | _PROP_CHARGED_NEG
    any_non_charged = False
    for seed in range(50):
        augmented, stats = augment_binding_records_with_synthetic_negatives(
            binding_records=base,
            mhc_sequences={"HLA-A*02:01": "A" * 181},
            negative_ratio=1.0,
            weak_value_min_nM=50000.0,
            weak_value_max_nM=50000.0,
            seed=seed,
            class_i_anchor_strategy="property_opposite",
        )
        scramble_recs = [
            rec for rec in augmented if rec.source == "synthetic_negative_peptide_scramble"
        ]
        if scramble_recs:
            s = scramble_recs[0].peptide
            if s[1] not in charged or s[-1] not in charged:
                any_non_charged = True
                break
    assert any_non_charged, "Weak binder scrambles should not force charged anchors"


def test_augment_binding_invalid_anchor_strategy_raises():
    base = [
        BindingRecord(
            peptide="SLLQHLIGL",
            mhc_allele="HLA-A*02:01",
            value=45.0,
            measurement_type="IC50",
            mhc_class="I",
            source="iedb",
        ),
    ]

    with pytest.raises(ValueError, match="class_i_anchor_strategy must be one of"):
        augment_binding_records_with_synthetic_negatives(
            binding_records=base,
            mhc_sequences={"HLA-A*02:01": "A" * 181},
            negative_ratio=1.0,
            weak_value_min_nM=50000.0,
            weak_value_max_nM=50000.0,
            seed=3,
            class_i_anchor_strategy="bad",
        )


def test_effective_mhc_augmentation_sample_limit_caps_fixed_request():
    assert _effective_mhc_augmentation_sample_limit(60000, 125055, 0.05) == 6253
    assert _effective_mhc_augmentation_sample_limit(1000, 125055, 0.05) == 1000
    assert _effective_mhc_augmentation_sample_limit(1000, 125055, 0.0) == 1000
    assert _effective_mhc_augmentation_sample_limit(1000, 0, 0.05) == 0


def test_augment_elution_records_with_synthetic_negatives():
    base = [
        ElutionRecord(
            peptide="SIINFEKL",
            alleles=["HLA-A*02:01"],
            detected=True,
            mhc_class="I",
            source="iedb",
        )
    ]

    augmented, stats = augment_elution_records_with_synthetic_negatives(
        elution_records=base,
        negative_ratio=1.0,
        seed=7,
    )

    assert len(augmented) == 2
    assert stats["added"] == 1
    assert stats["hard_pair"] == 0
    assert stats["peptide_random_mhc_real"] == 1
    assert stats["peptide_real_mhc_random"] == 0
    assert stats["peptide_random_mhc_random"] == 0
    negatives = [rec for rec in augmented if not rec.detected]
    assert len(negatives) == 1
    assert negatives[0].source == "synthetic_negative_elution_peptide_random_mhc_real"
    assert negatives[0].alleles == ["HLA-A*02:01"]


def test_augment_elution_records_with_allele_mismatch_mode():
    base = [
        ElutionRecord(
            peptide="SIINFEKL",
            alleles=["HLA-A*02:01"],
            detected=True,
            mhc_class="I",
            source="iedb",
        ),
        ElutionRecord(
            peptide="GILGFVFTL",
            alleles=["HLA-B*07:02"],
            detected=True,
            mhc_class="I",
            source="iedb",
        ),
    ]
    source_allele_by_peptide = {rec.peptide: rec.alleles[0] for rec in base}

    augmented, stats = augment_elution_records_with_synthetic_negatives(
        elution_records=base,
        negative_ratio=1.5,  # 3 synthetic samples => random/real, real/random, random/random
        seed=11,
    )

    assert len(augmented) == 5
    assert stats["added"] == 3
    assert stats["hard_pair"] == 0
    assert stats["peptide_random_mhc_real"] == 1
    assert stats["peptide_real_mhc_random"] == 1
    assert stats["peptide_random_mhc_random"] == 1

    negatives = [rec for rec in augmented if rec.source.startswith("synthetic_negative_elution_")]
    assert {rec.source for rec in negatives} == {
        "synthetic_negative_elution_peptide_random_mhc_real",
        "synthetic_negative_elution_peptide_real_mhc_random",
        "synthetic_negative_elution_peptide_random_mhc_random",
    }
    real_peptide_random_mhc_negatives = [
        rec
        for rec in negatives
        if rec.peptide in source_allele_by_peptide
        and rec.alleles
        and rec.alleles[0] != source_allele_by_peptide[rec.peptide]
    ]
    assert real_peptide_random_mhc_negatives, (
        "expected at least one real-peptide/random-MHC synthetic negative"
    )


def test_augment_elution_records_adds_hard_pair_negatives_from_known_non_presenters():
    base = [
        ElutionRecord(
            peptide="SLLQHLIGL",
            alleles=["HLA-A*02:01"],
            detected=True,
            mhc_class="I",
            source="iedb",
        ),
        ElutionRecord(
            peptide="SLLQHLIGL",
            alleles=["HLA-C*07:01"],
            detected=False,
            mhc_class="I",
            source="iedb",
        ),
    ]

    augmented, stats = augment_elution_records_with_synthetic_negatives(
        elution_records=base,
        negative_ratio=0.0,
        seed=3,
    )

    hard = [rec for rec in augmented if rec.source == "synthetic_negative_hard_pair"]
    assert stats["hard_pair"] >= 1
    assert hard
    assert any(rec.peptide == "SLLQHLIGL" and rec.alleles == ["HLA-C*07:01"] for rec in hard)


def test_augment_processing_records_with_synthetic_negatives():
    base = [
        ProcessingRecord(
            peptide="SIINFEKL",
            flank_n="AAAAAA",
            flank_c="GGGGGG",
            label=1.0,
            mhc_allele="HLA-A*02:01",
            mhc_class="I",
            source="iedb",
        )
    ]

    augmented, stats = augment_processing_records_with_synthetic_negatives(
        processing_records=base,
        negative_ratio=2.0,
        seed=7,
    )

    assert len(augmented) == 3
    assert stats["added"] == 2
    assert stats["flank_shuffle"] == 1
    assert stats["peptide_scramble"] == 1
    negatives = [
        rec for rec in augmented if rec.source.startswith("synthetic_negative_processing_")
    ]
    assert len(negatives) == 2
    assert all(rec.label == 0.0 for rec in negatives)
    assert all(rec.flank_n and rec.flank_c for rec in negatives)


def test_cascade_binding_negatives_to_downstream_adds_elution_and_tcell():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="HLA-A*02:01",
            value=75000.0,
            mhc_class="I",
            species="human",
            source="synthetic_negative",
        ),
        BindingRecord(
            peptide="GILGFVFTL",
            mhc_allele="HLA-A*02:01",
            value=500.0,
            mhc_class="I",
            species="human",
            source="iedb",
        ),
    ]
    elution = [
        ElutionRecord(
            peptide="GILGFVFTL",
            alleles=["HLA-A*02:01"],
            detected=True,
            mhc_class="I",
            source="iedb",
        )
    ]
    tcell = [
        TCellRecord(
            peptide="GILGFVFTL",
            mhc_allele="HLA-A*02:01",
            response=1.0,
            mhc_class="I",
            source="iedb",
        )
    ]

    out_elution, out_tcell, stats = cascade_binding_negatives_to_downstream(
        binding_records=binding,
        elution_records=elution,
        tcell_records=tcell,
        elution_ratio=1.0,
        tcell_ratio=1.0,
        seed=7,
    )

    assert stats["elution_added"] == 1
    assert stats["tcell_added"] == 1

    synthetic_elution = [
        rec for rec in out_elution if rec.source == "synthetic_negative_from_binding"
    ]
    synthetic_tcell = [rec for rec in out_tcell if rec.source == "synthetic_negative_from_binding"]
    assert len(synthetic_elution) == 1
    assert len(synthetic_tcell) == 1
    assert synthetic_elution[0].detected is False
    assert synthetic_tcell[0].response == 0.0


def test_run_fails_fast_when_strict_mhc_resolution_finds_unresolved(tmp_path, monkeypatch):
    merged_tsv = tmp_path / "merged_deduped.tsv"
    merged_tsv.write_text("placeholder\n", encoding="utf-8")
    run_dir = tmp_path / "run"

    def _fake_load_records_from_merged_tsv(**kwargs):
        binding = [
            BindingRecord(
                peptide="SIINFEKL",
                mhc_allele="HLA-A*99:99",
                value=50.0,
                mhc_class="I",
                source="iedb",
            )
        ]
        return (
            binding,
            [],
            [],
            [],
            [],
            [],
            [],
            {
                "rows_scanned": 1,
                "rows_by_assay": {"binding": 1},
                "rows_by_source": {"iedb": 1},
            },
        )

    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.load_records_from_merged_tsv",
        _fake_load_records_from_merged_tsv,
    )
    # `run()` asserts at startup that `mhcseqs` did not resolve to an empty
    # namespace package, which it does under pytest because the repo's parent
    # (`~/code`, holding a `mhcseqs/` directory) is on sys.path. This test fakes
    # the whole data layer and is exercising the strict-resolution failure path,
    # not the environment precondition, so opt out of the check.
    monkeypatch.setattr("presto.legacy.scripts.train_iedb._assert_mhcseqs_importable", lambda: None)

    args = argparse.Namespace(
        data_dir=str(tmp_path),
        merged_tsv=str(merged_tsv),
        run_dir=str(run_dir),
        strict_mhc_resolution=True,
        filter_unresolved_mhc=False,
        index_csv=None,
    )
    # Either fail-fast is correct here. This fixture resolves *nothing*,
    # so the zero-coverage guard fires first with a more specific message
    # (which cause to check, how to fix it); with partial resolution the
    # strict check fires instead and names the offending alleles. The
    # contract under test is that an unresolved allele stops the run.
    with pytest.raises(
        RuntimeError,
        match="Unresolved MHC alleles are present|no MHC sequences resolved",
    ):
        run(args)

    unresolved_alleles = run_dir / "unresolved_mhc_alleles.csv"
    unresolved_detail = run_dir / "unresolved_mhc_detail.csv"
    assert unresolved_alleles.exists()
    assert unresolved_detail.exists()
    allele_rows = unresolved_alleles.read_text(encoding="utf-8")
    assert "HLA-A*99:99" in allele_rows
    assert "category" in allele_rows.splitlines()[0]
    detail_rows = unresolved_detail.read_text(encoding="utf-8")
    assert "modality,source,allele,category,count" in detail_rows.splitlines()[0]


@pytest.mark.parametrize("cap_sampling", ["head", "reservoir"])
def test_hitlist_data_source_never_reads_an_available_merged_tsv(
    tmp_path, monkeypatch, cap_sampling
):
    (tmp_path / "merged_deduped.tsv").write_text("placeholder\n", encoding="utf-8")

    class HitlistSelected(RuntimeError):
        pass

    def _hitlist_selected(**kwargs):
        assert kwargs["cap_sampling"] == cap_sampling
        raise HitlistSelected

    def _merged_must_not_run(**kwargs):
        raise AssertionError("hitlist source touched merged TSV")

    monkeypatch.setattr("presto.legacy.scripts.train_iedb._assert_mhcseqs_importable", lambda: None)
    monkeypatch.setattr(
        "presto.legacy.scripts.train_iedb.load_records_from_merged_tsv",
        _merged_must_not_run,
    )
    monkeypatch.setattr(
        "presto.data.hitlist_source.load_records_from_hitlist",
        _hitlist_selected,
    )

    with pytest.raises(HitlistSelected):
        run(
            argparse.Namespace(
                config=None,
                profile="full",
                data_source="hitlist",
                cap_sampling=cap_sampling,
                hitlist_bundle="explicit-frozen-fixture",
                mhc_augmentation_samples=0,
                uniprot_negative_ratio=0,
                data_dir=str(tmp_path),
                run_dir=None,
            )
        )


def test_filter_records_to_resolved_mhc_drops_invalid_direct_mhc_sequences():
    binding = [
        BindingRecord(
            peptide="SIINFEKL",
            mhc_allele="Mamu-A1*001:01",
            mhc_sequence="ACG" * 366,
            value=50.0,
            mhc_class="I",
            species="macaque",
            source="iedb",
        )
    ]

    (
        out_binding,
        out_kinetics,
        out_stability,
        out_processing,
        out_elution,
        out_tcell,
        out_vdjdb,
        stats,
    ) = _filter_records_to_resolved_mhc(
        binding_records=binding,
        kinetics_records=[],
        stability_records=[],
        processing_records=[],
        elution_records=[],
        tcell_records=[],
        vdjdb_records=[],
        mhc_sequences={},
    )

    assert out_binding == []
    assert out_kinetics == []
    assert out_stability == []
    assert out_processing == []
    assert out_elution == []
    assert out_tcell == []
    assert out_vdjdb == []
    assert stats["binding_dropped"] == 1
