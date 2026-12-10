"""Tests for data collation module."""

import pytest
import torch

from presto.data.collate import (
    PrestoSample,
    PrestoBatch,
    PrestoCollator,
    collate_dict_batch,
)
from presto.data.tokenizer import Tokenizer


class TestPrestoSample:
    """Tests for PrestoSample dataclass."""

    def test_minimal_sample(self):
        """Create sample with only required field."""
        sample = PrestoSample(peptide="SIINFEKL")
        assert sample.peptide == "SIINFEKL"
        assert sample.mhc_a == ""
        assert sample.mhc_class is None
        assert sample.tcr_evidence_label is None

    def test_full_sample(self):
        """Create sample with all fields."""
        sample = PrestoSample(
            peptide="SIINFEKL",
            flank_n="AAA",
            flank_c="GGG",
            mhc_a="MAVMAPRTL",
            mhc_b="BETA2M",
            mhc_class="I",
            bind_value=4.5,
            bind_qual=0,
            kon=1e5,
            koff=1e-3,
            t_half=3600.0,
            tm=55.0,
            tcell_label=1.0,
            elution_label=1.0,
            species="human",
            tcr_evidence_label=1.0,
            sample_id="sample_001",
        )
        assert sample.bind_value == 4.5
        assert sample.tcell_label == 1.0

    def test_sample_bind_qual_values(self):
        """bind_qual can be -1 (less than), 0 (equal), 1 (greater than)."""
        sample_lt = PrestoSample(peptide="AAA", bind_value=5.0, bind_qual=-1)
        sample_eq = PrestoSample(peptide="AAA", bind_value=5.0, bind_qual=0)
        sample_gt = PrestoSample(peptide="AAA", bind_value=5.0, bind_qual=1)

        assert sample_lt.bind_qual == -1
        assert sample_eq.bind_qual == 0
        assert sample_gt.bind_qual == 1


class TestPrestoBatch:
    """Tests for PrestoBatch dataclass."""

    def test_batch_to_device(self):
        """Test moving batch to device."""
        batch = PrestoBatch(
            pep_tok=torch.zeros(2, 10, dtype=torch.long),
            mhc_a_tok=torch.zeros(2, 100, dtype=torch.long),
            mhc_b_tok=torch.zeros(2, 50, dtype=torch.long),
            mhc_class=["I", "I"],
            bind_target=torch.tensor([[4.5], [5.0]]),
            bind_mask=torch.tensor([1.0, 1.0]),
            targets={"binding": torch.tensor([[4.5], [5.0]])},
            target_masks={"binding": torch.tensor([1.0, 1.0])},
            target_quals={"binding": torch.tensor([[0], [0]], dtype=torch.long)},
            sample_ids=["s1", "s2"],
        )

        # Move to same device (cpu->cpu)
        moved = batch.to("cpu")
        assert moved.pep_tok.device.type == "cpu"
        assert moved.bind_target.device.type == "cpu"
        assert moved.targets["binding"].device.type == "cpu"
        assert moved.target_masks["binding"].device.type == "cpu"
        assert moved.target_quals["binding"].device.type == "cpu"
        assert moved.mhc_class == ["I", "I"]
        assert moved.sample_ids == ["s1", "s2"]

    def test_batch_handles_none(self):
        """Batch handles None optional fields when moving."""
        batch = PrestoBatch(
            pep_tok=torch.zeros(2, 10, dtype=torch.long),
            mhc_a_tok=torch.zeros(2, 100, dtype=torch.long),
            mhc_b_tok=torch.zeros(2, 50, dtype=torch.long),
            mhc_class=["I", "I"],
            tcr_evidence_target=None,
        )

        moved = batch.to("cpu")
        assert moved.tcr_evidence_target is None


class TestPrestoCollator:
    """Tests for PrestoCollator class."""

    @pytest.fixture
    def collator(self):
        return PrestoCollator()

    @pytest.fixture
    def simple_samples(self):
        return [
            PrestoSample(peptide="SIINFEKL", mhc_a="MAVMAPRTL", mhc_b="MKM"),
            PrestoSample(peptide="GILGFVFTL", mhc_a="MAVMAPRTL", mhc_b="MKM"),
        ]

    def test_collator_basic(self, collator, simple_samples):
        """Collate basic samples into batch."""
        batch = collator(simple_samples)

        assert isinstance(batch, PrestoBatch)
        assert batch.pep_tok.shape[0] == 2  # batch size
        assert batch.mhc_a_tok.shape[0] == 2
        assert len(batch.mhc_class) == 2

    def test_collator_pads_peptides(self, collator):
        """Peptides of different lengths are padded."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a=""),
            PrestoSample(peptide="ACDEFGHIKL", mhc_a=""),
        ]
        batch = collator(samples)

        assert batch.pep_tok.shape == (2, collator.max_pep_len)
        assert batch.pep_lengths.tolist() == [3, 10]
        for row, sample in zip(batch.pep_tok, samples, strict=True):
            length = len(sample.peptide)
            assert row[:length].tolist() == collator.tokenizer.encode(sample.peptide)
            assert (row[length:] == collator.tokenizer.pad_idx).all()

    def test_collator_returns_lengths(self, collator, simple_samples):
        """Collator returns peptide lengths."""
        batch = collator(simple_samples)
        assert batch.pep_lengths is not None
        assert batch.pep_lengths.shape[0] == 2

    def test_collator_with_flanks(self, collator):
        """Collate samples with processing flanks."""
        samples = [
            PrestoSample(peptide="SIINFEKL", flank_n="AAA", flank_c="GGG"),
            PrestoSample(peptide="GILGFVFTL", flank_n="GGG", flank_c="HHH"),
        ]
        batch = collator(samples)

        assert batch.flank_n_tok is not None
        assert batch.flank_c_tok is not None
        assert batch.flank_n_tok.shape[0] == 2

    def test_collator_flanks_none_when_absent(self, collator, simple_samples):
        """Flanks are None when no samples have them."""
        batch = collator(simple_samples)
        assert batch.flank_n_tok is None
        assert batch.flank_c_tok is None

    def test_collator_with_tcr_evidence(self, collator):
        """Collate samples with pMHC-only receptor-evidence targets."""
        samples = [
            PrestoSample(
                peptide="SIINFEKL",
                mhc_a="MAVMAPRTL",
                tcr_evidence_label=1.0,
                tcr_evidence_method_bins=("multimer_binding", "functional_readout"),
            ),
            PrestoSample(
                peptide="GILGFVFTL",
                mhc_a="MAVMAPRTL",
            ),
        ]
        batch = collator(samples)

        assert batch.tcr_evidence_target is not None
        assert batch.tcr_evidence_mask is not None
        assert batch.tcr_evidence_target.tolist() == [1.0, 0.0]
        assert batch.tcr_evidence_mask.tolist() == [1.0, 0.0]
        assert batch.tcr_evidence_method_target is not None
        assert batch.tcr_evidence_method_mask is not None
        assert batch.tcr_evidence_method_target.shape == (2, 3)
        assert batch.tcr_evidence_method_mask[0].tolist() == [1.0, 1.0, 1.0]
        assert batch.tcr_evidence_method_mask[1].tolist() == [0.0, 0.0, 0.0]

    def test_collator_sanitizes_missing_optional_sequence_tokens(self, collator):
        samples = [
            PrestoSample(
                peptide="SIINFEKL",
                mhc_a="MAVMAPRTL",
                mhc_b="NONE",
                flank_n="NULL",
            ),
            PrestoSample(
                peptide="GILGFVFTL",
                mhc_a="MAVMAPRTL",
                mhc_b="MKM",
                flank_n="AAA",
            ),
        ]
        batch = collator(samples)

        # Placeholder optional strings are mapped to missing (all-pad row).
        assert int(batch.mhc_b_tok[0].sum().item()) == 0
        assert int(batch.mhc_b_tok[1].sum().item()) > 0
        assert batch.flank_n_tok is not None
        assert int(batch.flank_n_tok[0].sum().item()) == 0
        assert int(batch.flank_n_tok[1].sum().item()) > 0

    def test_collator_with_binding_labels(self, collator):
        """Collate samples with binding labels."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a="", bind_value=4.5, bind_qual=0),
            PrestoSample(peptide="GGG", mhc_a="", bind_value=6.0, bind_qual=-1),
        ]
        batch = collator(samples)

        assert batch.bind_target is not None
        assert batch.bind_qual is not None
        assert batch.bind_mask is not None
        assert "binding" in batch.targets
        assert "binding" in batch.target_masks
        assert "binding" in batch.target_quals
        assert batch.bind_target.shape == (2, 1)
        assert torch.all(batch.bind_mask == 1.0)

    def test_collator_includes_core_start_targets_when_present(self, collator):
        samples = [
            PrestoSample(peptide="SIINFEKL", mhc_a="", core_start=2),
            PrestoSample(peptide="GILGFVFTL", mhc_a="", core_start=None),
            PrestoSample(peptide="AAA", mhc_a="", core_start=8),  # invalid for peptide len=3
        ]
        batch = collator(samples)

        assert "core_start" in batch.targets
        assert "core_start" in batch.target_masks
        assert batch.targets["core_start"].dtype == torch.long
        assert batch.targets["core_start"].tolist() == [2, 0, 0]
        assert batch.target_masks["core_start"].tolist() == [1.0, 0.0, 0.0]

    def test_collator_splits_binding_targets_by_measurement_type(self, collator):
        samples = [
            PrestoSample(
                peptide="AAA",
                mhc_a="",
                bind_value=2.0,
                bind_qual=0,
                bind_measurement_type="KD",
            ),
            PrestoSample(
                peptide="GGG",
                mhc_a="",
                bind_value=3.0,
                bind_qual=-1,
                bind_measurement_type="IC50",
            ),
            PrestoSample(
                peptide="CCC",
                mhc_a="",
                bind_value=4.0,
                bind_qual=1,
                bind_measurement_type="EC50",
            ),
            PrestoSample(
                peptide="DDD",
                mhc_a="",
                bind_value=5.0,
                bind_qual=0,
                bind_measurement_type=None,
            ),
        ]
        batch = collator(samples)

        assert "binding_kd" in batch.targets
        assert "binding_ic50" in batch.targets
        assert "binding_ec50" in batch.targets
        assert "binding_unknown" in batch.targets
        assert batch.target_masks["binding_kd"].tolist() == [1.0, 0.0, 0.0, 0.0]
        assert batch.target_masks["binding_ic50"].tolist() == [0.0, 1.0, 0.0, 0.0]
        assert batch.target_masks["binding_ec50"].tolist() == [0.0, 0.0, 1.0, 0.0]
        assert batch.target_masks["binding_unknown"].tolist() == [0.0, 0.0, 0.0, 1.0]
        assert "binding_kd" in batch.target_quals
        assert "binding_ic50" in batch.target_quals
        assert "binding_ec50" in batch.target_quals
        assert "binding_unknown" in batch.target_quals

    def test_collator_bind_mask_partial(self, collator):
        """Bind mask is 0 for samples without binding labels."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a="", bind_value=4.5),
            PrestoSample(peptide="GGG", mhc_a=""),  # No binding label
        ]
        batch = collator(samples)

        assert batch.bind_mask[0] == 1.0
        assert batch.bind_mask[1] == 0.0

    def test_collator_with_tcell_labels(self, collator):
        """Collate samples with T-cell labels."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a="", tcell_label=1.0),
            PrestoSample(peptide="GGG", mhc_a="", tcell_label=0.0),
        ]
        batch = collator(samples)

        assert batch.tcell_label is not None
        assert batch.tcell_mask is not None
        assert batch.tcell_label.shape == (2,)

    def test_collator_emits_tcell_assay_context_targets(self, collator):
        samples = [
            PrestoSample(
                peptide="AAA",
                mhc_a="",
                tcell_label=1.0,
                tcell_assay_method="ELISPOT",
                tcell_assay_readout="IFNg release",
                tcell_apc_name="dendritic cell",
                tcell_effector_culture="Direct Ex Vivo",
                tcell_apc_culture="Direct Ex Vivo",
                tcell_in_vitro_process="Primary induction in vitro",
                tcell_in_vitro_responder="PBMC",
                tcell_in_vitro_stimulator="T2 cell (B cell)",
            ),
            PrestoSample(peptide="GGG", mhc_a="", tcell_label=None),
        ]
        batch = collator(samples)

        assert "assay_method_idx" in batch.tcell_context
        assert "assay_readout_idx" in batch.tcell_context
        assert "apc_type_idx" in batch.tcell_context
        assert "culture_context_idx" in batch.tcell_context
        assert "stim_context_idx" in batch.tcell_context
        assert "peptide_format_idx" in batch.tcell_context
        assert "culture_duration_hours" in batch.tcell_context

        assert "tcell_assay_method" in batch.targets
        assert "tcell_assay_readout" in batch.targets
        assert "tcell_apc_type" in batch.targets
        assert "tcell_culture_context" in batch.targets
        assert "tcell_stim_context" in batch.targets
        assert "tcell_peptide_format" in batch.targets
        assert batch.target_masks["tcell_assay_method"].tolist() == [1.0, 0.0]

    def test_collator_with_elution_labels(self, collator):
        """Collate samples with elution labels."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a="", elution_label=1.0),
            PrestoSample(peptide="GGG", mhc_a="", elution_label=0.0),
        ]
        batch = collator(samples)

        assert batch.elution_label is not None
        assert batch.elution_mask is not None

    def test_collator_builds_multi_allele_mil_tensors(self, collator):
        samples = [
            PrestoSample(
                peptide="SIINFEKL",
                mhc_a="HLAASEQ",
                mhc_b="MKMSEQ",
                mhc_class="I",
                elution_label=1.0,
                species="human",
                sample_id="elut_a",
                mil_mhc_a_list=["HLAASEQ", "HLADSEQ"],
                mil_mhc_b_list=["MKMSEQ", "MKMSEQ"],
                mil_mhc_class_list=["I", "I"],
                mil_species_list=["human", "human"],
            ),
            PrestoSample(
                peptide="GILGFVFTL",
                mhc_a="HLACSEQ",
                mhc_b="MKMSEQ",
                mhc_class="I",
                elution_label=0.0,
                species="human",
                sample_id="elut_b",
                mil_mhc_a_list=["HLACSEQ"],
                mil_mhc_b_list=["MKMSEQ"],
                mil_mhc_class_list=["I"],
                mil_species_list=["human"],
            ),
        ]

        batch = collator(samples)

        assert batch.mil_pep_tok is not None
        assert batch.mil_mhc_a_tok is not None
        assert batch.mil_mhc_b_tok is not None
        assert batch.mil_instance_to_bag is not None
        assert batch.mil_bag_label is not None
        assert batch.mil_pep_tok.shape[0] == 3
        assert batch.mil_instance_to_bag.tolist() == [0, 0, 1]
        assert batch.mil_bag_label.tolist() == [1.0, 0.0]
        assert batch.mil_bag_sample_ids == ["elut_a", "elut_b"]

    def test_collator_splits_mixed_class_elution_mil_bags(self, collator):
        samples = [
            PrestoSample(
                peptide="SIINFEKL",
                mhc_a="HLAASEQ",
                mhc_b="MKMSEQ",
                mhc_class=None,
                elution_label=1.0,
                species="human",
                sample_id="elut_mix",
                mil_mhc_a_list=["HLAASEQ", "HLADSEQ", "HLAESEQ"],
                mil_mhc_b_list=["MKMSEQ", "", "MKMSEQ"],
                mil_mhc_class_list=["I", "II", "I"],
                mil_species_list=["human", "human", "human"],
            ),
        ]

        batch = collator(samples)

        assert batch.mil_instance_to_bag is not None
        assert batch.mil_instance_to_bag.tolist() == [0, 0, 1]
        assert batch.mil_bag_label.tolist() == [1.0, 1.0]
        assert batch.mil_bag_sample_ids == ["elut_mix:I", "elut_mix:II"]

    def test_collator_builds_tcell_pathway_mil_and_masks_direct_target(self, collator):
        samples = [
            PrestoSample(
                peptide="ACDEFGHIKLMN",
                mhc_a="HLAASEQ",
                mhc_b="MKMSEQ",
                mhc_class=None,
                tcell_label=1.0,
                species="human",
                sample_id="tcell_mix",
                use_tcell_pathway_mil=True,
                tcell_mil_mhc_a_list=["HLAASEQ", "HLADSEQ"],
                tcell_mil_mhc_b_list=["MKMSEQ", ""],
                tcell_mil_mhc_class_list=["I", "II"],
                tcell_mil_species_list=["human", "human"],
            ),
        ]

        batch = collator(samples)

        assert batch.tcell_label is None
        assert batch.tcell_mask is None
        assert batch.tcell_mil_pep_tok is not None
        assert batch.tcell_mil_instance_to_bag is not None
        assert batch.tcell_mil_bag_label is not None
        assert "assay_method_idx" in batch.tcell_mil_context
        assert batch.tcell_mil_context["assay_method_idx"].shape[0] == 2
        assert batch.tcell_mil_instance_to_bag.tolist() == [0, 0]
        assert batch.tcell_mil_bag_label.tolist() == [1.0]
        assert batch.tcell_mil_bag_sample_ids == ["tcell_mix"]

    def test_collator_sample_ids(self, collator):
        """Collator preserves sample IDs."""
        samples = [
            PrestoSample(peptide="AAA", sample_id="id_1"),
            PrestoSample(peptide="GGG", sample_id="id_2"),
        ]
        batch = collator(samples)

        assert batch.sample_ids == ["id_1", "id_2"]

    def test_collator_with_stability_targets_and_masks(self, collator):
        """Stability targets are emitted with per-target masks."""
        samples = [
            PrestoSample(peptide="AAA", mhc_a="", t_half=1.0, tm=50.0),  # 1 hour
            PrestoSample(peptide="GGG", mhc_a="", t_half=None, tm=65.0),
        ]

        batch = collator(samples)

        assert batch.t_half_target is not None
        assert batch.tm_target is not None
        assert batch.t_half_mask is not None
        assert batch.tm_mask is not None
        assert "t_half" in batch.targets
        assert "tm" in batch.targets
        assert "t_half" in batch.target_masks
        assert "tm" in batch.target_masks

        # t_half target is log10(minutes), so 1 hour => log10(60)
        expected_t_half = torch.log10(torch.tensor(60.0))
        assert torch.isclose(batch.t_half_target[0, 0], expected_t_half)
        assert batch.t_half_mask.tolist() == [1.0, 0.0]

        # Tm target is normalized around 50C with std=15C
        assert torch.isclose(batch.tm_target[0, 0], torch.tensor(0.0), atol=1e-6)
        assert torch.isclose(batch.tm_target[1, 0], torch.tensor(1.0), atol=1e-6)
        assert batch.tm_mask.tolist() == [1.0, 1.0]

    def test_collator_custom_max_lengths(self):
        """Collator respects custom max lengths."""
        collator = PrestoCollator(
            max_pep_len=15,
            max_mhc_len=200,
        )
        samples = [
            PrestoSample(
                peptide="A" * 20,  # longer than max
                mhc_a="M" * 300,  # longer than max
            ),
        ]
        batch = collator(samples)

        assert batch.pep_tok.shape[1] == 15
        assert batch.mhc_a_tok.shape[1] == 200


class TestCollateDictBatch:
    """Tests for collate_dict_batch function."""

    def test_collate_dict_basic(self):
        """Collate list of dicts into batch dict."""
        batch = [
            {"peptide": "SIINFEKL", "mhc_a": "MAVMAPRTL"},
            {"peptide": "GILGFVFTL", "mhc_a": "MAVMAPRTL"},
        ]
        result = collate_dict_batch(batch)

        assert "pep_tok" in result
        assert "mhc_a_tok" in result
        assert result["pep_tok"].shape[0] == 2

    def test_collate_dict_with_mhc_class(self):
        """Collate preserves MHC class."""
        batch = [
            {"peptide": "AAA", "mhc_class": "I"},
            {"peptide": "GGG", "mhc_class": "II"},
        ]
        result = collate_dict_batch(batch)

        assert result["mhc_class"] == ["I", "II"]

    def test_collate_dict_default_mhc_class(self):
        """Default MHC class is 'I'."""
        batch = [{"peptide": "AAA"}]
        result = collate_dict_batch(batch)

        assert result["mhc_class"] == ["I"]

    def test_collate_dict_with_tcr_evidence(self):
        """Collate dict batch with pMHC-only receptor evidence."""
        batch = [
            {"peptide": "AAA", "tcr_evidence_label": 1.0},
            {"peptide": "GGG", "tcr_evidence_label": 0.0},
        ]
        result = collate_dict_batch(batch)

        assert "pep_tok" in result

    def test_collate_dict_sanitizes_missing_optional_sequence_tokens(self):
        batch = [
            {"peptide": "AAA", "mhc_a": "NONE", "mhc_b": "N/A"},
            {"peptide": "GGG", "mhc_a": "MAVMAPRTL", "mhc_b": "MKM"},
        ]
        result = collate_dict_batch(batch)

        assert int(result["mhc_a_tok"][0].sum().item()) == 0
        assert int(result["mhc_a_tok"][1].sum().item()) > 0
        assert int(result["mhc_b_tok"][0].sum().item()) == 0
        assert int(result["mhc_b_tok"][1].sum().item()) > 0

    def test_collate_dict_with_binding(self):
        """Collate dict batch with binding labels."""
        batch = [
            {"peptide": "AAA", "bind_value": 4.5, "bind_qual": 0},
            {"peptide": "GGG", "bind_value": 6.0, "bind_qual": -1},
        ]
        result = collate_dict_batch(batch)

        assert "bind_target" in result
        assert "bind_qual" in result
        assert "bind_mask" in result
        assert "targets" in result
        assert "target_masks" in result
        assert "target_quals" in result
        assert "binding" in result["targets"]
        assert result["bind_target"].shape == (2, 1)

    def test_collate_dict_with_tcell(self):
        """Collate dict batch with T-cell labels."""
        batch = [
            {"peptide": "AAA", "tcell_label": 1.0},
            {"peptide": "GGG", "tcell_label": 0.0},
        ]
        result = collate_dict_batch(batch)

        assert "tcell_label" in result
        assert "tcell_mask" in result
        assert result["target_masks"]["tcell"].shape == (2,)
        assert result["tcell_label"].shape == (2,)

    def test_collate_dict_with_elution(self):
        """Collate dict batch with elution labels."""
        batch = [
            {"peptide": "AAA", "elution_label": 1.0},
            {"peptide": "GGG", "elution_label": 0.0},
        ]
        result = collate_dict_batch(batch)

        assert "elution_label" in result
        assert "elution_mask" in result

    def test_collate_dict_custom_tokenizer(self):
        """Can pass custom tokenizer."""
        tokenizer = Tokenizer()
        batch = [{"peptide": "AAA"}]
        result = collate_dict_batch(batch, tokenizer=tokenizer)

        assert "pep_tok" in result


class TestStabilityAssayDescriptors:
    """Stability rows must carry a distinguishable assay descriptor.

    Half-life is measured by several mutually non-comparable methods
    (radioactivity vs fluorescence dissociation, purified vs cellular vs lysate
    MHC). Before these rows fed the shared prep/geometry/readout factorization
    they all collapsed to ``unknown``, so the model could not tell one method's
    scale from another's. See docs/assay_learning_scheme.md.
    """

    MHC_A = "GSHSMRYFYT" * 4
    MHC_B = "IQRTPKIQVY" * 4

    HALF_LIFE_METHODS = [
        "purified MHC/direct/radioactivity",
        "purified MHC/direct/fluorescence",
        "cellular MHC/direct/fluorescence",
        "binding assay",
        "lysate MHC/direct/radioactivity",
    ]

    def _stability_sample(self, method):
        return PrestoSample(
            peptide="SIINFEKLA",
            mhc_a=self.MHC_A,
            mhc_b=self.MHC_B,
            mhc_class="I",
            t_half=4.0,
            stability_assay_type="half life",
            stability_assay_method=method,
        )

    def test_half_life_methods_get_distinct_descriptors(self):
        samples = [self._stability_sample(m) for m in self.HALF_LIFE_METHODS]
        context = PrestoCollator()(samples).binding_context
        triples = {
            (
                int(context["assay_prep_idx"][i]),
                int(context["assay_geometry_idx"][i]),
                int(context["assay_readout_idx"][i]),
            )
            for i in range(len(samples))
        }
        assert len(triples) == len(self.HALF_LIFE_METHODS)

    def test_stability_descriptor_is_not_unknown(self):
        samples = [self._stability_sample("purified MHC/direct/radioactivity")]
        context = PrestoCollator()(samples).binding_context
        for key in ("assay_prep_idx", "assay_geometry_idx", "assay_readout_idx"):
            assert int(context[key][0]) != 0, f"{key} fell back to 'unknown'"

    def test_binding_method_takes_precedence_over_stability(self):
        """A binding row keeps its own descriptor; the fallback must not shadow it."""
        sample = PrestoSample(
            peptide="SIINFEKLA",
            mhc_a=self.MHC_A,
            mhc_b=self.MHC_B,
            mhc_class="I",
            bind_value=17.0,
            bind_measurement_type="dissociation constant KD (~IC50)",
            binding_assay_method="purified MHC/competitive/radioactivity",
            stability_assay_method="cellular MHC/direct/fluorescence",
        )
        context = PrestoCollator()([sample]).binding_context
        from presto.data.vocab import (
            IDX_TO_BINDING_ASSAY_GEOMETRY,
            IDX_TO_BINDING_ASSAY_PREP,
        )

        assert IDX_TO_BINDING_ASSAY_PREP[int(context["assay_prep_idx"][0])] == "PURIFIED"
        assert IDX_TO_BINDING_ASSAY_GEOMETRY[int(context["assay_geometry_idx"][0])] == "COMPETITIVE"
