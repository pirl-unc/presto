"""Regression tests for audit issues #251, #252, and #253 in data/collate.py."""

import itertools
import math

import pytest
import torch

from presto.data.collate import (
    OPTIONAL_MISSING_SEQ_TOKENS,
    TARGET_SPECS,
    PrestoCollator,
    PrestoSample,
    collate_dict_batch,
)


# ---------------------------------------------------------------------------
# Issue #251: collate_dict_batch optional-field presence & permutation invariance
# ---------------------------------------------------------------------------


class TestAudit251CollateDictBatchPresenceAndPermutation:
    """Issue #251: full-batch optional presence, required fields, permutation invariance."""

    def test_repro_251_chain_tensors_preserved_regardless_of_first_row(self):
        rows = [
            {"peptide": "AAAAA"},
            {"peptide": "CCCCC", "mhc_b": "AAA", "mhc_a": "CCC"},
        ]

        forward = collate_dict_batch(rows)
        reversed_batch = collate_dict_batch(rows[::-1])

        tok_keys_fwd = sorted(k for k in forward if k.endswith("_tok"))
        tok_keys_rev = sorted(k for k in reversed_batch if k.endswith("_tok"))
        assert tok_keys_fwd == ["mhc_a_tok", "mhc_b_tok", "pep_tok"]
        assert tok_keys_rev == ["mhc_a_tok", "mhc_b_tok", "pep_tok"]

        # Missing chain convention: row without chain is all-pad (0).
        assert int(forward["mhc_a_tok"][0].sum().item()) == 0
        assert int(forward["mhc_b_tok"][0].sum().item()) == 0
        assert int(forward["mhc_a_tok"][1].sum().item()) > 0
        assert int(forward["mhc_b_tok"][1].sum().item()) > 0

        # Reversing rows exactly reverses every tensor.
        perm = torch.tensor([1, 0], dtype=torch.long)
        for key in ("pep_tok", "mhc_a_tok", "mhc_b_tok"):
            assert torch.equal(reversed_batch[key], forward[key][perm])

    def test_independent_optional_chain_presence_across_rows(self):
        only_a_later = [
            {"peptide": "AAAAA"},
            {"peptide": "CCCCC", "mhc_a": "MAVMAPRTL"},
        ]
        res_a = collate_dict_batch(only_a_later)
        assert "mhc_a_tok" in res_a
        assert "mhc_b_tok" not in res_a
        assert int(res_a["mhc_a_tok"][0].sum().item()) == 0
        assert int(res_a["mhc_a_tok"][1].sum().item()) > 0

        only_b_later = [
            {"peptide": "AAAAA"},
            {"peptide": "CCCCC", "mhc_b": "IQRTPKIQVY"},
        ]
        res_b = collate_dict_batch(only_b_later)
        assert "mhc_a_tok" not in res_b
        assert "mhc_b_tok" in res_b
        assert int(res_b["mhc_b_tok"][0].sum().item()) == 0
        assert int(res_b["mhc_b_tok"][1].sum().item()) > 0

        split_chains = [
            {"peptide": "AAAAA", "mhc_b": "IQRTPKIQVY"},
            {"peptide": "CCCCC", "mhc_a": "MAVMAPRTL"},
        ]
        res_split = collate_dict_batch(split_chains)
        assert "mhc_a_tok" in res_split and "mhc_b_tok" in res_split
        assert int(res_split["mhc_a_tok"][0].sum().item()) == 0
        assert int(res_split["mhc_a_tok"][1].sum().item()) > 0
        assert int(res_split["mhc_b_tok"][0].sum().item()) > 0
        assert int(res_split["mhc_b_tok"][1].sum().item()) == 0

    @pytest.mark.parametrize("placeholder", [None, "", "   ", *sorted(OPTIONAL_MISSING_SEQ_TOKENS)])
    def test_missing_chain_placeholders_match_absent_key(self, placeholder):
        with_placeholder = [
            {"peptide": "AAAAA", "mhc_a": placeholder, "mhc_b": placeholder},
            {"peptide": "CCCCC", "mhc_a": "MAVMAPRTL", "mhc_b": "IQRTPKIQVY"},
        ]
        with_omitted = [
            {"peptide": "AAAAA"},
            {"peptide": "CCCCC", "mhc_a": "MAVMAPRTL", "mhc_b": "IQRTPKIQVY"},
        ]
        res_ph = collate_dict_batch(with_placeholder)
        res_om = collate_dict_batch(with_omitted)
        for key in ("pep_tok", "mhc_a_tok", "mhc_b_tok"):
            assert torch.equal(res_ph[key], res_om[key])

        all_missing = [
            {"peptide": "AAAAA", "mhc_a": placeholder, "mhc_b": placeholder},
            {"peptide": "CCCCC"},
        ]
        res_none = collate_dict_batch(all_missing)
        assert "mhc_a_tok" not in res_none
        assert "mhc_b_tok" not in res_none

    def test_all_permutations_only_permute_tensors_and_lists(self):
        rows = [
            {
                "peptide": "SIINFEKL",
                "mhc_class": "I",
                "bind_value": 50.0,
                "bind_qual": -1,
                "elution_label": 1.0,
            },
            {
                "peptide": "GILGFVFTL",
                "mhc_a": "MAVMAPRTL",
                "mhc_b": "NONE",
                "mhc_class": "I",
                "t_half": 2.0,
                "t_half_qual": 1,
                "tcell_label": 0.0,
            },
            {
                "peptide": "PKYVKQNTLKLAT",
                "mhc_a": None,
                "mhc_b": "IQRTPKIQVY",
                "mhc_class": "II",
                "bind_value": 0.0,
                "bind_qual": 0,
                "tcell_label": 1.0,
            },
        ]
        base = collate_dict_batch(rows)
        base_top_keys = set(base.keys())
        base_target_keys = set(base["targets"].keys())
        base_mask_keys = set(base["target_masks"].keys())
        base_qual_keys = set(base["target_quals"].keys())

        for perm in itertools.permutations(range(len(rows))):
            perm_rows = [rows[i] for i in perm]
            perm_idx = torch.tensor(list(perm), dtype=torch.long)
            out = collate_dict_batch(perm_rows)

            assert set(out.keys()) == base_top_keys
            assert set(out["targets"].keys()) == base_target_keys
            assert set(out["target_masks"].keys()) == base_mask_keys
            assert set(out["target_quals"].keys()) == base_qual_keys

            assert out["mhc_class"] == [base["mhc_class"][i] for i in perm]
            for key, base_val in base.items():
                if isinstance(base_val, torch.Tensor):
                    assert torch.equal(out[key], base_val[perm_idx]), f"Mismatch for {key}"
            for dict_key in ("targets", "target_masks", "target_quals"):
                for name, base_tensor in base[dict_key].items():
                    assert torch.equal(out[dict_key][name], base_tensor[perm_idx]), (
                        f"Mismatch for {dict_key}[{name}]"
                    )

    def test_empty_batch_rejected(self):
        with pytest.raises(ValueError, match="empty batch"):
            collate_dict_batch([])

    @pytest.mark.parametrize(
        "rows,expected_row",
        [
            ([{"mhc_a": "AAA"}, {"peptide": "CCCCC"}], 0),
            ([{"peptide": "CCCCC"}, {"mhc_a": "AAA"}], 1),
            ([{"mhc_a": "AAA"}, {"mhc_b": "CCC"}], 0),
            ([{"peptide": None}, {"peptide": "CCCCC"}], 0),
            ([{"peptide": "CCCCC"}, {"peptide": None}], 1),
            ([{"peptide": "CCCCC"}, {"peptide": ""}], 1),
            ([{"peptide": "CCCCC"}, {"peptide": "   "}], 1),
            ([{"peptide": "CCCCC"}, {"peptide": 123}], 1),
        ],
    )
    def test_inconsistent_or_missing_required_peptide_rejected(self, rows, expected_row):
        with pytest.raises(ValueError, match=f"Row {expected_row}.*peptide"):
            collate_dict_batch(rows)


# ---------------------------------------------------------------------------
# Issue #252: Consistent non-finite measurement policy across both collators
# ---------------------------------------------------------------------------


class TestAudit252NonFiniteMeasurements:
    """Issue #252: non-finite values fail loudly with field/row info in both collators."""

    def test_repro_252_rejected_in_both_collators(self):
        rows = [
            PrestoSample(peptide="AAAAA", bind_value=float("nan"), kon=float("inf")),
            PrestoSample(peptide="CCCCC", bind_value=2.0, kon=1.0),
        ]
        with pytest.raises(ValueError, match=r"Row 0 field 'bind_value' must be finite"):
            PrestoCollator()(rows)

        dict_rows = [
            {"peptide": "AAAAA", "bind_value": float("nan"), "kon": float("inf")},
            {"peptide": "CCCCC", "bind_value": 2.0, "kon": 1.0},
        ]
        with pytest.raises(ValueError, match=r"Row 0 field 'bind_value' must be finite"):
            collate_dict_batch(dict_rows)

        # Also check kon=inf alone when bind_value is valid.
        kon_rows = [
            PrestoSample(peptide="AAAAA", bind_value=2.0, kon=float("inf")),
            PrestoSample(peptide="CCCCC", bind_value=2.0, kon=1.0),
        ]
        with pytest.raises(ValueError, match=r"Row 0 field 'kon' must be finite"):
            PrestoCollator()(kon_rows)
        with pytest.raises(ValueError, match=r"Row 0 field 'kon' must be finite"):
            collate_dict_batch(
                [
                    {"peptide": "AAAAA", "bind_value": 2.0, "kon": float("inf")},
                    {"peptide": "CCCCC", "bind_value": 2.0, "kon": 1.0},
                ]
            )

    @pytest.mark.parametrize("spec", TARGET_SPECS, ids=[s.task_name for s in TARGET_SPECS])
    @pytest.mark.parametrize(
        "bad_value",
        [float("nan"), float("inf"), float("-inf")],
        ids=["nan", "pos_inf", "neg_inf"],
    )
    def test_all_target_specs_reject_nan_and_both_infinities(self, spec, bad_value):
        field = spec.sample_field
        samples = [
            PrestoSample(peptide="AAAAA", **{field: 1.0}),
            PrestoSample(peptide="CCCCC", **{field: bad_value}),
        ]
        with pytest.raises(ValueError, match=rf"Row 1 field '{field}' must be finite"):
            PrestoCollator()(samples)

        dict_rows = [
            {"peptide": "AAAAA", field: 1.0},
            {"peptide": "CCCCC", field: bad_value},
        ]
        with pytest.raises(ValueError, match=rf"Row 1 field '{field}' must be finite"):
            collate_dict_batch(dict_rows)

    def test_transform_and_float32_overflow_rejected_in_both_collators(self):
        # t_half * 60.0 overflows float64 to inf.
        with pytest.raises(ValueError, match=r"Row 0 field 't_half' produced non-finite"):
            PrestoCollator()([PrestoSample(peptide="AAAAA", t_half=1e308)])
        with pytest.raises(ValueError, match=r"Row 0 field 't_half' produced non-finite"):
            collate_dict_batch([{"peptide": "AAAAA", "t_half": 1e308}])

        # Value finite in float64 but overflows float32 target tensor.
        with pytest.raises(ValueError, match=r"Row 0 field 'bind_value' produced non-finite"):
            PrestoCollator()([PrestoSample(peptide="AAAAA", bind_value=1e40)])
        with pytest.raises(ValueError, match=r"Row 0 field 'bind_value' produced non-finite"):
            collate_dict_batch([{"peptide": "AAAAA", "bind_value": 1e40}])

    def test_auxiliary_sample_numeric_fields_reject_non_finite(self):
        collator = PrestoCollator()

        with pytest.raises(ValueError, match=r"Row 0 field 'tcell_label' must be finite"):
            collator(
                [
                    PrestoSample(
                        peptide="AAAAA",
                        tcell_label=float("nan"),
                        use_tcell_pathway_mil=True,
                    )
                ]
            )

        with pytest.raises(ValueError, match=r"Row 0 field 'mil_bag_weight' must be finite"):
            collator(
                [
                    PrestoSample(
                        peptide="AAAAA",
                        elution_label=1.0,
                        mil_bag_weight=float("inf"),
                    )
                ]
            )

        with pytest.raises(ValueError, match=r"Row 0 field 'bind_target_log10' must be finite"):
            collator([PrestoSample(peptide="AAAAA", bind_target_log10=float("-inf"))])

        with pytest.raises(
            ValueError, match=r"Row 0 field 'tcell_culture_duration_hours' must be finite"
        ):
            collator([PrestoSample(peptide="AAAAA", tcell_culture_duration_hours=float("inf"))])

        # Direct calls to internal target helpers enforce the same policy.
        with pytest.raises(ValueError, match=r"Row 0 field 'bind_value' must be finite"):
            collator._collate_binding_measurement_targets(
                [PrestoSample(peptide="AAAAA", bind_value=float("nan"))]
            )
        with pytest.raises(ValueError, match=r"Row 0 field 'tcr_evidence_label' must be finite"):
            collator._collate_tcr_evidence_targets(
                [PrestoSample(peptide="AAAAA", tcr_evidence_label=float("inf"))]
            )

    def test_nulls_masked_and_valid_zeros_active_and_finite_in_both_collators(self):
        zero_kwargs = {spec.sample_field: 0.0 for spec in TARGET_SPECS}
        null_kwargs = {spec.sample_field: None for spec in TARGET_SPECS}

        typed_batch = PrestoCollator()(
            [
                PrestoSample(peptide="AAAAA", **zero_kwargs),
                PrestoSample(peptide="CCCCC", **null_kwargs),
            ]
        )
        dict_batch = collate_dict_batch(
            [
                {"peptide": "AAAAA", **zero_kwargs},
                {"peptide": "CCCCC", **null_kwargs},
            ]
        )

        for spec in TARGET_SPECS:
            typed_target = typed_batch.targets[spec.task_name]
            typed_mask = typed_batch.target_masks[spec.task_name]
            dict_target = dict_batch["targets"][spec.task_name]
            dict_mask = dict_batch["target_masks"][spec.task_name]

            assert torch.isfinite(typed_target).all()
            assert torch.isfinite(dict_target).all()
            assert typed_mask.tolist() == [1.0, 0.0]
            assert dict_mask.tolist() == [1.0, 0.0]
            assert torch.equal(typed_target, dict_target)
            assert torch.equal(typed_mask, dict_mask)

            expected_zero = spec.transform(0.0) if spec.transform is not None else 0.0
            assert math.isclose(float(typed_target[0].item()), expected_zero, rel_tol=1e-6)
            assert float(typed_target[1].item()) == 0.0

        # All-null batch omits all target tensors in both collators.
        all_null_typed = PrestoCollator()([PrestoSample(peptide="AAAAA", **null_kwargs)])
        all_null_dict = collate_dict_batch([{"peptide": "AAAAA", **null_kwargs}])
        for spec in TARGET_SPECS:
            assert spec.task_name not in all_null_typed.targets
            assert spec.task_name not in all_null_typed.target_masks
            assert spec.task_name not in all_null_dict["targets"]
            assert spec.task_name not in all_null_dict["target_masks"]


# ---------------------------------------------------------------------------
# Issue #253: Shared T-cell pathway MIL eligibility & explicit dict rejection
# ---------------------------------------------------------------------------


class TestAudit253TcellPathwayMilEligibility:
    """Issue #253: bag-only T-cell labels never become direct row targets."""

    def test_repro_253_mixed_batch_typed_suppresses_and_dict_rejects(self):
        xs = [
            dict(peptide="AAA", tcell_label=1.0, use_tcell_pathway_mil=True),
            dict(peptide="CCCC", tcell_label=0.0),
        ]

        collator = PrestoCollator()
        samples = [PrestoSample(**x) for x in xs]
        targets, masks = collator._collate_targets(samples)
        assert masks["tcell"].tolist() == [0.0, 1.0]
        assert targets["tcell"].tolist() == [0.0, 0.0]

        batch = collator(samples)
        assert batch.tcell_mask is not None
        assert batch.tcell_mask.tolist() == [0.0, 1.0]
        assert batch.tcell_mil_bag_label is not None
        assert batch.tcell_mil_bag_label.tolist() == [1.0]
        assert batch.tcell_mil_bag_sample_indices == [0]

        # Dictionary interface does not construct MIL bags, so it rejects explicitly.
        with pytest.raises(ValueError, match=r"Row 0.*use_tcell_pathway_mil=True"):
            collate_dict_batch(xs)

    def test_mixed_batch_with_bag_only_row_later_in_batch(self):
        xs = [
            dict(
                peptide="CCCC",
                tcell_label=1.0,
                tcell_assay_method="ELISPOT",
                use_tcell_pathway_mil=False,
            ),
            dict(
                peptide="AAA",
                tcell_label=0.0,
                tcell_assay_method="ELISPOT",
                use_tcell_pathway_mil=True,
            ),
        ]

        batch = PrestoCollator()([PrestoSample(**x) for x in xs])
        assert batch.tcell_mask is not None
        assert batch.tcell_mask.tolist() == [1.0, 0.0]
        assert batch.tcell_label is not None
        assert batch.tcell_label.tolist() == [1.0, 0.0]
        assert batch.target_masks["tcell_assay_method"].tolist() == [1.0, 0.0]
        assert batch.tcell_mil_bag_label is not None
        assert batch.tcell_mil_bag_label.tolist() == [0.0]
        assert batch.tcell_mil_bag_sample_indices == [1]

        with pytest.raises(ValueError, match=r"Row 1.*use_tcell_pathway_mil=True"):
            collate_dict_batch(xs)

    def test_entirely_bag_only_batch(self):
        xs = [
            dict(peptide="AAA", tcell_label=1.0, use_tcell_pathway_mil=True),
            dict(peptide="CCCC", tcell_label=0.0, use_tcell_pathway_mil=True),
        ]

        batch = PrestoCollator()([PrestoSample(**x) for x in xs])
        assert batch.tcell_label is None
        assert batch.tcell_mask is None
        assert "tcell" not in batch.targets
        assert "tcell" not in batch.target_masks
        assert "tcell" not in batch.raw_targets
        assert batch.tcell_mil_bag_label is not None
        assert batch.tcell_mil_bag_label.tolist() == [1.0, 0.0]
        assert batch.tcell_mil_bag_sample_indices == [0, 1]

        with pytest.raises(ValueError, match=r"Row 0.*use_tcell_pathway_mil=True"):
            collate_dict_batch(xs)

    def test_dict_batch_rejects_mil_flag_even_without_tcell_label_and_accepts_direct_only(self):
        with pytest.raises(ValueError, match=r"Row 0.*use_tcell_pathway_mil=True"):
            collate_dict_batch([{"peptide": "AAA", "use_tcell_pathway_mil": True}])

        direct_xs = [
            {"peptide": "AAA", "tcell_label": 1.0, "use_tcell_pathway_mil": False},
            {"peptide": "CCCC", "tcell_label": 0.0},
            {"peptide": "DDDD"},
        ]
        typed = PrestoCollator()([PrestoSample(**x) for x in direct_xs])
        dict_out = collate_dict_batch(direct_xs)

        assert typed.tcell_mil_bag_label is None
        assert typed.tcell_label is not None and typed.tcell_mask is not None
        assert torch.equal(dict_out["tcell_label"], typed.tcell_label)
        assert torch.equal(dict_out["tcell_mask"], typed.tcell_mask)
        assert dict_out["tcell_mask"].tolist() == [1.0, 1.0, 0.0]
