"""Behavior of the shared training and standalone validation paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from presto.training import isolated_assay_eval as assays


def test_panel_failure_preserves_mixed_mode_and_gradients():
    class Failing(torch.nn.Sequential):
        def forward_batch(self, rows, *, compute_receptors):
            assert not torch.is_grad_enabled()
            assert not self.training
            assert not compute_receptors
            raise RuntimeError("panel failed")

    model = Failing(torch.nn.Dropout(), torch.nn.Linear(1, 1))
    model[1].eval()
    row = SimpleNamespace(value=1.0, peptide="AAAAAAA", mhc=(object(),))
    with pytest.raises(RuntimeError, match="panel failed"):
        assays.evaluate_native_tcell_panel(model, [row])
    assert torch.is_grad_enabled()
    assert model.training and model[0].training and not model[1].training


@pytest.mark.parametrize(
    "value, expected",
    [(None, "pending"), (float("nan"), "pending"), (0.0, "evaluated"), (0.096, "evaluated")],
)
def test_holdout_uses_the_reported_probe_key(value, expected):
    from presto.training.validation_probes import update_holdout_coverage

    coverage = {"paired_dia_vs_dda_val": "pending"}
    update_holdout_coverage(coverage, {"wave11_probes": {"paired_dia_vs_dda_val_spearman": value}})
    assert coverage == {"paired_dia_vs_dda_val": expected}


def test_training_and_standalone_share_disjoint_cohorts(monkeypatch):
    from presto.training import validation_panels as panels

    calls = []

    def build(pool, sampler, **spec):
        return [{"pool": pool, "seed": spec["seed"]}]

    def record(model, rows, *, batch_size):
        calls.append((rows[0]["pool"], batch_size))
        return {"seed": rows[0]["seed"]}

    monkeypatch.setattr(assays, "build_v16_largen_elution_suite", build)
    monkeypatch.setattr(assays, "build_v16_multiallele_elution_suite", build)
    monkeypatch.setattr(assays, "evaluate_largen_elution_suite", record)
    monkeypatch.setattr(assays, "evaluate_multiallele_elution_suite", record)
    for batch in (1024, 512):
        calls.clear()
        selected = panels.disjoint_elution(
            "first", "second", object(), single_batch=batch, multi_batch=batch // 2
        )
        results = panels.evaluate_panels(None, selected)
        assert calls == [
            ("first", batch),
            ("second", batch),
            ("first", batch // 2),
            ("second", batch // 2),
        ]
        assert {key: v["seed"] for key, v in results.items()} == {
            "v16_disjoint_elution_i_val": 202612291,
            "v16_disjoint_elution_ii_val": 202612292,
            "v16_disjoint_multiallele_elution_i_val": 202612293,
            "v16_disjoint_multiallele_elution_ii_val": 202612294,
        }
    empty = panels.disjoint_assays({}, include_human_subset=True)
    assert panels.evaluate_panels(None, empty) == {}
    assert panels.evaluate_panels(None, empty, include_empty=True) == {
        "v16_nonoverlap_cls2_ba_val": {},
        "v16_disjoint_tcell_i_val": {},
        "v16_disjoint_tcell_i_human_8_15_val": {},
        "v16_disjoint_tcell_ii_val": {},
    }
    with pytest.raises(ValueError, match="Duplicate"):
        panels.evaluate_panels(None, empty + empty)


def test_scalar_output_alignment():
    from presto.training.validation import score_rows

    class Short(torch.nn.Module):
        def forward_batch(self, rows, **kwargs):
            return {"primary_mu": torch.ones(1)}

    with pytest.raises(ValueError, match="scalar primary_mu"):
        score_rows(Short(), [1, 2], output="primary_mu")


class ProbeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward_batch(self, rows, *, compute_receptors):
        assert not self.training and not torch.is_grad_enabled()
        self.batches.append(len(rows))
        values = torch.tensor([float(r.observation_id) for r in rows])
        return {"primary_values": values, "primary_mu": values}

    def predict_ms_intensity_component(self, peptides, *, paradigm, ms_assay):
        assert not self.training and not torch.is_grad_enabled()
        if paradigm == "dda":
            return torch.zeros(len(peptides)), None
        return torch.tensor([float(p) for p in peptides]), None


def test_probe_cohorts_and_missing_labels():
    from presto.data.modular import Observation
    from presto.training.validation_probes import ProbeRows, evaluate_probes

    def rt(i, group, unseen, value):
        return Observation(
            observation_id=str(i),
            source="test",
            peptide="AAAAAAAA",
            endpoint="ms_quantity:retention_time",
            value=value,
            provenance={"run_group_id": group, "unseen_study_val": unseen},
        )

    whole = [rt(i, "a", True, i) for i in range(10)]
    mixed = [rt(i, "b", i < 10, -i) for i in range(15)]
    missing = [rt(i, "c", True, i if i else None) for i in range(10)]
    model = ProbeModel()
    rec = evaluate_probes(model, ProbeRows(physical=whole + mixed + missing))
    assert model.batches == [10, 15, 10]
    assert rec == {
        "wave10_probes": {},
        "wave11_probes": {"rt_val_within_run_spearman": 0.0, "rt_unseen_study_val_spearman": 0.0},
    }
    assert model.training


def test_paired_centering_and_coverage():
    from presto.training.validation_probes import (
        ProbeRows,
        evaluate_probes,
        update_holdout_coverage,
    )

    # Instrument offsets run in opposite directions. Within both groups, ranks agree.
    pairs = [
        ("1", 101.0),
        ("101", 1.0, {"device": "b"}, {}),
        ("2", 102.0),
        ("102", 2.0, {"device": "b"}, {}),
    ]
    rec = evaluate_probes(ProbeModel(), ProbeRows(paired=pairs))
    assert rec["wave11_probes"] == {"paired_dia_vs_dda_val_spearman": 1.0}
    coverage = {}
    update_holdout_coverage(coverage, rec)
    assert coverage == {"paired_dia_vs_dda_val": "evaluated"}


def test_capped_scores_and_target_masks():
    from presto.training.validation_probes import ProbeRows, evaluate_probes

    ms1 = [
        SimpleNamespace(observation_id=i, value=i % 2, provenance={"ms1_intensity_z": i})
        for i in range(1025)
    ]
    for row in ms1[2:]:
        row.value = None
    model = ProbeModel()
    rec = evaluate_probes(model, ProbeRows(ms1=ms1))
    assert model.batches == [256] * 4
    assert rec == {"wave10_probes": {"ms1_val_auroc": 1.0, "ms1_val_intensity_spearman": 1.0}}


def test_holdout_history_is_stable_and_recoverable():
    from presto.training.validation_probes import record_holdout_coverage, update_holdout_coverage

    initial = {
        "paired_dia_vs_dda_val": "pending",
        "cross_species_holdout": {"status": "pending", "cohorts": ["a"]},
    }
    manifest = {"holdout_coverage": dict(initial)}
    first = {"release_gates": {"gate3_generalization": {}}, "isolated_binding": {"observations": 4}}
    second = {
        "release_gates": {"gate3_generalization": {}},
        "wave11_probes": {"paired_dia_vs_dda_val_spearman": 0.0},
        "cross_species_val": {"a": 0.0},
    }
    record_holdout_coverage(manifest, first)
    record_holdout_coverage(manifest, second)
    get = first["release_gates"]["gate3_generalization"]["holdout_coverage"]
    assert get["paired_dia_vs_dda_val"] == "pending"
    assert get["cross_species_holdout"]["status"] == "pending"
    restored = dict(initial)
    for record in (first, second):
        update_holdout_coverage(restored, record)
    assert (
        restored
        == manifest["holdout_coverage"]
        == second["release_gates"]["gate3_generalization"]["holdout_coverage"]
    )
    assert restored["cross_species_holdout"] == {"status": "evaluated", "cohorts": ["a"]}
    assert restored["affinity_validation_isolated"] == "evaluated"
