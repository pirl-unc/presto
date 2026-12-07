"""Unit and modular-runner integration tests for synthetic negative layering."""

from __future__ import annotations

import json
import math
import random

import pytest

from presto.data.modular import Context, ContextAssertion, MHCInput, Observation
from presto.data.modular_sources import MANIFEST_VERSION, ObservationIndex, write_observations
from presto.models.modular import ModularConfig
from presto.training.modular_controls import CONTROL_DEFAULTS, validate_controls
from presto.training.modular_run import fit_index
from presto.training.synthetic_negatives import (
    SyntheticNegativeLayerer,
    scheduled_synthetic_fraction,
)

# Synthetic valid MHC groove sequences (deterministic artificial fixtures).
_MHC_I_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSE"
)
_MHC_I_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
)
_MHC_II_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_MHC_II_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTV"
)


def _mhc(cls: str, tag: str) -> MHCInput:
    if cls == "I":
        return MHCInput(_MHC_I_G1, _MHC_I_G2, "I", provenance={"allele": f"HLA-A*02:{tag}"})
    return MHCInput(_MHC_II_G1, _MHC_II_G2, "II", provenance={"allele": f"HLA-DRB1*01:{tag}"})


def _sample_rows() -> list[Observation]:
    mhc_i = _mhc("I", "01")
    mhc_ii = _mhc("II", "01")
    return [
        Observation(
            "b1",
            "fixture",
            "ic50",
            "GILGFVFTL",
            (mhc_i,),
            value=25.0,
            unit="nM",
            qualifier="=",
            split="train",
            group_id="g1",
            provenance={"original_measurement_id": "b1"},
        ),
        Observation(
            "b2",
            "fixture",
            "ic50",
            "NLVPMVATV",
            (mhc_i,),
            value=40.0,
            unit="nM",
            qualifier="=",
            split="train",
            group_id="g2",
            provenance={"original_measurement_id": "b2"},
        ),
        Observation(
            "b3",
            "fixture",
            "ic50",
            "PKYVKQNTLKLAT",
            (mhc_ii,),
            value=30.0,
            unit="nM",
            qualifier="=",
            split="train",
            group_id="g3",
            provenance={"original_measurement_id": "b3"},
        ),
        Observation(
            "e1",
            "fixture",
            "elution_observation",
            "SIINFEKL",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g4",
            provenance={"original_measurement_id": "e1"},
        ),
        Observation(
            "e2",
            "fixture",
            "elution_observation",
            "KPKYVKQNTLKLAT",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g5",
            provenance={"original_measurement_id": "e2"},
        ),
        Observation(
            "t1",
            "fixture",
            "tcell_response",
            "ELAGIGILTV",
            (mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g6",
            provenance={"original_measurement_id": "t1", "coreceptor": "CD8"},
        ),
        Observation(
            "t2",
            "fixture",
            "tcell_response",
            "AAYVKQNTLKLATG",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g7",
            provenance={"original_measurement_id": "t2", "coreceptor": "CD4"},
        ),
    ]


def test_scheduled_synthetic_fraction_cosine_decay_preserves_mean():
    total = 600
    avg = 0.15
    vals = [scheduled_synthetic_fraction(s, total, avg, "cosine_decay") for s in range(total)]
    assert abs(sum(vals) / total - avg) < 1e-3
    assert vals[0] == pytest.approx(avg / 0.70, rel=1e-6)
    assert vals[149] == pytest.approx(avg / 0.70, rel=1e-6)
    assert vals[-1] < vals[0] * 0.22
    assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(total - 1))

    assert scheduled_synthetic_fraction(50, total, avg, "constant") == pytest.approx(avg)
    assert scheduled_synthetic_fraction(50, total, 0.0, "cosine_decay") == 0.0
    with pytest.raises(ValueError, match="unsupported synthetic negative schedule"):
        scheduled_synthetic_fraction(0, total, avg, "linear_ramp")


def test_layerer_adapts_to_batch_composition_without_magic_thresholds():
    rows = _sample_rows()
    # 1. Binding-only, single-class, no KO vocab -> emits binding negatives only.
    bind_only = [r for r in rows if r.endpoint == "ic50" and r.mhc[0].mhc_class == "I"]
    layerer_bind = SyntheticNegativeLayerer(
        bind_only, supported_interventions=(), avg_fraction=0.5, schedule="constant", seed=7
    )
    aug_bind, counts_bind = layerer_bind.augment_batch(
        bind_only, step=0, total_steps=10, rng=random.Random(7)
    )
    assert len(aug_bind) > len(bind_only)
    assert set(counts_bind).issubset({"binding_random", "binding_pocket_scrambled"})
    assert sum(counts_bind.values()) == len(aug_bind) - len(bind_only)

    # 2. Mixed batch with both classes and KO vocab -> emits binding, cross-class, and KO priors.
    layerer_full = SyntheticNegativeLayerer(
        rows,
        supported_interventions=("knockout:B2M", "knockout:CIITA", "knockout:TAP2"),
        avg_fraction=0.60,
        schedule="cosine_decay",
        include_tier2_ko=True,
        include_invariance=True,
        seed=11,
    )
    aug_early, counts_early = layerer_full.augment_batch(
        rows, step=0, total_steps=100, rng=random.Random(11)
    )
    aug_late, counts_late = layerer_full.augment_batch(
        rows, step=99, total_steps=100, rng=random.Random(11)
    )
    assert len(aug_early) > len(aug_late) >= len(rows)
    assert counts_early["binding_random"] + counts_early["binding_pocket_scrambled"] > 0
    assert counts_early["cross_class_mhc_swap"] > 0
    assert any(k.startswith("ko:") for k in counts_early)
    assert sum(counts_late.values()) < sum(counts_early.values())

    # 3. Tier-3 sparing flag controls whether *_spared counterfactuals are emitted.
    elution_only = [r for r in rows if r.endpoint == "elution_observation"]
    layerer_no_inv = SyntheticNegativeLayerer(
        elution_only,
        supported_interventions=("knockout:B2M", "knockout:CIITA"),
        avg_fraction=1.0,
        schedule="constant",
        include_invariance=False,
        seed=13,
    )
    _, counts_no_inv = layerer_no_inv.augment_batch(
        elution_only * 4, step=0, total_steps=10, rng=random.Random(13)
    )
    assert not any("spared" in k for k in counts_no_inv)


def test_validate_controls_synthetic_negative_training():
    assert CONTROL_DEFAULTS["synthetic_negative_training"] is None
    cfg = ModularConfig(endpoints=("ic50",), mhc_classes=("I", "II"))

    validate_controls(
        {
            "synthetic_negative_training": {
                "avg_fraction": 0.15,
                "schedule": "cosine_decay",
                "include_tier2_ko": True,
                "include_invariance": True,
            }
        },
        cfg,
        balance_by=(),
    )
    validate_controls({"synthetic_negative_training": {"avg_fraction": 0.15}}, cfg, balance_by=())

    for bad in (
        {"avg_fraction": 0.0},
        {"avg_fraction": -0.1},
        {"avg_fraction": 1.2},
        {"avg_fraction": 0.15, "schedule": "warmup"},
        {"avg_fraction": 0.15, "include_invariance": "yes"},
        {"avg_fraction": 0.15, "unknown_key": 1},
    ):
        with pytest.raises(ValueError, match="synthetic_negative_training"):
            validate_controls({"synthetic_negative_training": bad}, cfg, balance_by=())


def test_modular_run_with_synthetic_negative_training(tmp_path):
    mhc_i = _mhc("I", "01")
    mhc_ii = _mhc("II", "01")
    train_rows = _sample_rows()
    # Add held-out validation rows with distinct peptides.
    val_rows = [
        Observation(
            "v1",
            "fixture",
            "ic50",
            "FMYSDFHFI",
            (mhc_i,),
            value=80.0,
            unit="nM",
            qualifier="=",
            split="validation",
            group_id="vg1",
            provenance={"original_measurement_id": "v1"},
        ),
        Observation(
            "v2",
            "fixture",
            "elution_observation",
            "VPYVKQNTLKLAT",
            (mhc_ii,),
            value=1.0,
            unit="binary",
            split="validation",
            group_id="vg2",
            provenance={"original_measurement_id": "v2"},
        ),
    ]
    # Keep only endpoints configured in the manifest (ic50 + elution_observation),
    # plus WT absent / KO present context contrast rows required by strict preflight.
    wt_ctx = Context(
        interventions={
            "knockout:B2M": ContextAssertion("absent"),
            "knockout:CIITA": ContextAssertion("absent"),
        }
    )
    ko_rows = [
        Observation(
            "ko_b2m",
            "fixture",
            "elution_observation",
            "YLQPRTFLL",
            (mhc_i,),
            value=0.0,
            unit="binary",
            split="train",
            group_id="g_ko1",
            context=Context(
                interventions={
                    "knockout:B2M": ContextAssertion("present"),
                    "knockout:CIITA": ContextAssertion("absent"),
                }
            ),
            provenance={"original_measurement_id": "ko_b2m"},
        ),
        Observation(
            "ko_ciita",
            "fixture",
            "elution_observation",
            "LKYVKQNTLKLAT",
            (mhc_ii,),
            value=0.0,
            unit="binary",
            split="train",
            group_id="g_ko2",
            context=Context(
                interventions={
                    "knockout:B2M": ContextAssertion("absent"),
                    "knockout:CIITA": ContextAssertion("present"),
                }
            ),
            provenance={"original_measurement_id": "ko_ciita"},
        ),
    ]
    base_train = [
        Observation(
            r.observation_id,
            r.source,
            r.endpoint,
            r.peptide,
            r.mhc,
            value=r.value,
            unit=r.unit,
            qualifier=r.qualifier,
            split=r.split,
            group_id=r.group_id,
            context=wt_ctx,
            provenance=r.provenance,
        )
        for r in train_rows
        if r.endpoint in {"ic50", "elution_observation"}
    ]
    all_rows = base_train + ko_rows + val_rows
    written = write_observations(tmp_path / "rows.jsonl", all_rows)
    manifest = {
        "schema": MANIFEST_VERSION,
        "model": {
            "d_model": 16,
            "n_layers": 1,
            "n_heads": 2,
            "dropout": 0.0,
            "endpoints": ["ic50", "elution_observation"],
            "mhc_classes": ["I", "II"],
            "elution_staging": "affinity_downstream",
            "elution_affinity_endpoint": "ic50",
            "state_mode": "harmonized",
            "state_bottleneck": 4,
            "interventions": ["knockout:B2M", "knockout:CIITA"],
        },
        "training": {
            "batch_size": 5,
            "max_epochs": 4,
            "max_steps": 4,
            "seed": 42,
            "test_policy": "no_test_training_diagnostic",
            "no_test_reason": "synthetic layering unit test",
            "synthetic_negative_training": {
                "avg_fraction": 0.60,
                "schedule": "cosine_decay",
                "include_tier2_ko": True,
                "include_invariance": True,
            },
        },
        "sources": [
            {
                "path": written["path"],
                "sha256": written["sha256"],
                "source": "fixture",
                "population": "artificial",
                "label_policy": "software fixtures only",
                "split_policy": "distinct fixture peptides",
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))

    out_dir = tmp_path / "run"
    summary = fit_index(ObservationIndex(manifest_path), out_dir)
    assert "synthetic_negative_training" in summary
    snt = summary["synthetic_negative_training"]
    assert snt["draw_steps"] == 4
    assert snt["options"]["schedule"] == "cosine_decay"
    assert sum(snt["counts"].values()) > 0
    assert snt["counts"].get("cross_class_mhc_swap", 0) > 0
    assert any(k.startswith("ko:") for k in snt["counts"])
    assert summary["coverage_gate"]["status"] == "passed"
    val_losses = summary["overall_losses"]["validation"]
    assert val_losses and all(
        math.isfinite(v) for v in val_losses.values() if isinstance(v, (int, float))
    )
    history = json.loads((out_dir / "history.json").read_text())
    assert math.isfinite(history[-1]["training_loss"])
