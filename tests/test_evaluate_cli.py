"""Tests for evaluation CLI metrics."""

import json
from types import SimpleNamespace

import torch


def test_evaluate_synthetic_outputs_retrieval_metrics(tmp_path, capsys):
    from presto.cli.evaluate import cmd_evaluate_synthetic
    from presto.legacy.presto import Presto

    checkpoint = tmp_path / "model.pt"
    model = Presto(d_model=64, n_layers=2, n_heads=4)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {"d_model": 64, "n_layers": 2, "n_heads": 4},
        },
        checkpoint,
    )

    args = SimpleNamespace(
        checkpoint=str(checkpoint),
        batch_size=8,
        d_model=None,
        n_layers=None,
        n_heads=None,
        n_binding=20,
        n_elution=20,
        n_tcr=200,
        data_dir=str(tmp_path / "data"),
        seed=11,
        device="cpu",
        json=True,
    )

    code = cmd_evaluate_synthetic(args)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "val_loss" in payload
    assert "tcell_auroc" in payload
    assert "elution_auroc" in payload
    assert "retrieval_n" in payload
    assert "recall_at_1" in payload
    assert "recall_at_5" in payload
    assert "recall_at_10" in payload


def test_binary_auc_handles_ties_and_is_order_invariant():
    """Regression #174: tied scores get half credit regardless of row order."""
    import itertools
    import pytest
    from presto.cli.evaluate import _binary_auc

    assert _binary_auc([1, 0], [0.5, 0.5]) == pytest.approx(0.5)
    assert _binary_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert _binary_auc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)

    # Partial ties: verify exact value (0.875) and invariance across all 24 permutations
    pairs = [(1, 0.9), (0, 0.5), (1, 0.5), (0, 0.1)]
    for perm in itertools.permutations(pairs):
        ys = [y for y, _ in perm]
        ss = [s for _, s in perm]
        assert _binary_auc(ys, ss) == pytest.approx(0.875)
