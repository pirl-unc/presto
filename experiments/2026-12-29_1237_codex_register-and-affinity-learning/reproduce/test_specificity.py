"""Unit checks for the paired interaction diagnostic."""

from pathlib import Path
import runpy
import json
import numpy as np

HERE = Path(__file__).resolve().parent
module = runpy.run_path(str(HERE / "compare.py"))


def test_additive_bias_cancels_and_missing_cells_are_excluded():
    signal = np.array([[3.0, 1.0, 2.0], [0.0, 2.0, np.nan], [4.0, 3.0, 9.0]])
    shifted = signal + np.array([1.0, 3.0, 9.0])[:, None] + np.array([5.0, 7.0, 3.0])
    grid = np.stack([signal, shifted], axis=-1)
    d, i, j, h = module['rectangles'](grid)
    assert len(i) == len(j) == len(h) == 5
    np.testing.assert_allclose(d[:, 0], d[:, 1])
    assert np.isclose(module['pcor'](d[:, 0], d[:, 1]), 1)
    assert np.isclose(module['pcor'](d[:, 0], -d[:, 1]), -1)


def test_median_replicates_do_not_inflate_support():
    g = module["panels"](
        np.array([[1.0], [3.0], [2.0], [1.0], [4.0]]),
        np.array([1, 1, 1, 2, 2]),
        np.array([1, 1, 2, 1, 2]),
    )
    assert g.shape == (2, 2, 1)
    assert g[0, 0, 0] == 2
    d, *_ = module["rectangles"](g)
    assert d.tolist() == [[3.0]]


def test_cluster_weights_match_direct_estimate():
    rng = np.random.default_rng(918)
    d, i, j, _ = module["rectangles"](rng.normal(size=(7, 5, 3)))
    draws = module["clustered"](d, i, j, 7)
    cfg = module["CFG"]
    w = np.random.default_rng(cfg["seed"]).multinomial(7, np.full(7, 1 / 7), size=10)
    for k, counts in enumerate(w):
        repeated = np.repeat(d, counts[i] * counts[j], axis=0)
        expected = [module["pcor"](repeated[:, 0], repeated[:, col]) for col in (1, 2)]
        np.testing.assert_allclose(draws[k], expected, atol=1e-12)


def test_frozen_support():
    q = json.loads((HERE.parent / "results/training.json").read_text())["class2"]
    a = q["microarray"]
    assert q["unit"] == {"binary": 457821}
    assert a["peptides"] == a["complete_peptides"]
    assert a["peptides"] * a["alleles"] == a["rows"] == a["distinct_unambiguous_cells"]
    assert a["allele_pairs_with_both_directions"] == 15
    assert q["ic50_training_rectangles"]["eligible_cells"] == 23395


def test_conditional_binary_likelihood_cancels_margins():
    from scipy.special import expit

    s = np.array([[0.3, -0.2], [0.4, 1.7]])
    for logits in (s, s + np.array([[1.0], [2.5]]) + np.array([0.5, -2.0])):
        first = expit(logits)
        second = expit(-logits)
        diagonal = np.prod(first.diagonal()) * np.prod(np.fliplr(second).diagonal())
        off = np.prod(second.diagonal()) * np.prod(np.fliplr(first).diagonal())
        d = module["rectangles"](logits[..., None])[0][0, 0]
        assert np.isclose(d, 1.8)
        assert np.isclose(diagonal / (diagonal + off), expit(d))
