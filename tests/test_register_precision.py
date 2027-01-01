"""Numerical contract for autocast, checkpoint replay and unscaled optimizer steps."""

import random

import pytest
import torch

from presto.models.v8_config import _segment_logsumexp_and_softmax
from presto.tests.test_shared_bank_50x_negatives import (
    _make_model,
    _make_sample_rows,
    _tiny_proteome,
)
from presto.training import train_v8
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine


def test_bf16_register_replay_and_loss_boundaries():
    torch.manual_seed(93)
    model = _make_model().train()
    bank = SharedBankNegativeEngine(
        OnTheFlyElutionDecoySampler(
            proteins_by_id=_tiny_proteome(),
            k_uniform=4,
            k_same_protein=0,
            k_hard=0,
            apply_to_all_elution_positives=True,
        ),
        k_neg=16,
        k_hard=4,
        bank_size_per_class=24,
        n_disjoint_sets=8,
    ).build_collated_bank(
        _make_sample_rows(), model, random.Random(303), step=1, total_steps=100, training=False
    )
    assert bank is not None and bank.pos_collated is not None
    head = model.q0_sliding_head
    assert head is not None and head.core_norm is not None
    residual_types = []
    hook = head.core_norm.register_forward_pre_hook(
        lambda module, inputs: residual_types.append(inputs[0].dtype)
    )
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            main = model.forward_collated(bank.pos_collated, return_shared_bank_cache=True)
            scores = model.forward_shared_bank_decoys(
                bank,
                main_out=main,
                cache_indexed_by_pos_slot=True,
                pair_chunk_size=7,
                pres_chunk_size=11,
            )
            info = main["q0"]["reg_info"]
            for key in ("cand_probs", "cand_log_probs", "reg_entropy", "cand_energies"):
                assert info[key].dtype == torch.float32
                assert torch.isfinite(info[key]).all()
            n_forward = len(residual_types)
            loss = scores["neg_obs_logits"].float().square().mean() + info["reg_entropy"].mean()
        loss.backward()
    finally:
        hook.remove()
    assert len(residual_types) > n_forward > 0
    assert set(residual_types) == {torch.bfloat16}
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.dtype == torch.float32 and torch.isfinite(g).all() for g in grads)


def test_extreme_censored_losses_and_segmented_softmax_under_autocast():
    x = torch.tensor([-1000.0, -1000.01, 1000.0, -1000.0], requires_grad=True)
    pred = torch.tensor([120.0, -120.0, 0.125], dtype=torch.bfloat16, requires_grad=True)
    lv = torch.tensor([-100.0, 100.0, -1.0], dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        partition, weights = _segment_logsumexp_and_softmax(x, torch.tensor([0, 0, 1, 1]), 2)
        censored = train_v8.heteroscedastic_tobit_loss(
            pred, lv, torch.zeros(3), torch.tensor([-1, 1, 0])
        )
        assert censored.dtype == weights.dtype == partition.dtype == torch.float32
        assert torch.isfinite(censored).all()
        assert weights[0] > weights[1] > 0
        torch.testing.assert_close(weights.view(2, 2).sum(-1), torch.ones(2))
    (partition.sum() + censored.sum()).backward()
    for value in (x, pred, lv):
        assert value.grad is not None and torch.isfinite(value.grad).all()


@pytest.mark.parametrize("bad", ["loss", "gradient"])
def test_nonfinite_unscaled_step_cannot_change_parameters_or_adam_state(monkeypatch, bad):
    from presto.training import step
    from presto.training.losses import ChunkResult

    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters())
    parameter = next(model.parameters())
    before = parameter.detach().clone()

    def fake_chunk(*args, **kwargs):
        scalar = parameter.flatten()[0]
        if bad == "loss":
            loss = scalar + float("nan")
        else:
            loss = (scalar - scalar.detach()).sqrt()
        return ChunkResult(loss, {"loss_total": float(loss.detach())}, None, None)

    monkeypatch.setattr(step, "compute_training_chunk", fake_chunk)
    with pytest.raises(FloatingPointError, match="before optimizer update"):
        train_v8.train_step_v8(model, optimizer, _make_sample_rows())
    assert not optimizer.state
    assert parameter.grad is None
    torch.testing.assert_close(parameter, before, rtol=0, atol=0)


@torch.no_grad()
def test_model_and_ensemble_preserve_primary_alias_and_order():
    from dataclasses import replace

    from presto.models.ensemble import PrestoEnsemble

    model = _make_model().eval()
    first, second, third = _make_sample_rows()[:3]
    rows = [first, replace(second, endpoint="ic50", unit="nM", value=100.0), third]
    for predictor in (model, PrestoEnsemble([model]).eval()):
        for subset in ([], rows[:1], rows):
            out = predictor.forward_batch(subset, compute_receptors=False)
            assert out["n"] == len(subset)
            assert out["primary_values"] is out["primary_mu"]
            assert out["primary_mu"].shape == out["primary_log_var"].shape == (len(subset),)
            assert out["primary_mu"].dtype == next(model.parameters()).dtype
            assert out["primary_mu"].device == next(model.parameters()).device
        mixed = predictor.forward_batch(rows, compute_receptors=False)
        permuted = predictor.forward_batch(rows[::-1], compute_receptors=False)
        for key in ("primary_mu", "primary_log_var"):
            torch.testing.assert_close(mixed[key], permuted[key].flip(0), atol=1e-5, rtol=1e-5)
    assert model.forward_peptide_ms_batch([])["primary_values"].shape == (0,)
    for subset in ([], rows):
        surface = model.forward_batch(subset, surface_only=True)
        assert "primary_mu" not in surface and "primary_values" not in surface
        assert surface["row_log_n_surface"] is surface["row_pres_mu"]
    cached = model.forward_batch(rows, return_shared_bank_cache=True, return_aux_cache=True)
    assert "_sb_cache" in cached and "_aux_cache" in cached
    assert cached["primary_values"] is cached["primary_mu"]


def test_grouped_readouts_reject_invalid_row_maps():
    from presto.models.batch_outputs import grouped_primary_fields

    for groups, message in (([[0, 0]], "repeated"), ([[-1, 0]], "Invalid"), ([[0]], "cover")):
        values = [torch.zeros(len(g)) for g in groups]
        with pytest.raises(ValueError, match=message):
            grouped_primary_fields(2, groups, values, values, dtype=torch.float32)
