"""Measured and counterfactual coreceptor context in the staged assay head."""

from dataclasses import replace

import pytest
import torch

from presto.data.modular import Context, TargetScale
from presto.models.presto import Presto
from presto.training.modular import initialize_from_checkpoint, save_checkpoint, train_step
from .test_presto_omni_v35 import _make_config, _tc_obs


def typed_row(cls, receptor, value=1.0):
    row = _tc_obs(f"{cls}-{receptor}-{value}", "AAAAAAAAAAA", cls, value)
    return replace(row, context=Context(coreceptor=receptor))


@pytest.mark.parametrize(("aligned", "shared"), [(False, False), (True, False), (True, True)])
def test_coreceptor_swap_matches_assay_and_preserves_reference(tmp_path, aligned, shared):
    old = replace(_make_config(), tcell_register_aligned_supply=aligned, dropout=0.0)
    if shared:
        old = replace(
            old, endpoints=(*old.endpoints, "tcr_response"), auxiliary_context=("tcr_pairing",)
        )
    parent = Presto(old).eval()
    with torch.no_grad():
        parent.tcell_staged_head.context_proj.weight.normal_()
    assert "tcell_class_coreceptor" not in old.to_dict()
    checkpoint = tmp_path / "parent.pt"
    save_checkpoint(
        checkpoint, parent, {ep: TargetScale(0.0, 1.0, 10) for ep in ("ic50", "half_life")}
    )
    model = Presto(replace(old, tcell_class_coreceptor=True)).eval()
    initialize_from_checkpoint(model, checkpoint, allow_interaction_expansion=True)
    rows = [typed_row(c, r) for c in ("I", "II") for r in ("CD4", "CD8")]
    with torch.no_grad():
        for new, before in zip(model(rows), parent(rows), strict=True):
            torch.testing.assert_close(new.value, before.value, atol=0, rtol=0)
        for weights in model.tcell_staged_head.coreceptor_offsets.values():
            weights.normal_()
    head = model.tcell_staged_head
    predictions = model(rows)
    for cls, actual, swapped, a, b in (
        ("I", "CD8", "CD4", 1, 0),
        ("II", "CD4", "CD8", 2, 3),
    ):
        model.zero_grad(set_to_none=True)
        synthetic = head.swapped_coreceptor_logit(predictions[a].value, cls, actual, swapped)
        torch.testing.assert_close(synthetic, predictions[b].value)
        torch.testing.assert_close(predictions[a].reference_value, predictions[b].reference_value)
        synthetic.backward()
        assert [n for n, p in model.named_parameters() if p.grad is not None] == [
            f"tcell_staged_head.coreceptor_offsets.{cls}"
        ]


def test_synthetic_votes_apply_only_to_measured_concordant_positive_assays():
    model = Presto(replace(_make_config(), tcell_class_coreceptor=True, dropout=0.0))
    i, ii = typed_row("I", "CD8"), typed_row("II", "CD4")
    rows = [
        i,
        ii,
        typed_row("I", "CD4"),
        typed_row("II", "CD8"),
        typed_row("II", "CD4", 0),
        *(typed_row("I", receptor) for receptor in ("both", "neither", "unknown")),
        replace(i, context=Context(coreceptor="unknown", coreceptor_override="CD8")),
        replace(i, mhc=(replace(i.mhc[0], class_override="I"),)),
    ]
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    parts = train_step(model, opt, rows, {}, tcell_coreceptor_swap_prob=1.0)["loss_parts"]
    assert parts["tcell_coreceptor_synthetic_n"] == 2
    assert parts["tcell_coreceptor_synthetic_loss"] > 0
    assert "tcell_coreceptor_synthetic_n" not in train_step(model, opt, rows, {})["loss_parts"]
    with pytest.raises(ValueError, match="held-out"):
        train_step(model, opt, [replace(i, split="validation")], {}, tcell_coreceptor_swap_prob=1.0)


def test_training_can_learn_opposite_receptor_orderings():
    torch.manual_seed(29)
    model = Presto(replace(_make_config(), tcell_class_coreceptor=True, dropout=0.0))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    rows = [typed_row("I", "CD8"), typed_row("II", "CD4")]
    for _ in range(3):
        train_step(model, opt, rows, {}, tcell_coreceptor_swap_prob=1.0)
    with torch.no_grad():
        i8, ii4, i4, ii8 = model.eval()([*rows, typed_row("I", "CD4"), typed_row("II", "CD8")])
    assert i8.value > i4.value and ii4.value > ii8.value
