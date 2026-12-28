"""Independent biological capacity and fixed analytical measurements."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from presto.inference.v9_unified import PrestoV9Unified
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.tests.test_register_presentation import observation, small_model


def test_j5_changes_only_biological_capacity() -> None:
    cfg = PrestoV8Config(q0_arch="sliding_softpocket_fixed", dedicated_ms_encoder=True)
    with torch.device("meta"):
        reference = PrestoV8(cfg)
        scaled = PrestoV8(replace(cfg, bio_encoder_size="large"))
    assert len(scaled.encoder.transformer.layers) == 6
    assert scaled.encoder.transformer.layers[0].self_attn.embed_dim == 512
    assert scaled.encoder.embedding.weight.shape == reference.encoder.embedding.weight.shape
    assert 25_000_000 < sum(p.numel() for p in scaled.parameters()) < 35_000_000

    def frozen(m):
        return {k: p.shape for k, p in m.state_dict().items() if not k.startswith("encoder.")}

    assert frozen(reference) == frozen(scaled)
    assert not any("projection." in k for k in reference.encoder.state_dict())
    with pytest.raises(ValueError, match="dedicated_ms_encoder"):
        replace(cfg, bio_encoder_size="large", dedicated_ms_encoder=False)
    with pytest.raises(ValueError, match="bio_encoder_size"):
        replace(cfg, bio_encoder_size="typo")


def test_j5_register_gradient_and_analytical_isolation(tmp_path: Path) -> None:
    torch.manual_seed(42)
    original = small_model()
    model = PrestoV8(replace(original.config, bio_encoder_size="large")).eval()
    fixed = {k: v for k, v in original.state_dict().items() if not k.startswith("encoder.")}
    model.load_state_dict(fixed, strict=False)
    row = observation()
    rows = [replace(row, mhc=(m,)) for m in row.mhc]
    result = model.forward_batch(rows, compute_receptors=False)
    for score in result["row_pres_mu"]:
        grad = torch.autograd.grad(score, model.encoder.input_projection.weight, retain_graph=True)[
            0
        ]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    peptides = [row.peptide, row.peptide[:8], row.peptide]
    signal = model.predict_ms_intensity_component(peptides, paradigm="dia")[0]
    torch.testing.assert_close(
        signal, original.predict_ms_intensity_component(peptides, paradigm="dia")[0]
    )
    signal.sum().backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.ms_backbone.embedding.weight.grad.abs().sum() > 0
    ckpt = tmp_path / "j5.pt"
    torch.save(dict(model_config=asdict(model.config), model_state_dict=model.state_dict()), ckpt)
    restored = PrestoV9Unified.from_checkpoint(ckpt).model
    assert restored.config.bio_encoder_size == "large"
    torch.testing.assert_close(
        restored.forward_batch(rows, compute_receptors=False)["row_pres_mu"], result["row_pres_mu"]
    )


@pytest.mark.parametrize("mode", ["concat_ffn", "add_proj", "hadamard_proj", "gated_add_hadamard"])
def test_project_before_register_expansion(mode):
    from presto.models.presto_v8 import InteractionNode, ZeroAtWTContextModulator

    layer = InteractionNode((32, 32, 32), 32, mode=mode, dropout=0.0)
    context = ZeroAtWTContextModulator(32, 16)
    ids = torch.tensor([0, 0, 0, 1, 2, 2, 2, 2])
    binding = torch.randn(8, 32, requires_grad=True)
    processing = torch.randn(3, 32, requires_grad=True)
    mhc = torch.randn(3, 32, requires_grad=True)
    apc = torch.randn(3, 16, requires_grad=True)
    legacy = context(layer(binding, processing[ids], mhc[ids]), apc[ids])
    packed = context(layer(binding, processing, mhc, candidate_ids=ids), apc, ids)
    torch.testing.assert_close(packed, legacy)
    args = (binding, processing, mhc, apc, *layer.parameters(), *context.parameters())
    g = torch.randn_like(packed)
    torch.testing.assert_close(
        torch.autograd.grad(packed, args, g),
        torch.autograd.grad(legacy, args, g),
        atol=1e-5,
        rtol=1e-5,
    )


def test_ms_gather_matches_per_sequence_lookup_and_gradients():
    from presto.models.presto_v8 import _AA_ASCII_LUT
    import numpy as np

    model = small_model()
    peps = ["AAAAAA", "ACDEFGHIKLMNPQRST", "AAAAAA", "Y" * 33, "C" * 16, "Y" * 33]
    expected = {}
    for p in dict.fromkeys(peps):
        tok = torch.zeros(1, model._seq_length_bucket(len(p)), dtype=torch.long)
        tok[0, : len(p)] = torch.from_numpy(
            _AA_ASCII_LUT[np.frombuffer(p.encode(), dtype=np.uint8)]
        )
        expected[p] = model.ms_backbone(tok)[0][0]
    old = model.ms_seq_encoder(torch.stack([expected[p] for p in peps]))
    new = model._encode_ms_peptides(peps)
    torch.testing.assert_close(old, new)
    w = torch.randn_like(new)
    args = tuple(model.ms_backbone.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(new, args, w), torch.autograd.grad(old, args, w), atol=1e-5, rtol=1e-5
    )
