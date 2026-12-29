import pytest
import torch

from presto.scripts.runplz_presto_v6 import _training_attention


@pytest.mark.parametrize("previous", [True, False])
@pytest.mark.parametrize("disable", [True, False])
def test_cudnn_sdpa_is_opt_in_and_restored_on_error(monkeypatch, previous, disable):
    changes = []
    backend = torch.backends.cuda
    monkeypatch.setattr(backend, "cudnn_sdp_enabled", lambda: previous)
    monkeypatch.setattr(backend, "enable_cudnn_sdp", changes.append)

    def train():
        with _training_attention(disable_cudnn_sdpa=disable):
            assert changes == ([False] if disable else [])
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        train()
    assert changes == ([False, previous] if disable else [])
