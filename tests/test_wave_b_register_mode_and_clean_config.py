"""Wave B (#223) unit tests: clean PrestoConfig properties, round-trip, and scoreboard."""

from __future__ import annotations

import warnings

import torch

from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation
from presto.models.presto_v8 import PrestoConfig, PrestoV8
from presto.training.sota_scoreboard import compute_sota_scoreboard, format_sota_summary_line


def test_plain_english_config_properties_and_checkpoint_roundtrip() -> None:
    cfg = PrestoConfig.from_flat(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        binding_groove_tier="binding_groove",
        wildtype_loading_residual_bound=1.5,
    )
    assert cfg.binding_groove_tier == "binding_groove"
    assert cfg.wildtype_loading_residual_bound == 1.5

    torch.manual_seed(11)
    model = PrestoV8(cfg).eval()

    # Verify exact checkpoint config round-trip via nested to_dict / from_dict
    d_new = model.config.to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_new = PrestoV8(PrestoConfig.from_dict(d_new)).eval()
    m_new.load_state_dict(model.state_dict(), strict=True)

    a02 = resolve_mhc("HLA-A*02:01")
    row = Observation(
        observation_id="rt:0",
        source="test",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a02,),
        context=Context(delivery="endogenous"),
    )
    with torch.no_grad():
        y0 = model.forward_batch([row], compute_receptors=False)["primary_mu"]
        y1 = m_new.forward_batch([row], compute_receptors=False)["primary_mu"]
    assert torch.allclose(y0, y1, atol=1e-6)


def test_scoreboard_plain_english_aliases_and_formatting() -> None:
    val_rec = {
        "ppv_1to99_I_pres": 0.5550,
        "ppv_1to99_II_pres": 0.4333,
        "ic50_i": 0.7584,
        "ic50_ii": 0.7779,
        "hl_clean74_rho": 0.2903,
        "half_life_class_ii": 0.4150,
        "cd8_macro_auc": 0.6735,
        "cd4_macro_auc": 0.6454,
        "cross_species_val": {
            "cattle": {"auroc_pres_zero_flank": 0.8800, "auroc_pres": 0.8800},
            "chicken": {"auroc_pres_zero_flank": 0.6800, "auroc_pres": 0.6800},
        },
    }
    sb = compute_sota_scoreboard(val_rec)
    assert sb["mean_6_pct_sota"] == 100.0
    assert sb["half_life_class_i_pct_sota"] == 100.0
    assert sb["half_life_class_ii_rho"] == 0.415
    assert sb["cross_species_zero_flank_mean_auroc"] == 0.78
    line = format_sota_summary_line(sb)
    assert "HalfLife_I=100.0%" in line
    assert "HL74=" not in line
