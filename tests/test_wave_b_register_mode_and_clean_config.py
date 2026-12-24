"""Wave B (#223) unit tests: register_free_energy_mode & plain-English config/API hygiene."""

from __future__ import annotations

from dataclasses import asdict
import warnings

import pytest
import torch

from presto.data.ectodomain import resolve_mhc
from presto.data.modular import Context, Observation
from presto.models.presto_v8 import (
    VALID_REGISTER_FREE_ENERGY_MODES,
    PrestoV8,
    PrestoV8Config,
)
from presto.training.sota_scoreboard import compute_sota_scoreboard, format_sota_summary_line


def test_register_free_energy_mode_reconciliation_and_legacy_parity() -> None:
    assert "occupancy_weighted_pocket_energy" in VALID_REGISTER_FREE_ENERGY_MODES
    assert "full_register_free_energy" in VALID_REGISTER_FREE_ENERGY_MODES
    assert "frozen_steric_free_energy" in VALID_REGISTER_FREE_ENERGY_MODES

    # 1. Plain-English mode syncs legacy booleans cleanly
    cfg_em = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    assert cfg_em.coupled_boltzmann_kd is True
    assert cfg_em.boltzmann_em_energy is True
    assert cfg_em.boltzmann_detached_geom is False
    assert cfg_em.register_free_energy_mode == "occupancy_weighted_pocket_energy"

    # 2. Legacy checkpoint config dicts (no register_free_energy_mode field) derive exact mode!
    legacy_em = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        coupled_boltzmann_kd=True,
        boltzmann_em_energy=True,
    )
    assert legacy_em.register_free_energy_mode == "occupancy_weighted_pocket_energy"
    assert asdict(cfg_em) == asdict(legacy_em)

    legacy_full = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        coupled_boltzmann_kd=True,
    )
    assert legacy_full.register_free_energy_mode == "full_register_free_energy"

    # 3. Retired frozen_steric_free_energy (boltzmann_detached_geom) emits DeprecationWarning
    with pytest.warns(DeprecationWarning, match="frozen_steric_free_energy"):
        cfg_ret = PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            q0_arch="sliding_softpocket",
            groove_grid_mode="binding_groove",
            register_free_energy_mode="frozen_steric_free_energy",
        )
    assert cfg_ret.boltzmann_detached_geom is True
    assert cfg_ret.coupled_boltzmann_kd is True

    # 4. Invalid mode raises clean ValueError
    with pytest.raises(ValueError, match="Unknown register_free_energy_mode"):
        PrestoV8Config(register_free_energy_mode="invalid_mode")


def test_plain_english_config_factory_properties_and_checkpoint_roundtrip() -> None:
    cfg = PrestoV8Config.from_plain_english(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        binding_arch="sliding_softpocket",
        binding_groove_tier="binding_groove",
        enable_tcr_kir_rim=True,
        detach_recognition_upstream=True,
        wildtype_loading_residual_bound=1.5,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
    )
    assert cfg.q0_arch == "sliding_softpocket"
    assert cfg.binding_groove_tier == "binding_groove"
    assert cfg.enable_tcr_kir_rim is True
    assert cfg.detach_recognition_upstream is True
    assert cfg.wildtype_loading_residual_bound == 1.5

    torch.manual_seed(11)
    model = PrestoV8(cfg).eval()
    assert model.q0_sliding_head is not None
    assert model.q0_sliding_head.register_free_energy_mode == "occupancy_weighted_pocket_energy"

    # Verify exact checkpoint config round-trip (both new and legacy stripped dict)
    d_new = asdict(model.config)
    d_legacy = {k: v for k, v in d_new.items() if k != "register_free_energy_mode"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_new = PrestoV8(PrestoV8Config(**d_new)).eval()
        m_leg = PrestoV8(PrestoV8Config(**d_legacy)).eval()
    m_new.load_state_dict(model.state_dict(), strict=True)
    m_leg.load_state_dict(model.state_dict(), strict=True)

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
        y2 = m_leg.forward_batch([row], compute_receptors=False)["primary_mu"]
    assert torch.allclose(y0, y1, atol=1e-6)
    assert torch.allclose(y0, y2, atol=1e-6)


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
