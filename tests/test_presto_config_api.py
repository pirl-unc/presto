"""Tests for the coherent 6-stage PrestoConfig & TrainConfig API and checkpoint compatibility."""

from __future__ import annotations

import inspect

import pytest
import torch

from presto.data.modular import MHCInput, Observation
from presto.models import (
    MODEL_SIZE_PRESETS,
    BackboneConfig,
    BindingConfig,
    MassSpecConfig,
    PresentationConfig,
    PrestoConfig,
    PrestoV8,
    PrestoV8Config,
    ProcessingConfig,
    RecognitionConfig,
)
from presto.models.presto_v8 import clean_v8_state_dict
from presto.scripts.runplz_presto_v6 import run_presto_v6
from presto.training.train_config import (
    LossWeightsConfig,
    OptimizerConfig,
    RunConfig,
    SamplingConfig,
    TrainConfig,
)


def test_presto_config_modern_v9_defaults_and_6stage_structure() -> None:
    cfg = PrestoConfig()
    assert PrestoV8Config is PrestoConfig
    assert cfg.backbone == BackboneConfig()
    assert cfg.binding == BindingConfig()
    assert cfg.processing == ProcessingConfig()
    assert cfg.presentation == PresentationConfig()
    assert cfg.mass_spec == MassSpecConfig()
    assert cfg.recognition == RecognitionConfig()

    # Modern V9 defaults ON out of the box (M1a / F0 anchor)
    assert cfg.backbone.d_model == 256
    assert cfg.backbone.pos_encoding == "rope"
    assert cfg.binding.groove_grid_mode == "binding_groove"
    assert cfg.binding.half_life_residual_bound == 0.45
    assert cfg.presentation.register_preserving is True
    assert cfg.presentation.wt_delta_bound == 1.5
    assert cfg.mass_spec.encoder_mode == "dedicated"
    assert cfg.dedicated_ms_encoder is True
    assert cfg.recognition.core_relative is True


def test_presto_config_presets_updates_and_fail_closed_validation() -> None:
    for name, dims in MODEL_SIZE_PRESETS.items():
        cfg = PrestoConfig.preset(name)
        assert cfg.d_model == dims["d_model"]
        assert cfg.n_layers == dims["n_layers"]
        assert cfg.n_heads == dims["n_heads"]
        assert cfg.d_ff == dims["d_ff"]
        assert cfg.d_ctx == dims["d_ctx"]

    # Legacy preset aliases map cleanly
    assert PrestoConfig.preset("M_5.3M") == PrestoConfig.preset("M")
    assert PrestoConfig.preset("L_15M") == PrestoConfig.preset("L")

    # Flat + nested updates work cleanly and immutably
    base = PrestoConfig.preset("XS")
    updated = base.with_updates(
        use_qk_norm=True,
        pfr_pos_mode="exp_decay_hbond",
        bag_agg_mode="bag_locus_logsumexp",
        encoder_mode="shared_rope_adapter_detach_fly",
        tcr_surface_mode="core_rel_surface_physchem",
    )
    assert base.use_qk_norm is False
    assert updated.backbone.use_qk_norm is True
    assert updated.binding.pfr_pos_mode == "exp_decay_hbond"
    assert updated.presentation.bag_agg_mode == "bag_locus_logsumexp"
    assert updated.mass_spec.encoder_mode == "shared_rope_adapter_detach_fly"
    assert updated.dedicated_ms_encoder is False
    assert updated.recognition.tcr_surface_mode == "core_rel_surface_physchem"

    # Typos and retired keys fail loudly on from_flat / with_updates
    with pytest.raises(TypeError, match="Unknown PrestoConfig parameter"):
        PrestoConfig.from_flat(not_a_real_param=123)
    with pytest.raises(ValueError, match="Unknown groove_grid_mode"):
        BindingConfig(groove_grid_mode="resample")
    with pytest.raises(ValueError, match="Unknown bag_agg_mode"):
        PresentationConfig(bag_agg_mode="noisy_or")


def test_presto_config_nested_and_legacy_checkpoint_strict_roundtrip() -> None:
    # 1. Nested v2 to_dict <-> from_dict round-trip
    cfg = PrestoConfig.preset(
        "XS",
        pfr_pos_mode="exp_decay_hbond",
        bag_agg_mode="bag_locus_logsumexp",
        thermal_anchor=True,
        encoder_mode="shared_rope_adapter",
        tcr_surface_mode="core_rel_surface",
    )
    assert PrestoConfig.from_dict(cfg.to_dict()) == cfg

    # 2. Legacy flat Wave L2 checkpoint dict (omits Wave P flags -> sinusoidal, P3=False, P4=False)
    wave_l2_dict = {
        "d_model": 64,
        "n_layers": 1,
        "n_heads": 4,
        "d_ff": 128,
        "d_ctx": 64,
        "q0_arch": "sliding_softpocket_fixed",
        "interaction_mode": "add_proj",
        "readout_mode": "split_linear",
        "groove_grid_mode": "binding_groove",
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "distinct_binding_assay_heads": True,
        "direct_pocket_bilinear": True,
        "enable_identity_heads": True,
        "pres_wt_delta_bound": 1.5,
        "half_life_kinetic_residual_bound": 0.45,
        "groove_topology_dropout_p": 0.15,
    }
    cfg_l2 = PrestoConfig.from_dict(wave_l2_dict)
    assert cfg_l2.backbone.pos_encoding == "sinusoidal"
    assert cfg_l2.presentation.register_preserving is False
    assert cfg_l2.recognition.core_relative is False
    assert cfg_l2.mass_spec.encoder_mode == "dedicated"

    # 3. Legacy flat Wave F checkpoint dict (M1a + D_B3 + retired keys) loads strict=True
    wave_f_dict = {
        **wave_l2_dict,
        "sequence_pos_encoding": "rope",
        "register_preserving_presentation": True,
        "core_relative_recognition": True,
        "dedicated_ms_encoder": False,
        "ms_encoder_mode": "shared_rope_adapter_detach_fly",
        "pfr_pos_mode": "exp_decay_hbond",
        "bag_agg_mode": "bag_locus_logsumexp",
        "tcr_pep_surface_mode": "core_rel_surface_physchem",
        "mixed_affinity_dispersion": True,
    }
    cfg_f = PrestoConfig.from_dict(wave_f_dict)
    assert cfg_f.backbone.pos_encoding == "rope"
    assert cfg_f.presentation.register_preserving is True
    assert cfg_f.recognition.core_relative is True
    assert cfg_f.mass_spec.encoder_mode == "shared_rope_adapter_detach_fly"

    # Simulate legacy checkpoint state_dict containing retired
    # identity_heads.* & mixed_affinity_log_var_delta keys
    m_src = PrestoV8(cfg_f).eval()
    raw_sd = dict(m_src.state_dict())
    raw_sd["identity_heads.mhc_class.weight"] = torch.zeros(2, 128)
    raw_sd["identity_heads.mhc_class.bias"] = torch.zeros(2)
    raw_sd["mixed_affinity_log_var_delta"] = torch.tensor(-2.0)
    raw_sd["_orig_mod.pres_kd_center"] = raw_sd.pop("pres_kd_center")

    m_dst = PrestoV8(PrestoConfig.from_dict(wave_f_dict)).eval()
    m_dst.load_state_dict(clean_v8_state_dict(raw_sd), strict=True)

    rows = [
        Observation(
            "cfg-rt-1",
            "test",
            "ic50",
            "GILGFVFTL",
            (MHCInput("ACDEFGHIK" * 10, "LMNPQRSTV" * 10, "I", grooves_on_same_chain=True),),
            split="predict",
        )
    ]
    with torch.no_grad():
        o1 = m_src.forward_batch(rows, compute_receptors=False)["primary_mu"]
        o2 = m_dst.forward_batch(rows, compute_receptors=False)["primary_mu"]
    assert torch.allclose(o1, o2, atol=1e-6)


def test_train_config_roundtrip_runner_signature_and_concise_cli() -> None:
    tc = TrainConfig.preset(
        "L",
        run_name="wave_test",
        steps=2000,
        bag_agg_mode="bag_locus_logsumexp",
        use_qk_norm=True,
    )
    assert tc.run == RunConfig(run_name="wave_test", size_preset="L", steps=2000)
    assert tc.optimizer == OptimizerConfig()
    assert tc.sampling == SamplingConfig()
    assert tc.losses == LossWeightsConfig()
    assert tc.model.d_model == 384
    assert tc.model.presentation.bag_agg_mode == "bag_locus_logsumexp"
    assert tc.model.backbone.use_qk_norm is True

    # JSON round-trip
    assert TrainConfig.from_dict(tc.to_dict()) == tc

    # Every flattened runner kwarg must match a real run_presto_v6 parameter
    raw_fn = getattr(run_presto_v6, "fn", getattr(run_presto_v6, "__wrapped__", run_presto_v6))
    runner_params = set(inspect.signature(raw_fn).parameters.keys())
    rk = tc.to_runner_kwargs()
    unknown = set(rk.keys()) - runner_params
    assert not unknown, f"TrainConfig.to_runner_kwargs() emitted unknown runner params: {unknown}"

    # Diff-only CLI stays ultra-concise (only changed params + size-preset)
    cli = tc.to_cli_args()
    assert "--size-preset" in cli
    assert "--run-name" in cli
    assert "--steps" in cli
    assert "--bag-agg-mode" in cli
    assert "--use-qk-norm" in cli
    assert len(cli) <= 12
