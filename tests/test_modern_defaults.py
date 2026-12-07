"""Unit tests for canonical modern Presto defaults (`PrestoConfig.modern()`)."""

from __future__ import annotations

from presto.data.modular import Context, MHCInput, Observation
from presto.models import Presto, PrestoConfig, default_model_config, default_training_config
from presto.training.modular_controls import validate_controls


def test_modern_config_instantiates_and_runs_forward():
    cfg = PrestoConfig.modern(d_model=64, n_layers=1, n_heads=4, d_ff=128)
    assert cfg.elution_staging == "affinity_downstream"
    assert cfg.elution_transmission_gating is True
    assert cfg.elution_pmhc_residual_cap == 0.5
    assert cfg.elution_proc_gate_max_scale == 1.0
    assert cfg.elution_affinity_grad_scale == 0.55
    assert cfg.ms_assay_layer is True
    assert cfg.imgt_pocket_slot_scheme == "mhcseqs_union46"
    assert len(cfg.tcell_tracks) == 12
    assert len(cfg.components) == 31

    model = Presto(cfg)
    model.eval()
    g1 = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2 = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGK"
        "ETLQRTD"
    )
    obs = Observation(
        observation_id="smoke:1",
        source="smoke",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(MHCInput(groove1=g1, groove2=g2, mhc_class="I"),),
        value=1.0,
        unit="binary",
        split="validation",
        group_id="g:1",
        context=Context(source_n="AAAAAAAAAAAAAAA", source_c="AAAAAAAAAAAAAAA"),
        provenance={"measurement_lineage": {"namespace": "smoke", "measurement_id": "1"}},
    )
    preds = model([obs])
    assert len(preds) == 1
    assert preds[0].value is not None


def test_default_training_config_validates_cleanly():
    cfg = PrestoConfig.from_dict(default_model_config(d_model=64, n_layers=1, n_heads=4, d_ff=128))
    train_cfg = default_training_config(
        steps=100,
        batch_size=16,
        proteome_parquet="/tmp/fake.parquet",
        excluded_il_keys_path="/tmp/excl.txt.gz",
        target_otf_sources=["hitlist273_ms_clsI"],
    )
    validate_controls(train_cfg, cfg, train_cfg["balance_by"])
    assert train_cfg["on_the_fly_elution_decoys"]["class1_lengths"] == list(range(8, 16))
    assert train_cfg["on_the_fly_elution_decoys"]["class2_lengths"] == list(range(11, 31))


def test_multi_allele_tcell_bag_forward_and_backward():

    cfg = PrestoConfig.modern(d_model=64, n_layers=1, n_heads=4, d_ff=128)
    model = Presto(cfg)
    g1a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGK"
        "ETLQRTD"
    )
    g1b = (
        "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRMAPRAPWIEQEGPEYWDRETQISKTNTQTYRESLRNLRGYYNQSEA"
    )
    g2b = (
        "GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGK"
        "DKLERAD"
    )
    track = cfg.tcell_tracks[0]
    obs = Observation(
        observation_id="tcell_bag:1",
        source="smoke",
        endpoint="tcell_response",
        peptide="GILGFVFTL",
        mhc=(
            MHCInput(groove1=g1a, groove2=g2a, mhc_class="I"),
            MHCInput(groove1=g1b, groove2=g2b, mhc_class="I"),
        ),
        value=1.0,
        unit="binary",
        split="train",
        group_id="g:bag1",
        tcell_track=track,
        provenance={"measurement_lineage": {"namespace": "smoke", "measurement_id": "bag1"}},
    )
    preds = model([obs])
    assert len(preds) == 1
    assert preds[0].value is not None
    assert preds[0].tcell_intensity_value is not None
    assert track.key in preds[0].tcell_values
    preds[0].value.backward()
    assert any(p.grad is not None for p in model.parameters())
