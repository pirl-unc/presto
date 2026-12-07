"""Unit tests for sequence- and allele-specific KO motif probes."""

from __future__ import annotations

from pathlib import Path

import torch

from presto.data.modular import TargetScale
from presto.evaluation.ko_motif_probes import run_ko_motif_probes
from presto.inference.modular import ModularPredictor
from presto.models.modular import ModularConfig, ModularPresto
from presto.training.modular import save_checkpoint


def test_ko_motif_probes_schema_and_exact_pathway_isolation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = ModularConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        endpoints=("ic50", "elution_observation"),
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        source_context=True,
        state_bottleneck=8,
        state_mode="harmonized",
        monotonic_tpm_gate=True,
        cell_types=("B-cell",),
        components=("B2M", "TAP1", "ERAP1", "TAPBP", "PSMB8", "HLA-DM", "CIITA"),
        component_activity_units={"PSMB8": "log1p_tpm", "TAP1": "log1p_tpm"},
        cytokines=("IFNG",),
        interventions=(
            "knockout:B2M",
            "knockout:TAP1",
            "knockout:ERAP1",
            "knockout:TAPBP",
            "knockout:HLA-DM",
            "knockout:CIITA",
        ),
    )
    model = ModularPresto(cfg)
    # Give encoder/supply nonzero weights so pathway isolation is non-trivially tested
    with torch.no_grad():
        model.apm_state.supply.weight.normal_(0.0, 0.2)
        model.apm_state.supply.bias.normal_(0.0, 0.2)
        model.apm_state.selection.weight.normal_(0.0, 0.2)
        model.apm_state.tpm_mono_raw.fill_(1.0)
    model.support["elution_observation"] = {"status": "directly_supervised", "observations": 100}
    model.support["ic50"] = {"status": "directly_supervised", "observations": 100}
    model.trained_parameters = {name for name, _ in model.named_parameters()}
    for fname, (_, labels) in model.feature_layout.items():
        all_idx = set(range(len(labels)))
        model.trained_features[fname] = all_idx
        model.exposed_features[fname] = set(all_idx)
    scales = {
        "ic50": TargetScale(0.0, 1.0, 10),
    }
    ckpt = tmp_path / "ko_probe_test.pt"
    save_checkpoint(ckpt, model, scales)
    predictor = ModularPredictor(ckpt, device="cpu")
    res = run_ko_motif_probes(predictor, use_mhcseqs=False)

    assert res["cross_class_max_abs_bleed"] == 0.0
    for key in (
        "b2m_broad_class1_ko",
        "tap1_ko_signal_peptide_escape",
        "erap1_ko_length_and_p2_proline",
        "tapbp_ko_allele_specificity",
        "psmb8_ifng_p_omega_cleavage",
        "hla_dm_differential_editing",
    ):
        assert key in res
    assert res["b2m_broad_class1_ko"]["n_peptides"] == 14
    assert res["tap1_ko_signal_peptide_escape"]["n_signal"] == 8
    assert res["tapbp_ko_allele_specificity"]["n_peptides"] == 8
    assert res["psmb8_ifng_p_omega_cleavage"]["n_hydrophobic_aromatic"] == 24
    assert res["hla_dm_differential_editing"]["n_dm_resistant"] == 6
