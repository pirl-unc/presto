"""Unit tests for Presto-Omni v3.7 IMGT-pocket assay offset & elution pocket bilinear."""

from __future__ import annotations

import torch

from presto.data.modular import Context, MHCInput, Observation, TargetScale
from presto.models.modular import ModularConfig, ModularPresto
from presto.training.modular import initialize_from_checkpoint, save_checkpoint


def _sample_obs() -> list[Observation]:
    g1_i = (
        "GSHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDQETRNVKAQSQTDRVDLGTLRGYYNQSEA"
    )
    g2_i = (
        "GSHTIQIMYGCDVGSDGRFLRGYRQDAYDGKDYIALNEDLRSWTAADMAAQITKRKWEAAHEAEQLRAYLDGTCVEWLRRYLENGKETLQ"
    )
    g1_ii = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
    g2_ii = (
        "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVG"
        "ESFTVQR"
    )
    mhc_i = MHCInput(groove1=g1_i, groove2=g2_i, mhc_class="I")
    mhc_ii = MHCInput(groove1=g1_ii, groove2=g2_ii, mhc_class="II")
    return [
        Observation(
            observation_id="ic50_i",
            source="test",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=10.0,
            unit="nM",
            qualifier="=",
            context=Context(),
        ),
        Observation(
            observation_id="ic50_ii",
            source="test",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=50.0,
            unit="nM",
            qualifier="=",
            context=Context(),
        ),
        Observation(
            observation_id="qb_ii",
            source="test",
            endpoint="qualitative_binding",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(),
        ),
        Observation(
            observation_id="elut_i",
            source="test",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(source_n="AAAAA", source_c="GGGGG"),
        ),
        Observation(
            observation_id="elut_ii",
            source="test",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(source_n="AAAAA", source_c="GGGGG"),
        ),
    ]


def test_v37_migration_exact_zero_drift_isolation_and_gradients(tmp_path):
    torch.manual_seed(7)
    base_cfg = ModularConfig(
        endpoints=("ic50", "qualitative_binding", "elution_observation"),
        d_model=32,
        n_layers=1,
        n_heads=2,
        dropout=0.0,
        interaction_mode="anchor_v3",
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_mhc_abundance=True,
        direct_pocket_bilinear=True,
        direct_pocket_bilinear_shared=True,
        state_bottleneck=16,
        state_mode="harmonized",
        cell_types=("B-cell",),
        monotonic_tpm_gate=True,
    )
    parent = ModularPresto(base_cfg)
    parent.eval()
    ckpt = tmp_path / "parent_v36.pt"
    save_checkpoint(ckpt, parent, scales={"ic50": TargetScale(0.0, 1.0, 10)})

    v37_cfg = ModularConfig(
        **{
            **base_cfg.to_dict(),
            "imgt_allele_assay_offset": True,
            "elution_pocket_bilinear": True,
        }
    )
    child = ModularPresto(v37_cfg)
    initialize_from_checkpoint(
        child,
        ckpt,
        allow_interaction_expansion=True,
    )
    child.eval()
    obs = _sample_obs()

    with torch.no_grad():
        p_out = parent(obs)
        c_out = child(obs)
    for po, co in zip(p_out, c_out, strict=True):
        assert abs(float(po.value) - float(co.value)) < 1e-6

    # Perturb all 3 new modules strongly: IC50 must remain 100% invariant while QB & elution move!
    with torch.no_grad():
        child.qual_binding_allele_offset.mlp[-1].weight.fill_(0.5)
        child.qual_binding_allele_offset.mlp[-1].bias.fill_(1.25)
        child.elution_mhc_abundance_pocket.mlp[-1].weight.fill_(0.4)
        child.elution_mhc_abundance_pocket.mlp[-1].bias.fill_(-0.9)
        child.elution_pocket_bilinear.by_class["I"].linear_energy.weight.fill_(0.2)
        child.elution_pocket_bilinear.by_class["I"].linear_energy.bias.fill_(0.7)
        c_pert = child(obs)

    # Exact zero leakage into quantitative IC50 (both Class I and Class II)
    assert abs(float(c_pert[0].value) - float(c_out[0].value)) == 0.0
    assert abs(float(c_pert[1].value) - float(c_out[1].value)) == 0.0
    # Non-zero shift on qualitative_binding and elution_observation
    assert abs(float(c_pert[2].value) - float(c_out[2].value)) > 0.5
    assert abs(float(c_pert[3].value) - float(c_out[3].value)) > 0.1
    assert abs(float(c_pert[4].value) - float(c_out[4].value)) > 0.1

    # Non-zero O(1) step-1 gradients on all 3 new modules
    child.train()
    child.zero_grad()
    outs = child(obs)
    loss = sum(o.value**2 for o in outs)
    loss.backward()
    assert child.qual_binding_allele_offset.mlp[-1].weight.grad.abs().sum().item() > 0
    assert child.elution_mhc_abundance_pocket.mlp[-1].weight.grad.abs().sum().item() > 0
    assert (
        child.elution_pocket_bilinear.by_class["I"].linear_energy.weight.grad.abs().sum().item() > 0
    )
    assert (
        child.elution_pocket_bilinear.by_class["II"].linear_energy.weight.grad.abs().sum().item()
        > 0
    )
