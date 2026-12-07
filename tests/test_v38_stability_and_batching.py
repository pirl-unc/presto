"""Unit tests for Presto-Omni v3.8 stability pocket bilinear, assay offsets, and batched engine."""

from __future__ import annotations

import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import Context, ContextAssertion, MHCInput, Observation, TargetScale
from presto.models.modular import ModularConfig, ModularPresto
from presto.training.allele_diff import AlleleDiffPair
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.modular import initialize_from_checkpoint, save_checkpoint, train_step


def _sample_v38_obs() -> list[Observation]:
    g1_i = (
        "GSHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDQETRNVKAQSQTDRVDLGTLRGYYNQSEA"
    )
    g2_i = (
        "GSHTIQIMYGCDVGSDGRFLRGYRQDAYDGKDYIALNEDLRSWTAADMAAQITKRKWEAAHEAEQLRAYLDGTCVEWLRRYLENGKETLQ"
    )
    g1_ii = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPIT"
    g2_ii = (
        "GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEY"
        "RAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVGESFTVQR"
    )
    mhc_i = MHCInput(groove1=g1_i, groove2=g2_i, mhc_class="I")
    mhc_ii = MHCInput(groove1=g1_ii, groove2=g2_ii, mhc_class="II")
    fluor = AssayMethod(
        preparation="purified",
        mechanism="direct",
        detector="fluorescence",
        review_status="source_tag_unreviewed",
    )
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
            observation_id="hl_spa_i",
            source="test",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=120.0,
            unit="min",
            qualifier="=",
            context=Context(),
        ),
        Observation(
            observation_id="hl_fluor_i",
            source="test",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=3.0,
            unit="min",
            qualifier="=",
            assay_method=fluor,
            context=Context(),
        ),
        Observation(
            observation_id="hl_fluor_ii",
            source="test",
            endpoint="half_life",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=40.0,
            unit="min",
            qualifier="=",
            assay_method=fluor,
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
    ]


def test_v38_stability_migration_isolation_and_method_offsets(tmp_path):
    torch.manual_seed(13)
    base_cfg = ModularConfig(
        endpoints=("ic50", "half_life", "qualitative_binding", "elution_observation"),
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
        imgt_pocket_allele_encoder=True,
        imgt_allele_assay_offset=True,
        elution_pocket_bilinear=True,
        state_bottleneck=16,
        state_mode="harmonized",
        cell_types=("B-cell",),
        monotonic_tpm_gate=True,
    )
    parent = ModularPresto(base_cfg)
    parent.eval()
    ckpt = tmp_path / "parent_v37.pt"
    save_checkpoint(
        ckpt,
        parent,
        scales={"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(1.0, 0.5, 10)},
    )

    v38_cfg = ModularConfig(**{**base_cfg.to_dict(), "stability_pocket_bilinear": True})
    child = ModularPresto(v38_cfg)
    initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=True)
    child.eval()
    obs = _sample_v38_obs()

    # 1. Exact 0.0 step-0 migration parity on every endpoint
    with torch.no_grad():
        p_out = parent(obs)
        c_out = child(obs)
    for po, co in zip(p_out, c_out, strict=True):
        assert abs(float(po.value) - float(co.value)) < 1e-6

    # 2. Exact 0.0 context invariance on half_life
    hl_ctx = Observation(
        observation_id="hl_ctx",
        source="test",
        endpoint="half_life",
        peptide="GILGFVFTL",
        mhc=obs[1].mhc,
        value=120.0,
        unit="min",
        qualifier="=",
        context=Context(
            cell_type="B-cell",
            interventions={"knockout:TAP1": ContextAssertion("present")},
        ),
    )
    with torch.no_grad():
        assert abs(float(child([obs[1]])[0].value) - float(child([hl_ctx])[0].value)) == 0.0

    # 3. Assay-method offset shifts purified/direct/fluorescence while leaving SPA anchor untouched
    with torch.no_grad():
        child.stability_method_offset["detector_fluorescence"].fill_(-1.6)
        c_shifted = child(obs)
    assert abs(float(c_shifted[0].value) - float(c_out[0].value)) == 0.0  # IC50 invariant
    assert abs(float(c_shifted[1].value) - float(c_out[1].value)) == 0.0  # SPA anchor invariant
    assert abs((float(c_shifted[2].value) - float(c_out[2].value)) - (-1.6)) < 1e-5
    assert abs((float(c_shifted[3].value) - float(c_out[3].value)) - (-1.6)) < 1e-5
    assert abs(float(c_shifted[4].value) - float(c_out[4].value)) == 0.0  # Elution invariant

    # 4. Exact 0.0 gradient leakage from half_life into direct_pocket_bilinear;
    #    non-zero step-1 gradients on stability_pocket_bilinear, dg_coupling, and method_offset
    child.train()
    child.zero_grad()
    hl_out_spa = child([obs[1]])[0].value
    (hl_out_spa**2).backward()
    for p in child.direct_pocket_bilinear.parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0
    for p in child.stability_method_offset.parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0
    assert child.stability_pocket_bilinear.by_class["I"].linear_energy.weight.grad.abs().sum() > 0

    # Non-zero direct_dg gives stability_dg_coupling gradient while direct_pocket_bilinear stays 0
    with torch.no_grad():
        child.direct_pocket_bilinear.by_class["I"].linear_energy.bias.fill_(1.5)
    child.zero_grad()
    hl_out_fl = child([obs[2]])[0].value
    (hl_out_fl**2).backward()
    for p in child.direct_pocket_bilinear.parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0
    assert float(child.stability_dg_coupling["I"].grad.abs()) > 0.0
    assert float(child.stability_method_offset["detector_fluorescence"].grad.abs()) > 0.0
    assert float(child.stability_method_offset["preparation_purified"].grad.abs()) > 0.0
    assert float(child.stability_method_offset["mechanism_direct"].grad.abs()) > 0.0


def test_v38_unified_train_step_and_batched_parity():
    torch.manual_seed(19)
    cfg = ModularConfig(
        endpoints=("ic50", "half_life", "qualitative_binding", "elution_observation"),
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
        imgt_pocket_allele_encoder=True,
        imgt_allele_assay_offset=True,
        elution_pocket_bilinear=True,
        stability_pocket_bilinear=True,
        state_bottleneck=16,
        state_mode="harmonized",
        cell_types=("B-cell",),
        monotonic_tpm_gate=True,
    )
    model = ModularPresto(cfg)
    obs = _sample_v38_obs()

    # Check batched forward vs per-row forward parity (eval mode, dropout=0)
    model.eval()
    with torch.no_grad():
        batched = model(obs)
        singles = [model([r])[0] for r in obs]
    for b, s in zip(batched, singles, strict=True):
        assert abs(float(b.value) - float(s.value)) < 1e-5

    # Check full unified train_step runs cleanly with swap + diff + primary batch + fast diagnostics
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scales = {"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(1.0, 0.5, 10)}
    mhc_i = obs[0].mhc[0]
    mhc_ii = obs[3].mhc[0]
    swap_groups = [
        AlleleSwapGroup(
            positive_peptide="GILGFVFTL",
            negative_peptides=("SIINFEKLA", "NLVPMVATV"),
            mhc=mhc_i,
            mhc_class="I",
        )
    ]
    diff_pairs = [
        AlleleDiffPair(
            peptide="GILGFVFTL",
            mhc_a=mhc_i,
            mhc_b=mhc_i,
            mhc_class="I",
            endpoint="ic50",
            target_diff_log10=0.0,
            groove_identity=1.0,
        )
    ]
    step = train_step(
        model,
        opt,
        obs,
        scales,
        allele_swap_groups=swap_groups,
        allele_swap_weight=0.1,
        allele_diff_pairs=diff_pairs,
        allele_diff_weight=0.5,
        elution_pmhc_residual_l2_weight=0.008,
    )
    assert step["loss"] > 0.0
    assert model._fast_train_diagnostics is False
    # Make sure direct model(obs) still emits full diagnostics after train_step
    model.eval()
    with torch.no_grad():
        full_diag = model([obs[0]])[0].diagnostics
    assert "mhc" in full_diag["candidates"][0]
    assert "species" in full_diag["candidates"][0]
    assert mhc_ii is not None
