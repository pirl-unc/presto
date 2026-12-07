"""Tests for Hitlist v2.78.1 ingestion (#180/#183/#185) and biological-prior connectivity fixes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from presto.data.corpus_builder import _build_sample_context_cache
from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
)
from presto.data.modular_context import project_apc_context
from presto.data.tcell_assay import TCellTrack
from presto.models.presto import Presto, PrestoConfig


def _sample_mhc(cls: str) -> tuple[MHCInput, ...]:
    g1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
    g2 = "GHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENG"
    return (MHCInput(mhc_class=cls, groove1=g1, groove2=g2, species1="human", species2="human"),)


def _mini_config(**overrides) -> PrestoConfig:
    base = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        dropout=0.0,
        endpoints=("ic50", "half_life", "elution_observation", "tcell_response"),
        mhc_classes=("I", "II"),
        components=("B2M", "TAP1", "CIITA", "HLA-DMA", "HLA-DMB", "HLA-DOA"),
        component_activity_units={
            g: "log1p_tpm" for g in ("B2M", "TAP1", "CIITA", "HLA-DMA", "HLA-DMB", "HLA-DOA")
        },
        cytokines=("IFNG",),
        interventions=(),
        cell_types=("B cell",),
        source_context=True,
        interaction_mode="anchor_v3",
        interaction_cooperativity=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_transmission_gating=True,
        elution_shared_processing=True,
        monotonic_tpm_gate=True,
        state_bottleneck=8,
        state_mode="harmonized",
        ms_assay_layer=True,
        tcell_staged=True,
        tcell_class_specific_tcr=True,
        tcell_register_aligned_supply=True,
        tcell_tracks=(TCellTrack("soluble_factor_release", "ifng_release", "elispot"),),
    )
    base.update(overrides)
    return PrestoConfig(**base)


def test_shared_tcr_trunk_couples_cd4_and_cd8_gradients():
    cfg = _mini_config(tcell_shared_tcr_trunk=True)
    model = Presto(cfg)
    model.train()

    def _tc_obs(cls: str, pep: str) -> Observation:
        return Observation(
            observation_id=f"tc_{cls}",
            source="test",
            endpoint="tcell_response",
            peptide=pep,
            mhc=_sample_mhc(cls),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
            context=Context(),
        )

    def _grad_norm(prefix: str) -> float:
        sq = sum(
            float(p.grad.detach().float().pow(2).sum())
            for n, p in model.named_parameters()
            if n.startswith(prefix) and p.grad is not None
        )
        return sq**0.5

    # CD8+ (Class I) updates shared tcr_mlp, NOT Class II residual tcr_mlp_ii
    model.zero_grad(set_to_none=True)
    model([_tc_obs("I", "SIINFEKLK")])[0].value.backward()
    assert _grad_norm("tcell_staged_head.tcr_mlp.") > 0.0
    assert _grad_norm("tcell_staged_head.tcr_mlp_ii.") == 0.0

    # CD4+ (Class II) updates BOTH shared tcr_mlp AND Class II residual tcr_mlp_ii
    model.zero_grad(set_to_none=True)
    model([_tc_obs("II", "PKYVKQNTLKLAT")])[0].value.backward()
    assert _grad_norm("tcell_staged_head.tcr_mlp.") > 0.0
    assert _grad_norm("tcell_staged_head.tcr_mlp_ii.") > 0.0


def test_elution_stability_grad_scale_and_positive_weight_and_ms_cap():
    cfg = _mini_config(
        elution_stability_grad_scale=0.0,
        elution_stability_positive=True,
        elution_ms_gate_max_scale=0.60,
    )
    model = Presto(cfg)
    with torch.no_grad():
        model.elution_stability_class_weight.fill_(-1.5)
        model.elution_ms_gate_scale.fill_(10.0)

    # MS gate cap strictly respected
    assert float(model._elution_ms_gate_scale_clamped().item()) <= 0.60 + 1e-6

    # Stability gradient strictly blocked from elution when grad_scale=0.0
    obs = Observation(
        observation_id="el1",
        source="test",
        endpoint="elution_observation",
        peptide="SIINFEKLK",
        mhc=_sample_mhc("I"),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(source_n="MKLAV", source_c="GTRSQ"),
    )
    model.train()
    model.zero_grad(set_to_none=True)
    pr = model([obs])[0]
    pr.value.backward()
    hl_grad = sum(
        float(p.grad.detach().float().pow(2).sum())
        for n, p in model.named_parameters()
        if n.startswith("heads.half_life.") and p.grad is not None
    )
    assert hl_grad == 0.0

    # Even with negative raw elution_stability_class_weight, softplus keeps weight > 0
    assert float(torch.nn.functional.softplus(model.elution_stability_class_weight[0]).item()) > 0.0


def test_monotonic_discrete_apm_gate_signs_and_zero_cross_class_bleed():
    cfg = _mini_config(monotonic_discrete_apm_gate=True)
    model = Presto(cfg)
    model.eval()
    with torch.no_grad():
        model.apm_state.encoder.weight.zero_()
        model.apm_state.discrete_mono_raw.fill_(1.5)

    def _pres(cls: str, ctx: Context) -> float:
        obs = Observation(
            observation_id="p",
            source="test",
            endpoint="elution_observation",
            peptide="SIINFEKLK" if cls == "I" else "PKYVKQNTLKLAT",
            mhc=_sample_mhc(cls),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=ctx,
        )
        with torch.inference_mode():
            pr = model([obs])[0]
            return float(pr.components.get("presentation", pr.value))

    base_i = _pres("I", Context())
    base_ii = _pres("II", Context())

    # Positive Class I APM KO -> strictly decreases Class I, exact 0.0 on Class II
    assert _pres("I", Context(components={"B2M": Component(state="lost")})) < base_i
    assert abs(_pres("II", Context(components={"B2M": Component(state="lost")})) - base_ii) < 1e-6
    assert _pres("I", Context(components={"TAP1": Component(state="lost")})) < base_i

    # Positive Class II APM KO -> strictly decreases Class II, exact 0.0 on Class I
    assert _pres("II", Context(components={"CIITA": Component(state="lost")})) < base_ii
    assert abs(_pres("I", Context(components={"CIITA": Component(state="lost")})) - base_i) < 1e-6

    # Inhibitory Class II APM KO (HLA-DOA) -> strictly increases Class II, exact 0.0 on Class I
    assert _pres("II", Context(components={"HLA-DOA": Component(state="lost")})) > base_ii
    assert abs(_pres("I", Context(components={"HLA-DOA": Component(state="lost")})) - base_i) < 1e-6

    # IFNG present -> strictly increases both Class I and Class II
    assert _pres("I", Context(cytokines={"IFNG": Exposure(state="present")})) > base_i
    assert _pres("II", Context(cytokines={"IFNG": Exposure(state="present")})) > base_ii


def test_hitlist278_transduction_fdr_and_project_apc_context(tmp_path: Path):
    # 1. project_apc_context keeps transduction:HLA-DM when HLA-DMA/DMB components are configured
    ctx = Context(interventions={"transduction:HLA-DM": ContextAssertion(state="present")})
    proj = project_apc_context(
        ctx,
        interventions=(),
        components=("HLA-DMA", "HLA-DMB"),
        shared_gene_perturbations=True,
    )
    assert "transduction:HLA-DM" in proj.interventions
    assert proj.interventions["transduction:HLA-DM"].state == "present"

    # 2. _build_sample_context_cache ingests transduction/transfection + fdr_tier
    df = pd.DataFrame(
        [
            {
                "sample_id": "s_dm",
                "line_key": "l1",
                "condition_knockout_genes": "",
                "condition_knockdown_genes": "",
                "condition_overexpression_genes": "",
                "condition_transduction": "HLA-DM;CIITA",
                "condition_transfection": "ERAP1",
                "condition_cytokines": "IFNG",
                "condition_drugs": "",
                "alkylation_state": "alkylated",
                "fdr_tier": "strict_le_1pct",
                "search_engine_family": "fragpipe",
            }
        ]
    )
    df.to_parquet(tmp_path / "samples.parquet", index=False)
    cache = _build_sample_context_cache(tmp_path, {})
    s = cache["s_dm"]
    assert "transduction:HLA-DM" in s["interventions"]
    assert "transduction:CIITA" in s["interventions"]
    assert "transfection:ERAP1" in s["interventions"]
    assert s["fdr_tier"] == "strict_le_1pct"
    assert s["search_engine_family"] == "fragpipe"
    assert s["ms_assay"]["alkylation_state"] == "alkylated"


def test_groove_topology_embedding_warm_start_parity_and_gradients(tmp_path: Path):
    from presto.data.modular import TargetScale
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    torch.manual_seed(11)
    g1_i = (
        "SHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSE"
    )
    g2_i = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKE"
    g1_ii = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_ii = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGE"
    )

    mhc_i = MHCInput(groove1=g1_i, groove2=g2_i, mhc_class="I")
    mhc_ii = MHCInput(groove1=g1_ii, groove2=g2_ii, mhc_class="II")
    mhc_ii_sc = MHCInput(groove1=g1_ii, groove2=g2_ii, mhc_class="II", grooves_on_same_chain=True)

    # 1. Byte-for-byte legacy serialization when grooves_on_same_chain is None, roundtrip when set
    obs_legacy = Observation(
        observation_id="leg", source="s", endpoint="ic50", peptide="SIINFEKL", mhc=(mhc_i,)
    )
    assert "grooves_on_same_chain" not in obs_legacy.to_dict()["mhc"][0]
    obs_sc = Observation(
        observation_id="sc", source="s", endpoint="ic50", peptide="PKYVKQNTLKLAT", mhc=(mhc_ii_sc,)
    )
    d_sc = obs_sc.to_dict()
    assert d_sc["mhc"][0]["grooves_on_same_chain"] is True
    assert Observation.from_dict(d_sc).mhc[0].grooves_on_same_chain is True

    # 2. Exact 0.0 step-0 warm-start perturbation (False -> True) + gradients across endpoints
    track = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
    base_cfg = PrestoConfig(
        endpoints=("ic50", "half_life", "elution_observation", "tcell_response"),
        tcell_tracks=(track,),
        tcell_staged=True,
        tcell_class_specific_tcr=True,
        tcell_shared_tcr_trunk=True,
        tcell_register_aligned_supply=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        groove_segment_embedding=True,
        groove_cross_chain=True,
        groove_pocket_pool=True,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    topo_cfg = PrestoConfig(
        endpoints=base_cfg.endpoints,
        tcell_tracks=base_cfg.tcell_tracks,
        tcell_staged=True,
        tcell_class_specific_tcr=True,
        tcell_shared_tcr_trunk=True,
        tcell_register_aligned_supply=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        groove_segment_embedding=True,
        groove_topology_embedding=True,
        groove_cross_chain=True,
        groove_pocket_pool=True,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    base_model = Presto(base_cfg).eval()
    topo_model = Presto(topo_cfg).eval()
    ckpt_path = tmp_path / "base.pt"
    scales = {"ic50": TargetScale(2.0, 1.0, 10), "half_life": TargetScale(1.0, 0.5, 10)}
    save_checkpoint(ckpt_path, base_model, scales)
    initialize_from_checkpoint(topo_model, ckpt_path, allow_interaction_expansion=True)

    rows = [
        Observation(
            observation_id="r1", source="s", endpoint="ic50", peptide="SIINFEKL", mhc=(mhc_i,)
        ),
        Observation(
            observation_id="r2",
            source="s",
            endpoint="half_life",
            peptide="SIINFEKL",
            mhc=(mhc_i,),
        ),
        Observation(
            observation_id="r3",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
        ),
        Observation(
            observation_id="r4",
            source="s",
            endpoint="tcell_response",
            peptide="SIINFEKL",
            mhc=(mhc_i,),
            tcell_track=track,
        ),
    ]
    with torch.no_grad():
        p_base = base_model(rows)
        p_topo = topo_model(rows)
    for pb, pt in zip(p_base, p_topo, strict=True):
        assert abs(float(pb.value) - float(pt.value)) < 1e-6

    # 3. Distinct weights -> non-zero gradients across heads + single-chain override works
    with torch.no_grad():
        topo_model.groove_topology_emb.weight[0].fill_(0.25)
        topo_model.groove_topology_emb.weight[1].fill_(-0.25)
        topo_model.pmhc_topology_emb.weight[0].fill_(0.3)
        topo_model.pmhc_topology_emb.weight[1].fill_(-0.3)

    topo_model.train()
    topo_model.zero_grad()
    out_batch = topo_model(rows)
    loss = sum(o.value.pow(2) for o in out_batch)
    loss.backward()
    assert topo_model.groove_topology_emb.weight.grad is not None
    assert topo_model.pmhc_topology_emb.weight.grad is not None
    assert float(topo_model.groove_topology_emb.weight.grad.abs().sum()) > 0.0
    assert float(topo_model.pmhc_topology_emb.weight.grad.abs().sum()) > 0.0

    # Batched vs single-row parity and engineered single-chain Class II override distinction
    topo_model.eval()
    obs_ii_nat = Observation(
        observation_id="ii_nat",
        source="s",
        endpoint="ic50",
        peptide="PKYVKQNTLKLAT",
        mhc=(mhc_ii,),
    )
    obs_ii_sc = Observation(
        observation_id="ii_sc",
        source="s",
        endpoint="ic50",
        peptide="PKYVKQNTLKLAT",
        mhc=(mhc_ii_sc,),
    )
    with torch.no_grad():
        p_pair = topo_model([obs_ii_nat, obs_ii_sc])
        p_single_nat = topo_model([obs_ii_nat])[0]
        p_single_sc = topo_model([obs_ii_sc])[0]
    assert abs(float(p_pair[0].value) - float(p_single_nat.value)) < 1e-5
    assert abs(float(p_pair[1].value) - float(p_single_sc.value)) < 1e-5
    assert abs(float(p_pair[0].value) - float(p_pair[1].value)) > 1e-4


def test_class2_core_length_matched_otf_decoys():
    import random

    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

    prot = "ACDEFGHIKLMNPQRSTVWY" * 10
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id={"P1": prot, "P2": prot[::-1]},
        k_uniform=20,
        k_same_protein=0,
        class2_core_lengths=tuple(range(13, 20)),
        class2_core_fraction=0.5,
        apply_to_all_elution_positives=True,
    )
    mhc_i = MHCInput(groove1="A" * 20, groove2="C" * 20, mhc_class="I")
    mhc_ii = MHCInput(groove1="A" * 20, groove2="C" * 20, mhc_class="II")
    pos_i = Observation(
        observation_id="p1",
        source="s",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(mhc_i,),
        value=1.0,
        unit="binary",
        provenance={"requires_on_the_fly_decoys": True},
    )
    pos_ii = Observation(
        observation_id="p2",
        source="s",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLAT",
        mhc=(mhc_ii,),
        value=1.0,
        unit="binary",
        provenance={"requires_on_the_fly_decoys": True},
    )
    rng = random.Random(123)
    aug = sampler.augment_batch([pos_i, pos_ii] * 10, rng)
    c2_core = [r for r in aug if r.provenance.get("background_method") == "core_length_proteome"]
    c2_unif = [
        r
        for r in aug
        if r.provenance.get("background_method") == "uniform_length_proteome"
        and r.mhc[0].mhc_class == "II"
    ]
    c1_unif = [
        r
        for r in aug
        if r.provenance.get("background_method") == "uniform_length_proteome"
        and r.mhc[0].mhc_class == "I"
    ]
    assert len(c2_core) > 60 and len(c2_unif) > 60
    assert all(13 <= len(r.peptide) <= 19 for r in c2_core)
    assert any(len(r.peptide) < 13 or len(r.peptide) > 19 for r in c2_unif)
    assert len(c1_unif) == 200
    assert all(8 <= len(r.peptide) <= 15 for r in c1_unif)


def test_tcell_unknown_track_fallback_and_track_bias_l2():
    import pytest

    from presto.training.modular import train_step

    torch.manual_seed(7)
    known = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
    unseen = TCellTrack("soluble_factor_release", "granzyme_b_release", "intracellular_staining")
    mhc_i = MHCInput(groove1="A" * 25, groove2="C" * 25, mhc_class="I")

    strict_cfg = PrestoConfig(
        endpoints=("ic50", "tcell_response"),
        tcell_tracks=(known,),
        tcell_staged=True,
        d_model=24,
        n_layers=1,
        n_heads=2,
        d_ff=48,
        dropout=0.0,
    )
    fb_cfg = PrestoConfig(
        endpoints=("ic50", "tcell_response"),
        tcell_tracks=(known,),
        tcell_staged=True,
        tcell_class_bias=True,
        tcell_unknown_track_fallback=True,
        d_model=24,
        n_layers=1,
        n_heads=2,
        d_ff=48,
        dropout=0.0,
    )
    strict_model = Presto(strict_cfg).eval()
    fb_model = Presto(fb_cfg).eval()

    row_unseen = Observation(
        observation_id="u1",
        source="s",
        endpoint="tcell_response",
        peptide="SIINFEKL",
        mhc=(mhc_i,),
        tcell_track=unseen,
    )
    with pytest.raises(ValueError, match="outside checkpoint registry"):
        strict_model([row_unseen])

    # Unknown-track fallback succeeds, uses known axis biases (ex_vivo, unreported) + 0 for unseen
    with torch.no_grad():
        fb_model.tcell_staged_head.global_bias.fill_(0.25)
        fb_model.tcell_staged_head.class_biases["I"].fill_(0.15)
        fb_model.tcell_staged_head.track_biases["family"]["soluble_factor_release"].fill_(0.35)
        fb_model.tcell_staged_head.track_biases["response"]["ifng_release"].fill_(1.5)
        pred = fb_model([row_unseen])[0]
    assert pred.diagnostics["tcell_measurement"]["unknown_track_fallback"] is True
    expected = float(pred.components["tcell_recognition"]) + 0.15 + 0.25 + 0.35
    assert abs(float(pred.value) - expected) < 1e-5

    # track_bias_l2 shrinkage adds finite penalty and drives gradients on track_biases
    fb_model.train()
    opt = torch.optim.SGD(fb_model.parameters(), lr=0.1)
    row_train = Observation(
        observation_id="tr1",
        source="s",
        endpoint="tcell_response",
        peptide="SIINFEKL",
        mhc=(mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=known,
    )
    before = float(fb_model.tcell_staged_head.track_biases["response"]["ifng_release"].item())
    metrics = train_step(
        fb_model,
        opt,
        [row_train],
        scales={},
        tcell_track_bias_l2_weight=1.0,
    )
    assert metrics["loss_parts"]["tcell_track_bias_l2"] > 0.0
    after = float(fb_model.tcell_staged_head.track_biases["response"]["ifng_release"].item())
    assert abs(after) < abs(before)


def test_v48_to_v49_warm_start_with_apc_vocab_expansion_and_monotone186(tmp_path: Path):
    from presto.data.assay_measurement import AssayTrack
    from presto.data.modular import TargetScale
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    tr_a = AssayTrack("ic50", "purified", "competitive", "fluorescence")
    cfg_v48 = _mini_config(
        assay_tracks=(tr_a,),
        interventions=("knockout:TAP1",),
        monotonic_tpm_gate=True,
        groove_segment_embedding=True,
        groove_cross_chain=True,
        groove_pocket_pool=True,
        assay_head_mode="nonlinear",
    )
    m_v48 = Presto(cfg_v48).eval()
    with torch.no_grad():
        m_v48.apm_state.tpm_mono_raw.fill_(0.2)
    ckpt = tmp_path / "v48.pt"
    scales = {"ic50": TargetScale(2.0, 1.0, 10), "half_life": TargetScale(1.0, 0.5, 10)}
    save_checkpoint(ckpt, m_v48, scales)

    # Test both B2 (nonlinear + topology + apc vocab expansion) and B3 (monotone_calibrated #186)
    for head_mode in ("nonlinear", "monotone_calibrated"):
        cfg_v49 = _mini_config(
            assay_tracks=(tr_a,),
            interventions=("knockout:TAP1", "transduction:HLA-DM", "transfection:ERAP1"),
            monotonic_tpm_gate=True,
            monotonic_discrete_apm_gate=True,
            groove_segment_embedding=True,
            groove_topology_embedding=True,
            groove_cross_chain=True,
            groove_pocket_pool=True,
            tcell_shared_tcr_trunk=True,
            tcell_unknown_track_fallback=True,
            elution_stability_positive=True,
            elution_stability_grad_scale=0.10,
            elution_ms_gate_max_scale=1.50,
            assay_head_mode=head_mode,
        )
        m_v49 = Presto(cfg_v49).eval()
        initialize_from_checkpoint(
            m_v49,
            ckpt,
            allow_interaction_expansion=True,
            allow_apc_vocab_expansion=True,
        )
        # Existing TPM mono columns preserved, new transduction columns initialized to 0.0
        assert float(m_v49.apm_state.tpm_mono_raw.detach().abs().max()) > 0.15
        for pname, param in m_v49.named_parameters():
            if pname in m_v49.trained_elements:
                assert m_v49.trained_elements[pname].shape == param.shape
        obs_elut = Observation(
            observation_id="e1",
            source="s",
            endpoint="elution_observation",
            peptide="SIINFEKL",
            mhc=_sample_mhc("I"),
            value=1.0,
            unit="binary",
            split="train",
            context=Context(
                interventions={"transduction:HLA-DM": ContextAssertion(state="present")}
            ),
        )
        obs_tc = Observation(
            observation_id="t1",
            source="s",
            endpoint="tcell_response",
            peptide="SIINFEKL",
            mhc=_sample_mhc("I"),
            value=1.0,
            unit="binary",
            split="train",
            tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        )
        obs_ic50 = Observation(
            observation_id="a1",
            source="s",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=_sample_mhc("I"),
            value=50.0,
            unit="nM",
            qualifier="=",
            split="train",
        )
        m_v49.train()
        from presto.training.modular import train_step

        opt = torch.optim.AdamW(m_v49.parameters(), lr=1e-4)
        step_m = train_step(
            m_v49,
            opt,
            [obs_elut, obs_tc, obs_ic50],
            scales=scales,
            tcell_track_bias_l2_weight=0.02,
            ms_response_elution_l2_weight=0.05,
        )
        assert step_m["loss"] > 0.0
