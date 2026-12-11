"""Unit & physical-invariant tests for Presto v5.2 Wave 8B:

- GrooveGeometry v2 (asymmetric stretch vs. bulge stiffness + variable 8/9-mer subcores + L>=5)
- `_GAP_ID=20` vacant-pocket short-core alignment (Mode A stretched, Mode B Tax8 empty A-pocket,
  Mode C empty F-pocket — zero residue duplication on 5..8-mers!)
- One unified class-agnostic `5..42` OTF decoy length range across all MHC
- Required 4-domain MHC ectodomain `(groove1, groove2, stalk1, stalk2)` + friendly lookup API
- Species- & receptor-agnostic `ReceptorDockingModule` + `MHCTraffickingModule`
- Simultaneous full-DAG `Presto.predict_all(...)` emitting Q0–Q5 with strict causal isolation
- Offline T-cell metadata/flank curation + disabling runtime `provenance` enrichment in `forward()`
- Wave 8A -> Wave 8B warm-start + batched/scalar/prefetch parity + gradient flow
"""

from __future__ import annotations

import random

import pytest
import torch

from presto.data.curate_tcell_context import (
    build_peptide_flank_lookup,
    curate_tcell_observations,
)
from presto.data.ectodomain import (
    STANDARD_RECEPTOR_BUNDLE,
    ReceptorInput,
    resolve_mhc,
    resolve_receptor,
)
from presto.data.modular import Context, ContextAssertion, MHCInput, Observation
from presto.data.tcell_assay import TCellTrack
from presto.models.defaults import default_model_config
from presto.models.groove_geometry import (
    GrooveGeometryModule,
    unified_candidates_v2_cached,
)
from presto.models.imgt_groove import (
    _GAP_ID,
    DirectPocketBilinearHead,
    _short_core_gap_alignments,
    imgt_pan_class_aa_ids,
    peptide_core_aa_ids,
)
from presto.models.mhc_trafficking import TRAFFICKING_ROUTES
from presto.models.presto import Presto, PrestoConfig
from presto.models.receptor_docking import ReceptorDockingModule
from presto.training.cuda_prefetch import prepack_batch_cpu, prepared_batch_context
from presto.training.famo import FAMOBalancer
from presto.training.modular import (
    TargetScale,
    initialize_from_checkpoint,
    save_checkpoint,
    train_step,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

_A02_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A02_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD"
)
_A02_S1 = (
    "APKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWE"
)
_B2M_H = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPK"
    "IVKWDRDM"
)
_B2M_M = (
    "IQKTPQIQVYSRHPPENGKPNILNCYVTQFHPPHIEIQMLKNGKKIPKVEMSDMSFSKDWSFYILAHTEFTPTETDTYACRVKHASMAEPK"
    "TVYWDRDM"
)
_DRA_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DRB1_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQ"
    "RRV"
)
_DRA_S1 = (
    "VPPEVTVLTNSPVELREPNVLICFIDKFTPPVVNVTWLRNGKPVTTGVSETVFLPREDHLFRKFHYLPFLPSTEDVYDCRVEHWGLDEPLLK"
    "HWE"
)
_DRB1_S2 = (
    "EPKVTVYPSKTQPLQHHNLLVCSVSGFYPGSIEVRWFRNGQEEKAGVVSTGLIQNGDWTFQTLVMLETVPRSGEVYTCQVEHPSVTSPLTVEWR"
)


def _mhc_i_4d() -> MHCInput:
    return MHCInput(
        groove1=_A02_G1,
        groove2=_A02_G2,
        mhc_class="I",
        stalk1=_A02_S1,
        stalk2=_B2M_H,
    )


def _mhc_ii_4d() -> MHCInput:
    return MHCInput(
        groove1=_DRA_G1,
        groove2=_DRB1_G2,
        mhc_class="II",
        stalk1=_DRA_S1,
        stalk2=_DRB1_S2,
    )


def _mini_cfg(**overrides) -> PrestoConfig:
    d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        max_length=256,
        endpoints=["ic50", "half_life", "elution_observation", "tcell_response"],
        assay_tracks=[
            {
                "endpoint": "ic50",
                "preparation": "purified",
                "mechanism": "competitive",
                "detector": "fluorescence",
            }
        ],
        tcell_tracks=[
            {
                "family": "soluble_factor_release",
                "response": "ifng_release",
                "method": "elispot",
            },
            {
                "family": "pmhc_multimer",
                "response": "multimer_binding",
                "method": "multimer",
            },
        ],
        components=["B2M", "TAP1", "CIITA"],
        component_activity_units={"B2M": "log1p_tpm", "TAP1": "log1p_tpm", "CIITA": "log1p_tpm"},
        cell_types=["pbmc_leukocyte"],
        cytokines=["IFNG"],
        interventions=["knockout:TAP1"],
        processing_pathways=[
            "cytosolic_proteasome",
            "tap_transport",
            "erap_trimming",
            "plc_tapasin",
            "tapbpr",
        ],
        imgt_pocket_slot_scheme="mhcseqs_union58",
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        exogenous_loading_bypass=True,
        composable_processing_pathways=True,
        tcell_bio_context=True,
        unified_groove_geometry=True,
        groove_geometry_use_topology=True,
        groove_geometry_v2=True,
        receptor_docking=True,
        mhc_trafficking=True,
        allow_runtime_provenance_enrichment=False,
    )
    d.update(overrides)
    return PrestoConfig.from_dict(d)


def test_groove_geometry_v2_asymmetric_stretch_vs_bulge_and_candidates():
    with pytest.raises(ValueError, match=">= 5"):
        unified_candidates_v2_cached("ABCD")

    # 9-mer enumerates canonical 9-mer + 2 sliding 8-mer subcores
    c9 = unified_candidates_v2_cached("NLVPMVATV")
    cores9 = {c for _, c, _ in c9}
    assert "NLVPMVATV" in cores9
    assert "NLVPMVAT" in cores9
    assert "LVPMVATV" in cores9

    # 7-mer & 8-mer get clean singleton full-span core
    assert len(unified_candidates_v2_cached("NLVPMVA")) == 1
    assert len(unified_candidates_v2_cached("SIINFEKL")) == 1

    # Asymmetric stretch vs. bulge: pulling taut (L < pref) is stiffer than bulging (L > pref)
    torch.manual_seed(0)
    gg = GrooveGeometryModule(d_model=16, use_topology_hint=False, asymmetric_stretch_bulge=True)
    g1 = torch.randn(1, 16)
    g2 = torch.randn(1, 16)
    params = gg.predict_allele_params(g1, g2)
    assert float(params["stretch_stiffness"].item()) > float(params["bulge_stiffness"].item())

    # Compare equal-magnitude deviation (-2 aa stretched vs. 0 optimal vs. +2 aa bulged)
    pref = params["pref_core_len"].squeeze(0)
    n_ext = torch.zeros(3)
    c_ext = torch.zeros(3)
    c_lens = torch.stack([pref - 2.0, pref, pref + 2.0])
    dg = gg.register_energy_delta(
        {k: v.squeeze(0) for k, v in params.items()}, n_ext, c_ext, c_lens
    )
    assert float(dg[1].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(dg[0].item()) > float(dg[2].item()) > 0.0


def test_gap_aligned_short_cores_zero_duplication_and_tax8_mode_b():
    # Verify zero residue duplication across Mode A / Mode B / Mode C for L = 5, 6, 7, 8
    for L in (5, 6, 7, 8):
        ids = torch.arange(L, dtype=torch.long).unsqueeze(0)  # distinct token per residue
        mode_a, mode_b, mode_c = _short_core_gap_alignments(ids)
        for m in (mode_a, mode_b, mode_c):
            assert m.shape == (1, 9)
            non_gap = [int(x) for x in m[0].tolist() if int(x) != _GAP_ID]
            assert non_gap == list(range(L)), f"Residue lost or duplicated for L={L}: {m}"
        assert int(mode_b[0, 0].item()) == _GAP_ID  # vacant A-pocket (P1)
        assert int(mode_c[0, 8].item()) == _GAP_ID  # vacant F-pocket (P9)

    # Tax8 (LFGYPVYV) Mode B physics check:
    # Configure P2 (slot 1) to strongly reward 'L' and penalize 'F', and P9 (slot 8) to reward 'V'.
    head = DirectPocketBilinearHead(
        mhc_classes=("I",),
        d_rank=4,
        d_hidden=16,
        dropout=0.0,
        gap_aligned_short_cores=True,
        energy_direction=-1,
    ).eval()
    sub = head.by_class["I"]
    l_id = peptide_core_aa_ids("L")[0]
    f_id = peptide_core_aa_ids("F")[0]
    v_id = peptide_core_aa_ids("V")[0]
    with torch.no_grad():
        sub.pep_u.zero_()
        sub.mhc_v.zero_()
        sub.pep_bias.zero_()
        sub.mhc_bias.zero_()
        # Strong B-pocket L anchor (-4.0 ΔG) & F clash (+3.0 ΔG), strong F-pocket V anchor (-2.0)
        sub.pep_bias[1, l_id] = -4.0
        sub.pep_bias[1, f_id] = +3.0
        sub.pep_bias[8, v_id] = -2.0
        sub.empty_a_cost_raw.fill_(-1.0)  # softplus(-1) ~ 0.31 log10(nM) water-bridge cost

    pan = torch.tensor([imgt_pan_class_aa_ids(_A02_G1, _A02_G2, "I")], dtype=torch.long)
    pfr = torch.tensor([[0.0, 0.0, 2.1972]], dtype=torch.float32)
    tax8_ids = torch.tensor([peptide_core_aa_ids("LFGYPVYV")], dtype=torch.long)
    # Mode A puts F in P2 -> +3.0 - 2.0 = +1.0; Mode B puts L in P2 -> -4.0 - 2.0 + 0.31 = -5.69!
    dg_tax8 = float(head(tax8_ids, pan, pfr, "I").item())
    assert dg_tax8 < -4.5, f"Expected Mode B vacant A-pocket shift to dominate Tax8, got {dg_tax8}"


def test_unified_5_to_42_otf_decoy_sampler_class_agnostic():
    prot = "M" + "ACDEFGHIKLMNPQRSTVWY" * 12
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id={"P1": prot},
        k_uniform=40,
        k_same_protein=0,
        unified_lengths=tuple(range(5, 43)),
        unified_parent_length_fraction=0.0,
        apply_to_all_elution_positives=True,
    )
    row_i = Observation(
        observation_id="pos_i",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(_mhc_i_4d(),),
        split="train",
        value=1,
    )
    row_ii = Observation(
        observation_id="pos_ii",
        endpoint="elution_observation",
        source="ms",
        peptide="PKYVKQNTLKLATGR",
        mhc=(_mhc_ii_4d(),),
        split="train",
        value=1,
    )
    rng = random.Random(42)
    aug_i = sampler.augment_batch([row_i], rng)[1:]
    aug_ii = sampler.augment_batch([row_ii], rng)[1:]
    lens_i = [len(r.peptide) for r in aug_i]
    lens_ii = [len(r.peptide) for r in aug_ii]
    assert min(lens_i) >= 5 and max(lens_i) <= 42
    assert min(lens_ii) >= 5 and max(lens_ii) <= 42
    # Both classes draw from the same broad 5..42 distribution (Class I sees >25, Class II sees <11)
    assert any(L > 25 for L in lens_i)
    assert any(L < 11 for L in lens_ii)


def test_4domain_ectodomain_lookup_and_receptor_docking():
    # Friendly category -> sequence receptor lookups
    for alias in STANDARD_RECEPTOR_BUNDLE:
        rec = resolve_receptor(alias)
        rec.validate()
        if alias == "coreceptor_independent":
            assert rec.chain1 is None and rec.chain2 is None
        else:
            assert rec.chain1 is not None and len(rec.chain1) >= 100
    m_cd8 = resolve_receptor("CD8", species="mouse")
    h_cd8 = resolve_receptor("CD8", species="human")
    assert m_cd8.chain1 != h_cd8.chain1

    # Friendly MHC -> 4-domain lookup via mhcseqs
    a02 = resolve_mhc("HLA-A*02:01")
    assert a02.stalk1 and a02.stalk2 and len(a02.stalk1) >= 85 and len(a02.stalk2) >= 95
    drb = resolve_mhc("HLA-DRB1*01:01")
    assert drb.mhc_class == "II" and drb.stalk1 and drb.stalk2
    dq = resolve_mhc("HLA-DQA1*05:01/HLA-DQB1*02:01")
    assert dq.mhc_class == "II" and dq.stalk1 and dq.stalk2

    # ReceptorDockingModule responds to membrane-proximal stalk swaps (chimeric AAD stalk!)
    torch.manual_seed(11)
    dock = ReceptorDockingModule(d_model=16, d_dock=16).eval()
    g1, g2 = torch.randn(1, 16), torch.randn(1, 16)
    s1_h, s2_h = torch.randn(1, 16), torch.randn(1, 16)
    s1_m, s2_m = torch.randn(1, 16), torch.randn(1, 16)
    r1, r2 = torch.randn(1, 16), torch.randn(1, 16)
    out_h = dock(g1, g2, s1_h, s2_h, r1, r2)
    out_m = dock(g1, g2, s1_m, s2_m, r1, r2)
    out_indep = dock(g1, g2, s1_h, s2_h, None, None)
    assert abs(float(out_h["logit"].detach()) - float(out_m["logit"].detach())) > 1e-4
    assert 0.0 < float(out_indep["prob"].detach()) < 1.0


def test_mhc_trafficking_and_predict_all_full_dag_causal_isolation():
    torch.manual_seed(3)
    model = Presto(_mini_cfg()).eval()
    m1 = _mhc_i_4d()
    row_wt = Observation(
        observation_id="wt",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(m1,),
        context=Context(source_n="ACDEF", source_c="GHIKL", delivery="endogenous"),
        split="validation",
    )
    row_morozov = Observation(
        observation_id="morozov_tapbpr",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(m1,),
        context=Context(
            source_n="YYYYY",
            source_c="WWWWW",
            delivery="peptide",
            processing_pathways={
                "cytosolic_proteasome": ContextAssertion("absent"),
                "tap_transport": ContextAssertion("absent"),
                "erap_trimming": ContextAssertion("absent"),
                "plc_tapasin": ContextAssertion("absent"),
                "tapbpr": ContextAssertion("present"),
            },
        ),
        split="validation",
    )
    row_alleleless = Observation(
        observation_id="bulk_only",
        endpoint="elution_observation",
        source="ms",
        peptide="NLVPMVATV",
        mhc=(),
        split="validation",
    )
    custom_shark = ReceptorInput(
        name="shark_CD4_like",
        chain1="ACDEFGHIKLMNPQRSTVWY" * 4,
        chain2=None,
        species="Ginglymostoma cirratum",
    )
    res = model.predict_all(
        [row_wt, row_morozov, row_alleleless],
        receptors=(*STANDARD_RECEPTOR_BUNDLE, custom_shark),
    )
    assert len(res) == 3
    r_wt, r_mor, r_none = res

    # Q0 strict causal isolation: identical across WT vs Morozov flanks/pathways/delivery!
    assert abs(float(r_wt["q0_biophysics"]["ic50"]) - float(r_mor["q0_biophysics"]["ic50"])) < 1e-6
    assert (
        abs(
            float(r_wt["q0_biophysics"]["kinetics"]["half_life"])
            - float(r_mor["q0_biophysics"]["kinetics"]["half_life"])
        )
        < 1e-6
    )
    assert len(r_wt["q0_biophysics"]["groove_geometry"]) == 1
    assert "stretch_stiffness" in r_wt["q0_biophysics"]["groove_geometry"][0]

    # Q2 trafficking simplex sums to 1.0 and shifts away from er_plc under Morozov pathway KO!
    tr_wt = r_wt["q2_loading_trafficking"]["trafficking_routes"][0]
    tr_mor = r_mor["q2_loading_trafficking"]["trafficking_routes"][0]
    assert sum(tr_wt.values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(tr_mor.values()) == pytest.approx(1.0, abs=1e-5)
    assert set(tr_wt.keys()) == set(TRAFFICKING_ROUTES)
    assert tr_mor["er_plc"] < tr_wt["er_plc"]
    assert tr_mor["non_er_tapbpr"] > tr_wt["non_er_tapbpr"]

    # Q3/Q4 additive MS_Obs = Pres + ms_response
    pres = float(r_wt["q3_surface_abundance"]["elution_presentation"])
    ms_r = float(r_wt["q4_ms_observation"]["ms_response"])
    ms_obs = float(r_wt["q4_ms_observation"]["ms_observation"])
    assert ms_obs == pytest.approx(pres + ms_r, abs=1e-4)

    # Q5 simultaneous receptor docking (all 6 standard + custom shark receptor) & T-cell tracks
    dock = r_wt["q5_effector_and_tcell"]["receptor_docking"]
    assert "human_CD8" in dock and "human_CD4" in dock and "shark_CD4_like" in dock
    assert len(r_wt["q5_effector_and_tcell"]["tcell_values"]) == 2
    # pmhc_multimer strictly bypasses APC processing & flanks!
    assert (
        abs(
            float(r_wt["q5_effector_and_tcell"]["tcell_multimer_binding"])
            - float(r_mor["q5_effector_and_tcell"]["tcell_multimer_binding"])
        )
        < 1e-5
    )

    # Allele-less row leaves pMHC/T-cell fields None without crashing
    assert r_none["q0_biophysics"] is None
    assert r_none["q5_effector_and_tcell"] is None


def test_wave8b_warm_start_from_wave8a_parity_grads_and_offline_curation(tmp_path):
    torch.manual_seed(5)
    parent_cfg = _mini_cfg(
        groove_geometry_v2=False,
        receptor_docking=False,
        mhc_trafficking=False,
        allow_runtime_provenance_enrichment=True,
    )
    parent = Presto(parent_cfg)
    scales = {
        "ic50": TargetScale(2.0, 1.0, 10),
        "half_life": TargetScale(1.5, 0.5, 10),
    }
    ckpt_path = tmp_path / "wave8a_parent.pt"
    save_checkpoint(ckpt_path, parent, scales)
    child_cfg = _mini_cfg()
    child = Presto(child_cfg)
    # Lossless warm-start from Wave 8A checkpoint into Wave 8B!
    initialize_from_checkpoint(child, ckpt_path, allow_interaction_expansion=True)

    m1 = _mhc_i_4d()
    m2 = _mhc_ii_4d()
    rows = [
        Observation(
            observation_id="e5",
            endpoint="elution_observation",
            source="ms",
            peptide="NLVPM",
            mhc=(m1,),
            split="train",
            value=0,
            unit="binary",
        ),
        Observation(
            observation_id="e7",
            endpoint="elution_observation",
            source="ms",
            peptide="NLVPMVA",
            mhc=(m1,),
            split="train",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="e8",
            endpoint="elution_observation",
            source="ms",
            peptide="LFGYPVYV",
            mhc=(m1,),
            split="train",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="e9",
            endpoint="elution_observation",
            source="ms",
            peptide="NLVPMVATV",
            mhc=(m1,),
            split="train",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="e11_ii",
            endpoint="elution_observation",
            source="ms",
            peptide="PKYVKQNTLKL",
            mhc=(m2,),
            split="train",
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="ic8",
            endpoint="ic50",
            source="iedb",
            peptide="LFGYPVYV",
            mhc=(m1,),
            split="train",
            value=50.0,
            unit="nM",
        ),
    ]

    # Strict batched vs scalar vs CUDA-prefetch parity across 5..11-mer cores
    child.eval()
    prepared = prepack_batch_cpu(rows, config=child.config, pin_memory=False)
    with torch.no_grad():
        child._fast_train_diagnostics = False
        b_outs = child(rows)
        s_outs = [child([r])[0] for r in rows]
        with prepared_batch_context(child, prepared):
            p_outs = child(rows)
    for bo, so, po in zip(b_outs, s_outs, p_outs, strict=True):
        assert abs(float(bo.value) - float(so.value)) < 1e-4
        assert abs(float(bo.value) - float(po.value)) < 1e-4

    # Verify gradients flow into stretch_head and empty_a/f_cost_raw during train_step
    child.train()
    opt = torch.optim.AdamW(child.parameters(), lr=1e-2)
    before_stretch = child.groove_geometry.stretch_head.bias.detach().clone()
    before_empty_a = child.direct_pocket_bilinear.by_class["I"].empty_a_cost_raw.detach().clone()
    scales = {
        "ic50": TargetScale(2.0, 1.0, 10),
        "half_life": TargetScale(1.5, 0.5, 10),
    }
    train_step(
        child,
        opt,
        rows,
        scales,
        normalization="famo",
        famo_balancer=FAMOBalancer(),
        micro_batch_max_rows=4,
    )
    assert float((child.groove_geometry.stretch_head.bias.detach() - before_stretch).abs()) > 0.0
    assert (
        float(
            (
                child.direct_pocket_bilinear.by_class["I"].empty_a_cost_raw.detach()
                - before_empty_a
            ).abs()
        )
        > 0.0
    )

    # Offline T-cell metadata & flank curation
    prot = "MMMMACDEFNLVPMVATVGHIKLWWWW"
    flanks = build_peptide_flank_lookup([prot], ["NLVPMVATV"], flank_len=5)
    raw_tc = Observation(
        observation_id="tc1",
        endpoint="tcell_response",
        source="iedb",
        peptide="NLVPMVATV",
        mhc=(MHCInput(groove1=_A02_G1, groove2=_A02_G2, mhc_class="I"),),
        tcell_track=TCellTrack("pmhc_multimer", "multimer_binding", "multimer"),
        provenance={"disease": "melanoma"},
        split="train",
        value=1,
        unit="binary",
    )
    curated, stats = curate_tcell_observations(
        [raw_tc], flank_lookup=flanks, enrich_4domain_mhc=True
    )
    assert stats["delivery_populated"] == 1
    assert stats["in_vivo_exposure_populated"] == 1
    assert stats["flanks_populated"] == 1
    assert stats["four_domain_mhc"] == 1
    assert curated[0].context.delivery == "preformed_pmhc"
    assert curated[0].context.in_vivo_exposure == "cancer"
    assert curated[0].context.source_n == "ACDEF"
    assert curated[0].context.source_c == "GHIKL"
    assert curated[0].mhc[0].stalk1 and curated[0].mhc[0].stalk2
