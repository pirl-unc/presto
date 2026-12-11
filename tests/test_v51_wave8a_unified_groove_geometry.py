"""Wave 8A tests: Unified Groove Geometry, openness-gated PFRs, mixed-length scalar/vectorized
parity, warm-start migration, gradient flow, and groove geometry interpretability audit."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from presto.data.modular import MHCInput, Observation
from presto.data.tcell_assay import TCellTrack
from presto.models.defaults import default_model_config
from presto.models.groove_geometry import GrooveGeometryModule, unified_candidates
from presto.models.presto import Presto, PrestoConfig
from presto.training.famo import FAMOBalancer
from presto.training.isolated_assay_eval import compute_groove_geometry_audit
from presto.training.modular import (
    TargetScale,
    initialize_from_checkpoint,
    save_checkpoint,
    train_step,
)

_A2_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_DR1_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRR"
)


def _mini_cfg(**overrides) -> PrestoConfig:
    d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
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
            }
        ],
        components=["B2M", "TAP1", "CIITA"],
        component_activity_units={"B2M": "log1p_tpm", "TAP1": "log1p_tpm", "CIITA": "log1p_tpm"},
        cell_types=["pbmc_leukocyte"],
        cytokines=["IFNG"],
        interventions=["knockout:TAP1"],
        imgt_pocket_slot_scheme="mhcseqs_union58",
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        composable_processing_pathways=True,
        source_context_abundance=True,
        tcell_bio_context=True,
        unified_groove_geometry=True,
        groove_geometry_use_topology=True,
    )
    d.update(overrides)
    return PrestoConfig.from_dict(d)


def _mhc_i() -> MHCInput:
    return MHCInput(
        groove1=_A2_G1, groove2=_A2_G2, mhc_class="I", species1="human", species2="human"
    )


def _mhc_ii() -> MHCInput:
    return MHCInput(
        groove1=_DR1_G1, groove2=_DR1_G2, mhc_class="II", species1="human", species2="human"
    )


def _obs(**kwargs) -> Observation:
    kwargs.setdefault("source", "test_w8a")
    ep = kwargs.get("endpoint", "")
    if kwargs.get("value") is not None and "unit" not in kwargs:
        if ep in ("elution_observation", "tcell_response"):
            kwargs["unit"] = "binary"
            kwargs["value"] = int(round(float(kwargs["value"])))
        elif ep == "ic50":
            kwargs["unit"] = "nM"
        elif ep == "half_life":
            kwargs["unit"] = "min"
    return Observation(**kwargs)


def _scales() -> dict[str, TargetScale]:
    return {
        "ic50": TargetScale(mean=2.5, scale=1.4, exact_count=10),
        "half_life": TargetScale(mean=1.5, scale=0.8, exact_count=10),
    }


def test_unified_candidates_enumeration_is_class_agnostic():
    assert len(unified_candidates("SIINFEKL")) == 1  # 8-mer
    assert len(unified_candidates("NLVPMVATV")) == 1  # 9-mer
    c10 = unified_candidates("NLVPMVATVK")
    assert len(c10) == 3  # (0,10) bulge, (0,9) C-ext, (1,9) N-ext
    assert {(s, len(c)) for s, c, _ in c10} == {(0, 10), (0, 9), (1, 9)}
    c11 = unified_candidates("NLVPMVATVKA")
    assert len(c11) == 6  # (0,11), (0..2,9), (0,10), (1,10)
    c15 = unified_candidates("PKYVKQNTLKLATGR")
    assert len(c15) == 10  # (0,15) + 7x9-mer + (0,10) + (5,10)
    c20 = unified_candidates("PKYVKQNTLKLATGRAAAAA")
    assert len(c20) == 12  # 20 - 8 sliding 9-mers


def test_openness_gated_pfr_and_steric_clash_physics():
    torch.manual_seed(7)
    gg = GrooveGeometryModule(d_model=32, use_topology_hint=False)
    n_ext = torch.tensor([0.0, 0.0, 2.0, 2.0])
    c_ext = torch.tensor([0.0, 2.0, 0.0, 2.0])
    c_len = torch.tensor([11.0, 9.0, 9.0, 9.0])

    # Closed-both allele: strong N/C clash on overhangs
    closed = {
        "open_n": torch.tensor(0.01),
        "open_c": torch.tensor(0.01),
        "pref_core_len": torch.tensor(9.0),
        "bulge_stiffness": torch.tensor(0.1),
    }
    dg_closed = gg.register_energy_delta(closed, n_ext, c_ext, c_len)
    assert float(dg_closed[1]) > float(dg_closed[0])  # C-ext penalized when C closed
    assert float(dg_closed[2]) > float(dg_closed[0])  # N-ext penalized when N closed
    assert float(dg_closed[3]) > float(dg_closed[1])  # both-ext penalized most

    # Open-C allele (Tyr84-swing Class I): C-ext has near-zero clash while N-ext is penalized!
    open_c_only = {**closed, "open_c": torch.tensor(0.99)}
    dg_oc = gg.register_energy_delta(open_c_only, n_ext, c_ext, c_len)
    assert float(dg_oc[1]) < 0.05  # C-ext free to slide out!
    assert float(dg_oc[2]) > float(dg_oc[1]) + 0.3  # N-ext still blocked

    # Openness-gated PFR features on Presto._pfr_features
    model = Presto(_mini_cfg()).eval()
    pep_a = "AAANLVPMVATVKKK"
    pep_b = "DDDNLVPMVATVKKK"  # Changed N-PFR only
    pep_c = "AAANLVPMVATVEEE"  # Changed C-PFR only
    rc_a = [(3, "NLVPMVATV", [1.386, 1.386, 2.773])]
    with torch.no_grad():
        _, toks = model._encode(
            [
                _obs(
                    observation_id=f"p{i}",
                    endpoint="ic50",
                    peptide=p,
                    mhc=(_mhc_i(),),
                    split="validation",
                    value=100.0,
                )
                for i, p in enumerate((pep_a, pep_b, pep_c))
            ]
        )
        # Closed both: N-PFR & C-PFR both gated to exact 0
        z = torch.tensor(0.0)
        one = torch.tensor(1.0)
        fa_00 = model._pfr_features(pep_a, rc_a, toks, open_n=z, open_c=z)
        fb_00 = model._pfr_features(pep_b, rc_a, toks, open_n=z, open_c=z)
        fc_00 = model._pfr_features(pep_c, rc_a, toks, open_n=z, open_c=z)
        assert float((fa_00 - fb_00).abs().max()) < 1e-6
        assert float((fa_00 - fc_00).abs().max()) < 1e-6

        # Open C only: sensitive to C-PFR change (pep_c), invariant to N-PFR change (pep_b)!
        fa_01 = model._pfr_features(pep_a, rc_a, toks, open_n=z, open_c=one)
        fb_01 = model._pfr_features(pep_b, rc_a, toks, open_n=z, open_c=one)
        fc_01 = model._pfr_features(pep_c, rc_a, toks, open_n=z, open_c=one)
        # Check PFR_N slice (first d_model) is exact zero and PFR_C slice differs for pep_c
        assert float(fa_01[:, :32].abs().max()) == 0.0
        assert float((fa_01[:, 32:64] - fc_01[:, 32:64]).abs().max()) > 1e-2
        assert float(fb_01[:, :32].abs().max()) == 0.0

        # Open N only: PFR_C is exact zero and PFR_N differs for pep_b!
        fa_10 = model._pfr_features(pep_a, rc_a, toks, open_n=one, open_c=z)
        fb_10 = model._pfr_features(pep_b, rc_a, toks, open_n=one, open_c=z)
        assert float(fa_10[:, 32:64].abs().max()) == 0.0
        assert float((fa_10[:, :32] - fb_10[:, :32]).abs().max()) > 1e-2


@pytest.mark.parametrize("use_topo", [True, False])
def test_unified_groove_scalar_vs_vectorized_parity_mixed_lengths(use_topo: bool):
    torch.manual_seed(17)
    model = Presto(
        _mini_cfg(unified_groove_geometry=True, groove_geometry_use_topology=use_topo)
    ).eval()
    m1, m2 = _mhc_i(), _mhc_ii()
    el_track = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
    rows = [
        _obs(
            observation_id="e8",
            endpoint="elution_observation",
            peptide="SIINFEKL",
            mhc=(m1,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="e9",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(m1,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="e10",
            endpoint="elution_observation",
            peptide="NLVPMVATVK",
            mhc=(m1,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="e11",
            endpoint="elution_observation",
            peptide="NLVPMVATVKA",
            mhc=(m1,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="e15_i",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGR",
            mhc=(m1,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="e20_i",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGRAAAAA",
            mhc=(m1,),
            split="validation",
            value=0,
        ),
        _obs(
            observation_id="e15_ii",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGR",
            mhc=(m2,),
            split="validation",
            value=1,
        ),
        _obs(
            observation_id="ic11_i",
            endpoint="ic50",
            peptide="NLVPMVATVKA",
            mhc=(m1,),
            split="validation",
            value=80.0,
        ),
        _obs(
            observation_id="ic15_ii",
            endpoint="ic50",
            peptide="PKYVKQNTLKLATGR",
            mhc=(m2,),
            split="validation",
            value=150.0,
        ),
        _obs(
            observation_id="hl11_i",
            endpoint="half_life",
            peptide="NLVPMVATVKA",
            mhc=(m1,),
            split="validation",
            value=120.0,
        ),
        _obs(
            observation_id="tc11_i",
            endpoint="tcell_response",
            peptide="NLVPMVATVKA",
            mhc=(m1,),
            tcell_track=el_track,
            split="validation",
            value=1,
        ),
    ]
    with torch.no_grad():
        # Batched vectorized forward
        model._fast_train_diagnostics = False
        batch_outs = model(rows)
        # Single-row scalar forward (exercises unbatched fallback on each row independently!)
        scalar_outs = [model([r])[0] for r in rows]
        # Fast-train-diagnostics vectorized forward
        model._fast_train_diagnostics = True
        fast_outs = model(rows)

    for r, bo, so, fo in zip(rows, batch_outs, scalar_outs, fast_outs, strict=True):
        assert abs(float(bo.value) - float(so.value)) < 1e-4, (
            f"batch vs scalar mismatch on {r.observation_id}"
        )
        assert abs(float(bo.value) - float(fo.value)) < 1e-4, (
            f"batch vs fast mismatch on {r.observation_id}"
        )


def test_wave8a_warmstart_train_step_grads_and_audit(tmp_path: Path):
    torch.manual_seed(99)
    parent = Presto(_mini_cfg(unified_groove_geometry=False))
    ckpt = tmp_path / "parent.pt"
    save_checkpoint(ckpt, parent, _scales())

    child = Presto(_mini_cfg(unified_groove_geometry=True, groove_geometry_use_topology=True))
    with pytest.raises(ValueError, match="allow_interaction_expansion"):
        initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=False)
    initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=True)

    m1, m2 = _mhc_i(), _mhc_ii()
    batch = [
        _obs(
            observation_id="tr_e11",
            endpoint="elution_observation",
            peptide="NLVPMVATVKA",
            mhc=(m1,),
            split="train",
            value=1,
        ),
        _obs(
            observation_id="tr_e11n",
            endpoint="elution_observation",
            peptide="ACDEFGHIKLM",
            mhc=(m1,),
            split="train",
            value=0,
        ),
        _obs(
            observation_id="tr_e15",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGR",
            mhc=(m2,),
            split="train",
            value=1,
        ),
        _obs(
            observation_id="tr_e15n",
            endpoint="elution_observation",
            peptide="GGGGGGGGGGGGGGG",
            mhc=(m2,),
            split="train",
            value=0,
        ),
        _obs(
            observation_id="tr_ic10",
            endpoint="ic50",
            peptide="NLVPMVATVK",
            mhc=(m1,),
            split="train",
            value=50.0,
        ),
        _obs(
            observation_id="tr_ic15",
            endpoint="ic50",
            peptide="PKYVKQNTLKLATGR",
            mhc=(m2,),
            split="train",
            value=200.0,
        ),
    ]
    opt = torch.optim.AdamW(child.parameters(), lr=1e-3)
    before = {
        n: p.detach().clone()
        for n, p in child.named_parameters()
        if n.startswith("groove_geometry.")
    }
    res = train_step(
        child,
        opt,
        batch,
        _scales(),
        normalization="famo",
        famo_balancer=FAMOBalancer(),
        micro_batch_max_rows=3,
    )
    assert res["loss_parts"]["micro_batches"] >= 2
    # Verify gradients actually updated GrooveGeometryModule parameters!
    moved = sum(
        1
        for n, p in child.named_parameters()
        if n.startswith("groove_geometry.") and float((p.detach() - before[n]).abs().max()) > 0.0
    )
    assert moved >= 5

    # Verify interpretability audit (including 11-mer Class II support & pct_any_ext)
    cls2_11mer = _obs(
        observation_id="tr_e11_ii",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKL",  # 11-mer Class II binder
        mhc=(m2,),
        split="validation",
        value=1,
    )
    audit = compute_groove_geometry_audit(
        child,
        allele_catalog={"I": {"HLA-A*02:01": m1}, "II": {"HLA-DRB1*01:01": m2}},
        elution_rows=batch[:4] + [cls2_11mer],
    )
    assert "HLA-A*02:01" in audit["alleles"]
    assert "HLA-DRB1*01:01" in audit["alleles"]
    assert audit["alleles"]["HLA-DRB1*01:01"]["open_n"] > audit["alleles"]["HLA-A*02:01"]["open_n"]
    assert "clsI_10_14mer" in audit["register_modes"]
    assert "clsII_11_25mer" in audit["register_modes"]
    assert "pct_any_ext" in audit["register_modes"]["clsII_11_25mer"]
    assert audit["register_modes"]["clsII_11_25mer"]["n"] >= 2


def test_wave8a_cuda_prefetch_prepack_encodes_all_unified_cores():
    """Regression test: CUDA prefetcher must pre-pack ALL unified sliding 9/10-mer Class I cores."""
    from presto.training.cuda_prefetch import prepack_batch_cpu, prepared_batch_context

    torch.manual_seed(7)
    model = Presto(_mini_cfg(unified_groove_geometry=True)).eval()
    m1 = _mhc_i()
    # 11-mer & 12-mer Class I peptides generate sliding 9-mer & 10-mer cores under unified geometry
    rows = [
        _obs(
            observation_id=f"pf_{i}",
            endpoint="elution_observation",
            peptide=pep,
            mhc=(m1,),
            split="train",
            value=i % 2,
        )
        for i, pep in enumerate(
            [
                "EEVAIILASRK",  # 11-mer containing 9-mer 'EEVAIILAS'
                "NLVPMVATVKA",
                "PKYVKQNTLKLAT",  # 13-mer
                "SIINFEKL",
                "GILGFVFTL",
                "YLQPRTFLLK",
            ]
            * 3
        )
    ]
    prepared = prepack_batch_cpu(rows, config=model.config, pin_memory=False)
    packed_seqs = {seq for b_names, _ in prepared.encode_buckets for seq in b_names}
    assert "EEVAIILAS" in packed_seqs
    assert "EEVAIILASR" in packed_seqs
    with torch.no_grad():
        ref_outs = model(rows)
        with prepared_batch_context(model, prepared):
            pref_outs = model(rows)
    for ro, po in zip(ref_outs, pref_outs, strict=True):
        assert abs(float(ro.value) - float(po.value)) < 1e-5
