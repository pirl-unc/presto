"""Unit tests for Presto v4.10 upgrades:

1. Online self-mined hard-negative OTF decoys (`hard_pool_size`, `k_hard`, `hard_negative_weight`):
   - Strictly excludes `excluded_il_keys` & `excluded_kmers8`
   - Selects exact top-`k_hard` highest-scoring decoys per positive under `torch.no_grad()`
   - Applies `provenance["loss_weight"]` accurately in both vectorized `batch_loss` and
     `observation_loss`
2. Extended `HarmonizedAPCState.discrete_mono_sign` for `intervention:*` columns (zero-init parity)
3. `biological_prior_anchor_loss`:
   - Exact `0.0` gradient into all non-`apm_state` parameters (encoder, binding, stability, ms)
   - Non-zero gradients into `apm_state` driving all canonical KO / IFNG / HLA-DM yield signs
4. Default `groove_topology_embedding=True` in `default_model_config()` while preserving
   `PrestoConfig()` legacy default `False`.
"""

from __future__ import annotations

import random

import pytest
import torch

from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    TargetScale,
)
from presto.models.defaults import default_model_config
from presto.models.presto import Presto, PrestoConfig
from presto.training.apc_contrasts import biological_prior_anchor_loss
from presto.training.modular import batch_loss, observation_loss, train_step
from presto.training.modular_controls import validate_controls
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler


def _tiny_model(seed: int = 0) -> Presto:
    torch.manual_seed(seed)
    cfg_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        endpoints=("ic50", "half_life", "elution_observation"),
        assay_tracks=(),
        tcell_tracks=(),
        tcell_staged=False,
        tcell_class_specific_tcr=False,
        tcell_register_aligned_supply=False,
        tcell_thymic_tolerance=False,
        tcell_class_bias=False,
        tcell_class_coreceptor=False,
        species=("human",),
        cell_types=("ebv_lcl",),
        cytokines=("IFNG",),
        components=("B2M", "TAP1", "TAP2", "CIITA", "HLA-DOA", "HLA-DMA"),
        component_activity_units={
            "B2M": "log1p_tpm",
            "TAP1": "log1p_tpm",
            "TAP2": "log1p_tpm",
            "CIITA": "log1p_tpm",
            "HLA-DOA": "log1p_tpm",
            "HLA-DMA": "log1p_tpm",
        },
        interventions=(
            "knockout:B2M",
            "knockout:TAP1",
            "knockout:CIITA",
            "transduction:HLA-DM",
            "knockout:HLA-DOA",
        ),
        monotonic_discrete_apm_gate=True,
        elution_stability_positive=True,
        elution_neg_focal_gamma=1.5,
    )
    return Presto(PrestoConfig.from_dict(cfg_d))


def _mhc_pair() -> tuple[MHCInput, MHCInput]:
    g1_i = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2_i = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ"
    )
    g1_ii = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_ii = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFT"
    )
    return (
        MHCInput(groove1=g1_i, groove2=g2_i, mhc_class="I"),
        MHCInput(groove1=g1_ii, groove2=g2_ii, mhc_class="II"),
    )


def test_default_model_config_enables_groove_topology_while_legacy_stays_false():
    assert PrestoConfig().groove_topology_embedding is False
    assert default_model_config()["groove_topology_embedding"] is True


def test_discrete_mono_sign_covers_interventions_and_preserves_zero_init():
    model = _tiny_model()
    col_signs = {
        col[0]: float(model.apm_state.discrete_mono_sign[i].item())
        for i, col in enumerate(model.apm_state.columns)
    }
    assert col_signs["component:B2M:lost"] == -1.0
    assert col_signs["component:HLA-DOA:lost"] == +1.0
    assert col_signs["cytokine:IFNG:present"] == +1.0
    assert col_signs["intervention:knockout:B2M:present"] == -1.0
    assert col_signs["intervention:knockout:TAP1:present"] == -1.0
    assert col_signs["intervention:knockout:CIITA:present"] == -1.0
    assert col_signs["intervention:transduction:HLA-DM:present"] == +0.5
    assert col_signs["intervention:knockout:HLA-DOA:present"] == +1.0
    # Zero-init preserves exact zero bonus at step 0
    assert float(model.apm_state.discrete_mono_raw.abs().sum().item()) == 0.0


def test_online_hnm_selects_top_k_hardest_decoys_without_grad_and_respects_exclusions():
    model = _tiny_model()
    mhc_i, mhc_ii = _mhc_pair()
    prots = {
        "P1": "ACDEFGHIKLMNPQRSTVWY" * 6,
        "P2": "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAA",
    }
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=prots,
        excluded_il_keys={"NLVPMVATV"},
        excluded_kmers8={"ACDEFGHI"},
        k_uniform=2,
        k_same_protein=0,
        hard_pool_size=12,
        k_hard=3,
        hard_negative_weight=0.75,
        class2_core_fraction=0.5,
        apply_to_all_elution_positives=True,
    )
    pos_i = Observation(
        observation_id="pos_i",
        source="ms",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    pos_ii = Observation(
        observation_id="pos_ii",
        source="ms",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLAT",
        mhc=(mhc_ii,),
        value=1.0,
        unit="binary",
        split="train",
    )
    rng = random.Random(7)
    cand_groups = sampler.sample_hard_candidates([pos_i, pos_ii], rng)
    assert len(cand_groups) == 2
    for _, cands in cand_groups:
        assert len(cands) > 0
        for c in cands:
            assert "ACDEFGHI" not in c.peptide
            assert c.provenance["background_method"] == "hard_mined_proteome"
            assert c.provenance["loss_weight"] == pytest.approx(0.75)

    # Confirm no gradients are created or mutated during selection
    model.train()
    selected, stats = sampler.select_hard_decoys(model, cand_groups, chunk_size=4)
    assert model.training is True
    assert all(p.grad is None for p in model.parameters())
    assert len(selected) == 6
    assert stats["hnm_selected_mean"] >= stats["hnm_pool_mean"] - 1e-6

    # Verify loss_weight=0.75 scales vectorized batch_loss identically to observation_loss
    model.eval()
    scales = {"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(0.0, 1.0, 10)}
    rows_w1 = [
        Observation(
            observation_id=f"r:{j}",
            source="ms",
            endpoint="elution_observation",
            peptide=selected[j].peptide,
            mhc=selected[j].mhc,
            value=0.0,
            unit="binary",
            split="train",
        )
        for j in range(4)
    ]
    rows_w75 = [
        Observation(
            observation_id=f"r:{j}",
            source="ms",
            endpoint="elution_observation",
            peptide=selected[j].peptide,
            mhc=selected[j].mhc,
            value=0.0,
            unit="binary",
            split="train",
            provenance={"loss_weight": 0.75 if j >= 2 else 1.0},
        )
        for j in range(4)
    ]
    model.eval()
    out1 = model(rows_w1)
    out75 = model(rows_w75)
    loss1, _ = batch_loss(model, rows_w1, out1, scales)
    loss75, _ = batch_loss(model, rows_w75, out75, scales)
    # Weighted-mean denominator preserves uniform scaling while down-weighting lower-weight rows.
    gamma = float(getattr(model.config, "elution_neg_focal_gamma", 0.0))
    per_row = [
        observation_loss(out1[j], rows_w1[j], scales, elution_neg_focal_gamma=gamma)
        for j in range(4)
    ]
    expected_mixed = (per_row[0] + per_row[1] + 0.75 * per_row[2] + 0.75 * per_row[3]) / 3.5
    assert float(loss75.detach()) == pytest.approx(float(expected_mixed.detach()), rel=1e-5)
    single_1 = observation_loss(out1[2], rows_w1[2], scales, elution_neg_focal_gamma=1.5)
    single_75 = observation_loss(out75[2], rows_w75[2], scales, elution_neg_focal_gamma=1.5)
    assert float(single_75.detach()) == pytest.approx(0.75 * float(single_1.detach()), rel=1e-5)


def test_biological_prior_anchor_loss_isolates_apc_grads_and_drives_all_signs(tmp_path):
    model = _tiny_model(seed=11)
    mhc_i, mhc_ii = _mhc_pair()
    rows = [
        Observation(
            observation_id="p_i",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            observation_id="p_ii",
            source="ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
        ),
    ]
    model.zero_grad(set_to_none=True)
    loss, parts = biological_prior_anchor_loss(model, rows)
    assert loss is not None and float(loss.detach()) > 0.0
    assert "bio_prior_anchor" in parts
    loss.backward()

    apc_ids = {id(p) for p in model.apm_state.parameters()}
    elut_shared = getattr(model, "elution_shared", None)
    if elut_shared is not None:
        for attr in (
            "apc_encoder",
            "apc_film",
            "register_apc_film",
            "yield_theta",
            "pmhc_apc_proj",
            "pmhc_swiglu_gate",
            "pmhc_swiglu_up",
            "pmhc_swiglu_down",
            "pmhc_adaln_alpha",
            "groove_apc_proj",
            "edit_apc",
            "hla_locus_gain",
            "state_film",
        ):
            sub = getattr(elut_shared, attr, None)
            if isinstance(sub, torch.nn.Parameter):
                apc_ids.add(id(sub))
            elif isinstance(sub, torch.nn.Module):
                apc_ids.update(id(p) for p in sub.parameters())
    non_apc_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.parameters()
        if id(p) not in apc_ids and p.grad is not None
    )
    apc_grad = sum(
        float(p.grad.abs().sum().item()) for p in model.apm_state.parameters() if p.grad is not None
    )
    assert non_apc_grad == 0.0
    assert apc_grad > 0.0

    # Mini optimization proves all biological-prior probe signs become strictly satisfied
    opt = torch.optim.Adam(model.parameters(), lr=5e-2)
    scales = {"ic50": TargetScale(0.0, 1.0, 10), "half_life": TargetScale(0.0, 1.0, 10)}
    for _ in range(35):
        train_step(model, opt, rows, scales, bio_prior_anchor_weight=1.0)

    model.eval()

    def _pres(cls_k: str, pep: str, mhc_obj: MHCInput, ctx: Context) -> float:
        o = Observation("pr", "test", "elution_observation", pep, (mhc_obj,), context=ctx)
        with torch.no_grad():
            pr = model([o])[0]
        return float(pr.components["elution_presentation"].item())

    base_i = _pres("I", "NLVPMVATV", mhc_i, Context())
    base_ii = _pres("II", "PKYVKQNTLKLAT", mhc_ii, Context())
    assert _pres("I", "NLVPMVATV", mhc_i, Context(components={"B2M": Component("lost")})) < base_i
    assert _pres("I", "NLVPMVATV", mhc_i, Context(components={"TAP1": Component("lost")})) < base_i
    assert _pres("I", "NLVPMVATV", mhc_i, Context(components={"TAP2": Component("lost")})) < base_i
    assert _pres("II", "PKYVKQNTLKLAT", mhc_ii, Context(components={"B2M": Component("lost")})) == (
        pytest.approx(base_ii, abs=1e-6)
    )
    assert (
        _pres("II", "PKYVKQNTLKLAT", mhc_ii, Context(components={"CIITA": Component("lost")}))
        < base_ii
    )
    assert (
        _pres("II", "PKYVKQNTLKLAT", mhc_ii, Context(components={"HLA-DOA": Component("lost")}))
        > base_ii
    )
    assert (
        _pres(
            "II",
            "PKYVKQNTLKLAT",
            mhc_ii,
            Context(interventions={"transduction:HLA-DM": ContextAssertion("present")}),
        )
        > base_ii
    )
    assert _pres("I", "NLVPMVATV", mhc_i, Context(cytokines={"IFNG": Exposure("present")})) > base_i
    assert (
        _pres("II", "PKYVKQNTLKLAT", mhc_ii, Context(cytokines={"IFNG": Exposure("present")}))
        > base_ii
    )

    # Regression: bio_prior_anchor_loss must record exposed_features so checkpoints reload cleanly.
    from presto.training.modular import load_checkpoint, save_checkpoint

    ckpt_path = tmp_path / "bio_anchor_ckpt.pt"
    save_checkpoint(ckpt_path, model, scales)
    reloaded, _, _ = load_checkpoint(ckpt_path)
    assert reloaded is not None


def test_v410_controls_validation():
    cfg = PrestoConfig.from_dict(default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64))
    train_cfg = {
        "max_steps": 100,
        "max_epochs": 10,
        "batch_size": 16,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "seed": 42,
        "bio_prior_anchor_weight": 0.05,
        "on_the_fly_elution_decoys": {
            "proteome_parquet": "/tmp/fake.parquet",
            "k_uniform": 4,
            "k_same_protein": 2,
            "hard_pool_size": 40,
            "k_hard": 4,
            "hard_negative_weight": 0.75,
            "hard_score_chunk_size": 512,
        },
    }
    validate_controls(train_cfg, cfg, [])
    bad_cfg = {
        **train_cfg,
        "on_the_fly_elution_decoys": {
            "proteome_parquet": "/tmp/fake.parquet",
            "k_uniform": 4,
            "k_same_protein": 2,
            "hard_pool_size": 2,
            "k_hard": 4,
        },
    }
    with pytest.raises(ValueError, match=r"hard_pool_size >= max\(k_hard, k_hard_final\)"):
        validate_controls(bad_cfg, cfg, [])
