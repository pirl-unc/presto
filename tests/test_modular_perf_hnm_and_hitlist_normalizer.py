"""Tests for modular H100 execution policy, length-bucketed HNM, and Hitlist normalizer."""

from __future__ import annotations

import random

import pyarrow as pa
import pytest
import torch

from presto.data.hitlist_normalizer import (
    ContrastCurationPolicy,
    HitlistMSProtocolNormalizer,
    PeptideFlankHydrator,
    tcell_pool_needs_curated_supplement,
)
from presto.data.modular import Component, Context, ContextAssertion, MHCInput, Observation
from presto.models.binding_interfaces import (
    MonotoneAlignmentDP,
    PairformerLayer,
    monotone_alignment_forward_backward,
)
from presto.models.execution_policy import (
    BindingComputePolicy,
    FixedBucketPadder,
    resolve_binding_compute_policy,
)
from presto.models.presto_v8 import (
    HeteroscedasticAssayReadout,
    PrestoV8,
    PrestoV8Config,
    clean_v8_state_dict,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.train_v8 import (
    train_step_v8,
)
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY


def test_fixed_bucket_padder_alignment_and_grouping() -> None:
    assert FixedBucketPadder.bucket_width(8) == 16
    assert FixedBucketPadder.bucket_width(16) == 16
    assert FixedBucketPadder.bucket_width(17) == 24
    assert FixedBucketPadder.bucket_width(35) == 40
    assert FixedBucketPadder.bucket_width(45) == 48  # multiple of 8

    groups = FixedBucketPadder.group_indices_by_bucket([9, 15, 20, 8, 30, 17])
    assert groups == [(16, [0, 1, 3]), (24, [2, 5]), (32, [4])]

    x = torch.randn(2, 8, 12, 87)
    x_pad, added = FixedBucketPadder.pad_to_multiple(x, dim=3, multiple=8, value=-1e4)
    assert added == 1
    assert x_pad.shape == (2, 8, 12, 88)
    assert torch.all(x_pad[..., 87] == -1e4)
    assert torch.equal(x_pad[..., :87], x)


def test_pairformer_sdpa_padding_and_monotone_dp_exact_parity() -> None:
    torch.manual_seed(7)
    # Odd K=87 & odd L=11 -> verify PairformerLayer produces finite, pad-invariant outputs
    layer = PairformerLayer(d_model=64, d_pair=16, n_heads=4, d_ff=128, dropout=0.0)
    layer.eval()
    h_p = torch.randn(3, 16, 64)
    h_m = torch.randn(3, 87, 64)
    z_pair = torch.randn(3, 16, 87, 16)
    p_lens = torch.tensor([9, 11, 15])
    p_pad = torch.arange(16).unsqueeze(0) >= p_lens.unsqueeze(1)
    hp_out, hm_out, zp_out = layer(h_p, h_m, z_pair, p_pad)
    assert hp_out.shape == (3, 16, 64)
    assert hm_out.shape == (3, 87, 64)
    assert zp_out.shape == (3, 16, 87, 16)
    assert (
        torch.isfinite(hp_out).all()
        and torch.isfinite(hm_out).all()
        and torch.isfinite(zp_out).all()
    )
    # Padding positions on h_p must remain strictly zero
    assert torch.all(hp_out[0, 9:] == 0.0)

    # MonotoneAlignmentDP module matches functional monotone_alignment_forward_backward identically
    dp_mod = MonotoneAlignmentDP()
    em = torch.randn(3, 16, 13)
    tr = torch.zeros(3, 13, 13)
    sp = torch.zeros(3, 13)
    ap = torch.zeros(3, 13)
    lz1, g13_1, g12_1 = monotone_alignment_forward_backward(
        em, tr, p_lens, start_log_prior=sp, accept_log_prior=ap
    )
    lz2, g13_2, g12_2 = dp_mod(em, tr, p_lens, sp, ap)
    assert torch.equal(lz1, lz2)
    assert torch.equal(g13_1, g13_2)
    assert torch.equal(g12_1, g12_2)


def test_heteroscedastic_readout_compiled_core_exact_parity() -> None:
    torch.manual_seed(11)
    ro = HeteroscedasticAssayReadout(d_model=64, mode="split_linear")
    ro.eval()
    z = torch.randn(8, 64)
    e_out = torch.randn(8, 64)
    e_mod = torch.randn(8, 64)
    pb = torch.full((8,), 2.70)

    mu_eager_0, lv_eager_0 = ro(z, e_out, None, prior_bias=2.70)
    mu_eager_m, lv_eager_m = ro(z, e_out, e_mod, mod_bound=1.5, prior_bias=pb)

    # Simulate compiled core via identity wrapper -> verifies exact tensor-core parity
    ro.enable_compiled_core(compile_fn=lambda fn, **_kw: fn)
    mu_c_0, lv_c_0 = ro(z, e_out, None, prior_bias=2.70)
    mu_c_m, lv_c_m = ro(z, e_out, e_mod, mod_bound=1.5, prior_bias=pb)
    assert torch.allclose(mu_eager_0, mu_c_0, atol=1e-6)
    assert torch.allclose(lv_eager_0, lv_c_0, atol=1e-6)
    assert torch.allclose(mu_eager_m, mu_c_m, atol=1e-6)
    assert torch.allclose(lv_eager_m, lv_c_m, atol=1e-6)
    # 1D single-item scalar readout (e.g. derived kon/koff stability path) must remain 0D!
    mu_e_1d, lv_e_1d = ro(z[0], e_out[0], e_mod[0], mod_bound=1.5, prior_bias=2.70)
    mu_c_1d, lv_c_1d = ro(z[0], e_out[0], e_mod[0], mod_bound=1.5, prior_bias=torch.tensor(2.70))
    assert mu_e_1d.ndim == 0 and mu_c_1d.ndim == 0 and lv_c_1d.ndim == 0
    assert torch.allclose(mu_e_1d, mu_c_1d, atol=1e-6)
    assert torch.allclose(lv_e_1d, lv_c_1d, atol=1e-6)
    # No extra parameters or state_dict keys added
    assert all("_compiled" not in k for k in ro.state_dict())


def test_hitlist_ms_alkylation_normalizer_remaps_and_auto_retires() -> None:
    # Hitlist 2.211 export: 0 unalkylated rows, acid_elution_ip open_cysteinylation -> unalkylated
    tbl_2211 = pa.table(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL", "NLVPMVATV", "ELAGIGILTV"],
            "ms_alkylation_state": [
                "alkylated",
                "open_cysteinylation",
                "open_cysteinylation",
                "unknown",
            ],
            "ms_prep_protocol": [
                "acid_elution_ip",
                "acid_elution_ip",
                "synthetic_library",
                "acid_elution_ip",
            ],
        }
    )
    norm_tbl, n_remap = HitlistMSProtocolNormalizer.normalize_alkylation_column(
        tbl_2211, stream_name="class1_elution_ms"
    )
    assert n_remap == 1
    assert norm_tbl["ms_alkylation_state"].to_pylist() == [
        "alkylated",
        "unalkylated",
        "open_cysteinylation",  # synthetic_library preserved
        "unknown",
    ]

    # Future Hitlist 2.212 export (already has explicit unalkylated) -> automatic no-op!
    tbl_2212 = pa.table(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL"],
            "ms_alkylation_state": ["unalkylated", "open_cysteinylation"],
            "ms_prep_protocol": ["acid_elution_ip", "acid_elution_ip"],
        }
    )
    norm_2212, n_remap_2 = HitlistMSProtocolNormalizer.normalize_alkylation_column(
        tbl_2212, stream_name="class1_elution_ms"
    )
    assert n_remap_2 == 0
    assert norm_2212["ms_alkylation_state"].to_pylist() == ["unalkylated", "open_cysteinylation"]


def test_peptide_flank_hydrator_fills_zero_flank_tables_and_skips_complete() -> None:
    elut = pa.table(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL", "SIINFEKL"],
            "source_n": ["LEQL", "KKKG", "LEQL"],
            "source_c": ["TEWT", "LTVP", "TEWT"],
            "n_terminus": [False, True, False],
            "c_terminus": [False, False, False],
        }
    )
    hyd = PeptideFlankHydrator()
    assert hyd.register_arrow_table(elut) == 2
    assert hyd.lookup("SIINFEKL") == ("LEQL", "TEWT", False, False)
    assert hyd.lookup("gilgfvftl") == ("KKKG", "LTVP", True, False)

    qms = pa.table({"peptide": ["SIINFEKL", "GILGFVFTL", "UNKNOWNPEP"], "value": [1.0, 2.0, 3.0]})
    hydrated, n_hit = hyd.hydrate_arrow_table(qms)
    assert n_hit == 2
    assert hydrated["source_n"].to_pylist() == ["LEQL", "KKKG", ""]
    assert hydrated["source_c"].to_pylist() == ["TEWT", "LTVP", ""]
    # Misses preserve nullable None rather than coercing to explicit False (#248)
    assert hydrated["n_terminus"].to_pylist() == [False, True, None]

    # Already-complete table (>=50% flanks) is skipped with zero changes
    same_tbl, n_hit2 = hyd.hydrate_arrow_table(hydrated)
    assert n_hit2 == 0
    assert same_tbl is hydrated


def test_contrast_curation_policy_presence_delta_and_b2m_guard() -> None:
    pol = ContrastCurationPolicy()
    # B2M KO presence_delta < 0 -> left_censored_loss (-3.0)
    c_loss = pol.curate(
        perturbation_target="B2M",
        perturbation_mode="knockout",
        delta_value=-1.0,
        delta_unit="presence_delta",
        dataset_id="shapiro_2025_hap1",
        contrast_type="apc_perturbation",
        has_mhc=True,
    )
    assert c_loss is not None
    assert c_loss.fc_censor_status == "left_censored_loss"
    assert c_loss.target_log2_fc == pytest.approx(-3.0)
    assert c_loss.weight == pytest.approx(0.75)

    # B2M KO positive presence_delta gain -> blocked by non-specific IP background guard!
    assert (
        pol.curate(
            perturbation_target="B2M",
            perturbation_mode="knockout",
            delta_value=1.0,
            delta_unit="presence_delta",
            dataset_id="shapiro_2025_hap1",
            contrast_type="apc_perturbation",
            has_mhc=True,
        )
        is None
    )
    # B2M KO positive exact survivor > 0.5 -> blocked!
    assert (
        pol.curate(
            perturbation_target="B2M",
            perturbation_mode="knockout",
            delta_value=1.2,
            delta_unit="log2_fold_change",
            dataset_id="shapiro_2025_hap1",
            contrast_type="apc_perturbation",
            has_mhc=True,
        )
        is None
    )
    # TAP1 KO positive presence_delta gain (TEIPP!) -> right_censored_gain (+3.0)
    c_teipp = pol.curate(
        perturbation_target="TAP1",
        perturbation_mode="knockout",
        delta_value=1.0,
        delta_unit="presence_delta",
        dataset_id="shapiro_2025_hap1",
        contrast_type="apc_perturbation",
        has_mhc=True,
    )
    assert c_teipp is not None
    assert c_teipp.fc_censor_status == "right_censored_gain"
    assert c_teipp.target_log2_fc == pytest.approx(3.0)

    # Hitlist 2.211+/v15 presence_delta has delta_value=None and direction in (value_a, value_b)
    c_null_loss = pol.curate(
        perturbation_target="HLA-DO",
        perturbation_mode="knockout",
        delta_value=None,
        delta_unit="presence_delta",
        dataset_id="olsson_2022_dodm_ratio",
        contrast_type="dm_editing",
        has_mhc=True,
        value_a=None,
        value_b=96_400_000.0,
    )
    assert c_null_loss is not None
    assert c_null_loss.fc_censor_status == "left_censored_loss"
    assert c_null_loss.target_log2_fc == pytest.approx(-3.0)

    c_null_gain = pol.curate(
        perturbation_target="HLA-DO",
        perturbation_mode="knockout",
        delta_value=None,
        delta_unit="presence_delta",
        dataset_id="olsson_2022_dodm_ratio",
        contrast_type="dm_editing",
        has_mhc=True,
        value_a=12_500.0,
        value_b=None,
    )
    assert c_null_gain is not None
    assert c_null_gain.fc_censor_status == "right_censored_gain"
    assert c_null_gain.target_log2_fc == pytest.approx(3.0)

    # B2M KO gain with delta_value=None still blocked by contaminant guard
    assert (
        pol.curate(
            perturbation_target="B2M",
            perturbation_mode="knockout",
            delta_value=None,
            delta_unit="presence_delta",
            dataset_id="shapiro_2025_hap1",
            contrast_type="apc_perturbation",
            has_mhc=True,
            value_a=50_000.0,
            value_b=None,
        )
        is None
    )

    # hipMHC IFNG keeps hipmhc_absolute calibration
    c_ifng = pol.curate(
        perturbation_target="IFNG",
        perturbation_mode="cytokine",
        delta_value=2.1,
        delta_unit="log2_fold_change",
        dataset_id="stopfer_2020_hipmhc_tmt",
        contrast_type="cytokine_stimulation",
        has_mhc=True,
    )
    assert c_ifng is not None
    assert c_ifng.calibration_mode == "hipmhc_absolute"


def test_tcell_supplement_detector_schema_driven() -> None:
    class _DummyPool:
        def __init__(self, tbl: pa.Table) -> None:
            self._row_store = type("_S", (), {"_table": tbl})()
            self._n = tbl.num_rows

        def __len__(self) -> int:
            return self._n

    # Hitlist 2.211-style table: no delivery, 0% flanks -> needs supplement
    t_2211 = pa.table({"peptide": ["SIINFEKL", "GILGFVFTL"], "source_n": ["", ""]})
    need, reason = tcell_pool_needs_curated_supplement([_DummyPool(t_2211)])
    assert need is True
    assert "delivery" in reason

    # Hitlist 2.212-style table: has delivery + flanks -> auto-retires supplement!
    t_2212 = pa.table(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL"],
            "delivery": ["exogenous_peptide", "endogenous"],
            "source_n": ["LEQL", ""],
        }
    )
    need2, reason2 = tcell_pool_needs_curated_supplement([_DummyPool(t_2212)])
    assert need2 is False
    assert reason2 == "complete"


def test_length_bucketed_bilinear_prefiltered_hnm_preserves_lengths_and_diversity() -> None:
    rng = random.Random(42)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    prots = {f"P{i}": "".join(rng.choice(aas) for _ in range(120)) for i in range(40)}
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=prots,
        k_uniform=2,
        k_same_protein=0,
        hard_pool_size=16,
        k_hard=2,
        k_hard_final=2,
        unified_lengths=tuple(range(5, 31)),
        curriculum_start_frac=0.0,
        apply_to_all_elution_positives=True,
    )
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch="pairformer_monotone_dp",
        pairformer_d_pair=16,
        pairformer_n_layers=1,
        groove_grid_mode="binding_groove",
        direct_pocket_bilinear=True,
    )
    model = PrestoV8(cfg)
    m1 = MHCInput(groove1="A" * 90, groove2="C" * 92, mhc_class="I")
    m2 = MHCInput(groove1="D" * 90, groove2="E" * 92, mhc_class="I")
    rows = [
        Observation(
            observation_id=f"p9_{i}",
            endpoint="elution_observation",
            source="test",
            peptide="".join(rng.choice(aas) for _ in range(9)),
            mhc=(m1, m2),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(delivery="endogenous", source_n="AAAA", source_c="CCCC"),
        )
        for i in range(6)
    ] + [
        Observation(
            observation_id=f"p11_{i}",
            endpoint="elution_observation",
            source="test",
            peptide="".join(rng.choice(aas) for _ in range(11)),
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(delivery="endogenous", source_n="AAAA", source_c="CCCC"),
        )
        for i in range(4)
    ]
    selected, stats = sampler.select_hard_decoys_shared_bank(
        model, rows, rng, shared_bank_size=48, prefilter_topk=12, k_hard_override=2
    )
    assert len(selected) == 20  # 10 positives * 2 hard decoys
    assert stats["hnm_length_buckets"] == 2.0
    # 9-mer parents received 9-mer decoys; 11-mer parents received 11-mer decoys!
    p9_decoys = [r for r in selected if len(r.mhc) == 2]
    p11_decoys = [r for r in selected if len(r.mhc) == 1]
    assert all(len(r.peptide) == 9 for r in p9_decoys)
    assert all(len(r.peptide) == 11 for r in p11_decoys)
    # High diversity across the 6 positives on the same bag (no 2-peptide collapse!)
    assert len({r.peptide for r in p9_decoys}) >= 10


def test_coalesced_train_step_v8_runs_cleanly_for_pairformer_and_sliding() -> None:
    torch.manual_seed(3)
    m1 = MHCInput(groove1="A" * 90, groove2="C" * 92, mhc_class="I", species1="Homo sapiens")
    m2 = MHCInput(groove1="D" * 84, groove2="E" * 94, mhc_class="II", species1="Homo sapiens")
    rows = [
        Observation(
            observation_id="e1",
            endpoint="elution_observation",
            source="s",
            peptide="SIINFEKL",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(delivery="endogenous", source_n="AAAA", source_c="CCCC"),
        ),
        Observation(
            observation_id="tc1",
            endpoint="tcell_response",
            source="s",
            peptide="SIINFEKL",
            mhc=(m1,),
            tcr_a="CASSLGQAYEQYF",
            tcr_b="CAVRDSSYKLIF",
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="tc2",
            endpoint="tcell_response",
            source="s",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            tcr_a="CASSIRSSYEQYF",
            tcr_b="CAASGGSNYKLTF",
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(coreceptor="CD4"),
        ),
    ]
    apc_rows = [
        Observation(
            observation_id="apc1",
            endpoint="elution_observation",
            source="apc",
            peptide="SIINFEKL",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(
                components={"TAP1": Component("lost")},
                interventions={"knockout:TAP1": ContextAssertion("present")},
            ),
            provenance={
                QUANT_CONTRAST_KEY: {
                    "dataset_id": "shapiro",
                    "plex_id": "p",
                    "condition_id": "tap1_ko",
                    "control_condition_id": "wt",
                    "perturbation_target": "TAP1",
                    "perturbation_mode": "knockout",
                    "target_log2_fc": -3.0,
                    "fc_censor_status": "left_censored_loss",
                    "calibration_mode": "dia_lfq_relative",
                    "weight": 0.75,
                    "control_interventions": {},
                    "control_cytokines": {},
                    "control_components": {"TAP1": "intact"},
                }
            },
        )
    ]
    nested = [
        (
            Observation(
                observation_id="n1",
                endpoint="elution_observation",
                source="s",
                peptide="PKYVKQNTLKLAT",
                mhc=(m2,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
            Observation(
                observation_id="n2",
                endpoint="elution_observation",
                source="s",
                peptide="AAPKYVKQNTLKLATCC",
                mhc=(m2,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
        )
    ]
    for arch in ("pairformer_monotone_dp", "sliding_softpocket_fixed"):
        cfg = PrestoV8Config(
            d_model=64,
            n_layers=1,
            n_heads=4,
            d_ff=128,
            q0_arch=arch,
            pairformer_d_pair=16,
            pairformer_n_layers=1,
            groove_grid_mode="binding_groove",
            direct_pocket_bilinear=True,
            dedicated_ms_encoder=True,
        )
        model = PrestoV8(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        metrics = train_step_v8(
            model,
            opt,
            rows,
            nested_sister_pairs=nested,
            nested_consistency_weight=0.15,
            apc_contrast_rows=apc_rows,
            apc_contrast_weight=0.25,
            coreceptor_swap_weight=0.08,
            tcr_infonce_weight=0.15,
            tcell_mod_l2_weight=0.03,
            aff_offset_l2_weight=0.02,
        )
        assert metrics["loss_total"] > 0.0
        assert "loss_apc_contrast" in metrics
        assert "loss_coreceptor_swap" in metrics
        assert "loss_tcr_infonce" in metrics
        assert "loss_nested_consistency" in metrics
        assert isinstance(resolve_binding_compute_policy("cpu"), BindingComputePolicy)
        assert clean_v8_state_dict(model.state_dict()).keys() == model.state_dict().keys()
