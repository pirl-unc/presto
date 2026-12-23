"""Unit tests for CompositeMuonAdamW, WSD schedule, and zero-RAM primary diversity sampling."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.arrow_pool import (
    ArrowObservationPool,
    build_binding_diversity_samplers,
    build_elut_i_diversity_samplers,
    build_elut_ii_diversity_samplers,
    sample_class2_curriculum_stratified,
)
from presto.data.modular import SCHEMA, Observation
from presto.data.modular_sources import PARQUET_MHC_CATALOG_KEY
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import (
    CompositeMuonAdamW,
    build_v8_muon_adamw_param_groups,
    build_v8_optimizer,
    build_v8_param_groups,
    compute_v8_lr,
)


def _tiny_v8() -> PrestoV8:
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_surface100",
        direct_pocket_bilinear=True,
        dedicated_ms_encoder=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        pres_wt_delta_bound_open=0.35,
        topology_gated_aff_offset=True,
        aff_fluor_open_bound=0.5,
    )
    return PrestoV8(cfg)


def test_muon_adamw_routing_coverage_and_scalar_keys() -> None:
    model = _tiny_v8()
    all_trainable = {id(p): (n, p) for n, p in model.named_parameters() if p.requires_grad}
    muon_groups, adamw_groups = build_v8_muon_adamw_param_groups(
        model, lr=3.5e-4, weight_decay=1e-2, bilinear_lr_mult=2.5, bilinear_weight_decay=0.0
    )
    muon_ids = [id(p) for g in muon_groups for p in g["params"]]
    adam_ids = [id(p) for g in adamw_groups for p in g["params"]]

    # Zero overlap, 100% parameter coverage
    assert len(set(muon_ids) & set(adam_ids)) == 0
    assert set(muon_ids) | set(adam_ids) == set(all_trainable.keys())
    assert len(muon_ids) > 10

    # Every Muon tensor must be 2D hidden matrix with min(shape) >= 8 and no forbidden modules
    for pid in muon_ids:
        name, p = all_trainable[pid]
        assert p.ndim == 2
        assert min(p.shape) >= 8
        assert "emb" not in name.lower()
        assert "norm" not in name.lower()
        assert not name.endswith(".bias")
        assert not name.startswith(("output_types.", "aff_assay_offset", "aff_assay_pep_offset"))
        assert "direct_bilinear." not in name

    # Open + closed presentation scalars all route to scalar group with 4x LR and 0 WD
    scalar_pg = next(g for g in adamw_groups if g["group_tag"] == "scalar")
    scalar_names = {all_trainable[id(p)][0] for p in scalar_pg["params"]}
    for expected in (
        "pres_kd_slope_raw",
        "pres_kd_slope_open_raw",
        "pres_kd_center",
        "pres_kd_center_open",
        "pres_proc_scale_raw",
        "pres_proc_scale_open_raw",
    ):
        assert expected in scalar_names
    assert scalar_pg["lr_mult"] == pytest.approx(4.0)
    assert scalar_pg["weight_decay"] == pytest.approx(0.0)

    # direct_bilinear routes to decoupled bilinear group (2.5x LR, 0 WD)
    bilin_pg = next(g for g in adamw_groups if g["group_tag"] == "bilinear")
    bilin_names = {all_trainable[id(p)][0] for p in bilin_pg["params"]}
    assert any("direct_bilinear.slot_w" in n for n in bilin_names)
    assert bilin_pg["lr_mult"] == pytest.approx(2.5)
    assert bilin_pg["weight_decay"] == pytest.approx(0.0)


def test_composite_muon_adamw_step_lr_sharing_and_state_roundtrip() -> None:
    model = _tiny_v8()
    opt = build_v8_optimizer(
        model,
        optimizer_type="muon_adamw",
        lr=3.5e-4,
        adam_beta2=0.95,
        bilinear_lr_mult=2.5,
        bilinear_weight_decay=0.0,
        fused_adamw=False,
    )
    assert isinstance(opt, CompositeMuonAdamW)
    assert isinstance(opt, torch.optim.Optimizer)
    summ = opt.summary()
    assert summ["muon_params"] > 0 and summ["adamw_params"] > 0
    assert summ["muon_params"] + summ["adamw_params"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    # Mutating opt.param_groups updates underlying Muon + AdamW dicts identically
    for pg in opt.param_groups:
        pg["lr"] = 1.23e-4 * float(pg["lr_mult"])
    for pg in opt.muon.param_groups:
        assert pg["lr"] == pytest.approx(1.23e-4 * float(pg["lr_mult"]))
    for pg in opt.adamw.param_groups:
        assert pg["lr"] == pytest.approx(1.23e-4 * float(pg["lr_mult"]))

    # Synthetic gradient step updates both Muon and AdamW weights cleanly
    muon_p = opt.muon.param_groups[0]["params"][0]
    adam_p = opt.adamw.param_groups[0]["params"][0]
    m_before = muon_p.detach().clone()
    a_before = adam_p.detach().clone()
    opt.zero_grad(set_to_none=True)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 0.01
    opt.step()
    assert not torch.allclose(muon_p, m_before)
    assert not torch.allclose(adam_p, a_before)
    assert torch.isfinite(muon_p).all() and torch.isfinite(adam_p).all()

    # Exact state_dict round-trip for Spot --auto-resume
    sd = opt.state_dict()
    assert sd["composite_type"] == "muon_adamw"
    opt2 = build_v8_optimizer(
        model,
        optimizer_type="muon_adamw",
        lr=3.5e-4,
        adam_beta2=0.95,
        bilinear_lr_mult=2.5,
        bilinear_weight_decay=0.0,
        fused_adamw=False,
    )
    assert isinstance(opt2, CompositeMuonAdamW)
    opt2.load_state_dict(sd)
    assert len(opt2.muon.state) == len(opt.muon.state)
    assert len(opt2.adamw.state) == len(opt.adamw.state)

    # Default adamw remains completely backward compatible
    opt_default = build_v8_optimizer(model, optimizer_type="adamw", fused_adamw=False)
    assert isinstance(opt_default, torch.optim.AdamW)
    assert len(build_v8_param_groups(model)) > 0


def test_compute_v8_lr_cosine_and_wsd() -> None:
    # Warmup identical
    assert compute_v8_lr(
        1, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="cosine"
    ) == pytest.approx(3.5e-4 / 150.0)
    assert compute_v8_lr(
        150, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="wsd"
    ) == pytest.approx(3.5e-4)

    # WSD stays flat at peak through 75% (step 1125), then decays smoothly to 5%
    assert compute_v8_lr(
        500, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="wsd", wsd_decay_frac=0.25
    ) == pytest.approx(3.5e-4)
    assert compute_v8_lr(
        1125, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="wsd", wsd_decay_frac=0.25
    ) == pytest.approx(3.5e-4)
    mid_dec = compute_v8_lr(
        1312, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="wsd", wsd_decay_frac=0.25
    )
    assert 0.4 * 3.5e-4 < mid_dec < 0.65 * 3.5e-4
    assert compute_v8_lr(
        1500, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="wsd", wsd_decay_frac=0.25
    ) == pytest.approx(0.05 * 3.5e-4)
    assert compute_v8_lr(
        1500, total_steps=1500, lr=3.5e-4, warmup_steps=150, lr_schedule="cosine"
    ) == pytest.approx(0.05 * 3.5e-4)


def _write_synthetic_parquet(
    path: Path, rows: list[dict[str, Any]], mhc_cat: list[dict[str, Any]]
) -> None:
    tbl = pa.table(
        {
            "split": [r["split"] for r in rows],
            "endpoint": [r["endpoint"] for r in rows],
            "source": [r["source"] for r in rows],
            "mhc_class": [r["mhc_class"] for r in rows],
            "peptide": [r["peptide"] for r in rows],
            "peptide_len": [len(str(r["peptide"])) for r in rows],
            "value": [float(r["value"]) for r in rows],
            "qualifier": [r["qualifier"] for r in rows],
            "n_alleles": [len(r["mhc_ids"]) for r in rows],
            "tcell_track": [None for _ in rows],
            "row_json": [
                json.dumps(
                    {
                        "observation_id": f"obs_{idx}",
                        **{k: v for k, v in r.items() if k != "mhc_class"},
                    }
                )
                for idx, r in enumerate(rows)
            ],
        }
    )
    meta = {PARQUET_MHC_CATALOG_KEY: json.dumps({"mhc": mhc_cat}).encode("utf-8")}
    tbl = tbl.replace_schema_metadata(meta)
    pq.write_table(tbl, path)


def test_zero_ram_primary_diversity_samplers_boost_rare_strata(tmp_path: Path) -> None:
    mhc_cat: list[dict[str, Any]] = [
        {
            "groove1": "GSHSMRYFYTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDS",
            "groove2": "GSHTIQWMHGCDVGPDGRLLRGYSQLAYDGADYIALNEDL",
            "mhc_class": "I",
            "species1": "human",
            "species2": "human",
        },
        {
            "groove1": "GSHSLRYFYTAVSRPGLGEPRFISVGYVDDTQFVRFDSDA",
            "groove2": "GSHTLQLMYGCDVGPDGRLLRGYRQDAYDSRDYIALNEEL",
            "mhc_class": "I",
            "species1": "cattle",
            "species2": "cattle",
        },
        {
            "groove1": "IKENHVIIQAEFYLKPEESAEFMFDFDGDEIFHVDMGKKE",
            "groove2": "REIQPHFLEYSKSECHFFNGTERVRFLDRYYTNGEETVRF",
            "mhc_class": "II",
            "species1": "human",
            "species2": "human",
        },
        {
            "groove1": "EDIVADHVASCGVNLYQFYGPSGQYTHEFDGDEQFYVDLE",
            "groove2": "RDSPEDFVYQFKGLCYFTNGTERVRGVTRHIYNREEYVRF",
            "mhc_class": "II",
            "species1": "mouse",
            "species2": "mouse",
        },
    ]

    # 1) Binding shard: 200 human radio exact vs 8 cattle fluor exact + 40 qual
    b_rows: list[dict[str, Any]] = []
    for i in range(200):
        b_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "ic50",
                "source": "iedb",
                "mhc_class": "I",
                "peptide": f"SIINFEK{chr(65 + (i % 20))}L",
                "value": 2.0,
                "qualifier": "=",
                "mhc_ids": [0],
                "assay_method": {
                    "detector": "radioactivity",
                    "mechanism": "competitive",
                    "preparation": "purified",
                },
            }
        )
    for i in range(8):
        b_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "ic50",
                "source": "iedb",
                "mhc_class": "I",
                "peptide": f"GILGFVF{chr(65 + (i % 20))}L",
                "value": 2.5,
                "qualifier": "=",
                "mhc_ids": [1],
                "assay_method": {
                    "detector": "fluorescence",
                    "mechanism": "competitive",
                    "preparation": "purified",
                },
            }
        )
    for i in range(20):
        b_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "qualitative_binding",
                "source": "iedb",
                "mhc_class": "I",
                "peptide": f"NLVPMVA{chr(65 + (i % 20))}V",
                "value": 1.0 if i < 18 else 0.0,
                "qualifier": "=",
                "mhc_ids": [0],
                "assay_method": {"detector": "radioactivity"},
            }
        )
    b_path = tmp_path / "bind.parquet"
    _write_synthetic_parquet(b_path, b_rows, mhc_cat)
    b_pool = ArrowObservationPool.from_parquet(b_path, split="train")
    # Default exogenous_only=True: buckets strictly on (mhc_key, endpoint) / mhc_key
    q_samp_exo, qual_samp_exo = build_binding_diversity_samplers(
        b_pool, quant_endpoints=frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"))
    )
    assert q_samp_exo.num_buckets == 2  # 2 alleles x ic50
    assert qual_samp_exo.num_buckets == 1  # 1 allele (preserves 18/20 pos prevalence!)
    # Legacy exogenous_only=False: splits qual into pos/neg buckets
    q_samp, qual_samp = build_binding_diversity_samplers(
        b_pool,
        quant_endpoints=frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")),
        exogenous_only=False,
    )
    assert q_samp.num_buckets == 2
    assert qual_samp.num_buckets == 2
    rng = random.Random(42)
    drawn = q_samp_exo.sample(rng, 400)
    assert all(isinstance(r, Observation) for r in drawn)
    fluor_frac = sum(
        1 for r in drawn if r.assay_method and r.assay_method.detector == "fluorescence"
    ) / len(drawn)
    # Raw share is 8/208 = 3.8%; sqrt share is sqrt(8)/(sqrt(200)+sqrt(8)) = 16.7%
    assert 0.11 < fluor_frac < 0.24

    # Conditional exact-vs-censored and pos-vs-neg prevalence preservation under exogenous_only!
    b_prev_rows: list[dict[str, Any]] = []
    # Same allele (0): 90 exact '=' radio + 10 censored '>' radio + 5 fluor -> raw exact=0.905
    for i in range(90):
        b_prev_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "ic50",
                "source": "iedb",
                "mhc_class": "II",
                "peptide": f"PKYVKQNTLKLAT{chr(65 + (i % 20))}R",
                "value": 2.0,
                "qualifier": "=",
                "mhc_ids": [2],
                "assay_method": {"detector": "radioactivity"},
            }
        )
    for i in range(10):
        b_prev_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "ic50",
                "source": "iedb",
                "mhc_class": "II",
                "peptide": f"PKYVKQNTLKLA{chr(65 + (i % 20))}TR",
                "value": 4.7,
                "qualifier": ">",
                "mhc_ids": [2],
                "assay_method": {"detector": "radioactivity"},
            }
        )
    for i in range(5):
        b_prev_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "ic50",
                "source": "iedb",
                "mhc_class": "II",
                "peptide": f"PKYVKQNTLK{chr(65 + (i % 20))}LATR",
                "value": 2.2,
                "qualifier": "=",
                "mhc_ids": [2],
                "assay_method": {"detector": "fluorescence"},
            }
        )
    bp_path = tmp_path / "bind_prev.parquet"
    _write_synthetic_parquet(bp_path, b_prev_rows, mhc_cat)
    bp_pool = ArrowObservationPool.from_parquet(bp_path, split="train")
    q_exo_p, _ = build_binding_diversity_samplers(
        bp_pool,
        quant_endpoints=frozenset(("ic50",)),
        power=0.70,
        exogenous_only=True,
    )
    q_leg_p, _ = build_binding_diversity_samplers(
        bp_pool,
        quant_endpoints=frozenset(("ic50",)),
        power=0.50,
        exogenous_only=False,
    )
    assert q_exo_p.num_buckets == 1 and q_leg_p.num_buckets == 3
    exo_draw = q_exo_p.sample(random.Random(7), 2000)
    leg_draw = q_leg_p.sample(random.Random(7), 2000)
    exo_cens = sum(1 for r in exo_draw if r.qualifier == ">") / len(exo_draw)
    leg_cens = sum(1 for r in leg_draw if r.qualifier == ">") / len(leg_draw)
    # True censored rate is 10/105 = 9.5%; exogenous preserves it (~9.5%), legacy inflates >2x!
    assert abs(exo_cens - (10.0 / 105.0)) < 0.02
    assert leg_cens > 0.18

    # 2) Elution Class I: 180 multi (160 9-mers + 20 11-mers) vs 10 mono 8-mer + 10 mono 11-mer
    e1_rows: list[dict[str, Any]] = []
    for i in range(160):
        e1_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms",
                "mhc_class": "I",
                "peptide": f"GILGFVF{chr(65 + (i % 20))}L",
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [0, 1],
            }
        )
    for i in range(20):
        e1_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms",
                "mhc_class": "I",
                "peptide": f"GILGFVFTLA{chr(65 + (i % 20))}",  # 11-mer on same multi allele bag
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [0, 1],
            }
        )
    for i in range(10):
        e1_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms",
                "mhc_class": "I",
                "peptide": f"SIINFE{chr(65 + (i % 20))}L",  # 8-mer
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [1],
            }
        )
        e1_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms",
                "mhc_class": "I",
                "peptide": f"SIINFEKLAA{chr(65 + (i % 20))}",  # 11-mer
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [0],
            }
        )
    e1_path = tmp_path / "elut1.parquet"
    _write_synthetic_parquet(e1_path, e1_rows, mhc_cat)
    e1_pool = ArrowObservationPool.from_parquet(e1_path, split="train")
    e1_mono_exo, e1_multi_exo = build_elut_i_diversity_samplers(
        e1_pool, power=0.70, exogenous_only=True
    )
    e1_mono_leg, e1_multi_leg = build_elut_i_diversity_samplers(
        e1_pool, power=0.50, exogenous_only=False
    )
    assert e1_mono_exo.num_buckets == 2 and e1_multi_exo.num_buckets == 1
    assert e1_mono_leg.num_buckets == 2 and e1_multi_leg.num_buckets == 2
    # Exogenous preserves true 160/180 = 88.9% 9-mer prevalence; legacy crushes it to ~74%!
    exo_m_draw = e1_multi_exo.sample(random.Random(9), 1500)
    leg_m_draw = e1_multi_leg.sample(random.Random(9), 1500)
    exo_9 = sum(1 for r in exo_m_draw if len(r.peptide) == 9) / len(exo_m_draw)
    leg_9 = sum(1 for r in leg_m_draw if len(r.peptide) == 9) / len(leg_m_draw)
    assert abs(exo_9 - (160.0 / 180.0)) < 0.025
    assert leg_9 < 0.78
    mono_drawn = e1_mono_exo.sample(rng, 100)
    lens = Counter(len(r.peptide) for r in mono_drawn)
    assert lens[8] > 30 and lens[11] > 30

    # 3) Elution Class II shard: preserves 65% short curriculum while boosting rare mouse allele
    e2_rows: list[dict[str, Any]] = []
    for i in range(160):
        e2_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms2",
                "mhc_class": "II",
                "peptide": f"PKYVKQNTLKLA{chr(65 + (i % 20))}"
                if i < 60
                else f"PKYVKQNTLKLATGR{chr(65 + (i % 20))}",
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [2],
            }
        )
    for i in range(16):
        e2_rows.append(
            {
                "schema": SCHEMA,
                "split": "train",
                "endpoint": "elution_observation",
                "source": "ms2",
                "mhc_class": "II",
                "peptide": f"ISQAVHAAHAEI{chr(65 + (i % 20))}"
                if i < 8
                else f"ISQAVHAAHAEINEAG{chr(65 + (i % 20))}",
                "value": 1.0,
                "qualifier": "=",
                "mhc_ids": [3],
            }
        )
    e2_path = tmp_path / "elut2.parquet"
    _write_synthetic_parquet(e2_path, e2_rows, mhc_cat)
    e2_pool = ArrowObservationPool.from_parquet(e2_path, split="train")
    e2_s = build_elut_ii_diversity_samplers(e2_pool)
    e2_drawn = sample_class2_curriculum_stratified(
        e2_s["mono_short"],
        e2_s["mono_long"],
        400,
        rng,
        step=0,
        warmup_steps=400,
        start_short_frac=0.65,
    )
    short_frac = sum(1 for r in e2_drawn if 11 <= len(r.peptide) <= 14) / len(e2_drawn)
    mouse_frac = sum(1 for r in e2_drawn if r.mhc and r.mhc[0].species1 == "mouse") / len(e2_drawn)
    assert short_frac == pytest.approx(0.65, abs=0.02)
    # Raw mouse share is 16/176 = 9.1%; sqrt lifts it well above 20%
    assert mouse_frac > 0.20
