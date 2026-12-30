"""Tests for Wave J five-bottleneck speedups, persistent disk caches, and eval-gate parity."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import torch

from presto.data.hitlist_v2_cache import (
    compute_hitlist_v2_cache_key,
    load_or_build_npz_index_cache,
    save_cached_v2_tables,
    try_load_cached_v2_tables,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine
from presto.training.v8_helpers import AdaptiveMicrobatchController
from presto.training.train_v8 import (
    build_v8_optimizer,
    compute_v8_fast_peptide_ms_loss,
    train_step_v8,
)
from presto.training.v6_release_gates import run_v6_mechanistic_audit

_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_DR1_A = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_B = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGV"
    "GESFTVQRRV"
)


def _tiny_proteome() -> dict[str, str]:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(2028)
    return {f"P{i:03d}": "".join(rng.choice(aa) for _ in range(200)) for i in range(40)}


def _small_v8(*, dedicated_ms: bool = True, seed: int = 19) -> PrestoV8:
    torch.manual_seed(seed)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="imgt_surface98",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=dedicated_ms,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        physical_mz_im=True,
        openness_gated_pres_ctx=True,
        separate_lab_digestion=True,
        enable_identity_heads=False,
    )
    return PrestoV8(cfg)


def test_shared_bank_exact_peptide_allele_dedup_across_flank_dropout_variants() -> None:
    """Flank-dropout variants of identical (peptide, allele) deduplicate to ONE binding pair."""
    model = _small_v8(dedicated_ms=True).eval()
    a02 = MHCInput(mhc_class="I", groove1=_A2_G1, groove2=_A2_G2, grooves_on_same_chain=True)
    # 4 positives on the exact same allele covering all 4 (has_N, has_C) flank-dropout states!
    rows = [
        Observation(
            observation_id=f"p_{tag}",
            endpoint="elution_observation",
            source="unit_test",
            peptide=pep,
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="melanoma",
                source_n=sn,
                source_c=sc,
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
        )
        for tag, pep, sn, sc in (
            ("tt", "GILGFVFTL", "AAAA", "GGGG"),
            ("tf", "NLVPMVATV", "AAAA", ""),
            ("ft", "GLCTLVAML", "", "GGGG"),
            ("ff", "FMYSDFHFI", "", ""),
        )
    ]
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        mirror_parent_flank_missingness=True,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(
        otf,
        k_neg=16,
        k_hard=0,
        bank_size_per_class=24,
        n_disjoint_sets=8,
    )
    assert engine.n_sub_banks == 1
    sb = engine.build_collated_bank(
        rows, model, random.Random(31), step=1, total_steps=100, training=False
    )
    assert sb is not None
    # Unique decoys include 4 flank-dropout variants per peptide, so U_d > U_unique_peps,
    # YET binding.unique_pairs must have ZERO duplicate (peptide, allele) entries!
    unique_pep_strs = {e.peptide for e in sb.unique_decoys}
    assert len(sb.unique_decoys) > len(unique_pep_strs)
    assert len(sb.binding.unique_pairs) == len(set(sb.binding.unique_pairs))
    assert len(sb.binding.unique_pairs) == len(unique_pep_strs)
    # Every replay representative in pair_decoy_idx must retain BOTH flanks (from the "tt" parent!)
    for di in sb.pair_decoy_idx.tolist():
        e = sb.unique_decoys[di]
        assert (e.source_n or e.n_terminus) and (e.source_c or e.c_terminus)
    # Exact <1e-5 parity against independent forward_batch on every (pos, neg) slot!
    coll = collate_observations_to_v8_batch(rows, model, training=False)
    with torch.no_grad():
        main_out = model.forward_collated(coll, return_shared_bank_cache=True)
        sb_out = model.forward_shared_bank_decoys(sb, main_out=main_out)
    pres_dctx = sb.pres_dctx_idx.tolist()
    dctx_dec = sb.dctx_decoy_idx.tolist()
    slot_to_dctx: dict[tuple[int, int], int] = {}
    for ps, ns, pri in zip(
        sb.cand_pos_slot.tolist(), sb.cand_neg_slot.tolist(), sb.cand_pres_idx.tolist(), strict=True
    ):
        slot_to_dctx[(ps, ns)] = pres_dctx[pri]
    indep_obs: list[Observation] = []
    coords: list[tuple[int, int]] = []
    for s_i, r_i in enumerate(sb.pos_row_indices.tolist()):
        p_ctx = rows[r_i].context
        for j in range(sb.k_neg):
            if not bool(sb.pos_neg_valid[s_i, j].item()):
                continue
            dec_e = sb.unique_decoys[dctx_dec[slot_to_dctx[(s_i, j)]]]
            indep_obs.append(
                Observation(
                    observation_id=f"ref:{s_i}:{j}",
                    endpoint="elution_observation",
                    source="ref",
                    peptide=dec_e.peptide,
                    mhc=rows[r_i].mhc,
                    value=0.0,
                    unit="binary",
                    context=Context(
                        cell_type=p_ctx.cell_type,
                        source_n=dec_e.source_n,
                        source_c=dec_e.source_c,
                        n_terminus=dec_e.n_terminus,
                        c_terminus=dec_e.c_terminus,
                        ms_assay=p_ctx.ms_assay,
                    ),
                )
            )
            coords.append((s_i, j))
    with torch.no_grad():
        ref_out = model.forward_batch(indep_obs, compute_receptors=False)
    for idx, (s_i, j) in enumerate(coords):
        assert float((sb_out["neg_obs_logits"][s_i, j] - ref_out["row_obs_mu"][idx]).abs()) < 1e-5
        assert float((sb_out["neg_pres_logits"][s_i, j] - ref_out["row_pres_mu"][idx]).abs()) < 1e-5


def test_length_bank_bucketing_preserves_core_and_collapses_long_tail() -> None:
    """Core lengths stay exact while 17..40-mer tails collapse into compact buckets."""
    # Class I 8..12 exact; Class II 12..16 exact
    for ln in range(8, 13):
        assert SharedBankNegativeEngine._length_bank_bucket("I", ln) == (ln,)
    for ln in range(12, 17):
        assert SharedBankNegativeEngine._length_bank_bucket("II", ln) == (ln,)
    # Class II long tails 17..40 collapse to <= 5 buckets instead of 24!
    c2_tail_bkts = {SharedBankNegativeEngine._length_bank_bucket("II", ln) for ln in range(17, 41)}
    assert len(c2_tail_bkts) <= 5


def test_aimd_sb_skip_ckpt_ramp_shrink_and_oom_latch() -> None:
    """AIMD ramps sb_skip_ckpt_budget into idle VRAM and latches to 0 on OOM."""
    ctrl = AdaptiveMicrobatchController(
        12288,
        min_cap=64,
        max_cap=16384,
        target_low=0.78,
        target_high=0.92,
        probe_interval=2,
        sb_skip_ckpt_budget=32768,
        sb_skip_ckpt_max=262144,
    )
    # Single-chunk microbatch at 55% VRAM -> ramps sb_skip_ckpt_budget up
    ctrl.on_step_ok(peak_vram_gb=44.0, total_vram_gb=80.0, batch_rows=5738, micro_batches=1)
    assert ctrl.sb_skip_ckpt_budget == 32768  # probe_interval=2
    ctrl.on_step_ok(peak_vram_gb=44.0, total_vram_gb=80.0, batch_rows=5738, micro_batches=1)
    assert ctrl.sb_skip_ckpt_budget > 32768
    grown = ctrl.sb_skip_ckpt_budget
    # High VRAM (>92%) -> shrinks ONLY sb_skip_ckpt_budget (preserves micro_cap) & latches ceiling
    ctrl.on_step_ok(peak_vram_gb=75.0, total_vram_gb=80.0, batch_rows=5738, micro_batches=1)
    assert ctrl.sb_skip_ckpt_budget < grown
    assert ctrl.micro_cap == 12288
    latched = ctrl.sb_skip_ckpt_budget
    assert ctrl.max_safe_sb_skip_ckpt == latched
    # Subsequent low-VRAM steps must NOT oscillate back above the latched ceiling
    for _ in range(10):
        ctrl.on_step_ok(peak_vram_gb=59.6, total_vram_gb=79.2, batch_rows=5746, micro_batches=1)
    assert ctrl.sb_skip_ckpt_budget == latched
    assert ctrl.micro_cap == 12288
    # When sb_skip_ckpt_budget reaches 0, high VRAM then shrinks micro_cap
    ctrl.sb_skip_ckpt_budget = 0
    ctrl.on_step_ok(peak_vram_gb=75.0, total_vram_gb=80.0, batch_rows=5738, micro_batches=1)
    assert ctrl.micro_cap < 12288
    # Re-enable skip_ckpt briefly to verify OOM drops it immediately to 0 and latches
    ctrl.sb_skip_ckpt_budget = 16384
    ctrl.on_oom(batch_rows=5738)
    assert ctrl.sb_skip_ckpt_budget == 0
    assert ctrl.max_safe_sb_skip_ckpt <= 8192


def test_fast_peptide_ms_collated_exact_forward_and_backward_parity() -> None:
    """Pre-collated fast-peptide-MS pass matches eager forward & gradients to <1e-5."""
    rows = [
        Observation(
            observation_id="b1",
            source="bulk_s",
            endpoint="bulk_observation",
            peptide="GILGFVFTLK",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(
                enzyme="trypsin",
                source_n="KAAAR",
                source_c="GGLK",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
        ),
        Observation(
            observation_id="b2",
            source="bulk_s",
            endpoint="bulk_observation",
            peptide="NLVPMVATVR",
            mhc=(),
            value=0.0,
            unit="binary",
            context=Context(
                enzyme="trypsin",
                source_n="MMMK",
                source_c="VVV",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "unalkylated"},
            ),
        ),
        Observation(
            observation_id="ms1",
            source="ms1_s",
            endpoint="ms_response",
            peptide="ELAGIGILTV",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(ms_assay={"acquisition_scheme": "dia"}),
        ),
        Observation(
            observation_id="rt1",
            source="rt_s",
            endpoint="ms_quantity:retention_time",
            peptide="SIINFEKL",
            mhc=(),
            value=0.42,
            unit="norm_rt",
            context=Context(ms_assay={"acquisition_scheme": "dda"}),
            provenance={"run_group_id": "run_rt_1"},
        ),
        Observation(
            observation_id="rt2",
            source="rt_s",
            endpoint="ms_quantity:retention_time",
            peptide="LLWNGPMAV",
            mhc=(),
            value=0.81,
            unit="norm_rt",
            context=Context(ms_assay={"acquisition_scheme": "dda"}),
            provenance={"run_group_id": "run_rt_1"},
        ),
        Observation(
            observation_id="rt3",
            source="rt_s",
            endpoint="ms_quantity:retention_time",
            peptide="GLCTLVAML",
            mhc=(),
            value=0.63,
            unit="norm_rt",
            context=Context(ms_assay={"acquisition_scheme": "dda"}),
            provenance={"run_group_id": "run_rt_1"},
        ),
        Observation(
            observation_id="im1",
            source="im_s",
            endpoint="ms_quantity:ion_mobility",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.05,
            unit="inv_k0",
            context=Context(ms_assay={"acquisition_scheme": "dda_pasef"}),
            provenance={"run_group_id": "run_im_1", "precursor_charge": 2},
        ),
        Observation(
            observation_id="im2",
            source="im_s",
            endpoint="ms_quantity:ion_mobility",
            peptide="NLVPMVATV",
            mhc=(),
            value=0.92,
            unit="inv_k0",
            context=Context(ms_assay={"acquisition_scheme": "dda_pasef"}),
            provenance={"run_group_id": "run_im_1", "precursor_charge": 2},
        ),
    ]
    for ded_ms in (True, False):
        m_eager = _small_v8(dedicated_ms=ded_ms, seed=23).eval()
        m_coll = _small_v8(dedicated_ms=ded_ms, seed=23).eval()
        m_coll.load_state_dict(m_eager.state_dict())
        coll = collate_observations_to_v8_batch(
            rows, m_coll, receptors=(), compute_receptors=False, training=False
        )
        out_e = m_eager.forward_peptide_ms_batch(rows)
        out_c = m_coll.forward_peptide_ms_batch(rows, collated=coll)
        assert float((out_e["primary_mu"] - out_c["primary_mu"]).detach().abs().max()) < 1e-5
        assert float((out_e["ms_det_mu"] - out_c["ms_det_mu"]).detach().abs().max()) < 1e-5

        loss_e, _ = compute_v8_fast_peptide_ms_loss(m_eager, rows)
        loss_c, _ = compute_v8_fast_peptide_ms_loss(m_coll, rows, collated=coll)
        assert loss_e is not None and loss_c is not None
        assert abs(float(loss_e.item()) - float(loss_c.item())) < 1e-5
        loss_e.backward()
        loss_c.backward()
        for (n1, p1), (_, p2) in zip(
            m_eager.named_parameters(), m_coll.named_parameters(), strict=True
        ):
            if p1.grad is None and p2.grad is None:
                continue
            assert p1.grad is not None and p2.grad is not None, n1
            assert float((p1.grad - p2.grad).abs().max()) < 1e-4, n1


def test_hitlist_v2_disk_cache_roundtrip_invalidation_and_sealed_test(tmp_path: Path) -> None:
    """Disk cache round-trips tables, invalidates on changes, and never caches test."""

    @dataclass
    class _Pol:
        splits: tuple[str, ...] = ("train",)
        allow_test_split: bool = False
        max_reference_year: int | None = None
        include_unknown_reference_year: bool = False
        exclude_mhc_species: tuple[str, ...] = ("gallus",)
        exclude_predicted_restriction: bool = True
        min_peptide_len: int = 5
        load_contrasts: bool = True
        load_bulk_ms: bool = True
        compute_rank_gauss_scores: bool = False
        il_holdout_modalities: tuple[str, ...] = ()
        il_holdout_val_mod: int = 10

    rel = tmp_path / "release"
    rel.mkdir()
    (rel / "manifest.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    cache_dir = tmp_path / "cache"

    # Test split is NEVER cached
    assert compute_hitlist_v2_cache_key(rel, _Pol(splits=("test",), allow_test_split=True)) is None
    assert compute_hitlist_v2_cache_key(rel, _Pol(allow_test_split=True)) is None

    k1 = compute_hitlist_v2_cache_key(rel, _Pol())
    assert k1 is not None
    assert try_load_cached_v2_tables(cache_dir, k1) is None

    t_stream = pa.table({"peptide": ["GILGFVFTL", "NLVPMVATV"], "value": [1.0, 1.0]})
    t_ctr = pa.table({"peptide": ["GILGFVFTL"], "log2_fc": [-1.2]})
    assert save_cached_v2_tables(
        cache_dir,
        k1,
        {"class1_elution_ms": t_stream},
        t_ctr,
        {"schema_version": 8, "test_accessed": False},
    )
    loaded = try_load_cached_v2_tables(cache_dir, k1)
    assert loaded is not None
    st_map, ctr_out, rec = loaded
    assert rec["disk_cache_hit"] is True
    assert rec["test_accessed"] is False
    assert st_map["class1_elution_ms"].to_pydict() == t_stream.to_pydict()
    assert ctr_out is not None and ctr_out.to_pydict() == t_ctr.to_pydict()

    # Policy change or manifest change strictly invalidates key
    k_pol = compute_hitlist_v2_cache_key(rel, _Pol(min_peptide_len=8))
    assert k_pol != k1
    (rel / "manifest.json").write_text(json.dumps({"version": 2}), encoding="utf-8")
    k_man = compute_hitlist_v2_cache_key(rel, _Pol())
    assert k_man != k1

    # Sampler npz cache round-trip
    calls = {"n": 0}

    def _build() -> dict[str, np.ndarray]:
        calls["n"] += 1
        return {"hard": np.array([[1, 2], [3, 4]], dtype=np.int32)}

    a1, hit1 = load_or_build_npz_index_cache(cache_dir, "qad_test", _build)
    a2, hit2 = load_or_build_npz_index_cache(cache_dir, "qad_test", _build)
    assert not hit1 and hit2 and calls["n"] == 1
    assert np.array_equal(a1["hard"], a2["hard"])


def test_mechanistic_audit_and_precollated_train_step_regression() -> None:
    """Guard: run_v6_mechanistic_audit (q5_cands) + pre-collated train_step_v8 succeed."""
    model = _small_v8(dedicated_ms=True, seed=37).eval()
    a02 = MHCInput(mhc_class="I", groove1=_A2_G1, groove2=_A2_G2, grooves_on_same_chain=True)
    dr1 = MHCInput(mhc_class="II", groove1=_DR1_A, groove2=_DR1_B, grooves_on_same_chain=False)
    # Exact call that failed at Step 250 when q5_cands was gated on compute_receptors=False!
    audit: dict[str, Any] = run_v6_mechanistic_audit(model, mhc_cls1=a02, mhc_cls2=dr1)
    assert isinstance(audit, dict)
    assert audit.get("seqonly_class_invariance_pass") is True
    assert float(audit["seqonly_class_invariance_max_diff"]) < 1e-6

    # Verify train_step_v8 runs cleanly with pre-collated fast_peptide_ms_collated
    model.train()
    opt = build_v8_optimizer(model, lr=1e-3)
    main_rows = [
        Observation(
            observation_id="el1",
            source="s",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(cell_type="melanoma", source_n="AAA", source_c="GGG"),
        ),
        Observation(
            observation_id="el2",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            context=Context(cell_type="primary_b_cell", source_n="AAA", source_c="GGG"),
        ),
    ]
    fp_rows = [
        Observation(
            observation_id="fp1",
            source="s",
            endpoint="bulk_observation",
            peptide="GILGFVFTLK",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin", source_n="KKK", source_c="GGG"),
        )
    ]
    coll_main = collate_observations_to_v8_batch(main_rows, model, training=True)
    coll_fp = collate_observations_to_v8_batch(
        fp_rows, model, receptors=(), compute_receptors=False, training=True
    )
    met = train_step_v8(
        model,
        opt,
        main_rows,
        collated_batch=coll_main,
        fast_peptide_ms_rows=fp_rows,
        fast_peptide_ms_collated=coll_fp,
        fast_peptide_ms_weight=0.35,
    )
    assert np.isfinite(met["loss_total"])


def test_v16_assay_descriptor_routing_and_gradient_update() -> None:
    """Hitlist v16 detector/mechanism strings route to optical/radio heads & receive updates."""
    import pyarrow as pa

    from presto.data.arrow_pool import ArrowObservationPool, _ColumnarArrowRowStore
    from presto.models.presto_v8 import (
        resolve_binding_output_head,
        resolve_stability_output_head,
    )

    a02 = MHCInput(mhc_class="I", groove1=_A2_G1, groove2=_A2_G2, grooves_on_same_chain=True)
    tbl = pa.table(
        {
            "observation_id": [
                "ic_opt",
                "ic_rad",
                "kd_dir",
                "hl_opt",
                "hl_rad",
                "ic_yst",
                "qb_opt",
            ],
            "source": ["iedb"] * 7,
            "endpoint": [
                "ic50",
                "ic50",
                "kd",
                "half_life",
                "half_life",
                "ic50",
                "qualitative_binding",
            ],
            "peptide": [
                "GILGFVFTL",
                "NLVPMVATV",
                "ELAGIGILTV",
                "GILGFVFTL",
                "NLVPMVATV",
                "LLWNGPMAV",
                "GLCTLVAML",
            ],
            "mhc_ids": [[0]] * 7,
            "value": [100.0, 30.0, 60.0, 120.0, 180.0, 150.0, 1.0],
            "qualifier": ["="] * 7,
            "unit": ["nM", "nM", "nM", "min", "min", "nM", "binary"],
            "assay_preparation": [
                "purified",
                "purified",
                "purified",
                "purified",
                "purified",
                "yeast_display",
                "purified",
            ],
            "assay_mechanism": [
                "competitive_binding",
                "competitive_binding",
                "direct_biophysical_binding",
                "unknown",
                "unknown",
                "competitive_binding",
                "direct_biophysical_binding",
            ],
            "assay_detector": [
                "fluorescence_or_luminescence",
                "radiometric",
                "fluorescence_or_luminescence",
                "fluorescence_or_luminescence",
                "radiometric",
                "fluorescence_or_luminescence",
                "fluorescence_or_luminescence",
            ],
        }
    )
    store = _ColumnarArrowRowStore(tbl, mhc_id_to_slot={0: 0})
    pool = ArrowObservationPool(
        row_store=store,
        indices=np.arange(7, dtype=np.int32),
        columns={},
        mhc_catalog_objs=(a02,),
        mhc_catalog_dicts=None,
    )
    obs = [pool[i] for i in range(len(pool))]

    # 1. Alias mapping preserves combined optical category and resolves unambiguous v16 strings
    assert obs[0].assay_method is not None
    assert obs[0].assay_method.preparation == "purified"
    assert obs[0].assay_method.mechanism == "competitive"
    assert obs[0].assay_method.detector == "fluorescence_or_luminescence"
    assert obs[1].assay_method is not None
    assert obs[1].assay_method.detector == "radioactivity"
    assert obs[2].assay_method is not None
    assert obs[2].assay_method.mechanism == "direct"
    assert obs[5].assay_method is not None
    assert obs[5].assay_method.preparation == "yeast_display"

    # 2. Head routing reaches optical & radiometric binding/stability heads
    assert (
        resolve_binding_output_head(obs[0].endpoint, obs[0].assay_method) == "ic50_fluor_purified"
    )
    assert (
        resolve_binding_output_head(obs[1].endpoint, obs[1].assay_method) == "ic50_radio_purified"
    )
    assert resolve_binding_output_head(obs[2].endpoint, obs[2].assay_method) == "kd_direct_purified"
    assert resolve_stability_output_head(obs[3].endpoint, obs[3].assay_method) == "half_life_fluor"
    assert resolve_stability_output_head(obs[4].endpoint, obs[4].assay_method) == "half_life_radio"

    # 3. Real gradient update moves optical IC50 offset and half-life detector parameters
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_ctx=16,
        q0_arch="sliding_softpocket_fixed",
        distinct_binding_assay_heads=True,
        dedicated_ms_encoder=True,
    )
    torch.manual_seed(41)
    model = PrestoV8(cfg).train()
    opt = build_v8_optimizer(model, lr=1e-2)

    # Backward checkpoint compatibility: dropping new assay_axis_emb keys loads strict=True at 0.0
    old_sd = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if not k.endswith(("preparation__yeast_display", "detector__fluorescence_or_luminescence"))
    }
    model.load_state_dict(old_sd, strict=True)
    assert (
        float(
            model.output_types.assay_axis_emb["detector__fluorescence_or_luminescence"]
            .detach()
            .abs()
            .max()
        )
        == 0.0
    )

    # Snapshot optical IC50 offset MLP, half-life detector heads, and optical detector emb
    tracked_keys = (
        "ic50_fluor_purified",
        "half_life_fluor",
        "half_life_radio",
        "detector__fluorescence_or_luminescence",
    )
    before_tracked = {
        k: p.detach().clone()
        for k, p in model.named_parameters()
        if any(tk in k for tk in tracked_keys)
    }
    assert before_tracked
    met = train_step_v8(model, opt, obs)
    assert np.isfinite(met["loss_total"])
    moved = [
        k
        for k, p in model.named_parameters()
        if k in before_tracked and float((p.detach() - before_tracked[k]).abs().max()) > 0.0
    ]
    for tk in tracked_keys:
        assert any(tk in k for k in moved), f"{tk} stayed static after real update: {moved}"


def test_verify_training_catalog_receipt_and_fail_closed(monkeypatch: Any) -> None:
    """Bundled biology_sequences.json receipt logs SHA-256 + controls and fails closed."""
    from presto.data import biology_sequences as bio_cat

    receipt = bio_cat.verify_training_catalog()
    assert Path(str(receipt["path"])).is_file()
    assert len(str(receipt["sha256"])) == 64
    assert int(receipt["n_entries"]) >= 50
    controls = receipt["resolved_controls"]
    for sym in ("B2M", "TAP1", "ERAP1", "ERAP2", "PSMB8", "CTSS", "PRSS1", "HLA_DM", "HLA_DOA"):
        assert int(controls[sym]) > 0

    monkeypatch.setattr(bio_cat, "_load_catalog", lambda: {})
    with pytest.raises(RuntimeError, match="empty"):
        bio_cat.verify_training_catalog()


def test_aux_every_k_steps_skips_off_cadence_contrast_draws() -> None:
    """aux_every_k_steps=4 projects & draws aux contrasts ONLY on 1, 5, 9, ... with zero waste."""
    from presto.data.batch_recipe import BatchRecipe
    from presto.scripts.runplz_presto_v6 import (
        RunnerBatchAllocationConfig,
        RunnerBatchAllocator,
        sample_auxiliary_streams_for_step,
    )

    class _CounterPool:
        def __init__(self, n: int) -> None:
            self.n = n
            self.calls = 0
            self.total_req = 0

        def __len__(self) -> int:
            return self.n

        def sample(self, rng: random.Random, k: int, **kwargs: Any) -> list[int]:
            self.calls += 1
            self.total_req += int(k)
            return [0] * int(k)

    recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=True, include_wave10=True, include_wave11=True
    )
    pool_sizes = {
        "class1_elution_ms": 100_000,
        "class2_elution_ms": 100_000,
        "untyped_elution_ms": 10_000,
        "class1_quantitative_affinity": 50_000,
        "class1_qualitative_binding": 20_000,
        "class2_quantitative_affinity": 50_000,
        "class2_qualitative_binding": 20_000,
        "peptide_mhc_stability": 10_000,
        "class1_tcell_response": 10_000,
        "class2_tcell_response": 10_000,
        "paired_tcr_recognition": 5_000,
        "antigen_processing_cleavage": 20_000,
        "bulk_proteomics_digests": 20_000,
        "apc_perturbation_contrasts": 20_000,
        "yeast_display_binding": 20_000,
        "nk_receptor_binding": 20_000,
        "quantitative_ms_abundance": 20_000,
        "ms_retention_time": 20_000,
        "ms_ion_mobility": 20_000,
        "paired_dia_vs_dda_ms": 10_000,
        "pdb_crystal_registers": 500,
        "class2_nested_set_pairs": 10_000,
        "cross_allele_affinity_pairs": 10_000,
    }
    cfg = RunnerBatchAllocationConfig(
        batch_size=512,
        total_steps=12,
        use_multipass_recipe=True,
        protected_core_famo=True,
        is_v8=True,
        use_wave10_shards=True,
        use_wave11_shards=True,
        balanced_wave11_phys=True,
        scale_aux_with_batch_size=False,
        apc_batch_size=16,
        nested_consistency_weight=0.1,
        nested_batch_pairs=20,
        quant_allele_diff_weight=0.2,
        quant_allele_diff_pairs_i=8,
        quant_allele_diff_pairs_ii=12,
        qad_i_rows=4_000,
        qad_ii_rows=6_000,
        aux_every_k_steps=4,
    )
    alloc = RunnerBatchAllocator(recipe, pool_sizes, cfg)
    proj = {r["stream_name"]: r for r in alloc.project_epoch_coverage()}
    # 12 steps at k=4 -> active only on steps 1, 5, 9 (3 steps)
    assert proj["apc_perturbation_contrasts"]["projected_total_draws"] == 3 * 16
    assert proj["class2_nested_set_pairs"]["projected_total_draws"] == 3 * 20
    assert proj["cross_allele_affinity_pairs"]["projected_total_draws"] == 3 * (8 + 12)
    assert proj["paired_dia_vs_dda_ms"]["projected_total_draws"] == 3 * 64

    apc_p, dd_p, nest_p, q1_p, q2_p = (
        _CounterPool(20_000),
        _CounterPool(10_000),
        _CounterPool(10_000),
        _CounterPool(4_000),
        _CounterPool(6_000),
    )
    rng = random.Random(11)
    for s in range(1, 13):
        a_s = alloc.step_allocation(s)
        run_aux = ((s - 1) % 4) == 0
        out = sample_auxiliary_streams_for_step(
            a_s,
            rng=rng,
            apc_pool=apc_p,
            w11_diadda_pool=dd_p,
            nested_sampler=nest_p,
            qad_sampler_i=q1_p,
            qad_sampler_ii=q2_p,
            sample_aux_contrasts=run_aux,
        )
        if not run_aux:
            assert out["apc_batch"] == []
            assert out["dia_dda_batch"] == []
            assert out["nested_batch"] == []
            assert out["qad_batch"] == []
    assert apc_p.calls == 3 and apc_p.total_req == 48
    assert dd_p.calls == 3 and dd_p.total_req == 192
    assert nest_p.calls == 3 and nest_p.total_req == 60
    assert q1_p.calls == 3 and q2_p.calls == 3

    # Belt-and-suspenders: sample_aux_contrasts=False suppresses draws even if alloc counts > 0
    apc_guard = _CounterPool(100)
    sample_auxiliary_streams_for_step(
        alloc.step_allocation(1),
        rng=rng,
        apc_pool=apc_guard,
        sample_aux_contrasts=False,
    )
    assert apc_guard.calls == 0


def test_distinct_row_coverage_exact_with_replacement_and_elut_ii_union() -> None:
    """With-replacement samplers report true distinct rows, and elut_ii shares a union bitmask."""
    from presto.data.arrow_pool import (
        ArrowObservationPool,
        SqrtStratifiedSampler,
        build_elut_ii_diversity_samplers,
    )

    dr1 = MHCInput(mhc_class="II", groove1=_DR1_A, groove2=_DR1_B, grooves_on_same_chain=False)
    rows = [
        Observation(
            observation_id=f"c2_{i}",
            source="unit",
            endpoint="elution_observation",
            peptide=("PKYVKQNTLKLA" if i < 10 else "PKYVKQNTLKLATGR"),
            mhc=(dr1,),
            value=1.0,
            unit="binary",
        )
        for i in range(20)
    ]
    # 1. With-replacement single-bucket draws collide -> unique_rows_seen strictly < total_draws
    wr = SqrtStratifiedSampler([rows[:10]], power=0.5, cyclic=False, seed=7)
    rng = random.Random(7)
    for _ in range(10):
        wr.sample(rng, 2)
    tel_wr = wr.coverage_telemetry()
    assert tel_wr["total_draws"] == 20
    assert int(tel_wr["unique_rows_seen"]) <= 10
    assert int(tel_wr["unique_rows_seen"]) < int(tel_wr["total_draws"])

    # 2. Overlapping mono_short and all_short share a union bitmask with zero double-counting
    from presto.data.arrow_pool import _ColumnarArrowRowStore

    c2_tbl = pa.table(
        {
            "observation_id": [r.observation_id for r in rows],
            "source": [r.source for r in rows],
            "endpoint": [r.endpoint for r in rows],
            "peptide": [r.peptide for r in rows],
            "mhc_ids": [[0]] * len(rows),
            "value": [1.0] * len(rows),
            "qualifier": ["="] * len(rows),
            "unit": ["binary"] * len(rows),
        }
    )
    store = _ColumnarArrowRowStore(c2_tbl, mhc_id_to_slot={0: 0})
    pool = ArrowObservationPool(
        row_store=store,
        indices=np.arange(len(rows), dtype=np.int32),
        columns={
            "peptide_len": pa.array([len(r.peptide) for r in rows], type=pa.int32()),
            "n_alleles": pa.array([1] * len(rows), type=pa.int32()),
        },
        mhc_catalog_objs=(dr1,),
        mhc_catalog_dicts=None,
    )
    elut_ii_div = build_elut_ii_diversity_samplers(pool, power=0.5, cyclic=True, seed=9)
    elut_ii_div["mono_short"].sample(rng, 10)  # sees all 10 short rows (0..9)
    elut_ii_div["all_short"].sample(rng, 10)  # overlaps the exact same 10 short rows!
    assert elut_ii_div["all_any"].shared_unique_rows_seen() == 10
    elut_ii_div["all_long"].sample(rng, 4)  # adds 4 distinct long rows (10..13)
    assert elut_ii_div["all_any"].shared_unique_rows_seen() == 14


def test_dia_vs_dda_val_extraction_hitlist_native_and_conformer_workload_scale() -> None:
    """Hitlist-native DIA/DDA validation pairs extract cleanly and Conformer scales memory."""
    from dataclasses import replace

    from presto.data.corpus_loader import extract_dia_vs_dda_pairs_from_contrasts
    from presto.models.execution_policy import ModelWorkloadSpec

    tbl = pa.table(
        {
            "contrast_type": ["dia_vs_dda", "dia_vs_dda", "dia_vs_dda", "dia_vs_dda"],
            "split": ["validation", "validation", "test", "train"],
            "peptide": ["GILGFVFTL", "GILGFVFTL", "NLVPMVATV", "GLCTLVAML"],
            "delta_value": [1.0, 3.0, -2.0, 0.5],
            "delta_unit": ["log2", "log2", "log2", "log2"],
        }
    )
    val_pairs = extract_dia_vs_dda_pairs_from_contrasts(
        tbl, split="validation", split_policy="hitlist_native", allow_test_split=False
    )
    assert len(val_pairs) == 1
    assert val_pairs[0][0] == "GILGFVFTL"
    # median(1.0, 3.0) * log10(2) == 2.0 * 0.30103
    assert abs(val_pairs[0][1] - 2.0 * 0.3010299956639812) < 1e-6

    m_base = _small_v8(dedicated_ms=True, seed=5)
    m_conf = PrestoV8(replace(m_base.config, conformer_kernel_size=3))
    spec_base = ModelWorkloadSpec.from_model(m_base, uses_shared_bank=True)
    spec_conf = ModelWorkloadSpec.from_model(m_conf, uses_shared_bank=True)
    assert spec_base.conformer_kernel_size == 0
    assert spec_conf.conformer_kernel_size == 3
    assert abs(spec_conf.effective_memory_scale / spec_base.effective_memory_scale - 1.15) < 1e-6


def test_commit_mounted_cache_dir_uses_commit_never_batch_upload(tmp_path: Path) -> None:
    """Mounted volume caches must use volume.commit() and NEVER self-upload via batch_upload."""
    from presto.data.hitlist_v2_cache import commit_mounted_cache_dir

    mounted = tmp_path / "out"
    cache = mounted / ".cache" / "presto_compile"
    cache.mkdir(parents=True)
    outside = tmp_path / "local_only"
    outside.mkdir()

    class _FakeVol:
        def __init__(self, *, fail_commit: bool = False) -> None:
            self.commits = 0
            self.fail_commit = fail_commit

        def commit(self) -> None:
            self.commits += 1
            if self.fail_commit:
                raise RuntimeError("not mounted via this handle")

        def batch_upload(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("batch_upload must never be called on a mounted volume cache")

    vol = _FakeVol()
    ok, status = commit_mounted_cache_dir(vol, cache, mounted)
    assert ok is True
    assert status == "committed:.cache/presto_compile"
    assert vol.commits == 1

    # Outside mounted_vol -> no-op
    ok_out, status_out = commit_mounted_cache_dir(vol, outside, mounted)
    assert ok_out is False and status_out == "outside_mounted_volume"
    assert vol.commits == 1

    # Commit failure is non-fatal (returns False without raising)
    vol_err = _FakeVol(fail_commit=True)
    ok_err, status_err = commit_mounted_cache_dir(vol_err, cache, mounted)
    assert ok_err is False
    assert "commit_skipped:.cache/presto_compile" in status_err


def test_nonoverlap_cls2_ba_and_native_stability_evaluators() -> None:
    """Zero-overlap extraction excludes tagged rows and evaluates exact + <=500 nM metrics."""
    from presto.data.arrow_pool import ArrowObservationPool, _ColumnarArrowRowStore
    from presto.data.hitlist_v2_loader import extract_nonoverlapping_val_observations
    from presto.training.isolated_assay_eval import (
        evaluate_native_stability_panel,
        evaluate_nonoverlap_binding_panel,
    )

    dr1 = MHCInput(mhc_class="II", groove1=_DR1_A, groove2=_DR1_B, grooves_on_same_chain=False)
    a02 = MHCInput(mhc_class="I", groove1=_A2_G1, groove2=_A2_G2, grooves_on_same_chain=True)
    peps = [
        "PKYVKQNTLKLAT",
        "PKYVKQNTLKLAA",
        "AAYVKQNTLKLAT",
        "GGYVKQNTLKLAT",
        "VVYVKQNTLKLAT",
        "LLYVKQNTLKLAT",
        "FFYVKQNTLKLAT",
        "WWYVKQNTLKLAT",
    ]
    ba_tbl = pa.table(
        {
            "observation_id": [f"ba_{i}" for i in range(8)],
            "source": ["iedb"] * 8,
            "endpoint": ["ic50"] * 8,
            "peptide": peps,
            "mhc_ids": [[0]] * 8,
            "value": [20.0, 80.0, 200.0, 450.0, 1200.0, 5000.0, 15000.0, 30000.0],
            "qualifier": ["=", "=", "=", "=", "=", "=", "=", ">"],
            "unit": ["nM"] * 8,
            "assay_detector": ["fluorescence_or_luminescence"] * 4 + ["radiometric"] * 4,
            "training_set_overlap": [
                ["netmhciipan_4_3"],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            ],
        }
    )
    pool = ArrowObservationPool(
        row_store=_ColumnarArrowRowStore(ba_tbl, mhc_id_to_slot={0: 0}),
        indices=np.arange(8, dtype=np.int32),
        columns={},
        mhc_catalog_objs=(dr1,),
        mhc_catalog_dicts=None,
    )
    kept = extract_nonoverlapping_val_observations(pool, excluded_tool_tags=("netmhciipan_4_3",))
    assert len(kept) == 7
    assert all(r.observation_id != "ba_0" for r in kept)

    model = _small_v8(dedicated_ms=True, seed=53).eval()
    ba_res = evaluate_nonoverlap_binding_panel(model, kept, batch_size=4)
    assert ba_res["n_total"] == 7
    assert ba_res["n_exact"] == 6
    assert ba_res["n_500nm"] == 7
    assert ba_res["n_pos_500nm"] == 3
    assert ba_res["spearman"] is not None
    assert ba_res["auroc_500nm"] is not None
    assert ba_res["auprc_500nm"] is not None

    stab_rows = [
        Observation(
            observation_id=f"st_{i}",
            source="v16",
            endpoint="half_life",
            peptide=f"GILGFVFT{'ACDEFG'[i]}",
            mhc=(a02,),
            value=float(10 * (i + 1)),
            unit="min",
            qualifier="=",
        )
        for i in range(6)
    ]
    st_res = evaluate_native_stability_panel(model, stab_rows, batch_size=4)
    assert "I__half_life" in st_res
    assert st_res["I__half_life"]["n"] == 6
    assert st_res["I__half_life"]["spearman"] is not None
