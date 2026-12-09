"""Unit and exact gradient-parity tests for resource_budget and length-bucketed microbatching."""

from __future__ import annotations

import copy
import contextlib
import math
import os

import pytest
import torch

from presto.data.modular import Context, MHCInput, Observation, TargetScale, endpoint_spec
from presto.models.defaults import default_model_config
from presto.models.modular import ModularConfig, ModularPresto
from presto.training.modular import train_step
from presto.training.resource_budget import (
    analytic_micro_batch_max_rows,
    auto_prefetch_budget,
    available_host_ram_gb,
    configure_cpu_thread_budget,
    estimate_row_work_units,
    microbatch_bucket_key,
    next_oom_backoff_rows,
    pack_microbatch_indices,
    probe_micro_batch_max_rows,
)


def _mhc_i(seed: int = 0) -> MHCInput:
    g1 = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2 = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAA"
        "DMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
    )
    if seed:
        g1 = g1[:-1] + "W"
    return MHCInput(
        groove1=g1,
        groove2=g2,
        mhc_class="I",
        species1="human",
        species2="human",
        grooves_on_same_chain=True,
    )


def _mhc_ii() -> MHCInput:
    g1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2 = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGE"
        "YRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
    )
    return MHCInput(
        groove1=g1,
        groove2=g2,
        mhc_class="II",
        species1="human",
        species2="human",
        grooves_on_same_chain=False,
    )


def _small_model() -> ModularPresto:
    base_d = default_model_config(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
        unified_pocket_bilinear=True,
        unified_pocket_elution_grad_scale=0.25,
        pmhc_biophysics_core=True,
        pmhc_biophysics_soft_coop=True,
        class1_overhang_registers=True,
    )
    cfg = ModularConfig.from_dict(base_d)
    return ModularPresto(cfg)


def test_bucketed_microbatch_exact_gradient_and_adamw_parity_mixed_classes():
    """Mixed Class I (8-11mer) + Class II (15-25mer) bucketed microbatches match K=1."""
    torch.manual_seed(101)
    model_full = _small_model()
    for mod in model_full.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    scales = {
        ep: TargetScale(2.0, 1.0, 100)
        for ep in model_full.config.endpoints
        if not endpoint_spec(ep).binary
    }
    model_full.biophysics_core.set_target_scales(scales)
    model_mb = copy.deepcopy(model_full)

    mhc_i_a = _mhc_i(0)
    mhc_i_b = _mhc_i(1)
    mhc_ii = _mhc_ii()
    track0 = model_full.config.tcell_tracks[0]

    # Deliberately interleave short Class I and long/multi-allele Class II rows
    rows = [
        Observation(
            observation_id="c2_long_0",
            source="ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGMRNVPEKQTR",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(source_n="MKTLL", source_c="GAAVL"),
        ),
        Observation(
            observation_id="c1_short_0",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_i_a,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(source_n="AAK", source_c="LLL"),
        ),
        Observation(
            observation_id="c2_ic50_0",
            source="iedb",
            endpoint="ic50",
            peptide="AAYVKQNTLKLATGMR",
            mhc=(mhc_ii,),
            value=120.0,
            unit="nM",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c1_short_1",
            source="ms",
            endpoint="elution_observation",
            peptide="NLVPMVAT",
            mhc=(mhc_i_a,),
            value=0.0,
            unit="binary",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c1_bag_0",
            source="ms",
            endpoint="elution_observation",
            peptide="SIINFEKLAA",
            mhc=(mhc_i_a, mhc_i_b),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c2_long_1",
            source="ms",
            endpoint="elution_observation",
            peptide="QKYVKQNTLKLATGMRNVPEK",
            mhc=(mhc_ii,),
            value=0.0,
            unit="binary",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c1_hl_0",
            source="stab",
            endpoint="half_life",
            peptide="YLQPRTFLL",
            mhc=(mhc_i_a,),
            value=240.0,
            unit="min",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c1_tc_0",
            source="iedb",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(mhc_i_a,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            tcell_track=track0,
        ),
        Observation(
            observation_id="c2_tc_0",
            source="iedb",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLATGMR",
            mhc=(mhc_ii,),
            value=0.0,
            unit="binary",
            qualifier="=",
            split="train",
            tcell_track=track0,
        ),
    ]

    # Verify bucket sort separates Class I from Class II and orders short -> long
    sorted_keys = [microbatch_bucket_key(r) for r in sorted(rows, key=microbatch_bucket_key)]
    cls_seq = [k[0] for k in sorted_keys]
    assert cls_seq == sorted(cls_seq)
    c1_lens = [k[1] for k in sorted_keys if k[0] == 0]
    c2_lens = [k[1] for k in sorted_keys if k[0] == 1]
    assert c1_lens == sorted(c1_lens)
    assert c2_lens == sorted(c2_lens)

    # Exact parity check: K=1 full batch vs K=3 bucketed microbatches
    opt_full = torch.optim.AdamW(model_full.parameters(), lr=1e-3)
    opt_mb = torch.optim.AdamW(model_mb.parameters(), lr=1e-3)

    res_full = train_step(
        model_full,
        opt_full,
        rows,
        scales,
        micro_batch_max_rows=None,
        grad_clip_norm=5.0,
        elution_pmhc_residual_l2_weight=0.02,
        ms_response_elution_l2_weight=0.05,
        tcr_raw_l2_weight=0.01,
        tcell_track_bias_l2_weight=0.02,
        track_coverage=False,
    )
    res_mb = train_step(
        model_mb,
        opt_mb,
        rows,
        scales,
        micro_batch_max_rows=3,
        bucket_microbatches=True,
        grad_clip_norm=5.0,
        elution_pmhc_residual_l2_weight=0.02,
        ms_response_elution_l2_weight=0.05,
        tcr_raw_l2_weight=0.01,
        tcell_track_bias_l2_weight=0.02,
        track_coverage=False,
    )

    assert math.isfinite(res_full["loss"]) and math.isfinite(res_mb["loss"])
    assert abs(res_mb["loss"] - res_full["loss"]) < 1e-4
    assert abs(res_mb["grad_norm"] - res_full["grad_norm"]) < 1e-3
    assert res_mb["counts"] == res_full["counts"]
    for (n_f, p_f), (n_m, p_m) in zip(
        model_full.named_parameters(), model_mb.named_parameters(), strict=True
    ):
        assert n_f == n_m
        assert torch.allclose(p_f, p_m, atol=1e-4), f"Param mismatch after AdamW on {n_f}"


def test_oom_backoff_rows_gentle_and_strictly_decreasing():
    # L4 case: 352 -> 256 (0.75x) -> 192 -> 144 -> 96 -> 64 -> 48 -> 32
    seq = []
    cap = 352
    for _ in range(10):
        nxt = next_oom_backoff_rows(cap, batch_rows=980, factor=0.75, min_rows=32, step=16)
        seq.append(nxt)
        if nxt == 32:
            break
        assert nxt < cap
        cap = nxt
    assert seq[0] == 256
    assert seq[1] == 192
    assert seq[-1] == 32
    # When batch_rows < prev_cap, backoff starts from batch_rows
    assert next_oom_backoff_rows(512, batch_rows=200, factor=0.75, min_rows=32, step=16) == 144


def test_analytic_vram_and_probe_cpu_fallback():
    assert analytic_micro_batch_max_rows(22.03) >= 320
    assert analytic_micro_batch_max_rows(39.49) >= 700
    assert analytic_micro_batch_max_rows(79.19) >= 1600

    # On CPU (or no CUDA), probe_micro_batch_max_rows cleanly returns analytic_cap untouched
    model = _small_model()
    scales = {"ic50": TargetScale(2.3, 1.4, 100)}
    rows = [
        Observation(
            observation_id="p1",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(_mhc_i(),),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
        )
    ]
    cap, info = probe_micro_batch_max_rows(
        model,
        rows,
        scales,
        device="cpu",
        analytic_cap=352,
        amp_ctx=contextlib.nullcontext(),
    )
    assert cap == 352
    assert info["probed"] == 0.0


def test_auto_prefetch_and_cpu_thread_budget_respects_resources_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
):
    for key in (
        "PRESTO_PREFETCH_WORKERS",
        "PRESTO_PREFETCH_DEPTH",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "PRESTO_OMP_NUM_THREADS_AUTO",
        "PRESTO_MKL_NUM_THREADS_AUTO",
        "PRESTO_OPENBLAS_NUM_THREADS_AUTO",
    ):
        monkeypatch.delenv(key, raising=False)

    # Colab L4/A100: 12 vCPUs, 53 GB RAM -> (4, 4)
    assert auto_prefetch_budget(is_cuda=True, cpu_count=12, available_ram_gb=53.0) == (4, 4)
    # Tight CPU box: 4 vCPUs, 32 GB RAM -> (1, 4)
    assert auto_prefetch_budget(is_cuda=True, cpu_count=4, available_ram_gb=32.0) == (1, 4)
    # Tight RAM box: 12 vCPUs, 10 GB RAM -> (2, 2); 6 GB RAM -> (1, 1)
    assert auto_prefetch_budget(is_cuda=True, cpu_count=12, available_ram_gb=10.0) == (2, 2)
    assert auto_prefetch_budget(is_cuda=True, cpu_count=12, available_ram_gb=6.0) == (1, 1)

    # Host RAM detection returns None or positive float without raising
    ram = available_host_ram_gb()
    assert ram is None or ram > 0.0

    # Auto thread budgeting writes OMP/MKL/OPENBLAS and allows re-tuning when auto-owned
    t1, owned1 = configure_cpu_thread_budget(
        prefetch_workers=4, is_cuda=True, cpu_count=12, apply_torch_threads=False
    )
    assert owned1 is True
    assert t1 == 6
    assert os.environ["OMP_NUM_THREADS"] == "6"

    t2, owned2 = configure_cpu_thread_budget(
        prefetch_workers=2, is_cuda=True, cpu_count=12, apply_torch_threads=False
    )
    assert owned2 is True
    assert t2 == 8
    assert os.environ["OMP_NUM_THREADS"] == "8"

    # Caller-pinned OMP_NUM_THREADS is never overwritten
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    _, owned3 = configure_cpu_thread_budget(
        prefetch_workers=4, is_cuda=True, cpu_count=12, apply_torch_threads=False
    )
    assert owned3 is False
    assert os.environ["OMP_NUM_THREADS"] == "3"


def test_register_work_microbatch_packing_and_42mer_parity():
    """Verify continuous register-work packing across 9mer I, 25mer I, 42mer II + parity."""
    torch.manual_seed(202)
    mhc_i = _mhc_i(0)
    mhc_ii = _mhc_ii()

    short_i = [
        Observation(
            observation_id=f"c1_9_{i}",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=float(i % 2),
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(source_n="AAK", source_c="LLL"),
        )
        for i in range(6)
    ]
    long_i_25 = Observation(
        observation_id="c1_25",
        source="ms",
        endpoint="elution_observation",
        peptide="GILGFVFTLAAKKLLMMNNPPQQRR",
        mhc=(mhc_i,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
    )
    long_ii_42 = Observation(
        observation_id="c2_42",
        source="ms",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLATGMRNVPEKQTRAAKKLLMMNNPPQQRRSS",
        mhc=(mhc_ii,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
    )
    med_ii_15 = Observation(
        observation_id="c2_15",
        source="iedb",
        endpoint="ic50",
        peptide="PKYVKQNTLKLATGM",
        mhc=(mhc_ii,),
        value=250.0,
        unit="nM",
        qualifier="=",
        split="train",
    )

    assert estimate_row_work_units(short_i[0]) < estimate_row_work_units(med_ii_15)
    assert estimate_row_work_units(med_ii_15) < estimate_row_work_units(long_i_25)
    assert estimate_row_work_units(long_i_25) < estimate_row_work_units(long_ii_42)

    mixed = [long_ii_42, short_i[0], long_i_25, med_ii_15, *short_i[1:]]
    # With max_rows=5 (max_work=7.5), short Class I rows pack together while 42-mer II isolates
    chunks = pack_microbatch_indices(mixed, max_rows=5, class1_overhang=True)
    assert len(chunks) >= 3
    assert [mixed[i].observation_id for i in chunks[-1]] == ["c2_42"]

    model_full = _small_model()
    for mod in model_full.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    scales = {
        ep: TargetScale(2.0, 1.0, 100)
        for ep in model_full.config.endpoints
        if not endpoint_spec(ep).binary
    }
    model_full.biophysics_core.set_target_scales(scales)
    model_mb = copy.deepcopy(model_full)
    opt_full = torch.optim.AdamW(model_full.parameters(), lr=1e-3)
    opt_mb = torch.optim.AdamW(model_mb.parameters(), lr=1e-3)

    rf = train_step(
        model_full,
        opt_full,
        mixed,
        scales,
        micro_batch_max_rows=None,
        grad_clip_norm=5.0,
        ms_response_elution_l2_weight=0.05,
        track_coverage=False,
    )
    rm = train_step(
        model_mb,
        opt_mb,
        mixed,
        scales,
        micro_batch_max_rows=5,
        bucket_microbatches=True,
        grad_clip_norm=5.0,
        ms_response_elution_l2_weight=0.05,
        track_coverage=False,
    )
    assert abs(rm["loss"] - rf["loss"]) < 1e-4
    assert abs(rm["grad_norm"] - rf["grad_norm"]) < 1e-3
    for (nf, pf), (nm, pm) in zip(
        model_full.named_parameters(), model_mb.named_parameters(), strict=True
    ):
        assert nf == nm
        assert torch.allclose(pf, pm, atol=1e-4), f"Param mismatch on {nf}"


def test_observation_index_and_pool_cache_roundtrip_and_tamper_guard(tmp_path):
    """Cached ObservationIndex & APCContrastPool/AlleleDiffPool match cold loads & reject edits."""
    import json

    from presto.data.modular import Context, ContextAssertion
    from presto.data.modular_sources import (
        MANIFEST_VERSION,
        ObservationIndex,
        write_observations_parquet,
    )
    from presto.training.allele_diff import AlleleDiffPool
    from presto.training.apc_contrasts import APCContrastPool

    mhc_a = _mhc_i(0)
    mhc_b = _mhc_i(1)
    mhc_ii = _mhc_ii()
    obs_list = [
        Observation(
            observation_id="elut_wt_1",
            source="test_ms",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(mhc_a,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g1",
            provenance={
                "measured_outcome": True,
                "study_id": "S1",
                "measurement_lineage": {
                    "namespace": "test",
                    "measurement_id": "m1",
                    "replicate_id": "r1",
                },
            },
        ),
        Observation(
            observation_id="elut_ko_1",
            source="test_ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_a,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g2",
            context=Context(interventions={"knockout:TAP1": ContextAssertion("present")}),
            provenance={
                "measured_outcome": True,
                "study_id": "S1",
                "measurement_lineage": {
                    "namespace": "test",
                    "measurement_id": "m2",
                    "replicate_id": "r1",
                },
            },
        ),
        Observation(
            observation_id="ic50_a",
            source="test_ms",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(mhc_a,),
            value=50.0,
            unit="nM",
            split="train",
            group_id="g3",
            provenance={
                "measured_outcome": True,
                "measurement_lineage": {
                    "namespace": "test",
                    "measurement_id": "m3",
                    "replicate_id": "r1",
                },
            },
        ),
        Observation(
            observation_id="ic50_b",
            source="test_ms",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(mhc_b,),
            value=5000.0,
            unit="nM",
            split="train",
            group_id="g3",
            provenance={
                "measured_outcome": True,
                "measurement_lineage": {
                    "namespace": "test",
                    "measurement_id": "m4",
                    "replicate_id": "r1",
                },
            },
        ),
        Observation(
            observation_id="elut_ii_1",
            source="test_ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
            group_id="g4",
            provenance={
                "measured_outcome": True,
                "study_id": "S2",
                "measurement_lineage": {
                    "namespace": "test",
                    "measurement_id": "m5",
                    "replicate_id": "r1",
                },
            },
        ),
    ]
    pq_path = tmp_path / "shard.parquet"
    rec = write_observations_parquet(pq_path, obs_list, overwrite=True)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": MANIFEST_VERSION,
                "sources": [
                    {
                        "path": pq_path.name,
                        "sha256": rec["sha256"],
                        "source": "test_ms",
                        "population": "unit",
                        "label_policy": "measured",
                        "split_policy": "unit",
                        "split": "train",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    idx_cold = ObservationIndex(manifest_path, cache_dir=cache_dir)
    assert idx_cold.loaded_from_cache is False
    assert idx_cold.cache_path is not None and idx_cold.cache_path.is_file()

    idx_warm = ObservationIndex(manifest_path, cache_dir=cache_dir)
    assert idx_warm.loaded_from_cache is True
    assert len(idx_warm) == len(idx_cold)
    assert idx_warm.offsets == idx_cold.offsets
    assert idx_warm.partitions == idx_cold.partitions
    assert idx_warm.census == idx_cold.census
    idx_warm.verify_files()
    for i in range(len(idx_cold)):
        assert idx_warm.metadata_unchecked(i) == idx_cold.metadata(i)
        assert idx_warm[i].observation_id == idx_cold[i].observation_id

    # APCContrastPool cache round-trip
    cfg = _small_model().config
    apc_cold = APCContrastPool.load_or_build(idx_warm, cfg, cache_dir=cache_dir)
    apc_warm = APCContrastPool.load_or_build(idx_warm, cfg, cache_dir=cache_dir)
    assert apc_warm.counts == apc_cold.counts
    assert apc_warm.auxiliary_indices == apc_cold.auxiliary_indices
    assert apc_warm.selectivity_keys == apc_cold.selectivity_keys
    assert apc_warm.yield_keys == apc_cold.yield_keys

    # AlleleDiffPool cache round-trip
    ad_cold = AlleleDiffPool.load_or_build(
        idx_warm, list(range(len(idx_warm))), cache_dir=cache_dir
    )
    ad_warm = AlleleDiffPool.load_or_build(
        idx_warm, list(range(len(idx_warm))), cache_dir=cache_dir
    )
    assert ad_warm.counts == ad_cold.counts
    assert ad_warm.counts["general_I"] + ad_warm.counts["hard_close_I"] == 1

    # Tampering with shard must reject even when cache file exists
    pq_path.write_bytes(pq_path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="pinned input changed"):
        idx_warm.verify_files()
    with pytest.raises(ValueError, match="source hash mismatch"):
        ObservationIndex(manifest_path, cache_dir=cache_dir)


def test_gradient_checkpointing_exact_parity_and_v50_support_tracking(tmp_path):
    """Activation checkpointing preserves exact loss/grads; v5.0 support tracks monotone/biophys."""
    from presto.training.modular import load_checkpoint, save_checkpoint

    torch.manual_seed(303)
    mhc_i = _mhc_i(0)
    mhc_ii = _mhc_ii()
    rows = [
        Observation(
            observation_id="ic1",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(mhc_i,),
            value=120.0,
            unit="nM",
            split="train",
        ),
        Observation(
            observation_id="hl1",
            source="stab",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(mhc_i,),
            value=180.0,
            unit="min",
            split="train",
        ),
        Observation(
            observation_id="el1",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            value=1.0,
            unit="binary",
            split="train",
        ),
        Observation(
            observation_id="el2",
            source="ms",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            value=1.0,
            unit="binary",
            split="train",
        ),
    ]
    model_eager = _small_model()
    for mod in model_eager.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    scales = {
        ep: TargetScale(2.0, 1.0, 100)
        for ep in model_eager.config.endpoints
        if not endpoint_spec(ep).binary
    }
    model_eager.biophysics_core.set_target_scales(scales)
    model_ckpt = copy.deepcopy(model_eager)
    model_ckpt.set_gradient_checkpointing(True, checkpoint_encoder=True)

    assert list(model_ckpt.state_dict().keys()) == list(model_eager.state_dict().keys())

    opt_e = torch.optim.AdamW(model_eager.parameters(), lr=1e-3)
    opt_c = torch.optim.AdamW(model_ckpt.parameters(), lr=1e-3)

    res_e = train_step(model_eager, opt_e, rows, scales, grad_clip_norm=5.0)
    res_c = train_step(model_ckpt, opt_c, rows, scales, grad_clip_norm=5.0)

    assert abs(res_c["loss"] - res_e["loss"]) < 1e-5
    assert abs(res_c["grad_norm"] - res_e["grad_norm"]) < 1e-4
    for (ne, pe), (nc, pc) in zip(
        model_eager.named_parameters(), model_ckpt.named_parameters(), strict=True
    ):
        assert ne == nc
        assert torch.allclose(pe, pc, atol=1e-5), f"Checkpointed param mismatch on {ne}"

    # Verify v5.0 monotone_calibrated + PMHCBiophysicsCore endpoint support flips properly
    assert model_ckpt.support["ic50"]["status"] == "directly_supervised"
    assert model_ckpt.support["half_life"]["status"] == "directly_supervised"

    # Verify compile_hot_submodules leaves state_dict & checkpoint roundtrip free of _orig_mod
    model_ckpt.set_gradient_checkpointing(True, checkpoint_encoder=False)
    keys_before = list(model_ckpt.state_dict().keys())
    compiled = model_ckpt.compile_hot_submodules(dynamic=True)
    assert compiled == ["encoder.transformer"]
    assert list(model_ckpt.state_dict().keys()) == keys_before
    assert not any("_orig_mod" in k for k in model_ckpt.state_dict())
    ckpt_p = tmp_path / "compiled_roundtrip.pt"
    save_checkpoint(ckpt_p, model_ckpt, scales)
    reloaded, _, _ = load_checkpoint(ckpt_p, device="cpu")
    assert list(reloaded.state_dict().keys()) == keys_before
