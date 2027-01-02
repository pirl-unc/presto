"""Regression tests for name-keyed checkpoint resume (EMA + Muon/AdamW) and OOM controller."""

from __future__ import annotations

from pathlib import Path
import random

import pytest
import torch

from presto.data.modular import MHCInput, Observation
from presto.models.execution_policy import (
    HardwareProfile,
    HardwareRuntimePlanner,
    ModelWorkloadSpec,
)
from presto.models.presto_v8 import PrestoConfig, PrestoV8
from presto.training.runner_checkpoints import restore_v6_checkpoint, save_v6_checkpoint
from presto.training.v8_helpers import EMA, AdaptiveMicrobatchController
from presto.training.v8_optimizer import build_v8_optimizer
from presto.training.v8_step import train_step_v8

_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
_G2 = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLE"


def _tiny_cfg() -> PrestoConfig:
    return PrestoConfig.from_flat(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_ctx=16,
        dropout=0.0,
        pos_encoding="rope",
        pfr_pos_mode="exp_decay_hbond",
        bag_agg_mode="bag_locus_logsumexp",
        register_preserving=True,
        core_relative=True,
        direct_bilinear_rank=8,
        ms_encoder_mode="shared_rope_adapter_detach_fly",
    )


def _sample_obs() -> list[Observation]:
    m1 = MHCInput(groove1=_G1, groove2=_G2, mhc_class="I", species1="human")
    return [
        Observation(
            observation_id="o1",
            source="t",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(m1,),
            value=25.0,
            unit="nM",
        ),
        Observation(
            observation_id="o2",
            source="t",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(m1,),
            value=800.0,
            unit="nM",
        ),
    ]


def test_legacy_wave_g2_checkpoint_resumes_muon_adamw_and_ema_after_vocab_expansion(
    tmp_path: Path,
) -> None:
    """Simulate resuming Wave G2 step-00800.tar (missing 4 new MS vocab keys & param names)."""
    torch.manual_seed(7)
    src_model = PrestoV8(_tiny_cfg())
    src_opt = build_v8_optimizer(src_model, optimizer_type="muon_adamw", lr=1e-3, fused_adamw=False)
    src_ema = EMA(src_model, decay=0.99)
    obs = _sample_obs()
    for _ in range(2):
        train_step_v8(src_model, src_opt, obs)
        src_ema.update(src_model)

    ckpt_path = tmp_path / "step_00800.pt"
    fp = {"run_id": "g2_test", "manifest_sha256": "abc"}
    save_v6_checkpoint(
        ckpt_path,
        step=800,
        run_id="g2_test",
        run_name="g2",
        size_preset="XS",
        model_config=src_model.config.to_dict(),
        model=src_model,
        optimizer=src_opt,
        famo=None,
        rng=random.Random(1),
        val_history=[],
        ema=src_ema,
        continuation_fingerprint=fp,
    )

    # Strip the 4 newly-promoted MS_ASSAY_VOCAB params AND optimizer_param_names to reproduce
    # an exact pre-5b0ff71c Wave G2 step-00800.tar checkpoint!
    new_ms_keys = {
        "output_types.ms_axis_emb.acquisition_scheme__narrow_window_dia",
        "output_types.ms_axis_emb.analyzer_family__orbitrap_astral",
        "output_types.ms_axis_emb.analyzer_family__zenotof",
        "output_types.ms_axis_emb.fragmentation_mode__excid",
    }
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_adam_names: list[list[str]] = raw.pop("optimizer_param_names")["adamw"]
    for k in new_ms_keys:
        assert k in raw["model_state_dict"]
        del raw["model_state_dict"][k]
        assert k in raw["ema_state_dict"]["shadow"]
        del raw["ema_state_dict"]["shadow"][k]

    # Remove those 4 params from saved AdamW param_groups & state (exact legacy layout)
    adam_sd = raw["optimizer_state_dict"]["adamw"]
    new_groups = []
    new_state = {}
    old_state = adam_sd["state"]
    next_id = 0
    for g, g_names in zip(adam_sd["param_groups"], saved_adam_names, strict=True):
        kept_ids = []
        for old_id, pname in zip(g["params"], g_names, strict=True):
            if pname in new_ms_keys:
                continue
            nid = next_id
            next_id += 1
            kept_ids.append(nid)
            if old_id in old_state:
                new_state[nid] = old_state[old_id]
        ng = {k: v for k, v in g.items() if k != "params"}
        ng["params"] = kept_ids
        new_groups.append(ng)
    raw["optimizer_state_dict"]["adamw"] = {"state": new_state, "param_groups": new_groups}
    legacy_path = tmp_path / "legacy_step_00800.pt"
    torch.save(raw, legacy_path)

    # Restore into a fresh model with the 4 new vocab params
    torch.manual_seed(99)
    dst_model = PrestoV8(_tiny_cfg())
    dst_opt = build_v8_optimizer(dst_model, optimizer_type="muon_adamw", lr=1e-3, fused_adamw=False)
    dst_ema = EMA(dst_model, decay=0.99)
    step, _, rid = restore_v6_checkpoint(
        legacy_path,
        model=dst_model,
        optimizer=dst_opt,
        famo=None,
        rng=random.Random(2),
        device=torch.device("cpu"),
        ema=dst_ema,
        expected_fingerprint=fp,
    )
    assert step == 800 and rid == "g2_test"

    # 1. EMA updates & all pre-existing shadow weights must match 100% bit-for-bit!
    assert dst_ema.updates == 2
    for pname in dst_ema.names:
        if pname in new_ms_keys:
            assert torch.all(dst_ema.shadow[pname] == 0.0)
        else:
            assert torch.equal(dst_ema.shadow[pname], src_ema.shadow[pname])

    # 2. Every pre-existing param in BOTH Muon and AdamW must keep exact moments!
    src_by_name = dict(src_model.named_parameters())
    dst_by_name = dict(dst_model.named_parameters())
    restored_muon_n = 0
    restored_adam_n = 0
    for pname, dst_p in dst_by_name.items():
        if pname in new_ms_keys:
            assert dst_p not in dst_opt.adamw.state
            continue
        src_p = src_by_name[pname]
        if src_p in src_opt.muon.state and src_opt.muon.state[src_p]:
            restored_muon_n += 1
            for sk, sv in src_opt.muon.state[src_p].items():
                if isinstance(sv, torch.Tensor):
                    assert torch.equal(dst_opt.muon.state[dst_p][sk], sv)
        if src_p in src_opt.adamw.state and src_opt.adamw.state[src_p]:
            restored_adam_n += 1
            for sk, sv in src_opt.adamw.state[src_p].items():
                if isinstance(sv, torch.Tensor):
                    assert torch.equal(dst_opt.adamw.state[dst_p][sk], sv)
    assert restored_muon_n > 0 and restored_adam_n > 0

    # 3. Resumed training step runs cleanly with finite loss & updates EMA
    mets = train_step_v8(dst_model, dst_opt, obs)
    dst_ema.update(dst_model)
    assert mets["loss_total"] > 0.0 and dst_ema.updates == 3


def test_ema_load_state_fails_loudly_on_unexpected_or_mismatched_keys() -> None:
    model = PrestoV8(_tiny_cfg())
    ema = EMA(model, decay=0.99)
    with pytest.raises(ValueError, match="unexpected parameter"):
        ema.load_state({"updates": 5, "shadow": {"nonexistent.weight": torch.zeros(2)}}, model)
    first_name = ema.names[0]
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.load_state({"updates": 5, "shadow": {first_name: torch.zeros(1, 1, 1, 1)}}, model)


def test_oom_controller_resets_backoff_on_split_recovers_on_low_vram_and_keeps_l1_fusion() -> None:
    """Verify Stage-3 split resets backoff=0, low VRAM recovers backoff, and L1 keeps fusion."""
    ctrl = AdaptiveMicrobatchController(
        initial_cap=12288,
        min_cap=1024,
        sb_skip_ckpt_budget=0,
        sb_skip_ckpt_max=24576,
        max_oom_backoff_level=2,
        probe_interval=2,
    )
    # Escalate backoff 0 -> 1 -> 2 at mb=1
    assert ctrl.on_oom(batch_rows=11500, in_warmup=False) == 12288
    assert ctrl.oom_backoff_level == 1
    assert ctrl.on_oom(batch_rows=11500, in_warmup=False) == 12288
    assert ctrl.oom_backoff_level == 2

    # Stage 3 splits micro_cap (mb=2) AND resets oom_backoff_level -> 0 (no double penalty!)
    split_cap = ctrl.on_oom(batch_rows=11500, in_warmup=False)
    assert split_cap < 11500
    assert ctrl.oom_backoff_level == 0

    # Under low VRAM, oom_backoff_level recovers cleanly back to 0 after probe_interval steps
    ctrl.oom_backoff_level = 2
    ctrl.steps_since_change = 0
    ctrl.on_step_ok(peak_vram_gb=40.0, total_vram_gb=80.0, batch_rows=11500, micro_batches=1)
    assert ctrl.oom_backoff_level == 2  # probe_interval=2 not yet reached
    ctrl.on_step_ok(peak_vram_gb=40.0, total_vram_gb=80.0, batch_rows=11500, micro_batches=1)
    assert ctrl.oom_backoff_level == 1
    ctrl.on_step_ok(peak_vram_gb=40.0, total_vram_gb=80.0, batch_rows=11500, micro_batches=1)
    ctrl.on_step_ok(peak_vram_gb=40.0, total_vram_gb=80.0, batch_rows=11500, micro_batches=1)
    assert ctrl.oom_backoff_level == 0

    # Backoff level 1 preserves Phase-A shared-bank fusion; level 2 disables it
    h100 = HardwareProfile(
        device_type="cuda",
        device_index=0,
        device_name="NVIDIA H100 80GB HBM3",
        sm_major=9,
        sm_minor=0,
        total_vram_gb=80.0,
        cpu_count=16,
        supports_bf16=True,
        supports_fp16=True,
        supports_tf32=True,
        supports_grouped_mm=True,
        supports_fused_adamw=True,
        supports_pin_memory=True,
        supports_torch_compile=True,
    )
    plan = HardwareRuntimePlanner.plan_training(
        hardware=h100,
        workload=ModelWorkloadSpec(d_model=256, n_layers=4, uses_shared_bank=True),
        uses_shared_bank=True,
    )
    assert plan.fuse_shared_bank_phase_a_max_rows > 0
    assert plan.backoff_for_oom(1).fuse_shared_bank_phase_a_max_rows == (
        plan.fuse_shared_bank_phase_a_max_rows
    )
    assert plan.backoff_for_oom(2).fuse_shared_bank_phase_a_max_rows == 0


def test_deversioned_canonical_modules_model_version_and_compat_aliases(tmp_path: Path) -> None:
    """Verify Presto/model_version='9.0' canonical modules, compat aliases, and CLI #300."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import presto.inference.predictor as pred_mod
    import presto.inference.v9_unified as v9_mod
    import presto.models.config as cfg_mod
    import presto.models.ensemble as ens_mod
    import presto.models.presto as presto_mod
    import presto.models.presto_v8 as presto_v8_mod
    import presto.models.presto_v8_ensemble as ens_v8_mod
    import presto.models.v8_config as v8_cfg_mod
    import presto.scripts.runplz_presto_v6 as runner_v6
    import presto.scripts.train_presto as runner_canon
    import presto.training.checkpoints as ckpt_mod
    import presto.training.runner_checkpoints as ckpt_v6_mod
    import presto.training.step as step_mod
    import presto.training.v8_step as step_v8_mod
    from presto.cli.main import main as cli_main

    # Single module identity across canonical and legacy compat paths
    assert presto_v8_mod is presto_mod
    assert v8_cfg_mod is cfg_mod
    assert ens_v8_mod is ens_mod
    assert step_v8_mod is step_mod
    assert ckpt_v6_mod is ckpt_mod
    assert runner_v6 is runner_canon
    assert v9_mod is pred_mod

    assert presto_mod.Presto is presto_mod.PrestoV8
    assert ens_mod.PrestoEnsemble is ens_mod.PrestoV8Ensemble
    assert pred_mod.PrestoPredictor is pred_mod.PrestoV9Unified
    assert step_mod.train_step is step_mod.train_step_v8

    # Explicit model_version on PrestoConfig + checkpoint metadata + legacy fingerprint compat
    cfg = _tiny_cfg()
    assert cfg.model_version == "9.0"
    cfg_d = cfg.to_dict()
    assert cfg_d["model_version"] == "9.0"
    assert PrestoConfig.from_dict({k: v for k, v in cfg_d.items() if k != "model_version"}) == cfg

    m = presto_mod.Presto(cfg)
    opt = build_v8_optimizer(m, optimizer_type="adamw", lr=1e-3, fused_adamw=False)
    ckpt_p = tmp_path / "v9_meta.pt"
    legacy_mc = {k: v for k, v in cfg_d.items() if k != "model_version"}
    ckpt_mod.save_checkpoint(
        ckpt_p,
        step=10,
        run_id="r1",
        run_name="r1",
        size_preset="XS",
        model_config=cfg_d,
        model=m,
        optimizer=opt,
        famo=None,
        rng=random.Random(1),
        val_history=[],
        continuation_fingerprint={"run_id": "r1", "model_config": legacy_mc},
    )
    saved = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert saved["model_version"] == "9.0"
    assert saved["checkpoint_schema_version"] == ckpt_mod.CHECKPOINT_SCHEMA_VERSION

    # Resuming a legacy fingerprint without model_version succeeds against active '9.0'
    m2 = presto_mod.Presto(cfg)
    opt2 = build_v8_optimizer(m2, optimizer_type="adamw", lr=1e-3, fused_adamw=False)
    st, _, _ = ckpt_mod.restore_checkpoint(
        ckpt_p,
        model=m2,
        optimizer=opt2,
        famo=None,
        rng=random.Random(2),
        device=torch.device("cpu"),
        expected_fingerprint={"run_id": "r1", "model_config": cfg_d},
    )
    assert st == 10
    # Actual model_version mismatch still fails loudly!
    with pytest.raises(ValueError, match="model_config"):
        ckpt_mod.restore_checkpoint(
            ckpt_p,
            model=m2,
            optimizer=None,
            famo=None,
            rng=None,
            device=torch.device("cpu"),
            expected_fingerprint={
                "run_id": "r1",
                "model_config": {**cfg_d, "model_version": "10.0"},
            },
        )

    # Issue #300 exact reproduction: patching runplz_presto_v6.run_presto_v6 intercepts CLI dispatch
    calls: list[dict[str, object]] = []
    fake = SimpleNamespace(remote=lambda **kw: calls.append(kw) or {})
    with patch.object(runner_v6, "run_presto_v6", fake):
        assert cli_main(["train", "--help"]) == 0
        assert cli_main(["train", "--steps", "7", "--hitlist-export-dir", "release"]) == 0
    assert [(c["steps"], c["hitlist_export_dir"]) for c in calls] == [(7, "release")]


def test_prefetched_snapshots_survive_update_retries():
    from threading import Event
    from presto.data.arrow_pool import StepPrefetcher
    from presto.training.runner_step import PreparedStep, StepSnapshot, run_with_backoff

    ready = Event()
    rng = random.Random(17)
    rows = _sample_obs() * 64

    def build(step: int):
        rng.random()
        aux = step % 2 == 1
        prepared = PreparedStep(
            step=step,
            rows=rows.copy(),
            snapshot=StepSnapshot(rng={"py": rng.getstate()}, samplers={"next": step + 1}),
            collated_batch=None,
            shared_bank_batch=None,
            allele_swap_groups=[],
            hard_groups=[],
            hard_mine_parents=[],
            hard_cache_parents=[],
            eff_k_hard=0,
            apc_contrast_rows=rows[:1] if aux else [],
            apc_cswap_collated=None,
            neg_focal_gamma=0.0,
            dia_dda_pairs=[],
            nested_sister_pairs=[],
            quant_allele_diff_pairs=[],
            indirect_ms_batch=None,
            indirect_assay_batch=None,
            fast_peptide_ms_rows=[],
            fast_peptide_ms_collated=None,
            aux_weight_mult=2.0 if aux else 0.0,
            fast_ms_raw_n=0,
            fast_ms_aug_added=0,
        )
        if step == 3:
            ready.set()
        return prepared

    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=0.25)
    plan = HardwareRuntimePlanner.plan_training(PrestoV8(_tiny_cfg()), device="cpu")
    reference = random.Random(17)
    with StepPrefetcher(range(1, 4), build, maxsize=2) as prefetcher:
        for step, prepared, _ in prefetcher:
            assert ready.wait(timeout=5)
            reference.random()
            calls = []

            def update(cap, execution, *, calls=calls, prepared=prepared):
                calls.append((cap, prepared.snapshot, prepared.rows))
                parameter.backward()
                if len(calls) == 1:
                    raise torch.OutOfMemoryError("out of memory")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                return {"aux": prepared.aux_weight_mult}

            result = run_with_backoff(
                update,
                step=step,
                batch_rows=len(rows),
                plan=plan,
                controller=AdaptiveMicrobatchController(initial_cap=128),
                optimizer=optimizer,
            )
            assert [c[0] for c in calls] == [128, 64]
            assert calls[0][1] is calls[1][1] and calls[0][2] is calls[1][2]
            assert calls[1][1].rng["py"] == reference.getstate()
            assert calls[1][1].samplers["next"] == step + 1
            assert result["aux"] == 2.0 * len(prepared.apc_contrast_rows)
            assert parameter.item() == 1 - step * 0.25


@pytest.mark.parametrize("error_type", ["commit", "floor"])
def test_no_retry_after_state_mutation_or_exhausting_memory_backoff(error_type):
    from unittest.mock import Mock
    from presto.training.runner_step import run_with_backoff
    from presto.training.step import IncompleteUpdate

    error = IncompleteUpdate if error_type == "commit" else torch.OutOfMemoryError
    update = Mock(side_effect=error("out of memory"))
    with pytest.raises(error, match="out of memory"):
        run_with_backoff(
            update,
            step=5,
            batch_rows=128,
            controller=AdaptiveMicrobatchController(
                initial_cap=128 if error_type == "commit" else 64
            ),
            plan=HardwareRuntimePlanner.plan_training(PrestoV8(_tiny_cfg()), device="cpu"),
            optimizer=Mock(),
        )
    update.assert_called_once()
