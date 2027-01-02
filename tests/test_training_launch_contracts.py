"""Regression checks for continuation, training configuration and CLI overrides."""

from copy import deepcopy
from pathlib import Path
import random
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from presto.scripts import train_presto as runner
from presto.scripts.wheel_smoke import guard_worker_dispatch
from presto.training.checkpoints import (
    build_continuation_fingerprint,
    resolve_run_identity,
    restore_checkpoint,
    save_checkpoint,
)
from presto.training.train_config import TrainConfig
from presto.training.runner_hooks import on_checkpoint_saved
from presto.training.wave_base_args import WAVE_V9_BASE_ARGS, _apply_overrides, apply_flag_overrides


def _fingerprint(**overrides: Any) -> dict[str, Any]:
    cfg = TrainConfig.preset("M", hitlist_export_dir="release", **overrides)
    args = cfg.to_runner_kwargs()
    dims = {k: args[k] for k in ("d_model", "n_layers", "n_heads", "d_ff", "d_ctx")}
    run_id = resolve_run_identity(
        cfg.run.run_name,
        cfg.run.size_preset,
        dims,
        cfg.run.seed,
        extra_config=runner.build_run_id_extra_config(args),
    )
    return build_continuation_fingerprint(
        run_id=run_id,
        manifest_sha256="data",
        embargo_sha256="protection",
        model_config=cfg.model.to_dict(),
        train_config=cfg.to_dict(),
    )


@pytest.mark.parametrize("override", ["none", "canonical", "legacy", "both"])
def test_worker_and_save_dispatch_once_with_legacy_precedence(override, monkeypatch, tmp_path):
    assert runner.run_presto_v6 is runner.run_presto
    assert runner.save_v6_checkpoint is runner.save_checkpoint
    for current, legacy, original, is_launch in (
        ("run_presto", "run_presto_v6", "_CANONICAL_RUN_PRESTO", True),
        ("save_checkpoint", "save_v6_checkpoint", "_CANONICAL_SAVE_CHECKPOINT", False),
    ):
        default, new, old = Mock(), Mock(), Mock()
        monkeypatch.setattr(runner, original, default)
        monkeypatch.setattr(runner, current, new if override in {"canonical", "both"} else default)
        monkeypatch.setattr(runner, legacy, old if override in {"legacy", "both"} else default)
        expected = {"none": default, "canonical": new, "legacy": old, "both": old}[override]
        if is_launch:
            runner.dispatch_training({"steps": 6}, backend="local")
            expected.local.assert_called_once_with(steps=6)
            explicit = Mock()
            runner.dispatch_training({"steps": 7}, backend="remote", worker=explicit)
            explicit.remote.assert_called_once_with(steps=7)
        else:
            path = tmp_path / "last.pt"
            runner._write_runner_checkpoint(path, step=8)
            expected.assert_called_once_with(path, step=8)
        assert sum(len(fn.mock_calls) for fn in (default, new, old)) == 1


def test_checkpoint_listener_only_sees_successful_commits(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    path = tmp_path / "last.pt"
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    observed = []

    def record(saved: Path, step: int):
        assert torch.load(saved, weights_only=False)["step"] == step
        observed.append((saved, step))

    def write(step):
        runner._write_runner_checkpoint(
            path,
            step=step,
            model=model,
            optimizer=optimizer,
            run_id="unit",
            run_name="unit",
            size_preset="M",
            model_config={},
            famo=None,
            rng=random.Random(42),
            val_history=[],
        )

    with on_checkpoint_saved(record):
        write(1)
        with (
            patch("torch.save", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            write(2)
    write(3)
    assert observed == [(path, 1)]


def test_full_resume_requires_same_schedule_before_mutating_state(tmp_path: Path) -> None:
    fp = _fingerprint(steps=1000)
    assert fp == _fingerprint(steps=1000, resume_from="last.pt", auto_resume=True)
    extended = _fingerprint(steps=1500)
    assert extended["run_id"] != fp["run_id"]
    source = torch.nn.Linear(2, 1)
    path = tmp_path / "last.pt"
    target = torch.nn.Linear(2, 1)
    rng = random.Random(123)

    def save(fingerprint: dict[str, Any]) -> None:
        save_checkpoint(
            path,
            model=source,
            step=25,
            run_id=fp["run_id"],
            run_name="presto_v9",
            size_preset="M",
            model_config=fp["model_config"],
            optimizer=torch.optim.AdamW(source.parameters()),
            famo=None,
            rng=random.Random(21),
            val_history=[],
            continuation_fingerprint=fingerprint,
        )

    def restore(expected: dict[str, Any]) -> int:
        return restore_checkpoint(
            path,
            model=target,
            optimizer=None,
            famo=None,
            rng=rng,
            device="cpu",
            expected_fingerprint=expected,
        )[0]

    save(fp)
    before = rng.getstate()
    with patch.object(target, "load_state_dict", wraps=target.load_state_dict) as load:
        with pytest.raises(ValueError, match="--steps.*1000.*1500.*--warm-start-from"):
            restore(extended)
        with pytest.raises(ValueError, match="does not match"):
            restore(_fingerprint(lr=0.002))
        load.assert_not_called()
    assert rng.getstate() == before
    assert restore(fp) == 25
    assert torch.equal(target.weight, source.weight)
    legacy = deepcopy(fp)
    del legacy["train_config"]["run"]["steps"]
    save(legacy)
    assert restore(fp) == 25
    with pytest.raises(ValueError, match="original run ID"):
        restore(extended)


@pytest.mark.parametrize(
    ("section", "name", "value"),
    [
        ("run", "auto_resume", "false"),
        ("run", "auto_resume", 1),
        ("run", "steps", True),
        ("run", "steps", 1.5),
        ("run", "steps", "7"),
        ("run", "hitlist_export_dir", None),
        ("run", "size_preset", False),
        ("sampling", "aux_every_k_steps", 2.0),
        ("losses", "split_affinity_by_class", "True"),
        ("optimizer", "lr", False),
        ("optimizer", "lr", "0.01"),
    ],
)
def test_scalar_types_fail_before_dispatch(section: str, name: str, value: Any) -> None:
    with pytest.raises(TypeError, match=rf"{section}\.{name}"):
        TrainConfig.from_dict({"schema_version": 2, section: {name: value}})
    entry = getattr(runner.main, "fn", getattr(runner.main, "__wrapped__", runner.main))
    worker = Mock()
    with patch.object(runner, "run_presto", worker), pytest.raises(TypeError, match=name):
        entry(**{"hitlist_export_dir": "release", name: value})
    assert worker.mock_calls == []


def test_scalar_types_roundtrip_and_model_validation() -> None:
    with pytest.raises(TypeError, match="use_qk_norm"):
        TrainConfig.from_dict({"model": {"backbone": {"use_qk_norm": "false"}}})
    with pytest.raises(TypeError, match="d_model"):
        TrainConfig.from_runner_kwargs({"d_model": False})
    with pytest.raises(ValueError, match="finite"):
        TrainConfig.from_runner_kwargs({"lr": float("nan")})
    cfg = TrainConfig.from_runner_kwargs(
        {"auto_resume": False, "steps": 7, "lr": 1, "dropout": 0, "bilinear_lr_mult": None}
    )
    assert type(cfg.optimizer.lr) is float
    assert type(cfg.optimizer.bilinear_lr_mult) is float
    assert type(cfg.model.dropout) is float
    for copy in (
        TrainConfig.from_dict(cfg.to_dict()),
        TrainConfig.from_cli_args(cfg.to_cli_args(include_defaults=True)),
        TrainConfig.from_runner_kwargs(cfg.to_runner_kwargs()),
    ):
        assert copy == cfg
        assert {k: type(v) for k, v in copy.to_runner_kwargs().items()} == {
            k: type(v) for k, v in cfg.to_runner_kwargs().items()
        }


@pytest.mark.parametrize(
    "overrides",
    [
        ["--no-auto-resume", "--auto-resume"],
        ["--auto-resume", "--no-auto-resume"],
        ["--steps=5", "--steps", "12"],
        ["--steps", "12", "--steps=5"],
    ],
)
def test_override_precedence_matches_cli(overrides: list[str]) -> None:
    base = WAVE_V9_BASE_ARGS.copy()
    merged = apply_flag_overrides(base, overrides, [])
    assert base == WAVE_V9_BASE_ARGS
    assert TrainConfig.from_cli_args(merged) == TrainConfig.from_cli_args(base + overrides)


def test_remove_base_options_by_destination_then_apply_overrides() -> None:
    base = ["--auto-resume", "--steps=5", "--no-auto-resume", "--steps", "7", "--seed", "23"]
    assert _apply_overrides(base, ["--steps=9"], ["--no-auto-resume", "--steps"]) == [
        "--seed",
        "23",
        "--steps=9",
    ]
    assert _apply_overrides(base, [], ["--auto-resume"]) == [
        "--steps=5",
        "--steps",
        "7",
        "--seed",
        "23",
    ]


@pytest.mark.parametrize("alias", ["run_presto", "run_presto_v6"])
@pytest.mark.parametrize("method", ["direct", "local", "remote"])
def test_offline_guard_catches_every_worker_call(alias: str, method: str) -> None:
    def dispatch() -> None:
        with guard_worker_dispatch():
            worker = getattr(runner, alias)
            fn = worker if method == "direct" else getattr(worker, method)
            fn(steps=7)

    with pytest.raises(AssertionError, match="Unexpected training dispatch"):
        dispatch()


def test_offline_guard_records_a_swallowed_call() -> None:
    with pytest.raises(AssertionError, match="call.remote"), guard_worker_dispatch():
        with pytest.raises(AssertionError, match="Unexpected training dispatch"):
            runner.run_presto.remote(steps=7)
