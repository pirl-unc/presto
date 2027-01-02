"""Regression tests for GitHub issues #316, #317, #318, #319, and #320."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.cli.main import main as cli_main
from presto.data.hitlist_v2_cache import (
    CACHE_SCHEMA_VERSION,
    compute_hitlist_v2_cache_key,
    publish_cached_v2_tables,
)
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    HitlistV2SharedContext,
    load_hitlist_v2_release,
)
from presto.models.config import PrestoConfig
from presto.models.ensemble import load_checkpoint_strict
from presto.models.presto import Presto
from presto.training.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointLookupError,
    VolumeUnavailableError,
    determine_pending_eval_step,
    fetch_volume_file_safe,
    init_modal_volume,
    resolve_auto_resume_checkpoint,
    restore_checkpoint,
    run_durable_evaluation_step,
    save_checkpoint,
    upsert_val_trajectory_record,
)
from presto.training.preflight import preflight_hitlist_v2_run
from presto.training.train_config import TrainConfig


def _write_verified_schema12_fixture(root: Path, tables: dict[str, pa.Table]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    for fname, tbl in tables.items():
        fp = root / fname
        pq.write_table(tbl, fp)
        files_meta[fname] = {
            "n_rows": int(tbl.num_rows),
            "size_bytes": int(fp.stat().st_size),
            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
        }
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "format": "hitlist-release-v2",
                "schema_version": 12,
                "release_version": "test-v20",
                "files": files_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def _write_policy_fixture(root: Path) -> Path:
    mhc_tbl = pa.table(
        {
            "mhc_id": pa.array([1, 2], type=pa.int64()),
            "allele": pa.array(["HLA-A*02:01", "HLA-DRB1*01:01"]),
            "mhc_class": pa.array(["I", "II"]),
            "species": pa.array(["human", "human"]),
            "groove1": pa.array(["ACDEFGHIKLMNPQRSTVWY" * 4, "ACDEFGHIKLMNPQRSTVWY" * 4]),
            "groove2": pa.array(["WYVTSRQPNMLKIHGFEDCA" * 4, "WYVTSRQPNMLKIHGFEDCA" * 4]),
        }
    )
    return _write_verified_schema12_fixture(
        root,
        {
            "mhc.parquet": mhc_tbl,
            "samples.parquet": pa.table(
                {
                    "sample_id": pa.array([1, 2, 3], type=pa.int64()),
                    "split": pa.array(["train", "train", "train"]),
                    "pmid": pa.array([40866359, 12345678, 99999999], type=pa.int64()),
                    "study_id": pa.array(["st_a", "st_b", "st_c"]),
                    "dataset_id": pa.array(["ds_normal", "iedb_curated_bands", "ds_lloq"]),
                    "mhc_ids": pa.array([[1], [1], [1]], type=pa.list_(pa.int64())),
                }
            ),
            "mhc_ms_peptides.parquet": pa.table(
                {
                    "obs_id": pa.array(["o1", "o2", "o3", "o4", "o5"]),
                    "sample_id": pa.array([1, 1, 2, 3, 3], type=pa.int64()),
                    "peptide": pa.array(
                        ["SIINFEKL", "GILGFVFTL", "NLVPMVATV", "KLGGALQAK", "GLCTLVAML"]
                    ),
                    "mhc_ids": pa.array([[1], [1], [1], [1], [1]], type=pa.list_(pa.int64())),
                    "detected": pa.array([True, True, True, True, False]),
                    "is_primary_precursor": pa.array([True, True, True, True, True]),
                    "eligibility_status": pa.array(["admitted"] * 5),
                    "intensity": pa.array([1000.0, 900.0, 800.0, 700.0, None], type=pa.float64()),
                    "intensity_unit": pa.array(["peak_area"] * 5),
                    "lod_value": pa.array([None, None, None, None, 10.0], type=pa.float64()),
                    "lod_basis": pa.array(["", "", "", "", "reported_lloq"]),
                }
            ),
            "pmhc_assays.parquet": pa.table(
                {
                    "obs_id": pa.array(["p1", "p2"]),
                    "sample_id": pa.array([1, 2], type=pa.int64()),
                    "peptide": pa.array(["SIINFEKL", "NLVPMVATV"]),
                    "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int64())),
                    "endpoint": pa.array(["ic50", "ic50"]),
                    "value": pa.array([50.0, 200.0]),
                    "unit": pa.array(["nM", "nM"]),
                    "qualifier": pa.array(["=", "="]),
                }
            ),
        },
    )


# =============================================================================
# Issue #316: Shared loader context cross-release cache isolation
# =============================================================================


def _write_release_b_sliced(root: Path, release_a: Path) -> Path:
    import pyarrow.parquet as pq

    tables: dict[str, pa.Table] = {}
    fnames = ("mhc.parquet", "samples.parquet", "mhc_ms_peptides.parquet", "pmhc_assays.parquet")
    for fname in fnames:
        tbl = pq.read_table(release_a / fname)
        if fname == "mhc_ms_peptides.parquet":
            tbl = tbl.slice(0, 1)
        tables[fname] = tbl
    return _write_verified_schema12_fixture(root, tables)


def test_issue_316_shared_context_cannot_contaminate_cache_across_releases(
    tmp_path: Path,
) -> None:
    rel_a = _write_policy_fixture(tmp_path / "rel_a")
    rel_b = _write_release_b_sliced(tmp_path / "rel_b", rel_a)
    cache_dir = tmp_path / "cache"
    pol = HitlistV2LoadPolicy(splits=("train",), verify_integrity=False)

    # 1. A uncached -> 11 rows (manifest mhc_ms_peptides = 5)
    exp_a = load_hitlist_v2_release(rel_a, policy=pol)
    assert exp_a.total_loaded_rows == 11
    assert exp_a.manifest["files"]["mhc_ms_peptides.parquet"]["n_rows"] == 5

    # 2. B uncached -> 4 rows (manifest mhc_ms_peptides = 1)
    exp_b_uncached = load_hitlist_v2_release(rel_b, policy=pol)
    assert exp_b_uncached.total_loaded_rows == 4
    assert exp_b_uncached.manifest["files"]["mhc_ms_peptides.parquet"]["n_rows"] == 1

    # 3. B with shared_ctx opened on A MUST fail BEFORE reading or writing cache
    ctx_a = HitlistV2SharedContext.open(rel_a)
    try:
        with pytest.raises(ValueError, match="release mismatch"):
            load_hitlist_v2_release(rel_b, policy=pol, shared_ctx=ctx_a, cache_dir=cache_dir)
        assert not cache_dir.exists() or list(cache_dir.iterdir()) == []

        # Equivalent paths to the same release (symlink / relative '..') remain allowed
        symlink_a = tmp_path / "rel_a_link"
        symlink_a.symlink_to(rel_a)
        exp_a_link = load_hitlist_v2_release(
            symlink_a, policy=pol, shared_ctx=ctx_a, cache_dir=cache_dir
        )
        assert exp_a_link.total_loaded_rows == 11
        assert exp_a_link.export_dir == rel_a.resolve()
        rel_a_dotdot = rel_a / ".." / rel_a.name
        exp_a_dotdot = load_hitlist_v2_release(
            rel_a_dotdot, policy=pol, shared_ctx=ctx_a, cache_dir=cache_dir
        )
        assert exp_a_dotdot.total_loaded_rows == 11
        assert exp_a_dotdot.normalization_receipt.get("disk_cache_hit") is True
    finally:
        ctx_a.close()

    # 4. B without shared_ctx returns 4 rows on BOTH cold and warm cache reads
    exp_b_cold = load_hitlist_v2_release(rel_b, policy=pol, cache_dir=cache_dir)
    assert exp_b_cold.total_loaded_rows == 4
    assert exp_b_cold.normalization_receipt.get("disk_cache_hit") is False

    exp_b_warm = load_hitlist_v2_release(rel_b, policy=pol, cache_dir=cache_dir)
    assert exp_b_warm.total_loaded_rows == 4
    assert exp_b_warm.normalization_receipt.get("disk_cache_hit") is True


def test_issue_316_shared_context_rejects_modified_manifest_and_stale_cache(
    tmp_path: Path,
) -> None:
    rel_a = _write_policy_fixture(tmp_path / "rel_a")
    cache_dir = tmp_path / "cache"
    pol = HitlistV2LoadPolicy(splits=("train",), verify_integrity=False)

    # Plant an unattributed cache entry (missing manifest_sha256) under B's key
    key_a = compute_hitlist_v2_cache_key(rel_a, pol)
    assert key_a is not None
    bad_entry = cache_dir / key_a
    bad_entry.mkdir(parents=True, exist_ok=True)
    (bad_entry / "_COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "cache_key": key_a,
                "test_accessed": False,
                "integrity_verified": False,
                "stream_names": [],
                "has_contrasts": False,
                "receipt": {},
            }
        ),
        encoding="utf-8",
    )
    # Missing manifest_sha256 must NOT be accepted as a cache hit
    fresh = load_hitlist_v2_release(rel_a, policy=pol, cache_dir=cache_dir)
    assert fresh.normalization_receipt.get("disk_cache_hit") is False
    assert fresh.total_loaded_rows == 11

    # #339: a rejected marker and a missing stream must each be repaired permanently.
    for damage in ("marker", "stream"):
        if damage == "stream":
            next(bad_entry.glob("stream__*.feather")).unlink()
            fresh = load_hitlist_v2_release(rel_a, policy=pol, cache_dir=cache_dir)
        assert fresh.normalization_receipt["disk_cache_written"] is True
        assert fresh.normalization_receipt["disk_cache_status"] == "written"
        warm = load_hitlist_v2_release(rel_a, policy=pol, cache_dir=cache_dir)
        assert warm.normalization_receipt["disk_cache_hit"] is True
        assert warm.normalization_receipt["disk_cache_written"] is False
        assert warm.total_loaded_rows == 11
        assert (
            warm.normalization_receipt["stream_row_counts"]
            == fresh.normalization_receipt["stream_row_counts"]
        )

    # Mutating manifest.json on disk after opening shared_ctx must be rejected
    ctx = HitlistV2SharedContext.open(rel_a)
    try:
        mpath = rel_a / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["release_version"] = "mutated-after-open"
        mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="manifest changed"):
            load_hitlist_v2_release(rel_a, policy=pol, shared_ctx=ctx, cache_dir=cache_dir)
    finally:
        ctx.close()


# =============================================================================
# Issue #317: Distinguish missing checkpoint from failed read during auto-resume
# =============================================================================


class _FakeModalNotFoundError(Exception):
    pass


_FakeModalNotFoundError.__name__ = "NotFoundError"


def test_issue_317_auto_resume_propagates_operational_failures_and_empty_files(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run_out"
    out_dir.mkdir()

    # Confirmed absence (FileNotFoundError or remote NotFoundError) -> clean fresh start
    for missing_exc in (FileNotFoundError("no last.pt"), _FakeModalNotFoundError("404")):
        eff, ckpt_p, did = resolve_auto_resume_checkpoint(
            out_dir=out_dir,
            vol_out_prefix="demo/run1",
            auto_resume=True,
            fetch_fn=mock.Mock(side_effect=missing_exc),
        )
        assert (eff, ckpt_p, did) == ("", None, False)

    # Operational failures MUST propagate with path and original cause
    for op_exc in (
        TimeoutError("simulated timeout"),
        PermissionError("denied"),
        RuntimeError("backend outage"),
    ):
        with pytest.raises(CheckpointLookupError, match=r"demo/run1/last\.pt") as exc_info:
            resolve_auto_resume_checkpoint(
                out_dir=out_dir,
                vol_out_prefix="demo/run1",
                auto_resume=True,
                fetch_fn=mock.Mock(side_effect=op_exc),
            )
        assert exc_info.value.__cause__ is op_exc

    # Empty downloaded file must NOT be treated as confirmed absence
    empty_file = tmp_path / "empty_last.pt"
    empty_file.write_bytes(b"")
    with pytest.raises(CheckpointLookupError, match="empty"):
        resolve_auto_resume_checkpoint(
            out_dir=out_dir,
            vol_out_prefix="demo/run1",
            auto_resume=True,
            fetch_fn=mock.Mock(return_value=empty_file),
        )

    # Unavailable configured volume raises VolumeUnavailableError -> CheckpointLookupError
    bad_modal = SimpleNamespace(
        Volume=SimpleNamespace(from_name=mock.Mock(side_effect=RuntimeError("modal down")))
    )
    with pytest.raises(VolumeUnavailableError, match="failed to initialize"):
        init_modal_volume("presto-checkpoints", required=True, import_fn=lambda _n: bad_modal)

    # Deliberate local-only run (modal absent, required=False) stays allowed
    assert (
        init_modal_volume(
            "presto-checkpoints",
            required=False,
            import_fn=mock.Mock(side_effect=ModuleNotFoundError("no modal")),
        )
        is None
    )

    # fetch_volume_file_safe rejects unavailable configured volume and 0-byte downloads
    with pytest.raises(VolumeUnavailableError, match="unavailable"):
        fetch_volume_file_safe(
            None,
            "presto-checkpoints",
            "demo/run1/last.pt",
            tmp_path / "stage",
            force_refresh=True,
            require_volume=True,
        )
    empty_vol = SimpleNamespace(read_file=lambda _rel: iter([b""]))
    with pytest.raises(CheckpointLookupError, match="empty"):
        fetch_volume_file_safe(
            empty_vol,
            "presto-checkpoints",
            "demo/run1/last.pt",
            tmp_path / "stage",
            force_refresh=True,
            require_volume=True,
        )

    # Failed recovery reaches neither step 1 nor a replacement upload
    step_calls: list[int] = []
    upload_calls: list[str] = []

    def _simulated_worker_boot() -> None:
        resolve_auto_resume_checkpoint(
            out_dir=out_dir,
            vol_out_prefix="demo/run1",
            auto_resume=True,
            fetch_fn=mock.Mock(side_effect=TimeoutError("transient")),
            require_remote_backend=True,
        )
        step_calls.append(1)
        upload_calls.append("demo/run1/last.pt")

    with pytest.raises(CheckpointLookupError):
        _simulated_worker_boot()
    assert step_calls == []
    assert upload_calls == []


# =============================================================================
# Issue #318: Resume unfinished evaluation before reporting completion
# =============================================================================


def _tiny_model_and_opt() -> tuple[Presto, torch.optim.AdamW]:
    cfg = PrestoConfig.from_flat(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    model = Presto(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return model, opt


def test_issue_318_recover_interrupted_eval_both_windows_and_no_stale_final(
    tmp_path: Path,
) -> None:
    model, opt = _tiny_model_and_opt()
    ckpt_p = tmp_path / "last.pt"
    val_p = tmp_path / "val_trajectory.jsonl"
    run_id = "run_318"
    step5_rec = {"step": 5, "run_id": run_id, "score": 0.50}
    upsert_val_trajectory_record(val_p, step5_rec, run_id=run_id)

    # Window A: crash AFTER pre-evaluation save at step 10 (step limit), BEFORE JSONL write
    save_checkpoint(
        ckpt_p,
        step=10,
        run_id=run_id,
        run_name="test",
        size_preset="XS",
        model_config=model.config.to_dict(),
        model=model,
        optimizer=opt,
        famo=None,
        rng=random.Random(1),
        val_history=[step5_rec],
        pending_eval_step=10,
        pending_eval_id="attempt-318",
    )

    m_res, opt_res = _tiny_model_and_opt()
    meta: dict[str, object] = {}
    start_step, val_hist, _ = restore_checkpoint(
        ckpt_p,
        model=m_res,
        optimizer=opt_res,
        famo=None,
        rng=random.Random(2),
        device=torch.device("cpu"),
        ckpt_meta_out=meta,
    )
    assert meta["pending_eval_id"] == "attempt-318"
    assert start_step == 10
    pending = determine_pending_eval_step(
        start_step,
        val_hist,
        pending_eval_step=meta["pending_eval_step"],  # type: ignore[arg-type]
        has_explicit_marker=bool(meta["has_pending_eval_marker"]),
        eval_every_steps=5,
        total_steps=10,
    )
    assert pending == 10

    eval_calls: list[int] = []
    opt_steps: list[int] = []
    save_markers: list[int | None] = []

    def _save_fn(st: int, pend: int | None, _inc_val: bool) -> None:
        save_markers.append(pend)
        save_checkpoint(
            ckpt_p,
            step=st,
            run_id=run_id,
            run_name="test",
            size_preset="XS",
            model_config=m_res.config.to_dict(),
            model=m_res,
            optimizer=opt_res,
            famo=None,
            rng=random.Random(3),
            val_history=val_hist,
            pending_eval_step=pend,
        )

    def _fake_eval(st: int) -> dict[str, object]:
        eval_calls.append(st)
        return {"step": st, "score": 0.99}

    run_durable_evaluation_step(
        step=pending,
        run_id=run_id,
        val_history=val_hist,
        val_path=val_p,
        save_checkpoint_fn=_save_fn,
        evaluate_fn=_fake_eval,
        already_saved_pending=True,
        evaluation_id=meta["pending_eval_id"],
    )
    for step_idx in range(start_step + 1, 10 + 1):
        opt_steps.append(step_idx)

    assert eval_calls == [10]
    assert opt_steps == []
    assert save_markers == [None]
    assert val_hist[-1]["step"] == 10 and val_hist[-1]["score"] == 0.99
    lines = [json.loads(ln) for ln in val_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["step"] for r in lines] == [5, 10]

    # Completed checkpoint must NOT trigger another evaluation on subsequent resume
    meta_done: dict[str, object] = {}
    st_done, vh_done, _ = restore_checkpoint(
        ckpt_p,
        model=m_res,
        optimizer=opt_res,
        famo=None,
        rng=random.Random(4),
        device=torch.device("cpu"),
        ckpt_meta_out=meta_done,
    )
    assert (
        determine_pending_eval_step(
            st_done,
            vh_done,
            pending_eval_step=meta_done["pending_eval_step"],  # type: ignore[arg-type]
            has_explicit_marker=bool(meta_done["has_pending_eval_marker"]),
            eval_every_steps=5,
            total_steps=10,
        )
        is None
    )

    # Window B: crash AFTER writing step-10 JSONL, BEFORE second checkpoint save
    ckpt_b = tmp_path / "last_window_b.pt"
    save_checkpoint(
        ckpt_b,
        step=10,
        run_id=run_id,
        run_name="test",
        size_preset="XS",
        model_config=m_res.config.to_dict(),
        model=m_res,
        optimizer=opt_res,
        famo=None,
        rng=random.Random(5),
        val_history=[step5_rec],
        pending_eval_step=10,
        pending_eval_id="attempt-318",
    )
    val_hist_b = [dict(step5_rec)]
    eval_calls_b: list[int] = []
    run_durable_evaluation_step(
        step=10,
        run_id=run_id,
        val_history=val_hist_b,
        val_path=val_p,
        save_checkpoint_fn=_save_fn,
        evaluate_fn=lambda st: eval_calls_b.append(st) or {"step": st, "score": 0.11},
        already_saved_pending=True,
        evaluation_id=meta["pending_eval_id"],
    )
    # Recovered persisted step-10 result cleanly without duplicating JSONL or re-evaluating
    assert eval_calls_b == []
    assert val_hist_b[-1]["step"] == 10 and val_hist_b[-1]["score"] == 0.99
    lines_b = [
        json.loads(ln) for ln in val_p.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert [r["step"] for r in lines_b] == [5, 10]

    # Ordinary periodic save (step 100, eval_every_steps=500) -> no pending eval
    assert (
        determine_pending_eval_step(
            100,
            [],
            pending_eval_step=None,
            has_explicit_marker=True,
            eval_every_steps=500,
            total_steps=1000,
        )
        is None
    )
    # Legacy checkpoint without pending_eval_step key at step limit missing step-10 record
    assert (
        determine_pending_eval_step(
            10,
            [step5_rec],
            pending_eval_step=None,
            has_explicit_marker=False,
            eval_every_steps=5,
            total_steps=10,
        )
        == 10
    )
    # Legacy periodic save off eval boundary -> no pending eval
    assert (
        determine_pending_eval_step(
            7,
            [step5_rec],
            pending_eval_step=None,
            has_explicit_marker=False,
            eval_every_steps=5,
            total_steps=10,
        )
        is None
    )


# =============================================================================
# Issue #319: Reject invalid training requests before local or remote dispatch
# =============================================================================


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--local-data-dir", "staged"],
        ["--hitlist-export-dir", "release", "--eval-every-steps", "0"],
        ["--hitlist-export-dir", "release", "--eval-every-steps", "-5"],
        ["--hitlist-export-dir", "release", "--resume-from", "full", "--warm-start-from", "w"],
        ["--hitlist-export-dir", "release", "--steps", "0"],
        ["--hitlist-export-dir", "release", "--batch-size", "0"],
    ],
)
def test_issue_319_cli_rejects_invalid_requests_before_dispatch(
    bad_args: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[dict[str, object]] = []
    fake_runner = SimpleNamespace(
        remote=lambda **kw: calls.append(kw) or {},
        local=lambda **kw: calls.append(kw) or {},
    )
    with (
        mock.patch("presto.scripts.train_presto.run_presto", fake_runner),
        mock.patch("presto.scripts.train_presto.run_presto_v6", fake_runner),
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_main(["train", "--backend", "remote", *bad_args])
        assert exc_info.value.code != 0
        assert calls == []
    err = capsys.readouterr().err
    assert err.strip() != ""


def test_issue_319_valid_local_root_and_remote_dispatch_and_preflight_parity() -> None:
    # Incomplete TrainConfig construction remains allowed for programmatic use
    cfg_empty = TrainConfig.preset("M")
    assert cfg_empty.run.hitlist_export_dir == ""
    with pytest.raises(ValueError, match="--hitlist-export-dir"):
        cfg_empty.validate_for_launch()

    # Preflight and direct worker boundary share the same launch validation
    cfg_bad_eval = TrainConfig.preset("M", hitlist_export_dir="release", eval_every_steps=0)
    with pytest.raises(ValueError, match="eval-every-steps"):
        preflight_hitlist_v2_run(cfg_bad_eval)
    from presto.scripts.train_presto import run_presto

    worker_fn = getattr(run_presto, "local", run_presto)
    with pytest.raises(ValueError, match="eval-every-steps"):
        worker_fn(hitlist_export_dir="release", eval_every_steps=0)
    with pytest.raises(ValueError, match="resume-from"):
        worker_fn(
            hitlist_export_dir="release",
            resume_from="full.pt",
            warm_start_from="weights.pt",
        )

    # Valid local-root + relative release AND remote-only release dispatch cleanly
    calls: list[dict[str, object]] = []
    fake_runner = SimpleNamespace(remote=lambda **kw: calls.append(kw) or {"ok": True})
    with (
        mock.patch("presto.scripts.train_presto.run_presto", fake_runner),
        mock.patch("presto.scripts.train_presto.run_presto_v6", fake_runner),
    ):
        rc1 = cli_main(
            [
                "train",
                "--backend",
                "remote",
                "--local-data-dir",
                "staged",
                "--hitlist-export-dir",
                "release",
                "--steps",
                "7",
            ]
        )
        rc2 = cli_main(
            [
                "train",
                "--backend",
                "remote",
                "--hitlist-export-dir",
                "remote_only_release",
                "--steps",
                "9",
            ]
        )
    assert rc1 == 0 and rc2 == 0
    assert [(c["local_data_dir"], c["hitlist_export_dir"], c["steps"]) for c in calls] == [
        ("staged", "release", 7),
        ("", "remote_only_release", 9),
    ]


# =============================================================================
# Issue #320: Enforce schema versions & strict section validation on configs/ckpts
# =============================================================================


def test_issue_320_config_readers_enforce_schema_and_section_types() -> None:
    # Current round trips succeed cleanly
    tc = TrainConfig.preset("M", steps=42, hitlist_export_dir="v20")
    tc_rt = TrainConfig.from_dict(tc.to_dict())
    assert tc_rt == tc
    mc_rt = PrestoConfig.from_dict(tc.model.to_dict())
    assert mc_rt == tc.model

    # Malformed section type
    with pytest.raises(TypeError, match="run"):
        TrainConfig.from_dict({"run": "oops"})
    # Unknown field reports dotted path
    with pytest.raises(ValueError, match=r"run\.stepps"):
        TrainConfig.from_dict({"run": {"stepps": 5}})
    # Unknown nested model stage field reports full dotted path
    with pytest.raises(ValueError, match=r"backbone\.d_modle"):
        TrainConfig.from_dict({"model": {"schema_version": 2, "backbone": {"d_modle": 64}}})
    # Unknown future TrainConfig schema_version
    with pytest.raises(ValueError, match="999"):
        TrainConfig.from_dict({"schema_version": 999, "optimizer": {"lr": 0.2}})
    # Unknown future PrestoConfig schema_version
    with pytest.raises(ValueError, match="999"):
        PrestoConfig.from_dict({"schema_version": 999, "backbone": {"d_model": 64}})
    # Legacy unversioned flat PrestoConfig dict stays isolated and functional
    legacy_mc = PrestoConfig.from_dict(
        {"d_model": 32, "n_layers": 1, "dedicated_ms_encoder": True, "q0_arch": "legacy_ignored"}
    )
    assert legacy_mc.backbone.d_model == 32
    assert legacy_mc.mass_spec.encoder_mode == "dedicated"
    assert legacy_mc.backbone.pos_encoding == "sinusoidal"


def test_issue_320_checkpoint_readers_reject_unsupported_schema_before_mutation(
    tmp_path: Path,
) -> None:
    m1, opt1 = _tiny_model_and_opt()
    ckpt_p = tmp_path / "ckpt.pt"
    fp = {"run_id": "r320", "model_config": m1.config.to_dict()}
    save_checkpoint(
        ckpt_p,
        step=10,
        run_id="r320",
        run_name="t",
        size_preset="XS",
        model_config=m1.config.to_dict(),
        model=m1,
        optimizer=opt1,
        famo=None,
        rng=random.Random(10),
        val_history=[],
        continuation_fingerprint=fp,
    )

    # Bump checkpoint_schema_version to unsupported 999 -> rejected BEFORE mutating state
    payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    assert payload["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
    payload["checkpoint_schema_version"] = 999
    bad_p = tmp_path / "ckpt_v999.pt"
    torch.save(payload, bad_p)

    m2, opt2 = _tiny_model_and_opt()
    with torch.no_grad():
        for p in m2.parameters():
            p.fill_(0.1234)
    before_weights = {k: v.detach().clone() for k, v in m2.state_dict().items()}
    rng2 = random.Random(77)
    before_rng = rng2.getstate()

    with pytest.raises(ValueError, match="checkpoint_schema_version=999"):
        restore_checkpoint(
            bad_p,
            model=m2,
            optimizer=opt2,
            famo=None,
            rng=rng2,
            device=torch.device("cpu"),
            expected_fingerprint=fp,
        )
    # Zero state mutation!
    for k, v in m2.state_dict().items():
        assert torch.equal(v, before_weights[k])
    assert rng2.getstate() == before_rng

    # Inference loader rejects unsupported checkpoint_schema_version too
    with pytest.raises(ValueError, match="checkpoint_schema_version=999"):
        load_checkpoint_strict(bad_p, device=torch.device("cpu"))

    # Unversioned legacy v1 checkpoint (no checkpoint_schema_version key) stays supported
    payload_v1 = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    payload_v1.pop("checkpoint_schema_version", None)
    v1_p = tmp_path / "ckpt_v1_legacy.pt"
    torch.save(payload_v1, v1_p)
    st, _, _ = restore_checkpoint(
        v1_p,
        model=m2,
        optimizer=opt2,
        famo=None,
        rng=rng2,
        device=torch.device("cpu"),
        expected_fingerprint=fp,
    )
    assert st == 10
    loaded_m, _ = load_checkpoint_strict(v1_p, device=torch.device("cpu"))
    assert loaded_m.config.model_version == "9.0"


@pytest.mark.parametrize("valid_winner", [True, False])
def test_cache_publication_verifies_concurrent_winner(tmp_path: Path, valid_winner: bool) -> None:
    import os

    entry = tmp_path / "key"
    rename = os.replace

    def concurrent_writer(src: Path, dst: Path) -> None:
        assert dst == entry
        rename(src, dst)
        if not valid_winner:
            (entry / "stream__s.feather").unlink()
        raise FileExistsError("lost publication race")

    def publish() -> str:
        return publish_cached_v2_tables(
            tmp_path, "key", {"s": pa.table({"a": [1]})}, None, {}, manifest_sha256="digest"
        )

    with mock.patch("presto.data.hitlist_v2_cache.os.replace", side_effect=concurrent_writer):
        assert publish() == ("reused" if valid_winner else "failed")
    assert publish() == ("reused" if valid_winner else "written")
    assert publish() == "reused"
    assert not list(tmp_path.glob(".tmp_*"))


def test_cache_failed_integrity_upgrade_preserves_original_entry(tmp_path: Path) -> None:
    import os
    from presto.data.hitlist_v2_cache import try_load_cached_v2_tables

    data = {"s": pa.table({"row": [1]})}
    assert publish_cached_v2_tables(tmp_path, "key", data, None, {}) == "written"
    rename = os.replace

    def fail_publication(src: Path, dst: Path) -> None:
        if src.name.startswith(".tmp_") and not src.name.endswith(".stale"):
            raise OSError("publication failed")
        rename(src, dst)

    with mock.patch("presto.data.hitlist_v2_cache.os.replace", side_effect=fail_publication):
        status = publish_cached_v2_tables(tmp_path, "key", data, None, {}, integrity_verified=True)
    assert status == "failed"
    assert try_load_cached_v2_tables(tmp_path, "key", require_integrity_verified=True) is None
    assert try_load_cached_v2_tables(tmp_path, "key") is not None
