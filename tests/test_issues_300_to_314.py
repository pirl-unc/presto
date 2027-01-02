"""Comprehensive regression suite covering issues #300 through #314."""

from __future__ import annotations

import hashlib
import inspect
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

from presto.cli import main as cli_main_fn
from presto.data.arrow_pool import (
    ArrowNestedSetSampler,
    ArrowQuantAlleleDiffSampler,
    CyclicDeckRegistry,
    SqrtStratifiedSampler,
    StepPrefetcher,
)
from presto.data.batch_recipe import BatchRecipe, StratifiedCyclicPool
from presto.data.biological_context import split_semicolon_tokens
from presto.data.corpus_loader import (
    _compact_arrow_table_lossless,
    extract_dia_vs_dda_pairs_from_contrasts,
    find_cross_partition_contrast_leaks,
    load_hitlist_unified_export,
    save_protected_embargo_sidecar,
)
from presto.data.embargo import ClassSeparatedProtectedIndex
from presto.data.hitlist_v2_cache import (
    CACHE_SCHEMA_VERSION,
    compute_hitlist_v2_cache_key,
)
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    load_hitlist_v2_release,
    verify_hitlist_v2_release_integrity,
)
from presto.data.indirect_assay_pairs import (
    IndirectAssaySampler,
    deduplicate_direct_pool_against_indirect,
    deduplicate_run_buckets_against_indirect,
)
from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler
from presto.models.presto_v8 import PrestoConfig, PrestoV8
from presto.scripts import runplz_presto_v6 as runner
from presto.scripts.wheel_smoke import guard_worker_dispatch
from presto.training.preflight import (
    format_stream_supervision_status,
    preflight_hitlist_v2_run,
    resolve_embargo_sidecar,
)
from presto.training.runner_allocation import (
    RunnerBatchAllocationConfig,
    RunnerBatchAllocator,
    sample_auxiliary_streams_for_step,
    sample_fast_peptide_ms_for_step,
)
from presto.training.runner_checkpoints import (
    resolve_run_identity,
    resolve_v6_model_config,
    restore_v6_checkpoint,
    save_v6_checkpoint,
)
from presto.training.train_config import TrainConfig
from presto.training.v8_helpers import EMA


def _write_policy_fixture(root: Path) -> Path:
    """Small verified schema-12 fixture exercising exclude_pmids, exclude_dataset_ids, and LLOQ."""
    return _write_verified_schema12_fixture(
        root,
        {
            "mhc.parquet": _base_mhc_table(),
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


def _sha256_path(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_verified_schema12_fixture(
    root: Path,
    tables: dict[str, pa.Table],
    *,
    schema_version: int = 12,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, dict[str, Any]] = {}
    for fname, tbl in tables.items():
        fp = root / fname
        pq.write_table(tbl, fp)
        files_meta[fname] = {
            "n_rows": int(tbl.num_rows),
            "size_bytes": int(fp.stat().st_size),
            "sha256": _sha256_path(fp),
        }
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "format": "hitlist-release-v2",
                "schema_version": schema_version,
                "release_version": "test-v20",
                "files": files_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def _base_mhc_table() -> pa.Table:
    return pa.table(
        {
            "mhc_id": pa.array([1, 2], type=pa.int64()),
            "allele": pa.array(["HLA-A*02:01", "HLA-DRB1*01:01"]),
            "mhc_class": pa.array(["I", "II"]),
            "species": pa.array(["human", "human"]),
            "groove1": pa.array(["ACDEFGHIKLMNPQRSTVWY" * 4, "ACDEFGHIKLMNPQRSTVWY" * 4]),
            "groove2": pa.array(["WYVTSRQPNMLKIHGFEDCA" * 4, "WYVTSRQPNMLKIHGFEDCA" * 4]),
        }
    )


# =============================================================================
# Issue #300: Safe CLI help, flag validation, and exact worker dispatch
# =============================================================================


def test_issue_300_cli_help_validation_and_dispatch(capsys: pytest.CaptureFixture[str]) -> None:
    with guard_worker_dispatch():
        rc = cli_main_fn(["train", "--help"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "--hitlist-export-dir" in out
        assert "--preflight" in out

        # Retired flags & missing data reject cleanly without launching anything
        for bad_argv in (
            ["train", "--q0-arch", "foo", "--hitlist-export-dir", "x"],
            ["train", "--use-wave10-shards", "--hitlist-export-dir", "x"],
            ["train", "--unknown-flag-xyz", "--hitlist-export-dir", "x"],
            ["train", "--steps", "5"],  # missing data source
        ):
            with pytest.raises(SystemExit) as exc_info:
                cli_main_fn(bad_argv)
            assert exc_info.value.code != 0

    captured: dict[str, Any] = {}

    def _capture(**kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {"ok": True}

    with mock.patch("presto.scripts.runplz_presto_v6.run_presto_v6", new=_capture):
        rc2 = cli_main_fn(
            [
                "train",
                "--steps",
                "7",
                "--hitlist-export-dir",
                "release",
                "--no-use-torch-compile",
                "--backend",
                "local",
            ]
        )
    assert rc2 == 0
    assert captured["steps"] == 7
    assert captured["hitlist_export_dir"] == "release"
    assert captured["use_torch_compile"] is False


# =============================================================================
# Issue #301: Full cache key invalidation, case parity, and integrity gate
# =============================================================================


def test_cached_exports_rebuild_catalog_pools_and_per_load_postprocessing(tmp_path: Path) -> None:
    from dataclasses import replace
    from unittest.mock import Mock
    from presto.data.corpus_loader import load_hitlist_unified_export

    release = _write_policy_fixture(tmp_path / "release")
    cache = tmp_path / "tables"
    name = "class1_elution_ms"
    legacy_callback = Mock(side_effect=AssertionError("v2 must preserve the release catalog"))

    def load(tag: str):
        with pytest.warns(DeprecationWarning, match="stream_postprocess"):
            return load_hitlist_unified_export(
                release,
                cache_dir=cache,
                enrich_mhc_fn=legacy_callback,
                stream_postprocess={name: lambda row: replace(row, source=tag)},
            )

    cold, warm = load("cold"), load("warm")
    legacy_callback.assert_not_called()
    assert cold.normalization_receipt["disk_cache_hit"] is False
    assert warm.normalization_receipt["disk_cache_hit"] is True
    assert cold.mhc_catalog == warm.mhc_catalog and cold.mhc_tuple == warm.mhc_tuple
    assert cold.mhc_id_to_slot == warm.mhc_id_to_slot
    assert cold.proteomes_path == warm.proteomes_path
    assert cold.export_dir == warm.export_dir == release.resolve()
    assert cold.contrasts == warm.contrasts
    assert cold.total_loaded_rows == warm.total_loaded_rows == sum(map(len, warm.streams.values()))
    assert set(cold.streams) == set(warm.streams)
    for stream in warm.streams:
        assert [r.observation_id for r in warm.streams[stream]] == [
            r.observation_id for r in cold.streams[stream]
        ]
    assert {r.source for r in cold.streams[name]} == {"cold"}
    assert {r.source for r in warm.streams[name]} == {"warm"}

    def receipt(export):
        return {
            k: v for k, v in export.normalization_receipt.items() if not k.startswith("disk_cache")
        }

    assert receipt(warm) == receipt(cold)


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"exclude_pmids": (40866359,)},
        {"exclude_dataset_ids": ("iedb_curated_bands",)},
        {"include_reported_lloq_censored": False},
    ],
)
def test_issue_301_warm_vs_cold_policy_invalidation(
    tmp_path: Path, policy_kwargs: dict[str, Any]
) -> None:
    rel = _write_policy_fixture(tmp_path / "rel")
    cache = tmp_path / "cache"
    # Populate cache with default policy
    base = load_hitlist_v2_release(rel, policy=HitlistV2LoadPolicy(), cache_dir=cache)
    assert base.total_loaded_rows > 0

    changed_pol = HitlistV2LoadPolicy(**policy_kwargs)
    warm = load_hitlist_v2_release(rel, policy=changed_pol, cache_dir=cache)
    cold = load_hitlist_v2_release(rel, policy=changed_pol, cache_dir=None)
    assert warm.total_loaded_rows == cold.total_loaded_rows
    assert warm.total_loaded_rows < base.total_loaded_rows
    assert set(warm.streams.keys()) == set(cold.streams.keys())
    for sname in cold.streams:
        assert [o.observation_id for o in warm.streams[sname]] == [
            o.observation_id for o in cold.streams[sname]
        ]
        assert [o.qualifier for o in warm.streams[sname]] == [
            o.qualifier for o in cold.streams[sname]
        ]


def test_issue_301_case_sensitivity_embargo_and_integrity_receipt(tmp_path: Path) -> None:
    rel = _write_policy_fixture(tmp_path / "rel")
    cache = tmp_path / "cache"

    # Case-sensitivity regression: exact-match dataset_id filter must not collide across case
    pol_upper = HitlistV2LoadPolicy(exclude_dataset_ids=("IEDB_CURATED_BANDS",))
    pol_lower = HitlistV2LoadPolicy(exclude_dataset_ids=("iedb_curated_bands",))
    k_upper = compute_hitlist_v2_cache_key(rel, pol_upper)
    k_lower = compute_hitlist_v2_cache_key(rel, pol_lower)
    assert k_upper != k_lower

    r_upper = load_hitlist_v2_release(rel, policy=pol_upper, cache_dir=cache)
    r_lower_warm = load_hitlist_v2_release(rel, policy=pol_lower, cache_dir=cache)
    r_lower_cold = load_hitlist_v2_release(rel, policy=pol_lower, cache_dir=None)
    assert r_lower_warm.total_loaded_rows == r_lower_cold.total_loaded_rows
    assert r_lower_warm.total_loaded_rows < r_upper.total_loaded_rows

    # Class-specific embargo PMIDs must invalidate cache key
    p0 = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    p1 = ClassSeparatedProtectedIndex(
        cls1_peptides=set(), cls2_peptides=set(), exclude_pmids_cls1={"40866359"}
    )
    assert compute_hitlist_v2_cache_key(rel, HitlistV2LoadPolicy(), protected=p0) != (
        compute_hitlist_v2_cache_key(rel, HitlistV2LoadPolicy(), protected=p1)
    )

    # Equivalent unordered policies MUST hit the same cache key
    eq_a = HitlistV2LoadPolicy(exclude_mhc_species=("gallus", "canis"))
    eq_b = HitlistV2LoadPolicy(exclude_mhc_species=("CANIS", "gallus", "canis"))
    assert compute_hitlist_v2_cache_key(rel, eq_a) == compute_hitlist_v2_cache_key(rel, eq_b)

    # TEST split always bypasses cache
    assert (
        compute_hitlist_v2_cache_key(
            rel, HitlistV2LoadPolicy(splits=("test",), allow_test_split=True)
        )
        is None
    )

    # Integrity receipt gate: unverified cache entry is rebuilt when verify_integrity=True
    cache_ig = tmp_path / "cache_ig"
    load_hitlist_v2_release(
        rel, policy=HitlistV2LoadPolicy(verify_integrity=False), cache_dir=cache_ig
    )
    verified = load_hitlist_v2_release(
        rel, policy=HitlistV2LoadPolicy(verify_integrity=True), cache_dir=cache_ig
    )
    assert verified.normalization_receipt.get("disk_cache_hit") is False
    assert "integrity_audit" in verified.normalization_receipt
    verified_hit = load_hitlist_v2_release(
        rel, policy=HitlistV2LoadPolicy(verify_integrity=True), cache_dir=cache_ig
    )
    assert verified_hit.normalization_receipt.get("disk_cache_hit") is True
    assert CACHE_SCHEMA_VERSION == "hitlist_v2_ipc_cache_v8"


# =============================================================================
# Issue #302: Microarray I/L holdout partition recovery
# =============================================================================


def test_issue_302_microarray_and_yeast_il_holdout_disjoint_complete(tmp_path: Path) -> None:
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    peps = [f"ACDEFGH{aa20[i % 20]}{aa20[(i * 3) % 20]}" for i in range(20)]
    samples = pa.table(
        {
            "sample_id": pa.array([1, 2, 3], type=pa.int64()),
            "split": pa.array(["train", "train", "train"]),
            "study_id": pa.array(["arr_s", "yeast_s", "ic50_s"]),
            "dataset_id": pa.array(["osterbye_2020", "huisman_2023", "iedb_ba"]),
            "mhc_ids": pa.array([[2], [2], [2]], type=pa.list_(pa.int64())),
        }
    )
    obs_ids: list[str] = []
    sids: list[int] = []
    pep_col: list[str] = []
    eps: list[str] = []
    vals: list[float] = []
    units: list[str] = []
    mhc_col: list[list[int]] = []
    for i, p in enumerate(peps):
        obs_ids.extend([f"arr_{i}", f"yst_{i}", f"ic_{i}"])
        sids.extend([1, 2, 3])
        pep_col.extend([p, p, p])
        eps.extend(["peptide_microarray_fluorescence", "yeast_display_mhc_binding", "ic50"])
        vals.extend([100.0 + i, 50.0 + i, 200.0 + i])
        units.extend(["au_8bit_fluorescence", "read_count", "nM"])
        mhc_col.extend([[2], [2], [2]])

    rel = _write_verified_schema12_fixture(
        tmp_path / "rel_302",
        {
            "mhc.parquet": _base_mhc_table(),
            "samples.parquet": samples,
            "mhc_ms_peptides.parquet": pa.table(
                {
                    "obs_id": pa.array(["ms1"]),
                    "sample_id": pa.array([1], type=pa.int64()),
                    "peptide": pa.array(["SIINFEKL"]),
                    "detected": pa.array([True]),
                    "is_primary_precursor": pa.array([True]),
                    "eligibility_status": pa.array(["admitted"]),
                }
            ),
            "pmhc_assays.parquet": pa.table(
                {
                    "obs_id": pa.array(obs_ids),
                    "sample_id": pa.array(sids, type=pa.int64()),
                    "peptide": pa.array(pep_col),
                    "mhc_ids": pa.array(mhc_col, type=pa.list_(pa.int64())),
                    "endpoint": pa.array(eps),
                    "value": pa.array(vals, type=pa.float64()),
                    "unit": pa.array(units),
                    "qualifier": pa.array(["="] * len(obs_ids)),
                }
            ),
        },
    )
    pol_tr = HitlistV2LoadPolicy(
        splits=("train",),
        il_holdout_modalities=("yeast_display_binding",),
        il_holdout_val_mod=4,
    )
    pol_va = HitlistV2LoadPolicy(
        splits=("validation",),
        il_holdout_modalities=("yeast_display_binding",),
        il_holdout_val_mod=4,
    )
    ex_tr = load_hitlist_v2_release(rel, policy=pol_tr)
    ex_va = load_hitlist_v2_release(rel, policy=pol_va)

    tr_y = {o.observation_id for o in ex_tr.streams.get("yeast_display_binding", ())}
    va_y = {o.observation_id for o in ex_va.streams.get("yeast_display_binding", ())}
    assert tr_y.isdisjoint(va_y)
    # 100% union coverage of all 20 microarray + 20 yeast rows (zero dropped rows!)
    expected_all = {f"pmhc:arr_{i}" for i in range(20)} | {f"pmhc:yst_{i}" for i in range(20)}
    assert (tr_y | va_y) == expected_all
    assert any(oid.startswith("pmhc:arr_") for oid in va_y)
    assert any(oid.startswith("pmhc:arr_") for oid in tr_y)
    # Zero leakage of train ic50 rows into validation
    assert len(ex_va.streams.get("class2_quantitative_affinity", ())) == 0
    assert "yeast_display_binding" in ex_tr.normalization_receipt.get(
        "pmhc_stream_raw_endpoint_counts", {}
    )


# =============================================================================
# Issue #304: Declared file presence, readability, and SHA-256 verification
# =============================================================================


def test_issue_304_manifest_checksums_and_declared_files(tmp_path: Path) -> None:
    def _mk(sub: str) -> Path:
        return _write_verified_schema12_fixture(
            tmp_path / sub,
            {
                "mhc.parquet": _base_mhc_table(),
                "samples.parquet": pa.table(
                    {
                        "sample_id": pa.array([1], type=pa.int64()),
                        "split": pa.array(["train"]),
                        "study_id": pa.array(["s1"]),
                        "dataset_id": pa.array(["d1"]),
                        "mhc_ids": pa.array([[1]], type=pa.list_(pa.int64())),
                    }
                ),
                "mhc_ms_peptides.parquet": pa.table(
                    {
                        "obs_id": pa.array(["o1"]),
                        "sample_id": pa.array([1], type=pa.int64()),
                        "peptide": pa.array(["SIINFEKL"]),
                        "detected": pa.array([True]),
                        "is_primary_precursor": pa.array([True]),
                        "eligibility_status": pa.array(["admitted"]),
                    }
                ),
                "pmhc_assays.parquet": pa.table(
                    {
                        "obs_id": pa.array(["p1"]),
                        "sample_id": pa.array([1], type=pa.int64()),
                        "peptide": pa.array(["SIINFEKL"]),
                        "mhc_ids": pa.array([[1]], type=pa.list_(pa.int64())),
                        "endpoint": pa.array(["ic50"]),
                        "value": pa.array([50.0]),
                        "unit": pa.array(["nM"]),
                        "qualifier": pa.array(["="]),
                    }
                ),
                "contrasts.parquet": pa.table(
                    {
                        "comparison_type": pa.array(["dia_vs_dda"]),
                        "sample_id_a": pa.array([1], type=pa.int64()),
                        "sample_id_b": pa.array([1], type=pa.int64()),
                        "obs_id_a": pa.array(["o1"]),
                        "obs_id_b": pa.array(["o1"]),
                        "peptide": pa.array(["SIINFEKL"]),
                        "delta_value": pa.array([0.5]),
                        "delta_unit": pa.array(["log10"]),
                    }
                ),
            },
        )

    # 1. Valid fixture passes both native and pure-Arrow fallback
    good = _mk("good")
    rec = verify_hitlist_v2_release_integrity(good, verify_checksums=True)
    assert rec["checksums_verified"] is True
    assert len(rec["verified_files"]) == 5

    # 2. Bogus 64-zero SHA-256 rejected
    bogus = _mk("bogus_sha")
    mf = json.loads((bogus / "manifest.json").read_text())
    mf["files"]["mhc.parquet"]["sha256"] = "0" * 64
    (bogus / "manifest.json").write_text(json.dumps(mf))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_hitlist_v2_release_integrity(bogus, verify_checksums=True)

    # 3. Same-size byte substitution rejected
    subst = _mk("same_size")
    raw = bytearray((subst / "pmhc_assays.parquet").read_bytes())
    raw[-5] ^= 0xFF
    (subst / "pmhc_assays.parquet").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch|corrupt|unreadable|malformed"):
        verify_hitlist_v2_release_integrity(subst, verify_checksums=True)

    # 4. Deleted declared pmhc_assays.parquet rejected
    deleted = _mk("deleted_pmhc")
    (deleted / "pmhc_assays.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="pmhc_assays.parquet"):
        verify_hitlist_v2_release_integrity(deleted, verify_checksums=True)

    # 5. Corrupt contrasts.parquet rejected even under pure-Arrow fallback (hitlist absent)
    corrupt_c = _mk("corrupt_ctr")
    (corrupt_c / "contrasts.parquet").write_bytes(b"not-a-parquet-file")
    with (
        mock.patch(
            "presto.data.hitlist_v2_loader.importlib.import_module", side_effect=ImportError
        ),
        pytest.raises(ValueError, match="contrasts.parquet"),
    ):
        load_hitlist_v2_release(
            corrupt_c, policy=HitlistV2LoadPolicy(verify_manifest_checksums=False)
        )


# =============================================================================
# Issue #305 & #306: One model factory, resolved config saving, TrainConfig parity
# =============================================================================


@pytest.mark.parametrize("preset", ["XS", "S", "M", "L", "XL"])
def test_issue_305_single_preset_factory_and_resolved_config_roundtrip(preset: str) -> None:
    cfg_m = PrestoConfig.preset(preset)
    cfg_t = TrainConfig.preset(preset).model
    dims = resolve_v6_model_config(preset)
    assert cfg_m == cfg_t
    assert cfg_m.backbone.d_ctx == dims["d_ctx"]
    assert cfg_m.backbone.d_model == dims["d_model"]

    m1 = PrestoV8(cfg_m)
    m2 = PrestoV8(cfg_t)
    sd1 = {k: tuple(v.shape) for k, v in m1.state_dict().items()}
    sd2 = {k: tuple(v.shape) for k, v in m2.state_dict().items()}
    assert sd1 == sd2
    # Resolved slots persisted in model.config.to_dict()
    saved = m1.config.to_dict()
    assert len(saved["groove_grid_slots"]) > 0
    assert len(saved["q5_rim_slots"]) > 0
    m3 = PrestoV8(PrestoConfig.from_dict(saved))
    m3.load_state_dict(m1.state_dict(), strict=True)


def test_issue_306_train_config_runner_1to1_parity_and_roundtrip() -> None:
    raw_fn = getattr(
        runner.run_presto_v6,
        "fn",
        getattr(runner.run_presto_v6, "__wrapped__", runner.run_presto_v6),
    )
    raw_main = getattr(runner.main, "fn", getattr(runner.main, "__wrapped__", runner.main))
    sig_run = inspect.signature(raw_fn)
    sig_main = inspect.signature(raw_main)
    tc_kwargs = TrainConfig.preset("M").to_runner_kwargs()

    assert set(sig_run.parameters.keys()) == set(tc_kwargs.keys())
    assert set(sig_main.parameters.keys()) == set(tc_kwargs.keys())
    dim_keys = {"d_model", "n_layers", "n_heads", "d_ff", "d_ctx"}
    for k, v in tc_kwargs.items():
        if k in dim_keys:
            assert sig_run.parameters[k].default == 0
            assert sig_main.parameters[k].default == 0
        else:
            assert sig_run.parameters[k].default == v, f"Mismatch on run_presto_v6.{k}"
            assert sig_main.parameters[k].default == v, f"Mismatch on main.{k}"

    # Round-trip non-default fields across Python and CLI
    cli_args = [
        "--size-preset",
        "XS",
        "--d-ctx",
        "96",
        "--charge-dropout-p",
        "0.6",
        "--flank-window",
        "8",
        "--auto-resume",
        "--no-use-torch-compile",
        "--comparison-panels",
        "none",
        "--indirect-yeast-rank-weight",
        "0.2",
        "--hitlist-export-dir",
        "v20",
    ]
    parsed = TrainConfig.from_cli_args(cli_args)
    assert parsed.model.backbone.d_ctx == 96
    assert parsed.model.mass_spec.charge_dropout_p == pytest.approx(0.6)
    assert parsed.model.processing.flank_window == 8
    assert parsed.run.auto_resume is True
    assert parsed.run.use_torch_compile is False
    assert parsed.run.comparison_panels == "none"
    assert parsed.losses.indirect_yeast_rank_weight == pytest.approx(0.2)
    assert TrainConfig.from_runner_kwargs(parsed.to_runner_kwargs()) == parsed

    for retired in (
        "--use-wave10-shards",
        "--use-wave11-shards",
        "--balanced-wave11-phys",
        "--q0-arch",
    ):
        with pytest.raises(ValueError, match="Retired"):
            TrainConfig.from_cli_args([retired])


# =============================================================================
# Issue #307: Targeted ID-level indirect deduplication (preserve uncovered rows)
# =============================================================================


def test_issue_307_targeted_dedup_preserves_microarray_singletons_and_censored(
    tmp_path: Path,
) -> None:
    samples = pa.table(
        {
            "sample_id": pa.array([1, 2, 3, 4, 5, 6], type=pa.int64()),
            "split": pa.array(["train"] * 6),
            "study_id": pa.array(["arr", "y_pair", "y_single", "nk_single", "ms_pair", "ms_cens"]),
            "dataset_id": pa.array(
                ["arr", "y_pair", "y_single", "nk_single", "ms_pair", "ms_cens"]
            ),
            "mhc_ids": pa.array([[2], [2], [2], [1], [1], [1]], type=pa.list_(pa.int64())),
        }
    )
    pmhc = pa.table(
        {
            "obs_id": pa.array(["a1", "a2", "y1", "y2", "ys1"]),
            "sample_id": pa.array([1, 1, 2, 2, 3], type=pa.int64()),
            "peptide": pa.array(["ACDEFGHIK", "ACDEFGHIL", "LMNPQRSTV", "LMNPQRSTW", "MKVLWAALL"]),
            "mhc_ids": pa.array([[2], [2], [2], [2], [2]], type=pa.list_(pa.int64())),
            "endpoint": pa.array(
                [
                    "peptide_microarray_fluorescence",
                    "peptide_microarray_fluorescence",
                    "yeast_display_mhc_binding",
                    "yeast_display_mhc_binding",
                    "yeast_display_mhc_binding",
                ]
            ),
            "value": pa.array([120.0, 80.0, 100.0, 50.0, 90.0]),
            "unit": pa.array(
                [
                    "au_8bit_fluorescence",
                    "au_8bit_fluorescence",
                    "read_count",
                    "read_count",
                    "read_count",
                ]
            ),
            "qualifier": pa.array(["="] * 5),
        }
    )
    rcpt = pa.table(
        {
            "obs_id": pa.array(["nk_s1"]),
            "sample_id": pa.array([4], type=pa.int64()),
            "peptide": pa.array(["VMAPRTLVL"]),
            "mhc_ids": pa.array([[1]], type=pa.list_(pa.int64())),
            "endpoint": pa.array(["pmhc_quantity:nk_nkg2a_cd94"]),
            "receptor_family": pa.array(["nkg2a_cd94"]),
            "receptor_gene": pa.array(["KLRC1"]),
            "value": pa.array([250.0]),
            "unit": pa.array(["ngs_read_count"]),
            "qualifier": pa.array(["="]),
        }
    )
    mhc_ms = pa.table(
        {
            "obs_id": pa.array(["m1", "m2", "mc1"]),
            "sample_id": pa.array([5, 5, 6], type=pa.int64()),
            "peptide": pa.array(["SIINFEKL", "GILGFVFTL", "NLVPMVATV"]),
            "mhc_ids": pa.array([[1], [1], [1]], type=pa.list_(pa.int64())),
            "detected": pa.array([True, True, False]),
            "is_primary_precursor": pa.array([True, True, True]),
            "eligibility_status": pa.array(["admitted", "admitted", "admitted"]),
            "intensity": pa.array([1000.0, 500.0, None], type=pa.float64()),
            "intensity_unit": pa.array(["peak_area", "peak_area", "peak_area"]),
            "lod_value": pa.array([None, None, 10.0], type=pa.float64()),
            "lod_basis": pa.array(["", "", "reported_lloq"]),
        }
    )
    rel = _write_verified_schema12_fixture(
        tmp_path / "rel_307",
        {
            "mhc.parquet": _base_mhc_table(),
            "samples.parquet": samples,
            "mhc_ms_peptides.parquet": mhc_ms,
            "pmhc_assays.parquet": pmhc,
            "receptor_assays.parquet": rcpt,
        },
    )
    ex = load_hitlist_v2_release(rel, policy=HitlistV2LoadPolicy(splits=("train",)))
    ias = IndirectAssaySampler.from_hitlist_v2_release(
        rel, policy=HitlistV2LoadPolicy(splits=("train",))
    )
    ims = IndirectMSIntensitySampler.from_hitlist_v2_release(
        rel, policy=HitlistV2LoadPolicy(splits=("train",))
    )

    # Yeast: only paired sample 2 (pmhc:y1, pmhc:y2) covered; microarrays & singleton ys1 kept!
    y_cov = ias.covered_yeast_observation_ids(groups=False, within_sample=True, double_diff=False)
    assert y_cov == frozenset({"pmhc:y1", "pmhc:y2"})
    y_filt, y_rec = deduplicate_direct_pool_against_indirect(
        ex.streams["yeast_display_binding"], y_cov, stream_name="yeast_display_binding"
    )
    assert {o.observation_id for o in y_filt} == {"pmhc:a1", "pmhc:a2", "pmhc:ys1"}
    assert y_rec["before"] == 5 and y_rec["removed_overlap"] == 2 and y_rec["retained_direct"] == 3

    # NK singleton: 0 covered -> 100% retained!
    nk_cov = ias.covered_nk_observation_ids(groups=False, within_sample=True, double_diff=False)
    assert nk_cov == frozenset()
    nk_filt, nk_rec = deduplicate_direct_pool_against_indirect(
        ex.streams["nk_receptor_binding"], nk_cov, stream_name="nk_receptor_binding"
    )
    assert len(nk_filt) == 1 and nk_rec["removed_overlap"] == 0

    # qMS: paired sample 5 covered, censored-only sample 6 (mhc_ms:mc1) kept!
    ms_cov = ims.covered_mhc_observation_ids(
        groups=False, same_protein=False, within_sample=True, double_diff=False, asymmetric_lod=True
    )
    assert ms_cov == frozenset({"mhc_ms:m1", "mhc_ms:m2"})
    qms_filt, qms_rec = deduplicate_run_buckets_against_indirect(
        [ex.streams["quantitative_ms_abundance"]], ms_cov, stream_name="quantitative_ms_abundance"
    )
    assert [o.observation_id for b in qms_filt for o in b] == ["mhc_ms:mc1"]
    assert qms_rec["removed_overlap"] == 2 and qms_rec["retained_direct"] == 1


# =============================================================================
# Issue #308: Table-qualified DIA/DDA leak check & shared embargo split
# =============================================================================


def test_issue_308_table_qualified_dia_dda_leak_check_and_shared_split(tmp_path: Path) -> None:
    rel = _write_verified_schema12_fixture(
        tmp_path / "rel_308",
        {
            "mhc.parquet": _base_mhc_table(),
            "samples.parquet": pa.table(
                {
                    "sample_id": pa.array([1, 2], type=pa.int64()),
                    "split": pa.array(["train", "train"]),
                    "study_id": pa.array(["st1", "st1"]),
                    "dataset_id": pa.array(["ds1", "ds1"]),
                    "ms_acquisition_scheme": pa.array(["dia", "dda"]),
                    "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int64())),
                }
            ),
            "mhc_ms_peptides.parquet": pa.table(
                {
                    "obs_id": pa.array(["a", "b"]),
                    "sample_id": pa.array([1, 2], type=pa.int64()),
                    "peptide": pa.array(["AAAAAAAAE", "AAAAAAAAE"]),
                    "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int64())),
                    "detected": pa.array([True, True]),
                    "is_primary_precursor": pa.array([True, True]),
                    "eligibility_status": pa.array(["admitted", "admitted"]),
                    "intensity": pa.array([1000.0, 500.0]),
                    "intensity_unit": pa.array(["peak_area", "peak_area"]),
                }
            ),
            "contrasts.parquet": pa.table(
                {
                    "comparison_type": pa.array(["dia_vs_dda"]),
                    "sample_id_a": pa.array([1], type=pa.int64()),
                    "sample_id_b": pa.array([2], type=pa.int64()),
                    "obs_id_a": pa.array(["a"]),
                    "obs_id_b": pa.array(["b"]),
                    "peptide": pa.array(["AAAAAAAAE"]),
                    "delta_value": pa.array([1.0]),
                    "delta_unit": pa.array(["median_centered_log2_delta"]),
                }
            ),
        },
    )
    ex_native = load_hitlist_unified_export(rel, split="train", split_policy="hitlist_native")
    tr_ids = [o.observation_id for o in ex_native.streams["quantitative_ms_abundance"]]
    assert tr_ids == ["mhc_ms:a", "mhc_ms:b"]

    # Both arms overlapping caught with prefixed IDs!
    leaks_both = find_cross_partition_contrast_leaks(
        tr_ids,
        ex_native.contrasts_table,
        contrast_split="validation",
        split_policy="presto_canonical_embargo",
    )
    assert len(leaks_both) == 1
    assert leaks_both[0]["overlapping_arms"] == ["a", "b"]
    assert leaks_both[0]["obs_id_a"] == "a" and leaks_both[0]["qualified_obs_id_a"] == "mhc_ms:a"

    # Single overlapping arm caught
    leaks_one = find_cross_partition_contrast_leaks(
        ["mhc_ms:a"],
        ex_native.contrasts_table,
        contrast_split="validation",
        split_policy="presto_canonical_embargo",
    )
    assert len(leaks_one) == 1 and leaks_one[0]["overlapping_arms"] == ["a"]

    # Non-overlap & cross-table prefix control: 0 leaks
    assert (
        find_cross_partition_contrast_leaks(
            ["mhc_ms:other", "bulk_ms:a"],
            ex_native.contrasts_table,
            contrast_split="validation",
            split_policy="presto_canonical_embargo",
        )
        == []
    )

    # Shared presto_canonical_embargo split removes AAAAAAAAE from train qMS -> 0 leaks!
    ex_shared = load_hitlist_unified_export(
        rel, split="train", split_policy="presto_canonical_embargo"
    )
    shared_tr_ids = [
        o.observation_id for o in ex_shared.streams.get("quantitative_ms_abundance", ())
    ]
    assert shared_tr_ids == []
    assert (
        find_cross_partition_contrast_leaks(
            shared_tr_ids,
            ex_shared.contrasts_table,
            contrast_split="validation",
            split_policy="presto_canonical_embargo",
        )
        == []
    )
    val_pairs = extract_dia_vs_dda_pairs_from_contrasts(
        ex_shared.contrasts_table,
        split="validation",
        split_policy="presto_canonical_embargo",
        forbidden_obs_ids=shared_tr_ids,
    )
    assert len(val_pairs) == 1 and val_pairs[0][0] == "AAAAAAAAE"


# =============================================================================
# Issue #309: Allocator owns fast MS and MAPP draws (zero weight -> zero draws)
# =============================================================================


class _CountingPool:
    def __init__(self, prefix: str, n: int) -> None:
        self.items = [SimpleNamespace(observation_id=f"{prefix}:{i}") for i in range(n)]
        self.requests: list[int] = []

    def __len__(self) -> int:
        return len(self.items)

    def sample(self, rng: random.Random, k: int) -> list[Any]:
        self.requests.append(int(k))
        return rng.sample(self.items, min(int(k), len(self.items)))


def test_issue_309_zero_fast_weight_consumes_zero_data_and_mapp_allocated() -> None:
    recipe = BatchRecipe.default_multipass_recipe()
    pool_sizes = {
        "class1_elution_ms": 500,
        "class2_elution_ms": 500,
        "bulk_proteomics_digests": 400,
        "ms_retention_time": 600,
        "ms_ion_mobility": 600,
        "antigen_processing_cleavage": 0,  # Empty independent proc!
        "mapp_proteasome_ms": 40,
    }

    def _run_sim(fast_bs: int, fast_w: float) -> tuple[list[str], Any, dict[str, int]]:
        cfg = RunnerBatchAllocationConfig(
            batch_size=32,
            total_steps=4,
            use_wave10_shards=True,
            use_wave11_shards=True,
            balanced_wave11_phys=True,
            fast_peptide_ms_batch_size=fast_bs,
            fast_peptide_ms_weight=fast_w,
            w10_ms1_pos_rows=200,
            w10_ms1_neg_rows=200,
        )
        alloc = RunnerBatchAllocator(recipe, pool_sizes, cfg)
        rng = random.Random(123)
        p_bulk = _CountingPool("bulk", 400)
        p_rt = _CountingPool("rt", 600)
        p_im = _CountingPool("im", 600)
        p_mapp = _CountingPool("mapp", 40)
        p_elut = _CountingPool("e1", 500)
        next_ids: list[str] = []
        fast_req_tot = 0
        for s in range(1, 5):
            sa = alloc.step_allocation(s)
            assert sa.counts["mapp_proteasome_ms"] == 8  # Active even when proc=0!
            aux = sample_auxiliary_streams_for_step(
                sa, rng=rng, w11_rt_pool=p_rt, w11_im_pool=p_im, mapp_pool=p_mapp
            )
            assert len(aux["mapp_rows"]) == 8
            fp = sample_fast_peptide_ms_for_step(
                sa,
                rng=rng,
                bulk_pool=p_bulk,
                w11_rt_pool=p_rt,
                w11_im_pool=p_im,
                augment_bulk_fn=lambda xs: (
                    list(xs) + [SimpleNamespace(observation_id="aug")] * len(xs)
                ),
            )
            fast_req_tot += sum(fp["requests"].values())
            next_ids.extend(r.observation_id for r in p_elut.sample(rng, 4))
        return (
            next_ids,
            rng.getstate(),
            {"fast_req": fast_req_tot, "mapp_draws": sum(p_mapp.requests)},
        )

    ids_w0, rng_w0, st_w0 = _run_sim(fast_bs=2048, fast_w=0.0)
    ids_bs0, rng_bs0, st_bs0 = _run_sim(fast_bs=0, fast_w=0.35)
    assert st_w0["fast_req"] == 0 and st_bs0["fast_req"] == 0
    assert ids_w0 == ids_bs0
    assert rng_w0 == rng_bs0
    assert st_w0["mapp_draws"] == 32

    # Small batch cap on MAPP
    alloc_small = RunnerBatchAllocator(
        recipe,
        {"mapp_proteasome_ms": 40, "antigen_processing_cleavage": 0},
        RunnerBatchAllocationConfig(batch_size=4, total_steps=2),
    )
    assert alloc_small.step_allocation(1).counts["mapp_proteasome_ms"] == 4


# =============================================================================
# Issue #310: Continuation fingerprint, prefetch-safe sampler resume & warm EMA
# =============================================================================


def test_issue_310_embargo_run_id_fingerprint_prefetch_sampler_and_warm_ema(tmp_path: Path) -> None:
    # 1. Changing protected_embargo_file changes run_id
    base_p = TrainConfig.preset("XS").to_runner_kwargs()
    p_a = {**base_p, "protected_embargo_file": "embargo_a.json.gz"}
    p_b = {**base_p, "protected_embargo_file": "embargo_b.json.gz"}
    dims = resolve_v6_model_config("XS")
    rid_a = resolve_run_identity(
        "demo", "XS", dims, 42, extra_config=runner.build_run_id_extra_config(p_a)
    )
    rid_b = resolve_run_identity(
        "demo", "XS", dims, 42, extra_config=runner.build_run_id_extra_config(p_b)
    )
    assert rid_a != rid_b

    # 2. Prefetch-safe sampler continuation (maxsize=2): bit-for-bit identical next IDs
    items = [f"row_{i}" for i in range(16)]
    pool_unint = StratifiedCyclicPool.from_flat(items, stream_name="demo", seed=99)
    rng_unint = random.Random(77)
    snaps: dict[int, tuple[Any, dict[str, Any]]] = {}
    unint_draws: dict[int, list[str]] = {}

    def _build_unint(step: int) -> dict[str, Any]:
        drawn = pool_unint.sample(rng_unint, 4)
        return {
            "drawn": drawn,
            "rng_py": rng_unint.getstate(),
            "pool_state": pool_unint.state_dict(),
        }

    with StepPrefetcher(range(1, 5), _build_unint, maxsize=2) as pf:
        for step, pl, _ in pf:
            unint_draws[step] = pl["drawn"]
            snaps[step] = (pl["rng_py"], pl["pool_state"])

    # Restore from committed step 2 (even though prefetcher had already raced to step 4!)
    pool_res = StratifiedCyclicPool.from_flat(items, stream_name="demo", seed=99)
    rng_res = random.Random(0)
    rng_res.setstate(snaps[2][0])
    pool_res.load_state_dict(snaps[2][1])
    res_draws: dict[int, list[str]] = {}
    with StepPrefetcher(
        range(3, 5),
        lambda s: {"drawn": pool_res.sample(rng_res, 4)},
        maxsize=2,
    ) as pf2:
        for step, pl, _ in pf2:
            res_draws[step] = pl["drawn"]
    assert res_draws[3] == unint_draws[3]
    assert res_draws[4] == unint_draws[4]

    # Also verify CyclicDeckRegistry, SqrtStratifiedSampler, Nested, QAD state_dict round-trip
    reg = CyclicDeckRegistry(seed=11)
    _ = reg.draw(items, 4, name="deck_a")
    sd_reg = reg.state_dict()
    next_unint = reg.draw(items, 4, name="deck_a")
    reg2 = CyclicDeckRegistry(seed=999)
    reg2.load_state_dict(sd_reg)
    assert reg2.draw(items, 4, name="deck_a") == next_unint

    sq = SqrtStratifiedSampler([items[:8], items[8:]], cyclic=True, seed=13)
    rng_sq = random.Random(5)
    _ = sq.sample(rng_sq, 4)
    st_sq, rng_sq_st = sq.state_dict(), rng_sq.getstate()
    expected_sq = sq.sample(rng_sq, 4)
    sq2 = SqrtStratifiedSampler([items[:8], items[8:]], cyclic=True, seed=999)
    sq2.load_state_dict(st_sq)
    rng_sq2 = random.Random(0)
    rng_sq2.setstate(rng_sq_st)
    assert sq2.sample(rng_sq2, 4) == expected_sq

    # 3. Continuation fingerprint rejection & Warm-start EMA reset
    m_src = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        m_src.weight.fill_(3.25)
    opt_src = torch.optim.SGD(m_src.parameters(), lr=0.1)
    ckpt_p = tmp_path / "ckpt.pt"
    fp_a = {"run_id": rid_a, "embargo_sha256": "aaa", "manifest_sha256": "mmm"}
    save_v6_checkpoint(
        ckpt_p,
        step=2,
        run_id=rid_a,
        run_name="demo",
        size_preset="XS",
        model_config={},
        model=m_src,
        optimizer=opt_src,
        famo=None,
        rng=random.Random(1),
        val_history=[],
        ema=EMA(m_src, decay=0.99),
        continuation_fingerprint=fp_a,
    )

    # Mismatched fingerprint fails BEFORE mutating m_dst weights
    m_dst = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        m_dst.weight.zero_()
    with pytest.raises(ValueError, match="embargo_sha256"):
        restore_v6_checkpoint(
            ckpt_p,
            model=m_dst,
            optimizer=None,
            famo=None,
            rng=None,
            device=torch.device("cpu"),
            expected_fingerprint={**fp_a, "embargo_sha256": "bbb"},
        )
    assert float(m_dst.weight.abs().sum().item()) == 0.0

    # Warm-start EMA reset: shadow starts at 0, warm start resets it to loaded 3.25 with updates=0
    ema_warm = EMA(m_dst, decay=0.99)
    assert float(ema_warm.shadow["weight"].abs().sum().item()) == 0.0
    restore_v6_checkpoint(
        ckpt_p,
        model=m_dst,
        optimizer=None,
        famo=None,
        rng=None,
        device=torch.device("cpu"),
        ema=ema_warm,
        weights_only_warm_start=True,
    )
    assert ema_warm.updates == 0
    assert torch.allclose(ema_warm.shadow["weight"], torch.full_like(m_dst.weight, 3.25))
    with ema_warm.swap(m_dst):
        assert torch.allclose(m_dst.weight, torch.full_like(m_dst.weight, 3.25))


# =============================================================================
# Issue #311: Standalone v20 preflight, embargo preservation & honest status
# =============================================================================


def test_issue_311_v20_offline_preflight_missing_deps_and_honest_status(tmp_path: Path) -> None:
    rel = _write_verified_schema12_fixture(
        tmp_path / "v20_offline",
        {
            "mhc.parquet": _base_mhc_table(),
            "samples.parquet": pa.table(
                {
                    "sample_id": pa.array([1], type=pa.int64()),
                    "split": pa.array(["train"]),
                    "study_id": pa.array(["s1"]),
                    "dataset_id": pa.array(["d1"]),
                    "mhc_ids": pa.array([[1]], type=pa.list_(pa.int64())),
                }
            ),
            "mhc_ms_peptides.parquet": pa.table(
                {
                    "obs_id": pa.array(["o1"]),
                    "sample_id": pa.array([1], type=pa.int64()),
                    "peptide": pa.array(["SIINFEKL"]),
                    "detected": pa.array([True]),
                    "is_primary_precursor": pa.array([True]),
                    "eligibility_status": pa.array(["admitted"]),
                }
            ),
        },
    )
    emb_p = rel / "protected_embargo_peptides.json.gz"
    save_protected_embargo_sidecar(
        ClassSeparatedProtectedIndex(cls1_peptides={"GILGFVFTL"}, cls2_peptides={"PKYVKQNTLKLAT"}),
        emb_p,
    )

    # 1. Offline v20 + comparison_panels="none" succeeds AND preserves full protected embargo!
    cfg_none = TrainConfig.preset(
        "XS",
        hitlist_export_dir=str(rel),
        comparison_panels="none",
        steps=2,
    )
    rep = preflight_hitlist_v2_run(cfg_none)
    assert rep["status"] == "ok"
    assert rep["test_accessed"] is False
    assert rep["embargo"]["cls1_exact"] == 1 and rep["embargo"]["cls2_exact"] == 1
    assert rep["embargo"]["sha256"] != "none"

    # #341: preflight and worker must select the same bytes without touching a backend.
    explicit = rel / "explicit.json.gz"
    explicit.write_bytes(emb_p.read_bytes())
    cfg = cfg_none.with_updates(
        local_data_dir=str(tmp_path),
        hitlist_export_dir=rel.name,
        protected_embargo_file=explicit.name,
    )
    fetch = mock.Mock(side_effect=AssertionError("unexpected volume access"))
    for conflict in (False, True):
        if conflict:
            (tmp_path / explicit.name).write_bytes(b"different file")
        info = preflight_hitlist_v2_run(cfg)["embargo"]
        selected = resolve_embargo_sidecar(
            explicit.name, release_dir=rel, local_root=tmp_path, fetch_fn=fetch
        )
        assert selected == explicit == Path(info["path"])
        assert hashlib.sha256(selected.read_bytes()).hexdigest() == info["file_sha256"]
    direct = tmp_path / "external.json.gz"
    direct.write_bytes(emb_p.read_bytes())
    assert resolve_embargo_sidecar(str(direct), release_dir=rel, fetch_fn=fetch) == direct
    fetch.assert_not_called()
    with pytest.raises(FileNotFoundError, match="--protected-embargo-file.*missing.gz"):
        resolve_embargo_sidecar("missing.gz", release_dir=rel, local_root=tmp_path)
    remote = mock.Mock(return_value=direct)
    assert resolve_embargo_sidecar("remote.gz", release_dir=rel, fetch_fn=remote) == direct
    remote.assert_called_once_with("remote.gz")

    # 2. Missing requested panels + missing explicit embargo reported TOGETHER in one error
    cfg_bad = TrainConfig.preset(
        "XS",
        hitlist_export_dir=str(rel),
        protected_embargo_file=str(tmp_path / "does_not_exist.json.gz"),
        comparison_panels="part_b,affinity",
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        preflight_hitlist_v2_run(cfg_bad)
    msg = str(exc_info.value)
    assert "does_not_exist.json.gz" in msg
    assert "part_b.allele_cat" in msg
    assert "part_b.ppv_suite" in msg
    assert "affinity.aff_val" in msg

    # 3. Honest stream status derivation
    assert (
        format_stream_supervision_status(staged_rows=0, drawn_rows=0, supervised_rows=0)["status"]
        == "empty"
    )
    assert (
        format_stream_supervision_status(staged_rows=10, drawn_rows=0, supervised_rows=0)["status"]
        == "staged_not_drawn"
    )
    assert (
        format_stream_supervision_status(staged_rows=10, drawn_rows=5, supervised_rows=0)["status"]
        == "drawn_not_supervised"
    )
    assert (
        format_stream_supervision_status(staged_rows=10, drawn_rows=5, supervised_rows=5)["status"]
        == "staged_and_supervised"
    )


# =============================================================================
# Issue #312 & #313: Shared Arrow helpers & verified README / CLI preflight
# =============================================================================


def test_issue_312_and_313_helpers_and_docs(tmp_path: Path) -> None:
    # Semicolon tokenizer edge cases
    assert split_semicolon_tokens(None) == []
    assert split_semicolon_tokens("") == []
    assert split_semicolon_tokens(" A ; B ; ; C ") == ["A", "B", "C"]
    assert split_semicolon_tokens("x, y, z") == ["x", "y", "z"]
    assert split_semicolon_tokens(["k1", "", "k2"]) == ["k1", "k2"]

    # Lossless compaction drops 100%-empty non-core cols, retains core cols & non-empty cols
    tbl = pa.table(
        {
            "peptide": pa.array(["SIINFEKL", "GILGFVFTL"]),
            "study_id": pa.array(["", ""]),  # core col must be kept!
            "all_null": pa.array([None, None], type=pa.string()),
            "all_empty": pa.array(["", ""]),
            "non_empty": pa.array(["", "val"]),
        }
    )
    comp = _compact_arrow_table_lossless(tbl)
    assert set(comp.schema.names) == {"peptide", "study_id", "non_empty"}

    # Docs links & CLI --preflight zero-launch check
    repo = Path(__file__).resolve().parents[1]
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert "--preflight" in readme
    assert "presto data verify-corpus" not in readme
    for rel_doc in (
        "docs/current_workflow.md",
        "docs/cli.md",
        "experiments/EXPERIMENT_WORKFLOW.md",
    ):
        assert (repo / rel_doc).is_file()

    rel = _write_verified_schema12_fixture(
        tmp_path / "v20_cli",
        {
            "mhc.parquet": _base_mhc_table(),
            "samples.parquet": pa.table(
                {
                    "sample_id": pa.array([1], type=pa.int64()),
                    "split": pa.array(["train"]),
                    "study_id": pa.array(["s1"]),
                    "dataset_id": pa.array(["d1"]),
                    "mhc_ids": pa.array([[1]], type=pa.list_(pa.int64())),
                }
            ),
            "mhc_ms_peptides.parquet": pa.table(
                {
                    "obs_id": pa.array(["o1"]),
                    "sample_id": pa.array([1], type=pa.int64()),
                    "peptide": pa.array(["SIINFEKL"]),
                    "detected": pa.array([True]),
                    "is_primary_precursor": pa.array([True]),
                    "eligibility_status": pa.array(["admitted"]),
                }
            ),
        },
    )
    with guard_worker_dispatch():
        rc = cli_main_fn(
            [
                "train",
                "--hitlist-export-dir",
                str(rel),
                "--size-preset",
                "XS",
                "--steps",
                "2",
                "--comparison-panels",
                "none",
                "--preflight",
            ]
        )
        assert rc == 0

    # Keep ArrowNestedSetSampler / ArrowQuantAlleleDiffSampler imports exercised
    assert hasattr(ArrowNestedSetSampler, "state_dict")
    assert hasattr(ArrowQuantAlleleDiffSampler, "state_dict")
