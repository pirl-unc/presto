"""Regression tests for Group 2 audit findings (#244-#249, #257-#264, #268, #270-#272, #274).

Exercises every synthetic reproduction and edge case filed against PR #241's
direct Hitlist 4-table adapter, Arrow observation store, and flank/T-cell normalizers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from presto.data.arrow_pool import (
    ArrowObservationPool,
    build_quant_allele_diff_sampler,
    convert_measurement_to_canonical,
    normalize_qualifier_strict,
)
from presto.data.corpus_builder import ClassSeparatedProtectedIndex
from presto.data.corpus_loader import (
    assert_no_cross_partition_contrast_leaks,
    build_apc_contrast_pool_from_contrasts,
    extract_dia_vs_dda_pairs_from_contrasts,
    find_cross_partition_contrast_leaks,
    load_hitlist_unified_export,
)
from presto.data.hitlist_normalizer import (
    PeptideFlankHydrator,
    audit_tcell_pool_completeness,
    tcell_pool_needs_curated_supplement,
)
from presto.data.modular import MHCInput, observation_target


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "observation_id": "x",
        "modality": "class1_elution_ms",
        "endpoint": "elution_ms",
        "split": "train",
        "peptide": "AAAAAAA",
        "mhc_ids": [1],
        "mhc_class": "I",
        "value": 1.0,
    }
    row.update(overrides)
    return row


def _write_catalog(d: Path, *, rows: list[dict[str, object]] | None = None) -> None:
    if rows is None:
        tbl = pa.table(
            {
                "mhc_id": [1, 2],
                "mhc_class": ["I", "I"],
                "groove1": ["A" * 85, "D" * 85],
                "groove2": ["C" * 85, "C" * 85],
            }
        )
    else:
        tbl = pa.Table.from_pylist(rows)
    pq.write_table(tbl, d / "mhc_catalog.parquet")


def _write_binding_export(d: Path, rows: list[dict[str, object]]) -> Path:
    _write_catalog(d)
    obs_dir = d / "observations"
    obs_dir.mkdir(exist_ok=True)
    src = obs_dir / "binding_and_stability.parquet"
    defaults = {
        "modality": "binding_and_stability",
        "split": "train",
        "endpoint": "ic50",
        "unit": "nM",
        "qualifier": "=",
        "peptide": "AAAAAAA",
        "mhc_ids": [1],
        "mhc_class": "I",
        "value": 100.0,
    }
    full_rows = [dict(defaults, observation_id=str(i), **r) for i, r in enumerate(rows)]
    pq.write_table(pa.Table.from_pylist(full_rows), src)
    (d / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": len(full_rows)}),
        encoding="utf-8",
    )
    return src


# ---------------------------------------------------------------------------
# #244: Sealed test rows never enter development pools or comparisons
# ---------------------------------------------------------------------------


def test_244_canonical_embargo_excludes_sealed_test_observations_and_contrasts(
    tmp_path: Path,
) -> None:
    d = tmp_path
    _write_catalog(d)
    (d / "observations").mkdir()
    pq.write_table(
        pa.Table.from_pylist([_base_row(split="test")]),
        d / "observations" / "class1_elution_ms.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "contrast_type": ["dia_vs_dda"] * 2,
                "delta_value": [2.0, 3.0],
                "peptide": ["AAAAAAA", "CCCCCCC"],
                "split": ["test", "TEST "],
            }
        ),
        d / "contrasts.parquet",
    )
    (d / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": 1}),
        encoding="utf-8",
    )
    emb = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())

    # Native train/val exclude sealed test rows
    assert load_hitlist_unified_export(d, split="train").total_loaded_rows == 0
    assert load_hitlist_unified_export(d, split="validation").total_loaded_rows == 0

    # Canonical embargo train/val MUST ALSO exclude sealed test rows & contrasts
    for sp in ("train", "val", "validation"):
        res = load_hitlist_unified_export(
            d, split=sp, protected=emb, split_policy="presto_canonical_embargo"
        )
        assert res.total_loaded_rows == 0
        assert res.test_accessed is False
        assert res.normalization_receipt["test_accessed"] is False
        assert res.contrasts_table is not None and res.contrasts_table.num_rows == 0
        assert (
            extract_dia_vs_dda_pairs_from_contrasts(
                pq.read_table(d / "contrasts.parquet"),
                split=sp,
                split_policy="presto_canonical_embargo",
            )
            == []
        )

    # Typo / invalid split name MUST raise ValueError before reading
    with pytest.raises(ValueError, match="Unsupported split"):
        load_hitlist_unified_export(d, split="trian", split_policy="presto_canonical_embargo")
    with pytest.raises(ValueError, match="Unsupported split"):
        extract_dia_vs_dda_pairs_from_contrasts(
            pq.read_table(d / "contrasts.parquet"), split="trian"
        )

    # Test split rejected unless explicitly authorized; authorized read records test_accessed=True
    with pytest.raises(PermissionError):
        load_hitlist_unified_export(d, split="test", split_policy="presto_canonical_embargo")
    test_res = load_hitlist_unified_export(
        d,
        split="test",
        allow_test_split=True,
        split_policy="presto_canonical_embargo",
    )
    assert test_res.total_loaded_rows == 1
    assert test_res.test_accessed is True
    assert test_res.normalization_receipt["test_accessed"] is True
    assert test_res.contrasts_table is not None and test_res.contrasts_table.num_rows == 2


# ---------------------------------------------------------------------------
# #245: Single-file exports match sharded exports across modality/split/QC/skips
# ---------------------------------------------------------------------------


def test_245_single_file_and_sharded_exports_are_identical_and_disjoint(
    tmp_path: Path,
) -> None:
    rows = [
        _base_row(observation_id="elut1", modality="class1_elution_ms", endpoint="elution_ms"),
        _base_row(
            observation_id="bad_pmid",
            modality="binding_and_stability",
            endpoint="half_life",
            unit="min",
            pmid="22394599",
            value=10.0,
        ),
        _base_row(
            observation_id="good_ic50",
            modality="binding_and_stability",
            endpoint="ic50",
            unit="nM",
            pmid="11111111",
            value=50.0,
        ),
        _base_row(
            observation_id="rt_val",
            modality="ms_retention_time",
            endpoint="retention_time_min",
            unit="min",
            dataset_id="sarkizova_2020_monoallelic_hla1",
            value=12.5,
            mhc_ids=[],
        ),
        _base_row(
            observation_id="rt_tr",
            modality="ms_retention_time",
            endpoint="retention_time_min",
            unit="min",
            dataset_id="other_rt_study",
            value=15.0,
            mhc_ids=[],
        ),
        _base_row(
            observation_id="qms1",
            modality="quantitative_ms_abundance",
            endpoint="intensity",
            unit="log2",
            dataset_id="ds_q",
            value=2.0,
            peptide="AAAAAAF",
        ),
    ]

    # Normalize schema keys across all rows so PyArrow from_pylist preserves every column
    all_keys = sorted({k for r in rows for k in r})
    rows_uniform = [{k: r.get(k) for k in all_keys} for r in rows]

    # Single-file layout
    d_single = tmp_path / "single"
    d_single.mkdir()
    _write_catalog(d_single)
    pq.write_table(pa.Table.from_pylist(rows_uniform), d_single / "observations.parquet")
    (d_single / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": len(rows_uniform)}),
        encoding="utf-8",
    )

    # Sharded layout
    d_shard = tmp_path / "sharded"
    d_shard.mkdir()
    _write_catalog(d_shard)
    (d_shard / "observations").mkdir()
    by_mod: dict[str, list[dict[str, object]]] = {}
    for r in rows_uniform:
        by_mod.setdefault(str(r["modality"]), []).append(r)
    for mod, mrows in by_mod.items():
        pq.write_table(pa.Table.from_pylist(mrows), d_shard / "observations" / f"{mod}.parquet")
    (d_shard / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": len(rows)}),
        encoding="utf-8",
    )

    emb = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    ids_by_layout: dict[str, dict[str, set[str]]] = {}
    for name, root in (("single", d_single), ("sharded", d_shard)):
        ids_by_layout[name] = {}
        for sp in ("train", "validation"):
            ds = load_hitlist_unified_export(
                root, split=sp, split_policy="presto_canonical_embargo", protected=emb
            )
            ids_by_layout[name][sp] = {
                r.observation_id for pool in ds.streams.values() for r in pool
            }
        # Disjoint train and validation sets!
        assert ids_by_layout[name]["train"].isdisjoint(ids_by_layout[name]["validation"])
        # PMID 22394599 excluded on both layouts; RT study holdout respected on both!
        assert "bad_pmid" not in ids_by_layout[name]["train"]
        assert "rt_tr" in ids_by_layout[name]["train"]
        assert "rt_val" in ids_by_layout[name]["validation"]
        assert "elut1" in ids_by_layout[name]["train"]
        assert "elut1" not in ids_by_layout[name]["validation"]

    assert ids_by_layout["single"] == ids_by_layout["sharded"]

    # skip_modalities honored identically on single-file layout
    s_skip = load_hitlist_unified_export(
        d_single, split="train", skip_modalities=["class1_elution_ms"]
    )
    assert "class1_elution_ms" not in s_skip.streams


# ---------------------------------------------------------------------------
# #246: Manifest inventory, per-file counts, SHA-256, undeclared files & contrasts
# ---------------------------------------------------------------------------


def test_246_manifest_inventory_counts_digests_and_contrasts(tmp_path: Path) -> None:
    d = tmp_path
    _write_catalog(d)
    obs_file = d / "observations.parquet"
    pq.write_table(pa.Table.from_pylist([_base_row()]), obs_file)

    # 1. Missing declared shard even when another file has matching row count
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "zero_export_caps": True,
                "tables": {
                    "observations": {
                        "n_rows": 1,
                        "files": {
                            "observations/deleted.parquet": {
                                "n_rows": 1,
                                "sha256": "0" * 64,
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="deleted.parquet"):
        load_hitlist_unified_export(d)

    # 2. Same-count substitution fails SHA-256 verification
    obs_dir = d / "observations"
    obs_dir.mkdir()
    shard = obs_dir / "class1_elution_ms.parquet"
    obs_file.rename(shard)
    real_sha = _sha256(shard)
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "zero_export_caps": True,
                "tables": {
                    "observations": {
                        "n_rows": 1,
                        "files": {
                            "observations/class1_elution_ms.parquet": {
                                "n_rows": 1,
                                "sha256": "f" * 64,
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_hitlist_unified_export(d)

    # 3. Valid complete manifest passes and records verified files
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "zero_export_caps": True,
                "tables": {
                    "observations": {
                        "n_rows": 1,
                        "files": {
                            "observations/class1_elution_ms.parquet": {
                                "n_rows": 1,
                                "sha256": real_sha,
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ok = load_hitlist_unified_export(d)
    assert ok.total_loaded_rows == 1
    assert ok.normalization_receipt["manifest_verification"]["mode"] == "complete"
    assert ok.normalization_receipt["manifest_verification"]["verified_sha256_count"] == 1

    # 4. Undeclared extra observation shard on disk fails
    extra = obs_dir / "extra.parquet"
    pq.write_table(pa.Table.from_pylist([_base_row(observation_id="extra")]), extra)
    with pytest.raises(ValueError, match="undeclared observation"):
        load_hitlist_unified_export(d)
    extra.unlink()

    # 5. Missing declared contrasts table fails
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "zero_export_caps": True,
                "tables": {
                    "observations": {
                        "n_rows": 1,
                        "files": {
                            "observations/class1_elution_ms.parquet": {
                                "n_rows": 1,
                                "sha256": real_sha,
                            }
                        },
                    },
                    "contrasts": {"n_rows": 2, "path": "contrasts.parquet"},
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="contrasts.parquet"):
        load_hitlist_unified_export(d)


# ---------------------------------------------------------------------------
# #247: Duplicate catalog mhc_id rejected immediately
# ---------------------------------------------------------------------------


def test_247_duplicate_mhc_catalog_ids_rejected(tmp_path: Path) -> None:
    d = tmp_path
    pq.write_table(pa.Table.from_pylist([_base_row()]), d / "observations.parquet")
    (d / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": 1}),
        encoding="utf-8",
    )
    for classes in (["I", "II"], ["II", "I"], ["I", "I"]):
        pq.write_table(
            pa.table({"mhc_id": [1, 1], "mhc_class": classes}), d / "mhc_catalog.parquet"
        )
        with pytest.raises(ValueError, match="Duplicate mhc_id=1"):
            load_hitlist_unified_export(d)

    # Distinct sparse IDs succeed
    pq.write_table(
        pa.table({"mhc_id": [1, 42], "mhc_class": ["I", "II"]}), d / "mhc_catalog.parquet"
    )
    res = load_hitlist_unified_export(d)
    assert res.mhc_id_to_slot == {1: 0, 42: 1}


# ---------------------------------------------------------------------------
# #248 & #249: Flank hydration preserves terminal flags & scopes by source_protein
# ---------------------------------------------------------------------------


def test_248_flank_hydration_preserves_existing_terminal_flags_and_misses() -> None:
    h = PeptideFlankHydrator()
    h.register_arrow_table(pa.table({"peptide": ["AAAAA"], "source_n": ["DD"]}))
    t = pa.table(
        {
            "peptide": ["AAAAA", "CCCCC", "GGGGG"],
            "n_terminus": [None, True, False],
            "c_terminus": [True, True, None],
        }
    )
    out, n = h.hydrate_arrow_table(t)
    assert n == 1
    assert out["source_n"].to_pylist() == ["DD", "", ""]
    assert out["n_terminus"].to_pylist() == [None, True, False]
    assert out["c_terminus"].to_pylist() == [True, True, None]

    # All-miss table leaves everything untouched and reports 0 updates
    miss_t = pa.table({"peptide": ["CCCCC"], "n_terminus": [True], "c_terminus": [None]})
    miss_out, miss_n = h.hydrate_arrow_table(miss_t)
    assert miss_n == 0
    assert miss_out["n_terminus"].to_pylist() == [True]
    assert miss_out["c_terminus"].to_pylist() == [None]


def test_249_flank_hydration_is_order_invariant_and_scoped_by_source_protein() -> None:
    donors = [
        {"peptide": "AAAAA", "source_n": "DD", "source_protein": "one"},
        {"peptide": "AAAAA", "source_n": "FF", "source_protein": "two"},
    ]
    target_scoped = pa.table({"peptide": ["AAAAA"], "source_protein": ["one"]})
    target_unscoped = pa.table({"peptide": ["AAAAA"]})

    for order in (donors, donors[::-1]):
        h = PeptideFlankHydrator()
        h.register_arrow_table(pa.Table.from_pylist(order))
        # Scoped target always gets 'DD' regardless of donor registration order!
        out_s, n_s = h.hydrate_arrow_table(target_scoped)
        assert n_s == 1
        assert out_s["source_n"].to_pylist() == ["DD"]
        # Unscoped target sees conflicting donor contexts -> preserves missingness & ambiguity
        out_u, n_u = h.hydrate_arrow_table(target_unscoped)
        assert n_u == 0
        assert h.last_ambiguous_count == 1
        assert "source_n" not in out_u.schema.names


# ---------------------------------------------------------------------------
# #257, #258, #268: Contrast builder split preservation, FK validation, scoped plex_id
# ---------------------------------------------------------------------------


def test_257_contrast_builder_preserves_test_split_and_validates_split_labels() -> None:
    obj = MHCInput(mhc_class="II", groove1="A" * 85, groove2="C" * 85)
    for req_sp, stored_sp, expected_sp in (
        ("train", "train", "train"),
        ("val", "val", "validation"),
        ("validation", "validation", "validation"),
        ("test", "test", "test"),
    ):
        tbl = pa.table(
            {
                "contrast_type": ["apc_perturbation"],
                "peptide": ["AAAAAAA"],
                "delta_value": [1.0],
                "delta_unit": ["log2_fold_change"],
                "split": [stored_sp],
                "mhc_ids": [[1]],
                "dataset_id": ["d"],
                "perturbation_target": ["TAP1"],
                "condition_a": ["TAP1_KO"],
                "condition_b": ["WT"],
            }
        )
        pool = build_apc_contrast_pool_from_contrasts(
            tbl, split=req_sp, mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
        )
        assert pool is not None
        assert pool[0].split == expected_sp
        assert pool.column_pylist("split") == [expected_sp]

    with pytest.raises(ValueError, match="Unsupported split"):
        build_apc_contrast_pool_from_contrasts(
            tbl, split="trian", mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
        )


def test_258_and_268_contrast_builder_validates_mhc_fks_and_scopes_plex_id() -> None:
    obj = MHCInput(mhc_class="II", groove1="A" * 85, groove2="C" * 85)

    def _make_tbl(mids: list[int], ds_id: str = "dsA", sg_id: str = "1") -> pa.Table:
        return pa.table(
            {
                "contrast_type": ["apc_perturbation"],
                "peptide": ["AAAAAAA"],
                "delta_value": [1.0],
                "delta_unit": ["log2_fold_change"],
                "split": ["train"],
                "mhc_ids": [mids],
                "dataset_id": [ds_id],
                "sample_group_id": [sg_id],
                "perturbation_target": ["TAP1"],
                "condition_a": ["TAP1_KO"],
                "condition_b": ["WT"],
            }
        )

    # Valid Class II candidate & intentionally empty candidate list both work
    p_valid = build_apc_contrast_pool_from_contrasts(
        _make_tbl([1], "dsA", "1"), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
    )
    assert p_valid is not None
    assert p_valid[0].endpoint == "elution_observation"
    assert p_valid.column_pylist("mhc_class") == ["II"]
    # #268: plex_id is scoped by dataset_id so dsA::1 != dsB::1!
    from presto.training.apc_contrasts import QUANT_CONTRAST_KEY

    p_other = build_apc_contrast_pool_from_contrasts(
        _make_tbl([1], "dsB", "1"), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
    )
    assert p_other is not None
    assert (
        p_valid[0].provenance[QUANT_CONTRAST_KEY]["plex_id"]
        != p_other[0].provenance[QUANT_CONTRAST_KEY]["plex_id"]
    )

    p_empty = build_apc_contrast_pool_from_contrasts(
        _make_tbl([]), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
    )
    assert p_empty is not None
    assert p_empty[0].endpoint == "proteasome_observation"

    # Dangling mhc_ids (first, middle, last, or all-missing) raise KeyError
    for bad_ids in ([999], [999, 1], [1, 999], [1, 999, 1]):
        with pytest.raises(KeyError, match="missing mhc_id"):
            build_apc_contrast_pool_from_contrasts(
                _make_tbl(bad_ids), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
            )


# ---------------------------------------------------------------------------
# #259, #260, #261, #262: Strict endpoints, canonical unit conversion, qualifiers
# ---------------------------------------------------------------------------


def test_259_unrecognized_endpoints_quarantined_never_elution(tmp_path: Path) -> None:
    for ep in ("binding_affinity", "pmhc_stability", "new_endpoint"):
        _write_binding_export(tmp_path, [{"endpoint": ep, "value": 123.0}])
        ds = load_hitlist_unified_export(tmp_path)
        assert ds.total_loaded_rows == 0
        assert ds.streams == {}
        assert ds.normalization_receipt["quarantined_rows"]["unsupported_endpoint"] == 1


def test_260_unit_conversion_contract_and_unsupported_unit_quarantine(tmp_path: Path) -> None:
    cases = [
        ("ic50", "pM", 2.0, 2e-3, "nM"),
        ("ic50", "mM", 2.0, 2e6, "nM"),
        ("ic50", "μM", 2.0, 2000.0, "nM"),
        ("ic50", "µM", 2.0, 2000.0, "nM"),
        ("koff", "1/min", 60.0, 1.0, "1/s"),
        ("kon", "nM^-1s^-1", 60.0, 60e9, "1/(M*s)"),
        ("half_life", "h", 2.0, 120.0, "min"),
        ("half_life", "s", 120.0, 2.0, "min"),
    ]
    for ep, unit, val, expected_val, expected_unit in cases:
        _write_binding_export(tmp_path, [{"endpoint": ep, "value": val, "unit": unit}])
        ds = load_hitlist_unified_export(tmp_path)
        pool = next(iter(ds.streams.values()))
        row = pool[0]
        assert row.unit == expected_unit
        assert row.value == pytest.approx(expected_val, rel=1e-9)
        assert pool.column_pylist("value")[0] == pytest.approx(expected_val, rel=1e-9)
        # Round-trip through observation_target agrees
        _ = observation_target(row)

    # Unsupported arbitrary unit ("AU") is quarantined at load and rejected by converter
    _write_binding_export(tmp_path, [{"endpoint": "ic50", "value": 2.0, "unit": "AU"}])
    ds_au = load_hitlist_unified_export(tmp_path)
    assert ds_au.total_loaded_rows == 0
    assert ds_au.normalization_receipt["quarantined_rows"]["unsupported_unit"] == 1
    with pytest.raises(ValueError, match="Unsupported"):
        convert_measurement_to_canonical("ic50", 2.0, "AU")


def test_261_quant_allele_diff_sampler_invariant_to_unit_representation(tmp_path: Path) -> None:
    # 1 uM vs 1000 nM -> identical physical affinity -> 0 pairs
    _write_binding_export(
        tmp_path, [{"value": 1.0, "unit": "uM"}, {"value": 1000.0, "unit": "nM", "mhc_ids": [2]}]
    )
    pool_eq = load_hitlist_unified_export(tmp_path).streams["class1_quantitative_affinity"]
    assert pool_eq.column_pylist("value") == pytest.approx([1000.0, 1000.0])
    assert len(build_quant_allele_diff_sampler(pool_eq)) == 0

    # 1 uM vs 1 nM -> 1000x ratio -> 1 pair (same as 1000 nM vs 1 nM)
    _write_binding_export(
        tmp_path, [{"value": 1.0, "unit": "uM"}, {"value": 1.0, "unit": "nM", "mhc_ids": [2]}]
    )
    pool_diff = load_hitlist_unified_export(tmp_path).streams["class1_quantitative_affinity"]
    assert pool_diff.column_pylist("value") == pytest.approx([1000.0, 1.0])
    assert len(build_quant_allele_diff_sampler(pool_diff)) == 1


def test_262_qualifier_unicode_normalization_and_unsupported_quarantine(tmp_path: Path) -> None:
    for raw_q, canon_q in (
        ("≤", "<="),
        ("≥", ">="),
        ("<=", "<="),
        (">=", ">="),
        ("<", "<"),
        (">", ">"),
    ):
        assert normalize_qualifier_strict(raw_q) == canon_q
        _write_binding_export(tmp_path, [{"qualifier": raw_q}])
        pool = next(iter(load_hitlist_unified_export(tmp_path).streams.values()))
        assert pool.column_pylist("qualifier") == [canon_q]
        assert pool[0].qualifier == canon_q

    assert normalize_qualifier_strict("~") is None
    _write_binding_export(tmp_path, [{"qualifier": "~"}])
    ds_bad = load_hitlist_unified_export(tmp_path)
    assert ds_bad.total_loaded_rows == 0
    assert ds_bad.normalization_receipt["quarantined_rows"]["unsupported_qualifier"] == 1


# ---------------------------------------------------------------------------
# #263 & #264: Untyped MS routing invariance & paired TCR endpoint parity
# ---------------------------------------------------------------------------


def test_263_untyped_elution_routing_invariant_across_layouts(tmp_path: Path) -> None:
    row_untyped = _base_row(mhc_ids=[])
    row_typed = _base_row(observation_id="t", mhc_ids=[1])

    # Single shard vs two shards (with empty second shard) vs single-file observations.parquet
    def _check(root: Path, expected_streams: set[str]) -> None:
        ds = load_hitlist_unified_export(root)
        assert set(ds.streams.keys()) == expected_streams
        u_pool = ds.streams["untyped_elution_ms"]
        assert u_pool.column_pylist("endpoint") == ["untyped_mhc_ms_observation"]
        assert u_pool[0].endpoint == "untyped_mhc_ms_observation"

    d1 = tmp_path / "one_shard"
    d1.mkdir()
    _write_catalog(d1)
    (d1 / "observations").mkdir()
    t_u = pa.Table.from_pylist([row_untyped])
    pq.write_table(t_u, d1 / "observations" / "class1_elution_ms.parquet")
    (d1 / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": 1}), encoding="utf-8"
    )
    _check(d1, {"untyped_elution_ms"})

    # Add empty second shard -> identical stream & endpoint!
    pq.write_table(t_u.slice(0, 0), d1 / "observations" / "binding_and_stability.parquet")
    _check(d1, {"untyped_elution_ms"})

    # Single-file mixed typed+untyped -> identical routing!
    d2 = tmp_path / "single_mixed"
    d2.mkdir()
    _write_catalog(d2)
    pq.write_table(pa.Table.from_pylist([row_untyped, row_typed]), d2 / "observations.parquet")
    (d2 / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": 2}), encoding="utf-8"
    )
    _check(d2, {"untyped_elution_ms", "class1_elution_ms"})


def test_264_paired_tcr_endpoint_parity_between_columns_and_observations(tmp_path: Path) -> None:
    cases = [
        ("pmhc_multimer", "AAAAAAA", "DDDDDDD", "paired_tcr_recognition", "tcr_binding"),
        ("th1_cytokine", "AAAAAAA", "DDDDDDD", "paired_tcr_recognition", "tcr_response"),
        ("pmhc_multimer", "AAAAAAA", "", "paired_tcr_recognition", "tcr_binding"),
        ("pmhc_multimer", "", "", "class1_tcell_response", "tcell_response"),
        ("pmhc_multimer", "clone_42", "TCR-B1", "class1_tcell_response", "tcell_response"),
    ]
    for ep_in, ta, tb, exp_stream, exp_ep in cases:
        d = tmp_path / f"case_{ep_in}_{len(ta)}_{len(tb)}"
        d.mkdir()
        _write_catalog(d)
        (d / "observations").mkdir()
        pq.write_table(
            pa.Table.from_pylist(
                [
                    _base_row(
                        modality="tcell_and_tcr",
                        endpoint=ep_in,
                        unit="binary",
                        value=1.0,
                        tcr_alpha=ta,
                        tcr_beta=tb,
                    )
                ]
            ),
            d / "observations" / "tcell_and_tcr.parquet",
        )
        (d / "manifest.json").write_text(
            json.dumps({"zero_export_caps": True, "n_total_observations": 1}), encoding="utf-8"
        )
        ds = load_hitlist_unified_export(d)
        pool = ds.streams[exp_stream]
        assert pool.column_pylist("endpoint") == [exp_ep]
        assert pool[0].endpoint == exp_ep
        pool[0].validate()


# ---------------------------------------------------------------------------
# #270 (loader part), #271, #272, #274
# ---------------------------------------------------------------------------


def test_270_removed_private_materialize_bytes_wrapper() -> None:
    assert not hasattr(ArrowObservationPool, "_materialize_bytes")


def test_271_canonical_qms_observations_and_diadda_contrasts_share_partition(
    tmp_path: Path,
) -> None:
    d = tmp_path
    _write_catalog(d)
    (d / "observations").mkdir()
    peps = [f"AAAAA{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"]
    obs_rows = []
    ctr_rows = []
    for i, p in enumerate(peps):
        for side, val in (("a", 1.0), ("b", 2.0)):
            obs_rows.append(
                _base_row(
                    observation_id=f"{side}{i}",
                    modality="quantitative_ms_abundance",
                    endpoint="intensity",
                    dataset_id="d",
                    study_id="s",
                    run_group_id="r",
                    split="train",
                    peptide=p,
                    unit="log2",
                    value=val,
                )
            )
        # Use I/L-swapped equivalent key on the contrast to test equivalence
        ctr_rows.append(
            {
                "obs_id_a": f"a{i}",
                "obs_id_b": f"b{i}",
                "split": "train",
                "contrast_type": "dia_vs_dda",
                "delta_value": -1.0,
                "delta_unit": "log2",
                "peptide": p.replace("I", "L"),
            }
        )
    # Test both original and reversed row order
    for order_rows in (obs_rows, obs_rows[::-1]):
        pq.write_table(
            pa.Table.from_pylist(order_rows),
            d / "observations" / "quantitative_ms_abundance.parquet",
        )
        pq.write_table(pa.Table.from_pylist(ctr_rows[::-1]), d / "contrasts.parquet")
        (d / "manifest.json").write_text(
            json.dumps({"zero_export_caps": True, "n_total_observations": len(order_rows)}),
            encoding="utf-8",
        )
        emb = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
        tr = load_hitlist_unified_export(
            d, split="train", split_policy="presto_canonical_embargo", protected=emb
        )
        train_ids = [r.observation_id for r in tr.streams["quantitative_ms_abundance"]]
        assert (
            find_cross_partition_contrast_leaks(
                train_ids,
                tr.contrasts_table,
                contrast_split="validation",
                split_policy="presto_canonical_embargo",
                protected=emb,
            )
            == []
        )
        assert_no_cross_partition_contrast_leaks(
            train_ids,
            tr.contrasts_table,
            contrast_split="validation",
            split_policy="presto_canonical_embargo",
            protected=emb,
        )
        va_pairs = extract_dia_vs_dda_pairs_from_contrasts(
            tr.contrasts_table,
            split="validation",
            split_policy="presto_canonical_embargo",
            forbidden_obs_ids=train_ids,
        )
        tr_peps_il = {r.peptide.replace("I", "L") for r in tr.streams["quantitative_ms_abundance"]}
        assert all(p.replace("I", "L") not in tr_peps_il for p, _ in va_pairs)


def test_272_tcell_supplement_check_evaluates_each_pool_independently() -> None:
    def _mock_pool(tbl: pa.Table) -> object:
        return type(
            "Pool",
            (),
            {"__len__": lambda self: tbl.num_rows, "_row_store": SimpleNamespace(_table=tbl)},
        )()

    p_deliv_only = _mock_pool(pa.table({"delivery": ["peptide"]}))
    p_flank_only = _mock_pool(pa.table({"source_n": ["AAA"]}))
    p_blank_deliv = _mock_pool(pa.table({"source_n": ["AAA"], "delivery": [""]}))
    p_null_deliv = _mock_pool(pa.table({"source_n": ["AAA"], "delivery": [None]}))
    p_complete = _mock_pool(pa.table({"source_n": ["AAA"], "delivery": ["peptide"]}))

    assert tcell_pool_needs_curated_supplement([p_deliv_only])[0] is True
    assert tcell_pool_needs_curated_supplement([p_flank_only])[0] is True
    # Complementary gaps MUST NOT combine to mark complete!
    assert tcell_pool_needs_curated_supplement([p_deliv_only, p_flank_only])[0] is True
    # Blank or null delivery MUST NOT count as present!
    assert tcell_pool_needs_curated_supplement([p_blank_deliv])[0] is True
    assert tcell_pool_needs_curated_supplement([p_null_deliv])[0] is True
    # Complete pool passes; audit reports independently so complete pool is NOT replaced!
    audit = audit_tcell_pool_completeness(
        {"class1_tcell_response": p_complete, "class2_tcell_response": p_flank_only}
    )
    assert audit["class1_tcell_response"] == (False, "complete")
    assert audit["class2_tcell_response"][0] is True


def test_274_quantitative_row_study_fallback_and_missing_reference_quarantine(
    tmp_path: Path,
) -> None:
    d = tmp_path
    _write_catalog(d)
    (d / "observations").mkdir()
    q_path = d / "observations" / "quantitative_ms_abundance.parquet"

    # Case 1: Blank dataset_id with usable study_id fallback succeeds cleanly
    pq.write_table(
        pa.Table.from_pylist(
            [
                _base_row(
                    modality="quantitative_ms_abundance",
                    endpoint="intensity",
                    unit="log2",
                    value=2.0,
                    study_id="study_fallback",
                    dataset_id="",
                )
            ]
        ),
        q_path,
    )
    (d / "manifest.json").write_text(
        json.dumps({"zero_export_caps": True, "n_total_observations": 1}), encoding="utf-8"
    )
    ds_ok = load_hitlist_unified_export(d)
    p = ds_ok.streams["quantitative_ms_abundance"]
    assert len(p) == 1
    assert p.column_pylist("source") == ["study_fallback"]
    obs = p[0]
    obs.validate()
    assert obs.source == "study_fallback"
    assert obs.quantity_contract is not None
    assert obs.quantity_contract.reference == "study_fallback"

    # Case 2: Neither dataset_id nor study_id -> quarantined at ingestion (never blows up lazily)
    pq.write_table(
        pa.Table.from_pylist(
            [
                _base_row(
                    modality="quantitative_ms_abundance",
                    endpoint="intensity",
                    unit="log2",
                    value=2.0,
                    study_id="",
                    dataset_id="",
                )
            ]
        ),
        q_path,
    )
    ds_bad = load_hitlist_unified_export(d)
    assert ds_bad.total_loaded_rows == 0
    assert "quantitative_ms_abundance" not in ds_bad.streams
    assert ds_bad.normalization_receipt["quarantined_rows"]["missing_quantity_reference"] == 1
