"""Regression tests for loader/contrast audit invariants (#244, #248-#249, #257-#272).

Covers shared Arrow/contrast/flank/unit/qualifier/T-cell audit contracts used by
Hitlist v2 open_release loading (end-to-end v2 loader audit coverage lives in
``tests/test_hitlist_v2_open_release_loader.py``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pytest

from presto.data.arrow_pool import (
    ArrowObservationPool,
    build_quant_allele_diff_sampler,
    convert_measurement_to_canonical,
    normalize_qualifier_strict,
)
from presto.data.corpus_loader import (
    _build_columnar_arrow_pool,
    assert_no_cross_partition_contrast_leaks,
    build_apc_contrast_pool_from_contrasts,
    extract_dia_vs_dda_pairs_from_contrasts,
    find_cross_partition_contrast_leaks,
)
from presto.data.embargo import ClassSeparatedProtectedIndex
from presto.data.hitlist_normalizer import (
    PeptideFlankHydrator,
    audit_tcell_pool_completeness,
    tcell_pool_needs_curated_supplement,
)
from presto.data.modular import MHCInput, observation_target


# ---------------------------------------------------------------------------
# #244: Sealed test contrasts never enter development partitions
# ---------------------------------------------------------------------------


def test_244_extract_dia_vs_dda_excludes_sealed_test_and_validates_split() -> None:
    ctr = pa.table(
        {
            "contrast_type": ["dia_vs_dda"] * 2,
            "delta_value": [2.0, 3.0],
            "peptide": ["AAAAAAA", "CCCCCCC"],
            "split": ["test", "TEST "],
        }
    )
    for sp in ("train", "val", "validation"):
        assert (
            extract_dia_vs_dda_pairs_from_contrasts(
                ctr, split=sp, split_policy="presto_canonical_embargo"
            )
            == []
        )
    with pytest.raises(ValueError, match="Unsupported split"):
        extract_dia_vs_dda_pairs_from_contrasts(ctr, split="trian")
    with pytest.raises(PermissionError):
        extract_dia_vs_dda_pairs_from_contrasts(ctr, split="test")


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
        out_s, n_s = h.hydrate_arrow_table(target_scoped)
        assert n_s == 1
        assert out_s["source_n"].to_pylist() == ["DD"]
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

    p_valid = build_apc_contrast_pool_from_contrasts(
        _make_tbl([1], "dsA", "1"), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
    )
    assert p_valid is not None
    assert p_valid[0].endpoint == "elution_observation"
    assert p_valid.column_pylist("mhc_class") == ["II"]
    from presto.training.v8_helpers import QUANT_CONTRAST_KEY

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

    for mids in ([999], [1, 999], [None]):
        with pytest.raises(KeyError, match="arm B.*missing mhc_id"):
            build_apc_contrast_pool_from_contrasts(
                _make_tbl([1]).append_column("arm_b_mhc_ids", pa.array([mids])),
                mhc_by_id={1: obj},
                mhc_tuple=(obj,),
                id_to_slot={1: 0},
            )
    pair = _make_tbl([1]).append_column("arm_b_mhc_ids", pa.array([[2]]))
    asymmetric = build_apc_contrast_pool_from_contrasts(
        pa.concat_tables([pair, pair]),
        mhc_by_id={1: obj, 2: obj},
        mhc_tuple=(obj, obj),
        id_to_slot={1: 0, 2: 1},
    )
    assert asymmetric is not None and len(asymmetric) == 2

    for bad_ids in ([None], [999], [999, 1], [1, 999], [1, 999, 1]):
        with pytest.raises(KeyError, match="missing mhc_id"):
            build_apc_contrast_pool_from_contrasts(
                _make_tbl(bad_ids), mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
            )


# ---------------------------------------------------------------------------
# #260, #261, #262: Canonical unit conversion, AlleleDiff unit invariance, qualifiers
# ---------------------------------------------------------------------------


def test_260_and_261_unit_conversion_and_quant_allele_diff_invariance() -> None:
    m1 = MHCInput(mhc_class="I", groove1="A" * 85, groove2="C" * 85)
    m2 = MHCInput(mhc_class="I", groove1="D" * 85, groove2="C" * 85)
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
        cv, cu = convert_measurement_to_canonical(ep, val, unit)
        assert cu == expected_unit
        assert cv == pytest.approx(expected_val, rel=1e-9)
        tbl = pa.table(
            {
                "observation_id": ["0"],
                "modality": ["binding_and_stability"],
                "split": ["train"],
                "endpoint": [ep],
                "unit": [unit],
                "qualifier": ["="],
                "peptide": ["AAAAAAA"],
                "mhc_ids": pa.array([[1]], type=pa.list_(pa.int32())),
                "mhc_class": ["I"],
                "value": [val],
            }
        )
        pool = _build_columnar_arrow_pool(
            tbl,
            mhc_objs=(m1, m2),
            mhc_id_to_slot={1: 0, 2: 1},
            total_in_shard=1,
            stream_name="class1_quantitative_affinity",
        )
        assert pool[0].unit == expected_unit
        assert pool[0].value == pytest.approx(expected_val, rel=1e-9)
        assert pool.column_pylist("value")[0] == pytest.approx(expected_val, rel=1e-9)
        _ = observation_target(pool[0])

    with pytest.raises(ValueError, match="Unsupported"):
        convert_measurement_to_canonical("ic50", 2.0, "AU")

    # 1 uM vs 1000 nM -> identical physical affinity -> 0 pairs; 1 uM vs 1 nM -> 1 pair
    for vals, units, expected_pairs in (
        ([1.0, 1000.0], ["uM", "nM"], 0),
        ([1.0, 1.0], ["uM", "nM"], 1),
    ):
        tbl = pa.table(
            {
                "observation_id": ["0", "1"],
                "modality": ["binding_and_stability"] * 2,
                "split": ["train", "train"],
                "endpoint": ["ic50", "ic50"],
                "unit": units,
                "qualifier": ["=", "="],
                "peptide": ["AAAAAAA", "AAAAAAA"],
                "mhc_ids": pa.array([[1], [2]], type=pa.list_(pa.int32())),
                "mhc_class": ["I", "I"],
                "value": vals,
            }
        )
        pool = _build_columnar_arrow_pool(
            tbl,
            mhc_objs=(m1, m2),
            mhc_id_to_slot={1: 0, 2: 1},
            total_in_shard=2,
            stream_name="class1_quantitative_affinity",
        )
        assert len(build_quant_allele_diff_sampler(pool)) == expected_pairs


def test_262_qualifier_unicode_normalization() -> None:
    for raw_q, canon_q in (
        ("≤", "<="),
        ("≥", ">="),
        ("<=", "<="),
        (">=", ">="),
        ("<", "<"),
        (">", ">"),
    ):
        assert normalize_qualifier_strict(raw_q) == canon_q
    assert normalize_qualifier_strict("~") is None


# ---------------------------------------------------------------------------
# #270, #271, #272
# ---------------------------------------------------------------------------


def test_270_removed_private_materialize_bytes_wrapper() -> None:
    assert not hasattr(ArrowObservationPool, "_materialize_bytes")


def test_271_cross_partition_contrast_leak_detection() -> None:
    peps = [f"AAAAA{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"]
    ctr_rows = [
        {
            "obs_id_a": f"a{i}",
            "obs_id_b": f"b{i}",
            "split": "train",
            "contrast_type": "dia_vs_dda",
            "delta_value": -1.0,
            "delta_unit": "log2",
            "peptide": p.replace("I", "L"),
        }
        for i, p in enumerate(peps)
    ]
    ctr_tbl = pa.Table.from_pylist(ctr_rows)
    emb = ClassSeparatedProtectedIndex(cls1_peptides=set(), cls2_peptides=set())
    va_pairs = extract_dia_vs_dda_pairs_from_contrasts(
        ctr_tbl, split="validation", split_policy="presto_canonical_embargo"
    )
    va_peps = {p for p, _ in va_pairs}
    train_ids = [f"a{i}" for i, p in enumerate(peps) if p.replace("I", "L") not in va_peps]
    assert (
        find_cross_partition_contrast_leaks(
            train_ids,
            ctr_tbl,
            contrast_split="validation",
            split_policy="presto_canonical_embargo",
            protected=emb,
        )
        == []
    )
    assert_no_cross_partition_contrast_leaks(
        train_ids,
        ctr_tbl,
        contrast_split="validation",
        split_policy="presto_canonical_embargo",
        protected=emb,
    )
    # Injecting a leaked obs_id from a validation peptide MUST be caught!
    leaked_ids = [f"a{i}" for i in range(len(peps))]
    if va_peps:
        with pytest.raises(ValueError, match="Cross-partition contrast leakage"):
            assert_no_cross_partition_contrast_leaks(
                leaked_ids,
                ctr_tbl,
                contrast_split="validation",
                split_policy="presto_canonical_embargo",
                protected=emb,
            )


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
    assert tcell_pool_needs_curated_supplement([p_deliv_only, p_flank_only])[0] is True
    assert tcell_pool_needs_curated_supplement([p_blank_deliv])[0] is True
    assert tcell_pool_needs_curated_supplement([p_null_deliv])[0] is True
    audit = audit_tcell_pool_completeness(
        {"class1_tcell_response": p_complete, "class2_tcell_response": p_flank_only}
    )
    assert audit["class1_tcell_response"] == (False, "complete")
    assert audit["class2_tcell_response"][0] is True


def test_species_holdout_applies_to_both_contrast_arms() -> None:
    from presto.data.corpus_loader import _holdout_species_keep_mask
    from presto.data.hitlist_v2_loader import _join_contrast_arm_b_columns

    samples = pa.table(
        {
            "sample_id": [1, 2, 3],
            "mhc_ids": [[1], [2], []],
            "species_mhc": ["human", "human", "Canis familiaris"],
        }
    )
    pairs = pa.table({"sample_id_b": [1, 2, 3], "mhc_ids": [[1], [1], [1]]})
    joined = _join_contrast_arm_b_columns(pairs, samples)
    mask = _holdout_species_keep_mask(joined, excluded_mhc_ids={2}, exclude_prefixes=("canis",))
    assert mask.to_pylist() == [True, False, False]


def test_cached_contrast_plans_preserve_arm_order_labels_and_rejections() -> None:
    from unittest.mock import patch
    from presto.data import corpus_loader
    from presto.training.helpers import QUANT_CONTRAST_KEY

    obj = MHCInput(mhc_class="II", groove1="A" * 85, groove2="C" * 85)
    table = pa.table(
        {
            "contrast_id": list("abcde"),
            "contrast_type": ["thermal_ramp"] * 5,
            "perturbation_mode": ["none"] * 5,
            "perturbation_target": ["temperature"] * 5,
            "delta_value": [1.0, 2.0, 3.0, 4.0, 5.0],
            "delta_unit": ["log2_fc"] * 5,
            "peptide": ["AAAAAAA", "CCCCCCC", "DDDDDDD", "EEEEEEE", "FFFFFFF"],
            "mhc_ids": [[1]] * 5,
            "temperature_c": [55.0, 37.0, 37.0, 55.0, 37.0],
            "arm_b_temperature_c": [37.0, 37.0, 55.0, 37.0, 37.0],
        }
    )
    with patch.object(
        corpus_loader, "resolve_contrast_plan", wraps=corpus_loader.resolve_contrast_plan
    ) as resolve:
        for call in (1, 2):
            pool = build_apc_contrast_pool_from_contrasts(
                table, mhc_by_id={1: obj}, mhc_tuple=(obj,), id_to_slot={1: 0}
            )
            assert pool is not None and len(pool) == 3
            assert resolve.call_count == 3 * call
            assert pool.stats["drop_reasons"] == {"non_perturbation_none_mode": 2}
            rows = [pool[i] for i in range(3)]
            assert [r.observation_id for r in rows] == ["a", "c", "d"]
            labels = [r.provenance[QUANT_CONTRAST_KEY] for r in rows]
            assert [q["target_log2_fc"] for q in labels] == [1.0, 3.0, 4.0]
            assert [q["control_preparation"]["temperature_c"] for q in labels] == [37.0, 55.0, 37.0]
