"""Tests for Hitlist v17 affinity_mixed admission, interval Tobit NLL, and v2 loader guards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.arrow_pool import build_quant_allele_diff_sampler
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    load_hitlist_v2_release,
)
from presto.data.measurement_curation import (
    apply_curated_band_intervals,
    screen_v2_pmhc_censoring,
)
from presto.data.modular import AssayMethod, Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config, resolve_binding_output_head
from presto.training.famo import endpoint_family
from presto.training.isolated_assay_eval import compute_isolated_affinity_metrics
from presto.training.train_v8 import (
    _build_v8_plan,
    _compute_v8_chunk,
    heteroscedastic_tobit_loss,
)


def _g1_a() -> str:
    return (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )


def _g2_a() -> str:
    return (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLEN"
        "GKETLQR"
    )


def _g1_dr() -> str:
    return "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"


def _g2_dr() -> str:
    return (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRRV"
    )


def _make_v17_synthetic_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1, 2, 3], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "HLA-DRB1*01:01", "HLA-DRB1*04:01"],
                "mhc_class": ["I", "II", "II"],
                "gene": ["A", "DRB1", "DRB1"],
                "species": ["Homo sapiens"] * 3,
                "species_category": ["human"] * 3,
                "is_mutant": [False] * 3,
                "groove1": [_g1_a(), _g1_dr(), _g1_dr()],
                "groove2": [_g2_a(), _g2_dr(), _g2_dr()[:-4] + "KRRV"],
                "stalk1": ["", "", ""],
                "stalk2": ["", "", ""],
                "binding_groove": ["", "", ""],
                "groove_surface": ["", "", ""],
                "aliases": ["", "", ""],
            }
        ),
        root / "mhc.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array([10, 11, 12, 13, 14], type=pa.int32()),
                "sample_key": ["dtu_ii", "band_30828331", "band_26090577", "lit_radio", "sealed_t"],
                "study_id": [
                    "dtu_netmhciipan_4_3",
                    "pmid:30828331",
                    "pmid:26090577",
                    "pmid:20000001",
                    "pmid:99999999",
                ],
                "dataset_id": [
                    "dtu_4_3",
                    "iedb_30828331",
                    "iedb_26090577",
                    "iedb_radio",
                    "sealed_ds",
                ],
                "pmid": pa.array([None, 30828331, 26090577, 20000001, 99999999], type=pa.int64()),
                "reference_year": pa.array([2023, 2019, 2015, 2020, 2024], type=pa.int32()),
                "benchmark_partition": ["", "", "", "", ""],
                "split": ["train", "train", "train", "train", "test"],
                "mhc_ids": pa.array([[2], [2], [2], [2], [1]], type=pa.list_(pa.int32())),
                "mhc_class": ["II", "II", "II", "II", "I"],
                "mhc_resolution_status": ["resolved"] * 5,
                "processing_pathway": ["purified_mhc_binding"] * 5,
                "assay_preparation": ["unknown", "purified", "purified", "purified", "purified"],
                "assay_mechanism": [
                    "unknown",
                    "competitive",
                    "competitive",
                    "competitive",
                    "competitive",
                ],
                "assay_detector": [
                    "unknown",
                    "fluorescence_or_luminescence",
                    "fluorescence_or_luminescence",
                    "radioactivity",
                    "radioactivity",
                ],
                "delivery_mode": ["peptide"] * 5,
            }
        ),
        root / "samples.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([1], type=pa.int64()),
                "sample_id": pa.array([10], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "mhc_ids": pa.array([None], type=pa.list_(pa.int32())),
                "detected": [True],
                "is_primary_precursor": [True],
            }
        ),
        root / "mhc_ms_peptides.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(100, 114)), type=pa.int64()),
                "sample_id": pa.array(
                    [10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 13, 13, 13, 14],
                    type=pa.int32(),
                ),
                "peptide": [
                    "PKYVKQNTLKLAT",
                    "PKYVKQNTLKLAT",
                    "AAYVKQNTLKLAT",
                    "GGYVKQNTLKLAT",
                    "PKYVKQNTLKLAA",
                    "PKYVKQNTLKLAC",
                    "PKYVKQNTLKLAD",
                    "PKYVKQNTLKLAE",
                    "PKYVKQNTLKLAF",
                    "PKYVKQNTLKLAG",
                    "PKYVKQNTLKLAH",
                    "PKYVKQNTLKLAH",
                    "PKYVKQNTLKLAI",
                    "PKYVKQNTLKLAK",
                ],
                "mhc_ids": pa.array(
                    [
                        [2],
                        [3],
                        [2],
                        [2],
                        [2],
                        [2],
                        [2],
                        [2],
                        [2],
                        [2],
                        [2],
                        [3],
                        [],  # explicit empty mhc_ids must NOT inherit sample [2] (#288)!
                        [1],
                    ],
                    type=pa.list_(pa.int32()),
                ),
                "endpoint": [
                    "affinity_mixed",
                    "affinity_mixed",
                    "affinity_mixed",
                    "affinity_mixed",
                    "kd_ic50",
                    "kd_ic50",
                    "kd_ic50",
                    "kd_ic50",
                    "ic50",
                    "ic50",
                    "ic50",
                    "ic50",
                    "ic50",
                    "ic50",
                ],
                "value": pa.array(
                    [
                        250.0,
                        4000.0,
                        50000.0,
                        1.0,
                        100.0,
                        1000.0,
                        10000.0,
                        100000.0,
                        1000.0,
                        10000.0,
                        40.0,
                        2500.0,
                        100.0,
                        50.0,
                    ],
                    type=pa.float64(),
                ),
                "qualifier": [
                    "=",
                    "=",
                    ">=",
                    "<=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                    "=",
                ],
                "qualifier_provenance": [
                    "source_transform_omits_operator",
                    "source_transform_omits_operator",
                    "log50k_floor_clamped_ge_50000nm",
                    "log50k_ceiling_clamped_le_1nm",
                    "unreported_in_source_table",
                    "unreported_in_source_table",
                    "unreported_in_source_table",
                    "unreported_in_source_table",
                    "unreported_in_source_table",
                    "unreported_in_source_table",
                    "reported_exact",
                    "reported_exact",
                    "reported_exact",
                    "reported_exact",
                ],
                "unit": ["nM"] * 14,
            }
        ),
        root / "pmhc_assays.parquet",
    )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 10,
                "files": {
                    p.name: {"rows": int(pq.read_metadata(p).num_rows)}
                    for p in sorted(root.glob("*.parquet"))
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_v17_affinity_mixed_admission_and_interval_curation(tmp_path: Path) -> None:
    rel_dir = _make_v17_synthetic_release(tmp_path / "v17_synth")
    loaded = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(
            splits=("train",),
            load_contrasts=False,
            load_bulk_ms=False,
            apply_curated_band_intervals=True,
            infer_panel_censoring=True,
        ),
    )
    assert not loaded.test_accessed
    q_counts = loaded.normalization_receipt["quarantined_rows"]
    assert q_counts.get("unsupported_endpoint", 0) == 0
    # Explicit empty mhc_ids=[] row was preserved as empty & skipped as untyped (#288)
    assert q_counts["untyped_mhc_skipped"] == 1

    c2_pool = loaded.streams["class2_quantitative_affinity"]
    obs = c2_pool.materialize_indices(list(range(len(c2_pool))))
    by_pep = {(o.peptide, o.endpoint, o.qualifier): o for o in obs}

    # 1. All 4 affinity_mixed rows admitted with qualifier_provenance intact
    mixed_obs = [o for o in obs if o.endpoint == "affinity_mixed"]
    assert len(mixed_obs) == 4
    assert by_pep[("AAYVKQNTLKLAT", "affinity_mixed", ">=")].provenance["qualifier_provenance"] == (
        "log50k_floor_clamped_ge_50000nm"
    )
    assert by_pep[("GGYVKQNTLKLAT", "affinity_mixed", "<=")].provenance["qualifier_provenance"] == (
        "log50k_ceiling_clamped_le_1nm"
    )
    for mo in mixed_obs:
        assert resolve_binding_output_head(mo.endpoint, mo.assay_method) == "affinity_mixed"

    # 2. Curated band intervals for PMID 30828331 & 26090577 converted accurately
    band_summary = loaded.normalization_receipt["curated_band_intervals"]
    assert band_summary["rows_converted"] == 6
    assert band_summary["left_outer_bands"] == 2
    assert band_summary["interior_intervals"] == 4
    b1 = by_pep[("PKYVKQNTLKLAA", "kd_via_ic50", "<=")]
    assert b1.provenance.get("value_low") is None and b1.provenance["value_high"] == pytest.approx(
        100.0
    )
    b3 = by_pep[("PKYVKQNTLKLAD", "kd_via_ic50", "=")]
    assert b3.provenance["value_low"] == pytest.approx(1000.0)
    assert b3.provenance["value_high"] == pytest.approx(10000.0)
    assert b3.provenance["measurement_resolution"] == "interval"
    s1_2 = by_pep[("PKYVKQNTLKLAG", "ic50", "=")]
    assert s1_2.provenance["value_low"] == pytest.approx(1000.0)
    assert s1_2.provenance["value_high"] == pytest.approx(10000.0)

    # 3. affinity_mixed & interval rows excluded from method-matched cross-allele pairs
    qad = build_quant_allele_diff_sampler(c2_pool)
    assert len(qad) == 1  # ONLY the literal radio pair PKYVKQNTLKLAH (DRB1*01:01 vs DRB1*04:01)!

    # 4. affinity_mixed & interval rows excluded from exact point-only IC50/Kd metrics
    iso = compute_isolated_affinity_metrics(obs, np.full(len(obs), 2.5, dtype=np.float64))
    assert not any("affinity_mixed" in k for k in iso)
    assert "II__ic50__competitive__radioactivity" in iso
    assert iso["II__ic50__competitive__radioactivity"]["n_exact"] == 2
    # Interval-converted fluorescence rows must have 0 point-only n_exact rows, while
    # unambiguous <=500 nM / >500 nM intervals still contribute to binary n_all_500nm!
    fl_kd = iso.get("II__kd_via_ic50__competitive__fluorescence_or_luminescence", {})
    assert fl_kd.get("n_exact", 0) == 0
    assert fl_kd.get("n_all_500nm", 0) == 3  # <=100 (pos), (1k,10k] (neg), (10k,100k] (neg)


def test_interval_censored_tobit_matches_scipy_and_tails() -> None:
    from scipy.stats import norm

    mu = torch.tensor(
        [-8.0, 2.5, 3.5, 11.0, 1.0, 5.0, 3.0], dtype=torch.float32, requires_grad=True
    )
    lv = torch.tensor([0.0, -0.5, 0.2, 0.0, -0.4, 0.3, 0.0], dtype=torch.float32)
    target = torch.tensor([3.0, 3.0, 4.0, 3.0, 2.0, 4.0, 3.0], dtype=torch.float32)
    q = torch.zeros(7, dtype=torch.long)
    # Rows 0..3: bounded intervals; Row 4: left-outer (-inf, 2.0];
    # Row 5: right-outer [4.0, +inf); Row 6: point
    t_lo = torch.tensor([2.0, 2.0, 3.0, 2.0, float("nan"), 4.0, float("nan")], dtype=torch.float32)
    t_hi = torch.tensor([3.0, 3.0, 4.0, 3.0, 2.0, float("nan"), float("nan")], dtype=torch.float32)

    losses = heteroscedastic_tobit_loss(mu, lv, target, q, target_low=t_lo, target_high=t_hi)
    assert torch.isfinite(losses).all()

    # Exact parity vs SciPy on interior & one-sided rows
    sigma = torch.exp(0.5 * lv).detach().numpy()
    mu_np = mu.detach().numpy()
    for i in (1, 2):
        lo_i, hi_i = float(t_lo[i]), float(t_hi[i])
        p_ref = norm.cdf((hi_i - mu_np[i]) / sigma[i]) - norm.cdf((lo_i - mu_np[i]) / sigma[i])
        assert float(losses[i].detach()) == pytest.approx(-math.log(p_ref), rel=1e-4, abs=1e-5)
    # Left-outer (-inf, 2.0]
    assert float(losses[4].detach()) == pytest.approx(
        -norm.logcdf((2.0 - mu_np[4]) / sigma[4]), rel=1e-4, abs=1e-5
    )
    # Right-outer [4.0, +inf)
    assert float(losses[5].detach()) == pytest.approx(
        -norm.logcdf((mu_np[5] - 4.0) / sigma[5]), rel=1e-4, abs=1e-5
    )

    # Gradient signs: below interval -> negative (push up); above -> positive (push down)
    losses.sum().backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert float(mu.grad[0]) < 0.0  # mu=-8 < [2,3] -> push up
    assert abs(float(mu.grad[1])) < 1e-4  # mu=2.5 at midpoint of [2,3] -> ~0 gradient!
    assert float(mu.grad[3]) > 0.0  # mu=11 > [2,3] -> push down


def test_presto_v8_affinity_mixed_dispersion_and_interval_train_step() -> None:
    cfg_base = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        distinct_binding_assay_heads=True,
        mixed_affinity_dispersion=False,
    )
    cfg_disp = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        distinct_binding_assay_heads=True,
        mixed_affinity_dispersion=True,
    )
    m_base = PrestoV8(cfg_base)
    m_disp = PrestoV8(cfg_disp)
    # Base config carries zero extra keys vs legacy checkpoints; disp adds exactly 1 parameter
    diff_keys = set(m_disp.state_dict().keys()) - set(m_base.state_dict().keys())
    assert diff_keys == {"mixed_affinity_log_var_delta"}
    m_disp.load_state_dict(m_base.state_dict(), strict=False)
    assert endpoint_family("affinity_mixed") == "affinity"

    mhc = (MHCInput(groove1=_g1_dr(), groove2=_g2_dr(), mhc_class="II"),)

    # Migration-control parity: with mixed_affinity_dispersion=False, v17 affinity_mixed
    # (unknown detector) matches historical v16 kd_via_ic50 (unknown detector) identically in
    # forward predictions, loss, and parameter gradients on the exact same observation!
    obs_v17 = Observation(
        observation_id="mig_v17",
        endpoint="affinity_mixed",
        source="dtu_4_3",
        peptide="PKYVKQNTLKLAT",
        mhc=mhc,
        value=250.0,
        unit="nM",
        qualifier="=",
        context=Context(delivery="peptide"),
        assay_method=AssayMethod(preparation="unknown", mechanism="unknown", detector="unknown"),
        provenance={"study_id": "dtu_4_3"},
    )
    obs_v16 = Observation(
        observation_id="mig_v16",
        endpoint="kd_via_ic50",
        source="dtu_4_3",
        peptide="PKYVKQNTLKLAT",
        mhc=mhc,
        value=250.0,
        unit="nM",
        qualifier="=",
        context=Context(delivery="peptide"),
        assay_method=AssayMethod(preparation="unknown", mechanism="unknown", detector="unknown"),
        provenance={"study_id": "dtu_4_3"},
    )
    m_base.eval()
    m_base.zero_grad(set_to_none=True)
    loss_v17, _ = _compute_v8_chunk(m_base, [obs_v17], _build_v8_plan([obs_v17]))
    loss_v17.backward()
    grads_v17 = {
        k: p.grad.detach().clone() for k, p in m_base.named_parameters() if p.grad is not None
    }
    m_base.zero_grad(set_to_none=True)
    loss_v16, _ = _compute_v8_chunk(m_base, [obs_v16], _build_v8_plan([obs_v16]))
    loss_v16.backward()
    assert float(loss_v17.detach()) == pytest.approx(float(loss_v16.detach()), rel=1e-6, abs=1e-6)
    for k, g17 in grads_v17.items():
        p = dict(m_base.named_parameters())[k]
        assert p.grad is not None
        assert torch.allclose(g17, p.grad.detach(), atol=1e-6, rtol=1e-5), f"grad mismatch on {k}"

    rows = [
        Observation(
            observation_id="obs_mixed_1",
            endpoint="affinity_mixed",
            source="dtu_4_3",
            peptide="PKYVKQNTLKLAT",
            mhc=mhc,
            value=250.0,
            unit="nM",
            qualifier="=",
            context=Context(delivery="peptide"),
            assay_method=AssayMethod(
                preparation="unknown", mechanism="unknown", detector="unknown"
            ),
            provenance={
                "study_id": "dtu_4_3",
                "qualifier_provenance": "source_transform_omits_operator",
            },
        ),
        Observation(
            observation_id="obs_radio_1",
            endpoint="ic50",
            source="iedb_radio",
            peptide="PKYVKQNTLKLAT",
            mhc=mhc,
            value=250.0,
            unit="nM",
            qualifier="=",
            context=Context(delivery="peptide"),
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="radioactivity"
            ),
            provenance={"study_id": "iedb_radio"},
        ),
        Observation(
            observation_id="obs_band_1",
            endpoint="kd_via_ic50",
            source="iedb_30828331",
            peptide="AAYVKQNTLKLAT",
            mhc=mhc,
            value=10000.0,
            unit="nM",
            qualifier="=",
            context=Context(delivery="peptide"),
            assay_method=AssayMethod(
                preparation="purified",
                mechanism="competitive",
                detector="fluorescence_or_luminescence",
            ),
            provenance={
                "study_id": "pmid:30828331",
                "value_low": 1000.0,
                "value_high": 10000.0,
                "measurement_resolution": "interval",
            },
        ),
    ]

    m_disp.eval()
    with torch.no_grad():
        out = m_disp.forward_batch(rows)
    # affinity_mixed shares canonical affinity mean with ic50_radio_purified (zero detector shift)
    # while carrying strictly higher variance via logaddexp(lv_base, lv_nuis)!
    assert float(out["primary_mu"][0]) == pytest.approx(float(out["primary_mu"][1]), abs=1e-5)
    assert float(out["primary_log_var"][0]) > float(out["primary_log_var"][1])

    # Training plan excludes affinity_mixed & interval rows from exact pairwise ranking groups
    plan = _build_v8_plan(rows)
    assert plan.aff_pair_groups == 0
    assert plan.aff_xal_groups == 0

    m_disp.train()
    loss, _ = _compute_v8_chunk(m_disp, rows, plan)
    assert torch.isfinite(loss)
    loss.backward()
    assert m_disp.mixed_affinity_log_var_delta is not None
    assert m_disp.mixed_affinity_log_var_delta.grad is not None
    assert torch.isfinite(m_disp.mixed_affinity_log_var_delta.grad)


def test_v2_loader_hygiene_guards_284_to_288(tmp_path: Path) -> None:
    rel_dir = _make_v17_synthetic_release(tmp_path / "v17_guards")

    # #284: splits=() + allow_test_split=True must set test_accessed=True
    all_sp = load_hitlist_v2_release(
        rel_dir,
        policy=HitlistV2LoadPolicy(
            splits=(),
            allow_test_split=True,
            load_contrasts=False,
            load_bulk_ms=False,
        ),
    )
    assert all_sp.test_accessed is True
    assert all_sp.normalization_receipt["test_accessed"] is True

    # #285: duplicate sample_id fails closed
    dup_dir = _make_v17_synthetic_release(tmp_path / "v17_dup")
    samp = pq.read_table(dup_dir / "samples.parquet")
    pq.write_table(pa.concat_tables([samp, samp.slice(0, 1)]), dup_dir / "samples.parquet")
    with pytest.raises(ValueError, match="duplicate sample_id"):
        load_hitlist_v2_release(
            dup_dir,
            policy=HitlistV2LoadPolicy(splits=("train",), load_contrasts=False, load_bulk_ms=False),
        )

    # #286: missing samples.split fails closed
    nosplit_dir = _make_v17_synthetic_release(tmp_path / "v17_nosplit")
    samp_ns = pq.read_table(nosplit_dir / "samples.parquet").drop_columns(["split"])
    pq.write_table(samp_ns, nosplit_dir / "samples.parquet")
    with pytest.raises(ValueError, match="missing required 'split'"):
        load_hitlist_v2_release(
            nosplit_dir,
            policy=HitlistV2LoadPolicy(splits=("train",), load_contrasts=False, load_bulk_ms=False),
        )

    # #287: wrong manifest format fails closed (never silently falls back)
    badfmt_dir = _make_v17_synthetic_release(tmp_path / "v17_badfmt")
    (badfmt_dir / "manifest.json").write_text(
        json.dumps({"format": "wrong-legacy-format", "schema_version": 1, "files": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="format"):
        load_hitlist_v2_release(
            badfmt_dir,
            policy=HitlistV2LoadPolicy(splits=("train",), load_contrasts=False, load_bulk_ms=False),
        )


def test_curated_band_intervals_noop_when_native_bounds_exist() -> None:
    tbl = pa.table(
        {
            "pmid": pa.array([30828331], type=pa.int64()),
            "mhc_class": ["II"],
            "endpoint": ["kd_ic50"],
            "value": pa.array([10000.0], type=pa.float64()),
            "unit": ["nM"],
            "qualifier": ["="],
            "qualifier_provenance": ["unreported_in_source_table"],
            "value_low": pa.array([500.0], type=pa.float64()),
            "value_high": pa.array([10000.0], type=pa.float64()),
        }
    )
    out, summary = apply_curated_band_intervals(tbl)
    assert summary["rows_converted"] == 0
    assert out["value_low"].to_pylist() == [500.0]
    # screen_v2_pmhc_censoring also leaves interval-bounded rows untouched
    out2, csum = screen_v2_pmhc_censoring(out)
    assert csum["screened_rows"] == 0
    assert out2["qualifier"].to_pylist() == ["="]
