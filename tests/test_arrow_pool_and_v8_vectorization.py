"""Parity tests for lazy ArrowObservationPool, StepPrefetcher, and vectorized PrestoV8."""

from __future__ import annotations

import random
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from presto.data.arrow_pool import (
    ArrowObservationPool,
    ConcatPoolView,
    StepPrefetcher,
)
from presto.data.assay_measurement import AssayMethod
from presto.data.ectodomain import ensure_4domain_mhc
from presto.data.modular import (
    Context,
    MHCInput,
    Observation,
    QuantitativeDomain,
    TCellTrack,
)
from presto.data.modular_sources import (
    read_observations_parquet,
    write_observations_parquet,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.causal_negatives import CausalCrossEndpointNegativeGenerator
from presto.training.train_v8 import train_step_v8

_HLA_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_HLA_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_HLA_A2_S1 = (
    "APKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRW"
)
_B2M_S2 = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVE"
    "HSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)
_HLA_E_G1 = (
    "GSHSLKYFHTSVSRPGRGEPRFISVGYVDDTQFVRFDNDAASPRMVPRAPWMEQEGSEYWDRETRSARDTAQIFRVNLRTLRGYYNQSEA"
)
_HLA_E_G2 = (
    "GSHTLQWMHGCELGPDGRFLRGYEQFAYDGKDYLTLNEDLRSWTAVDTAAQISEQKSNDASEAEHQRAYLEDTCVEWLHKYLEKGKETLLHL"
)
_HLA_DR1_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_HLA_DR1_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEY"
    "RAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)
_TCR_A = (
    "QKEVEQNSGPLSVPEGAIASLNCTYSDRGSQSFFWYRQYSGKSPELIMFIYSN"
    "GDKEDGRFTAQLNKASQYVSLLIRDSQPSDSATYLCAVTTDSWGKLQFGAGTQVVVTP"
)
_TCR_B = (
    "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGI"
    "TDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASSYVGNTGELFFGEGSRLTVL"
)


def _mhc_a2() -> MHCInput:
    return MHCInput(
        groove1=_HLA_A2_G1,
        groove2=_HLA_A2_G2,
        stalk1=_HLA_A2_S1,
        stalk2=_B2M_S2,
        grooves_on_same_chain=True,
        mhc_class="I",
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_e() -> MHCInput:
    return MHCInput(
        groove1=_HLA_E_G1,
        groove2=_HLA_E_G2,
        stalk1=_HLA_A2_S1,
        stalk2=_B2M_S2,
        grooves_on_same_chain=True,
        mhc_class="I",
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_dr1() -> MHCInput:
    return MHCInput(
        groove1=_HLA_DR1_G1,
        groove2=_HLA_DR1_G2,
        grooves_on_same_chain=False,
        mhc_class="II",
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _build_all_endpoint_rows() -> list[Observation]:
    """Construct a valid Observation covering every endpoint branch in PrestoV8."""
    a2 = _mhc_a2()
    he = _mhc_e()
    dr1 = _mhc_dr1()
    dia_ms = {
        "acquisition_scheme": "dia",
        "analyzer_family": "orbitrap_high_res",
        "ion_mobility": "tims_pasef",
        "fragmentation_mode": "hcd",
        "search_mode": "spectral_library_dia",
    }
    qd_irt = QuantitativeDomain(
        quantity="retention_time",
        unit="irt",
        transform="identity",
        normalization="within_run_zscore",
        reference="run_median",
    )
    qd_im = QuantitativeDomain(
        quantity="ion_mobility",
        unit="inv_k0",
        transform="identity",
        normalization="physical",
        reference="ccs_calibration",
    )
    qd_dia = QuantitativeDomain(
        quantity="dia_peak_area",
        unit="log10_intensity",
        transform="identity",
        normalization="within_run_zscore",
        reference="run_median",
    )
    qd_copies = QuantitativeDomain(
        quantity="copies_per_cell",
        unit="log10_copies",
        transform="identity",
        normalization="physical",
        reference="lc_mrm",
    )
    qd_nk = QuantitativeDomain(
        quantity="nk_nkg2a_cd94",
        unit="zscore",
        transform="identity",
        normalization="dataset_zscore",
        reference="study_panel",
    )
    qd_yeast = QuantitativeDomain(
        quantity="yeast_display",
        unit="zscore",
        transform="identity",
        normalization="dataset_zscore",
        reference="library_median",
    )
    return [
        # Binding (distinct assay methods + continuous context)
        Observation(
            observation_id="ic50_c1_radio",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=12.5,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="radioactivity"
            ),
            context=Context(preparation={"temperature_c": 25.0, "ph": 7.2}),
        ),
        Observation(
            observation_id="ic50_c1_fluor",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=85.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="fluorescence"
            ),
        ),
        Observation(
            observation_id="ic50_c2_cell",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=45.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="cellular", mechanism="competitive", detector="radioactivity"
            ),
        ),
        Observation(
            observation_id="kd_c1",
            source="iedb",
            split="train",
            endpoint="kd",
            peptide="SLLQHLIGL",
            mhc=(a2,),
            value=30.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="ec50_c1",
            source="iedb",
            split="train",
            endpoint="ec50",
            peptide="YLQPRTFLL",
            mhc=(a2,),
            value=60.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="kd_via_ic50_c2",
            source="iedb",
            split="train",
            endpoint="kd_via_ic50",
            peptide="GELIGILNAAKVPAD",
            mhc=(dr1,),
            value=110.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="qual_c1",
            source="iedb",
            split="train",
            endpoint="qualitative_binding",
            peptide="VMAPRTLIL",
            mhc=(he,),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        # Stability & kinetics
        Observation(
            observation_id="hl_radio",
            source="iedb",
            split="train",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=420.0,
            unit="min",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="direct", detector="radioactivity"
            ),
        ),
        Observation(
            observation_id="hl_fluor",
            source="iedb",
            split="train",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=180.0,
            unit="min",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="direct", detector="fluorescence"
            ),
        ),
        Observation(
            observation_id="td50_c1",
            source="iedb",
            split="train",
            endpoint="td50",
            peptide="CLGGLLTMV",
            mhc=(a2,),
            value=55.0,
            unit="C",
            qualifier="=",
        ),
        Observation(
            observation_id="tm_c1",
            source="iedb",
            split="train",
            endpoint="tm",
            peptide="GLCTLVAML",
            mhc=(a2,),
            value=61.0,
            unit="C",
            qualifier="=",
        ),
        Observation(
            observation_id="koff_c1",
            source="iedb",
            split="train",
            endpoint="koff",
            peptide="ELAGIGILTV",
            mhc=(a2,),
            value=0.0012,
            unit="1/s",
            qualifier="=",
        ),
        Observation(
            observation_id="kon_c1",
            source="iedb",
            split="train",
            endpoint="kon",
            peptide="ELAGIGILTV",
            mhc=(a2,),
            value=25000.0,
            unit="1/(M*s)",
            qualifier="=",
        ),
        # Elution (mono, multi-allelic bag, Class II with flanks & DIA ms_assay)
        Observation(
            observation_id="elut_c1_mono",
            source="systeMHC",
            split="train",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="KGILGF",
                source_c="TVPSER",
                cell_type="monoallelic_b_cell",
                ms_assay=dia_ms,
            ),
        ),
        Observation(
            observation_id="elut_c1_multi",
            source="systeMHC",
            split="train",
            endpoint="elution_observation",
            peptide="VMAPRTLVL",
            mhc=(a2, he),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="elut_c2_flank",
            source="systeMHC",
            split="train",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLATGMRNV",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(source_n="ADLKST", source_c="PEKQTR", ms_assay=dia_ms),
        ),
        # Quantitative elution & cellular copies/cell
        Observation(
            observation_id="elut_qty_dia",
            source="wave11_dia",
            split="train",
            endpoint="elution_quantity:dia_peak_area",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=1.25,
            unit="log10_intensity",
            qualifier="=",
            quantity_contract=qd_dia,
            context=Context(ms_assay=dia_ms),
        ),
        Observation(
            observation_id="cell_qty_copies",
            source="wu_2019_lc_mrm",
            split="train",
            endpoint="cellular_quantity:copies_per_cell",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=2.4,
            unit="log10_copies",
            qualifier="=",
            quantity_contract=qd_copies,
        ),
        # MS physics (RT, IM with charge, IM without charge) + MS1 detectability
        Observation(
            observation_id="ms_rt",
            source="wave11_rt",
            split="train",
            endpoint="ms_quantity:retention_time",
            peptide="FLPSDFFPSV",
            mhc=(),
            value=0.45,
            unit="irt",
            qualifier="=",
            quantity_contract=qd_irt,
            context=Context(ms_assay=dia_ms),
            provenance={"run_group_id": "run_a"},
        ),
        Observation(
            observation_id="ms_im_z2",
            source="wave11_im",
            split="train",
            endpoint="ms_quantity:ion_mobility",
            peptide="FLPSDFFPSV",
            mhc=(),
            value=0.92,
            unit="inv_k0",
            qualifier="=",
            quantity_contract=qd_im,
            context=Context(ms_assay=dia_ms),
            provenance={"run_group_id": "run_im", "precursor_charge": 2},
        ),
        Observation(
            observation_id="ms_im_no_z",
            source="wave11_im",
            split="train",
            endpoint="ms_quantity:ion_mobility",
            peptide="LLWNGPMAV",
            mhc=(),
            value=0.88,
            unit="inv_k0",
            qualifier="=",
            quantity_contract=qd_im,
            context=Context(ms_assay=dia_ms),
            provenance={"run_group_id": "run_im"},
        ),
        Observation(
            observation_id="ms_resp",
            source="proteometools",
            split="train",
            endpoint="ms_response",
            peptide="LLWNGPMAV",
            mhc=(),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        # Bulk proteomics & direct cleavage digest
        Observation(
            observation_id="bulk_trypsin",
            source="bulk_4enz",
            split="train",
            endpoint="bulk_observation",
            peptide="VLQELNVTV",
            mhc=(),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(enzyme="trypsin", source_n="MRK", source_c="KGL"),
        ),
        Observation(
            observation_id="digest_trypsin",
            source="wave10_q1",
            split="train",
            endpoint="digest_observation",
            peptide="VLQELNVTV",
            mhc=(),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(enzyme="trypsin", source_n="MRK", source_c="KGL"),
        ),
        # NK & Yeast pMHC quantities
        Observation(
            observation_id="nk_nkg2a",
            source="nk_study",
            split="train",
            endpoint="pmhc_quantity:nk_nkg2a_cd94",
            peptide="VMAPRTLIL",
            mhc=(he,),
            value=0.8,
            unit="zscore",
            qualifier="=",
            quantity_contract=qd_nk,
            context=Context(coreceptor="unknown"),
        ),
        Observation(
            observation_id="yeast_c2",
            source="huisman_2023_peptide_display_mhc2",
            split="train",
            endpoint="pmhc_quantity:yeast_display",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.1,
            unit="zscore",
            qualifier="=",
            quantity_contract=qd_yeast,
        ),
        # T-cell response (endog + exog) + paired TCR binding/response
        Observation(
            observation_id="tc_endog",
            source="iedb",
            split="train",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            unit="binary",
            qualifier="=",
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
            context=Context(delivery="endogenous", coreceptor="CD8"),
        ),
        Observation(
            observation_id="tc_exog",
            source="iedb",
            split="train",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=0.0,
            unit="binary",
            qualifier="=",
            tcell_track=TCellTrack(family="proliferation", response="proliferation", method="cfse"),
            context=Context(delivery="peptide", coreceptor="CD4"),
        ),
        Observation(
            observation_id="tcr_bind",
            source="vdjdb",
            split="train",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="tcr_resp",
            source="vdjdb",
            split="train",
            endpoint="tcr_response",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(coreceptor="CD8", delivery="peptide"),
        ),
    ]


@pytest.mark.parametrize("compact_mhc_catalog", [True, False])
def test_arrow_pool_lossless_roundtrip_and_views(tmp_path: Path, compact_mhc_catalog: bool) -> None:
    """ArrowObservationPool must match read_observations_parquet field-for-field."""
    rows = _build_all_endpoint_rows()
    # Add a validation split row and a 4-mer row (should be filtered by min_peptide_len=5)
    val_row = Observation(
        observation_id="val_ic50",
        source="iedb",
        split="validation",
        endpoint="ic50",
        peptide="GILGFVFTL",
        mhc=(_mhc_a2(),),
        value=20.0,
        unit="nM",
        qualifier="=",
    )
    short_row = Observation(
        observation_id="short_pep",
        source="iedb",
        split="train",
        endpoint="ic50",
        peptide="GILG",
        mhc=(_mhc_a2(),),
        value=500.0,
        unit="nM",
        qualifier="=",
    )
    all_rows = rows + [val_row, short_row]
    pq_path = tmp_path / f"obs_compact_{compact_mhc_catalog}.parquet"
    write_observations_parquet(pq_path, all_rows, compact_mhc_catalog=compact_mhc_catalog)

    eager_all = read_observations_parquet(pq_path)
    eager_train = [r for r in eager_all if r.split == "train" and len(r.peptide) >= 5]
    eager_val = [r for r in eager_all if r.split == "validation" and len(r.peptide) >= 5]

    enrich_calls = 0

    def _counting_enrich(m: MHCInput) -> MHCInput:
        nonlocal enrich_calls
        enrich_calls += 1
        return ensure_4domain_mhc(m)

    train_pool, val_rows = ArrowObservationPool.from_parquet_train_val(
        pq_path, min_peptide_len=5, enrich_mhc_fn=_counting_enrich
    )
    assert len(train_pool) == len(eager_train) == len(rows)
    assert len(val_rows) == len(eager_val) == 1
    assert val_rows[0].observation_id == "val_ic50"

    # Under compact_mhc_catalog, enrichment runs ONCE per unique MHC per split (3 train + 3 val)
    if compact_mhc_catalog:
        assert enrich_calls == 6
        assert train_pool[0].mhc[0] is train_pool[1].mhc[0]
        assert len(train_pool.unique_mhc_catalog()) == 3

    for i, (obs_a, obs_e) in enumerate(zip(train_pool, eager_train, strict=True)):
        expected_e = (
            Observation(
                **{
                    **obs_e.__dict__,
                    "mhc": tuple(ensure_4domain_mhc(m) for m in obs_e.mhc),
                }
            )
            if obs_e.mhc
            else obs_e
        )
        assert obs_a == expected_e, f"Row {i} ({obs_a.observation_id}) diverged"

    # Views, slicing, ConcatPoolView, and bucketing
    eps = train_pool.column_pylist("endpoint")
    ic50_view = train_pool.view([i for i, e in enumerate(eps) if e == "ic50"])
    assert len(ic50_view) == 3
    assert ic50_view.first_column_value("endpoint") == "ic50"
    assert [r.observation_id for r in ic50_view[:2]] == ["ic50_c1_radio", "ic50_c1_fluor"]

    concat = ConcatPoolView([ic50_view, train_pool.view([7, 8])])
    assert len(concat) == 5
    assert concat[-1].observation_id == "hl_fluor"
    assert [r.observation_id for r in concat[2:4]] == ["ic50_c2_cell", "hl_radio"]

    col_buckets = train_pool.group_views_by_columns(("source", "endpoint"))
    assert sum(len(b) for b in col_buckets) == len(train_pool)

    key_buckets = train_pool.group_views_by_key(lambda _i, d: str(d.get("endpoint")))
    assert sum(len(b) for b in key_buckets) == len(train_pool)

    # Subsampling with max_rows
    sub_pool = ArrowObservationPool.from_parquet(
        pq_path, split="train", min_peptide_len=5, max_rows=10, rng=random.Random(123)
    )
    assert len(sub_pool) == 10


def test_arrow_pool_causal_negative_pair_key_parity(tmp_path: Path) -> None:
    """ArrowObservationPool.extract_positive_pair_keys must match eager CausalNegativeGenerator."""
    rows = _build_all_endpoint_rows()
    pq_path = tmp_path / "causal_parity.parquet"
    write_observations_parquet(pq_path, rows, compact_mhc_catalog=True)

    eager_rows = read_observations_parquet(pq_path)
    pool = ArrowObservationPool.from_parquet(pq_path, split="train", min_peptide_len=5)

    elut_pairs = pool.extract_positive_pair_keys(frozenset(("elution_observation",)))
    tc_pairs = pool.extract_positive_pair_keys(
        frozenset(("tcell_response", "tcr_response", "tcr_binding"))
    )

    gen_eager = CausalCrossEndpointNegativeGenerator(train_rows=eager_rows)
    gen_arrow = CausalCrossEndpointNegativeGenerator(
        positive_elution_pairs=elut_pairs,
        positive_tcell_pairs=tc_pairs,
    )
    assert gen_arrow.positive_elution_pairs == gen_eager.positive_elution_pairs
    assert gen_arrow.positive_tcell_pairs == gen_eager.positive_tcell_pairs
    assert len(gen_arrow.positive_elution_pairs) >= 3
    assert len(gen_arrow.positive_tcell_pairs) == 1


def test_step_prefetcher_determinism_exception_and_early_exit() -> None:
    """StepPrefetcher must preserve exact RNG determinism, propagate errors, and exit cleanly."""
    rng_sync = random.Random(99)
    sync_out = [
        {"vals": [rng_sync.random() for _ in range(5)], "state": rng_sync.getstate()}
        for _ in range(1, 9)
    ]

    rng_async = random.Random(99)

    def _build(step: int) -> dict[str, object]:
        return {
            "step": step,
            "vals": [rng_async.random() for _ in range(5)],
            "state": rng_async.getstate(),
        }

    async_out: list[dict[str, object]] = []
    with StepPrefetcher(range(1, 9), _build, maxsize=2) as pre:
        for step, payload, wait_ms in pre:
            assert payload["step"] == step
            assert wait_ms >= 0.0
            async_out.append({"vals": payload["vals"], "state": payload["state"]})
    assert async_out == sync_out

    # Worker exception propagation
    def _boom(step: int) -> dict[str, object]:
        if step == 3:
            raise ValueError("simulated cpu failure")
        return {"step": step}

    def _consume_boom() -> None:
        with StepPrefetcher(range(1, 6), _boom, maxsize=2) as pre:
            for _step, _payload, _w in pre:
                pass

    with pytest.raises(ValueError, match="simulated cpu failure"):
        _consume_boom()

    # Clean early exit without hanging
    seen_before_break: list[int] = []
    with StepPrefetcher(range(1, 100), lambda s: {"step": s}, maxsize=2) as pre:
        for step, _payload, _w in pre:
            seen_before_break.append(step)
            if step == 2:
                break
    assert seen_before_break == [1, 2]
    assert not any(t.name == "presto-cpu-prefetch" and t.is_alive() for t in threading.enumerate())


@pytest.mark.parametrize(
    ("distinct_binding", "groove_mode", "phys_im"),
    [
        (True, "imgt_binding97", True),
        (False, "resample", False),
    ],
)
def test_v8_vectorized_forward_batch_exact_parity_all_endpoints(
    distinct_binding: bool,
    groove_mode: str,
    phys_im: bool,
) -> None:
    """Vectorized forward_batch(mixed_rows) must match single-row forward_batch([row])."""
    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="poly_grid_geom_attn",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=distinct_binding,
        use_dense_shift_scan=True,
        groove_conditioned_contact=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode=groove_mode,
        physical_mz_im=phys_im,
    )
    model = PrestoV8(cfg)
    model.eval()
    rows = _build_all_endpoint_rows()

    with torch.no_grad():
        batched = model.forward_batch(rows, compute_receptors=True)
        for idx, row in enumerate(rows):
            single = model.forward_batch([row], compute_receptors=True)
            for key in (
                "primary_mu",
                "primary_values",
                "primary_log_var",
                "row_log_n_surface",
                "row_log_n_surface_physics",
                "row_pres_log_var",
            ):
                bv = float(batched[key][idx].item())
                sv = float(single[key][0].item())
                diff = abs(bv - sv)
                tol = 1e-5 + 1e-6 * max(abs(bv), abs(sv))
                assert diff <= tol, (
                    f"Mismatch on {row.observation_id} ({row.endpoint}) {key}: "
                    f"batched={bv:.6f} vs single={sv:.6f} (diff={diff:.2e}, tol={tol:.2e})"
                )


def test_v8_vectorized_train_step_gradients_all_heads() -> None:
    """Vectorized PrestoV8 train_step_v8 must backprop finite gradients across all heads."""
    torch.manual_seed(31)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.1,
        q0_arch="poly_grid_geom_attn",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dense_shift_scan=True,
        groove_conditioned_contact=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode="imgt_binding97",
        physical_mz_im=True,
    )
    model = PrestoV8(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rows = _build_all_endpoint_rows()

    metrics = train_step_v8(
        model,
        opt,
        rows,
        enzyme_contrast_weight=0.1,
        tcr_infonce_weight=0.1,
        micro_batch_max_rows=16,
        use_bf16=False,
    )
    assert np.isfinite(metrics["loss_total"])
    assert metrics["loss_total"] > 0.0
    grad_params = [p for p in model.parameters() if p.grad is not None]
    assert len(grad_params) > 20
    assert all(torch.isfinite(p.grad).all() for p in grad_params)


@pytest.mark.parametrize("q0_arch", ["sliding_softpocket", "poly_grid_geom_attn"])
def test_v8_vectorized_bf16_autocast_forward_and_backward(q0_arch: str) -> None:
    """Vectorized forward_batch + backward must run cleanly under BF16 autocast."""
    torch.manual_seed(41)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.1,
        q0_arch=q0_arch,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dense_shift_scan=(q0_arch == "poly_grid_geom_attn"),
        groove_conditioned_contact=True,
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_mode="imgt_full193",
        physical_mz_im=True,
    )
    model = PrestoV8(cfg)
    rows = _build_all_endpoint_rows()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model.forward_batch(rows, compute_receptors=True)
        loss = out["primary_mu"].float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
