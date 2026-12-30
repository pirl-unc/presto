"""Unit tests for quantitative APC perturbation ingestion and calibrated/censored contrast loss."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.hitlist_binding_expansion import FastGrooveResolver
from presto.data.modular import Component, ContextAssertion, MHCInput, Observation
from presto.data.modular_sources import MANIFEST_VERSION, ObservationIndex, file_sha256
from presto.data.quantitative_processing_ingestion import (
    build_all_quantitative_apc_contrasts,
    build_sanz_bravo_2018b_erap2_oe_contrasts,
    build_shapiro_2025_hap1_contrasts,
    il_norm,
)
from presto.models.defaults import default_model_config, default_training_config
from presto.training.apc_contrasts import APCContrastPool, apc_contrast_loss


_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD"
)


class _StubResolver(FastGrooveResolver):
    def __init__(self):
        pass

    def resolve(self, restriction: str, mhc_class: str = "I"):
        return _G1, _G2


def _dummy_obs(oid: str, pep: str = "NLVPMVATV") -> Observation:
    mhc = MHCInput(
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD",
        "I",
    )
    return Observation(
        oid, "s", "elution_observation", pep, (mhc,), value=1.0, unit="binary", split="train"
    )


def test_apc_quant_loss_relative_centering_vs_absolute_and_censoring():
    r = _dummy_obs("q1")
    # 1. lfq_relative must be strictly invariant to adding a constant +5.0 offset within a plex
    q_draws_rel = [
        (r, r, -2.0, "plex_rel", {"calibration_mode": "lfq_relative", "fc_censor_status": "exact"}),
        (r, r, +2.0, "plex_rel", {"calibration_mode": "lfq_relative", "fc_censor_status": "exact"}),
    ]
    d1 = torch.tensor(-0.8, requires_grad=True)
    d2 = torch.tensor(+0.8, requires_grad=True)
    z = torch.tensor(0.0)
    outs_a = [
        SimpleNamespace(value=d1),
        SimpleNamespace(value=z),
        SimpleNamespace(value=d2),
        SimpleNamespace(value=z),
    ]
    outs_b = [
        SimpleNamespace(value=d1 + 5.0),
        SimpleNamespace(value=z),
        SimpleNamespace(value=d2 + 5.0),
        SimpleNamespace(value=z),
    ]
    loss_a, _ = apc_contrast_loss(
        None,
        [],
        [],
        quant_draws=q_draws_rel,
        quant_weight=1.0,
        quant_rank_weight=0.0,
        quant_scale=0.40,
        precomputed_outputs=outs_a,
    )
    loss_b, _ = apc_contrast_loss(
        None,
        [],
        [],
        quant_draws=q_draws_rel,
        quant_weight=1.0,
        quant_rank_weight=0.0,
        quant_scale=0.40,
        precomputed_outputs=outs_b,
    )
    assert loss_a is not None and loss_b is not None
    assert float(loss_a.detach()) == pytest.approx(0.0, abs=1e-6)
    assert float(loss_b.detach()) == pytest.approx(0.0, abs=1e-6)

    # 2. hipmhc_absolute MUST penalize the +5.0 global offset (supervises true absolute yield!)
    q_draws_abs = [
        (
            r,
            r,
            -2.0,
            "plex_abs",
            {"calibration_mode": "hipmhc_absolute", "fc_censor_status": "exact"},
        ),
        (
            r,
            r,
            +2.0,
            "plex_abs",
            {"calibration_mode": "hipmhc_absolute", "fc_censor_status": "exact"},
        ),
    ]
    loss_abs_b, _ = apc_contrast_loss(
        None,
        [],
        [],
        quant_draws=q_draws_abs,
        quant_weight=1.0,
        quant_rank_weight=0.0,
        quant_scale=0.40,
        precomputed_outputs=outs_b,
    )
    assert loss_abs_b is not None and float(loss_abs_b.detach()) > 4.0

    # 3. right_censored_gain & left_censored_loss one-sided hinges
    q_cens = [
        (
            r,
            r,
            +3.5,
            "plex_c",
            {"calibration_mode": "dia_lfq_relative", "fc_censor_status": "right_censored_gain"},
        ),
        (
            r,
            r,
            -3.5,
            "plex_c",
            {"calibration_mode": "dia_lfq_relative", "fc_censor_status": "left_censored_loss"},
        ),
    ]
    # Satisfied beyond margin (+2.0 >= 1.4 and -2.0 <= -1.4) -> exact 0.0 hinge loss
    outs_sat = [
        SimpleNamespace(value=torch.tensor(2.0)),
        SimpleNamespace(value=z),
        SimpleNamespace(value=torch.tensor(-2.0)),
        SimpleNamespace(value=z),
    ]
    loss_sat, _ = apc_contrast_loss(
        None,
        [],
        [],
        quant_draws=q_cens,
        quant_weight=1.0,
        quant_rank_weight=0.0,
        quant_scale=0.40,
        precomputed_outputs=outs_sat,
    )
    assert loss_sat is not None and float(loss_sat.detach()) == pytest.approx(0.0, abs=1e-6)

    # Violated (0.0 instead of +1.4 / -1.4) -> positive hinge loss
    outs_vio = [
        SimpleNamespace(value=z),
        SimpleNamespace(value=z),
        SimpleNamespace(value=z),
        SimpleNamespace(value=z),
    ]
    loss_vio, _ = apc_contrast_loss(
        None,
        [],
        [],
        quant_draws=q_cens,
        quant_weight=1.0,
        quant_rank_weight=0.0,
        quant_scale=0.40,
        precomputed_outputs=outs_vio,
    )
    assert loss_vio is not None and float(loss_vio.detach()) == pytest.approx(1.4, abs=1e-5)


def test_shapiro_bulk_adjustment_b2m_guard_and_leak_exclusion(tmp_path):
    rows = [
        # Matched bulk proteomics: P11111 doubles (+1.0 log2FC) in ERAP1 KO; P22222 unchanged (0.0)
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "matched_bulk_proteomics",
            "DUMMY",
            "sp|P11111|PROT1_HUMAN",
            100.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "matched_bulk_proteomics",
            "DUMMY",
            "sp|P11111|PROT1_HUMAN",
            200.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "matched_bulk_proteomics",
            "DUMMY",
            "sp|P22222|PROT2_HUMAN",
            100.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "matched_bulk_proteomics",
            "DUMMY",
            "sp|P22222|PROT2_HUMAN",
            100.0,
            "observed",
            1,
        ),
        # Elution on P11111: 4x higher in ERAP1 KO (+2.0 raw) -> minus +1.0 bulk = +1.0 adjusted
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "KLMNPQRSTWV",
            "sp|P11111|PROT1_HUMAN",
            10.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "hla_class_i_elution",
            "KLMNPQRSTWV",
            "sp|P11111|PROT1_HUMAN",
            40.0,
            "observed",
            1,
        ),
        # Replicate-supported ERAP1-KO gain (undetected in WT, observed in 2 KO reps)
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "hla_class_i_elution",
            "AAALLLVVVKK",
            "sp|P22222|PROT2_HUMAN",
            50.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "hla_class_i_elution",
            "AAALLLVVVKK",
            "sp|P22222|PROT2_HUMAN",
            55.0,
            "observed",
            2,
        ),
        # Reverse decoy MUST be dropped
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "GILGFVFTL",
            "rev_sp|P99999|REV_HUMAN",
            50.0,
            "observed",
            1,
        ),
        # Protected val/test peptide (I/L match!) MUST be dropped
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "NLVPMVATV",
            "sp|P22222|PROT2_HUMAN",
            50.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_erap1_ko",
            "hla_class_i_elution",
            "NLVPMVATV",
            "sp|P22222|PROT2_HUMAN",
            80.0,
            "observed",
            1,
        ),
        # B2M KO non-specific IP-background survivor (+0.8 log2FC) dropped; WT-only loss kept
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "SLLQHLIGL",
            "sp|P22222|PROT2_HUMAN",
            100.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "SLLQHLIGL",
            "sp|P22222|PROT2_HUMAN",
            105.0,
            "observed",
            2,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_b2m_ko",
            "hla_class_i_elution",
            "SLLQHLIGL",
            "sp|P22222|PROT2_HUMAN",
            180.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "YMLDLQPET",
            "sp|P22222|PROT2_HUMAN",
            100.0,
            "observed",
            1,
        ),
        (
            "shapiro_2025_hap1",
            "hap1_wildtype",
            "hla_class_i_elution",
            "YMLDLQPET",
            "sp|P22222|PROT2_HUMAN",
            110.0,
            "observed",
            2,
        ),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "dataset_id",
            "condition_id",
            "measured_pool",
            "peptide",
            "parent_protein_raw",
            "quantitative_value",
            "value_status",
            "biological_replicate",
        ],
    )
    pq_path = tmp_path / "qms.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), pq_path)

    obs, rec = build_shapiro_2025_hap1_contrasts(
        pq_path,
        _StubResolver(),
        excluded_il_keys={il_norm("NIVPMVATV")},  # I/L match for NLVPMVATV!
        proteome={"P11111": "MAAAAKLMNPQRSTWVGGGG"},
    )
    # Verify exact bulk adjustment on KLMNPQRSTWV in ERAP1 KO (+2.0 raw - +1.0 bulk = +1.0)
    by_key = {(o.provenance["apc_quantitative_contrast"]["plex_id"], o.peptide): o for o in obs}
    er_k = by_key[("shapiro_2025_hap1:hap1_erap1_ko", "KLMNPQRSTWV")]
    qm = er_k.provenance["apc_quantitative_contrast"]
    assert qm["bulk_prot_adjusted"] is True
    assert qm["raw_elut_log2_fc"] == pytest.approx(2.0, abs=1e-4)
    assert qm["bulk_prot_log2_fc"] == pytest.approx(1.0, abs=1e-4)
    assert qm["target_log2_fc"] == pytest.approx(1.0, abs=1e-4)
    assert er_k.context.source_n == "MAAAA"
    assert er_k.context.source_c == "GGGG"

    # Verify ERAP1-KO gain emitted as right_censored_gain
    er_gain = by_key[("shapiro_2025_hap1:hap1_erap1_ko", "AAALLLVVVKK")]
    assert (
        er_gain.provenance["apc_quantitative_contrast"]["fc_censor_status"] == "right_censored_gain"
    )

    # Verify val/test I/L leak & reverse decoy excluded
    assert all(o.peptide not in ("NLVPMVATV", "GILGFVFTL") for o in obs)

    # Verify B2M-KO contaminant survivor dropped, real WT-only loss kept
    assert ("shapiro_2025_hap1:hap1_b2m_ko", "SLLQHLIGL") not in by_key
    b2m_loss = by_key[("shapiro_2025_hap1:hap1_b2m_ko", "YMLDLQPET")]
    assert (
        b2m_loss.provenance["apc_quantitative_contrast"]["fc_censor_status"] == "left_censored_loss"
    )
    assert rec["filter_stats"]["dropped_reverse_or_contam"] == 1
    assert rec["filter_stats"]["dropped_val_test_leak"] == 2


def test_sanz_bravo_erap2_oe_and_end_to_end_parquet_pool_roundtrip(tmp_path):
    # Create synthetic Sanz-Bravo 2018b ERAP2-OE peptides.txt
    sb_df = pd.DataFrame(
        [
            {
                "Sequence": "RLLQHLIGY",
                "Amino acid before": "-",
                "Amino acid after": "A",
                "Leading razor protein": "sp|P12345|TEST_HUMAN",
                "Reverse": "",
                "Potential contaminant": "",
                "Intensity A29(-)-1": 100.0,
                "Intensity A29(-)-2": 100.0,
                "Intensity A29(-)-3": 0.0,
                "Intensity A29(+)-1": 400.0,
                "Intensity A29(+)-2": 400.0,
                "Intensity A29(+)-3": 0.0,
            },
            {
                "Sequence": "ALLQHLIGY",
                "Amino acid before": "R",
                "Amino acid after": "-",
                "Leading razor protein": "sp|P12345|TEST_HUMAN",
                "Reverse": "",
                "Potential contaminant": "",
                "Intensity A29(-)-1": 100.0,
                "Intensity A29(-)-2": 100.0,
                "Intensity A29(-)-3": 100.0,
                "Intensity A29(+)-1": 100.0,
                "Intensity A29(+)-2": 100.0,
                "Intensity A29(+)-3": 100.0,
            },
            {
                "Sequence": "KLLQHLIGY",
                "Amino acid before": "K",
                "Amino acid after": "G",
                "Leading razor protein": "sp|P12345|TEST_HUMAN",
                "Reverse": "+",
                "Potential contaminant": "",
                "Intensity A29(-)-1": 100.0,
                "Intensity A29(-)-2": 100.0,
                "Intensity A29(-)-3": 100.0,
                "Intensity A29(+)-1": 500.0,
                "Intensity A29(+)-2": 500.0,
                "Intensity A29(+)-3": 500.0,
            },
        ]
    )
    sb_path = tmp_path / "peptides.txt"
    sb_df.to_csv(sb_path, sep="\t", index=False)

    obs, rec = build_sanz_bravo_2018b_erap2_oe_contrasts(sb_path, _StubResolver())
    assert len(obs) == 2  # Reverse KLLQHLIGY dropped
    r0 = next(o for o in obs if o.peptide == "RLLQHLIGY")
    # Explicitly ERAP2 overexpression (NOT KO!)
    assert r0.context.components["ERAP2"] == Component("intact")
    assert r0.context.interventions["transfection:ERAP2"] == ContextAssertion("present")
    assert r0.context.n_terminus is True
    assert r0.context.source_c == "A"
    qm = r0.provenance["apc_quantitative_contrast"]
    assert qm["perturbation_mode"] == "overexpression"
    assert qm["control_components"] == {"ERAP2": "lost"}
    assert qm["calibration_mode"] == "lfq_relative"

    # Full Parquet -> ObservationIndex -> APCContrastPool round-trip!
    out_pq = tmp_path / "quant_apc.parquet"
    empty_qms = tmp_path / "missing_qms.parquet"
    # Use build_all_quantitative_apc_contrasts with only sanz_bravo present
    full_rec = build_all_quantitative_apc_contrasts(
        out_parquet=out_pq,
        quant_ms_parquet=empty_qms,
        sanz_bravo_peptides_txt=sb_path,
    )
    assert full_rec["total_observations"] == 2
    assert out_pq.with_suffix(".receipt.json").is_file()

    cfg_d = default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64)
    mp = tmp_path / "manifest.json"
    mp.write_text(
        json.dumps(
            {
                "schema": MANIFEST_VERSION,
                "sources": [
                    {
                        "source": "hitlist_quant_apc_v1",
                        "path": str(out_pq),
                        "format": "parquet",
                        "sha256": file_sha256(out_pq),
                        "label_policy": "measured",
                        "population": "quant_apc_test",
                        "split": "train",
                        "split_policy": "embargo_disjoint_train_only",
                    }
                ],
                "model": cfg_d,
                "training": default_training_config(steps=10),
            }
        )
    )
    idx = ObservationIndex(mp)
    assert len(idx) == 2
    pool = APCContrastPool(
        idx,
        SimpleNamespace(
            interventions=tuple(cfg_d.get("interventions", ())),
            cytokines=tuple(cfg_d.get("cytokines", ())),
            mhc_classes=("I", "II"),
        ),
    )
    assert pool.auxiliary_indices == {
        0,
        1,
    }  # All quant contrast rows isolated from binary elution BCE!
    _, _, q_draws = pool.draw(idx, random.Random(7), 0, 0, quant_per_step=2)
    assert len(q_draws) == 2
    trt_row, ctrl_row, _fc, pkey, q_extra = q_draws[0]
    assert (
        pkey == "sanz_bravo_2018b_erap2_oe::sanz_bravo_2018b_erap2_oe::lfq_relative::"
        "sanz_bravo_2018b:pf_erap2_vs_gfp"
    )
    assert trt_row.context.components["ERAP2"] == Component("intact")
    assert ctrl_row.context.components["ERAP2"] == Component("lost")
    assert q_extra["calibration_mode"] == "lfq_relative"

    # Verify is_protected callback blocks Hamming-1 / 8-mer embargoed peptides cleanly
    obs_filt, rec_filt = build_sanz_bravo_2018b_erap2_oe_contrasts(
        sb_path,
        _StubResolver(),
        is_protected=lambda pep: pep == "RLLQHLIGY",
    )
    assert [o.peptide for o in obs_filt] == ["ALLQHLIGY"]
    assert rec_filt["counts"]["dropped_val_test_leak"] == 1


def test_shapiro_bulk_does_not_mix_lfq_and_relative_scales(tmp_path):
    """Mixing `relative/abundance` (~0.3) and `normalized/lfq_intensity` (~1e8) must never occur."""
    df = pd.DataFrame(
        [
            # Normalized LFQ bulk: P11111 unchanged (1e8 -> 1e8 => 0.0 log2FC)
            (
                "shapiro_2025_hap1",
                "hap1_wildtype",
                "matched_bulk_proteomics",
                "DUMMY",
                "sp|P11111|PROT1_HUMAN",
                1e8,
                "observed",
                1,
                "normalized",
                "lfq_intensity",
            ),
            (
                "shapiro_2025_hap1",
                "hap1_b2m_ko",
                "matched_bulk_proteomics",
                "DUMMY",
                "sp|P11111|PROT1_HUMAN",
                1e8,
                "observed",
                1,
                "normalized",
                "lfq_intensity",
            ),
            # Distractor relative_abundance rows in WT only (shifts median to 0.3 if pooled)
            (
                "shapiro_2025_hap1",
                "hap1_wildtype",
                "matched_bulk_proteomics",
                "DUMMY",
                "sp|P11111|PROT1_HUMAN",
                0.3,
                "observed",
                2,
                "relative",
                "abundance",
            ),
            (
                "shapiro_2025_hap1",
                "hap1_wildtype",
                "matched_bulk_proteomics",
                "DUMMY",
                "sp|P11111|PROT1_HUMAN",
                0.3,
                "observed",
                3,
                "relative",
                "abundance",
            ),
            # Elution peptide collapsing 4x in B2M KO (-2.0 raw)
            (
                "shapiro_2025_hap1",
                "hap1_wildtype",
                "hla_class_i_elution",
                "KLMNPQRST",
                "sp|P11111|PROT1_HUMAN",
                400.0,
                "observed",
                1,
                "normalized",
                "intensity",
            ),
            (
                "shapiro_2025_hap1",
                "hap1_b2m_ko",
                "hla_class_i_elution",
                "KLMNPQRST",
                "sp|P11111|PROT1_HUMAN",
                100.0,
                "observed",
                1,
                "normalized",
                "intensity",
            ),
        ],
        columns=[
            "dataset_id",
            "condition_id",
            "measured_pool",
            "peptide",
            "parent_protein_raw",
            "quantitative_value",
            "value_status",
            "biological_replicate",
            "quantity_scale",
            "quantity_kind",
        ],
    )
    pq_path = tmp_path / "qms_scales.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), pq_path)

    obs, _ = build_shapiro_2025_hap1_contrasts(pq_path, _StubResolver())
    assert len(obs) == 1
    qm = obs[0].provenance["apc_quantitative_contrast"]
    assert qm["bulk_prot_log2_fc"] == pytest.approx(0.0, abs=1e-4)
    assert qm["target_log2_fc"] == pytest.approx(-2.0, abs=1e-4)
