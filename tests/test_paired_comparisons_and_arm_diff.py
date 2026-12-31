"""Regression tests for paired-comparison control fix, arm-B diffing, #243 context & val eval."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.biology_sequences import (
    is_canonical_cytokine_token,
    offline_context_signature,
    resolve_gene_sequences_offline,
)
from presto.data.corpus_loader import (
    build_apc_contrast_pool_from_contrasts,
    extract_dia_vs_dda_pairs_from_contrasts,
)
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    _join_contrast_arm_b_columns,
    _join_samples_columns,
    load_hitlist_v2_release,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler
from presto.data.biological_context import (
    map_perturbation_to_context as _map_perturbation_to_context,
)
from presto.models.presto_v8 import ContinuousAssayModulator, PrestoV8, PrestoV8Config
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
from presto.training.indirect_ms_intensity import (
    IndirectMSIntensityConfig,
    compute_v8_indirect_ms_intensity_loss,
)
from presto.training.v8_helpers import _make_control_observation
from presto.training.train_v8 import (
    compute_v8_apc_contrast_loss,
    evaluate_v8_apc_contrast_suite,
)


def _tiny_v8() -> PrestoV8:
    torch.manual_seed(11)
    return PrestoV8(
        PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            q0_arch="sliding_softpocket_fixed",
            openness_gated_pres_ctx=True,
            thermodynamic_half_life_anchor=True,
        )
    )


def _mhc_catalog() -> tuple[dict[int, MHCInput], tuple[MHCInput, ...], dict[int, int]]:
    m1 = MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQS",
        groove2="EAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENG",
        mhc_class="I",
        species1="human",
        species2="human",
    )
    m2 = MHCInput(
        groove1="GSHSMRYFYTAMSRPGRGEPRFITVGYVDDTLFVRFDSDATSPRKEPRAPWIEQEGPEYWDRETQISKTNTQTYRENLRTALRYYNQS",
        groove2="EAGSHTLQRMYGCDVGPDGRLLRGYDQDAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAARVAEQDRAYLEGLCVESLRRYLENG",
        mhc_class="I",
        species1="human",
        species2="human",
    )
    m3 = MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLEQVKHECHFFNGTERVRFLDRYFYHQEEYVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQKRAAVDTYCRHNYGVG",
        mhc_class="II",
        species1="human",
        species2="human",
    )
    by_id = {1: m1, 2: m2, 3: m3}
    tup = (m1, m2, m3)
    slots = {1: 0, 2: 1, 3: 2}
    return by_id, tup, slots


def test_offline_catalog_includes_lnpep_mtor_and_incubation_time_min() -> None:
    assert len(resolve_gene_sequences_offline("LNPEP")) >= 1
    assert len(resolve_gene_sequences_offline("IRAP")) >= 1
    assert len(resolve_gene_sequences_offline("MTOR")) >= 1
    assert len(resolve_gene_sequences_offline("I20S")) == 3
    assert is_canonical_cytokine_token("IFNG")
    assert not is_canonical_cytokine_token("ADPGK")

    # ContinuousAssayModulator distinguishes t=0h vs t=4h vs missing incubation_time_min
    v_miss = ContinuousAssayModulator.extract_normalized_vector(Context())
    v_60 = ContinuousAssayModulator.extract_normalized_vector(
        Context(preparation={"incubation_time_min": 60.0})
    )
    v_0 = ContinuousAssayModulator.extract_normalized_vector(
        Context(preparation={"incubation_time_min": 0.0})
    )
    v_240 = ContinuousAssayModulator.extract_normalized_vector(
        Context(preparation={"incubation_time_min": 240.0})
    )
    assert v_miss[2] == pytest.approx(0.0)
    assert v_60[2] == pytest.approx(0.0, abs=1e-6)
    assert v_0[2] == pytest.approx(-3.0, abs=1e-6)
    assert v_240[2] > 0.5
    assert v_240[2] > v_60[2] > v_0[2]


def test_bug1_make_control_observation_nonzero_delta_and_ctx_encoder_grad() -> None:
    """Bug #1 guard: KO/KD/inhibitor/legacy-empty control_interventions produce live gradients."""
    mhc_by_id, _, _ = _mhc_catalog()
    a2 = mhc_by_id[1]
    model = _tiny_v8()

    for mode in ("knockout", "knockdown", "inhibitor", "loss_of_function"):
        mapped = _map_perturbation_to_context("ERAP1", mode, f"cell_erap1_{mode}")
        assert mapped is not None
        intervs, cytos, comps, ctrl_i, ctrl_c, ctrl_comp = mapped
        assert ctrl_i and all(v == "absent" for v in ctrl_i.values())

        row = Observation(
            observation_id=f"o_{mode}",
            endpoint="elution_observation",
            source="shapiro_2025_hap1",
            peptide="GILGFVFTL",
            mhc=(a2,),
            context=Context(interventions=intervs, cytokines=cytos, components=comps),
            split="train",
            value=1.0,
            unit="binary",
            qualifier="=",
            provenance={
                QUANT_CONTRAST_KEY: {
                    "dataset_id": "shapiro_2025_hap1",
                    "plex_id": f"p_{mode}",
                    "target_log2_fc": -2.5,
                    "fc_censor_status": "exact",
                    "calibration_mode": "hipmhc_absolute",
                    "weight": 1.0,
                    "control_interventions": ctrl_i,
                    "control_cytokines": ctrl_c,
                    "control_components": ctrl_comp or {},
                }
            },
        )
        ctrl = _make_control_observation(row, row.provenance[QUANT_CONTRAST_KEY])
        assert ctrl.context.interventions == {}
        assert row.context.interventions != ctrl.context.interventions

        # Legacy shard contract: empty control_interventions={} also clears KO interventions!
        legacy_ctrl = _make_control_observation(row, {"control_interventions": {}})
        assert legacy_ctrl.context.interventions == {}

        model.zero_grad(set_to_none=True)
        loss, _ = compute_v8_apc_contrast_loss(model, [row])
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        ctx_grad = sum(
            float(p.grad.abs().sum().item())
            for p in model.ctx_encoder.parameters()
            if p.grad is not None
        )
        assert ctx_grad > 0.0, f"Expected non-zero ctx_encoder grad for {mode}"

    # Verify non-cytokine target (Adpgk) is rejected under cytokine mode
    assert _map_perturbation_to_context("Adpgk", "cytokine", "mc38_ifng_dox") is None


def test_arm_b_diffing_recovers_all_biological_patterns_and_drops_noise() -> None:
    """Comprehensive check across all v15 biological contrast patterns & non-perturbation drops."""
    mhc_by_id, mhc_tuple, id_to_slot = _mhc_catalog()

    # Build a synthetic samples table covering every key v15 arm-A / arm-B pair
    samples = pa.table(
        {
            "sample_id": pa.array(list(range(1, 25)), type=pa.int32()),
            "study_id": ["s"] * 24,
            "dataset_id": [
                "shapiro_2025_hap1",
                "shapiro_2025_hap1",
                "olsson_2022_dodm_ratio",
                "olsson_2022_dodm_ratio",
                "winter_2017_proteasome_mhc_cleavage",
                "winter_2017_proteasome_mhc_cleavage",
                "goldberg_2025_mapp",
                "goldberg_2025_mapp",
                "stamatakis_2020_erap1_erap2_irap",
                "stamatakis_2020_erap1_erap2_irap",
                "soh2024_digestion",
                "soh2024_digestion",
                "kaur_2023_b44_tapasin",
                "kaur_2023_b44_tapasin",
                "strazar_2023_monoallelic_hla2",
                "strazar_2023_monoallelic_hla2",
                "pxd051490_slp_dia_dda",
                "pxd051490_slp_dia_dda",
                "stopfer_2021_surequant_isomhc",
                "stopfer_2021_surequant_isomhc",
                "gomez_zepeda_2024_pasef",
                "gomez_zepeda_2024_pasef",
                "pollock_2021_tomahaq",
                "pollock_2021_tomahaq",
            ],
            "split": ["train"] * 24,
            "mhc_ids": pa.array(
                [
                    [],
                    [1],  # 1,2: hap1_b2m_ko (empty mhc_ids!) vs hap1_wt ([1])
                    [3],
                    [3],  # 3,4: olsson HLA-DO high OE vs dm_only
                    [],
                    [],  # 5,6: winter i20S vs c20S
                    [],
                    [],  # 7,8: goldberg MAPP Salmonella (c20S;i20S vs c20S)
                    [],
                    [],  # 9,10: stamatakis IRAP (LNPEP) vs no_enzyme
                    [],
                    [],  # 11,12: soh2024 t4h (240m) vs t0h (0m)
                    [1],
                    [2],  # 13,14: kaur B*44:02 vs B*44:05 allotype variant
                    [3],
                    [3],  # 15,16: strazar Torin1 inhibitor (MTOR)
                    [1],
                    [1],  # 17,18: pxd051490 TLR2_Amplivant vs TLR3_PolyIC
                    [1],
                    [1],  # 19,20: stopfer_2021_surequant_isomhc binimetinib (targeted_absolute)
                    [1],
                    [1],  # 21,22: gomez_zepeda timsTOF thunder vs none (DROP!)
                    [1],
                    [1],  # 23,24: pollock_2021_tomahaq Adpgk drug (DROP!)
                ],
                type=pa.list_(pa.int32()),
            ),
            "perturbation_mode": [
                "knockout",
                "none",
                "overexpression",
                "none",
                "allotype_variant",
                "none",
                "other",
                "none",
                "absent_vs_present",
                "none",
                "none",
                "none",
                "allotype_variant",
                "none",
                "inhibitor",
                "none",
                "other",
                "other",
                "inhibitor",
                "none",
                "none",
                "none",
                "drug",
                "cytokine",
            ],
            "perturbation_target": [
                "B2M",
                "",
                "HLA-DO",
                "",
                "PSMB8;PSMB9;PSMB10",
                "",
                "Salmonella_enterica_4h",
                "",
                "LNPEP",
                "",
                "",
                "",
                "HLA-B*44:02",
                "",
                "strepii_hla_drb1_11_01_torin",
                "",
                "TLR2_Amplivant_vs_TLR3_PolyIC",
                "TLR2_Amplivant_vs_TLR3_PolyIC",
                "MAP2K1;MAP2K2",
                "",
                "",
                "",
                "Adpgk",
                "IFNG",
            ],
            "active_machinery": [
                "",
                "B2M;TAP1;TAP2",
                "HLA-DM;HLA-DOA;HLA-DOB",
                "HLA-DM",
                "PSMB8;PSMB9;PSMB10;proteasome",
                "PSMB5;PSMB6;PSMB7;proteasome",
                "c20S;i20S;proteasome",
                "c20S;proteasome",
                "LNPEP",
                "",
                "PSMB5;PSMB6;PSMB7",
                "PSMB5;PSMB6;PSMB7",
                "TAPBP",
                "TAPBP",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            "absent_machinery": [
                "B2M",
                "",
                "",
                "HLA-DOA;HLA-DOB",
                "PSMB5;PSMB6;PSMB7",
                "PSMB8;PSMB9;PSMB10",
                "",
                "",
                "",
                "LNPEP",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            "cytokines": [""] * 24,
            "incubation_time_min": pa.array(
                [None] * 10 + [240.0, 0.0] + [None] * 12, type=pa.float32()
            ),
        }
    )

    # Use SCHEMA_VERSION=5 column names (comparison_type / comparison_id) to prove v5 compat too!
    contrasts_raw = pa.table(
        {
            "comparison_id": [f"cmp_{i}" for i in range(1, 13)],
            "comparison_type": [
                "apc_perturbation",
                "dm_editing",
                "proteasome_isoform",
                "proteasome_isoform",
                "erap_allotype",
                "proteasome_isoform",
                "apc_perturbation",
                "apc_perturbation",
                "apc_perturbation",
                "apc_perturbation",
                "apc_perturbation",
                "cytokine_stimulation",
            ],
            "sample_id_a": pa.array([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23], type=pa.int32()),
            "sample_id_b": pa.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], type=pa.int32()),
            "peptide": [
                "GILGFVFTL",
                "PKYVKQNTLKLAT",
                "NLVPMVATV",
                "YLQPRTFLL",
                "SIINFEKL",
                "FLPSDFFPSV",
                "EEYLKAWTF",
                "AAKILADATAKMVEA",
                "LLDFVRFMGV",
                "GLCTLVAML",
                "ELAGIGILTV",
                "ASMTNMELM",
            ],
            # NULL inherits sample_id_a's mhc_ids per Hitlist v2 / #288 contract
            "mhc_ids": pa.array([None for _ in range(12)], type=pa.list_(pa.int32())),
            "perturbation_target": [
                "B2M",
                "HLA-DO",
                "PSMB8;PSMB9;PSMB10",
                "Salmonella_enterica_4h",
                "LNPEP",
                "aSPIRE_FFH_t4h",
                "HLA-B*44:02",
                "strepii_hla_drb1_11_01_torin",
                "TLR2_Amplivant_vs_TLR3_PolyIC",
                "MAP2K1;MAP2K2",
                "gomez_2024_300ms_hela_thunder",
                "Adpgk",
            ],
            "condition_a": [
                "hap1_b2m_ko",
                "t2_dr4_dm_do_high",
                "winter2017_i20s_60m",
                "a549_mapp_infect_4h",
                "stamatakis2020_irap",
                "aSPIRE_FFH_t4h",
                "lcl721_221_b4402_wt",
                "strepii_hla_drb1_11_01_torin",
                "pxd051490_d4_av_dda",
                "skmel5_binimetinib_100nm",
                "gomez_2024_300ms_hela_thunder",
                "idadpgkg_mc38_ifn_gamma_dox",
            ],
            "condition_b": [
                "hap1_wildtype",
                "t2_dr4_dm_only",
                "winter2017_c20s_60m",
                "a549_mapp_ctrl_4h",
                "stamatakis2020_no_enzyme",
                "aSPIRE_FFH_t0h",
                "lcl721_221_b4405_wt",
                "strepii_hla_drb1_11_01_1hr",
                "pxd051490_d4_pic_dda",
                "skmel5_dmso",
                "gomez_2024_300ms_hela_none",
                "idadpgkg_mc38_ifn_gamma_ctrl",
            ],
            "value_a": pa.array(
                [0.0, 10.0, 8.0, 12.0, 5.0, 100.0, 9.0, 6.0, 7.0, 4.0, 5.0, 8.0],
                type=pa.float64(),
            ),
            "value_b": pa.array(
                [100.0, 2.0, 2.0, 3.0, 0.0, 0.0, 3.0, 3.0, 2.0, 2.0, 5.0, 2.0],
                type=pa.float64(),
            ),
            "delta_value": pa.array(
                [None, 2.3, 2.0, 2.0, None, None, 1.5, 1.0, 1.8, 1.0, 0.2, 2.0],
                type=pa.float32(),
            ),
            "delta_unit": [
                "presence_delta",
                "log2_fold_change",
                "log2_fold_change",
                "log2_fold_change",
                "presence_delta",
                "presence_delta",
                "log2_fold_change",
                "log2_fold_change",
                "log2_fold_change",
                "log2_fold_change",
                "log2_fold_change",
                "log2_fold_change",
            ],
        }
    )

    joined = _join_samples_columns(
        contrasts_raw, samples, sample_id_col="sample_id_a", include_sample_mhc_fallback=True
    )
    joined = _join_contrast_arm_b_columns(joined, samples)
    pool = build_apc_contrast_pool_from_contrasts(
        joined,
        mhc_by_id=mhc_by_id,
        mhc_tuple=mhc_tuple,
        id_to_slot=id_to_slot,
        split="train",
    )
    assert pool is not None
    by_id = {obs.observation_id: obs for obs in pool}

    # First 10 biological contrasts MUST survive; last 2 (gomez thunder + pollock Adpgk) MUST drop!
    assert set(by_id.keys()) == {f"cmp_{i}" for i in range(1, 11)}
    assert "cmp_11" not in by_id
    assert "cmp_12" not in by_id
    assert pool.stats["drop_reasons"]["non_perturbation_none_mode"] == 1
    assert pool.stats["drop_reasons"]["zero_resolvable_delta"] == 1

    # Verify exact biological semantics on each recovered contrast:
    # 1. B2M KO inherited arm-B MHC -> elution_observation (NOT MHC-free proteasome!)
    assert by_id["cmp_1"].endpoint == "elution_observation"
    assert len(by_id["cmp_1"].mhc) == 1
    assert by_id["cmp_1"].provenance[QUANT_CONTRAST_KEY]["fc_censor_status"] == "left_censored_loss"
    # 2. Olsson HLA-DO high OE -> transfection:HLA-DO + activity=2.0 vs lost on ctrl
    assert "transfection:HLA-DO" in by_id["cmp_2"].context.interventions
    assert by_id["cmp_2"].context.components["HLA-DO"].activity == pytest.approx(2.0)
    # 3. Winter i20S vs c20S -> enzyme i20s vs ctrl_enzyme c20s
    assert by_id["cmp_3"].context.enzyme == "i20s"
    assert by_id["cmp_3"].provenance[QUANT_CONTRAST_KEY]["control_enzyme"] == "c20s"
    # 4. Goldberg MAPP Salmonella -> i20S induction (PSMB8/9/10 gained vs lost on ctrl)
    assert "transfection:PSMB8" in by_id["cmp_4"].context.interventions
    assert by_id["cmp_4"].context.enzyme == "i20s"
    assert by_id["cmp_4"].provenance[QUANT_CONTRAST_KEY]["control_enzyme"] == "c20s"
    # 5. Stamatakis IRAP vs no_enzyme -> digest_observation, enzyme="irap" vs None
    assert by_id["cmp_5"].endpoint == "digest_observation"
    assert by_id["cmp_5"].context.enzyme == "irap"
    assert by_id["cmp_5"].provenance[QUANT_CONTRAST_KEY]["control_enzyme"] is None
    # 6. Soh2024 t4h vs t0h -> incubation_time_min 240.0 vs 0.0
    assert by_id["cmp_6"].context.preparation["incubation_time_min"] == pytest.approx(240.0)
    assert by_id["cmp_6"].provenance[QUANT_CONTRAST_KEY]["control_preparation"][
        "incubation_time_min"
    ] == pytest.approx(0.0)
    # 7. Kaur B*44:02 vs B*44:05 -> distinct control_mhc groove!
    ctrl_7 = _make_control_observation(
        by_id["cmp_7"], by_id["cmp_7"].provenance[QUANT_CONTRAST_KEY]
    )
    assert by_id["cmp_7"].mhc[0].groove1 != ctrl_7.mhc[0].groove1
    # 8. Strazar Torin1 -> inhibitor:MTOR
    assert "inhibitor:MTOR" in by_id["cmp_8"].context.interventions
    # 9. PXD051490 TLR2 vs TLR3 -> agonist:TLR2 on pert, agonist:TLR3 on ctrl
    ctrl_9 = _make_control_observation(
        by_id["cmp_9"], by_id["cmp_9"].provenance[QUANT_CONTRAST_KEY]
    )
    assert "agonist:TLR2" in by_id["cmp_9"].context.interventions
    assert "agonist:TLR3" in ctrl_9.context.interventions
    # 10. Stopfer SureQuant isoMHC -> targeted_absolute (un-centered!)
    assert by_id["cmp_10"].provenance[QUANT_CONTRAST_KEY]["calibration_mode"] == "targeted_absolute"

    # Full PrestoV8 forward + backward + evaluator across ALL 10 recovered contrasts!
    model = _tiny_v8()
    all_10 = [by_id[f"cmp_{i}"] for i in range(1, 11)]
    loss, met = compute_v8_apc_contrast_loss(model, all_10)
    assert loss is not None and torch.isfinite(loss)
    assert met["apc_contrast_pairs"] == 10.0
    loss.backward()

    # After 1 step (or evaluating the 9 non-zero-init-modulator rows), check evaluator sanity!
    eval_9 = [by_id[f"cmp_{i}"] for i in range(1, 11) if i != 6]
    res = evaluate_v8_apc_contrast_suite(model, eval_9)
    assert res["n_pairs"] == 9
    assert res["frac_nonzero_pred_delta"] == pytest.approx(1.0)
    assert "by_dataset" in res and "shapiro_2025_hap1" in res["by_dataset"]


def test_bug2_indirect_ms_propagates_perturbation_context_and_filters_identical_arms() -> None:
    """Bug #2 guard: #243 DD carries bio context (non-zero ctx_encoder grad) & skips flat pairs."""
    mhc_by_id, _, _ = _mhc_catalog()
    a2 = mhc_by_id[1]
    mhc_tbl = pa.table(
        {
            "mhc_id": pa.array([1], type=pa.int32()),
            "canonical_allele": ["HLA-A*02:01"],
            "mhc_class": ["I"],
            "gene": ["A"],
            "species": ["Homo sapiens"],
            "species_category": ["human"],
            "is_mutant": [False],
            "groove1": [a2.groove1],
            "groove2": [a2.groove2],
            "stalk1": [""],
            "stalk2": [""],
            "binding_groove": [""],
            "groove_surface": [""],
        }
    )
    # s10 (ERAP1 KO) vs s11 (WT) -> ACTIVE perturbation pair!
    # s12 (none) vs s13 (none) -> IDENTICAL MHC + MS + bio context -> MUST BE SKIPPED!
    samples_tbl = pa.table(
        {
            "sample_id": pa.array([10, 11, 12, 13], type=pa.int32()),
            "sample_key": ["erap1_ko", "wt", "rep1", "rep2"],
            "study_id": ["st1", "st1", "st2", "st2"],
            "dataset_id": ["ds1", "ds1", "ds2", "ds2"],
            "split": ["train", "train", "train", "train"],
            "mhc_ids": pa.array([[1], [1], [1], [1]], type=pa.list_(pa.int32())),
            "mhc_class": ["I"] * 4,
            "ms_acquisition_scheme": ["dda"] * 4,
            "ms_analyzer_family": ["orbitrap"] * 4,
            "ms_alkylation_state": ["unalkylated"] * 4,
            "perturbation_mode": ["knockout", "none", "none", "none"],
            "perturbation_target": ["ERAP1", "", "", ""],
            "cell_line_name": ["a375", "a375", "hela", "hela"],
        }
    )
    mhc_ms_tbl = pa.table(
        {
            "obs_id": pa.array(list(range(1, 9)), type=pa.int64()),
            "sample_id": pa.array([10, 10, 11, 11, 12, 12, 13, 13], type=pa.int32()),
            "peptide": ["GILGFVFTL", "NLVPMVATV"] * 4,
            "mhc_ids": pa.array([[1]] * 8, type=pa.list_(pa.int32())),
            "detected": pa.array([True] * 8, type=pa.bool_()),
            "intensity": pa.array(
                [500.0, 5000.0, 4000.0, 1000.0, 1000.0, 2000.0, 1100.0, 2100.0],
                type=pa.float64(),
            ),
            "intensity_unit": ["peak_area"] * 8,
            "lod_value": pa.array([None] * 8, type=pa.float64()),
            "lod_basis": [""] * 8,
            "is_primary_precursor": pa.array([True] * 8, type=pa.bool_()),
            "is_potential_contaminant": pa.array([False] * 8, type=pa.bool_()),
        }
    )
    contrasts_tbl = pa.table(
        {
            "contrast_type": ["apc_perturbation", "apc_perturbation"],
            "sample_id_a": pa.array([10, 12], type=pa.int32()),
            "sample_id_b": pa.array([11, 13], type=pa.int32()),
            "peptide": ["GILGFVFTL", "GILGFVFTL"],
            "delta_value": pa.array([-3.0, 0.1], type=pa.float32()),
        }
    )

    sampler = IndirectMSIntensitySampler.from_tables(
        mhc_table=mhc_tbl,
        samples_table=samples_tbl,
        mhc_ms_table=mhc_ms_tbl,
        contrasts_table=contrasts_tbl,
        policy=HitlistV2LoadPolicy(splits=("train",)),
    )
    summ = sampler.summary()
    assert summ["double_difference_arm_pairs"] == 1
    assert summ["dd_arm_pairs_skipped_identical_context"] == 1

    bundle = sampler.sample_bundle(random.Random(3), n_double_diff_quads=2)
    assert len(bundle.double_diff_quads) == 2
    q0 = bundle.double_diff_quads[0]
    assert "knockout:ERAP1" in q0.item_i_a.interventions
    assert q0.item_i_b.interventions == {}

    model = _tiny_v8()
    model.zero_grad(set_to_none=True)
    loss, met = compute_v8_indirect_ms_intensity_loss(
        model, bundle, IndirectMSIntensityConfig(double_diff_weight=1.0)
    )
    assert loss is not None and torch.isfinite(loss)
    assert "loss_ms_double_diff" in met
    loss.backward()
    ctx_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.ctx_encoder.parameters()
        if p.grad is not None
    )
    assert ctx_grad > 0.0, "#243 double-difference must propagate live grads into ctx_encoder!"


def test_v5_paired_comparisons_and_tapasin_quarantine(tmp_path: Path) -> None:
    """SCHEMA_VERSION=5 paired_comparisons.parquet + tapasin_dependence_score quarantine."""
    mhc_by_id, _, _ = _mhc_catalog()
    a2 = mhc_by_id[1]
    rel = tmp_path / "v16_synth"
    rel.mkdir()
    (rel / "manifest.json").write_text(
        json.dumps({"schema_version": 5, "tables": ["mhc", "samples", "mhc_ms_peptides"]}),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01"],
                "mhc_class": ["I"],
                "gene": ["A"],
                "species": ["Homo sapiens"],
                "species_category": ["human"],
                "is_mutant": [False],
                "groove1": [a2.groove1],
                "groove2": [a2.groove2],
                "stalk1": [""],
                "stalk2": [""],
                "binding_groove": [""],
                "groove_surface": [""],
            }
        ),
        rel / "mhc.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array([1, 2], type=pa.int32()),
                "study_id": ["st1", "st1"],
                "dataset_id": ["ds1", "ds1"],
                "split": ["train", "train"],
                "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int32())),
                "mhc_class": ["I", "I"],
                "perturbation_mode": ["knockout", "none"],
                "perturbation_target": ["ERAP1", ""],
            }
        ),
        rel / "samples.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([1], type=pa.int64()),
                "sample_id": pa.array([1], type=pa.int32()),
                "peptide": ["GILGFVFTL"],
                "mhc_ids": pa.array([[1]], type=pa.list_(pa.int32())),
                "detected": pa.array([True], type=pa.bool_()),
                "is_primary_precursor": pa.array([True], type=pa.bool_()),
            }
        ),
        rel / "mhc_ms_peptides.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array([10, 11], type=pa.int64()),
                "sample_id": pa.array([1, 1], type=pa.int32()),
                "peptide": ["GILGFVFTL", "NLVPMVATV"],
                "endpoint": ["proteasome_cleavage", "tapasin_dependence_score"],
                "value": pa.array([1.0, 2.5], type=pa.float64()),
                "unit": ["binary", "ratio"],
                "qualifier": ["=", "="],
            }
        ),
        rel / "processing_assays.parquet",
    )
    # SCHEMA_VERSION=5 filename & column names
    pq.write_table(
        pa.table(
            {
                "comparison_id": pa.array([101, 102], type=pa.int64()),
                "comparison_type": ["apc_perturbation", "dia_vs_dda"],
                "sample_id_a": pa.array([1, 1], type=pa.int32()),
                "sample_id_b": pa.array([2, 2], type=pa.int32()),
                "peptide": ["GILGFVFTL", "NLVPMVATV"],
                "mhc_ids": pa.array([[1], [1]], type=pa.list_(pa.int32())),
                "perturbation_target": ["ERAP1", "acquisition_dia_vs_dda"],
                "condition_a": ["erap1_ko", "dia"],
                "condition_b": ["wt", "dda"],
                "delta_value": pa.array([-2.0, 1.0], type=pa.float32()),
                "delta_unit": ["log2_fold_change", "median_centered_log2_delta"],
            }
        ),
        rel / "paired_comparisons.parquet",
    )

    exp = load_hitlist_v2_release(rel, policy=HitlistV2LoadPolicy(splits=("train",)))
    # tapasin_dependence_score was quarantined safely; remaining processing row materializes cleanly
    assert exp.normalization_receipt["quarantined_rows"]["allele_level_no_peptide"] == 1
    proc_pool = exp.streams["antigen_processing_cleavage"]
    assert len(proc_pool) == 1
    assert proc_pool[0].endpoint == "proteasome_observation"

    # paired_comparisons.parquet + comparison_type work for both APC contrasts and DIA-vs-DDA
    apc = build_apc_contrast_pool_from_contrasts(
        exp.contrasts_table,
        mhc_by_id=exp.mhc_catalog,
        mhc_tuple=exp.mhc_tuple,
        id_to_slot=exp.mhc_id_to_slot,
        split="train",
    )
    assert apc is not None and len(apc) == 1
    dia = extract_dia_vs_dda_pairs_from_contrasts(exp.contrasts_table, split="train")
    assert len(dia) == 1 and dia[0][0] == "NLVPMVATV"
    assert dia[0][1] == pytest.approx(math.log10(2.0), abs=1e-5)

    # Verify offline_context_signature detects identical vs distinct contexts
    s0 = offline_context_signature(interventions={}, cytokines={}, components={})
    s1 = offline_context_signature(
        interventions={"knockout:ERAP1": {"state": "present"}}, cytokines={}, components={}
    )
    assert s0 != s1
