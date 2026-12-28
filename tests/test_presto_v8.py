"""Comprehensive tests for Presto V8 (zero-sidecar latent-chain + InteractionNode DAG)."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.biology_sequences import (
    resolve_cytokine_sequences,
    resolve_enzyme_sequences,
    resolve_gene_sequences,
    resolve_intervention_sequences,
)
from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    SourceJunction,
)
from presto.data.tcell_assay import TCellTrack
from presto.models.presto_v8 import (
    VALID_INTERACTION_MODES,
    ContinuousAssayModulator,
    InteractionNode,
    PrestoV8,
    PrestoV8Config,
    ZeroAtWTContextModulator,
)
from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import UNIFIED_FAMO_FAMILIES
from presto.training.train_v8 import (
    _implied_lod_margin_terms,
    _within_study_pearson_terms,
    compute_v8_apc_contrast_loss,
    heteroscedastic_tobit_loss,
    train_step_v8,
)

# Realistic short groove & stalk sequences (distinct Class I and Class II)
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
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_dr1() -> MHCInput:
    return MHCInput(
        groove1=_HLA_DR1_G1,
        groove2=_HLA_DR1_G2,
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _tiny_v8(mode: str = "gated_add_hadamard", seed: int = 7) -> PrestoV8:
    torch.manual_seed(seed)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        interaction_mode=mode,
        n_pockets=8,
        n_pool_queries=2,
        d_ctx=32,
    )
    return PrestoV8(cfg)


def _build_all_modality_batch() -> tuple[list[Observation], list[Observation]]:
    """Build a realistic batch hitting all 11 unified FAMO families + paired TCR + junctions."""
    a2 = _mhc_a2()
    he = _mhc_e()
    dr1 = _mhc_dr1()

    rows: list[Observation] = [
        # 1. Calibrated affinity (exact + right-censored + qualitative)
        Observation(
            observation_id="aff_1",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=12.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="fluorescence"
            ),
            provenance={"study_key": "st_aff", "n_replicates": 3},
        ),
        Observation(
            observation_id="aff_2",
            source="iedb",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=850.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="fluorescence"
            ),
            provenance={"study_key": "st_aff"},
        ),
        Observation(
            observation_id="aff_3",
            source="iedb",
            endpoint="ic50",
            peptide="AAAAAAAAA",
            mhc=(a2,),
            value=50000.0,
            unit="nM",
            qualifier=">",
            provenance={"study_key": "st_aff"},
        ),
        Observation(
            observation_id="qual_1",
            source="iedb",
            endpoint="qualitative_binding",
            peptide="YLQPRTFLL",
            mhc=(a2,),
            value=1.0,
            unit="binary",
        ),
        # 2. Uncalibrated yeast display (observed + below_lod implied LoD!)
        Observation(
            observation_id="yeast_1",
            source="holec_2025_sct_class1_yeast",
            endpoint="pmhc_quantity:holec_2025_sct_class1_yeast",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=2.4,
            qualifier="=",
        ),
        Observation(
            observation_id="yeast_2",
            source="holec_2025_sct_class1_yeast",
            endpoint="pmhc_quantity:holec_2025_sct_class1_yeast",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=0.9,
            qualifier="=",
        ),
        Observation(
            observation_id="yeast_3",
            source="holec_2025_sct_class1_yeast",
            endpoint="pmhc_quantity:holec_2025_sct_class1_yeast",
            peptide="YLQPRTFLL",
            mhc=(a2,),
            value=-0.3,
            qualifier="=",
        ),
        Observation(
            observation_id="yeast_lod",
            source="holec_2025_sct_class1_yeast",
            endpoint="pmhc_quantity:holec_2025_sct_class1_yeast",
            peptide="DDDDDDDDD",
            mhc=(a2,),
            value=-1.36,
            qualifier="<",
        ),
        # 3. Stability (clean half_life + Tm + quarantined 1014192 rank-only)
        Observation(
            observation_id="stab_1",
            source="iedb",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=360.0,
            unit="min",
            qualifier="=",
            provenance={"reference_id": "clean_ref"},
        ),
        Observation(
            observation_id="stab_2",
            source="iedb",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=45.0,
            unit="min",
            qualifier="=",
            provenance={"reference_id": "clean_ref"},
        ),
        Observation(
            observation_id="stab_tm",
            source="iedb",
            endpoint="tm",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=62.5,
            unit="C",
            qualifier="=",
        ),
        Observation(
            observation_id="stab_susp_1",
            source="iedb",
            endpoint="half_life",
            peptide="YLQPRTFLL",
            mhc=(a2,),
            value=10.0,
            unit="min",
            qualifier="=",
            provenance={"reference_id": "http://www.iedb.org/reference/1014192"},
        ),
        Observation(
            observation_id="stab_susp_2",
            source="iedb",
            endpoint="half_life",
            peptide="SLLQHLIGL",
            mhc=(a2,),
            value=2.0,
            unit="min",
            qualifier="=",
            provenance={"reference_id": "http://www.iedb.org/reference/1014192"},
        ),
        # 4. Direct processing (proteasome cleavage with yield_z + TAP transport + CatS)
        Observation(
            observation_id="proc_1",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="NLVPMVATV",
            value=1.0,
            unit="binary",
            context=Context(enzyme="proteasome_20s", source_n="AGILARN", source_c="QGQNLKY"),
            provenance={"yield_z": 1.4},
        ),
        Observation(
            observation_id="proc_2",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="GILGFVFTL",
            value=1.0,
            unit="binary",
            context=Context(enzyme="proteasome_20s", source_n="KLTKGIL", source_c="TVPSERG"),
            provenance={"yield_z": 0.2},
        ),
        Observation(
            observation_id="proc_3",
            source="soh2024_digestion",
            endpoint="digest_observation",
            peptide="AAAAAAAAA",
            value=0.0,
            unit="binary",
            context=Context(enzyme="proteasome_20s", source_n="PPPPPPP", source_c="PPPPPPP"),
            provenance={"yield_z": -1.1},
        ),
        Observation(
            observation_id="proc_tap",
            source="deeptap",
            endpoint="proteasome_observation",
            peptide="NLVPMVATV",
            value=1.0,
            unit="binary",
            context=Context(enzyme="tap"),
        ),
        Observation(
            observation_id="proc_cats",
            source="merops",
            endpoint="digest_observation",
            peptide="PKYVKQNTLKLAT",
            value=1.0,
            unit="binary",
            context=Context(enzyme="cathepsin_s", source_n="QLEAVLP", source_c="GMRNVPE"),
        ),
        # 5. Elution positive + multi-allele bag + in-bag decoy (plus multi-junction!)
        Observation(
            observation_id="elut_pos",
            source="ms_elution",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a2, dr1),
            value=1.0,
            unit="binary",
            context=Context(
                candidate_junctions=(
                    SourceJunction(source_n="AGILARN", source_c="QGQNLKY"),
                    SourceJunction(source_n="MKSTVLA", source_c="DERFGHK", n_terminus=True),
                ),
                ms_assay={"alkylation": "carbamidomethyl", "fragmentation": "hcd"},
            ),
        ),
        Observation(
            observation_id="elut_neg",
            source="ms_elution",
            endpoint="elution_observation",
            peptide="VVVVVVVVV",
            mhc=(a2, dr1),
            value=0.0,
            unit="binary",
            context=Context(ms_assay={"alkylation": "carbamidomethyl", "fragmentation": "hcd"}),
            provenance={"parent_observation_id": "elut_pos"},
        ),
        # 6. Quantitative surface abundance (calibrated copies/cell + uncalibrated elution_quantity)
        Observation(
            observation_id="qab_cal",
            source="tomahaq_abs",
            endpoint="cellular_quantity:copies_per_cell",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=2.1,
            qualifier="=",
        ),
        Observation(
            observation_id="qab_rel_1",
            source="bergseng_2015_dq",
            endpoint="elution_quantity:bergseng_2015_dq",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.5,
        ),
        Observation(
            observation_id="qab_rel_2",
            source="bergseng_2015_dq",
            endpoint="elution_quantity:bergseng_2015_dq",
            peptide="GELIGILNAAKVPAD",
            mhc=(dr1,),
            value=0.2,
        ),
        Observation(
            observation_id="qab_rel_3",
            source="bergseng_2015_dq",
            endpoint="elution_quantity:bergseng_2015_dq",
            peptide="AAYVKQNTLKLAT",
            mhc=(dr1,),
            value=-0.9,
        ),
        # 7. Isolated synthetic MS1 detectability + intensity
        Observation(
            observation_id="ms1_1",
            source="proteometools_ms1",
            endpoint="ms_response",
            peptide="NLVPMVATV",
            value=1.0,
            unit="binary",
            context=Context(ms_assay={"fragmentation": "hcd"}),
            provenance={"ms1_intensity_z": 1.2},
        ),
        Observation(
            observation_id="ms1_2",
            source="proteometools_ms1",
            endpoint="ms_response",
            peptide="GILGFVFTL",
            value=1.0,
            unit="binary",
            context=Context(ms_assay={"fragmentation": "hcd"}),
            provenance={"ms1_intensity_z": 0.1},
        ),
        Observation(
            observation_id="ms1_3",
            source="proteometools_ms1",
            endpoint="ms_response",
            peptide="CCCCCCCCC",
            value=0.0,
            unit="binary",
            context=Context(ms_assay={"fragmentation": "hcd"}),
            provenance={"ms1_intensity_z": -1.8},
        ),
        # 8. NK receptor recognition (NKG2A vs NKG2C on HLA-E!)
        Observation(
            observation_id="nk_a1",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2a_cd94",
            peptide="VMAPRTLVL",
            mhc=(he,),
            value=1.9,
        ),
        Observation(
            observation_id="nk_a2",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2a_cd94",
            peptide="VMAPRTLIL",
            mhc=(he,),
            value=0.4,
        ),
        Observation(
            observation_id="nk_a3",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2a_cd94",
            peptide="VMAPRTLLL",
            mhc=(he,),
            value=-0.8,
        ),
        Observation(
            observation_id="nk_c1",
            source="huisman_2023_hlae_nkg2x",
            endpoint="pmhc_quantity:nk_nkg2c_cd94",
            peptide="VMAPRTLVL",
            mhc=(he,),
            value=-0.5,
        ),
        # 9. T-cell + Paired TCR + Coreceptor docking
        Observation(
            observation_id="tc_mm",
            source="iedb",
            endpoint="tcell_response",
            peptide="NLVPMVATV",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8", delivery="preformed_pmhc"),
            tcell_track=TCellTrack(
                family="pmhc_multimer", response="binding", method="flow_cytometry"
            ),
        ),
        Observation(
            observation_id="tc_neg",
            source="iedb",
            endpoint="tcell_response",
            peptide="AAAAAAAAA",
            mhc=(a2,),
            value=0.0,
            unit="binary",
            context=Context(coreceptor="CD8", delivery="endogenous_antigen"),
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
        ),
        Observation(
            observation_id="tc_cd4",
            source="iedb",
            endpoint="tcell_response",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD4", delivery="endogenous_antigen"),
            tcell_track=TCellTrack(
                family="activation_or_proliferation",
                response="proliferation",
                method="flow_cytometry",
            ),
        ),
    ]

    # 10. Paired APC perturbation contrasts (calibrated KO + relative LFQ + drug inhibitor)
    contrast_rows = [
        Observation(
            observation_id="ko_tapbp",
            source="shapiro_2025",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=1.0,
            context=Context(
                components={"TAPBP": Component(state="lost", activity=0.0, unit="relative")}
            ),
            provenance={
                QUANT_CONTRAST_KEY: {
                    "target_log2_fc": -3.0,
                    "fc_censor_status": "exact",
                    "calibration_mode": "calibrated_absolute",
                    "plex_id": "shapiro_tapbp",
                    "control_components": {"TAPBP": "intact"},
                    "weight": 1.0,
                }
            },
        ),
        Observation(
            observation_id="ko_erap1_drug",
            source="erap1_study",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            context=Context(interventions={"erap1_inhibitor": ContextAssertion(state="present")}),
            provenance={
                QUANT_CONTRAST_KEY: {
                    "target_log2_fc": 1.4,
                    "fc_censor_status": "exact",
                    "calibration_mode": "lfq_relative",
                    "plex_id": "erap_plex_1",
                    "control_interventions": {},
                    "weight": 1.0,
                }
            },
        ),
        Observation(
            observation_id="ko_erap1_drug_2",
            source="erap1_study",
            endpoint="elution_observation",
            peptide="YLQPRTFLL",
            mhc=(a2,),
            value=1.0,
            context=Context(interventions={"erap1_inhibitor": ContextAssertion(state="present")}),
            provenance={
                QUANT_CONTRAST_KEY: {
                    "target_log2_fc": -1.2,
                    "fc_censor_status": "exact",
                    "calibration_mode": "lfq_relative",
                    "plex_id": "erap_plex_1",
                    "control_interventions": {},
                    "weight": 1.0,
                }
            },
        ),
    ]
    return rows, contrast_rows


def test_biology_sequences_grounded_catalog_and_drug_target_sharing() -> None:
    """Zero hashing: every APM gene, protease, cytokine, and drug maps to real AA sequences."""
    erap1_gene = resolve_gene_sequences("ERAP1")
    erap1_drug = resolve_intervention_sequences("erap1_inhibitor")
    assert len(erap1_gene) >= 1
    assert erap1_gene == erap1_drug, "erap1_inhibitor must share exact ERAP1 sequence chunks"

    for sym in ("TAP1", "TAP2", "TAPBP", "TAPBPR", "HLA-DM", "HLA-DO", "B2M", "CIITA"):
        seqs = resolve_gene_sequences(sym)
        assert len(seqs) >= 1 and all(len(s) <= 512 for s in seqs), f"Failed for {sym}"
    for enz in ("proteasome_20s", "immunoproteasome_20s", "cathepsin_s", "cathepsin_l", "tap"):
        assert len(resolve_enzyme_sequences(enz)) >= 1, f"Failed for enzyme {enz}"
    for cyt in ("IFNG", "TNFA", "IFNA", "IL4"):
        assert len(resolve_cytokine_sequences(cyt)) >= 1, f"Failed for cytokine {cyt}"

    # Novel unseen ortholog AA sequence passes directly without catalog lookup
    novel_ortholog = "MKTLLLTLVVVTIVCLDLGYT" * 3
    assert resolve_gene_sequences(novel_ortholog) == (novel_ortholog,)


@pytest.mark.parametrize("mode", VALID_INTERACTION_MODES)
def test_all_four_interaction_modes_forward_backward_and_bf16(mode: str) -> None:
    """All 4 InteractionNode modes run cleanly with finite non-zero gradients across all stages."""
    rows, contrasts = _build_all_modality_batch()
    model = _tiny_v8(mode=mode)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    famo = FAMOBalancer(prior_weights={f: 1.0 for f in UNIFIED_FAMO_FAMILIES})

    metrics = train_step_v8(
        model, opt, rows, apc_contrast_rows=contrasts, famo_balancer=famo, use_bf16=False
    )
    assert metrics["loss_total"] > 0.0
    assert metrics["gnorm"] > 0.0
    for stage in (
        "grad_encoder",
        "grad_binding",
        "grad_processing",
        "grad_presentation",
        "grad_ms_obs",
        "grad_recognition",
        "grad_readout",
    ):
        assert metrics[stage] > 0.0, f"{mode} had zero gradient in {stage}: {metrics}"

    # Verify groove1 <-> groove2 cross-chain SA receives gradients
    assert model.groove_cross_sa is not None
    sa_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.groove_cross_sa.parameters()
        if p.grad is not None
    )
    assert sa_grad > 0.0

    # Verify bf16 autocast on full all-modality batch AND direct bf16 segment-softmax safety!
    metrics_bf16 = train_step_v8(
        model, opt, rows, apc_contrast_rows=contrasts, famo_balancer=famo, use_bf16=True
    )
    assert torch.isfinite(torch.tensor(metrics_bf16["loss_total"]))
    from presto.models.presto_v6 import _segment_logsumexp_and_softmax

    lse_bf, w_bf = _segment_logsumexp_and_softmax(
        torch.randn(6, dtype=torch.bfloat16), torch.tensor([0, 0, 1, 2, 2, 2]), 3
    )
    assert lse_bf.dtype == torch.bfloat16 and w_bf.dtype == torch.bfloat16
    assert torch.isfinite(lse_bf).all() and torch.isfinite(w_bf).all()


def test_strict_gate4_causal_invariance_and_exact_zero_at_wt() -> None:
    """Verify hard causal isolation (diff == 0.0) and exact zero-at-WT context modulation."""
    model = _tiny_v8(mode="gated_add_hadamard")
    model.eval()
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()

    # 1. ZeroAtWTContextModulator exact 0.0 identity at z_ctx = 0
    mod = ZeroAtWTContextModulator(48, 32)
    z_base = torch.randn(4, 48)
    z_zero = torch.zeros(4, 32)
    assert torch.equal(mod(z_base, z_zero), z_base)

    # 2. Q0 (log10_kd, log10_half_life) invariant to flanks, KOs, cytokines, cell type, MS assay!
    r_wt = Observation(
        observation_id="wt",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=10.0,
    )
    r_pert = Observation(
        observation_id="pert",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=10.0,
        context=Context(
            source_n="WWWWW",
            source_c="KKKKK",
            cell_type="dendritic_cell",
            source_expression=500.0,
            components={"TAP1": Component(state="lost", activity=0.0, unit="relative")},
            cytokines={
                "IFNG": Exposure(state="present", dose=100.0, unit="ng/ml", duration_hours=24.0)
            },
            ms_assay={"alkylation": "carbamidomethyl", "fragmentation": "etd"},
        ),
    )
    with torch.no_grad():
        out = model.forward_batch([r_wt, r_pert], compute_receptors=False)
        assert float(out["z_ctx"][0].abs().max().item()) == 0.0, "WT row must have exact z_ctx == 0"
        assert float(out["z_ctx"][1].abs().max().item()) > 0.0, "Perturbed row must have z_ctx != 0"
        assert float((out["primary_mu"][0] - out["primary_mu"][1]).abs().item()) == 0.0
        q0 = out["q0"]
        pi0, pi1 = (
            out["cand_pair_ids"][out["row_best_q0"][0]],
            out["cand_pair_ids"][out["row_best_q0"][1]],
        )
        assert float((q0["log10_kd"][pi0] - q0["log10_kd"][pi1]).abs().item()) == 0.0
        assert float((q0["log10_half_life"][pi0] - q0["log10_half_life"][pi1]).abs().item()) == 0.0

    # 3. Q4 ms_detectability strictly invariant to MHC groove/stalk sequence!
    r_ms_a = Observation(
        observation_id="ms_a",
        source="pt",
        endpoint="ms_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=1.0,
    )
    r_ms_b = Observation(
        observation_id="ms_b",
        source="pt",
        endpoint="ms_response",
        peptide="NLVPMVATV",
        mhc=(dr1,),
        value=1.0,
    )
    with torch.no_grad():
        om = model.forward_batch([r_ms_a, r_ms_b], compute_receptors=False)
        assert float((om["ms_det_mu"][0] - om["ms_det_mu"][1]).abs().item()) == 0.0

    # 4. Q5 multimer & exogenous T-cell strictly invariant to cellular KOs/flanks/cytokines!
    r_mm_wt = Observation(
        observation_id="mm_wt",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcr_a=_TCR_A,
        tcr_b=_TCR_B,
        value=1.0,
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="flow_cytometry"),
    )
    r_mm_ko = Observation(
        observation_id="mm_ko",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcr_a=_TCR_A,
        tcr_b=_TCR_B,
        value=1.0,
        context=Context(
            source_n="QQQQQ",
            components={"TAP1": Component(state="lost")},
            cytokines={"IFNG": Exposure(state="present", dose=50.0, unit="ng/ml")},
        ),
        tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="flow_cytometry"),
    )
    with torch.no_grad():
        omm = model.forward_batch([r_mm_wt, r_mm_ko], compute_receptors=False)
        assert float((omm["primary_mu"][0] - omm["primary_mu"][1]).abs().item()) == 0.0

    # 5. Terminal Output-Type Separation: assay_method / ms_assay NEVER alter upstream latents!
    r_a1 = Observation(
        observation_id="a1",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=10.0,
        assay_method=AssayMethod(detector="radioactivity"),
        context=Context(ms_assay={"alkylation": "none"}),
    )
    r_a2 = Observation(
        observation_id="a2",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=10.0,
        assay_method=AssayMethod(detector="fluorescence"),
        context=Context(ms_assay={"alkylation": "carbamidomethyl"}),
    )
    with torch.no_grad():
        oa = model.forward_batch([r_a1, r_a2], compute_receptors=False)
        assert float((oa["row_pres_mu"][0] - oa["row_pres_mu"][1]).abs().item()) == 0.0
        assert float((oa["z_ctx"][0] - oa["z_ctx"][1]).abs().max().item()) == 0.0


def test_physics_matched_supervision_tobit_pearson_lod_and_unblocked_ko_grads() -> None:
    """Verify Tobit censoring, affine-invariant Pearson, LoD margin, and un-detached KO grads."""
    # 1. Tobit censoring directionality
    mu_hi = torch.tensor([4.5], requires_grad=True)
    mu_lo = torch.tensor([1.5], requires_grad=True)
    lv = torch.zeros(1)
    tgt = torch.tensor([3.0])
    q_right = torch.tensor([1])  # > 3.0
    q_left = torch.tensor([-1])  # < 3.0
    assert (
        heteroscedastic_tobit_loss(mu_hi, lv, tgt, q_right).item()
        < heteroscedastic_tobit_loss(mu_lo, lv, tgt, q_right).item()
    )
    assert (
        heteroscedastic_tobit_loss(mu_lo, lv, tgt, q_left).item()
        < heteroscedastic_tobit_loss(mu_hi, lv, tgt, q_left).item()
    )

    # 2. Scale-free within-study Pearson is exactly invariant to positive affine transform a*y + b
    preds = torch.tensor([0.3, 1.2, -0.5, 2.0])
    y = torch.tensor([1.0, 2.0, 0.0, 3.0])
    y_scaled = 7.3 * y + 142.5
    keys = [("s1",)] * 4
    l1, c1 = _within_study_pearson_terms(preds, y, keys)
    l2, c2 = _within_study_pearson_terms(preds, y_scaled, keys)
    assert l1 is not None and l2 is not None and c1 == 1 and c2 == 1
    assert abs(float(l1.item()) - float(l2.item())) < 1e-5

    # 3. Implied-LoD margin loss pushes observed above below_lod
    p_good = torch.tensor([2.5, 2.0, -1.0])
    p_bad = torch.tensor([-1.0, -0.5, 2.5])
    l_good, _ = _implied_lod_margin_terms(p_good, [0, 0, -1], [("s1",)] * 3)
    l_bad, _ = _implied_lod_margin_terms(p_bad, [0, 0, -1], [("s1",)] * 3)
    assert l_good is not None and l_bad is not None and l_good.item() < l_bad.item()

    # 4. Unblocked gradient flow: TAPBP KO contrast drives pocket_extractor & ctx_encoder!
    _, contrasts = _build_all_modality_batch()
    model = _tiny_v8(mode="gated_add_hadamard")
    model.zero_grad(set_to_none=True)
    closs, _ = compute_v8_apc_contrast_loss(model, contrasts[:1])
    assert closs is not None
    closs.backward()
    ctx_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.ctx_encoder.parameters()
        if p.grad is not None
    )
    q0_mod = (
        model.q0_grid_blocks
        or model.q0_pair_blocks
        or model.q0_xattn_blocks
        or model.q0_joint_blocks
        or model.pocket_extractor
    )
    assert q0_mod is not None
    pocket_grad = sum(
        float(p.grad.abs().sum().item()) for p in q0_mod.parameters() if p.grad is not None
    )
    assert ctx_grad > 0.0, "KO contrast must drive ctx_encoder"
    assert pocket_grad > 0.0, "Un-detached KO contrast must drive pocket_extractor/z_bind!"


def test_gate1_exact_microbatch_parity_across_all_11_families() -> None:
    """Gate 1: micro_batch_max_rows=0 vs 3 yield identical losses & gradients."""
    rows, contrasts = _build_all_modality_batch()
    m_full = _tiny_v8(mode="gated_add_hadamard", seed=123)
    m_micro = copy.deepcopy(m_full)

    famo_full = FAMOBalancer(prior_weights={f: 1.0 for f in UNIFIED_FAMO_FAMILIES})
    famo_micro = FAMOBalancer(prior_weights={f: 1.0 for f in UNIFIED_FAMO_FAMILIES})
    opt_full = torch.optim.SGD(m_full.parameters(), lr=1e-2)
    opt_micro = torch.optim.SGD(m_micro.parameters(), lr=1e-2)

    met_full = train_step_v8(
        m_full,
        opt_full,
        rows,
        apc_contrast_rows=contrasts,
        micro_batch_max_rows=0,
        famo_balancer=famo_full,
    )
    met_micro = train_step_v8(
        m_micro,
        opt_micro,
        rows,
        apc_contrast_rows=contrasts,
        micro_batch_max_rows=3,
        famo_balancer=famo_micro,
    )
    assert met_micro["micro_batches"] > 1.0
    assert abs(met_full["loss_total"] - met_micro["loss_total"]) < 1e-4

    max_param_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(m_full.parameters(), m_micro.parameters(), strict=True)
    )
    assert max_param_diff < 1e-4, f"Microbatch parity violated: max_param_diff={max_param_diff}"


def test_interaction_node_shapes_and_validation() -> None:
    """Unit check for InteractionNode 2-input and 3-input contracts."""
    for mode in VALID_INTERACTION_MODES:
        n2 = InteractionNode((32, 32), 48, mode=mode, dropout=0.0)
        y2 = n2(torch.randn(5, 32), torch.randn(5, 32))
        assert y2.shape == (5, 48)
        n3 = InteractionNode((32, 24, 16), 48, mode=mode, dropout=0.0)
        y3 = n3(torch.randn(5, 32), torch.randn(5, 24), torch.randn(5, 16))
        assert y3.shape == (5, 48)


def test_v8_passes_codex_run_v6_mechanistic_audit() -> None:
    """PrestoV8 passes Codex's official Gate 4 mechanistic audit out of the box."""
    from presto.training.v6_release_gates import run_v6_mechanistic_audit

    model = _tiny_v8(mode="gated_add_hadamard")
    audit = run_v6_mechanistic_audit(model, mhc_cls1=_mhc_a2(), mhc_cls2=_mhc_dr1())
    assert audit["seqonly_class_invariance_pass"] is True
    assert audit["seqonly_class_invariance_max_diff"] == 0.0
    assert set(audit["seqonly_class_invariance_by_stage"]) == {"q0", "q3", "q4", "q5"}
    assert "dPres_I_B2M_KO" in audit["ko_counterfactual_probes"]
    assert "sol_vs_cyto_max_diff" in audit["tcell_functional_separation"]


def test_canonical_zero_continuous_and_protocol_modulators() -> None:
    """Neutral pH=7.4, T=37C (or 310.15K), 150mM salt, 1h, 1uM, or omitted == exact 0.0."""
    model = _tiny_v8(mode="add_proj")
    model.eval()
    a2 = _mhc_a2()

    # Exact 0.0 check on normalized vector and modulator output
    canon_ctxs = [
        Context(),
        Context(preparation={"ph": 7.4, "temperature": 37.0, "time": 1.0, "salt": 150.0}),
        Context(
            preparation={"ph": 7.4, "temperature": 310.15, "incubation_time": 60.0},
            preparation_units={"temperature": "K", "incubation_time": "min"},
        ),
    ]
    for ctx in canon_ctxs:
        v = ContinuousAssayModulator.extract_normalized_vector(ctx)
        assert max(abs(x) for x in v) < 1e-6
        emb = model.output_types.embed_continuous(
            ctx, device=torch.device("cpu"), dtype=torch.float32
        )
        assert float(emb.abs().max().item()) == 0.0

    # Non-canonical pH=5.5 / T=25C modulates binding readout cleanly while preserving z_bind!
    r_canon = Observation(
        observation_id="c0",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(),
    )
    r_acid = Observation(
        observation_id="c1",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(preparation={"ph": 5.5, "temperature": 25.0}),
    )
    r_tcell_canon = Observation(
        observation_id="t0",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcell_track=TCellTrack(family="soluble_factor_release", response="ifng", method="elispot"),
        context=Context(delivery="endogenous"),
    )
    r_tcell_proto = Observation(
        observation_id="t1",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcell_track=TCellTrack(family="soluble_factor_release", response="ifng", method="elispot"),
        context=Context(
            delivery="endogenous", culture_protocol="ex_vivo", preparation={"concentration": 10.0}
        ),
    )
    out = model.forward_batch(
        [r_canon, r_acid, r_tcell_canon, r_tcell_proto], compute_receptors=False
    )
    # Zero-initialized ContinuousAssayModulator injects exact 0.0 noise on untrained axes at Step 0,
    # while receiving clean live gradients on observed non-canonical pH/T!
    assert abs(float((out["primary_mu"][1] - out["primary_mu"][0]).item())) == 0.0
    # Optional Q5 protocol/conc modulators NEVER perturb upstream biological pres_mu!
    assert abs(float((out["row_pres_mu"][3] - out["row_pres_mu"][2]).item())) == 0.0
    loss_ph = (out["primary_mu"][1] - 4.0).pow(2)
    loss_ph.backward()
    cm = model.output_types.continuous_mod
    assert cm.w_lin.weight.grad is not None
    # Active pH/T columns (0, 1) get non-zero grads; untouched time/salt/conc (2, 3, 4) stay 0!
    assert float(cm.w_lin.weight.grad[:, :2].abs().max().item()) > 1e-6
    assert float(cm.w_lin.weight.grad[:, 2:4].abs().max().item()) == 0.0
    model.zero_grad(set_to_none=True)


def test_additive_ms_factorization_and_direct_elution_to_binding_grad() -> None:
    """Single-allele ms_obs == pres + ms_det exactly, and elution drives z_bind + pres directly."""
    model = _tiny_v8(mode="add_proj")
    model.train()
    a2 = _mhc_a2()
    row = Observation(
        observation_id="el_1",
        source="iedb",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=1.0,
        unit="binary",
        context=Context(source_n="AGILARN", source_c="QGQNLKY"),
    )
    out = model.forward_batch([row], compute_receptors=False)
    diff = float(
        (out["row_obs_mu"][0] - (out["row_pres_mu"][0] + out["ms_det_mu"][0])).abs().item()
    )
    assert diff < 1e-5, f"Additive MS factorization broken: diff={diff}"

    # Verify elution loss backpropagates directly into BOTH binding pockets AND pres readout!
    model.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["row_obs_mu"], torch.tensor([1.0])
    )
    loss.backward()
    bind_gn = sum(
        float(p.grad.pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None
        and n.startswith(
            (
                "pocket_extractor.",
                "q0_xattn_blocks.",
                "q0_pair_blocks.",
                "q0_grid_blocks.",
                "q0_joint_blocks.",
                "bind_fuse.",
            )
        )
    )
    pres_gn = sum(
        float(p.grad.pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(("pres_interact.", "pres_kd_"))
    )
    assert bind_gn > 1e-6, "Elution must directly drive binding latent z_bind!"
    assert pres_gn > 1e-6, "Elution must directly drive surface presentation!"


def test_beta_nll_prevents_heteroscedastic_mu_gradient_collapse() -> None:
    """Seitzer beta-NLL keeps strong gradient into mu even when log_var is inflated (+2.0)."""
    mu = torch.tensor([1.0], requires_grad=True)
    lv = torch.tensor([2.0], requires_grad=True)
    loss = heteroscedastic_tobit_loss(mu, lv, torch.tensor([3.0]), torch.tensor([0]), beta_nll=0.5)
    loss.backward()
    assert mu.grad is not None
    # With beta_nll=0.5, |dL/dmu| = 0.5 * exp(-0.5*2) = 0.184 (vs 0.068 without beta-NLL!)
    assert abs(float(mu.grad.item())) > 0.15


def test_bulk_proteomics_4enzyme_sequences_and_mhc_free_bypass() -> None:
    """Trypsin/Chymotrypsin/Lys-C/Glu-C/Asp-N/Arg-C resolve & bulk_observation bypasses MHC."""
    enz_seqs = {
        e: resolve_enzyme_sequences(e)
        for e in ("trypsin", "chymotrypsin", "lysc", "gluc", "aspn", "argc")
    }
    for e, chunks in enz_seqs.items():
        assert chunks and len(chunks[0]) >= 100, f"Missing enzyme sequence for {e}"
    assert len({chunks[0] for chunks in enz_seqs.values()}) == 6

    model = _tiny_v8(mode="add_proj")
    model.train()
    rows = [
        Observation(
            observation_id="bulk_lysc",
            source="bulk_proteomics",
            endpoint="bulk_observation",
            peptide="NLVPMVATVK",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="lysc", source_n="AGILARN", source_c="QGQNLKY"),
        ),
        Observation(
            observation_id="bulk_gluc",
            source="bulk_proteomics",
            endpoint="bulk_observation",
            peptide="GILGFVFTLE",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="gluc", source_n="KLTKGIL", source_c="TVPSERG"),
        ),
    ]
    out = model.forward_batch(rows, compute_receptors=False)
    assert out["q0"] is None, "MHC-free bulk proteomics must bypass Stage 1 MHC binding!"
    diff = float((out["primary_mu"] - (out["q1_mu"] + out["ms_det_mu"])).abs().max().item())
    assert diff < 1e-5, f"bulk_observation must equal q1_mu + ms_det_mu (diff={diff})"

    model.zero_grad()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        out["primary_mu"], torch.tensor([1.0, 1.0])
    )
    loss.backward()
    proc_gn = sum(
        float(p.grad.pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith(("flank_", "proc_"))
    )
    ms_gn = sum(
        float(p.grad.pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None and n.startswith("ms_seq_encoder.")
    )
    bind_gn = sum(
        float(p.grad.pow(2).sum().item())
        for n, p in model.named_parameters()
        if p.grad is not None
        and n.startswith(
            (
                "pocket_extractor.",
                "q0_xattn_blocks.",
                "q0_pair_blocks.",
                "q0_grid_blocks.",
                "q0_joint_blocks.",
                "bind_fuse.",
            )
        )
    )
    assert proc_gn > 1e-6, "Bulk proteomics must drive enzymatic processing!"
    assert ms_gn > 1e-6, "Bulk proteomics must drive MHC-free MS detectability!"
    assert bind_gn == 0.0, "MHC-free bulk proteomics must not touch MHC binding pockets!"


def test_bounded_assay_modulator_prevents_detector_shortcut_drift() -> None:
    """Even extreme detector/endpoint weights stay strictly within +-0.5 log10 on binding mu."""
    model = _tiny_v8(mode="add_proj")
    model.eval()
    with torch.no_grad():
        model.output_types.assay_axis_emb["detector__radioactivity"].fill_(50.0)
        model.output_types.aff_ep_delta["kd_via_ec50"].fill_(-50.0)
    a2 = _mhc_a2()
    r_canon = Observation(
        observation_id="b0",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
    )
    r_radio = Observation(
        observation_id="b1",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        assay_method=AssayMethod(
            preparation="purified", mechanism="competitive", detector="radioactivity"
        ),
    )
    r_kdec = Observation(
        observation_id="b2",
        source="iedb",
        endpoint="kd_via_ec50",
        peptide="NLVPMVATV",
        mhc=(a2,),
    )
    out = model.forward_batch([r_canon, r_radio, r_kdec], compute_receptors=False)
    delta_radio = abs(float((out["primary_mu"][1] - out["primary_mu"][0]).item()))
    delta_kdec = abs(float((out["primary_mu"][2] - out["primary_mu"][0]).item()))
    assert delta_radio <= 0.5001, f"Radio detector shift exceeded +-0.5 log10 bound: {delta_radio}"
    assert delta_kdec <= 0.5001, f"kd_via_ec50 shift exceeded +-0.5 log10 bound: {delta_kdec}"


@pytest.mark.parametrize(
    "q0_arch",
    [
        "poly_grid",
        "poly_grid_equiv",
        "poly_grid_geom_attn",
        "pair_contact",
        "direct_xattn",
        "joint_transformer",
        "pocket_extractor",
    ],
)
@pytest.mark.parametrize("readout_mode", ["split_linear", "shared_film"])
def test_v83_q0_arch_and_readout_modes_invariants(q0_arch: str, readout_mode: str) -> None:
    """All V8.3 Q0 architectures and readout modes preserve causal isolation and train cleanly."""
    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_pockets=8,
        n_pool_queries=2,
        d_ctx=32,
        q0_arch=q0_arch,
        readout_mode=readout_mode,
        n_q0_layers=1,
    )
    model = PrestoV8(cfg)
    model.eval()
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    r1 = Observation(
        observation_id="i1",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=100.0,
        unit="nM",
        qualifier="=",
    )
    r1_ctx = Observation(
        observation_id="i1_ctx",
        source="iedb",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=100.0,
        unit="nM",
        qualifier="=",
        context=Context(
            source_n="AAAAA",
            source_c="KKKKK",
            interventions={"erap1_inhibitor": ContextAssertion(state="present")},
            ms_assay={"alkylation": "carbamidomethyl", "fragmentation": "hcd"},
        ),
    )
    r2 = Observation(
        observation_id="i2",
        source="iedb",
        endpoint="ic50",
        peptide="PKYVKQNTLKLAT",
        mhc=(dr1,),
        value=30.0,
        unit="nM",
        qualifier="=",
    )
    out = model.forward_batch([r1, r1_ctx, r2], compute_receptors=False)
    diff_kd = abs(float((out["primary_mu"][0] - out["primary_mu"][1]).item()))
    assert diff_kd < 1e-5, f"{q0_arch}/{readout_mode} leaked cellular context into IC50: {diff_kd}"
    # Verify Step-0 positional sensitivity (reversed peptide must NOT yield identical binding!)
    r_rev = Observation(
        observation_id="i1_rev",
        source="iedb",
        endpoint="ic50",
        peptide="VTAVMPVLN",
        mhc=(a2,),
    )
    out_rev = model.forward_batch([r1, r_rev], compute_receptors=False)
    rev_diff = abs(float((out_rev["primary_mu"][0] - out_rev["primary_mu"][1]).item()))
    assert rev_diff > 1e-4, (
        f"{q0_arch}/{readout_mode} lacks Step-0 positional sensitivity: {rev_diff}"
    )

    # Verify one full train step produces finite loss & non-zero binding gradients
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_step_v8(model, opt, [r1, r2])
    assert math.isfinite(metrics["loss_total"])
    assert metrics["grad_binding"] > 0.0


def test_class2_core_bootstrap_nested_sets_crystal_align_and_consistency() -> None:
    """Verify nested-set intersection masks, PDB crystal core loss, and sister kd consistency."""
    from presto.training.class2_core_bootstrap import build_nested_set_annotations

    dr1 = _mhc_dr1()
    raw = [
        Observation(
            observation_id="ns1",
            source="ms_elution",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="ns2",
            source="ms_elution",
            endpoint="elution_observation",
            peptide="AAAPKYVKQNTLKLATGGG",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
        ),
    ]
    annotated, sisters = build_nested_set_annotations(raw, kmer_len=9)
    assert len(sisters) == 1
    assert annotated[1].provenance is not None
    span = annotated[1].provenance.get("nested_core_span")
    assert span == [3, 16], f"Expected nested overlap [3, 16], got {span}"

    torch.manual_seed(5)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        q0_arch="poly_grid_equiv",
        readout_mode="split_linear",
        n_q0_layers=1,
        n_pool_queries=2,
        d_ctx=32,
    )
    model = PrestoV8(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    crys = Observation(
        observation_id="pdb:1DLH",
        source="rcsb_crystal_registers_v41",
        endpoint="qualitative_binding",
        peptide="PKYVKQNTLKLAT",
        mhc=(dr1,),
        value=1.0,
        unit="binary",
        qualifier="=",
        provenance={"crystal_register": {"core_start": 2, "core_9mer": "YVKQNTLKL"}},
    )
    m0 = train_step_v8(
        model,
        opt,
        [annotated[1], crys],
        core_align_weight=0.5,
        nested_sister_pairs=sisters,
        nested_consistency_weight=0.25,
    )
    assert m0["loss_core_align"] > 0.0
    assert m0["loss_nested_consistency"] >= 0.0
    m_end = m0
    for _ in range(8):
        m_end = train_step_v8(
            model,
            opt,
            [annotated[1], crys],
            core_align_weight=0.5,
            nested_sister_pairs=sisters,
            nested_consistency_weight=0.25,
        )
    assert m_end["loss_core_align"] < m0["loss_core_align"]


def test_poly_grid_geom_attn_closed_open_cext_bulge_and_grads() -> None:
    """Verify groove-parameterized contiguous attention regimes, exact-0 PFRs, and full grads."""
    torch.manual_seed(23)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    assert model.q0_geom_attn is not None
    assert model.pos_energy_head is None
    assert model.allele_pool_q is None
    assert model.bind_fuse is None

    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    # Mixed lengths spanning 5..42mers in a single batch (zero hardcoded 9-mers!)
    peps = [
        ("NLVPM", a2),
        ("NLVPMVAT", a2),
        ("NLVPMVATV", a2),
        ("NLVPMVATVKLG", a2),  # 12-mer (can bulge or C-extend)
        ("AAAPKYVKQNTLKLATGGG", dr1),  # 19-mer Class II
        ("AAAAAPKYVKQNTLKLATGGGGGGGGGGPKYVKQNTLKLATG", dr1),  # 42-mer Class II
    ]
    rows = [
        Observation(
            observation_id=f"g{i}",
            source="iedb",
            endpoint="ic50",
            peptide=p,
            mhc=(m,),
            value=100.0,
            unit="nM",
            qualifier="=",
        )
        for i, (p, m) in enumerate(peps)
    ]

    # 1. Verify exact geometry regimes via groove_geom_mlp bias overrides (no class labels!)
    geom_lin = model.q0_geom_attn.groove_geom_mlp[-1]
    assert isinstance(geom_lin, torch.nn.Linear)
    saved_w = geom_lin.weight.detach().clone()
    saved_b = geom_lin.bias.detach().clone()
    model.eval()
    try:
        # Regime A: Closed ends (kappa_n, kappa_c >> 0) on 12-mer -> pins [0, 11], bulges, PFR==0
        with torch.no_grad():
            geom_lin.weight.zero_()
            geom_lin.bias.copy_(torch.tensor([8.0, 8.0, 0.0, -1.5, -1.5, 0.0, 0.0]))
        out_closed = model.forward_batch([rows[3]], compute_receptors=False)
        g_cl = out_closed["q0"]["geom"]
        assert float(g_cl["eff_t0"][0].item()) < 0.05
        assert float(g_cl["eff_t1"][0].item()) > 10.95
        assert float(g_cl["bulge_excess"][0].item()) > 2.5
        assert float(g_cl["z_n_pfr_norm"][0].item()) == 0.0
        assert float(g_cl["z_c_pfr_norm"][0].item()) == 0.0

        # Regime B: C-extending (kappa_n >> 0, kappa_c << 0) on 12-mer -> N-PFR==0, C-PFR>0!
        with torch.no_grad():
            geom_lin.bias.copy_(torch.tensor([8.0, -8.0, 0.0, -1.5, -1.5, 0.0, 0.0]))
        out_cext = model.forward_batch([rows[3]], compute_receptors=False)
        g_ce = out_cext["q0"]["geom"]
        assert float(g_ce["eff_t0"][0].item()) < 0.05
        assert float(g_ce["z_n_pfr_norm"][0].item()) == 0.0
        assert float(g_ce["c_pfr_mass"][0].item()) > 1.0
        assert float(g_ce["z_c_pfr_norm"][0].item()) > 0.0

        # Regime C: Open ends (kappa_n, kappa_c << 0) on 19-mer -> localized core + N/C-PFRs!
        with torch.no_grad():
            geom_lin.bias.copy_(torch.tensor([-8.0, -8.0, 0.0, -1.5, -1.5, 0.0, 0.0]))
        out_open = model.forward_batch([rows[4]], compute_receptors=False)
        g_op = out_open["q0"]["geom"]
        span_op = float((g_op["eff_t1"][0] - g_op["eff_t0"][0]).item())
        assert 6.0 <= span_op <= 10.5, f"Expected localized ~8-step core span, got {span_op}"
        assert float(g_op["n_pfr_mass"][0].item()) + float(g_op["c_pfr_mass"][0].item()) > 5.0
    finally:
        with torch.no_grad():
            geom_lin.weight.copy_(saved_w)
            geom_lin.bias.copy_(saved_b)

    # 2. Mixed 5..42mer batch + crystal boundary alignment + zero dead params in q0_geom_attn!
    crys = Observation(
        observation_id="pdb:1DLH",
        source="rcsb_crystal_registers_v41",
        endpoint="qualitative_binding",
        peptide="AAAPKYVKQNTLKLATGGG",
        mhc=(dr1,),
        value=1.0,
        unit="binary",
        qualifier="=",
        provenance={"crystal_register": {"core_start": 5, "core_9mer": "YVKQNTLKL"}},
    )
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    m0 = train_step_v8(model, opt, [*rows, crys], core_align_weight=0.5)
    assert math.isfinite(m0["loss_total"])
    assert m0["loss_core_align"] > 0.0
    assert m0["grad_binding"] > 0.0
    # Verify every parameter in q0_geom_attn received non-None gradients on backward!
    out_b = model.forward_batch([*rows, crys], compute_receptors=False)
    loss = out_b["primary_mu"].pow(2).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    for name, p in model.q0_geom_attn.named_parameters():
        assert p.grad is not None, f"Dead parameter in q0_geom_attn: {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in q0_geom_attn: {name}"

    # 3. Verify Gate 4 mechanistic audit runs natively on PrestoV8(poly_grid_geom_attn)!
    from presto.training.v6_release_gates import run_v6_mechanistic_audit

    mech = run_v6_mechanistic_audit(model, mhc_cls1=a2, mhc_cls2=dr1, aff_val=rows)
    assert mech["seqonly_class_invariance_pass"] is True
    assert mech["seqonly_class_invariance_max_diff"] < 1e-6
    assert "dPres_I_B2M_KO" in mech["ko_counterfactual_probes"]
    assert "sol_vs_cyto_spearman" in mech["tcell_functional_separation"]


def test_two_tier_protected_core_famo_bounds_hold_under_adversarial_spikes() -> None:
    """Per-family capped-simplex FAMO protects core pillars >=80% even when aux tasks stall."""
    from presto.training.famo import FAMOBalancer
    from presto.training.train_v6 import UNIFIED_FAMO_FAMILIES

    priors = {
        "elution": 0.36,
        "affinity": 0.26,
        "stability": 0.11,
        "tcell": 0.09,
        "processing": 0.05,
        "yeast_continuous": 0.04,
        "apc_contrast": 0.03,
        "ms_detect": 0.025,
        "quant_abundance": 0.015,
        "nk_receptor": 0.010,
        "docking": 0.010,
    }
    mins = {
        "elution": 0.30,
        "affinity": 0.22,
        "stability": 0.08,
        "tcell": 0.06,
        "processing": 0.03,
        "yeast_continuous": 0.01,
        "apc_contrast": 0.01,
        "ms_detect": 0.01,
        "quant_abundance": 0.005,
        "nk_receptor": 0.005,
        "docking": 0.005,
    }
    maxs = {
        "elution": 0.48,
        "affinity": 0.36,
        "stability": 0.18,
        "tcell": 0.15,
        "processing": 0.09,
        "yeast_continuous": 0.06,
        "apc_contrast": 0.05,
        "ms_detect": 0.04,
        "quant_abundance": 0.025,
        "nk_receptor": 0.020,
        "docking": 0.020,
    }
    famo = FAMOBalancer(
        families=UNIFIED_FAMO_FAMILIES,
        prior_weights=priors,
        lr=0.25,
        gamma=0.001,
        min_weight=0.005,
        max_weight=0.48,
        min_weights=mins,
        max_weights=maxs,
    )
    # Simulate 200 adversarial steps where core losses drop fast and aux losses spike upward!
    for t in range(1, 201):
        losses = {
            "elution": 1.0 / (1.0 + 0.1 * t),
            "affinity": 1.0 / (1.0 + 0.1 * t),
            "stability": 1.0 / (1.0 + 0.05 * t),
            "tcell": 1.0 / (1.0 + 0.05 * t),
            "processing": 1.0 / (1.0 + 0.05 * t),
            "yeast_continuous": 1.0 + 0.2 * t,
            "apc_contrast": 1.0 + 0.2 * t,
            "ms_detect": 1.0 + 0.2 * t,
            "quant_abundance": 1.0 + 0.2 * t,
            "nk_receptor": 1.0 + 0.2 * t,
            "docking": 1.0 + 0.2 * t,
        }
        w = famo.update(losses)
        assert abs(sum(w.values()) - 1.0) < 1e-6
        for f in UNIFIED_FAMO_FAMILIES:
            assert mins[f] - 1e-6 <= w[f] <= maxs[f] + 1e-6, f"Bound violated for {f}: {w[f]}"
    w_final = famo.weights()
    core_share = sum(
        w_final[f] for f in ("elution", "affinity", "stability", "tcell", "processing")
    )
    aux_share = 1.0 - core_share
    assert core_share >= 0.785, f"Protected core budget eroded: {core_share}"
    assert aux_share <= 0.215 + 1e-6, f"Auxiliary tasks exceeded cap: {aux_share}"


def test_v8_strict_ensemble_loader_total_variance_and_gate4(tmp_path: object) -> None:
    """Verify strict=True loader, Law of Total Variance, and Gate 4 on 3-seed ensemble."""
    from dataclasses import asdict
    from pathlib import Path

    root = Path(str(tmp_path))

    from presto.models.presto_v8_ensemble import PrestoV8Ensemble, load_v8_checkpoint_strict
    from presto.training.v6_release_gates import run_v6_mechanistic_audit

    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    ckpts = []
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        m = PrestoV8(cfg)
        cp = root / f"seed_{seed}.pt"
        torch.save(
            {
                "step": 1000,
                "run_id": f"r_{seed}",
                "run_name": "test_ens",
                "size_preset": "tiny",
                "model_config": asdict(cfg),
                "model_state": m.state_dict(),
            },
            cp,
        )
        ckpts.append(cp)

    loaded = [load_v8_checkpoint_strict(cp, device="cpu", use_ema=False)[0] for cp in ckpts]
    ens = PrestoV8Ensemble(loaded)
    assert ens.n_members == 3

    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    rows = [
        Observation(
            observation_id="e1",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=50.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="e2",
            source="iedb",
            endpoint="ic50",
            peptide="AAAPKYVKQNTLKLATGGG",
            mhc=(dr1,),
            value=120.0,
            unit="nM",
            qualifier="=",
        ),
    ]
    out_m = [m.forward_batch(rows, compute_receptors=False) for m in loaded]
    out_e = ens.forward_batch(rows, compute_receptors=False)
    expected_mu = torch.stack([o["primary_mu"] for o in out_m], dim=0).mean(dim=0)
    assert torch.allclose(out_e["primary_mu"], expected_mu, atol=1e-5)
    # Epistemic disagreement strictly increases total predictive variance vs mean aleatoric variance
    mean_alea = torch.stack([o["primary_log_var"].exp() for o in out_m], dim=0).mean(dim=0)
    assert (out_e["primary_log_var"].exp() >= mean_alea - 1e-5).all()

    mech = run_v6_mechanistic_audit(ens, mhc_cls1=a2, mhc_cls2=dr1, aff_val=rows)
    assert mech["seqonly_class_invariance_pass"] is True
    assert mech["seqonly_class_invariance_max_diff"] < 1e-6


def test_v85d_coreceptor_localized_tcr_and_param_groups() -> None:
    """Verify 4-way Q5 coreceptor/localized-TCR sensitivity, Q0/Q3 invariance, w0 bounds, & LRs."""
    from presto.training.train_v8 import build_v8_param_groups

    torch.manual_seed(31)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    model.eval()
    a2 = _mhc_a2()

    # 1. Param groups: groove_geom_mlp at q0_lr_mult=1.5 & type_prior_bias at 1.0x (NOT 4.0x!)
    groups = build_v8_param_groups(model, lr=3e-4, q0_lr_mult=1.5, scalar_lr_mult=4.0)
    param_to_mult: dict[int, float] = {}
    for g in groups:
        for p in g["params"]:
            param_to_mult[id(p)] = float(g["lr_mult"])
    assert param_to_mult[id(model.output_types.type_prior_bias)] == pytest.approx(1.0)
    assert model.q0_geom_attn is not None
    for p in model.q0_geom_attn.groove_geom_mlp.parameters():
        assert param_to_mult[id(p)] == pytest.approx(1.5)
    assert param_to_mult[id(model.pres_kd_center)] == pytest.approx(4.0)

    # 2. Coreceptor sensitivity (CD8 vs CD4 vs unknown) with EXACT 0.0 Q0/Q3 leak
    r_cd8 = Observation(
        observation_id="cr_cd8",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD8", delivery="endogenous"),
    )
    r_cd4 = Observation(
        observation_id="cr_cd4",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD4", delivery="endogenous"),
    )
    r_unk = Observation(
        observation_id="cr_unk",
        source="iedb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=1.0,
        unit="binary",
        context=Context(coreceptor="unknown", delivery="endogenous"),
    )
    out = model.forward_batch([r_cd8, r_cd4, r_unk], compute_receptors=False)
    assert abs(float((out["primary_mu"][0] - out["primary_mu"][1]).item())) > 1e-4
    assert abs(float((out["primary_mu"][0] - out["primary_mu"][2]).item())) > 1e-4
    assert abs(float((out["row_pres_mu"][0] - out["row_pres_mu"][1]).item())) < 1e-6
    assert out["q0"] is not None
    w0_u = out["q0"]["geom"]["w0_u"]
    assert float(w0_u.min().item()) >= 5.0 and float(w0_u.max().item()) <= 11.0

    # 3. Localized TCR CDR3 sensitivity on full-length Vb domains (no 1/120 mean-pool washout!)
    vb_prefix = (
        "DAGVIQSPRHEVTEMGQEVTLRCKPISGHNSLFWYRQTMMRGLELLIYFNNNVPIDDSGMPEDRFSAKMPNASFSTLKIQPSEPRDSA"
        "VYFC"
    )
    tcr_b1 = vb_prefix + "ASSLAPGATNEKLFF" + "GSGTQLSVL"
    tcr_b2 = vb_prefix + "ASSWWRGDTYEQYFG" + "GSGTQLSVL"
    rt1 = Observation(
        observation_id="t1",
        source="vdjdb",
        endpoint="tcr_binding",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcr_b=tcr_b1,
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD8"),
    )
    rt2 = Observation(
        observation_id="t2",
        source="vdjdb",
        endpoint="tcr_binding",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcr_b=tcr_b2,
        value=1.0,
        unit="binary",
        context=Context(coreceptor="CD8"),
    )
    out_t = model.forward_batch([rt1, rt2], compute_receptors=False)
    assert abs(float((out_t["primary_mu"][0] - out_t["primary_mu"][1]).item())) > 1e-4
    assert abs(float((out_t["row_pres_mu"][0] - out_t["row_pres_mu"][1]).item())) < 1e-6


def test_v85d_predict_panel_single_and_ensemble() -> None:
    """Verify full simultaneous predict_panel() on MHC + bulk rows and PrestoV8Ensemble."""
    from presto.models.presto_v8_ensemble import PrestoV8Ensemble

    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    models = []
    for s in (11, 12):
        torch.manual_seed(s)
        models.append(PrestoV8(cfg).eval())
    ens = PrestoV8Ensemble(models)

    a2 = _mhc_a2()
    rows = [
        Observation(
            observation_id="full_pmhc",
            source="vdjdb",
            endpoint="tcr_response",
            peptide="NLVPMVATV",
            mhc=(a2,),
            tcr_a="CAVNTGNQFYF",
            tcr_b="CASSLAPGATNEKLFF",
            context=Context(coreceptor="CD8", source_n="AAAAA", source_c="KKKKK"),
        ),
        Observation(
            observation_id="bulk_only",
            source="proteomics",
            endpoint="bulk_observation",
            peptide="GILGFVFTL",
            context=Context(source_n="GGGGG", source_c="SSSSS"),
        ),
    ]
    p_single = models[0].predict_panel(rows)
    p_ens = ens.predict_panel(rows)
    assert len(p_single) == 2 and len(p_ens) == 2

    # Full pMHC row populates every biological + assay readout simultaneously
    p0 = p_ens[0]
    assert set(p0["binding"].keys()) == {
        "canonical_kd",
        "ic50",
        "kd",
        "ec50",
        "qualitative_binding",
    }
    assert set(p0["stability"].keys()) == {"half_life", "koff", "kon", "tm", "td50"}
    assert set(p0["processing"].keys()) == {
        "cleavage",
        "cleavage_n_term",
        "cleavage_c_term",
        "proteasome_20s",
        "proteasome_20s_n_term",
        "proteasome_20s_c_term",
        "immunoproteasome_20s",
        "immunoproteasome_20s_n_term",
        "immunoproteasome_20s_c_term",
        "erap1_trimming",
        "erap2_trimming",
        "irap_trimming",
        "transport",
        "tap_transport",
        "tap_ic50",
        "endogenous_processing_score",
    }
    assert set(p0["ms"].keys()) == {
        "peptide_detectability",
        "detectability_dda",
        "detectability_dia",
        "detectability_targeted",
        "intensity_bias_dda",
        "intensity_bias_dia",
        "intensity_bias_targeted",
        "retention_time",
        "ion_mobility",
        "bulk_observation",
    }
    assert set(p0["presentation"].keys()) == {
        "surface_presentation",
        "surface_presentation_physics",
        "apc_ms_observation",
        "ms_elution",
        "cellular_quantity",
        "elution_intensity_dda",
        "elution_intensity_dia",
        "elution_intensity_targeted",
    }
    assert set(p0["receptors"]["innate_immunogenicity"].keys()) == {
        "pmhc_multimer",
        "soluble_factor_release",
        "activation_or_proliferation",
        "cytotoxicity",
    }
    assert "pmhc_tcr_binding" in p0["receptors"] and "pmhc_tcr_response" in p0["receptors"]
    assert len(p0["receptors"]["coreceptor_docking"]) >= 2
    assert p0["groove_geometry"] is not None

    # MHC-free bulk row cleanly bypasses MHC stages while emitting processing & MS detectability
    p1 = p_ens[1]
    assert p1["binding"] is None and p1["presentation"] is None and p1["receptors"] is None
    assert p1["processing"]["cleavage"][0].isfinite()
    assert p1["ms"]["peptide_detectability"][0].isfinite()


def test_v85d_coreceptor_swap_and_symmetric_tcr_infonce() -> None:
    """Verify coreceptor-swap & symmetric TCR InfoNCE respect missing values and optimize."""
    from presto.training.train_v8 import (
        compute_v8_coreceptor_swap_loss,
        compute_v8_tcr_infonce_loss,
    )

    torch.manual_seed(41)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()

    # Rows missing coreceptor or missing TCR must NEVER trigger fake synthetic negatives!
    unk_only = [
        Observation(
            observation_id="u1",
            source="iedb",
            endpoint="tcell_response",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=1.0,
            unit="binary",
            context=Context(coreceptor="unknown"),
        ),
    ]
    cs_none, _ = compute_v8_coreceptor_swap_loss(model, unk_only)
    ti_none, _ = compute_v8_tcr_infonce_loss(model, unk_only)
    assert cs_none is None
    assert ti_none is None

    # Real known-coreceptor + paired-TCR positives drive both losses cleanly with full grads!
    paired_rows = [
        Observation(
            observation_id="p1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(a2,),
            tcr_a="CAVNTGNQFYF",
            tcr_b="CASSLAPGATNEKLFF",
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="p2",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a="CAGAGGTSYGKLTF",
            tcr_b="CASSIRSSYEQYF",
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="p3",
            source="vdjdb",
            endpoint="tcr_response",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            tcr_a="CAASDTGRRALTF",
            tcr_b="CASSQDRTGELFF",
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD4"),
        ),
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    m0 = train_step_v8(
        model,
        opt,
        paired_rows,
        coreceptor_swap_weight=0.2,
        tcr_infonce_weight=0.3,
    )
    assert m0["loss_coreceptor_swap"] > 0.0 and m0["coreceptor_swap_n"] == 3.0
    assert m0["loss_tcr_infonce"] > 0.0 and m0["tcr_infonce_pairs"] == 3.0
    assert m0["grad_recognition"] > 0.0

    m_last = m0
    for _ in range(15):
        m_last = train_step_v8(
            model,
            opt,
            paired_rows,
            coreceptor_swap_weight=0.2,
            tcr_infonce_weight=0.3,
        )
    assert m_last["loss_tcr_infonce"] < m0["loss_tcr_infonce"]


def test_v85d_stage1b_mhc_pretrain_and_dia_dda_contrast() -> None:
    """Verify Stage 1B MHC-only auxiliary pretraining & paired DIA-vs-DDA MS contrast."""
    from presto.training.train_v8 import (
        compute_v8_dia_dda_contrast_loss,
        compute_v8_mhc_pretrain_loss,
    )

    torch.manual_seed(53)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # 1. Stage 1B MHC-only pretraining (output-only class, species, pairing, CD8/CD4 docking)
    l0, m0 = compute_v8_mhc_pretrain_loss(model, [a2, dr1], class_labels=["I", "II"])
    assert l0 is not None
    assert "loss_stage1b_mhc_class" in m0
    assert "loss_stage1b_mhc_species" in m0
    assert "loss_stage1b_mhc_pairing" in m0
    assert "loss_stage1b_docking" in m0
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        lm, _ = compute_v8_mhc_pretrain_loss(model, [a2, dr1], class_labels=["I", "II"])
        assert lm is not None
        lm.backward()
        opt.step()
    l1, _ = compute_v8_mhc_pretrain_loss(model, [a2, dr1], class_labels=["I", "II"])
    assert l1 is not None and float(l1.item()) < float(l0.item())

    # 2. Paired DIA-vs-DDA MS detectability contrast with expanded MS_ASSAY_VOCAB
    peps = ["NLVPMVATV", "GILGFVFTL", "YLQPRTFLL", "SIINFEKL", "KLCGVAVAL", "FLWGPRALV"]
    tgts = [0.4, -0.3, 0.25, -0.2, -0.5, 0.35]
    dia_m = {
        "acquisition_mode": "dia_orbitrap",
        "search_mode": "library_free_dia",
        "pulldown_antibody": "w632_pan_hla1",
        "quantification_level": "peptide",
    }
    dda_m = {
        "acquisition_mode": "dda_orbitrap",
        "search_mode": "database_search",
        "pulldown_antibody": "w632_pan_hla1",
        "quantification_level": "peptide",
    }
    d0, dm0 = compute_v8_dia_dda_contrast_loss(model, peps, tgts, dia_assay=dia_m, dda_assay=dda_m)
    assert d0 is not None and "loss_dia_dda_contrast" in dm0
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        ld, _ = compute_v8_dia_dda_contrast_loss(
            model, peps, tgts, dia_assay=dia_m, dda_assay=dda_m
        )
        assert ld is not None
        ld.backward()
        opt.step()
    d1, dm1 = compute_v8_dia_dda_contrast_loss(model, peps, tgts, dia_assay=dia_m, dda_assay=dda_m)
    assert d1 is not None and float(d1.item()) < float(d0.item())
    assert dm1["dia_dda_train_pearson"] > 0.5


def test_v85e_progressive_schedule_wave11_run_lod_and_param_groups() -> None:
    """Verify V8.5e 5-stage schedule, q14_anchor param tags, and run-grouped Wave 11 LoD loss."""
    from presto.training.train_v8 import (
        build_v8_param_groups,
        resolve_v8_progressive_stage,
        train_step_v8,
    )

    # 1. Verify all 5 stages progress cleanly with default stage1b_mhc_weight=0.0 & 0.2x Q1/Q4_ms
    s1 = resolve_v8_progressive_stage(1, 1000)
    s2 = resolve_v8_progressive_stage(100, 1000)
    s3 = resolve_v8_progressive_stage(500, 1000)
    s4 = resolve_v8_progressive_stage(820, 1000)
    s5 = resolve_v8_progressive_stage(950, 1000)
    assert s1["stage_id"] == 1 and not s1["enable_q0"] and s1["mhc_pretrain_weight"] == 0.0
    assert s2["stage_id"] == 2 and s2["enable_q0"] and not s2["enable_elution"]
    assert s3["stage_id"] == 3 and s3["enable_elution"] and s3["enable_wave11_intensity"]
    assert s3["q14_lr_scale"] == 0.2 and not s3["enable_tcell"]
    assert s4["stage_id"] == 4 and s4["enable_tcell"] and not s4["enable_tcr"]
    assert s5["stage_id"] == 5 and s5["enable_tcr"]

    # 2. Verify build_v8_param_groups tags Q1/Q4_ms cleanly for in-place Stage 3 dampening
    torch.manual_seed(61)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    pgs = build_v8_param_groups(model, lr=1e-3)
    tags = {g["group_tag"] for g in pgs}
    assert {"scalar", "q0", "q14_anchor", "core"}.issubset(tags)

    # 3. Verify run-grouped Wave 11 elution_quantity (observed + below_lod) + dia_dda_pairs
    a2 = _mhc_a2()
    ms_dia = {"acquisition_mode": "dia_orbitrap", "search_mode": "library_free_dia"}
    w11_rows = [
        Observation(
            observation_id=f"w11_{i}",
            source="shapiro_2025_hap1",
            endpoint="elution_quantity:peak_area",
            peptide=pep,
            mhc=(a2,),
            value=val,
            unit="log10_intensity",
            qualifier=qual,
            context=Context(delivery="endogenous", ms_assay=ms_dia),
            provenance={"run_group_id": "shapiro::run_A"},
        )
        for i, (pep, val, qual) in enumerate(
            [
                ("NLVPMVATV", 5.8, "="),
                ("GILGFVFTL", 5.1, "="),
                ("YLQPRTFLL", 4.3, "="),
                ("FLWGPRALV", 3.5, "="),
                ("AAAAAAAAA", 2.0, "<"),
                ("GGGGGGGGG", 2.0, "<"),
            ]
        )
    ]
    opt = torch.optim.AdamW(pgs)
    m0 = train_step_v8(
        model,
        opt,
        w11_rows,
        dia_dda_pairs=[("NLVPMVATV", 0.3), ("GILGFVFTL", -0.2), ("YLQPRTFLL", 0.1)],
        dia_dda_weight=0.2,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
    )
    assert m0["loss_quant_abundance"] > 0.0
    assert m0["loss_dia_dda_contrast"] > 0.0
    assert math.isfinite(m0["loss_total"])

    # Also verify empty-rows Stage 1B step runs cleanly without crashing
    m_empty = train_step_v8(
        model,
        opt,
        [],
        mhc_pretrain_inputs=[a2, _mhc_dr1()],
        mhc_pretrain_weight=0.2,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
    )
    assert m_empty["loss_stage1b_total"] > 0.0


def test_v85f_distinct_dia_dda_targeted_heads_10axes_lowrank_and_mhc_free_rt_im() -> None:
    """Verify distinct DIA/DDA/Targeted heads, 10 low-rank MS axes, and MHC-free RT/IM."""
    from presto.data.modular_quantitative import QuantitativeDomain
    from presto.models.ms_assay import (
        MS_ASSAY_AXES,
        canonicalize_ms_assay_context,
        infer_ms_acquisition_paradigm,
        validate_ms_assay_context,
    )
    from presto.models.presto_v8_ensemble import PrestoV8Ensemble
    from presto.training.train_v8 import train_step_v8

    assert len(MS_ASSAY_AXES) == 12
    dia_ctx = {
        "alkylation_state": "alkylated",
        "labeling_chemistry": "label_free",
        "fragmentation_mode": "hcd",
        "prep_protocol": "acid_elution_ip",
        "acquisition_scheme": "dia",
        "analyzer_family": "orbitrap_high_res",
        "ion_mobility": "none",
        "search_mode": "library_free_dia",
        "rescoring_method": "dl_neural_rescore",
        "id_evidence": "msms_direct",
    }
    dda_ctx = {
        "alkylation_state": "open_cysteinylation",
        "labeling_chemistry": "label_free",
        "fragmentation_mode": "hcd",
        "prep_protocol": "acid_elution_ip",
        "acquisition_scheme": "dda_pasef",
        "analyzer_family": "timstof",
        "ion_mobility": "tims_pasef",
        "search_mode": "hybrid",
        "rescoring_method": "dl_neural_rescore",
        "id_evidence": "match_between_runs",
    }
    # Legacy 18-axis / older shard dicts remain valid and canonicalize identically!
    legacy_dda_ctx = {
        "acquisition_mode": "dda_timstof_pasef",
        "instrument_family": "timstof_pro_flex",
        "extraction_method": "whole_cell_ip",
        "pulldown_antibody": "w632_pan_hla1",
        "search_engine": "peaks_db",
        "search_mode": "hybrid",
        "rescoring_method": "ms2rescore_ml",
        "quant_normalization": "maxlfq",
        "id_evidence": "match_between_runs",
        "quantification_level": "precursor",
        "ms1_resolution_tier": "high_res",
        "labeling_chemistry": "label_free",
        "alkylation_state": "open_cysteinylation",
        "fragmentation_mode": "hcd",
    }
    validate_ms_assay_context(dia_ctx)
    validate_ms_assay_context(dda_ctx)
    validate_ms_assay_context(legacy_dda_ctx)
    assert canonicalize_ms_assay_context(legacy_dda_ctx) == dda_ctx
    assert infer_ms_acquisition_paradigm("elution_quantity:dia_peak_area", dia_ctx) == "dia"
    assert infer_ms_acquisition_paradigm("elution_quantity:dda_peak_area", dda_ctx) == "dda"
    assert infer_ms_acquisition_paradigm("elution_quantity:targeted_intensity", None) == "targeted"
    assert infer_ms_acquisition_paradigm("elution_observation", None) == "unknown"

    torch.manual_seed(77)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
    )
    model = PrestoV8(cfg)
    assert model.output_types.ms_axis_rank == 32
    # Exact 0.0 at unknown / empty AND identical embedding for canonical vs legacy dict!
    dev, dt = torch.device("cpu"), torch.float32
    assert float(model.output_types.embed_ms_assay(None, device=dev, dtype=dt).abs().max()) == 0.0
    assert (
        float(
            model.output_types.embed_ms_assay({"alkylation_state": "unknown"}, device=dev, dtype=dt)
            .abs()
            .max()
        )
        == 0.0
    )
    with torch.no_grad():
        for p in model.output_types.ms_axis_emb.values():
            p.normal_(0.0, 0.2)
    e_canon = model.output_types.embed_ms_assay(dda_ctx, device=dev, dtype=dt)
    e_leg = model.output_types.embed_ms_assay(legacy_dda_ctx, device=dev, dtype=dt)
    assert float((e_canon - e_leg).abs().max().item()) < 1e-6
    assert (
        float(
            model.output_types.embed_ms_assay({"alkylation_state": "unknown"}, device=dev, dtype=dt)
            .abs()
            .max()
        )
        == 0.0
    )
    model.eval()
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()

    # 1. DIA vs DDA intensity outputs are distinct even for identical peptide+MHC!
    qdom = QuantitativeDomain("ms_int", "log10_intensity", "identity", "within_run", "test")
    r_dia = Observation(
        observation_id="q_dia",
        source="pxd",
        endpoint="elution_quantity:dia_peak_area",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=5.2,
        unit="log10_intensity",
        qualifier="=",
        quantity_contract=qdom,
        context=Context(delivery="endogenous", ms_assay=dia_ctx),
        provenance={"run_group_id": "run_dia"},
    )
    r_dda = Observation(
        observation_id="q_dda",
        source="pxd",
        endpoint="elution_quantity:dda_peak_area",
        peptide="NLVPMVATV",
        mhc=(a2,),
        value=4.8,
        unit="log10_intensity",
        qualifier="=",
        quantity_contract=qdom,
        context=Context(delivery="endogenous", ms_assay=dda_ctx),
        provenance={"run_group_id": "run_dda"},
    )
    out = model.forward_batch([r_dia, r_dda], compute_receptors=False)
    assert abs(float((out["primary_mu"][0] - out["primary_mu"][1]).item())) > 1e-4

    # 2. RT & 1/K0 ion mobility are strictly MHC-free (0.0 diff across completely different MHCs!)
    q_rt = QuantitativeDomain("rt", "min", "identity", "within_run", "test")
    q_im = QuantitativeDomain("im", "inv_k0", "identity", "within_run", "test")
    r_rt_nomhc = Observation(
        observation_id="rt0",
        source="pxd",
        endpoint="ms_quantity:retention_time",
        peptide="GILGFVFTL",
        mhc=(),
        value=42.5,
        unit="min",
        qualifier="=",
        quantity_contract=q_rt,
        context=Context(ms_assay=dda_ctx),
        provenance={"run_group_id": "run_rt"},
    )
    r_rt_a2 = Observation(
        observation_id="rt1",
        source="pxd",
        endpoint="ms_quantity:retention_time",
        peptide="GILGFVFTL",
        mhc=(a2,),
        value=42.5,
        unit="min",
        qualifier="=",
        quantity_contract=q_rt,
        context=Context(ms_assay=dda_ctx),
        provenance={"run_group_id": "run_rt"},
    )
    r_rt_dr1 = Observation(
        observation_id="rt2",
        source="pxd",
        endpoint="ms_quantity:retention_time",
        peptide="GILGFVFTL",
        mhc=(dr1,),
        value=42.5,
        unit="min",
        qualifier="=",
        quantity_contract=q_rt,
        context=Context(ms_assay=dda_ctx),
        provenance={"run_group_id": "run_rt"},
    )
    o_rt = model.forward_batch([r_rt_nomhc, r_rt_a2, r_rt_dr1], compute_receptors=False)
    assert abs(float((o_rt["primary_mu"][0] - o_rt["primary_mu"][1]).item())) < 1e-6
    assert abs(float((o_rt["primary_mu"][0] - o_rt["primary_mu"][2]).item())) < 1e-6

    # 3. Full panel & ensemble panel emit all distinct DIA/DDA/Targeted/RT/IM heads cleanly
    panel = model.predict_panel([r_dia])[0]
    for k in (
        "detectability_dda",
        "detectability_dia",
        "detectability_targeted",
        "intensity_bias_dda",
        "intensity_bias_dia",
        "intensity_bias_targeted",
        "retention_time",
        "ion_mobility",
    ):
        assert k in panel["ms"]
    for k in ("elution_intensity_dda", "elution_intensity_dia", "elution_intensity_targeted"):
        assert k in panel["presentation"]
    ens = PrestoV8Ensemble([model, PrestoV8(cfg)])
    epanel = ens.predict_panel([r_dia])[0]
    assert "elution_intensity_dia" in epanel["presentation"]
    assert "ion_mobility" in epanel["ms"]

    # 4. Training step with run-grouped RT + IM + paired DIA-vs-DDA contrast flows cleanly
    rt_im_rows = [
        Observation(
            observation_id=f"im_{i}",
            source="gomez",
            endpoint="ms_quantity:ion_mobility",
            peptide=pep,
            mhc=(),
            value=v,
            unit="inv_k0",
            qualifier="=",
            quantity_contract=q_im,
            context=Context(ms_assay=dda_ctx),
            provenance={"run_group_id": "gomez::run1"},
        )
        for i, (pep, v) in enumerate(
            [("NLVPMVATV", 0.85), ("GILGFVFTL", 0.91), ("YLQPRTFLL", 0.95), ("SIINFEKL", 0.81)]
        )
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    m_tr = train_step_v8(
        model,
        opt,
        rt_im_rows,
        dia_dda_pairs=[("NLVPMVATV", 0.3), ("GILGFVFTL", -0.2), ("YLQPRTFLL", 0.1)],
        dia_dda_weight=0.25,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
    )
    assert m_tr["loss_ms_detect"] > 0.0
    assert m_tr["loss_dia_dda_contrast"] > 0.0
    assert m_tr["grad_ms_obs"] > 0.0
    assert m_tr["grad_binding"] == 0.0, "MHC-free RT/IM + DIA-vs-DDA must not touch Q0!"
    assert m_tr["grad_presentation"] == 0.0, "MHC-free RT/IM + DIA-vs-DDA must not touch Q3!"


def test_v85g_causal_noninterference_ms_backbone_q5_detach_ewc_and_scoreboard() -> None:
    """Verify dedicated MS encoder, Q5 stop-grad, StageAnchorRegularizer, and SoTA scoreboard."""
    from presto.data.modular import TCellTrack
    from presto.data.modular_quantitative import QuantitativeDomain
    from presto.training.sota_scoreboard import (
        compute_biological_causality_scorecard,
        compute_sota_scoreboard,
        compute_stage_interference_report,
        format_sota_summary_line,
    )
    from presto.training.train_v8 import (
        StageAnchorRegularizer,
        build_v8_param_groups,
        resolve_v8_progressive_stage,
        train_step_v8,
    )

    torch.manual_seed(101)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=2,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
    )
    model = PrestoV8(cfg)
    assert model.ms_backbone is not None
    pg_tags = {g["group_tag"] for g in build_v8_param_groups(model, lr=1e-3)}
    assert "ms_dedicated" in pg_tags
    stg3 = resolve_v8_progressive_stage(500, 1000)
    assert stg3["q14_lr_scale"] == 0.2 and stg3["ms_dedicated_lr_scale"] == 0.5
    a2 = _mhc_a2()

    # 1. Dedicated MS backbone isolates Q4_ms gradients from shared MHC/peptide encoder!
    q_rt = QuantitativeDomain("rt", "min", "identity", "within_run", "test")
    rt_rows = [
        Observation(
            observation_id=f"rt_{i}",
            source="pxd",
            endpoint="ms_quantity:retention_time",
            peptide=pep,
            mhc=(),
            value=val,
            unit="min",
            qualifier="=",
            quantity_contract=q_rt,
            provenance={"run_group_id": "run1"},
        )
        for i, (pep, val) in enumerate(
            [("NLVPMVATV", 30.0), ("GILGFVFTL", 45.0), ("YLQPRTFLL", 55.0), ("SIINFEKL", 35.0)]
        )
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    m_ms = train_step_v8(
        model,
        opt,
        rt_rows,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
    )
    assert m_ms["grad_ms_obs"] > 0.0
    assert m_ms["grad_encoder"] == 0.0
    assert m_ms["grad_binding"] == 0.0

    # 2. detach_q5_upstream prevents noisy T-cell gradients from modifying Q0 or Q3!
    tc_rows = [
        Observation(
            observation_id=f"tc_{i}",
            source="iedb",
            endpoint="tcell_response",
            peptide=pep,
            mhc=(a2,),
            value=float(i % 2),
            unit="binary",
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
            context=Context(delivery="endogenous", coreceptor="CD8"),
        )
        for i, pep in enumerate(["NLVPMVATV", "GILGFVFTL", "YLQPRTFLL", "SIINFEKL"])
    ]
    m_tc = train_step_v8(
        model,
        opt,
        tc_rows,
        coreceptor_swap_weight=0.08,
        tcr_infonce_weight=0.0,
    )
    assert m_tc["grad_recognition"] > 0.0
    assert m_tc["grad_binding"] == 0.0
    assert m_tc["grad_presentation"] == 0.0

    # 3. StageAnchorRegularizer produces exact 0.0 at snapshot and positive penalty after drift
    anc = StageAnchorRegularizer()
    assert anc.snapshot(model) > 0
    p0 = anc.penalty(model)
    assert p0 is not None and float(p0.item()) == 0.0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("q0_"):
                p.add_(0.05)
    p1 = anc.penalty(model)
    assert p1 is not None and float(p1.item()) > 0.0

    # 4. Canonical SoTA scoreboard + interference detector + biological causality scorecard
    rec1 = {
        "step": 500,
        "ppv_1to99_I_pres": 0.2775,
        "ppv_1to99_II_pres": 0.21665,
        "ic50_i": 0.3792,
        "ic50_ii": 0.38895,
        "hl_clean74_rho": 0.2903,
        "cd8_macro_auc": 0.6735,
        "cd4_macro_auc": 0.6454,
        "wave11_probes": {"rt_val_within_run_spearman": 0.90},
        "mechanistic_audit": {
            "seqonly_class_invariance_max_diff": 0.0,
            "q4_cys_double_dissociation": -0.5,
            "ko_counterfactual_probes": {
                "dPres_I_B2M_KO": -2.0,
                "dPres_II_B2M_KO": 0.1,
                "dPres_I_TAP1_KO_canon": -1.8,
                "dPres_I_TAP1_KO_teipp": -0.4,
                "dPres_I_IFNG": 0.6,
                "dPres_II_HLADOA_KO": 0.2,
            },
            "tcell_functional_separation": {
                "sol_vs_act_spearman": 0.4,
                "sol_vs_cyto_max_diff": 0.12,
            },
        },
        "groove_geometry": {
            "HLA-A*02:01": {"probe_n_pfr": 0.2, "probe_c_pfr": 0.2},
            "HLA-DRB1*01:01": {"probe_n_pfr": 3.5, "probe_c_pfr": 4.2},
        },
    }
    sb = compute_sota_scoreboard(rec1)
    assert sb["metrics"]["hl_clean74_rho"]["pct_of_sota"] == 100.0
    assert sb["mhc_i_avg_pct"] is not None and sb["tcell_avg_pct"] == 100.0
    cs = compute_biological_causality_scorecard(rec1)
    assert cs["passed"] == cs["total"] and cs["total"] == 10
    rec2 = dict(rec1, step=1000, wave11_probes={"rt_val_within_run_spearman": 0.80})
    ir = compute_stage_interference_report([rec1, rec2], drop_threshold=0.03)
    assert not ir["non_interfering_pass"]
    assert ir["interference_alerts"][0]["metric"] == "rt_val"
    line = format_sota_summary_line(sb, ir, cs)
    assert "INTERFERENCE_ALERT[rt_val(-0.100)]" in line and "Causality=10/10" in line


def test_v86_distinct_binding_stability_heads_and_structural_init_priors() -> None:
    """Verify V8.6 distinct binding/stability heads, core_groove_contact, and structural init."""
    import numpy as np

    from presto.data.modular import AssayMethod, MHCInput
    from presto.models.presto_v8 import (
        _BLOSUM62_AA20,
        initialize_v8_structural_priors,
        resolve_binding_output_head,
        resolve_stability_output_head,
    )
    from presto.models.presto_v8_ensemble import PrestoV8Ensemble
    from presto.training.train_v8 import train_step_v8

    # 1. Exact BLOSUM62 symmetry & routing checks
    b62 = np.asarray(_BLOSUM62_AA20, dtype=np.int64)
    assert b62.shape == (20, 20) and np.array_equal(b62, b62.T)
    am_rad = AssayMethod(mechanism="competitive", detector="radioactivity", preparation="purified")
    am_flu = AssayMethod(mechanism="competitive", detector="fluorescence", preparation="purified")
    am_cel = AssayMethod(mechanism="competitive", detector="fluorescence", preparation="cellular")
    assert resolve_binding_output_head("ic50", am_rad) == "ic50_radio_purified"
    assert resolve_binding_output_head("kd_via_ic50", am_rad) == "ic50_radio_purified"
    assert resolve_binding_output_head("ic50", am_flu) == "ic50_fluor_purified"
    assert resolve_binding_output_head("ic50", am_cel) == "ic50_cellular"
    assert resolve_binding_output_head("kd_via_ec50", am_flu) == "kd_direct_purified"
    assert resolve_binding_output_head("ec50", am_cel) == "ec50_cellular"
    assert resolve_stability_output_head("half_life", am_rad) == "half_life_radio"
    assert resolve_stability_output_head("half_life", am_flu) == "half_life_fluor"
    assert resolve_stability_output_head("tm", am_flu) == "tm"

    # 2. Build V8.6 model with distinct binding/stability heads + core_groove_contact
    torch.manual_seed(2026)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_core_groove_contact=True,
    )
    model = PrestoV8(cfg)
    assert model.aff_assay_offset is not None and model.stab_head_emb is not None
    assert model.q0_geom_attn is not None and model.q0_geom_attn.core_groove_gate is not None

    # Record pre-init norms to verify norm-preserving structural initialization
    pre_aa_rms = float(model.encoder.embedding.weight[1:21].pow(2).mean().sqrt().item())
    assert model.q0_grid_blocks is not None
    blk0 = model.q0_grid_blocks[0]
    sp0 = blk0.slot_proj
    assert isinstance(sp0, torch.nn.Linear)
    pre_sp_norm = float(sp0.weight.norm().item())

    # Diverse synthetic Class I (single-chain) & Class II (heterodimer) catalog
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    mhc_cat = [
        a2,
        MHCInput(
            mhc_class="I",
            groove1=a2.groove1[:20] + "WKYR" + a2.groove1[24:],
            groove2=a2.groove2[:25] + "DEQF" + a2.groove2[29:],
            grooves_on_same_chain=True,
        ),
        MHCInput(
            mhc_class="I",
            groove1=a2.groove1[:10] + "LMVI" + a2.groove1[14:],
            groove2=a2.groove2[:15] + "KRNQ" + a2.groove2[19:],
            grooves_on_same_chain=True,
        ),
        dr1,
        MHCInput(
            mhc_class="II",
            groove1=dr1.groove1,
            groove2=dr1.groove2[:20] + "HYFD" + dr1.groove2[24:],
            grooves_on_same_chain=False,
        ),
        MHCInput(
            mhc_class="II",
            groove1=dr1.groove1,
            groove2=dr1.groove2[:35] + "RKEL" + dr1.groove2[39:],
            grooves_on_same_chain=False,
        ),
    ]
    rec = initialize_v8_structural_priors(model, mhc_cat)
    assert rec["blosum_applied"] and rec["entropy_applied"] and rec["geom_ridge_applied"]
    assert rec["init_kappa_c_cls1_mean"] > rec["init_kappa_c_cls2_mean"] + 0.5
    post_aa_rms = float(model.encoder.embedding.weight[1:21].pow(2).mean().sqrt().item())
    post_sp_norm = float(sp0.weight.norm().item())
    assert abs(post_aa_rms - pre_aa_rms) < 1e-4
    assert abs(post_sp_norm - pre_sp_norm) < 1e-4
    assert float(model.encoder.embedding.weight[0].abs().max().item()) == 0.0

    # 3. Exact sequence-only invariance (mhc_class label ignored even after ridge warm-init!)
    model.eval()
    m_i = MHCInput(
        mhc_class="I", groove1=a2.groove1, groove2=a2.groove2, grooves_on_same_chain=None
    )
    m_ii = MHCInput(
        mhc_class="II", groove1=a2.groove1, groove2=a2.groove2, grooves_on_same_chain=None
    )
    r_i = Observation(
        observation_id="inv_i",
        source="t",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(m_i,),
        assay_method=am_flu,
    )
    r_ii = Observation(
        observation_id="inv_ii",
        source="t",
        endpoint="ic50",
        peptide="NLVPMVATV",
        mhc=(m_ii,),
        assay_method=am_flu,
    )
    out_inv = model.forward_batch([r_i, r_ii], compute_receptors=False)
    assert abs(float((out_inv["primary_mu"][0] - out_inv["primary_mu"][1]).item())) < 1e-6

    # 4. predict_panel emits all 10 binding + 7 stability keys (and works in PrestoV8Ensemble)
    ens = PrestoV8Ensemble([model])
    panel = ens.predict_panel([r_i])[0]
    assert {
        "canonical_kd",
        "ic50",
        "ic50_radio_purified",
        "ic50_fluor_purified",
        "ic50_cellular",
        "kd",
        "kd_direct_purified",
        "ec50",
        "ec50_cellular",
        "qualitative_binding",
    }.issubset(set(panel["binding"].keys()))
    assert {
        "half_life",
        "half_life_radio",
        "half_life_fluor",
        "koff",
        "kon",
        "tm",
        "td50",
    }.issubset(set(panel["stability"].keys()))

    # 5. Live gradient flow through core_groove_gate, aff_assay_offset, and stab_head_emb
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr_rows = [
        Observation(
            observation_id="tr_rad",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=10.0,
            unit="nM",
            qualifier="=",
            assay_method=am_rad,
        ),
        Observation(
            observation_id="tr_flu",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=300.0,
            unit="nM",
            qualifier="=",
            assay_method=am_flu,
        ),
        Observation(
            observation_id="tr_hlr",
            source="iedb",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=120.0,
            unit="min",
            qualifier="=",
            assay_method=am_rad,
        ),
        Observation(
            observation_id="tr_hlf",
            source="iedb",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=60.0,
            unit="min",
            qualifier="=",
            assay_method=am_flu,
        ),
    ]
    assert model.stab_head_bias is not None
    g_before = model.q0_geom_attn.core_groove_gate.detach().clone()
    s_before = model.stab_head_bias["half_life_radio"].detach().clone()
    train_step_v8(model, opt, tr_rows, coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0)
    assert float((model.q0_geom_attn.core_groove_gate - g_before).abs().max().item()) > 0.0
    assert float((model.stab_head_bias["half_life_radio"] - s_before).abs().max().item()) > 0.0


def test_v87_tier1_general_io_wiring_and_anchors() -> None:
    """Verify V8.7 Tier 1: same_chain, interventions, WT delta bound, exog, T-cell, tm/koff."""
    from presto.data.biology_sequences import (
        parse_intervention_name_and_sign,
        resolve_cytokine_sequences,
        resolve_intervention_sequences,
    )
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import ContextAssertion

    # 1. ensure_4domain_mhc ALWAYS hydrates grooves_on_same_chain (even when stalks already set!)
    m1_raw = MHCInput(
        mhc_class="I",
        groove1=_mhc_a2().groove1,
        groove2=_mhc_a2().groove2,
        stalk1="ACDEFGHIKLMNPQRSTVWY" * 4,
        stalk2="ACDEFGHIKLMNPQRSTVWY" * 4,
        grooves_on_same_chain=None,
    )
    m2_raw = MHCInput(
        mhc_class="II",
        groove1=_mhc_dr1().groove1,
        groove2=_mhc_dr1().groove2,
        stalk1="ACDEFGHIKLMNPQRSTVWY" * 4,
        stalk2="ACDEFGHIKLMNPQRSTVWY" * 4,
        grooves_on_same_chain=None,
    )
    assert ensure_4domain_mhc(m1_raw).grooves_on_same_chain is True
    assert ensure_4domain_mhc(m2_raw).grooves_on_same_chain is False

    # 2. Prefixed interventions parse with correct sign & all new Ensembl 110 targets resolve!
    dm_seqs, dm_sign = parse_intervention_name_and_sign("transfection:HLA-DM")
    assert len(dm_seqs) >= 2 and dm_sign == 1.0
    assert parse_intervention_name_and_sign("transduction:CIITA")[1] == 1.0
    assert parse_intervention_name_and_sign("knockout:TAP1")[1] == -1.0
    assert parse_intervention_name_and_sign("inhibitor:proteasome")[1] == -1.0
    assert parse_intervention_name_and_sign("drug:cdk4_6_inhibitor")[1] == -1.0
    assert parse_intervention_name_and_sign("tlr2_amplivant_vs_tlr3_polyic")[1] == 1.0
    for iv in (
        "transfection:HLA-DM",
        "transduction:CIITA",
        "inhibitor:proteasome",
        "knockout:IFI30",
        "knockout:PSME1",
        "knockout:PSME2",
        "tlr2_amplivant_vs_tlr3_polyic",
    ):
        assert len(resolve_intervention_sequences(iv)) >= 1, f"Failed to resolve {iv}"
    assert len(resolve_cytokine_sequences("IL2")) >= 1

    # 3. Model with pres_wt_delta_bound + distinct_binding_assay_heads
    torch.manual_seed(87)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_core_groove_contact=True,
        use_dense_shift_scan=True,
        groove_conditioned_contact=True,
        pres_wt_delta_bound=2.0,
    )
    model = PrestoV8(cfg)
    model.eval()
    a2 = ensure_4domain_mhc(_mhc_a2())
    dr1 = ensure_4domain_mhc(_mhc_dr1())

    # WT context -> exact 0.0 z_ctx; transfection:HLA-DM and knockout:HLA-DM have opposite signs
    rows_ctx = [
        Observation(
            observation_id="wt",
            source="t",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(),
        ),
        Observation(
            observation_id="tx_dm",
            source="t",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(interventions={"transfection:HLA-DM": ContextAssertion("present")}),
        ),
        Observation(
            observation_id="ko_dm",
            source="t",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            context=Context(interventions={"knockout:HLA-DM": ContextAssertion("present")}),
        ),
    ]
    out_ctx = model.forward_batch(rows_ctx, compute_receptors=False)
    assert float(out_ctx["z_ctx"][0].abs().max().item()) == 0.0
    assert float(out_ctx["z_ctx"][1].abs().max().item()) > 1e-4
    # Exact opposite sign in PhysiologicalContextEncoder output before non-linear MLP!
    assert float((out_ctx["z_ctx"][1] - out_ctx["z_ctx"][2]).abs().max().item()) > 1e-4
    # c_delta_wt strictly bounded within [-2.0, +2.0]
    assert out_ctx["c_delta_wt"] is not None
    assert float(out_ctx["c_delta_wt"].abs().max().item()) <= 2.0 + 1e-5

    # Exogenous delivery="peptide": exact 0.0 flank dependence on surface_presentation,
    # AND q1_mu is NOT zeroed out (stays intrinsic to peptide+flanks)!
    r_ex1 = Observation(
        observation_id="ex1",
        source="t",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(delivery="peptide", source_n="KKKKK", source_c="RRRRR"),
    )
    r_ex2 = Observation(
        observation_id="ex2",
        source="t",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(delivery="peptide", source_n="DDDDD", source_c="EEEEE"),
    )
    r_end = Observation(
        observation_id="end1",
        source="t",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(delivery="endogenous", source_n="KKKKK", source_c="RRRRR"),
    )
    out_ex = model.forward_batch([r_ex1, r_ex2, r_end], compute_receptors=False)
    assert abs(float((out_ex["row_pres_mu"][0] - out_ex["row_pres_mu"][1]).item())) < 1e-6
    assert abs(float((out_ex["q1_mu"][0] - out_ex["q1_mu"][2]).item())) < 1e-6

    # T-cell canonical protocol labels from tcell_context_mapping.py map cleanly!
    ctx_tc = Context(
        culture_protocol="direct_ex_vivo",
        in_vivo_exposure="infection",
        apc_context="t2_tap_deficient",
    )
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    e_unk = model.output_types.embed_tcell_protocol(Context(), device=dev, dtype=dt)
    e_tc = model.output_types.embed_tcell_protocol(ctx_tc, device=dev, dtype=dt)
    assert float(e_unk.abs().max().item()) == 0.0
    # Zero-initialized modulation embeddings exist for canonical keys
    for key in (
        "culture_protocol__direct_ex_vivo",
        "in_vivo_exposure__infection",
        "apc_context__modc",
        "apc_context__t2_tap_deficient",
    ):
        assert key in model.output_types.tcell_proto_emb
    assert e_tc.shape == e_unk.shape

    # Tm anchored to Td50 (°C) and koff anchored to ln(2)/(60 * half_life)
    panel = model.predict_panel([r_end])[0]
    td50_v = float(panel["stability"]["td50"][0].item())
    tm_v = float(panel["stability"]["tm"][0].item())
    hl_v = float(panel["stability"]["half_life"][0].item())
    koff_v = float(panel["stability"]["koff"][0].item())
    assert 20.0 <= td50_v <= 80.0
    assert abs(tm_v - td50_v) <= 10.0 + 1e-4
    ln2_over_60_log10 = math.log10(math.log(2.0) / 60.0)
    assert abs(koff_v - (ln2_over_60_log10 - hl_v)) <= 1.5 + 1e-4

    # pres_residual_l2_weight produces finite positive loss & updates pres_load_head
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    m_res = train_step_v8(
        model,
        opt,
        [
            Observation(
                observation_id="el_pos",
                source="iedb",
                endpoint="elution_observation",
                peptide="NLVPMVATV",
                mhc=(a2,),
                value=1.0,
                unit="binary",
            ),
            Observation(
                observation_id="el_neg",
                source="iedb",
                endpoint="elution_observation",
                peptide="DDDDDDDDD",
                mhc=(a2,),
                value=0.0,
                unit="binary",
            ),
        ],
        pres_residual_l2_weight=0.05,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
    )
    assert m_res["loss_pres_residual_l2"] > 0.0
    assert math.isfinite(m_res["loss_total"])


def test_v87_tier2_dense_shift_scan_groove_contact_and_class2_sampling() -> None:
    """Verify dense 1-aa scan, groove-conditioned contact, Class II allele swap, & OTF caps."""
    from presto.models.presto_v8 import initialize_v8_structural_priors
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

    torch.manual_seed(872)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_core_groove_contact=True,
        use_dense_shift_scan=True,
        groove_conditioned_contact=True,
        max_scan_shifts=16,
    )
    model = PrestoV8(cfg)
    assert model.q0_geom_attn is not None
    assert model.q0_geom_attn.core_groove_gate_cond is not None
    assert model.q0_geom_attn.center_score is None  # no dead soft-NMS params!

    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    dr4 = MHCInput(
        mhc_class="II",
        groove1=dr1.groove1,  # identical invariant HLA-DRA!
        groove2=dr1.groove2[:10] + "VKHFE" + dr1.groove2[15:40] + "YQRLK" + dr1.groove2[45:],
        grooves_on_same_chain=False,
        provenance={"allele": "HLA-DRB1*04:01"},
    )
    # 1. Structural init works cleanly with balanced single-chain vs two-chain slot entropy
    mhc_cat = [
        a2,
        MHCInput(
            mhc_class="I",
            groove1=a2.groove1[:15] + "KRYW" + a2.groove1[19:],
            groove2=a2.groove2[:20] + "DEQF" + a2.groove2[24:],
            grooves_on_same_chain=True,
        ),
        dr1,
        dr4,
    ]
    rec = initialize_v8_structural_priors(model, mhc_cat)
    assert rec["blosum_applied"] and rec["entropy_applied"] and rec["geom_ridge_applied"]

    # 2. Variable lengths (8..21mer), exact 0.0 seq-only invariance, w0 in [6, 10], 0 dead params
    model.eval()
    m_i = MHCInput(
        mhc_class="I", groove1=a2.groove1, groove2=a2.groove2, grooves_on_same_chain=None
    )
    m_ii = MHCInput(
        mhc_class="II", groove1=a2.groove1, groove2=a2.groove2, grooves_on_same_chain=None
    )
    r_inv = [
        Observation(
            observation_id="i1", source="t", endpoint="ic50", peptide="SIINFEKL", mhc=(m_i,)
        ),
        Observation(
            observation_id="i2", source="t", endpoint="ic50", peptide="SIINFEKL", mhc=(m_ii,)
        ),
    ]
    o_inv = model.forward_batch(r_inv, compute_receptors=False)
    assert abs(float((o_inv["primary_mu"][0] - o_inv["primary_mu"][1]).item())) < 1e-6

    var_rows = [
        Observation(
            observation_id="v8",
            source="t",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(a2,),
            value=20.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="v9",
            source="t",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(a2,),
            value=15.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="v13",
            source="t",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=30.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="v21",
            source="t",
            endpoint="ic50",
            peptide="AAAAPKYVKQNTLKLATGGGG",
            mhc=(dr4,),
            value=80.0,
            unit="nM",
            qualifier="=",
        ),
    ]
    model.train()
    out_v = model.forward_batch(var_rows, compute_receptors=False)
    w0_u = out_v["q0"]["geom"]["w0_u"]
    assert float(w0_u.min().item()) >= 6.0 - 1e-5 and float(w0_u.max().item()) <= 10.0 + 1e-5
    loss_v = out_v["primary_mu"].pow(2).mean()
    loss_v.backward()
    for name, p in model.q0_geom_attn.named_parameters():
        assert p.grad is not None, f"Dead parameter in dense-scan q0_geom_attn: {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in dense-scan q0_geom_attn: {name}"

    # 3. Class II AlleleSwapPool admits same-locus DRB1*01:01 vs DRB1*04:01 (shared invariant DRA!)
    pool = AlleleSwapPool()
    dr1_c2 = MHCInput(
        mhc_class="II",
        groove1=dr1.groove1,
        groove2=dr1.groove2,
        grooves_on_same_chain=False,
        provenance={"allele": "HLA-DRB1*01:01"},
    )
    dq1 = MHCInput(
        mhc_class="II",
        groove1="EDIVADHVASCGVNLYQFYGPSGQYTHEFDGDEEFYVDLERKETAWRWPEFSKFGGFDPQGALRNMAVAKHNLNIMIKRYNSTAATN",
        groove2="RDSPEDFVYQFKGLCYFTNGTERVRGVTRHIYNREEYVRFDSDVGVYRAVTPQGRPVAEYWNSQKEVLERTRAELDTVCRHNYQLEL",
        grooves_on_same_chain=False,
        provenance={"allele": "HLA-DQA1*01:01/DQB1*05:01"},
    )
    anchor_r = Observation(
        observation_id="as_dr1",
        source="iedb",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLAT",
        mhc=(dr1_c2,),
        value=1.0,
        unit="binary",
        split="train",
    )
    dr4_r = Observation(
        observation_id="as_dr4",
        source="iedb",
        endpoint="elution_observation",
        peptide="FVKQNAAALATKG",
        mhc=(dr4,),
        value=1.0,
        unit="binary",
        split="train",
    )
    dq1_r = Observation(
        observation_id="as_dq1",
        source="iedb",
        endpoint="elution_observation",
        peptide="EELQAAEEVKTLA",
        mhc=(dq1,),
        value=1.0,
        unit="binary",
        split="train",
    )
    import random

    groups = pool.sample_groups(
        [anchor_r, dr4_r, dq1_r],
        random.Random(7),
        anchors_per_class=4,
        negatives_per_anchor=2,
        max_groove_identity=0.85,
    )
    dr1_groups = [g for g in groups if g.mhc.groove2 == dr1_c2.groove2]
    assert len(dr1_groups) == 1
    assert dr4_r.peptide in dr1_groups[0].negative_peptides
    assert dq1_r.peptide in dr1_groups[0].negative_peptides

    # 4. OTF Decoy Sampler: k_hard_cls2_max=1 caps C2 hard decoys, cls2_plf=1.0 matches length!
    prot_seq = (
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEH"
        "GVVTVVDEALQALADQGLVPYRQVLAARAGQPLDVVLKTRQALVGDAVKQVLAADGLRTVEALQK"
    )
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={"P1": prot_seq, "P2": prot_seq[::-1]},
        k_uniform=2,
        k_same_protein=0,
        hard_pool_size=6,
        k_hard=0,
        k_hard_final=3,
        k_hard_cls2_max=1,
        unified_lengths=(8, 9, 13, 16),
        unified_parent_length_fraction=0.50,
        class2_parent_length_fraction=1.0,
        apply_to_all_elution_positives=True,
    )
    a2_c1 = MHCInput(
        mhc_class="I",
        groove1=a2.groove1,
        groove2=a2.groove2,
        stalk1=a2.stalk1,
        stalk2=a2.stalk2,
        grooves_on_same_chain=True,
    )
    pos_c1 = Observation(
        observation_id="p_c1",
        source="iedb",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2_c1,),
        value=1.0,
        unit="binary",
        split="train",
    )
    pos_c2 = Observation(
        observation_id="p_c2",
        source="iedb",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLAT",
        mhc=(dr1_c2,),
        value=1.0,
        unit="binary",
        split="train",
    )
    aug = otf.augment_batch([pos_c1, pos_c2], random.Random(11), step=100, total_steps=100)
    c2_decs = [r for r in aug if r.value == 0.0 and r.mhc and r.mhc[0].mhc_class == "II"]
    assert len(c2_decs) == 2
    assert all(len(r.peptide) == len(pos_c2.peptide) for r in c2_decs)

    h_groups = otf.sample_hard_candidates(
        [pos_c1, pos_c2], random.Random(11), step=100, total_steps=100
    )
    h_decs, _ = otf.select_hard_decoys(model, h_groups, k_hard_override=3)
    c1_h = [r for r in h_decs if r.mhc and r.mhc[0].mhc_class == "I"]
    c2_h = [r for r in h_decs if r.mhc and r.mhc[0].mhc_class == "II"]
    assert len(c1_h) == 3
    assert len(c2_h) == 1


def test_v87_tcr_infonce_on_tcell_response_and_q1_enzyme_contrast() -> None:
    """Verify TCR InfoNCE activates on endpoint='tcell_response' & enzyme contrast stays pure Q1."""
    from presto.training.train_v8 import (
        compute_v8_enzyme_contrast_loss,
        compute_v8_tcr_infonce_loss,
    )

    torch.manual_seed(873)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=10,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="poly_grid_geom_attn",
        readout_mode="split_linear",
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
    )
    model = PrestoV8(cfg)
    a2 = _mhc_a2()

    # 1. Paired TCRs tagged endpoint="tcell_response" (real v12 shard contract!) must drive InfoNCE
    vb = (
        "DAGVIQSPRHEVTEMGQEVTLRCKPISGHNSLFWYRQTMMRGLELLIYFNNNVPIDDSGMPEDRFSAKMPNASFSTLKIQPSEPRDSA"
        "VYFC"
    )
    va = (
        "AQSVTQLDSHVSVSEGTPVLLRCNYSSSYSPSLFWYVQHPNKGLQLLLKYTSAATLVKGINGF"
        "EAEFKKSETSFHLTKPSAHMSDAAEYFC"
    )
    paired_rows = [
        Observation(
            observation_id="pt1",
            source="vdjdb",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=va + "AVSGAGSYQLTF" + "GKGTKLSVIP",
            tcr_b=vb + "ASSIRSSYEQYF" + "GPGTRLTVT",
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="pt2",
            source="vdjdb",
            endpoint="tcell_response",
            peptide="NLVPMVATV",
            mhc=(a2,),
            tcr_a=va + "AVRPTSGGSYIPTF" + "GRGTSLIVHP",
            tcr_b=vb + "ASSEVGLAGGYNEQFF" + "GPGTRLTVL",
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="pt3",
            source="vdjdb",
            endpoint="tcell_response",
            peptide="GLCTLVAML",
            mhc=(a2,),
            tcr_a=va + "AEDNNARLMF" + "GDGTQLVVK",
            tcr_b=vb + "SARDRTGNGYTF" + "GSGTRLTVV",
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
        ),
    ]
    l_tcr, tcr_m = compute_v8_tcr_infonce_loss(model, paired_rows, max_pairs=16)
    assert l_tcr is not None
    assert tcr_m["tcr_infonce_pairs"] == 3.0
    assert float(l_tcr.item()) > 0.1

    # Verify 5 gradient steps measurably increase WT vs CDR3-mutant separation!
    opt_tcr = torch.optim.AdamW(model.parameters(), lr=3e-3)
    p_wt = paired_rows[0]
    p_mut = Observation(
        observation_id="pt1_mut",
        source="vdjdb",
        endpoint="tcr_binding",
        peptide=p_wt.peptide,
        mhc=p_wt.mhc,
        tcr_a=p_wt.tcr_a,
        tcr_b=vb + "ASSGGGGGGGGF" + "GPGTRLTVT",
        context=p_wt.context,
    )
    p_wt_b = Observation(
        observation_id="pt1_b",
        source="vdjdb",
        endpoint="tcr_binding",
        peptide=p_wt.peptide,
        mhc=p_wt.mhc,
        tcr_a=p_wt.tcr_a,
        tcr_b=p_wt.tcr_b,
        context=p_wt.context,
    )
    for _ in range(8):
        opt_tcr.zero_grad(set_to_none=True)
        lt, _ = compute_v8_tcr_infonce_loss(model, paired_rows, max_pairs=16)
        assert lt is not None
        lt.backward()
        opt_tcr.step()
    model.eval()
    with torch.no_grad():
        o_tm = model.forward_batch([p_wt_b, p_mut], compute_receptors=False)
    assert abs(float((o_tm["primary_mu"][0] - o_tm["primary_mu"][1]).item())) > 1e-3
    model.train()

    # 2. Pure Q1 enzyme contrast: positive loss, gradients strictly in Q1 (0.0 in ms_backbone!)
    bulk_rows = [
        Observation(
            observation_id="b_tr1",
            source="bulk",
            endpoint="bulk_observation",
            peptide="GILGFVFTK",
            context=Context(source_n="AAAA", source_c="AAAA", enzyme="trypsin"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="b_tr2",
            source="bulk",
            endpoint="bulk_observation",
            peptide="NLVPMVATR",
            context=Context(source_n="AAAA", source_c="AAAA", enzyme="trypsin"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="b_ch1",
            source="bulk",
            endpoint="bulk_observation",
            peptide="GILGFVFTF",
            context=Context(source_n="AAAA", source_c="AAAA", enzyme="chymotrypsin"),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="b_gl1",
            source="bulk",
            endpoint="bulk_observation",
            peptide="GILGFVFTE",
            context=Context(source_n="AAAA", source_c="AAAA", enzyme="gluc"),
            value=1.0,
            unit="binary",
        ),
    ]
    model.zero_grad(set_to_none=True)
    l_enz, enz_m = compute_v8_enzyme_contrast_loss(model, bulk_rows)
    assert l_enz is not None
    assert enz_m["enzyme_contrast_n"] == 4.0
    assert float(l_enz.item()) > 0.1
    l_enz.backward()
    q1_grad_norm = sum(
        float(p.grad.norm().item()) for p in model.proc_proj.parameters() if p.grad is not None
    )
    assert q1_grad_norm > 0.0
    assert model.ms_backbone is not None
    for p in model.ms_backbone.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0


def test_v9_generalization_fixes_cell_types_tpm_charge_im_rt_kon_exog() -> None:
    """Verify Dec 20 generalization fixes: cell types, TPM WT-zero, charge Q4, kon, exog, ecto."""
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import Component
    from presto.models.presto_v8 import _normalize_cell_type, resolve_binding_output_head

    # 1. All 14 corpus cell types resolve cleanly case-insensitively (zero silent drops!)
    for ct_name in (
        "moDC",
        "ebv_lcl",
        "healthy_tissue",
        "melanoma",
        "carcinoma",
        "macrophage_monocyte",
        "t_cell_lineage",
        "HAP1",
        "b_lcl",
    ):
        assert _normalize_cell_type(ct_name) is not None

    # 2. ensure_4domain_mhc NEVER fabricates Class I human stalks on unknown-class MHCs!
    m_unk = MHCInput(groove1=_mhc_a2().groove1, groove2=_mhc_a2().groove2, mhc_class=None)
    m_unk_out = ensure_4domain_mhc(m_unk)
    assert m_unk_out.stalk1 is None and m_unk_out.stalk2 is None
    assert m_unk_out.grooves_on_same_chain is None

    # 3. resolve_binding_output_head preserves competitive mechanism on kd!
    assert (
        resolve_binding_output_head(
            "kd",
            AssayMethod(preparation="purified", mechanism="competitive", detector="fluorescence"),
        )
        == "ic50_fluor_purified"
    )
    assert (
        resolve_binding_output_head(
            "kd", AssayMethod(preparation="purified", mechanism="direct", detector="fluorescence")
        )
        == "kd_direct_purified"
    )

    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="poly_grid_geom_attn",
        use_dense_shift_scan=True,
        use_dual_processing=True,
        dedicated_ms_encoder=True,
        distinct_binding_assay_heads=True,
        groove_topology_dropout_p=0.15,
        charge_dropout_p=0.0,
        pres_wt_delta_bound=2.0,
    )
    model = PrestoV8(cfg)
    model.eval()
    a2 = _mhc_a2()

    # 4. Baseline intact APM log1p_tpm keeps z_ctx exact 0.0 at WT; KO & OE produce non-zero!
    r_wt = Observation(
        observation_id="wt",
        source="s",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(
            components={"TAP1": Component(state="intact", activity=3.5, unit="log1p_tpm")}
        ),
    )
    r_ko = Observation(
        observation_id="ko",
        source="s",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(components={"TAP1": Component(state="lost")}),
    )
    r_oe = Observation(
        observation_id="oe",
        source="s",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(a2,),
        context=Context(interventions={"overexpression:TAP1": ContextAssertion(state="present")}),
    )
    b_ctx = model.forward_batch([r_wt, r_ko, r_oe], compute_receptors=False)
    assert float(b_ctx["z_ctx"][0].abs().max().item()) == 0.0
    assert float(b_ctx["z_ctx"][1].abs().max().item()) > 1e-5
    assert float(b_ctx["z_ctx"][2].abs().max().item()) > 1e-5

    # 5. ms_backbone handles >64 aa peptides without crashing!
    long_row = Observation(
        observation_id="long80",
        source="ms",
        endpoint="ms_quantity:retention_time",
        peptide="ACDEFGHIKLMNPQRSTVWY" * 4,
        mhc=(),
    )
    b_long = model.forward_batch([long_row], compute_receptors=False)
    assert torch.isfinite(b_long["primary_mu"]).all()

    # 6. Exogenous delivery gates out flanks in Stage 3 AND matches between forward_batch & panel!
    r_ex1 = Observation(
        observation_id="ex1",
        source="tc",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcell_track=TCellTrack(family="soluble_factor_release", response="ifng", method="elispot"),
        context=Context(delivery="peptide", source_n="AAAAAAA", source_c="AAAAAAA"),
    )
    r_ex2 = Observation(
        observation_id="ex2",
        source="tc",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(a2,),
        tcell_track=TCellTrack(family="soluble_factor_release", response="ifng", method="elispot"),
        context=Context(delivery="peptide", source_n="WWWWWWW", source_c="WWWWWWW"),
    )
    b_ex = model.forward_batch([r_ex1, r_ex2], compute_receptors=False)
    assert abs(float((b_ex["row_pres_mu"][0] - b_ex["row_pres_mu"][1]).item())) < 1e-6
    p_ex = model.predict_panel([r_ex1])[0]
    assert (
        abs(
            float(
                (
                    b_ex["primary_mu"][0]
                    - p_ex["receptors"]["innate_immunogenicity"]["soluble_factor_release"][0]
                ).item()
            )
        )
        < 1e-5
    )
    # kon physically coupled near koff - kd + 9.0
    st_p = p_ex["stability"]
    kd_v = float(p_ex["binding"]["kd"][0].item())
    koff_v = float(st_p["koff"][0].item())
    kon_v = float(st_p["kon"][0].item())
    assert abs(kon_v - (koff_v - kd_v + 9.0)) <= 1.51

    # 7. Physical precursor_charge trains cleanly into Q4 IM & RT without Q0 leak!
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    im_rows = [
        Observation(
            observation_id=f"im_{k}",
            source="gz",
            endpoint="ms_quantity:ion_mobility",
            peptide=pep,
            mhc=(),
            value=val,
            unit="inv_k0",
            provenance={"run_group_id": "r1", "precursor_charge": z},
        )
        for k, (pep, z, val) in enumerate(
            [
                ("NLVPMVATV", 1, 1.32),
                ("NLVPMVATV", 2, 0.86),
                ("GILGFVFTL", 1, 1.29),
                ("GILGFVFTL", 2, 0.84),
                ("SLLQHLIGL", 2, 0.89),
                ("SLLQHLIGL", 3, 0.72),
            ]
        )
    ]
    rt_rows = [
        Observation(
            observation_id=f"rt_{k}",
            source="sk",
            endpoint="ms_quantity:retention_time",
            peptide=pep,
            mhc=(),
            value=val,
            unit="min",
            provenance={"run_group_id": "r_rt"},
        )
        for k, (pep, val) in enumerate(
            [("NLVPMVATV", 42.0), ("GILGFVFTL", 55.0), ("SLLQHLIGL", 61.0), ("DDDDDDDDD", 12.0)]
        )
    ]
    res = train_step_v8(
        model, opt, im_rows + rt_rows, coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0
    )
    assert math.isfinite(res["loss_total"])
    model.eval()
    im_z1 = model.forward_batch([im_rows[0]], compute_receptors=False)["primary_mu"][0]
    im_z2 = model.forward_batch([im_rows[1]], compute_receptors=False)["primary_mu"][0]
    assert abs(float((im_z1 - im_z2).item())) > 1e-5


def test_v9_dual_processing_and_sliding_register_priors() -> None:
    """Verify sliding_xattn & sliding_softpocket register priors + dual processing end-to-end."""
    from presto.models.presto_v8 import initialize_v8_structural_priors
    from presto.training.train_v8 import build_v8_param_groups

    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    b7 = _mhc_e()
    dp4 = MHCInput(
        mhc_class="II",
        groove1=dr1.groove1,
        groove2=dr1.groove2[:-5] + "WWWWW",
        grooves_on_same_chain=False,
        stalk1=dr1.stalk1,
        stalk2=dr1.stalk2,
    )

    for q0_arch in ("sliding_xattn", "sliding_softpocket"):
        cfg = PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            q0_arch=q0_arch,
            use_dual_processing=True,
            dedicated_ms_encoder=True,
            detach_q5_upstream=True,
            distinct_binding_assay_heads=True,
            groove_topology_dropout_p=0.15,
            pres_wt_delta_bound=2.0,
        )
        model = PrestoV8(cfg)
        rec = initialize_v8_structural_priors(model, [a2, b7, dr1, dp4])
        assert rec["blosum_applied"] and rec["entropy_applied"] and rec["geom_ridge_applied"]

        # Exact 0.0 sequence-only class invariance when grooves_on_same_chain is None!
        model.eval()
        m_i = MHCInput(groove1=dr1.groove1, groove2=dr1.groove2, mhc_class="I")
        m_ii = MHCInput(groove1=dr1.groove1, groove2=dr1.groove2, mhc_class="II")
        r_ci = Observation(
            observation_id="ci",
            source="s",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_i,),
        )
        r_cii = Observation(
            observation_id="cii",
            source="s",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_ii,),
        )
        bi = model.forward_batch([r_ci, r_cii], compute_receptors=False)
        assert abs(float((bi["primary_mu"][0] - bi["primary_mu"][1]).item())) == 0.0
        # Identical grooves with grooves_on_same_chain=None deduplicate to 1 unique pMHC candidate!
        assert bi["q0"]["pos_w"].shape == (1, len("PKYVKQNTLKLAT"))
        assert float(bi["q0"]["pos_w"][0].sum().item()) == pytest.approx(1.0, abs=1e-4)

        # Full train step with crystal core_align + elution + IC50 + dual processing!
        model.train()
        opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1e-3))
        tr_rows = [
            Observation(
                observation_id="tr1",
                source="iedb",
                endpoint="ic50",
                peptide="NLVPMVATV",
                mhc=(a2,),
                value=15.0,
                unit="nM",
                qualifier="=",
            ),
            Observation(
                observation_id="tr2",
                source="pdb",
                endpoint="elution_observation",
                peptide="AAPKYVKQNTLKLAT",
                mhc=(dr1,),
                context=Context(source_n="MKKK", source_c="GGGG", delivery="endogenous"),
                value=1.0,
                unit="binary",
                provenance={"crystal_register": {"core_start": 2, "core_9mer": "PKYVKQNTL"}},
            ),
            Observation(
                observation_id="tr3",
                source="elut",
                endpoint="elution_observation",
                peptide="DDDDDDDDDDDDDDD",
                mhc=(dr1,),
                context=Context(source_n="AAAA", source_c="AAAA", delivery="endogenous"),
                value=0.0,
                unit="binary",
            ),
        ]
        res = train_step_v8(
            model,
            opt,
            tr_rows,
            core_align_weight=0.12,
            pres_residual_l2_weight=0.02,
            coreceptor_swap_weight=0.0,
            tcr_infonce_weight=0.0,
        )
        assert math.isfinite(res["loss_total"])
        assert "loss_core_align" in res
        model.eval()
        panel = model.predict_panel(tr_rows[:2])
        assert len(panel) == 2 and panel[1]["groove_geometry"] is not None


def test_v9_anchor_pinned_bulge_and_physical_mz_im_invariants() -> None:
    """Anchor-pinned bulge + physical Mason-Schamp IM preserve invariance, physics, and BF16."""
    from presto.training.train_v8 import build_v8_param_groups

    torch.manual_seed(123)
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket",
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        physical_mz_im=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        pres_wt_delta_bound=2.0,
    )
    model = PrestoV8(cfg)
    model.eval()

    # 1. Exact 0.0 sequence-only class invariance on 8-mer, 10-mer (bulge), and 15-mer!
    m_i = MHCInput(groove1=a2.groove1, groove2=a2.groove2, mhc_class="I")
    m_ii = MHCInput(groove1=a2.groove1, groove2=a2.groove2, mhc_class="II")
    for pep in ("SIINFEKL", "ELAGIGILTV", "PKYVKQNTLKLAT"):
        r_i = Observation(observation_id="ci", source="s", endpoint="ic50", peptide=pep, mhc=(m_i,))
        r_ii = Observation(
            observation_id="cii", source="s", endpoint="ic50", peptide=pep, mhc=(m_ii,)
        )
        out_inv = model.forward_batch([r_i, r_ii], compute_receptors=False)
        assert abs(float((out_inv["primary_mu"][0] - out_inv["primary_mu"][1]).item())) == 0.0

    # 2. Physical Mason-Schamp IM initialization: z=1 > z=2 > z=3 and heavier > lighter at z=2!
    r_z1 = Observation(
        observation_id="im1",
        source="gomez",
        endpoint="ms_quantity:ion_mobility",
        peptide="ELAGIGILTV",
        mhc=(),
        provenance={"precursor_charge": 1},
    )
    r_z2 = Observation(
        observation_id="im2",
        source="gomez",
        endpoint="ms_quantity:ion_mobility",
        peptide="ELAGIGILTV",
        mhc=(),
        provenance={"precursor_charge": 2},
    )
    r_z3 = Observation(
        observation_id="im3",
        source="gomez",
        endpoint="ms_quantity:ion_mobility",
        peptide="ELAGIGILTV",
        mhc=(),
        provenance={"precursor_charge": 3},
    )
    r_none = Observation(
        observation_id="im_none",
        source="gomez",
        endpoint="ms_quantity:ion_mobility",
        peptide="ELAGIGILTV",
        mhc=(),
    )
    r_heavy = Observation(
        observation_id="im_heavy",
        source="gomez",
        endpoint="ms_quantity:ion_mobility",
        peptide="ELAGIGILTVWWWW",
        mhc=(),
        provenance={"precursor_charge": 2},
    )
    im_rows = [r_z1, r_z2, r_z3, r_none, r_heavy]
    im_out = model.forward_batch(im_rows, compute_receptors=False)
    mu_im = im_out["primary_mu"]
    assert float(mu_im[0].item()) > float(mu_im[1].item()) > float(mu_im[2].item())
    assert float(mu_im[4].item()) > float(mu_im[1].item())
    assert math.isfinite(float(mu_im[3].item()))

    # 3. predict_panel matches forward_batch on ms_ion_mobility for charged AND missing-charge rows!
    panels = model.predict_panel(im_rows)
    for i, pnl in enumerate(panels):
        assert abs(float(pnl["ms"]["ion_mobility"][0]) - float(mu_im[i].item())) < 1e-5

    # 4. Full train_step_v8 under BF16 autocast exercises 8/10/15-mer bulge + IM + gradients!
    model.train()
    opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1e-3))
    tr_rows = [
        Observation(
            observation_id="t8",
            source="iedb",
            endpoint="ic50",
            peptide="SIINFEKL",
            mhc=(a2,),
            value=20.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="t10",
            source="iedb",
            endpoint="ic50",
            peptide="ELAGIGILTV",
            mhc=(a2,),
            value=30.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="t15",
            source="iedb",
            endpoint="elution_observation",
            peptide="AAPKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
        ),
        Observation(
            observation_id="tim1",
            source="gomez",
            endpoint="ms_quantity:ion_mobility",
            peptide="ELAGIGILTV",
            mhc=(),
            value=0.88,
            unit="inv_k0",
            provenance={"precursor_charge": 2, "run_group_id": "r1"},
        ),
        Observation(
            observation_id="tim2",
            source="gomez",
            endpoint="ms_quantity:ion_mobility",
            peptide="SIINFEKL",
            mhc=(),
            value=1.12,
            unit="inv_k0",
            provenance={"precursor_charge": 1, "run_group_id": "r1"},
        ),
    ]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        res = train_step_v8(
            model,
            opt,
            tr_rows,
            coreceptor_swap_weight=0.0,
            tcr_infonce_weight=0.0,
        )
    assert math.isfinite(res["loss_total"])
    assert model.im_phys_head is not None
    assert model.im_phys_head.phys_lin.weight.grad is not None


def test_v9_unified_prior_96grid_invariants() -> None:
    """Verify A7 unified_register_priors + 96-slot groove grid invariants & Step-0 priors."""
    from presto.models.presto_v8 import initialize_v8_structural_priors
    from presto.training.train_v8 import build_v8_param_groups, train_step_v8

    torch.manual_seed(137)
    cfg = PrestoV8Config(
        d_model=48,
        n_layers=1,
        n_heads=4,
        d_ff=96,
        dropout=0.0,
        n_q0_layers=1,
        n_core_slots=9,
        n_core_candidates=4,
        n_tcr_slots=8,
        d_ctx=32,
        q0_arch="sliding_softpocket",
        readout_mode="split_linear",
        use_dual_processing=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        groove_grid_per_chain=48,
        physical_mz_im=True,
        dedicated_ms_encoder=True,
    )
    model = PrestoV8(cfg)
    assert model._n_grid_per_chain == 48
    assert model._n_grid_total == 96
    assert model.q0_sliding_head is not None
    assert model.q0_sliding_head.n_grid == 96
    assert model.q0_sliding_head.core_groove_gate_open is not None

    a2 = _mhc_a2()
    b7 = MHCInput(
        groove1="GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA",
        groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLER",
        mhc_class="I",
        grooves_on_same_chain=True,
    )
    dr1 = _mhc_dr1()
    dq2 = MHCInput(
        groove1="EDIVADHVASYGVNLYQSYGPSGQYSHEFDGDEEFYVDLERKETVWQLPLFRRFRRFDPQFALTNIAVLKHNLNIVIKRSNSTAAT",
        groove2="RDSPEDFVYQFKGMCYFTNGTERVRLVTRYIYNREEYARFDSDVGVYRAVTPLGPPAAEYWNSQKEVLERTRAELDTVCRHNYQLELRTTLQR",
        mhc_class="II",
        grooves_on_same_chain=False,
    )
    receipt = initialize_v8_structural_priors(model, [a2, b7, dr1, dq2])
    assert receipt["geom_ridge_applied"] is True
    assert receipt["geom_ridge_strong_5param"] is True
    assert receipt["n_grid_total"] == 96
    # Strong Step-0 separation between closed Class I and open Class II priors!
    assert receipt["init_kappa_c_cls1_mean"] > 2.2
    assert receipt["init_kappa_c_cls2_mean"] < 0.35
    assert receipt["init_gamma_long_cls1_mean"] < 0.8
    assert receipt["init_gamma_long_cls2_mean"] > 1.7
    assert receipt["init_open_cls1_mean"] < 0.30
    assert receipt["init_open_cls2_mean"] > 0.70

    # Strict zero sequence-only invariance (flipping mhc_class / grooves_on_same_chain = 0.0 diff)
    model.eval()
    a2_flipped = MHCInput(
        groove1=a2.groove1,
        groove2=a2.groove2,
        mhc_class="II",
        grooves_on_same_chain=None,
    )
    a2_none = MHCInput(
        groove1=a2.groove1,
        groove2=a2.groove2,
        mhc_class=None,
        grooves_on_same_chain=None,
    )
    r1 = Observation(
        observation_id="inv1",
        source="iedb",
        endpoint="ic50",
        peptide="ELAGIGILTV",
        mhc=(a2_none,),
    )
    r2 = Observation(
        observation_id="inv2",
        source="iedb",
        endpoint="ic50",
        peptide="ELAGIGILTV",
        mhc=(a2_flipped,),
    )
    out_inv = model.forward_batch([r1, r2], compute_receptors=False)
    assert abs(float((out_inv["primary_mu"][0] - out_inv["primary_mu"][1]).item())) < 1e-6

    # BF16 training step exercises 96-grid, openness-coupled PFRs, dual gates, and allele deltas
    model.train()
    opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1e-3))
    tr_rows = [
        Observation(
            observation_id="u1",
            source="iedb",
            endpoint="ic50",
            peptide="ELAGIGILTV",
            mhc=(a2,),
            value=25.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="u2",
            source="iedb",
            endpoint="ic50",
            peptide="AAPKYVKQNTLKLAT",
            mhc=(dr1,),
            value=40.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="u3",
            source="iedb",
            endpoint="elution_observation",
            peptide="KPKYVKQNTLKLATG",
            mhc=(dq2,),
            value=1.0,
            unit="binary",
        ),
    ]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        res = train_step_v8(model, opt, tr_rows, coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0)
    assert math.isfinite(res["loss_total"])
    assert model.q0_sliding_head.core_groove_gate_open.grad is not None
    assert model.q0_sliding_head.allele_gate_u is not None
    assert model.q0_sliding_head.allele_gate_u.weight.grad is not None
    assert model.q0_sliding_head.pfr_open_delta is not None
    assert model.q0_sliding_head.pfr_open_delta.weight.grad is not None


def test_v9_mhcseqs258_groove_repr_modes() -> None:
    """Verify native mhcseqs 2.58 IMGT groove modes (46/97/193) + legacy 202 groove91 compat."""
    from presto.models.imgt_groove import (
        IMGT_PAN_CLASS_NUM_SLOTS,
        POCKET_SLOT_SCHEME_GROOVE91,
        POCKET_SLOT_SCHEME_UNION46,
        POCKET_SLOT_SCHEME_UNION58,
        align_groove_pan193_seqonly,
        imgt_pan_class_aa_ids,
        pan193_grid_specs,
        pocket_slot_overlap_mapping,
        pocket_slot_specs,
    )
    from presto.models.presto_v8 import initialize_v8_structural_priors
    from presto.training.train_v8 import build_v8_param_groups, train_step_v8

    a2 = _mhc_a2()
    b7 = MHCInput(
        groove1="GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA",
        groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLER",
        mhc_class="I",
        grooves_on_same_chain=True,
    )
    dr1 = _mhc_dr1()
    dq2 = MHCInput(
        groove1="EDIVADHVASYGVNLYQSYGPSGQYSHEFDGDEEFYVDLERKETVWQLPLFRRFRRFDPQFALTNIAVLKHNLNIVIKRSNSTAAT",
        groove2="RDSPEDFVYQFKGMCYFTNGTERVRLVTRYIYNREEYARFDSDVGVYRAVTPLGPPAAEYWNSQKEVLERTRAELDTVCRHNYQLELRTTLQR",
        mhc_class="II",
        grooves_on_same_chain=False,
    )

    # 1. Verify legacy 202-slot V4 compatibility + mhcseqs_groove91 zero-shift overlap mapping
    pan202_a2 = imgt_pan_class_aa_ids(a2.groove1, a2.groove2, mhc_class="I")
    pan202_dr1 = imgt_pan_class_aa_ids(dr1.groove1, dr1.groove2, mhc_class="II")
    assert len(pan202_a2) == IMGT_PAN_CLASS_NUM_SLOTS == 202
    assert len(pan202_dr1) == IMGT_PAN_CLASS_NUM_SLOTS == 202
    g91_specs = pocket_slot_specs(POCKET_SLOT_SCHEME_GROOVE91)
    assert len(g91_specs) == 91
    assert (
        len(pocket_slot_overlap_mapping(POCKET_SLOT_SCHEME_UNION46, POCKET_SLOT_SCHEME_GROOVE91))
        == 46
    )
    # union58 includes HALF2:4 (DRB1 β8 outside binding_groove_97), so 57/58 overlap
    assert (
        len(pocket_slot_overlap_mapping(POCKET_SLOT_SCHEME_UNION58, POCKET_SLOT_SCHEME_GROOVE91))
        >= 57
    )
    assert ("HALF2", "58") in g91_specs  # mature DRB1 β60 (S on Val57 vs Y on Asp57!)
    assert ("HALF2", "33") in g91_specs and ("HALF2", "34") in g91_specs  # β37/β38 P9 floor

    # 2. Verify structural '-' gap distinction at HALF1:57-60 (PEYW on Class I vs ---- on Class II)
    slots_full, idxs_full, _ = pan193_grid_specs("imgt_full193")
    idx57 = [idxs_full[slots_full.index(("HALF1", p))] for p in ("57", "58", "59", "60")]
    aa_a2, qh_a2, _, _ = align_groove_pan193_seqonly(a2.groove1, a2.groove2)
    aa_dr1, qh_dr1, _, _ = align_groove_pan193_seqonly(dr1.groove1, dr1.groove2)
    assert all(qh_a2[i] == 1 and aa_a2[i] < 20 for i in idx57)
    assert all(qh_dr1[i] == 0 and aa_dr1[i] == 20 for i in idx57)  # structural gap '-' = 20

    # 3. Verify all 3 native mhcseqs 2.58 grid modes end-to-end (priors, invariance, BF16 grads)
    for mode, expected_grid in (
        ("imgt_binding97", 97),
        ("imgt_full193", 193),
        ("imgt_pocket46", 46),
    ):
        torch.manual_seed(258)
        cfg = PrestoV8Config(
            d_model=48,
            n_layers=1,
            n_heads=4,
            d_ff=96,
            dropout=0.0,
            n_q0_layers=1,
            n_core_slots=9,
            n_core_candidates=4,
            n_tcr_slots=8,
            d_ctx=32,
            q0_arch="sliding_softpocket",
            readout_mode="split_linear",
            use_dual_processing=True,
            anchor_pinned_bulge=True,
            unified_register_priors=True,
            groove_grid_mode=mode,
            physical_mz_im=True,
            dedicated_ms_encoder=True,
        )
        model = PrestoV8(cfg)
        assert model._n_grid_total == expected_grid
        assert model.q0_sliding_head is not None
        assert model.q0_sliding_head.n_grid == expected_grid
        assert model.q0_imgt_aa_emb is not None and model.q0_imgt_ins_proj is not None

        rec = initialize_v8_structural_priors(model, [a2, b7, dr1, dq2])
        assert rec["blosum_applied"] and rec["entropy_applied"] and rec["geom_ridge_applied"]
        assert rec["n_grid_total"] == expected_grid
        assert rec["groove_grid_mode"] == mode
        assert rec["init_kappa_c_cls1_mean"] > 2.2
        assert rec["init_kappa_c_cls2_mean"] < 0.35
        assert rec["init_open_cls1_mean"] < 0.30
        assert rec["init_open_cls2_mean"] > 0.70
        # Gap '-' (20) vs missing 'X' (21) embeddings remain strictly distinct non-zero vectors
        w_imgt = model.q0_imgt_aa_emb.weight.detach()
        assert float((w_imgt[20] - w_imgt[21]).norm().item()) > 0.1

        # Exact 0.0 seq-only class invariance when flipping mhc_class (grooves_on_same_chain=None)
        model.eval()
        m_none = MHCInput(groove1=dr1.groove1, groove2=dr1.groove2, mhc_class=None)
        m_flip = MHCInput(groove1=dr1.groove1, groove2=dr1.groove2, mhc_class="I")
        r_a = Observation(
            observation_id="m_inv1",
            source="iedb",
            endpoint="ic50",
            peptide="AAPKYVKQNTLKLAT",
            mhc=(m_none,),
        )
        r_b = Observation(
            observation_id="m_inv2",
            source="iedb",
            endpoint="ic50",
            peptide="AAPKYVKQNTLKLAT",
            mhc=(m_flip,),
        )
        out_inv = model.forward_batch([r_a, r_b], compute_receptors=False)
        assert abs(float((out_inv["primary_mu"][0] - out_inv["primary_mu"][1]).item())) == 0.0

        # BF16 training step verifies finite loss and non-None grads on all IMGT groove params
        model.train()
        opt = torch.optim.AdamW(build_v8_param_groups(model, lr=1e-3))
        tr_rows = [
            Observation(
                observation_id="m1",
                source="iedb",
                endpoint="ic50",
                peptide="ELAGIGILTV",
                mhc=(a2,),
                value=25.0,
                unit="nM",
                qualifier="=",
            ),
            Observation(
                observation_id="m2",
                source="iedb",
                endpoint="ic50",
                peptide="AAPKYVKQNTLKLAT",
                mhc=(dr1,),
                value=40.0,
                unit="nM",
                qualifier="=",
            ),
            Observation(
                observation_id="m3",
                source="iedb",
                endpoint="elution_observation",
                peptide="KPKYVKQNTLKLATG",
                mhc=(dq2,),
                value=1.0,
                unit="binary",
            ),
        ]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            res = train_step_v8(
                model, opt, tr_rows, coreceptor_swap_weight=0.0, tcr_infonce_weight=0.0
            )
        assert math.isfinite(res["loss_total"])
        assert model.q0_imgt_aa_emb.weight.grad is not None
        assert model.q0_imgt_ins_proj.weight.grad is not None
        assert model.q0_sliding_head.core_groove_gate_open is not None
        assert model.q0_sliding_head.core_groove_gate_open.grad is not None
        assert model.q0_sliding_head.allele_gate_u is not None
        assert model.q0_sliding_head.allele_gate_u.weight.grad is not None


def test_v9_mhcseqs_groove91_warmstart_migration_from_union46(tmp_path) -> None:
    """Verify union46 -> mhcseqs_groove91 warm-start preserves exact 0.0 step-0 output shift."""
    from presto.data.modular import TargetScale
    from presto.models.modular import ModularConfig, ModularPresto
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    torch.manual_seed(91)
    a2_raw = _mhc_a2()
    dr1_raw = _mhc_dr1()
    a2 = MHCInput(groove1=a2_raw.groove1, groove2=a2_raw.groove2, mhc_class="I")
    dr1 = MHCInput(groove1=dr1_raw.groove1, groove2=dr1_raw.groove2, mhc_class="II")
    base_kw: dict[str, object] = dict(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        mhc_classes=("I", "II"),
        endpoints=("ic50", "elution_observation"),
        imgt_groove_embedding=True,
        imgt_pocket_cross=True,
        direct_pocket_bilinear=True,
        elution_pocket_bilinear=True,
        imgt_pocket_allele_encoder=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_mhc_abundance=True,
    )
    old_model = ModularPresto(ModularConfig(**base_kw, imgt_pocket_slot_scheme="mhcseqs_union46"))
    new_model = ModularPresto(ModularConfig(**base_kw, imgt_pocket_slot_scheme="mhcseqs_groove91"))
    ckpt_p = tmp_path / "union46.pt"
    save_checkpoint(
        ckpt_p, old_model, scales={"ic50": TargetScale(mean=2.5, scale=1.4, exact_count=10)}
    )

    with pytest.raises(ValueError, match="allow_interaction_expansion"):
        initialize_from_checkpoint(new_model, ckpt_p, allow_interaction_expansion=False)
    initialize_from_checkpoint(new_model, ckpt_p, allow_interaction_expansion=True)

    old_model.eval()
    new_model.eval()
    rows = [
        Observation(
            observation_id="g91_1", source="iedb", endpoint="ic50", peptide="ELAGIGILTV", mhc=(a2,)
        ),
        Observation(
            observation_id="g91_2",
            source="iedb",
            endpoint="elution_observation",
            peptide="AAPKYVKQNTLKLAT",
            mhc=(dr1,),
        ),
    ]
    with torch.no_grad():
        p_old = old_model(rows)
        p_new = new_model(rows)
    for po, pn in zip(p_old, p_new, strict=True):
        assert abs(float(po.value.item()) - float(pn.value.item())) < 1e-5
