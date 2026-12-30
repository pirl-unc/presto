"""End-to-end gradient-flow & causal-isolation audit across all Presto V8/V9 outputs and inputs.

Verifies two invariants simultaneously for every major biological and assay output family:
  1. **Active gradient flow:** Every intended upstream input/latent submodule receives finite,
     strictly non-zero gradients (zero accidentally detached or dead pathways, across both
     ``forward_batch``, ``forward_collated``, and ``forward_shared_bank_decoys``).
  2. **Causal isolation boundaries:** Modules that must remain independent of an assay family
     (e.g., MHC-free MS physics & processing, isolated laboratory tryptic digestion vs endogenous
     cytosolic proteasome, and ``detach_q5_upstream=True`` isolating upstream binding/presentation
     from T-cell/NK recognition) receive strictly zero gradient.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest
import torch

from presto.data.modular import (
    Context,
    Exposure,
    MHCInput,
    Observation,
    QuantitativeDomain,
    TCellTrack,
)
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine
from presto.training.train_v8 import build_v8_optimizer, train_step_v8

_A2_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
)
_B51_G1 = (
    "GSHSMRYFYTAMSRPGRGEPRFITVGYVDDTQFVRFDSDATSPRMAPRAPWIEQEGPEYWDRETQISKTNTQTYRENLRTALRYYNQSEA"
)
_B51_G2 = (
    "GSHTWQTMYGCDLGPDGRLLRGHNQYAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAAREAEQLRAYLEGLCVEWLRRYLENGKETLQR"
)
_DR1_A = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_B = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGV"
    "GESFTVQRRV"
)
_TCR_A = (
    "KQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLC"
    "AVRPTSGGSYIPTFGRGTSLIVHP"
)
_TCR_B = (
    "GVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCA"
    "SSYVGNTGELFFGEGSRLTVL"
)


def _mhc_a2() -> MHCInput:
    return MHCInput(
        groove1=_A2_G1,
        groove2=_A2_G2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        mhc_class="I",
        species1="human",
        species2="human",
    )


def _mhc_b51() -> MHCInput:
    return MHCInput(
        groove1=_B51_G1,
        groove2=_B51_G2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        mhc_class="I",
        species1="human",
        species2="human",
    )


def _mhc_dr1() -> MHCInput:
    return MHCInput(
        groove1=_DR1_A,
        groove2=_DR1_B,
        stalk1="F" * 40,
        stalk2="G" * 40,
        mhc_class="II",
        species1="human",
        species2="human",
    )


def _build_full_v8(
    *,
    q0_arch: str = "sliding_softpocket_fixed",
    conformer_kernel_size: int = 0,
    use_mechanistic_erap_module: bool = True,
    separate_lab_digestion: bool = True,
    detach_q5_upstream: bool = True,
) -> PrestoV8:
    torch.manual_seed(101)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch=q0_arch,
        conformer_kernel_size=conformer_kernel_size,
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        use_dual_processing=True,
        distinct_binding_assay_heads=True,
        topology_gated_aff_offset=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=detach_q5_upstream,
        physical_mz_im=True,
        thermodynamic_half_life_anchor=True,
        openness_gated_pres_ctx=True,
        recog_supply_anchor=True,
        use_mechanistic_erap_module=use_mechanistic_erap_module,
        separate_lab_digestion=separate_lab_digestion,
    )
    return PrestoV8(cfg)


def _mod_grad_norm(mod: Any) -> float:
    if mod is None:
        return 0.0
    total = 0.0
    for p in mod.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            assert torch.isfinite(g).all(), f"Non-finite gradient detected in {type(mod).__name__}"
            total += float(g.pow(2).sum().item())
    return math.sqrt(total)


def _param_grad_norm(param: Any) -> float:
    if param is None or param.grad is None:
        return 0.0
    g = param.grad.detach().float()
    assert torch.isfinite(g).all(), "Non-finite parameter gradient detected"
    return float(g.norm().item())


def _run_loss_and_grads(
    model: PrestoV8,
    rows: list[Observation],
    *,
    collated: bool = True,
    compute_receptors: bool = True,
    output_key: str = "primary_mu",
) -> dict[str, float]:
    model.train()
    model.zero_grad(set_to_none=True)
    if collated:
        cb = collate_observations_to_v8_batch(
            rows, model, compute_receptors=compute_receptors, training=True
        )
        out = model.forward_collated(cb)
    else:
        out = model.forward_batch(rows, compute_receptors=compute_receptors)
    pred = out[output_key].float()
    # Non-symmetric target weights ensure bias-only cancelation cannot hide broken paths
    w = torch.linspace(0.5, 1.5, pred.numel(), device=pred.device, dtype=pred.dtype).view_as(pred)
    loss = ((pred - w) ** 2).mean()
    loss.backward()

    return {
        "encoder": _mod_grad_norm(model.encoder),
        "ms_backbone": _mod_grad_norm(model.ms_backbone),
        "ms_seq_encoder": _mod_grad_norm(model.ms_seq_encoder),
        "groove_surface": _mod_grad_norm(model.groove_surface_encoder)
        + _mod_grad_norm(model.q0_grid_slot_emb)
        + _mod_grad_norm(model.groove_cross_sa),
        "q0_sliding": _mod_grad_norm(model.q0_sliding_head),
        "direct_bilinear": _mod_grad_norm(getattr(model.q0_sliding_head, "direct_bilinear", None)),
        "pfr_rim": _mod_grad_norm(getattr(model.q0_sliding_head, "pfr_rim_attn", None)),
        "flank_conv": _mod_grad_norm(model.flank_conv),
        "proc_proj": _mod_grad_norm(model.proc_proj),
        "proc_proj_endo": _mod_grad_norm(model.proc_proj_endo),
        "dual_proc_gate": _mod_grad_norm(model.dual_proc_gate),
        "lab_digestion": _mod_grad_norm(model.lab_digestion_head),
        "erap_kinetics": _mod_grad_norm(model.erap_kinetics),
        "ctx_encoder": _mod_grad_norm(model.ctx_encoder),
        "pres_interact": _mod_grad_norm(model.pres_interact),
        "pres_ctx_mod": _mod_grad_norm(model.pres_ctx_mod),
        "pres_ctx_mod_open": _mod_grad_norm(model.pres_ctx_mod_open),
        "output_types": _mod_grad_norm(model.output_types),
        "readout": _mod_grad_norm(model.readout),
        "tcr_attn": _mod_grad_norm(model.tcr_attn),
        "recog_interact": _mod_grad_norm(model.recog_interact),
        "rec_pair_proj": _mod_grad_norm(model.rec_pair_proj),
        "q5_rim": _mod_grad_norm(model.q5_rim_encoder),
        "im_phys": _mod_grad_norm(model.im_phys_head),
        "hl_anchor": _param_grad_norm(model.hl_kd_slope_raw) + _param_grad_norm(model.hl_kd_center),
    }


@pytest.mark.parametrize("collated", [True, False])
def test_gradient_routing_matrix_across_all_assay_families(collated: bool) -> None:
    """Every assay family must train its exact causal subgraph and isolate non-causal branches."""
    model = _build_full_v8()
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()

    # 1. Binding Affinity (Class I + Class II IC50/Kd): trains encoder + groove + sliding + bilinear
    aff_rows = [
        Observation(
            observation_id="aff1",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=2.0,
        ),
        Observation(
            observation_id="aff2",
            source="iedb",
            split="train",
            endpoint="kd",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.5,
        ),
    ]
    g_aff = _run_loss_and_grads(model, aff_rows, collated=collated)
    for must_have in (
        "encoder",
        "groove_surface",
        "q0_sliding",
        "direct_bilinear",
        "pfr_rim",
        "readout",
    ):
        assert g_aff[must_have] > 0.0, f"Affinity missing grad on {must_have} (collated={collated})"
    for must_zero in (
        "ms_backbone",
        "proc_proj",
        "proc_proj_endo",
        "lab_digestion",
        "tcr_attn",
        "recog_interact",
    ):
        assert g_aff[must_zero] == 0.0, f"Affinity leaked grad to {must_zero} (collated={collated})"

    # 2. Complex Stability (half_life): trains binding + kinetic residual head, isolates MS & TCR
    st_rows = [
        Observation(
            observation_id="st1",
            source="iedb",
            split="train",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.8,
        ),
        Observation(
            observation_id="st2",
            source="iedb",
            split="train",
            endpoint="half_life",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=2.4,
        ),
    ]
    g_st = _run_loss_and_grads(model, st_rows, collated=collated)
    for must_have in ("encoder", "groove_surface", "q0_sliding", "hl_anchor", "readout"):
        assert g_st[must_have] > 0.0, f"Stability missing grad on {must_have}"
    for must_zero in ("ms_backbone", "lab_digestion", "tcr_attn", "recog_interact"):
        assert g_st[must_zero] == 0.0, f"Stability leaked grad to {must_zero}"

    # 3. Cytosolic Processing (proteasome_20s + flanks): strictly MHC-free!
    proc_cyt_rows = [
        Observation(
            observation_id="pc1",
            source="iedb",
            split="train",
            endpoint="digest_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            context=Context(enzyme="proteasome_20s", source_n="AAAAAK", source_c="RGGGGG"),
        ),
    ]
    g_pc = _run_loss_and_grads(model, proc_cyt_rows, collated=collated)
    for must_have in ("flank_conv", "proc_proj", "readout"):
        assert g_pc[must_have] > 0.0, f"Cytosolic proc missing grad on {must_have}"
    for must_zero in ("groove_surface", "q0_sliding", "ms_backbone", "lab_digestion", "tcr_attn"):
        assert g_pc[must_zero] == 0.0, f"Cytosolic proc leaked grad to {must_zero}"

    # 4. Endolysosomal Processing (cathepsin_s + flanks): trains endolysosomal branch, MHC-free!
    proc_endo_rows = [
        Observation(
            observation_id="pe1",
            source="iedb",
            split="train",
            endpoint="digest_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(),
            value=1.0,
            context=Context(enzyme="cathepsin_s", source_n="MMMAAD", source_c="KKRTTT"),
        ),
    ]
    g_pe = _run_loss_and_grads(model, proc_endo_rows, collated=collated)
    for must_have in ("flank_conv", "proc_proj_endo", "readout"):
        assert g_pe[must_have] > 0.0, f"Endolysosomal proc missing grad on {must_have}"
    for must_zero in ("groove_surface", "q0_sliding", "ms_backbone", "lab_digestion"):
        assert g_pe[must_zero] == 0.0, f"Endolysosomal proc leaked grad to {must_zero}"

    # 5. Laboratory Tryptic Bulk Proteomics: trains lab_digestion_head + ms_backbone!
    tryptic_rows = [
        Observation(
            observation_id="bk1",
            source="shapiro_2025",
            split="train",
            endpoint="bulk_observation",
            peptide="GILGFVFTLK",
            mhc=(),
            value=1.0,
            context=Context(
                enzyme="trypsin",
                source_n="AAAAAK",
                source_c="RGGGGG",
                ms_assay={"alkylation_state": "alkylated", "reduction_reagent": "tcep"},
            ),
            provenance={"digestion_enzyme": "trypsin"},
        ),
    ]
    g_tryp = _run_loss_and_grads(model, tryptic_rows, collated=collated)
    for must_have in ("lab_digestion", "ms_backbone", "output_types", "readout"):
        assert g_tryp[must_have] > 0.0, f"Tryptic bulk missing grad on {must_have}"
    for must_zero in ("proc_proj", "proc_proj_endo", "groove_surface", "q0_sliding", "tcr_attn"):
        assert g_tryp[must_zero] == 0.0, f"Tryptic bulk leaked grad to {must_zero}"

    # 6. MAPP Endogenous Proteasome Bulk: trains proc_proj + ms_backbone, NOT lab_digestion_head!
    mapp_rows = [
        Observation(
            observation_id="mapp1",
            source="wolf_levy_2018_mapp",
            split="train",
            endpoint="bulk_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            context=Context(
                source_n="AAAAAK",
                source_c="RGGGGG",
                ms_assay={"prep_protocol": "mapp_proteasome_ip"},
            ),
        ),
    ]
    g_mapp = _run_loss_and_grads(model, mapp_rows, collated=collated)
    for must_have in ("proc_proj", "flank_conv", "ms_backbone", "readout"):
        assert g_mapp[must_have] > 0.0, f"MAPP bulk missing grad on {must_have}"
    for must_zero in ("lab_digestion", "groove_surface", "q0_sliding"):
        assert g_mapp[must_zero] == 0.0, f"MAPP bulk leaked grad to {must_zero}"

    # 7. MS Physics (RT + IM): strictly trains dedicated ms_backbone + physics heads!
    phys_rows = [
        Observation(
            observation_id="rt1",
            source="proteometools",
            split="train",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            mhc=(),
            value=42.0,
            quantity_contract=QuantitativeDomain(
                quantity="retention_time",
                unit="irt",
                transform="identity",
                normalization="within_run_zscore",
                reference="run_median",
            ),
        ),
        Observation(
            observation_id="im1",
            source="proteometools",
            split="train",
            endpoint="ms_quantity:ion_mobility",
            peptide="PKYVKQNTLKLAT",
            mhc=(),
            value=1.05,
            provenance={"precursor_charge": 2},
            quantity_contract=QuantitativeDomain(
                quantity="ion_mobility",
                unit="inv_k0",
                transform="identity",
                normalization="physical",
                reference="ccs_calibration",
            ),
        ),
    ]
    g_phys = _run_loss_and_grads(model, phys_rows, collated=collated)
    for must_have in ("ms_backbone", "ms_seq_encoder", "im_phys", "readout"):
        assert g_phys[must_have] > 0.0, f"MS physics missing grad on {must_have}"
    for must_zero in ("encoder", "groove_surface", "q0_sliding", "proc_proj", "tcr_attn"):
        assert g_phys[must_zero] == 0.0, f"MS physics leaked grad to {must_zero}"

    # 8. Endogenous Elution (Class I + II + source expression + ERAP + MS chemistry):
    #    must train ALL 4 biological + MS stages simultaneously while isolating TCR & lab digestion!
    elut_rows = [
        Observation(
            observation_id="el1",
            source="sarkizova_2020",
            split="train",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            context=Context(
                cell_type="monoallelic_b_cell",
                delivery="endogenous",
                source_n="AAAAAK",
                source_c="RGGGGG",
                source_expression=45.0,
                source_expression_unit="tpm",
                source_localization="cytosolic",
                cytokines={"IFNG": Exposure(state="present", dose=10.0, unit="ng/mL")},
                ms_assay={
                    "alkylation_state": "alkylated",
                    "reduction_reagent": "tcep",
                    "alkylation_timing": "post_elution",
                    "acquisition_scheme": "dda",
                },
            ),
        ),
        Observation(
            observation_id="el2",
            source="abelin_2019",
            split="train",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            context=Context(
                cell_type="monoallelic_b_cell",
                delivery="endogenous",
                source_n="MMMAAD",
                source_c="KKRTTT",
                source_expression=12.0,
                source_expression_unit="tpm",
                source_localization="endosomal",
                ms_assay={"alkylation_state": "unalkylated", "reduction_reagent": "none"},
            ),
        ),
    ]
    g_el = _run_loss_and_grads(model, elut_rows, collated=collated)
    for must_have in (
        "encoder",
        "ms_backbone",
        "groove_surface",
        "q0_sliding",
        "direct_bilinear",
        "flank_conv",
        "proc_proj",
        "proc_proj_endo",
        "dual_proc_gate",
        "erap_kinetics",
        "ctx_encoder",
        "pres_interact",
        "pres_ctx_mod",
        "pres_ctx_mod_open",
        "output_types",
        "readout",
    ):
        assert g_el[must_have] > 0.0, f"Elution missing grad on {must_have} (collated={collated})"
    for must_zero in ("tcr_attn", "recog_interact", "lab_digestion"):
        assert g_el[must_zero] == 0.0, f"Elution leaked grad to {must_zero} (collated={collated})"

    # 9. Paired TCR & Endogenous T-cell Response with detach_q5_upstream=True:
    #    trains recognition modules and isolates binding/processing/presentation!
    tc_rows = [
        Observation(
            observation_id="tc1",
            source="vdjdb",
            split="train",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="tc2",
            source="iedb",
            split="train",
            endpoint="tcell_response",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
            context=Context(coreceptor="CD8"),
        ),
    ]
    g_tc = _run_loss_and_grads(model, tc_rows, collated=collated, compute_receptors=True)
    for must_have in ("tcr_attn", "recog_interact", "q5_rim", "readout"):
        assert g_tc[must_have] > 0.0, f"T-cell missing grad on {must_have}"
    for must_zero in (
        "direct_bilinear",
        "proc_proj",
        "pres_interact",
        "ms_backbone",
        "lab_digestion",
    ):
        assert g_tc[must_zero] == 0.0, f"T-cell breached detach_q5_upstream into {must_zero}"

    # 10. NK Receptor Library (pmhc_quantity:nk_NKG2A): trains nk_dock_head, isolates MS/lab!
    nk_rows = [
        Observation(
            observation_id="nk1",
            source="nk_lib",
            split="train",
            endpoint="pmhc_quantity:nk_NKG2A",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=2.0,
        ),
    ]
    g_nk = _run_loss_and_grads(model, nk_rows, collated=collated, compute_receptors=True)
    assert g_nk["rec_pair_proj"] > 0.0 and g_nk["recog_interact"] > 0.0, (
        "NK assay missing grad on receptor docking modules"
    )
    assert g_nk["ms_backbone"] == 0.0 and g_nk["lab_digestion"] == 0.0


@pytest.mark.parametrize("conformer_k", [0, 3, 5])
def test_full_multitask_shared_bank_step_all_active_modules_receive_finite_gradients(
    conformer_k: int,
) -> None:
    """Full Wave-J multitask + 50:1 Shared-Bank + Conformer step flows finite grads everywhere."""
    model = _build_full_v8(conformer_kernel_size=conformer_k)
    a2 = _mhc_a2()
    b51 = _mhc_b51()
    dr1 = _mhc_dr1()

    rows = [
        Observation(
            observation_id="e1",
            source="sarkizova_2020",
            split="train",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="monoallelic_b_cell",
                delivery="endogenous",
                source_n="AAAAAK",
                source_c="RGGGGG",
                source_expression=30.0,
                source_expression_unit="tpm",
                source_localization="cytosolic",
                ms_assay={"alkylation_state": "alkylated", "reduction_reagent": "tcep"},
            ),
            provenance={"elution_group": "g1"},
        ),
        Observation(
            observation_id="e2",
            source="abelin_2019",
            split="train",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="monoallelic_b_cell",
                delivery="endogenous",
                source_n="MMMAAD",
                source_c="KKRTTT",
                source_expression=8.0,
                source_expression_unit="tpm",
                source_localization="endosomal",
                ms_assay={"alkylation_state": "unalkylated", "reduction_reagent": "none"},
            ),
            provenance={"elution_group": "g2"},
        ),
        Observation(
            observation_id="a1",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="LPLKPYVKL",
            mhc=(b51,),
            value=50.0,
            unit="nM",
        ),
        Observation(
            observation_id="s1",
            source="iedb",
            split="train",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=120.0,
            unit="min",
        ),
        Observation(
            observation_id="bk1",
            source="shapiro_2025",
            split="train",
            endpoint="bulk_observation",
            peptide="GILGFVFTLK",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin", source_n="AAAAAK", source_c="RGGGGG"),
            provenance={"digestion_enzyme": "trypsin"},
        ),
        Observation(
            observation_id="tc1",
            source="vdjdb",
            split="train",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(a2,),
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8"),
        ),
        Observation(
            observation_id="nk1",
            source="nk_lib",
            split="train",
            endpoint="pmhc_quantity:nk_NKG2A",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=1.2,
            unit="au",
            quantity_contract=QuantitativeDomain(
                quantity="nk_binding",
                unit="au",
                transform="identity",
                normalization="within_study_rank",
                reference="study_median",
            ),
        ),
        Observation(
            observation_id="rt1",
            source="proteometools",
            split="train",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            mhc=(),
            value=35.0,
            unit="irt",
            quantity_contract=QuantitativeDomain(
                quantity="retention_time",
                unit="irt",
                transform="identity",
                normalization="within_run_zscore",
                reference="run_median",
            ),
        ),
        Observation(
            observation_id="im1",
            source="proteometools",
            split="train",
            endpoint="ms_quantity:ion_mobility",
            peptide="PKYVKQNTLKLAT",
            mhc=(),
            value=1.02,
            unit="inv_k0",
            provenance={"precursor_charge": 2},
            quantity_contract=QuantitativeDomain(
                quantity="ion_mobility",
                unit="inv_k0",
                transform="identity",
                normalization="physical",
                reference="ccs_calibration",
            ),
        ),
    ]
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id={
            "P1": "MAAAAAGILGFVFTLGGGGGSIINFEKLKKKKKNLVPMVATVRRRRRGLCTLVAMLTTTTTYLEPGPVTAQQQQQ",
            "P2": "MPKYVKQNTLKLATGGGGGALAKAAAAVLLLLLKLQCVDLHVSSSSSFLPSDFFPSVEEEEELMNPQRSTVWY",
        },
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    sb_eng = SharedBankNegativeEngine(otf=otf, k_neg=6, k_hard=0, bank_size_per_class=12)
    sb_batch = sb_eng.build_collated_bank(rows, model, random.Random(13), step=1, total_steps=10)
    assert sb_batch is not None

    # Capture gradient norms right before optimizer step
    captured_norms: dict[str, float] = {}
    opt = build_v8_optimizer(model, optimizer_type="adamw", lr=1e-3)
    orig_step = opt.step

    def _capture_step(*args: Any, **kwargs: Any) -> Any:
        captured_norms["encoder"] = _mod_grad_norm(model.encoder)
        captured_norms["ms_backbone"] = _mod_grad_norm(model.ms_backbone)
        captured_norms["groove_surface"] = (
            _mod_grad_norm(model.groove_surface_encoder)
            + _mod_grad_norm(model.q0_grid_slot_emb)
            + _mod_grad_norm(model.groove_cross_sa)
        )
        captured_norms["q0_sliding"] = _mod_grad_norm(model.q0_sliding_head)
        captured_norms["direct_bilinear"] = _mod_grad_norm(
            getattr(model.q0_sliding_head, "direct_bilinear", None)
        )
        captured_norms["flank_conv"] = _mod_grad_norm(model.flank_conv)
        captured_norms["proc_proj"] = _mod_grad_norm(model.proc_proj)
        captured_norms["proc_proj_endo"] = _mod_grad_norm(model.proc_proj_endo)
        captured_norms["lab_digestion"] = _mod_grad_norm(model.lab_digestion_head)
        captured_norms["erap_kinetics"] = _mod_grad_norm(model.erap_kinetics)
        captured_norms["ctx_encoder"] = _mod_grad_norm(model.ctx_encoder)
        captured_norms["pres_interact"] = _mod_grad_norm(model.pres_interact)
        captured_norms["tcr_attn"] = _mod_grad_norm(model.tcr_attn)
        captured_norms["recog_interact"] = _mod_grad_norm(model.recog_interact)
        captured_norms["rec_pair_proj"] = _mod_grad_norm(model.rec_pair_proj)
        captured_norms["ms_seq_encoder"] = _mod_grad_norm(model.ms_seq_encoder)
        captured_norms["im_phys"] = _mod_grad_norm(model.im_phys_head)
        captured_norms["hl_anchor"] = _param_grad_norm(model.hl_kd_slope_raw) + _param_grad_norm(
            model.hl_kd_center
        )
        if conformer_k > 0:
            conv_mods = [m for m in model.encoder.modules() if isinstance(m, torch.nn.Conv1d)]
            assert len(conv_mods) > 0, "Expected Conformer depthwise Conv1d layers in encoder"
            captured_norms["conformer_conv"] = sum(_mod_grad_norm(m) for m in conv_mods)
        # Check concrete leaf input projections & v16 cysteine/expression/flank/bilinear embeddings
        captured_norms["source_expr"] = _mod_grad_norm(model.ctx_encoder.expr_proj)
        captured_norms["cell_type_emb"] = _mod_grad_norm(model.ctx_encoder.cell_emb)
        captured_norms["source_loc_emb"] = _mod_grad_norm(model.ctx_encoder.loc_emb)
        captured_norms["flank_aa_emb"] = _mod_grad_norm(model.flank_aa_emb)
        captured_norms["pep_embedding"] = _param_grad_norm(model.encoder.embedding.weight)
        assert model.ms_backbone is not None
        captured_norms["ms_pep_embedding"] = _param_grad_norm(model.ms_backbone.embedding.weight)
        assert (
            model.q0_sliding_head is not None and model.q0_sliding_head.direct_bilinear is not None
        )
        captured_norms["bilinear_pep_emb"] = _mod_grad_norm(
            model.q0_sliding_head.direct_bilinear.pep_emb
        )
        captured_norms["bilinear_mhc_emb"] = _mod_grad_norm(
            model.q0_sliding_head.direct_bilinear.mhc_emb
        )
        captured_norms["ms_alk_alkylated"] = _param_grad_norm(
            model.output_types.ms_axis_emb["alkylation_state__alkylated"]
        )
        captured_norms["ms_alk_unalkylated"] = _param_grad_norm(
            model.output_types.ms_axis_emb["alkylation_state__unalkylated"]
        )
        captured_norms["ms_red_tcep"] = _param_grad_norm(
            model.output_types.ms_axis_emb["reduction_reagent__tcep"]
        )
        captured_norms["ms_red_none"] = _param_grad_norm(
            model.output_types.ms_axis_emb["reduction_reagent__none"]
        )
        return orig_step(*args, **kwargs)

    opt.step = _capture_step  # type: ignore[method-assign]
    # Run 2 steps so even zero-at-WT residual heads (ctx modulators, dual_proc_gate, assay offsets)
    # wake up on step 1 and flow full finite gradients into all upstream encoders by step 2!
    for _step in range(2):
        captured_norms.clear()
        metrics = train_step_v8(
            model,
            opt,
            rows,
            shared_bank_batch=sb_batch,
            shared_bank_engine=sb_eng,
            ms_physics_direct_weight=0.25,
        )
        assert math.isfinite(metrics["loss_total"])
        assert math.isfinite(metrics["gnorm"]) and metrics["gnorm"] > 0.0
    for mod_name, gn in captured_norms.items():
        assert math.isfinite(gn) and gn > 0.0, (
            f"Dead or non-finite gradient on {mod_name} (conformer_k={conformer_k}): {gn}"
        )


def test_streamlined_groove_surface_and_sliding_gradient_flow() -> None:
    """Verify full gradient flow on groove_surface_encoder and sliding_softpocket_fixed."""
    a2 = _mhc_a2()
    dr1 = _mhc_dr1()
    rows = [
        Observation(
            observation_id="p1",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(a2,),
            value=20.0,
            unit="nM",
        ),
        Observation(
            observation_id="p2",
            source="iedb",
            split="train",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=80.0,
            unit="nM",
        ),
    ]
    for arch in ("sliding_softpocket", "sliding_softpocket_fixed"):
        torch.manual_seed(77)
        cfg = PrestoV8Config(
            d_model=64,
            n_layers=1,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            q0_arch=arch,
            groove_grid_mode="imgt_groove87",
            use_streamlined_groove_surface=True,
            direct_pocket_bilinear=True,
            direct_bilinear_rank=8,
        )
        m = PrestoV8(cfg)
        m.train()
        cb = collate_observations_to_v8_batch(rows, m, compute_receptors=False, training=True)
        out = m.forward_collated(cb)
        loss = ((out["primary_mu"].float() - torch.tensor([1.3, 1.9])) ** 2).mean()
        loss.backward()
        assert _mod_grad_norm(m.encoder) > 0.0, f"{arch}: encoder dead"
        assert _mod_grad_norm(m.groove_surface_encoder) > 0.0, f"{arch}: groove_surface dead"
        assert _mod_grad_norm(m.q0_sliding_head) > 0.0, "sliding head dead"


def test_frontrunner_m1a_m3b_m2b_and_waved_full_output_to_input_gradient_flow() -> None:
    """Verify every modern frontrunner module (M1a/M3b/M2b_bag/P3/P4/Wave D/Thermal) gets
    strictly finite non-zero gradients from outputs all the way back to inputs AND preserves
    causal isolation (Stage-4 temperature isolation, D_B3 flyability detach, Q5 detach).
    """
    from presto.data.assay_measurement import AssayMethod

    a2 = MHCInput(
        groove1=_A2_G1,
        groove2=_A2_G2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        mhc_class="I",
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )
    b51 = MHCInput(
        groove1=_B51_G1,
        groove2=_B51_G2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        mhc_class="I",
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )
    dr1 = MHCInput(
        groove1=_DR1_A,
        groove2=_DR1_B,
        stalk1="F" * 40,
        stalk2="G" * 40,
        mhc_class="II",
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )
    qd = lambda q, u: QuantitativeDomain(  # noqa: E731
        quantity=q,
        unit=u,
        transform="identity",
        normalization="within_run_zscore",
        reference="run_median",
    )
    rows = [
        Observation(
            "elut1_p",
            "s1",
            "elution_observation",
            "GILGFVFTL",
            (a2, b51),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="pbmc_leukocyte",
                source_n="AAAA",
                source_c="CCCC",
                source_localization="cytosolic",
                source_expression=50.0,
                interventions={"knockout:TAP1": Exposure("present")},
                cytokines={"IFNG": Exposure("present")},
                ms_assay={"acquisition_scheme": "dda", "alkylation": "iodoacetamide"},
                preparation={"temp_c": 58.0},
            ),
            provenance={"source_junctions": [("AAAA", "CCCC"), ("GGGG", "TTTT")]},
        ),
        Observation(
            "elut1_n",
            "s1",
            "elution_observation",
            "QQQQQQQQQ",
            (a2, b51),
            value=0.0,
            unit="binary",
            context=Context(cell_type="pbmc_leukocyte", source_n="AAAA", source_c="CCCC"),
        ),
        Observation(
            "elut2_p",
            "s2",
            "elution_observation",
            "AAAPKYVKQNTLKLATAA",
            (dr1,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="b_lcl",
                source_n="GGGG",
                source_c="TTTT",
                source_localization="endosomal",
                source_expression=10.0,
                interventions={"knockout:HLA-DM": Exposure("present")},
            ),
            provenance={"source_junctions": [("GGGG", "TTTT"), ("CCCC", "AAAA")]},
        ),
        Observation(
            "elut2_n",
            "s2",
            "elution_observation",
            "DDDDDDDDDDDDDDD",
            (dr1,),
            value=0.0,
            unit="binary",
            context=Context(cell_type="b_lcl"),
        ),
        Observation(
            "ic50_1",
            "s3",
            "ic50",
            "GILGFVFTL",
            (a2,),
            value=12.0,
            unit="nM",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="radioactivity"
            ),
            context=Context(preparation={"temp_c": 25.0, "ph": 7.0}),
        ),
        Observation(
            "ic50_2f",
            "s3",
            "ic50",
            "PKYVKQNTLKLAT",
            (dr1,),
            value=85.0,
            unit="nM",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="fluorescence"
            ),
        ),
        Observation(
            "hl_1",
            "s4",
            "half_life",
            "GILGFVFTL",
            (a2,),
            value=120.0,
            unit="min",
            assay_method=AssayMethod(detector="radioactivity"),
        ),
        Observation("td50_1", "s4", "td50", "GILGFVFTL", (a2,), value=62.0, unit="C"),
        Observation(
            "clv_n",
            "s5",
            "digest_observation",
            "GILGFVFTL",
            (),
            value=1.0,
            unit="binary",
            context=Context(enzyme="erap1", source_n="AAAA", source_c="CCCC"),
            provenance={"cut_boundary": "n_term"},
        ),
        Observation(
            "clv_c",
            "s5",
            "digest_observation",
            "GILGFVFTL",
            (),
            value=1.0,
            unit="binary",
            context=Context(enzyme="proteasome_20s", source_n="AAAA", source_c="CCCC"),
            provenance={"cut_boundary": "c_term"},
        ),
        Observation(
            "clv_endo",
            "s5",
            "digest_observation",
            "PKYVKQNTLKLAT",
            (),
            value=1.0,
            unit="binary",
            context=Context(enzyme="cathepsin_s", source_n="AAAA", source_c="CCCC"),
        ),
        Observation(
            "bulk_1",
            "s6",
            "bulk_observation",
            "GILGFVFTL",
            (),
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin", source_n="AAAK", source_c="CCCC"),
        ),
        Observation(
            "rt_1",
            "s7",
            "ms_quantity:retention_time",
            "GILGFVFTL",
            (),
            value=45.0,
            unit="irt",
            quantity_contract=qd("retention_time", "irt"),
            context=Context(preparation={"temp_c": 50.0}),
        ),
        Observation(
            "im_1",
            "s7",
            "ms_quantity:ion_mobility",
            "GILGFVFTL",
            (),
            value=0.95,
            unit="inv_k0",
            quantity_contract=qd("ion_mobility", "inv_k0"),
            provenance={"precursor_charge": 2},
        ),
        Observation(
            "elut_dia",
            "s8",
            "elution_quantity:intensity",
            "GILGFVFTL",
            (a2,),
            value=10.5,
            unit="au",
            quantity_contract=qd("intensity", "au"),
            context=Context(ms_assay={"acquisition_scheme": "dia"}, preparation={"temp_c": 60.0}),
            provenance={"run_group_id": "dia_grp_1"},
        ),
        Observation(
            "elut_dia2",
            "s8",
            "elution_quantity:intensity",
            "QQQQQQQQQ",
            (a2,),
            value=3.2,
            unit="au",
            quantity_contract=qd("intensity", "au"),
            context=Context(ms_assay={"acquisition_scheme": "dia"}, preparation={"temp_c": 60.0}),
            provenance={"run_group_id": "dia_grp_1"},
        ),
        Observation(
            "nk_1",
            "s9",
            "pmhc_quantity:nk_klrc1_klrd1",
            "GILGFVFTL",
            (a2,),
            value=0.9,
            unit="au",
            quantity_contract=qd("nk_binding", "au"),
            provenance={"run_group_id": "nk_grp_1"},
        ),
        Observation(
            "nk_2",
            "s9",
            "pmhc_quantity:nk_klrc1_klrd1",
            "QQQQQQQQQ",
            (a2,),
            value=0.1,
            unit="au",
            quantity_contract=qd("nk_binding", "au"),
            provenance={"run_group_id": "nk_grp_1"},
        ),
        Observation(
            "tc_1",
            "s10",
            "tcell_response",
            "GILGFVFTL",
            (a2,),
            value=1.0,
            unit="binary",
            tcell_track=TCellTrack("cytotoxicity", "cytotoxicity", "chromium"),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            "tc_2",
            "s10",
            "tcell_response",
            "PKYVKQNTLKLAT",
            (dr1,),
            value=0.0,
            unit="binary",
            tcell_track=TCellTrack("pmhc_multimer", "multimer", "multimer"),
            context=Context(delivery="preformed_pmhc"),
        ),
        Observation(
            "tcr_1",
            "s11",
            "tcr_binding",
            "GILGFVFTL",
            (a2,),
            value=1.0,
            unit="binary",
            tcr_a=_TCR_A,
            tcr_b=_TCR_B,
            context=Context(delivery="preformed_pmhc"),
        ),
    ]

    torch.manual_seed(19)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="binding_groove",
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        use_dual_processing=True,
        distinct_binding_assay_heads=True,
        topology_gated_aff_offset=True,
        dedicated_ms_encoder=False,
        ms_encoder_mode="shared_rope_adapter_detach_fly",
        detach_q5_upstream=True,
        physical_mz_im=True,
        register_free_energy_mode="occupancy_weighted_pocket_energy",
        readout_mode="split_linear",
        thermodynamic_half_life_anchor=True,
        thermodynamic_thermal_anchor=True,
        openness_gated_pres_ctx=True,
        recog_supply_anchor=True,
        separate_lab_digestion=True,
        use_ms_biophys_protocol=True,
        presentation_binding_model="langmuir_occupancy",
        separate_nk_head=True,
        sequence_pos_encoding="rope",
        discrete_terminus_mode="class1_and_ms",
        groove_3d_contact_bias=True,
        groove_cross_layers=2,
        use_qk_norm=True,
        use_rmsnorm=True,
        conformer_kernel_size=3,
        tcr_pep_surface_mode="core_rel_surface_physchem",
        pfr_pos_mode="exp_decay_hbond",
        register_preserving_presentation=True,
        core_relative_recognition=True,
        bag_agg_mode="bag_locus_logsumexp",
        use_mechanistic_erap_module=True,
    )
    model = PrestoV8(cfg)
    opt = build_v8_optimizer(model, optimizer_type="adamw", lr=1e-2)
    # Two steps so zero-init residual gates (e.g. reg_pres_out, PFR fuse, locus prior) wake up
    for _ in range(2):
        m_step = train_step_v8(model, opt, rows, use_bf16=False, micro_batch_max_rows=64)
        assert math.isfinite(m_step["loss_total"])

    must_have_modules = {
        "encoder": model.encoder,
        "q0_sliding_head": model.q0_sliding_head,
        "pfr_rim_attn (M3b)": model.q0_sliding_head.pfr_rim_attn,
        "groove_cross_blocks (D_C1b)": model.groove_cross_blocks,
        "groove_topology_emb": model.groove_topology_emb,
        "ctx_encoder.loc_emb": model.ctx_encoder.loc_emb,
        "ctx_encoder.cell_emb": model.ctx_encoder.cell_emb,
        "ctx_encoder.expr_proj": model.ctx_encoder.expr_proj,
        "proc_n_boundary_proj": model.proc_n_boundary_proj,
        "proc_c_boundary_proj": model.proc_c_boundary_proj,
        "proc_n_disc_proj (D_A2)": model.proc_n_disc_proj,
        "proc_c_disc_proj (D_A2)": model.proc_c_disc_proj,
        "reg_pres_base (P3)": model.reg_pres_base,
        "reg_pres_ctx_mod (P3)": model.reg_pres_ctx_mod,
        "allele_locus_expr_prior (M2b_bag)": model.allele_locus_expr_prior,
        "ms_adapter (D_B3)": model.ms_adapter,
        "im_phys_head": model.im_phys_head,
        "lab_digestion_head": model.lab_digestion_head,
        "erap_kinetics": model.erap_kinetics,
        "nk_pep_attn": model.nk_pep_attn,
        "nk_pep_proj": model.nk_pep_proj,
        "tcr_pep_attn (P4)": model.tcr_pep_attn,
        "tcr_pep_proj (P4)": model.tcr_pep_proj,
        "tcr_core_surf_proj (D_D2)": model.tcr_core_surf_proj,
        "q5_rim_encoder": model.q5_rim_encoder,
        "recog_interact": model.recog_interact,
        "tcr_attn": model.tcr_attn,
    }
    for label, mod in must_have_modules.items():
        gn = _mod_grad_norm(mod)
        assert gn > 0.0, f"Frontrunner module {label} received zero gradient after 2 steps!"
    for label, par in (
        ("td50_hl_slope_raw", model.td50_hl_slope_raw),
        ("thermal_melt_tau_raw", model.thermal_melt_tau_raw),
        ("nk_binding_out_emb", model.nk_binding_out_emb),
    ):
        assert _param_grad_norm(par) > 0.0, f"Frontrunner scalar {label} received zero gradient!"

    # Verify causal isolation: D_B3 flyability loss alone MUST NOT send grad into shared RoPE stem,
    # whereas RT/IM physics loss MUST send grad into the shared RoPE stem!
    model.zero_grad()
    fb_fly = model.forward_batch([rows[11]], compute_receptors=False)  # bulk trypsin -> flyability
    fb_fly["ms_det_mu"].pow(2).sum().backward()
    assert _mod_grad_norm(model.encoder) == 0.0, "D_B3 flyability leaked into shared RoPE encoder!"
    assert _mod_grad_norm(model.ms_adapter) > 0.0, "D_B3 ms_adapter missing flyability grad!"

    model.zero_grad()
    fb_rt = model.forward_batch([rows[12]], compute_receptors=False)  # retention_time -> stem
    fb_rt["primary_mu"].pow(2).sum().backward()
    assert _mod_grad_norm(model.encoder) > 0.0, "D_B3 RT physics failed to reach shared RoPE stem!"

    # Verify causal isolation: Stage-5 T-cell & NK loss MUST NOT leak upstream into Stage 0/1!
    model.zero_grad()
    fb_q5 = model.forward_batch([rows[16], rows[17], rows[18], rows[20]], compute_receptors=True)
    fb_q5["primary_mu"].pow(2).sum().backward()
    assert _mod_grad_norm(model.q0_sliding_head) == 0.0, "Q5 leaked into q0_sliding_head!"
    assert _mod_grad_norm(model.nk_pep_attn) > 0.0 and _mod_grad_norm(model.tcr_pep_attn) > 0.0
