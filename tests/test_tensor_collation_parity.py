"""Strict output & gradient parity tests for ``CollatedV8Batch`` + ``forward_collated``."""

from __future__ import annotations

import copy

import torch

from presto.data.modular import (
    AssayMethod,
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    SourceJunction,
    TCellTrack,
)
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import train_step_v8


def _mhc_i_a0201() -> MHCInput:
    return MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT",
        stalk1="DAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWE",
        stalk2="IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM",
        mhc_class="I",
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_i_b0702() -> MHCInput:
    return MHCInput(
        groove1="GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA",
        groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLERA",
        mhc_class="I",
        grooves_on_same_chain=True,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _mhc_ii_drb1() -> MHCInput:
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        mhc_class="II",
        grooves_on_same_chain=False,
        species1="Homo sapiens",
        species2="Homo sapiens",
    )


def _build_all_endpoint_batch() -> list[Observation]:
    """Build a diverse batch exercising all active endpoints, perturbations, and modalities."""
    m_a02 = _mhc_i_a0201()
    m_b07 = _mhc_i_b0702()
    m_drb = _mhc_ii_drb1()
    tcra = (
        "AQKVTQAQTEISVVEKEDVTLDCVYETRDTTYYLFWYKQPPSGELVFLIRRNSFDEQNEIS"
        "GRYSWNFQKSTSSFNFTITASQVVDSAVYFCALSEARGGSYIPTFGRGTSLIVHP"
    )
    tcrb = (
        "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVP"
        "NGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASSIRSSYEQYFGPGTRLTVT"
    )

    return [
        # 1. Polyallelic Class I elution (endogenous + flanks + expression + MS assay)
        Observation(
            observation_id="el1",
            source="test_elut",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(m_a02, m_b07),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="MKKLLAA",
                source_c="GGRRKK",
                cell_type="melanoma",
                source_localization="cytosol",
                source_expression=45.0,
                source_expression_unit="tpm",
                ms_assay={
                    "acquisition_scheme": "dda",
                    "alkylation_state": "alkylated",
                    "prep_protocol": "acid_elution_ip",
                },
            ),
        ),
        # 2. Monoallelic Class II elution + perturbation (HLA-DM lost) + multi-junction flanks
        Observation(
            observation_id="el2",
            source="test_elut",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_drb,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                candidate_junctions=(
                    SourceJunction(
                        source_n="AAAK", source_c="GGGL", n_terminus=False, c_terminus=False
                    ),
                    SourceJunction(source_n="MMMV", source_c="", n_terminus=True, c_terminus=True),
                ),
                components={"HLA-DM": Component("lost")},
                cytokines={
                    "IFNG": Exposure("present", dose=100.0, unit="U/mL", duration_hours=24.0)
                },
                interventions={"knockout:ERAP1": ContextAssertion("present")},
                ms_assay={"acquisition_scheme": "dia", "prep_protocol": "acid_elution_ip"},
            ),
        ),
        # 3. Exogenous elution (RPLD)
        Observation(
            observation_id="el3",
            source="test_elut",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(m_a02,),
            value=0.0,
            unit="binary",
            qualifier="=",
            context=Context(delivery="peptide"),
        ),
        # 4. Quantitative elution intensity (DIA)
        Observation(
            observation_id="eq1",
            source="test_qms",
            endpoint="elution_quantity:intensity",
            peptide="SIINFEKL",
            mhc=(m_a02,),
            value=5.2,
            unit="log10_intensity",
            qualifier="=",
            context=Context(ms_assay={"acquisition_scheme": "dia"}),
            provenance={"run_group_id": "run1"},
        ),
        # 5. Surface cellular quantity
        Observation(
            observation_id="cq1",
            source="test_cq",
            endpoint="cellular_quantity:copies",
            peptide="ELAGIGILTV",
            mhc=(m_a02,),
            value=2.1,
            unit="log10_copies",
            qualifier="=",
        ),
        # 6. Quantitative affinity IC50 + AssayMethod + continuous temp/pH
        Observation(
            observation_id="af1",
            source="test_aff",
            endpoint="ic50",
            peptide="YLQPRTFLL",
            mhc=(m_a02,),
            value=12.5,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod(
                detector="fluorescence",
                mechanism="competitive",
                preparation="purified",
            ),
            context=Context(
                delivery="peptide",
                preparation={"temperature_c": 37.0, "ph": 7.4},
                preparation_units={"temperature_c": "C", "ph": "pH"},
            ),
        ),
        # 7. Stability half_life + Tm
        Observation(
            observation_id="st1",
            source="test_stab",
            endpoint="half_life",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            value=180.0,
            unit="min",
            qualifier="=",
            context=Context(delivery="peptide"),
        ),
        Observation(
            observation_id="st2",
            source="test_stab",
            endpoint="tm",
            peptide="LLFGYPVYV",
            mhc=(m_a02,),
            value=61.5,
            unit="C",
            qualifier="=",
            context=Context(delivery="peptide"),
        ),
        # 8. Direct cytosolic & endolysosomal processing + TAP
        Observation(
            observation_id="pr1",
            source="test_proc",
            endpoint="proteasome_observation",
            peptide="SIINFEKL",
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(source_n="LEQL", source_c="TEWT", enzyme="c20s"),
        ),
        Observation(
            observation_id="pr2",
            source="test_proc",
            endpoint="digest_observation",
            peptide="PKYVKQNTLKLAT",
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="VVVK",
                source_c="AAAR",
                enzyme="ctss",
                preparation={"ph": 5.5, "incubation_time_min": 60.0},
                preparation_units={"ph": "pH", "incubation_time_min": "min"},
            ),
        ),
        Observation(
            observation_id="pr3",
            source="test_proc",
            endpoint="tap_ic50",
            peptide="RRYQKSTEL",
            value=250.0,
            unit="nM",
            qualifier="=",
            context=Context(enzyme="tap"),
        ),
        # 9. Lab enzymatic digestion bulk_observation (trypsin & chymotrypsin)
        Observation(
            observation_id="bk1",
            source="test_bulk",
            endpoint="bulk_observation",
            peptide="SIINFEKLK",
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="AAAK",
                source_c="GAAA",
                enzyme="trypsin",
                ms_assay={"prep_protocol": "enzymatic_digest"},
            ),
        ),
        Observation(
            observation_id="bk2",
            source="test_bulk",
            endpoint="bulk_observation",
            peptide="YLQPRTFLLF",
            value=0.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="VVVF",
                source_c="LGGG",
                enzyme="chymotrypsin",
                ms_assay={"prep_protocol": "enzymatic_digest"},
            ),
        ),
        # 10. Endogenous MAPP proteasome IP & untyped Class II MS
        Observation(
            observation_id="mp1",
            source="test_mapp",
            endpoint="elution_processing_observation",
            peptide="GLCTLVAML",
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="RRAA",
                source_c="VVLL",
                enzyme="proteasome",
                ms_assay={"prep_protocol": "mapp_proteasome_ip"},
            ),
        ),
        Observation(
            observation_id="ut2",
            source="test_untyped",
            endpoint="untyped_mhc_ms_observation",
            peptide="AAYSDQATPLLLSPR",
            value=1.0,
            unit="binary",
            qualifier="=",
            provenance={"processing_mhc_class": "II"},
        ),
        # 11. Synthetic MS1, RT, and TIMS IM
        Observation(
            observation_id="ms1",
            source="test_ms",
            endpoint="ms_response",
            peptide="FLPSDFFPSV",
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(ms_assay={"prep_protocol": "synthetic_assay"}),
        ),
        Observation(
            observation_id="rt1",
            source="test_rt",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            value=48.2,
            unit="min",
            qualifier="=",
            provenance={"run_group_id": "rt_r1"},
        ),
        Observation(
            observation_id="im1",
            source="test_im",
            endpoint="ms_quantity:ion_mobility",
            peptide="NLVPMVATV",
            value=0.94,
            unit="1/K0",
            qualifier="=",
            provenance={"run_group_id": "im_r1", "precursor_charge": 2},
        ),
        # 12. Yeast display & NK receptor binding
        Observation(
            observation_id="yd1",
            source="test_yeast",
            endpoint="pmhc_quantity:yeast_display",
            peptide="PKYVKQNTLKLAT",
            mhc=(m_drb,),
            value=1.8,
            unit="enrichment",
            qualifier="=",
            context=Context(delivery="peptide"),
        ),
        Observation(
            observation_id="nk1",
            source="test_nk",
            endpoint="pmhc_quantity:nk_klrc1_klrd1",
            peptide="VMAPRTLVL",
            mhc=(m_a02,),
            value=2.4,
            unit="mfi",
            qualifier="=",
            context=Context(delivery="peptide"),
        ),
        # 13. Exogenous paired TCR binding + endogenous CD8 T-cell response
        Observation(
            observation_id="tc1",
            source="test_tcr",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(m_a02,),
            tcr_a=tcra,
            tcr_b=tcrb,
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(delivery="peptide", coreceptor="CD8"),
            tcell_track=TCellTrack(family="pmhc_multimer", response="binding", method="tetramer"),
        ),
        Observation(
            observation_id="tc2",
            source="test_tcell",
            endpoint="tcell_response",
            peptide="SIINFEKL",
            mhc=(m_a02,),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                delivery="endogenous",
                coreceptor="CD8",
                culture_protocol="ex_vivo",
            ),
            tcell_track=TCellTrack(
                family="soluble_factor_release", response="ifng", method="elispot"
            ),
        ),
    ]


def _make_parity_model() -> PrestoV8:
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        charge_dropout_p=0.0,
        groove_topology_dropout_p=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_groove87",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=True,
        detach_q5_upstream=True,
        distinct_binding_assay_heads=True,
        use_dual_processing=True,
        q5_tcr_kir_rim=True,
        direct_pocket_bilinear=True,
        physical_mz_im=True,
        topology_split_presentation=True,
        openness_gated_pres_ctx=True,
        thermodynamic_half_life_anchor=True,
        recog_supply_anchor=True,
        recog_peptide_tcr_surface=True,
        use_mechanistic_erap_module=True,
        separate_lab_digestion=True,
        enable_identity_heads=False,
    )
    return PrestoV8(cfg)


def test_forward_collated_exact_output_and_gradient_parity_all_22_endpoints() -> None:
    """Assert max |forward_collated - forward_batch| < 1e-5 on all outputs AND gradients."""
    torch.manual_seed(123)
    model = _make_parity_model()
    rows = _build_all_endpoint_batch()

    # 1. Full forward output & parameter-gradient parity (dropout=0.0 -> deterministic!)
    model.train()
    # The ERAP missing-flank baseline changes during every training forward.
    # Compare the two paths at the same step, including their updated buffers.
    collated_model = copy.deepcopy(model)
    coll = collate_observations_to_v8_batch(
        rows, collated_model, compute_receptors=True, training=True
    )

    model.zero_grad(set_to_none=True)
    out_ref = model.forward_batch(rows, compute_receptors=True)
    loss_ref = (
        out_ref["primary_mu"].pow(2).mean()
        + 0.25 * out_ref["primary_log_var"].pow(2).mean()
        + 0.1 * out_ref["row_pres_mu"].pow(2).mean()
        + 0.1 * out_ref["row_obs_mu"].pow(2).mean()
    )
    loss_ref.backward()
    grads_ref = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    collated_model.zero_grad(set_to_none=True)
    out_col = collated_model.forward_collated(coll)
    buffers = dict(collated_model.named_buffers())
    for name, ref in model.named_buffers():
        torch.testing.assert_close(buffers[name], ref, atol=1e-5, rtol=0)

    loss_col = (
        out_col["primary_mu"].pow(2).mean()
        + 0.25 * out_col["primary_log_var"].pow(2).mean()
        + 0.1 * out_col["row_pres_mu"].pow(2).mean()
        + 0.1 * out_col["row_obs_mu"].pow(2).mean()
    )
    loss_col.backward()
    grads_col = {
        name: p.grad.detach().clone()
        for name, p in collated_model.named_parameters()
        if p.grad is not None
    }

    for k in ("primary_mu", "primary_log_var", "row_pres_mu", "row_obs_mu"):
        max_err = float((out_ref[k] - out_col[k]).abs().max().item())
        assert max_err < 1e-5, f"{k} mismatch: max_err={max_err}"

    assert set(grads_ref.keys()) == set(grads_col.keys())
    for pname, g_ref in grads_ref.items():
        max_g_err = float((g_ref - grads_col[pname]).abs().max().item())
        assert max_g_err < 1e-5, f"grad mismatch on {pname}: max_err={max_g_err}"

    # 2. surface_only=True parity (hard-decoy scoring path)
    model.eval()
    coll_sf = collate_observations_to_v8_batch(
        rows, model, compute_receptors=False, surface_only=True, training=False
    )
    with torch.no_grad():
        sf_ref = model.forward_batch(rows, compute_receptors=False, surface_only=True)
        sf_col = model.forward_collated(coll_sf)
    assert float((sf_ref["row_pres_mu"] - sf_col["row_pres_mu"]).abs().max().item()) < 1e-5


def test_train_step_v8_collated_matches_uncollated_step() -> None:
    """Verify full train_step_v8 with collated_batch matches uncollated step weights (<1e-5)."""
    torch.manual_seed(99)
    m_ref = _make_parity_model()
    m_col = _make_parity_model()
    m_col.load_state_dict(m_ref.state_dict())

    rows = _build_all_endpoint_batch()
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
    opt_col = torch.optim.AdamW(m_col.parameters(), lr=1e-3)

    coll = collate_observations_to_v8_batch(
        rows,
        m_col,
        receptors=("CD8", "CD4", "coreceptor_independent"),
        compute_receptors=True,
        training=True,
    )

    met_ref = train_step_v8(
        m_ref,
        opt_ref,
        rows,
        neg_focal_gamma=0.0,
        tcr_infonce_weight=0.0,
        coreceptor_swap_weight=0.0,
    )
    met_col = train_step_v8(
        m_col,
        opt_col,
        rows,
        collated_batch=coll,
        neg_focal_gamma=0.0,
        tcr_infonce_weight=0.0,
        coreceptor_swap_weight=0.0,
    )
    assert abs(met_ref["loss_total"] - met_col["loss_total"]) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_col.named_parameters(), strict=True):
        assert n1 == n2
        assert float((p1 - p2).abs().max().item()) < 1e-5, f"param drift on {n1}"
