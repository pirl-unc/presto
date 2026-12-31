"""Focused regression tests for all 10 P0/P1 Wave G pre-relaunch code audit fixes."""

from __future__ import annotations

import math
import random
from typing import Any

import torch
from torch import nn

from presto.data.integrity_gates import resolve_target_fail_closed
from presto.data.modular import Component, Context, MHCInput, Observation
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.binding_interfaces import FastRMSNorm
from presto.models.execution_policy import (
    HardwareProfile,
    HardwareRuntimePlanner,
    ModelWorkloadSpec,
    _compile_sequential_isolated,
)
from presto.models.presto_v8 import PrestoConfig, PrestoV8
from presto.training.famo import FAMOBalancer
from presto.training.shared_bank_negatives import (
    BankDecoyEntry,
    OnTheFlyElutionDecoySampler,
    SharedBankNegativeEngine,
)
from presto.training.sota_scoreboard import compute_biological_causality_scorecard
from presto.training.v8_contrasts import compute_v8_tcr_infonce_loss
from presto.training.v8_helpers import AdaptiveMicrobatchController
from presto.training.v8_losses import _build_v8_plan, _compute_v8_chunk
from presto.training.v8_optimizer import (
    _classify_v8_param,
    _is_muon_eligible,
    v8_stage_grad_norms,
)
from presto.training.v8_step import train_step_v8

_G1_I = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
_G2_I = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLE"
_G1_IC = _G1_I[:-8] + "WDRETRKV"
_G2_IC = _G2_I[:-8] + "AEQLRAFL"
_G1_IB = _G1_I[:-8] + "WDGETRKA"
_G2_IB = _G2_I[:-8] + "AEQLRAYW"

_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYG"

_TCR_A1 = "AQSVTQLDSHVSVSEGTPVLLRCNYSSSYSPSLFWYVQHPNKGLQLLLKYTSAATLVKGINGFCAVSGAGSYQLTF"
_TCR_B1 = "GVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNCASSIRSSYEQYF"
_TCR_A2 = "KQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNCAVRPTSGGSYIPTF"
_TCR_B2 = "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHNSMYWYRQDPGMGLRLIYYSASEGTTDKGEVPNGYNCASSEVGLAGGYNEQFF"


def _mhc1(tag: str = "A") -> MHCInput:
    if tag == "C":
        return MHCInput(groove1=_G1_IC, groove2=_G2_IC, mhc_class="I", species1="human")
    if tag == "B":
        return MHCInput(groove1=_G1_IB, groove2=_G2_IB, mhc_class="I", species1="human")
    return MHCInput(groove1=_G1_I, groove2=_G2_I, mhc_class="I", species1="human")


def _mhc2() -> MHCInput:
    return MHCInput(groove1=_G1_II, groove2=_G2_II, mhc_class="II", species1="human")


def _tiny_cfg(**overrides: Any) -> PrestoConfig:
    kw: dict[str, Any] = {
        "d_model": 32,
        "n_layers": 1,
        "n_heads": 4,
        "d_ff": 64,
        "d_ctx": 16,
        "dropout": 0.0,
        "pos_encoding": "rope",
        "pfr_pos_mode": "exp_decay_hbond",
        "bag_agg_mode": "bag_locus_logsumexp",
        "register_preserving": True,
        "core_relative": True,
        "direct_bilinear_rank": 8,
        "ms_encoder_mode": "shared_rope_adapter_detach_fly",
    }
    kw.update(overrides)
    return PrestoConfig.from_flat(**kw)


def test_p0_1_aux_every_k_vdjdb_no_bce_leak_and_famo_absent_invariance() -> None:
    """Even-step tcr_infonce_weight=0 skips positive-only VDJdb BCE; FAMO absent=0 drift."""
    m1 = _mhc1("A")
    tcr_rows = [
        Observation(
            observation_id="vdj1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(m1,),
            tcr_a=_TCR_A1,
            tcr_b=_TCR_B1,
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="vdj2",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(m1,),
            tcr_a=_TCR_A2,
            tcr_b=_TCR_B2,
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
    ]
    plan_configured = _build_v8_plan(tcr_rows, has_tcr_infonce=True)
    assert plan_configured.skip_positive_only_tcr_binding_bce is True
    assert plan_configured.tc_w == 0.0

    # Even step via train_step_v8: tcr_infonce_weight=0.0, tcr_infonce_configured=True -> no BCE!
    torch.manual_seed(7)
    model = PrestoV8(_tiny_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = train_step_v8(
        model,
        opt,
        tcr_rows,
        tcr_infonce_weight=0.0,
        tcr_infonce_configured=True,
        aux_weight_mult=0.0,
        use_bf16=False,
    )
    assert "loss_tcell" not in metrics

    # FAMO absent-family invariance: apc_contrast absent on even steps must have exact 0.0 drift!
    famo = FAMOBalancer(
        families=("elution", "affinity", "apc_contrast"),
        prior_weights={"elution": 0.5, "affinity": 0.4, "apc_contrast": 0.1},
    )
    famo.update({"elution": 1.0, "affinity": 1.0, "apc_contrast": 1.0})
    apc_logit_before = famo.logits["apc_contrast"]
    for step_i in range(1, 6):
        famo.update({"elution": 1.0 - 0.1 * step_i, "affinity": 1.0 - 0.02 * step_i})
        assert abs(famo.logits["apc_contrast"] - apc_logit_before) < 1e-12


def test_p0_2_tcr_infonce_parity_with_d_d2_and_tcr_pep_attn() -> None:
    """Both mb==1 (reused) and mb>1 (fallback) TCR InfoNCE paths must match & train D_D2."""
    torch.manual_seed(11)
    model = PrestoV8(_tiny_cfg(tcr_surface_mode="core_rel_surface_physchem"))
    model.eval()
    m1 = _mhc1("A")
    rows = [
        Observation(
            observation_id="p1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(m1,),
            tcr_a=_TCR_A1,
            tcr_b=_TCR_B1,
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="p2",
            source="vdjdb",
            endpoint="tcr_response",
            peptide="NLVPMVATV",
            mhc=(m1,),
            tcr_a=_TCR_A2,
            tcr_b=_TCR_B2,
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="p3",
            source="vdjdb",
            endpoint="tcell_response",
            peptide="ELAGIGILTV",
            mhc=(m1,),
            tcr_a=_TCR_A1[:-4] + "WXYZ"[:0] + "AAAF",
            tcr_b=_TCR_B2[:-4] + "GGGF",
            context=Context(coreceptor="CD8"),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="elut_non_tcr",
            source="ms",
            endpoint="elution_observation",
            peptide="SLLQHLIGL",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
    ]
    model.train()
    main_out = model.forward_batch(rows, compute_receptors=True, return_aux_cache=True)
    # Non-T-cell elution pair was skipped in scoped z_tcr_pep_surf (zero row in full buffer)
    z_tp = main_out["q0"]["z_tcr_pep_surf"]
    elut_pair_idx = main_out["cand_pair_ids"][main_out["row_cand_spans"][3][0]]
    tcr_pair_idx = main_out["cand_pair_ids"][main_out["row_cand_spans"][1][0]]
    assert float(z_tp[elut_pair_idx].abs().max().item()) == 0.0
    assert float(z_tp[tcr_pair_idx].abs().max().item()) > 0.0

    # Parity between reused main_out (mb==1) and standalone fallback (mb>1)
    loss_reused, _ = compute_v8_tcr_infonce_loss(model, rows, precomputed_main_out=main_out)
    loss_fallback, _ = compute_v8_tcr_infonce_loss(model, rows, precomputed_main_out=None)
    assert loss_reused is not None and loss_fallback is not None
    assert abs(float(loss_reused.item()) - float(loss_fallback.item())) < 1e-5

    # Fallback path (mb > 1) MUST send non-zero gradients to BOTH tcr_core_surf_proj & tcr_pep_proj!
    model.zero_grad()
    loss_fallback.backward()
    assert model.tcr_core_surf_proj is not None and model.tcr_pep_proj is not None
    surf_gn = sum(
        float(p.grad.abs().sum().item())
        for p in model.tcr_core_surf_proj.parameters()
        if p.grad is not None
    )
    attn_gn = float(model.tcr_pep_proj.weight.grad.abs().sum().item())  # type: ignore[union-attr]
    assert surf_gn > 0.0
    assert attn_gn > 0.0


def test_p0_3_bag_locus_conservation_ko_nonclamping_decoy_detach_and_reg_cal() -> None:
    """Verify copy-number locus prior, unattenuated KOs, detached decoy locus & reg cal."""
    torch.manual_seed(17)
    model = PrestoV8(_tiny_cfg(bag_agg_mode="bag_locus_logsumexp"))
    assert model.allele_locus_expr_prior is not None
    with torch.no_grad():
        last_lin = model.allele_locus_expr_prior[-1]
        assert isinstance(last_lin, nn.Linear)
        last_lin.weight.fill_(0.5)
        last_lin.bias.fill_(0.1)

    m_a, m_b, m_c = _mhc1("A"), _mhc1("B"), _mhc1("C")
    # 1. Exact conservation: sum_{a in A} exp(bias_a) == |A| for any non-zero locus prior
    mhc_ecto = torch.randn((3, model.config.d_model))
    cand_m = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    seg_ids = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    bag_cnt = torch.tensor([3.0, 1.0])
    bias = model._compute_bag_centered_locus_bias(
        mhc_ecto, cand_m, seg_ids, 2, bag_cnt, record_reg=True
    )
    assert abs(float(torch.exp(bias[:3]).sum().item()) - 3.0) < 1e-4
    assert abs(float(bias[3].item())) < 1e-6

    # 2. Unattenuated B2M KO shift under bag_locus_logsumexp (zero pi_bg clamping!)
    n_bags = 2
    c_pres_wt = torch.tensor([-0.2, -5.0, -5.0, -0.2, -5.0, -5.0])
    c_delta_ctx = torch.tensor([0.0, 0.0, 0.0, -4.0, -4.0, -4.0])
    cand_bag_t = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    cand_pair_t = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    cand_m4_t = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    agg = model._aggregate_stage3_bags(
        c_pres_spec=c_pres_wt + c_delta_ctx,
        c_pres_phys_spec=c_pres_wt,
        c_pres_wt_spec=c_pres_wt,
        c_delta_ctx_spec=c_delta_ctx,
        cand_bag_t=cand_bag_t,
        cand_pair_t=cand_pair_t,
        cand_m4_t=cand_m4_t,
        n_bags=n_bags,
        mhc_ectodomain_state=mhc_ecto,
        binding_outputs={},
        row_thermal_temp_c=None,
        record_locus_reg=False,
        dtype=torch.float32,
    )
    bag_p = agg["bag_p"]
    assert bag_p is not None
    # Exact full -4.0 drop (previously clamped near -2.3 by log(pi_bg)!)
    assert abs(float((bag_p[1] - bag_p[0]).item()) - (-4.0)) < 1e-4

    # 3. Decoy bag detaches allele_locus_expr_prior while positive forward_batch trains it
    pos_row = Observation(
        observation_id="diploid_pos",
        source="ms",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(m_a, m_b, m_c),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    aa = "ACDEFGHIKLMNPQRSTVWY"
    prot_rng = random.Random(2026)
    tiny_prot = {f"P{i:02d}": "".join(prot_rng.choice(aa) for _ in range(120)) for i in range(16)}
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=tiny_prot,
        k_uniform=2,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    sb_eng = SharedBankNegativeEngine(
        otf, k_neg=12, k_hard=4, bank_size_per_class=16, n_disjoint_sets=4
    )
    # Seed hard cache for each allele so diploid bag_k_hard scaling can be verified too
    aa_toks = "ACDEFGHIKLMNPQRSTVWY"
    for m_obj, pref in ((m_a, "AAAA"), (m_b, "CCCC"), (m_c, "DDDD")):
        ak = (m_obj.groove1, m_obj.groove2, m_obj.grooves_on_same_chain)
        entries = [
            BankDecoyEntry(
                peptide=f"{pref}VFT{aa_toks[i % 20]}{aa_toks[(i + 3) % 20]}",
                il_key=f"{pref}VFT{aa_toks[i % 20]}{aa_toks[(i + 3) % 20]}".replace("I", "L"),
                source_n="",
                source_c="",
                n_terminus=False,
                c_terminus=False,
                protein_id=f"H{i}",
            )
            for i in range(12)
        ]
        sb_eng.hard_cache.push_allele_hits({ak: entries})
    sb_batch = sb_eng.build_collated_bank(
        [pos_row], model, random.Random(3), step=1, total_steps=10
    )
    assert sb_batch is not None
    # 3-allele diploid bag scales hard budget above monoallelic k_hard=4!
    assert sb_batch.n_hard_assigned > 4

    model.zero_grad()
    main_out = model.forward_batch(
        [pos_row], compute_receptors=False, return_shared_bank_cache=True
    )
    sb_out = model.forward_shared_bank_decoys(sb_batch, main_out=main_out)
    sb_out["neg_obs_logits"].sum().backward()
    loc_grad_decoy = sum(
        float(p.grad.abs().sum().item())
        for p in model.allele_locus_expr_prior.parameters()
        if p.grad is not None
    )
    assert loc_grad_decoy == 0.0

    # 4. Register-preserving reg_cand_log_kd aligns to boltzmann_fe on overhanging Class II peptide
    m2 = _mhc2()
    long_row = Observation(
        observation_id="c2_long",
        source="ba",
        endpoint="ic50",
        peptide="PKYVKQNTLKLATAA",
        mhc=(m2,),
        value=50.0,
        unit="nM",
        qualifier="=",
    )
    out_c2 = model.forward_batch([long_row], compute_receptors=False)
    q0 = out_c2["q0"]
    reg_w = q0["reg_info"]["cand_probs"]
    # Expected aligned cand energy matches boltzmann_fe (zero -0.25*e_geom shift!)
    reg_val = q0["reg_cand_valid"][0]
    assert bool(reg_val.any().item())
    # Top register calibrated Kd should be close to canonical log10_kd (not shifted by +2.5!)
    kd_canon = float(q0["log10_kd"][0].item())
    cal_top = float(q0["reg_cand_log_kd_cal"][0, 0].item())
    assert abs(cal_top - kd_canon) < 1.0 and float(reg_w.sum().item()) > 0.99


def test_p0_4_microarray_log10_1p_transform_and_indirect_parity() -> None:
    """Raw 0-255 microarray fluorescence must log10(1+x)-compress cleanly with exact parity."""
    r0 = resolve_target_fail_closed(
        endpoint="pmhc_quantity:peptide_microarray",
        raw_value=0.0,
        raw_unit="au_8bit_fluorescence",
        qualifier="=",
    )
    r1 = resolve_target_fail_closed(
        endpoint="pmhc_quantity:peptide_microarray",
        raw_value=1.0,
        raw_unit="au_8bit_fluorescence",
        qualifier="=",
    )
    r2 = resolve_target_fail_closed(
        endpoint="pmhc_quantity:peptide_microarray",
        raw_value=2.0,
        raw_unit="au_8bit_fluorescence",
        qualifier="=",
    )
    r28 = resolve_target_fail_closed(
        endpoint="pmhc_quantity:peptide_microarray",
        raw_value=28.0,
        raw_unit="au_8bit_fluorescence",
        qualifier="=",
    )
    assert r0.unit == "log10_1p_fluorescence" and abs(r0.value - 0.0) < 1e-9
    assert abs(r1.value - math.log10(2.0)) < 1e-9
    assert abs(r28.value - math.log10(29.0)) < 1e-9
    assert r28.raw_value_preserved == 28.0
    # Noise pair (1 vs 2) now sits below min_diff=0.5, while real binder (28 vs 1) exceeds 0.5!
    assert abs(r2.value - r1.value) < 0.5
    assert abs(r28.value - r1.value) > 0.5


def test_p0_5_class2_ko_gene_distinct_legacy_ckpt_and_one_sided_flank() -> None:
    """Distinct gene KOs give distinct z_ctx; legacy state_mod ckpts load; flank is 1-sided."""
    torch.manual_seed(19)
    model = PrestoV8(_tiny_cfg())
    assert not hasattr(model.ctx_encoder, "state_mod")
    m2 = _mhc2()
    rows = [
        Observation(
            observation_id="wt",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous"),
        ),
        Observation(
            observation_id="b2m_ko",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous", components={"B2M": Component(state="lost")}),
        ),
        Observation(
            observation_id="ciita_ko",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous", components={"CIITA": Component(state="lost")}),
        ),
        Observation(
            observation_id="doa_ko",
            source="s",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            context=Context(delivery="endogenous", components={"HLA-DOA": Component(state="lost")}),
        ),
    ]
    with torch.no_grad():
        out = model.forward_batch(rows, compute_receptors=False)
    z_ctx = out["z_ctx"]
    assert float(z_ctx[0].abs().max().item()) == 0.0  # Exact zero at WT
    # All three KOs must produce distinct non-identical context vectors!
    assert float((z_ctx[1] - z_ctx[2]).abs().max().item()) > 1e-4
    assert float((z_ctx[2] - z_ctx[3]).abs().max().item()) > 1e-4
    assert float((z_ctx[1] - z_ctx[3]).abs().max().item()) > 1e-4

    # Backward-compatible strict=True load of legacy checkpoint with ctx_encoder.state_mod.weight
    sd = dict(model.state_dict())
    sd["ctx_encoder.state_mod.weight"] = torch.zeros((model.config.d_ctx, 4))
    model.load_state_dict(sd, strict=True)

    # One-sided flank_missingness_no_shortcut: negative biological shift passes; positive fails!
    caus_bio = compute_biological_causality_scorecard(
        {
            "mechanistic_audit": {
                "flank_missingness_shortcut": {
                    "max_abs_shift": 0.45,
                    "max_pos_shift": 0.02,
                    "pass": True,
                }
            }
        }
    )
    assert caus_bio["checks"]["flank_missingness_no_shortcut"]["pass"] is True
    caus_bad = compute_biological_causality_scorecard(
        {
            "mechanistic_audit": {
                "flank_missingness_shortcut": {
                    "max_abs_shift": 0.35,
                    "max_pos_shift": 0.35,
                    "pass": False,
                }
            }
        }
    )
    assert caus_bad["checks"]["flank_missingness_no_shortcut"]["pass"] is False


def test_p0_6_d_b3_direct_ms_weight_routing_and_dia_dda_stem_detach() -> None:
    """D_B3 routes ms_adapter to ms_dedicated, enables ms_physics_direct_weight, detaches DIA."""
    torch.manual_seed(29)
    model = PrestoV8(_tiny_cfg(ms_encoder_mode="shared_rope_adapter_detach_fly"))
    assert model.config.has_ms_adapter_or_dedicated is True
    assert model.config.has_isolated_ms_flyability is True

    # ms_adapter.* routes into ms_dedicated (not q14_anchor)
    adapter_buckets = {
        _classify_v8_param(model, n, p)[0]
        for n, p in model.named_parameters()
        if n.startswith("ms_adapter.")
    }
    assert adapter_buckets == {"ms_dedicated"}

    # predict_ms_intensity_component (DIA-DDA) detaches stem (0 grad in encoder, >0 in ms_adapter!)
    model.zero_grad()
    mu_dia, _ = model.predict_ms_intensity_component(["GILGFVFTL", "NLVPMVATV"], paradigm="dia")
    mu_dda, _ = model.predict_ms_intensity_component(["GILGFVFTL", "NLVPMVATV"], paradigm="dda")
    (mu_dia - mu_dda).pow(2).mean().backward()
    enc_gn = sum(
        float(p.grad.abs().sum().item()) for p in model.encoder.parameters() if p.grad is not None
    )
    adp_gn = sum(
        float(p.grad.abs().sum().item())
        for p in model.ms_adapter.parameters()  # type: ignore[union-attr]
        if p.grad is not None
    )
    assert enc_gn == 0.0
    assert adp_gn > 0.0

    # ms_physics_direct_weight actively adds ms_detect loss under D_B3
    ms_rows = [
        Observation(
            observation_id="rt1",
            source="rt",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            value=25.0,
            unit="min",
            qualifier="=",
        ),
        Observation(
            observation_id="rt2",
            source="rt",
            endpoint="ms_quantity:retention_time",
            peptide="NLVPMVATV",
            value=32.0,
            unit="min",
            qualifier="=",
        ),
        Observation(
            observation_id="rt3",
            source="rt",
            endpoint="ms_quantity:retention_time",
            peptide="ELAGIGILTV",
            value=40.0,
            unit="min",
            qualifier="=",
        ),
    ]
    plan = _build_v8_plan(ms_rows)
    l0, _ = _compute_v8_chunk(model, ms_rows, plan, ms_physics_direct_weight=0.0)
    l1, _ = _compute_v8_chunk(model, ms_rows, plan, ms_physics_direct_weight=0.5)
    assert float(l1.item()) > float(l0.item()) + 1e-4


def test_p0_7_muon_excludes_structural_priors_and_zero_init_gates() -> None:
    """PDB prior tables & zero-init 2D gates skip Muon; partition is resume-invariant."""
    cfg = PrestoConfig.preset(
        "M",
        ms_encoder_mode="shared_rope_adapter_detach_fly",
        use_qk_norm=True,
        use_rmsnorm=True,
        conformer_kernel_size=3,
        bag_agg_mode="bag_locus_logsumexp",
        pfr_pos_mode="exp_decay_hbond",
        tcr_surface_mode="core_rel_surface_physchem",
    )
    model = PrestoV8(cfg)
    muon_before: set[str] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        btag, no_wd = _classify_v8_param(model, name, p, decouple_bilinear=True)
        elig = _is_muon_eligible(name, p, btag, no_wd)
        if elig:
            muon_before.add(name)
            assert float(p.detach().abs().max().item()) > 0.0, f"Zero-init {name} routed to Muon!"
            assert "core_groove_gate" not in name and "allele_gate_v" not in name
        if "core_groove_gate" in name or "allele_gate_v" in name:
            assert no_wd is True and elig is False

    # Mutate all parameters to non-zero (simulating Step-100 resume) -> exact identical Muon set!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    muon_after = {
        name
        for name, p in model.named_parameters()
        if p.requires_grad
        and _is_muon_eligible(name, p, *_classify_v8_param(model, name, p, decouple_bilinear=True))
    }
    assert muon_before == muon_after


def test_p1_9_oom_three_stage_ladder_conformer_cap_and_binding_policy() -> None:
    """Verify 3-stage OOM escalation keeps mb=1 first, warmup safe, Conformer M fits mb=1."""
    ctrl = AdaptiveMicrobatchController(
        initial_cap=12288,
        sb_skip_ckpt_budget=24576,
        sb_skip_ckpt_max=24576,
        max_oom_backoff_level=2,
    )
    # Stage 1: drops sb_skip_ckpt_budget -> 0 while keeping micro_cap=12288 (mb=1!)
    c1 = ctrl.on_oom(batch_rows=11470, in_warmup=True)
    assert c1 == 12288 and ctrl.sb_skip_ckpt_budget == 0 and ctrl.oom_backoff_level == 0
    # Stage 2a & 2b: bumps oom_backoff_level 0 -> 1 -> 2 while STILL keeping mb=1!
    c2 = ctrl.on_oom(batch_rows=11470, in_warmup=True)
    assert c2 == 12288 and ctrl.oom_backoff_level == 1
    c3 = ctrl.on_oom(batch_rows=11470, in_warmup=True)
    assert c3 == 12288 and ctrl.oom_backoff_level == 2
    # Stage 3: only now halves micro_cap, and warmup does NOT clamp max_safe_cap!
    c4 = ctrl.on_oom(batch_rows=11470, in_warmup=True)
    assert c4 < 11470 and ctrl.max_safe_cap == 16384

    # Conformer k=3 at M scale on H100-80GB must start with initial_micro_cap >= 11,500 (mb=1!)
    h100 = HardwareProfile(
        device_type="cuda",
        device_index=0,
        device_name="NVIDIA H100 80GB HBM3",
        sm_major=9,
        sm_minor=0,
        total_vram_gb=80.0,
        cpu_count=16,
        supports_bf16=True,
        supports_fp16=True,
        supports_tf32=True,
        supports_grouped_mm=True,
        supports_fused_adamw=True,
        supports_pin_memory=True,
        supports_torch_compile=True,
    )
    wl_g1 = ModelWorkloadSpec(
        d_model=256, n_layers=4, conformer_kernel_size=3, uses_shared_bank=True
    )
    plan_g1 = HardwareRuntimePlanner.plan_training(
        hardware=h100, workload=wl_g1, uses_shared_bank=True
    )
    assert plan_g1.initial_micro_cap >= 11500


def test_p1_10_fast_rmsnorm_isolated_seq_phase_b_thermal_oob_rng_and_grad_norms() -> None:
    """Verify FastRMSNorm parity, isolated Sequential code objects, thermal OOB, RNG, grad norms."""
    # 1. FastRMSNorm exact parity & state_dict key parity with nn.RMSNorm
    torch.manual_seed(31)
    ref = nn.RMSNorm(32, eps=1e-6)
    fast = FastRMSNorm(32, eps=1e-6)
    fast.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn((4, 8, 32), requires_grad=True)
    y_ref = ref(x)
    y_fast = fast(x)
    assert float((y_ref - y_fast).abs().max().item()) < 1e-6
    x_bf = x.detach().to(torch.bfloat16).requires_grad_(True)
    y_bf = fast(x_bf)
    assert y_bf.dtype == torch.bfloat16 and torch.isfinite(y_bf).all()
    y_bf.float().sum().backward()
    assert fast.weight.grad is not None and torch.isfinite(fast.weight.grad).all()

    # 2. Isolated Sequential compilation creates unique CodeType objects without state_dict drift
    s1 = nn.Sequential(nn.Linear(8, 8), nn.GELU())
    s2 = nn.Sequential(nn.Linear(8, 8), nn.GELU())
    seen_codes: list[Any] = []

    def _fake_compile(fn: Any, **_: Any) -> Any:
        seen_codes.append(fn.__code__)
        return fn

    sd1_before = set(s1.state_dict().keys())
    _compile_sequential_isolated(
        s1, "leaf_a", compile_fn=_fake_compile, mode="default", dynamic=True
    )
    _compile_sequential_isolated(
        s2, "leaf_b", compile_fn=_fake_compile, mode="default", dynamic=True
    )
    assert seen_codes[0] is not seen_codes[1]
    assert seen_codes[0].co_name != seen_codes[1].co_name
    assert set(s1.state_dict().keys()) == sd1_before
    assert torch.isfinite(s1(torch.randn(2, 8))).all()

    # 3. Phase-B thermal OOB guard when pos_row_indices is non-contiguous (>= n_pos)
    model = PrestoV8(_tiny_cfg())
    m1 = _mhc1("A")
    rows_mix = [
        Observation(
            observation_id="aff0",
            source="ba",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(m1,),
            value=20.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="aff1",
            source="ba",
            endpoint="ic50",
            peptide="ELAGIGILTV",
            mhc=(m1,),
            value=30.0,
            unit="nM",
            qualifier="=",
        ),
        Observation(
            observation_id="elut_hot",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(m1,),
            context=Context(delivery="endogenous", preparation={"temperature_c": 55.0}),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
    ]
    aa = "ACDEFGHIKLMNPQRSTVWY"
    prot_rng = random.Random(2027)
    tiny_prot = {f"P{i:02d}": "".join(prot_rng.choice(aa) for _ in range(120)) for i in range(12)}
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=tiny_prot,
        k_uniform=2,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    sb_eng = SharedBankNegativeEngine(
        otf, k_neg=4, k_hard=0, bank_size_per_class=8, n_disjoint_sets=2
    )
    sb_b = sb_eng.build_collated_bank(rows_mix, model, random.Random(5), step=1, total_steps=10)
    assert sb_b is not None and int(sb_b.pos_row_indices[0].item()) == 2
    # Phase B builds pos_out_sb ONLY on the 1 positive row (len(cached_temps)==1 < pos_row_idx=2)
    pos_out_sb = model.forward_batch(
        [rows_mix[2]], compute_receptors=False, return_shared_bank_cache=True
    )
    sb_out = model.forward_shared_bank_decoys(
        sb_b, main_out=pos_out_sb, cache_indexed_by_pos_slot=True
    )
    assert torch.isfinite(sb_out["neg_obs_logits"]).all()

    # 4. charge_dropout_p uses local RNG and does NOT mutate global torch CPU RNG state
    im_row = Observation(
        observation_id="im1",
        source="im",
        endpoint="ms_quantity:ion_mobility",
        peptide="GILGFVFTL",
        value=0.95,
        unit="1/K0",
        qualifier="=",
        provenance={"precursor_charge": 2},
    )
    rng_before = torch.get_rng_state().clone()
    _ = collate_observations_to_v8_batch(
        [im_row] * 8, model, compute_receptors=False, training=True, rng=random.Random(99)
    )
    assert torch.equal(rng_before, torch.get_rng_state())

    # 5. v8_stage_grad_norms tracks ms_adapter.* and reg_pres_* / allele_locus_expr_prior.*
    model.zero_grad()
    assert model.ms_adapter is not None and model.reg_pres_out is not None
    for p in model.ms_adapter.parameters():
        p.grad = torch.ones_like(p)
        break
    model.reg_pres_out.weight.grad = torch.ones_like(model.reg_pres_out.weight)
    gn = v8_stage_grad_norms(model)
    assert gn["grad_ms_obs"] > 0.0
    assert gn["grad_presentation"] > 0.0
