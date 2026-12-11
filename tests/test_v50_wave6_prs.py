"""Unit tests for Presto v5.0 Wave 6 PR 1-3 features."""

from __future__ import annotations

import pytest
import torch

from presto.data.assay_measurement import AssayMethod
from presto.data.modular import MHCInput, Observation
from presto.models.defaults import default_model_config
from presto.models.presto import Presto, PrestoConfig


def _sample_mhc(cls: str = "I") -> MHCInput:
    if cls == "I":
        return MHCInput(
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
            mhc_class="I",
        )
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="PRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        mhc_class="II",
    )


def test_wave6_pr1_same_assay_scoped_ic50_ranking_preserves_halflife():
    """PR 1: IC50 pairwise ranking scopes by (detector, study) while half_life stays cross-study."""
    from presto.training.modular_controls import (
        quant_allele_pairwise_ranking_loss,
        validate_controls,
    )

    torch.manual_seed(601)
    mhc_i = _sample_mhc("I")
    cfg = PrestoConfig.from_dict(
        default_model_config(d_model=32, n_layers=1, n_heads=4, d_ff=64, dropout=0.0)
    )
    model = Presto(cfg)

    radio = AssayMethod(preparation="purified", mechanism="competitive", detector="radioactivity")
    fluor = AssayMethod(preparation="purified", mechanism="competitive", detector="fluorescence")

    # Two IC50 rows on the SAME allele but DIFFERENT detectors/studies -> must NOT pair when scoped!
    cross_det_rows = [
        Observation(
            "ic_radio",
            "iedb",
            "ic50",
            "NLVPMVATV",
            (mhc_i,),
            value=10.0,
            qualifier="=",
            unit="nM",
            split="train",
            assay_method=radio,
            provenance={"study_id": "S_radio"},
        ),
        Observation(
            "ic_fluor",
            "iedb",
            "ic50",
            "GGGGGGGGG",
            (mhc_i,),
            value=8000.0,
            qualifier="=",
            unit="nM",
            split="train",
            assay_method=fluor,
            provenance={"study_id": "S_fluor"},
        ),
    ]
    outs_cd = model(cross_det_rows)
    loss_scoped, pairs_scoped = quant_allele_pairwise_ranking_loss(
        cross_det_rows, outs_cd, min_diff=0.5, same_assay_for_affinity=True
    )
    assert loss_scoped is None and pairs_scoped == 0
    loss_unscoped, pairs_unscoped = quant_allele_pairwise_ranking_loss(
        cross_det_rows, outs_cd, min_diff=0.5, same_assay_for_affinity=False
    )
    assert loss_unscoped is not None and pairs_unscoped == 1

    # Same-detector same-study IC50 + cross-study half_life -> BOTH pair cleanly!
    mixed_rows = [
        cross_det_rows[0],
        Observation(
            "ic_radio_weak",
            "iedb",
            "ic50",
            "AAAAAAAAA",
            (mhc_i,),
            value=5000.0,
            qualifier=">",
            unit="nM",
            split="train",
            assay_method=radio,
            provenance={"study_id": "S_radio"},
        ),
        Observation(
            "hl_s1",
            "iedb",
            "half_life",
            "AAAAAAAAA",
            (mhc_i,),
            value=2.0,
            qualifier="=",
            unit="min",
            split="train",
            provenance={"study_id": "HL_S1"},
        ),
        Observation(
            "hl_s2",
            "iedb",
            "half_life",
            "GILGFVFTL",
            (mhc_i,),
            value=600.0,
            qualifier="=",
            unit="min",
            split="train",
            provenance={"study_id": "HL_S2"},
        ),
    ]
    outs_m = model(mixed_rows)
    loss_m, pairs_m = quant_allele_pairwise_ranking_loss(
        mixed_rows, outs_m, min_diff=0.5, same_assay_for_affinity=True
    )
    assert loss_m is not None and pairs_m == 2 and float(loss_m.detach()) > 0.0

    # validate_controls accepts boolean quant_pairwise_same_assay and rejects non-bool
    validate_controls({"quant_pairwise_same_assay": True}, cfg, ["endpoint", "mhc_class"])
    with pytest.raises(ValueError, match="quant_pairwise_same_assay"):
        validate_controls({"quant_pairwise_same_assay": "yes"}, cfg, ["endpoint", "mhc_class"])


def test_wave6_pr2_composable_processing_pathways_morozov_and_parity(tmp_path):
    """PR 2: Composable processing_pathways gates (Morozov TAPBPR, warm-start, scalar==vec)."""
    from presto.data.modular import Context, ContextAssertion, TargetScale, endpoint_spec
    from presto.models.shared_processing import resolve_composable_pathway_gates
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    torch.manual_seed(602)
    mhc_i = _sample_mhc("I")

    # 1. Pure gate resolution across WT, exogenous, and Morozov partial-machinery TAPBPR
    wt_ctx = Context(source_n="KLMNP", source_c="QRSTV")
    exo_ctx = Context(delivery="peptide")
    morozov_ctx = Context(
        delivery="peptide",
        source_n="KLMNP",
        source_c="QRSTV",
        processing_pathways={
            "cytosolic_proteasome": ContextAssertion("present", evidence={"scale": 0.5}),
            "tap_transport": ContextAssertion("absent"),
            "erap_trimming": ContextAssertion("absent"),
            "plc_tapasin": ContextAssertion("absent"),
            "tapbpr": ContextAssertion("present"),
        },
    )
    assert resolve_composable_pathway_gates(wt_ctx) == (1.0, 1.0, 1.0, 1.0, 0.0)
    assert resolve_composable_pathway_gates(exo_ctx) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert resolve_composable_pathway_gates(morozov_ctx) == (0.5, 0.0, 0.0, 0.0, 1.0)

    # 2. Lossless warm-start from legacy (composable=False) -> composable=True: exact 0.0 WT shift
    base_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        exogenous_loading_bypass=True,
        imgt_pocket_slot_scheme="mhcseqs_union58",
    )
    parent = Presto(PrestoConfig.from_dict(base_d))
    ckpt = tmp_path / "parent_w5.pt"
    scales = {
        ep: TargetScale(2.0, 1.0, 10)
        for ep in parent.config.endpoints
        if not endpoint_spec(ep).binary
    }
    save_checkpoint(ckpt, parent, scales)

    child_d = dict(base_d)
    child_d["composable_processing_pathways"] = True
    child = Presto(PrestoConfig.from_dict(child_d))
    initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=True)

    wt_row = Observation(
        "wt_cell",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=wt_ctx,
    )
    exo_row = Observation(
        "exo_pep",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=exo_ctx,
    )
    morozov_row = Observation(
        "morozov_20mer",
        "ms",
        "elution_observation",
        "NLVPMVATVKLMNPQRSTVA",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=morozov_ctx,
    )
    parent.eval()
    child.eval()
    with torch.no_grad():
        p_wt = float(parent([wt_row])[0].value)
        c_wt = float(child([wt_row])[0].value)
        assert c_wt == pytest.approx(p_wt, abs=1e-5)

    # 3. Non-zero TAPBPR editing effect & exact scalar==vectorized parity across mixed batch
    with torch.no_grad():
        child.elution_shared.tapbpr_edit_groove.weight.fill_(0.25)
        child.elution_shared.tapbpr_edit_groove.bias.fill_(0.30)
    mixed = [wt_row, exo_row, morozov_row]
    with torch.no_grad():
        child._disable_batch_vectorization = False
        out_vec = child(mixed)
        child._disable_batch_vectorization = True
        out_seq = child(mixed)
        child._disable_batch_vectorization = False
    for pv, ps in zip(out_vec, out_seq, strict=True):
        assert float(pv.value) == pytest.approx(float(ps.value), abs=1e-4)

    # Morozov row with tapbpr=present must differ from tapbpr=absent once tapbpr_edit_groove != 0
    morozov_no_tb = Observation(
        "morozov_no_tb",
        "ms",
        "elution_observation",
        "NLVPMVATVKLMNPQRSTVA",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(
            delivery="peptide",
            source_n="KLMNP",
            source_c="QRSTV",
            processing_pathways={
                "cytosolic_proteasome": ContextAssertion("present", evidence={"scale": 0.5}),
                "tap_transport": ContextAssertion("absent"),
                "erap_trimming": ContextAssertion("absent"),
                "plc_tapasin": ContextAssertion("absent"),
                "tapbpr": ContextAssertion("absent"),
            },
        ),
    )
    with torch.no_grad():
        v_tb = float(child([morozov_row])[0].value)
        v_no = float(child([morozov_no_tb])[0].value)
        assert abs(v_tb - v_no) > 1e-3

    # Gradient flows into tapbpr_edit_groove on Morozov row!
    child.train()
    child.zero_grad()
    loss_m = child([morozov_row])[0].value.square()
    loss_m.backward()
    assert child.elution_shared.tapbpr_edit_groove.bias.grad is not None
    assert float(child.elution_shared.tapbpr_edit_groove.bias.grad.abs()) > 0.0


def test_wave6_pr3_source_expression_localization_and_tap_escape(tmp_path):
    """PR 3: Optional source_expression & source_localization (missing-safe, parity, TAP escape)."""
    from presto.data.modular import Context, ContextAssertion, TargetScale, endpoint_spec
    from presto.training.modular import initialize_from_checkpoint, save_checkpoint

    torch.manual_seed(603)
    mhc_i = _sample_mhc("I")
    mhc_ii = _sample_mhc("II")

    # 1. Serialization round-trip + byte-preserving omission when None
    base_obs = Observation(
        "plain",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
    )
    d_plain = base_obs.to_dict()
    assert "source_expression" not in d_plain["context"]
    assert "source_localization" not in d_plain["context"]

    rich_obs = Observation(
        "rich_er",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(
            source_expression=250.0,
            source_expression_unit="tpm",
            source_localization="er_lumen_signal",
            interventions={"knockout:TAP1": ContextAssertion("present")},
        ),
    )
    rich_rt = Observation.from_dict(rich_obs.to_dict())
    assert rich_rt.context.source_expression == pytest.approx(250.0)
    assert rich_rt.context.source_localization == "er_lumen_signal"

    with pytest.raises(ValueError, match="source_localization"):
        Context(source_localization="mars").validate()
    with pytest.raises(ValueError, match="source_expression"):
        Context(source_expression=-5.0).validate()

    # 2. Lossless warm-start -> exact 0.0 shift on missing-context observations
    parent_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        exogenous_loading_bypass=True,
        composable_processing_pathways=True,
        imgt_pocket_slot_scheme="mhcseqs_union58",
    )
    parent_d["interventions"] = ["knockout:TAP1"]
    parent = Presto(PrestoConfig.from_dict(parent_d))
    ckpt = tmp_path / "parent_pr2.pt"
    scales = {
        ep: TargetScale(2.0, 1.0, 10)
        for ep in parent.config.endpoints
        if not endpoint_spec(ep).binary
    }
    save_checkpoint(ckpt, parent, scales)

    child_d = dict(parent_d)
    child_d["source_context_abundance"] = True
    child = Presto(PrestoConfig.from_dict(child_d))
    initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=True)

    parent.eval()
    child.eval()
    with torch.no_grad():
        assert float(child([base_obs])[0].value) == pytest.approx(
            float(parent([base_obs])[0].value), abs=1e-5
        )
        # Even after activating non-zero weights, plain (None) observation stays untouched!
        child.elution_shared.source_expr_mlp[-1].weight.fill_(0.25)
        child.elution_shared.source_expr_mlp[-1].bias.fill_(0.20)
        child.elution_shared.source_loc_table.fill_(0.35)
        child.elution_shared.source_loc_tap_escape.fill_(0.50)
        assert float(child([base_obs])[0].value) == pytest.approx(
            float(parent([base_obs])[0].value), abs=1e-5
        )

    # 3. Exact scalar == vectorized parity across plain / high-TPM / ER-signal+TAP1-KO / Class II
    endo_ii = Observation(
        "endo_ii",
        "ms",
        "elution_observation",
        "PKYVKQNTLKLAT",
        (mhc_ii,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(
            source_expression=4.5,
            source_expression_unit="log1p_tpm",
            source_localization="endosomal",
        ),
    )
    cyt_tap = Observation(
        "cyt_tap",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_i,),
        value=1.0,
        unit="binary",
        split="train",
        context=Context(
            source_expression=250.0,
            source_expression_unit="tpm",
            source_localization="cytosolic",
            interventions={"knockout:TAP1": ContextAssertion("present")},
        ),
    )
    # Give ER lumen signal positive TAP escape vs cytosolic negative/zero
    with torch.no_grad():
        child.elution_shared.source_loc_tap_escape.zero_()
        child.elution_shared.source_loc_tap_escape[1] = 0.80  # er_lumen_signal
    mixed = [base_obs, rich_obs, cyt_tap, endo_ii]
    with torch.no_grad():
        child._disable_batch_vectorization = False
        out_v = child(mixed)
        child._disable_batch_vectorization = True
        out_s = child(mixed)
        child._disable_batch_vectorization = False
    for pv, ps in zip(out_v, out_s, strict=True):
        assert float(pv.value) == pytest.approx(float(ps.value), abs=1e-4)
    # ER lumen signal escapes TAP1 KO strictly above cytosolic protein at identical expression
    assert float(out_v[1].value) > float(out_v[2].value) + 0.08

    # Gradients flow into source_expr_mlp, source_loc_table, and source_loc_tap_escape
    child.train()
    child.zero_grad()
    loss_r = child([rich_obs])[0].value.square()
    loss_r.backward()
    assert float(child.elution_shared.source_expr_mlp[-1].weight.grad.abs().sum()) > 0.0
    assert float(child.elution_shared.source_loc_table.grad.abs().sum()) > 0.0
    assert float(child.elution_shared.source_loc_tap_escape.grad.abs().sum()) > 0.0

    # Optional missing-safe conditional residuals must not block predict() when unobserved
    from presto.models.modular_dependencies import staged_elution_parameters

    req = staged_elution_parameters(child)
    assert all(
        not n.startswith(
            (
                "elution_shared.source_expr_mlp.",
                "elution_shared.source_loc_table",
                "elution_shared.source_loc_tap_escape",
                "elution_shared.tapbpr_edit_groove.",
            )
        )
        for n in req
    )


def test_wave6_famo_infonce_pairwise_microbatch_exact_parity():
    """Microbatching under FAMO + InfoNCE + pairwise ranking has exact gradient parity."""
    import copy

    from presto.data.modular import TargetScale, endpoint_spec
    from presto.training.famo import FAMOBalancer
    from presto.training.modular import train_step

    torch.manual_seed(604)
    mhc_i = _sample_mhc("I")
    cfg = PrestoConfig.from_dict(
        default_model_config(
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            dropout=0.0,
            apc_expressive_asinh=True,
            apc_adaln_swiglu=True,
            continuous_length_encoder=True,
            imgt_pocket_slot_scheme="mhcseqs_union58",
        )
    )
    m_full = Presto(cfg)
    for mod in m_full.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    m_mb = copy.deepcopy(m_full)
    scales = {
        ep: TargetScale(2.0, 1.0, 10)
        for ep in m_full.config.endpoints
        if not endpoint_spec(ep).binary
    }

    rows: list[Observation] = []
    # 3 elution positive+decoy bags (each 1 pos + 3 decoys with non-unit weight=0.35)
    for b_idx, pep in enumerate(("NLVPMVATV", "GILGFVFTL", "YLQPRTFLL")):
        pid = f"elut_pos_{b_idx}"
        rows.append(
            Observation(
                pid,
                "ms",
                "elution_observation",
                pep,
                (mhc_i,),
                value=1.0,
                unit="binary",
                split="train",
            )
        )
        for d_idx, dpep in enumerate(("AAAAAAAAA", "GGGGGGGGG", "SSSSSSSSS")):
            rows.append(
                Observation(
                    f"{pid}_d{d_idx}",
                    "ms",
                    "elution_observation",
                    dpep,
                    (mhc_i,),
                    value=0.0,
                    unit="binary",
                    split="train",
                    provenance={"parent_observation_id": pid, "loss_weight": 0.35},
                )
            )
    # 4 quantitative IC50 (same assay) + 2 half_life rows
    m_rad = AssayMethod(preparation="purified", mechanism="competitive", detector="radioactivity")
    for idx, (pep, val) in enumerate(
        (("NLVPMVATV", 10.0), ("GILGFVFTL", 500.0), ("YLQPRTFLL", 5000.0), ("KLGGALQAK", 25000.0))
    ):
        rows.append(
            Observation(
                f"ic50_{idx}",
                "binding",
                "ic50",
                pep,
                (mhc_i,),
                value=val,
                qualifier="=",
                unit="nM",
                split="train",
                assay_method=m_rad,
                provenance={"study_id": "study_a"},
            )
        )
    for idx, (pep, val, st) in enumerate((("NLVPMVATV", 5.0, "s1"), ("GILGFVFTL", 250.0, "s2"))):
        rows.append(
            Observation(
                f"hl_{idx}",
                "stability",
                "half_life",
                pep,
                (mhc_i,),
                value=val,
                qualifier="=",
                unit="min",
                split="train",
                provenance={"study": st},
            )
        )

    opt_full = torch.optim.SGD(m_full.parameters(), lr=0.0)
    opt_mb = torch.optim.SGD(m_mb.parameters(), lr=0.0)
    famo_full = FAMOBalancer()
    famo_mb = FAMOBalancer()

    common = dict(
        normalization="famo",
        elution_listwise_weight=0.30,
        elution_listwise_temp=1.0,
        quant_pairwise_rank_weight=0.25,
        quant_pairwise_min_diff=0.5,
        quant_pairwise_same_assay=True,
    )
    res_full = train_step(
        m_full,
        opt_full,
        rows,
        scales,
        famo_balancer=famo_full,
        micro_batch_max_rows=None,
        **common,
    )
    res_mb = train_step(
        m_mb,
        opt_mb,
        rows,
        scales,
        famo_balancer=famo_mb,
        micro_batch_max_rows=8,
        **common,
    )
    parts_full = res_full["loss_parts"]
    parts_mb = res_mb["loss_parts"]

    assert parts_mb.get("micro_batches", 1) >= 2
    assert parts_mb["elution_listwise_bags"] == parts_full["elution_listwise_bags"] == 3
    assert parts_mb["quant_pairwise_rank_pairs"] == parts_full["quant_pairwise_rank_pairs"] > 0
    assert float(res_mb["loss"]) == pytest.approx(float(res_full["loss"]), abs=1e-4)
    assert float(parts_mb["primary"]) == pytest.approx(float(parts_full["primary"]), abs=1e-4)
    for fk, fw in famo_full.weights().items():
        assert famo_mb.weights()[fk] == pytest.approx(fw, abs=1e-5)

    # Strict parameter-by-parameter gradient parity across the entire network
    max_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_mb.named_parameters(), strict=True):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad presence mismatch on {n1}"
        diff = float((p1.grad - p2.grad).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-4, f"max gradient diff {max_diff} exceeded 1e-4"
