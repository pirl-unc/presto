"""Unit & exact-parity tests for Async Shared-Bank 50:1 Negative Engine & Hard-Decoy Replay."""

from __future__ import annotations

import random
from typing import Any

import pytest
import torch

from presto.data.modular import (
    Component,
    Context,
    Exposure,
    MHCInput,
    Observation,
)
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine
from presto.training.train_v8 import build_v8_optimizer, train_step_v8


def _tiny_proteome() -> dict[str, str]:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(2026)
    out: dict[str, str] = {}
    for i in range(40):
        out[f"P{i:03d}"] = "".join(rng.choice(aa) for _ in range(180))
    return out


def _make_mhc_catalog() -> tuple[MHCInput, MHCInput, MHCInput, MHCInput]:
    g1_a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2_a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
        "QRTD"
    )
    g1_b = (
        "GSHSMRYFYTAMSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIFKTNTQTDRESLRNLRGYYNQSEA"
    )
    g2_b = (
        "GSHTLQSMYGCDVGPDGRLLRGHNQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAARVAEQDRAYLEGTCVEWLRRYLENGKDTL"
        "ERAD"
    )
    g1_d = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_d = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRR"
    )
    g1_q = "EDIVADHVASCGVNLYQFYGPSGQYTHEFDGDEEFYVDLERKETAWRWPEFSKFGGFDPQGALRNMAVAKHNLNIMIKRYNSTAATN"
    g2_q = (
        "RDSPEDFVYQFKGLCYFTNGTERVRGVTRHIYNREEYVRFDSDVGVYRAVTPQGRPVAEYWNSQKEVLERTRAELDTVCRHNYQLELRT"
        "TLQRR"
    )
    return (
        MHCInput(mhc_class="I", groove1=g1_a, groove2=g2_a, grooves_on_same_chain=True),
        MHCInput(mhc_class="I", groove1=g1_b, groove2=g2_b, grooves_on_same_chain=True),
        MHCInput(mhc_class="II", groove1=g1_d, groove2=g2_d, grooves_on_same_chain=False),
        MHCInput(mhc_class="II", groove1=g1_q, groove2=g2_q, grooves_on_same_chain=False),
    )


def _make_sample_rows() -> list[Observation]:
    a02, b08, dr1, dq3 = _make_mhc_catalog()
    return [
        # Monoallelic Class I positive with DDA orbitrap + flanks + expression
        Observation(
            observation_id="pos_c1_mono",
            endpoint="elution_observation",
            source="unit_test",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="melanoma",
                source_n="KLTN",
                source_c="TVPS",
                source_expression=45.0,
                source_expression_unit="tpm",
                source_localization="cytosol",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
        ),
        # Polyallelic 2-allele Class I positive with IFN-gamma + DIA
        Observation(
            observation_id="pos_c1_poly",
            endpoint="elution_observation",
            source="unit_test",
            peptide="NLVPMVATV",
            mhc=(a02, b08),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="b_cell",
                cytokines={
                    "IFNG": Exposure(state="present", dose=10.0, unit="ng/mL", duration_hours=24.0)
                },
                components={"ERAP1": Component(state="lost")},
                source_n="AAAA",
                source_c="GGGG",
                source_localization="membrane",
                ms_assay={"acquisition_scheme": "dia", "alkylation_state": "unalkylated"},
            ),
        ),
        # Polyallelic Class II positive with missing flanks (tests mirror_parent_flank_missingness)
        Observation(
            observation_id="pos_c2_poly",
            endpoint="elution_observation",
            source="unit_test",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1, dq3),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="dendritic_cell",
                source_n="",
                source_c="",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "open_cysteinylation"},
            ),
        ),
        # Exogenous peptide-pulsed Class I positive (delivery="peptide")
        Observation(
            observation_id="pos_c1_exog",
            endpoint="elution_observation",
            source="unit_test",
            peptide="ELAGIGILTV",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(
                delivery="peptide",
                source_n="MMMM",
                source_c="VVVV",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
        ),
    ]


def _make_model(*, use_erap: bool = False) -> PrestoV8:
    cfg = PrestoV8Config.from_flat(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        groove_topology_dropout_p=0.0,
        groove_grid_mode="imgt_groove87",
        dedicated_ms_encoder=True,
        use_mechanistic_erap_module=use_erap,
    )
    model = PrestoV8(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("fused", [True, False])
def test_replay_commits_once_after_successful_update(monkeypatch, fused: bool) -> None:
    from unittest.mock import Mock
    from presto.training import step

    model = _make_model()
    rows = _make_sample_rows()
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(sampler, k_neg=16, k_hard=4, bank_size_per_class=24)
    bank = engine.build_collated_bank(
        rows, model, random.Random(303), step=1, total_steps=100, training=False
    )
    assert bank is not None
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    publish = Mock(return_value=3)
    monkeypatch.setattr(engine, "update_hard_cache_from_scores", publish)

    def attempt():
        return train_step_v8(
            model,
            optimizer,
            rows,
            shared_bank_batch=bank,
            shared_bank_engine=engine,
            fuse_shared_bank_phase_a=fused,
        )

    oom = Mock(side_effect=torch.OutOfMemoryError("out of memory"))
    with monkeypatch.context() as m:
        m.setattr(step, "stage_grad_norms", oom)
        with pytest.raises(torch.OutOfMemoryError):
            attempt()
    publish.assert_not_called()
    with monkeypatch.context() as m:
        m.setattr(optimizer, "step", oom)
        with pytest.raises(RuntimeError, match="unsafe to retry") as failure:
            attempt()
        assert isinstance(failure.value.__cause__, torch.OutOfMemoryError)
    publish.assert_not_called()
    assert attempt()["sb_hard_pushed"] == 3
    publish.assert_called_once()
    assert publish.call_args.args[0] is bank
    assert not publish.call_args.args[1].requires_grad


def test_scaled_overflow_backs_off_without_committing_an_update() -> None:
    from presto.training.step import GradientOverflow, _apply_optimizer_step

    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=0.25, momentum=0.9)
    scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
    scaler.scale(parameter).backward()
    assert parameter.grad is not None
    parameter.grad.fill_(torch.inf)
    scaler.unscale_(optimizer)
    with pytest.raises(GradientOverflow):
        _apply_optimizer_step(optimizer, scaler, {"loss_total": 1.0, "gnorm": torch.inf})
    assert not optimizer.state and parameter.grad is None and parameter.item() == 1.0
    assert scaler.get_scale() == 2.0
    scaler.scale(parameter).backward()
    scaler.unscale_(optimizer)
    _apply_optimizer_step(optimizer, scaler, {"loss_total": 1.0, "gnorm": 1.0})
    assert parameter.item() == 0.75


def test_split_affinity_metric_is_invariant_to_class_isolated_chunks() -> None:
    from dataclasses import replace
    from presto.training.losses import _build_v8_plan, _compute_v8_chunk

    model = _make_model()
    rows = [
        Observation(
            observation_id=f"aff{i}",
            endpoint="ic50",
            source="unit_test",
            peptide="ACDEFGHIK" if i == 0 else "ACDEFGHIKLMNP",
            mhc=(mhc,),
            value=50.0,
            unit="nM",
            qualifier="=",
        )
        for i, mhc in enumerate(_make_mhc_catalog()[::2])
    ]
    first, second = rows
    first = replace(first, provenance={"study_id": "paired"})
    rows = [
        first,
        second,
        replace(first, observation_id="missing", value=None),
        replace(first, observation_id="censored", value=2000.0, qualifier=">"),
        replace(
            second,
            observation_id="binary",
            endpoint="qualitative_binding",
            unit="binary",
            value=1.0,
        ),
        replace(first, observation_id="paired", peptide="ALKEFGHIK", value=800.0),
    ]
    plan = _build_v8_plan(rows, split_affinity_by_class=True)
    assert plan.aff_pair_groups_i == 1
    total, full = _compute_v8_chunk(model, rows, plan)
    total.backward()
    expected = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert expected
    model.zero_grad(set_to_none=True)
    parts = []
    for indices in ((0, 2, 3, 5), (1, 4)):
        loss, metrics = _compute_v8_chunk(model, [rows[i] for i in indices], plan)
        loss.backward()
        parts.append(metrics)
    for name, p in model.named_parameters():
        if name in expected:
            torch.testing.assert_close(p.grad, expected[name], rtol=2e-4, atol=2e-5)
    for key in ("loss_total", "loss_affinity_i", "loss_affinity_ii", "loss_affinity"):
        assert sum(part.get(key, 0.0) for part in parts) == pytest.approx(
            full[key], rel=1e-4, abs=1e-5
        )


def test_invalid_shared_bank_slots_never_contribute_to_loss_or_gradients() -> None:
    from presto.training.losses import _compute_shared_bank_elution_terms

    neg = torch.tensor([[0.0, float("nan")], [float("inf"), 0.0]], requires_grad=True)
    values = {
        "neg_obs_logits": neg,
        "pos_neg_valid": torch.tensor([[True, False], [False, False]]),
        "pos_neg_weight": torch.tensor([[1.0, 1.0], [float("nan"), 1.0]]),
    }
    bce, ranking = _compute_shared_bank_elution_terms(
        torch.zeros(2), values, neg_focal_gamma=1.5, elution_listwise_weight=0.25
    )
    assert ranking is not None
    torch.testing.assert_close(bce, torch.log(torch.tensor(2.0)) * 0.5**1.5)
    torch.testing.assert_close(ranking, torch.log(torch.tensor(2.0)))
    (bce + ranking).backward()
    assert neg.grad is not None and torch.isfinite(neg.grad).all()
    assert not neg.grad[~values["pos_neg_valid"]].any()


def test_shared_bank_exact_parity_with_independent_forward_batch() -> None:
    """Every [N_pos, K_neg] shared-bank score must match independent forward_batch (<1e-5)."""
    for use_erap in (False, True):
        torch.manual_seed(17)
        model = _make_model(use_erap=use_erap)
        rows = _make_sample_rows()
        otf = OnTheFlyElutionDecoySampler(
            proteins_by_id=_tiny_proteome(),
            k_uniform=4,
            k_same_protein=0,
            k_hard=0,
            apply_to_all_elution_positives=True,
        )
        engine = SharedBankNegativeEngine(
            otf,
            k_neg=12,
            k_hard=4,
            bank_size_per_class=24,
            n_disjoint_sets=8,
        )
        coll = collate_observations_to_v8_batch(rows, model, training=False)
        sb = engine.build_collated_bank(
            rows, model, random.Random(101), step=1, total_steps=100, training=False
        )
        assert sb is not None

        with torch.no_grad():
            main_out = model.forward_collated(coll, return_shared_bank_cache=True)
            sb_out = model.forward_shared_bank_decoys(sb, main_out=main_out)
        assert getattr(model, "_last_bind_used_bkt_gather", False) is True
        u_pair_lens = [len(p[0]) for p in sb.binding.unique_pairs]
        assert u_pair_lens == sorted(u_pair_lens), "unique_pairs must be length-sorted"

        # Materialize the exact same decoy Observations independently and score via forward_batch
        indep_obs: list[Observation] = []
        slot_coords: list[tuple[int, int]] = []
        n_pos = int(sb.pos_row_indices.numel())
        k_neg = int(sb.k_neg)
        # Reconstruct exact decoy per (slot, j) from cand_pres_idx
        pres_dctx = sb.pres_dctx_idx.tolist()
        dctx_dec = sb.dctx_decoy_idx.tolist()
        dctx_expr = sb.dctx_expr_vals.squeeze(-1).tolist()
        slot_to_dctx: dict[tuple[int, int], int] = {}
        for ps, ns, pri in zip(
            sb.cand_pos_slot.tolist(),
            sb.cand_neg_slot.tolist(),
            sb.cand_pres_idx.tolist(),
            strict=True,
        ):
            slot_to_dctx[(ps, ns)] = pres_dctx[pri]

        for slot_i in range(n_pos):
            p_row = rows[int(sb.pos_row_indices[slot_i].item())]
            for j in range(k_neg):
                if not bool(sb.pos_neg_valid[slot_i, j].item()):
                    continue
                dci = slot_to_dctx[(slot_i, j)]
                dec_e = sb.unique_decoys[dctx_dec[dci]]
                expr_v = dctx_expr[dci]
                p_ctx = p_row.context
                indep_obs.append(
                    Observation(
                        observation_id=f"ref:{slot_i}:{j}",
                        endpoint="elution_observation",
                        source="ref",
                        peptide=dec_e.peptide,
                        mhc=p_row.mhc,
                        value=0.0,
                        unit="binary",
                        context=Context(
                            cell_type=p_ctx.cell_type,
                            cell_type_override=p_ctx.cell_type_override,
                            components=p_ctx.components,
                            component_overrides=p_ctx.component_overrides,
                            cytokines=p_ctx.cytokines,
                            cytokine_overrides=p_ctx.cytokine_overrides,
                            interventions=p_ctx.interventions,
                            intervention_overrides=p_ctx.intervention_overrides,
                            delivery=p_ctx.delivery,
                            enzyme=p_ctx.enzyme,
                            source_n=dec_e.source_n,
                            source_c=dec_e.source_c,
                            n_terminus=dec_e.n_terminus,
                            c_terminus=dec_e.c_terminus,
                            source_expression=expr_v if expr_v > 0.0 else None,
                            source_expression_unit="log1p_tpm",
                            source_localization=(
                                dec_e.source_localization or p_ctx.source_localization
                            ),
                            ms_assay=p_ctx.ms_assay,
                        ),
                        provenance=p_row.provenance,
                    )
                )
                slot_coords.append((slot_i, j))

        with torch.no_grad():
            ref_out = model.forward_batch(indep_obs, compute_receptors=False)
        ref_obs_mu = ref_out["row_obs_mu"]
        ref_pres_mu = ref_out["row_pres_mu"]
        max_obs_err = 0.0
        max_pres_err = 0.0
        for idx, (slot_i, j) in enumerate(slot_coords):
            e_obs = float((sb_out["neg_obs_logits"][slot_i, j] - ref_obs_mu[idx]).abs().item())
            e_pres = float((sb_out["neg_pres_logits"][slot_i, j] - ref_pres_mu[idx]).abs().item())
            max_obs_err = max(max_obs_err, e_obs)
            max_pres_err = max(max_pres_err, e_pres)
        assert max_obs_err < 1e-5, f"use_erap={use_erap} max_obs_err={max_obs_err}"
        assert max_pres_err < 1e-5, f"use_erap={use_erap} max_pres_err={max_pres_err}"


def test_rotating_disjoint_sets_zero_overlap_and_zero_pass_hard_replay() -> None:
    """Consecutive rotating negative sets are disjoint and zero-pass replay feeds step 2."""
    torch.manual_seed(29)
    model = _make_model(use_erap=False)
    rows = _make_sample_rows()
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(
        otf,
        k_neg=50,
        k_hard=8,
        bank_size_per_class=64,
        n_disjoint_sets=8,
    )

    # Check disjoint protein coverage across consecutive rotating sets
    b1 = engine._draw_rotating_bank(
        "I", "default", random.Random(1), set_idx=0, target_size=32, exclude_il=set()
    )
    b2 = engine._draw_rotating_bank(
        "I", "default", random.Random(2), set_idx=1, target_size=32, exclude_il=set()
    )
    pids1 = {e.protein_id for e in b1}
    pids2 = {e.protein_id for e in b2}
    assert pids1 and pids2 and pids1.isdisjoint(pids2)

    # Step 1: cache starts empty (0 hard assigned), train_step_v8 updates cache with 0 extra pass
    opt = build_v8_optimizer(model, lr=1e-3)
    sb1 = engine.build_collated_bank(rows, model, random.Random(11), step=1, total_steps=100)
    assert sb1 is not None
    assert sb1.n_hard_assigned == 0
    assert sb1.n_fresh_assigned == len(rows) * 50

    coll1 = collate_observations_to_v8_batch(rows, model, training=True)
    m1 = train_step_v8(
        model,
        opt,
        rows,
        collated_batch=coll1,
        shared_bank_batch=sb1,
        shared_bank_engine=engine,
        neg_focal_gamma=0.0,
        elution_listwise_weight=0.25,
    )
    assert m1["sb_hard_pushed"] > 0
    assert engine.hard_cache.stats()["cached_alleles"] == 4
    assert engine.hard_cache.stats()["cached_entries"] > 0
    assert m1["loss_sb_infonce"] > 0.0

    # Verify gradients flowed cleanly into binding, processing, presentation, and MS backbone
    assert model.q0_sliding_head is not None
    assert model.ms_backbone is not None
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 0
        for p in model.q0_sliding_head.parameters()
    )
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 0
        for p in model.pres_interact.parameters()
    )
    assert any(
        p.grad is not None and float(p.grad.abs().max()) > 0 for p in model.ms_backbone.parameters()
    )

    # Step 2: async CPU worker automatically mixes replayed hard decoys + fresh rotating bank!
    sb2 = engine.build_collated_bank(rows, model, random.Random(12), step=2, total_steps=100)
    assert sb2 is not None
    assert sb2.set_idx == 1
    assert sb2.n_hard_assigned > 0
    assert sb2.n_hard_assigned + sb2.n_fresh_assigned == len(rows) * 50
    # Verify NO batch positive leaked into any decoy slot
    pos_ils = {r.peptide.replace("I", "L") for r in rows}
    assert all(e.il_key not in pos_ils for e in sb2.unique_decoys)


def test_conformer_sequence_encoder_bucket_invariance_and_grads() -> None:
    """Conformer depthwise conv (k=3, k=5) is invariant to FixedBucketPadder pad width."""
    from presto.models.encoders import ConformerConvModule, SequenceEncoder

    for k in (3, 5):
        torch.manual_seed(41 + k)
        enc = SequenceEncoder(
            d_model=64,
            n_layers=2,
            n_heads=4,
            d_ff=128,
            dropout=0.0,
            vocab_size=21,
            conformer_kernel_size=k,
        )
        # Non-zero init pw_out to genuinely exercise conv receptive field across boundaries
        assert enc.conformer_convs is not None
        for blk in enc.conformer_convs:
            assert isinstance(blk, ConformerConvModule)
            torch.nn.init.normal_(blk.pw_out.weight, std=0.1)
        enc.eval()
        # Same 9-mer padded to bucket width 16 vs bucket width 32
        x16 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9] + [0] * 7], dtype=torch.long)
        x32 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9] + [0] * 23], dtype=torch.long)
        with torch.no_grad():
            p16, h16 = enc(x16)
            p32, h32 = enc(x32)
        assert float((p16 - p32).abs().max().item()) < 1e-5
        assert float((h16[:, :9] - h32[:, :9]).abs().max().item()) < 1e-5

        enc.train()
        p_tr, _ = enc(x16)
        p_tr.sum().backward()
        assert any(
            p.grad is not None and float(p.grad.abs().max()) > 0
            for p in enc.conformer_convs.parameters()
        )


def test_chunked_checkpointed_shared_bank_and_multichunk_train_step_exact_parity() -> None:
    """Chunked/checkpointed shared-bank matches unchunked (<1e-5) and runs when len(chunks)>1."""
    torch.manual_seed(73)
    model_ref = _make_model(use_erap=False)
    model_chk = _make_model(use_erap=False)
    model_chk.load_state_dict(model_ref.state_dict())

    rows = _make_sample_rows()
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(
        otf,
        k_neg=16,
        k_hard=4,
        bank_size_per_class=24,
        n_disjoint_sets=8,
    )
    sb = engine.build_collated_bank(
        rows, model_ref, random.Random(303), step=1, total_steps=100, training=False
    )
    assert sb is not None
    assert sb.pos_collated is not None

    # 1. Forward + backward parity between unchunked and pair/pres-chunked checkpointed pass
    model_ref.train()
    model_chk.train()
    out_pos_ref = model_ref.forward_collated(sb.pos_collated, return_shared_bank_cache=True)
    sb_ref = model_ref.forward_shared_bank_decoys(
        sb, main_out=out_pos_ref, cache_indexed_by_pos_slot=True
    )
    out_pos_chk = model_chk.forward_collated(sb.pos_collated, return_shared_bank_cache=True)
    sb_chk = model_chk.forward_shared_bank_decoys(
        sb,
        main_out=out_pos_chk,
        cache_indexed_by_pos_slot=True,
        pair_chunk_size=7,
        pres_chunk_size=11,
    )
    assert getattr(model_chk, "_last_bind_used_bkt_gather", False) is True
    assert (
        float((sb_ref["neg_obs_logits"] - sb_chk["neg_obs_logits"]).detach().abs().max().item())
        < 1e-5
    )
    assert (
        float((sb_ref["neg_pres_logits"] - sb_chk["neg_pres_logits"]).detach().abs().max().item())
        < 1e-5
    )
    sb_ref["neg_obs_logits"].sum().backward()
    # Force replay after an unrelated encoding. The diagnostic must be set anew.
    model_chk._encode_all(["ACDEFG"])
    model_chk._last_bind_used_bkt_gather = False
    sb_chk["neg_obs_logits"].sum().backward()
    assert getattr(model_chk, "_last_bind_used_bkt_gather", False) is True
    max_rel_diff = 0.0
    for (n1, p1), (_n2, p2) in zip(
        model_ref.named_parameters(), model_chk.named_parameters(), strict=True
    ):
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, f"grad mismatch on {n1}"
        torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=1e-5)
        rel_d = float((p1.grad - p2.grad).abs().max().item()) / max(
            1.0, float(p1.grad.abs().max().item())
        )
        max_rel_diff = max(max_rel_diff, rel_d)
    assert max_rel_diff < 1e-5, f"chunked checkpoint rel grad diff={max_rel_diff}"

    # 2. Regression test: train_step_v8 with micro_batch_max_rows=2 (forces len(chunks)=2)
    # MUST still execute Phase B shared-bank 16:1 and match single-chunk losses (<1e-4)!
    model_single = _make_model(use_erap=False)
    model_multi = _make_model(use_erap=False)
    model_multi.load_state_dict(model_single.state_dict())
    opt_s = build_v8_optimizer(model_single, lr=1e-3)
    opt_m = build_v8_optimizer(model_multi, lr=1e-3)
    coll = collate_observations_to_v8_batch(rows, model_single, training=True)
    engine_m = SharedBankNegativeEngine(
        otf,
        k_neg=16,
        k_hard=4,
        bank_size_per_class=24,
        n_disjoint_sets=8,
    )

    m_single = train_step_v8(
        model_single,
        opt_s,
        rows,
        collated_batch=coll,
        shared_bank_batch=sb,
        shared_bank_engine=engine,
        micro_batch_max_rows=0,
        neg_focal_gamma=0.0,
        elution_listwise_weight=0.25,
    )
    m_multi = train_step_v8(
        model_multi,
        opt_m,
        rows,
        collated_batch=coll,
        shared_bank_batch=sb,
        shared_bank_engine=engine_m,
        micro_batch_max_rows=2,
        neg_focal_gamma=0.0,
        elution_listwise_weight=0.25,
    )
    assert m_multi["sb_k_neg"] == 16.0
    assert m_multi["loss_sb_infonce"] > 0.0
    assert m_multi["sb_hard_pushed"] > 0.0
    assert abs(m_single["loss_elution"] - m_multi["loss_elution"]) < 1e-4
    assert abs(m_single["loss_total"] - m_multi["loss_total"]) < 1e-4
    assert abs(m_single["loss_sb_infonce"] - m_multi["loss_sb_infonce"]) < 1e-4
    # Parameter updates must match between single-chunk and 2-chunk micro-batched steps!
    # (Exclude shift-invariant softmax energy biases whose exact gradient is 0.0 and whose ~1e-9
    # FP32 rounding jitter gets amplified by AdamW's 1/(|g| + 1e-8) normalization.)
    max_param_diff = max(
        float((p1.detach() - p2.detach()).abs().max().item())
        for (n1, p1), (_n2, p2) in zip(
            model_single.named_parameters(), model_multi.named_parameters(), strict=True
        )
        if not n1.endswith("energy_head.bias")
    )
    max_grad_diff = max(
        float((p1.grad - p2.grad).abs().max().item())
        for (_, p1), (_, p2) in zip(
            model_single.named_parameters(), model_multi.named_parameters(), strict=True
        )
        if p1.grad is not None and p2.grad is not None
    )
    assert max_grad_diff < 1e-6, f"single vs multi-chunk grad diff={max_grad_diff}"
    assert max_param_diff < 2e-4, f"single vs multi-chunk param diff={max_param_diff}"


def test_shared_bank_zero_double_flank_dropout_and_exact_bce_odds_scaling() -> None:
    """Verify exact N/C flank mirroring (zero double-drop) & K_neg-invariant BCE scale."""
    torch.manual_seed(91)
    model = _make_model(use_erap=False)
    rows = _make_sample_rows()
    # Configure otf with matched_flank_dropout_p=0.25 & matched_expression_dropout_p=0.50:
    # otf.augment_batch already dropped parent flanks/expression, so SharedBank MUST NOT drop a
    # second time on decoys (preventing missing-flank shortcuts!).
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=6,
        k_same_protein=0,
        k_hard=0,
        matched_flank_dropout_p=0.25,
        matched_expression_dropout_p=0.50,
        apply_to_all_elution_positives=True,
    )
    from dataclasses import replace

    # Give row 0 both flanks, row 1 N-only flank, row 2 no flanks, row 3 C-only flank
    r0, r1, r2, r3 = rows
    r1_n_only = replace(r1, context=replace(r1.context, source_n="AAAA", source_c=""))
    r3_c_only = replace(r3, context=replace(r3.context, source_n="", source_c="VVVV"))
    test_rows = [r0, r1_n_only, r2, r3_c_only]

    engine50 = SharedBankNegativeEngine(
        otf, k_neg=50, k_hard=8, bank_size_per_class=56, n_disjoint_sets=4, n_sub_banks=4
    )
    sb50 = engine50.build_collated_bank(
        test_rows, model, random.Random(5), step=1, total_steps=100, training=True
    )
    assert sb50 is not None
    # Verify EVERY decoy mirrors its parent's exact (has_n, has_c) missingness AND
    # source_localization (0 double-drops, 0 loc==0 shortcut leak!)
    from presto.models.presto_v8 import _LOC_TO_IDX

    pres_dctx = sb50.pres_dctx_idx.tolist()
    dctx_dec = sb50.dctx_decoy_idx.tolist()
    dctx_loc = sb50.dctx_loc_ids.tolist()
    for ps, pri in zip(sb50.cand_pos_slot.tolist(), sb50.cand_pres_idx.tolist(), strict=True):
        parent = test_rows[int(sb50.pos_row_indices[ps].item())]
        dci = pres_dctx[pri]
        dec_e = sb50.unique_decoys[dctx_dec[dci]]
        if parent.context.source_n:
            assert dec_e.source_n or dec_e.n_terminus, "Double N-flank drop detected on decoy!"
        else:
            assert dec_e.source_n == "" and not dec_e.n_terminus
        if parent.context.source_c:
            assert dec_e.source_c or dec_e.c_terminus, "Double C-flank drop detected on decoy!"
        else:
            assert dec_e.source_c == "" and not dec_e.c_terminus
        p_loc = str(parent.context.source_localization or "")
        exp_loc_id = int(_LOC_TO_IDX[p_loc]) + 1 if p_loc in _LOC_TO_IDX else 0
        assert dctx_loc[dci] == exp_loc_id, (
            f"source_localization shortcut leak: decoy loc={dctx_loc[dci]} != parent {exp_loc_id}"
        )

    # Verify exact K_neg-invariance of BCE scale across K_neg = 50 vs K_neg = 64 (no 5x blowup!):
    # At constant zero logits, bce_only must match across K_neg=50 and K_neg=64 (<1e-3) and sit
    # cleanly near ln(2) (~0.6-0.75) rather than exploding to 3.8-4.9!
    bce_by_k: dict[int, float] = {}
    for k_val, b_val in ((50, 56), (64, 70)):
        torch.manual_seed(99)
        m_zero = _make_model(use_erap=False)
        with torch.no_grad():
            for p in m_zero.readout.parameters():
                p.zero_()
            m_zero.pres_kd_slope_raw.fill_(-20.0)
            m_zero.pres_proc_scale_raw.fill_(-20.0)
        eng_k = SharedBankNegativeEngine(
            otf, k_neg=k_val, k_hard=8, bank_size_per_class=b_val, n_disjoint_sets=4, n_sub_banks=4
        )
        sb_k = eng_k.build_collated_bank(
            test_rows, m_zero, random.Random(9), step=1, total_steps=100, training=False
        )
        assert sb_k is not None
        opt_k = build_v8_optimizer(m_zero, lr=1e-4)
        mk = train_step_v8(
            m_zero,
            opt_k,
            test_rows,
            shared_bank_batch=sb_k,
            shared_bank_engine=eng_k,
            neg_focal_gamma=0.0,
            elution_listwise_weight=0.25,
        )
        bce_only = mk["loss_elution"] - 0.25 * mk["loss_sb_infonce"]
        assert 0.50 < bce_only < 0.85, f"k_neg={k_val} BCE scale blowup: bce_only={bce_only:.4f}"
        bce_by_k[k_val] = bce_only
    assert abs(bce_by_k[50] - bce_by_k[64]) < 1e-2, f"K_neg BCE drift: {bce_by_k}"


def test_shared_bank_parent_length_matching_and_aimd_transient_recovery() -> None:
    """Wave-J unified_lengths=5..40 keeps 55% exact parent-length decoys & length-sorted pairs."""
    from presto.training.v8_helpers import AdaptiveMicrobatchController

    torch.manual_seed(131)
    model = _make_model(use_erap=False)
    rows = _make_sample_rows()
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(),
        k_uniform=6,
        k_same_protein=0,
        k_hard=0,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=0.55,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(
        otf,
        k_neg=50,
        k_hard=8,
        bank_size_per_class=56,
        n_disjoint_sets=4,
        n_sub_banks=2,
    )
    sb = engine.build_collated_bank(
        rows, model, random.Random(77), step=1, total_steps=100, training=True
    )
    assert sb is not None
    # Pairs must be monotonically length-sorted for tight max_p chunking AND cover 30..40-mers
    # (regression guard against ascending-length prefix truncation at ~26-mers!).
    u_lens = [len(p[0]) for p in sb.binding.unique_pairs]
    assert u_lens == sorted(u_lens)
    assert any(ln >= 30 for ln in u_lens), f"30+mers missing from broad bank: max_len={max(u_lens)}"

    # Every positive must receive ~55% exact parent-length decoys + broad 5..40 coverage
    pres_dctx = sb.pres_dctx_idx.tolist()
    dctx_dec = sb.dctx_decoy_idx.tolist()
    slot_decoy_lens: dict[tuple[int, int], int] = {}
    for ps, ns, pri in zip(
        sb.cand_pos_slot.tolist(),
        sb.cand_neg_slot.tolist(),
        sb.cand_pres_idx.tolist(),
        strict=True,
    ):
        slot_decoy_lens[(ps, ns)] = len(sb.unique_decoys[dctx_dec[pres_dctx[pri]]].peptide)

    for slot_i in range(int(sb.pos_row_indices.numel())):
        parent = rows[int(sb.pos_row_indices[slot_i].item())]
        p_len = len(parent.peptide)
        lens_i = [
            slot_decoy_lens[(slot_i, j)]
            for j in range(sb.k_neg)
            if bool(sb.pos_neg_valid[slot_i, j].item())
        ]
        n_exact = sum(1 for ln in lens_i if ln == p_len)
        n_other = len(lens_i) - n_exact
        assert n_exact >= 24, f"slot={slot_i} len={p_len} got only {n_exact}/50 exact-length decoys"
        assert n_other >= 15, (
            f"slot={slot_i} len={p_len} lost broad length-cliff decoys ({n_other})"
        )

    # Verify AIMD recovers from a transient compile-warmup VRAM spike (>88%) without latching
    ctrl = AdaptiveMicrobatchController(10240, min_cap=64, max_cap=16384, probe_interval=2)
    c_shrunk = ctrl.on_step_ok(
        peak_vram_gb=72.0, total_vram_gb=79.2, batch_rows=13346, micro_batches=2
    )
    assert c_shrunk < 10240
    assert ctrl.max_safe_cap == 16384
    ctrl.on_step_ok(peak_vram_gb=42.0, total_vram_gb=79.2, batch_rows=13346, micro_batches=2)
    c_recovered = ctrl.on_step_ok(
        peak_vram_gb=42.0, total_vram_gb=79.2, batch_rows=13346, micro_batches=2
    )
    assert c_recovered > c_shrunk
    # Real OOM still permanently latches max_safe_cap
    c_oom = ctrl.on_oom()
    assert ctrl.max_safe_cap == c_oom


def test_residue_buckets_survive_intervening_encode_and_match_plain_mapping() -> None:
    torch.manual_seed(31)
    model = _make_model().eval()
    a, b, d, q = _make_mhc_catalog()
    sequences = ["A" * 8, "G" * 21, "A" * 8, "C" * 11]
    pairs = [
        (seq, mhc.groove1, mhc.groove2, mhc.grooves_on_same_chain)
        for seq, mhc in zip(sequences, (a, d, b, q), strict=True)
    ]
    mhc_seqs = [g for p in pairs for g in (p[1], p[2])]
    pooled, states = model._encode_all(sequences, aux_seqs=mhc_seqs)
    assert len(states.buckets) > 1
    model._encode_all(["ACDEFG"])
    fast = model._encode_binding_pairs(pairs, pooled, states)["z_bind"]
    assert model._last_bind_used_bkt_gather
    reference = model._encode_binding_pairs(pairs, pooled, dict(states))["z_bind"]
    assert not model._last_bind_used_bkt_gather
    torch.testing.assert_close(fast, reference)
    grad = torch.randn_like(fast)
    torch.testing.assert_close(
        torch.autograd.grad(fast, states.buckets, grad, retain_graph=True),
        torch.autograd.grad(reference, states.buckets, grad),
    )


def test_fused_aux_and_phase_a_shared_bank_exact_loss_and_gradient_parity() -> None:
    """Fused Phase-A Shared-Bank + TCR + enzyme + fast-MS + collated Phase 1/2 matches legacy."""
    import copy

    from presto.training import train_v8 as tv8
    from presto.training.allele_swap import AlleleSwapGroup

    torch.manual_seed(99)
    a02, b08, dr1, dq3 = _make_mhc_catalog()
    cfg = PrestoV8Config.from_flat(
        d_model=32,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
        groove_grid_mode="binding_groove",
        groove_topology_dropout_p=0.0,
        charge_dropout_p=0.0,
        direct_bilinear_rank=4,
        dedicated_ms_encoder=True,
    )
    model_fused = PrestoV8(cfg)
    model_ref = copy.deepcopy(model_fused)

    # Rich batch activating EVERY objective simultaneously
    rows = list(_make_sample_rows())
    # Affinity + crystal core_align
    rows.extend(
        [
            Observation(
                observation_id="aff_c1_a",
                endpoint="ic50",
                source="aff_s",
                peptide="GILGFVFTL",
                mhc=(a02,),
                value=25.0,
                unit="nM",
                qualifier="=",
                provenance={"core_start": 0, "core_end": 9, "is_crystal": True},
            ),
            Observation(
                observation_id="aff_c2_a",
                endpoint="ic50",
                source="aff_s",
                peptide="PKYVKQNTLKLAT",
                mhc=(dr1,),
                value=80.0,
                unit="nM",
                qualifier="=",
                provenance={"crystal_register": {"core_start": 2, "core_9mer": "YVKQNTLKL"}},
            ),
            # Paired TCR rows (activates tcr_infonce + coreceptor_swap!)
            Observation(
                observation_id="tcr_1",
                endpoint="tcr_binding",
                source="vdj",
                peptide="GILGFVFTL",
                mhc=(a02,),
                tcr_a="CAVSESPFGNEKLTF",
                tcr_b="CASSIRSSYEQYF",
                value=1.0,
                unit="binary",
                context=Context(coreceptor="CD8", delivery="preformed_pmhc"),
            ),
            Observation(
                observation_id="tcr_2",
                endpoint="tcell_response",
                source="vdj",
                peptide="NLVPMVATV",
                mhc=(b08,),
                tcr_a="CAASANNARLMF",
                tcr_b="CASSLAPGATNEKLFF",
                value=1.0,
                unit="binary",
                context=Context(coreceptor="CD8", delivery="endogenous"),
            ),
            Observation(
                observation_id="tcr_3",
                endpoint="tcell_response",
                source="vdj",
                peptide="PKYVKQNTLKLAT",
                mhc=(dr1,),
                tcr_a="CAVRDNYGQNFVF",
                tcr_b="CASSLGQAYEQYF",
                value=1.0,
                unit="binary",
                context=Context(coreceptor="CD4", delivery="endogenous"),
            ),
            # Cellular + lab enzyme rows (activates BOTH branches of enzyme_contrast!)
            Observation(
                observation_id="enz_prot",
                endpoint="proteasome_observation",
                source="mapp",
                peptide="GILGFVFTL",
                value=1.0,
                unit="binary",
                context=Context(enzyme="proteasome", source_n="KLTN", source_c="TVPS"),
            ),
            Observation(
                observation_id="enz_cat",
                endpoint="digest_observation",
                source="cat_s",
                peptide="PKYVKQNTLKLAT",
                value=1.0,
                unit="binary",
                context=Context(enzyme="cathepsin_s", source_n="AAAA", source_c="GGGG"),
            ),
            Observation(
                observation_id="lab_tryp",
                endpoint="bulk_observation",
                source="bulk_s",
                peptide="ELAGIGILTK",
                value=1.0,
                unit="binary",
                context=Context(enzyme="trypsin", source_n="KKKR", source_c="AAAD"),
            ),
            Observation(
                observation_id="lab_chymo",
                endpoint="bulk_observation",
                source="bulk_s",
                peptide="FLPSDFFPSF",
                value=1.0,
                unit="binary",
                context=Context(enzyme="chymotrypsin", source_n="WWFY", source_c="LMPG"),
            ),
        ]
    )

    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=_tiny_proteome(), k_uniform=2, k_hard=0, apply_to_all_elution_positives=True
    )
    eng_f = SharedBankNegativeEngine(
        otf, k_neg=6, k_hard=2, bank_size_per_class=12, n_disjoint_sets=4
    )
    eng_r = SharedBankNegativeEngine(
        otf, k_neg=6, k_hard=2, bank_size_per_class=12, n_disjoint_sets=4
    )
    sb_f = eng_f.build_collated_bank(rows, model_fused, random.Random(17), step=1, total_steps=10)
    sb_r = eng_r.build_collated_bank(rows, model_ref, random.Random(17), step=1, total_steps=10)
    assert sb_f is not None and sb_r is not None
    coll_f = collate_observations_to_v8_batch(rows, model_fused, compute_receptors=True)
    coll_r = collate_observations_to_v8_batch(rows, model_ref, compute_receptors=True)

    qad_pairs = [
        (
            Observation(
                observation_id="qad_1a",
                endpoint="ic50",
                source="qad",
                peptide="GILGFVFTL",
                mhc=(a02,),
                value=10.0,
                unit="nM",
            ),
            Observation(
                observation_id="qad_1b",
                endpoint="ic50",
                source="qad",
                peptide="GILGFVFTL",
                mhc=(b08,),
                value=5000.0,
                unit="nM",
            ),
        ),
        (
            Observation(
                observation_id="qad_2a",
                endpoint="ic50",
                source="qad",
                peptide="PKYVKQNTLKLAT",
                mhc=(dr1,),
                value=30.0,
                unit="nM",
            ),
            Observation(
                observation_id="qad_2b",
                endpoint="ic50",
                source="qad",
                peptide="PKYVKQNTLKLAT",
                mhc=(dq3,),
                value=8000.0,
                unit="nM",
            ),
        ),
    ]
    nested_pairs = [
        (
            Observation(
                observation_id="nest_s",
                endpoint="elution_observation",
                source="nest",
                peptide="YVKQNTLKL",
                mhc=(dr1,),
                value=1.0,
                unit="binary",
            ),
            Observation(
                observation_id="nest_l",
                endpoint="elution_observation",
                source="nest",
                peptide="PKYVKQNTLKLAT",
                mhc=(dr1,),
                value=1.0,
                unit="binary",
            ),
        ),
    ]
    as_groups = [
        AlleleSwapGroup(
            mhc=a02,
            positive_peptide="GILGFVFTL",
            negative_peptides=("NLVPMVATV", "ELAGIGILTV"),
            mhc_class="I",
        ),
        AlleleSwapGroup(
            mhc=dr1,
            positive_peptide="PKYVKQNTLKLAT",
            negative_peptides=("YVKQNTLKL", "GILGFVFTL"),
            mhc_class="II",
        ),
    ]
    apc_rows = [
        Observation(
            observation_id="apc_1",
            endpoint="elution_observation",
            source="apc",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(
                components={"ERAP1": Component(state="lost")},
                source_n="AAAA",
                source_c="GGGG",
            ),
            provenance={
                tv8.QUANT_CONTRAST_KEY: {
                    "target_log2_fc": -1.5,
                    "weight": 1.0,
                    "dataset_id": "test_apc",
                    "study_id": "s1",
                    "calibration_mode": "lfq_relative",
                    "plex_id": "p1",
                }
            },
        ),
        Observation(
            observation_id="apc_2",
            endpoint="elution_observation",
            source="apc",
            peptide="NLVPMVATV",
            mhc=(b08,),
            value=1.0,
            unit="binary",
            context=Context(
                components={"ERAP1": Component(state="lost")},
                source_n="KLTN",
                source_c="TVPS",
            ),
            provenance={
                tv8.QUANT_CONTRAST_KEY: {
                    "target_log2_fc": 1.2,
                    "weight": 1.0,
                    "dataset_id": "test_apc",
                    "study_id": "s1",
                    "calibration_mode": "lfq_relative",
                    "plex_id": "p1",
                }
            },
        ),
    ]
    fast_ms_rows = [
        Observation(
            observation_id="fp_bulk_pos",
            endpoint="bulk_observation",
            source="fp",
            peptide="ELAGIGILTK",
            value=1.0,
            unit="binary",
            context=Context(enzyme="trypsin", source_n="KKR", source_c="AAD"),
        ),
        Observation(
            observation_id="fp_bulk_neg",
            endpoint="bulk_observation",
            source="fp",
            peptide="VVVVVVVVVL",
            value=0.0,
            unit="binary",
            context=Context(enzyme="trypsin", source_n="AAA", source_c="GGG"),
        ),
        Observation(
            observation_id="fp_rt_1",
            endpoint="ms_quantity:retention_time",
            source="fp_rt",
            peptide="GILGFVFTL",
            value=42.0,
            unit="irt",
        ),
        Observation(
            observation_id="fp_rt_2",
            endpoint="ms_quantity:retention_time",
            source="fp_rt",
            peptide="NLVPMVATV",
            value=55.0,
            unit="irt",
        ),
        Observation(
            observation_id="fp_rt_3",
            endpoint="ms_quantity:retention_time",
            source="fp_rt",
            peptide="PKYVKQNTLKLAT",
            value=31.0,
            unit="irt",
        ),
    ]

    # Use no-op optimizer.step so p.grad remains untouched for exact gradient comparison!
    class _NoStepOpt(torch.optim.Optimizer):
        def __init__(self, params: Any) -> None:
            super().__init__(params, {})

        def step(self, closure: Any = None) -> Any:
            return None

    bwd_counts: list[int] = [0]
    orig_bwd = tv8.backward_v8_loss

    def _counting_bwd(loss_t: torch.Tensor, *, grad_scaler: object = None) -> None:
        bwd_counts[0] += 1
        orig_bwd(loss_t, grad_scaler=grad_scaler)

    def _run_step(
        m: PrestoV8,
        coll: object,
        sb: object,
        eng: SharedBankNegativeEngine,
        *,
        fuse_aux: bool,
        fuse_sb: bool,
    ) -> dict[str, float]:
        return train_step_v8(
            m,
            _NoStepOpt(m.parameters()),
            rows,
            backward_fn=_counting_bwd,
            neg_focal_gamma=1.5,
            elution_listwise_weight=0.25,
            core_align_weight=0.10,
            tcell_mod_l2_weight=0.03,
            aff_offset_l2_weight=0.02,
            enzyme_contrast_weight=0.12,
            nested_sister_pairs=nested_pairs,
            nested_consistency_weight=0.15,
            quant_allele_diff_pairs=qad_pairs,
            quant_allele_diff_weight=0.20,
            apc_contrast_rows=apc_rows,
            apc_contrast_weight=0.30,
            allele_swap_groups=as_groups,
            allele_swap_weight=0.10,
            coreceptor_swap_weight=0.08,
            tcr_infonce_weight=0.15,
            fast_peptide_ms_rows=fast_ms_rows,
            fast_peptide_ms_weight=0.35,
            collated_batch=coll,
            shared_bank_batch=sb,
            shared_bank_engine=eng,
            fuse_aux_passes=fuse_aux,
            fuse_shared_bank_phase_a=fuse_sb,
        )

    bwd_counts[0] = 0
    m_ref = _run_step(model_ref, coll_r, sb_r, eng_r, fuse_aux=False, fuse_sb=False)
    ref_bwds = bwd_counts[0]

    bwd_counts[0] = 0
    m_fused = _run_step(model_fused, coll_f, sb_f, eng_f, fuse_aux=True, fuse_sb=True)
    fused_bwds = bwd_counts[0]

    # Full aux step: 5 backwards (Phase A + Phase B + Phase 1 + Phase 2 + fast MS) -> 3!
    assert ref_bwds == 5, f"expected 5 unfused backwards, got {ref_bwds}"
    assert fused_bwds == 3, f"expected 3 fused backwards, got {fused_bwds}"
    assert model_fused._last_bind_used_bkt_gather

    for k in (
        "loss_total",
        "loss_elution",
        "loss_sb_infonce",
        "loss_quant_allele_diff",
        "loss_nested_consistency",
        "loss_nested_reg_kl",
        "loss_allele_swap",
        "loss_tcr_infonce",
        "loss_enzyme_contrast",
        "loss_apc_contrast",
        "loss_coreceptor_swap",
        "loss_fast_peptide_ms",
        "loss_tcell_mod_l2",
        "loss_aff_offset_l2",
        "loss_core_align",
        "gnorm",
    ):
        assert k in m_fused and k in m_ref, f"missing metric {k}"
        assert abs(m_fused[k] - m_ref[k]) < 1e-4, f"{k}: fused={m_fused[k]} ref={m_ref[k]}"

    for (n_f, p_f), (n_r, p_r) in zip(
        model_fused.named_parameters(), model_ref.named_parameters(), strict=True
    ):
        assert n_f == n_r
        assert (p_f.grad is None) == (p_r.grad is None), f"grad presence mismatch on {n_f}"
        if p_f.grad is not None and p_r.grad is not None:
            torch.testing.assert_close(
                p_f.grad,
                p_r.grad,
                atol=2e-4,
                rtol=1e-5,
                msg=f"grad mismatch on {n_f}",
            )

    # Non-aux step (75% of training steps!): 4 backwards -> EXACTLY 1 backward!
    bwd_counts[0] = 0
    train_step_v8(
        model_fused,
        _NoStepOpt(model_fused.parameters()),
        rows,
        backward_fn=_counting_bwd,
        collated_batch=coll_f,
        shared_bank_batch=sb_f,
        shared_bank_engine=eng_f,
        neg_focal_gamma=1.5,
        elution_listwise_weight=0.25,
        core_align_weight=0.10,
        tcell_mod_l2_weight=0.03,
        aff_offset_l2_weight=0.02,
        enzyme_contrast_weight=0.0,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
        fast_peptide_ms_rows=fast_ms_rows,
        fast_peptide_ms_weight=0.35,
        fuse_aux_passes=True,
        fuse_shared_bank_phase_a=True,
    )
    assert bwd_counts[0] == 1, f"expected 1 backward on non-aux fused step, got {bwd_counts[0]}"


def test_sliding_head_2d_layout_bucketed_width_and_unpadded_rope_parity() -> None:
    """Verify exact forward+grad parity for RegisterLayout 2D GEMM, RoPE fast path, & bilinear."""
    from presto.models.binding_interfaces import RoPESelfAttentionBlock
    from presto.models.binding_interfaces import RegisterLayout

    torch.manual_seed(123)
    # 1. RegisterLayout.project 2D F.linear vs reference broadcast torch.bmm
    peps = ["GILGFVFTL"] * 6 + ["PKYVKQNTLKLAT"] * 5 + ["ELAGIGILTV"] * 4
    layout = RegisterLayout.build(peps, torch.device("cpu"))
    max_p = max(len(p) for p in peps)
    n_t = int(layout.starts.numel())
    states = torch.randn((len(peps), max_p, 16), requires_grad=True)
    weights = torch.randn((n_t, 9, max_p), requires_grad=True)
    out_fast = layout.project(states, weights)

    ordered = states.index_select(0, layout.pair_order) if layout.pair_order.numel() else states
    parts_ref = []
    tpl = 0
    for (length, count, regs), blk in zip(
        layout.groups, ordered.split([g[1] for g in layout.groups], dim=0), strict=True
    ):
        mat = weights[tpl : tpl + regs, :, :length].flatten(0, 1)
        out_r = torch.bmm(mat.expand(count, -1, -1), blk[:, :length])
        parts_ref.append(out_r.view(count * regs, 9, 16))
        tpl += regs
    cat_ref = parts_ref[0] if len(parts_ref) == 1 else torch.cat(parts_ref, dim=0)
    out_ref = (
        cat_ref.index_select(0, layout.restore_order) if layout.restore_order.numel() else cat_ref
    )
    torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    g_out = torch.randn_like(out_fast)
    g_fast = torch.autograd.grad(out_fast, (states, weights), g_out, retain_graph=True)
    g_ref = torch.autograd.grad(out_ref, (states, weights), g_out)
    for gf, gr in zip(g_fast, g_ref, strict=True):
        torch.testing.assert_close(gf, gr, atol=1e-5, rtol=1e-5)

    # 2. RoPESelfAttentionBlock(all_unpadded=True) vs masked (all-False pad_mask)
    blk = RoPESelfAttentionBlock(32, 4, 64, dropout=0.0).eval()
    x = torch.randn((8, 16, 32), requires_grad=True)
    pad_m = torch.zeros((8, 16), dtype=torch.bool)
    y_unpad = blk(x, pad_m, all_unpadded=True)
    y_masked = blk(x, pad_m, all_unpadded=False)
    torch.testing.assert_close(y_unpad, y_masked, atol=1e-5, rtol=1e-5)
    gx_u = torch.autograd.grad(y_unpad.sum(), x, retain_graph=True)[0]
    gx_m = torch.autograd.grad(y_masked.sum(), x)[0]
    torch.testing.assert_close(gx_u, gx_m, atol=1e-5, rtol=1e-5)

    # 3. Bucketed max_p in _encode_binding_pairs preserves exact pos_w raw width (max_p_raw=13)
    a02, _, dr1, _ = _make_mhc_catalog()
    model = _make_model(use_erap=False)
    model.eval()
    pairs = [
        ("GILGFVFTL", a02.groove1, a02.groove2, True),
        ("PKYVKQNTLKLAT", dr1.groove1, dr1.groove2, False),
    ]
    ep, es = model._encode_all(
        [p[0] for p in pairs], aux_seqs=[g for p in pairs for g in (p[1], p[2])]
    )
    q0 = model._encode_binding_pairs(pairs, ep, es)
    assert q0["pos_w"].shape == (2, 13), f"expected raw pos_w width 13, got {q0['pos_w'].shape}"
    assert torch.isfinite(q0["z_bind"]).all()
    assert torch.isfinite(q0["boltzmann_fe"]).all()
