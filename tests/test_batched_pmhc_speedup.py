"""Numerical equivalence tests for unique-allele batched pMHC & row-processing forward pass."""

from __future__ import annotations

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.models.imgt_groove import (
    DirectPocketBilinearHead,
    IMGT_AA_VOCAB_SIZE,
    IMGT_PAN_CLASS_NUM_SLOTS,
    IMGTPocketCrossInteraction,
)
from presto.models.presto import Presto, PrestoConfig


def _build_allele_groups(allele_idx: list[int], device: torch.device):
    by_u: dict[int, list[int]] = {}
    for pos, u in enumerate(allele_idx):
        by_u.setdefault(u, []).append(pos)
    return [(u, torch.tensor(ps, dtype=torch.long, device=device)) for u, ps in by_u.items()]


def _test_config(**overrides) -> PrestoConfig:
    defaults = dict(
        endpoints=("ic50", "elution_observation"),
        identity_tasks=("mhc_class",),
        mhc_classes=("I", "II"),
        species=("human",),
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        interaction_mode="anchor_v3",
        groove_segment_embedding=True,
        imgt_groove_embedding=True,
        imgt_pocket_cross=True,
        groove_cross_chain=True,
        query_anchor_embedding=True,
        groove_pocket_pool=True,
        interaction_cooperativity=True,
        pmhc_pfr_conditioning=True,
        pmhc_refine=True,
        direct_pocket_bilinear=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_junction_processing=True,
        elution_shared_processing=True,
        shared_processing_v2=True,
        elution_pathway_conditioning=True,
        source_context=True,
    )
    defaults.update(overrides)
    return PrestoConfig(**defaults)


def test_batched_cross_attention_matches_mha_forward_and_backward():
    torch.manual_seed(17)
    cfg = _test_config()
    model = Presto(cfg).eval()
    mha = model.residue_interaction

    # 4 unique alleles with mixed lengths; u=0 and u=1 have count >= 4 (unpadded SDPA path),
    # u=2 and u=3 have count < 4 (small-allele batched path).
    g_lens = [34, 41, 29, 37]
    unique_grooves_ref = [torch.randn(lg, 64, requires_grad=True) for lg in g_lens]
    unique_grooves_fast = [g.detach().clone().requires_grad_(True) for g in unique_grooves_ref]

    allele_idx = [0, 0, 1, 0, 2, 1, 0, 1, 3, 1, 0, 2, 1]
    n_q, q_len = len(allele_idx), 9
    queries_ref = torch.randn(n_q, q_len, 64, requires_grad=True)
    queries_fast = queries_ref.detach().clone().requires_grad_(True)

    max_g = max(g_lens)
    grooves_dense = torch.zeros(n_q, max_g, 64)
    kpm = torch.ones(n_q, max_g, dtype=torch.bool)
    for i, u in enumerate(allele_idx):
        lg = g_lens[u]
        grooves_dense[i, :lg] = unique_grooves_ref[u]
        kpm[i, :lg] = False
    out_ref, _ = mha(
        queries_ref, grooves_dense, grooves_dense, key_padding_mask=kpm, need_weights=False
    )
    grad_out = torch.randn_like(out_ref)
    (out_ref * grad_out).sum().backward()
    ref_param_grads = {
        n: p.grad.detach().clone() for n, p in mha.named_parameters() if p.grad is not None
    }

    mha.zero_grad(set_to_none=True)
    al_t = torch.tensor(allele_idx, dtype=torch.long)
    groups = _build_allele_groups(allele_idx, queries_fast.device)
    out_fast = model._batched_cross_attention(mha, queries_fast, unique_grooves_fast, al_t, groups)
    (out_fast * grad_out).sum().backward()

    torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(queries_fast.grad, queries_ref.grad, atol=1e-5, rtol=1e-5)
    for g_f, g_r in zip(unique_grooves_fast, unique_grooves_ref, strict=True):
        torch.testing.assert_close(g_f.grad, g_r.grad, atol=1e-5, rtol=1e-5)
    for n, p in mha.named_parameters():
        if n in ref_param_grads:
            torch.testing.assert_close(p.grad, ref_param_grads[n], atol=1e-5, rtol=1e-5)


def test_imgt_pocket_cross_unique_allele_matches_dense():
    torch.manual_seed(23)
    mod = IMGTPocketCrossInteraction(d_model=64, n_heads=4, dropout=0.0).eval()
    with torch.no_grad():
        mod.out_proj.weight.normal_(0.0, 0.05)
        mod.direct_mlp[-1].weight.normal_(0.0, 0.05)

    u_cnt = 4
    allele_idx = [0, 0, 1, 0, 2, 1, 0, 1, 3, 1, 0, 2]
    bsz = len(allele_idx)
    unique_pan = torch.randint(0, IMGT_AA_VOCAB_SIZE, (u_cnt, IMGT_PAN_CLASS_NUM_SLOTS))
    al_t = torch.tensor(allele_idx, dtype=torch.long)
    dense_pan = unique_pan.index_select(0, al_t)
    core_ids = torch.randint(0, IMGT_AA_VOCAB_SIZE, (bsz, 9))
    states_ref = torch.randn(bsz, 9, 64, requires_grad=True)
    states_fast = states_ref.detach().clone().requires_grad_(True)

    out_ref = mod(states_ref, core_ids, dense_pan, "II")
    grad_out = torch.randn_like(out_ref)
    (out_ref * grad_out).sum().backward()
    ref_grads = {
        n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None
    }

    mod.zero_grad(set_to_none=True)
    groups = _build_allele_groups(allele_idx, states_fast.device)
    out_fast = mod(
        states_fast,
        core_ids,
        None,
        "II",
        unique_pan_groove_ids=unique_pan,
        allele_indices=al_t,
        allele_groups=groups,
    )
    (out_fast * grad_out).sum().backward()

    torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(states_fast.grad, states_ref.grad, atol=1e-5, rtol=1e-5)
    for n, p in mod.named_parameters():
        if n in ref_grads:
            torch.testing.assert_close(p.grad, ref_grads[n], atol=1e-5, rtol=1e-5)


def test_direct_pocket_bilinear_unique_allele_matches_dense():
    for mhc_class, core_len in (("I", 10), ("II", 9)):
        torch.manual_seed(31)
        mod = DirectPocketBilinearHead(
            mhc_classes=("I", "II"),
            d_rank=16,
            d_hidden=64,
            dropout=0.0,
        ).eval()
        with torch.no_grad():
            for p in mod.parameters():
                if p.abs().sum() == 0:
                    p.normal_(0.0, 0.05)

        u_cnt = 3
        allele_idx = [0, 0, 1, 0, 2, 1, 0, 1, 0, 1, 0, 1, 2]
        bsz = len(allele_idx)
        unique_pan = torch.randint(0, IMGT_AA_VOCAB_SIZE, (u_cnt, IMGT_PAN_CLASS_NUM_SLOTS))
        al_t = torch.tensor(allele_idx, dtype=torch.long)
        dense_pan = unique_pan.index_select(0, al_t)
        core_ids = torch.randint(0, IMGT_AA_VOCAB_SIZE, (bsz, core_len))
        pfr = torch.randn(bsz, 3)
        pfr[:, 2] = torch.log1p(torch.randint(8, 16, (bsz,)).float())

        out_ref = mod(core_ids, dense_pan, pfr, mhc_class)
        grad_out = torch.randn_like(out_ref)
        (out_ref * grad_out).sum().backward()
        ref_grads = {
            n: p.grad.detach().clone() for n, p in mod.named_parameters() if p.grad is not None
        }

        mod.zero_grad(set_to_none=True)
        groups = _build_allele_groups(allele_idx, core_ids.device)
        out_fast = mod(
            core_ids,
            None,
            pfr,
            mhc_class,
            unique_pan_groove_ids=unique_pan,
            allele_indices=al_t,
            allele_groups=groups,
        )
        (out_fast * grad_out).sum().backward()

        torch.testing.assert_close(out_fast, out_ref, atol=1e-5, rtol=1e-5)
        for n, p in mod.named_parameters():
            if n in ref_grads:
                torch.testing.assert_close(p.grad, ref_grads[n], atol=1e-5, rtol=1e-5)


def test_end_to_end_batched_presto_matches_singleton_eval():
    torch.manual_seed(42)
    cfg = _test_config()
    model = Presto(cfg).eval()
    g1a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
        "QRTD"
    )
    g1b = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2b = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRR"
    )
    g2c = (
        "GDTRPRFLEYSTSECHFFNGTERVRFLDRYFHNQEENVRFDSDVGEFRAVTELGRPDAEYWNSQKDLLEQKRGRVDNYCRHNYGVVESF"
        "TVQRR"
    )

    rows = [
        Observation(
            observation_id=f"eq:{i}",
            source="test",
            endpoint="elution_observation",
            peptide=pep,
            mhc=mhc_bag,
            value=1.0,
            unit="binary",
            split="validation",
            group_id=f"g:{i}",
            context=Context(source_n="AAAAAAAAAAAAAAA", source_c="AAAAAAAAAAAAAAA"),
            provenance={"measurement_lineage": {"namespace": "test", "measurement_id": str(i)}},
        )
        for i, (pep, mhc_bag) in enumerate(
            [
                ("GILGFVFTL", (MHCInput(g1a, g2a, "I"),)),
                ("PKYVKQNTLKLAT", (MHCInput(g1b, g2b, "II"), MHCInput(g1b, g2c, "II"))),
                ("AAYVKQNTLKLATAA", (MHCInput(g1b, g2b, "II"),)),
                ("KLMNPQRSTVWYACDE", (MHCInput(g1b, g2b, "II"), MHCInput(g1b, g2c, "II"))),
            ]
        )
    ]
    batched = model(rows)
    singles = [model([r])[0] for r in rows]
    for b_out, s_out in zip(batched, singles, strict=True):
        torch.testing.assert_close(b_out.value, s_out.value, atol=1e-4, rtol=1e-4)
        for comp_k in s_out.components:
            torch.testing.assert_close(
                b_out.components[comp_k], s_out.components[comp_k], atol=1e-4, rtol=1e-4
            )
