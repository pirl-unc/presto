"""Parity and invariant tests for Presto-Omni v4.0 batched _pmhc & staged-processing engine."""

from __future__ import annotations

import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.modular import (
    Context,
    ContextAssertion,
    MHCInput,
    Observation,
    SourceJunction,
)
from presto.data.tcell_assay import TCellTrack
from presto.models.presto import Presto, PrestoConfig


G1_I = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAGS"
)
G2_I = "HTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD"
G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRA"
    "VTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)


def _make_v40_config(*, dropout: float = 0.0) -> PrestoConfig:
    return PrestoConfig(
        d_model=32,
        n_heads=4,
        n_layers=1,
        d_ff=64,
        dropout=dropout,
        endpoints=(
            "ic50",
            "elution_observation",
            "half_life",
            "tcell_response",
            "bulk_observation",
            "qualitative_binding",
        ),
        assay_tracks=(AssayTrack("ic50", "purified", "competitive", "radioactivity"),),
        tcell_tracks=(TCellTrack("soluble_factor_release", "ifng_release", "elispot"),),
        species=("human", "mouse"),
        cell_types=("ebv_lcl", "melanoma"),
        components=("PSMB8", "TAP1", "ERAP1", "HLA-DMA", "CIITA", "CTSS"),
        component_activity_units={
            "PSMB8": "TPM",
            "TAP1": "TPM",
            "ERAP1": "TPM",
            "HLA-DMA": "TPM",
            "CIITA": "TPM",
            "CTSS": "TPM",
        },
        cytokines=("IFNG",),
        source_context=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_pathway_conditioning=True,
        elution_junction_processing=False,
        elution_shared_processing=True,
        elution_flank_cnn_w12=True,
        elution_mhc_abundance=True,
        elution_pocket_bilinear=True,
        stability_pocket_bilinear=True,
        direct_pocket_bilinear=True,
        direct_pocket_bilinear_shared=True,
        imgt_groove_embedding=True,
        imgt_pocket_cross=True,
        imgt_pocket_allele_encoder=True,
        imgt_allele_assay_offset=True,
        query_anchor_embedding=True,
        groove_pocket_pool=True,
        pmhc_pfr_conditioning=True,
        pmhc_refine=True,
        interaction_mode="anchor_v3",
        interaction_cooperativity=True,
        register_pooling_mode="thermodynamic",
        class1_overhang_registers=True,
        class_conditioned_assay_offset=True,
        ms_elution_alkylation_delta=True,
        bulk_digest_boundary_only=True,
        bulk_digest_missed_cleavage=True,
        tcell_staged=True,
        tcell_register_aligned_supply=True,
        tcell_class_specific_tcr=True,
        tcell_class_bias=True,
        tcell_thymic_tolerance=False,
        state_bottleneck=16,
        state_mode="harmonized",
        monotonic_tpm_gate=True,
        candidate_junction_mode="mil",
    )


def _sample_rows() -> list[Observation]:
    al_i = tuple(
        MHCInput(
            groove1=G1_I[:90] + c,
            groove2=G2_I[:90] + c,
            mhc_class="I",
            species1="human",
            species2="human",
        )
        for c in ("A", "C", "D")
    )
    al_ii = tuple(
        MHCInput(
            groove1=G1_II[:80] + c,
            groove2=G2_II[:90] + c,
            mhc_class="II",
            species1="human",
            species2="human",
        )
        for c in ("E", "F")
    )
    return [
        Observation(
            observation_id="elut_i_multi",
            source="s",
            peptide="SIINFEKLA",
            endpoint="elution_observation",
            mhc=al_i,
            context=Context(
                source_n="ACDEFGHIKLMNPQR",
                source_c="VWYACDEFGHIKLMN",
                cell_type="ebv_lcl",
                interventions={"knockout:ERAP1": ContextAssertion("present")},
            ),
        ),
        Observation(
            observation_id="elut_i_mil",
            source="s",
            peptide="GILGFVFTL",
            endpoint="elution_observation",
            mhc=al_i[:2],
            context=Context(
                source_n="ACDEFGHIKLMNPQR",
                source_c="VWYACDEFGHIKLMN",
                candidate_junctions=(
                    SourceJunction(
                        source_n="ACDEFGHIKLMNPQR", source_c="VWYACDEFGHIKLMN", weight=0.6
                    ),
                    SourceJunction(
                        source_n="MNPQRSTVWYACDEF", source_c="GHIKLMNPQRSTVWY", weight=0.4
                    ),
                ),
            ),
        ),
        Observation(
            observation_id="elut_ii_multi",
            source="s",
            peptide="PKYVKQNTLKLAT",
            endpoint="elution_observation",
            mhc=al_ii,
            context=Context(source_n="ACDEFGHIKLMNPQR", source_c="VWYACDEFGHIKLMN"),
        ),
        Observation(
            observation_id="ic50_i",
            source="s",
            peptide="NLVPMVATV",
            endpoint="ic50",
            mhc=(al_i[0],),
        ),
        Observation(
            observation_id="ic50_ii",
            source="s",
            peptide="AAYAAAKAAALAA",
            endpoint="ic50",
            mhc=(al_ii[0],),
        ),
        Observation(
            observation_id="hl_i",
            source="s",
            peptide="YLQPRTFLL",
            endpoint="half_life",
            mhc=(al_i[1],),
        ),
        Observation(
            observation_id="qb_ii",
            source="s",
            peptide="PKYVKQNTLKLAA",
            endpoint="qualitative_binding",
            mhc=(al_ii[1],),
        ),
        Observation(
            observation_id="tcell_i",
            source="s",
            peptide="GLCTLVAML",
            endpoint="tcell_response",
            mhc=(al_i[0],),
        ),
        Observation(
            observation_id="bulk_1",
            source="s",
            peptide="LLGATCMFV",
            endpoint="bulk_observation",
            mhc=(),
            context=Context(source_n="ACDEFGHIKLMNPQR", source_c="VWYACDEFGHIKLMN"),
        ),
    ]


def test_v40_vectorization_forward_and_backward_parity():
    torch.manual_seed(0)
    model = Presto(_make_v40_config(dropout=0.0))
    rows = _sample_rows()

    # Forward parity in eval mode
    model.eval()
    with torch.no_grad():
        model._disable_batch_vectorization = False
        out_vec = model(rows)
        model._disable_batch_vectorization = True
        out_ref = model(rows)

    for ov, oref in zip(out_vec, out_ref):
        if ov.value is not None:
            assert torch.allclose(ov.value, oref.value, atol=1e-5, rtol=1e-5), (
                f"Value mismatch on {ov.observation_id}: {ov.value} vs {oref.value}"
            )
        for k in ov.tcell_values:
            assert torch.allclose(ov.tcell_values[k], oref.tcell_values[k], atol=1e-5)
        for k in ov.assay_values:
            assert torch.allclose(ov.assay_values[k], oref.assay_values[k], atol=1e-5)

    # Backward gradient parity (zero all dropout modules including hardcoded ones for determinism)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.train()
    model.zero_grad()
    model._disable_batch_vectorization = False
    out_v = model(rows)
    loss_v = sum(
        (o.value.sum() if o.value is not None else sum(v.sum() for v in o.tcell_values.values()))
        for o in out_v
    )
    loss_v.backward()
    grads_v = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    model.zero_grad()
    model._disable_batch_vectorization = True
    out_r = model(rows)
    loss_r = sum(
        (o.value.sum() if o.value is not None else sum(v.sum() for v in o.tcell_values.values()))
        for o in out_r
    )
    loss_r.backward()
    grads_r = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    assert set(grads_v.keys()) == set(grads_r.keys())
    for name in grads_v:
        max_g_diff = float((grads_v[name] - grads_r[name]).abs().max())
        assert max_g_diff < 1e-4, f"Grad mismatch on {name}: max_diff={max_g_diff}"


def test_v40_bulk_probe_and_affinity_invariance():
    torch.manual_seed(1)
    model = Presto(_make_v40_config(dropout=0.0))
    model.eval()
    rows = _sample_rows()
    bulk_rows = [r for r in rows if r.endpoint == "bulk_observation"]
    with torch.no_grad():
        probe_i = model.bulk_processing_probe(bulk_rows, "I")
        probe_ii = model.bulk_processing_probe(bulk_rows, "II")
    assert probe_i.shape == (len(bulk_rows),)
    assert probe_ii.shape == (len(bulk_rows),)
    assert torch.isfinite(probe_i).all() and torch.isfinite(probe_ii).all()

    # Strict affinity context invariance under vectorized forward
    al_i = MHCInput(groove1=G1_I, groove2=G2_I, mhc_class="I")
    r_plain = Observation(
        observation_id="a1", source="s", peptide="NLVPMVATV", endpoint="ic50", mhc=(al_i,)
    )
    r_ctx = Observation(
        observation_id="a2",
        source="s",
        peptide="NLVPMVATV",
        endpoint="ic50",
        mhc=(al_i,),
        context=Context(
            source_n="ACDEFGHIKLMNPQR",
            source_c="VWYACDEFGHIKLMN",
            cell_type="melanoma",
            interventions={"knockout:TAP1": ContextAssertion("present")},
        ),
    )
    with torch.no_grad():
        o1, o2 = model([r_plain, r_ctx])
    assert float((o1.value - o2.value).abs().max()) == 0.0


def test_tcell_register_aligned_supply_batched_zero_fallback_parity():
    """Verify batched tcell_nf_pres matches unvectorized path with 0 non-MIL fallbacks."""
    torch.manual_seed(7)
    cfg = _make_v40_config(dropout=0.0)
    model = Presto(cfg)
    model.eval()
    model._fast_train_diagnostics = True
    rows = [r for r in _sample_rows() if r.observation_id != "elut_i_mil"]

    misses = [0]
    orig_staged = model._staged_elution

    def _wrapped_staged(*args, **kwargs):
        misses[0] += 1
        return orig_staged(*args, **kwargs)

    model._staged_elution = _wrapped_staged
    with torch.no_grad():
        model._disable_batch_vectorization = False
        out_vec = model(rows)
    assert misses[0] == 0, f"expected 0 unbatched _staged_elution fallbacks, got {misses[0]}"

    model._staged_elution = orig_staged
    with torch.no_grad():
        model._disable_batch_vectorization = True
        out_ref = model(rows)

    for ov, oref in zip(out_vec, out_ref):
        if ov.value is not None:
            assert torch.allclose(ov.value, oref.value, atol=1e-5, rtol=1e-5)
        for k in ov.tcell_values:
            assert torch.allclose(ov.tcell_values[k], oref.tcell_values[k], atol=1e-5)


def test_fast_train_flat_elution_and_prepack_forward_backward_parity():
    """Verify exact forward + backward gradient parity of the flat fast-train elution path,
    segmented bag pooling (`power_norm`, `noisy_or`, `logmeanexp`), L2 regularizers, and
    `prepack_batch_cpu` against `_disable_batch_vectorization=True`."""
    from dataclasses import replace as _dc_replace

    from presto.data.modular import TargetScale
    from presto.training.cuda_prefetch import prepack_batch_cpu, prepared_batch_context
    from presto.training.modular import batch_loss

    base_rows = _sample_rows()
    ref_cfg = _make_v40_config(dropout=0.0)
    labeled_rows = []
    for i, r in enumerate(base_rows):
        if r.endpoint == "tcell_response":
            labeled_rows.append(
                _dc_replace(
                    r,
                    value=float(i % 2),
                    unit="binary",
                    split="train",
                    tcell_track=ref_cfg.tcell_tracks[0] if ref_cfg.tcell_tracks else None,
                )
            )
        elif r.endpoint in ("elution_observation", "qualitative_binding", "bulk_observation"):
            labeled_rows.append(_dc_replace(r, value=float(i % 2), unit="binary", split="train"))
        else:
            unit_s = "nM" if r.endpoint == "ic50" else "min"
            labeled_rows.append(_dc_replace(r, value=100.0, unit=unit_s, split="train"))
    scales = {
        "ic50": TargetScale(mean=2.0, scale=1.0, exact_count=10),
        "half_life": TargetScale(mean=1.0, scale=0.5, exact_count=10),
    }

    for bag_mode in ("power_norm", "noisy_or", "logmeanexp"):
        torch.manual_seed(7)
        cfg = _dc_replace(
            _make_v40_config(dropout=0.0),
            elution_bag_pooling=bag_mode,
            elution_bag_norm_power=0.5,
        )
        model = Presto(cfg)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        model.train()

        # 1. Fast-train flat path + CPU prepacked buckets
        prepared = prepack_batch_cpu(labeled_rows, config=model.config, pin_memory=False)
        model.zero_grad()
        model._disable_batch_vectorization = False
        model._fast_train_diagnostics = True
        model._need_pmhc_residual_diag = True
        with prepared_batch_context(model, prepared):
            out_fast = model(labeled_rows)
        loss_fast, _ = batch_loss(model, labeled_rows, out_fast, scales)
        aux = model._last_fast_elution_aux
        assert aux is not None
        fast_rids = aux["row_ids"]
        pr_fast_chunks = [aux["pmhc_residual"].float().pow(2)]
        pr_fast_extra = [
            reg["elution_terms"]["pmhc_residual"].float().pow(2)
            for r, o in zip(labeled_rows, out_fast)
            if r.endpoint == "elution_observation" and id(r) not in fast_rids
            for c in o.diagnostics.get("candidates", ())
            for reg in c.get("registers", ())
            if "pmhc_residual" in reg.get("elution_terms", {})
        ]
        if pr_fast_extra:
            pr_fast_chunks.append(torch.stack(pr_fast_extra))
        ms_fast_chunks = [aux["ms_response"].float().pow(2)]
        ms_fast_extra = [
            o.components["ms_response"].float().pow(2)
            for r, o in zip(labeled_rows, out_fast)
            if r.endpoint == "elution_observation" and id(r) not in fast_rids
        ]
        if ms_fast_extra:
            ms_fast_chunks.append(torch.stack(ms_fast_extra))
        ed_fast_chunks = [aux["ms_elution_delta"].float().pow(2)]
        ed_fast_extra = [
            o.diagnostics["ms_elution_delta"].float().pow(2)
            for r, o in zip(labeled_rows, out_fast)
            if r.endpoint == "elution_observation" and id(r) not in fast_rids
        ]
        if ed_fast_extra:
            ed_fast_chunks.append(torch.stack(ed_fast_extra))
        loss_fast = (
            loss_fast
            + 0.05 * torch.cat(pr_fast_chunks).mean()
            + 0.03 * torch.cat(ms_fast_chunks).mean()
            + 0.02 * torch.cat(ed_fast_chunks).mean()
        )
        loss_fast.backward()
        grads_fast = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

        # 2. Unvectorized reference path
        model.zero_grad()
        model._disable_batch_vectorization = True
        model._fast_train_diagnostics = False
        model._need_pmhc_residual_diag = False
        out_ref = model(labeled_rows)
        loss_ref, _ = batch_loss(model, labeled_rows, out_ref, scales)
        pmhc_res_ref = [
            reg["elution_terms"]["pmhc_residual"].float().pow(2)
            for r, o in zip(labeled_rows, out_ref)
            if r.endpoint == "elution_observation"
            for c in o.diagnostics.get("candidates", ())
            for reg in c.get("registers", ())
            if "pmhc_residual" in reg.get("elution_terms", {})
        ]
        ms_ref = [
            o.components["ms_response"].float().pow(2)
            for r, o in zip(labeled_rows, out_ref)
            if r.endpoint == "elution_observation"
        ]
        ed_ref = [
            o.diagnostics["ms_elution_delta"].float().pow(2)
            for r, o in zip(labeled_rows, out_ref)
            if r.endpoint == "elution_observation"
        ]
        loss_ref = (
            loss_ref
            + 0.05 * torch.stack(pmhc_res_ref).mean()
            + 0.03 * torch.stack(ms_ref).mean()
            + 0.02 * torch.stack(ed_ref).mean()
        )
        loss_ref.backward()
        grads_ref = {
            n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None
        }

        assert torch.allclose(loss_fast.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5), (
            f"bag_mode={bag_mode}: loss_fast={loss_fast.item()} vs loss_ref={loss_ref.item()}"
        )
        assert set(grads_fast) == set(grads_ref), (
            f"bag_mode={bag_mode}: grad key mismatch {set(grads_fast) ^ set(grads_ref)}"
        )
        for name in grads_ref:
            assert torch.allclose(grads_fast[name], grads_ref[name], atol=1e-4, rtol=1e-4), (
                f"bag_mode={bag_mode} grad mismatch on {name}: "
                f"max_diff={(grads_fast[name] - grads_ref[name]).abs().max().item()}"
            )

    # Also verify bfloat16 autocast forward + backward runs cleanly with zero dtype mismatch
    model._disable_batch_vectorization = False
    model._fast_train_diagnostics = True
    model._need_pmhc_residual_diag = True
    model.zero_grad()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = model(labeled_rows)
        loss_bf16, _ = batch_loss(model, labeled_rows, out_bf16, scales)
    loss_bf16.float().backward()
    assert torch.isfinite(loss_bf16)
