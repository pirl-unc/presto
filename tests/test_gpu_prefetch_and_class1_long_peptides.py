"""Tests for overlapped CudaBatchPrefetcher + deferred-sync train_step + Class I 25-mer modeling."""

from __future__ import annotations

import math
from pathlib import Path
import random

import torch

from presto.data.modular import (
    Context,
    ContextAssertion,
    MHCInput,
    Observation,
    TargetScale,
    endpoint_spec,
)
from presto.data.quantitative_processing_ingestion import is_valid_class1_peptide
from presto.models.defaults import default_model_config
from presto.models.modular import ModularConfig, ModularPresto
from presto.training.apc_contrasts import apc_contrast_loss, flatten_apc_contrast_rows
from presto.training.causal_negatives import (
    CausalCrossEndpointNegativeGenerator,
    CausalNegativeConfig,
)
from presto.training.cuda_prefetch import (
    CudaBatchPrefetcher,
    prepack_batch_cpu,
    prepared_batch_context,
)
from presto.training.modular import load_checkpoint, save_checkpoint, train_step
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler


def _mhc_i() -> MHCInput:
    return MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
        mhc_class="I",
    )


def _v50_small_model(*, class1_overhang: bool = True) -> ModularPresto:
    base_d = default_model_config(
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        assay_head_mode="monotone_calibrated",
        groove_topology_embedding=True,
        unified_pocket_bilinear=True,
        unified_pocket_elution_grad_scale=0.25,
        pmhc_biophysics_core=True,
        pmhc_biophysics_soft_coop=False,
        class1_overhang_registers=class1_overhang,
    )
    base_d["interventions"] = ["ERAP1_KO", "TAP1_KO"]
    base_d["cytokines"] = ["IFNG"]
    cfg = ModularConfig.from_dict(base_d)
    return ModularPresto(cfg)


def test_class1_25mer_overhang_forward_backward_and_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(7)
    mhc = _mhc_i()
    # 25-mer Morozov/ERAP-KO-style N-terminally extended Class I peptide containing a 9-mer core
    pep25 = "AAAAAGGGGGGAAAAASIINFEKLA"
    assert len(pep25) == 25
    assert is_valid_class1_peptide(pep25)
    assert not is_valid_class1_peptide(pep25 + "A")  # 26-mer rejected

    model = _v50_small_model(class1_overhang=True)
    scales = {
        ep: TargetScale(2.0, 1.0, 100)
        for ep in model.config.endpoints
        if not endpoint_spec(ep).binary
    }
    model.biophysics_core.set_target_scales(scales)

    rows = [
        Observation(
            observation_id="c1_25_ic50",
            source="iedb",
            endpoint="ic50",
            peptide=pep25,
            mhc=(mhc,),
            value=120.0,
            unit="nM",
            qualifier="=",
            split="train",
        ),
        Observation(
            observation_id="c1_25_elut",
            source="morozov_erap_ko",
            endpoint="elution_observation",
            peptide=pep25,
            mhc=(mhc,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(
                source_n="MKTLLLTLVVVTIVC",
                source_c="LGAALVLGVAGVLLV",
                interventions={"ERAP1_KO": ContextAssertion("present")},
            ),
        ),
        Observation(
            observation_id="c1_9_hl",
            source="netmhcstabpan",
            endpoint="half_life",
            peptide="SIINFEKLA",
            mhc=(mhc,),
            value=90.0,
            unit="min",
            qualifier="=",
            split="train",
        ),
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step = train_step(
        model,
        optimizer,
        rows,
        scales,
        grad_clip_norm=5.0,
        bio_prior_anchor_weight=0.05,
        track_coverage=True,
    )
    assert math.isfinite(step["loss"])
    assert "primary" in step["loss_parts"]
    assert step["counts"]["ic50"] == 1
    assert step["counts"]["elution_observation"] == 1

    # Verify sliding 9-mer overhang registers (25 - 9 + 1 = 17 registers) in diagnostics
    model.eval()
    with torch.no_grad():
        preds_before = model(rows)
    regs = preds_before[0].diagnostics["candidates"][0]["registers"]
    assert len(regs[0]["starts"]) == 17

    ckpt = tmp_path / "v50_25mer.pt"
    save_checkpoint(ckpt, model, scales)
    reloaded, _, _ = load_checkpoint(ckpt, device="cpu")
    reloaded.eval()
    with torch.no_grad():
        preds_after = reloaded(rows)
    for b, a in zip(preds_before, preds_after, strict=True):
        assert torch.allclose(b.value, a.value, atol=1e-5)


def test_otf_decoy_sampler_class1_long_tail_and_parent_length():
    mhc = _mhc_i()
    proteins = {
        "P1": (
            "MKTLLLTLVVVTIVCLDLGYTLKGSFLLVAGVLLVAAAAAGGGGGGSIINFEKLQWERTTYYVVIAAAPPASDFGHIKLCCVDNM"
        )
    }
    sampler = OnTheFlyElutionDecoySampler(
        proteins_by_id=proteins,
        k_uniform=20,
        k_same_protein=0,
        class1_long_fraction=0.30,
        class1_parent_length_fraction=0.20,
        apply_to_all_elution_positives=True,
    )
    pos22 = Observation(
        observation_id="pos22",
        source="morozov",
        endpoint="elution_observation",
        peptide="ACDEFGHIKLMNPQRSTVWYAC",
        mhc=(mhc,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
    )
    out = sampler.augment_batch([pos22], random.Random(123))
    decoys = [r for r in out if r.value == 0.0]
    assert len(decoys) == 20
    lens = [len(d.peptide) for d in decoys]
    assert any(8 <= ln <= 15 for ln in lens)
    assert any(16 <= ln <= 25 for ln in lens)
    assert any(ln == 22 for ln in lens)


def test_prefetch_row_ids_fastpath_and_deferred_sync_with_apc_and_cneg():
    torch.manual_seed(11)
    mhc = _mhc_i()
    model = _v50_small_model(class1_overhang=True)
    scales = {"ic50": TargetScale(2.3, 1.4, 100), "half_life": TargetScale(1.8, 0.9, 100)}
    model.biophysics_core.set_target_scales(scales)

    base_rows = [
        Observation(
            observation_id="nb1",
            source="iedb",
            endpoint="ic50",
            peptide="ACDEFGHIK",
            mhc=(mhc,),
            value=50000.0,
            unit="nM",
            qualifier=">",
            split="train",
        ),
        Observation(
            observation_id="el1",
            source="ms",
            endpoint="elution_observation",
            peptide="SIINFEKLA",
            mhc=(mhc,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(
                source_n="MKTLL",
                source_c="GAAVL",
                interventions={"ERAP1_KO": ContextAssertion("present")},
            ),
        ),
    ]
    cneg = CausalCrossEndpointNegativeGenerator(
        train_rows=base_rows,
        config=CausalNegativeConfig(emit_elution=True, emit_tcell=False),
    )
    aug_rows, _ = cneg.augment_batch(base_rows, supported_endpoints=set(model.config.endpoints))
    assert len(aug_rows) == 3  # 1 causal elution negative emitted from 50,000 nM non-binder

    # Build a synthetic APC yield contrast draw and prepack combined_rows via CudaBatchPrefetcher
    pert = base_rows[1]
    ref = Observation(
        observation_id="el1_wt",
        source="ms",
        endpoint="elution_observation",
        peptide="SIINFEKLA",
        mhc=(mhc,),
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(source_n="MKTLL", source_c="GAAVL"),
    )
    apc_contrasts = ((), [(pert, ref, 1.0)], ())
    apc_flat = flatten_apc_contrast_rows(*apc_contrasts)
    combined = [*aug_rows, *apc_flat]

    # Verify deferred-sync APC loss matches non-deferred APC loss identically
    model.eval()
    with torch.no_grad():
        outs_apc = model(apc_flat)
        t_sync, p_sync = apc_contrast_loss(
            model, (), [(pert, ref, 1.0)], precomputed_outputs=outs_apc, defer_sync=False
        )
        t_def, p_def = apc_contrast_loss(
            model, (), [(pert, ref, 1.0)], precomputed_outputs=outs_apc, defer_sync=True
        )
    assert t_sync is not None and t_def is not None
    assert torch.allclose(t_sync, t_def)
    assert isinstance(p_def["apc_yield_loss"], torch.Tensor)
    assert abs(float(p_def["apc_yield_loss"]) - float(p_sync["apc_yield_loss"])) < 1e-6

    # Verify CudaBatchPrefetcher packs combined_rows with exact row_ids_tuple fast-path
    pf = CudaBatchPrefetcher(config=model.config, device="cpu", max_workers=2, prefetch_depth=2)
    try:
        pf.submit(lambda: (combined, {"n": len(combined)}))
        prepared = pf.pop_ready()
    finally:
        pf.close()
    assert prepared.row_ids_tuple == tuple(id(r) for r in combined)

    # Run train_step with prepacked combined_rows (verifying zero cache miss & finite loss)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with prepared_batch_context(model, prepared):
        step = train_step(
            model,
            opt,
            aug_rows,
            scales,
            apc_contrasts=apc_contrasts,
            apc_contrast_options={"weight": 0.25, "yield_weight": 0.5, "margin": 0.25},
            pre_dropped_flanks=True,
            pre_apc_flat_rows=apc_flat,
            grad_clip_norm=5.0,
            track_coverage=False,
        )
    assert math.isfinite(step["loss"])
    assert "apc_yield_loss" in step["loss_parts"]
    assert isinstance(step["loss_parts"]["apc_yield_loss"], float)

    # Also verify prepack_batch_cpu directly produces identical encode buckets to fallback
    direct = prepack_batch_cpu(combined, config=model.config, pin_memory=False)
    assert [bn for bn, _ in direct.encode_buckets] == [bn for bn, _ in prepared.encode_buckets]


def test_microbatch_gradient_accumulation_matches_full_batch_exactly():
    """Verify microbatch gradient accumulation matches full-batch loss & parameter updates."""
    import copy

    torch.manual_seed(99)
    mhc = _mhc_i()
    model_full = _v50_small_model(class1_overhang=True)
    for mod in model_full.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    scales = {
        ep: TargetScale(2.0, 1.0, 100)
        for ep in model_full.config.endpoints
        if not endpoint_spec(ep).binary
    }
    model_full.biophysics_core.set_target_scales(scales)
    model_mb = copy.deepcopy(model_full)

    rows = [
        Observation(
            observation_id=f"r_ic_{i}",
            source="iedb",
            endpoint="ic50",
            peptide=f"SIINFEK{aa}",
            mhc=(mhc,),
            value=50.0 + 100.0 * i,
            unit="nM",
            qualifier="=",
            split="train",
        )
        for i, aa in enumerate("ACDEF")
    ] + [
        Observation(
            observation_id=f"r_el_{i}",
            source="ms",
            endpoint="elution_observation",
            peptide=f"GILGFVF{aa}L",
            mhc=(mhc,),
            value=1.0 if i % 2 == 0 else 0.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(source_n="MKTLL", source_c="GAAVL"),
        )
        for i, aa in enumerate("GHIKL")
    ]

    pert = rows[-2]
    ref = rows[-1]
    apc_contrasts = ((), [(pert, ref, 1.0)], ())
    apc_opts = {"weight": 0.15, "yield_weight": 0.5, "margin": 0.25}

    opt_full = torch.optim.AdamW(model_full.parameters(), lr=1e-3)
    opt_mb = torch.optim.AdamW(model_mb.parameters(), lr=1e-3)

    step_full = train_step(
        model_full,
        opt_full,
        rows,
        scales,
        apc_contrasts=apc_contrasts,
        apc_contrast_options=apc_opts,
        ms_response_elution_l2_weight=0.05,
        grad_clip_norm=1.0,
        track_coverage=True,
        micro_batch_max_rows=None,
    )
    step_mb = train_step(
        model_mb,
        opt_mb,
        rows,
        scales,
        apc_contrasts=apc_contrasts,
        apc_contrast_options=apc_opts,
        ms_response_elution_l2_weight=0.05,
        grad_clip_norm=1.0,
        track_coverage=True,
        micro_batch_max_rows=3,
    )

    assert step_mb["loss_parts"]["micro_batches"] == 4
    assert abs(step_full["loss"] - step_mb["loss"]) < 1e-4
    assert abs(step_full["grad_norm"] - step_mb["grad_norm"]) < 1e-3
    assert step_full["counts"] == step_mb["counts"]
    for (n1, p1), (n2, p2) in zip(
        model_full.named_parameters(), model_mb.named_parameters(), strict=True
    ):
        assert n1 == n2
        assert torch.allclose(p1.detach(), p2.detach(), atol=1e-4), f"param mismatch on {n1}"
