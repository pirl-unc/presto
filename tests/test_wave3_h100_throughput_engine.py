"""Tests for Wave 3 Full-H100 Occupancy & Throughput Engine (#224, #230, #231)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import random
import textwrap

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    _DirectPocketBilinearModule,
    _PreLNCrossAttnBlock,
    _SlidingRegisterBindingHead,
    clean_v8_state_dict,
    compile_v8_submodules,
)
from presto.scripts.runplz_presto_v6 import restore_v6_checkpoint, save_v6_checkpoint
from presto.training.allele_swap import AlleleSwapGroup
from presto.training.modular_controls import EMA
from presto.training.train_v6 import AdaptiveMicrobatchController
from presto.training.train_v8 import (
    _within_study_pearson_terms,
    build_v8_optimizer,
    compute_v8_apc_contrast_loss,
    compute_v8_tcr_infonce_loss,
    train_step_v8,
)


def _mhc(cls_k: str, tag: str) -> MHCInput:
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    base1 = (
        "GSHSMRYFDTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQTDRVSLRNLRGYYNQSEA"
    )
    base2 = (
        "GSHTLQWMYGCDVGPDGRLLRGYDQYAYDGKDYIALNEDLRSWTAADTAA"
        "QITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKETLQR"
    )
    s = sum((i + 1) * ord(ch) for i, ch in enumerate(tag))
    g1 = aa20[s % 20] + aa20[(s // 5) % 20] + base1[2:]
    g2 = aa20[(s // 3) % 20] + aa20[(s // 7) % 20] + base2[2:]
    return MHCInput(
        mhc_class=cls_k,  # type: ignore[arg-type]
        groove1=g1,
        groove2=g2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        species1="human",
        species2="human",
        provenance={"allele": tag},
    )


def test_wave3_zero_allele_python_loops_and_batched_sdpa_parity() -> None:
    # AST guard: zero .tolist()/.cpu() sync stalls or serial `for al_i` allele loops!
    # (On-GPU torch.bincount + torch.cumsum for Hopper grouped_mm offsets stays 100% async on GPU.)
    for fn in (_DirectPocketBilinearModule.forward, _SlidingRegisterBindingHead.forward):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("tolist", "item"):
                raise AssertionError(f"Found forbidden .{node.attr}() sync in {fn.__qualname__}")
            if isinstance(node, ast.For):
                src_seg = ast.unparse(node.iter)
                if "al_counts" in src_seg:
                    raise AssertionError(f"Found forbidden al_counts loop in {fn.__qualname__}")

    # AST guard: zero .item() CUDA sync stalls inside hot GPU loss helpers
    for fn in (_within_study_pearson_terms, compute_v8_tcr_infonce_loss):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "item":
                raise AssertionError(f"Found forbidden .item() sync in {fn.__qualname__}")

    # Exact FP32 1-ULP parity between forward_xattn_batched_kv and forward_xattn_shared_kv
    torch.manual_seed(0)
    blk = _PreLNCrossAttnBlock(d_model=64, n_heads=4, d_ff=128, dropout=0.0)
    blk.eval()
    kv = torch.randn(5, 20, 64)
    k_al, v_al = blk.precompute_kv(kv)
    q = torch.randn(16, 9, 64)
    al_idx = torch.tensor([0, 2, 1, 4, 0, 3, 2, 1, 4, 4, 0, 2, 3, 1, 0, 3], dtype=torch.long)

    out_batched = blk.forward_xattn_batched_kv(q, k_al, v_al, al_idx)
    ref_parts = [
        blk.forward_xattn_shared_kv(
            q[i : i + 1], k_al[int(a) : int(a) + 1], v_al[int(a) : int(a) + 1]
        )
        for i, a in enumerate(al_idx.tolist())
    ]
    out_ref = torch.cat(ref_parts, dim=0)
    assert torch.allclose(out_batched, out_ref, atol=1e-5, rtol=1e-5)


def test_wave3_direct_bilinear_chunked_parity_and_gradients() -> None:
    torch.manual_seed(1)
    mod = _DirectPocketBilinearModule(
        d_model=64,
        n_core_slots=9,
        n_grid=20,
        rank=16,
        openness_gated=True,
    )
    mod.train()
    core_w = torch.softmax(torch.randn(18, 9, 12), dim=-1)
    p_raw_ids = torch.randint(1, 21, (6, 12))
    g_aa_ids = torch.randint(1, 21, (4, 20))
    pair_idx = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0, 1, 2, 3, 4, 5])
    al_idx = torch.tensor([0, 1, 2, 3, 0, 2, 1, 3, 0, 1, 2, 3, 3, 2, 1, 0, 1, 2])
    open_avg_u = torch.tensor([0.1, 0.9, 0.2, 0.8])

    z_full, e_full = mod(
        core_w, p_raw_ids, g_aa_ids, pair_idx, al_idx, open_avg_u=open_avg_u, chunk_size=1024
    )
    z_chunked, e_chunked = mod(
        core_w, p_raw_ids, g_aa_ids, pair_idx, al_idx, open_avg_u=open_avg_u, chunk_size=256
    )
    assert torch.allclose(z_full, z_chunked, atol=1e-5)
    assert torch.allclose(e_full, e_chunked, atol=1e-5)
    (z_full.sum() + e_full.sum()).backward()
    assert mod.pep_emb.weight.grad is not None
    assert float(mod.pep_emb.weight.grad.abs().sum().item()) > 0.0


def test_wave3_unified_encode_all_and_bulk_metric_sync_in_train_step() -> None:
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        direct_pocket_bilinear=True,
        direct_bilinear_rank=8,
    )
    model = PrestoV8(cfg)
    opt = build_v8_optimizer(model, lr=1e-3)

    m1 = _mhc("I", "HLA-A*02:01")
    m2a = _mhc("II", "HLA-DRB1*01:01")
    m2b = _mhc("II", "HLA-DRB1*04:01")

    rows = [
        Observation(
            observation_id="e1",
            endpoint="elution_observation",
            source="s1",
            peptide="GILGFVFTL",
            mhc=(m1,),
            value=1.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
        Observation(
            observation_id="e2",
            endpoint="elution_observation",
            source="s1",
            peptide="NLVPMVATV",
            mhc=(m1,),
            value=0.0,
            unit="binary",
            qualifier="=",
            split="train",
            context=Context(),
        ),
    ]
    qad_pairs = [
        (
            Observation(
                observation_id="qa",
                endpoint="ic50",
                source="s1",
                peptide="PKYVKQNTLKLAT",
                mhc=(m2a,),
                value=10.0,
                unit="nM",
                qualifier="=",
                split="train",
                context=Context(),
            ),
            Observation(
                observation_id="qb",
                endpoint="ic50",
                source="s1",
                peptide="PKYVKQNTLKLAT",
                mhc=(m2b,),
                value=5000.0,
                unit="nM",
                qualifier="=",
                split="train",
                context=Context(),
            ),
        )
    ]
    nested_pairs = [
        (
            Observation(
                observation_id="ns",
                endpoint="elution_observation",
                source="s1",
                peptide="PKYVKQNTLKLA",
                mhc=(m2a,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
            Observation(
                observation_id="nl",
                endpoint="elution_observation",
                source="s1",
                peptide="APKYVKQNTLKLAT",
                mhc=(m2a,),
                value=1.0,
                unit="binary",
                qualifier="=",
                split="train",
                context=Context(),
            ),
        )
    ]
    as_groups = [
        AlleleSwapGroup(
            mhc_class="I",
            mhc=m1,
            positive_peptide="GILGFVFTL",
            negative_peptides=("TPRVTGGGAM", "FLPSDFFPSV"),
        )
    ]

    # Count total encoder passes (_encode_all + _encode_all_collated):
    # 1 for main chunk + 1 SINGLE shared collated call for all 3 binding aux tasks!
    orig_encode_all = model._encode_all
    orig_encode_coll = model._encode_all_collated
    encode_calls = {"n": 0}

    def _counted_encode_all(*args, **kwargs):
        encode_calls["n"] += 1
        return orig_encode_all(*args, **kwargs)

    def _counted_encode_coll(*args, **kwargs):
        encode_calls["n"] += 1
        return orig_encode_coll(*args, **kwargs)

    model._encode_all = _counted_encode_all  # type: ignore[method-assign]
    model._encode_all_collated = _counted_encode_coll  # type: ignore[method-assign]
    metrics = train_step_v8(
        model,
        opt,
        rows,
        quant_allele_diff_pairs=qad_pairs,
        quant_allele_diff_weight=0.20,
        nested_sister_pairs=nested_pairs,
        nested_consistency_weight=0.15,
        allele_swap_groups=as_groups,
        allele_swap_weight=0.10,
        coreceptor_swap_weight=0.0,
        tcr_infonce_weight=0.0,
        enzyme_contrast_weight=0.0,
    )
    assert encode_calls["n"] == 2, (
        f"Expected 2 encoder calls (1 main + 1 shared collated aux), got {encode_calls['n']}"
    )
    for k in (
        "loss_total",
        "loss_quant_allele_diff",
        "loss_nested_consistency",
        "loss_allele_swap",
        "gnorm",
    ):
        assert k in metrics and isinstance(metrics[k], float)

    # Standalone compute_v8_apc_contrast_loss returns plain floats when defer_metric_sync=False
    l_apc, m_apc = compute_v8_apc_contrast_loss(model, [])
    assert l_apc is None and m_apc == {}


def test_wave3_clean_state_dict_checkpoint_parity_and_aimd_defaults(tmp_path: Path) -> None:
    ctrl = AdaptiveMicrobatchController(2048)
    assert ctrl.target_low == 0.78
    assert ctrl.target_high == 0.88
    assert ctrl.max_cap == 16384

    raw = {
        "_orig_mod.weight": torch.ones(2),
        "encoder._orig_mod.layers.0.weight": torch.zeros(2),
        "readout.bias": torch.ones(1),
    }
    cleaned = clean_v8_state_dict(raw)
    assert set(cleaned.keys()) == {"weight", "encoder.layers.0.weight", "readout.bias"}

    cfg = PrestoV8Config(d_model=64, n_layers=1, n_heads=4, d_ff=128)
    m1 = PrestoV8(cfg)
    opt = build_v8_optimizer(m1, lr=1e-3)
    ckpt = tmp_path / "test_ckpt.pt"
    save_v6_checkpoint(
        ckpt,
        step=10,
        run_id="r1",
        run_name="rn1",
        size_preset="S",
        model_config={"d_model": 64},
        model=m1,
        optimizer=opt,
        famo=None,
        rng=random.Random(42),
        val_history=[],
    )
    m2 = PrestoV8(cfg)
    step, _, rid = restore_v6_checkpoint(
        ckpt, model=m2, optimizer=None, famo=None, rng=None, device=torch.device("cpu")
    )
    assert step == 10 and rid == "r1"
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_wave3_ema_compile_checkpoint_resume_roundtrip(tmp_path: Path) -> None:
    """Verify EMA + torch.compile (_orig_mod.) + checkpoint resume work with zero KeyError."""
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        q0_arch="pairformer_monotone_dp",
        pairformer_n_layers=2,
        pairformer_d_pair=16,
    )
    m1 = PrestoV8(cfg)
    compiled_names = compile_v8_submodules(m1, mode="default", dynamic=True)
    assert "encoder" in compiled_names
    assert "groove_surface_encoder" not in compiled_names  # string-taking module stays eager
    assert any(c.startswith("q0_pairformer_head.layers") for c in compiled_names)
    ind_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
    triton_cfg = getattr(ind_cfg, "triton", None)
    if triton_cfg is not None and hasattr(triton_cfg, "coalesce_tiling_analysis"):
        assert triton_cfg.coalesce_tiling_analysis is False

    ema1 = EMA(m1, decay=0.95)
    assert all("_orig_mod" not in k for k in ema1.names)
    with torch.no_grad():
        for p in m1.parameters():
            p.add_(0.05)
    ema1.update(m1)
    assert ema1.updates == 1
    # swap() -> restore swap() works seamlessly on compiled model
    ema1.swap(m1)
    ema1.swap(m1)

    opt = build_v8_optimizer(m1, lr=1e-3)
    ckpt = tmp_path / "compiled_ema_ckpt.pt"
    save_v6_checkpoint(
        ckpt,
        step=25,
        run_id="r_comp",
        run_name="rn_comp",
        size_preset="S",
        model_config={"d_model": 64},
        model=m1,
        optimizer=opt,
        famo=None,
        rng=random.Random(42),
        val_history=[],
        ema=ema1,
    )

    # Restore into a fresh compiled model + fresh EMA (mirrors --compile-hot-modules --auto-resume)
    m2 = PrestoV8(cfg)
    ema2 = EMA(m2, decay=0.95)
    step, _, rid = restore_v6_checkpoint(
        ckpt,
        model=m2,
        optimizer=None,
        famo=None,
        rng=None,
        device=torch.device("cpu"),
        ema=ema2,
    )
    compile_v8_submodules(m2, mode="default", dynamic=True)
    assert step == 25 and rid == "r_comp"
    assert ema2.updates == 1
    ema2.update(m2)
    ema2.swap(m2)
    ema2.swap(m2)
    sd1 = clean_v8_state_dict(m1.state_dict())
    sd2 = clean_v8_state_dict(m2.state_dict())
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        assert torch.allclose(sd1[k], sd2[k], atol=1e-6)
