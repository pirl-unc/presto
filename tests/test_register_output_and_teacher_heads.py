"""Unit tests for visible binding registers, pure register-gradient levers, and teacher heads."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.arrow_pool import ArrowObservationPool, build_nested_set_sister_sampler
from presto.data.modular import MHCInput, Observation
from presto.data.modular_sources import write_observations_parquet
from presto.inference.v9_unified import PrestoV9Unified, Question, Sample
from presto.models.presto_v8 import PrestoV8, PrestoV8Config, decode_binding_register
from presto.training.teacher_distill import (
    TEACHER_LICENSE_TIERS,
    TeacherDistillPool,
    TeacherDistillRecord,
    compute_v8_teacher_distill_loss,
)
from presto.training.train_v8 import (
    _compute_v8_chunk,
    _build_v8_plan,
    build_v8_optimizer,
    compute_v8_nested_consistency_loss,
    train_step_v8,
)


def _mhc_c1() -> MHCInput:
    return MHCInput(
        mhc_class="I",
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ",
        grooves_on_same_chain=True,
    )


def _mhc_c2() -> MHCInput:
    return MHCInput(
        mhc_class="II",
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        grooves_on_same_chain=False,
    )


def _make_model(
    *,
    q0_arch: str = "sliding_softpocket",
    coupled_boltzmann_kd: bool = True,
    boltzmann_kd_residual_bound: float = 0.0,
    enable_teacher_heads: bool = False,
    dedicated_ms_encoder: bool = True,
) -> PrestoV8:
    torch.manual_seed(17)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch=q0_arch,
        groove_grid_mode="imgt_core72",
        direct_pocket_bilinear=True,
        anchor_pinned_bulge=True,
        unified_register_priors=True,
        distinct_binding_assay_heads=True,
        dedicated_ms_encoder=dedicated_ms_encoder,
        coupled_boltzmann_kd=coupled_boltzmann_kd,
        boltzmann_kd_residual_bound=boltzmann_kd_residual_bound,
        enable_teacher_heads=enable_teacher_heads,
    )
    return PrestoV8(cfg)


@pytest.mark.parametrize("q0_arch", ["sliding_softpocket", "sliding_softpocket_fixed"])
def test_visible_binding_register_parity_and_simplex(q0_arch: str, tmp_path: Path) -> None:
    model = _make_model(q0_arch=q0_arch).eval()
    m1, m2 = _mhc_c1(), _mhc_c2()
    rows = [
        Observation(
            observation_id="o1",
            source="test",
            split="predict",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(m1,),
        ),
        Observation(
            observation_id="o2",
            source="test",
            split="predict",
            endpoint="ic50",
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
        ),
    ]
    with torch.no_grad():
        fb = model.forward_batch(rows, compute_receptors=False)
        preds = model(rows, compute_receptors=False)
        panels = model.predict_panel(rows)

    q0 = fb["q0"]
    assert q0 is not None and "reg_info" in q0
    ri = q0["reg_info"]
    probs = ri["cand_probs"]
    log_probs = ri["cand_log_probs"]
    pair_ids = ri["cand_pair_ids"]
    assert torch.allclose(torch.exp(log_probs), probs, atol=1e-5)
    for pi in range(2):
        p_sum = float(probs[pair_ids == pi].sum().item())
        assert abs(p_sum - 1.0) < 1e-4
        assert float(ri["reg_entropy"][pi].item()) >= -1e-6
        assert 0.0 <= float(ri["reg_norm_entropy"][pi].item()) <= 1.0 + 1e-5

    # Exact parity across V8Prediction, predict_panel, and PrestoV9Unified
    for i, row in enumerate(rows):
        r_pred = preds[i].binding_register
        r_panel = panels[i]["binding_register"]
        assert r_pred is not None and r_panel is not None
        assert r_pred == r_panel
        pep = row.peptide
        s0, s1 = r_pred["core_start"], r_pred["core_end"]
        assert r_pred["core"] == pep[s0:s1]
        assert r_pred["n_flank"] + r_pred["core"] + r_pred["c_flank"] == pep
        assert len(r_pred["pos_occupancy"]) == len(pep)
        assert len(r_pred["candidates"]) >= 1
        assert r_pred["candidates"][0]["core"] == r_pred["core"]
        assert r_pred["candidates"][0]["prob"] == r_pred["core_prob"]

    # PrestoV9Unified + EMA shadow checkpoint round-trip
    ckpt_p = tmp_path / "ema_shadow.pt"
    shadow_sd = {k: v.clone() for k, v in model.named_parameters()}
    torch.save(
        {
            "run_id": "test_reg",
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "ema_state_dict": {"updates": 10, "shadow": shadow_sd},
        },
        ckpt_p,
    )
    v9 = PrestoV9Unified.from_checkpoint(ckpt_p, device="cpu", use_ema=True)
    samp = Sample("s2", peptide="PKYVKQNTLKLAT", mhc=(m2,))
    ans = v9.predict_register(samp)
    assert ans.status == "ok"
    assert ans.endpoint == "binding_register"
    assert ans.unit == "offset_0based"
    assert ans.value == float(preds[1].binding_register["core_start"])
    assert ans.metadata["core"] == preds[1].binding_register["core"]
    assert ans.short()["core"] == preds[1].binding_register["core"]
    # Missing MHC returns missing_context cleanly
    ans_nomhc = v9.answer(Sample("s3", peptide="PKYVKQNTLKLAT"), Question("binding_register"))
    assert ans_nomhc.status == "missing_context"
    assert "mhc" in ans_nomhc.missing


def test_unbounded_boltzmann_kd_and_pure_register_gradients() -> None:
    model = _make_model(coupled_boltzmann_kd=True, boltzmann_kd_residual_bound=0.0)
    assert model.teacher_heads is None  # 0 teacher params in pure mode!
    m2 = _mhc_c2()

    # 1. Exact candidate-register CE inside core_align drives direct gradients into cand_energy_head
    crys_row = Observation(
        observation_id="crys1",
        source="pdb_crystal",
        split="train",
        endpoint="elution_observation",
        peptide="NPVVHFFKNIVTPR",
        mhc=(m2,),
        value=1.0,
        unit="binary",
        qualifier="=",
        provenance={"crystal_register": {"core_start": 3, "core_9mer": "VHFFKNIVT"}},
    )
    model.zero_grad(set_to_none=True)
    plan = _build_v8_plan([crys_row])
    loss, met = _compute_v8_chunk(model, [crys_row], plan, core_align_weight=0.5)
    loss.backward()
    assert "loss_core_align" in met and met["loss_core_align"] > 0.0
    assert model.q0_sliding_head is not None
    assert model.q0_sliding_head.cand_energy_head.weight.grad is not None
    assert float(model.q0_sliding_head.cand_energy_head.weight.grad.abs().sum().item()) > 0.0
    assert model.q0_sliding_head.direct_bilinear is not None
    assert model.q0_sliding_head.direct_bilinear.energy_head.weight.grad is not None
    assert (
        float(model.q0_sliding_head.direct_bilinear.energy_head.weight.grad.abs().sum().item())
        > 0.0
    )

    # 2. Asymmetric stop-grad nested-set Kd + shifted-register KL
    short_o = Observation(
        observation_id="ns_s",
        source="ms",
        split="train",
        endpoint="elution_observation",
        peptide="YVKQNTLKLAT",
        mhc=(m2,),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    long_o = Observation(
        observation_id="ns_l",
        source="ms",
        split="train",
        endpoint="elution_observation",
        peptide="CPKYVKQNTLKLATGMR",
        mhc=(m2,),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    model.zero_grad(set_to_none=True)
    nl, nm = compute_v8_nested_consistency_loss(
        model, [(short_o, long_o)], kd_weight=1.0, register_kl_weight=1.0
    )
    assert nl is not None
    assert nm["loss_nested_reg_kl"] >= 0.0
    assert nm["nested_reg_kl_pairs"] == 1.0
    nl.backward()
    assert model.q0_sliding_head.cand_energy_head.weight.grad is not None
    assert float(model.q0_sliding_head.cand_energy_head.weight.grad.abs().sum().item()) > 0.0

    # 3. Binder-only register entropy skips decoys & non-binders!
    decoy_row = Observation(
        observation_id="dec1",
        source="otf",
        split="train",
        endpoint="elution_observation",
        peptide="AAAAAAAAAAAAAA",
        mhc=(m2,),
        value=0.0,
        unit="binary",
        qualifier="=",
    )
    weak_row = Observation(
        observation_id="wk1",
        source="iedb",
        split="train",
        endpoint="ic50",
        peptide="GGGGGGGGGGGGGG",
        mhc=(m2,),
        value=50000.0,
        unit="nM",
        qualifier=">",
    )
    plan_neg = _build_v8_plan([decoy_row, weak_row])
    assert plan_neg.binder_ent_n == 0
    _, met_neg = _compute_v8_chunk(
        model, [decoy_row, weak_row], plan_neg, binder_reg_entropy_weight=0.1
    )
    assert "loss_binder_reg_entropy" not in met_neg

    plan_pos = _build_v8_plan([long_o, decoy_row])
    assert plan_pos.binder_ent_n == 1
    model.zero_grad(set_to_none=True)
    lp, met_pos = _compute_v8_chunk(
        model, [long_o, decoy_row], plan_pos, binder_reg_entropy_weight=0.1
    )
    assert "loss_binder_reg_entropy" in met_pos and met_pos["loss_binder_reg_entropy"] > 0.0
    lp.backward()
    assert model.q0_sliding_head.cand_energy_head.weight.grad is not None


def test_ms_physics_direct_weight_is_strictly_disjoint_from_q0() -> None:
    model = _make_model(dedicated_ms_encoder=True)
    im_rows = [
        Observation(
            observation_id=f"im_{i}",
            source="gomez",
            split="train",
            endpoint="ms_quantity:ion_mobility",
            peptide=pep,
            mhc=(),
            value=0.85 + 0.05 * i,
            qualifier="=",
            provenance={"run_group_id": "run1", "precursor_charge": 2},
        )
        for i, pep in enumerate(["GILGFVFTL", "SIINFEKL", "PKYVKQNTLK"])
    ]
    model.zero_grad(set_to_none=True)
    plan = _build_v8_plan(im_rows)
    loss, _ = _compute_v8_chunk(model, im_rows, plan, ms_physics_direct_weight=0.5)
    loss.backward()
    assert model.ms_backbone is not None
    ms_gn = sum(
        float(p.grad.abs().sum().item())
        for p in model.ms_backbone.parameters()
        if p.grad is not None
    )
    assert ms_gn > 0.0
    # Zero gradient into Q0 sliding head!
    assert model.q0_sliding_head is not None
    q0_gn = sum(
        float(p.grad.abs().sum().item())
        for p in model.q0_sliding_head.parameters()
        if p.grad is not None
    )
    assert q0_gn == 0.0


def test_calibrated_teacher_assay_and_register_heads_and_parquet_pool(tmp_path: Path) -> None:
    pure_m = _make_model(enable_teacher_heads=False)
    dist_m = _make_model(enable_teacher_heads=True)
    assert pure_m.teacher_heads is None
    assert dist_m.teacher_heads is not None
    assert sum(p.numel() for p in dist_m.parameters()) > sum(p.numel() for p in pure_m.parameters())

    m1, m2 = _mhc_c1(), _mhc_c2()
    recs = [
        TeacherDistillRecord(
            peptide="PKYVKQNTLKLAT",
            mhc=(m2,),
            teacher="netmhciipan_4_3",
            license_tier="academic_dtu",
            ba_log10_nm=1.37,
            el_prob=0.88,
            el_rank=0.58,
            core_start=2,
            core_len=9,
            core_rel=0.98,
            core_inverted=False,
        ),
        TeacherDistillRecord(
            peptide="NPVVHFFKNIVTPR",
            mhc=(m2,),
            teacher="netmhciipan_4_3",
            license_tier="academic_dtu",
            ba_log10_nm=2.10,
            el_prob=0.65,
            el_rank=1.9,
            core_start=3,
            core_len=9,
            core_rel=0.92,
            core_inverted=False,
        ),
        # Non-binder should supervise BA + EL, NOT core register!
        TeacherDistillRecord(
            peptide="GGGGGGGGGGGGGG",
            mhc=(m2,),
            teacher="netmhciipan_4_3",
            license_tier="academic_dtu",
            ba_log10_nm=4.60,
            el_prob=0.002,
            el_rank=85.0,
            core_start=1,
            core_len=9,
            core_rel=0.95,
            core_inverted=False,
        ),
        # Inverted core should be skipped by core CE
        TeacherDistillRecord(
            peptide="AKYVKQNTLKLAT",
            mhc=(m2,),
            teacher="netmhciipan_4_3",
            license_tier="academic_dtu",
            ba_log10_nm=1.80,
            el_prob=0.70,
            el_rank=1.1,
            core_start=2,
            core_len=9,
            core_rel=0.95,
            core_inverted=True,
        ),
        TeacherDistillRecord(
            peptide="GILGFVFTL",
            mhc=(m1,),
            teacher="mhcflurry_2",
            license_tier=TEACHER_LICENSE_TIERS["mhcflurry_2"],
            ba_log10_nm=1.41,
            el_prob=0.85,
            el_rank=0.19,
            proc_prob=0.42,
        ),
    ]

    dist_m.zero_grad(set_to_none=True)
    tl, tm = compute_v8_teacher_distill_loss(dist_m, recs)
    assert tl is not None
    # Exactly 2 binders with valid non-inverted cores!
    assert tm["teacher_core_n"] == 2.0
    assert tm["teacher_ba_n"] == 5.0
    assert tm["teacher_el_n"] == 5.0
    assert tm["teacher_proc_n"] == 1.0
    assert tm["loss_teacher_core"] > 0.0
    tl.backward()
    assert dist_m.q0_sliding_head is not None
    assert dist_m.q0_sliding_head.cand_energy_head.weight.grad is not None
    assert float(dist_m.q0_sliding_head.cand_energy_head.weight.grad.abs().sum().item()) > 0.0
    assert dist_m.teacher_heads.el_scale_raw["netmhciipan_4_3"].grad is not None
    assert dist_m.teacher_heads.proc_emb["mhcflurry_2"].grad is not None

    # Parquet shard round-trip + full train_step_v8 with CompositeMuonAdamW / AdamW
    pq_p = tmp_path / "teacher.parquet"
    schema = pa.schema(
        [
            ("peptide", pa.string()),
            ("mhc_id", pa.int32()),
            ("teacher", pa.string()),
            ("license_tier", pa.string()),
            ("ba_log10_nm", pa.float32()),
            ("el_prob", pa.float32()),
            ("el_rank", pa.float32()),
            ("proc_prob", pa.float32()),
            ("core_start", pa.int32()),
            ("core_len", pa.int32()),
            ("core_rel", pa.float32()),
            ("core_inverted", pa.bool_()),
        ],
        metadata={
            b"presto.mhc_catalog": json.dumps([asdict(m1), asdict(m2)]).encode("utf-8"),
            b"presto.teacher_distill_meta": json.dumps(
                {"license_tiers": ["academic_dtu", "permissive_apache_mit"]}
            ).encode("utf-8"),
        },
    )
    rows_d = [
        {
            "peptide": r.peptide,
            "mhc_id": 0 if r.mhc[0].mhc_class == "I" else 1,
            "teacher": r.teacher,
            "license_tier": r.license_tier,
            "ba_log10_nm": r.ba_log10_nm,
            "el_prob": r.el_prob,
            "el_rank": r.el_rank,
            "proc_prob": r.proc_prob,
            "core_start": r.core_start,
            "core_len": r.core_len,
            "core_rel": r.core_rel,
            "core_inverted": r.core_inverted,
        }
        for r in recs
    ]
    pq.write_table(
        pa.table({k: [rd[k] for rd in rows_d] for k in schema.names}, schema=schema), pq_p
    )
    pool = TeacherDistillPool.from_parquet(pq_p)
    assert len(pool) == 5
    sampled = pool.sample(random.Random(7), 4)
    assert len(sampled) == 4

    opt = build_v8_optimizer(dist_m, optimizer_type="adamw", lr=1e-3, fused_adamw=False)
    base_row = Observation(
        observation_id="b1",
        source="iedb",
        split="train",
        endpoint="ic50",
        peptide="PKYVKQNTLKLAT",
        mhc=(m2,),
        value=25.0,
        unit="nM",
        qualifier="=",
    )
    step_met = train_step_v8(
        dist_m,
        opt,
        [base_row],
        teacher_distill_records=sampled,
        teacher_distill_weight=0.25,
        binder_reg_entropy_weight=0.02,
    )
    assert step_met["loss_total"] > 0.0
    assert "loss_teacher_total" in step_met
    # Helper decode_binding_register works directly too
    with torch.no_grad():
        fb = dist_m.forward_batch([base_row], compute_receptors=False)
    reg = decode_binding_register("PKYVKQNTLKLAT", fb["q0"], 0)
    assert reg is not None and len(reg["core"]) >= 8


def test_arrow_nested_set_sister_sampler_end_to_end(tmp_path: Path) -> None:
    m2 = _mhc_c2()
    obs_list = [
        Observation(
            observation_id=f"e_{i}",
            source="ms",
            split="train",
            endpoint="elution_observation",
            peptide=pep,
            mhc=(m2,),
            value=1.0,
            unit="binary",
            qualifier="=",
        )
        for i, pep in enumerate(
            ["YVKQNTLKLAT", "PKYVKQNTLKLAT", "CPKYVKQNTLKLATGMR", "DDDDDDDDDDDDD"]
        )
    ]
    pq_p = tmp_path / "elut2.parquet"
    write_observations_parquet(pq_p, obs_list)
    pool = ArrowObservationPool.from_parquet(pq_p, split="train")
    sampler = build_nested_set_sister_sampler(pool, power=0.5)
    assert len(sampler) >= 1
    assert sampler.num_alleles == 1
    pairs = sampler.sample(random.Random(3), 4)
    assert len(pairs) == 4
    for lo, hi in pairs:
        assert len(lo.peptide) < len(hi.peptide)
        assert lo.peptide in hi.peptide


@pytest.mark.parametrize(
    "lengths", [[13, 13, 13], [8, 8, 10, 14, 42], [15, 8, 9, *range(42, 4, -1), 12, 8]]
)
def test_register_layout_projection_and_gradients(lengths):
    from presto.models.groove_geometry import unified_candidates_v2_cached
    from presto.models.register_layout import RegisterLayout

    torch.manual_seed(48)
    peptides = ["A" * length for length in lengths]
    layout = RegisterLayout.build(peptides, torch.device("cpu"))
    if lengths == sorted(lengths):
        assert layout.pair_order.numel() == layout.restore_order.numel() == 0
    expected = [
        (i, start, len(core))
        for i, peptide in enumerate(peptides)
        for start, core, _ in unified_candidates_v2_cached(peptide)
    ]
    assert (
        list(
            zip(
                layout.pair_ids.tolist(),
                layout.expand(layout.starts).tolist(),
                layout.expand(layout.lengths).tolist(),
                strict=True,
            )
        )
        == expected
    )
    assert layout.starts.numel() == sum(
        len(unified_candidates_v2_cached("A" * length)) for length in set(lengths)
    )

    width = max(lengths)
    states = torch.randn(len(peptides), width, 19, dtype=torch.float64, requires_grad=True)
    mask = torch.arange(width)[None, :] < layout.peptide_lengths[:, None]
    weights = torch.randn(len(mask), 11, width, dtype=states.dtype) * mask[:, None, :]
    dense = torch.bmm(layout.expand(weights), states.index_select(0, layout.pair_ids))
    grouped = layout.project(states, weights)
    torch.testing.assert_close(grouped, dense)
    gradient = torch.randn_like(dense)
    torch.testing.assert_close(
        torch.autograd.grad(grouped, states, gradient),
        torch.autograd.grad(dense, states, gradient),
    )


@pytest.mark.parametrize("arch", ["sliding_softpocket", "sliding_softpocket_fixed"])
def test_register_head_does_not_copy_peptides_per_span(arch, monkeypatch):
    from presto.models.register_layout import RegisterLayout, spans_for_length

    model = _make_model(q0_arch=arch).train()
    lengths = [12, 42, 9, 8, 16, 12, 15, 5, 13]
    mhc = (_mhc_c1(), _mhc_c2())
    rows = [
        Observation(
            observation_id=str(i),
            source="fixture",
            endpoint="ic50",
            peptide=("ACDEFGHIKLMNPQRSTVWY" * 3)[i : i + length],
            mhc=mhc,
        )
        for i, length in enumerate(lengths)
    ]
    candidates = len(mhc) * sum(len(spans_for_length(n)) for n in lengths)
    original = torch.Tensor.index_select

    def check_gather(tensor, dim, index):
        if dim == 0 and tensor.ndim == 3 and tensor.shape[1] == max(lengths):
            assert index.numel() != candidates, "Replicated a padded peptide for every register"
        return original(tensor, dim, index)

    def evaluate():
        model.zero_grad(set_to_none=True)
        torch.manual_seed(428)
        out = model.forward_batch(rows, compute_receptors=False)
        info = out["q0"]["reg_info"]
        assert info["cand_probs"].numel() == candidates
        loss = out["primary_mu"].mean() + info["cand_probs"].square().mean()
        loss.backward()
        return (
            out["primary_mu"].detach(),
            info["cand_probs"].detach(),
            {name: p.grad for name, p in model.named_parameters() if p.grad is not None},
        )

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "index_select", check_gather)
        grouped = evaluate()

    def dense(layout, states, weights):
        return torch.bmm(layout.expand(weights), states.index_select(0, layout.pair_ids))

    monkeypatch.setattr(RegisterLayout, "project", dense)
    torch.testing.assert_close(grouped, evaluate(), rtol=1e-5, atol=1e-5)
