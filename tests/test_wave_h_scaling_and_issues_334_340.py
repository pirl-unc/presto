"""Regression tests for Wave H scaling fixes and Review 2 P0 issues (#334-#340)."""

from __future__ import annotations

import json
import random
import tarfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from presto.data.batch_recipe import BatchRecipe
from presto.data.modular import Context, MHCInput, Observation
from presto.models.config import PrestoConfig
from presto.models.ensemble import load_checkpoint_strict
from presto.models.presto import Presto
from presto.training.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    read_val_trajectory_record,
    run_durable_evaluation_step,
    upsert_val_trajectory_record,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.runner_allocation import (
    RunnerBatchAllocationConfig,
    RunnerBatchAllocator,
)
from presto.training.shared_bank_negatives import (
    BankDecoyEntry,
    SharedBankNegativeEngine,
    build_known_allele_positive_il_index,
)
from presto.training.train_config import TrainConfig


def _tiny_model() -> Presto:
    return Presto(PrestoConfig.from_dict({"d_model": 32, "n_heads": 4, "n_layers": 1}))


def _mhc1(seed_ch: str) -> MHCInput:
    g1 = (seed_ch * 45 + "A" * 45)[:90]
    g2 = ("D" * 45 + seed_ch * 45)[:90]
    return MHCInput(
        mhc_class="I",
        groove1=g1,
        groove2=g2,
        grooves_on_same_chain=True,
    )


def test_wave_h_langmuir_k50_and_hill_bounds_exact_at_init_and_clamped() -> None:
    """K_50 and Hill are exact (500 nM, 1.0) at init and cannot collapse under drift."""
    model = _tiny_model()
    phys0 = model.presentation_physics_summary()
    assert abs(float(phys0["loading_half_max_kd_nm"]) - 500.0) < 0.5
    assert abs(float(phys0["loading_hill_exponent"]) - 1.0) < 1e-3

    with torch.no_grad():
        model.pres_kd_center.fill_(-10.0)
        model.pres_kd_slope_raw.fill_(-20.0)
    phys_lo = model.presentation_physics_summary()
    assert 150.0 <= float(phys_lo["loading_half_max_kd_nm"]) <= 165.0
    assert 0.65 <= float(phys_lo["loading_hill_exponent"]) <= 0.75

    with torch.no_grad():
        model.pres_kd_center.fill_(10.0)
        model.pres_kd_slope_raw.fill_(20.0)
    phys_hi = model.presentation_physics_summary()
    assert 1500.0 <= float(phys_hi["loading_half_max_kd_nm"]) <= 1650.0
    assert 1.45 <= float(phys_hi["loading_hill_exponent"]) <= 1.501


def test_wave_h_shared_bank_positive_exclusion_semihard_cap_and_diploid_limits() -> None:
    """SharedBankNegativeEngine excludes known positives, semi-hard pushes, and caps diploid."""
    model = _tiny_model()
    alleles = tuple(_mhc1(ch) for ch in "ACDEFG")
    known_pos_pep = "GILGFVFTL"
    pos_row = Observation(
        observation_id="el_pos_0",
        source="ms",
        endpoint="elution_observation",
        peptide=known_pos_pep,
        mhc=alleles,
        value=1.0,
        unit="binary",
        context=Context(delivery="endogenous"),
    )
    other_pos = Observation(
        observation_id="el_pos_known",
        source="ms",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(alleles[0],),
        value=1.0,
        unit="binary",
        context=Context(delivery="endogenous"),
    )
    neg_row = Observation(
        observation_id="el_neg_0",
        source="ms",
        endpoint="elution_observation",
        peptide="VVVVVVVVV",
        mhc=(alleles[0],),
        value=0.0,
        unit="binary",
        context=Context(delivery="endogenous"),
    )

    known_idx = build_known_allele_positive_il_index([[pos_row, other_pos, neg_row]])
    ak0 = (alleles[0].groove1, alleles[0].groove2, alleles[0].grooves_on_same_chain)
    assert "NLVPMVATV" in known_idx[ak0]
    assert "VVVVVVVVV" not in known_idx[ak0]

    # Build a tiny proteome containing NLVPMVATV + plenty of clean random 9-mers
    aa = "ACDEFGHKMNPQRSTVWY"
    prots = {f"P{i}": "".join(aa[(i * 7 + j * 3) % len(aa)] for j in range(60)) for i in range(40)}
    prots["P_KNOWN"] = "AAAAANLVPMVATVAAAAA" + prots["P0"]
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=prots,
        k_uniform=2,
        k_same_protein=0,
        k_hard=0,
        decoy_loss_weight=0.85,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.50,
        hard_negative_weight=0.80,
        apply_to_all_elution_positives=True,
    )
    eng = SharedBankNegativeEngine(
        otf,
        k_neg=50,
        k_hard=8,
        bank_size_per_class=56,
        n_disjoint_sets=4,
        known_allele_pos_il=known_idx,
        semi_hard_max_logit=0.0,
    )
    assert eng.hard_cache.ring_size == 256

    # Seed hard cache with 15 decoys per allele INCLUDING known positive NLVPMVATV
    for idx_a, m in enumerate(alleles):
        ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
        entries = [
            BankDecoyEntry(
                peptide="NLVPMVATV",
                il_key="NLVPMVATV",
                source_n="",
                source_c="",
                n_terminus=False,
                c_terminus=False,
                protein_id="PK",
            )
        ] + [
            BankDecoyEntry(
                peptide=f"{aa[(idx_a * 3 + j) % len(aa)]}QWER{aa[(j * 5) % len(aa)]}YKL",
                il_key=f"{aa[(idx_a * 3 + j) % len(aa)]}QWER{aa[(j * 5) % len(aa)]}YKL",
                source_n="",
                source_c="",
                n_terminus=False,
                c_terminus=False,
                protein_id=f"H{idx_a}_{j}",
            )
            for j in range(14)
        ]
        eng.hard_cache.push_allele_hits({ak: entries})

    sb_early = eng.build_collated_bank([pos_row], model, random.Random(7), step=1, total_steps=2400)
    sb_late = eng.build_collated_bank(
        [pos_row], model, random.Random(7), step=2400, total_steps=2400
    )
    assert sb_early is not None and sb_late is not None
    # 6-allele diploid hard budget capped at 12/50 (24%), never 28/50 (56%)!
    assert sb_early.n_hard_assigned == 12
    assert "NLVPMVATV" not in sb_early.decoy_peptides
    # Lockstep cosine decay of hard_w (early ~0.80 -> late ~0.47 <= fresh_w=0.50)
    w_early_hard = float(sb_early.pos_neg_weight[sb_early.pos_neg_is_hard].mean().item())
    w_late_hard = float(sb_late.pos_neg_weight[sb_late.pos_neg_is_hard].mean().item())
    w_late_fresh = float(sb_late.pos_neg_weight[~sb_late.pos_neg_is_hard].mean().item())
    assert w_early_hard == pytest.approx(0.80, abs=1e-3)
    assert w_late_hard < 0.50 and w_late_hard <= w_late_fresh

    # Semi-hard harvesting rejects >0.0 logits AND already-replayed pairs (pair_is_fresh=False)
    eng.hard_cache._by_allele.clear()
    n_pairs = int(sb_early.pair_decoy_idx.numel())
    assert sb_early.pair_is_fresh is not None
    scores = torch.full((n_pairs,), 2.5)  # all > semi_hard_max_logit=0.0 -> rejected
    assert eng.update_hard_cache_from_scores(sb_early, scores) == 0
    # Mark one fresh pair at -0.5 (semi-hard) and all replayed pairs at -0.2 (must be skipped)
    scores2 = torch.where(sb_early.pair_is_fresh, torch.tensor(2.5), torch.tensor(-0.2))
    fresh_idx = int(torch.nonzero(sb_early.pair_is_fresh, as_tuple=False)[0].item())
    scores2[fresh_idx] = -0.5
    pushed = eng.update_hard_cache_from_scores(sb_early, scores2)
    assert pushed == 1


def test_wave_h_small_stream_epoch_caps_and_aux_cadence_defaults() -> None:
    """Default aux_every_k_steps is 1; off-cadence skips TCR; all small streams capped."""
    cfg_default = TrainConfig()
    assert cfg_default.sampling.aux_every_k_steps == 1

    recipe = BatchRecipe.default_multipass_recipe()
    pool_sizes = {
        "class1_elution_ms": 2_514_462,
        "class2_elution_ms": 1_002_895,
        "untyped_elution_ms": 353_782,
        "class1_quantitative_affinity": 219_581,
        "class1_qualitative_binding": 45_106,
        "class2_quantitative_affinity": 107_108,
        "class2_qualitative_binding": 457_808,
        "peptide_mhc_stability": 17_648,
        "class1_tcell_response": 96_492,
        "class2_tcell_response": 56_860,
        "paired_tcr_recognition": 20_814,
        "antigen_processing_cleavage": 342_654,
        "bulk_proteomics_digests": 1_872_936,
        "apc_perturbation_contrasts": 2_054_088,
        "yeast_display_binding": 1_071_973,
        "nk_receptor_binding": 46_493,
        "quantitative_ms_abundance": 2_843,
        "ms_retention_time": 3_642_292,
        "ms_ion_mobility": 1_310_151,
        "paired_dia_vs_dda_ms": 4_486,
        "pdb_crystal_registers": 463,
        "class2_nested_set_pairs": 352_742,
        "cross_allele_affinity_pairs": 394_565,
    }
    alloc = RunnerBatchAllocator(
        recipe,
        pool_sizes,
        RunnerBatchAllocationConfig(
            batch_size=4096,
            total_steps=2400,
            use_multipass_recipe=True,
            protected_core_famo=True,
            is_v8=True,
            use_wave10_shards=True,
            use_wave11_shards=True,
            scale_aux_with_batch_size=True,
            aux_every_k_steps=1,
        ),
    )
    proj = {r["stream_name"]: r for r in alloc.project_epoch_coverage()}
    assert proj["peptide_mhc_stability"]["projected_epochs"] <= 5.0
    assert proj["class1_quantitative_affinity"]["projected_epochs"] <= 5.0
    assert proj["class2_quantitative_affinity"]["projected_epochs"] <= 5.0
    assert proj["class1_tcell_response"]["projected_epochs"] <= 4.0
    assert proj["class2_tcell_response"]["projected_epochs"] <= 4.0
    assert proj["paired_tcr_recognition"]["projected_epochs"] <= 6.0
    assert proj["nk_receptor_binding"]["projected_epochs"] <= 5.0
    assert proj["pdb_crystal_registers"]["projected_epochs"] <= 25.0

    # Off-cadence aux_every_k_steps=2 allocates 0 paired_tcr_recognition on even steps
    alloc_k2 = RunnerBatchAllocator(
        recipe,
        pool_sizes,
        RunnerBatchAllocationConfig(
            batch_size=4096,
            total_steps=20,
            use_multipass_recipe=True,
            aux_every_k_steps=2,
        ),
    )
    assert alloc_k2.step_allocation(1).counts["paired_tcr_recognition"] > 0
    assert alloc_k2.step_allocation(2).counts["paired_tcr_recognition"] == 0


def test_issue_334_runplz_main_binds_only_declared_args_and_validates() -> None:
    """#334: train_presto.main must not leak local imports into TrainConfig and must validate."""
    from presto.scripts import train_presto as runner

    entry = getattr(runner.main, "fn", getattr(runner.main, "__wrapped__", runner.main))
    fake = SimpleNamespace(remote=Mock(return_value={"ok": True}))
    with patch.object(runner, "run_presto", fake):
        entry(hitlist_export_dir="release", steps=7)
    assert fake.remote.call_count == 1
    call_kw = fake.remote.call_args.kwargs
    assert call_kw["hitlist_export_dir"] == "release"
    assert call_kw["steps"] == 7

    fake_bad = SimpleNamespace(remote=Mock(return_value={}))
    with patch.object(runner, "run_presto", fake_bad):
        with pytest.raises(ValueError, match="eval-every-steps"):
            entry(hitlist_export_dir="release", steps=7, eval_every_steps=0)
    assert fake_bad.remote.call_count == 0


def test_issues_335_and_336_fresh_eval_never_reuses_stale_scores_and_keeps_finalized_fields(
    tmp_path: Path,
) -> None:
    """#335/#336: Fresh runs always evaluate; recovery replays exact run_id; callbacks persist."""
    val_path = tmp_path / "val_trajectory.jsonl"
    # Seed duplicate stale rows for same (run_id, step) plus a missing-run_id legacy row
    val_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 10, "score": 99}),
                json.dumps({"run_id": "r", "step": 10, "score": 1}),
                json.dumps({"run_id": "r", "step": 10, "score": 3}),
                json.dumps({"run_id": "other", "step": 10, "score": 7}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Fresh evaluation (already_saved_pending=False) MUST invoke evaluator and overwrite stale rows
    eval_calls = 0
    saved_history_snapshots: list[list[dict[str, object]]] = []
    history: list[dict[str, object]] = [
        {"run_id": "other", "step": 10, "score": 7},
        {"run_id": "r", "step": 10, "score": 1},
        {"run_id": "r", "step": 10, "score": 3},
    ]

    def _eval(st: int) -> dict[str, object]:
        nonlocal eval_calls
        eval_calls += 1
        return {"step": st, "score": 2}

    def _on_res(rec: dict[str, object]) -> None:
        rec["finalized"] = True

    def _save(st: int, pending: int | None, include_val: bool) -> None:
        if include_val:
            saved_history_snapshots.append([dict(r) for r in history])

    out = run_durable_evaluation_step(
        step=10,
        run_id="r",
        val_history=history,
        val_path=val_path,
        save_checkpoint_fn=_save,
        evaluate_fn=_eval,
        already_saved_pending=False,
        evaluation_id="attempt-2",
        on_result_fn=_on_res,
    )
    assert eval_calls == 1
    assert out["score"] == 2 and out["finalized"] is True
    assert history[-1]["score"] == 2 and history[-1]["finalized"] is True
    assert saved_history_snapshots[-1][-1]["finalized"] is True
    reloaded = read_val_trajectory_record(val_path, run_id="r", step=10)
    assert reloaded is not None and reloaded["score"] == 2 and reloaded["finalized"] is True
    # Unrelated run preserved; duplicates for ('r', 10) collapsed to 1 row
    other_rec = read_val_trajectory_record(val_path, run_id="other", step=10)
    assert other_rec is not None and other_rec["score"] == 7

    # Recovery (already_saved_pending=True) replays the persisted ('r', 10) row with 0 eval calls
    rec_calls = 0
    hist2: list[dict[str, object]] = []

    def _eval_should_not_run(st: int) -> dict[str, object]:
        nonlocal rec_calls
        rec_calls += 1
        return {"step": st, "score": 999}

    out_rec = run_durable_evaluation_step(
        step=10,
        run_id="r",
        val_history=hist2,
        val_path=val_path,
        save_checkpoint_fn=lambda *_: None,
        evaluate_fn=_eval_should_not_run,
        already_saved_pending=True,
        evaluation_id="attempt-2",
    )
    assert rec_calls == 0
    assert out_rec["score"] == 2

    assert history == [other_rec, out]
    assert out == history[-1] == saved_history_snapshots[-1][-1] == reloaded == out_rec
    # A new pending checkpoint can share the run ID and step but precede its own JSONL write.
    for attempt in ("attempt-3", None):
        recovered = run_durable_evaluation_step(
            step=10,
            run_id="r",
            val_history=[],
            val_path=val_path,
            save_checkpoint_fn=lambda *_: None,
            evaluate_fn=_eval,
            already_saved_pending=True,
            evaluation_id=attempt,
        )
        assert recovered.get("evaluation_id") == attempt
    assert eval_calls == 3

    # Missing-run_id row is NOT matched for a new run_id during recovery
    assert read_val_trajectory_record(val_path, run_id="brand_new", step=10) is None

    # Duplicate upsert consistency (#336)
    val_dup = tmp_path / "dup.jsonl"
    val_dup.write_text(
        json.dumps({"run_id": "x", "step": 5, "score": 1})
        + "\n"
        + json.dumps({"run_id": "x", "step": 5, "score": 3})
        + "\n",
        encoding="utf-8",
    )
    upsert_val_trajectory_record(val_dup, {"step": 5, "score": 9}, run_id="x")
    got_dup = read_val_trajectory_record(val_dup, run_id="x", step=5)
    assert got_dup is not None and got_dup["score"] == 9


def test_issue_340_archive_member_selection_honors_use_ema_and_reports_truth(
    tmp_path: Path,
) -> None:
    """#340: Honor use_ema=False on tar archives, report selected_member & accurate used_ema."""
    model = _tiny_model()
    sd_last = {k: v.clone() for k, v in model.state_dict().items()}
    sd_ema = {k: v.clone() for k, v in model.state_dict().items()}
    first_k = next(iter(sd_last))
    sd_last[first_k] = torch.full_like(sd_last[first_k], 1.25)
    sd_ema[first_k] = torch.full_like(sd_ema[first_k], 2.75)

    last_pt = tmp_path / "last.pt"
    ema_pt = tmp_path / "ema.pt"
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_config": model.config.to_dict(),
            "model_state_dict": sd_last,
            "step": 7,
        },
        last_pt,
    )
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_config": model.config.to_dict(),
            "model_state_dict": sd_ema,
            "step": 8,
        },
        ema_pt,
    )

    # Test both member insertion orders
    for idx, order in enumerate((("ema.pt", "last.pt"), ("last.pt", "ema.pt"))):
        tar_p = tmp_path / f"snap_{idx}.tar"
        with tarfile.open(tar_p, "w") as tf:
            for name in order:
                tf.add(tmp_path / name, arcname=f"demo/{name}")

        m_raw, meta_raw = load_checkpoint_strict(tar_p, use_ema=False)
        assert meta_raw["step"] == 7
        assert meta_raw["selected_member"] == "demo/last.pt"
        assert meta_raw["used_ema"] is False
        assert float(m_raw.state_dict()[first_k].flatten()[0].item()) == pytest.approx(1.25)

        m_ema, meta_ema = load_checkpoint_strict(tar_p, use_ema=True)
        assert meta_ema["step"] == 8
        assert meta_ema["selected_member"] == "demo/ema.pt"
        assert meta_ema["used_ema"] is True
        assert float(m_ema.state_dict()[first_k].flatten()[0].item()) == pytest.approx(2.75)

    # Empty shadow must report used_ema=False and ema_overlay_count=0
    empty_shadow_pt = tmp_path / "empty_shadow.pt"
    torch.save(
        {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_config": model.config.to_dict(),
            "model_state_dict": sd_last,
            "ema_state_dict": {"updates": 4, "shadow": {}},
            "step": 9,
        },
        empty_shadow_pt,
    )
    _, meta_es = load_checkpoint_strict(empty_shadow_pt, use_ema=True)
    assert meta_es["used_ema"] is False
    assert meta_es["ema_overlay_count"] == 0


def test_issues_337_and_338_dedup_step1500_and_enforce_test_accessed_provenance(
    tmp_path: Path,
) -> None:
    """#337/#338: Deduplicate Step-1500 runs, recover final arm names, and enforce test_accessed."""
    from presto.scripts.build_disjoint_sota_summary import (
        DISJOINT_SOTA,
        LEGACY_S14_MAP,
        build_summary,
    )

    def _ckpt(pct: float, step: int = 2400) -> dict[str, object]:
        return {
            "meta": {"step": step},
            "sota_14panel_summary": {
                "panels": {
                    old_k: {"pct_sota": pct, "raw": DISJOINT_SOTA[new_k] * (pct / 100.0)}
                    for new_k, old_k in LEGACY_S14_MAP.items()
                }
            },
            "v16_peptide_family_289_disjoint_cls2": {
                "fam_balanced_spearman": DISJOINT_SOTA["ii_fam"]
            },
            "codex_676_cls2": {"pct_sota_within_allele": 120.0},
        }

    g2_root = tmp_path / "2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp" / "results"
    (g2_root / "mid_eval").mkdir(parents=True)
    (g2_root / "final" / "G3").mkdir(parents=True)
    (g2_root / "final" / "G2").mkdir(parents=True)
    (g2_root / "final" / "G0").mkdir(parents=True)

    # #337: both mid_eval/G3_val_trajectory.jsonl (max=1600) and final/G3/val_trajectory.jsonl
    # (max=2400) plus a partial-only mid_eval/G1_val_trajectory.jsonl (must not floor to 2400!)
    rec_1600 = {
        "step": 1600,
        "run_id": "G3_run_s42",
        "sota_scoreboard": {"matched_6metric_avg_pct": 95.0},
    }
    rec_2400 = {
        "step": 2400,
        "run_id": "G3_run_s42",
        "sota_scoreboard": {"matched_6metric_avg_pct": 96.0},
    }
    (g2_root / "mid_eval" / "G3_val_trajectory.jsonl").write_text(
        json.dumps(rec_1600) + "\n", encoding="utf-8"
    )
    (g2_root / "final" / "G3" / "val_trajectory.jsonl").write_text(
        json.dumps(rec_1600) + "\n" + json.dumps(rec_2400) + "\n", encoding="utf-8"
    )
    (g2_root / "mid_eval" / "G1_val_trajectory.jsonl").write_text(
        json.dumps(
            {
                "step": 1600,
                "run_id": "G1_run_s42",
                "sota_scoreboard": {"matched_6metric_avg_pct": 94.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # #338: G3 is test_accessed=False (admitted), G2 is test_accessed=True (excluded!),
    # G0 omits test_accessed (legacy unknown -> provenance flagged!)
    (g2_root / "final" / "G3" / "disjoint_14panel_eval.json").write_text(
        json.dumps({"test_accessed": False, "checkpoints": {"G3": _ckpt(101.0)}}),
        encoding="utf-8",
    )
    (g2_root / "final" / "G2" / "disjoint_14panel_eval.json").write_text(
        json.dumps({"test_accessed": True, "checkpoints": {"G2": _ckpt(109.0)}}),
        encoding="utf-8",
    )
    (g2_root / "final" / "G0" / "disjoint_14panel_eval.json").write_text(
        json.dumps({"checkpoints": {"G0": _ckpt(99.0)}}),
        encoding="utf-8",
    )

    md_out = tmp_path / "summary.md"
    json_out = tmp_path / "summary.json"
    d_rows, s_rows = build_summary(exp_root=tmp_path, md_out=md_out, json_out=json_out)

    # #337 assertions: 2 unique runs (G3 deduped across mid_eval+final, G1 partial at max=1600)
    assert len(s_rows) == 2
    by_model = {r.model: r for r in s_rows}
    assert "final" not in by_model
    assert by_model["G3 (L synth)"].max_step == 2400
    assert by_model["G1 (M+B3+C2b)"].max_step == 1600  # observed max, NOT floored to 2400!

    # #338 assertions: G2 (test_accessed=True) excluded; G0 (missing) triggers unknown provenance
    models_d = [r.model for r in d_rows]
    assert "G3 (L synth)@2400" in models_d
    assert "G0 (M F3)@2400" in models_d
    assert all("G2" not in m for m in models_d)
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    md_text = md_out.read_text(encoding="utf-8")
    assert payload["generator_test_accessed"] is False
    assert payload["test_accessed"] == "unknown"
    assert payload["inputs_test_accessed_status"] == "excluded_flagged_and_unknown_legacy"
    assert len(payload["excluded_test_accessed_sources"]) == 1
    assert "G2/disjoint_14panel_eval.json" in payload["excluded_test_accessed_sources"][0]
    assert "Excluded `test_accessed=True` inputs" in md_text
    assert "Legacy inputs missing `test_accessed` metadata" in md_text
