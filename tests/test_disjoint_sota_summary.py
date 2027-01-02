"""Tests for scripts/build_disjoint_sota_summary.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from presto.scripts.build_disjoint_sota_summary import (
    CORE12_KEYS,
    DISJOINT_SOTA,
    LEGACY_S14_MAP,
    build_summary,
    extract_disjoint_metrics,
)


def _make_full_disjoint_ckpt(pct: float = 100.0, step: int = 2400) -> dict[str, object]:
    panels = {
        old_k: {"pct_sota": pct, "raw": DISJOINT_SOTA[new_k] * (pct / 100.0)}
        for new_k, old_k in LEGACY_S14_MAP.items()
    }
    return {
        "meta": {"step": step},
        "sota_14panel_summary": {"panels": panels},
        "v16_peptide_family_289_disjoint_cls2": {"fam_balanced_spearman": DISJOINT_SOTA["ii_fam"]},
        "codex_676_cls2": {"pct_sota_within_allele": 125.0},
    }


def test_extract_disjoint_metrics_core12_and_diagnostics() -> None:
    m = extract_disjoint_metrics(_make_full_disjoint_ckpt(pct=102.5))
    assert m["mean12"] == 102.5
    assert m["med12"] == 102.5
    assert m["ii_fam"] == 100.0
    assert m["ii_wa"] == 125.0
    for key in CORE12_KEYS:
        assert m[key] == 102.5


def test_build_summary_auto_discovers_wave_g2_final(tmp_path: Path) -> None:
    g2_fin = tmp_path / "2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/results/final/G3"
    g2_fin.mkdir(parents=True)
    (g2_fin / "disjoint_14panel_eval.json").write_text(
        json.dumps(
            {"test_accessed": False, "checkpoints": {"G3": _make_full_disjoint_ckpt(101.2)}}
        ),
        encoding="utf-8",
    )
    (g2_fin / "summary.json").write_text(
        json.dumps(
            {
                "final_val": {
                    "sota_scoreboard": {
                        "extended_pct_sota": {"chicken_clsII_zero_flank": {"pct_of_sota": 112.0}}
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    md_out = tmp_path / "summary.md"
    json_out = tmp_path / "summary.json"
    d_rows, s_rows = build_summary(exp_root=tmp_path, md_out=md_out, json_out=json_out)
    assert len(d_rows) == 1
    assert s_rows == []
    assert d_rows[0].data == "v20"
    assert d_rows[0].wave == "G2"
    assert d_rows[0].step == 2400
    assert d_rows[0].metrics["mean12"] == 101.2
    assert d_rows[0].metrics["ii_chk"] == 112.0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["test_accessed"] is False
    assert payload["training_overlap_status"] == "unverified_by_aggregate_report"
    assert "Training overlap is unverified" in md_out.read_text()
    assert "G3 (L synth)@2400" in md_out.read_text(encoding="utf-8")


def test_conflicting_comparison_snapshots_keep_independent_seeds(tmp_path: Path) -> None:
    root = tmp_path / "2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/results"
    mid = root / "mid_eval/G2_val_trajectory.jsonl"
    final = root / "final/G2/val_trajectory.jsonl"
    mid.parent.mkdir(parents=True)
    final.parent.mkdir(parents=True)

    def row(seed: int, step: int, score: float) -> str:
        return (
            json.dumps(
                {
                    "run_id": f"G2_s{seed}",
                    "step": step,
                    "sota_scoreboard": {"matched_6metric_avg_pct": score},
                }
            )
            + "\n"
        )

    mid.write_text(row(42, 1600, 80) + row(43, 1600, 84))
    final.write_text(row(42, 1600, 90) + row(42, 2400, 92))
    with pytest.warns(UserWarning, match="Conflicting metrics.*G2_s42"):
        _, rows = build_summary(
            exp_root=tmp_path, md_out=tmp_path / "out.md", json_out=tmp_path / "out.json"
        )
    assert [(r.metrics["m6"], r.max_step) for r in rows] == [(90, 2400), (84, 1600)]


def test_evaluation_resume_preserves_input_provenance(tmp_path: Path) -> None:
    from presto.scripts.eval_v16_disjoint_checkpoints import _load_evaluation_output

    path = tmp_path / "results.json"
    assert _load_evaluation_output(path)["test_accessed"] is False
    old = {"checkpoints": {"a": {"score": 0.5}}}
    path.write_text(json.dumps(old))
    assert _load_evaluation_output(path) == {**old, "test_accessed": "unknown"}
    flagged = {**old, "test_accessed": True}
    path.write_text(json.dumps(flagged))
    with pytest.raises(ValueError, match="results.json.*test_accessed=True"):
        _load_evaluation_output(path)
    assert json.loads(path.read_text()) == flagged


def test_explicit_checkpoint_refresh_is_fresh_and_atomic(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from presto.scripts import eval_v16_disjoint_checkpoints as cli

    output = tmp_path / "results.json"
    output.write_text(
        json.dumps({"checkpoints": {"same": {"score": "stale"}, "keep": {"score": "saved"}}})
    )
    flags = ["--out", str(output), "--ckpt", "same=current.pt", "--device", "cpu"]
    for flag in ("--pf289-path", "--stab-val-path", "--sota-json"):
        flags.extend([flag, str(tmp_path / "unused")])
    monkeypatch.setattr(cli, "STABPAN_TRAIN_PATH", tmp_path / "unused")
    monkeypatch.setattr(cli, "verify_loaded_overlap_sources", lambda *args: None)
    monkeypatch.setattr(
        cli, "load_hitlist_v2_release", lambda *args, **kwargs: SimpleNamespace(streams={})
    )
    monkeypatch.setattr(cli, "OnTheFlyElutionDecoySampler", lambda **kwargs: object())
    seen = []

    def load(path, device):
        seen.append(path)
        return object(), {"step": len(seen)}

    monkeypatch.setattr(cli, "_load_v8_checkpoint", load)
    monkeypatch.setattr(sys, "argv", ["eval", *flags])
    cli.main()
    saved = json.loads(output.read_text())
    assert seen == ["current.pt"]
    assert saved["checkpoints"]["same"]["meta"]["step"] == 1
    assert saved["checkpoints"]["keep"] == {"score": "saved"}
    assert saved["test_accessed"] == "unknown"

    def fail(*args, **kwargs):
        raise OSError("out of space")

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="out of space"):
        cli.main()
    assert seen == ["current.pt", "current.pt"]
    assert json.loads(output.read_text()) == saved
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize(
    "invalid", ["same=two.pt", "oops", "=no-label.pt", "key=", "bad=a.pt,,c.pt"]
)
def test_invalid_checkpoint_requests_fail_before_loading(invalid, monkeypatch, tmp_path):
    import sys
    from presto.scripts import eval_v16_disjoint_checkpoints as cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--ckpt", "same=one.pt", "--ckpt", invalid, "--out", str(tmp_path / "out")],
    )
    monkeypatch.setattr(
        cli, "verify_loaded_overlap_sources", lambda *args: pytest.fail("loaded data")
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_registered_campaign_uses_checked_sources_and_ignores_live_copies(tmp_path):
    results = tmp_path / "2027-01-01_new/results"
    folder = results / "arms" / "B"
    folder.mkdir(parents=True)
    # Only use the CSV for metadata. Recompute all scores from the original JSON.
    (results / "final.csv").write_text(
        "arm,release,wave,model,schedule_note,step,run_id,mean12\n"
        "B,v27,W,B control,post-decay,2400,runB,999\n"
    )
    panel = _make_full_disjoint_ckpt(97.5)
    panel["meta"] = {"step": 2400, "run_id": "runB"}
    path = folder / "disjoint_14panel_eval.json"
    (folder / "summary.json").write_text(json.dumps({"run_id": "runB", "steps": 2400}))

    def report(flag):
        path.write_text(json.dumps({"test_accessed": flag, "checkpoints": {"B": panel}}))
        return build_summary(
            exp_root=tmp_path, md_out=tmp_path / "a.md", json_out=tmp_path / "a.json"
        )

    for name, score in (("val_trajectory.jsonl", 89), ("live-val_trajectory.jsonl", 22)):
        (folder / name).write_text(
            json.dumps(
                {
                    "step": 2400,
                    "run_id": "runB",
                    "sota_scoreboard": {"matched_6metric_avg_pct": score},
                }
            )
        )
    rows, older = report(False)
    assert [(r.data, r.wave, r.model, r.metrics["mean12"]) for r in rows] == [
        ("v27", "W", "B control", 97.5)
    ]
    assert [(r.data, r.model, r.metrics["m6"]) for r in older] == [("v27", "B control", 89)]
    assert report(True)[0] == []
    panel["meta"] = {"step": 2000, "run_id": "runB"}
    with pytest.raises(ValueError, match="identity"):
        report(False)
    panel["meta"] = {"step": 2400, "run_id": "other"}
    with pytest.raises(ValueError, match="identity"):
        report(False)


def test_disjoint_panel_membership_and_reference_alignment():
    from presto.scripts.disjoint_panels import CORE, panel_summary

    def put(root, path, value):
        for part in path[:-1]:
            root = root.setdefault(part, {})
        root[path[-1]] = value

    record = {"sota_14panel_summary": {"n_panels": 12}}
    refs = {}
    ref = {"panels": refs, "test_accessed": False}
    for spec in CORE:
        put(record, spec.path, spec.baseline)
        name, *parts, metric = spec.path
        if metric == "ppv_1to99_pres":
            metric = "ppv_1to99"
        put(refs, spec.reference_path or (name, spec.tool, *parts, metric), spec.baseline)

    # Write the two extra assays independently of the reader's schema.
    family = "v16_peptide_family_289_disjoint_cls2"
    for method, baseline in (("radiometric", 0.5647), ("fluorescence_or_luminescence", 0.3001)):
        key = f"ic50__purified/competitive_binding/{method}"
        path = ("by_assay", key, "fam_balanced_spearman")
        put(record, (family, *path), baseline / 2)
        put(refs, (family, "NetMHCIIpan_4_3_BA", *path), baseline)

    result = panel_summary(record, ref)
    assert result["n_panels"] == 14
    assert result["mean12_pct_sota"] == 100.0
    assert result["mean14_pct_sota"] == 92.86
    assert result["panels"]["pf289_radio"]["pct_sota"] == 50.0
    assert result["panels"]["pf289_fluor"]["pct_sota"] == 50.0
    assays = record["v16_peptide_family_289_disjoint_cls2"]["by_assay"]
    key = "ic50__purified/competitive_binding/radiometric"
    old = key.replace("purified", "purified_mhc")
    assays[old] = assays.pop(key)
    assert panel_summary(record, ref) == result
    del assays[old]
    partial = panel_summary(record, ref)
    assert partial["missing_panels"] == ["pf289_radio"]
    assert partial["mean14_pct_sota"] is partial["median14_pct_sota"] is None
    assert partial["mean12_pct_sota"] == 100.0
    del ref["panels"]["v16_disjoint_tcell_i_val"]["NetMHCpan_4_2_EL_proxy"]
    partial = panel_summary(record, ref)
    assert partial["mean12_pct_sota"] is partial["median12_pct_sota"] is None
    assert "tc1_sf" in partial["missing_panels"]
    ref["test_accessed"] = True
    with pytest.raises(ValueError, match="test_accessed"):
        panel_summary(record, ref)


def test_conflicting_disjoint_scores_cannot_override_measurements():
    record = _make_full_disjoint_ckpt()
    record["v16_disjoint_elution_i_val"] = {"ppv_1to99_pres": 0.0}
    with pytest.raises(ValueError, match="sa_i"):
        extract_disjoint_metrics(record)
    del record["sota_14panel_summary"]
    assert extract_disjoint_metrics(record)["i_sa"] == 0
    for invalid in (True, 1.1, -0.2, float("nan"), float("inf")):
        record["v16_disjoint_elution_i_val"] = {"ppv_1to99_pres": invalid}
        with pytest.raises(ValueError, match="Invalid metric"):
            extract_disjoint_metrics(record)
