"""Tests for scripts/build_disjoint_sota_summary.py."""

from __future__ import annotations

import json
from pathlib import Path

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
    assert "G3 (L synth)@2400" in md_out.read_text(encoding="utf-8")
