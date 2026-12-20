#!/usr/bin/env python3
"""Evaluate a 1-to-5 seed ``PrestoV8`` ensemble across all canonical validation suites.

Loads checkpoints with ``strict=True`` (Codex #214) and reports raw scores, selected reference
percentages where available, all four Codex release gates and groove geometry.
Canonical TEST remains strictly sealed (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import torch

from presto.data.modular_sources import read_observations_parquet
from presto.models.presto_v8_ensemble import PrestoV8Ensemble, load_v8_checkpoint_strict
from presto.scripts.runplz_presto_v6 import evaluate_v6_suites
from presto.training.sota_scoreboard import (
    compute_biological_causality_scorecard,
    compute_sota_scoreboard,
    format_sota_summary_line,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict multi-seed Presto V8 ensemble evaluator")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="List of .pt checkpoints")
    ap.add_argument(
        "--val-dir",
        type=Path,
        default=Path("artifacts/2026-12-10_canonical-val-parquet"),
    )
    ap.add_argument(
        "--ppv-dir",
        type=Path,
        default=Path("artifacts/2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"),
    )
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--include-999", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    dev = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    )
    models = []
    metas: list[dict[str, Any]] = []
    for cp in args.checkpoints:
        m, meta = load_v8_checkpoint_strict(cp, device=dev, use_ema=not args.no_ema)
        models.append(m)
        metas.append(meta)
    ens = PrestoV8Ensemble(models)

    aff_val = read_observations_parquet(args.val_dir / "affinity-validation.parquet")
    hl_val = read_observations_parquet(args.val_dir / "purified-half_life-validation.parquet")
    tc_val = read_observations_parquet(args.val_dir / "tcell-validation.parquet")
    with gzip.open(
        args.ppv_dir / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8"
    ) as f:
        ppv_suite = json.load(f)
    allele_cat = json.loads((args.ppv_dir / "allele_catalog.json").read_text(encoding="utf-8"))

    res = evaluate_v6_suites(
        ens,
        aff_val=aff_val,
        hl_val=hl_val,
        tc_val=tc_val,
        ppv_suite=ppv_suite,
        allele_cat=allele_cat,
        step_num=max(int(m.get("step") or 0) for m in metas),
        include_999=bool(args.include_999),
    )
    res["ensemble_members"] = metas
    res["test_accessed"] = False
    res["sota_scoreboard"] = compute_sota_scoreboard(res)
    res["biological_causality"] = compute_biological_causality_scorecard(res)
    res["sota_pct"] = res["sota_scoreboard"]["metrics"]
    print(f"\n=== Presto V8 Ensemble ({len(models)} strict members) — selected references ===")
    for k, info in res["sota_pct"].items():
        if info.get("pct_of_sota") is not None:
            print(
                f"  {k:22s}: {info['raw']:.4f} ({info['pct_of_sota']:5.1f}% of {info['ref_tool']})"
            )
        else:
            print(f"  {k:22s}: {info['raw']:.4f} (raw AUROC, no matched reference)")
    print(format_sota_summary_line(res["sota_scoreboard"], None, res["biological_causality"]))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved full ensemble report -> {args.out_json}")


if __name__ == "__main__":
    main()
