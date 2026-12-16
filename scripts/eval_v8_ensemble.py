#!/usr/bin/env python3
"""Evaluate a 1-to-5 seed ``PrestoV8`` ensemble across all canonical validation suites.

Loads every checkpoint with ``strict=True`` (Codex #214) and reports every metric in
``% of Best External Specialist SoTA`` plus all 4 Codex Release Gates and Groove Geometry.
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

_SOTA_REFS: dict[str, tuple[str, float]] = {
    "ppv_1to99_I_pres": ("BigMHC_EL", 0.5550),
    "ppv_1to999_I_pres": ("MHCflurry_Pres", 0.2321),
    "ppv_1to99_II_pres": ("NetMHCIIpan_4.3_EL", 0.4333),
    "ic50_i": ("MHCflurry_2.5_BA", 0.7794),
    "ic50_ii": ("NetMHCIIpan_4.3_BA", 0.7779),
    "hl_clean74_rho": ("NetMHCstabpan_1.0", 0.2903),
    "cd8_auc": ("BigMHC_IM", 0.7013),
    "cd4_auc": ("NetMHCIIpan_4.3_EL", 0.6524),
}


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
    res["sota_pct"] = {
        k: {
            "value": res.get(k),
            "ref_name": ref_name,
            "ref_value": ref_val,
            "pct_of_sota": round(100.0 * float(res[k]) / ref_val, 1)
            if isinstance(res.get(k), (int, float))
            else None,
        }
        for k, (ref_name, ref_val) in _SOTA_REFS.items()
    }
    print(f"\n=== Presto V8 Ensemble ({len(models)} strict members) — % of Best External SoTA ===")
    for k, info in res["sota_pct"].items():
        if info["pct_of_sota"] is not None:
            print(
                f"  {k:22s}: {info['value']:.4f} "
                f"({info['pct_of_sota']:5.1f}% of {info['ref_name']})"
            )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"Saved full ensemble report -> {args.out_json}")


if __name__ == "__main__":
    main()
