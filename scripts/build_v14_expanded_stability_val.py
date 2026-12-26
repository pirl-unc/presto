"""Build the v14 peptide/8-mer-disjoint Expanded Stability Validation Panel.

Carves a clean, high-power stability validation panel strictly disjoint from canonical
v41 VAL + sealed TEST (test_accessed = False) AND passed to ``build_v12_unified_corpus.py
--extra-embargo-panel`` so zero exact, 8-mer, or Hamming-1 matches leak into v14 training:
  - ~1,200 clean Class I ``half_life`` (min, exact ``=``, zero unit-suspect studies)
  - ~400 Jappe 2020 Class I ``td50`` (Tm in °C across HLA-A*02:01, B*07:02, C*04:01)

Canonical v41 VAL panels and sealed TEST remain 100% untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
from typing import Any, cast

import pandas as pd

from presto.data.assay_measurement import normalize_assay_method
from presto.data.corpus_builder import (
    _BASE_CONTEXT_DICT,
    _NON_PMHC_STABILITY_TARGETS,
    _load_protected,
    _mhc_bag_dicts,
    _norm_species,
    _s,
    _short_hash,
    enrich_binding_dataframe_v14,
)
from presto.data.hitlist_binding_expansion import AA_SET, FastGrooveResolver
from presto.data.modular import SCHEMA
from presto.data.modular_sources import file_sha256, write_observation_dicts_parquet
from presto.training.train_v6 import (
    _SUSPECT_STABILITY_ASSAY_ID_MAX,
    _SUSPECT_STABILITY_ASSAY_ID_MIN,
    _SUSPECT_STABILITY_STUDY_SUBSTRS,
)


def _is_suspect_raw_stab(rec: dict[str, Any]) -> bool:
    for fk in ("unit_review_status", "unit_qc_flag"):
        if _s(rec.get(fk)).startswith("unit_suspect_"):
            return True
    for k in ("reference_iri", "study_id"):
        s = _s(rec.get(k))
        if s and any(tok in s for tok in _SUSPECT_STABILITY_STUDY_SUBSTRS):
            return True
    airi = _s(rec.get("assay_iri"))
    if airi:
        tail = airi.rstrip("/").rsplit("/", 1)[-1]
        if (
            tail.isdigit()
            and _SUSPECT_STABILITY_ASSAY_ID_MIN <= int(tail) <= _SUSPECT_STABILITY_ASSAY_ID_MAX
        ):
            return True
    return False


def build_expanded_stability_val(
    *,
    bundle_dir: Path,
    out_dir: Path,
    embargo_dir: Path,
    panels_dir: Path,
    split_v2_dir: Path,
    n_hl_i: int = 1200,
    n_tm_i: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    (protected, prot_meta), _ = _load_protected(embargo_dir, panels_dir, split_v2_dir)
    resolver = FastGrooveResolver(None)

    bd = pd.read_parquet(bundle_dir / "binding.parquet")
    bd, enrich_stats = enrich_binding_dataframe_v14(bd)

    hl_cands_by_al: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tm_cands_by_al: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hl: set[tuple[str, str]] = set()
    seen_tm: set[tuple[str, str]] = set()

    stab_df = bd[
        bd["response_measured"]
        .astype("string")
        .fillna("")
        .isin({"half life", "50% dissociation temperature"})
        & bd["mhc_class"].astype("string").fillna("").isin({"I", "non-classical"})
    ]
    for rec in cast(list[dict[str, Any]], stab_df.to_dict(orient="records")):
        if rec.get("has_ptm") is True:
            continue
        if _s(rec.get("target_review_status")) == "non_pmhc_stability_target_excluded":
            continue
        if _s(rec.get("measured_complex_target")) in _NON_PMHC_STABILITY_TARGETS:
            continue
        if _is_suspect_raw_stab(rec):
            continue
        src_ds = _s(rec.get("source")).lower()
        ov_status = _s(rec.get("iedb_overlap_status"))
        if src_ds == "netmhcstabpan" and ov_status == "cross_reference_exact_value_overlap_warning":
            continue
        pep = _s(rec.get("peptide")).upper()
        if not pep or not AA_SET.issuperset(pep) or not (8 <= len(pep) <= 15):
            continue
        pmid_v = rec.get("pmid")
        pmid = str(int(pmid_v)) if (pmid_v is not None and not pd.isna(pmid_v)) else ""
        if protected.is_protected(pep, "I", pmid):
            continue
        ineq = _s(rec.get("measurement_inequality"))
        if ineq not in ("", "="):
            continue
        qv = rec.get("quantitative_value")
        if (
            not isinstance(qv, (int, float))
            or isinstance(qv, bool)
            or not math.isfinite(qv)
            or qv <= 0
        ):
            continue
        al = _s(rec.get("mhc_restriction"))
        if rec.get("is_mutant_mhc") is True or "mutant" in al.lower():
            continue
        bag = resolver.resolve_bag(al, "I")
        if not bag or len(bag) != 1:
            continue

        resp = _s(rec.get("response_measured"))
        al_key = bag[0][0]
        sp_norm = _norm_species(_s(rec.get("mhc_species")))
        mhc_dicts = _mhc_bag_dicts("I", tuple(bag))
        if sp_norm:
            for d in mhc_dicts:
                d["species1"] = sp_norm
                d["species2"] = sp_norm

        if resp == "half life":
            u_raw = _s(rec.get("measurement_units")).lower()
            mult = (
                60.0
                if ("hour" in u_raw or u_raw in ("h", "hr", "hrs"))
                else (1.0 / 60.0 if "sec" in u_raw else 1.0)
            )
            val = float(qv) * mult
            if not (1e-2 <= val <= 1e6) or (pep, al_key) in seen_hl:
                continue
            seen_hl.add((pep, al_key))
            hid = _short_hash("v14_exp_hl", pep, al_key, round(val, 4))
            hl_cands_by_al[al_key].append(
                {
                    "observation_id": f"v14_exp_hl_I_{hid}",
                    "source": "v14_expanded_stability_val",
                    "endpoint": "half_life",
                    "peptide": pep,
                    "mhc": mhc_dicts,
                    "tcr_a": "",
                    "tcr_b": "",
                    "value": val,
                    "unit": "min",
                    "qualifier": "=",
                    "split": "validation",
                    "group_id": f"pep:{pep}",
                    "context": dict(_BASE_CONTEXT_DICT),
                    "identity_labels": {},
                    "provenance": {
                        "study_id": f"pmid:{pmid}" if pmid else f"src:{src_ds}",
                        "pmid": pmid,
                        "source_dataset": src_ds,
                        "sub_cohort": "v14_expanded_hl_I",
                        "reported_allele": al_key,
                    },
                    "schema": SCHEMA,
                    "quantity_contract": None,
                    "value_encoding": "linear",
                    "assay_method": asdict(normalize_assay_method(rec)),
                }
            )
        elif resp == "50% dissociation temperature" and src_ds == "jappe_2020_thermostability":
            val = float(qv)
            if not (20.0 <= val <= 95.0) or (pep, al_key) in seen_tm:
                continue
            seen_tm.add((pep, al_key))
            hid = _short_hash("v14_exp_tm", pep, al_key, round(val, 4))
            tm_cands_by_al[al_key].append(
                {
                    "observation_id": f"v14_exp_tm_I_{hid}",
                    "source": "v14_expanded_stability_val",
                    "endpoint": "td50",
                    "peptide": pep,
                    "mhc": mhc_dicts,
                    "tcr_a": "",
                    "tcr_b": "",
                    "value": val,
                    "unit": "C",
                    "qualifier": "=",
                    "split": "validation",
                    "group_id": f"pep:{pep}",
                    "context": dict(_BASE_CONTEXT_DICT),
                    "identity_labels": {},
                    "provenance": {
                        "study_id": "pmid:33298915",
                        "pmid": "33298915",
                        "source_dataset": src_ds,
                        "sub_cohort": "v14_expanded_jappe_tm_I",
                        "reported_allele": al_key,
                    },
                    "schema": SCHEMA,
                    "quantity_contract": None,
                    "value_encoding": "linear",
                    "assay_method": asdict(normalize_assay_method(rec)),
                }
            )

    def _sample_proportional(
        by_al: dict[str, list[dict[str, Any]]], target_n: int, frac_cap: float = 0.20
    ) -> list[dict[str, Any]]:
        total = sum(len(v) for v in by_al.values())
        if total == 0:
            return []
        chosen: list[dict[str, Any]] = []
        used_8mers: set[str] = set()
        for al in sorted(by_al):
            pool = list(by_al[al])
            rng.shuffle(pool)
            k = min(max(1, round(target_n * len(pool) / total)), max(1, int(len(pool) * frac_cap)))
            taken = 0
            for r in pool:
                if taken >= k:
                    break
                pep = r["peptide"]
                k8 = {pep[j : j + 8] for j in range(max(1, len(pep) - 7))}
                if k8 & used_8mers:
                    continue
                used_8mers.update(k8)
                chosen.append(r)
                taken += 1
        return chosen

    sel_hl = _sample_proportional(hl_cands_by_al, n_hl_i, frac_cap=0.10)
    sel_tm = _sample_proportional(tm_cands_by_al, n_tm_i, frac_cap=0.18)
    all_rows = sel_hl + sel_tm

    out_pq = out_dir / "expanded_stability_val.parquet"
    write_observation_dicts_parquet(out_pq, all_rows, compact_mhc_catalog=True, overwrite=True)

    summary = {
        "schema": "presto.v14_expanded_stability_val.v1",
        "test_accessed": False,
        "seed": seed,
        "base_protected_meta": prot_meta,
        "enrich_stats": enrich_stats,
        "n_total": len(all_rows),
        "n_half_life_I": len(sel_hl),
        "n_jappe_tm_I": len(sel_tm),
        "hl_I_by_allele": dict(
            Counter(r["provenance"]["reported_allele"] for r in sel_hl).most_common(30)
        ),
        "tm_I_by_allele": dict(Counter(r["provenance"]["reported_allele"] for r in sel_tm)),
        "parquet_path": str(out_pq.resolve()),
        "parquet_sha256": file_sha256(out_pq),
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v14-exp-val] Wrote {len(all_rows):,} rows "
        f"(Class I half_life={len(sel_hl):,}, Jappe Tm={len(sel_tm):,}) -> {out_pq}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/presto-v14-expanded-val"))
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path.home() / ".hitlist/dataset/bundles/current",
    )
    ap.add_argument(
        "--embargo-dir", type=Path, default=Path("artifacts/presto-v41-omni-validation")
    )
    ap.add_argument("--panels-dir", type=Path, default=Path("artifacts/presto-v41-omni-validation"))
    ap.add_argument(
        "--split-v2-dir", type=Path, default=Path("artifacts/2026-12-03_clean-disjoint-split-v2")
    )
    ap.add_argument("--n-hl-i", type=int, default=1200)
    ap.add_argument("--n-tm-i", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_expanded_stability_val(
        bundle_dir=args.bundle_dir,
        out_dir=args.out_dir,
        embargo_dir=args.embargo_dir,
        panels_dir=args.panels_dir,
        split_v2_dir=args.split_v2_dir,
        n_hl_i=args.n_hl_i,
        n_tm_i=args.n_tm_i,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
