"""Pin verified external SoTA baselines on v14 stability validation panels.

Evaluates:
  1. ``artifacts/presto-v14-expanded-val/expanded_stability_val.parquet``:
       - Class I dissociation half-life (``half_life``, n=1,214, 91 alleles)
       - Class I Jappe 2020 thermostability Tm (``td50``, n=400, HLA-A*02:01/B*07:02/C*04:01)
     using NetMHCstabpan 1.0 (``Pred`` / ``Thalf(h)``) and NetMHCpan 4.2
     (``Score_BA`` / ``Score_EL``).
  2. Canonical ``purified-half_life-validation.parquet`` Class II:
       - Clean dissociation half-life (``clean17``, n=17; excludes 11 inverted-sign
         PMID 22394599 rows)
       - Full legacy ``n=28`` (cross-check against 2026-12-24 verified_external_sota_xsp_hlii)
     using NetMHCIIpan 4.3 (``Score_BA`` / ``Score_EL``).

Canonical TEST remains strictly sealed (``test_accessed = False``).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from scipy.stats import spearmanr

from presto.data.modular import Observation, observation_target
from presto.data.modular_sources import read_observations_parquet

NETMHC_HOME = Path(os.environ.get("NETMHC_BUNDLE_HOME", Path.home() / "code/netmhc-bundle"))
EXP_STAB_PATH = Path("artifacts/presto-v14-expanded-val/expanded_stability_val.parquet")
CANON_HL_PATH = Path(
    "artifacts/2026-12-10_canonical-val-parquet/parquet/purified-half_life-validation.parquet"
)
OUT_JSON = Path("experiments/reports/verified_external_sota_v14_stability_2026-12-25.json")


def _map_class1_allele(al: str, supported: set[str]) -> str | None:
    # Handle HLA-A*02:01 -> HLA-A02:01, H2-K*b -> H-2-Kb, SLA-1*04:01 -> SLA-1:0401
    cands = [
        al,
        al.replace("*", ""),
        al.replace("H2-", "H-2-").replace("*", ""),
    ]
    if al.startswith("SLA-") and "*" in al:
        locus, fields = al.split("*", 1)
        cands.append(f"{locus}:{fields.replace(':', '')}")
    for c in cands:
        if c in supported:
            return c
    # HLA-E*01:03 differs from HLA-E*01:01 only at residue 107 (outside the peptide groove).
    if al == "HLA-E*01:03" and "HLA-E01:01" in supported:
        return "HLA-E01:01"
    return None


def _to_netmhc2_allele(mhc: Any) -> str | None:
    prov = mhc.provenance or {}
    cals = prov.get("catalog_alleles") or []
    if isinstance(cals, list) and len(cals) >= 2:
        parts = [str(p).replace("HLA-", "").replace("*", "").replace(":", "") for p in cals[:2]]
        if any(x.startswith("DRB") for x in parts):
            d = next(x for x in parts if x.startswith("DRB"))
            return d[:4] + "_" + d[4:]
        return "HLA-" + "-".join(parts)
    al = str(cals[0]) if cals else str(prov.get("reported_restriction") or "")
    s = al.replace("HLA-", "").replace("*", "").replace(":", "")
    if s.startswith("DRB"):
        return s[:4] + "_" + s[4:]
    return None


def _run_stabpan_job(
    orig_al: str, mapped: str, plen: int, uniq_peps: list[str]
) -> dict[tuple[str, str], tuple[float, float]]:
    out: dict[tuple[str, str], tuple[float, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "peps.txt"
        pf.write_text("\n".join(uniq_peps) + "\n", encoding="utf-8")
        env = dict(os.environ, NETMHC_BUNDLE_HOME=str(NETMHC_HOME), NETMHC_BUNDLE_TMPDIR=td)
        proc = subprocess.run(
            [
                str(NETMHC_HOME / "bin/netMHCstabpan"),
                "-p",
                "-l",
                str(plen),
                "-f",
                str(pf),
                "-a",
                mapped,
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        for line in proc.stdout.splitlines():
            toks = line.split()
            if len(toks) >= 7 and toks[0].isdigit():
                pep = toks[2]
                try:
                    pred = float(toks[4])
                    thalf = float(toks[5])
                    out[(orig_al, pep)] = (pred, thalf)
                except ValueError:
                    continue
    return out


def _run_netmhcstabpan(
    by_allele: dict[str, list[str]], supported: set[str]
) -> dict[tuple[str, str], tuple[float, float]]:
    """Return {(orig_allele, peptide): (pred_score, thalf_h)} grouped by (allele, length)."""
    jobs: list[tuple[str, str, int, list[str]]] = []
    for orig_al, peps in sorted(by_allele.items()):
        mapped = _map_class1_allele(orig_al, supported)
        if mapped is None:
            continue
        by_len: dict[int, set[str]] = defaultdict(set)
        for p in peps:
            by_len[len(p)].add(p)
        for plen, pset in sorted(by_len.items()):
            jobs.append((orig_al, mapped, plen, sorted(pset)))
    out: dict[tuple[str, str], tuple[float, float]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda j: _run_stabpan_job(*j), jobs):
            out.update(res)
    return out


def _run_netmhcpan_job(
    orig_al: str, mapped: str, uniq_peps: list[str]
) -> dict[tuple[str, str], tuple[float, float]]:
    out: dict[tuple[str, str], tuple[float, float]] = {}
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "peps.txt"
        pf.write_text("\n".join(uniq_peps) + "\n", encoding="utf-8")
        env = dict(os.environ, NETMHC_BUNDLE_HOME=str(NETMHC_HOME), NETMHC_BUNDLE_TMPDIR=td)
        proc = subprocess.run(
            [
                str(NETMHC_HOME / "bin/netMHCpan"),
                "-p",
                "-f",
                str(pf),
                "-a",
                mapped,
                "-BA",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        hdr: list[str] | None = None
        for line in proc.stdout.splitlines():
            toks = line.split()
            if toks and toks[0] == "Pos" and "Peptide" in toks:
                hdr = toks
            elif hdr and toks and toks[0].isdigit():
                row = dict(zip(hdr, toks))
                if "Peptide" in row and "Score_BA" in row and "Score_EL" in row:
                    try:
                        out[(orig_al, row["Peptide"])] = (
                            float(row["Score_BA"]),
                            float(row["Score_EL"]),
                        )
                    except ValueError:
                        continue
    return out


def _run_netmhcpan(
    by_allele: dict[str, list[str]], supported: set[str]
) -> dict[tuple[str, str], tuple[float, float]]:
    """Return {(orig_allele, peptide): (score_ba, score_el)}."""
    jobs: list[tuple[str, str, list[str]]] = []
    for orig_al, peps in sorted(by_allele.items()):
        mapped = _map_class1_allele(orig_al, supported)
        if mapped is None:
            continue
        jobs.append((orig_al, mapped, sorted(set(peps))))
    out: dict[tuple[str, str], tuple[float, float]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda j: _run_netmhcpan_job(*j), jobs):
            out.update(res)
    return out


def _run_netmhciipan(by_allele: dict[str, list[str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """Return {(allele, peptide): (score_ba, score_el)}."""
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for allele, peps in sorted(by_allele.items()):
        uniq_peps = sorted(set(peps))
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "peps.txt"
            pf.write_text("\n".join(uniq_peps) + "\n", encoding="utf-8")
            env = dict(os.environ, NETMHC_BUNDLE_HOME=str(NETMHC_HOME), NETMHC_BUNDLE_TMPDIR=td)
            proc = subprocess.run(
                [
                    str(NETMHC_HOME / "bin/netMHCIIpan"),
                    "-f",
                    str(pf),
                    "-inptype",
                    "1",
                    "-a",
                    allele,
                    "-BA",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            hdr: list[str] | None = None
            for line in proc.stdout.splitlines():
                toks = line.split()
                if toks and toks[0] == "Pos" and "Peptide" in toks:
                    hdr = toks
                elif hdr and toks and toks[0].isdigit():
                    row = dict(zip(hdr, toks))
                    if "Peptide" in row and "Score_BA" in row and "Score_EL" in row:
                        try:
                            out[(allele, row["Peptide"])] = (
                                float(row["Score_BA"]),
                                float(row["Score_EL"]),
                            )
                        except ValueError:
                            continue
    return out


def _rho(y_true: list[float], y_pred: list[float]) -> float:
    return round(float(spearmanr(y_true, y_pred).statistic), 4)


def _eval_subset(
    rows: list[Observation],
    stab_preds: dict[tuple[str, str], tuple[float, float]],
    pan_preds: dict[tuple[str, str], tuple[float, float]],
) -> dict[str, Any]:
    y_st, p_st_pred, p_st_th = [], [], []
    y_pn, p_pn_ba, p_pn_el = [], [], []
    for r in rows:
        al = str((r.mhc[0].provenance or {}).get("reported_restriction") or "")
        y = float(observation_target(r))
        key = (al, r.peptide)
        if key in stab_preds:
            y_st.append(y)
            p_st_pred.append(stab_preds[key][0])
            p_st_th.append(stab_preds[key][1])
        if key in pan_preds:
            y_pn.append(y)
            p_pn_ba.append(pan_preds[key][0])
            p_pn_el.append(pan_preds[key][1])
    return {
        "n_total": len(rows),
        "NetMHCstabpan_1.0": {
            "n_scored": len(y_st),
            "pred_spearman": _rho(y_st, p_st_pred) if len(y_st) >= 5 else None,
            "thalf_spearman": _rho(y_st, p_st_th) if len(y_st) >= 5 else None,
        },
        "NetMHCpan_4.2": {
            "n_scored": len(y_pn),
            "ba_spearman": _rho(y_pn, p_pn_ba) if len(y_pn) >= 5 else None,
            "el_spearman": _rho(y_pn, p_pn_el) if len(y_pn) >= 5 else None,
        },
    }


def main() -> None:
    stab_alleles = set(
        subprocess.check_output(
            [str(NETMHC_HOME / "bin/netMHCstabpan"), "-listMHC"], text=True
        ).splitlines()
    )
    pan_alleles = set(
        subprocess.check_output(
            [str(NETMHC_HOME / "bin/netMHCpan"), "-listMHC"], text=True
        ).splitlines()
    )

    exp_rows = [
        r
        for r in read_observations_parquet(EXP_STAB_PATH)
        if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
    ]
    hl_rows = [r for r in exp_rows if r.endpoint == "half_life"]
    tm_rows = [r for r in exp_rows if r.endpoint == "td50"]

    by_al_all: dict[str, list[str]] = defaultdict(list)
    for r in exp_rows:
        al = str((r.mhc[0].provenance or {}).get("reported_restriction") or "")
        by_al_all[al].append(r.peptide)

    print(
        f"Running NetMHCstabpan 1.0 + NetMHCpan 4.2 across {len(by_al_all)} alleles "
        f"({len(hl_rows)} half_life + {len(tm_rows)} td50)...",
        flush=True,
    )
    stab_preds = _run_netmhcstabpan(by_al_all, stab_alleles)
    pan_preds = _run_netmhcpan(by_al_all, pan_alleles)

    hl_eval = _eval_subset(hl_rows, stab_preds, pan_preds)
    # Disclose study overlap breakdown for half_life (Rasmussen 2016 PMID 27402703 vs non-Rasmussen)
    hl_rasmussen = [
        r
        for r in hl_rows
        if str((r.provenance or {}).get("study_id") or "") == "27402703"
        or "netmhcstabpan" in str((r.provenance or {}).get("source_dataset") or "").lower()
    ]
    hl_non_rasmussen = [r for r in hl_rows if r not in hl_rasmussen]
    hl_eval["rasmussen_or_stabpan_subset"] = _eval_subset(hl_rasmussen, stab_preds, pan_preds)
    hl_eval["non_rasmussen_subset"] = _eval_subset(hl_non_rasmussen, stab_preds, pan_preds)

    tm_eval = _eval_subset(tm_rows, stab_preds, pan_preds)
    tm_by_al: dict[str, list[Observation]] = defaultdict(list)
    for r in tm_rows:
        al = str((r.mhc[0].provenance or {}).get("reported_restriction") or "unknown")
        tm_by_al[al].append(r)
    tm_eval["by_allele"] = {
        al: _eval_subset(sub, stab_preds, pan_preds) for al, sub in sorted(tm_by_al.items())
    }

    # Canonical Class II half_life (clean17 vs legacy all28)
    canon_hl = [
        r
        for r in read_observations_parquet(CANON_HL_PATH)
        if r.qualifier == "=" and r.value is not None and r.mhc
    ]
    c2_all = [r for r in canon_hl if (r.mhc[0].class_override or r.mhc[0].mhc_class) == "II"]
    c2_clean17 = [
        r
        for r in c2_all
        if str((r.provenance or {}).get("study_id") or "") != "22394599"
        and str((r.provenance or {}).get("pmid") or "") != "22394599"
    ]
    c2_by_al: dict[str, list[str]] = defaultdict(list)
    for r in c2_all:
        al2 = _to_netmhc2_allele(r.mhc[0])
        if al2:
            c2_by_al[al2].append(r.peptide)
    c2_preds = _run_netmhciipan(c2_by_al)

    def _eval_c2(sub: list[Observation]) -> dict[str, Any]:
        ys, p_ba, p_el = [], [], []
        for r in sub:
            al2 = _to_netmhc2_allele(r.mhc[0])
            if al2 and (al2, r.peptide) in c2_preds:
                ys.append(float(observation_target(r)))
                p_ba.append(c2_preds[(al2, r.peptide)][0])
                p_el.append(c2_preds[(al2, r.peptide)][1])
        r_ba = _rho(ys, p_ba)
        r_el = _rho(ys, p_el)
        return {
            "n": len(ys),
            "tool": "NetMHCIIpan_4.3",
            "ba_spearman": r_ba,
            "el_spearman": r_el,
            "best_spearman": max(r_ba, r_el),
            "best_mode": "BA" if r_ba >= r_el else "EL",
        }

    result = {
        "generated_at": "2026-12-25",
        "test_accessed": False,
        "overlap_disclosure": (
            "NetMHCstabpan 1.0 was trained on Rasmussen et al. 2016 (PMID 27402703) Class I "
            "half-life data, so its score on expanded_half_life_class_i_n1214 has substantial "
            "in-sample overlap (an upper-bound reference), whereas Presto v14 is strictly "
            "peptide/8-mer/Hamming-1 disjoint. Jappe et al. 2020 Class I Tm (n=400) was published "
            "four years after NetMHCstabpan 1.0 and is strictly out-of-sample for both "
            "NetMHCstabpan 1.0 and Presto v14."
        ),
        "expanded_half_life_class_i_n1214": hl_eval,
        "expanded_jappe_tm_class_i_n400": tm_eval,
        "half_life_class_ii_clean17": _eval_c2(c2_clean17),
        "half_life_class_ii_legacy28": _eval_c2(c2_all),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
