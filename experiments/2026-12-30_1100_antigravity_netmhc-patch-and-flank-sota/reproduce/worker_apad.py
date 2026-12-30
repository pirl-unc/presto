"""3-minute remote 60-vCPU GCP follow-up: A-padded (-termAcon) & internal-only flanks for 4.2f / 4.3h / 4.3k."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import Any
import warnings

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "vendor") not in sys.path:
    sys.path.insert(0, str(ROOT / "vendor"))

import worker as base_w  # noqa: E402
from mhctools import NetMHCIIpan43_BA, NetMHCIIpan43_EL, NetMHCpan42_EL  # noqa: E402
from mhctools.netmhc_pan_base import netmhc_context  # noqa: E402
from mhctools.pred import Kind  # noqa: E402

from presto.data.hitlist_v2_loader import (  # noqa: E402
    HitlistV2LoadPolicy,
    extract_nonoverlapping_val_observations,
    load_hitlist_v2_release,
)
from presto.training.isolated_assay_eval import (  # noqa: E402
    DISJOINT_CLASS1_TCELL_EXCL,
    DISJOINT_CLASS2_BA_EXCL,
    DISJOINT_CLASS2_TCELL_EXCL,
    DISJOINT_ELUTION_SUITE_SPECS,
    build_v16_largen_elution_suite,
    build_v16_multiallele_elution_suite,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler  # noqa: E402


def _apad_flank(seq: str, *, side: str) -> str:
    """Replace missing/terminal/non-canonical flank positions with 'A' (matching -termAcon)."""
    s = "".join(ch if ch in base_w.CANON_AA else "A" for ch in str(seq or "").strip().upper())
    return s[-3:].rjust(3, "A") if side == "n" else s[:3].ljust(3, "A")


def _worker_apad_chunk(
    task: tuple[str, str, str, list[tuple[str, str, str]]],
) -> tuple[str, dict[str, tuple[float | None, float | None, float | None]] | None, str | None]:
    program_name, mode, allele, items = task
    try:
        if mode == "c1_el":
            pred = NetMHCpan42_EL(
                alleles=[allele],
                program_name=program_name,
                num_workers=1,
                max_peptides_per_file=10_000,
            )
        elif mode == "c2_el":
            pred = NetMHCIIpan43_EL(alleles=[allele], program_name=program_name, num_workers=1)
        else:
            pred = NetMHCIIpan43_BA(alleles=[allele], program_name=program_name, num_workers=1)
        peps = [x[0] for x in items]
        nfs = [x[1] for x in items]
        cfs = [x[2] for x in items]
        results = pred.predict_with_flanks(peps, nfs, cfs)
        out: dict[str, tuple[float | None, float | None, float | None]] = {}
        for (pep, nf, cf), pr in zip(items, results, strict=True):
            el_sc = el_rk = ba_l10 = None
            for p_obj in pr.preds:
                if p_obj.kind == Kind.pMHC_presentation:
                    if p_obj.score is not None and math.isfinite(float(p_obj.score)):
                        el_sc = float(p_obj.score)
                    if (
                        p_obj.percentile_rank is not None
                        and math.isfinite(float(p_obj.percentile_rank))
                    ):
                        el_rk = float(p_obj.percentile_rank)
                elif p_obj.kind == Kind.pMHC_affinity:
                    if p_obj.value is not None and float(p_obj.value) > 0.0:
                        ba_l10 = math.log10(float(p_obj.value))
            out[f"{allele}|{pep}|{netmhc_context(pep, nf, cf)}"] = (el_sc, el_rk, ba_l10)
        return allele, out, None
    except Exception as exc:
        return allele, None, f"{type(exc).__name__}: {exc}"


def _score_apad(
    label: str,
    program_name: str,
    mode: str,
    items_by_allele: dict[str, list[tuple[str, str, str]]],
    len_bounds: tuple[int, int],
    *,
    max_workers: int = 56,
) -> dict[str, tuple[float | None, float | None, float | None]]:
    t0 = time.monotonic()
    tasks = []
    for al, raw in sorted(items_by_allele.items()):
        seen: dict[str, tuple[str, str, str]] = {}
        for pep, nf, cf in raw:
            if not (len_bounds[0] <= len(pep) <= len_bounds[1]) or not base_w._is_canonical_pep(pep):
                continue
            nf_a = _apad_flank(nf, side="n")
            cf_a = _apad_flank(cf, side="c")
            dk = f"{pep}|{netmhc_context(pep, nf_a, cf_a)}"
            if dk not in seen:
                seen[dk] = (pep, nf_a, cf_a)
        uniq = list(seen.values())
        for i0 in range(0, len(uniq), 2500):
            tasks.append((program_name, mode, al, uniq[i0 : i0 + 2500]))
    merged: dict[str, tuple[float | None, float | None, float | None]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for fut in as_completed([pool.submit(_worker_apad_chunk, t) for t in tasks]):
            _al, sub, _err = fut.result()
            if sub is not None:
                merged.update(sub)
    print(f"[apad] {label}: {len(merged):,} scored in {time.monotonic() - t0:.1f}s", flush=True)
    return merged


def _apply_apad_to_suite(suite: list[dict[str, Any]], *, internal_only: bool = False) -> list[dict[str, Any]]:
    out = []
    for e in suite:
        p_new, pf_new = [], []
        for p, (nf, cf) in zip(e["positives"], e["pos_flanks"], strict=True):
            if internal_only and (len(nf) < 3 or len(cf) < 3):
                continue
            p_new.append(p)
            pf_new.append((_apad_flank(nf, side="n"), _apad_flank(cf, side="c")))
        d_new, df_new = [], []
        for d, (nf, cf) in zip(e["decoys"], e["dec_flanks"], strict=True):
            if internal_only and (len(nf) < 3 or len(cf) < 3):
                continue
            d_new.append(d)
            df_new.append((_apad_flank(nf, side="n"), _apad_flank(cf, side="c")))
        e2 = dict(e)
        e2["positives"] = tuple(p_new)
        e2["pos_flanks"] = tuple(pf_new)
        e2["decoys"] = tuple(d_new)
        e2["dec_flanks"] = tuple(df_new)
        out.append(e2)
    return out


def main() -> None:
    t0 = time.monotonic()
    cfg = json.loads((ROOT / "launch.json").read_text(encoding="utf-8"))
    run_prefix = str(cfg["run_prefix_uri"]).rstrip("/")
    v17_dir = ROOT / "inputs" / str(cfg["hitlist_release"])
    eval_assets = ROOT / "eval_assets"
    n_workers = min(56, max(4, (os.cpu_count() or 8) - 2))

    pm = pq.read_table(v17_dir / "peptide_mappings.parquet", columns=["peptide", "n_flank", "c_flank", "is_primary"])
    pm_p = pm.filter(pc.equal(pm["is_primary"], True))
    flank_map = {
        str(p).upper(): (base_w._clean_flank(str(nf or "")), base_w._clean_flank(str(cf or "")))
        for p, nf, cf in zip(pm_p["peptide"].to_pylist(), pm_p["n_flank"].to_pylist(), pm_p["c_flank"].to_pylist())
    }
    flank_map_a = {
        p: (_apad_flank(nf, side="n"), _apad_flank(cf, side="c")) for p, (nf, cf) in flank_map.items()
    }

    hl_val = load_hitlist_v2_release(
        v17_dir,
        policy=HitlistV2LoadPolicy(
            splits=("validation",), allow_test_split=False, load_contrasts=False, load_bulk_ms=False
        ),
    )
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=v17_dir / "proteins.parquet",
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        apply_to_all_elution_positives=True,
    )
    no_cls2_ba = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_quantitative_affinity"), excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL, max_rows=4_096
    )
    disj_tc1 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class1_tcell_response"), excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL, max_rows=4_096
    )
    disj_tc2 = extract_nonoverlapping_val_observations(
        hl_val.streams.get("class2_tcell_response"), excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL, max_rows=8_192
    )
    disj_tc1_hu = [
        r for r in disj_tc1
        if r.mhc and str(getattr(r.mhc[0], "species1", "") or "") == "Homo sapiens" and 8 <= len(str(r.peptide or "").strip()) <= 15
    ]
    sa_i = build_v16_largen_elution_suite(hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_i"])
    sa_ii = build_v16_largen_elution_suite(hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_ii"])
    ma_i = build_v16_multiallele_elution_suite(hl_val.streams.get("class1_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_i"])
    ma_ii = build_v16_multiallele_elution_suite(hl_val.streams.get("class2_elution_ms"), otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_ii"])
    for suite in (sa_i, sa_ii, ma_i, ma_ii):
        for e in suite:
            fixed = []
            for p, (nf, cf) in zip(e["positives"], e.get("pos_flanks") or (("", ""),) * len(e["positives"]), strict=True):
                fixed.append((base_w._clean_flank(nf), base_w._clean_flank(cf)) if (nf or cf) else flank_map.get(p, ("", "")))
            e["pos_flanks"] = tuple(fixed)

    # Also build A-padded & strictly-internal (>=3aa both flanks, 0 X/A padding!) suites
    sa_i_a, sa_i_int = _apply_apad_to_suite(sa_i), _apply_apad_to_suite(sa_i, internal_only=True)
    ma_i_a, ma_i_int = _apply_apad_to_suite(ma_i), _apply_apad_to_suite(ma_i, internal_only=True)
    sa_ii_a, sa_ii_int = _apply_apad_to_suite(sa_ii), _apply_apad_to_suite(sa_ii, internal_only=True)
    ma_ii_a, ma_ii_int = _apply_apad_to_suite(ma_ii), _apply_apad_to_suite(ma_ii, internal_only=True)

    # Count terminal X-padded items in original suites for diagnostic transparency
    def _count_x(suite):
        px = sum(sum(1 for nf, cf in e["pos_flanks"] if len(nf) < 3 or len(cf) < 3) for e in suite)
        dx = sum(sum(1 for nf, cf in e["dec_flanks"] if len(nf) < 3 or len(cf) < 3) for e in suite)
        return {"pos_short_flank": px, "pos_tot": sum(len(e["positives"]) for e in suite), "dec_short_flank": dx, "dec_tot": sum(len(e["decoys"]) for e in suite)}

    x_audit = {"sa_i": _count_x(sa_i), "ma_i": _count_x(ma_i), "sa_ii": _count_x(sa_ii), "ma_ii": _count_x(ma_ii)}
    print("[apad] Short/terminal flank (<3aa -> X-padded in default mode) audit:", json.dumps(x_audit), flush=True)

    # Collect items
    c1_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for e in sa_i:
        al = base_w._extract_mhc_allele_str(e["mhc"])
        if al:
            for p, (nf, cf) in zip(e["positives"], e["pos_flanks"], strict=True):
                c1_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(e["decoys"], e["dec_flanks"], strict=True):
                c1_items[al].append((d, nf, cf))
    for e in ma_i:
        for al in [a for a in (base_w._extract_mhc_allele_str(m) for m in e["mhc"]) if a]:
            for p, (nf, cf) in zip(e["positives"], e["pos_flanks"], strict=True):
                c1_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(e["decoys"], e["dec_flanks"], strict=True):
                c1_items[al].append((d, nf, cf))
    for r in disj_tc1:
        if r.mhc:
            al = base_w._extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = base_w._clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c1_items[al].append((pep, nf, cf))

    c2_el_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for e in sa_ii:
        al = base_w._extract_mhc_allele_str(e["mhc"])
        if al:
            for p, (nf, cf) in zip(e["positives"], e["pos_flanks"], strict=True):
                c2_el_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(e["decoys"], e["dec_flanks"], strict=True):
                c2_el_items[al].append((d, nf, cf))
    for e in ma_ii:
        for al in [a for a in (base_w._extract_mhc_allele_str(m) for m in e["mhc"]) if a]:
            for p, (nf, cf) in zip(e["positives"], e["pos_flanks"], strict=True):
                c2_el_items[al].append((p, nf, cf))
            for d, (nf, cf) in zip(e["decoys"], e["dec_flanks"], strict=True):
                c2_el_items[al].append((d, nf, cf))

    c2_ba_items: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in no_cls2_ba:
        if r.mhc:
            al = base_w._extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = base_w._clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))
    for r in disj_tc2:
        if r.mhc:
            al = base_w._extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = base_w._clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))
    with (eval_assets / "codex_676_val.pickle").open("rb") as fh:
        codex_obs = list(pickle.load(fh))
    with np.load(eval_assets / "codex_676_replay.npz", allow_pickle=True) as rz:
        codex_replay = {k: rz[k] for k in ("target", "allele", "cluster", "head", "method", "reference")}
    for r in codex_obs:
        if r.mhc:
            al = base_w._extract_mhc_allele_str(r.mhc[0])
            if al:
                pep = base_w._clean_pep(r.peptide)
                nf, cf = flank_map.get(pep, ("", ""))
                c2_ba_items[al].append((pep, nf, cf))

    # Score A-padded flanks + no-flanks on internal_only for apples-to-apples delta!
    out_c1: dict[str, Any] = {}
    for prog in ("netMHCpan-4.2f",):
        tbl_no = base_w._score_parallel(f"{prog}__no_flanks", prog, "c1_el", False, c1_items, (8, 14), max_workers=n_workers)
        tbl_ap = _score_apad(f"{prog}__flanks_Apad", prog, "c1_el", c1_items, (8, 14), max_workers=n_workers)
        out_c1[f"{prog}__no_flanks_on_internal"] = {
            "sa_i_internal": base_w._eval_sa_elution(sa_i_int, tbl_no, use_flanks=False),
            "ma_i_internal_score": base_w._eval_ma_elution(ma_i_int, tbl_no, use_flanks=False, use_rank=False),
            "ma_i_internal_rank": base_w._eval_ma_elution(ma_i_int, tbl_no, use_flanks=False, use_rank=True),
        }
        out_c1[f"{prog}__flanks_Apad"] = {
            "sa_i_all_Apad": base_w._eval_sa_elution(sa_i_a, tbl_ap, use_flanks=True),
            "sa_i_internal": base_w._eval_sa_elution(sa_i_int, tbl_ap, use_flanks=True),
            "ma_i_all_Apad_score": base_w._eval_ma_elution(ma_i_a, tbl_ap, use_flanks=True, use_rank=False),
            "ma_i_all_Apad_rank": base_w._eval_ma_elution(ma_i_a, tbl_ap, use_flanks=True, use_rank=True),
            "ma_i_internal_score": base_w._eval_ma_elution(ma_i_int, tbl_ap, use_flanks=True, use_rank=False),
            "ma_i_internal_rank": base_w._eval_ma_elution(ma_i_int, tbl_ap, use_flanks=True, use_rank=True),
            "tc1_all_Apad": base_w._eval_tcell(disj_tc1, tbl_ap, defaultdict(lambda: ("AAA", "AAA"), flank_map_a), use_flanks=True, score_kind="el"),
            "tc1_hu_Apad": base_w._eval_tcell(disj_tc1_hu, tbl_ap, defaultdict(lambda: ("AAA", "AAA"), flank_map_a), use_flanks=True, score_kind="el"),
        }

    out_c2: dict[str, Any] = {}
    fm_a_def: Any = defaultdict(lambda: ("AAA", "AAA"), flank_map_a)
    for prog in ("netMHCIIpan-4.3h", "netMHCIIpan-4.3k"):
        tbl_no_el = base_w._score_parallel(f"{prog}__no_flanks[EL]", prog, "c2_el", False, c2_el_items, (9, 30), max_workers=n_workers)
        tbl_ap_el = _score_apad(f"{prog}__flanks_Apad[EL]", prog, "c2_el", c2_el_items, (9, 30), max_workers=n_workers)
        tbl_ap_ba = _score_apad(f"{prog}__flanks_Apad[BA+EL]", prog, "c2_ba", c2_ba_items, (9, 30), max_workers=n_workers)
        out_c2[f"{prog}__no_flanks_on_internal"] = {
            "sa_ii_internal": base_w._eval_sa_elution(sa_ii_int, tbl_no_el, use_flanks=False),
            "ma_ii_internal_score": base_w._eval_ma_elution(ma_ii_int, tbl_no_el, use_flanks=False, use_rank=False),
            "ma_ii_internal_rank": base_w._eval_ma_elution(ma_ii_int, tbl_no_el, use_flanks=False, use_rank=True),
        }
        out_c2[f"{prog}__flanks_Apad"] = {
            "sa_ii_all_Apad": base_w._eval_sa_elution(sa_ii_a, tbl_ap_el, use_flanks=True),
            "sa_ii_internal": base_w._eval_sa_elution(sa_ii_int, tbl_ap_el, use_flanks=True),
            "ma_ii_all_Apad_score": base_w._eval_ma_elution(ma_ii_a, tbl_ap_el, use_flanks=True, use_rank=False),
            "ma_ii_all_Apad_rank": base_w._eval_ma_elution(ma_ii_a, tbl_ap_el, use_flanks=True, use_rank=True),
            "ma_ii_internal_score": base_w._eval_ma_elution(ma_ii_int, tbl_ap_el, use_flanks=True, use_rank=False),
            "ma_ii_internal_rank": base_w._eval_ma_elution(ma_ii_int, tbl_ap_el, use_flanks=True, use_rank=True),
            "disjoint_cls2_ba_BA_Apad": base_w._eval_ba_by_assay(no_cls2_ba, tbl_ap_ba, fm_a_def, use_flanks=True, score_kind="ba"),
            "codex_676_BA_Apad": base_w._eval_codex_676(codex_obs, codex_replay, tbl_ap_ba, fm_a_def, use_flanks=True, score_kind="ba"),
            "tc2_EL_all_Apad": base_w._eval_tcell(disj_tc2, tbl_ap_ba, fm_a_def, use_flanks=True, score_kind="el"),
            "tc2_BA_all_Apad": base_w._eval_tcell(disj_tc2, tbl_ap_ba, fm_a_def, use_flanks=True, score_kind="ba"),
        }

    res = {
        "complete": True,
        "test_accessed": False,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "short_flank_audit": x_audit,
        "class1_apad": out_c1,
        "class2_apad": out_c2,
    }
    out_p = ROOT / "netmhc_apad_followup.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    base_w._cp(out_p, f"{run_prefix}/result/netmhc_apad_followup.json")
    print(f"[apad] COMPLETE in {res['elapsed_sec']}s -> {run_prefix}/result/netmhc_apad_followup.json", flush=True)


if __name__ == "__main__":
    main()
