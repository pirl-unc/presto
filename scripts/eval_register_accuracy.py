"""Evaluate Presto V8/V9 binding-register accuracy using native ``decode_binding_register()``.

Evaluates any standalone Presto V8/V9 checkpoint on:
  1. 151 X-ray PDB Class II crystal complexes (original + ``+5 random AA`` N/C decoy flanks)
  2. Unseen held-out Class II validation binders (``affinity-validation.parquet``,
     ``IC50 <= 500 nM``, ``len >= 11``) compared against ``NetMHCIIpan-4.3``
     high-confidence cores (``Core_Rel >= 0.80``), broken down by locus (``DRB1`` vs ``DRB3/4/5``)
     plus normalized register entropy ``H/Hmax`` and mean ``top1_p``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile
from typing import Any

import torch

from presto.data.modular import Observation
from presto.data.modular_sources import read_observations_parquet
from presto.models.presto_v8 import (
    PrestoV8,
    PrestoV8Config,
    _extract_reg_info_cpu,
    decode_binding_register,
)
from presto.training.class2_core_bootstrap import load_crystal_register_observations

_AAS = "ACDEFGHIKLMNPQRSTVWY"


def _load_model(ckpt_path: Path, *, use_ema: bool = True) -> PrestoV8:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = ck.get("model_config") or {}
    valid = set(PrestoV8Config.__dataclass_fields__.keys())
    model = PrestoV8(PrestoV8Config(**{k: v for k, v in cfg_d.items() if k in valid}))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if use_ema:
        ema_sd = ck.get("ema_state_dict")
        if isinstance(ema_sd, dict):
            shadow = ema_sd.get("shadow") if isinstance(ema_sd.get("shadow"), dict) else ema_sd
            if shadow:
                model.load_state_dict(shadow, strict=False)
    return model.eval()


def _predict_registers(model: PrestoV8, rows: list[Observation]) -> list[dict[str, Any] | None]:
    with torch.inference_mode():
        fb = model.forward_batch(rows, compute_receptors=False)
    q0 = fb.get("q0")
    reg_cpu = _extract_reg_info_cpu(q0)
    cand_pair_ids = fb["cand_pair_ids"]
    row_best_q0 = fb["row_best_q0"]
    out: list[dict[str, Any] | None] = []
    for i, r in enumerate(rows):
        bc = row_best_q0[i]
        out.append(
            decode_binding_register(r.peptide, q0, cand_pair_ids[bc], cached_cpu=reg_cpu)
            if bc >= 0
            else None
        )
    return out


def _eval_pdb_suite(
    model: PrestoV8,
    rows: list[Observation],
    *,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    hard_n: list[Observation] = []
    hard_c: list[Observation] = []
    for r in rows:
        fn = "".join(rng.choice(_AAS) for _ in range(5))
        fc = "".join(rng.choice(_AAS) for _ in range(5))
        cr = r.provenance["crystal_register"]
        hard_n.append(
            replace(
                r,
                peptide=fn + r.peptide,
                provenance={
                    **r.provenance,
                    "crystal_register": {**cr, "core_start": cr["core_start"] + 5},
                },
            )
        )
        hard_c.append(replace(r, peptide=r.peptide + fc))

    res: dict[str, dict[str, float]] = {}
    for tag, ds in (("orig", rows), ("+5rand_N", hard_n), ("+5rand_C", hard_c)):
        regs = _predict_registers(model, ds)
        ex = w1 = n = 0
        nent_s = p1_s = 0.0
        for r, reg in zip(ds, regs, strict=True):
            if reg is None:
                continue
            cr = r.provenance["crystal_register"]
            s0 = int(cr["core_start"])
            clen = len(cr.get("core_9mer") or cr.get("core") or "A" * 9)
            n += 1
            ex += int(reg["core_start"] == s0 and reg["core_len"] == clen)
            w1 += int(abs(reg["core_start"] - s0) <= 1)
            nent_s += float(reg.get("register_norm_entropy") or 0.0)
            p1_s += float(reg.get("core_prob") or 0.0)
        res[tag] = {
            "n": float(n),
            "top1_exact": ex / max(1, n),
            "within_1": w1 / max(1, n),
            "mean_norm_entropy": nent_s / max(1, n),
            "mean_top1_p": p1_s / max(1, n),
        }
    return res


def _to_netmhc2_name(mhc: Any) -> str | None:
    prov = mhc.provenance or {}
    cals = prov.get("catalog_alleles") or []
    if isinstance(cals, list) and len(cals) >= 2:
        parts = [str(p).replace("HLA-", "").replace("*", "").replace(":", "") for p in cals[:2]]
        if any(x.startswith("DRB") for x in parts):
            d = next(x for x in parts if x.startswith("DRB"))
            return d[:4] + "_" + d[4:]
        return "HLA-" + "-".join(parts)
    al = str(cals[0]) if cals else str(prov.get("reported_restriction") or "")
    if not al:
        return None
    s = al.replace("HLA-", "").replace("*", "").replace(":", "")
    if s.startswith("DRB"):
        return s[:4] + "_" + s[4:]
    return None


def _load_val_teacher_cores(
    val_parquet: Path, *, min_rel: float = 0.80
) -> list[tuple[Observation, str, int]]:
    rows = read_observations_parquet(val_parquet)
    c2_binders = [
        r
        for r in rows
        if r.mhc
        and len(r.mhc) == 1
        and r.mhc[0].mhc_class == "II"
        and r.endpoint in ("ic50", "kd", "kd_via_ic50")
        and r.qualifier == "="
        and r.value is not None
        and float(r.value) <= 500.0
        and len(r.peptide) >= 11
    ]
    by_al: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(c2_binders):
        nm = _to_netmhc2_name(r.mhc[0])
        if nm:
            by_al[nm].append(idx)
    home = Path(os.environ.get("NETMHC_BUNDLE_HOME", Path.home() / "code/netmhc-bundle"))
    teacher_core: dict[tuple[str, str], tuple[int, float]] = {}
    for al, idxs in by_al.items():
        peps = sorted({c2_binders[i].peptide for i in idxs})
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "p.txt"
            pf.write_text("\n".join(peps) + "\n", encoding="utf-8")
            env = dict(os.environ, NETMHC_BUNDLE_HOME=str(home), NETMHC_BUNDLE_TMPDIR=td)
            p = subprocess.run(
                [str(home / "bin/netMHCIIpan"), "-f", str(pf), "-inptype", "1", "-a", al, "-BA"],
                capture_output=True,
                text=True,
                env=env,
            )
        hdr: list[str] | None = None
        for line in p.stdout.splitlines():
            t = line.split()
            if t and t[0] == "Pos" and "Peptide" in t:
                hdr = t
            elif hdr and t and t[0].isdigit():
                d = dict(zip(hdr, t))
                if "Of" in d and "Core" in d:
                    teacher_core[(al, d["Peptide"])] = (
                        int(d["Of"]),
                        float(d.get("Core_Rel", "0") or 0.0),
                    )
    out: list[tuple[Observation, str, int]] = []
    for al, idxs in by_al.items():
        for i in idxs:
            hit = teacher_core.get((al, c2_binders[i].peptide))
            if hit is not None and hit[1] >= min_rel:
                out.append((c2_binders[i], al, hit[0]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, action="append", required=True)
    ap.add_argument("--label", type=str, action="append", default=[])
    ap.add_argument(
        "--pdb-jsonl",
        type=Path,
        default=Path("artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"),
    )
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    pdb_rows = [
        r
        for r in load_crystal_register_observations(args.pdb_jsonl)
        if len(r.peptide) > 9 and r.mhc
    ]
    val_items = (
        _load_val_teacher_cores(args.val_parquet)
        if (args.val_parquet is not None and args.val_parquet.is_file())
        else []
    )
    labels = (
        args.label
        if len(args.label) == len(args.ckpt)
        else [p.parent.name or p.stem for p in args.ckpt]
    )

    summary: dict[str, Any] = {}
    for lab, ckpt in zip(labels, args.ckpt, strict=True):
        m = _load_model(ckpt)
        pdb_res = _eval_pdb_suite(m, pdb_rows)
        entry: dict[str, Any] = {"ckpt": str(ckpt), "pdb": pdb_res}
        line = (
            f"{lab:24s} | PDB orig={pdb_res['orig']['top1_exact']:5.1%} "
            f"+5N={pdb_res['+5rand_N']['top1_exact']:5.1%} "
            f"+5C={pdb_res['+5rand_C']['top1_exact']:5.1%}"
        )
        if val_items:
            v_rows = [x[0] for x in val_items]
            v_regs = _predict_registers(m, v_rows)
            ex = w1 = n = 0
            nent_s = p1_s = 0.0
            by_loc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for (_, al, t_of), reg in zip(val_items, v_regs, strict=True):
                if reg is None:
                    continue
                ok = int(reg["core_start"] == t_of and reg["core_len"] == 9)
                ex += ok
                w1 += int(abs(reg["core_start"] - t_of) <= 1)
                n += 1
                nent_s += float(reg.get("register_norm_entropy") or 0.0)
                p1_s += float(reg.get("core_prob") or 0.0)
                loc = "DRB345" if any(x in al for x in ("DRB3", "DRB4", "DRB5")) else "DRB1"
                by_loc[loc][0] += ok
                by_loc[loc][1] += 1
            entry["val_vs_netmhciipan"] = {
                "n": n,
                "agree_exact": ex / max(1, n),
                "within_1": w1 / max(1, n),
                "mean_norm_entropy": nent_s / max(1, n),
                "mean_top1_p": p1_s / max(1, n),
                "by_locus": {
                    k: {"agree": v[0] / max(1, v[1]), "n": v[1]} for k, v in by_loc.items()
                },
            }
            dr1 = by_loc["DRB1"][0] / max(1, by_loc["DRB1"][1])
            dr345 = by_loc["DRB345"][0] / max(1, by_loc["DRB345"][1])
            line += (
                f" | VAL agree={ex / max(1, n):5.1%} (+/-1={w1 / max(1, n):5.1%}) "
                f"H/Hm={nent_s / max(1, n):.3f} p1={p1_s / max(1, n):.3f} "
                f"DRB1={dr1:5.1%} DRB345={dr345:5.1%}"
            )
        print(line, flush=True)
        summary[lab] = entry

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
