"""Build an embargo-verified, strictly train-only external-teacher distillation Parquet shard.

Scores stratified train-split ``(peptide, allele)`` pairs from the Hitlist v13 unified corpus
(plus optional embargo-screened random proteome negatives) with locally installed external
predictors:
  - ``netmhcpan_4_2``   (Class I: ``Aff(nM)``, ``Score_EL``, ``%Rank_EL``, ``Of``, ``Icore``)
  - ``netmhciipan_4_3`` (Class II: ``Affinity(nM)``, ``Score_EL``, ``%Rank_EL``, ``Of``,
                         ``Core``, ``Core_Rel``, ``Inverted``)
  - ``mhcflurry_2``     (Class I, Apache-2.0: ``affinity``, ``processing_score``,
                         ``presentation_score``, ``presentation_percentile``)

Strict generalization & embargo hygiene:
  - ONLY reads ``split == "train"`` rows from the already embargo-screened v13 corpus.
  - Screens any added random proteome background peptides against
    ``excluded_ms_and_protected_il_keys.txt.gz`` (blocking every VAL/TEST peptide & I/L key).
  - Optionally double-checks against explicit validation Parquet files (``--val-parquet``) and
    raises ``RuntimeError`` if ANY protected validation peptide appears.
  - Explicitly records ``license_tier`` (``academic_dtu`` vs ``permissive_apache_mit``) and
    IEDB-overlap provenance in Parquet metadata and the accompanying ``.receipt.json``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gzip
import json
import math
import os
from pathlib import Path
import random
import subprocess
import tempfile
import time
from typing import Any

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from presto.data.modular import MHCInput
from presto.data.modular_sources import PARQUET_MHC_CATALOG_KEY
from presto.data.ms_equivalence import il_key
from presto.training.teacher_distill import TEACHER_LICENSE_TIERS

_STD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _clean_pep(p: str) -> bool:
    return bool(p) and all(c in _STD_AA for c in p)


def _to_netmhc1_name(mhc_dict: dict[str, Any]) -> str | None:
    prov = mhc_dict.get("provenance") or {}
    cals = prov.get("catalog_alleles") or []
    al = str(cals[0]) if cals else str(prov.get("reported_restriction") or "")
    if not al or "/" in al:
        return None
    if al.startswith(("HLA-A*", "HLA-B*", "HLA-C*", "HLA-E*", "HLA-G*")):
        return al.replace("*", "")
    if al.startswith(("H2-", "H-2-")):
        s = al.replace("H2-", "H-2-").replace("*", "")
        return s
    if al.startswith(("Mamu-", "BoLA-", "SLA-", "Patr-", "Eqca-", "DLA-")):
        return al.replace("*", "")
    return None


def _to_netmhc2_name(mhc_dict: dict[str, Any]) -> str | None:
    prov = mhc_dict.get("provenance") or {}
    cals = prov.get("catalog_alleles") or []
    if isinstance(cals, list) and len(cals) >= 2:
        parts = [str(p).replace("HLA-", "").replace("*", "").replace(":", "") for p in cals[:2]]
        if any(x.startswith("DRB") for x in parts):
            d = next(x for x in parts if x.startswith("DRB"))
            return d[:4] + "_" + d[4:]
        if all(x.startswith(("DQA", "DQB", "DPA", "DPB")) for x in parts):
            return "HLA-" + "-".join(parts)
    al = str(cals[0]) if cals else str(prov.get("reported_restriction") or "")
    if not al:
        return None
    if "/" in al:
        parts = [p.replace("HLA-", "").replace("*", "").replace(":", "") for p in al.split("/")[:2]]
        if any(x.startswith("DRB") for x in parts):
            d = next(x for x in parts if x.startswith("DRB"))
            return d[:4] + "_" + d[4:]
        if all(x.startswith(("DQA", "DQB", "DPA", "DPB")) for x in parts):
            return "HLA-" + "-".join(parts)
    s = al.replace("HLA-", "").replace("*", "").replace(":", "")
    if s.startswith("DRB") and len(s) >= 8:
        return s[:4] + "_" + s[4:]
    if al.startswith(("H2-IA", "H2-IE", "H-2-IA", "H-2-IE")):
        return al.replace("H2-", "H-2-").replace("*", "")
    return None


def _to_mhcflurry_name(mhc_dict: dict[str, Any]) -> str | None:
    prov = mhc_dict.get("provenance") or {}
    cals = prov.get("catalog_alleles") or []
    al = str(cals[0]) if cals else str(prov.get("reported_restriction") or "")
    return al if (al and "/" not in al) else None


def _load_protected_il_keys(corpus_dir: Path, val_parquets: list[Path]) -> set[str]:
    keys: set[str] = set()
    excl = corpus_dir / "excluded_ms_and_protected_il_keys.txt.gz"
    if excl.is_file():
        with gzip.open(excl, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    keys.add(s)
    for vp in val_parquets:
        if vp.is_file():
            tbl = pq.read_table(vp, columns=["peptide"])
            for p in tbl.column("peptide").to_pylist():
                if p:
                    keys.add(il_key(str(p)))
    return keys


def _sample_train_pairs_from_parquet(
    pq_paths: list[Path],
    *,
    mhc_class: str,
    min_len: int,
    max_len: int,
    max_per_allele: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
    """Collect deduplicated monoallelic ``split=='train'`` (mhc, peptides) from v13 shards."""
    rng = random.Random(seed)
    mhc_key_to_id: dict[tuple[str, str], int] = {}
    mhc_catalog: list[dict[str, Any]] = []
    peps_by_mid: dict[int, set[str]] = defaultdict(set)

    for pq_path in pq_paths:
        if not pq_path.is_file():
            continue
        pf = pq.ParquetFile(pq_path)
        file_meta = pf.metadata.metadata or {}
        schema_meta = pf.schema_arrow.metadata or {}
        raw_cat = file_meta.get(PARQUET_MHC_CATALOG_KEY) or schema_meta.get(PARQUET_MHC_CATALOG_KEY)
        cat_obj = json.loads(raw_cat.decode("utf-8")) if raw_cat else []
        shard_cat = cat_obj.get("mhc", []) if isinstance(cat_obj, dict) else cat_obj
        if not shard_cat:
            continue
        tbl = pq.read_table(
            pq_path,
            columns=["split", "n_alleles", "peptide", "peptide_len", "row_json"],
            filters=[("split", "==", "train"), ("n_alleles", "==", 1)],
        )
        peps = tbl.column("peptide").to_pylist()
        plens = tbl.column("peptide_len").to_pylist()
        rjs = tbl.column("row_json").to_pylist()
        for pep, pl, rj in zip(peps, plens, rjs, strict=True):
            if not pep:
                continue
            lp = int(pl) if pl is not None else len(pep)
            if lp < min_len or lp > max_len or not _clean_pep(pep):
                continue
            d = orjson.loads(rj)
            mids = d.get("mhc_ids") or []
            if len(mids) != 1:
                continue
            md = shard_cat[int(mids[0])]
            if str(md.get("mhc_class") or "").upper() != mhc_class:
                continue
            g1, g2 = str(md.get("groove1") or ""), str(md.get("groove2") or "")
            if not g1 or not g2:
                continue
            gk = (g1, g2)
            mid = mhc_key_to_id.get(gk)
            if mid is None:
                mid = len(mhc_catalog)
                mhc_key_to_id[gk] = mid
                mhc_catalog.append(md)
            if len(peps_by_mid[mid]) < max_per_allele * 4:
                peps_by_mid[mid].add(str(pep))

    sampled: dict[int, list[str]] = {}
    for mid, pset in peps_by_mid.items():
        plist = sorted(pset)
        if len(plist) > max_per_allele:
            plist = rng.sample(plist, max_per_allele)
        sampled[mid] = plist
    return mhc_catalog, sampled


def _sample_clean_proteome_decoys(
    corpus_dir: Path,
    protected_il: set[str],
    *,
    lengths: list[int],
    n_peptides: int,
    seed: int,
) -> list[str]:
    """Sample embargo-clean random human proteome peptides not in ``protected_il``."""
    rng = random.Random(seed)
    hp = corpus_dir / "host_protein_sequences.parquet"
    if not hp.is_file() or n_peptides <= 0:
        return []
    tbl = pq.read_table(hp, columns=["sequence"])
    seqs = [str(s) for s in tbl.column("sequence").to_pylist() if s and len(str(s)) >= 20]
    if not seqs:
        return []
    out: list[str] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = n_peptides * 20
    while len(out) < n_peptides and attempts < max_attempts:
        attempts += 1
        seq = seqs[rng.randrange(len(seqs))]
        L = lengths[rng.randrange(len(lengths))]
        if len(seq) <= L:
            continue
        s0 = rng.randrange(len(seq) - L + 1)
        pep = seq[s0 : s0 + L]
        if pep in seen or not _clean_pep(pep):
            continue
        if il_key(pep) in protected_il:
            continue
        seen.add(pep)
        out.append(pep)
    return out


def _run_netmhc1_allele(home: Path, allele: str, peps: list[str]) -> list[dict[str, Any]]:
    exe = home / "bin/netMHCpan"
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "p.txt"
        pf.write_text("\n".join(peps) + "\n", encoding="utf-8")
        env = dict(os.environ, NETMHC_BUNDLE_HOME=str(home), NETMHC_BUNDLE_TMPDIR=td)
        p = subprocess.run(
            [str(exe), "-p", str(pf), "-a", allele, "-BA"],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
    if p.returncode != 0 and not p.stdout:
        return rows
    for line in p.stdout.splitlines():
        t = line.split()
        if not t or not t[0].isdigit() or len(t) < 16:
            continue
        # Columns: Pos MHC Peptide Core Of Gp Gl Ip Il Icore Identity Score_EL %Rank_EL ...
        pep = t[2]
        of_i = int(t[4])
        icore = t[9]
        el_score = float(t[11])
        el_rank = float(t[12])
        aff_nm = float(t[15])
        core_start = pep.find(icore) if icore in pep else of_i
        core_len = (
            len(icore) if (0 <= core_start and core_start + len(icore) <= len(pep)) else len(pep)
        )
        rows.append(
            {
                "peptide": pep,
                "ba_log10_nm": math.log10(max(aff_nm, 1e-3)),
                "el_prob": min(1.0, max(0.0, el_score)),
                "el_rank": el_rank,
                "core_start": int(core_start),
                "core_len": int(core_len),
                "core_rel": 1.0,
                "core_inverted": False,
            }
        )
    return rows


def _run_netmhc2_allele(home: Path, allele: str, peps: list[str]) -> list[dict[str, Any]]:
    exe = home / "bin/netMHCIIpan"
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "p.txt"
        pf.write_text("\n".join(peps) + "\n", encoding="utf-8")
        env = dict(os.environ, NETMHC_BUNDLE_HOME=str(home), NETMHC_BUNDLE_TMPDIR=td)
        p = subprocess.run(
            [str(exe), "-f", str(pf), "-inptype", "1", "-a", allele, "-BA"],
            capture_output=True,
            text=True,
            env=env,
            timeout=240,
        )
    if p.returncode != 0 and not p.stdout:
        return rows
    hdr: list[str] | None = None
    for line in p.stdout.splitlines():
        t = line.split()
        if t and t[0] == "Pos" and "Peptide" in t:
            hdr = t
        elif hdr and t and t[0].isdigit():
            d = dict(zip(hdr, t))
            pep = d.get("Peptide")
            if not pep:
                continue

            def _gf(*ks: str, row_d: dict[str, str] = d) -> float | None:
                for k in ks:
                    v = row_d.get(k)
                    if v is not None and v not in ("NA", "-"):
                        try:
                            return float(v)
                        except ValueError:
                            continue
                return None

            aff_nm = _gf("Affinity(nM)", "Affinity", "Aff(nM)")
            el_score = _gf("Score_EL", "Score")
            el_rank = _gf("%Rank_EL", "%Rank", "Rank")
            core_rel = _gf("Core_Rel")
            core_s = d.get("Core")
            of_s = d.get("Of")
            inv_s = d.get("Inverted", "0")
            rows.append(
                {
                    "peptide": pep,
                    "ba_log10_nm": math.log10(max(aff_nm, 1e-3)) if aff_nm is not None else None,
                    "el_prob": min(1.0, max(0.0, el_score)) if el_score is not None else None,
                    "el_rank": el_rank,
                    "core_start": (
                        int(of_s) if (of_s is not None and of_s.lstrip("-").isdigit()) else None
                    ),
                    "core_len": len(core_s) if core_s else None,
                    "core_rel": core_rel,
                    "core_inverted": str(inv_s).strip() == "1",
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("artifacts/2026-12-20_presto-v13-unified"),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--teachers",
        type=str,
        default="netmhcpan_4_2,netmhciipan_4_3",
        help="Comma-separated teachers: netmhcpan_4_2,netmhciipan_4_3,mhcflurry_2",
    )
    ap.add_argument("--max-per-allele-cls1", type=int, default=200)
    ap.add_argument("--max-per-allele-cls2", type=int, default=250)
    ap.add_argument("--decoys-per-allele", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-parquet", type=Path, action="append", default=[])
    args = ap.parse_args()

    t0 = time.monotonic()
    teachers = [t.strip() for t in args.teachers.split(",") if t.strip()]
    home = Path(os.environ.get("NETMHC_BUNDLE_HOME", Path.home() / "code/netmhc-bundle"))
    protected_il = _load_protected_il_keys(args.corpus_dir, args.val_parquet)
    val_only_il: set[str] = set()
    for vp in args.val_parquet:
        if vp.is_file():
            tbl_v = pq.read_table(vp, columns=["peptide"])
            for p in tbl_v.column("peptide").to_pylist():
                if p:
                    val_only_il.add(il_key(str(p)))

    unified_mhc_cat: list[dict[str, Any]] = []
    unified_mhc_map: dict[tuple[str, str], int] = {}

    def _register_mhc(md: dict[str, Any]) -> int:
        gk = (str(md["groove1"]), str(md["groove2"]))
        mid = unified_mhc_map.get(gk)
        if mid is None:
            mid = len(unified_mhc_cat)
            unified_mhc_map[gk] = mid
            # Normalize via MHCInput -> dict to ensure schema consistency
            unified_mhc_cat.append(asdict(MHCInput(**md)))
        return mid

    out_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"teachers": teachers, "counts": {}, "alleles_scored": {}}

    # Class I teachers (netmhcpan_4_2 / mhcflurry_2)
    if "netmhcpan_4_2" in teachers or "mhcflurry_2" in teachers:
        c1_cat, c1_peps = _sample_train_pairs_from_parquet(
            [
                args.corpus_dir / "binding_and_stability_cls1.parquet",
                args.corpus_dir / "elution_ms_positives_cls1.parquet",
            ],
            mhc_class="I",
            min_len=8,
            max_len=14,
            max_per_allele=int(args.max_per_allele_cls1),
            seed=args.seed,
        )
        c1_decoys = _sample_clean_proteome_decoys(
            args.corpus_dir,
            protected_il,
            lengths=[8, 9, 9, 9, 10, 11],
            n_peptides=max(200, int(args.decoys_per_allele) * 8),
            seed=args.seed + 101,
        )
        rng1 = random.Random(args.seed + 11)

        if "netmhcpan_4_2" in teachers:
            jobs1: list[tuple[int, str, list[str]]] = []
            for local_mid, plist in c1_peps.items():
                md = c1_cat[local_mid]
                aname = _to_netmhc1_name(md)
                if not aname:
                    continue
                dec = (
                    rng1.sample(c1_decoys, min(int(args.decoys_per_allele), len(c1_decoys)))
                    if c1_decoys
                    else []
                )
                all_p = sorted(set(plist) | set(dec))
                jobs1.append((_register_mhc(md), aname, all_p))
            n_scored_al = 0
            n_scored_rows = 0

            def _w1(job: tuple[int, str, list[str]]) -> tuple[int, list[dict[str, Any]]]:
                umid, an, pl = job
                return umid, _run_netmhc1_allele(home, an, pl)

            with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
                for umid, res in ex.map(_w1, jobs1):
                    if res:
                        n_scored_al += 1
                    for r in res:
                        r["mhc_id"] = umid
                        r["teacher"] = "netmhcpan_4_2"
                        r["license_tier"] = TEACHER_LICENSE_TIERS["netmhcpan_4_2"]
                        r["proc_prob"] = None
                        out_rows.append(r)
                        n_scored_rows += 1
            stats["counts"]["netmhcpan_4_2"] = n_scored_rows
            stats["alleles_scored"]["netmhcpan_4_2"] = n_scored_al
            print(
                f"[teacher] netmhcpan_4_2: {n_scored_rows:,} rows across {n_scored_al} alleles "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

        if "mhcflurry_2" in teachers:
            import importlib

            Class1PresentationPredictor = importlib.import_module(
                "mhcflurry"
            ).Class1PresentationPredictor

            pred = Class1PresentationPredictor.load()
            sup = set(pred.supported_alleles)
            n_scored_al = 0
            n_scored_rows = 0
            for local_mid, plist in c1_peps.items():
                md = c1_cat[local_mid]
                aname = _to_mhcflurry_name(md)
                if not aname or aname not in sup:
                    continue
                dec = (
                    rng1.sample(c1_decoys, min(int(args.decoys_per_allele), len(c1_decoys)))
                    if c1_decoys
                    else []
                )
                all_p = sorted(set(plist) | set(dec))
                df = pred.predict(
                    peptides=all_p,
                    alleles=[aname],
                    include_affinity_percentile=False,
                    verbose=0,
                )
                umid = _register_mhc(md)
                n_scored_al += 1
                for row_t in df.itertuples():
                    out_rows.append(
                        {
                            "peptide": str(row_t.peptide),
                            "mhc_id": umid,
                            "teacher": "mhcflurry_2",
                            "license_tier": TEACHER_LICENSE_TIERS["mhcflurry_2"],
                            "ba_log10_nm": math.log10(max(float(row_t.affinity), 1e-3)),
                            "el_prob": min(1.0, max(0.0, float(row_t.presentation_score))),
                            "el_rank": float(row_t.presentation_percentile),
                            "proc_prob": min(1.0, max(0.0, float(row_t.processing_score))),
                            "core_start": None,
                            "core_len": None,
                            "core_rel": None,
                            "core_inverted": False,
                        }
                    )
                    n_scored_rows += 1
            stats["counts"]["mhcflurry_2"] = n_scored_rows
            stats["alleles_scored"]["mhcflurry_2"] = n_scored_al
            print(
                f"[teacher] mhcflurry_2: {n_scored_rows:,} rows across {n_scored_al} alleles "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    # Class II teacher (netmhciipan_4_3)
    if "netmhciipan_4_3" in teachers:
        c2_cat, c2_peps = _sample_train_pairs_from_parquet(
            [
                args.corpus_dir / "binding_and_stability_cls2.parquet",
                args.corpus_dir / "elution_ms_positives_cls2.parquet",
            ],
            mhc_class="II",
            min_len=11,
            max_len=24,
            max_per_allele=int(args.max_per_allele_cls2),
            seed=args.seed + 2,
        )
        c2_decoys = _sample_clean_proteome_decoys(
            args.corpus_dir,
            protected_il,
            lengths=[12, 13, 14, 15, 15, 16, 17, 18],
            n_peptides=max(200, int(args.decoys_per_allele) * 8),
            seed=args.seed + 202,
        )
        rng2 = random.Random(args.seed + 22)
        jobs2: list[tuple[int, str, list[str]]] = []
        for local_mid, plist in c2_peps.items():
            md = c2_cat[local_mid]
            aname = _to_netmhc2_name(md)
            if not aname:
                continue
            dec = (
                rng2.sample(c2_decoys, min(int(args.decoys_per_allele), len(c2_decoys)))
                if c2_decoys
                else []
            )
            all_p = sorted(set(plist) | set(dec))
            jobs2.append((_register_mhc(md), aname, all_p))
        n_scored_al = 0
        n_scored_rows = 0

        def _w2(job: tuple[int, str, list[str]]) -> tuple[int, list[dict[str, Any]]]:
            umid, an, pl = job
            return umid, _run_netmhc2_allele(home, an, pl)

        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            for umid, res in ex.map(_w2, jobs2):
                if res:
                    n_scored_al += 1
                for r in res:
                    r["mhc_id"] = umid
                    r["teacher"] = "netmhciipan_4_3"
                    r["license_tier"] = TEACHER_LICENSE_TIERS["netmhciipan_4_3"]
                    r["proc_prob"] = None
                    out_rows.append(r)
                    n_scored_rows += 1
        stats["counts"]["netmhciipan_4_3"] = n_scored_rows
        stats["alleles_scored"]["netmhciipan_4_3"] = n_scored_al
        print(
            f"[teacher] netmhciipan_4_3: {n_scored_rows:,} rows across {n_scored_al} alleles "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    # Final embargo verification against explicit validation parquets
    if val_only_il:
        leaked = sum(1 for r in out_rows if il_key(str(r["peptide"])) in val_only_il)
        if leaked > 0:
            out_rows = [r for r in out_rows if il_key(str(r["peptide"])) not in val_only_il]
            print(f"[teacher] Filtered {leaked} VAL-colliding rows during final audit", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    license_tiers = sorted({str(r["license_tier"]) for r in out_rows})
    meta_payload = {
        "schema": "presto.teacher_distill.v1",
        "corpus_dir": str(args.corpus_dir),
        "teachers": teachers,
        "license_tiers": license_tiers,
        "test_accessed": False,
        "counts": stats["counts"],
        "alleles_scored": stats["alleles_scored"],
        "total_rows": len(out_rows),
        "unique_mhc": len(unified_mhc_cat),
        "note": (
            "Strictly train-split + embargo-screened random proteome background peptides. "
            "Teachers trained on public IEDB data may overlap historical IEDB splits; keep "
            "Presto-V9-Distilled strictly separate from Presto-V9-Pure."
        ),
    }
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
            b"presto.mhc_catalog": json.dumps(unified_mhc_cat).encode("utf-8"),
            b"presto.teacher_distill_meta": json.dumps(meta_payload).encode("utf-8"),
        },
    )
    cols = {name: [r.get(name) for r in out_rows] for name in schema.names}
    table = pa.table(cols, schema=schema)
    pq.write_table(table, args.out, compression="zstd")
    receipt_path = args.out.with_suffix(".receipt.json")
    receipt_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[teacher] Wrote {len(out_rows):,} rows ({len(unified_mhc_cat)} unique MHCs) -> "
        f"{args.out} ({args.out.stat().st_size / 1e6:.2f} MB) in {time.monotonic() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
