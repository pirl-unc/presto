"""Ingest Hitlist 4-protease bulk LC-MS/MS proteomics into balanced ``bulk_observation`` shards.

Constructs enzyme-balanced positive & same-protein matched undetected in-silico digest negative
``Observation(endpoint="bulk_observation")`` rows from Bekker-Jensen 2017 (``Trypsin/P``,
``LysC``, ``Chymotrypsin``, ``GluC``) in Hitlist ``bulk_proteomics.parquet``.

Why this cleanly identifies pure LC-MS/MS detectability (``ms_response``):
  1. Zero MHC involvement (no HLA allele binding or APM processing confounding).
  2. Four orthogonal cleavage specificities (K/R, K, F/Y/W/L, E/D) on the same HeLa proteome,
     so ``BoundaryDigestHead`` absorbs enzyme-specific cut boundaries & missed cleavages while
     ``ms_response`` learns universal LC-MS/MS flyability (ionization, hydrophobicity, charge).
  3. Same-protein matched negatives control for source protein expression/abundance, isolating
     true peptide-level detectability + cleavage efficiency.
  4. Strictly embargoed against split-v2 VAL + sealed TEST exact & I/L-isobaric keys
     (``test_accessed = False``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import random
from typing import Any

from .modular import Context, Observation
from .modular_sources import file_sha256, write_observations_parquet

_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: Canonical enzyme token mapping from Hitlist ``digestion_enzyme`` labels.
ENZYME_MAP: dict[str, str] = {
    "Trypsin/P (cleaves K/R except before P)": "trypsin",
    "Trypsin/P": "trypsin",
    "Trypsin": "trypsin",
    "LysC": "lysc",
    "Lys-C": "lysc",
    "Chymotrypsin": "chymotrypsin",
    "GluC": "gluc",
    "Glu-C": "gluc",
}

CANONICAL_BULK_ENZYMES: tuple[str, ...] = ("chymotrypsin", "gluc", "lysc", "trypsin")


def il_key(seq: str) -> str:
    return seq.upper().replace("I", "L")


def _clean_peptide(seq: str | None, *, min_len: int = 7, max_len: int = 30) -> str | None:
    if not seq:
        return None
    s = str(seq).strip().upper()
    if not (min_len <= len(s) <= max_len):
        return None
    if not all(ch in _VALID_AA for ch in s):
        return None
    return s


def in_silico_digest(
    seq: str,
    enzyme: str,
    *,
    min_len: int = 7,
    max_len: int = 30,
    max_missed: int = 1,
) -> list[tuple[int, int, str]]:
    """Return ``(start, end, peptide)`` in-silico cleavage products for one protease."""
    s = str(seq).strip().upper()
    n = len(s)
    if n < min_len:
        return []
    cuts = [0]
    for i in range(n - 1):
        ch = s[i]
        nxt = s[i + 1]
        is_cut = False
        if enzyme == "trypsin":
            is_cut = ch in ("K", "R") and nxt != "P"
        elif enzyme == "lysc":
            is_cut = ch == "K" and nxt != "P"
        elif enzyme == "chymotrypsin":
            is_cut = ch in ("F", "Y", "W", "L") and nxt != "P"
        elif enzyme == "gluc":
            is_cut = ch in ("E", "D") and nxt != "P"
        if is_cut:
            cuts.append(i + 1)
    if cuts[-1] != n:
        cuts.append(n)
    out: list[tuple[int, int, str]] = []
    n_seg = len(cuts) - 1
    for i in range(n_seg):
        for mc in range(max_missed + 1):
            j = i + 1 + mc
            if j > n_seg:
                break
            st, en = cuts[i], cuts[j]
            L = en - st
            if min_len <= L <= max_len:
                pep = s[st:en]
                if all(c in _VALID_AA for c in pep):
                    out.append((st, en, pep))
    return out


def _clean_flank(s: str) -> str | None:
    if not s:
        return None
    u = s.strip().upper()
    if all(c in _VALID_AA for c in u):
        return u
    return None


def _flanks(
    seq: str, start: int, end: int, flank_len: int = 15
) -> tuple[str | None, str | None, bool, bool]:
    n_flank = _clean_flank(seq[max(0, start - flank_len) : start])
    c_flank = _clean_flank(seq[end : min(len(seq), end + flank_len)])
    return n_flank, c_flank, bool(start == 0), bool(end == len(seq))


def build_bulk_proteomics_4enzyme_shard(
    hitlist_bundle_dir: str | Path,
    output_parquet: str | Path,
    *,
    embargo_dir: str | Path | None = None,
    panels_dir: str | Path | None = None,
    split_v2_dir: str | Path | None = None,
    max_pos_per_enzyme: int = 0,
    neg_per_pos: int = 1,
    min_len: int = 7,
    max_len: int = 30,
    seed: int = 42,
    include_unmodified_only: bool = True,
) -> dict[str, Any]:
    """Build balanced 4-protease ``bulk_observation`` Parquet shard from Hitlist 2.109.0."""
    import pyarrow.compute as _pc
    import pyarrow.parquet as pq

    pc: Any = _pc

    bdir = Path(hitlist_bundle_dir)
    rng = random.Random(int(seed))

    prot_meta: dict[str, Any] = {}
    is_protected_fn = None
    if embargo_dir is not None and panels_dir is not None:
        from .corpus_builder import _load_protected

        (protected_idx, prot_meta), _ = _load_protected(
            Path(embargo_dir),
            Path(panels_dir),
            Path(split_v2_dir) if split_v2_dir is not None else None,
        )
        is_protected_fn = lru_cache(200000)(
            lambda pep: bool(
                protected_idx.is_protected(pep, "I") or protected_idx.is_protected(pep, "II")
            )
        )
    else:
        prot_exact: set[str] = set()
        prot_il: set[str] = set()
        for scan_dir in (embargo_dir, panels_dir, split_v2_dir):
            if scan_dir is None or not Path(scan_dir).is_dir():
                continue
            for jf in sorted(Path(scan_dir).glob("*.jsonl")):
                for ln in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        p_s = str(json.loads(ln).get("peptide") or "").strip().upper()
                        if p_s:
                            prot_exact.add(p_s)
                            prot_il.add(il_key(p_s))
                    except Exception:
                        pass
            for pf in sorted(Path(scan_dir).glob("*.parquet")):
                try:
                    t_p = pq.read_table(pf, columns=["row_json"])
                    for raw_s in t_p["row_json"].to_pylist():
                        p_s = str(json.loads(raw_s).get("peptide") or "").strip().upper()
                        if p_s:
                            prot_exact.add(p_s)
                            prot_il.add(il_key(p_s))
                except Exception:
                    pass
        prot_meta = {"protected_exact": len(prot_exact), "protected_il": len(prot_il)}
        is_protected_fn = lambda pep: pep in prot_exact or il_key(pep) in prot_il  # noqa: E731

    # 1. Load Homo sapiens protein sequences & gene_symbol -> ENSP lookup
    hp = pq.read_table(
        bdir / "host_protein_sequences.parquet",
        columns=["proteome_id", "protein_id", "sequence"],
    )
    hp_h = hp.filter(pc.equal(hp["proteome_id"], "Homo sapiens"))
    pid_to_seq: dict[str, str] = {
        str(pid): str(seq)
        for pid, seq in zip(
            hp_h["protein_id"].to_pylist(), hp_h["sequence"].to_pylist(), strict=True
        )
        if pid and seq
    }

    pm_df = (
        pq.read_table(bdir / "peptide_mappings.parquet", columns=["protein_id", "gene_name"])
        .to_pandas()
        .dropna()
        .drop_duplicates()
    )
    gene_to_pids: dict[str, list[str]] = defaultdict(list)
    for g, pid in zip(pm_df["gene_name"].tolist(), pm_df["protein_id"].tolist(), strict=True):
        pid_s = str(pid)
        if g and pid_s in pid_to_seq:
            gene_to_pids[str(g)].append(pid_s)
    del pm_df

    # 2. Read peptide-level bulk_proteomics.parquet
    bp = pq.read_table(
        bdir / "bulk_proteomics.parquet",
        columns=[
            "granularity",
            "source",
            "study_label",
            "gene_symbol",
            "peptide",
            "digestion_enzyme",
            "modifications",
        ],
    )
    bp = bp.filter(pc.equal(bp["granularity"], "peptide"))

    # Group detected peptides by (enzyme, gene_symbol)
    detected_by_enz: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    detected_il_by_enz: dict[str, set[str]] = defaultdict(set)
    seen_pos_key: set[tuple[str, str]] = set()
    dropped_embargo = 0
    dropped_unmapped = 0

    genes_col = bp["gene_symbol"].to_pylist()
    peps_col = bp["peptide"].to_pylist()
    enz_col = bp["digestion_enzyme"].to_pylist()
    mods_col = bp["modifications"].to_pylist()
    src_col = bp["source"].to_pylist()

    for g_raw, p_raw, e_raw, m_raw, s_raw in zip(
        genes_col, peps_col, enz_col, mods_col, src_col, strict=True
    ):
        enz = ENZYME_MAP.get(str(e_raw or "").strip())
        if enz is None:
            continue
        if include_unmodified_only and str(m_raw or "").strip().lower() not in ("", "unmodified"):
            continue
        pep = _clean_peptide(p_raw, min_len=min_len, max_len=max_len)
        if pep is None:
            continue
        ilk = il_key(pep)
        if is_protected_fn(pep):
            dropped_embargo += 1
            continue
        detected_il_by_enz[enz].add(ilk)
        if (enz, pep) in seen_pos_key:
            continue
        seen_pos_key.add((enz, pep))
        detected_by_enz[enz].append((str(g_raw or ""), pep, str(s_raw or "Bekker-Jensen_2017")))

    # 3. For each enzyme, sample up to max_pos_per_enzyme mapped positives + same-protein negatives
    observations: list[Observation] = []
    counts_by_enz: dict[str, dict[str, int]] = {}
    cys_rates: dict[str, dict[str, float]] = {}

    # Bekker-Jensen 2017 HeLa protocol: IAA-alkylated, HCD, DDA Orbitrap, label-free
    bulk_ms_assay = {
        "alkylation_state": "alkylated",
        "fragmentation_mode": "hcd",
        "acquisition_mode": "dda_orbitrap",
        "labeling_chemistry": "label_free",
        "prep_protocol": "enzymatic_digest",
        "search_mode": "database_search",
    }

    for enz in CANONICAL_BULK_ENZYMES:
        cands = list(detected_by_enz.get(enz, ()))
        rng.shuffle(cands)
        n_pos = 0
        n_neg = 0
        pos_cys = 0
        neg_cys = 0
        used_neg_peps: set[str] = set()
        digest_cache: dict[str, list[tuple[int, int, str]]] = {}
        det_il = detected_il_by_enz[enz]

        for gene, pep, src_label in cands:
            if int(max_pos_per_enzyme) > 0 and n_pos >= int(max_pos_per_enzyme):
                break
            pids = gene_to_pids.get(gene)
            if not pids:
                dropped_unmapped += 1
                continue
            matched_pid = None
            matched_pos = -1
            for pid in pids:
                seq = pid_to_seq[pid]
                idx_p = seq.find(pep)
                if idx_p >= 0:
                    matched_pid = pid
                    matched_pos = idx_p
                    break
            if matched_pid is None:
                dropped_unmapped += 1
                continue
            seq = pid_to_seq[matched_pid]
            nf, cf, is_n, is_c = _flanks(seq, matched_pos, matched_pos + len(pep))

            # Build & filter same-protein undetected digest negatives ONCE per protein (O(1) pop!)
            if matched_pid not in digest_cache:
                raw_dig = in_silico_digest(seq, enz, min_len=min_len, max_len=max_len, max_missed=1)
                filt_negs = [
                    (st, en, np_seq)
                    for st, en, np_seq in raw_dig
                    if il_key(np_seq) not in det_il and not is_protected_fn(np_seq)
                ]
                rng.shuffle(filt_negs)
                digest_cache[matched_pid] = filt_negs
            neg_stack = digest_cache[matched_pid]
            chosen_negs: list[tuple[int, int, str]] = []
            seen_local: set[str] = set()
            while neg_stack and len(chosen_negs) < int(neg_per_pos):
                cand = neg_stack.pop()
                if cand[2] not in used_neg_peps and cand[2] not in seen_local:
                    seen_local.add(cand[2])
                    chosen_negs.append(cand)
            if len(chosen_negs) < int(neg_per_pos):
                continue

            # Emit positive + matched same-protein negative(s)
            n_pos += 1
            if "C" in pep:
                pos_cys += 1
            pos_oid = f"bulk4e:{enz}:pos:{n_pos}"
            observations.append(
                Observation(
                    observation_id=pos_oid,
                    source="hitlist2109_bulk_4enzyme",
                    endpoint="bulk_observation",
                    peptide=pep,
                    mhc=(),
                    value=1,
                    unit="binary",
                    qualifier="=",
                    split="train",
                    group_id=f"bulk4e:{matched_pid}",
                    context=Context(
                        source_n=nf,
                        source_c=cf,
                        n_terminus=is_n,
                        c_terminus=is_c,
                        enzyme=enz,
                        ms_assay=bulk_ms_assay,
                    ),
                    provenance={
                        "study_id": src_label,
                        "protein_id": matched_pid,
                        "gene_symbol": gene,
                        "enzyme": enz,
                        "negative_kind": None,
                        "measured_outcome": True,
                        "measurement_lineage": {
                            "namespace": "hitlist2109_bulk_4enzyme",
                            "measurement_id": pos_oid,
                        },
                    },
                )
            )
            for st_n, en_n, np_seq in chosen_negs:
                used_neg_peps.add(np_seq)
                n_neg += 1
                if "C" in np_seq:
                    neg_cys += 1
                nnf, ncf, nis_n, nis_c = _flanks(seq, st_n, en_n)
                neg_oid = f"bulk4e:{enz}:neg:{n_neg}"
                observations.append(
                    Observation(
                        observation_id=neg_oid,
                        source="hitlist2109_bulk_4enzyme",
                        endpoint="bulk_observation",
                        peptide=np_seq,
                        mhc=(),
                        value=0,
                        unit="binary",
                        qualifier="=",
                        split="train",
                        group_id=f"bulk4e:{matched_pid}",
                        context=Context(
                            source_n=nnf,
                            source_c=ncf,
                            n_terminus=nis_n,
                            c_terminus=nis_c,
                            enzyme=enz,
                            ms_assay=bulk_ms_assay,
                        ),
                        provenance={
                            "study_id": src_label,
                            "protein_id": matched_pid,
                            "gene_symbol": gene,
                            "enzyme": enz,
                            "negative_kind": "same_protein_undetected_digest",
                            "measured_outcome": False,
                            "measurement_lineage": {
                                "namespace": "hitlist2109_bulk_4enzyme",
                                "measurement_id": neg_oid,
                            },
                        },
                    )
                )

        counts_by_enz[enz] = {"pos": n_pos, "neg": n_neg}
        cys_rates[enz] = {
            "pos_cys_pct": round(100.0 * pos_cys / max(1, n_pos), 2),
            "neg_cys_pct": round(100.0 * neg_cys / max(1, n_neg), 2),
        }

    rng.shuffle(observations)
    out_p = Path(output_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_observations_parquet(out_p, observations, overwrite=True, label_policy="measured")
    receipt = {
        "schema": "presto.bulk_proteomics_4enzyme.v1",
        "output_parquet": str(out_p.resolve()),
        "sha256": file_sha256(out_p),
        "n_rows": len(observations),
        "counts_by_enzyme": counts_by_enz,
        "cys_rates_by_enzyme": cys_rates,
        "dropped_embargo": dropped_embargo,
        "dropped_unmapped": dropped_unmapped,
        "protected_index": prot_meta,
        "test_accessed": False,
        "seed": int(seed),
        "max_pos_per_enzyme": int(max_pos_per_enzyme),
        "cap_mode": (
            "uncapped" if int(max_pos_per_enzyme) <= 0 else f"capped:{int(max_pos_per_enzyme)}"
        ),
        "neg_per_pos": int(neg_per_pos),
    }
    receipt_p = out_p.with_suffix(".receipt.json")
    receipt_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4-enzyme Bulk Proteomics Parquet shard.")
    parser.add_argument("--hitlist-bundle-dir", required=True)
    parser.add_argument("--output-parquet", required=True)
    parser.add_argument("--embargo-dir", default=None)
    parser.add_argument("--panels-dir", default=None)
    parser.add_argument("--split-v2-dir", default=None)
    parser.add_argument(
        "--max-pos-per-enzyme",
        type=int,
        default=0,
        help="Optional per-enzyme positive cap (0 = uncapped, lossless default).",
    )
    parser.add_argument("--neg-per-pos", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    r = build_bulk_proteomics_4enzyme_shard(
        args.hitlist_bundle_dir,
        args.output_parquet,
        embargo_dir=args.embargo_dir,
        panels_dir=args.panels_dir,
        split_v2_dir=args.split_v2_dir,
        max_pos_per_enzyme=args.max_pos_per_enzyme,
        neg_per_pos=args.neg_per_pos,
        seed=args.seed,
    )
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
