"""Build leak-free Wave 9B orthogonal Q1 direct-cleavage & cross-species validation Parquets.

Produces two ZSTD Parquet shards + provenance receipts from local ``hitlist``:
  1. ``wave9b_q1_direct_cleavage_v1.parquet``:
     Non-MHC direct processing observations (strictly protein-disjoint 80/20 train/validation):
       - ``invitrospi_2023_proteasome`` (purified c20S/i20S/c26S/i26S proteasome digests)
       - ``zittlau_2025_intact_degradomics`` (intact-protein 20S/i20S degradomics)
       - ``merops_2022_endolysosomal_proteases`` (CTSS/CTSL/CTSB/CTSK/CTSV/LGMN cathepsins)
       - ``deeptap_2023_tap_classification`` (direct binary TAP transport binders/non-binders)
     For every cleavage positive, samples a length-matched negative from the EXACT SAME
     substrate protein (disjoint from all observed peptides of that substrate) so Q1 learns
     pure N-cut, C-cut, and internal survival cleavage physics with zero MHC confound.
  2. ``wave9b_cross_species_val_v1.parquet``:
     Held-out non-human vertebrate cross-species evaluation suite (1:19 length-matched
     proteome decoys, 100% disjoint from human/multi-species training MS peptides) covering:
       - Avian Class I (``Gallus gallus``, ``Gaga-BF2*021:01``)
       - Avian Class II (``Gallus gallus``, ``Gaga-BLB1*02:01;Gaga-BLB2*02:01``)
       - Canine Class I (``Canis lupus familiaris``, monoallelic ``DLA-88``)
       - Macaque Class I (``Macaca mulatta``, monoallelic ``Mamu-B*008:01``)

All training rows are screened against ``ClassSeparatedProtectedIndex`` (VAL + sealed TEST,
``test_accessed=False``). Never filters positives using ``excluded_ms_and_protected_il_keys``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Callable

import pyarrow.parquet as pq

from .corpus_builder import _load_protected
from .ectodomain import resolve_mhc
from .modular import Context, MHCInput, Observation
from .modular_sources import PARQUET_MHC_CATALOG_KEY, write_observations_parquet

_AA20_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


def _il_key(seq: str) -> str:
    return seq.strip().upper().replace("I", "L")


def _clean_aa(seq: Any, *, min_len: int = 5, max_len: int = 40) -> str | None:
    if not isinstance(seq, str):
        return None
    s = seq.strip().upper()
    if not (min_len <= len(s) <= max_len):
        return None
    if not _AA20_RE.match(s):
        return None
    return s


def _map_cleavage_enzyme(dataset_id: str, isoform: str) -> str:
    iso = (isoform or "").strip().lower()
    if dataset_id == "merops_2022_endolysosomal_proteases":
        if "ctss" in iso or "cathepsin_s" in iso:
            return "cathepsin_s"
        if "ctsb" in iso or "cathepsin_b" in iso:
            return "cathepsin_b"
        if "ctsd" in iso or "cathepsin_d" in iso:
            return "cathepsin_d"
        if "ctse" in iso or "cathepsin_e" in iso:
            return "cathepsin_e"
        if "ctsg" in iso or "cathepsin_g" in iso:
            return "cathepsin_g"
        if "ctsk" in iso or "cathepsin_k" in iso:
            return "cathepsin_k"
        if "ctsv" in iso or "cathepsin_v" in iso:
            return "cathepsin_v"
        if "lgmn" in iso or "legumain" in iso:
            return "legumain"
        return "cathepsin_l"
    if "i20s" in iso or "i26s" in iso or "immuno" in iso or "spleen" in iso:
        return "immunoproteasome_20s"
    return "proteasome_20s"


def _protein_split(key: str) -> str:
    digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return "validation" if (digest % 5 == 0) else "train"


def _load_protected_checker(
    embargo_dir: Path, panels_dir: Path, split_v2_dir: Path
) -> tuple[Callable[[str], bool], dict[str, Any]]:
    (prot_idx, prot_meta), _ = _load_protected(embargo_dir, panels_dir, split_v2_dir)

    def _is_prot(pep: str) -> bool:
        return bool(prot_idx.is_protected(pep, "I") or prot_idx.is_protected(pep, "II"))

    return _is_prot, prot_meta


def build_wave9b_q1_direct_cleavage(
    out_parquet: Path,
    *,
    is_protected: Callable[[str], bool],
    prot_meta: dict[str, Any],
    proteome_parquet: Path | None = None,
    flank_len: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build protein-disjoint Q1 direct-cleavage, endosomal cathepsin & TAP Parquet."""
    import hitlist

    rng = random.Random(seed)
    df = hitlist.load_processing_assays()

    cleave_datasets = (
        "invitrospi_2023_proteasome",
        "zittlau_2025_intact_degradomics",
    )
    # Group positive peptides by (dataset_id, enzyme, substrate_seq)
    grouped: dict[tuple[str, str, str], dict[str, tuple[str, str, bool, bool]]] = defaultdict(dict)
    stats: Counter[str] = Counter()

    sub_c = df[df["dataset_id"].isin(cleave_datasets)]
    for row in sub_c.itertuples(index=False):
        if str(getattr(row, "eligibility_status", "") or "") != "admitted":
            stats["skipped_ineligible"] += 1
            continue
        if bool(getattr(row, "is_spliced", False)):
            stats["skipped_spliced"] += 1
            continue
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        sub_seq = _clean_aa(getattr(row, "substrate_sequence", None), min_len=12, max_len=50000)
        if pep is None or sub_seq is None:
            stats["skipped_invalid_seq"] += 1
            continue
        pos = sub_seq.find(pep)
        if pos < 0:
            stats["skipped_unmapped_in_substrate"] += 1
            continue
        did = str(row.dataset_id)
        enz = _map_cleavage_enzyme(did, str(getattr(row, "enzyme_isoform", "") or ""))
        sn = sub_seq[max(0, pos - flank_len) : pos]
        sc = sub_seq[pos + len(pep) : min(len(sub_seq), pos + len(pep) + flank_len)]
        nt = pos == 0
        ct = (pos + len(pep)) == len(sub_seq)
        grouped[(did, enz, sub_seq)].setdefault(pep, (sn, sc, nt, ct))

    obs_list: list[Observation] = []
    by_ds_split: Counter[str] = Counter()

    for (did, enz, sub_seq), pep_map in sorted(grouped.items()):
        split = _protein_split(sub_seq)
        obs_il = {_il_key(p) for p in pep_map}
        sub_hash = hashlib.sha256(sub_seq.encode("utf-8")).hexdigest()[:10]

        for j, (pep, (sn, sc, nt, ct)) in enumerate(sorted(pep_map.items())):
            if split == "train" and is_protected(pep):
                stats["dropped_protected_train_pos"] += 1
                continue
            # Sample 1 length-matched negative from the EXACT same substrate protein
            lp = len(pep)
            max_st = len(sub_seq) - lp
            neg_tuple: tuple[str, str, str, bool, bool] | None = None
            if max_st >= 1:
                for _ in range(24):
                    st = rng.randint(0, max_st)
                    cand = sub_seq[st : st + lp]
                    if _il_key(cand) in obs_il:
                        continue
                    if split == "train" and is_protected(cand):
                        continue
                    c_sn = sub_seq[max(0, st - flank_len) : st]
                    c_sc = sub_seq[st + lp : min(len(sub_seq), st + lp + flank_len)]
                    neg_tuple = (cand, c_sn, c_sc, st == 0, (st + lp) == len(sub_seq))
                    break
            if neg_tuple is None:
                stats["skipped_no_same_substrate_neg"] += 1
                continue

            obs_list.append(
                Observation(
                    observation_id=f"w9q1:{did}:{enz}:{sub_hash}:pos:{j}",
                    endpoint="digest_observation",
                    source=did,
                    peptide=pep,
                    mhc=(),
                    context=Context(
                        source_n=sn,
                        source_c=sc,
                        n_terminus=nt,
                        c_terminus=ct,
                        enzyme=enz,
                        delivery="endogenous",
                    ),
                    split=split,
                    value=1.0,
                    unit="binary",
                    provenance={"substrate_hash": sub_hash, "enzyme": enz},
                )
            )
            n_pep, n_sn, n_sc, n_nt, n_ct = neg_tuple
            obs_list.append(
                Observation(
                    observation_id=f"w9q1:{did}:{enz}:{sub_hash}:neg:{j}",
                    endpoint="digest_observation",
                    source=did,
                    peptide=n_pep,
                    mhc=(),
                    context=Context(
                        source_n=n_sn,
                        source_c=n_sc,
                        n_terminus=n_nt,
                        c_terminus=n_ct,
                        enzyme=enz,
                        delivery="endogenous",
                    ),
                    split=split,
                    value=0.0,
                    unit="binary",
                    provenance={"substrate_hash": sub_hash, "enzyme": enz},
                )
            )
            by_ds_split[f"{did}__{enz}__{split}"] += 2

    # Add DeepTAP binary TAP transport rows (peptide-hash 80/20 split)
    sub_tap = df[df["dataset_id"] == "deeptap_2023_tap_classification"]
    seen_tap: set[str] = set()
    for j, row in enumerate(sub_tap.itertuples(index=False)):
        if str(getattr(row, "eligibility_status", "") or "") != "admitted":
            continue
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        if pep is None or _il_key(pep) in seen_tap:
            continue
        qv = getattr(row, "quant_value", None)
        if qv is None or float(qv) not in (0.0, 1.0):
            continue
        split = _protein_split(f"tap:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_tap"] += 1
            continue
        seen_tap.add(_il_key(pep))
        obs_list.append(
            Observation(
                observation_id=f"w9q1:deeptap:{j}",
                endpoint="proteasome_observation",
                source="deeptap_2023_tap_classification",
                peptide=pep,
                mhc=(),
                context=Context(enzyme="none", delivery="endogenous"),
                split=split,
                value=float(qv),
                unit="binary",
                provenance={"assay": "tap_transport_binary"},
            )
        )
        by_ds_split[f"deeptap_2023_tap_classification__{split}"] += 1

    # Add Peters 2003 quantitative human TAP binding rows (binary <=500 nM, disjoint from DeepTAP)
    sub_peters = df[df["dataset_id"] == "peters_2003_tap_affinity"]
    for j, row in enumerate(sub_peters.itertuples(index=False)):
        if str(getattr(row, "eligibility_status", "") or "") != "admitted":
            continue
        pep = _clean_aa(getattr(row, "peptide", None), min_len=5, max_len=40)
        if pep is None or _il_key(pep) in seen_tap:
            continue
        qv = getattr(row, "quant_value", None)
        if qv is None:
            continue
        qv_f = float(qv)
        if not (qv_f > 0.0):
            continue
        bin_y = 1.0 if qv_f <= 500.0 else 0.0
        split = _protein_split(f"tap:{_il_key(pep)}")
        if split == "train" and is_protected(pep):
            stats["dropped_protected_peters_tap"] += 1
            continue
        seen_tap.add(_il_key(pep))
        obs_list.append(
            Observation(
                observation_id=f"w9q1:peters_tap:{j}",
                endpoint="proteasome_observation",
                source="peters_2003_tap_affinity",
                peptide=pep,
                mhc=(),
                context=Context(enzyme="none", delivery="endogenous"),
                split=split,
                value=bin_y,
                unit="binary",
                provenance={"assay": "tap_ic50_le500nm", "ic50_nm": qv_f},
            )
        )
        by_ds_split[f"peters_2003_tap_affinity__{split}"] += 1

    # Add MEROPS 2022 endolysosomal protease cleavage sites (CTSS/CTSL/CTSB/LGMN/...) mapped to
    # full human Ensembl proteins via exact 8-mer P4..P4' cleavage windows (supervises z_endo!).
    if proteome_parquet is not None and proteome_parquet.is_file():
        sub_m = df[df["dataset_id"] == "merops_2022_endolysosomal_proteases"]
        merops_raw: list[tuple[str, str, str]] = []
        windows_needed: set[str] = set()
        for row in sub_m.itertuples(index=False):
            if str(getattr(row, "eligibility_status", "") or "") != "admitted":
                continue
            nf = _clean_aa(getattr(row, "n_flank_15", None), min_len=4, max_len=15)
            cf = _clean_aa(getattr(row, "c_flank_15", None), min_len=4, max_len=15)
            if nf is None or cf is None:
                stats["skipped_merops_short_window"] += 1
                continue
            win = nf[-4:] + cf[:4]
            iso = str(getattr(row, "enzyme_isoform", "") or "")
            enz = _map_cleavage_enzyme("merops_2022_endolysosomal_proteases", iso)
            merops_raw.append((enz, iso, win))
            windows_needed.add(win)

        if windows_needed:
            by_p = _load_proteome_seqs(proteome_parquet)
            _, human_seqs, _ = _pick_proteome(by_p, "Homo sapiens")
            win_to_site: dict[str, tuple[str, int]] = {}
            for seq in human_seqs:
                if len(seq) < 30:
                    continue
                for i in range(len(seq) - 7):
                    w8 = seq[i : i + 8]
                    if w8 in windows_needed and w8 not in win_to_site:
                        win_to_site[w8] = (seq, i + 4)  # scissile bond between P1 and P1'
                if len(win_to_site) == len(windows_needed):
                    break

            merops_grouped: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
            for enz, iso, win in merops_raw:
                hit = win_to_site.get(win)
                if hit is None:
                    stats["skipped_merops_unmapped"] += 1
                    continue
                seq, cut_pos = hit
                if cut_pos < 4 or cut_pos + 12 > len(seq):
                    stats["skipped_merops_edge"] += 1
                    continue
                merops_grouped[(enz, seq)].setdefault(cut_pos, iso)

            merops_pep_len = 12
            for (enz, sub_seq), cut_map in sorted(merops_grouped.items()):
                split = _protein_split(sub_seq)
                cut_positions = set(cut_map.keys())
                sub_hash = hashlib.sha256(sub_seq.encode("utf-8")).hexdigest()[:10]
                for j, (cut_pos, iso) in enumerate(sorted(cut_map.items())):
                    pep = sub_seq[cut_pos : cut_pos + merops_pep_len]
                    if split == "train" and is_protected(pep):
                        stats["dropped_protected_merops_pos"] += 1
                        continue
                    sn = sub_seq[max(0, cut_pos - flank_len) : cut_pos]
                    sc = sub_seq[
                        cut_pos + merops_pep_len : min(
                            len(sub_seq), cut_pos + merops_pep_len + flank_len
                        )
                    ]
                    neg_cut: int | None = None
                    lo_c = 4
                    hi_c = len(sub_seq) - merops_pep_len
                    if hi_c > lo_c:
                        for _ in range(24):
                            cand_pos = rng.randint(lo_c, hi_c)
                            if any(abs(cand_pos - cp) <= 3 for cp in cut_positions):
                                continue
                            cand_pep = sub_seq[cand_pos : cand_pos + merops_pep_len]
                            if split == "train" and is_protected(cand_pep):
                                continue
                            neg_cut = cand_pos
                            break
                    if neg_cut is None:
                        stats["skipped_merops_no_neg"] += 1
                        continue
                    n_pep = sub_seq[neg_cut : neg_cut + merops_pep_len]
                    n_sn = sub_seq[max(0, neg_cut - flank_len) : neg_cut]
                    n_sc = sub_seq[
                        neg_cut + merops_pep_len : min(
                            len(sub_seq), neg_cut + merops_pep_len + flank_len
                        )
                    ]
                    obs_list.append(
                        Observation(
                            observation_id=f"w9q1:merops:{enz}:{sub_hash}:pos:{j}",
                            endpoint="digest_observation",
                            source="merops_2022_endolysosomal_proteases",
                            peptide=pep,
                            mhc=(),
                            context=Context(
                                source_n=sn,
                                source_c=sc,
                                n_terminus=False,
                                c_terminus=(cut_pos + merops_pep_len) == len(sub_seq),
                                enzyme=enz,
                                delivery="endogenous",
                            ),
                            split=split,
                            value=1.0,
                            unit="binary",
                            provenance={
                                "substrate_hash": sub_hash,
                                "enzyme": enz,
                                "enzyme_isoform": iso,
                            },
                        )
                    )
                    obs_list.append(
                        Observation(
                            observation_id=f"w9q1:merops:{enz}:{sub_hash}:neg:{j}",
                            endpoint="digest_observation",
                            source="merops_2022_endolysosomal_proteases",
                            peptide=n_pep,
                            mhc=(),
                            context=Context(
                                source_n=n_sn,
                                source_c=n_sc,
                                n_terminus=False,
                                c_terminus=(neg_cut + merops_pep_len) == len(sub_seq),
                                enzyme=enz,
                                delivery="endogenous",
                            ),
                            split=split,
                            value=0.0,
                            unit="binary",
                            provenance={
                                "substrate_hash": sub_hash,
                                "enzyme": enz,
                                "enzyme_isoform": iso,
                            },
                        )
                    )
                    by_ds_split[f"merops_2022_endolysosomal_proteases__{enz}__{split}"] += 2

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        out_parquet.unlink()
    w_stats = write_observations_parquet(out_parquet, obs_list)
    receipt = {
        "output_parquet": str(out_parquet),
        "n_rows": len(obs_list),
        "by_dataset_enzyme_split": dict(sorted(by_ds_split.items())),
        "filter_stats": dict(sorted(stats.items())),
        "protected_index": prot_meta,
        "test_accessed": False,
        "parquet_write_stats": w_stats,
    }
    out_parquet.with_suffix(".receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def _load_train_ms_il_keys(corpus_dir: Path) -> set[str]:
    keys: set[str] = set()
    for fname in ("elution_ms_positives_cls1.parquet", "elution_ms_positives_cls2.parquet"):
        p = corpus_dir / fname
        if not p.is_file():
            continue
        tbl = pq.read_table(p, columns=["peptide", "split"])
        for pep, sp in zip(tbl["peptide"].to_pylist(), tbl["split"].to_pylist(), strict=True):
            if sp == "train" and pep:
                keys.add(_il_key(str(pep)))
    return keys


def _load_proteome_seqs(proteome_parquet: Path) -> dict[str, list[str]]:
    tbl = pq.read_table(proteome_parquet, columns=["proteome_id", "sequence"])
    by_p: dict[str, list[str]] = defaultdict(list)
    for pid, seq in zip(tbl["proteome_id"].to_pylist(), tbl["sequence"].to_pylist(), strict=True):
        if not seq:
            continue
        s = str(seq).strip().upper()
        if len(s) >= 25 and _AA20_RE.match(s):
            by_p[str(pid or "default").lower()].append(s)
    return by_p


def _pick_proteome(by_p: dict[str, list[str]], species: str) -> tuple[str, list[str], bool]:
    """Select the native species proteome when available (returns ``(id, seqs, matched)``)."""
    sp = species.lower()
    if "gallus" in sp or "chicken" in sp:
        tokens: tuple[str, ...] = ("gallus", "chicken", "up000000539")
    elif "bos" in sp or "taurus" in sp or "cattle" in sp or "bovine" in sp:
        tokens = ("bos", "taurus", "cattle", "bovine", "up000009136")
    elif "sus" in sp or "scrofa" in sp or "pig" in sp or "porcine" in sp:
        tokens = ("sus", "scrofa", "pig", "porcine", "up000008227")
    elif "canis" in sp or "dog" in sp:
        tokens = ("canis", "dog", "up000002254")
    elif "macaca" in sp or "macaque" in sp:
        tokens = ("macaca", "macaque", "up000006718")
    elif "mus" in sp or "mouse" in sp:
        tokens = ("mus", "mouse", "up000000589")
    elif "rattus" in sp or "rat" in sp:
        tokens = ("rattus", "rat", "up000002494")
    elif "sarcophilus" in sp or "devil" in sp:
        tokens = ("sarcophilus", "harrisii", "devil")
    elif "homo" in sp or "human" in sp:
        tokens = ("homo", "human", "up000005640")
    else:
        tokens = tuple(w for w in re.split(r"[^a-z0-9]+", sp) if len(w) >= 3)
    for k, seqs in sorted(by_p.items(), key=lambda kv: -len(kv[1])):
        if tokens and any(t in k for t in tokens) and len(seqs) >= 200:
            return k, seqs, True
    # Fallback to largest proteome (human) and flag matched=False explicitly (#216)
    fb_k, fb_seqs = max(by_p.items(), key=lambda kv: len(kv[1]))
    return fb_k, fb_seqs, False


def _count_train_mhc_groove_overlaps(
    corpus_dir: Path,
    target_grooves: set[tuple[str, str]],
) -> dict[tuple[str, str], dict[str, int]]:
    """Count exact ``(groove1, groove2)`` training-row overlaps across corpus shards (#216)."""
    overlaps: dict[tuple[str, str], dict[str, int]] = {g: {} for g in target_grooves}
    if not target_grooves:
        return overlaps
    shards = (
        "elution_ms_positives_cls1.parquet",
        "elution_ms_positives_cls2.parquet",
        "binding_and_stability_cls1.parquet",
        "binding_and_stability_cls2.parquet",
        "tcell_and_tcr_cls1.parquet",
        "tcell_and_tcr_cls2.parquet",
    )
    for fname in shards:
        p = corpus_dir / fname
        if not p.is_file():
            continue
        pf = pq.ParquetFile(p)
        meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
        if PARQUET_MHC_CATALOG_KEY not in meta:
            continue
        mhc_cat = json.loads(meta[PARQUET_MHC_CATALOG_KEY].decode("utf-8")).get("mhc") or []
        idx_to_g: dict[int, tuple[str, str]] = {}
        for idx, entry in enumerate(mhc_cat):
            g_pair = (str(entry.get("groove1") or ""), str(entry.get("groove2") or ""))
            if g_pair in target_grooves:
                idx_to_g[idx] = g_pair
        if not idx_to_g:
            continue
        shard_counts: Counter[tuple[str, str]] = Counter()
        for batch in pf.iter_batches(batch_size=65536, columns=["split", "row_json"]):
            splits = batch["split"].to_pylist()
            raws = batch["row_json"].to_pylist()
            for sp, raw_s in zip(splits, raws, strict=True):
                if sp != "train" or not raw_s:
                    continue
                row_d = json.loads(raw_s)
                mhc_ids = row_d.get("mhc_ids") or ()
                matched_in_row = {idx_to_g[mid] for mid in mhc_ids if mid in idx_to_g}
                for g_pair in matched_in_row:
                    shard_counts[g_pair] += 1
        for g_pair, cnt in shard_counts.items():
            if cnt > 0:
                overlaps[g_pair][fname] = int(cnt)
    return overlaps


def build_wave9b_cross_species_val(
    out_parquet: Path,
    *,
    corpus_dir: Path,
    proteome_parquet: Path,
    is_protected: Callable[[str], bool],
    max_pos_per_cohort: int = 200,
    decoys_per_pos: int = 19,
    flank_len: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly unseen-peptide held-out non-human vertebrate validation suite."""
    import hitlist

    rng = random.Random(seed)
    train_il = _load_train_ms_il_keys(corpus_dir)
    by_p = _load_proteome_seqs(proteome_parquet)

    df_proc = hitlist.load_processing_assays()
    cohort_rows: dict[str, tuple[str, tuple[MHCInput, ...], list[tuple[str, str, str]]]] = {}

    # 1. Avian Class I (Gallus gallus, Gaga-BF2*021:01) from Harrison 2026
    bf2_mhc = (resolve_mhc("Gaga-BF2*021:01", species="Gallus gallus", require_4domain=True),)
    bf2_peps: list[tuple[str, str, str]] = []
    sub_bf2 = df_proc[df_proc["dataset_id"] == "harrison_2026_chicken_bf2_2101"]
    for row in sub_bf2.itertuples(index=False):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=7, max_len=20)
        if pep:
            sn = _clean_aa(getattr(row, "n_flank_15", None), min_len=1, max_len=25) or ""
            sc = _clean_aa(getattr(row, "c_flank_15", None), min_len=1, max_len=25) or ""
            bf2_peps.append((pep, sn, sc))
    cohort_rows["chicken_clsI_BF2_021_01"] = ("Gallus gallus", bf2_mhc, bf2_peps)

    # 2. Avian Class II (Gallus gallus, Gaga-BLB1*02:01 + Gaga-BLB2*02:01) from Halabi 2021
    blb_mhc = (
        resolve_mhc("Gaga-BLB1*02:01", species="Gallus gallus", require_4domain=True),
        resolve_mhc("Gaga-BLB2*02:01", species="Gallus gallus", require_4domain=True),
    )
    blb_peps: list[tuple[str, str, str]] = []
    sub_blb = df_proc[df_proc["dataset_id"] == "halabi_2021_chicken_blb2"]
    for row in sub_blb.itertuples(index=False):
        pep = _clean_aa(getattr(row, "peptide", None), min_len=9, max_len=30)
        if pep:
            sn = _clean_aa(getattr(row, "n_flank_15", None), min_len=1, max_len=25) or ""
            sc = _clean_aa(getattr(row, "c_flank_15", None), min_len=1, max_len=25) or ""
            blb_peps.append((pep, sn, sc))
    cohort_rows["chicken_clsII_BLB_02_01"] = ("Gallus gallus", blb_mhc, blb_peps)

    # 3. Unseen non-human mammalian cohorts from hitlist MS (Cattle BoLA, Pig SLA, Dog DLA, Macaque)
    for sp_name, tag_prefix in (
        ("Bos taurus", "cattle_clsI"),
        ("Sus scrofa", "pig_clsI"),
        ("Canis lupus familiaris", "dog_clsI"),
        ("Macaca mulatta", "macaque_clsI"),
    ):
        try:
            df_ms = hitlist.load_ms_dataset(mhc_class="I", species=sp_name, with_flanks=True)
        except Exception:  # noqa: BLE001
            continue
        if df_ms is None or len(df_ms) == 0:
            continue
        by_bag: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for row in df_ms.itertuples(index=False):
            pep = _clean_aa(getattr(row, "peptide", None), min_len=8, max_len=25)
            al_set = str(getattr(row, "mhc_allele_set", "") or "").strip()
            if not pep or not al_set:
                continue
            ik = _il_key(pep)
            if ik in train_il or is_protected(pep):
                continue
            sn = _clean_aa(getattr(row, "n_flank", None), min_len=1, max_len=25) or ""
            sc = _clean_aa(getattr(row, "c_flank", None), min_len=1, max_len=25) or ""
            by_bag[al_set].append((pep, sn, sc))
        for al_bag_s, plist in sorted(by_bag.items(), key=lambda kv: -len(kv[1]))[:2]:
            if len(plist) < 20:
                continue
            mhc_list: list[MHCInput] = []
            for al_tok in re.split(r"[;,]+", al_bag_s):
                al_tok = al_tok.strip()
                if not al_tok:
                    continue
                try:
                    mhc_list.append(resolve_mhc(al_tok, species=sp_name, require_4domain=True))
                except Exception:  # noqa: BLE001
                    continue
            if not mhc_list:
                continue
            first_tok = re.split(r"[;,]+", al_bag_s)[0].strip()
            safe_al = re.sub(r"[^A-Za-z0-9]+", "_", first_tok).strip("_")
            bag_tag = f"{tag_prefix}_{safe_al}" + (
                f"_bag{len(mhc_list)}" if len(mhc_list) > 1 else ""
            )
            cohort_rows[bag_tag] = (sp_name, tuple(mhc_list), plist)

    target_grooves = {
        (m.groove1, m.groove2) for (_, mhc_bag, _) in cohort_rows.values() for m in mhc_bag
    }
    groove_overlaps = _count_train_mhc_groove_overlaps(corpus_dir, target_grooves)

    obs_list: list[Observation] = []
    cohort_stats: dict[str, dict[str, Any]] = {}

    for cohort_name, (species, mhc_bag, raw_peps) in cohort_rows.items():
        # Keep strictly unseen peptides (zero overlap with training MS or protected TEST/VAL!)
        uniq_pos: dict[str, tuple[str, str, str]] = {}
        all_pos_il: set[str] = set()
        for pep, sn, sc in raw_peps:
            ik = _il_key(pep)
            all_pos_il.add(ik)
            if ik in train_il or is_protected(pep):
                continue
            uniq_pos.setdefault(ik, (pep, sn, sc))
        pos_items = list(uniq_pos.values())
        rng.shuffle(pos_items)
        pos_items = pos_items[:max_pos_per_cohort]
        if len(pos_items) < 20:
            continue

        prot_id, prot_pool, prot_matched = _pick_proteome(by_p, species)
        per_shard_ov: Counter[str] = Counter()
        for m in mhc_bag:
            for sh_name, cnt in groove_overlaps.get((m.groove1, m.groove2), {}).items():
                per_shard_ov[sh_name] += cnt
        tot_mhc_overlap = int(sum(per_shard_ov.values()))
        holdout_type = (
            "unseen_mhc_and_peptide" if tot_mhc_overlap == 0 else "unseen_peptide_known_mhc"
        )
        base_prov: dict[str, Any] = {
            "cohort": cohort_name,
            "species": species,
            "decoy_proteome_id": prot_id,
            "decoy_proteome_matched_species": prot_matched,
            "holdout_type": holdout_type,
            "train_mhc_groove_overlap_rows": tot_mhc_overlap,
        }
        n_pos = len(pos_items)
        n_dec = 0
        for j, (pep, sn, sc) in enumerate(pos_items):
            obs_list.append(
                Observation(
                    observation_id=f"w9sp:{cohort_name}:pos:{j}",
                    endpoint="elution_observation",
                    source=f"cross_species_val:{cohort_name}",
                    peptide=pep,
                    mhc=mhc_bag,
                    context=Context(
                        source_n=sn or None,
                        source_c=sc or None,
                        delivery="endogenous",
                    ),
                    split="validation",
                    value=1.0,
                    unit="binary",
                    provenance=dict(base_prov),
                )
            )
            lp = len(pep)
            made = 0
            tries = 0
            while made < decoys_per_pos and tries < decoys_per_pos * 10:
                tries += 1
                seq = prot_pool[rng.randrange(len(prot_pool))]
                if len(seq) < lp:
                    continue
                st = rng.randint(0, len(seq) - lp)
                d_pep = seq[st : st + lp]
                d_ik = _il_key(d_pep)
                if d_ik in all_pos_il or d_ik in train_il or is_protected(d_pep):
                    continue
                d_sn = seq[max(0, st - flank_len) : st]
                d_sc = seq[st + lp : min(len(seq), st + lp + flank_len)]
                obs_list.append(
                    Observation(
                        observation_id=f"w9sp:{cohort_name}:neg:{j}:{made}",
                        endpoint="elution_observation",
                        source=f"cross_species_val:{cohort_name}",
                        peptide=d_pep,
                        mhc=mhc_bag,
                        context=Context(
                            source_n=d_sn or None,
                            source_c=d_sc or None,
                            n_terminus=(st == 0),
                            c_terminus=((st + lp) == len(seq)),
                            delivery="endogenous",
                        ),
                        split="validation",
                        value=0.0,
                        unit="binary",
                        provenance=dict(base_prov),
                    )
                )
                made += 1
                n_dec += 1
        cohort_stats[cohort_name] = {
            "species": species,
            "decoy_proteome_id": prot_id,
            "decoy_proteome_matched_species": prot_matched,
            "holdout_type": holdout_type,
            "train_mhc_groove_overlap_rows": tot_mhc_overlap,
            "train_mhc_groove_overlap_by_shard": dict(sorted(per_shard_ov.items())),
            "n_raw": len(raw_peps),
            "n_unseen_pos": n_pos,
            "n_decoys": n_dec,
        }

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    if out_parquet.exists():
        out_parquet.unlink()
    w_stats = write_observations_parquet(out_parquet, obs_list)
    receipt = {
        "output_parquet": str(out_parquet),
        "n_rows": len(obs_list),
        "cohorts": cohort_stats,
        "train_ms_il_keys_excluded": len(train_il),
        "test_accessed": False,
        "parquet_write_stats": w_stats,
    }
    out_parquet.with_suffix(".receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/2026-12-12_wave9b-q1-cleavage-and-species"),
    )
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("artifacts/2026-12-06_full-hitlist281-maxdata-parquet"),
    )
    ap.add_argument(
        "--embargo-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--panels-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--split-v2-dir",
        type=Path,
        default=Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--species-only", action="store_true")
    ap.add_argument("--q1-only", action="store_true")
    ap.add_argument("--q1-out-name", default="wave9c_q1_direct_cleavage_v2.parquet")
    ap.add_argument("--species-out-name", default="wave9b_cross_species_val_v2.parquet")
    args = ap.parse_args()

    is_prot, prot_meta = _load_protected_checker(
        args.embargo_dir, args.panels_dir, args.split_v2_dir
    )
    out_summary: dict[str, Any] = {}
    if not args.species_only:
        out_summary["q1_direct_cleavage"] = build_wave9b_q1_direct_cleavage(
            args.out_dir / args.q1_out_name,
            is_protected=is_prot,
            prot_meta=prot_meta,
            proteome_parquet=args.corpus_dir / "host_protein_sequences.parquet",
            seed=args.seed,
        )
    if not args.q1_only:
        out_summary["cross_species_val"] = build_wave9b_cross_species_val(
            args.out_dir / args.species_out_name,
            corpus_dir=args.corpus_dir,
            proteome_parquet=args.corpus_dir / "host_protein_sequences.parquet",
            is_protected=is_prot,
            seed=args.seed,
        )
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
