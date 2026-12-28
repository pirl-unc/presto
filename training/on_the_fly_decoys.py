"""On-the-fly uniform-length & same-protein elution decoy sampler for positive-only Parquet corpora.

Avoids materializing tens of millions of static negative rows on disk. For every sampled real MS
positive (`elution_observation` or `elution_processing_observation`, `value == 1.0`), generates
fresh proteome & same-protein decoys in memory at batch time:

  - Class I uniform-length proteome decoys: 8..15-mers (matches NetMHCpan / MHCflurry Bayes prior)
  - Class II uniform-length proteome decoys: 11..30-mers (11-mer through max Class II ligand length)
  - Same-protein disjoint decoys when `source_protein` / `protein_id` is in the proteome table

Every decoy strictly excludes all observed MS positive I/L-isobaric keys and all protected
VAL / sealed-TEST peptides & 8-mers, carries real 15-aa proteome N/C flanks & terminal flags, and
inherits the parent positive's exact MHC bag, cell_type, cytokines, interventions, TPM components,
and `#1037` `ms_assay` protocol metadata.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
import gzip
import itertools
import math
from pathlib import Path
import random
import threading
from typing import Any, Mapping, Sequence

from ..data.modular import Context, Observation
from ..data.multi_prior_negatives import (
    CLASS_I_LONG_LENGTHS,
    CLASS_I_UNIFORM_LENGTHS,
    CLASS_II_UNIFORM_LENGTHS,
)

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def _il_key(seq: str) -> str:
    return seq.replace("I", "L")


def _clean_protein(seq: str) -> str:
    s = seq.strip().upper()
    if len(s) < 16:
        return ""
    if not _AA20.issuperset(s):
        # Keep only canonical 20-AA stretches if occasional X/U/B appears
        return ""
    return s


def _load_excluded_keys(path: str | Path | None) -> tuple[frozenset[str], frozenset[str]]:
    """Load exact `il_key` and optional protected 8-mer sets from txt/gz/parquet."""
    if not path:
        return frozenset(), frozenset()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"excluded_il_keys_path not found: {p}")
    il_keys: set[str] = set()
    kmers8: set[str] = set()
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(p)
        if "il_key" in tbl.column_names:
            for v in tbl.column("il_key").to_pylist():
                if v:
                    il_keys.add(str(v))
        if "kmer8" in tbl.column_names:
            for v in tbl.column("kmer8").to_pylist():
                if v:
                    kmers8.add(str(v))
    elif p.name.endswith(".gz"):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                tok = line.strip()
                if not tok:
                    continue
                if tok.startswith("8:"):
                    kmers8.add(tok[2:])
                else:
                    il_keys.add(tok)
    else:
        for line in p.read_text(encoding="utf-8").splitlines():
            tok = line.strip()
            if not tok:
                continue
            if tok.startswith("8:"):
                kmers8.add(tok[2:])
            else:
                il_keys.add(tok)
    return frozenset(il_keys), frozenset(kmers8)


def _load_proteome_parquet(
    path: str | Path,
    *,
    default_proteome_substr: str = "human",
) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]], str]:
    """Load proteome Parquet (legacy ``host_protein_sequences`` OR Hitlist v2 ``proteins.parquet``).

    Supports both:
      - Legacy/v1 schema: ``["proteome_id", "protein_id", "sequence"]``
      - Hitlist v2 ``proteins.parquet``: ``["protein_id", "species", "sequence"]`` plus optional
        ``is_default_background`` (retains ALL valid ``protein_id -> sequence`` mappings in
        ``by_pid`` for same-protein decoys while building species-scoped ``by_proteome``
        background pools from ``is_default_background == True`` when present).
    """
    import pyarrow.parquet as pq

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"proteome_parquet not found: {p}")
    avail = set(pq.ParquetFile(p).schema_arrow.names)
    has_proteome_id = "proteome_id" in avail
    has_species = "species" in avail
    if "protein_id" not in avail or "sequence" not in avail or not (has_proteome_id or has_species):
        raise ValueError(
            f"Unsupported proteome parquet schema at {p}: expected ('protein_id', 'sequence') "
            f"plus 'proteome_id' or 'species', got {sorted(avail)}"
        )
    group_col = "proteome_id" if has_proteome_id else "species"
    read_cols = [group_col, "protein_id", "sequence"]
    has_bg_flag = (not has_proteome_id) and ("is_default_background" in avail)
    if has_bg_flag:
        read_cols.append("is_default_background")
    tbl = pq.read_table(p, columns=read_cols)
    pids_col = tbl.column("protein_id").to_pylist()
    prots_col = tbl.column(group_col).to_pylist()
    seqs_col = tbl.column("sequence").to_pylist()
    bg_col = tbl.column("is_default_background").to_pylist() if has_bg_flag else None

    by_pid: dict[str, str] = {}
    by_proteome: dict[str, list[tuple[str, str]]] = {}
    by_proteome_all: dict[str, list[tuple[str, str]]] = {}
    for idx, (prot_id, pid, seq) in enumerate(zip(prots_col, pids_col, seqs_col, strict=True)):
        if pid is None or not seq:
            continue
        pid_s = str(pid).strip()
        if not pid_s:
            continue
        clean = _clean_protein(str(seq))
        if not clean:
            continue
        prot_raw = str(prot_id or "default").strip() or "default"
        prot_s = prot_raw if has_proteome_id else prot_raw.lower()
        by_pid[pid_s] = clean
        # Also index version-stripped Ensembl/UniProt prefix for fast lookup
        if "." in pid_s:
            by_pid.setdefault(pid_s.split(".", 1)[0], clean)
        by_proteome_all.setdefault(prot_s, []).append((pid_s, clean))
        if bg_col is None or bool(bg_col[idx]):
            by_proteome.setdefault(prot_s, []).append((pid_s, clean))

    if not by_proteome:
        by_proteome = by_proteome_all
    if not by_proteome:
        raise ValueError(f"no valid canonical proteins loaded from {p}")

    # Pick human proteome as default when present, else largest proteome
    default_key = max(by_proteome, key=lambda k: len(by_proteome[k]))
    for k in sorted(by_proteome, key=lambda kk: -len(by_proteome[kk])):
        kl = k.lower()
        if default_proteome_substr in kl or "hsap" in kl or "homo" in kl or "up000005640" in kl:
            default_key = k
            break
    return by_pid, by_proteome, default_key


def derive_empirical_elution_lengths(
    index: Any,
    *,
    min_count: int = 5,
    min_len_floor: int = 5,
    max_len_ceil: int = 60,
    fallback_c1: Sequence[int] = CLASS_I_UNIFORM_LENGTHS,
    fallback_c2: Sequence[int] = CLASS_II_UNIFORM_LENGTHS,
) -> tuple[tuple[int, ...], tuple[int, ...], dict[str, dict[int, int]]]:
    """Derive contiguous Class I & II OTF decoy length ranges directly from TRAIN MS positives.

    Scans Parquet metadata columns directly when available (<0.2s on 5M+ rows), falling back
    to row iteration for JSONL or in-memory test indices. Keeps every length with at least
    ``min_count`` observed TRAIN positives (within ``[min_len_floor, max_len_ceil]``) and
    returns ``(class1_lengths, class2_lengths, counts_by_class)``.
    """
    counts: dict[str, Counter[int]] = {"I": Counter(), "II": Counter()}
    min_c = max(1, int(min_count))

    parquet_paths: list[Path] = []
    pq_map = getattr(index, "_parquet_rows", None)
    if pq_map:
        parquet_paths = [Path(p) for p in pq_map.keys() if Path(p).is_file()]

    used_parquet = False
    if parquet_paths:
        try:
            import pyarrow as pa
            import pyarrow.compute as _pc
            import pyarrow.parquet as pq

            pc: Any = _pc

            for p in parquet_paths:
                schema_names = set(pq.read_schema(p).names)
                if not {"split", "endpoint", "mhc_class", "peptide_len", "value"} <= schema_names:
                    used_parquet = False
                    counts = {"I": Counter(), "II": Counter()}
                    break
                tbl = pq.read_table(
                    p, columns=["split", "endpoint", "mhc_class", "peptide_len", "value"]
                )
                ep_set = pa.array(
                    ["elution_observation", "elution_processing_observation"],
                    type=tbl["endpoint"].type,
                )
                mask = pc.and_(
                    pc.equal(tbl["split"], "train"),
                    pc.and_(
                        pc.is_in(tbl["endpoint"], value_set=ep_set),
                        pc.greater_equal(tbl["value"], 0.5),
                    ),
                )
                sub = tbl.filter(mask)
                if len(sub) > 0:
                    cls_col = sub["mhc_class"].to_pylist()
                    len_col = sub["peptide_len"].to_pylist()
                    for cls_v, plen in zip(cls_col, len_col):
                        if cls_v in ("I", "II") and plen is not None:
                            l_int = int(plen)
                            if min_len_floor <= l_int <= max_len_ceil:
                                counts[cls_v][l_int] += 1
                used_parquet = True
        except Exception:  # noqa: BLE001
            used_parquet = False
            counts = {"I": Counter(), "II": Counter()}

    if not used_parquet:
        meta_fn = getattr(index, "metadata_unchecked", None) or getattr(index, "metadata", None)
        for i in range(len(index)):
            if meta_fn is not None:
                m = meta_fn(i)
                if m.split != "train" or m.endpoint not in (
                    "elution_observation",
                    "elution_processing_observation",
                ):
                    continue
            row = index[i]
            if row.split != "train" or row.endpoint not in (
                "elution_observation",
                "elution_processing_observation",
            ):
                continue
            if row.value is None or float(row.value) < 0.5:
                continue
            plen = len(getattr(row, "peptide", "") or "")
            if not (min_len_floor <= plen <= max_len_ceil):
                continue
            classes = {mhc.class_override or mhc.mhc_class for mhc in getattr(row, "mhc", ())}
            if not classes:
                p_cls = (getattr(row, "provenance", None) or {}).get("processing_mhc_class")
                if p_cls in ("I", "II"):
                    classes = {p_cls}
            if len(classes) == 1:
                cls_v = next(iter(classes))
                if cls_v in ("I", "II"):
                    counts[cls_v][plen] += 1

    def _span(cls_k: str, fallback: Sequence[int]) -> tuple[int, ...]:
        kept = sorted(length for length, n in counts[cls_k].items() if n >= min_c)
        if not kept:
            return tuple(int(x) for x in fallback)
        return tuple(range(kept[0], kept[-1] + 1))

    c1_lens = _span("I", fallback_c1)
    c2_lens = _span("II", fallback_c2)
    return c1_lens, c2_lens, {k: dict(sorted(v.items())) for k, v in counts.items()}


def derive_unified_elution_lengths(
    index: Any,
    *,
    min_count: int = 5,
    min_len_floor: int = 5,
    max_len_ceil: int = 42,
    pad_below_min: int = 2,
    fallback: Sequence[int] = tuple(range(5, 43)),
) -> tuple[tuple[int, ...], dict[str, dict[int, int]]]:
    """Derive ONE shared class-agnostic OTF decoy length range across all MHC classes.

    Extends `pad_below_min` residues below the shortest observed positive (clamped at
    `min_len_floor=5`) so both Class I (<7) and Class II (<11) lower cliffs AND Class I
    upper cliffs emerge purely from data without per-class length splitting.
    """
    emp_c1, emp_c2, counts = derive_empirical_elution_lengths(
        index,
        min_count=min_count,
        min_len_floor=min_len_floor,
        max_len_ceil=max_len_ceil,
    )
    obs_all = [
        int(k) for cls_c in counts.values() for k, v in cls_c.items() if v >= max(1, int(min_count))
    ]
    if not obs_all:
        obs_all = list(emp_c1) + list(emp_c2)
    if not obs_all:
        return tuple(int(x) for x in fallback), counts
    lo = max(int(min_len_floor), min(obs_all) - max(0, int(pad_below_min)))
    hi = min(int(max_len_ceil), max(obs_all))
    if lo > hi:
        return tuple(int(x) for x in fallback), counts
    return tuple(range(lo, hi + 1)), counts


class OnTheFlyElutionDecoySampler:
    """Fast in-memory on-the-fly decoy generator for positive-only MS elution training batches."""

    def __init__(
        self,
        *,
        proteome_parquet: str | Path | None = None,
        proteins_by_id: Mapping[str, str] | None = None,
        excluded_il_keys_path: str | Path | None = None,
        excluded_il_keys: Sequence[str] | frozenset[str] = (),
        excluded_kmers8: Sequence[str] | frozenset[str] = (),
        k_uniform: int = 4,
        k_same_protein: int = 2,
        class1_lengths: Sequence[int] = CLASS_I_UNIFORM_LENGTHS,
        class1_long_lengths: Sequence[int] = CLASS_I_LONG_LENGTHS,
        class1_long_fraction: float = 0.0,
        class1_parent_length_fraction: float = 0.0,
        class2_lengths: Sequence[int] = CLASS_II_UNIFORM_LENGTHS,
        class2_core_lengths: Sequence[int] = tuple(range(13, 20)),
        class2_core_fraction: float = 0.0,
        class2_parent_length_fraction: float = 0.0,
        unified_lengths: Sequence[int] | None = None,
        unified_parent_length_fraction: float = 0.0,
        hard_pool_size: int = 0,
        k_hard: int = 0,
        k_uniform_final: int | None = None,
        k_hard_final: int | None = None,
        k_hard_cls2_max: int | None = None,
        curriculum_start_frac: float = 0.40,
        hard_negative_weight: float = 1.0,
        decoy_loss_weight: float = 1.0,
        decoy_weight_schedule: str = "constant",
        decoy_min_weight: float = 0.25,
        flank_len: int = 15,
        mirror_parent_flank_missingness: bool = True,
        matched_flank_dropout_p: float = 0.0,
        source_expression_index: Any | None = None,
        matched_expression_dropout_p: float = 0.50,
        apply_to_all_elution_positives: bool = False,
        target_sources: Sequence[str] = (),
    ) -> None:
        if k_uniform < 0 or k_same_protein < 0 or (k_uniform + k_same_protein + k_hard) <= 0:
            raise ValueError("k_uniform, k_same_protein, and k_hard must be >= 0 with positive sum")
        if hard_pool_size < 0 or k_hard < 0:
            raise ValueError("hard_pool_size and k_hard must be >= 0")
        if k_uniform_final is not None and int(k_uniform_final) < 0:
            raise ValueError("k_uniform_final must be >= 0")
        if k_hard_final is not None and int(k_hard_final) < 0:
            raise ValueError("k_hard_final must be >= 0")
        if not (0.0 <= float(curriculum_start_frac) < 1.0):
            raise ValueError("curriculum_start_frac must be in [0, 1)")
        max_k_hard = max(int(k_hard), int(k_hard_final) if k_hard_final is not None else 0)
        if max_k_hard > 0 and hard_pool_size < max_k_hard:
            raise ValueError("hard_pool_size must be >= max(k_hard, k_hard_final)")
        if float(hard_negative_weight) <= 0.0:
            raise ValueError("hard_negative_weight must be positive")
        if float(decoy_loss_weight) <= 0.0:
            raise ValueError("decoy_loss_weight must be positive")
        if decoy_weight_schedule not in ("constant", "cosine_decay"):
            raise ValueError("decoy_weight_schedule must be 'constant' or 'cosine_decay'")
        if float(decoy_min_weight) < 0.0 or float(decoy_min_weight) > float(decoy_loss_weight):
            raise ValueError("decoy_min_weight must be in [0, decoy_loss_weight]")
        c1_long_f = float(class1_long_fraction)
        c1_parent_f = float(class1_parent_length_fraction)
        if not (0.0 <= c1_long_f <= 1.0) or not (0.0 <= c1_parent_f <= 1.0):
            raise ValueError(
                "class1_long_fraction and class1_parent_length_fraction must be in [0, 1]"
            )
        if c1_long_f + c1_parent_f > 1.0 + 1e-9:
            raise ValueError("class1_long_fraction + class1_parent_length_fraction must be <= 1.0")
        c2_core_f = float(class2_core_fraction)
        c2_parent_f = float(class2_parent_length_fraction)
        if not (0.0 <= c2_core_f <= 1.0) or not (0.0 <= c2_parent_f <= 1.0):
            raise ValueError(
                "class2_core_fraction and class2_parent_length_fraction must be in [0, 1]"
            )
        if c2_core_f + c2_parent_f > 1.0 + 1e-9:
            raise ValueError("class2_core_fraction + class2_parent_length_fraction must be <= 1.0")
        self.k_uniform = int(k_uniform)
        self.k_same_protein = int(k_same_protein)
        self.hard_pool_size = int(hard_pool_size)
        self.k_hard = int(k_hard)
        self.k_uniform_final = int(k_uniform_final) if k_uniform_final is not None else None
        self.k_hard_final = int(k_hard_final) if k_hard_final is not None else None
        self.k_hard_cls2_max = int(k_hard_cls2_max) if k_hard_cls2_max is not None else None
        self.curriculum_start_frac = float(curriculum_start_frac)
        self.hard_negative_weight = float(hard_negative_weight)
        self.decoy_loss_weight = float(decoy_loss_weight)
        self.decoy_weight_schedule = str(decoy_weight_schedule)
        self.decoy_min_weight = float(decoy_min_weight)
        self.class1_lengths = tuple(int(x) for x in class1_lengths)
        self.class1_long_lengths = tuple(int(x) for x in class1_long_lengths)
        if c1_long_f > 0.0 and not self.class1_long_lengths:
            raise ValueError("class1_long_lengths must be non-empty when class1_long_fraction > 0")
        self.class1_long_fraction = c1_long_f
        self.class1_parent_length_fraction = c1_parent_f
        self.class2_lengths = tuple(int(x) for x in class2_lengths)
        self.class2_core_lengths = tuple(int(x) for x in class2_core_lengths)
        if c2_core_f > 0.0 and not self.class2_core_lengths:
            raise ValueError("class2_core_lengths must be non-empty when class2_core_fraction > 0")
        self.class2_core_fraction = c2_core_f
        self.class2_parent_length_fraction = c2_parent_f
        u_parent_f = float(unified_parent_length_fraction)
        if not (0.0 <= u_parent_f <= 1.0):
            raise ValueError("unified_parent_length_fraction must be in [0, 1]")
        self.unified_lengths = (
            tuple(int(x) for x in unified_lengths) if unified_lengths is not None else None
        )
        if self.unified_lengths is not None and not self.unified_lengths:
            raise ValueError("unified_lengths must be non-empty when provided")
        self.unified_parent_length_fraction = u_parent_f
        self.flank_len = int(flank_len)
        self.mirror_parent_flank_missingness = bool(mirror_parent_flank_missingness)
        m_fd = float(matched_flank_dropout_p)
        if not (0.0 <= m_fd <= 1.0):
            raise ValueError("matched_flank_dropout_p must be in [0, 1]")
        self.matched_flank_dropout_p = m_fd
        m_ed = float(matched_expression_dropout_p)
        if not (0.0 <= m_ed <= 1.0):
            raise ValueError("matched_expression_dropout_p must be in [0, 1]")
        self.source_expression_index = source_expression_index
        self.matched_expression_dropout_p = m_ed
        self.apply_to_all_elution_positives = bool(apply_to_all_elution_positives)
        self.target_sources = frozenset(str(s) for s in target_sources)

        if proteome_parquet is not None:
            self.by_pid, self.by_proteome, self.default_proteome = _load_proteome_parquet(
                proteome_parquet
            )
        elif proteins_by_id is not None:
            clean_map = {str(k): _clean_protein(str(v)) for k, v in proteins_by_id.items()}
            self.by_pid = {k: v for k, v in clean_map.items() if v}
            if not self.by_pid:
                raise ValueError("proteins_by_id contains no valid canonical sequences")
            self.default_proteome = "default"
            self.by_proteome = {"default": list(self.by_pid.items())}
        else:
            raise ValueError("either proteome_parquet or proteins_by_id must be provided")

        file_il, file_k8 = _load_excluded_keys(excluded_il_keys_path)
        self.excluded_il_keys = frozenset(file_il | set(excluded_il_keys))
        self.excluded_kmers8 = frozenset(file_k8 | set(excluded_kmers8))
        self.counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()
        self._decoy_seq_iter = itertools.count(1)
        self._hard_cache: OrderedDict[
            tuple[str, tuple[tuple[str, str], ...]],
            deque[tuple[str, str, str, bool, bool, str]],
        ] = OrderedDict()
        self._hard_cache_max_bags = 2048
        self._hard_cache_per_bag = 64

    def _is_forbidden(self, peptide: str) -> bool:
        if _il_key(peptide) in self.excluded_il_keys:
            return True
        if self.excluded_kmers8 and len(peptide) >= 8:
            for i in range(len(peptide) - 7):
                if peptide[i : i + 8] in self.excluded_kmers8:
                    return True
        return False

    def _slice_with_flanks(
        self, seq: str, start: int, length: int
    ) -> tuple[str, str, str, bool, bool]:
        end = start + length
        pep = seq[start:end]
        sn = seq[max(0, start - self.flank_len) : start]
        sc = seq[end : min(len(seq), end + self.flank_len)]
        return pep, sn, sc, (start == 0), (end == len(seq))

    def _sample_from_protein(
        self,
        seq: str,
        length: int,
        rng: random.Random,
        *,
        avoid_peptide: str = "",
        max_tries: int = 16,
    ) -> tuple[str, str, str, bool, bool] | None:
        max_start = len(seq) - length
        if max_start < 0:
            return None
        avoid_il = _il_key(avoid_peptide) if avoid_peptide else ""
        for _ in range(max_tries):
            start = rng.randint(0, max_start)
            pep = seq[start : start + length]
            if avoid_il and _il_key(pep) == avoid_il:
                continue
            if self._is_forbidden(pep):
                continue
            return self._slice_with_flanks(seq, start, length)
        return None

    def _sample_uniform_proteome(
        self,
        proteome_key: str,
        lengths: tuple[int, ...],
        rng: random.Random,
        *,
        avoid_peptide: str = "",
        max_tries: int = 32,
    ) -> tuple[str, str, str, str, bool, bool] | None:
        pool = self.by_proteome.get(proteome_key) or self.by_proteome[self.default_proteome]
        n_pool = len(pool)
        n_len = len(lengths)
        rand_f = rng.random
        length = lengths[int(rand_f() * n_len)]
        for _ in range(max_tries):
            pid, seq = pool[int(rand_f() * n_pool)]
            if len(seq) < length:
                continue
            got = self._sample_from_protein(
                seq, length, rng, avoid_peptide=avoid_peptide, max_tries=4
            )
            if got is not None:
                pep, sn, sc, nt, ct = got
                return pid, pep, sn, sc, nt, ct
        return None

    def _row_needs_decoys(self, row: Observation) -> bool:
        if row.endpoint not in (
            "elution_observation",
            "elution_processing_observation",
            "untyped_mhc_ms_observation",
        ):
            return False
        if row.value is None or float(row.value) < 0.5:
            return False
        if row.provenance.get("requires_on_the_fly_decoys") is True:
            return True
        if self.target_sources and row.source in self.target_sources:
            return True
        return self.apply_to_all_elution_positives

    def _row_processing_or_bulk_decoy_mode(self, row: Observation) -> str | None:
        """Return ``'bulk'`` or ``'endolysosomal'`` for positive-only streams needing OTF decoys."""
        if row.value is None or float(row.value) < 0.5:
            return None
        if not (
            self.apply_to_all_elution_positives
            or row.provenance.get("requires_on_the_fly_decoys") is True
            or (self.target_sources and row.source in self.target_sources)
        ):
            return None
        if row.endpoint == "bulk_observation":
            return "bulk"
        if row.endpoint == "digest_observation":
            from ..data.assay_routing import is_endolysosomal_observation

            if is_endolysosomal_observation(row):
                return "endolysosomal"
        return None

    def _row_mhc_class(self, row: Observation) -> str:
        for m in row.mhc:
            cls = m.class_override or m.mhc_class
            if cls in ("I", "II"):
                return cls
        pcls = row.provenance.get("processing_mhc_class")
        if pcls in ("I", "II"):
            return str(pcls)
        return "I" if len(row.peptide) <= 14 else "II"

    _SPECIES_TO_PROTEOME_ALIASES: dict[str, tuple[str, ...]] = {
        "human": ("homo sapiens", "human"),
        "homo sapiens": ("homo sapiens", "human"),
        "mouse": ("mus musculus", "mouse"),
        "mus musculus": ("mus musculus", "mouse"),
        "rat": ("rattus norvegicus", "rat"),
        "rattus norvegicus": ("rattus norvegicus", "rat"),
        "cattle": ("bos taurus", "cattle", "bovine"),
        "bos taurus": ("bos taurus", "cattle", "bovine"),
        "pig": ("sus scrofa", "pig", "swine"),
        "sus scrofa": ("sus scrofa", "pig", "swine"),
        "chicken": ("gallus gallus", "chicken"),
        "gallus gallus": ("gallus gallus", "chicken"),
        "dog": ("canis lupus", "canis lupus familiaris", "dog"),
        "canis lupus": ("canis lupus", "canis lupus familiaris", "dog"),
        "macaque": ("macaca mulatta", "macaca fascicularis", "macaque"),
        "rhesus": ("macaca mulatta", "macaque"),
        "macaca mulatta": ("macaca mulatta",),
    }

    def _resolve_proteome_key(self, row: Observation) -> str:
        pk = row.provenance.get("proteome_id")
        if isinstance(pk, str):
            if pk in self.by_proteome:
                return pk
            pk_l = pk.strip().lower()
            if pk_l in self.by_proteome:
                return pk_l
        # Species-aware lookup for Hitlist v2 proteins.parquet (keyed by lowercase species)
        cand_species: list[str] = []
        sp_ovr = getattr(row.context, "species_overrides", None) or {}
        sp_map = getattr(row.context, "species", None) or {}
        for sp_src in (sp_ovr.get("apc"), sp_map.get("apc"), sp_ovr.get("mhc"), sp_map.get("mhc")):
            if isinstance(sp_src, str) and sp_src.strip():
                cand_species.append(sp_src.strip().lower())
        if row.mhc:
            m_sp = getattr(row.mhc[0], "species1", None)
            if isinstance(m_sp, str) and m_sp.strip():
                cand_species.append(m_sp.strip().lower())
        for sp_raw in cand_species:
            if sp_raw in self.by_proteome:
                return sp_raw
            for alias in self._SPECIES_TO_PROTEOME_ALIASES.get(sp_raw, ()):
                if alias in self.by_proteome:
                    return alias
        return self.default_proteome

    @staticmethod
    def _parent_flank_missing(p_ctx: Any) -> tuple[bool, bool]:
        """Return ``(n_missing, c_missing)`` distinguishing unmapped flanks from genuine termini.

        Genuine annotated protein termini (``n_terminus=True`` with ``source_n=""``) are NOT
        missing and are preserved per #179; unmapped flanks (``source_n`` empty/None AND
        ``n_terminus`` falsy) are flagged so decoys mirror the exact missingness pattern.
        """
        cands = getattr(p_ctx, "candidate_junctions", ()) or ()
        if cands:
            has_n = any(bool(j.source_n) or bool(j.n_terminus) for j in cands)
            has_c = any(bool(j.source_c) or bool(j.c_terminus) for j in cands)
            return (not has_n), (not has_c)
        n_miss = (not p_ctx.source_n) and (not bool(p_ctx.n_terminus))
        c_miss = (not p_ctx.source_c) and (not bool(p_ctx.c_terminus))
        return n_miss, c_miss

    @staticmethod
    def _clone_with_dropped_flanks(row: Observation, *, drop_n: bool, drop_c: bool) -> Observation:
        """Shallow-clone ``row`` dropping N and/or C flanks without mutating the corpus row."""
        if not (drop_n or drop_c):
            return row
        p_ctx = row.context
        ctx = object.__new__(type(p_ctx))
        ctx_d = p_ctx.__dict__.copy()
        if drop_n:
            ctx_d["source_n"] = None
            ctx_d["n_terminus"] = False
        if drop_c:
            ctx_d["source_c"] = None
            ctx_d["c_terminus"] = False
        if p_ctx.candidate_junctions:
            new_juncs = []
            for j in p_ctx.candidate_junctions:
                jc = object.__new__(type(j))
                jd = j.__dict__.copy()
                if drop_n:
                    jd["source_n"] = None
                    jd["n_terminus"] = False
                if drop_c:
                    jd["source_c"] = None
                    jd["c_terminus"] = False
                jc.__dict__.update(jd)
                new_juncs.append(jc)
            ctx_d["candidate_junctions"] = tuple(new_juncs)
        ctx.__dict__.update(ctx_d)

        obs = object.__new__(type(row))
        obs_d = row.__dict__.copy()
        obs_d["context"] = ctx
        obs.__dict__.update(obs_d)
        return obs

    @staticmethod
    def _clone_with_expression(row: Observation, tpm: float) -> Observation:
        """Shallow-clone ``row`` attaching ``source_expression`` (TPM) without mutating corpus."""
        p_ctx = row.context
        ctx = object.__new__(type(p_ctx))
        ctx_d = p_ctx.__dict__.copy()
        ctx_d["source_expression"] = round(float(tpm), 4)
        ctx_d["source_expression_unit"] = "tpm"
        ctx.__dict__.update(ctx_d)

        obs = object.__new__(type(row))
        obs_d = row.__dict__.copy()
        obs_d["context"] = ctx
        obs.__dict__.update(obs_d)
        return obs

    @staticmethod
    def _extract_expression_profile_key(prov: Mapping[str, Any] | None) -> str | None:
        if not prov:
            return None
        for k in ("expression_profile_id", "line_key", "cell_line_name"):
            v = prov.get(k)
            if v is not None and str(v).strip():
                return str(v).strip()
        return None

    @staticmethod
    def _clone_with_dropped_expression(row: Observation) -> Observation:
        """Shallow-clone ``row`` dropping ``source_expression`` without mutating corpus rows."""
        p_ctx = row.context
        if p_ctx.source_expression is None:
            return row
        ctx = object.__new__(type(p_ctx))
        ctx_d = p_ctx.__dict__.copy()
        ctx_d["source_expression"] = None
        ctx_d["source_expression_unit"] = None
        ctx.__dict__.update(ctx_d)

        obs = object.__new__(type(row))
        obs_d = row.__dict__.copy()
        obs_d["context"] = ctx
        obs.__dict__.update(obs_d)
        return obs

    def _make_decoy_obs(
        self,
        parent: Observation,
        *,
        peptide: str,
        source_n: str,
        source_c: str,
        n_terminus: bool,
        c_terminus: bool,
        protein_id: str,
        method: str,
        mhc_class: str,
        loss_weight: float | None = None,
        count_metric: bool = True,
        rng: random.Random | None = None,
    ) -> Observation:
        seq_id = next(self._decoy_seq_iter)
        # Direct shallow clone avoids dataclasses.replace() reflection (~18x faster in tight loops)
        p_ctx = parent.context
        ctx = object.__new__(type(p_ctx))
        ctx_d = p_ctx.__dict__.copy()
        # Never bleed multi-mapping parent candidate_junctions onto a proteome decoy!
        ctx_d["candidate_junctions"] = ()
        # Leak-free decoy source_expression lookup (same-protein decoys keep parent TPM)
        if (
            self.source_expression_index is not None
            and p_ctx.source_expression is not None
            and method != "whole_protein_disjoint"
        ):
            lk = self._extract_expression_profile_key(parent.provenance)
            dec_tpm = self.source_expression_index.lookup_decoy_tpm(
                lk,
                protein_id=protein_id,
                rng=rng,
            )
            if dec_tpm is not None:
                ctx_d["source_expression"] = round(float(dec_tpm), 4)
                ctx_d["source_expression_unit"] = "tpm"
            else:
                ctx_d["source_expression"] = None
                ctx_d["source_expression_unit"] = None
        if self.mirror_parent_flank_missingness:
            parent_n_missing, parent_c_missing = self._parent_flank_missing(p_ctx)
            if parent_n_missing:
                ctx_d["source_n"] = None
                ctx_d["n_terminus"] = False
            else:
                ctx_d["source_n"] = source_n
                ctx_d["n_terminus"] = n_terminus
            if parent_c_missing:
                ctx_d["source_c"] = None
                ctx_d["c_terminus"] = False
            else:
                ctx_d["source_c"] = source_c
                ctx_d["c_terminus"] = c_terminus
        else:
            ctx_d["source_n"] = source_n
            ctx_d["source_c"] = source_c
            ctx_d["n_terminus"] = n_terminus
            ctx_d["c_terminus"] = c_terminus
        ctx.__dict__.update(ctx_d)

        prov = parent.provenance.copy()
        prov["background_method"] = method
        prov["parent_observation_id"] = parent.observation_id
        prov["source_protein"] = protein_id
        prov["requires_on_the_fly_decoys"] = False
        if loss_weight is not None and float(loss_weight) != 1.0:
            prov["loss_weight"] = float(loss_weight)
        prov["measurement_lineage"] = {
            "namespace": f"{parent.source}:otf_decoy",
            "measurement_id": f"{parent.observation_id}:neg:{seq_id}",
        }
        if count_metric:
            with self._counts_lock:
                self.counts[method] += 1
                self.counts[f"class_{mhc_class}"] += 1

        obs = object.__new__(type(parent))
        obs_d = parent.__dict__.copy()
        obs_d["observation_id"] = f"{parent.observation_id}:otf:{seq_id}"
        obs_d["peptide"] = peptide
        obs_d["value"] = 0.0
        obs_d["qualifier"] = "="
        obs_d["context"] = ctx
        obs_d["provenance"] = prov
        obs.__dict__.update(obs_d)
        return obs

    def effective_decoy_weight(
        self, *, step: int | None = None, total_steps: int | None = None
    ) -> float:
        """Compute current per-decoy loss weight under `constant` or `cosine_decay` schedule."""
        base = self.decoy_loss_weight
        if (
            self.decoy_weight_schedule != "cosine_decay"
            or step is None
            or not total_steps
            or total_steps <= 0
        ):
            return base
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        return self.decoy_min_weight + (base - self.decoy_min_weight) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    def effective_counts(
        self, *, step: int | None = None, total_steps: int | None = None
    ) -> tuple[int, int]:
        """Return scheduled ``(k_uniform, k_hard)`` for real-data decoy curriculum."""
        ku = self.k_uniform
        kh = self.k_hard
        if (
            (self.k_uniform_final is None and self.k_hard_final is None)
            or step is None
            or not total_steps
            or total_steps <= 0
        ):
            return ku, kh
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        start = self.curriculum_start_frac
        if progress <= start:
            return ku, kh
        alpha = min(1.0, max(0.0, (progress - start) / max(1e-6, 1.0 - start)))
        if self.k_uniform_final is not None:
            ku = max(0, round(self.k_uniform + alpha * (self.k_uniform_final - self.k_uniform)))
        if self.k_hard_final is not None:
            kh = max(0, round(self.k_hard + alpha * (self.k_hard_final - self.k_hard)))
        if ku + self.k_same_protein + kh <= 0:
            ku = 1
        return ku, kh

    def augment_batch(
        self,
        rows: Sequence[Observation],
        rng: random.Random,
        *,
        step: int | None = None,
        total_steps: int | None = None,
        include_uniform_elution: bool = True,
    ) -> list[Observation]:
        out: list[Observation] = list(rows)
        decoy_w = self.effective_decoy_weight(step=step, total_steps=total_steps)
        eff_k_uniform, _ = self.effective_counts(step=step, total_steps=total_steps)
        if not include_uniform_elution:
            eff_k_uniform = 0
        drop_p = self.matched_flank_dropout_p
        for row_idx, raw_row in enumerate(rows):
            if not self._row_needs_decoys(raw_row):
                proc_bulk_mode = self._row_processing_or_bulk_decoy_mode(raw_row)
                if proc_bulk_mode is not None:
                    # Generate same-protein / proteome length-matched decoys (value=0.0, matched
                    # enzyme & MS protocol) so bulk_observation and MEROPS endolysosomal_cleavage
                    # never degenerate into all-positive (y=1.0) BCE!
                    prot_key_pb = self._resolve_proteome_key(raw_row)
                    parent_pid_pb = str(
                        raw_row.provenance.get("source_protein")
                        or raw_row.provenance.get("substrate_protein_id")
                        or raw_row.provenance.get("protein_id")
                        or ""
                    )
                    parent_seq_pb = self.by_pid.get(parent_pid_pb) or (
                        self.by_pid.get(parent_pid_pb.split(".", 1)[0])
                        if "." in parent_pid_pb
                        else None
                    )
                    p_len_pb = max(5, len(raw_row.peptide))
                    n_pb_target = 2
                    n_pb_done = 0
                    if parent_seq_pb is not None and len(parent_seq_pb) >= p_len_pb:
                        for _ in range(n_pb_target):
                            got_pb = self._sample_from_protein(
                                parent_seq_pb, p_len_pb, rng, avoid_peptide=raw_row.peptide
                            )
                            if got_pb is not None:
                                pep_b, sn_b, sc_b, nt_b, ct_b = got_pb
                                out.append(
                                    self._make_decoy_obs(
                                        raw_row,
                                        peptide=pep_b,
                                        source_n=sn_b,
                                        source_c=sc_b,
                                        n_terminus=nt_b,
                                        c_terminus=ct_b,
                                        protein_id=parent_pid_pb,
                                        method=f"{proc_bulk_mode}_same_protein_decoy",
                                        mhc_class="II"
                                        if proc_bulk_mode == "endolysosomal"
                                        else "I",
                                        loss_weight=decoy_w,
                                    )
                                )
                                n_pb_done += 1
                    for _ in range(n_pb_target - n_pb_done):
                        got_up = self._sample_uniform_proteome(
                            prot_key_pb, (p_len_pb,), rng, avoid_peptide=raw_row.peptide
                        )
                        if got_up is not None:
                            pid_b, pep_b, sn_b, sc_b, nt_b, ct_b = got_up
                            out.append(
                                self._make_decoy_obs(
                                    raw_row,
                                    peptide=pep_b,
                                    source_n=sn_b,
                                    source_c=sc_b,
                                    n_terminus=nt_b,
                                    c_terminus=ct_b,
                                    protein_id=pid_b,
                                    method=f"{proc_bulk_mode}_proteome_decoy",
                                    mhc_class="II" if proc_bulk_mode == "endolysosomal" else "I",
                                    loss_weight=decoy_w,
                                    rng=rng,
                                )
                            )
                    continue
                # Apply matched flank dropout symmetrically to quantitative MS elution rows too
                # so hydrated positives & <LOD negatives never induce a missing-flank shortcut.
                if (
                    drop_p > 0.0
                    and raw_row.endpoint.startswith("elution_quantity:")
                    and (raw_row.context.source_n or raw_row.context.source_c)
                    and rng.random() < drop_p
                ):
                    u_side = rng.random()
                    out[row_idx] = self._clone_with_dropped_flanks(
                        raw_row,
                        drop_n=(u_side < 0.85),
                        drop_c=(u_side < 0.70 or u_side >= 0.85),
                    )
                continue
            row = raw_row
            if drop_p > 0.0 and rng.random() < drop_p:
                # 70% drop both flanks, 15% N-only, 15% C-only — identically on parent & decoys!
                u_side = rng.random()
                drop_n = u_side < 0.85
                drop_c = u_side < 0.70 or u_side >= 0.85
                row = self._clone_with_dropped_flanks(raw_row, drop_n=drop_n, drop_c=drop_c)
                out[row_idx] = row
                with self._counts_lock:
                    self.counts["matched_flank_dropout"] += 1
            if self.source_expression_index is not None and row.context.source_expression is None:
                # On-the-fly Hitlist v2 expression enrichment for positives (0 RAM overhead)
                lk_parent = self._extract_expression_profile_key(row.provenance)
                if lk_parent is not None:
                    p_tpm = self.source_expression_index.lookup_tpm(
                        lk_parent,
                        gene_name=str(row.provenance.get("gene_name") or ""),
                        gene_id=str(row.provenance.get("gene_id") or ""),
                        protein_id=str(
                            row.provenance.get("source_protein")
                            or row.provenance.get("protein_id")
                            or row.provenance.get("source_protein_id")
                            or ""
                        ),
                    )
                    if p_tpm is not None:
                        row = self._clone_with_expression(row, p_tpm)
                        out[row_idx] = row
                        with self._counts_lock:
                            self.counts["parent_expression_enriched"] += 1
            if (
                self.source_expression_index is not None
                and row.context.source_expression is not None
                and self.matched_expression_dropout_p > 0.0
                and rng.random() < self.matched_expression_dropout_p
            ):
                row = self._clone_with_dropped_expression(row)
                out[row_idx] = row
                with self._counts_lock:
                    self.counts["matched_expression_dropout"] += 1
            mhc_class = self._row_mhc_class(row)
            lengths = (
                self.unified_lengths
                if self.unified_lengths is not None
                else (self.class1_lengths if mhc_class == "I" else self.class2_lengths)
            )
            prot_key = self._resolve_proteome_key(row)
            parent_pid = str(
                row.provenance.get("source_protein") or row.provenance.get("protein_id") or ""
            )
            parent_seq = self.by_pid.get(parent_pid) or (
                self.by_pid.get(parent_pid.split(".", 1)[0]) if "." in parent_pid else None
            )

            # 1. Same-protein disjoint decoys (matched length to parent positive to isolate
            #    binding + cleavage from protein abundance; fallback to uniform-length proteome)
            n_same_done = 0
            if self.k_same_protein > 0 and parent_seq is not None:
                p_len = len(row.peptide)
                for _ in range(self.k_same_protein):
                    got = self._sample_from_protein(
                        parent_seq, p_len, rng, avoid_peptide=row.peptide
                    )
                    if got is not None:
                        pep, sn, sc, nt, ct = got
                        out.append(
                            self._make_decoy_obs(
                                row,
                                peptide=pep,
                                source_n=sn,
                                source_c=sc,
                                n_terminus=nt,
                                c_terminus=ct,
                                protein_id=parent_pid,
                                method="whole_protein_disjoint",
                                mhc_class=mhc_class,
                                loss_weight=decoy_w,
                            )
                        )
                        n_same_done += 1

            # 2. Proteome decoys (8-15 Class I; Class II splits across core 13-19, parent-length,
            #    and broad uniform 11-30 when configured) + same-protein fallback count.
            n_unif_needed = eff_k_uniform + (self.k_same_protein - n_same_done)
            p_len = len(row.peptide)
            for _ in range(n_unif_needed):
                sample_lengths = lengths
                decoy_method = (
                    "unified_length_proteome"
                    if self.unified_lengths is not None
                    else "uniform_length_proteome"
                )
                if self.unified_lengths is not None:
                    eff_pf = (
                        self.class2_parent_length_fraction
                        if (mhc_class == "II" and self.class2_parent_length_fraction > 0.0)
                        else self.unified_parent_length_fraction
                    )
                    if eff_pf > 0.0 and p_len > 0:
                        if rng.random() < eff_pf:
                            sample_lengths = (p_len,)
                            decoy_method = "parent_length_proteome"
                elif mhc_class == "I" and (
                    self.class1_long_fraction > 0.0 or self.class1_parent_length_fraction > 0.0
                ):
                    u_draw = rng.random()
                    if u_draw < self.class1_parent_length_fraction and p_len > 0:
                        sample_lengths = (p_len,)
                        decoy_method = "parent_length_proteome"
                    elif u_draw < self.class1_parent_length_fraction + self.class1_long_fraction:
                        sample_lengths = self.class1_long_lengths
                        decoy_method = "long_tail_proteome"
                elif mhc_class == "II" and (
                    self.class2_core_fraction > 0.0 or self.class2_parent_length_fraction > 0.0
                ):
                    u_draw = rng.random()
                    if u_draw < self.class2_parent_length_fraction and p_len > 0:
                        sample_lengths = (p_len,)
                        decoy_method = "parent_length_proteome"
                    elif u_draw < self.class2_parent_length_fraction + self.class2_core_fraction:
                        sample_lengths = self.class2_core_lengths
                        decoy_method = "core_length_proteome"
                got_u = self._sample_uniform_proteome(
                    prot_key, sample_lengths, rng, avoid_peptide=row.peptide
                )
                if got_u is not None:
                    pid, pep, sn, sc, nt, ct = got_u
                    out.append(
                        self._make_decoy_obs(
                            row,
                            peptide=pep,
                            source_n=sn,
                            source_c=sc,
                            n_terminus=nt,
                            c_terminus=ct,
                            protein_id=pid,
                            method=decoy_method,
                            mhc_class=mhc_class,
                            loss_weight=decoy_w,
                            rng=rng,
                        )
                    )
        return out

    def sample_hard_candidates(
        self,
        rows: Sequence[Observation],
        rng: random.Random,
        *,
        step: int | None = None,
        total_steps: int | None = None,
    ) -> list[tuple[str, list[Observation]]]:
        """Sample CPU candidate proteome decoys per positive for online hard-negative mining.

        Only mines for typed ``elution_observation`` positives (not allele-less or untyped MS).
        Returns ``[(mhc_class, candidates), ...]`` without incrementing selected decoy counts.
        """
        _, eff_k_hard = self.effective_counts(step=step, total_steps=total_steps)
        if eff_k_hard <= 0 or self.hard_pool_size <= 0:
            return []
        groups: list[tuple[str, list[Observation]]] = []
        for row in rows:
            if row.endpoint != "elution_observation" or not self._row_needs_decoys(row):
                continue
            mhc_class = self._row_mhc_class(row)
            lengths = (
                self.unified_lengths
                if self.unified_lengths is not None
                else (self.class1_lengths if mhc_class == "I" else self.class2_lengths)
            )
            prot_key = self._resolve_proteome_key(row)
            p_len = len(row.peptide)
            cands: list[Observation] = []
            seen_il: set[str] = {_il_key(row.peptide)}
            for _ in range(self.hard_pool_size):
                sample_lengths = lengths
                if self.unified_lengths is not None:
                    eff_pf = (
                        self.class2_parent_length_fraction
                        if (mhc_class == "II" and self.class2_parent_length_fraction > 0.0)
                        else self.unified_parent_length_fraction
                    )
                    if eff_pf > 0.0 and p_len > 0 and rng.random() < eff_pf:
                        sample_lengths = (p_len,)
                elif mhc_class == "I" and (
                    self.class1_long_fraction > 0.0 or self.class1_parent_length_fraction > 0.0
                ):
                    u_draw = rng.random()
                    if u_draw < self.class1_parent_length_fraction and p_len > 0:
                        sample_lengths = (p_len,)
                    elif u_draw < self.class1_parent_length_fraction + self.class1_long_fraction:
                        sample_lengths = self.class1_long_lengths
                elif mhc_class == "II" and (
                    self.class2_core_fraction > 0.0 or self.class2_parent_length_fraction > 0.0
                ):
                    u_draw = rng.random()
                    if u_draw < self.class2_parent_length_fraction and p_len > 0:
                        sample_lengths = (p_len,)
                    elif u_draw < self.class2_parent_length_fraction + self.class2_core_fraction:
                        sample_lengths = self.class2_core_lengths
                got_u = self._sample_uniform_proteome(
                    prot_key, sample_lengths, rng, avoid_peptide=row.peptide
                )
                if got_u is None:
                    continue
                pid, pep, sn, sc, nt, ct = got_u
                ik = _il_key(pep)
                if ik in seen_il:
                    continue
                seen_il.add(ik)
                cands.append(
                    self._make_decoy_obs(
                        row,
                        peptide=pep,
                        source_n=sn,
                        source_c=sc,
                        n_terminus=nt,
                        c_terminus=ct,
                        protein_id=pid,
                        method="hard_mined_proteome",
                        mhc_class=mhc_class,
                        loss_weight=self.hard_negative_weight,
                        count_metric=False,
                        rng=rng,
                    )
                )
            if cands:
                groups.append((mhc_class, cands))
        return groups

    def select_hard_decoys(
        self,
        model: Any,
        candidate_groups: Sequence[tuple[str, list[Observation]]],
        *,
        amp_bfloat16: bool = False,
        amp_float16: bool = False,
        chunk_size: int = 512,
        k_hard_override: int | None = None,
        k_hard_cls2_max: int | None = None,
    ) -> tuple[list[Observation], dict[str, float]]:
        """Score candidate pools under ``torch.no_grad()`` and pick top-``k_hard`` per positive."""
        import contextlib
        import torch

        eff_k_hard = self.k_hard if k_hard_override is None else int(k_hard_override)
        if not candidate_groups or eff_k_hard <= 0:
            return [], {}
        flat_cands: list[Observation] = []
        spans: list[tuple[str, int, int]] = []
        for mhc_class, cands in candidate_groups:
            st = len(flat_cands)
            flat_cands.extend(cands)
            spans.append((mhc_class, st, len(flat_cands)))
        if not flat_cands:
            return [], {}

        was_training = model.training
        prev_fast_diag = getattr(model, "_fast_train_diagnostics", False)
        has_cuda = any(p.is_cuda for p in model.parameters())
        use_bf16 = bool(amp_bfloat16) and has_cuda
        use_fp16 = bool(amp_float16) and (not use_bf16) and has_cuda
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if use_fp16
                else contextlib.nullcontext()
            )
        )
        scores: list[float] = []
        has_fb = hasattr(model, "forward_batch")
        supports_surface_only = False
        if has_fb:
            import inspect

            try:
                supports_surface_only = (
                    "surface_only" in inspect.signature(model.forward_batch).parameters
                )
            except (TypeError, ValueError):
                supports_surface_only = False
        try:
            model.eval()
            model._fast_train_diagnostics = True
            with torch.inference_mode(), amp_ctx:
                # Under inference_mode (zero backward activations), larger chunks reduce
                # unique-MHC re-encoding overhead, while per-pair groove/contact architectures
                # (G2/G3/G4) cap initial step_cs to bound polyallelic (pep, MHC) pair counts
                # and every architecture halves step_cs automatically on CUDA OOM.
                arch_name = str(getattr(getattr(model, "config", None), "q0_arch", ""))
                per_pair_heavy = arch_name in (
                    "sliding_bidirectional",
                    "pairformer_monotone_dp",
                    "pairformer_sinkhorn",
                )
                if has_fb:
                    step_cs = (
                        min(1024, max(256, int(chunk_size) * 2))
                        if per_pair_heavy
                        else max(2048, int(chunk_size) * 4)
                    )
                else:
                    step_cs = max(1, int(chunk_size))
                i = 0
                while i < len(flat_cands):
                    chunk = flat_cands[i : i + step_cs]
                    try:
                        if has_fb:
                            if supports_surface_only:
                                b_out = model.forward_batch(
                                    chunk, compute_receptors=False, surface_only=True
                                )
                            else:
                                b_out = model.forward_batch(chunk, compute_receptors=False)
                            surf = b_out["row_log_n_surface"].detach().float().cpu().tolist()
                            scores.extend(float(v) for v in surf)
                        else:
                            preds = model(chunk)
                            aux = getattr(model, "_last_fast_elution_aux", None)
                            aux_pres = aux.get("elution_presentation") if aux is not None else None
                            aux_slot = aux.get("row_id_to_slot") if aux is not None else None
                            aux_pres_cpu = (
                                aux_pres.detach().float().cpu().tolist()
                                if aux_pres is not None
                                else None
                            )
                            for row_c, pr in zip(chunk, preds, strict=True):
                                if aux_pres_cpu is not None and aux_slot is not None:
                                    sl = aux_slot.get(id(row_c))
                                    if sl is not None:
                                        scores.append(float(aux_pres_cpu[sl]))
                                        continue
                                v = pr.components.get("elution_presentation", pr.value)
                                scores.append(float(v.detach().item()))
                        i += len(chunk)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and step_cs > 32:
                            if has_cuda:
                                torch.cuda.empty_cache()
                            step_cs = max(32, step_cs // 2)
                            continue
                        raise
        finally:
            model._fast_train_diagnostics = prev_fast_diag
            model.train(was_training)

        selected: list[Observation] = []
        sel_scores: list[float] = []
        all_scores_sum = sum(scores)
        cls2_cap = self.k_hard_cls2_max if k_hard_cls2_max is None else max(0, int(k_hard_cls2_max))
        for mhc_class, st, en in spans:
            idxs = list(range(st, en))
            idxs.sort(key=lambda idx: scores[idx], reverse=True)
            k_take = (
                min(eff_k_hard, cls2_cap)
                if (mhc_class == "II" and cls2_cap is not None)
                else eff_k_hard
            )
            chosen = idxs[:k_take]
            with self._counts_lock:
                for idx in chosen:
                    selected.append(flat_cands[idx])
                    sel_scores.append(scores[idx])
                    self.counts["hard_mined_proteome"] += 1
                    self.counts[f"class_{mhc_class}"] += 1
        self.record_hard_decoys(selected)
        stats = {
            "hnm_pool_mean": all_scores_sum / max(1, len(scores)),
            "hnm_selected_mean": sum(sel_scores) / max(1, len(sel_scores)),
            "hnm_selected_count": float(len(selected)),
        }
        return selected, stats

    @staticmethod
    def _hard_cache_bag_key(row: Observation) -> tuple[str, tuple[tuple[str, str], ...]]:
        mhc_cls = row.mhc[0].mhc_class if row.mhc else "I"
        grooves = tuple(sorted((m.groove1, m.groove2) for m in row.mhc))
        return (str(mhc_cls), grooves)

    def record_hard_decoys(self, decoys: Sequence[Observation]) -> None:
        """Store freshly mined hard-negative peptides in a bounded per-MHC-bag rolling cache."""
        if not decoys:
            return
        with self._counts_lock:
            for d_obs in decoys:
                if not d_obs.mhc or not d_obs.peptide:
                    continue
                bkey = self._hard_cache_bag_key(d_obs)
                q = self._hard_cache.get(bkey)
                if q is None:
                    q = deque(maxlen=self._hard_cache_per_bag)
                    self._hard_cache[bkey] = q
                else:
                    self._hard_cache.move_to_end(bkey)
                prov = d_obs.provenance or {}
                q.append(
                    (
                        d_obs.peptide,
                        str(d_obs.context.source_n or ""),
                        str(d_obs.context.source_c or ""),
                        bool(d_obs.context.n_terminus),
                        bool(d_obs.context.c_terminus),
                        str(prov.get("source_protein_id") or ""),
                    )
                )
            while len(self._hard_cache) > self._hard_cache_max_bags:
                self._hard_cache.popitem(last=False)

    def sample_cached_hard_decoys(
        self,
        rows: Sequence[Observation],
        rng: random.Random,
        *,
        k_hard_override: int | None = None,
        k_hard_cls2_max: int | None = None,
        step: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[list[Observation], dict[str, float]]:
        """Draw cadenced hard decoys from the rolling MHC-bag cache with uniform fallback.

        Preserves exact negative count per positive (zero calibration drift) while avoiding
        redundant GPU hard-mining passes on intermediate steps when ``hard_decoy_every_k_steps>1``.
        """
        if k_hard_override is None:
            _, eff_k_hard = self.effective_counts(step=step, total_steps=total_steps)
        else:
            eff_k_hard = int(k_hard_override)
        if eff_k_hard <= 0:
            return [], {"hnm_cached_count": 0.0, "hnm_fallback_count": 0.0}

        cls2_cap = self.k_hard_cls2_max if k_hard_cls2_max is None else max(0, int(k_hard_cls2_max))
        selected: list[Observation] = []
        n_cached = 0
        n_fallback = 0
        for row in rows:
            if row.endpoint != "elution_observation" or not self._row_needs_decoys(row):
                continue
            mhc_class = self._row_mhc_class(row)
            k_take = (
                min(eff_k_hard, cls2_cap)
                if (mhc_class == "II" and cls2_cap is not None)
                else eff_k_hard
            )
            if k_take <= 0:
                continue
            bkey = self._hard_cache_bag_key(row)
            with self._counts_lock:
                pool_items = list(self._hard_cache.get(bkey, ()))
            seen_il: set[str] = {_il_key(row.peptide)}
            taken = 0
            if pool_items:
                rng.shuffle(pool_items)
                for pep, sn, sc, nt, ct, pid in pool_items:
                    if taken >= k_take:
                        break
                    ik = _il_key(pep)
                    if ik in seen_il:
                        continue
                    seen_il.add(ik)
                    selected.append(
                        self._make_decoy_obs(
                            row,
                            peptide=pep,
                            source_n=sn,
                            source_c=sc,
                            n_terminus=nt,
                            c_terminus=ct,
                            protein_id=pid,
                            method="hard_cached_proteome",
                            mhc_class=mhc_class,
                            loss_weight=self.hard_negative_weight,
                            count_metric=True,
                            rng=rng,
                        )
                    )
                    taken += 1
                    n_cached += 1
            if taken < k_take:
                lengths = (
                    self.unified_lengths
                    if self.unified_lengths is not None
                    else (self.class1_lengths if mhc_class == "I" else self.class2_lengths)
                )
                prot_key = self._resolve_proteome_key(row)
                for _ in range((k_take - taken) * 3):
                    if taken >= k_take:
                        break
                    got_u = self._sample_uniform_proteome(
                        prot_key, lengths, rng, avoid_peptide=row.peptide
                    )
                    if got_u is None:
                        continue
                    pid, pep, sn, sc, nt, ct = got_u
                    ik = _il_key(pep)
                    if ik in seen_il:
                        continue
                    seen_il.add(ik)
                    selected.append(
                        self._make_decoy_obs(
                            row,
                            peptide=pep,
                            source_n=sn,
                            source_c=sc,
                            n_terminus=nt,
                            c_terminus=ct,
                            protein_id=pid,
                            method="hard_cache_fallback_uniform",
                            mhc_class=mhc_class,
                            loss_weight=self.hard_negative_weight,
                            count_metric=True,
                            rng=rng,
                        )
                    )
                    taken += 1
                    n_fallback += 1
        return selected, {
            "hnm_cached_count": float(n_cached),
            "hnm_fallback_count": float(n_fallback),
        }

    @staticmethod
    def _hnm_length_bucket(mhc_class: str, pep_len: int) -> tuple[int, int]:
        """Map ``(mhc_class, pep_len)`` to a tight length-matched hard-mining bucket.

        Class I uses exact canonical lengths (8, 9, 10, 11, 12) so 9-mer positives always mine
        against deep 9-mer proteome pools (eliminating mixed-length bank collapse seen in H0!).
        Class II uses compact 2-4 AA windows matching PFR/core geometry.
        """
        lp = max(5, int(pep_len))
        if mhc_class == "I":
            if lp <= 7:
                return (5, 7)
            if lp <= 12:
                return (lp, lp)
            if lp <= 16:
                return (13, 16)
            return (17, 40)
        if lp <= 8:
            return (5, 8)
        if lp <= 11:
            return (9, 11)
        if lp <= 13:
            return (12, 13)
        if lp <= 15:
            return (14, 15)
        if lp <= 18:
            return (16, 18)
        if lp <= 22:
            return (19, 22)
        if lp <= 30:
            return (23, 30)
        return (31, 40)

    def select_hard_decoys_shared_bank(
        self,
        model: Any,
        rows: Sequence[Observation],
        rng: random.Random,
        *,
        shared_bank_size: int = 128,
        prefilter_topk: int = 24,
        amp_bfloat16: bool = False,
        amp_float16: bool = False,
        chunk_size: int = 512,
        k_hard_override: int | None = None,
        k_hard_cls2_max: int | None = None,
        step: int | None = None,
        total_steps: int | None = None,
    ) -> tuple[list[Observation], dict[str, float]]:
        """Length-bucketed, bilinear-prefiltered exact ``logmeanexp`` hard-negative mining.

        Partitions positives by ``(mhc_class, proteome_key, length_bucket)`` (exact lengths
        8/9/10/11/12 for Class I; tight bins for Class II), draws a deep fresh length-matched
        proteome bank per bucket (default ``128``), runs the ``<2 ms`` Stage-1 bilinear proxy
        when ``prefilter_topk > 0`` to keep each unique allele's top near-binders, scores each
        unique single-allele pair ONCE under ``inference_mode()``, and assigns distinct
        top-ranked hard negatives via exact ``logmeanexp`` polyallelic bag scoring.
        """
        import contextlib
        import inspect
        import torch

        if k_hard_override is None:
            _, eff_k_hard = self.effective_counts(step=step, total_steps=total_steps)
        else:
            eff_k_hard = int(k_hard_override)
        bank_sz = max(4, int(shared_bank_size))
        if eff_k_hard <= 0 or not rows:
            return [], {}

        cls2_cap = self.k_hard_cls2_max if k_hard_cls2_max is None else max(0, int(k_hard_cls2_max))

        # 1. Group eligible elution positives by (mhc_class, proteome_key, len_bucket, delivery)
        GroupKey = tuple[str, str, tuple[int, int], str]
        group_rows: dict[GroupKey, list[Observation]] = {}
        group_alleles: dict[GroupKey, dict[tuple[str, str, bool | None], Any]] = {}
        for row in rows:
            if row.endpoint != "elution_observation" or not self._row_needs_decoys(row):
                continue
            if not row.mhc:
                continue
            mhc_class = self._row_mhc_class(row)
            k_take = (
                min(eff_k_hard, cls2_cap)
                if (mhc_class == "II" and cls2_cap is not None)
                else eff_k_hard
            )
            if k_take <= 0:
                continue
            prot_key = self._resolve_proteome_key(row)
            lbkt = self._hnm_length_bucket(mhc_class, len(row.peptide))
            deliv_k = (
                "peptide" if row.context.delivery in ("peptide", "preformed_pmhc") else "endogenous"
            )
            gk: GroupKey = (mhc_class, prot_key, lbkt, deliv_k)
            group_rows.setdefault(gk, []).append(row)
            amap = group_alleles.setdefault(gk, {})
            for m in row.mhc:
                ak = (m.groove1, m.groove2, m.grooves_on_same_chain)
                if ak not in amap:
                    amap[ak] = m

        if not group_rows:
            return [], {}

        # 2. Sample ONE deep fresh length-matched proteome bank per (class, proteome, length_bucket)
        group_banks: dict[GroupKey, list[tuple[str, str, str, str, bool, bool]]] = {}
        probe_rows: list[Observation] = []
        probe_keys: list[tuple[GroupKey, int, tuple[str, str, bool | None]]] = []

        for gk, g_rows in group_rows.items():
            mhc_class, prot_key, (len_lo, len_hi), deliv_k = gk
            fallback_lengths = (
                self.unified_lengths
                if self.unified_lengths is not None
                else (self.class1_lengths if mhc_class == "I" else self.class2_lengths)
            )
            bucket_lengths = tuple(range(len_lo, len_hi + 1))
            # Scale bank depth to bag multiplicity so mega-alleles never repeat the same 16 decoys
            bag_counts: Counter[tuple[tuple[str, str, bool | None], ...]] = Counter(
                tuple(sorted((m.groove1, m.groove2, m.grooves_on_same_chain) for m in r.mhc))
                for r in g_rows
            )
            max_bag_n = max(bag_counts.values()) if bag_counts else 1
            k_eff_grp = (
                min(eff_k_hard, cls2_cap)
                if (mhc_class == "II" and cls2_cap is not None)
                else eff_k_hard
            )
            max_cap = 256 if int(prefilter_topk) > 0 else 192
            target_bank = min(
                max(bank_sz, min(max_cap, max_bag_n * k_eff_grp)),
                max(bank_sz, max_cap),
            )
            bank: list[tuple[str, str, str, str, bool, bool]] = []
            seen_il: set[str] = set()
            for attempt_i in range(target_bank * 4):
                if len(bank) >= target_bank:
                    break
                sample_lengths = bucket_lengths if attempt_i < target_bank * 3 else fallback_lengths
                got_u = self._sample_uniform_proteome(prot_key, sample_lengths, rng)
                if got_u is None:
                    continue
                pid, pep, sn, sc, nt, ct = got_u
                ik = _il_key(pep)
                if ik in seen_il:
                    continue
                seen_il.add(ik)
                bank.append((pid, pep, sn, sc, nt, ct))
            if not bank:
                continue
            group_banks[gk] = bank
            al_items = list(group_alleles[gk].items())
            selected_bi_per_al: list[list[int]] | None = None
            pf_k = int(prefilter_topk)
            if pf_k > 0 and len(bank) > pf_k and hasattr(model, "score_fast_bilinear_proxy"):
                eff_pf_k = min(len(bank), pf_k)
                proxy_mat = model.score_fast_bilinear_proxy(
                    [b[1] for b in bank], [m_obj for _, m_obj in al_items]
                )
                if proxy_mat is not None and proxy_mat.shape == (len(bank), len(al_items)):
                    top_idx = torch.topk(proxy_mat, k=eff_pf_k, dim=0).indices.cpu().tolist()
                    selected_bi_per_al = [
                        [int(top_idx[r_i][al_i]) for r_i in range(eff_pf_k)]
                        for al_i in range(len(al_items))
                    ]
            for al_i, (ak, m_obj) in enumerate(al_items):
                bi_iter = (
                    selected_bi_per_al[al_i] if selected_bi_per_al is not None else range(len(bank))
                )
                for bi in bi_iter:
                    _pid, pep, sn, sc, nt, ct = bank[bi]
                    probe_rows.append(
                        Observation(
                            observation_id=f"hnm_sb:{mhc_class}:{len_lo}:{bi}:{len(probe_rows)}",
                            endpoint="elution_observation",
                            source="hard_mined_shared_probe",
                            peptide=pep,
                            mhc=(m_obj,),
                            value=0.0,
                            unit="binary",
                            qualifier="=",
                            split="train",
                            context=Context(
                                delivery=deliv_k,
                                source_n=sn or None,
                                source_c=sc or None,
                                n_terminus=bool(nt),
                                c_terminus=bool(ct),
                            ),
                        )
                    )
                    probe_keys.append((gk, bi, ak))

        if not probe_rows:
            return [], {}

        # 3. Score unique single-allele probes ONCE under inference_mode() with OOM recovery
        was_training = model.training
        prev_fast_diag = getattr(model, "_fast_train_diagnostics", False)
        has_cuda = any(p.is_cuda for p in model.parameters())
        use_bf16 = bool(amp_bfloat16) and has_cuda
        use_fp16 = bool(amp_float16) and (not use_bf16) and has_cuda
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if use_fp16
                else contextlib.nullcontext()
            )
        )
        has_fb = hasattr(model, "forward_batch")
        supports_surface_only = False
        if has_fb:
            try:
                supports_surface_only = (
                    "surface_only" in inspect.signature(model.forward_batch).parameters
                )
            except (TypeError, ValueError):
                supports_surface_only = False
        probe_scores: list[float] = []
        try:
            model.eval()
            model._fast_train_diagnostics = True
            with torch.inference_mode(), amp_ctx:
                arch_name = str(getattr(getattr(model, "config", None), "q0_arch", ""))
                per_pair_heavy = arch_name in (
                    "sliding_bidirectional",
                    "pairformer_monotone_dp",
                    "pairformer_sinkhorn",
                )
                if has_fb:
                    step_cs = (
                        min(4096, max(1024, int(chunk_size) * 2))
                        if per_pair_heavy
                        else max(2048, int(chunk_size) * 4)
                    )
                else:
                    step_cs = max(1, int(chunk_size))
                i = 0
                while i < len(probe_rows):
                    chunk = probe_rows[i : i + step_cs]
                    try:
                        if has_fb:
                            if supports_surface_only:
                                b_out = model.forward_batch(
                                    chunk, compute_receptors=False, surface_only=True
                                )
                            else:
                                b_out = model.forward_batch(chunk, compute_receptors=False)
                            surf = b_out["row_log_n_surface"].detach().float().cpu().tolist()
                            probe_scores.extend(float(v) for v in surf)
                        else:
                            preds = model(chunk)
                            for pr in preds:
                                v = pr.components.get("elution_presentation", pr.value)
                                probe_scores.append(float(v.detach().item()))
                        i += len(chunk)
                    except RuntimeError as exc:
                        if "out of memory" in str(exc).lower() and step_cs > 32:
                            if has_cuda:
                                torch.cuda.empty_cache()
                            step_cs = max(32, step_cs // 2)
                            continue
                        raise
        finally:
            model._fast_train_diagnostics = prev_fast_diag
            model.train(was_training)

        score_lut: dict[tuple[GroupKey, int, tuple[str, str, bool | None]], float] = {
            k: s for k, s in zip(probe_keys, probe_scores, strict=True)
        }

        # 4. Compute exact logmeanexp polyallelic bag rankings & assign distinct top hard decoys
        selected: list[Observation] = []
        sel_scores: list[float] = []
        bag_rank_cache: dict[
            tuple[GroupKey, tuple[tuple[str, str, bool | None], ...]],
            list[tuple[float, int]],
        ] = {}
        bag_cursor: Counter[tuple[GroupKey, tuple[tuple[str, str, bool | None], ...]]] = Counter()
        for gk, g_rows in group_rows.items():
            g_bank = group_banks.get(gk)
            if not g_bank:
                continue
            mhc_class = gk[0]
            k_take = (
                min(eff_k_hard, cls2_cap)
                if (mhc_class == "II" and cls2_cap is not None)
                else eff_k_hard
            )
            bag_freq: Counter[tuple[tuple[str, str, bool | None], ...]] = Counter(
                tuple(sorted((m.groove1, m.groove2, m.grooves_on_same_chain) for m in r.mhc))
                for r in g_rows
            )
            for row in g_rows:
                al_keys = tuple(
                    dict.fromkeys((m.groove1, m.groove2, m.grooves_on_same_chain) for m in row.mhc)
                )
                al_sorted = tuple(sorted(al_keys))
                b_cache_k = (gk, al_sorted)
                ranked = bag_rank_cache.get(b_cache_k)
                if ranked is None:
                    n_al = len(al_keys)
                    log_n_al = math.log(float(max(1, n_al)))
                    scored_b: list[tuple[float, int]] = []
                    for bi in range(len(g_bank)):
                        vals = [
                            score_lut[(gk, bi, ak)] for ak in al_keys if (gk, bi, ak) in score_lut
                        ]
                        if not vals:
                            continue
                        if n_al == 1:
                            bag_s = vals[0]
                        else:
                            mv = max(vals)
                            bag_s = mv + math.log(sum(math.exp(v - mv) for v in vals)) - log_n_al
                        scored_b.append((bag_s, bi))
                    scored_b.sort(key=lambda x: x[0], reverse=True)
                    bag_rank_cache[b_cache_k] = scored_b
                    ranked = scored_b

                # Walk distinct top-ranked length-matched hard candidates without 16-peptide wrap!
                needed_for_bag = k_take * bag_freq[al_sorted]
                hard_window = min(
                    len(ranked),
                    max(needed_for_bag, k_take * 4, len(ranked) // 2),
                )
                start_cur = bag_cursor[b_cache_k]
                row_il = _il_key(row.peptide)
                picked = 0
                offset = 0
                while picked < k_take and offset < len(ranked):
                    slot = (start_cur + offset) % hard_window if offset < hard_window else offset
                    bag_s, bi = ranked[slot]
                    offset += 1
                    pid, pep, sn, sc, nt, ct = g_bank[bi]
                    if _il_key(pep) == row_il:
                        continue
                    selected.append(
                        self._make_decoy_obs(
                            row,
                            peptide=pep,
                            source_n=sn,
                            source_c=sc,
                            n_terminus=nt,
                            c_terminus=ct,
                            protein_id=pid,
                            method="hard_mined_proteome",
                            mhc_class=mhc_class,
                            loss_weight=self.hard_negative_weight,
                            count_metric=True,
                            rng=rng,
                        )
                    )
                    sel_scores.append(bag_s)
                    picked += 1
                bag_cursor[b_cache_k] = (start_cur + picked) % max(1, hard_window)

        self.record_hard_decoys(selected)
        stats = {
            "hnm_pool_mean": sum(probe_scores) / max(1, len(probe_scores)),
            "hnm_selected_mean": sum(sel_scores) / max(1, len(sel_scores)),
            "hnm_selected_count": float(len(selected)),
            "hnm_probe_pairs": float(len(probe_rows)),
            "hnm_length_buckets": float(len(group_banks)),
        }
        return selected, stats
