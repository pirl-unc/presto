"""Compact O(1) Human Proteome Thymic Central Tolerance Index (`HumanThymicIndex`).

Models negative thymic T-cell selection against the reviewed human reference proteome
(UniProtKB/Swiss-Prot) using:
  - Exact 6-mer bitset (`20^6 = 64,000,000` bits = 8 MB; 0.00% false-positive rate)
  - Deterministic Kirsch-Mitzenmacher 8-mer & 9-mer Bloom filters (`2^27` bits = 16 MB each,
    `k = 7` hashes; ~0.26% FPR at ~10.7M reviewed human peptides; <0.2s load from `.npz`)

Produces 4 strictly `[0, 1]` peptide-intrinsic foreignness features (higher = more foreign /
less thymically deleted; zero MHC, zero assay track, zero training-label dependence):
  1. `foreign_9mer`: `1.0` if no 9-mer window matches the human proteome, else `0.0`
  2. `foreign_8mer`: `1.0` if no 8-mer window matches the human proteome, else `0.0`
  3. `foreign_6mer_frac`: fraction of sliding 6-mers absent from the human proteome
  4. `foreign_mid6`: `1.0` if the central TCR-facing 6-mer is absent from the human proteome
"""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Iterable

import numpy as np

_LOGGER = logging.getLogger(__name__)

_AA20 = "ACDEFGHIKLMNPQRSTVWY"
_AA_MAP = {ch: idx for idx, ch in enumerate(_AA20)}
_EXACT_6MER_BITS = 20**6  # 64,000,000 bits -> 8,000,000 bytes
_EXACT_6MER_BYTES = _EXACT_6MER_BITS // 8
_BLOOM_POW2 = 27  # 2^27 = 134,217,728 bits -> 16,777,216 bytes (16 MB)
_BLOOM_BITS = 1 << _BLOOM_POW2
_BLOOM_MASK = _BLOOM_BITS - 1
_BLOOM_BYTES = _BLOOM_BITS // 8
_BLOOM_K = 7
_U64_MASK = (1 << 64) - 1

THYMIC_FEATURE_DIM = 4


def _encode_kmer_int(kmer: str) -> int | None:
    val = 0
    for ch in kmer:
        code = _AA_MAP.get(ch)
        if code is None:
            return None
        val = val * 20 + code
    return val


def _bloom_hashes(code: int) -> tuple[int, int]:
    """Deterministic splitmix64 pair `(h1, h2)` for Kirsch-Mitzenmacher Bloom hashing."""
    x = (code + 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    h1 = (x ^ (x >> 31)) & _BLOOM_MASK

    y = (code ^ 0xD6E8FEB86659FD93) & _U64_MASK
    y = ((y ^ (y >> 32)) * 0xD6E8FEB86659FD93) & _U64_MASK
    y = ((y ^ (y >> 32)) * 0xD6E8FEB86659FD93) & _U64_MASK
    h2 = ((y ^ (y >> 32)) | 1) & _BLOOM_MASK
    return h1, h2


def _bloom_add_codes(buf: np.ndarray, codes: np.ndarray) -> None:
    if codes.size == 0:
        return
    u = codes.astype(np.uint64, copy=False)
    x = u + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h1 = (x ^ (x >> np.uint64(31))) & np.uint64(_BLOOM_MASK)

    y = u ^ np.uint64(0xD6E8FEB86659FD93)
    y = (y ^ (y >> np.uint64(32))) * np.uint64(0xD6E8FEB86659FD93)
    y = (y ^ (y >> np.uint64(32))) * np.uint64(0xD6E8FEB86659FD93)
    h2 = ((y ^ (y >> np.uint64(32))) | np.uint64(1)) & np.uint64(_BLOOM_MASK)

    for i in range(_BLOOM_K):
        pos = (h1 + np.uint64(i) * h2) & np.uint64(_BLOOM_MASK)
        byte_idx = (pos >> np.uint64(3)).astype(np.int64)
        bit_mask = np.uint8(1) << (pos & np.uint64(7)).astype(np.uint8)
        np.bitwise_or.at(buf, byte_idx, bit_mask)


class HumanThymicIndex:
    """Fast O(1) human reference proteome 6/8/9-mer thymic self-tolerance index."""

    def __init__(
        self,
        bits6: np.ndarray,
        bloom8: np.ndarray,
        bloom9: np.ndarray,
        *,
        source_label: str = "swissprot_human",
        num_proteins: int = 0,
    ):
        self.bits6 = np.ascontiguousarray(bits6, dtype=np.uint8)
        self.bloom8 = np.ascontiguousarray(bloom8, dtype=np.uint8)
        self.bloom9 = np.ascontiguousarray(bloom9, dtype=np.uint8)
        self.source_label = str(source_label)
        self.num_proteins = int(num_proteins)
        self._cache: dict[str, tuple[float, float, float, float]] = {}

    @classmethod
    def from_sequences(
        cls,
        sequences: Iterable[str],
        *,
        source_label: str = "custom",
    ) -> HumanThymicIndex:
        bits6 = np.zeros(_EXACT_6MER_BYTES, dtype=np.uint8)
        bloom8 = np.zeros(_BLOOM_BYTES, dtype=np.uint8)
        bloom9 = np.zeros(_BLOOM_BYTES, dtype=np.uint8)
        lut = np.full(128, -1, dtype=np.int16)
        for ch, idx in _AA_MAP.items():
            lut[ord(ch)] = idx
        n_prot = 0
        c8_chunks: list[np.ndarray] = []
        c9_chunks: list[np.ndarray] = []
        c8_total = 0

        def _flush_bloom() -> None:
            nonlocal c8_total
            if c8_chunks:
                _bloom_add_codes(bloom8, np.concatenate(c8_chunks))
                c8_chunks.clear()
            if c9_chunks:
                _bloom_add_codes(bloom9, np.concatenate(c9_chunks))
                c9_chunks.clear()
            c8_total = 0

        for raw in sequences:
            seq = str(raw).strip().upper()
            if len(seq) < 6:
                continue
            n_prot += 1
            arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
            codes = lut[np.minimum(arr, 127)]
            valid = codes >= 0
            L = len(codes)
            # Vectorized rolling base-20 encoding for k=6, 8, 9
            if L >= 6:
                v6 = valid[:-5] & valid[1:-4] & valid[2:-3] & valid[3:-2] & valid[4:-1] & valid[5:]
                if v6.any():
                    c6 = (
                        codes[:-5][v6].astype(np.int64) * 3200000
                        + codes[1:-4][v6].astype(np.int64) * 160000
                        + codes[2:-3][v6].astype(np.int64) * 8000
                        + codes[3:-2][v6].astype(np.int64) * 400
                        + codes[4:-1][v6].astype(np.int64) * 20
                        + codes[5:][v6].astype(np.int64)
                    )
                    np.bitwise_or.at(bits6, c6 >> 3, (1 << (c6 & 7)).astype(np.uint8))
            if L >= 8:
                v8 = (
                    valid[:-7]
                    & valid[1:-6]
                    & valid[2:-5]
                    & valid[3:-4]
                    & valid[4:-3]
                    & valid[5:-2]
                    & valid[6:-1]
                    & valid[7:]
                )
                if v8.any():
                    c8 = (
                        codes[:-7][v8].astype(np.uint64) * np.uint64(1280000000)
                        + codes[1:-6][v8].astype(np.uint64) * np.uint64(64000000)
                        + codes[2:-5][v8].astype(np.uint64) * np.uint64(3200000)
                        + codes[3:-4][v8].astype(np.uint64) * np.uint64(160000)
                        + codes[4:-3][v8].astype(np.uint64) * np.uint64(8000)
                        + codes[5:-2][v8].astype(np.uint64) * np.uint64(400)
                        + codes[6:-1][v8].astype(np.uint64) * np.uint64(20)
                        + codes[7:][v8].astype(np.uint64)
                    )
                    c8_chunks.append(c8)
                    c8_total += int(c8.size)
            if L >= 9:
                v9 = (
                    valid[:-8]
                    & valid[1:-7]
                    & valid[2:-6]
                    & valid[3:-5]
                    & valid[4:-4]
                    & valid[5:-3]
                    & valid[6:-2]
                    & valid[7:-1]
                    & valid[8:]
                )
                if v9.any():
                    c9 = (
                        codes[:-8][v9].astype(np.uint64) * np.uint64(25600000000)
                        + codes[1:-7][v9].astype(np.uint64) * np.uint64(1280000000)
                        + codes[2:-6][v9].astype(np.uint64) * np.uint64(64000000)
                        + codes[3:-5][v9].astype(np.uint64) * np.uint64(3200000)
                        + codes[4:-4][v9].astype(np.uint64) * np.uint64(160000)
                        + codes[5:-3][v9].astype(np.uint64) * np.uint64(8000)
                        + codes[6:-2][v9].astype(np.uint64) * np.uint64(400)
                        + codes[7:-1][v9].astype(np.uint64) * np.uint64(20)
                        + codes[8:][v9].astype(np.uint64)
                    )
                    c9_chunks.append(c9)
            if c8_total >= 500_000:
                _flush_bloom()
        _flush_bloom()
        return cls(bits6, bloom8, bloom9, source_label=source_label, num_proteins=n_prot)

    @classmethod
    def from_fasta(
        cls,
        fasta_path: str | Path,
        *,
        swissprot_only: bool = True,
    ) -> HumanThymicIndex:
        seqs: list[str] = []
        buf: list[str] = []
        keep = True
        with Path(fasta_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(">"):
                    if buf and keep:
                        seqs.append("".join(buf))
                    buf.clear()
                    keep = (not swissprot_only) or line.startswith(">sp|")
                elif keep:
                    buf.append(line.strip())
            if buf and keep:
                seqs.append("".join(buf))
        label = "swissprot_human" if swissprot_only else "uniprot_human"
        return cls.from_sequences(seqs, source_label=label)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            bits6=self.bits6,
            bloom8=self.bloom8,
            bloom9=self.bloom9,
            meta=np.array([self.source_label, str(self.num_proteins)]),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> HumanThymicIndex:
        with np.load(Path(path), allow_pickle=False) as z:
            meta = z["meta"]
            return cls(
                z["bits6"],
                z["bloom8"],
                z["bloom9"],
                source_label=str(meta[0]),
                num_proteins=int(meta[1]),
            )

    def has_6mer(self, kmer: str) -> bool:
        code = _encode_kmer_int(kmer)
        if code is None:
            return False
        return bool((int(self.bits6[code >> 3]) >> (code & 7)) & 1)

    def _has_bloom(self, buf: np.ndarray, kmer: str) -> bool:
        code = _encode_kmer_int(kmer)
        if code is None:
            return False
        h1, h2 = _bloom_hashes(code)
        for i in range(_BLOOM_K):
            pos = (h1 + i * h2) & _BLOOM_MASK
            if not ((int(buf[pos >> 3]) >> (pos & 7)) & 1):
                return False
        return True

    def has_8mer(self, kmer: str) -> bool:
        return self._has_bloom(self.bloom8, kmer)

    def has_9mer(self, kmer: str) -> bool:
        return self._has_bloom(self.bloom9, kmer)

    def foreignness_features(self, peptide: str) -> tuple[float, float, float, float]:
        """Return `(foreign_9mer, foreign_8mer, foreign_6mer_frac, foreign_mid6)` in `[0, 1]`."""
        pep = str(peptide).upper()
        cached = self._cache.get(pep)
        if cached is not None:
            return cached
        L = len(pep)
        hit9 = L >= 9 and any(self.has_9mer(pep[i : i + 9]) for i in range(L - 8))
        hit8 = L >= 8 and any(self.has_8mer(pep[i : i + 8]) for i in range(L - 7))
        if L >= 6:
            n6 = L - 5
            frac6 = sum(1 for i in range(n6) if self.has_6mer(pep[i : i + 6])) / n6
            mid = (L - 6) // 2
            hit_mid6 = self.has_6mer(pep[mid : mid + 6])
        else:
            frac6 = 0.0
            hit_mid6 = False
        feat = (
            0.0 if hit9 else 1.0,
            0.0 if hit8 else 1.0,
            1.0 - frac6,
            0.0 if hit_mid6 else 1.0,
        )
        if len(self._cache) < 200_000:
            self._cache[pep] = feat
        return feat


_DEFAULT_INDEX_CANDIDATES = (
    Path.home() / ".cache" / "presto" / "human_thymic_index_v1.npz",
    Path(__file__).resolve().parent.parent / "data" / "reference" / "human_thymic_index_v1.npz",
    Path("/content/presto_thymic/human_thymic_index_v1.npz"),
)
_DEFAULT_FASTA_CANDIDATES = (
    Path.home() / ".hitlist" / "uniprot" / "human" / "2015_10" / "uniprot-human-2015_10.fasta",
)
_WARNED_MISSING_INDEX = False


@lru_cache(maxsize=1)
def get_default_human_thymic_index() -> HumanThymicIndex | None:
    """Locate or lazily load the compact human SwissProt thymic self-tolerance index."""
    env_path = os.environ.get("PRESTO_THYMIC_INDEX_PATH")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(_DEFAULT_INDEX_CANDIDATES)
    for path in candidates:
        if path.is_file():
            try:
                return HumanThymicIndex.load(path)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to load HumanThymicIndex from %s: %s", path, exc)
    for fasta in _DEFAULT_FASTA_CANDIDATES:
        if fasta.is_file():
            try:
                idx = HumanThymicIndex.from_fasta(fasta, swissprot_only=True)
                cache_path = Path.home() / ".cache" / "presto" / "human_thymic_index_v1.npz"
                idx.save(cache_path)
                return idx
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to build HumanThymicIndex from %s: %s", fasta, exc)
    global _WARNED_MISSING_INDEX
    if not _WARNED_MISSING_INDEX:
        _WARNED_MISSING_INDEX = True
        _LOGGER.warning(
            "HumanThymicIndex `.npz` not found (set PRESTO_THYMIC_INDEX_PATH); "
            "thymic tolerance features will evaluate as neutral zeros."
        )
    return None


def thymic_foreignness_vector(
    peptide: str,
    index: HumanThymicIndex | None = None,
) -> tuple[float, float, float, float]:
    """Return 4-tuple of `[0, 1]` thymic foreignness features (zeros if index unavailable)."""
    idx = index if index is not None else get_default_human_thymic_index()
    if idx is None:
        return (0.0, 0.0, 0.0, 0.0)
    return idx.foreignness_features(peptide)
