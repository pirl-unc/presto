"""Class II binding-core bootstrap helpers (100% experimental data, zero external predictors).

Provides three independent, composable mechanisms for accelerating open-ended Class II
(11–42mer) binding-core alignment:
  1. ``build_nested_set_annotations``: extracts experimental nested-set core intersections
     and overlapping sister pairs purely from monoallelic training Class II MS elution data.
  2. ``load_crystal_register_observations``: loads embargo-clean, X-ray-verified PDB Class II
     crystal structures carrying ``provenance["crystal_register"]``.
  3. ``sample_class2_curriculum``: short-length (11–14mer) warm-up curriculum that smoothly
     anneals back to the natural 11–42mer distribution.
"""

from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
from typing import Callable, Sequence

from ..data.ectodomain import ensure_4domain_mhc
from ..data.modular import Observation


def build_nested_set_annotations(
    rows: Sequence[Observation],
    *,
    kmer_len: int = 9,
    min_set_size: int = 2,
    max_core_frac: float = 0.85,
) -> tuple[list[Observation], list[tuple[Observation, Observation]]]:
    """Discover experimental nested-set core overlaps purely from training MS ligands.

    Two or more monoallelic training ligands on the SAME ``(groove1, groove2)`` allele that
    share a ``>= kmer_len`` contiguous substring form a nested set. Their maximal shared
    intersection across the set pins down the experimental cathepsin-protected binding core
    without any hardcoded 9-mer slicer or external predictor.

    Returns:
      - ``annotated_rows``: copies of ``rows`` with ``provenance["nested_core_span"]``
        (``[start, end]``) and ``provenance["nested_set_id"]`` attached whenever the nested-set
        intersection is strictly narrower than the full peptide.
      - ``sister_pairs``: ``(obs_a, obs_b)`` pairs of distinct peptides from the same nested
        set on the same allele (for length-invariant ``log10_kd`` consistency).
    """
    # Group row indices by exact monoallelic MHC groove
    by_allele: dict[tuple[str, str], list[int]] = {}
    for idx, row in enumerate(rows):
        if len(row.mhc) != 1 or row.value is None or float(row.value) < 0.5:
            continue
        pep = row.peptide
        if len(pep) < kmer_len + 1:
            continue
        ak = (row.mhc[0].groove1, row.mhc[0].groove2)
        by_allele.setdefault(ak, []).append(idx)

    # Map row index -> (nested_set_id, [start, end])
    row_core: dict[int, tuple[str, list[int]]] = {}
    sister_pairs: list[tuple[Observation, Observation]] = []
    set_counter = 0

    for _ak, idxs in by_allele.items():
        if len(idxs) < min_set_size:
            continue
        # Deduplicate peptides within this allele while preserving row indices
        pep_to_idxs: dict[str, list[int]] = {}
        for i in idxs:
            pep_to_idxs.setdefault(rows[i].peptide, []).append(i)
        if len(pep_to_idxs) < min_set_size:
            continue

        # Fast k-mer inverted index to find overlapping nested sets in O(N * L)
        kmer_to_peps: dict[str, set[str]] = {}
        for pep in pep_to_idxs:
            for s0 in range(len(pep) - kmer_len + 1):
                kmer_to_peps.setdefault(pep[s0 : s0 + kmer_len], set()).add(pep)

        # Union-Find over peptides sharing a >= kmer_len substring on the same allele
        parent: dict[str, str] = {p: p for p in pep_to_idxs}

        def _find(x: str, pmap: dict[str, str] = parent) -> str:
            while pmap[x] != x:
                pmap[x] = pmap[pmap[x]]
                x = pmap[x]
            return x

        for pset in kmer_to_peps.values():
            if len(pset) < 2:
                continue
            it = iter(pset)
            r0 = _find(next(it))
            for p in it:
                rp = _find(p)
                if rp != r0:
                    parent[rp] = r0

        clusters: dict[str, list[str]] = {}
        for p in pep_to_idxs:
            clusters.setdefault(_find(p), []).append(p)

        for peps in clusters.values():
            if len(peps) < min_set_size:
                continue
            # Find the longest common substring shared by the cluster (or anchor k-mer consensus)
            shortest = min(peps, key=len)
            best_sub = ""
            # Check substrings of shortest peptide from longest down to kmer_len
            for sub_len in range(len(shortest), kmer_len - 1, -1):
                found = ""
                for s0 in range(len(shortest) - sub_len + 1):
                    cand = shortest[s0 : s0 + sub_len]
                    if all(cand in p for p in peps):
                        found = cand
                        break
                if found:
                    best_sub = found
                    break
            if not best_sub:
                # Fallback: pick the most frequent k-mer shared by >= 2 peptides in the cluster
                best_cnt = 0
                for s0 in range(len(shortest) - kmer_len + 1):
                    cand = shortest[s0 : s0 + kmer_len]
                    cnt = sum(1 for p in peps if cand in p)
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_sub = cand
                if best_cnt < min_set_size:
                    continue

            set_counter += 1
            sid = f"ns_{set_counter}"
            cluster_obs: list[Observation] = []
            for p in peps:
                pos = p.find(best_sub)
                if pos < 0:
                    continue
                span = [pos, pos + len(best_sub)]
                use_mask = (len(best_sub) / float(len(p))) <= float(max_core_frac)
                for ri in pep_to_idxs[p]:
                    if use_mask:
                        row_core[ri] = (sid, span)
                    cluster_obs.append(rows[ri])
            # Record representative distinct-length sister pairs for consistency loss
            if len(cluster_obs) >= 2:
                cluster_obs.sort(key=lambda o: len(o.peptide))
                lo, hi = cluster_obs[0], cluster_obs[-1]
                if lo.peptide != hi.peptide:
                    lo_prov = dict(lo.provenance or {})
                    hi_prov = dict(hi.provenance or {})
                    lo_prov["nested_set_id"] = sid
                    hi_prov["nested_set_id"] = sid
                    sister_pairs.append(
                        (replace(lo, provenance=lo_prov), replace(hi, provenance=hi_prov))
                    )

    annotated: list[Observation] = []
    for idx, row in enumerate(rows):
        info = row_core.get(idx)
        if info is None:
            annotated.append(row)
        else:
            sid, span = info
            prov = dict(row.provenance or {})
            prov["nested_set_id"] = sid
            prov["nested_core_span"] = span
            annotated.append(replace(row, provenance=prov))
    return annotated, sister_pairs


def load_crystal_register_observations(path: Path) -> list[Observation]:
    """Load embargo-clean X-ray PDB Class II crystal register observations."""
    out: list[Observation] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obs = Observation.from_dict(json.loads(line))
            if obs.split not in ("train", ""):
                continue
            if obs.mhc:
                obs = replace(obs, mhc=tuple(ensure_4domain_mhc(m) for m in obs.mhc))
            out.append(obs)
    return out


def sample_class2_curriculum(
    pool_short: Sequence[Observation],
    pool_long: Sequence[Observation],
    k: int,
    rng: random.Random,
    *,
    step: int,
    warmup_steps: int,
    start_short_frac: float = 0.65,
    draw_fn: Callable[[Sequence[Observation], int], list[Observation]] | None = None,
) -> list[Observation]:
    """Sample Class II ligands with a short-length (11–14mer) warm-up curriculum."""

    def _draw(seq: Sequence[Observation], n_req: int) -> list[Observation]:
        if not seq or n_req <= 0:
            return []
        if draw_fn is not None:
            return draw_fn(seq, n_req)
        return [seq[rng.randrange(len(seq))] for _ in range(n_req)]

    if not pool_short:
        return _draw(pool_long, k)
    if not pool_long:
        return _draw(pool_short, k)
    nat_frac = float(len(pool_short)) / float(len(pool_short) + len(pool_long))
    prog = min(1.0, float(max(0, step)) / float(max(1, warmup_steps)))
    eff_frac = float(start_short_frac) * (1.0 - prog) + nat_frac * prog
    n_short = max(0, min(k, int(round(k * eff_frac))))
    n_long = k - n_short
    out = _draw(pool_short, n_short)
    out.extend(_draw(pool_long, n_long))
    return out


__all__ = [
    "build_nested_set_annotations",
    "load_crystal_register_observations",
    "sample_class2_curriculum",
]
