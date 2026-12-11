"""Offline curation helper for T-cell biological context, flanks, and 4-domain MHC stalks.

Materializes ``delivery``, ``in_vivo_exposure``, ``apc_context``, ``culture_protocol``,
optional proteome flanks (``source_n``, ``source_c``, ``n_terminus``, ``c_terminus``), and
4-domain MHC ectodomains (``stalk1``, ``stalk2``) directly onto ``Observation`` records
before training, eliminating runtime ``row.provenance`` parsing inside ``Presto.forward()``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping, Sequence

from .ectodomain import ensure_4domain_mhc
from .modular import Observation
from .tcell_context_mapping import enrich_tcell_observation_context


def curate_tcell_observation(
    row: Observation,
    *,
    flank_lookup: Mapping[str, tuple[str, str, bool, bool]] | None = None,
    enrich_4domain_mhc: bool = False,
) -> Observation:
    """Return a cleanly curated T-cell ``Observation`` with typed Context fields populated."""
    curated = enrich_tcell_observation_context(row)
    ctx = curated.context
    if flank_lookup is not None and not (ctx.source_n or ctx.source_c) and curated.peptide:
        hit = flank_lookup.get(curated.peptide)
        if hit is not None:
            sn, sc, nt, ct = hit
            ctx = replace(
                ctx,
                source_n=sn or None,
                source_c=sc or None,
                n_terminus=nt,
                c_terminus=ct,
            )
            curated = replace(curated, context=ctx)
    if enrich_4domain_mhc and curated.mhc:
        curated = replace(
            curated,
            mhc=tuple(ensure_4domain_mhc(m) for m in curated.mhc),
        )
    return curated


def curate_tcell_observations(
    rows: Iterable[Observation],
    *,
    flank_lookup: Mapping[str, tuple[str, str, bool, bool]] | None = None,
    enrich_4domain_mhc: bool = False,
) -> tuple[list[Observation], dict[str, int]]:
    """Curate a stream of observations offline and return ``(curated_rows, summary_stats)``."""
    out: list[Observation] = []
    stats = {
        "total": 0,
        "delivery_populated": 0,
        "in_vivo_exposure_populated": 0,
        "apc_context_populated": 0,
        "culture_protocol_populated": 0,
        "flanks_populated": 0,
        "four_domain_mhc": 0,
    }
    for row in rows:
        c = curate_tcell_observation(
            row,
            flank_lookup=flank_lookup,
            enrich_4domain_mhc=enrich_4domain_mhc,
        )
        out.append(c)
        stats["total"] += 1
        if c.context.delivery != "unknown":
            stats["delivery_populated"] += 1
        if c.context.in_vivo_exposure is not None:
            stats["in_vivo_exposure_populated"] += 1
        if c.context.apc_context is not None:
            stats["apc_context_populated"] += 1
        if c.context.culture_protocol is not None:
            stats["culture_protocol_populated"] += 1
        if c.context.source_n or c.context.source_c:
            stats["flanks_populated"] += 1
        if c.mhc and all(m.stalk1 and m.stalk2 for m in c.mhc):
            stats["four_domain_mhc"] += 1
    return out, stats


def build_peptide_flank_lookup(
    proteome_sequences: Sequence[str],
    target_peptides: Iterable[str],
    *,
    flank_len: int = 15,
) -> dict[str, tuple[str, str, bool, bool]]:
    """Resolve exact N/C flanks & terminal flags for a set of target peptides from a proteome."""
    targets = {p for p in target_peptides if p}
    if not targets:
        return {}
    by_len: dict[int, set[str]] = {}
    for p in targets:
        by_len.setdefault(len(p), set()).add(p)
    found: dict[str, tuple[str, str, bool, bool]] = {}
    lengths = sorted(by_len)
    for seq in proteome_sequences:
        if len(found) == len(targets):
            break
        n_s = len(seq)
        for L in lengths:
            want = by_len[L]
            if not want or n_s < L:
                continue
            for i in range(n_s - L + 1):
                sub = seq[i : i + L]
                if sub in want and sub not in found:
                    sn = seq[max(0, i - flank_len) : i]
                    sc = seq[i + L : min(n_s, i + L + flank_len)]
                    found[sub] = (sn, sc, i == 0, i + L == n_s)
    return found
