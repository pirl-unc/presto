"""Post-run accounting for disjoint pools and multiple views of the same rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .preflight import format_stream_supervision_status

_CLASS_I = "class1_elution_ms"
_CLASS_II = "class2_elution_ms"
_PAIR = "cross_allele_affinity_pairs"
_ABUNDANCE = "quantitative_ms_abundance"
_Counts = Mapping[str, Any]


def _coverage(rows: int, draws: int, unique: int | None) -> dict[str, Any]:
    if rows < 0 or draws < 0 or (unique is not None and not 0 <= unique <= min(rows, draws)):
        raise ValueError(f"Inconsistent coverage counts {rows=}, {draws=}, {unique=}")
    percent = None
    if unique is not None:
        percent = round(100 * unique / rows, 2) if rows else 0.0
    return {
        "total_rows": rows,
        "total_draws": draws,
        "unique_rows_seen": unique,
        "overall_epochs": round(draws / rows, 4) if rows else 0.0,
        "unique_coverage_pct": percent,
    }


def _disjoint(*parts: _Counts) -> dict[str, Any]:
    def total(field: str) -> int:
        return sum(int(part[field]) for part in parts if part)

    return _coverage(total("total_rows"), total("total_draws"), total("unique_rows_seen"))


def summarize_coverage(
    telemetry: Mapping[str, _Counts],
    *,
    run_decks: _Counts,
    shared_unique: int | None,
    committed: Mapping[str, _Counts] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Preserve component telemetry and report one distinct count per logical stream.

    Class II samplers share rows. Only a shared mask or a committed traversal
    establishes their union when more than one sampler has drawn rows.
    """
    streams: dict[str, Any] = dict(telemetry)
    streams[_ABUNDANCE] = _disjoint(telemetry.get(_ABUNDANCE, {}), run_decks)
    pair_parts = (_PAIR + "_i", _PAIR + "_ii")
    streams[_PAIR] = _disjoint(*(telemetry.get(k, {}) for k in pair_parts))

    by_name = {
        k: v
        for k, v in streams.items()
        if k not in pair_parts and not k.startswith((_CLASS_I + "_", _CLASS_II + "_"))
    }
    first = [v for k, v in telemetry.items() if k.startswith(_CLASS_I + "_")]
    if first:
        by_name[_CLASS_I] = _disjoint(*first)
    if _CLASS_II in telemetry:
        views = [v for k, v in telemetry.items() if k == _CLASS_II or k.startswith(_CLASS_II + "_")]
        active = [v for v in views if v["total_draws"]]
        unique = shared_unique
        if unique is None and len(active) <= 1:
            unique = int(active[0]["unique_rows_seen"]) if active else 0
        by_name[_CLASS_II] = _coverage(
            int(telemetry[_CLASS_II]["total_rows"]),
            sum(int(v["total_draws"]) for v in views),
            unique,
        )

    distinct: dict[str, Any] = {}
    for name, counts in by_name.items():
        if not counts.get("total_rows") and not counts.get("total_draws"):
            continue
        rows = int(counts["total_rows"])
        unique = counts.get("unique_rows_seen")
        item = _coverage(rows, int(counts["total_draws"]), unique)
        item["pool_rows"] = item.pop("total_rows")
        distinct[name] = item
    if committed:
        distinct.update(committed)
    return streams, distinct


def reconcile_streams(staged: Mapping[str, int], distinct: Mapping[str, _Counts]) -> dict[str, Any]:
    """Do not infer unobserved loss participation from the number of samples."""
    result = {}
    for name, count in staged.items():
        draws = distinct.get(name, {}).get("total_draws", None if count else 0)
        result[name] = format_stream_supervision_status(
            staged_rows=count, drawn_rows=draws, supervised_rows=0 if draws == 0 else None
        )
    return result
