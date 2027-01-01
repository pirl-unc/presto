"""Prepare native and disjoint validation cohorts once, outside the checkpoint loop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from presto.data.arrow_pool import ArrowObservationPool
from presto.data.hitlist_v2_loader import extract_nonoverlapping_val_observations
from presto.data.modular import Observation

from . import isolated_assay_eval as assays
from .helpers import is_unit_suspect_stability_row

REQUIRED_OVERLAP_SOURCES = (
    *assays.DISJOINT_CLASS1_ELUTION_EXCL,
    *assays.DISJOINT_CLASS2_ELUTION_EXCL,
    *assays.DISJOINT_CLASS2_BA_EXCL,
    *assays.DISJOINT_CLASS1_TCELL_EXCL,
    *assays.DISJOINT_CLASS2_TCELL_EXCL,
)


class Scorer(Protocol):
    def __call__(
        self, model: Any, rows: Sequence[Any], /, *, batch_size: int
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Panel:
    key: str
    score: Scorer
    rows: Sequence[Any]
    batch_size: int = 256


def evaluate_panels(
    model: Any, panels: Sequence[Panel], *, include_empty: bool = False
) -> dict[str, Any]:
    """Standalone reports require every key. Training trajectories omit empty cohorts."""
    if len({p.key for p in panels}) != len(panels):
        raise ValueError("Duplicate validation panel key")
    results = {}
    for p in panels:
        result = p.score(model, p.rows, batch_size=p.batch_size) if p.rows else {}
        if result or include_empty:
            results[p.key] = result
    return results


def capped_rows(
    pool: ArrowObservationPool | None, cap: int | None, *, stride: bool = False
) -> list[Observation]:
    """Materialize a bounded view before releasing the underlying Arrow tables."""
    if cap is not None and cap < 0:
        raise ValueError("validation cap cannot be negative")
    if pool is None or cap == 0:
        return []
    if cap is None or len(pool) <= cap:
        return list(pool)
    step = len(pool) // cap if stride else 1
    return list(pool.view(list(range(0, len(pool), step)[:cap])))


def native_assays(streams: Mapping[str, ArrowObservationPool]) -> list[Panel]:
    stability = [
        r
        for r in capped_rows(streams.get("peptide_mhc_stability"), 8_000)
        if not is_unit_suspect_stability_row(r)
    ]
    return [
        Panel("v16_native_stability_val", assays.evaluate_native_stability_panel, stability),
        *[
            Panel(
                f"v16_native_cls{i}_ba_val",
                assays.evaluate_nonoverlap_binding_panel,
                capped_rows(streams.get(f"class{i}_quantitative_affinity"), 4096),
            )
            for i in (1, 2)
        ],
        *[
            Panel(
                f"v16_native_tcell_{tag}_val",
                assays.evaluate_native_tcell_panel,
                capped_rows(streams.get(f"class{i}_tcell_response"), 3000, stride=True),
            )
            for i, tag in ((1, "i"), (2, "ii"))
        ],
    ]


def cysteine_binders(pool: ArrowObservationPool | None) -> list[Observation]:
    return [
        r
        for r in capped_rows(pool, 20_000)
        if r.value is not None
        and float(r.value) <= 500.0
        and r.qualifier in ("=", "<", "<=")
        and r.mhc
    ][:2000]


def disjoint_assays(
    streams: Mapping[str, ArrowObservationPool], *, include_human_subset: bool = False
) -> list[Panel]:
    ba = extract_nonoverlapping_val_observations(
        streams.get("class2_quantitative_affinity"),
        excluded_tool_tags=assays.DISJOINT_CLASS2_BA_EXCL,
        max_rows=4096,
    )
    panels = [Panel("v16_nonoverlap_cls2_ba_val", assays.evaluate_nonoverlap_binding_panel, ba)]
    for stream, tag, exclusions, cap in (
        ("class1_tcell_response", "i", assays.DISJOINT_CLASS1_TCELL_EXCL, 4096),
        ("class2_tcell_response", "ii", assays.DISJOINT_CLASS2_TCELL_EXCL, 8192),
    ):
        rows = extract_nonoverlapping_val_observations(
            streams.get(stream), excluded_tool_tags=exclusions, max_rows=cap
        )
        panels.append(
            Panel(f"v16_disjoint_tcell_{tag}_val", assays.evaluate_native_tcell_panel, rows)
        )
        if tag == "i" and include_human_subset:
            human = [
                r
                for r in rows
                if r.mhc
                and r.mhc[0].species1 == "Homo sapiens"
                and 8 <= len(r.peptide.strip()) <= 15
            ]
            panels.append(
                Panel(
                    "v16_disjoint_tcell_i_human_8_15_val", assays.evaluate_native_tcell_panel, human
                )
            )
    return panels


def native_elution(first: Any, second: Any, sampler: Any, *, seed: int) -> list[Panel]:
    panels = []
    for tag, pool, offset in (("i", first, 101), ("ii", second, 202)):
        rows = assays.build_v16_largen_elution_suite(
            pool, sampler, max_alleles=15, max_pos_per_allele=120, k_neg=99, seed=seed + offset
        )
        panels.append(
            Panel(f"v16_largen_elution_{tag}_val", assays.evaluate_largen_elution_suite, rows, 1024)
        )
    for tag, pool, n, min_pos, offset in (("i", first, 12, 30, 303), ("ii", second, 8, 20, 404)):
        rows = assays.build_v16_multiallele_elution_suite(
            pool,
            sampler,
            max_bags=n,
            max_pos_per_bag=100,
            min_pos_per_bag=min_pos,
            k_neg=99,
            seed=seed + offset,
        )
        panels.append(
            Panel(
                f"v16_multiallele_elution_{tag}_val",
                assays.evaluate_multiallele_elution_suite,
                rows,
                512,
            )
        )
    return panels


def disjoint_elution(
    first: Any, second: Any, sampler: Any, *, single_batch: int, multi_batch: int
) -> list[Panel]:
    specs = assays.DISJOINT_ELUTION_SUITE_SPECS
    panels = []
    cohorts = (("i", first), ("ii", second))
    for tag, pool in cohorts:
        rows = assays.build_v16_largen_elution_suite(pool, sampler, **specs[f"sa_{tag}"])
        panels.append(
            Panel(
                f"v16_disjoint_elution_{tag}_val",
                assays.evaluate_largen_elution_suite,
                rows,
                single_batch,
            )
        )
    for tag, pool in cohorts:
        rows = assays.build_v16_multiallele_elution_suite(pool, sampler, **specs[f"ma_{tag}"])
        panels.append(
            Panel(
                f"v16_disjoint_multiallele_elution_{tag}_val",
                assays.evaluate_multiallele_elution_suite,
                rows,
                multi_batch,
            )
        )
    return panels


def diagnostic_panels(
    apc: Sequence[Observation], registers: Sequence[Any], binders: Sequence[Observation]
) -> list[Panel]:
    from . import contrasts

    return [
        Panel("apc_contrast_val", contrasts.evaluate_v8_apc_contrast_suite, apc),
        Panel(
            "v16_structural_registers_val",
            contrasts.evaluate_v8_structural_registers,
            registers,
            128,
        ),
        Panel("cysteine_debiasing_gate", contrasts.evaluate_v8_cysteine_debiasing_gate, binders),
    ]


def log_panel_scores(step: int, scores: Mapping[str, dict[str, Any]]) -> None:
    """Keep progress logs compact. Full breakdowns are in the trajectory."""
    for key, result in scores.items():
        metrics = " ".join(f"{k}={v}" for k, v in result.items() if isinstance(v, (float, int)))
        print(f"[v6] step={step} {key} {metrics or 'see trajectory'}", flush=True)
