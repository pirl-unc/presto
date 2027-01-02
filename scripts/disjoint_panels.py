"""One panel contract for live validation and offline disjoint reports."""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any


def _metric(record: dict[str, Any], path: tuple[str, ...]) -> float | None:
    node: Any = record
    for key in path:
        if node is None:
            return None
        if not isinstance(node, dict):
            raise ValueError(f"Invalid structure at {path}")
        node = node.get(key)
    if node is None:
        return None
    return _validate(node, path)


def _validate(node: Any, path: tuple[str, ...]) -> float:
    lower = -1 if path[-1].endswith("spearman") else 0
    if isinstance(node, bool) or not isinstance(node, (float, int)) or not lower <= node <= 1:
        raise ValueError(f"Invalid metric at {path}: {node!r}")
    return float(node)


@dataclass(frozen=True)
class Panel:
    key: str
    code: str
    label: str
    baseline: float
    tool: str
    path: tuple[str, ...]
    alias: str | None = None
    reference_path: tuple[str, ...] | None = None

    def raw(self, record: dict[str, Any]) -> float | None:
        value = _metric(record, self.path)
        if self.alias:
            old = _metric(record, (*self.path[:-2], self.alias, self.path[-1]))
            if value is None:
                return old
            if old is not None and value != old:
                raise ValueError(f"Conflicting aliases for {self.code}")
        return value

    def reference(self, refs: dict[str, Any]) -> float | None:
        root, *subpath, metric = self.path
        if metric == "ppv_1to99_pres":
            metric = "ppv_1to99"
        path = self.reference_path or (root, self.tool, *subpath, metric)
        value = _metric(refs, path)
        if value is not None and value != self.baseline:
            raise ValueError(f"Unexpected pinned reference for {self.code}: {value}")
        return value


# The 2026-12-29 reference is pinned by tool as well as value. Changing
# a reference or a panel's membership requires a new comparison series.
_BA = "v16_nonoverlap_cls2_ba_val"
_TC1 = "v16_disjoint_tcell_i_val"
_TC2 = "v16_disjoint_tcell_ii_val"
_PF = "v16_peptide_family_289_disjoint_cls2"
_EL2 = "NetMHCIIpan_4_3_EL"
_BA2 = "NetMHCIIpan_4_3_BA"
_EL_PROXY = "NetMHCpan_4_2_EL_proxy"

CORE = (
    Panel(
        "i_sa",
        "sa_i",
        "Class I SA Elution 1:99",
        0.3818,
        "BigMHC_EL",
        ("v16_disjoint_elution_i_val", "ppv_1to99_pres"),
    ),
    Panel(
        "i_ma",
        "ma_i",
        "Class I MA Diploid 1:99",
        0.2458,
        "BigMHC_EL",
        ("v16_disjoint_multiallele_elution_i_val", "ppv_1to99_pres"),
    ),
    Panel(
        "ii_sa",
        "sa_ii",
        "Class II SA Elution 1:99",
        0.15,
        _EL2,
        ("v16_disjoint_elution_ii_val", "ppv_1to99_pres"),
    ),
    Panel(
        "ii_ma",
        "ma_ii",
        "Class II MA Diploid 1:99",
        0.12,
        _EL2,
        ("v16_disjoint_multiallele_elution_ii_val", "ppv_1to99_pres"),
    ),
    Panel(
        "ii_rad",
        "ba2_radio",
        "Class II BA radio IC50",
        0.6936,
        _BA2,
        (_BA, "by_assay", "ic50__competitive__radioactivity", "spearman"),
    ),
    Panel(
        "ii_flu",
        "ba2_fluor",
        "Class II BA fluor IC50",
        0.2677,
        _BA2,
        (_BA, "by_assay", "ic50__competitive__fluorescence_or_luminescence", "spearman"),
    ),
    Panel(
        "i_td50",
        "td50",
        "Jappe 2020 Class I Td50",
        0.3519,
        "NetMHCstabpan_1.0",
        ("oos_stability", "jappe_td50_disjoint", "spearman"),
        reference_path=(
            "oos_class1_stability",
            "jappe_2020_td50_n400",
            "NetMHCstabpan_1.0",
            "thalf_spearman",
        ),
    ),
    Panel(
        "cd8_cyt",
        "tc1_sf",
        "CD8+ soluble factor",
        0.6324,
        _EL_PROXY,
        (_TC1, "by_family", "soluble_factor_release", "auroc"),
        "soluble_factor",
    ),
    Panel(
        "cd8_hum",
        "tc1_human",
        "CD8+ human 8–15mer",
        0.6542,
        _EL_PROXY,
        ("v16_disjoint_tcell_i_human_8_15_val", "macro_auroc"),
    ),
    Panel(
        "cd4_cyt",
        "tc2_sf",
        "CD4+ soluble factor",
        0.6945,
        _BA2 + "_proxy",
        (_TC2, "by_family", "soluble_factor_release", "auroc"),
        "soluble_factor",
    ),
    Panel(
        "cd4_act",
        "tc2_act",
        "CD4+ activation",
        0.6263,
        _EL2 + "_proxy",
        (_TC2, "by_family", "activation_or_proliferation", "auroc"),
        "activation",
    ),
    Panel(
        "cd4_mul",
        "tc2_mult",
        "CD4+ multimer",
        0.7691,
        _EL2 + "_proxy",
        (_TC2, "by_family", "pmhc_multimer", "auroc"),
        "multimer",
    ),
)
EXTENDED = (
    *CORE,
    Panel(
        "pf289_radio",
        "pf289_radio",
        "#289 family-balanced radio IC50",
        0.5647,
        _BA2,
        (
            _PF,
            "by_assay",
            "ic50__purified/competitive_binding/radiometric",
            "fam_balanced_spearman",
        ),
        "ic50__purified_mhc/competitive_binding/radiometric",
    ),
    Panel(
        "pf289_fluor",
        "pf289_fluor",
        "#289 family-balanced fluor IC50",
        0.3001,
        _BA2,
        (
            _PF,
            "by_assay",
            "ic50__purified/competitive_binding/fluorescence_or_luminescence",
            "fam_balanced_spearman",
        ),
        "ic50__purified_mhc/competitive_binding/fluorescence_or_luminescence",
    ),
)


def panel_summary(record: dict[str, Any], sota: dict[str, Any]) -> dict[str, Any]:
    """Require the full specified cohort for each average, using unrounded ratios."""
    if sota.get("test_accessed") is True or record.get("test_accessed") is True:
        raise ValueError("Cannot score test_accessed=True as validation")
    refs = sota.get("panels") or {}
    scores: dict[str, float] = {}
    panels = {}
    for spec in EXTENDED:
        raw, ref = spec.raw(record), spec.reference(refs)
        if raw is None or ref is None:
            continue
        pct = 100 * raw / ref
        scores[spec.code] = pct
        panels[spec.code] = dict(
            label=spec.label,
            raw=round(raw, 4),
            ref_tool=spec.tool,
            ref_val=ref,
            pct_sota=round(pct, 2),
        )
    result: dict[str, Any] = {
        "n_panels": len(scores),
        "missing_panels": [p.code for p in EXTENDED if p.code not in scores],
        "panels": panels,
    }
    for cohort in (CORE, EXTENDED):
        n = len(cohort)
        values = [scores[p.code] for p in cohort if p.code in scores]
        result[f"mean{n}_pct_sota"] = (
            round(statistics.fmean(values), 2) if len(values) == n else None
        )
        result[f"median{n}_pct_sota"] = (
            round(statistics.median(values), 2) if len(values) == n else None
        )
    return result


def historical_scores(record: dict[str, Any]) -> dict[str, float | None]:
    """Respect archived two-decimal scores only if consistent with available evidence."""
    cached = (record.get("sota_14panel_summary") or {}).get("panels") or {}
    scores: dict[str, float | None] = {}
    for spec in CORE:
        entry = cached.get(spec.code) or {}
        raw = spec.raw(record)
        saved = entry.get("raw")
        pct = entry.get("pct_sota")
        if entry.get("ref_val", spec.baseline) != spec.baseline:
            raise ValueError(f"Conflicting reference for {spec.code}")
        if saved is not None:
            saved = _validate(saved, spec.path)
            if raw is not None and not math.isclose(raw, float(saved), abs_tol=0.000050001):
                raise ValueError(f"Conflicting raw score for {spec.code}")
        value = raw if raw is not None else saved
        expected = 100 * value / spec.baseline if value is not None else None
        if pct is None:
            if expected is not None:
                scores[spec.key] = expected
            continue
        # Historical summaries round raw to four decimals, pct to two.
        tolerance = 0.005001 + (0.005 / spec.baseline if raw is None else 0)
        if (
            isinstance(pct, bool)
            or not isinstance(pct, (float, int))
            or not math.isfinite(pct)
            or abs(pct) > 100 / spec.baseline + 0.005001
            or (pct < 0 and not spec.path[-1].endswith("spearman"))
            or (expected is not None and abs(expected - pct) > tolerance)
        ):
            raise ValueError(f"Invalid or conflicting cached score for {spec.code}")
        scores[spec.key] = float(pct)
    return scores
