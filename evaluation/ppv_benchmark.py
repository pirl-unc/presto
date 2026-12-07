"""Canonical PPV@k and per-allele percentile-rank MS elution benchmark (#184).

Evaluates epitope prioritization (e.g., selecting the top-k = 10, 25, 50, 100, N_pos
candidates) when ranking by per-allele percentile rank (`%Rank`) or raw scores across
mechanistic axes:
  - `presentation` (`pres_no_ms`, presentation without MS bias)
  - `obs` (full elution observation logit including MS response)
  - `affinity` (`bind` / `-log10 IC50`)
  - `processing` (`proc` antigen processing supply)

Supports stratified evaluation across distinct negative classes (random human proteome
decoys, same-protein abundance-matched negatives, affinity/rank-matched negatives, and
APC/multi-allele cell-line negatives) and realistic prevalence ratios (`1:1`, `1:9`,
`1:19`, `1:99`, `1:999`), without ever duplicating negatives.
"""

from __future__ import annotations

import gzip
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..training.holdout_eval import auprc, auroc

STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
DEFAULT_KS: tuple[int, ...] = (10, 25, 50, 100)
DEFAULT_RATIOS: tuple[int, ...] = (1, 9, 19, 99)


def il_key(peptide: str) -> str:
    """Canonical MS-isobaric I/L equivalence key (matches Hitlist #1038 / Presto #181)."""
    return str(peptide or "").strip().upper().replace("I", "L")


@dataclass(frozen=True)
class ProteomePeptide:
    """One proteome-sampled peptide with exact source protein flanks."""

    peptide: str
    source_n: str
    source_c: str
    n_terminus: bool
    c_terminus: bool
    protein_id: str
    position: int


def iter_fasta_proteins(fasta_path: Path) -> Iterable[tuple[str, str]]:
    """Stream `(protein_id, sequence)` records from plain or gzipped FASTA."""
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    header: str | None = None
    chunks: list[str] = []
    with opener(fasta_path, "rt", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None and chunks:
                    yield header, "".join(chunks).upper()
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header is not None and chunks:
            yield header, "".join(chunks).upper()


def sample_proteome_decoys(
    fasta_path: Path,
    *,
    lengths: Sequence[int],
    n_per_length: int,
    excluded_peptides: Iterable[str] = (),
    excluded_il_keys: Iterable[str] = (),
    flank_width: int = 15,
    seed: int = 42,
    max_attempts_per_peptide: int = 50,
) -> list[ProteomePeptide]:
    """Sample unique proteome peptides + real flanks disjoint from protected/positive sets.

    Excludes both exact matches in ``excluded_peptides`` and I/L-equivalent matches in
    ``excluded_il_keys`` (so no sampled decoy ever collides with a measured MS positive
    or its I/L twin).
    """
    if n_per_length <= 0:
        return []
    proteins = [
        (pid, seq) for pid, seq in iter_fasta_proteins(fasta_path) if len(seq) >= min(lengths)
    ]
    if not proteins:
        raise ValueError(f"No usable protein sequences found in {fasta_path}")

    excl_exact = {str(p).strip().upper() for p in excluded_peptides if p}
    excl_il = {il_key(p) for p in excluded_il_keys if p}
    rng = np.random.default_rng(seed)

    # Weight proteins proportionally to sequence length so sampling is uniform over residues.
    weights = np.array([len(seq) for _, seq in proteins], dtype=np.float64)
    weights /= weights.sum()

    out: list[ProteomePeptide] = []
    seen_exact: set[str] = set()
    for length in lengths:
        eligible_idx = [i for i, (_, s) in enumerate(proteins) if len(s) >= length]
        if not eligible_idx:
            raise ValueError(f"No proteins of length >= {length} in {fasta_path}")
        sub_w = np.array([len(proteins[i][1]) - length + 1 for i in eligible_idx], dtype=np.float64)
        sub_w /= sub_w.sum()

        collected = 0
        attempts = 0
        limit = max(n_per_length * max_attempts_per_peptide, 1000)
        while collected < n_per_length and attempts < limit:
            attempts += 1
            p_idx = eligible_idx[int(rng.choice(len(eligible_idx), p=sub_w))]
            pid, seq = proteins[p_idx]
            pos = int(rng.integers(0, len(seq) - length + 1))
            pep = seq[pos : pos + length]
            if pep in seen_exact or pep in excl_exact or il_key(pep) in excl_il:
                continue
            if not set(pep).issubset(STANDARD_AA):
                continue
            flank_n = seq[max(0, pos - flank_width) : pos]
            flank_c = seq[pos + length : pos + length + flank_width]
            flank_n = "".join(ch for ch in flank_n if ch in STANDARD_AA)
            flank_c = "".join(ch for ch in flank_c if ch in STANDARD_AA)
            seen_exact.add(pep)
            out.append(
                ProteomePeptide(
                    peptide=pep,
                    source_n=flank_n,
                    source_c=flank_c,
                    n_terminus=(pos == 0),
                    c_terminus=(pos + length == len(seq)),
                    protein_id=pid,
                    position=pos,
                )
            )
            collected += 1
    return out


@dataclass
class PercentileRankCalibrator:
    """Per-allele empirical CDF calibrator producing `%Rank` in `(0, 100]` (smaller = better)."""

    # Mapping: (allele, axis) -> sorted 1D float64 background scores (ascending)
    sorted_backgrounds: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def add_background(self, allele: str, axis: str, scores: Sequence[float] | np.ndarray) -> None:
        arr = np.asarray(scores, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError(f"Empty finite background for ({allele!r}, {axis!r})")
        self.sorted_backgrounds[(str(allele), str(axis))] = np.sort(arr)

    def percentile_rank(
        self,
        allele: str,
        axis: str,
        values: Sequence[float] | np.ndarray,
        *,
        higher_is_better: bool = True,
    ) -> np.ndarray:
        """Compute `%Rank` in `(0, 100]` against the allele's proteome background.

        Uses mid-rank `(n_strictly_better + 0.5 * n_equal + 0.5) / (N + 1) * 100`
        so extreme top candidates receive strictly positive `%Rank` and ties are symmetric.
        """
        key = (str(allele), str(axis))
        if key not in self.sorted_backgrounds:
            raise KeyError(f"No calibrated background registered for {key}")
        bg = self.sorted_backgrounds[key]
        n_bg = float(bg.size)
        vals = np.asarray(values, dtype=np.float64)
        if higher_is_better:
            # Count background items strictly greater than v, plus half of ties.
            idx_right = np.searchsorted(bg, vals, side="right")
            idx_left = np.searchsorted(bg, vals, side="left")
            n_strictly_better = n_bg - idx_right
            n_equal = idx_right - idx_left
        else:
            # Lower value is better (e.g., log10 IC50 nM).
            idx_left = np.searchsorted(bg, vals, side="left")
            idx_right = np.searchsorted(bg, vals, side="right")
            n_strictly_better = idx_left
            n_equal = idx_right - idx_left
        rank_pct = 100.0 * (n_strictly_better + 0.5 * n_equal + 0.5) / (n_bg + 1.0)
        return np.clip(rank_pct, 100.0 / (n_bg + 1.0), 100.0)

    def bag_min_percentile_rank(
        self,
        alleles: Sequence[str],
        axis: str,
        per_allele_scores: Mapping[str, float],
        *,
        higher_is_better: bool = True,
    ) -> float:
        """Best (minimum) `%Rank` across alleles in a multi-allele cell-line bag."""
        ranks = [
            float(
                self.percentile_rank(
                    a, axis, [per_allele_scores[a]], higher_is_better=higher_is_better
                )[0]
            )
            for a in alleles
            if a in per_allele_scores and (str(a), str(axis)) in self.sorted_backgrounds
        ]
        if not ranks:
            raise ValueError(
                f"No calibrated alleles available for bag {alleles!r} on axis {axis!r}"
            )
        return min(ranks)

    def to_dict(self) -> dict[str, Any]:
        return {
            f"{allele}||{axis}": arr.tolist()
            for (allele, axis), arr in sorted(self.sorted_backgrounds.items())
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Sequence[float]]) -> "PercentileRankCalibrator":
        cal = cls()
        for key, vals in payload.items():
            allele, axis = key.split("||", 1)
            cal.add_background(allele, axis, vals)
        return cal


def tie_aware_ppv_at_k(
    labels: np.ndarray,
    scores: np.ndarray,
    k: int,
    *,
    higher_is_better: bool = True,
) -> tuple[float, float]:
    """Return exact tie-averaged `(ppv@k, recall@k)` for selecting the top-`k` items.

    If ties cross the boundary at rank `k`, items strictly ahead of the boundary are
    counted in full and the remaining slots are filled with the exact expected positive
    rate among the tied boundary group (eliminating arbitrary sort-order bias).
    """
    n = int(labels.size)
    if n == 0 or k <= 0:
        return math.nan, math.nan
    k_eff = min(int(k), n)
    order_scores = scores if higher_is_better else -scores
    order = np.argsort(-order_scores, kind="mergesort")
    sorted_s = order_scores[order]
    sorted_y = labels[order].astype(np.float64)

    boundary_score = sorted_s[k_eff - 1]
    strict_mask = sorted_s > boundary_score
    tie_mask = sorted_s == boundary_score

    n_strict = int(np.sum(strict_mask))
    pos_strict = float(np.sum(sorted_y[strict_mask]))
    rem = k_eff - n_strict
    tie_y = sorted_y[tie_mask]
    expected_pos = (
        pos_strict + rem * float(np.mean(tie_y)) if rem > 0 and tie_y.size > 0 else pos_strict
    )

    total_pos = float(np.sum(sorted_y))
    ppv = expected_pos / float(k_eff)
    recall = expected_pos / total_pos if total_pos > 0 else math.nan
    return ppv, recall


def partial_auroc(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float = 0.1,
    higher_is_better: bool = True,
) -> float | None:
    """Normalized partial AUROC for FPR <= `max_fpr` (NetMHCpan 4.1 `AUC0.1`, in `[0, 1]`)."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size) - n_pos
    if n_pos == 0 or n_neg == 0 or max_fpr <= 0.0:
        return None
    order_s = s if higher_is_better else -s
    order = np.argsort(-order_s, kind="mergesort")
    sorted_s = order_s[order]
    sorted_y = y[order].astype(np.float64)

    # Collapse ties cleanly so ROC vertices match exact tie-averaged trapezoid rule
    distinct_idx = np.where(np.diff(sorted_s))[0]
    threshold_idxs = np.r_[distinct_idx, sorted_y.size - 1]
    tps = np.cumsum(sorted_y)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]

    if max_fpr >= 1.0:
        return (
            float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        )

    # Interpolate TPR at exact `max_fpr`
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    if stop >= fpr.size:
        area = (
            float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        )
        return area / max_fpr
    fpr_prev, fpr_next = fpr[stop - 1], fpr[stop]
    tpr_prev, tpr_next = tpr[stop - 1], tpr[stop]
    frac = (max_fpr - fpr_prev) / max(fpr_next - fpr_prev, 1e-12)
    tpr_at_max = tpr_prev + frac * (tpr_next - tpr_prev)
    fpr_sub = np.r_[fpr[:stop], max_fpr]
    tpr_sub = np.r_[tpr[:stop], tpr_at_max]
    area = (
        float(np.trapezoid(tpr_sub, fpr_sub))
        if hasattr(np, "trapezoid")
        else float(np.trapz(tpr_sub, fpr_sub))
    )
    return float(np.clip(area / max_fpr, 0.0, 1.0))


def compute_ppv_metrics(
    labels: Sequence[int | float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute NetMHCpan/MHCflurry-comparable PPV@N_pos, PPV@0.95*N_pos, AUC0.1, and PPV@k."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s) & np.isfinite(y)
    y = y[finite]
    s = s[finite]
    n = int(y.size)
    n_pos = int(np.sum(y == 1))
    n_neg = n - n_pos
    prev = float(n_pos) / float(n) if n > 0 else math.nan

    out: dict[str, Any] = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": round(prev, 6) if math.isfinite(prev) else None,
    }
    if n_pos == 0 or n_neg == 0:
        return out

    rank_s = s if higher_is_better else -s
    roc_val = auroc(y.astype(np.float64), rank_s)
    prc_val = auprc(y.astype(np.float64), rank_s)
    auc01_val = partial_auroc(y, s, max_fpr=0.1, higher_is_better=higher_is_better)
    out["auroc"] = round(float(roc_val), 4) if roc_val is not None else None
    out["auc01"] = round(float(auc01_val), 4) if auc01_val is not None else None
    out["auprc"] = round(float(prc_val), 4) if prc_val is not None else None

    # MHCflurry 2.0 / HLAthena canonical metric: PPV@N_pos
    ppv_npos, rec_npos = tie_aware_ppv_at_k(y, s, n_pos, higher_is_better=higher_is_better)
    out["ppv_at_n_pos"] = round(ppv_npos, 4)
    out["recall_at_n_pos"] = round(rec_npos, 4)

    # NetMHCpan 4.1 / NetMHCIIpan 4.3 canonical metric: PPV@floor(0.95 * N_pos)
    k_095 = max(1, int(math.floor(0.95 * n_pos)))
    ppv_095, _ = tie_aware_ppv_at_k(y, s, k_095, higher_is_better=higher_is_better)
    out["ppv_at_095_n_pos"] = round(ppv_095, 4)

    # HLAthena / Sarkizova top-0.1% proteome PPV (when pool size >= 1000)
    if n >= 1000:
        k_01pct = max(1, int(math.floor(0.001 * n)))
        ppv_01pct, _ = tie_aware_ppv_at_k(y, s, k_01pct, higher_is_better=higher_is_better)
        out["ppv_at_top_01pct"] = round(ppv_01pct, 4)
    else:
        out["ppv_at_top_01pct"] = None

    for k in ks:
        if k > n:
            out[f"ppv_at_{k}"] = None
            out[f"recall_at_{k}"] = None
            out[f"enrichment_at_{k}"] = None
            continue
        ppv_k, rec_k = tie_aware_ppv_at_k(y, s, k, higher_is_better=higher_is_better)
        out[f"ppv_at_{k}"] = round(ppv_k, 4)
        out[f"recall_at_{k}"] = round(rec_k, 4)
        out[f"enrichment_at_{k}"] = round(ppv_k / prev, 3) if prev > 0 else None
    return out


def evaluate_at_decoy_ratios(
    labels: Sequence[int | float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    ratios: Sequence[int] = DEFAULT_RATIOS,
    ks: Sequence[int] = DEFAULT_KS,
    higher_is_better: bool = True,
    n_resamples: int = 200,
    seed: int = 42,
    allow_pos_subsampling: bool = True,
    min_pos_for_subsample: int = 10,
) -> dict[str, dict[str, Any]]:
    """Evaluate PPV@k across `1:R` negative-to-positive decoy ratios without duplicating negatives.

    Sampling behavior per ratio `R`:
      - `n_neg == R * n_pos`: exact deterministic full pool (`sampling_mode="exact_pool"`).
      - `n_neg > R * n_pos`: average across `n_resamples` draws of `R * n_pos` negatives
        against all `n_pos` positives (`sampling_mode="neg_downsampled"`).
      - `n_neg < R * n_pos` and `allow_pos_subsampling`: subsample `floor(n_neg / R)`
        positives against all `n_neg` negatives across `n_resamples` draws
        (`sampling_mode="pos_subsampled"`), provided `n_pos_sub >= min_pos_for_subsample`.
    """
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(s) & np.isfinite(y)
    y = y[finite]
    s = s[finite]

    pos_scores = s[y == 1]
    neg_scores = s[y == 0]
    n_pos = int(pos_scores.size)
    n_neg = int(neg_scores.size)
    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, Any]] = {}

    for ratio in ratios:
        r_key = f"1:{int(ratio)}"
        if n_pos == 0 or n_neg == 0:
            results[r_key] = {"sampling_mode": "empty", "ratio": int(ratio)}
            continue

        if n_neg == ratio * n_pos:
            metrics = compute_ppv_metrics(y, s, ks=ks, higher_is_better=higher_is_better)
            metrics["sampling_mode"] = "exact_pool"
            metrics["ratio"] = int(ratio)
            results[r_key] = metrics
            continue

        if n_neg > ratio * n_pos:
            mode = "neg_downsampled"
            draw_pos = n_pos
            draw_neg = int(ratio * n_pos)
        else:
            if not allow_pos_subsampling:
                results[r_key] = {
                    "sampling_mode": "insufficient_negatives",
                    "ratio": int(ratio),
                    "n_pos_available": n_pos,
                    "n_neg_available": n_neg,
                }
                continue
            draw_pos = n_neg // int(ratio)
            if draw_pos < min_pos_for_subsample:
                results[r_key] = {
                    "sampling_mode": "insufficient_negatives",
                    "ratio": int(ratio),
                    "n_pos_available": n_pos,
                    "n_neg_available": n_neg,
                    "n_pos_subsampled": draw_pos,
                }
                continue
            mode = "pos_subsampled"
            draw_neg = n_neg

        draws: list[dict[str, Any]] = []
        sub_y = np.concatenate(
            [np.ones(draw_pos, dtype=np.int32), np.zeros(draw_neg, dtype=np.int32)]
        )
        for _ in range(max(1, int(n_resamples))):
            p_sub = (
                pos_scores
                if draw_pos == n_pos
                else pos_scores[rng.choice(n_pos, size=draw_pos, replace=False)]
            )
            n_sub = (
                neg_scores
                if draw_neg == n_neg
                else neg_scores[rng.choice(n_neg, size=draw_neg, replace=False)]
            )
            sub_s = np.concatenate([p_sub, n_sub])
            draws.append(
                compute_ppv_metrics(sub_y, sub_s, ks=ks, higher_is_better=higher_is_better)
            )

        agg: dict[str, Any] = {
            "sampling_mode": mode,
            "ratio": int(ratio),
            "n_resamples": len(draws),
            "n": draw_pos + draw_neg,
            "n_pos": draw_pos,
            "n_neg": draw_neg,
            "prevalence": round(float(draw_pos) / float(draw_pos + draw_neg), 6),
        }
        numeric_keys = [
            "auroc",
            "auc01",
            "auprc",
            "ppv_at_n_pos",
            "ppv_at_095_n_pos",
            "ppv_at_top_01pct",
            "recall_at_n_pos",
            *[f"ppv_at_{k}" for k in ks],
            *[f"recall_at_{k}" for k in ks],
            *[f"enrichment_at_{k}" for k in ks],
        ]
        for mk in numeric_keys:
            vals = [d[mk] for d in draws if d.get(mk) is not None]
            if not vals:
                agg[mk] = None
                continue
            arr = np.asarray(vals, dtype=np.float64)
            agg[mk] = round(float(np.mean(arr)), 4)
            agg[f"{mk}_std"] = round(float(np.std(arr)), 4)
            agg[f"{mk}_ci95"] = [
                round(float(np.percentile(arr, 2.5)), 4),
                round(float(np.percentile(arr, 97.5)), 4),
            ]
        results[r_key] = agg
    return results


def evaluate_ms_ppv_suite(
    cohorts: Mapping[str, Mapping[str, Any]],
    *,
    ratios: Sequence[int] = DEFAULT_RATIOS,
    ks: Sequence[int] = DEFAULT_KS,
    n_resamples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full PPV@k evaluation across `(cohort x model x ranking_axis x decoy_ratio)`.

    Each entry in ``cohorts`` is a mapping with:
      - ``"labels"``: 1D binary array (`1` = MS positive, `0` = negative)
      - ``"negative_type"``: e.g. ``"random_proteome"``, ``"same_protein_matched"``,
        ``"rank_matched"``, ``"apc_cell_line"``
      - ``"scores"``: mapping of ``axis_key -> {"values": array, "higher_is_better": bool}``
        (e.g. ``"presto_pres_rank"``, ``"presto_aff_rank"``, ``"presto_proc_rank"``,
        ``"presto_pres_raw"``, ``"netmhcpan42_el_rank"``, ``"mhcflurry23_pres_rank"``).
    """
    report: dict[str, Any] = {
        "test_accessed": False,
        "ks": list(ks),
        "ratios": [f"1:{r}" for r in ratios],
        "cohorts": {},
    }
    for cohort_name, spec in cohorts.items():
        labels = np.asarray(spec["labels"], dtype=np.int32)
        neg_type = str(spec.get("negative_type", "unknown"))
        cohort_out: dict[str, Any] = {
            "negative_type": neg_type,
            "n_total": int(labels.size),
            "n_pos": int(np.sum(labels == 1)),
            "n_neg": int(np.sum(labels == 0)),
            "axes": {},
        }
        for axis_key, axis_spec in spec["scores"].items():
            cohort_out["axes"][axis_key] = evaluate_at_decoy_ratios(
                labels,
                axis_spec["values"],
                ratios=ratios,
                ks=ks,
                higher_is_better=bool(axis_spec.get("higher_is_better", True)),
                n_resamples=n_resamples,
                seed=seed,
            )
        report["cohorts"][cohort_name] = cohort_out
    return report


def flatten_ppv_suite_rows(
    report: Mapping[str, Any], *, ks: Sequence[int] = DEFAULT_KS
) -> list[dict[str, Any]]:
    """Flatten `evaluate_ms_ppv_suite` output into CSV-ready summary rows."""
    rows: list[dict[str, Any]] = []
    for cohort_name, c_blk in report.get("cohorts", {}).items():
        neg_type = c_blk.get("negative_type", "unknown")
        for axis_key, by_ratio in c_blk.get("axes", {}).items():
            for ratio_key, metrics in by_ratio.items():
                row: dict[str, Any] = {
                    "cohort": cohort_name,
                    "negative_type": neg_type,
                    "ranking_axis": axis_key,
                    "ratio": ratio_key,
                    "sampling_mode": metrics.get("sampling_mode"),
                    "n_pos": metrics.get("n_pos"),
                    "n_neg": metrics.get("n_neg"),
                    "prevalence": metrics.get("prevalence"),
                    "auroc": metrics.get("auroc"),
                    "auc01": metrics.get("auc01"),
                    "auprc": metrics.get("auprc"),
                    "ppv_at_n_pos": metrics.get("ppv_at_n_pos"),
                    "ppv_at_095_n_pos": metrics.get("ppv_at_095_n_pos"),
                    "ppv_at_top_01pct": metrics.get("ppv_at_top_01pct"),
                }
                for k in ks:
                    row[f"ppv_at_{k}"] = metrics.get(f"ppv_at_{k}")
                    row[f"recall_at_{k}"] = metrics.get(f"recall_at_{k}")
                    row[f"enrichment_at_{k}"] = metrics.get(f"enrichment_at_{k}")
                rows.append(row)
    return rows


__all__ = [
    "DEFAULT_KS",
    "DEFAULT_RATIOS",
    "PercentileRankCalibrator",
    "ProteomePeptide",
    "compute_ppv_metrics",
    "evaluate_at_decoy_ratios",
    "evaluate_ms_ppv_suite",
    "flatten_ppv_suite_rows",
    "il_key",
    "iter_fasta_proteins",
    "partial_auroc",
    "sample_proteome_decoys",
    "tie_aware_ppv_at_k",
]
