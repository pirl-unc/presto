"""Audit interaction learning on existing validation predictions, without scoring any sequence."""

from pathlib import Path
from collections import defaultdict
import json
import csv
import hashlib
import sys
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
ROOT = HERE.parents[1]
CFG = json.loads((HERE / "launch.json").read_text())
G = ROOT / CFG["gcp"] / "results"
OLD = ROOT / CFG["references"] / "results" / "learning-audit.npz"
STEPS = CFG["steps"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(a):
    """Record study IDs and peptide equality codes without assay payloads or sequences."""
    if len(sys.argv) > 1:
        import pyarrow.parquet as pq

        filename = Path(sys.argv[1])
        assert sha(filename) == CFG["validation_sha256"]
        rows = pq.read_table(filename).take(a['row_index']).to_pylist()
        codes = {}
        panels = []
        actual = []
        for i, r in enumerate(rows):
            assert r["split"] == "validation" and r["endpoint"] == "ic50" and r["qualifier"] == "="
            obj = json.loads(r["row_json"])
            assert obj["value_encoding"] == "linear" and obj["unit"] == "nM"
            method = obj["assay_method"]
            assert r["mhc_class"] == a["class_id"][i] and method["detector"] == a["detector"][i]
            assert method["preparation"] == "purified" and method["mechanism"] == "competitive"
            panels.append(r["study_id"])
            actual.append(codes.setdefault(r["peptide"], len(codes)))
        np.testing.assert_allclose(
            np.log10([r["value"] for r in rows]), a["measured_log10_nm"], atol=1e-10
        )
        np.savez_compressed(HERE / "study.npz", study=panels, peptide=actual, row=a["row_index"])
    with np.load(HERE / "study.npz", allow_pickle=False) as m:
        np.testing.assert_array_equal(m["row"], a["row_index"])
        return m["study"], m["peptide"]


def panels(y, pep, mhc):
    """Collapse replicate log measurements, then construct only fully measured rectangles."""
    cells = defaultdict(list)
    for k, (p, h) in enumerate(zip(pep, mhc, strict=True)):
        cells[p, h].append(k)
    peptides = np.unique(pep)
    alleles = np.unique(mhc)
    grid = np.full((len(peptides), len(alleles), y.shape[1]), np.nan)
    for (p, h), indices in cells.items():
        grid[np.searchsorted(peptides, p), np.searchsorted(alleles, h)] = np.median(
            y[indices], axis=0
        )
    return grid


def rectangles(grid):
    ix, jx = np.triu_indices(len(grid), 1)
    a, b = np.triu_indices(grid.shape[1], 1)
    # All four cells measured under the same study and assay.
    d = grid[:, a] - grid[:, b]
    which, h = np.nonzero(np.isfinite(d[ix, :, 0]) & np.isfinite(d[jx, :, 0]))
    i, j = ix[which], jx[which]
    return d[i, h] - d[j, h], i, j, h


def pcor(x, y):
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def rank(x, y):
    return float(spearmanr(x, y).statistic)


def clustered(delta, i, j, n):
    """4,000 paired peptide resamples. A rectangle has weight n_i * n_j."""
    rng = np.random.default_rng(CFG["seed"])
    w = rng.multinomial(n, np.full(n, 1 / n), size=CFG['resamples']).astype(float)
    # Resampling the same peptide twice does not add an informative self-comparison.
    # Include both orders of each peptide pair, so first moments cancel.
    u, inverse = np.unique(i * n + j, return_inverse=True)
    X, Y = delta[:, 0], delta[:, 1:]
    values = np.column_stack((X**2, Y**2, X[:, None] * Y))
    stats = np.zeros((len(u), values.shape[1]))
    np.add.at(stats, inverse, values)
    blocks = []
    for start in range(0, len(w), 128):
        sub = w[start : start + 128]
        sums = (sub[:, u // n] * sub[:, u % n]) @ stats
        m = Y.shape[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            blocks.append(sums[:, 1 + m :] / np.sqrt(sums[:, :1] * sums[:, 1 : 1 + m]))
    return np.concatenate(blocks)


def ci(x):
    return [round(float(a), 4) for a in np.nanquantile(x, [0.025, 0.975])]


def write(name, values):
    with (OUT / name).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(values)


def main():
    assert sha(OLD) == CFG["reference_sha256"]
    original = np.load(OLD, allow_pickle=False)
    studies, peptides = metadata(original)
    grid_data = [original['measured_log10_nm']]
    starts = []
    energy = []
    raw = []
    saved = list(csv.DictReader((G / "trajectory.csv").open()))
    for step, line in zip(STEPS, saved, strict=True):
        assert step == int(line['step'])
        with np.load(G / f"external-{step:05d}.npz", allow_pickle=False) as z:
            for key in ('class_id', 'row_index', 'measured_log10_nm'):
                np.testing.assert_array_equal(original[key], z[key])
            grid_data.append(z["assay"])
            for klass in ("I", "II"):
                sel = z['class_id'] == klass
                cpu = json.loads((G / f"external-{step:05d}.json").read_text())
                rho = rank(z["measured_log10_nm"][sel], z["assay"][sel])
                assert abs(rho - cpu[klass]["assay"]["spearman"]) < 1e-9
                assert abs(rho - float(line["ic50_" + klass.lower()])) < 0.0005
        with np.load(G / f"placement-{step:05d}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(
                z['row_index'], original['row_index'][original['class_id'] == 'II']
            )
            starts.append(z["start"])
            energy.append(z["energy"])
    ref = np.empty(len(peptides))
    for klass, key in [('I', 'NetMHCpan42_BA'), ('II', 'NetMHCIIpan43_BA')]:
        ref[original["class_id"] == klass] = original[key]
    grid_data.append(ref)
    labels = [str(x) for x in STEPS] + ['reference']
    y = np.column_stack(grid_data)
    summary = {}
    ii = original["class_id"] == "II"
    placement = np.stack(starts)
    stable_rows = []
    for definition, match in [
        ("first_last", placement[0] == placement[-1]),
        ("all_six", (placement == placement[0]).all(axis=0)),
    ]:
        for same in (True, False):
            ix = np.flatnonzero(ii)[match == same]
            for col, step in enumerate(STEPS, 1):
                stable_rows.append(
                    dict(
                        definition=definition,
                        unchanged=same,
                        n=len(ix),
                        step=step,
                        mae=float(np.mean(np.abs(y[ix, col] - y[ix, 0]))),
                        spearman=rank(y[ix, 0], y[ix, col]),
                    )
                )
    write("strata.csv", stable_rows)

    for study in np.unique(studies):
        sel = studies == study
        assert len(set(original["detector"][sel])) == len(set(original["class_id"][sel])) == 1
        grid = panels(y[sel], peptides[sel], original["allele"][sel])
        d, i, j, which = rectangles(grid)
        cells = np.isfinite(grid[:, :, 0])
        s = {
            "class": str(original["class_id"][sel][0]),
            "rows": int(sel.sum()),
            "peptides": len(grid),
            "alleles": grid.shape[1],
            "cells": int(cells.sum()),
            "rectangles": len(d),
            "participating_peptides": len(set(i) | set(j)),
            "allele_pairs": len(set(which)),
        }
        summary[study] = s
        if len(d) < 20:
            continue
        if s["class"] == "II":
            # Check how much interaction learning remains when all four marginal
            # starts stayed fixed. Select on all repeats, never impute missing starts.
            stable = (placement == placement[0]).all(axis=0)[sel[ii]]
            flags = panels(stable[:, None].astype(float), peptides[sel], original["allele"][sel])
            a, b = np.triu_indices(grid.shape[1], 1)
            fixed = (flags[:, a, 0] == 1) & (flags[:, b, 0] == 1)
            keep = fixed[i, which] & fixed[j, which]
            s["all_four_stable"] = {
                "rectangles": int(keep.sum()),
                "peptides": len(set(i[keep]) | set(j[keep])),
                "allele_pairs": len(set(which[keep])),
                "r_500": pcor(d[keep, 0], d[keep, 1]),
                "r_final": pcor(d[keep, 0], d[keep, -2]),
            }
        pred = grid[cells]
        by_pep = np.nanmean(grid, axis=1)
        by_mhc = np.nanmean(grid, axis=0)
        ci_data = clustered(d, i, j, len(grid))
        s["interaction_change_500_to_final_ci"] = ci(ci_data[:, -2] - ci_data[:, 0])
        s["interaction_gap_final_minus_reference_ci"] = ci(ci_data[:, -2] - ci_data[:, -1])
        for col, name in enumerate(labels, start=1):
            # A global sign convention can bias correlation. Use both orientations for
            # a sign-symmetric comparison (cosine), plus raw Spearman on individual cells.
            macro = [
                rank(grid[:, a, 0][cells[:, a]], grid[:, a, col][cells[:, a]])
                for a in range(grid.shape[1])
                if cells[:, a].sum() >= 10 and np.std(grid[:, a, 0][cells[:, a]]) > 0
            ]
            raw.append(
                {
                    "study": str(study),
                    "source": name,
                    "cell_spearman": rank(pred[:, 0], pred[:, col]),
                    "peptide_mean_spearman": rank(by_pep[:, 0], by_pep[:, col]),
                    "allele_mean_spearman": rank(by_mhc[:, 0], by_mhc[:, col]),
                    "mean_allele_spearman": float(np.mean(macro)) if macro else "",
                    "interaction_r": pcor(d[:, 0], d[:, col]),
                    "lo": ci(ci_data[:, col - 1])[0],
                    "hi": ci(ci_data[:, col - 1])[1],
                }
            )
    write("panels.csv", raw)
    (OUT / "support.json").write_text(json.dumps(summary, indent=2) + "\n")
    sel = original["class_id"] == "II"
    by_step = []
    for idx, step in enumerate(STEPS):
        same = starts[idx] == starts[0]
        by_step.append(
            {
                "step": step,
                "start_agreement_500": float(np.mean(same)),
                "start_agreement_final": float(np.mean(starts[idx] == starts[-1])),
                "ic50_spearman": rank(y[sel, 0], y[sel, idx + 1]),
                "energy_spearman": rank(y[sel, 0], energy[idx]),
            }
        )
    write("starts.csv", by_step)


if __name__ == "__main__":
    main()
