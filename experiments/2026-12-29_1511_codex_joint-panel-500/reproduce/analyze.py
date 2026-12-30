"""Joint guardrails, independent panel ranking and paired uncertainty."""

import runpy
import sys
from statistics import median
import numpy as np
from scipy.stats import spearmanr
from collect import ARMS, CONFIG, HERE, RESULT, read, verify, write

sys.path.insert(0, str(HERE.parents[1] / CONFIG["pinned_panel"] / "reproduce"))
import metrics as m


def point_metrics(a, p):
    out = {}
    for tag in np.unique(a["group"]):
        mask = a["group"] == tag
        sub = {k: v[mask] for k, v in a.items()}
        y = sub["target"]
        x = p["assay"][mask]
        macro, n = m.macro(sub, np.column_stack((y, x)), np.ones((1, len(y))))
        row = m.score(y, x)
        row.update(
            macro=macro[0, 0],
            alleles=n,
            loss=m.direct_loss(y, x, p["lv"][mask]) if "lv" in p else None,
            canonical_rho=spearmanr(y, p["kd"][mask]).statistic if "kd" in p else None,
        )
        out[str(tag)] = row
    return out


def rectangles(values):
    ops = runpy.run_path(str(m.PREVIOUS / "compare.py"))
    original = np.load(m.REFERENCE)
    panels = np.load(m.PREVIOUS / "study.npz")
    np.testing.assert_array_equal(panels["row"], original["row_index"])
    np.testing.assert_allclose(values[:1339, 0], original["measured_log10_nm"])
    sel = panels["study"] == "pmid:15749848"
    grid = ops["panels"](values[:1339][sel], panels["peptide"][sel], original["allele"][sel])
    d, i, j, _ = ops["rectangles"](grid)
    # Only peptides in at least one complete rectangle belong to this resampling frame.
    support = np.union1d(i, j)
    assert len(d) == 164298 and len(support) == 120
    i, j = np.searchsorted(support, i), np.searchsorted(support, j)
    observed = np.array([ops["pcor"](d[:, 0], p) for p in d[:, 1:].T])
    return np.vstack([observed, ops["clustered"](d, i, j, len(support))])


def compare(a, allpred):
    # Bootstrap all late checkpoints jointly, preserving correlation across steps and arms.
    mask = a["group"] == "filtered_II"
    sub = {k: v[mask] for k, v in a.items()}
    values = np.column_stack(
        [a["target"]] + [allpred[arm, t]["assay"] for t in (300, 400, 500) for arm in ARMS]
    )
    w = m.resample_weights(sub["family"])
    ranks, n = m.macro(sub, values[mask], w)
    assert n == 13 and len(np.unique(sub["family"])) == 98
    rolling = np.median(ranks.reshape(len(ranks), 3, len(ARMS)), axis=1)
    finals = values[:, [0, -3, -2, -1]]
    residual = finals[mask, 1:] - finals[mask, :1]
    rmse = np.sqrt((w @ np.square(residual)) / w.sum(axis=1, keepdims=True))
    bias = (w @ residual) / w.sum(axis=1, keepdims=True)
    historical = a["group"] == "historical_I"
    first = m.paired_rank(finals[historical], m.resample_weights(a["family"][historical]))
    diagnostics = rectangles(finals)
    contrasts = []
    for name, points in [
        ("filtered_II", ranks[:, -3:]),
        ("late_median", rolling),
        ("rmse", rmse),
        ("bias", bias),
        ("residual_sd", np.sqrt(np.maximum(0, rmse**2 - bias**2))),
        ("historical_I", first),
        ("historical_interaction", diagnostics),
    ]:
        for ix, jx in [(1, 0), (2, 1), (2, 0)]:
            contrasts.append(
                dict(
                    metric=name,
                    arm=ARMS[ix],
                    comparison=ARMS[jx],
                    **m.bounds(points[:, ix] - points[:, jx]),
                )
            )
    write("contrasts.csv", contrasts)
    # Allele level diagnostics, with identical deduplication and support as the primary metric.
    ids, cells = m.cells(sub, finals[mask])
    alleles = sub["allele"][ids]
    panel = np.load(RESULT / "validation-exposure.npz")["panels"][mask][ids]
    out = []
    for allele in np.unique(alleles):
        sel = alleles == allele
        y = cells[sel, 0]
        if len(np.unique(sub["cluster"][ids[sel]])) < 10 or np.ptp(y) == 0:
            continue
        row = dict(allele=allele, cells=len(y), panel_draws=int(panel[sel][0]))
        for idx, arm in enumerate(ARMS):
            row[arm] = spearmanr(y, cells[sel, idx + 1]).statistic
        out.append(row)
    assert len(out) == 13
    for arm in ARMS:
        np.testing.assert_allclose(
            np.mean([row[arm] for row in out]), ranks[0, -3 + ARMS.index(arm)]
        )
    write("alleles.csv", out)


def main(arms):
    verify(arms)
    a = m.data()
    baseline = point_metrics(a, {"assay": a["reference"]})
    pinned = point_metrics(a, {"assay": a["g1_at_500"]})
    write(
        "references.csv",
        [
            dict(source=name, group=tag, **metrics)
            for name, scores in (("external", baseline), ("earlier_G1_500", pinned))
            for tag, metrics in scores.items()
        ],
    )
    filtered = a["group"] == "filtered_II"
    exposed = np.load(RESULT / "validation-exposure.npz")["panels"] > 0
    slices = []
    pred = {}
    rows = []
    ledgers = []
    summary = []
    for arm in arms:
        times = read(arm, "clock.jsonl")
        hist = read(arm, "val_trajectory.jsonl")
        steps = read(arm, "exposure.jsonl")
        for c, h in zip(times, hist, strict=True):
            t = h["step"]
            p = dict(np.load(RESULT / arm / f"ic50-{t}.npz"))
            assert len(p["assay"]) == len(a["target"]) and np.isfinite(p["assay"]).all()
            pred[arm, t] = p
            pts = point_metrics(a, p)
            for group, entry in pts.items():
                rows.append(dict(arm=arm, step=t, group=group, **entry))
            for axis, labels in (("detector", a["method"]), ("allele_in_panel", exposed)):
                for label in np.unique(labels[filtered]):
                    mask = filtered & (labels == label)
                    y, x = a["target"][mask], p["assay"][mask]
                    slices.append(
                        dict(
                            arm=arm,
                            step=t,
                            axis=axis,
                            label=label,
                            n=len(y),
                            rho=spearmanr(y, x).statistic,
                            bias=np.mean(x - y),
                            rmse=np.sqrt(np.mean(np.square(x - y))),
                            within_group_error=np.std(x - y),
                        )
                    )
            sub = pts["filtered_II"]
            segment = steps[t - 100 : t]
            gradients = [r["metrics"]["gnorm"] for r in segment]
            info = m.interaction(a, np.column_stack((a["target"], p["assay"], p["kd"])))
            ledgers.append(
                dict(
                    arm=arm,
                    step=t,
                    ligands=t * 1024,
                    elapsed=c["wall"],
                    planning_cost_at_8_per_h=c["wall"] * 8 / 3600,
                    macro=sub["macro"],
                    relative=100 * sub["macro"] / baseline["filtered_II"]["macro"],
                    rho=sub["rho"],
                    rmse=sub["rmse"],
                    bias=sub["bias"],
                    residual_sd=np.std(p["assay"][filtered] - a["target"][filtered]),
                    direct=sub["loss"],
                    historical_I=pts["historical_I"]["rho"],
                    historical_II=pts["historical_II"]["rho"],
                    interaction=info[0]["interaction"],
                    canonical_interaction=info[1]["interaction"],
                    sign=info[0]["sign"],
                    gnorm=median(gradients),
                    loss=median([r["metrics"]["loss_total"] for r in segment]),
                    clipped=np.mean(np.array(gradients) > 5.0),
                    median_step=median([r["seconds"] for r in segment]),
                    peak=max(r["vram"] for r in segment),
                    **{
                        k: h.get(k)
                        for k in [
                            "ppv_1to99_I_pres",
                            "ppv_1to99_II_pres",
                            "ppv_1to999_I_pres",
                            "ppv_1to999_II_pres",
                            "hl_clean74_rho",
                            "cd4_macro_auc",
                            "cd8_macro_auc",
                        ]
                    },
                )
            )
        late = [r for r in ledgers if r["arm"] == arm][-3:]
        last = late[-1]
        summary.append(
            dict(
                **last,
                rolling_macro=median(r["macro"] for r in late),
                rolling_rmse=median(r["rmse"] for r in late),
                all_clipped=np.mean([r["metrics"]["gnorm"] > 5 for r in steps]),
                peak_gib=max(r["vram"] for r in steps),
                typical_step=median([r["seconds"] for r in steps]),
            )
        )
    write("trajectory.csv", ledgers)
    write("metrics.csv", rows)
    write("slices.csv", slices)
    write("last.csv", summary)
    if list(arms) == ARMS and all((arm, t) in pred for arm in ARMS for t in (300, 400, 500)):
        compare(a, pred)
    for r in summary:
        print(
            r["arm"],
            r["step"],
            "macro %.4f late %.4f rmse %.4f bias %.4f"
            % tuple(r[k] for k in ["macro", "rolling_macro", "rmse", "bias"]),
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ARMS)
