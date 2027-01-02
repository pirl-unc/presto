"""Check sensitivity to study composition on the same 676 validation measurements."""

import argparse
import json
from pathlib import Path

import numpy as np
from class2_coverage import HOME, require
from class2_replay import read_panel
from compare_external import RESULTS, paired, rho
from presto.data.modular import observation_target


def summarize(root):
    rows, masks = read_panel(root)
    target = np.array([observation_target(r) for r in rows])
    with np.load(RESULTS / "class2-reference.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["indices"], [r.observation_id for r in rows])
        baseline = ref["reference_log10_nm"]
        keep = (
            np.isfinite(baseline)
            & ref["novel_public"]
            & masks["novel_ninemer"]
            & np.array([r.endpoint == "ic50" for r in rows])
        )
    y = target[keep]
    peptides = np.array([r.peptide.replace("I", "L") for r in rows])[keep]
    studies = np.array([str(r.provenance["pmid"]) for r in rows])[keep]
    require(len(y) == 676 and len(np.unique(studies)) == 12, "Unexpected study membership")
    scores = {}
    for step, name in [(2972, "assay"), (1500, "midpoint")]:
        with np.load(RESULTS / f"placement-{step:05d}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["native_y"], target)
            np.testing.assert_array_equal(z["novel_ninemer"], masks["novel_ninemer"])
            scores[name] = z["native_pred"][keep]
        original = json.loads((RESULTS / f"novel-{step:05d}.json").read_text())["symmetric_ic50"]
        np.testing.assert_allclose(rho(y, scores[name]), original["assay"]["spearman"])
        np.testing.assert_allclose(rho(y, baseline[keep]), original["reference"]["spearman"])
    scores["reference"] = baseline[keep]
    pairs = paired(y, scores, peptides)
    require(pairs["n_clusters"] == 120, "Unexpected peptide grouping")
    omissions = []
    for pmid in np.unique(studies):
        held = studies != pmid
        ranks = {k: rho(y[held], v[held]) for k, v in scores.items()}
        omissions.append(
            dict(
                excluded_pmid=str(pmid),
                removed=int((~held).sum()),
                spearman=ranks,
                final_minus_midpoint=ranks["assay"] - ranks["midpoint"],
                final_minus_reference=ranks["assay"] - ranks["reference"],
            )
        )
    return dict(test_accessed=False, n=len(y), paired=pairs, leave_one_study_out=omissions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path, default=HOME / "releases/v16")
    result = summarize(parser.parse_args().current)
    (RESULTS / "class2-sensitivity.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
