"""How much of each training and validation distribution can the intervention reach?"""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import joint
import numpy as np
from presto.data.modular import observation_target

here = Path(__file__).resolve().parent
result = here.parent / "results"
old = here.parents[1] / "2026-12-29_1408_codex_panel-500/results"


def main(work):
    with open(work / "package/val.pickle", "rb") as f:
        val = pickle.load(f)
    data = dict(np.load(old / "validation.npz"))
    report = {}
    treated = np.zeros(len(val), dtype=int)
    all_pairs = np.zeros_like(treated)
    for cls in (1, 2):
        with open(work / f"deck-{cls}.pkl", "rb") as f:
            deck = pickle.load(f)
        grouped, stats = joint.plan(deck, cls, round(cls * 48 * 0.65))
        pairs = [p for step in deck for p in step]
        panels = [[step[i] for i in g] for step in grouped for k, g in joint.groups(step)]
        sampled = [p for block in panels for p in block]

        def alleles(sample):
            return Counter(joint.allele(r) for pair in sample for r in pair)

        seen = alleles(sampled)
        total = alleles(pairs)
        for i, r in enumerate(val):
            treated[i] += seen[joint.allele(r)]
            all_pairs[i] += total[joint.allele(r)]
        between = []
        within = []
        # Express targets in one orientation. Sum of squares decomposes into the
        # common allele-pair offset vs the three directions retained by C3.
        for panel in panels:
            gap = np.array(
                [
                    observation_target(a) - observation_target(b)
                    for a, b in (sorted(p, key=joint.allele) for p in panel)
                ]
            )
            between.append(4 * gap.mean() ** 2)
            within.append(((gap - gap.mean()) ** 2).sum())

        def count(sample):
            ids = [r.observation_id for p in sample for r in p]
            return dict(
                pairs=len(sample),
                cells=len(set(ids)),
                unique_peptides=len({p[0].peptide for p in sample}),
                alleles=len(alleles(sample)),
                methods=dict(
                    Counter(
                        f"{p[0].endpoint}/{p[0].assay_method.detector if p[0].assay_method else 'missing'}"
                        for p in sample
                    )
                ),
            )

        same = sum(a.provenance.get("sample_id") == b.provenance.get("sample_id") for a, b in pairs)
        pmids = Counter(str(block[0][0].provenance["study_id"]) for block in panels)
        report["I" * cls] = dict(
            all=count(pairs),
            treated=count(sampled),
            same_sample=same,
            panels=len(panels),
            by_study=dict(pmids.most_common()),
            natural=sum(t["natural_panels"] for t in stats),
            fraction_energy_removed=float(sum(between) / (sum(between) + sum(within))),
            nonempty_updates=sum(bool(list(joint.groups(step))) for step in grouped),
        )
    for group in np.unique(data["group"]):
        mask = data["group"] == group
        report[group] = dict(
            n=int(mask.sum()),
            any_pair=int((all_pairs[mask] > 0).sum()),
            any_panel=int((treated[mask] > 0).sum()),
            alleles=len(set(data["allele"][mask])),
            panel_alleles=len(set(data["allele"][mask & (treated > 0)])),
        )
    np.savez_compressed(result / "validation-exposure.npz", panels=treated, qad=all_pairs)
    (result / "treatment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["filtered_II"])
    for c in ("I", "II"):
        a = report[c]
        print(c, a["fraction_energy_removed"], a["treated"], list(a["by_study"].items())[:3])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
