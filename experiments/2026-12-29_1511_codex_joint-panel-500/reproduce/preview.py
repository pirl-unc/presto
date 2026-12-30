import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import joint


def preview(work):
    result = []
    for cls in (1, 2):
        with open(work / f"deck-{cls}.pkl", "rb") as f:
            draws = pickle.load(f)
        assert len(draws) == 125
        print(
            cls,
            "joint sample",
            Counter(
                (
                    a.endpoint,
                    str(a.assay_method),
                    a.provenance.get("sample_id") == b.provenance.get("sample_id"),
                )
                for part in draws
                for a, b in part
            ).most_common(6),
        )
        _ordered, report = joint.plan(draws, cls, round(0.65 * cls * 48))
        print(
            [r["assigned_panels"] for r in report],
            [r["natural_panels"] for r in report],
            [r["treated_by_endpoint"] for r in report],
        )
        result.extend(report)
    (Path(__file__).resolve().parents[1] / "results/decks.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    preview(Path(sys.argv[1]))
