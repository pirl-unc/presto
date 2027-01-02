"""Reproduce requested decoy counts using the exact archived sampler rounding."""

import io
from itertools import groupby
import json
import sys
import tarfile
import tempfile

from prepare import HERE, PIN, package, save


def main():
    cfg = json.loads((HERE / "launch.json").read_text())
    assert cfg["revision"] == PIN
    args = cfg["training_args"]
    n = args["steps"]
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(package()[0])) as archive:
            archive.extractall(temp, filter="data")
        sys.path.insert(0, temp)
        from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

        # Only the count schedule is used. No sequences are sampled.
        counts = OnTheFlyElutionDecoySampler(
            proteins_by_id={"alphabet": "ACDEFGHIKLMNPQRSTVWY"},
            k_uniform=args["k_uniform_decoys"],
            k_uniform_final=args["k_uniform_final_decoys"],
            k_same_protein=2,
            hard_pool_size=args.get("hard_pool_size", 24),
            k_hard=0,
            k_hard_final=args.get("k_hard_final", 2),
            curriculum_start_frac=0.20,
        )
        steps = range(1, n + 1)
        result = []
        for (uniform, hard), group in groupby(
            steps, key=lambda s: counts.effective_counts(step=s, total_steps=n)
        ):
            block = list(group)
            result.append(
                dict(
                    first=block[0],
                    last=block[-1],
                    proteome=uniform,
                    same_protein=counts.k_same_protein,
                    hard=hard,
                    total=uniform + counts.k_same_protein + hard,
                )
            )
    assert sum(b["last"] - b["first"] + 1 for b in result) == n
    save(HERE.parent / "results" / "curriculum.json", result)
    print(result)


if __name__ == "__main__":
    main()
