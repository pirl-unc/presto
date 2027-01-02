"""Test the proposed code revision against archived structure calls on CPU."""

import gzip
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time

from prepare import HERE, PIN, ROOT, PREVIOUS, git, package, save


def main():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    archive, _ = package()
    manifest = json.loads(git("show", f"{PIN}:{PREVIOUS}/reproduce/launch.json"))
    old = [
        json.loads(line)
        for line in gzip.decompress(
            git("show", f"{PIN}:{PREVIOUS}/results/paired.jsonl.gz")
        ).splitlines()
        if json.loads(line)["side"] == "native"
    ]
    out: dict[str, object] = {
        "revision": PIN,
        "test_accessed": False,
        "device": "cpu",
        "torch": str(torch.__version__),
    }
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(archive)) as src:
            src.extractall(temp, filter="data")
        loader = "scripts/eval_register_accuracy.py"
        (Path(temp) / "presto" / loader).write_bytes(git("show", f"{PIN}:{loader}"))
        sys.path.insert(0, temp)
        path = ROOT / PREVIOUS / "code" / "score.py"
        assert path.read_bytes() == git("show", f"{PIN}:{PREVIOUS}/code/score.py")
        spec = importlib.util.spec_from_file_location("score", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        score = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(score)
        source = sys.modules["presto"].__file__
        assert source and Path(source).is_relative_to(temp)
        from validation_input import get_rows

        observations, meta = get_rows(score, manifest, temp)
        assert len(observations) == len(old) == 102
        assert all(r["id"] == s["id"] for r, s in zip(meta, old, strict=True))
        out["ids"] = [r["id"] for r in meta]
        for head, reference in (("G1", "G1"), ("G3", "product")):
            checkpoint = Path(manifest["checkpoint"][head]["file"])
            assert score.digest(checkpoint) == manifest["checkpoint"][head]["sha256"]
            model = score._load_model(checkpoint)
            diagnostics = {}
            begin = time.monotonic()
            results = score.run(
                model, head, list(zip(observations, meta, strict=True)), diagnostics
            )
            elapsed = time.monotonic() - begin

            def correct(a, b):
                return all(a[k] == b[k] for k in ("start", "width"))

            counts = {}
            for k in ("I", "II"):
                selected = [i for i, r in enumerate(meta) if r["mhc"] == k]
                counts[k] = dict(
                    n=len(selected),
                    span=sum(correct(results[i][head], meta[i]) for i in selected),
                    start=sum(results[i][head]["start"] == meta[i]["start"] for i in selected),
                    prior_rule_matches=sum(
                        correct(results[i][head], old[i][reference]) for i in selected
                    ),
                )
            out[head] = dict(
                seconds=elapsed,
                reference=reference,
                counts=counts,
                errors=diagnostics,
                predictions=results,
            )
            print(head, counts, flush=True)
            del model
    save(HERE.parent / "results" / "cpu_replay.json", out)


if __name__ == "__main__":
    main()
