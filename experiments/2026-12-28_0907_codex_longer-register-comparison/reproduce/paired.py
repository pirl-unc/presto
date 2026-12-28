"""Score a matched pair of committed checkpoints on the v16 structure panel locally."""

import argparse
from dataclasses import replace
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import numpy as np

from prepare import HERE, PIN, PREVIOUS, ROOT, VARIANTS, git, package, save

OUT = HERE.parent / "results"


def load_file(name, path):
    assert path.read_bytes() == git("show", f"{PIN}:{path.relative_to(ROOT)}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def data_for_scoring(obs, meta):
    if len(obs) != 102 or sum(m["mhc"] == "II" for m in meta) != 32:
        raise ValueError("Wrong structural split")
    data = []
    for row, m in zip(obs, meta, strict=True):
        data.append((row, dict(m, side="native", added=0, draw=-1)))
        if m["mhc"] != "II":
            continue
        # Keep the historical draw rule (nearest first) for comparable stress probes.
        for side in ("N", "C"):
            for draw in range(32):
                rng = np.random.default_rng([42, int(m["cluster"], 16), int(side == "C"), draw])
                extra = "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 10)[:5])
                pep = extra[::-1] + row.peptide if side == "N" else row.peptide + extra
                obs_id = f'{m["id"]}_{side}_5_{draw}'
                data.append(
                    (
                        replace(row, peptide=pep, observation_id=obs_id),
                        dict(
                            m,
                            side=side,
                            added=5,
                            draw=draw,
                            length=len(pep),
                            start=m["start"] + (5 if side == "N" else 0),
                        ),
                    )
                )
    return data


def summarize(rows):
    report = load_file("posterior_report", ROOT / PREVIOUS / "code/report.py")
    sections = {}
    assert len(rows) == 2150
    assert len({(r["id"], r["side"], r["draw"]) for r in rows}) == len(rows)
    for name, cases in {
        "I": [r for r in rows if r["mhc"] == "I"],
        "I overhangs": [r for r in rows if r["mhc"] == "I" and r["width"] < r["length"]],
        "II": [r for r in rows if r["mhc"] == "II" and not r["added"]],
        "II N+5": [r for r in rows if r["side"] == "N"],
        "II C+5": [r for r in rows if r["side"] == "C"],
        "II either+5": [r for r in rows if r["added"]],
    }.items():
        for exclude in [False, True] if name.startswith("II") else [False]:
            subset = [r for r in cases if not exclude or r["pdb"] != "4GBX"]
            groups = {key: report.grouped(subset, key) for key in ("G1", "G3", "joint")}
            summary = dict(
                n=len(subset),
                cores=len(groups["G1"]),
                full_span=sum(r["width"] == r["length"] for r in subset),
                centered_span=sum(
                    r["width"] == min(9, r["length"])
                    and r["start"] == max(0, (r["length"] - 9) // 2)
                    for r in subset
                ),
            )
            for key, group in groups.items():
                scores = [report.metric(r, key) for r in subset]
                summary[key] = dict(
                    counts={
                        metric: int(sum(r[metric] for r in scores))
                        for metric in ("span", "start", "top3")
                    },
                    equal_core_means=report.average(list(group.values())),
                )
            if len(groups["G1"]) > 1:
                for method in ("joint", "G3"):
                    summary["G1_minus_" + method] = report.paired(groups["G1"], groups[method])
            sections[name + (" without 4GBX" if exclude else "")] = summary
    return sections


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int, choices=range(500, 3001, 500))
    step = parser.parse_args().step
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(fileobj=io.BytesIO(package()[0])) as src:
            src.extractall(temp, filter="data")
        for loader in ("scripts/eval_register_accuracy.py",):
            (Path(temp) / "presto" / loader).write_bytes(git("show", f"{PIN}:{loader}"))
        sys.path.insert(0, temp)
        score = load_file("posterior_score", ROOT / PREVIOUS / "code/score.py")
        source = sys.modules["presto"].__file__
        assert source and Path(source).is_relative_to(temp)
        expected = json.loads(git("show", f"{PIN}:{PREVIOUS}/reproduce/launch.json"))
        from validation_input import get_rows

        data = data_for_scoring(*get_rows(score, expected, temp))
        rows = [m for _, m in data]
        models = {}
        result = dict(step=step, revision=PIN, test_accessed=False, models=models)
        for arm, variant in VARIANTS.items():
            folder = OUT / "runs" / arm
            ckpt = folder / f"step-{step:05d}.pt"
            identity = json.loads((OUT / "progress.json").read_text())["arms"][arm]
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            if (state["run_id"], state["step"], state["model_config"]["q0_arch"]) != (
                identity["run_id"],
                step,
                variant[3:].split("__")[0],
            ):
                raise ValueError("Unexpected model or checkpoint")
            del state
            model = score._load_model(ckpt)
            diagnostics = {}
            calls = score.run(model, arm, data, diagnostics)
            for m, call in zip(rows, calls, strict=True):
                m.update(call)
            models[arm] = dict(
                sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                diagnostics=diagnostics,
                run_id=identity["run_id"],
            )
            del model
        result["sections"] = summarize(rows)
        save(OUT / f"registers-{step:05d}.json", result)
        with gzip.open(OUT / f"registers-{step:05d}.jsonl.gz", "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        for k, v in result["sections"].items():
            print(k, v["n"], {key: v[key]["counts"]["span"] for key in ("G1", "G3", "joint")})


if __name__ == "__main__":
    main()
