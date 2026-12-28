"""Materialize a matched, allowlisted recipe from tracked sources. No cloud calls."""

import argparse
import ast
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = "7a470ee60ab0d685b10a426d303391ebba7acc71"
J = "experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen"
PREVIOUS = "experiments/2026-12-28_0838_codex_g1-g3-register-sensitivity"
RUNNER = "scripts/runplz_presto_v6.py"
V16 = "2026-12-28_hitlist-v16-open-release"
VARIANTS = {
    "G1": "v8_sliding_softpocket_fixed__add_proj",
    "G3": "v8_pairformer_monotone_dp__add_proj",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def recipe():
    cmd = shlex.split(json.loads(git("show", f"{PIN}:{J}/reproduce/launch.json"))["arms"]["J0"])
    tree = ast.parse(git("show", f"{PIN}:{RUNNER}"))
    f = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "run_presto_v6")
    parser = argparse.ArgumentParser(allow_abbrev=False, argument_default=argparse.SUPPRESS)
    for node, default in zip(f.args.args, f.args.defaults, strict=True):
        typ = type(ast.literal_eval(default))
        if typ not in {bool, float, str, int}:
            raise ValueError(node.arg)
        flag = "--" + node.arg.replace("_", "-")
        if typ is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(flag, type=typ)
    args = vars(parser.parse_args(cmd[cmd.index(RUNNER) + 1 :]))
    assert args.pop("arch_variant") == VARIANTS["G1"]
    assert args.pop("run_name").startswith("J0_")
    assert args["hitlist_export_dir"] == V16 and args["use_crystal_registers"]
    assert args["size_preset"] == "M_5.3M" and args["seed"] == 42
    assert not args.get("supplement_corpus_dir") and not args.get("warm_start_from")
    # The mounted output volume is committed directly at each checkpoint.
    args.update(steps=3000, batch_size=1024, lr=0.0004, warmup_steps=100, sync_volume=False)
    return args


def package():
    files = git(
        "ls-tree",
        "-r",
        "--name-only",
        PIN,
        "--",
        "__init__.py",
        "data",
        "models",
        "training",
        "inference",
        RUNNER,
    )
    paths = [x for x in files.decode().splitlines() if x.endswith(".py")]
    archive = git("archive", "--format=tar.gz", "--prefix=presto/", PIN, "--", *paths)
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        included = {item.name.removeprefix("presto/") for item in source if item.isfile()}
        assert included == set(paths)
        assert all(item.isdir() or item.isfile() for item in source)
    return archive, paths


def forensics():
    raw = git("show", f"{PIN}:{PREVIOUS}/results/paired.jsonl.gz")
    rows = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
    buckets = defaultdict(list)
    for row in rows:
        if row["added"] not in (0, 5) or not row["filtered"]:
            continue
        key = (
            row["mhc"],
            row["allele"],
            row["length"] - row["added"],
            row["side"],
        )
        buckets[key].append(row)
    result = []
    for (mhc, allele, length, side), group in sorted(buckets.items()):

        def exact(r, name):
            return all(r[name][k] == r[k] for k in ("start", "width"))

        result.append(
            dict(
                mhc=mhc,
                allele=allele,
                length=length,
                side=side,
                n=len(group),
                cores=len({r["cluster"] for r in group}),
                g1=sum(exact(r, "G1") for r in group),
                g3_joint=sum(exact(r, "joint") for r in group),
            )
        )
    assert sum(x["n"] for x in result) == 70 + 12 + 768
    return result


def main():
    if (HERE.parent / "results" / "submission.json").exists():
        raise RuntimeError("Cannot replace the configuration of a submitted experiment")
    args = recipe()
    archive, files = package()
    cfg = dict(
        agent="Codex GPT-6",
        revision=PIN,
        dirty=bool(git("status", "--porcelain")),
        recipe_source=J,
        test_accessed=False,
        requested_gpu="H100!",
        training_args=args,
        architectures=VARIANTS,
        volume="presto-checkpoints",
        source_sha256=hashlib.sha256(archive).hexdigest(),
        worker_sha256=hashlib.sha256((HERE / "longer_register_worker.py").read_bytes()).hexdigest(),
        python_files=len(files),
        environment=dict(MODAL_IMAGE_BUILDER_VERSION="2025.06", PRESTO_MODAL_GPU="H100!"),
    )
    save(HERE / "launch.json", cfg)
    save(HERE.parent / "results" / "prior_strata.json", forensics())
    print("Prepared", len(files), "Python files and", len(args), "common arguments")


if __name__ == "__main__":
    main()
