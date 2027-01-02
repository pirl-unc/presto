"""Package a pinned tree. Include the runtime package data declared in that tree."""

import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tomllib

here = Path(__file__).resolve().parent
previous = here.parents[1] / "2026-12-28_0907_codex_longer-register-comparison"
target = Path(sys.argv[1]) / "package"
target.mkdir(exist_ok=True, parents=True)
pin = "3ac6b115d9116dae508560484732425bb8de23eb"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=here.parents[2])


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


meta = tomllib.loads(git("show", pin + ":pyproject.toml").decode())
assets = meta["tool"]["setuptools"]["package-data"]["presto.data"]
files = git(
    "ls-tree",
    "-r",
    "--name-only",
    pin,
    "--",
    "__init__.py",
    "data",
    "models",
    "training",
    "inference",
    "scripts/runplz_presto_v6.py",
)
paths = [f for f in files.decode().splitlines() if f.endswith(".py")] + [
    "data/" + a for a in assets
]
archive = git("archive", "--format=tar.gz", "--prefix=presto/", pin, "--", *paths)
with tarfile.open(fileobj=io.BytesIO(archive)) as src:
    assert {item.name[7:] for item in src if item.isfile()} == set(paths)
    src.extractall(target, filter="data")
checksums = {
    a: hashlib.sha256((target / "presto/data" / a).read_bytes()).hexdigest() for a in assets
}
assert (
    checksums["biology_sequences.json"]
    == "5933658665a8968ca9d42640715620f7cdfbce81e3330b4ea2596eab35e4a917"
)
base = json.loads((previous / "reproduce/launch.json").read_text())
sizes = [2157332, 885043]
args = base["training_args"]
args.update(
    batch_size=2048,
    exact_ligand_batch_size=1024,
    steps=math.ceil(sum(sizes) / 1024),
    arch_variant=base["architectures"]["G1"],
    run_name="g1_v16_exact_ce8f",
    k_hard_final=2,
    hard_decoy_every_k_steps=1,
    use_class2_short_curriculum=False,
    monoallelic_cls2_warmup_frac=0.0,
    local_data_dir="/opt/presto-run/inputs",
)
config = dict(
    agent="Codex",
    project="lccc-rubinsteyn-vincent-labs",
    bucket="presto-g1-357760984037-20261228-ce8f",
    revision=pin,
    dirty_at_packaging=bool(git("status", "--porcelain", "-uno")),
    eligible=sizes,
    archive_sha256=hashlib.sha256(archive).hexdigest(),
    runtime_sha256=checksums,
    budget_usd=100,
    max_concurrent_gpus=1,
    requested_gpu="H100",
    test_accessed=False,
    training_args=args,
    invocation="reproduce/launch.sh",
    input_manifest="../results/input-sha256.json",
)
write(here / "launch.json", config)
write(
    target / "descriptors.json",
    json.loads((previous / "results/assay-inputs.json").read_text())["records"],
)
shutil.copyfile(here.parent / "results/input-sha256.json", target / "input-sha256.json")
for fn in ("worker.py", "preflight.py", "launch.json"):
    if (here / fn).exists():
        shutil.copyfile(here / fn, target / fn)
print(config["archive_sha256"], args["steps"])
