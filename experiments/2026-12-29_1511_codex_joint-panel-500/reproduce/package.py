"""Package a pinned tree. Include the runtime package data declared in that tree."""

import hashlib
import io
import json
import pickle
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import numpy as np
from presto.data.modular import observation_target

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

base = here.parents[1] / "2026-12-28_2035_codex_gcp-g1-ligand-epoch"
screen = here.parents[1] / "2026-12-29_1408_codex_panel-500"
config = json.loads((base / "reproduce/launch.json").read_text())
assert config["revision"] == pin and checksums == config["runtime_sha256"]
assert hashlib.sha256(archive).hexdigest() == config["archive_sha256"]
args = config["training_args"]
args.update(eval_every_steps=100, run_name="joint_g1")
config.update(
    bucket="pirl-presto/runs/" + here.parent.name,
    agent="Codex (GPT-6)",
    recipe=base.name,
    source_head=git("rev-parse", "HEAD").decode().strip(),
    dirty_at_packaging=bool(git("status", "--porcelain", "-uno")),
    inputs="gs://pirl-presto/runs/2026-12-28_1800_codex_g1-v16-exact-1epoch/inputs.tar",
    input_manifest="../../" + base.name + "/results/input-sha256.json",
    arms=["C0", "C1", "C3"],
    stop_after_step=500,
    initialization="scratch",
    prior_spend_estimate=1.16,
    attempt_limits_seconds={"r1": "cancelled while pending", "r2": 25200, "r3": 10200},
    evaluation="validation only",
    blind_accessed=False,
    panel_cell_draws=[69 * 8, 146 * 8],
    pinned_panel=screen.name,
    hardware="one a3-highgpu-1g Flex Start",
    invocation="bash reproduce/launch.sh r2",
)
write(here / "launch.json", config)
write(
    target / "descriptors.json",
    json.loads((previous / "results/assay-inputs.json").read_text())["records"],
)
shutil.copyfile(base / "results/input-sha256.json", target / "input-sha256.json")
shutil.copyfile(base / "reproduce/preflight.py", target / "preflight.py")
shutil.copyfile(here.parent / "results/decks.json", target / "decks.json")
shutil.copyfile(target.parent / "reference-groups.json", target / "reference-groups.json")
for fn in ("joint.py", "worker.py", "launch.json"):
    shutil.copyfile(here / fn, target / fn)
with open(sys.argv[2], "rb") as handle:
    val = pickle.load(handle)[0]
assert len(val) == 2015 and all(
    r.split in {"validation", "val"} and r.endpoint == "ic50" and r.qualifier == "=" for r in val
)
np.testing.assert_allclose(
    np.load(screen / "results/validation.npz")["target"], [observation_target(r) for r in val]
)
(target / "val.pickle").write_bytes(pickle.dumps(val, protocol=5))


def patch(file, original, replacement):
    path = target / "presto" / file
    source = path.read_text()
    assert source.count(original) == 1, (file, original)
    source = source.replace(original, replacement)
    compile(source, file, "exec")
    path.write_text(source)


runner = "scripts/runplz_presto_v6.py"
patch(
    runner,
    "range(start_step + 1, steps + 1), _build_cpu_step",
    "range(start_step + 1, 501), _build_cpu_step",
)
patch(runner, "include_999=(step % 2000 == 0 or step == steps)", "include_999=(step == 500)")
patch(
    runner,
    "        if eff_k_hard > 0 and hard_mine_parents and int(hard_decoy_shared_bank_size) > 0:",
    """        pre_mining_count=len(batch)
        if eff_k_hard > 0 and hard_mine_parents and int(hard_decoy_shared_bank_size) > 0:""",
)
patch(
    runner,
    "            ligand_epoch.commit(step, ligand_counts, dt_s)",
    """            ligand_epoch.commit(step, ligand_counts, dt_s)
            import joint
            joint.receipt(step,batch,fast_peptide_ms_rows,apc_batch,nested_batch,dia_dda_batch,
                          qad_batch,pre_mining_count,metrics,dt_s,step_vram_pk)""",
)
patch(
    "training/on_the_fly_decoys.py",
    "            group_banks[gk] = bank",
    """            group_banks[gk] = bank
            import joint
            joint.record_bank(bank)""",
)
for whitespace, weight in [(4, "rank_weight"), (8, "quant_allele_diff_rank_weight")]:
    indent = " " * whitespace
    line = indent + f"per_pair = huber_v + float({weight}) * rank_v"
    patch(
        "training/train_v8.py",
        line,
        line
        + f"\n{indent}import joint\n{indent}per_pair = joint.counterfactual(quant_allele_diff_pairs,d_pred,d_tgt,per_pair)",
    )
out = target.parent / "study.tgz"
with tarfile.open(out, "w:gz") as tgz:
    for path in sorted(target.rglob("*")):
        if path.relative_to(target).as_posix() in {"presto/" + name for name in paths} | {
            "input-sha256.json",
            "launch.json",
            "joint.py",
            "worker.py",
            "decks.json",
            "val.pickle",
            "reference-groups.json",
            "preflight.py",
            "descriptors.json",
        }:
            tgz.add(path, arcname=path.relative_to(target))
receipt = {
    "package": hashlib.sha256(out.read_bytes()).hexdigest(),
    "bytes": out.stat().st_size,
    "inputs_sha": config["archive_sha256"],
}
write(here / "gpu-package.json", receipt)
print(receipt)
