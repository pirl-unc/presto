"""Restore the fixed v16 release and validation files without touching live jobs."""

import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

release = "2026-12-28_hitlist-v16-open-release"
ppv = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs"
val = "2026-12-10_canonical-val-parquet"
extra = [
    f"{ppv}/allele_catalog.json",
    f"{ppv}/part_b_proteome_decoy_suite.json.gz",
    f"{val}/affinity-validation.parquet",
    f"{val}/purified-half_life-validation.parquet",
    f"{val}/tcell-val.parquet",
    "2026-12-12_wave9b-q1-cleavage-and-species/wave9b_cross_species_val_v2.parquet",
]
root = Path(sys.argv[1]) / "inputs"
source = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)
manifest = f"{release}/manifest.json"
expected = {
    manifest: "b26248bc6db889bd5838160f109083b7fe5eeb89b689ce06423a936ee63414ca",
    extra[2]: "00de6ca8c87eed3e0643bcac6afb46479121adeb967d51329fd55aa45a33bf54",
}


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    target = root / name
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    local = Path.home() / ".hitlist/releases/v16" / target.name
    if target.exists() and digest(target) == expected.get(name):
        return name, digest(target)
    if local.is_file() and digest(local) == expected.get(name):
        shutil.copyfile(local, tmp)
    else:
        with tmp.open("wb") as fh:
            for block in source.read_file(name):
                fh.write(block)
    sha = digest(tmp)
    if expected.get(name, sha) != sha:
        raise ValueError(f"{name} checksum mismatch")
    tmp.replace(target)
    print(target.name, target.stat().st_size, flush=True)
    return name, sha


fetch(manifest)
for name, metadata in json.loads((root / manifest).read_text())["files"].items():
    if name.endswith(".parquet") and Path(name).name == name:
        expected[f"{release}/{name}"] = metadata["sha256"]
with ThreadPoolExecutor(3) as pool:
    files = dict(
        pool.map(
            fetch,
            sorted(set(expected) | set(extra) | {f"{release}/protected_embargo_peptides.json.gz"}),
        )
    )
(Path(__file__).resolve().parents[1] / "results" / "input-sha256.json").write_text(
    json.dumps(files, indent=2) + "\n"
)
