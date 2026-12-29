"""Collect verified public catalog files and the Linux wheels for a private DLVM."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

work = Path(sys.argv[1])
catalog = Path.home() / ".cache" / "mhcseqs"
manifest = catalog / "mhc-catalog-manifest.json"
meta = json.loads(manifest.read_text())
assert meta["version"] == "2.63.0"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


bundle = work / "deps.tar"
hashes = {}
with tarfile.open(bundle, "w", format=tarfile.GNU_FORMAT) as tar:
    for name in [
        "mhc-catalog-manifest.json",
        "mhc-full-seqs.csv",
        "mhc-merge-report.txt",
        "mhc-validation-report.txt",
    ]:
        source = catalog / name
        key = "catalog/" + name
        hashes[key] = sha(source)
        if source != manifest and hashes[key] != meta["files"][name]["sha256"]:
            raise ValueError(name)
        tar.add(source, arcname=key)
    for wheel in sorted((work / "deps/wheels").glob("*.whl")):
        key = "wheels/" + wheel.name
        hashes[key] = sha(wheel)
        tar.add(wheel, arcname=key)
digest = sha(bundle)
result = Path(__file__).resolve().parents[1] / "results" / "offline-inputs.json"
result.write_text(
    json.dumps(dict(catalog=meta["source_url"], sha256=digest, files=hashes), indent=2) + "\n"
)
print(digest)
