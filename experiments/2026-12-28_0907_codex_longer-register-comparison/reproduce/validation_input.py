"""Bind validation scoring to the checked training release, isolating later local rebuilds."""

import hashlib
import io
import json
from pathlib import Path

from prepare import V16

FILENAME = "structural_registers.parquet"
MANIFEST = "b26248bc6db889bd5838160f109083b7fe5eeb89b689ce06423a936ee63414ca"


def get_rows(score, expected, scratch):
    import pyarrow.parquet as pq
    import evaluate

    sha = next(v for k, v in expected["inputs"].items() if k.endswith(FILENAME))
    local = Path.home() / ".hitlist/releases/v16" / FILENAME
    if local.is_file() and score.digest(local) == sha:
        raw = local.read_bytes()
    else:
        import modal

        volume = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)
        manifest = b"".join(volume.read_file(V16 + "/manifest.json"))
        if (
            hashlib.sha256(manifest).hexdigest() != MANIFEST
            or json.loads(manifest)["files"][FILENAME]["sha256"] != sha
        ):
            raise RuntimeError("Volume release changed since submission")
        raw = b"".join(volume.read_file(V16 + "/" + FILENAME))
    if hashlib.sha256(raw).hexdigest() != sha:
        raise RuntimeError("Unexpected structural input")
    rows = pq.read_table(io.BytesIO(raw), filters=[("split", "=", "validation")])
    if len(rows) != 102 or set(rows.column("split").to_pylist()) != {"validation"}:
        raise RuntimeError("Unexpected validation rows")
    scratch = Path(scratch) / "structures"
    scratch.mkdir()
    pq.write_table(rows, scratch / FILENAME)
    before = evaluate.V16
    evaluate.V16 = scratch
    try:
        return score.get_rows()
    finally:
        evaluate.V16 = before
