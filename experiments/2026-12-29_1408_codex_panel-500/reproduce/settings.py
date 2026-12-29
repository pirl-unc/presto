from pathlib import Path
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = HERE.parents[2]
BASE = REPO / 'experiments/2026-12-28_2035_codex_gcp-g1-ligand-epoch'
WORK = Path(os.environ.get("PANEL_WORK", "/private/tmp/presto-panel-20261229"))
OLD = Path(os.environ.get("G1_PATH", "/private/tmp/presto-ligand-gcp-20261228"))
RELEASE = Path(os.environ.get("HITLIST", str(Path.home() / '.hitlist/releases/v16')))
RESULT = Path(os.environ.get("PANEL_RESULT", EXP / "results"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")
