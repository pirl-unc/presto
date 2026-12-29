"""Stage rebuilt Hitlist v16 + expanded stability + canonical val assets into private GCS bucket.

Reads strictly from local verified files (zero Modal dependency, zero writes outside the
dedicated Antigravity Wave L Attempt 2 bucket). Produces ``results/input-sha256.json`` and
uploads ``shared/inputs.tar`` to ``gs://presto-wave-l-357760984037-20261229/shared/inputs.tar``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
BUCKET = "gs://presto-wave-l-357760984037-20261229"
V16_REL_DIR = "2026-12-29_hitlist-v16-rebuilt"

CANONICAL_ASSETS: dict[str, Path] = {
    "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs/allele_catalog.json": (
        REPO_ROOT
        / "artifacts"
        / "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
        / "inputs"
        / "allele_catalog.json"
    ),
    "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs/"
    "part_b_proteome_decoy_suite.json.gz": (
        REPO_ROOT
        / "artifacts"
        / "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"
        / "inputs"
        / "part_b_proteome_decoy_suite.json.gz"
    ),
    "2026-12-10_canonical-val-parquet/affinity-validation.parquet": (
        REPO_ROOT / "artifacts" / "2026-12-10_canonical-val-parquet" / "parquet" / "affinity-validation.parquet"
    ),
    "2026-12-10_canonical-val-parquet/purified-half_life-validation.parquet": (
        REPO_ROOT
        / "artifacts"
        / "2026-12-10_canonical-val-parquet"
        / "parquet"
        / "purified-half_life-validation.parquet"
    ),
    "2026-12-10_canonical-val-parquet/tcell-val.parquet": (
        REPO_ROOT / "artifacts" / "2026-12-10_canonical-val-parquet" / "parquet" / "tcell-val.parquet"
    ),
    "2026-12-12_wave9b-q1-cleavage-and-species/wave9b_cross_species_val_v2.parquet": (
        REPO_ROOT
        / "artifacts"
        / "2026-12-12_wave9b-q1-cleavage-and-species"
        / "wave9b_cross_species_val_v2.parquet"
    ),
    f"{V16_REL_DIR}/protected_embargo_peptides.json.gz": (
        REPO_ROOT / "artifacts" / "2026-12-26_protected_embargo_peptides.json.gz"
    ),
    f"{V16_REL_DIR}/expanded_stability_val.parquet": (
        REPO_ROOT / "artifacts" / "presto-v14-expanded-val" / "expanded_stability_val.parquet"
    ),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    work_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/presto-wave-l-20261229-stage")
    work_dir.mkdir(parents=True, exist_ok=True)
    v16_src = Path.home() / ".hitlist" / "releases" / "v16"
    manifest_p = v16_src / "manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing local rebuilt Hitlist v16 manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    files_to_pack: dict[str, Path] = dict(CANONICAL_ASSETS)
    files_to_pack[f"{V16_REL_DIR}/manifest.json"] = manifest_p
    for fname, meta in sorted((manifest.get("files") or {}).items()):
        p = v16_src / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing v16 file declared in manifest: {p}")
        expected_sha = meta.get("sha256")
        actual_sha = sha256_file(p)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch on {p}: expected {expected_sha}, got {actual_sha}")
        files_to_pack[f"{V16_REL_DIR}/{fname}"] = p

    digests: dict[str, str] = {}
    tar_path = work_dir / "inputs.tar"
    with tarfile.open(tar_path, "w", format=tarfile.GNU_FORMAT) as tf:
        for arc_rel, src_p in sorted(files_to_pack.items()):
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing asset {src_p}")
            digests[arc_rel] = sha256_file(src_p)
            tf.add(src_p, arcname=f"inputs/{arc_rel}")
            print(f"  + {arc_rel} ({src_p.stat().st_size:,} B)", flush=True)

    tar_sha = sha256_file(tar_path)
    tar_size = tar_path.stat().st_size
    results_dir = EXP_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "input-sha256.json").write_text(
        json.dumps(digests, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (results_dir / "inputs-tar.json").write_text(
        json.dumps(
            {
                "bucket_uri": f"{BUCKET}/shared/inputs.tar",
                "size_bytes": tar_size,
                "sha256": tar_sha,
                "v16_rel_dir": V16_REL_DIR,
                "n_files": len(digests),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[stage] Packed {tar_path} ({tar_size / 1e9:.3f} GB, sha256={tar_sha[:16]}...)", flush=True)
    if "--no-upload" not in sys.argv:
        subprocess.run(
            ["gcloud", "storage", "cp", str(tar_path), f"{BUCKET}/shared/inputs.tar"],
            check=True,
        )
        print(f"[stage] Uploaded {BUCKET}/shared/inputs.tar", flush=True)


if __name__ == "__main__":
    main()
