"""Check assay descriptor coverage on original train metadata and inspect saved offset layers."""

import argparse
from collections import Counter
import hashlib
import io
import json
import sys
import tarfile
import tempfile

import modal
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from affinity_audit import RESULTS
from prepare import HERE, PIN, V16, package, save
from validation_input import MANIFEST


def main():
    from presto.data.assay_measurement import AXES, AssayMethod
    from presto.models.presto_v8 import resolve_binding_output_head

    v = modal.Volume.from_name("presto-checkpoints", create_if_missing=False)
    manifest = b"".join(v.read_file(V16 + "/manifest.json"))
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST
    files = json.loads(manifest)["files"]

    def read(name, fields, filters):
        raw = b"".join(v.read_file(V16 + "/" + name))
        assert hashlib.sha256(raw).hexdigest() == files[name]["sha256"]
        return pq.read_table(io.BytesIO(raw), columns=fields, filters=filters)

    axes = ["preparation", "mechanism", "detector"]
    cols = ["assay_" + a for a in axes]
    samples = read("samples.parquet", ["sample_id", "split", *cols], [("split", "=", "train")])
    assert set(samples["split"].to_pylist()) == {"train"}
    assay = read(
        "pmhc_assays.parquet",
        ["sample_id", "endpoint"],
        [("sample_id", "in", samples["sample_id"].to_pylist())],
    )
    grouped = assay.group_by(["sample_id", "endpoint"]).aggregate([("endpoint", "count")])
    merged = grouped.join(samples, keys="sample_id", join_type="inner")
    assert len(merged) == len(grouped)
    counts = Counter()
    for row in merged.to_pylist():
        ep = row["endpoint"]
        if ep not in (
            "ic50",
            "mhc_binding_ic50",
            "kd_via_ic50",
            "kd_ic50",
            "half_life",
            "t_half",
            "ec50",
            "kd",
            "tm",
            "qualitative_binding",
        ):
            continue
        raw = [str(row[c] or "").strip().lower() for c in cols]
        normalized = [x if x in AXES[a] else "unknown" for x, a in zip(raw, axes, strict=True)]
        head = (
            resolve_binding_output_head("ic50", AssayMethod(*normalized))
            if ep in ("ic50", "mhc_binding_ic50")
            else ""
        )
        counts[(ep, *raw, *normalized, head)] += row["endpoint_count"]
    keys = ["endpoint", *cols, *axes, "expected_ic50_route"]
    coverage = [dict(zip(keys, key, strict=True), n=n) for key, n in sorted(counts.items())]
    verify_routes(coverage)
    record(coverage, len(assay))


def verify_routes(coverage):
    from presto.data.arrow_pool import _ColumnarArrowRowStore
    from presto.data.assay_measurement import AssayMethod
    from presto.models.presto_v8 import resolve_binding_output_head, resolve_stability_output_head

    axes = ["preparation", "mechanism", "detector"]
    cols = ["assay_" + a for a in axes]
    # Exercise the deployed Arrow materializer on each distinct IC50 descriptor
    # with placeholder fields. No underlying measurements are read.
    store = _ColumnarArrowRowStore(pa.table({}))
    for row in coverage:
        if not row["expected_ic50_route"] and row["endpoint"] != "t_half":
            continue
        stub = dict(
            endpoint=row["endpoint"],
            split="train",
            mhc_ids=[1],
            peptide="AAAAAAAAA",
            qualifier="=",
            value=1.0,
            unit="nM" if row["expected_ic50_route"] else "min",
            **{key: row[key] for key in cols},
        )
        obs = store._row_to_obs_dict(0, stub)
        method = AssayMethod(**(obs.get("assay_method") or {}))
        assert all(getattr(method, key) == row[key] for key in axes)
        if row["expected_ic50_route"]:
            assert obs["endpoint"] == "ic50"
            assert resolve_binding_output_head("ic50", method) == row["expected_ic50_route"]
        else:
            assert obs["endpoint"] == "half_life"
            assert resolve_stability_output_head("half_life", method) == "half_life"
    print("Verified IC50 and half-life routing for all archived descriptor combinations.")


def record(coverage, n):
    weights = {}
    for step in range(500, 3001, 500):
        ck = torch.load(
            RESULTS / "runs/G1" / f"step-{step:05d}.pt", map_location="cpu", weights_only=False
        )
        assert (
            ck["step"] == step
            and ck["run_id"]
            == json.loads((RESULTS / "progress.json").read_text())["arms"]["G1"]["run_id"]
        )
        weights[step] = {
            k: float(w.abs().max())
            for k, w in ck["model_state_dict"].items()
            if (k.startswith("aff_assay_") and ".3." in k) or k.startswith("stab_head_")
        }
        assert len(weights[step]) > 0
        del ck
    summary = dict(
        manifest=MANIFEST,
        revision=PIN,
        split="train",
        test_accessed=False,
        source_rows=n,
        records=coverage,
        max_abs_by_parameter=weights,
    )
    save(RESULTS / "assay-inputs.json", summary)
    for row in coverage:
        if row["expected_ic50_route"]:
            print(*row.values(), flush=True)
    print({k: v for k, v in weights[3000].items() if "ic50_fluor" in k})


if __name__ == "__main__":
    torch.set_num_threads(1)
    archive = package()[0]
    assert (
        hashlib.sha256(archive).hexdigest()
        == json.loads((HERE / "launch.json").read_text())["source_sha256"]
    )
    with tempfile.TemporaryDirectory() as folder:
        with tarfile.open(fileobj=io.BytesIO(archive)) as src:
            src.extractall(folder, filter="data")
        sys.path.insert(0, folder)
        parser = argparse.ArgumentParser()
        parser.add_argument("--offline", action="store_true")
        parser.add_argument("--refresh-weights", action="store_true")
        args = parser.parse_args()
        if args.offline:
            saved = json.loads((RESULTS / "assay-inputs.json").read_text())
            assert saved["manifest"] == MANIFEST and saved["revision"] == PIN
            verify_routes(saved["records"])
            if args.refresh_weights:
                record(saved["records"], saved["source_rows"])
        else:
            main()
