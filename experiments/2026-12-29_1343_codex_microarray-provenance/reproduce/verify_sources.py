"""Reconcile published and deposited arrays with training rows. No model calls."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

from typing import Any

import pyarrow.compute as _compute
import pyarrow.parquet as pq

pc: Any = _compute  # Arrow registers its compute kernels at runtime.
HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE / "launch.json").read_text())["inputs"]
WENDORFF = 32903714


def check(path, expected):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected source revision {path}")


def select(path, fields, filters=None):
    return pq.read_table(path, columns=fields.split(), filters=filters, use_threads=False)


def snapshot(key):
    entry = INPUTS[key]
    root = Path(entry["root"]).expanduser()
    manifest = root / "manifest.json"
    check(manifest, entry["manifest_sha256"])
    samples = select(
        root / "samples.parquet",
        "sample_id sample_key pmid assay_preparation assay_mechanism assay_detector",
        [("split", "=", "train")],
    )
    catalog = select(root / "mhc.parquet", "mhc_id canonical_allele")
    mhc = dict(
        zip(catalog["mhc_id"].to_pylist(), catalog["canonical_allele"].to_pylist(), strict=True)
    )
    panels = {}
    chip = {}
    seen = set()
    for s in samples.to_pylist():
        keystr = s["sample_key"]
        if not keystr.startswith("pmhc:iedb:"):
            continue
        if s["pmid"]:
            seen.add(s["pmid"])
        if "High throughput multiplexed assay" not in keystr and s["pmid"] != 19864486:
            continue
        t = select(
            root / "pmhc_assays.parquet",
            "peptide mhc_ids endpoint unit qualifier value source_record_id",
            [("sample_id", "=", s["sample_id"])],
        )
        assert t.num_rows and pc.all(pc.equal(pc.list_value_length(t["mhc_ids"]), 1)).as_py()
        assert t["endpoint"].unique().to_pylist() == ["qualitative_binding"]
        assert t["unit"].unique().to_pylist() == ["binary"] and t[
            "qualifier"
        ].unique().to_pylist() == ["="]
        assert set(t["value"].unique().to_pylist()) <= {0.0, 1.0}
        ids = pc.list_element(t["mhc_ids"], 0)
        per_allele = {}
        for h in ids.unique().to_pylist():
            part = t.filter(pc.equal(ids, h))
            per_allele[mhc[h]] = [len(part), int(pc.sum(part["value"]).as_py())]
            if s["pmid"] == WENDORFF:
                alle = mhc[h]
                assert alle.startswith("HLA-DRA*01:01/HLA-DRB1*")
                assert pc.count_distinct(part["peptide"]).as_py() == len(part)
                chip[alle.split("/")[1]] = dict(
                    zip(part["peptide"].to_pylist(), part["value"].to_pylist(), strict=True)
                )
        if s["pmid"] == WENDORFF:
            assert pc.count_distinct(t["source_record_id"]).as_py() == len(t)
        panels[keystr] = dict(
            **s,
            rows=len(t),
            positive=int(pc.sum(t['value']).as_py()),
            peptides=pc.count_distinct(t['peptide']).as_py(),
            rows_and_positive=per_allele,
        )
    return root, panels, chip, seen


def verify_source(root, chip, seen):
    manifest = json.loads((root / "manifest.json").read_text())
    binding = Path(manifest["sources"]["bundle_dir"]) / "binding.parquet"
    check(binding, INPUTS["binding_sha256"])
    fields = "pmid assay_method assay_comments"
    meta = select(binding, fields, [("pmid", "in", list(seen))])
    explicit = Counter(
        p
        for p, m, c in zip(*(meta[f].to_pylist() for f in fields.split()), strict=True)
        if re.search(r"micro[- ]?array|peptide[- ]?array|peptide chip|peparray", c or "", re.I)
        or re.search("array|chip", m or "", re.I)
    )
    assert not len(select(binding, "pmid", [("pmid", "=", 32482711)]))
    t = select(
        binding,
        "peptide mhc_restriction assay_location_in_reference assay_iri "
        "qualitative_measurement quantitative_value reference_iri",
        [("pmid", "=", WENDORFF)],
    )
    assert pc.count_distinct(t["assay_iri"]).as_py() == len(t) == sum(map(len, chip.values()))
    assert t["quantitative_value"].null_count == len(t)
    assert t["assay_location_in_reference"].unique().to_pylist() == ["Author Provided"]
    assert set(t["qualitative_measurement"].unique().to_pylist()) == {"Positive", "Negative"}
    assert set(t["mhc_restriction"].unique().to_pylist()) == set(chip)
    for a, calls in chip.items():
        p = t.filter(pc.equal(t["mhc_restriction"], a))
        assert pc.count_distinct(p["peptide"]).as_py() == len(p)
        assert calls == dict(
            zip(
                p["peptide"].to_pylist(),
                pc.equal(p["qualitative_measurement"], "Positive").to_pylist(),
                strict=True,
            )
        )
    return dict(
        pmids_scanned=len(seen),
        array_mentions=explicit,
        iedb=t["reference_iri"].unique().to_pylist(),
        matched_rows=len(t),
        quantitative_values=0,
    )


def compare_arrays(w):
    data = {}
    designs = []
    for key, item in INPUTS["arrays"].items():
        path = Path(item["path"])
        check(path, item["sha256"])
        signals = Counter()
        seqs = Counter()
        with path.open() as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                value, peptide, *_ = line.split()
                signals[int(value)] += 1
                seqs[peptide] += 1
        assert all(len(x) == 13 for x in seqs)
        designs.append(seqs)
        data[key] = dict(
            spots=sum(seqs.values()),
            unique=len(seqs),
            multiplicity=Counter(seqs.values()),
            negative_one=signals[-1],
            zero=signals[0],
        )
    assert designs[0] == designs[1]
    a = set(designs[0])
    data["exact_shared"] = len(a & w)
    for k in (8, 9, 13):

        def words(x, n=k):
            s = x.replace("I", "L")
            return {s[i : i + n] for i in range(len(s) - n + 1)}

        ref = {v for x in w for v in words(x)}
        data[f"osterbye_with_shared_IL_{k}mer"] = sum(bool(words(x) & ref) for x in a)
    return data


def main():
    old, _, g1, _ = snapshot("g1")
    root, panels, chip, seen = snapshot("current")
    assert g1 == chip and len(chip) == 6
    w = set(next(iter(chip.values())))
    assert len(w) == 69815 and all(set(v) == w for v in chip.values())
    path = old / "protected_embargo_peptides.json.gz"
    check(path, INPUTS["embargo_sha256"])
    with gzip.open(path, "rt") as f:
        protected = set(json.load(f)["cls2_peptides"])
    shared = {s[i : i + 8] for s in protected for i in range(len(s) - 7)}
    excluded = {s for s in w if any(s[i : i + 8] in shared for i in range(len(s) - 7))}
    kept = w - excluded
    old_counts = dict(
        exact=len(w & protected),
        any_shared8=len(excluded),
        retained=len(kept) * len(chip),
        positive=sum(int(v[s]) for v in chip.values() for s in kept),
    )
    prior = json.loads(
        (
            HERE.parents[1]
            / "2026-12-29_1237_codex_register-and-affinity-learning/results/training.json"
        ).read_text()
    )["class2"]
    assert old_counts["retained"] == prior["microarray"]["rows"] and old_counts["positive"] == 8162
    result = dict(
        panels=panels,
        g1_mask_check=old_counts,
        deposit=verify_source(root, chip, seen),
        osterbye=compare_arrays(w),
    )
    (HERE.parent / "source_counts.json").write_text(
        json.dumps(result, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
