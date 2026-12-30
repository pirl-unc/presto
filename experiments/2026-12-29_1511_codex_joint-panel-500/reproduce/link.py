"""A frozen offline grouping index for measured train pairs, never a model input."""

import json
import pickle
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def build(work, bundle):
    ids = {}
    for cls in (1, 2):
        with (work / f"deck-{cls}.pkl").open("rb") as f:
            deck = pickle.load(f)
        for step in deck:
            for pair in step:
                for r in pair:
                    assert r.split == "train"
                    if (
                        r.provenance.get("dataset_id") == "iedb"
                        and r.assay_method
                        and r.assay_method.detector != "unknown"
                    ):
                        key = r.provenance.get("source_record_id")
                        if key:
                            ids[key] = r.peptide
    cols = ["peptide", "provenance_id", "reference_iri", "submission_id", "pmid", "assay_method", "assay_comments", "response_measured", "has_ptm"]
    src = pq.read_table(bundle, columns=cols, filters=[("source", "=", "iedb")], use_threads=False)
    rows = src.filter(pc.is_in(src["provenance_id"], value_set=pa.array(sorted(ids)))).to_pylist()
    assert len(set(r["provenance_id"] for r in rows)) == len(rows)
    groups = {}
    index = {}
    for row in sorted(rows, key=lambda r: r["provenance_id"]):
        identity = row["provenance_id"]
        if row["peptide"].upper() != ids[identity] or row["has_ptm"]:
            continue
        ref = row["reference_iri"] or row["submission_id"] or row["pmid"]
        if ref and row["assay_method"]:
            key = ref, row["assay_method"], row["assay_comments"], row["response_measured"]
            index[identity] = groups.setdefault(key, len(groups))
    print(len(ids), len(rows), len(index), len(groups))
    (work / "reference-groups.json").write_text(json.dumps(index, sort_keys=True) + "\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
