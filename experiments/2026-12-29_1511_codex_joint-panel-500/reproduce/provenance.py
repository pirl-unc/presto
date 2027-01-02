"""Trace only already-sampled training IDs to source records. No new model features."""

import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import joint
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def audit(folder, bundle):
    report = {}
    with bundle.open("rb") as f:
        report["binding_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    panels = {}
    for cls in (1, 2):
        with (folder / f"deck-{cls}.pkl").open("rb") as f:
            deck = pickle.load(f)
        grouped, _ = joint.plan(deck, cls, round(0.65 * 48 * cls))
        panels[cls] = [
            [r.provenance["source_record_id"] for i in selected for r in row[i]]
            for row in grouped
            for _, selected in joint.groups(row)
        ]
    wanted = {rid for column in panels.values() for panel in column for rid in panel}
    terms = ["provenance_id", "reference_iri", "submission_id", "pmid", "assay_method", "assay_comments", "response_measured", "has_ptm"]
    source = pq.read_table(
        bundle, columns=terms, filters=[("source", "=", "iedb")], use_threads=False
    )
    source = source.filter(pc.is_in(source["provenance_id"], value_set=pa.array(sorted(wanted))))
    index = {row["provenance_id"]: row for row in source.to_pylist()}
    assert len(index) == len(source) == len(wanted)
    for cls in (1, 2):
        counts = Counter()
        sources = Counter()
        for ids in panels[cls]:
            rows = [index[k] for k in ids]
            refs = {r["reference_iri"] or r["submission_id"] or r["pmid"] for r in rows}
            counts["total"] += 1
            counts["any_ptm"] += int(any(r["has_ptm"] for r in rows))
            if any(not r for r in refs):
                counts["missing"] += 1
            elif len(refs) > 1:
                counts["mixed"] += 1
            else:
                sources[str(next(iter(refs)))] += 1
                counts["same_reference"] += 1
                counts["also_same_method"] += int(len({r["assay_method"] for r in rows}) == 1)
                counts["also_same_metadata"] += int(
                    len(
                        {
                            (r["assay_method"], r["assay_comments"], r["response_measured"])
                            for r in rows
                        }
                    )
                    == 1
                )
        report["I" * cls] = dict(counts=counts, references=dict(sources.most_common()))
        print(cls, counts, len(sources), sources.most_common(3))
    (Path(__file__).resolve().parents[1] / "results/provenance.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
