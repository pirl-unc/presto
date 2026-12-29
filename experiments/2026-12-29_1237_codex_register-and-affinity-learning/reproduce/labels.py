"""Aggregate support for measured labels using the immutable GCP loader and train embargo."""

from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from presto.data import hitlist_v2_loader as v
from presto.data.corpus_loader import load_protected_embargo_sidecar

root = Path(sys.argv[1])
assert (
    hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest()
    == "b26248bc6db889bd5838160f109083b7fe5eeb89b689ce06423a936ee63414ca"
)
source = v._PureArrowV2Release(root)
source._cache["peptide_mappings"] = pa.table({})


def binding_only(rel, method_name, *, sample_ids=None):
    if method_name != "pmhc_assays":
        return pa.table({})
    assert sample_ids is not None
    return pq.read_table(
        root / "pmhc_assays.parquet",
        filters=[
            ("sample_id", "in", sample_ids.to_pylist()),
            ("endpoint", "in", [*v._QUANT_AFFINITY_ENDPOINTS, "qualitative_binding"]),
        ],
    )


tables = {}
build = v._build_columnar_arrow_pool


def record_table(table, **kw):
    tables[kw["stream_name"]] = table
    return build(table, **kw)


with (
    patch.object(v, "_build_columnar_arrow_pool", record_table),
    patch.object(v, "_open_v2_release", return_value=source),
    patch.object(source, "mhc_ms_peptides", return_value=None),
    patch.object(v, "_read_v2_fact", binding_only),
):
    loaded = v.load_hitlist_v2_release(
        root,
        policy=v.HitlistV2LoadPolicy(splits=("train",), load_bulk_ms=False, load_contrasts=False),
        protected=load_protected_embargo_sidecar(root / "protected_embargo_peptides.json.gz"),
    )
assert not loaded.test_accessed
names = {
    r['mhc_id']: r['canonical_allele']
    for r in pq.read_table(root / 'mhc.parquet', columns=['mhc_id', 'canonical_allele']).to_pylist()
}


def top(c):
    return {str(k): n for k, n in c.most_common(8)}


def fields(pool, keys):
    # Lossless compaction drops all-null assay fields.
    assert set(keys) - set(pool.column_names) <= {"temperature_c", "ph", "incubation_time_min"}
    arrays = [pool[k].to_pylist() if k in pool.column_names else [None] * len(pool) for k in keys]
    assert all(len(x) == len(pool) for x in arrays)
    return zip(*arrays, strict=True)


def chip_support(q):
    # Audit only. Paper identifiers never become model features.
    labels = defaultdict(lambda: defaultdict(set))
    totals = Counter()
    sample_ids = set()
    for study, sample, pep, mids, value, qualifier in fields(
        q, ["study_id", "sample_id", "peptide", "mhc_ids", "value", "qualifier"]
    ):
        if study != "pmid:32903714":
            continue
        totals["rows"] += 1
        if not mids or len(mids) != 1 or qualifier != "=" or value not in (0.0, 1.0):
            continue
        labels[pep][mids[0]].add(int(value))
        sample_ids.add(sample)
    alleles = sorted({h for by_allele in labels.values() for h in by_allele})
    totals.update(alleles=len(alleles), peptides=len(labels), samples=len(sample_ids))
    left, right = Counter(), Counter()
    for by_allele in labels.values():
        ok = {h: next(iter(v)) for h, v in by_allele.items() if len(v) == 1}
        totals["distinct_unambiguous_cells"] += len(ok)
        totals["complete_peptides"] += int(len(ok) == len(alleles))
        totals["discordant_peptides"] += int(len(set(ok.values())) > 1)
        for a, b in combinations(sorted(ok), 2):
            if ok[a] > ok[b]:
                left[a, b] += 1
            if ok[a] < ok[b]:
                right[a, b] += 1
    groups = left.keys() & right.keys()
    totals["allele_pairs_with_both_directions"] = len(groups)
    totals["possible_opposite_pairs"] = sum(left[pair] * right[pair] for pair in groups)
    return dict(totals)


def audit(cls):
    q = tables[cls + "_qualitative_binding"]
    quant = tables[cls + "_quantitative_affinity"]
    out = {"qualitative": len(q), "quantitative": len(quant)}
    if cls == "class2":
        out["microarray"] = chip_support(q)
    methods = ["assay_preparation", "assay_mechanism", "assay_detector"]
    for key in [
        "unit",
        "value",
        "qualifier",
        "dataset_id",
        "study_id",
        "assay_detector",
        "assay_mechanism",
    ]:
        out[key] = top(Counter(q[key].to_pylist()))
    out["by_dataset_value"] = top(Counter(fields(q, ["dataset_id", "value"])))
    out["by_study_value"] = top(Counter(fields(q, ["study_id", "value"])))
    out["missing_conditions"] = [
        k for k in ("temperature_c", "ph", "incubation_time_min") if k not in quant.column_names
    ]
    out["methods"] = top(Counter(fields(q, methods)))
    out["mhc_bag_size"] = top(Counter(len(m or []) for m in q['mhc_ids'].to_pylist()))
    out["quant_endpoints"] = top(Counter(quant['endpoint'].to_pylist()))
    out["unique_qualitative_peptides"] = len(set(q["peptide"].to_pylist()))
    out["qualitative_labels_by_locus"] = top(
        Counter(names[m[0]].split("*")[0] for m in q['mhc_ids'].to_pylist() if m and len(m) == 1)
    )
    panels = defaultdict(lambda: defaultdict(set))
    attrs = [
        "study_id",
        "dataset_id",
        "unit",
        *methods,
        "temperature_c",
        "ph",
        "incubation_time_min",
    ]
    for peptide, mids, endpoint, qual, value, *conditions in fields(
        quant, ["peptide", "mhc_ids", "endpoint", "qualifier", "value", *attrs]
    ):
        if (
            endpoint != "ic50"
            or qual != "="
            or not mids
            or len(mids) != 1
            or not conditions[0]
            or not value
        ):
            continue
        panels[tuple(conditions)][peptide].add(mids[0])
    counts = Counter()
    for panel, by_pep in panels.items():
        pairs = defaultdict(set)
        for pep, ids in by_pep.items():
            for key in combinations(sorted(ids), 2):
                pairs[key].add(pep)
        involved = set()
        for (a, b), peps in pairs.items():
            if len(peps) < 2:
                continue
            counts["allele_pair_groups"] += 1
            for pep in peps:
                involved.update(((pep, a), (pep, b)))
        counts["eligible_cells"] += len(involved)
        counts["panels"] += int(bool(involved))
        if involved:
            counts["with_known_detector"] += int(panel[5] not in (None, "", "unknown"))
    out["ic50_training_rectangles"] = dict(counts)
    return out


result = {c: audit(c) for c in ("class1", "class2")}
print(json.dumps(result, indent=2))
(Path(__file__).resolve().parents[1] / "results/training.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
