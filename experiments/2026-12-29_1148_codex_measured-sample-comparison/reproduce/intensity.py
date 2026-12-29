"""Optional train-only reconstruction of the variable MS run-size distribution."""

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

import pyarrow as pa
import pyarrow.compute as _pc_mod
import pyarrow.parquet as pq
from presto.data import hitlist_v2_loader as v
from presto.data.corpus_loader import load_protected_embargo_sidecar

pc: Any = _pc_mod  # PyArrow generates compute functions at import time.
release = Path(sys.argv[1])
policy = v.HitlistV2LoadPolicy(splits=("train",), allow_test_split=False)
samples = v._filter_samples_table(
    pq.read_table(
        release / "samples.parquet",
        filters=[("split", "=", "train")],
        columns=[
            "sample_id",
            "split",
            "mhc_ids",
            "mhc_class",
            "pmid",
            "species_mhc",
            "study_id",
            "has_predicted_restriction",
        ],
    ),
    policy,
)
print(len(samples), file=sys.stderr)
assert len(samples) == 32225
excluded = {
    r["mhc_id"]
    for r in pq.read_table(release / "mhc.parquet", columns=["mhc_id", "species"]).to_pylist()
    if (r["species"] or "").lower().startswith(policy.exclude_mhc_species)
}
protected = load_protected_embargo_sidecar(release / "protected_embargo_peptides.json.gz")
rows = pq.read_table(
    release / "mhc_ms_peptides.parquet",
    filters=[("sample_id", "in", samples["sample_id"].to_pylist())],
    columns=[
        "sample_id",
        "peptide",
        "mhc_ids",
        "detected",
        "is_primary_precursor",
        "is_predicted_restriction",
        "is_potential_contaminant",
        "intensity",
        "intensity_unit",
        "lod_value",
        "lod_basis",
    ],
    use_threads=False,
)


def positive(x):
    return pc.fill_null(pc.and_(pc.is_finite(x), pc.greater(x, 0)), False)


det = pc.fill_null(rows["detected"], True)
units = pc.utf8_lower(
    pc.utf8_trim_whitespace(pc.fill_null(rows["intensity_unit"].cast(pa.string()), ""))
)
obs = pc.and_(
    pc.and_(det, positive(rows["intensity"])),
    pc.invert(pc.is_in(units, value_set=pa.array(["log2_fold_change", "ratio_or_fold_change"]))),
)
lod = pc.and_(
    pc.invert(det),
    pc.and_(
        pc.equal(pc.fill_null(rows["lod_basis"].cast(pa.string()), ""), "reported_lloq"),
        positive(rows["lod_value"]),
    ),
)
take = pc.and_(pc.fill_null(rows["is_primary_precursor"], True), pc.or_(obs, lod))
rows = v._join_samples_columns(rows.filter(take), samples)
rows, _ = v._filter_canonical_peptides_and_hygiene(
    rows,
    policy=policy,
    excluded_mhc_ids=excluded,
    exclude_prefixes=policy.exclude_mhc_species,
    protected=protected,
    is_val_req=False,
)
rows = rows.filter(pc.greater(pc.list_value_length(rows["mhc_ids"]), 0))
table = pa.table(
    {
        "sample": rows["sample_id"],
        "unit": pc.fill_null(rows["intensity_unit"].cast(pa.string()), "arbitrary_intensity"),
        "detected": pc.cast(pc.fill_null(rows["detected"], True), pa.int32()),
    }
)
sizes = table.group_by(["sample", "unit"], use_threads=False).aggregate(
    [("detected", "count"), ("detected", "sum")]
)
caps = []
for _, _, n, observed in zip(*[sizes[c].to_pylist() for c in sizes.column_names], strict=True):
    if n < 4:
        continue
    if n <= 16 or observed in (0, n):
        caps.append(min(n, 16))
    else:
        censored = min(4, n - observed)
        caps.append(censored + min(observed, 16 - censored))
print(len(rows), len(caps), Counter(caps), file=sys.stderr)
assert (len(rows), len(caps)) == (3467424, 2184)
print(json.dumps(dict(sorted(Counter(caps).items()))))
