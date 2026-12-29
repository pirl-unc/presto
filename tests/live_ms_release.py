"""Narrow Parquet inputs for the live MS tests. Keep all rows of the requested split."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zlib import crc32

import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# Arrow generates the compute functions at import time.
pc: Any = _pc


def ms_releases(release: Path, tmp_path: Path, *, bulk: bool, parts: int = 6) -> Iterator[Path]:
    """Keep full samples for bulk integrity audits and full studies for presence deduplication."""
    with TemporaryDirectory(dir=tmp_path) as root:
        yield from _partition(release, Path(root), bulk, parts)


def _partition(release: Path, root: Path, bulk: bool, parts: int) -> Iterator[Path]:
    split = ["train"] if bulk else ["val", "validation"]
    samples = pq.read_table(release / "samples.parquet", filters=[("split", "in", split)])
    # Do not repeat unused cell lines, full pathway annotations, etc. over millions of rows.
    columns = {
        "sample_id",
        "study_id",
        "dataset_id",
        "pmid",
        "split",
        # Most facts inherit their alleles from the sample.
        "mhc_ids",
        "mhc_class",
        "species_mhc",
        "mhc_resolution_status",
        "ms_prep_protocol",
        "digestion_enzyme",
        "fdr_tier",
        "has_predicted_restriction",
        "mhc_allele_set_completeness",
    }
    if not bulk:
        columns.update(name for name in samples.column_names if name.startswith("ms_"))
    samples = samples.select([name for name in samples.column_names if name in columns])
    # The MS normalizer decides whether to enable legacy mappings across the whole split.
    pq.write_table(samples, root / "samples.parquet")

    facts = "bulk_ms_peptides.parquet" if bulk else "mhc_ms_peptides.parquet"
    fields = [
        "obs_id",
        "sample_id",
        "peptide",
        "mhc_ids",
        "detected",
        "is_primary_precursor",
        "is_predicted_restriction",
        "is_potential_contaminant",
    ]
    if not bulk:
        fields.extend(["peptide_proforma", "retention_time_min", "irt", "ion_mobility_inv_k0"])
    scanner = ds.dataset(release / facts, format="parquet").scanner(
        filter=ds.field("sample_id").isin(samples["sample_id"].combine_chunks()),
        columns=fields,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )
    # Hash only the small sample table. Split batches with Arrow, preserving original order.
    key = samples["sample_id" if bulk else "study_id"]
    bins = pa.array([crc32(str(v).encode()) % parts for v in key.to_pylist()])
    ids = samples["sample_id"].combine_chunks()
    targets: dict[int, Path] = {}
    with ExitStack() as stack:
        writers = {}
        for batch in scanner.to_batches():
            if not batch.num_rows:
                continue
            group = pc.take(bins, pc.index_in(batch["sample_id"], value_set=ids))
            for i in pc.unique(group).to_pylist():
                if i not in writers:
                    target = root / str(i)
                    target.mkdir()
                    (target / "mhc.parquet").symlink_to(release / "mhc.parquet")
                    (target / "samples.parquet").symlink_to(root / "samples.parquet")
                    if bulk:
                        # Required for opening a release, even for bulk-only checks.
                        name = "mhc_ms_peptides.parquet"
                        pq.write_table(pq.read_schema(release / name).empty_table(), target / name)
                    targets[i] = target
                    writers[i] = stack.enter_context(pq.ParquetWriter(target / facts, batch.schema))
                writers[i].write_batch(batch.filter(pc.equal(group, i)))
    yield from targets.values()
