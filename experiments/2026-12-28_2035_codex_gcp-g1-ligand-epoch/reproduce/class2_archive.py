"""Reconcile the public archive with pre-split contributors and open v16 EL samples."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tarfile

import pyarrow.parquet as pq
from class2_coverage import HOME, NS, raw_pairs, reference, require, verify
from compare_external import RESULTS


def count(args):
    verify(args.current, 9)
    records = reference(args.archive)
    train, _ = raw_pairs(args.current, 'train')
    val, _ = raw_pairs(args.current, 'validation')
    counts = {}
    samples = defaultdict(set)
    with tarfile.open(args.archive, 'r|gz') as tf:
        for member in tf:
            if not member.name.endswith(('_el', '_ba')):
                continue
            counts[member.name] = tally = Counter()
            fh = tf.extractfile(member)
            if fh is None:
                raise ValueError(member.name)
            for i, line in enumerate(fh, 1):
                if member.name.endswith('_ba'):
                    tally[records[f'{NS}:{Path(member.name).name}:line:{i}'][2]] += 1
                else:
                    p, y, sample, *_ = line.split()
                    require(y in (b'0', b'1'), 'Unexpected EL label')
                    tally[y.decode()] += 1
                    if y == b'1':
                        samples[sample.decode()].add(p.decode())
    binding = args.bundle / 'binding.parquet'
    links = pq.read_table(
        binding,
        filters=[('netmhciipan43_source_records', '!=', '')],
        columns=['netmhciipan43_source_records', 'source'],
    )
    credited = set()
    remainder = Counter()
    for r in links.to_pylist():
        for rid in r['netmhciipan43_source_records'].split(';'):
            credited.add(rid)
            k = records[rid][0]
            if k not in train and k not in val:
                remainder[r['source']] += 1
    require(credited == records.keys(), 'Missing upstream links')
    # Use the broadest available peptide-only coverage. A hit does not imply an assay match.
    public = set().union(*samples.values())
    unseen = set(public)
    unseen_il = {p.replace('I', 'L') for p in public}

    def consider(column):
        x = column.unique().to_pylist()
        unseen.difference_update(x)
        unseen_il.difference_update(p.replace('I', 'L') for p in x if p)

    for file in (binding, args.bundle / 'mhc_ligand_ms_observations.parquet'):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=131072, columns=['peptide']):
            consider(batch.column(0))
    for split in ('train', 'validation'):
        ids = pq.read_table(
            args.current / 'samples.parquet', filters=[('split', '=', split)], columns=['sample_id']
        )['sample_id']
        for batch in pq.read_table(
            args.current / 'mhc_ms_peptides.parquet',
            filters=[('sample_id', 'in', ids.to_pylist())],
            columns=['peptide'],
        ).to_batches():
            consider(batch.column(0))
    missing = {p for p in public if p.replace('I', 'L') in unseen_il}
    out = dict(
        test_accessed=False,
        partitions=counts,
        affinity_contributors=len(credited),
        unresolved_links=remainder,
        el_peptides=len(public),
        el_samples=len(samples),
        exact_miss=len(unseen),
        il_miss=len(missing),
        el_tokens={
            s: dict(unique=len(ps), unmatched_il=len(ps & missing))
            for s, ps in sorted(samples.items())
        },
    )
    (RESULTS / 'class2-archive.json').write_text(json.dumps(out, indent=2) + '\n')
    print(len(credited), len(public), len(samples), len(unseen), len(missing), remainder)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--current', type=Path, default=HOME / 'releases/v16')
    p.add_argument(
        '--archive', type=Path, default=HOME / 'netmhciipan-4.3-NetMHCIIpan_train.tar.gz'
    )
    p.add_argument('--bundle', type=Path, default=HOME / 'dataset/bundles/2026-12-29T04-13-34Z')
    count(p.parse_args())
