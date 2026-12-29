"""Count source, allele, label and holdout coverage. Use only train and validation."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from presto.data import hitlist_v2_loader as loader
from presto.data.corpus_loader import load_protected_embargo_sidecar
from presto.data.modular import observation_target
from compare_external import RESULTS, panel

ARCHIVE = "876062f827777b8a4f12d16bd8ec3e3089e4c4672eb09a41c5010a015931f94f"
PINS = {
    8: "b26248bc6db889bd5838160f109083b7fe5eeb89b689ce06423a936ee63414ca",
    9: "89553a1bc703cc1cf9516cddbfa73c3d838a063c4064f2fbbca50346e0e7d263",
}
HOME = Path.home() / ".hitlist"
NS = "netmhciipan43_ba"
TAG = "netmhciipan_4_3"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(root, version):
    manifest = root / "manifest.json"
    require(digest(manifest) == PINS[version], "Release manifest mismatch")
    meta = json.loads(manifest.read_text())
    for f in ("pmhc_assays.parquet", "samples.parquet", "mhc.parquet"):
        require(digest(root / f) == meta["files"][f]["sha256"], f)


def normalize(name):
    """Canonical pairs from the release and short names from the older validation panel."""
    if name.startswith('HLA-DRA*01:01/'):
        name = name.split('/')[1]
    if name.startswith('HLA-DRB'):
        return name.replace('HLA-', '').replace('*', '_').replace(':', '')
    if name.startswith(('HLA-DPA', 'HLA-DQA')):
        return name.replace('*', '').replace(':', '').replace('/HLA-', '-').replace('/', '-')
    if name.startswith(('H2-A', 'H2-E')) and '/' in name:
        alpha, beta = name.split('/')
        tail = beta.split('*')[-1]
        if alpha.endswith('*' + tail):
            return 'H-2-I' + name[3] + tail
    return name


def reference(path):
    require(digest(path) == ARCHIVE, 'DTU archive changed')
    entries = {}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if not member.name.endswith('_ba'):
                continue
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(member.name)
            for i, line in enumerate(handle, 1):
                peptide, y, restriction, *_ = line.decode().split()
                score = float(y)
                nm = 50000 ** (1 - min(1, max(0, score)))
                q = '<=' if score >= 1 else '>=' if score <= 0 else '='
                entries[f'{NS}:{Path(member.name).name}:line:{i}'] = ((peptide, restriction), nm, q)
    require(len(entries) == 129110, 'Incomplete BA archive')
    return entries


def raw_pairs(root, split):
    require(split in ('train', 'validation'), 'Split forbidden')
    names = {
        r['mhc_id']: normalize(r['canonical_allele'])
        for r in pq.read_table(
            root / 'mhc.parquet', columns=['mhc_id', 'canonical_allele']
        ).to_pylist()
    }
    samples = {
        r['sample_id']: r
        for r in pq.read_table(
            root / 'samples.parquet',
            filters=[('split', '=', split), ('mhc_class', '=', 'II')],
            columns=['sample_id', 'mhc_ids', 'pmid', 'dataset_id'],
        ).to_pylist()
    }
    table = pq.read_table(
        root / 'pmhc_assays.parquet',
        filters=[
            ('sample_id', 'in', list(samples)),
            ('endpoint', 'in', list(loader._QUANT_AFFINITY_ENDPOINTS)),
        ],
        columns=['sample_id', 'mhc_ids', 'peptide', 'endpoint', 'qualifier'],
    )
    keys = defaultdict(set)
    mixed = Counter()
    for r in table.to_pylist():
        s = samples[r['sample_id']]
        if s['dataset_id'] == NS:
            mixed[r['endpoint'] + ' ' + r['qualifier']] += 1
        ids = r['mhc_ids'] or s['mhc_ids']
        if len(ids) == 1:
            keys[r['peptide'], names[ids[0]]].add(str(s['pmid']))
    return keys, dict(rows=len(table), pairs=len(keys), supplement=mixed)


def affinity_pool(root, split, protected=None):
    """Project away unrelated facts before using the original loader and hydration path."""
    require(split in ('train', 'validation'), 'Split forbidden')
    source = loader._PureArrowV2Release(root)
    source._cache["peptide_mappings"] = pa.table({})
    policy = loader.HitlistV2LoadPolicy(splits=(split,), load_contrasts=False, load_bulk_ms=False)

    def assays(rel, method_name, *, sample_ids=None):
        if method_name != 'pmhc_assays':
            return pa.table({})
        if sample_ids is None:
            raise ValueError("Unfiltered request")
        return pq.read_table(
            root / 'pmhc_assays.parquet',
            filters=[
                ('sample_id', 'in', sample_ids.to_pylist()),
                ('endpoint', 'in', list(loader._QUANT_AFFINITY_ENDPOINTS)),
            ],
        )

    with (
        patch.object(loader, '_open_v2_release', return_value=source),
        patch.object(source, 'mhc_ms_peptides', return_value=None),
        patch.object(loader, '_read_v2_fact', assays),
    ):
        loaded = loader.load_hitlist_v2_release(root, policy=policy, protected=protected)
    require(not loaded.test_accessed, 'Sealed split')
    return loaded.streams['class2_quantitative_affinity']


def restriction(row):
    return row.mhc[0].provenance.get("allele") or row.provenance['raw_record']['mhc_restriction']


def key(row):
    return row.peptide, normalize(restriction(row))


def molecular(row):
    return row.peptide, row.mhc[0].groove1, row.mhc[0].groove2


def proteins():
    sequences = defaultdict(list)
    with (HOME / 'hla_prot.fasta').open() as handle:
        for line in handle:
            if line.startswith('>'):
                name = 'HLA-' + ':'.join(line.split()[1].split(':')[:2])
                sequences[name].append('')
            else:
                sequences[name][-1] += line.strip()
    return sequences


def check_hla(row, seqs):
    name = restriction(row)
    if len(row.mhc) != 1:
        return 'multiple'
    if not name.startswith('HLA-D'):
        return 'non_human'
    if 'mutant' in name:
        return 'mutant'
    if name.startswith('HLA-DRB'):
        name = 'HLA-DRA*01:01/' + name
    a, b = name.split('/')
    if not b.startswith('HLA-'):
        b = 'HLA-' + b
    for allele, groove in zip((a, b), molecular(row)[1:], strict=True):
        require(groove and any(groove in seq for seq in seqs[allele]), 'Unmatched human chain')
    return 'matched_both'


def losses(raw, train, archive, index):
    """Separate the eight-residue rule from longer matches and distance one."""
    blocked = raw.keys() & archive - train
    g = index.cls2
    nine = {p[i : i + 9] for p in g.exact for i in range(len(p) - 8)}

    def category(pair):
        p = pair[0]
        if raw[pair] & index.exclude_pmids_cls2:
            return 'publication'
        if g.reason(p) != 'shared8mer':
            return g.reason(p) or 'unexplained'
        mid = len(p) // 2
        for side, part in enumerate((p[:mid], p[mid:])):
            for other in g._halves.get((len(p), side, part), ()):
                if sum(a != b for a, b in zip(other, p, strict=True)) <= 1:
                    return 'shared8_and_distance1'
        if any(p[i : i + 9] in nine for i in range(len(p) - 8)):
            return 'shared9plus'
        return 'only8'

    return dict(
        first=Counter(g.reason(k[0]) for k in blocked), exclusive=Counter(map(category, blocked))
    )


def labels(bundle, train, val):
    """Stream public source CSV and retain only the identified assay IDs for comparison."""
    rows = pq.read_table(
        bundle / 'binding.parquet',
        filters=[('provenance_id', 'in', list(train))],
        columns=['provenance_id', 'assay_iri'],
    )
    pairs = {r['assay_iri']: train[r['provenance_id']] for r in rows.to_pylist()}
    require(
        len(pairs) == len(train) and not pairs.keys() & val.keys(), 'Source join is not one-to-one'
    )
    pairs.update(val)
    counts = Counter()
    csv.field_size_limit(128 * 1024 * 1024)
    with (HOME / 'mhc_ligand_full.csv').open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.reader(fh)
        next(reader)
        fields = next(reader)
        require(
            fields[0] == 'IEDB IRI' and fields[96] == 'Quantitative measurement', 'CSV schema drift'
        )
        for row in reader:
            if not row or row[0] not in pairs:
                continue
            pep, nm, q, al = pairs.pop(row[0])
            require(
                row[11].split()[0] == pep and row[92] == 'nM' and row[111] == 'II',
                'Source identity',
            )
            require(
                math.isclose(nm, float(row[96]), rel_tol=1e-6) and q == (row[95] or '='),
                'Label mismatch',
            )
            if al.startswith('HLA-'):

                def canon(x):
                    return x.replace('HLA-', '').replace('DRA*01:01/', '').replace(',', '')

                require(canon(al) == canon(row[107]), 'Allele changed')
            bucket = 'validation' if row[0] in val else 'train'
            counts[bucket] += 1
            if pep != row[11]:
                counts[bucket + '_modified'] += 1
    require(not pairs, 'Missing assay IDs')
    return counts


def main(args):
    verify(args.frozen, 8)
    verify(args.current, 9)
    ref = reference(args.archive)
    values = defaultdict(list)
    for k, y, _ in ref.values():
        values[k].append(y)
    archive = set(values)
    index = load_protected_embargo_sidecar(args.frozen / 'protected_embargo_peptides.json.gz')
    raw, train_meta = raw_pairs(args.frozen, 'train')
    valid, val_meta = raw_pairs(args.frozen, 'validation')
    train_pool = affinity_pool(args.frozen, 'train', index)
    seqs = proteins()
    train = set()
    seen = set()
    sources = Counter()
    hla = Counter()
    iedb = {}
    for i in range(0, len(train_pool), 1024):
        for row in train_pool[i : i + 1024]:
            require(
                row.unit == 'nM' and row.value and observation_target(row) == math.log10(row.value),
                'Scale',
            )
            sources[row.source] += 1
            hla[check_hla(row, seqs)] += 1
            sid = row.provenance['source_record_id']
            if row.source == NS:
                k, nm, q = ref[sid]
                require(
                    key(row) == k
                    and q == row.qualifier
                    and math.isclose(math.log10(nm), observation_target(row), abs_tol=1e-6),
                    'Archive replay failed',
                )
            if row.source == 'iedb':
                iedb[sid] = (row.peptide, row.value, row.qualifier, restriction(row))
            if len(row.mhc) == 1:
                train.add(key(row))
            seen.update((row.peptide, m.groove1, m.groove2) for m in row.mhc)
    require(len(train_pool) == 107108 and train <= raw.keys(), 'Frozen pool mismatch')
    rows, _ = panel()
    canonical = [r for r in rows if r.mhc[0].mhc_class == 'II']
    val = {
        r.provenance['raw_record']['assay_iri']: (r.peptide, r.value, r.qualifier, restriction(r))
        for r in canonical
    }
    require(len(val) == 1170, 'Canonical panel drift')
    excluded = (raw.keys() & archive) - train
    keys = {key(r) for r in canonical}
    cur = affinity_pool(args.current, 'validation')
    require('training_set_overlap' in cur._row_store._table.schema.names, 'Missing exposure flags')
    filtered = loader.extract_nonoverlapping_val_observations(cur, excluded_tool_tags=(TAG,))
    require(all(key(r) not in archive for r in filtered), 'External pair overlap')
    peps = {k[0] for k in seen}

    words = {p[i : i + 9] for p in peps for i in range(len(p) - 8)}
    flags = [
        dict(
            id=r.observation_id,
            pair=molecular(r) in seen,
            peptide=r.peptide in peps,
            shared9=any(r.peptide[i : i + 9] in words for i in range(len(r.peptide) - 8)),
        )
        for r in filtered
    ]
    (RESULTS / 'class2-flags.json').write_text(json.dumps(flags, separators=(',', ':')) + '\n')

    def coverage(data):
        return dict(
            n=len(data),
            seen_pair=sum(molecular(r) in seen for r in data),
            seen_peptide=sum(r.peptide in peps for r in data),
        )

    out = dict(
        test_accessed=False,
        pins=PINS,
        archive_sha256=ARCHIVE,
        archive=dict(
            rows=len(ref),
            pairs=len(archive),
            peptides=len({p for p, _ in archive}),
            restrictions=len({a for _, a in archive}),
        ),
        raw_train=train_meta,
        raw_validation=val_meta,
        public_pairs=dict(
            in_raw_train=len(archive & raw.keys()),
            validation_only=len(archive & valid.keys() - raw.keys()),
            unresolved=len(archive - raw.keys() - valid.keys()),
            pool=len(train & archive),
            covered_archive_rows=sum(len(values[k]) for k in train & archive),
            blocked=len(excluded),
            also_validation=len(excluded & valid.keys()),
            also_canonical=len(excluded & keys),
        ),
        blocked=losses(raw, train, archive, index),
        pool=dict(n=len(train_pool), sources=sources, chains=hla, unique_single_pairs=len(train)),
        canonical=dict(
            **coverage(canonical),
            pairs=len(keys),
            distinct_peptides=len({k[0] for k in keys}),
            chains=Counter(check_hla(r, seqs) for r in canonical),
            public_pairs=len(keys & archive),
            public_rows=sum(key(r) in archive for r in canonical),
            public_value_within_0_01pct=sum(
                any(abs(r.value - v) < v * 1e-4 for v in values[key(r)]) for r in canonical
            ),
        ),
        schema9=dict(
            all=coverage(filtered), exact=coverage([r for r in filtered if r.qualifier == '='])
        ),
    )
    print(json.dumps(out, indent=2), flush=True)
    out['iedb'] = labels(args.bundle, iedb, val)
    print(out['iedb'])
    (RESULTS / 'class2-coverage.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--current', type=Path, default=HOME / 'releases/v16')
    parser.add_argument(
        '--archive', type=Path, default=HOME / 'netmhciipan-4.3-NetMHCIIpan_train.tar.gz'
    )
    parser.add_argument(
        '--bundle', type=Path, default=HOME / 'dataset/bundles/2026-12-28T02-14-45Z'
    )
    main(parser.parse_args())
