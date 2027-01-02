"""Verified measured training and held-out affinity projection. No model training."""

from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json
import math
import pickle
import sys
from typing import Any

import numpy as np
import pyarrow.compute as _pc
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from settings import BASE, WORK, OLD, RELEASE, REPO, RESULT, save, sha

from hitlist.v2.collate import _map_binding_endpoint
from hitlist.v2.schema import SCHEMA_VERSION
from presto.data.assay_measurement import AssayMethod
from presto.data.hitlist_binding_expansion import ProtectedIdentityIndex
from presto.data.hitlist_v2_loader import _load_v2_mhc_catalog
from presto.data.modular import Observation, observation_target

sys.path.insert(0, str(BASE / "reproduce"))
from compare_external import panel, load_checkpoint
from class2_replay import read_panel

pc: Any = _pc


def validation():
    historic, info = panel()
    native, masks = read_panel(RELEASE)
    ref = np.load(BASE / 'results/class2-reference.npz', allow_pickle=False)
    assert [r.observation_id for r in native] == ref['indices'].tolist()
    keep = (
        ref["novel_public"]
        & masks["novel_ninemer"]
        & np.isfinite(ref["reference_log10_nm"])
        & np.array([r.endpoint == "ic50" for r in native])
    )
    assert keep.sum() == 676
    v = historic + [r for r, m in zip(native, keep, strict=True) if m]
    assert all(r.split in ('val', 'validation') and len(r.mhc) == 1 for r in v)
    t = np.array([observation_target(r) for r in v])
    tags = np.array(
        ['historical_' + r.mhc[0].mhc_class for r in historic] + ['filtered_II'] * int(keep.sum())
    )
    vpred = np.load(BASE / 'results/placement-02972.npz', allow_pickle=False)
    bpred = np.load(BASE / 'results/external-02972.npz', allow_pickle=False)
    pred = np.r_[bpred['assay'], vpred['native_pred'][keep]]
    np.testing.assert_allclose(t, np.r_[bpred['measured_log10_nm'], vpred['native_y'][keep]])
    ids = {}
    alleles = np.array([ids.setdefault((r.mhc[0].groove1, r.mhc[0].groove2), len(ids)) for r in v])
    methods = np.array([r.assay_method.detector if r.assay_method else "unknown" for r in v])
    lengths = np.array([len(r.peptide) for r in v])
    clusters = {}
    fam = np.array([clusters.setdefault(r.peptide.replace("I", "L"), len(clusters)) for r in v])
    np.savez_compressed(
        RESULT / 'validation.npz',
        target=t,
        group=tags,
        allele=alleles,
        method=methods,
        length=lengths,
        cluster=fam,
        old_g1=pred,
    )
    audit: dict[str, Any] = {}
    for tag in np.unique(tags):
        ix = tags == tag
        tab: dict[str, Any] = {}
        for name, values in [
            ('allele', alleles),
            ('length', lengths),
            ('detector', methods),
            ('overall', np.zeros(len(t))),
        ]:
            for key in np.unique(values[ix]):
                sel = ix & (values == key)
                n = len(set(fam[sel]))
                stat = (
                    spearmanr(t[sel], pred[sel]).statistic
                    if n >= 3 and np.ptp(t[sel]) > 0
                    else None
                )
                tab[f"{name}/{key}"] = dict(
                    rows=int(sel.sum()),
                    unique=n,
                    rho=float(stat) if stat is not None and np.isfinite(stat) else None,
                    rmse=float(np.mean((t[sel] - pred[sel]) ** 2) ** 0.5),
                )
        audit[tag] = tab
        print(
            tag,
            tab['overall/0.0'],
            'eligible alleles',
            sum(x['unique'] >= 10 for k, x in tab.items() if k.startswith('allele/')),
        )
    save(RESULT / 'preflight.json', audit)
    return v


def read_rows(v):
    assert SCHEMA_VERSION == 10
    root = RELEASE
    spec = json.loads(
        (
            REPO / 'experiments/2026-12-29_1343_codex_microarray-provenance/reproduce/launch.json'
        ).read_text()
    )['inputs']
    manifest = json.loads((root / 'manifest.json').read_text())
    assert sha(root / 'manifest.json') == spec["current"]["manifest_sha256"]
    source = type(root)(manifest['sources']['bundle_dir']) / 'binding.parquet'
    assert sha(source) == spec['binding_sha256']
    side = OLD / 'inputs/2026-12-28_hitlist-v16-open-release/protected_embargo_peptides.json.gz'
    assert sha(side) == spec['embargo_sha256']
    payload = json.loads(gzip.open(side, 'rt').read())
    protect = {}
    for i, c in enumerate(('I', 'II'), 1):
        protect[c] = ProtectedIdentityIndex(
            set(payload[f'cls{i}_peptides']) | {r.peptide for r in v if r.mhc[0].mhc_class == c}
        )
    families = {
        r.peptide.replace('I', 'L')[i : i + 8] for r in v for i in range(len(r.peptide) - 7)
    }
    samples = {
        s['sample_id']: s
        for s in pq.read_table(
            root / 'samples.parquet',
            filters=[
                ('split', '=', 'train'),
                ('dataset_id', '=', 'iedb'),
                ('has_predicted_restriction', '=', False),
            ],
        ).to_pylist()
        if s['pmid']
        and s['sample_key'].startswith('pmhc:')
        and (
            s['pmid'] == 32903714
            or (
                s['assay_preparation'] == 'purified'
                and s['assay_mechanism'] == 'competitive_binding'
                and s['assay_detector'] in ('radiometric', 'fluorescence_or_luminescence')
            )
        )
    }
    print('samples', len(samples))
    ids = [k for k, s in samples.items() if s['pmid'] != 32903714]
    table = pq.read_table(
        root / 'pmhc_assays.parquet', filters=[('sample_id', 'in', ids), ('endpoint', '=', 'ic50')]
    )
    catalog, _, _ = _load_v2_mhc_catalog(pq.read_table(root / 'mhc.parquet'))
    ft = pq.read_table(
        source,
        columns=(
            'pmid peptide provenance_id assay_method assay_comments response_measured '
            'quantitative_value measurement_units measurement_inequality raw_qualifier '
            'qualifier_provenance censoring_evidence_status has_ptm'
        ).split(),
        filters=[('source', '=', 'iedb'), ('pmid', 'in', list({samples[i]['pmid'] for i in ids}))],
    )
    ft = ft.filter(pc.is_in(ft['provenance_id'], value_set=table['source_record_id']))
    src = {r['provenance_id']: r for r in ft.to_pylist()}
    assert len(src) == len(ft) == len(table)

    def safe(pep, cls):
        return (
            8 <= len(pep) <= 40
            and set(pep) <= set("ACDEFGHIKLMNPQRSTVWY")
            and not protect[cls].reason(pep)
            and not any(pep.replace('I', 'L')[i : i + 8] in families for i in range(len(pep) - 7))
        )

    grouped = defaultdict(list)
    counts = Counter()
    for r in table.to_pylist():
        sid = r['sample_id']
        s = samples[sid]
        cls = s['mhc_class']
        source_row = src[r['source_record_id']]
        assert source_row['pmid'] == s['pmid'] and r['peptide'] == source_row['peptide'].upper()
        ep, val, unit, _ = _map_binding_endpoint(
            source_row['response_measured'],
            source_row['measurement_units'],
            source_row['quantitative_value'],
            "",
            "iedb",
        )
        assert (ep, unit, val) == (r['endpoint'], r['unit'], r['value'])
        qual = source_row['measurement_inequality'] or source_row['raw_qualifier']
        if qual != '=' or (
            source_row['qualifier_provenance'] or source_row['censoring_evidence_status']
        ) not in (None, '', 'reported_exact', 'reported_in_source_table'):
            counts[f'{cls}_bounds_or_unspecified'] += 1
            continue
        mids = r['mhc_ids']
        p = r['peptide']
        if (
            cls not in protect
            or r['qualifier'] != '='
            or unit != 'nM'
            or val is None
            or not 1 < val < 50000
            or not mids
            or len(mids) != 1
            or mids[0] not in catalog
            or source_row['has_ptm']
            or str(s['pmid'])
            in payload['exclude_pmids_cls1' if cls == 'I' else 'exclude_pmids_cls2']
            or not safe(p, cls)
        ):
            counts[f'{cls}_limits_or_ineligible'] += 1
            continue
        m = catalog[mids[0]]
        if m.mhc_class != cls or m.provenance['is_mutant'] or 'HLA-' not in m.provenance['allele']:
            counts[f'{cls}_other_mhc'] += 1
            continue
        method = source_row['assay_method'].lower()
        if 'radioactiv' not in method and 'fluorescence' not in method:
            counts['unknown_method'] += 1
            continue
        detector = 'radioactivity' if 'radioactiv' in method else 'fluorescence'
        grouped[cls, sid, detector, source_row['assay_comments'] or '', p, mids[0]].append(
            (r['obs_id'], val)
        )
    panels = defaultdict(lambda: defaultdict(dict))
    rows = []
    for (cls, sid, det, comments, p, h), cell in sorted(grouped.items()):
        if len(cell) != 1:
            counts[f'{cls}_repeated_cells'] += len(cell)
            continue
        oid, val = cell[0]
        panels[cls, sid, det, comments][p][h] = len(rows)
        rows.append(
            Observation(
                str(oid),
                'iedb',
                'ic50',
                p,
                (catalog[h],),
                value=val,
                unit='nM',
                assay_method=AssayMethod("purified", "competitive", det, "database_curated"),
            )
        )
        counts[cls + '_exact'] += 1
    grouped_pairs = {'I': [], 'II': []}
    for (cls, sid, _det, _comments), peps in panels.items():
        pairs = defaultdict(list)
        for row in peps.values():
            for h, k in combinations(sorted(row), 2):
                a, b = row[h], row[k]
                if abs(math.log10(rows[a].value / rows[b].value)) >= 0.15:
                    pairs[h, k].append((a, b))
        grouped_pairs[cls].extend((sid, p) for p in pairs.values() if len(p) >= 4)
    for c, pan in grouped_pairs.items():
        counts[c + '_panels'] = len(pan)
        counts[c + '_panel_cells'] = len({r for _, p in pan for t in p for r in t})
        counts[c + '_studies'] = len({sid for sid, _ in pan})
    print('quantitative', counts)
    return rows, grouped_pairs, counts, (samples, catalog, safe)


def read_array(rows, samples, catalog, safe, counts):
    ids = [sid for sid, s in samples.items() if s['pmid'] == 32903714]
    assert len(ids) == 1
    ft = pq.read_table(
        RELEASE / 'pmhc_assays.parquet',
        filters=[('sample_id', 'in', ids)],
        columns=['mhc_ids', 'peptide', 'value', 'unit', 'qualifier', 'endpoint', 'obs_id'],
    )
    assert (
        len(ft) == 418890
        and ft['unit'].unique().to_pylist() == ['binary']
        and ft['endpoint'].unique().to_pylist() == ['qualitative_binding']
    )
    assert ft['qualifier'].unique().to_pylist() == ['=']
    hs = pc.list_element(ft["mhc_ids"], 0).combine_chunks().to_numpy()
    names = sorted(set(hs.tolist()))
    keep = [h for h in names if 'DRB1*13:' not in catalog[h].provenance['allele']]
    assert len(keep) == 4
    pep = ft['peptide'].combine_chunks().dictionary_encode()
    peps = pep.dictionary.to_pylist()
    codes = pep.indices.to_numpy()
    calls = np.full((len(peps), len(names)), -1, dtype=np.int8)
    calls[codes, np.searchsorted(names, hs)] = ft['value'].combine_chunks().to_numpy()
    assert np.all(calls >= 0) and int(calls.sum()) == 8167
    valid = np.array([safe(p, "II") for p in peps])
    sub = calls[:, [names.index(k) for k in keep]]
    sel = (sub.sum(axis=1) > 0) & (sub.sum(axis=1) < 4) & valid
    pairs = []
    arr = {}
    for i in np.flatnonzero(sel):
        for j, h in enumerate(keep):
            arr[i, j] = len(rows)
            rows.append(
                Observation(
                    f"array-{i}-{h}",
                    "iedb",
                    "qualitative_binding",
                    peps[i],
                    (catalog[h],),
                    value=float(sub[i, j]),
                    unit="binary",
                    assay_method=AssayMethod(),
                )
            )
    for a, b in combinations(range(4), 2):

        def side(y, a=a, b=b):
            return [
                (arr[i, a], arr[i, b])
                for i in np.flatnonzero(sel & (sub[:, a] == y) & (sub[:, b] != y))
            ]

        pairs.append((side(0), side(1)))
    counts['array_discordant'] = int(sel.sum())
    counts['array_pairs'] = len(pairs)
    assert all(x and y for x, y in pairs)
    print('array', sel.sum())
    return pairs


def main():
    WORK.mkdir(exist_ok=True)
    v = validation()
    with (WORK / "valid.pickle").open("wb") as f:
        pickle.dump(v, f)
    rows, groups, counts, stuff = read_rows(v)
    binary = read_array(rows, *stuff, counts)
    save(RESULT / 'support.json', dict(counts))
    cfg = load_checkpoint(OLD / 'step-00500.tar')[0]['model_config']
    save(RESULT / 'g1_config.json', cfg)
    with (WORK / 'inputs.pickle').open('wb') as handle:
        pickle.dump((v, rows, groups, binary), handle)


if __name__ == '__main__':
    main()
