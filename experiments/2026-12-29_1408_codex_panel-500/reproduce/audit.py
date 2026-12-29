"""Verify the actual consumed rows and export only anonymous validation group codes."""

from collections import Counter
import pickle
import numpy as np
from settings import WORK, RESULT, sha, save
from design import receipt, schedule, STEPS, BLOCK


def components(peptides):
    """Connected components, including transitive shared 8mers and exact short sequences."""
    parent = list(range(len(peptides)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    found = {}
    for i, p in enumerate(peptides):
        for j in range(max(len(p) - 7, 1)):
            other = found.setdefault(p[j : j + 8], i)
            parent[root(i)] = root(other)
    return np.array([root(i) for i in range(len(parent))])


def main():
    with (WORK / 'inputs.pickle').open('rb') as f:
        valid, rows, groups, binary = pickle.load(f)
    dispersed, grouped = schedule(rows, groups, binary)
    a = np.load(RESULT / 'validation.npz')
    ids = {}
    study = np.array([ids.setdefault(x.provenance['study_id'], len(ids)) for x in valid])
    peptide = np.array([x.peptide.replace('I', 'L') for x in valid])
    family = np.empty(len(valid), dtype=int)
    stats = {}
    for tag in np.unique(a['group']):
        mask = a['group'] == tag
        family[mask] = components(peptide[mask])
        n = Counter(family[mask])
        stats[tag] = dict(
            families=len(n),
            studies=len(set(study[mask])),
            largest_family=max(n.values()),
            unique_cells=len(
                set(
                    zip(
                        peptide[mask],
                        a['allele'][mask],
                        study[mask],
                        a['method'][mask],
                        strict=True,
                    )
                )
            ),
        )
    np.savez_compressed(RESULT / 'families.npz', study=study, family=family)
    assert all(
        x.split in ('val', 'validation') and x.endpoint == 'ic50' and x.qualifier == '='
        for x in valid
    )
    assert all(x.split == 'train' and x.qualifier == '=' and len(x.mhc) == 1 for x in rows)
    train = {r.peptide.replace('I', 'L') for r in rows}
    assert not train.intersection(peptide)
    protected = {p[j : j + 8] for p in peptide for j in range(len(p) - 7)}
    assert all(p[j : j + 8] not in protected for p in train for j in range(len(p) - 7))
    one = np.array([r.mhc[0].mhc_class == 'I' for r in rows])
    exact = np.array([r.endpoint == 'ic50' for r in rows])
    positive = np.array([r.value == 1.0 for r in rows])
    for data in [dispersed, grouped]:
        assert data.shape == (STEPS, 32)
        assert (
            np.all(one[data].sum(axis=1) == 12)
            and np.all(exact[data[:, :24]])
            and not exact[data[:, 24:]].any()
        )
        pattern = positive[data[:, 24:]].reshape(-1, 2, 2)
        assert np.all(pattern.sum(axis=1) == 1) and np.all(pattern.sum(axis=2) == 1)
    for start in range(0, STEPS, BLOCK):
        for s in (0, 8):
            sl = np.s_[start : start + BLOCK, s : s + 8]
            assert Counter(map(tuple, dispersed[sl].reshape(-1, 2))) == Counter(
                map(tuple, grouped[sl].reshape(-1, 2))
            )
    for left, right in ((0, 8), (8, 16), (24, 28), (28, 32)):
        for subset in grouped[:, left:right]:
            aa = [rows[int(i)] for i in subset]
            assert all(a.peptide == b.peptide for a, b in zip(aa[::2], aa[1::2], strict=True))
            assert len(set(r.peptide for r in aa)) == len(aa) // 2
            keys = [(x.mhc[0].groove1, x.mhc[0].groove2) for x in aa]
            assert keys == keys[:2] * (len(keys) // 2) and keys[0] != keys[1]
    coverage = {}

    def key(r):
        m = r.mhc[0]
        return (m.groove1, m.groove2)

    quant = {rows[i].observation_id: rows[i] for i in np.unique(grouped[:, :24])}
    support = Counter(key(r) for r in quant.values())
    detectors = Counter((key(r), r.assay_method.detector) for r in quant.values())
    for tag in np.unique(a['group']):
        items = [v for v, g in zip(valid, a['group'], strict=True) if g == tag]
        rec = []
        for r in items:
            det = r.assay_method.detector
            if det == 'fluorescence_or_luminescence':
                det = 'fluorescence'
            rec.append((support[key(r)], detectors[key(r), det]))
        counts = np.array(rec)
        coverage[tag] = dict(
            total=len(items),
            unseen_quant_allele=int((counts[:, 0] == 0).sum()),
            unseen_quant_detector_allele=int((counts[:, 1] == 0).sum()),
            median_unique_quant_by_allele=float(np.median(counts[:, 0])),
            median_unique_quant_by_detector_allele=float(np.median(counts[:, 1])),
        )
    save(RESULT / 'coverage.json', coverage)
    details = {}
    for name, sel in [('I', one), ('II', exact & ~one), ('array', ~exact)]:
        drawn = grouped[sel[grouped]]
        reuse = Counter(drawn)
        details[name] = dict(
            draws=len(drawn),
            unique_rows=len(reuse),
            unique_peptides=len({rows[i].peptide for i in reuse}),
            max_reuse=max(reuse.values()),
            draws_by_detector=dict(Counter(rows[i].assay_method.detector for i in drawn)),
        )
    save(
        RESULT / 'audit.json',
        dict(
            validation=stats,
            draws=details,
            inputs=sha(WORK / 'inputs.pickle'),
            grouped=receipt(grouped),
            dispersed=receipt(dispersed),
            shared_validation_8mers=0,
            block=BLOCK,
        ),
    )
    print(stats, details)


if __name__ == '__main__':
    main()
