"""Run the local reference on matched, externally filtered schema 9 validation rows."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from class2_coverage import HOME, key, require, reference as archive_records
from class2_replay import read_panel, ranks
from compare_external import RESULTS, paired, stats, panel, rho
from presto.data.modular import observation_target


def collect(rows, exe):
    jobs = defaultdict(dict)
    reason = Counter()
    score = np.full(len(rows), np.nan)
    with TemporaryDirectory() as dest:
        env = dict(os.environ, NETMHC_BUNDLE_HOME=str(exe.parent.parent), NETMHC_BUNDLE_TMPDIR=dest)

        def run(*args):
            text = subprocess.run(
                [str(exe), *args], env=env, check=True, capture_output=True, text=True
            ).stdout
            require('NetMHCIIpan version 4.3e' in text, 'Version mismatch')
            return text

        known = set(run('-list').split())
        for i, r in enumerate(rows):
            peptide, al = key(r)
            if len(r.mhc) != 1 or al not in known:
                reason['restriction'] += 1
            elif not 9 <= len(peptide) <= 30:
                reason['length'] += 1
            elif (r.provenance.get("peptide_proforma") or peptide) != peptide:
                reason['modification'] += 1
            else:
                jobs[al].setdefault(peptide, []).append(i)
        f = Path(dest) / 'peptides.txt'
        for al, job in jobs.items():
            f.write_text('\n'.join(job) + '\n')
            result = run('-f', str(f), '-a', al, '-inptype', '1', '-BA')
            header = []
            seen = set()
            for line in result.splitlines():
                t = line.split()
                if not t:
                    continue
                if t[0] == 'Pos' and 'Score_BA' in t:
                    header = t
                elif header and t[0].isdigit():
                    data = dict(zip(header, t, strict=False))
                    p = data['Peptide']
                    require(p in job and p not in seen, 'Ambiguous reference output')
                    seen.add(p)
                    score[job[p]] = np.log10(50000) * (1 - float(data['Score_BA']))
            require(seen == job.keys(), 'Incomplete reference output')
    require(
        np.isfinite(score).sum() + sum(reason.values()) == len(rows), 'Reference count mismatch'
    )
    return score, reason


def summarize(rows, step, ref, excluded, novel_public):
    y = np.array([observation_target(r) for r in rows])
    al = np.array([key(r)[1] for r in rows])
    pep = np.array([r.peptide.replace('I', 'L') for r in rows])
    study = np.array([str(r.provenance['pmid']) for r in rows])
    assay = np.array([r.endpoint for r in rows])
    with np.load(RESULTS / f'placement-{step:05d}.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(y, z['native_y'])
        pred = z['native_pred']
        keep = np.isfinite(ref)
        masks = dict(
            supported=keep,
            symmetric_ic50=keep & z["novel_ninemer"] & novel_public & (assay == "ic50"),
            novel_peptide=keep & z['novel_peptide'],
            novel_ninemer=keep & z['novel_ninemer'],
            novel_ninemer_ic50=keep & z['novel_ninemer'] & (assay == 'ic50'),
        )
    out = dict(step=step, reference="NetMHCIIpan 4.3e BA", test_accessed=False, excluded=excluded)
    for name, mask in masks.items():
        truth = y[mask]
        scores = {'assay': pred[mask], 'reference': ref[mask]}
        pack: dict = dict(
            studies=len(np.unique(study[mask])),
            alleles=len(np.unique(al[mask])),
            paired=paired(truth, scores, pep[mask]),
        )
        for k, x in scores.items():
            pack[k] = dict(
                **stats(truth, x),
                within_allele=ranks(truth, x, al[mask]),
                within_peptide=ranks(truth, x, pep[mask]),
            )
        print(
            step,
            name,
            len(truth),
            [round(pack[k]['spearman'], 4) for k in scores],
            np.round(pack['paired']['comparisons']['reference']['ci95'], 3),
            flush=True,
        )
        out[name] = pack
    (RESULTS / f'novel-{step:05d}.json').write_text(
        json.dumps(out, indent=2, allow_nan=False) + '\n'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--current', type=Path, default=HOME / 'releases/v16')
    parser.add_argument(
        '--exe', type=Path, default=Path.home() / 'code/netmhc-bundle/bin/netMHCIIpan-4.3'
    )
    parser.add_argument('--cached', action='store_true')
    parser.add_argument('steps', type=int, nargs='+')
    args = parser.parse_args()
    valid, _ = read_panel(args.current)
    ids = np.array([r.observation_id for r in valid])
    cache = RESULTS / 'class2-reference.npz'
    if args.cached:
        with np.load(cache, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored['indices'], ids)
            reference = stored['reference_log10_nm']
            public = stored['novel_public']
        excluded = json.loads((RESULTS / 'class2-control.json').read_text())['excluded']
    else:
        canonical, data = panel()
        replay, failed = collect([r for r in canonical if r.mhc[0].mhc_class == 'II'], args.exe)
        measured = data['measured_log10_nm'][data['class_id'] == 'II']
        original = data['NetMHCIIpan43_BA']
        require(not failed and rho(original, replay) > 0.99999, 'Reference drift')
        reference, excluded = collect(valid, args.exe)
        archive = archive_records(HOME / 'netmhciipan-4.3-NetMHCIIpan_train.tar.gz')
        words = {p[i : i + 9] for (p, _), _, _ in archive.values() for i in range(len(p) - 8)}
        public = np.array(
            [
                not any(r.peptide[i : i + 9] in words for i in range(len(r.peptide) - 8))
                for r in valid
            ]
        )
        control = dict(
            n=len(replay),
            spearman=rho(measured, replay),
            original=rho(measured, original),
            agreement=rho(replay, original),
            excluded=excluded,
        )
        (RESULTS / 'class2-control.json').write_text(json.dumps(control, indent=2) + '\n')
        np.savez_compressed(cache, reference_log10_nm=reference, indices=ids, novel_public=public)
    for step in args.steps:
        summarize(valid, step, reference, excluded, public)
