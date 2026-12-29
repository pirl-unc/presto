"""Join verified per-block metrics, write the comparison table and time the isolated VM."""

from datetime import datetime
import json
import re
from settings import RESULT, WORK, save, sha
from summarize import table, ARMS


def summarize_run(attempt):
    path = WORK / 'gpu' / f'done-{attempt}.log'
    log = path.read_text()
    evidence = [
        line
        for line in log.splitlines()
        if line.startswith(
            (
                'GPU ',
                'Stage ',
                'DONE ',
                'START ',
                'EXIT ',
                'finished ',
                'NVIDIA H100',
                'torch 2.',
                'start C',
            )
        )
    ]
    (RESULT / f'hardware-{attempt}.txt').write_text('\n'.join(evidence) + '\n')
    records = json.loads((RESULT / f'instance-{attempt}.json').read_text())
    instance = records[0] if isinstance(records, list) else records
    assert instance['guestAccelerators'][0]['acceleratorCount'] == 1
    assert instance['scheduling']['instanceTerminationAction'] == 'DELETE'
    assert int(instance['scheduling']['maxRunDuration']['seconds']) == 5400
    status, finish = re.findall(r'EXIT (\d+) at (\S+)', log)[-1]
    start = instance['lastStartTimestamp']
    seconds = (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()
    assert 0 < seconds <= 5400 and 'NVIDIA H100' in log
    return dict(
        status=int(status),
        log_sha256=sha(path),
        start=start,
        worker_exit=finish,
        seconds_to_exit=seconds,
        estimate_vm_only_usd=seconds * 4.79 / 3600,
        budget_reserve_usd=30,
        hardware='one H100 80 GB',
    )


def main():
    runtime = {
        f.stem.split('-')[-1]: summarize_run(f.stem.split('-')[-1])
        for f in sorted(RESULT.glob('instance-r*.json'))
        if f.stat().st_size
    }
    assert 1 <= len(runtime) <= 2 and list(runtime.values())[-1]['status'] == 0
    save(RESULT / 'runtime.json', runtime)
    blocks = []
    summaries = {}
    for stage in ['scratch', 'warm']:
        doc = json.loads((RESULT / stage / 'summary.json').read_text())
        rows = doc['step500']
        assert [r['arm'] for r in rows] == ARMS
        assert max(r['replay_error'] for r in rows) < 1e-4
        for r in rows:
            blocks.append(dict(group=stage, **r))
        summaries[stage] = doc
    table('both-blocks.csv', blocks)
    comparisons = []
    for stage, doc in summaries.items():
        lookup = {r['arm']: r for r in doc['step500']}
        for c in doc['contrasts']:
            if c['metric'] != 'primary_macro_II':
                continue
            row, base = lookup[c['arm']], lookup[c['control']]
            assert abs(row['macro'] - base['macro'] - c['delta']) < 1e-9
            comparisons.append(
                dict(
                    group=stage,
                    **c,
                    late_change=row['median_macro'] - base['median_macro'],
                    interaction_change=row['interaction'] - base['interaction'],
                    heldback_array_change=row['array_pair_auc'] - base['array_pair_auc'],
                )
            )
    table('primary-contrasts.csv', comparisons)
    lines = [
        "| Arm | Scratch II | Late | From G1 II | Late | From G1 RMSE | Hist. I | Hist. II |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x, y in zip(summaries['scratch']['step500'], summaries['warm']['step500'], strict=True):
        lines.append(
            f"| {x['arm']} | {x['macro']:.3f} | {x['median_macro']:.3f} | "
            f"{y['macro']:.3f} | {y['median_macro']:.3f} | {y['rmse']:.3f} | "
            f"{y['historical_I']:.3f} | {y['historical_II']:.3f} |"
        )
    (RESULT / 'step500.md').write_text('\n'.join(lines) + '\n')
    print(runtime)


if __name__ == '__main__':
    main()
