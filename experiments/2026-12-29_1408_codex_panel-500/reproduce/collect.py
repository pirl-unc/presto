"""Validate input and prediction archives before admitting complete groups to the ledger."""

from pathlib import Path
import argparse
import json
import shutil
import tarfile
import numpy as np
from settings import HERE, RESULT, WORK, sha, save


def check_tar(path, stage):
    manifest = json.loads((HERE / 'gpu-package.json').read_text())
    with tarfile.open(path, 'r:gz') as archive:
        files = [x for x in archive if not x.isdir()]
        names = {Path(x.name).name for x in files}
        assert len(names) == len(files)
        assert all(
            x.isfile()
            and Path(x.name).parts == (stage, Path(x.name).name)
            and x.name.endswith(('.json', '.npz'))
            and x.size < 2_000_000
            for x in files
        )
        folder = WORK / 'gpu' / 'retrieved'
        archive.extractall(folder, members=files, filter='data')
    available = folder / stage
    for key, digest in manifest['file_hashes'].items():
        if key.startswith('base/'):
            assert sha(available / Path(key).name) == digest
        elif key.startswith('study/reproduce/'):
            assert sha(HERE / Path(key).name) == digest
    for key in ['grouped', 'dispersed']:
        np.testing.assert_array_equal(
            np.load(RESULT / 'schedule.npz')[key], np.load(available / 'schedule.npz')[key]
        )
    return available, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['scratch', 'warm'])
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    stage = args.stage
    path = WORK / 'gpu' / f'{stage}.tgz'
    directory, names = check_tar(path, stage)
    arms = json.loads((HERE / 'launch.json').read_text())['arms']
    for arm in arms:
        if args.partial and f'{arm}.json' not in names:
            continue
        rec = json.loads((directory / f'{arm}.json').read_text())
        assert rec['step'] == 500 and rec['device'] == 'cuda'
        print(stage, arm, round(rec['seconds'], 1), rec['validation']['500'])
        if not args.partial:
            for ext in ['-fit.json', '-array.npz', '-array.json'] + [
                f'-{t}.npz' for t in [250, 400, 450, 500]
            ]:
                assert arm + ext in names, arm + ext
    if args.partial:
        return
    dest = RESULT / stage
    dest.mkdir(exist_ok=True)
    for name in names:
        shutil.copyfile(directory / name, dest / name)
    save(dest / 'receipt.json', dict(archive=sha(path), files=sorted(names), test_accessed=False))


if __name__ == '__main__':
    main()
