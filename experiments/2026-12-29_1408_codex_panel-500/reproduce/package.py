"""Stage pinned code, the verified projection and one archived EMA in a private local directory."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tomllib

from settings import BASE, HERE, REPO, RESULT, OLD, WORK, save, sha

PIN = 'cb61177c315936c015ae9be66d08abe3366812f8'
SRC = [
    'design.py',
    'run.py',
    'binding.py',
    'settings.py',
    'array_check.py',
    'diagnostics.py',
    'check.py',
]
META = [
    'audit.json',
    'g1_config.json',
    'validation.npz',
    'families.npz',
    'coverage.json',
    'preflight.json',
    'support.json',
]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def stage():
    import torch
    from binding import model

    sys.path.insert(0, str(BASE / 'reproduce'))
    from compare_external import load_checkpoint

    torch.set_num_threads(1)
    ck, digest = load_checkpoint(OLD / 'step-00500.tar')
    assert digest == '89aece080153fe3a66363b163432bcdfda5f2d5fe42466f1a67cfb627242c8e5'
    net = model()
    net.load_state_dict(ck['model_state_dict'], strict=True)
    missing = net.load_state_dict(ck['ema_state_dict']['shadow'], strict=False)
    assert not missing.unexpected_keys
    required = {k for k, p in net.named_parameters() if p.requires_grad}
    assert not set(missing.missing_keys).intersection(required)
    root = WORK / 'gpu'
    root.mkdir(mode=0o700, exist_ok=True)
    torch.save(net.state_dict(), root / 'ema.pt')
    assets = tomllib.loads(git('show', PIN + ':pyproject.toml').decode())['tool']['setuptools'][
        'package-data'
    ]['presto.data']
    tree = git(
        'ls-tree',
        '-r',
        '--name-only',
        PIN,
        '--',
        '__init__.py',
        'models',
        'inference',
        'training',
        'data',
        'scripts/runplz_presto_v6.py',
    )
    paths = [x for x in tree.decode().splitlines() if x.endswith('.py')] + [
        'data/' + a for a in assets
    ]
    assert all('*' not in a for a in paths)
    raw = git('archive', '--format=tar', '--prefix=presto/', PIN, '--', *paths)
    for x in ['inputs.pickle']:
        assert sha(WORK / x) == json.loads((RESULT / 'audit.json').read_text())['inputs']
    files = {
        **{HERE / p: 'study/reproduce/' + p for p in SRC},
        **{RESULT / p: 'base/' + p for p in META},
        WORK / 'inputs.pickle': 'inputs.pickle',
        root / 'ema.pt': 'ema.pt',
    }
    package = root / 'study.tgz'
    with tarfile.open(package, 'w:gz') as out, tarfile.open(fileobj=io.BytesIO(raw)) as src:
        assert {x.name[7:] for x in src if x.isfile()} == set(paths)
        for entry in src:
            if entry.isfile():
                out.addfile(entry, src.extractfile(entry))
        for path, key in files.items():
            out.add(path, arcname=key, recursive=False)
    save(
        HERE / 'gpu-package.json',
        dict(
            revision=PIN,
            tracked_archive=hashlib.sha256(raw).hexdigest(),
            dirty_at_packaging=bool(git('status', '--porcelain', '-uno')),
            file_hashes={k: sha(p) for p, k in files.items()},
            package=sha(package),
            package_bytes=package.stat().st_size,
            ema_checkpoint_payload=digest,
            source_step=500,
        ),
    )
    print('Ready', package, package.stat().st_size, sha(package))


if __name__ == '__main__':
    stage()
