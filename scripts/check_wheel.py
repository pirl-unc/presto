"""Smoke-test a built wheel outside the checkout, reusing installed dependencies."""

import argparse
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile
import venv


def check_wheel(wheel):
    wheel = Path(wheel).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="presto-wheel-") as directory:
        root = Path(directory)
        environment = root / "environment"
        # CI already installed the tested dependency set. Keep this package's
        # files in a separate environment so editable source cannot mask a
        # missing module or runtime resource in the wheel.
        # POSIX standalone Python builds may locate libpython relative to their
        # executable; copying that executable alone breaks the new interpreter.
        venv.EnvBuilder(with_pip=True, system_site_packages=True, symlinks=os.name != "nt").create(
            environment
        )
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        # A nested venv inherits base-Python packages, not its caller's venv.
        # Append the caller's dependency paths; this wheel's own package remains
        # first, and the import-origin assertion below rejects an editable copy.
        target_site = Path(
            subprocess.check_output(
                [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                text=True,
                env=env,
            ).strip()
        )
        dependency_sites = sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})
        (target_site / "presto_smoke_dependencies.pth").write_text(
            "".join(f"import site; site.addsitedir({path!r})\n" for path in dependency_sites)
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--ignore-installed",
                str(wheel),
            ],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                """
import importlib.metadata
from pathlib import Path
import sys
import presto
assert Path(presto.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert presto.__version__ == importlib.metadata.version('presto')
data_dir = Path(presto.__file__).resolve().parent / 'data'
for asset in (
    'b2m_sequences.csv',
    'assay_measurement_reviews.json',
    'hitlist_corpus.json',
    'biology_sequences.json',
    'cell_line_hla_registry.json',
):
    assert (data_dir / asset).is_file(), f'Missing packaged asset: {asset}'
from presto.data.biology_sequences import _load_catalog
assert len(_load_catalog()) > 0
print('Installed wheel version and packaged biological resources verified.')
import torch
from presto.models import Presto, PrestoConfig
from presto.data.modular import MHCInput, Observation
shared = Presto(PrestoConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64,
                            endpoints=('ic50',), identity_tasks=(), dropout=0))
rows = [Observation('wheel-'+c, 'artificial-software-fixture', 'ic50', peptide,
                    (MHCInput('ACDEFGHIK', 'LMNPQRSTV', c),), split='predict')
        for c, peptide in [('I', 'ACDEFGHIK'), ('II', 'ACDEFGHIKLMN')]]
predictions = shared(rows)
assert all(torch.isfinite(p.value) for p in predictions)
assert [len(p.diagnostics['candidates'][0]['registers'][0]['starts'])
        for p in predictions] == [1, 4]
try:
    shared.predict(rows)
except ValueError as exc:
    assert 'no trained output support' in str(exc)
else:
    raise AssertionError('Installed shared model served an untrained output')
print('Installed shared model: capacity, candidate rules and support guard verified.')
""",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run([str(python), "-I", "-m", "presto", "--help"], cwd=root, env=env, check=True)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "presto.scripts.workflow_smoke",
                "--output-dir",
                str(root / "workflow"),
            ],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    check_wheel(parser.parse_args().wheel)
