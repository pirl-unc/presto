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
    'biology_sequences.json',
    'imgt_groove_3d_template.json',
):
    assert (data_dir / asset).is_file(), f'Missing packaged asset: {asset}'
from presto.data.biology_sequences import _load_catalog
assert len(_load_catalog()) > 0
print('Installed wheel version and packaged biological resources verified.')
import torch
from presto.models import PrestoConfig, PrestoV8
from presto.data.modular import MHCInput, Observation
model = PrestoV8(PrestoConfig.preset('XS', d_model=32, n_heads=2, d_ff=64, dropout=0.0)).eval()
rows = [Observation('wheel-'+c, 'artificial-software-fixture', 'ic50', peptide,
                    (MHCInput('ACDEFGHIK'*10, 'LMNPQRSTV'*10, c),), split='predict')
        for c, peptide in [('I', 'ACDEFGHIK'), ('II', 'ACDEFGHIKLMN')]]
with torch.no_grad():
    out = model.forward_batch(rows, compute_receptors=False)
assert torch.isfinite(out['primary_mu']).all()
print('Installed PrestoV8 model verified.')
""",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        subprocess.run([str(python), "-I", "-m", "presto", "--help"], cwd=root, env=env, check=True)
        subprocess.run(
            [str(python), "-I", "-m", "presto", "train", "--help"], cwd=root, env=env, check=True
        )
        # Verify the documented Hitlist v20 quickstart (--preflight + mocked worker dispatch)
        # runs cleanly offline against the installed wheel with zero launches (#313).
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                """
import hashlib, json, tempfile
from pathlib import Path
from unittest import mock
import pyarrow as pa
import pyarrow.parquet as pq
from presto.cli.main import main as cli_main
from presto.inference import PrestoPredictor
from presto.models import Presto, PrestoConfig
from presto.training.train_config import TrainConfig

assert PrestoConfig().model_version == '9.0'
assert callable(PrestoPredictor.from_checkpoint)
assert Presto(TrainConfig.preset('XS').model).config.model_version == '9.0'

with tempfile.TemporaryDirectory(prefix='presto-v20-wheel-') as td:
    rel = Path(td)
    tables = {
        'mhc.parquet': pa.table({
            'mhc_id': pa.array([1], type=pa.int64()),
            'allele': pa.array(['HLA-A*02:01']),
            'mhc_class': pa.array(['I']),
            'species': pa.array(['human']),
            'groove1': pa.array(['ACDEFGHIK' * 10]),
            'groove2': pa.array(['LMNPQRSTV' * 10]),
        }),
        'samples.parquet': pa.table({
            'sample_id': pa.array([1], type=pa.int64()),
            'split': pa.array(['train']),
            'study_id': pa.array(['wheel_study']),
            'dataset_id': pa.array(['wheel_ds']),
            'mhc_ids': pa.array([[1]], type=pa.list_(pa.int64())),
        }),
        'mhc_ms_peptides.parquet': pa.table({
            'obs_id': pa.array(['w1']),
            'sample_id': pa.array([1], type=pa.int64()),
            'peptide': pa.array(['SIINFEKL']),
            'detected': pa.array([True]),
            'is_primary_precursor': pa.array([True]),
            'eligibility_status': pa.array(['admitted']),
        }),
    }
    files_meta = {}
    for fname, tbl in tables.items():
        fp = rel / fname
        pq.write_table(tbl, fp)
        files_meta[fname] = {
            'n_rows': int(tbl.num_rows),
            'size_bytes': int(fp.stat().st_size),
            'sha256': hashlib.sha256(fp.read_bytes()).hexdigest(),
        }
    (rel / 'manifest.json').write_text(
        json.dumps({'format': 'hitlist-release-v2', 'schema_version': 12, 'files': files_meta}),
        encoding='utf-8',
    )
    # 1. --preflight succeeds offline with zero launches
    with mock.patch('presto.scripts.runplz_presto_v6.run_presto_v6') as mock_run:
        rc = cli_main([
            'train', '--hitlist-export-dir', str(rel), '--size-preset', 'XS',
            '--steps', '2', '--comparison-panels', 'none', '--preflight',
        ])
        assert rc == 0
        mock_run.assert_not_called()
    # 2. Mocked train dispatch forwards exact quickstart arguments
    called = {}
    def _fake_worker(**kw):
        called.update(kw)
        return {'status': 'mocked'}
    with mock.patch('presto.scripts.runplz_presto_v6.run_presto_v6', new=_fake_worker):
        rc2 = cli_main([
            'train', '--hitlist-export-dir', str(rel), '--run-name', 'wheel_v20',
            '--size-preset', 'XS', '--steps', '2', '--seed', '7',
            '--comparison-panels', 'none', '--backend', 'local',
        ])
        assert rc2 == 0
        assert called['size_preset'] == 'XS'
        assert called['steps'] == 2
        assert called['seed'] == 7
        assert called['comparison_panels'] == 'none'
print('Installed wheel v20 CLI preflight and mocked worker dispatch verified.')
""",
            ],
            cwd=root,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    check_wheel(parser.parse_args().wheel)
