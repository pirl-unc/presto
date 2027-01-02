"""Offline distribution checks, run inside the installed wheel by scripts/check_wheel.py."""

from collections.abc import Generator
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
from unittest import mock


@contextmanager
def guard_worker_dispatch() -> Generator[None, None, None]:
    """Fail even when the CLI catches an unexpected backend call and continues."""
    from presto.scripts import train_presto as runner

    worker = mock.Mock(spec=["local", "remote"])
    for callback in (worker, worker.local, worker.remote):
        callback.side_effect = AssertionError("Unexpected training dispatch")
    with mock.patch.multiple(runner, run_presto=worker, run_presto_v6=worker):
        yield
        if worker.mock_calls:
            raise AssertionError(f"Unexpected training dispatch: {worker.mock_calls}")


def check_imports() -> None:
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
    rows = [
        Observation(
            'wheel-' + c,
            'artificial-software-fixture',
            'ic50',
            peptide,
            (MHCInput('ACDEFGHIK' * 10, 'LMNPQRSTV' * 10, c),),
            split='predict',
        )
        for c, peptide in [('I', 'ACDEFGHIK'), ('II', 'ACDEFGHIKLMN')]
    ]
    with torch.no_grad():
        out = model.forward_batch(rows, compute_receptors=False)
    assert torch.isfinite(out['primary_mu']).all()
    print('Installed PrestoV8 model verified.')


def check_cli() -> None:
    from presto.scripts import train_presto as runner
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
            'mhc.parquet': pa.table(
                {
                    'mhc_id': pa.array([1], type=pa.int64()),
                    'allele': pa.array(['HLA-A*02:01']),
                    'mhc_class': pa.array(['I']),
                    'species': pa.array(['human']),
                    'groove1': pa.array(['ACDEFGHIK' * 10]),
                    'groove2': pa.array(['LMNPQRSTV' * 10]),
                }
            ),
            'samples.parquet': pa.table(
                {
                    'sample_id': pa.array([1], type=pa.int64()),
                    'split': pa.array(['train']),
                    'study_id': pa.array(['wheel_study']),
                    'dataset_id': pa.array(['wheel_ds']),
                    'mhc_ids': pa.array([[1]], type=pa.list_(pa.int64())),
                }
            ),
            'mhc_ms_peptides.parquet': pa.table(
                {
                    'obs_id': pa.array(['w1']),
                    'sample_id': pa.array([1], type=pa.int64()),
                    'peptide': pa.array(['SIINFEKL']),
                    'detected': pa.array([True]),
                    'is_primary_precursor': pa.array([True]),
                    'eligibility_status': pa.array(['admitted']),
                }
            ),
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
        args = [
            "train",
            "--hitlist-export-dir",
            str(rel),
            "--size-preset",
            "XS",
            "--steps",
            "2",
            "--comparison-panels",
            "none",
        ]
        with guard_worker_dispatch():
            assert cli_main([*args, "--preflight"]) == 0

        worker = mock.Mock(spec=["local", "remote"])
        worker.local.return_value = {"status": "mocked"}
        with mock.patch.multiple(runner, run_presto=worker, run_presto_v6=worker):
            assert (
                cli_main([*args, "--run-name", "wheel_v20", "--seed", "7", "--backend", "local"])
                == 0
            )
        worker.local.assert_called_once()
        assert len(worker.mock_calls) == 1
        called = worker.local.call_args.kwargs
        assert called["size_preset"] == "XS"
        assert called["hitlist_export_dir"] == str(rel)
        assert called["steps"] == 2
        assert called["seed"] == 7
        assert called["comparison_panels"] == "none"
    print("Installed wheel v20 CLI preflight and mocked dispatch verified.")


if __name__ == "__main__":
    check_imports()
    check_cli()
