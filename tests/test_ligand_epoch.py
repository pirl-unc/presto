from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from presto.data import biology_sequences as catalog
from presto.data.modular import Observation
from presto.training.ligand_epoch import LigandEpoch


def test_both_pools_exactly_once_across_restart(tmp_path: Path) -> None:
    sizes = (132, 27)
    path = tmp_path / "coverage.jsonl"
    epoch = LigandEpoch(sizes, 14, 42, path)
    assert all(x["total_draws"] == 0 for x in epoch.stream_coverage().values())
    draws = []
    for step in range(1, epoch.steps + 1):
        if step == 4:
            # Prefetch and a later journal append must not advance the checkpoint's cursor.
            epoch.indices(5)
            epoch.commit(4, Counter(extra=9), 0.1)
            epoch = LigandEpoch(sizes, 14, 42, path, start_step=3)
            counts = epoch.stream_coverage().values()
            assert [x["unique_rows_seen"] for x in counts] == list(epoch.cursor(3))
        draws.append(epoch.indices(step))
        epoch.commit(step, Counter(rows=sum(map(len, draws[-1]))), 0.1)
    assert len(path.read_text().splitlines()) == epoch.steps
    for i, n in enumerate(sizes):
        assert sorted(np.concatenate([d[i] for d in draws])) == list(range(n))
    assert epoch.report()["complete"]
    assert all(x["unique_coverage_pct"] == 100.0 for x in epoch.stream_coverage().values())
    assert epoch.report()["counts"] == {"rows": sum(sizes)}
    with pytest.raises(ValueError, match="does not match"):
        LigandEpoch(sizes, 14, 23, path, start_step=3)
    with pytest.raises(ValueError, match="order"):
        epoch.commit(1, Counter(), 0.1)


def test_exact_negative_accounting(tmp_path: Path) -> None:
    from presto.data.ectodomain import resolve_mhc

    a = resolve_mhc("HLA-A*02:01")
    epoch = LigandEpoch((1, 1), 2, 42, tmp_path / "coverage.jsonl")

    def row(name, method=""):
        return Observation(
            observation_id=name,
            source="s",
            peptide="SILKETTLA",
            mhc=(a,),
            endpoint="elution_observation",
            unit="binary",
            value=0.0 if method else 1.0,
            provenance={"background_method": method, "parent_observation_id": name},
        )

    batch = [row("a"), row("b")]
    for p in ("a", "b"):
        batch.extend(row(p, "unified_length_proteome") for _ in range(7))
        batch.append(row(p, "whole_protein_disjoint"))
        batch.extend(row(p, "hard_mined_proteome") for _ in range(2))
    result = epoch.verify(1, batch, frozenset())
    assert result["hard_mined_proteome"] == 4
    assert result["same_protein_fallback"] == 2
    with pytest.raises(ValueError, match="excluded"):
        epoch.verify(1, batch, frozenset(["SLLKETTLA"]))
    with pytest.raises(ValueError, match="Incomplete"):
        epoch.verify(1, batch[:-1] + [row("a", "hard_mined_proteome")], frozenset())


def test_catalog_preflight_rejects_missing_or_partial_assets(monkeypatch) -> None:
    assert min(catalog.require_training_catalog().values()) > 0
    monkeypatch.setattr(
        catalog, "resolve_gene_sequences_offline", lambda name: () if name == "TAP1" else ("AA",)
    )
    with pytest.raises(RuntimeError, match="TAP1"):
        catalog.require_training_catalog()


def test_legacy_contrasts_with_new_reader_are_verified_and_split_filtered(tmp_path):
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq
    from presto.data.hitlist_v2_loader import _read_v2_contrasts

    path = tmp_path / "contrasts.parquet"
    pq.write_table(pa.table({"sample_id_a": [1, 1, 3], "sample_id_b": [2, 3, 2]}), path)

    class NewReader:
        root = tmp_path
        manifest = {"files": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}}

        def read_table(self, name):
            raise KeyError(name)

    selected = _read_v2_contrasts(NewReader(), sample_ids=pa.array([1, 2]))
    assert selected.to_pylist() == [{"sample_id_a": 1, "sample_id_b": 2}]
    path.write_bytes(b"different generation")
    with pytest.raises(ValueError, match="manifest"):
        _read_v2_contrasts(NewReader(), sample_ids=pa.array([1, 2]))


def test_exact_projection_uses_the_training_cursor():
    from presto.data.batch_recipe import BatchRecipe
    from presto.scripts.runplz_presto_v6 import RunnerBatchAllocationConfig, RunnerBatchAllocator

    pools = {"class1_elution_ms": 2157332, "class2_elution_ms": 885043}
    plan = RunnerBatchAllocator(
        BatchRecipe.default_multipass_recipe(),
        pools,
        RunnerBatchAllocationConfig(batch_size=2048, total_steps=2972, use_multipass_recipe=True),
        exact_ligand_batch_size=1024,
    )
    streams = {r["stream_name"]: r for r in plan.project_epoch_coverage()}
    for stream, n in pools.items():
        assert streams[stream]["projected_total_draws"] == n
        assert streams[stream]["projected_epochs"] == 1.0
    last = plan.step_allocation(2972)
    assert sum(last.counts[k] for k in pools) == 71
