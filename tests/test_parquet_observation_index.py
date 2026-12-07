"""Tests for native ZSTD Parquet support in ObservationIndex and write_observations_parquet."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from presto.data.modular import Context, MHCInput, Observation
from presto.data.modular_sources import (
    MANIFEST_VERSION,
    ObservationIndex,
    ParquetObservationWriter,
    write_observations,
    write_observations_parquet,
)


def _sample_obs(
    oid: str,
    peptide: str,
    *,
    split: str = "train",
    source: str = "parquet_test",
    endpoint: str = "elution_observation",
    value: float = 1.0,
    n_alleles: int = 2,
) -> Observation:
    grooves = [
        MHCInput(
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ",
            mhc_class="I",
            provenance={"allele_name": "HLA-A*02:01"},
        ),
        MHCInput(
            groove1="GSHSMRYFYTSVSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA",
            groove2="GSHTLQSMYGCDVGPDGRLLRGHDQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKDKLE",
            mhc_class="I",
            provenance={"allele_name": "HLA-B*07:02"},
        ),
    ]
    return Observation(
        observation_id=oid,
        source=source,
        endpoint=endpoint,
        peptide=peptide,
        mhc=tuple(grooves[:n_alleles]),
        value=value,
        unit="binary" if endpoint == "elution_observation" else "nM",
        qualifier="=",
        split=split,
        group_id=f"grp:{peptide}",
        context=Context(
            source_n="MAAAG",
            source_c="KKKLL",
            cell_type="B-cell",
            ms_assay={"fragmentation_mode": "hcd", "alkylation_state": "alkylated"},
        ),
        provenance={
            "study_id": "PMID12345",
            "measurement_lineage": {"namespace": source, "measurement_id": oid},
        },
    )


def _write_manifest(tmp_path: Path, sources: list[dict]) -> Path:
    mpath = tmp_path / "manifest.json"
    mpath.write_text(
        json.dumps({"schema": MANIFEST_VERSION, "sources": sources}, indent=2) + "\n",
        encoding="utf-8",
    )
    return mpath


@pytest.mark.parametrize("compact_catalog", [True, False])
def test_parquet_observation_index_roundtrip(tmp_path: Path, compact_catalog: bool) -> None:
    rows = [
        _sample_obs("obs1", "GILGFVFTL", split="train", n_alleles=2),
        _sample_obs("obs2", "NLVPMVATV", split="train", n_alleles=1),
        _sample_obs("obs3", "SIINFEKL", split="validation", value=1.0, n_alleles=1),
    ]
    pq_path = tmp_path / f"obs_compact_{compact_catalog}.parquet"
    receipt = write_observations_parquet(pq_path, rows, compact_mhc_catalog=compact_catalog)
    assert receipt["rows"] == 3
    if compact_catalog:
        assert receipt["mhc_catalog_size"] == 2

    mpath = _write_manifest(
        tmp_path,
        [
            {
                "path": pq_path.name,
                "sha256": receipt["sha256"],
                "source": "parquet_test",
                "population": "unit test parquet",
                "label_policy": "observed_positive",
                "split_policy": "peptide_disjoint",
            }
        ],
    )
    idx = ObservationIndex(mpath)
    assert len(idx) == 3
    assert idx.partitions["train:assay"] == [0, 1]
    assert idx.partitions["validation:assay"] == [2]

    # Random access, sequential __iter__, and iter_indices all preserve exact nested structures
    obs0 = idx[0]
    assert obs0.peptide == "GILGFVFTL"
    assert len(obs0.mhc) == 2
    assert obs0.mhc[1].provenance["allele_name"] == "HLA-B*07:02"
    assert obs0.context.ms_assay == {"fragmentation_mode": "hcd", "alkylation_state": "alkylated"}
    assert obs0.provenance["evidence_policy"] == "observed_positive"

    all_iter = list(idx)
    assert [o.observation_id for o in all_iter] == ["obs1", "obs2", "obs3"]

    sub = list(idx.iter_indices([2, 0]))
    assert [i for i, _ in sub] == [2, 0]
    assert [o.peptide for _, o in sub] == ["SIINFEKL", "GILGFVFTL"]


def test_mixed_parquet_and_jsonl_manifest_and_tamper_guard(tmp_path: Path) -> None:
    pq_rows = [_sample_obs("p1", "GILGFVFTL", split="train", source="pq_src")]
    jl_rows = [_sample_obs("j1", "NLVPMVATV", split="validation", source="jl_src")]

    pq_path = tmp_path / "train.parquet"
    jl_path = tmp_path / "val.jsonl"
    pq_rec = write_observations_parquet(pq_path, pq_rows, compact_mhc_catalog=True)
    jl_rec = write_observations(jl_path, jl_rows)

    mpath = _write_manifest(
        tmp_path,
        [
            {
                "path": pq_path.name,
                "sha256": pq_rec["sha256"],
                "source": "pq_src",
                "population": "pq train",
                "label_policy": "observed_positive",
                "split_policy": "peptide_disjoint",
                "split": "train",
            },
            {
                "path": jl_path.name,
                "sha256": jl_rec["sha256"],
                "source": "jl_src",
                "population": "jl val",
                "label_policy": "observed_positive",
                "split_policy": "peptide_disjoint",
                "split": "validation",
            },
        ],
    )
    idx = ObservationIndex(mpath)
    assert len(idx) == 2
    assert idx[0].peptide == "GILGFVFTL"
    assert idx[1].peptide == "NLVPMVATV"

    # Tampering with parquet file after admission must raise
    pq_path.write_bytes(pq_path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="pinned input changed after admission"):
        _ = idx[0]


def test_parquet_cross_split_leak_rejected(tmp_path: Path) -> None:
    rows = [
        _sample_obs("a1", "GILGFVFTL", split="train"),
        _sample_obs("a2", "GILGFVFTL", split="validation"),
    ]
    pq_path = tmp_path / "leak.parquet"
    rec = write_observations_parquet(pq_path, rows, compact_mhc_catalog=True)
    mpath = _write_manifest(
        tmp_path,
        [
            {
                "path": pq_path.name,
                "sha256": rec["sha256"],
                "source": "parquet_test",
                "population": "leak test",
                "label_policy": "observed_positive",
                "split_policy": "peptide_disjoint",
            }
        ],
    )
    with pytest.raises(ValueError, match="leaks across splits"):
        ObservationIndex(mpath)


def test_streaming_parquet_observation_writer_multi_row_group(tmp_path: Path) -> None:
    obs_list = [
        _sample_obs("s1", "GILGFVFTL", split="train", n_alleles=2),
        _sample_obs("s2", "NLVPMVATV", split="train", n_alleles=1),
        _sample_obs("s3", "SIINFEKL", split="train", n_alleles=2),
        _sample_obs("s4", "GLCTLVAML", split="train", n_alleles=1),
        _sample_obs("s5", "YLQPRTFLL", split="train", n_alleles=2),
    ]
    pq_path = tmp_path / "streamed.parquet"
    writer = ParquetObservationWriter(
        pq_path,
        row_group_size=2,
        compact_mhc_catalog=True,
        overwrite=True,
        label_policy="observed_positive",
    )
    for obs in obs_list:
        writer.append(obs.to_dict())
    rec = writer.close()
    assert rec["rows"] == 5
    assert rec["mhc_catalog_size"] == 2

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(pq_path)
    assert pf.num_row_groups == 3

    mpath = _write_manifest(
        tmp_path,
        [
            {
                "path": pq_path.name,
                "sha256": rec["sha256"],
                "source": "parquet_test",
                "population": "streamed unit test",
                "label_policy": "observed_positive",
                "split_policy": "peptide_disjoint",
            }
        ],
    )
    idx = ObservationIndex(mpath)
    assert len(idx) == 5
    assert idx._parquet_mhc_catalog[pq_path.resolve()] is not None
    assert len(idx._parquet_mhc_catalog[pq_path.resolve()]) == 2
    assert [o.peptide for o in idx] == [o.peptide for o in obs_list]
    assert idx[4].mhc[1].provenance["allele_name"] == "HLA-B*07:02"
