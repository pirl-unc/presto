"""Unit tests for OnTheFlyElutionDecoySampler and end-to-end Parquet positive-only training."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq

from presto.data.modular import (
    Component,
    Context,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
)
from presto.data.modular_sources import (
    MANIFEST_VERSION,
    ObservationIndex,
    write_observations_parquet,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler


def _make_proteome_parquet(path: Path) -> Path:
    rng = random.Random(123)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    prots = [f"ENSP{i:06d}" for i in range(40)]
    seqs = ["".join(rng.choice(aa) for _ in range(180)) for _ in prots]
    # Inject a known positive peptide in ENSP000000
    seqs[0] = seqs[0][:40] + "GILGFVFTL" + seqs[0][49:]
    tbl = pa.table(
        {
            "proteome_id": ["Homo_sapiens_GRCh38"] * len(prots),
            "protein_id": prots,
            "sequence": seqs,
        }
    )
    pq.write_table(tbl, path, compression="zstd")
    return path


def _make_pos_obs(
    oid: str, peptide: str, mhc_class: str, protein_id: str = "ENSP000000"
) -> Observation:
    if mhc_class == "I":
        mhc = (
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
        )
    else:
        mhc = (
            MHCInput(
                groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
                groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
                mhc_class="II",
                provenance={"allele_name": "HLA-DRB1*01:01"},
            ),
        )
    return Observation(
        observation_id=oid,
        source="hitlist273_full_elution",
        endpoint="elution_observation",
        peptide=peptide,
        mhc=mhc,
        value=1.0,
        unit="binary",
        qualifier="=",
        split="train",
        group_id=f"grp:{oid}",
        context=Context(
            source_n="MAAAG",
            source_c="KKKLL",
            cell_type="B-cell",
            cytokines={"IFNG": Exposure("present")},
            interventions={"ko:ERAP1": ContextAssertion("absent")},
            components={"TAP1": Component(state="intact", activity=4.2, unit="log1p_tpm")},
            ms_assay={"fragmentation_mode": "hcd", "alkylation_state": "alkylated"},
        ),
        provenance={
            "study_id": "PMID99999",
            "source_protein": protein_id,
            "requires_on_the_fly_decoys": True,
            "measurement_lineage": {"namespace": "hitlist273", "measurement_id": oid},
        },
    )


def test_on_the_fly_decoy_lengths_inheritance_and_exclusion(tmp_path: Path) -> None:
    prot_pq = _make_proteome_parquet(tmp_path / "host_protein_sequences.parquet")
    excl_path = tmp_path / "excluded.txt.gz"
    with gzip.open(excl_path, "wt", encoding="utf-8") as fh:
        fh.write("GLLGFVFTL\n")  # IL-key of GILGFVFTL
        fh.write("8:AAAAAAAA\n")

    sampler = OnTheFlyElutionDecoySampler(
        proteome_parquet=prot_pq,
        excluded_il_keys_path=excl_path,
        k_uniform=4,
        k_same_protein=2,
    )
    rng = random.Random(42)

    p1 = _make_pos_obs("pos_i", "GILGFVFTL", "I")
    p2 = _make_pos_obs("pos_ii", "PKYVKQNTLKLAT", "II")

    c1_lens: set[int] = set()
    c2_lens: set[int] = set()
    for _ in range(40):
        aug = sampler.augment_batch([p1, p2], rng)
        assert len(aug) == 2 + 12  # 2 positives + 6 decoys each
        c1_decs = [r for r in aug[2:] if r.provenance["parent_observation_id"] == "pos_i"]
        c2_decs = [r for r in aug[2:] if r.provenance["parent_observation_id"] == "pos_ii"]
        assert len(c1_decs) == 6
        assert len(c2_decs) == 6

        for d in c1_decs:
            assert d.value == 0.0
            assert len(d.mhc) == 2  # full multi-allele bag inherited
            assert d.context.cell_type == "B-cell"
            assert d.context.cytokines == {"IFNG": Exposure("present")}
            assert d.context.interventions == {"ko:ERAP1": ContextAssertion("absent")}
            assert d.context.components == {
                "TAP1": Component(state="intact", activity=4.2, unit="log1p_tpm")
            }
            assert d.context.ms_assay == {
                "fragmentation_mode": "hcd",
                "alkylation_state": "alkylated",
            }
            assert d.peptide.replace("I", "L") != "GLLGFVFTL"
            if d.provenance["background_method"] == "uniform_length_proteome":
                c1_lens.add(len(d.peptide))
                assert 8 <= len(d.peptide) <= 15
            else:
                assert d.provenance["background_method"] == "whole_protein_disjoint"
                assert len(d.peptide) == len(p1.peptide)

        for d in c2_decs:
            assert d.value == 0.0
            if d.provenance["background_method"] == "uniform_length_proteome":
                c2_lens.add(len(d.peptide))
                assert 11 <= len(d.peptide) <= 30

    # Verify wide uniform length coverage across 8-15 (I) and 11-30 (II)
    assert c1_lens == set(range(8, 16))
    assert min(c2_lens) == 11 and max(c2_lens) == 30
    assert len(c2_lens) >= 18


def test_parquet_positive_only_fit_with_on_the_fly_decoys(tmp_path: Path) -> None:
    from presto.training.modular_run import fit_index

    prot_pq = _make_proteome_parquet(tmp_path / "host_protein_sequences.parquet")

    def _fit_row(oid: str, pep: str, cls: str) -> Observation:
        base = _make_pos_obs(oid, pep, cls)
        return Observation(
            observation_id=base.observation_id,
            source=base.source,
            endpoint=base.endpoint,
            peptide=base.peptide,
            mhc=base.mhc,
            value=base.value,
            unit=base.unit,
            qualifier=base.qualifier,
            split=base.split,
            group_id=base.group_id,
            context=Context(
                source_n="MAAAG",
                source_c="KKKLL",
                ms_assay={"fragmentation_mode": "hcd", "alkylation_state": "alkylated"},
            ),
            provenance=base.provenance,
        )

    train_rows = [_fit_row(f"t_i_{k}", f"GILGFVFT{'ACDEFGHIKL'[k]}", "I") for k in range(4)] + [
        _fit_row(f"t_ii_{k}", f"PKYVKQNTLKLA{'ACDE'[k]}", "II") for k in range(4)
    ]
    val_rows = [
        Observation(
            observation_id="v_i_0",
            source="hitlist273_full_elution",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=train_rows[0].mhc,
            value=1.0,
            unit="binary",
            qualifier="=",
            split="validation",
            group_id="grp:val0",
            context=train_rows[0].context,
            provenance={
                "study_id": "VAL",
                "measurement_lineage": {"namespace": "v", "measurement_id": "v0"},
            },
        ),
        Observation(
            observation_id="v_i_1",
            source="hitlist273_full_elution",
            endpoint="elution_observation",
            peptide="YMLDLQPET",
            mhc=train_rows[0].mhc,
            value=0.0,
            unit="binary",
            qualifier="=",
            split="validation",
            group_id="grp:val1",
            context=train_rows[0].context,
            provenance={
                "study_id": "VAL",
                "measurement_lineage": {"namespace": "v", "measurement_id": "v1"},
            },
        ),
    ]
    pq_path = tmp_path / "elution_pos.parquet"
    rec = write_observations_parquet(pq_path, [*train_rows, *val_rows], compact_mhc_catalog=True)
    mpath = tmp_path / "manifest.json"
    mpath.write_text(
        json.dumps(
            {
                "schema": MANIFEST_VERSION,
                "sources": [
                    {
                        "path": pq_path.name,
                        "sha256": rec["sha256"],
                        "source": "hitlist273_full_elution",
                        "population": "unit test pos-only parquet",
                        "label_policy": "observed_positive",
                        "split_policy": "peptide_disjoint",
                    }
                ],
                "model": {
                    "d_model": 16,
                    "n_heads": 2,
                    "n_layers": 1,
                    "d_ff": 32,
                    "endpoints": ["elution_observation"],
                    "ms_assay_layer": True,
                },
                "training": {
                    "batch_size": 4,
                    "max_steps": 2,
                    "validation_every_steps": 2,
                    "learning_rate": 1e-3,
                    "seed": 42,
                    "test_policy": "no_test_training_diagnostic",
                    "no_test_reason": "unit test",
                    "coverage_policy": "diagnostic",
                    "coverage_exception_reason": "unit test",
                    "on_the_fly_elution_decoys": {
                        "proteome_parquet": str(prot_pq),
                        "k_uniform": 2,
                        "k_same_protein": 1,
                    },
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "fit_out"
    summary = fit_index(ObservationIndex(mpath), out_dir)
    assert summary["steps"] == 2
    assert summary["on_the_fly_elution_decoys"]["counts"]["uniform_length_proteome"] > 0
    assert summary["on_the_fly_elution_decoys"]["counts"]["whole_protein_disjoint"] > 0
