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


def test_select_hard_decoys_oom_halves_chunk_and_recovers(tmp_path: Path) -> None:
    """select_hard_decoys halves chunk size automatically on simulated CUDA OOM."""
    import torch

    prot_pq = _make_proteome_parquet(tmp_path / "prot_oom.parquet")
    pos_rows = [_make_pos_obs(f"p_{i}", "GILGFVFTL", "I") for i in range(4)]

    class _FakeOOMModel(torch.nn.Module):
        def __init__(self, oom_limit: int) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))
            self.oom_limit = oom_limit
            self.seen_chunk_sizes: list[int] = []
            self.config = type("Cfg", (), {"q0_arch": "sliding_bidirectional"})()

        def forward_batch(
            self,
            chunk: list[Observation],
            *,
            compute_receptors: bool = False,
            surface_only: bool = True,
        ) -> dict[str, torch.Tensor]:
            del compute_receptors, surface_only
            self.seen_chunk_sizes.append(len(chunk))
            if len(chunk) > self.oom_limit:
                raise RuntimeError("CUDA out of memory. Tried to allocate 4.29 GiB")
            scores = torch.tensor(
                [float(sum(ord(ch) for ch in o.peptide)) for o in chunk], dtype=torch.float32
            )
            return {"row_log_n_surface": scores}

    sampler_ref = OnTheFlyElutionDecoySampler(
        proteome_parquet=prot_pq,
        k_uniform=0,
        k_same_protein=0,
        k_hard=2,
        hard_pool_size=16,
    )
    cand_groups = sampler_ref.sample_hard_candidates(pos_rows, random.Random(123))
    model_ref = _FakeOOMModel(oom_limit=100_000)
    sel_ref, _ = sampler_ref.select_hard_decoys(model_ref, cand_groups, chunk_size=256)

    sampler_oom = OnTheFlyElutionDecoySampler(
        proteome_parquet=prot_pq,
        k_uniform=0,
        k_same_protein=0,
        k_hard=2,
        hard_pool_size=16,
    )
    model_oom = _FakeOOMModel(oom_limit=32)
    sel_oom, _ = sampler_oom.select_hard_decoys(model_oom, cand_groups, chunk_size=256)

    assert len(sel_oom) == len(sel_ref) == 8
    assert [o.peptide for o in sel_oom] == [o.peptide for o in sel_ref]
    assert any(cs > 32 for cs in model_oom.seen_chunk_sizes)
    assert model_oom.seen_chunk_sizes[-1] <= 32


def test_cadenced_hard_decoy_cache_and_uniform_fallback(tmp_path: Path) -> None:
    """Rolling hard-decoy cache serves exact k_hard counts on cached bags and falls back cleanly."""
    import torch

    prot_pq = _make_proteome_parquet(tmp_path / "prot_cache.parquet")
    pos_c1 = [_make_pos_obs(f"c1_{i}", "GILGFVFTL", "I") for i in range(3)]
    pos_c2 = [_make_pos_obs("c2_0", "PKYVKQNTLKLAT", "II")]

    class _ScoreModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward_batch(
            self,
            chunk: list[Observation],
            *,
            compute_receptors: bool = False,
            surface_only: bool = True,
        ) -> dict[str, torch.Tensor]:
            del compute_receptors, surface_only
            return {
                "row_log_n_surface": torch.tensor(
                    [float(sum(ord(ch) for ch in o.peptide)) for o in chunk], dtype=torch.float32
                )
            }

    sampler = OnTheFlyElutionDecoySampler(
        proteome_parquet=prot_pq,
        k_uniform=0,
        k_same_protein=0,
        k_hard=2,
        hard_pool_size=12,
    )
    # Step 1 (mining step): mine only Class I positives -> populates Class I bag cache
    cand_groups = sampler.sample_hard_candidates(pos_c1, random.Random(7))
    mined, _ = sampler.select_hard_decoys(_ScoreModel(), cand_groups, chunk_size=64)
    assert len(mined) == 6
    mined_peps = {o.peptide for o in mined}

    # Step 2 (non-mining cached step): pass BOTH Class I (cache hit) and Class II (cache miss)
    cached, stats = sampler.sample_cached_hard_decoys(
        [*pos_c1, *pos_c2], random.Random(9), k_hard_override=2
    )
    assert len(cached) == 8  # 3*2 Class I + 1*2 Class II = exact count invariance!
    assert stats["hnm_cached_count"] == 6.0
    assert stats["hnm_fallback_count"] == 2.0
    c1_drawn = [o for o in cached if o.mhc[0].mhc_class == "I"]
    assert all(o.peptide in mined_peps for o in c1_drawn)
    assert all(o.value == 0.0 and o.peptide != "GILGFVFTL" for o in cached)


def test_shared_bank_hard_mining_exact_logmeanexp_and_cache_handoff(tmp_path: Path) -> None:
    """Shared-bank mining scores unique single alleles once, matches exact logmeanexp, & caches."""
    import math

    import torch

    from presto.models.presto_v8 import PrestoV8, PrestoV8Config

    torch.manual_seed(11)
    prot_pq = _make_proteome_parquet(tmp_path / "prot_shared.parquet")
    # 12 polyallelic Class I positives sharing 2 alleles + 4 monoallelic Class II positives
    pos_c1 = [_make_pos_obs(f"c1_{i}", "GILGFVFTL", "I") for i in range(12)]
    pos_c2 = [_make_pos_obs(f"c2_{i}", "PKYVKQNTLKLAT", "II") for i in range(4)]
    all_pos = [*pos_c1, *pos_c2]

    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="binding_groove",
        unified_register_priors=True,
    )
    model = PrestoV8(cfg)
    model.eval()

    sampler = OnTheFlyElutionDecoySampler(
        proteome_parquet=prot_pq,
        k_uniform=0,
        k_same_protein=0,
        k_hard=2,
        hard_pool_size=16,
    )
    selected, stats = sampler.select_hard_decoys_shared_bank(
        model,
        all_pos,
        random.Random(31),
        shared_bank_size=16,
        chunk_size=64,
        k_hard_override=2,
    )
    assert len(selected) == 32  # 16 positives * 2 hard decoys each
    assert all(o.value == 0.0 for o in selected)
    # 2 Class I alleles * 24 bank peps + 1 Class II allele * 16 = 64 probes (vs 448 legacy!)
    assert stats["hnm_probe_pairs"] <= 96.0

    # Verify exact logmeanexp parity on a polyallelic Class I decoy vs direct forward_batch
    poly_decoy = next(o for o in selected if len(o.mhc) == 2)
    single_a = Observation(
        observation_id="sa",
        endpoint="elution_observation",
        source="test",
        peptide=poly_decoy.peptide,
        mhc=(poly_decoy.mhc[0],),
        value=0.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=Context(
            delivery="endogenous",
            source_n=poly_decoy.context.source_n,
            source_c=poly_decoy.context.source_c,
            n_terminus=poly_decoy.context.n_terminus,
            c_terminus=poly_decoy.context.c_terminus,
        ),
    )
    single_b = Observation(
        observation_id="sb",
        endpoint="elution_observation",
        source="test",
        peptide=poly_decoy.peptide,
        mhc=(poly_decoy.mhc[1],),
        value=0.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=single_a.context,
    )
    poly_clean = Observation(
        observation_id="sp",
        endpoint="elution_observation",
        source="test",
        peptide=poly_decoy.peptide,
        mhc=poly_decoy.mhc,
        value=0.0,
        unit="binary",
        qualifier="=",
        split="train",
        context=single_a.context,
    )
    with torch.inference_mode():
        out = model.forward_batch(
            [single_a, single_b, poly_clean], compute_receptors=False, surface_only=True
        )
        sa_s, sb_s, sp_s = [float(x) for x in out["row_log_n_surface"].tolist()]
    mx = max(sa_s, sb_s)
    lme = mx + math.log(math.exp(sa_s - mx) + math.exp(sb_s - mx)) - math.log(2.0)
    assert abs(lme - sp_s) < 1e-4

    # Verify seamless handoff to rolling cache on the next (non-mining) step -> 100% cache hit!
    cached, cstats = sampler.sample_cached_hard_decoys(
        all_pos, random.Random(32), k_hard_override=2
    )
    assert len(cached) == 32
    assert cstats["hnm_cached_count"] == 32.0
    assert cstats["hnm_fallback_count"] == 0.0

    # Verify opt-in Stage-1 fast bilinear pre-filter cuts full-model probes on G0 & G3
    for q0_arch in ("sliding_softpocket", "pairformer_monotone_dp"):
        pf_cfg = PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            dropout=0.0,
            q0_arch=q0_arch,
            pairformer_d_pair=8,
            pairformer_n_layers=1,
            groove_grid_mode="binding_groove",
            unified_register_priors=True,
            direct_pocket_bilinear=True,
            direct_bilinear_rank=8,
        )
        pf_model = PrestoV8(pf_cfg)
        pf_model.eval()
        sel_pf, stats_pf = sampler.select_hard_decoys_shared_bank(
            pf_model,
            all_pos,
            random.Random(41),
            shared_bank_size=32,
            prefilter_topk=6,
            chunk_size=64,
            k_hard_override=2,
        )
        assert len(sel_pf) == 32
        # 3 unique alleles * top-6 survivors = exactly 18 full-model probes (vs 3*32=96)!
        assert stats_pf["hnm_probe_pairs"] == 18.0
