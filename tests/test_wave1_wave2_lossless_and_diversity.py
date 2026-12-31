"""Tests for Wave 1 (lossless corpus accounting, 4-table Hitlist reader, StratifiedCyclicPool,
BatchRecipe, untyped_elution_ms) and Wave 2 (exogenous cyclic stratification, full-catalog
SyntheticNegativeLayerer, balanced CausalCrossEndpointNegativeGenerator, full-exclusion
AlleleSwapPool, multi-pass quotas) (#225, #226, #227, #228, #229).
"""

from __future__ import annotations

from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.arrow_pool import (
    ArrowObservationPool,
    CyclicDeckRegistry,
    build_elut_ii_diversity_samplers,
    build_nested_set_sister_sampler,
    build_quant_allele_diff_sampler,
)
from presto.data.batch_recipe import (
    BatchRecipe,
    BatchStreamConfig,
    StratifiedCyclicPool,
)
from presto.data.corpus_loader import (
    assert_complete_partition,
    assert_lossless_pool_load,
)
from presto.data.modular import Context, MHCInput, Observation, il_key
from presto.data.modular_sources import write_observations_parquet
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.scripts.runplz_presto_v6 import _REPO_EXCLUDES, resolve_pool_cap_limits
from presto.training.allele_swap import AlleleSwapPool
from presto.training.batch_negatives import (
    CausalCrossEndpointNegativeGenerator,
    CausalNegativeConfig,
    SyntheticNegativeLayerer,
)


_AA20 = "ACDEFGHIKLMNPQRSTVWY"


def _mhc(cls_k: str, tag: str) -> MHCInput:
    base1 = (
        "GSHSMRYFDTAVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRGEPRAPWVEQEGPEYWDRETQKYKRQAQTDRVSLRNLRGYYNQSEA"
    )
    base2 = (
        "GSHTLQWMYGCDVGPDGRLLRGYDQYAYDGKDYIALNEDLRSWTAADTAA"
        "QITQRKWEAAREAEQRRAYLEGECVEWLRRYLENGKETLQR"
    )
    seed_i = sum((i + 1) * ord(ch) for i, ch in enumerate(tag))
    a1 = _AA20[seed_i % 20]
    a2 = _AA20[(seed_i // 7) % 20]
    a3 = _AA20[(seed_i // 13) % 20]
    g1 = a1 + a2 + a3 + base1[3:]
    g2 = a3 + a1 + a2 + base2[3:]
    return MHCInput(
        mhc_class=cls_k,  # type: ignore[arg-type]
        groove1=g1,
        groove2=g2,
        stalk1="D" * 40,
        stalk2="E" * 40,
        species1="human",
        species2="human",
        provenance={"allele": tag},
    )


def _obs(
    oid: str,
    pep: str,
    *,
    ep: str = "elution_observation",
    mhc: tuple[MHCInput, ...] = (),
    val: float = 1.0,
    qual: str = "=",
    unit: str | None = None,
    src: str = "s1",
    prov: dict | None = None,
) -> Observation:
    eff_unit = (
        unit
        if unit is not None
        else ("nM" if ep == "ic50" else ("min" if ep == "half_life" else "binary"))
    )
    return Observation(
        observation_id=oid,
        endpoint=ep,
        source=src,
        peptide=pep,
        mhc=mhc,
        value=val,
        unit=eff_unit,
        qualifier=qual,
        split="train",
        context=Context(),
        provenance=prov or {},
    )


def test_wave1_shard_accounting_and_partition_invariants() -> None:
    assert "output" in _REPO_EXCLUDES
    assert resolve_pool_cap_limits("uncapped", 64.0)["untyped_elution_ms"] is None

    # Lossless pool load and complete partition conservation assertions
    assert_lossless_pool_load("class1_elution_ms", 100, 100)
    assert_lossless_pool_load("class1_elution_ms", 50, 100, explicit_cap=50)
    with pytest.raises(ValueError, match="Silent row truncation"):
        assert_lossless_pool_load("class1_elution_ms", 99, 100)

    assert_complete_partition("class2_elution_ms", 100, {"le_14": 40, "ge_15": 60})
    with pytest.raises(ValueError, match="Incomplete partition"):
        assert_complete_partition("class2_elution_ms", 100, {"11_to_14": 35, "ge_15": 60})


def test_wave1_batch_recipe_exogenous_guard_and_stratified_cyclic_pool(tmp_path: Path) -> None:
    # Endogenous stratify_by keys are forbidden by construction (#227, #228)
    for bad_key in ("is_exact", "qualifier", "peptide_len", "value", "is_positive"):
        with pytest.raises(ValueError, match="endogenous"):
            BatchStreamConfig(
                stream_name="class2_quantitative_affinity",
                stratify_by=("mhc_allele", bad_key),
            )
    with pytest.raises(ValueError, match="Unknown stream_name"):
        BatchStreamConfig(stream_name="elut_i")

    # Build a real ArrowObservationPool and test block-sorted ZSTD StratifiedCyclicPool
    m1 = _mhc("I", "HLA-A*02:01")
    m2 = _mhc("I", "HLA-B*07:02")
    rows = [
        _obs(f"a_{i}", f"GILGFVF{_AA20[i % 20]}{_AA20[(i // 20) % 20]}", mhc=(m1,))
        for i in range(40)
    ] + [
        _obs(f"b_{i}", f"TPRVTGG{_AA20[i % 20]}{_AA20[(i // 20) % 20]}", mhc=(m2,))
        for i in range(10)
    ]
    pq_path = tmp_path / "elut1.parquet"
    write_observations_parquet(pq_path, rows)
    pool = ArrowObservationPool.from_parquet(pq_path, split="train")
    strata = [pool.view(list(range(40))), pool.view(list(range(40, 50)))]
    scp = StratifiedCyclicPool(
        strata,
        stream_name="class1_elution_ms",
        stratum_temperature=0.70,
        cyclic_without_replacement=True,
        seed=7,
    )
    rng = random.Random(7)
    seen_ids: set[str] = set()
    for _ in range(20):
        batch = scp.sample(rng, 10)
        assert len(batch) == 10
        seen_ids.update(r.observation_id for r in batch)
    assert len(seen_ids) == 50  # 100% unique coverage across both strata!
    tel = scp.coverage_telemetry()
    assert tel["unique_coverage_pct"] == 100.0
    assert float(tel["min_stratum_epochs"]) >= 1.0

    # CyclicDeckRegistry also uses block-sorted materialize_indices cleanly
    decks = CyclicDeckRegistry(seed=11)
    drawn = decks.draw(pool, 50, name="full_pass")
    assert len({r.observation_id for r in drawn}) == 50

    # BatchRecipe Step-0 epoch projection caps small stability/T-cell streams cleanly AND
    # still flags uncapped over-epoched streams with high_repeat_warning!
    recipe = BatchRecipe.default_multipass_recipe()
    proj = recipe.project_epoch_coverage(
        {
            "class1_elution_ms": 3_800_000,
            "class2_tcell_response": 1_000,
            "class2_qualitative_binding": 500,
            "untyped_elution_ms": 605_982,
        },
        batch_size=1024,
        total_steps=6000,
    )
    by_s = {r["stream_name"]: r for r in proj}
    assert by_s["class1_elution_ms"]["status"] == "under_1_epoch"
    assert float(by_s["class2_tcell_response"]["projected_epochs"]) <= 15.0
    assert by_s["class2_tcell_response"]["status"] == "ok"
    assert by_s["class2_qualitative_binding"]["status"] == "high_repeat_warning"
    table_txt = recipe.format_projected_epoch_table(
        {
            "class1_elution_ms": 3_800_000,
            "class2_tcell_response": 1_000,
            "class2_qualitative_binding": 500,
        },
        batch_size=1024,
        total_steps=6000,
    )
    assert "class1_elution_ms" in table_txt and "high_repeat_warning" in table_txt

    # Verify max_target_epochs caps peptide_mhc_stability at bs=2048 without ever zeroing tiny pools
    step_counts = recipe.compute_step_counts(
        2048,
        available_streams={"peptide_mhc_stability": 19_419, "class2_tcell_response": 50},
        total_steps=6000,
    )
    assert step_counts["peptide_mhc_stability"] == 64  # floor(19419 * 20 / 6000)
    assert step_counts["class2_tcell_response"] == 1  # tiny non-empty stream never drops to 0


def test_wave1_class2_complete_partition_and_cyclic_pair_samplers(tmp_path: Path) -> None:
    m2a = _mhc("II", "HLA-DRB1*01:01")
    m2b = _mhc("II", "HLA-DRB1*04:01")
    # Include a 9-mer and 10-mer alongside 12-mers and 16-mers!
    e2_rows = [
        _obs("p9", "PKYVKQNTL", mhc=(m2a,)),
        _obs("p10", "PKYVKQNTLK", mhc=(m2a,)),
        _obs("p12", "PKYVKQNTLKLA", mhc=(m2a,)),
        _obs("p15", "APKYVKQNTLKLATG", mhc=(m2a,)),
        _obs("p16", "AAPKYVKQNTLKLATG", mhc=(m2a,)),
    ]
    e2_pq = tmp_path / "e2.parquet"
    write_observations_parquet(e2_pq, e2_rows)
    e2_pool = ArrowObservationPool.from_parquet(e2_pq, split="train")
    divs = build_elut_ii_diversity_samplers(e2_pool, power=0.70, cyclic=True, seed=3)
    # Complete partition: short (<=14) + long (>=15) MUST equal all (including 9-mer & 10-mer!)
    assert len(divs["all_short"]) + len(divs["all_long"]) == len(divs["all_any"]) == 5
    assert len(divs["mono_short"]) + len(divs["mono_long"]) == len(divs["mono_any"]) == 5
    _ = divs["all_any"].sample(random.Random(3), 5)
    div_tel = divs["all_any"].coverage_telemetry()
    assert div_tel["unique_coverage_pct"] == 100.0
    assert div_tel["total_draws"] == 5

    # Cyclic ArrowNestedSetSampler visits 100% of pairs before repeat
    ns = build_nested_set_sister_sampler(e2_pool, cyclic=True, seed=5)
    assert len(ns) >= 2
    rng = random.Random(5)
    seen_ns = {(a.observation_id, b.observation_id) for a, b in ns.sample(rng, len(ns))}
    assert len(seen_ns) == len(ns)
    assert ns.coverage_telemetry()["unique_coverage_pct"] == 100.0

    # Cyclic ArrowQuantAlleleDiffSampler visits 100% of pairs before repeat
    b_rows = [
        _obs("q1", "PKYVKQNTLKLAT", ep="ic50", mhc=(m2a,), val=10.0),
        _obs("q2", "PKYVKQNTLKLAT", ep="ic50", mhc=(m2b,), val=5000.0),
        _obs("q3", "GELIGILNAAKVP", ep="ic50", mhc=(m2a,), val=20.0),
        _obs("q4", "GELIGILNAAKVP", ep="ic50", mhc=(m2b,), val=8000.0),
    ]
    b_pq = tmp_path / "b2.parquet"
    write_observations_parquet(b_pq, b_rows)
    b_pool = ArrowObservationPool.from_parquet(b_pq, split="train")
    qad = build_quant_allele_diff_sampler(b_pool, cyclic=True, seed=9)
    assert len(qad) == 2
    seen_qad = {(a.observation_id, b.observation_id) for a, b in qad.sample(rng, len(qad))}
    assert len(seen_qad) == 2
    assert qad.coverage_telemetry()["unique_coverage_pct"] == 100.0


def test_wave2_negative_generators_full_catalog_balanced_and_exclusion() -> None:
    m1_a = _mhc("I", "HLA-A*02:01")
    m1_b = _mhc("I", "HLA-B*07:02")
    m1_c = _mhc("I", "BoLA-6*013:01")
    m2_a = _mhc("II", "HLA-DRB1*01:01")
    m2_b = _mhc("II", "HLA-DPB1*04:01")

    # 1. SyntheticNegativeLayerer initialized from full O(1) MHC catalog (zero Observation slice)
    layerer = SyntheticNegativeLayerer(
        mhc_catalog=[m1_a, m1_b, m1_c, m2_a, m2_b],
        avg_fraction=0.20,
        seed=42,
    )
    assert len(layerer.mhc_pools["I"]) == 3
    assert len(layerer.mhc_pools["II"]) == 2

    # 2. CausalCrossEndpointNegativeGenerator balances Class I, Class II, and unstable HL
    #    even when 30 Class I non-binders precede Class II & half-life in real_rows!
    real_rows = (
        [
            _obs(
                f"c1_{i}",
                f"GILGFVF{_AA20[i % 20]}{_AA20[(i // 20) % 20]}",
                ep="ic50",
                mhc=(m1_a,),
                val=50000.0,
                qual=">",
            )
            for i in range(30)
        ]
        + [
            _obs(
                f"c2_{i}",
                f"PKYVKQNTLK{_AA20[i % 20]}AT",
                ep="ic50",
                mhc=(m2_a,),
                val=50000.0,
                qual=">",
            )
            for i in range(6)
        ]
        + [
            _obs(
                f"hl_{i}",
                f"NLVPMVA{_AA20[i % 20]}V",
                ep="half_life",
                mhc=(m1_b,),
                val=1.5,
                qual="=",
            )
            for i in range(6)
        ]
    )
    cgen = CausalCrossEndpointNegativeGenerator(
        config=CausalNegativeConfig(max_emitted_per_step=12, emit_elution=True, emit_tcell=True)
    )
    aug, _ = cgen.augment_batch(real_rows, step=1, total_steps=100, rng=random.Random(13))
    emitted = aug[len(real_rows) :]
    assert len(emitted) == 12
    emitted_cls2 = [r for r in emitted if r.mhc[0].mhc_class == "II"]
    emitted_hl = [r for r in emitted if "unstable_hl" in str(r.provenance.get("causal_neg", ""))]
    assert len(emitted_cls2) >= 2, "Class II non-binders must not be starved by Class I!"
    assert len(emitted_hl) >= 2, "Unstable half-life rows must not be starved by Class I!"

    # 3. AlleleSwapPool checks full-corpus positive_elution_pairs AND preserves rare alleles
    promiscuous_pep = "PKYVKQNTLKLAT"
    full_pos = {
        (il_key(promiscuous_pep), "II", m2_a.groove1, m2_a.groove2),
    }
    asp = AlleleSwapPool(
        max_buffer_per_class=16,
        max_per_allele=4,
        positive_elution_pairs=full_pos,
    )
    # Flood Class I with 20 mega-allele rows after 2 rare-allele rows -> rare allele survives!
    rare_rows = [
        _obs("r1", "AAAAAAAAA", mhc=(m1_c,)),
        _obs("r2", "ACDEFGHIK", mhc=(m1_c,)),
    ]
    mega_rows = [_obs(f"m_{i}", f"GILGFVF{_AA20[i % 20]}L", mhc=(m1_a,)) for i in range(20)]
    asp.observe_batch(rare_rows + mega_rows)
    snap_i = asp._snapshot("I")
    assert any(g[2][1] == m1_c.groove1 for g in snap_i), "Rare allele must not be flushed!"

    # Promiscuous peptide known positive on m2_a in full_pos must NEVER be a negative for m2_a
    c2_batch = [
        _obs("a1", "GELIGILNAAKVP", mhc=(m2_a,)),
        _obs("b1", promiscuous_pep, mhc=(m2_b,)),
        _obs("b2", "VVVVVVVVVVVVV", mhc=(m2_b,)),
    ]
    groups = asp.sample_groups(
        c2_batch, random.Random(42), anchors_per_class=4, negatives_per_anchor=4
    )
    for g in groups:
        if g.mhc.groove1 == m2_a.groove1:
            assert promiscuous_pep not in g.negative_peptides


def test_untyped_mhc_ms_observation_routes_through_processing_and_ms_detect() -> None:
    cfg = PrestoV8Config(d_model=64, n_layers=1, n_heads=4, d_ff=128)
    model = PrestoV8(cfg)
    obs_list = [
        _obs("u1", "NLVPMVATV", ep="untyped_mhc_ms_observation", mhc=(), val=1.0),
        _obs("u2", "GILGFVFTL", ep="untyped_mhc_ms_observation", mhc=(), val=0.0),
    ]
    out = model.forward_batch(obs_list, compute_receptors=False)
    mu = out["primary_mu"]
    assert mu.shape == (2,)
    assert torch.isfinite(mu).all()
    loss = mu.pow(2).mean()
    loss.backward()
    # Both processing and MS detectability parameters must receive non-zero gradients
    proc_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if "proc" in n and p.grad is not None
    )
    ms_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if "ms_" in n and p.grad is not None
    )
    assert proc_grad > 0.0
    assert ms_grad > 0.0


def test_wave1_audit_fast_study_grouping_shared_zstd_and_untyped_endo_routing(
    tmp_path: Path,
) -> None:
    """Verify fast native study_id grouping, batch-wide ZSTD sharing, and Class II untyped MS."""
    rows = [
        _obs(
            f"u_{i}",
            f"PKYVKQNTLK{_AA20[i % 20]}AT",
            ep="untyped_mhc_ms_observation",
            mhc=(),
            val=1.0,
            prov={"study_id": f"study_{i % 3}", "processing_mhc_class": "II"},
        )
        for i in range(18)
    ]
    pq_path = tmp_path / "untyped.parquet"
    write_observations_parquet(pq_path, rows)
    # Add explicit top-level study_id summary column (matching Hitlist v14 schema)
    tbl = pq.read_table(pq_path)
    if "study_id" not in tbl.column_names:
        tbl = tbl.append_column("study_id", pa.array([f"study_{i % 3}" for i in range(18)]))
        pq.write_table(tbl, pq_path)

    pool = ArrowObservationPool.from_parquet(pq_path, split="train")
    assert "study_id" in pool._columns
    views = pool.group_views_by_columns(["study_id"])
    assert len(views) == 3
    scp = StratifiedCyclicPool(
        views,
        stream_name="untyped_elution_ms",
        stratum_temperature=0.70,
        cyclic_without_replacement=True,
        seed=5,
    )
    assert scp._shared_arrow_pool is pool
    rng = random.Random(5)
    seen = {r.observation_id for _ in range(12) for r in scp.sample(rng, 4)}
    assert len(seen) == 18

    # Class II untyped MS routes gradients into endosomal processing (proc_proj_endo)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=1,
        n_heads=4,
        d_ff=128,
        use_dual_processing=True,
    )
    model = PrestoV8(cfg)
    c2_untyped = [
        _obs(
            "u_c2_1",
            "APKYVKQNTLKLATG",
            ep="untyped_mhc_ms_observation",
            mhc=(),
            val=1.0,
            prov={"processing_mhc_class": "II"},
        ),
        _obs(
            "u_c2_2",
            "GELIGILNAAKVPAD",
            ep="untyped_mhc_ms_observation",
            mhc=(),
            val=0.0,
            prov={"processing_mhc_class": "II"},
        ),
    ]
    out = model.forward_batch(c2_untyped, compute_receptors=False)
    out["primary_mu"].pow(2).mean().backward()
    endo_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if "proc_proj_endo" in n and p.grad is not None
    )
    assert endo_grad > 0.0, "Class II untyped MS must flow gradients into endosomal processing!"


def test_source_expression_enrichment_decoy_hygiene_and_v8_gradient(tmp_path: Path) -> None:
    """Verify SourceExpressionIndex, matched-dropout OTF decoy hygiene, and PrestoV8 grad."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from presto.data.source_expression_enrichment import SourceExpressionIndex
    from presto.models.presto_v8 import PrestoV8, PrestoV8Config
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

    # 1. Build protein_id -> gene map from proteins.parquet + SourceExpressionIndex
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    prot_pq = bdir / "proteins.parquet"
    pq.write_table(
        pa.table(
            {
                "protein_id": ["ENSP_ACTB", "ENSP_DPM1", "ENSP_SILENT"],
                "gene_name": ["ACTB", "DPM1", "SILENT_GENE"],
                "gene_id": ["ENSG1", "ENSG2", "ENSG9"],
            }
        ),
        prot_pq,
    )
    p2g = SourceExpressionIndex.build_protein_to_gene_map(prot_pq)
    idx = SourceExpressionIndex(
        {
            "GM12878": {"ACTB": 250.0, "DPM1": 12.5},
            "K562": {"ACTB": 400.0},
        },
        protein_to_gene=p2g,
    )
    assert idx.num_lines == 2
    assert idx.lookup_tpm("GM12878", gene_name="ACTB") == 250.0
    assert idx.lookup_tpm("GM12878", protein_id="ENSP_DPM1") == 12.5
    # Mapped silent gene in known cell line -> genuine 0.0 TPM
    assert idx.lookup_decoy_tpm("GM12878", protein_id="ENSP_SILENT", rng=random.Random(1)) == 0.0
    # Unmapped isoform in known cell line -> unbiased draw from line's empirical TPMs (never fake 0)
    bg_tpm = idx.lookup_decoy_tpm("GM12878", protein_id="ENSP_UNMAPPED", rng=random.Random(1))
    assert bg_tpm in (250.0, 12.5)
    # Compact gzip round-trip preserves lines & protein_to_gene mapping
    compact_p = idx.save_compact(tmp_path / "source_expression_index.json.gz")
    idx_rt = SourceExpressionIndex.load_compact(compact_p)
    assert idx_rt.num_lines == 2
    assert idx_rt.lookup_tpm("GM12878", protein_id="ENSP_DPM1") == 12.5

    # 2. Enrich observations
    m1 = _mhc("I", "HLA-A*02:01")
    pos = _obs(
        "pos_expr",
        "GILGFVFTL",
        ep="elution_observation",
        mhc=(m1,),
        val=1.0,
        prov={"line_key": "GM12878", "gene_name": "ACTB", "source_protein": "ENSP_ACTB"},
    )
    enriched, estats = idx.enrich_observations([pos])
    assert estats["enriched"] == 1
    assert enriched[0].context.source_expression == 250.0
    assert enriched[0].context.source_expression_unit == "tpm"

    # 3. OTF decoys: same-protein keeps parent TPM, proteome decoy gets decoy-protein TPM,
    #    and matched_expression_dropout_p=1.0 drops BOTH parent & decoys jointly to None!
    prots = {
        "ENSP_ACTB": "MAAAGILGFVFTLGGGYYYAAAKKKLLLPPPSSS",
        "ENSP_DPM1": "MTTTQWEASDCVNMKLHGFRTYIPQWEASDFGHL",
    }
    sampler_keep = OnTheFlyElutionDecoySampler(
        proteins_by_id=prots,
        k_uniform=2,
        k_same_protein=1,
        apply_to_all_elution_positives=True,
        source_expression_index=idx,
        matched_expression_dropout_p=0.0,
    )
    aug_keep = sampler_keep.augment_batch(enriched, random.Random(7))
    same_decs = [
        r for r in aug_keep[1:] if r.provenance.get("background_method") == "whole_protein_disjoint"
    ]
    unif_decs = [
        r for r in aug_keep[1:] if r.provenance.get("background_method") != "whole_protein_disjoint"
    ]
    assert len(same_decs) == 1 and same_decs[0].context.source_expression == 250.0
    assert len(unif_decs) == 2
    for ud in unif_decs:
        assert ud.context.source_expression in (250.0, 12.5)
        if ud.provenance["source_protein"] == "ENSP_DPM1":
            assert ud.context.source_expression == 12.5

    sampler_drop = OnTheFlyElutionDecoySampler(
        proteins_by_id=prots,
        k_uniform=2,
        k_same_protein=1,
        apply_to_all_elution_positives=True,
        source_expression_index=idx,
        matched_expression_dropout_p=1.0,
    )
    aug_drop = sampler_drop.augment_batch(enriched, random.Random(7))
    assert all(r.context.source_expression is None for r in aug_drop)
    assert sampler_drop.counts["matched_expression_dropout"] == 1

    # 4. PrestoV8 ctx_encoder uses source_expression cleanly (zero shift at None, non-zero grad)
    torch.manual_seed(0)
    model = PrestoV8(PrestoV8Config(d_model=64, n_layers=1, n_heads=4, d_ff=128))
    out_none = model.forward_batch([pos], compute_receptors=False)
    out_high = model.forward_batch(enriched, compute_receptors=False)
    diff = float((out_high["row_log_n_surface"] - out_none["row_log_n_surface"]).abs().max().item())
    assert diff > 0.0
    out_high["row_log_n_surface"].sum().backward()
    expr_grad = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if "ctx_encoder" in n and p.grad is not None
    )
    assert expr_grad > 0.0


def test_columnar_arrow_store_fast_to_dict_parity_and_embargo_cache(tmp_path: Path) -> None:
    """Verify byte-for-byte fast Observation.to_dict parity, native Arrow store, and embargo."""
    from dataclasses import asdict
    import json

    import pyarrow as pa

    from presto.data.arrow_pool import (
        _ColumnarArrowRowStore,
        build_elut_i_diversity_samplers,
    )
    from presto.data.assay_measurement import AssayMethod
    from presto.data.corpus_loader import _build_columnar_arrow_pool
    from presto.data.embargo import ProtectedIdentityIndex
    from presto.data.modular import (
        Component,
        ContextAssertion,
        Exposure,
        OrdinalValue,
        QuantitativeDomain,
        SourceJunction,
    )
    from presto.data.modular_sources import read_observations_parquet

    # 1. Byte-for-byte parity between fast Observation.to_dict() and legacy dataclasses.asdict()
    m1 = _mhc("I", "HLA-A*02:01")
    rich_obs = Observation(
        observation_id="rich_1",
        source="test_src",
        endpoint="elution_quantity:dia_peak_area",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=5.2,
        unit="log10_intensity",
        qualifier="=",
        split="train",
        group_id="grp_1",
        context=Context(
            species={"apc": "human"},
            components={"ERAP1": Component("lost", activity=0.0, unit="tpm", evidence={"k": "v"})},
            source_n="AAA",
            source_c="GGG",
            n_terminus=False,
            c_terminus=True,
            candidate_junctions=(SourceJunction(source_n="AAA", source_c="GGG", weight=1.0),),
            delivery="endogenous",
            cytokines={"IFNG": Exposure("present", dose=10.0, unit="ng/ml", duration_hours=24.0)},
            interventions={"knockout:ERAP1": ContextAssertion("present")},
            ordinal_values={"signal": OrdinalValue("high", "3pt")},
            ms_assay={"acquisition_scheme": "dia", "labeling_chemistry": "label_free"},
            source_expression=42.5,
            source_expression_unit="tpm",
        ),
        quantity_contract=QuantitativeDomain(
            quantity="ms_dia_intensity_log10",
            unit="log10_intensity",
            transform="identity",
            normalization="within_run:r1",
            reference="ds1",
        ),
        assay_method=AssayMethod("purified", "competitive", "fluorescence", "database_curated"),
        provenance={
            "study_id": "s1",
            "measurement_lineage": {"namespace": "t", "measurement_id": "1"},
        },
    )
    legacy = asdict(rich_obs)
    if rich_obs.tcell_track is None:
        del legacy["tcell_track"]
    if rich_obs.tcell_intensity is None:
        del legacy["tcell_intensity"]
    for cand in legacy["mhc"]:
        if cand.get("grooves_on_same_chain") is None:
            cand.pop("grooves_on_same_chain", None)
    for k in ("source_localization", "in_vivo_exposure", "culture_protocol", "apc_context"):
        legacy["context"].pop(k, None)
    assert json.dumps(rich_obs.to_dict(), sort_keys=True) == json.dumps(legacy, sort_keys=True)

    # Round-trip through fast compact-catalog write_observations_parquet
    pq_out = tmp_path / "rich_rt.parquet"
    write_observations_parquet(pq_out, [rich_obs, rich_obs])
    rt = read_observations_parquet(pq_out)
    assert len(rt) == 2
    assert rt[0].to_dict() == rich_obs.to_dict()

    # 2. ProtectedIdentityIndex + native columnar Arrow pool
    prot = ProtectedIdentityIndex({"SIINFEKL"})
    assert prot.reason("SIINFEKL") == "exact"
    assert prot.reason("SIINFEKL") == "exact"  # cached hit
    assert prot.reason("SIINFEKM") == "hamming1"
    assert prot.reason("GILGFVFTL") is None

    tbl = pa.table(
        {
            "observation_id": ["o1", "o2"],
            "modality": ["class1_elution_ms", "class1_elution_ms"],
            "endpoint": ["elution_observation", "elution_observation"],
            "peptide": ["GILGFVFTL", "NLVPMVATV"],
            "mhc_ids": pa.array([[10], [20]], type=pa.list_(pa.int32())),
            "mhc_class": ["I", "I"],
            "value": pa.array([1.0, 1.0], type=pa.float64()),
            "qualifier": ["=", "="],
            "unit": ["binary", "binary"],
            "split": ["train", "train"],
            "study_id": ["st1", "st1"],
            "source_n": ["AAA", "GGG"],
            "source_c": ["TTT", "SSS"],
            "n_terminus": [False, True],
            "c_terminus": [False, False],
        }
    )
    pool = _build_columnar_arrow_pool(
        tbl,
        mhc_objs=(m1, m1),
        mhc_id_to_slot={10: 0, 20: 1},
        total_in_shard=2,
        stream_name="class1_elution_ms",
    )
    assert pool.stats["storage_format"] == "native_columnar_arrow"
    assert isinstance(pool._row_store, _ColumnarArrowRowStore)
    rows = pool.materialize_indices([0, 1])
    assert [r.peptide for r in rows] == ["GILGFVFTL", "NLVPMVATV"]
    assert rows[0].context.source_n == "AAA" and rows[1].context.n_terminus is True
    pos_keys = pool.extract_positive_pair_keys(frozenset(("elution_observation",)))
    assert len(pos_keys) == 2
    mono_s, _ = build_elut_i_diversity_samplers(pool, power=0.70, cyclic=True, seed=1)
    assert len(mono_s.sample(random.Random(1), 2)) == 2
