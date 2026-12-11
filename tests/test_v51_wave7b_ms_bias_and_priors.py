"""Wave 7B tests: MS_Obs = Pres + MS_Bias, 4-enzyme bulk proteomics, class2_register_temp,
microbatched processing_bulk_decorr parity, warm-start migrations, and MS-bias audit."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.bulk_proteomics_ingestion import (
    CANONICAL_BULK_ENZYMES,
    build_bulk_proteomics_4enzyme_shard,
    in_silico_digest,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.data.modular_sources import (
    compute_joint_class_stratum_weights,
    discover_corpus_sources,
)
from presto.models.defaults import default_model_config
from presto.models.presto import Presto as ModularPresto
from presto.models.presto import PrestoConfig
from presto.training.famo import FAMOBalancer, endpoint_family
from presto.training.isolated_assay_eval import compute_ms_bias_audit
from presto.training.modular import (
    TargetScale,
    initialize_from_checkpoint,
    save_checkpoint,
    train_step,
)
from presto.training.modular_controls import elution_listwise_loss

_A2_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
_A2_G2 = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT"
)
_DR1_G1 = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_DR1_G2 = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRR"
)


def _mini_wave7b_config(**overrides) -> PrestoConfig:
    d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        endpoints=[
            "ic50",
            "half_life",
            "elution_observation",
            "untyped_mhc_ms_observation",
            "bulk_observation",
            "tcell_response",
        ],
        assay_tracks=[
            {
                "endpoint": "ic50",
                "preparation": "purified",
                "mechanism": "competitive",
                "detector": "fluorescence",
            }
        ],
        tcell_tracks=[
            {
                "family": "pmhc_multimer",
                "response": "qualitative_binding",
                "method": "multimer_tetramer",
            },
            {
                "family": "soluble_factor_release",
                "response": "ifng_release",
                "method": "elispot",
            },
        ],
        components=["B2M", "TAP1", "TAP2", "ERAP1", "ERAP2", "TAPBP", "TAPBPL", "CIITA", "HLA-DOA"],
        component_activity_units={
            g: "log1p_tpm"
            for g in (
                "B2M",
                "TAP1",
                "TAP2",
                "ERAP1",
                "ERAP2",
                "TAPBP",
                "TAPBPL",
                "CIITA",
                "HLA-DOA",
            )
        },
        cell_types=["pbmc_leukocyte", "monoallelic_host"],
        cytokines=["IFNG"],
        interventions=["knockout:TAP1", "knockout:ERAP1"],
        enzymes=list(CANONICAL_BULK_ENZYMES),
        bulk_digest_boundary_only=True,
        bulk_digest_missed_cleavage=True,
        elution_ms_gate_max_scale=1.5,
        elution_proc_gate_max_scale=0.65,
        elution_stability_positive=True,
        monotonic_discrete_apm_gate=True,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        exogenous_loading_bypass=True,
        composable_processing_pathways=True,
        source_context_abundance=True,
        tcell_bio_context=True,
        imgt_pocket_slot_scheme="mhcseqs_union58",
        class2_register_temp=1.0,
    )
    d.update(overrides)
    return PrestoConfig.from_dict(d)


def _mhc_i() -> MHCInput:
    return MHCInput(
        groove1=_A2_G1, groove2=_A2_G2, mhc_class="I", species1="human", species2="human"
    )


def _mhc_ii() -> MHCInput:
    return MHCInput(
        groove1=_DR1_G1, groove2=_DR1_G2, mhc_class="II", species1="human", species2="human"
    )


def _scales() -> dict[str, TargetScale]:
    return {
        "ic50": TargetScale(mean=2.5, scale=1.4, exact_count=10),
        "half_life": TargetScale(mean=1.5, scale=0.8, exact_count=10),
    }


def _obs(**kwargs) -> Observation:
    kwargs.setdefault("source", "test_w7b")
    if kwargs.get("split") == "val":
        kwargs["split"] = "validation"
    ep = kwargs.get("endpoint", "")
    if kwargs.get("value") is not None and "unit" not in kwargs:
        if ep in (
            "elution_observation",
            "bulk_observation",
            "untyped_mhc_ms_observation",
            "tcell_response",
        ):
            kwargs["unit"] = "binary"
            kwargs["value"] = int(round(float(kwargs["value"])))
        elif ep == "ic50":
            kwargs["unit"] = "nM"
    return Observation(**kwargs)


def test_in_silico_digest_and_4enzyme_bulk_ingestion(tmp_path: Path):
    # Proline-blocking check for Trypsin (KP/RP not cleaved)
    seq = "MAAAAAKPVVVVKCCCCCRDDDDDEEEEFFGGGG"
    tryp = [p for _, _, p in in_silico_digest(seq, "trypsin", min_len=6, max_len=30, max_missed=0)]
    assert "MAAAAAKPVVVVK" in tryp
    assert "CCCCCR" in tryp
    lysc = [p for _, _, p in in_silico_digest(seq, "lysc", min_len=6, max_len=30, max_missed=0)]
    assert "MAAAAAKPVVVVK" in lysc
    gluc = [p for _, _, p in in_silico_digest(seq, "gluc", min_len=5, max_len=30, max_missed=0)]
    assert any(p.endswith("D") or p.endswith("E") for p in gluc)

    # Synthetic Hitlist bundle with 4 enzymes + 1 embargoed peptide
    prot_seq = (
        "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILK"
        "KKGHHEAEIKPLAQSHATKHKIPVKYLEFISECIIQVLQSKHPGDFGADAQGAMNKALELFRKDMASNYKELGFQG"
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pq.write_table(
        pa.table(
            {
                "protein_id": ["ENSP00001"],
                "sequence": [prot_seq],
                "species": ["human"],
                "proteome_id": ["Homo sapiens"],
            }
        ),
        bundle / "host_protein_sequences.parquet",
    )
    pq.write_table(
        pa.table(
            {"gene_name": ["MYG"], "protein_id": ["ENSP00001"], "protein_name": ["Myoglobin"]}
        ),
        bundle / "peptide_mappings.parquet",
    )
    # Build 2 detected peptides per enzyme (1 clean, 1 embargoed on trypsin)
    embargo_pep = "VEADIPGHGQEVLIR"
    rows_bp = [
        ("Trypsin/P", "MGLSDGEWQLVLNVWGK", "MYG", "bekker_jensen_2017"),
        ("Trypsin/P", embargo_pep, "MYG", "bekker_jensen_2017"),
        ("LysC", "HGATVLTALGGILK", "MYG", "bekker_jensen_2017"),
        ("Chymotrypsin", "LFKGHPETLEKF", "MYG", "bekker_jensen_2017"),
        ("GluC", "DKFKHLKSE", "MYG", "bekker_jensen_2017"),
    ]
    pq.write_table(
        pa.table(
            {
                "granularity": ["peptide"] * len(rows_bp),
                "source": ["bekker_jensen_2017"] * len(rows_bp),
                "study_label": [r[3] for r in rows_bp],
                "gene_symbol": [r[2] for r in rows_bp],
                "peptide": [r[1] for r in rows_bp],
                "digestion_enzyme": [r[0] for r in rows_bp],
                "modifications": [""] * len(rows_bp),
            }
        ),
        bundle / "bulk_proteomics.parquet",
    )
    emb_dir = tmp_path / "embargo"
    emb_dir.mkdir()
    emb_obs = _obs(
        observation_id="val_emb_1",
        endpoint="elution_observation",
        peptide=embargo_pep,
        mhc=(_mhc_i(),),
        split="val",
        value=1.0,
    )
    pq.write_table(
        pa.table(
            {
                "row_json": [json.dumps(emb_obs.to_dict())],
                "split": ["val"],
                "endpoint": ["elution_observation"],
                "mhc_class": ["I"],
            }
        ),
        emb_dir / "apc-validation.parquet",
    )

    out_pq = tmp_path / "bulk_proteomics_4enzyme_v1.parquet"
    receipt = build_bulk_proteomics_4enzyme_shard(
        bundle,
        out_pq,
        embargo_dir=emb_dir,
        max_pos_per_enzyme=10,
        seed=7,
    )
    assert receipt["dropped_embargo"] >= 1
    assert receipt["n_rows"] >= 4
    tbl = pq.read_table(out_pq)
    obs_loaded = [Observation.from_dict(json.loads(s)) for s in tbl["row_json"].to_pylist()]
    assert all(o.endpoint == "bulk_observation" for o in obs_loaded)
    assert all(o.peptide != embargo_pep for o in obs_loaded)
    assert all(o.context.ms_assay.get("alkylation_state") == "alkylated" for o in obs_loaded)
    enzymes_seen = {o.context.enzyme for o in obs_loaded}
    assert enzymes_seen <= set(CANONICAL_BULK_ENZYMES)
    assert len(enzymes_seen) >= 3

    # Verify corpus discovery + stratum weights + FAMO mapping
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "bulk_proteomics_4enzyme_v1.parquet").write_bytes(out_pq.read_bytes())
    sources, _ = discover_corpus_sources(
        corpus_dir, classes=("I", "II"), include_bulk_proteomics=True
    )
    assert any(s["source"] == "hitlist2109_bulk_4enzyme" for s in sources)
    # Verify ObservationIndex admits every row cleanly (measurement_lineage + group_id)
    from presto.data.modular_sources import MANIFEST_VERSION, ObservationIndex

    m_path = tmp_path / "bulk_manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "schema": MANIFEST_VERSION,
                "sources": sources,
                "model": _mini_wave7b_config().to_dict(),
                "training": {"max_steps": 1, "batch_size": 4, "learning_rate": 1e-4, "seed": 1},
            }
        ),
        encoding="utf-8",
    )
    bulk_idx = ObservationIndex(m_path)
    assert len(bulk_idx) == receipt["n_rows"]
    strata = Counter(
        {
            ("elution_observation", "I"): 1000,
            ("elution_observation", "II"): 500,
            ("ic50", "I"): 200,
            ("bulk_observation", "none"): 160000,
            ("untyped_mhc_ms_observation", "none"): 50000,
        }
    )
    sw = compute_joint_class_stratum_weights(
        strata, classes=("I", "II"), untyped_mhc_budget=0.04, bulk_budget=0.05
    )
    w_map = {tuple(item["values"]): item["weight"] for item in sw}
    assert w_map[("bulk_observation", "none")] == pytest.approx(0.05, abs=1e-3)
    assert w_map[("untyped_mhc_ms_observation", "none")] == pytest.approx(0.038, abs=5e-3)
    assert endpoint_family("bulk_observation") == "ms_detect"
    assert endpoint_family("untyped_mhc_ms_observation") == "ms_detect"


def test_elution_listwise_target_ms_observation_grads():
    torch.manual_seed(0)
    model = ModularPresto(_mini_wave7b_config())
    # Give elution_ms_gate_scale non-trivial sensitivity and verify gradient routing
    mhc = _mhc_i()
    bag_rows = [
        _obs(
            observation_id="lw_pos",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(mhc,),
            split="train",
            value=1.0,
        ),
        _obs(
            observation_id="lw_neg1",
            endpoint="elution_observation",
            peptide="ACDEFGHIK",
            mhc=(mhc,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "lw_pos", "is_otf_decoy": True},
        ),
        _obs(
            observation_id="lw_neg2",
            endpoint="elution_observation",
            peptide="CCLMNPQRS",
            mhc=(mhc,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "lw_pos", "is_otf_decoy": True},
        ),
    ]

    # Target = presentation: ms_score receives ZERO gradient
    model.zero_grad()
    outs_p = model(bag_rows)
    loss_p, bags_p = elution_listwise_loss(bag_rows, outs_p, target="presentation")
    assert loss_p is not None and bags_p == 1
    loss_p.backward()
    ms_grad_pres = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if n.startswith("ms_score.") and p.grad is not None
    )
    assert ms_grad_pres == 0.0

    # Target = ms_observation: ms_score receives NON-ZERO gradient
    model.zero_grad()
    outs_m = model(bag_rows)
    loss_m, bags_m = elution_listwise_loss(bag_rows, outs_m, target="ms_observation")
    assert loss_m is not None and bags_m == 1
    loss_m.backward()
    ms_grad_obs = sum(
        float(p.grad.abs().sum().item())
        for n, p in model.named_parameters()
        if n.startswith("ms_score.") and p.grad is not None
    )
    assert ms_grad_obs > 0.0


def test_class2_register_temp_sharpens_entropy_and_preserves_parity():
    torch.manual_seed(11)
    cfg_t1 = _mini_wave7b_config(class2_register_temp=1.0)
    cfg_sharp = _mini_wave7b_config(class2_register_temp=0.40)
    m_t1 = ModularPresto(cfg_t1).eval()
    m_sharp = ModularPresto(cfg_sharp).eval()
    m_sharp.load_state_dict(m_t1.state_dict())

    row_i = _obs(
        observation_id="c1_elut",
        endpoint="elution_observation",
        peptide="NLVPMVATV",
        mhc=(_mhc_i(),),
        split="val",
        value=1.0,
    )
    row_ii_ic50 = _obs(
        observation_id="c2_ic50",
        endpoint="ic50",
        peptide="PKYVKQNTLKLATGR",
        mhc=(_mhc_ii(),),
        split="val",
        value=120.0,
    )
    row_ii_elut = _obs(
        observation_id="c2_elut",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLATGR",
        mhc=(_mhc_ii(),),
        split="val",
        value=1.0,
    )

    with torch.no_grad():
        o1_t1, o2_ic50_t1, o2_elut_t1 = m_t1([row_i, row_ii_ic50, row_ii_elut])
        o1_sh, o2_ic50_sh, o2_elut_sh = m_sharp([row_i, row_ii_ic50, row_ii_elut])

    # Class I is bit-for-bit invariant to class2_register_temp
    assert abs(float(o1_t1.value) - float(o1_sh.value)) < 1e-6

    # Class II register entropy strictly decreases when class2_register_temp < 1.0
    ent_t1 = float(o2_ic50_t1.diagnostics["candidates"][0]["registers"][0]["entropy"])
    ent_sh = float(o2_ic50_sh.diagnostics["candidates"][0]["registers"][0]["entropy"])
    assert ent_sh < ent_t1

    # Exact parity between fast vectorized path and scalar fallback on mixed batch
    with torch.no_grad():
        m_sharp._fast_train_diagnostics = True
        fast_outs = m_sharp([row_i, row_ii_elut])
        m_sharp._fast_train_diagnostics = False
        full_outs = m_sharp([row_i, row_ii_elut])
    for fo, so in zip(fast_outs, full_outs, strict=True):
        assert abs(float(fo.value) - float(so.value)) < 1e-4
        assert (
            abs(
                float(fo.components["elution_presentation"])
                - float(so.components["elution_presentation"])
            )
            < 1e-4
        )


def test_wave7b_warmstart_migration_and_microbatch_decorr_parity(tmp_path: Path):
    torch.manual_seed(23)
    # Build a v4.9-parent-like checkpoint (no bulk_observation, monotonic_discrete_apm_gate=True)
    parent_cfg = _mini_wave7b_config(
        endpoints=[
            "ic50",
            "half_life",
            "elution_observation",
            "untyped_mhc_ms_observation",
            "tcell_response",
        ],
        enzymes=[],
        bulk_digest_boundary_only=False,
        bulk_digest_missed_cleavage=False,
        monotonic_discrete_apm_gate=True,
        class2_register_temp=1.0,
    )
    parent = ModularPresto(parent_cfg)
    ckpt = tmp_path / "parent.pt"
    save_checkpoint(ckpt, parent, _scales())

    # W7B1: adds bulk_observation + BoundaryDigestHead AND drops monotonic_discrete_apm_gate
    w7b1_cfg = _mini_wave7b_config(monotonic_discrete_apm_gate=False, class2_register_temp=1.0)
    w7b1 = ModularPresto(w7b1_cfg)
    with pytest.raises(ValueError, match="monotonic_discrete_apm_gate"):
        initialize_from_checkpoint(w7b1, ckpt, allow_interaction_expansion=False)
    initialize_from_checkpoint(w7b1, ckpt, allow_interaction_expansion=True)
    assert not hasattr(w7b1.apm_state, "discrete_mono_raw")

    # W7B2: adds bulk_observation + class2_register_temp=0.55 + keeps monotonic_discrete_apm_gate
    w7b2_cfg = _mini_wave7b_config(monotonic_discrete_apm_gate=True, class2_register_temp=0.55)
    w7b2_a = ModularPresto(w7b2_cfg)
    initialize_from_checkpoint(w7b2_a, ckpt, allow_interaction_expansion=True)
    w7b2_b = copy.deepcopy(w7b2_a)

    # Verify microbatch vs full-batch parity with processing_bulk_decorr + InfoNCE(ms_observation)
    mhc_i, mhc_ii = _mhc_i(), _mhc_ii()
    batch = [
        _obs(
            observation_id="e_pos",
            endpoint="elution_observation",
            peptide="NLVPMVATV",
            mhc=(mhc_i,),
            split="train",
            value=1.0,
        ),
        _obs(
            observation_id="e_neg1",
            endpoint="elution_observation",
            peptide="ACDEFGHIK",
            mhc=(mhc_i,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "e_pos", "is_otf_decoy": True},
        ),
        _obs(
            observation_id="e_neg2",
            endpoint="elution_observation",
            peptide="CCLMNPQRS",
            mhc=(mhc_i,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "e_pos", "is_otf_decoy": True},
        ),
        _obs(
            observation_id="e2_pos",
            endpoint="elution_observation",
            peptide="PKYVKQNTLKLAT",
            mhc=(mhc_ii,),
            split="train",
            value=1.0,
        ),
        _obs(
            observation_id="e2_neg1",
            endpoint="elution_observation",
            peptide="GGGGGGGGGGGGG",
            mhc=(mhc_ii,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "e2_pos", "is_otf_decoy": True},
        ),
        _obs(
            observation_id="e2_neg2",
            endpoint="elution_observation",
            peptide="AAAAAAAAAAAAA",
            mhc=(mhc_ii,),
            split="train",
            value=0.0,
            provenance={"parent_observation_id": "e2_pos", "is_otf_decoy": True},
        ),
        _obs(
            observation_id="ic50_1",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(mhc_i,),
            split="train",
            value=50.0,
        ),
        _obs(
            observation_id="untyped_1",
            endpoint="untyped_mhc_ms_observation",
            peptide="SIINFEKL",
            split="train",
            value=1.0,
            provenance={"processing_mhc_class": "I"},
        ),
    ]
    for bi, (pep, enz, val) in enumerate(
        [
            ("MGLSDGEWQLVLK", "trypsin", 1.0),
            ("HGATVLTALGGIK", "lysc", 0.0),
            ("LFKGHPETLEKF", "chymotrypsin", 1.0),
            ("DKFKHLKSE", "gluc", 0.0),
            ("ACDEFGHCK", "trypsin", 1.0),
        ]
    ):
        batch.append(
            _obs(
                observation_id=f"bulk_{bi}",
                endpoint="bulk_observation",
                peptide=pep,
                context=Context(
                    enzyme=enz,
                    source_n="AAA",
                    source_c="GGG",
                    ms_assay={"alkylation_state": "alkylated"},
                ),
                split="train",
                value=val,
            )
        )

    for m_sub in (w7b2_a, w7b2_b):
        for mod in m_sub.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
    opt_a = torch.optim.SGD(w7b2_a.parameters(), lr=1e-2)
    opt_b = torch.optim.SGD(w7b2_b.parameters(), lr=1e-2)
    famo_a = FAMOBalancer()
    famo_b = FAMOBalancer()

    res_full = train_step(
        w7b2_a,
        opt_a,
        batch,
        _scales(),
        normalization="famo",
        famo_balancer=famo_a,
        elution_listwise_weight=0.08,
        elution_listwise_target="ms_observation",
        processing_bulk_decorr_weight=0.08,
        micro_batch_max_rows=None,
    )
    res_mb = train_step(
        w7b2_b,
        opt_b,
        batch,
        _scales(),
        normalization="famo",
        famo_balancer=famo_b,
        elution_listwise_weight=0.08,
        elution_listwise_target="ms_observation",
        processing_bulk_decorr_weight=0.08,
        micro_batch_max_rows=4,
    )
    assert res_mb["loss_parts"]["micro_batches"] >= 2
    assert "processing_bulk_decorr" in res_full["loss_parts"]
    assert "processing_bulk_decorr" in res_mb["loss_parts"]
    assert abs(float(res_full["loss"]) - float(res_mb["loss"])) < 1e-4
    max_param_diff = max(
        float((pa_p - pb_p).abs().max().item())
        for pa_p, pb_p in zip(w7b2_a.parameters(), w7b2_b.parameters(), strict=True)
    )
    assert max_param_diff < 1e-4


def test_compute_ms_bias_audit_reports_all_four_probes():
    torch.manual_seed(31)
    model = ModularPresto(_mini_wave7b_config()).eval()
    mhc_i = _mhc_i()
    elut_rows = [
        _obs(
            observation_id=f"ae_{i}",
            endpoint="elution_observation",
            peptide=pep,
            mhc=(mhc_i,),
            split="val",
            value=val,
        )
        for i, (pep, val) in enumerate(
            [
                ("NLVPMVATV", 1.0),
                ("GILGFVFTL", 1.0),
                ("CLGGLLTMV", 0.0),
                ("CLLWSFQTSA", 1.0),
                ("ACDEFGHIK", 0.0),
                ("KLMNPQRST", 0.0),
            ]
        )
    ]
    tc_rows = [
        _obs(
            observation_id=f"tc_{i}",
            endpoint="tcell_response",
            peptide=pep,
            mhc=(mhc_i,),
            split="val",
            value=val,
        )
        for i, (pep, val) in enumerate(
            [
                ("NLVPMVATV", 1.0),
                ("CLGGLLTMV", 1.0),
                ("CLLWSFQTSA", 0.0),
                ("ACDEFGHIK", 0.0),
                ("CDEFGHIKL", 1.0),
                ("CEFGHIJKL".replace("J", "M"), 0.0),
                ("CFGHIKLMN", 1.0),
            ]
        )
    ]
    aff_rows = [
        _obs(
            observation_id=f"af_{i}",
            endpoint="ic50",
            peptide=pep,
            mhc=(mhc_i,),
            split="val",
            value=val,
        )
        for i, (pep, val) in enumerate(
            [
                ("NLVPMVATV", 25.0),
                ("GILGFVFTL", 80.0),
                ("ACDEFGHIK", 20000.0),
                ("KLMNPQRST", 35000.0),
            ]
        )
    ]
    audit = compute_ms_bias_audit(
        model, elution_rows=elut_rows, tcell_rows=tc_rows, aff_rows=aff_rows
    )
    assert set(audit.keys()) == {
        "elution",
        "alkylation_probe",
        "tcell_non_ms",
        "purified_binding_independence",
    }
    assert audit["elution"]["ms_minus_pres_std"] >= 0.0
    assert audit["elution"]["delta_cys_ms_response"] is not None
    assert audit["alkylation_probe"]["alkylation_cys_rescue"] is not None
    assert audit["tcell_non_ms"]["pres_auroc"] is not None
    assert audit["purified_binding_independence"]["ms_response_auroc_ic50_500nm"] is not None


def test_flank_resolver_and_tcell_flank_delivery_gating(tmp_path: Path):
    from presto.data.flank_enrichment import FlankResolver

    # 1. FlankResolver: peptide_mappings + host proteome 7-mer fallback + endpoint eligibility
    bdir = tmp_path / "hitlist_b"
    bdir.mkdir()
    prot_seq = "MGLSDGEWQLVLNVWGKVEADIPGHGQEVLIRLFKGHPETLEKFDKFKHLKSEDEMKASEDLKKHGATVLTALGGILK"
    pq.write_table(
        pa.table(
            {
                "peptide": ["VEADIPGHGQEVLIR"],
                "proteome": ["Homo sapiens"],
                "n_flank": ["WQLVLNVWGK"],
                "c_flank": ["LFKGHPETLE"],
                "position": [17],
                "is_canonical_transcript": [True],
                "protein_id": ["ENSP0001"],
                "gene_name": ["MYG"],
            }
        ),
        bdir / "peptide_mappings.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "proteome_id": ["Homo sapiens"],
                "protein_id": ["ENSP0001"],
                "sequence": [prot_seq],
            }
        ),
        bdir / "host_protein_sequences.parquet",
    )
    fr = FlankResolver.from_hitlist_dir(bdir, enable_proteome_fallback=True)
    elut_row = _obs(
        observation_id="el_1",
        endpoint="elution_observation",
        peptide="VEADIPGHGQEVLIR",
        mhc=(_mhc_i(),),
        split="train",
        value=1,
    )
    tcell_row = _obs(
        observation_id="tc_1",
        endpoint="tcell_response",
        peptide="HGATVLTALGGILK",  # Resolved via 7-mer proteome fallback
        mhc=(_mhc_i(),),
        split="train",
        value=1,
    )
    ic50_row = _obs(
        observation_id="ic_1",
        endpoint="ic50",
        peptide="VEADIPGHGQEVLIR",
        mhc=(_mhc_i(),),
        split="train",
        value=50.0,
    )
    enriched, stats = fr.enrich_observations([elut_row, tcell_row, ic50_row])
    assert stats["enriched"] == 2 and stats["skipped"] == 1
    assert enriched[0].context.source_n == "WQLVLNVWGK"
    assert enriched[0].context.source_c == "LFKGHPETLE"
    assert enriched[1].context.source_n == "LKSEDEMKASEDLKK"
    assert enriched[1].context.c_terminus is True
    assert enriched[2].context.source_n is None  # synthetic binding untouched

    # 2. T-cell presentation supply preserves flanks for endogenous delivery & bypasses for peptide
    torch.manual_seed(42)
    model = ModularPresto(_mini_wave7b_config(tcell_bio_context=True)).eval()
    # Give elution_flank_cnn and tcell_staged_head non-zero weights so flank effect is observable
    with torch.no_grad():
        for p in model.elution_flank_cnn.parameters():
            p.normal_(0.0, 0.25)
        model.tcell_staged_head.elut_weight_raw["I"].fill_(1.0)

    from presto.data.tcell_assay import TCellTrack

    mhc_i = _mhc_i()
    el_track = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
    tc_endo_a = _obs(
        observation_id="tc_ea",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(mhc_i,),
        context=Context(delivery="endogenous", source_n="AAAAAAAAAA", source_c="AAAAAAAAAA"),
        tcell_track=el_track,
        split="validation",
        value=1,
    )
    tc_endo_b = _obs(
        observation_id="tc_eb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(mhc_i,),
        context=Context(delivery="endogenous", source_n="KKKKKKKKKK", source_c="DDDDDDDDDD"),
        tcell_track=el_track,
        split="validation",
        value=1,
    )
    tc_exo_a = _obs(
        observation_id="tc_xa",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(mhc_i,),
        context=Context(delivery="peptide", source_n="AAAAAAAAAA", source_c="AAAAAAAAAA"),
        tcell_track=el_track,
        split="validation",
        value=1,
    )
    tc_exo_b = _obs(
        observation_id="tc_xb",
        endpoint="tcell_response",
        peptide="NLVPMVATV",
        mhc=(mhc_i,),
        context=Context(delivery="peptide", source_n="KKKKKKKKKK", source_c="DDDDDDDDDD"),
        tcell_track=el_track,
        split="validation",
        value=1,
    )
    with torch.no_grad():
        model._fast_train_diagnostics = False
        outs_full = model([tc_endo_a, tc_endo_b, tc_exo_a, tc_exo_b])
        model._fast_train_diagnostics = True
        outs_fast = model([tc_endo_a, tc_endo_b, tc_exo_a, tc_exo_b])

    # Scalar vs vectorized parity
    for o_f, o_v in zip(outs_full, outs_fast, strict=True):
        assert abs(float(o_f.value) - float(o_v.value)) < 1e-4

    # Endogenous protein delivery responds to flanks; exogenous peptide bypasses flank cleavage!
    def _sup(out):
        return float(
            out.diagnostics["candidates"][0]["registers"][0]["tcell_terms"]["tcell_pmhc_supply"]
        )

    assert abs(_sup(outs_full[0]) - _sup(outs_full[1])) > 1e-3
    assert abs(_sup(outs_full[2]) - _sup(outs_full[3])) < 1e-5
