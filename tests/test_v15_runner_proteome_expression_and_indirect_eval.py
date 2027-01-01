"""Tests for standalone Hitlist v2 (v15) runner wiring, expression & #243/#278 eval."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from presto.data.embargo import ClassSeparatedProtectedIndex
from presto.data.hitlist_v2_loader import (
    HitlistV2LoadPolicy,
    load_hitlist_v2_expression_index,
    load_hitlist_v2_release,
)
from presto.data.indirect_assay_pairs import IndirectAssaySampler
from presto.data.modular import Context, MHCInput, Observation
from presto.data.source_expression_enrichment import SourceExpressionIndex
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.indirect_assay_objectives import (
    IndirectAssayObjectivesConfig,
    build_indirect_assay_val_bundle,
    compute_v8_indirect_assay_loss,
    evaluate_v8_indirect_assay_suite,
)
from presto.training.indirect_ms_intensity import (
    _ms_item_to_observation,
    _predict_mhc_items_intensity,
    build_indirect_ms_val_bundle,
    evaluate_v8_indirect_ms_suite,
)
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler

_A02_G1 = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
)
_A02_G2 = (
    "GSHSMRYFDTAMSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIYKAQAQTDRESLRNLRGYYNQSEA"
)
_HLAE_G1 = (
    "GSHSLKYFHTSVSRPGRGEPRFISVGYVDDTQFVRFDNDAASPRMVPRAPWMEQEGSEYWDRETRSARDTAQIFRVNLRTLRGYYNQSEA"
)
_HLAE_G2 = (
    "GSHTLQWMHGCELGPDRRFLRGYEQFAYDGKDYLTLNEDLRSWTAVDTAAQISEQKSNDASEAEHQRAYLEDTCVEWLHKYLEKGKETLL"
)
_B51_G1 = (
    "GSHSMRYFYTAMSRPGRGEPRFIAVGYVDDTQFVRFDSDAASPRTEPRAPWIEQEGPEYWDRNTQIFKTNTQTYRENLRIALRYYNQSEA"
)
_B51_G2 = (
    "GSHTWQTMYGCDVGPDGRLLRGHNQYAYDGKDYIALNEDLSSWTAADTAAQITQRKWEAAREAEQLRAYLEGLCVEWLRRYLENGKETLQ"
)


def _tiny_v8() -> PrestoV8:
    cfg = PrestoV8Config.from_flat(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        groove_grid_mode="binding_groove",
        dedicated_ms_encoder=True,
    )
    return PrestoV8(cfg)


def _write_synthetic_v2_release(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    # 1. mhc.parquet
    pq.write_table(
        pa.table(
            {
                "mhc_id": pa.array([1, 2, 3], type=pa.int32()),
                "canonical_allele": ["HLA-A*02:01", "HLA-B*51:01", "HLA-E*01:01"],
                "mhc_class": ["I", "I", "I"],
                "gene": ["HLA-A", "HLA-B", "HLA-E"],
                "species": ["Homo sapiens", "Homo sapiens", "Homo sapiens"],
                "species_category": ["human", "human", "human"],
                "is_mutant": [False, False, False],
                "groove1": [_A02_G1, _B51_G1, _HLAE_G1],
                "groove2": [_A02_G2, _B51_G2, _HLAE_G2],
                "stalk1": ["", "", ""],
                "stalk2": ["", "", ""],
            }
        ),
        root / "mhc.parquet",
    )

    # 2. proteins.parquet (Hitlist v2 schema: species + is_default_background, NO proteome_id)
    human_prots = [
        "MAAAAACDEFGHIKLMNPQRSTVWYAAALLLLLVVKKAACDEFGHIKLMNPQRSTVWY",
        "MGGGGGGKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYVVVVVLLLLLAAAAAPPP",
        "MSSSSSSTVWYACDEFGHIKLMNPQRSTVWYKKKKKDDDDDEEEEEFFFFFWWWWWW",
    ]
    mouse_prots = [
        "MMMMMMMYYYYYWWWWWWFFFFFDDDDDEEEEEKKKKKRRRRRHHHHHNNNNNQQQQ",
    ]
    viral_prot = "MVLRALPRLTEINSEQENCEACDEFGHIKLMNPQRSTVWYAAALLLLLVVVVV"
    pq.write_table(
        pa.table(
            {
                "protein_id": pa.array([101, 102, 103, 201, 301], type=pa.int32()),
                "species": [
                    "Homo sapiens",
                    "Homo sapiens",
                    "Homo sapiens",
                    "Mus musculus",
                    "Human betaherpesvirus 5",
                ],
                "sequence": human_prots + mouse_prots + [viral_prot],
                "gene_name": ["TP53", "EGFR", "ACTB", "Trp53", "UL40"],
                "gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSMUSG1", "VIR1"],
                "is_default_background": [True, True, True, True, False],
            }
        ),
        root / "proteins.parquet",
    )

    # 3. expression.parquet keyed by expression_profile_id
    pq.write_table(
        pa.table(
            {
                "expression_profile_id": [
                    "GTEx:Whole Blood",
                    "GTEx:Whole Blood",
                    "GTEx:Whole Blood",
                    "HeLa",
                ],
                "modality": ["rna_gene", "rna_gene", "rna_gene", "rna_gene"],
                "gene_id": ["ENSG1", "ENSG2", "ENSG3", "ENSG1"],
                "gene_name": ["TP53", "EGFR", "ACTB", "TP53"],
                "tpm": [42.5, 11.0, 250.0, 88.0],
            }
        ),
        root / "expression.parquet",
    )

    # Generate 80 deterministic 9-mer peptides so ~20% (~16) land in IL-val bucket across modalities
    aas = "ACDEFGHKLMNPQRSTVWY"
    peps = ["".join(aas[(i * 7 + j * 3) % len(aas)] for j in range(9)) for i in range(80)]

    # 4. peptide_mappings.parquet
    pq.write_table(
        pa.table(
            {
                "peptide": peps,
                "protein_id": pa.array(
                    [101 if i % 2 == 0 else 102 for i in range(80)], type=pa.int32()
                ),
                "start_pos": pa.array([5] * 80, type=pa.int32()),
                "n_flank": ["ACDEF"] * 80,
                "c_flank": ["GHKLM"] * 80,
                "n_terminus": [False] * 80,
                "c_terminus": [False] * 80,
                "is_primary": [True] * 80,
            }
        ),
        root / "peptide_mappings.parquet",
    )

    # 5. samples.parquet covering train + validation + sealed test
    # sample_ids:
    #   1: train MS elution (GTEx:Whole Blood)
    #   2: validation MS elution (unseen study, monoallelic, arbitrary_intensity)
    #   3: validation ERAP1 shRNA arm A (for contrasts)
    #   4: validation ERAP1 control arm B (for contrasts)
    #   5: train processing c20S
    #   6: train processing i20S
    #   7: train yeast HLA-A*02:01
    #   8: train yeast HLA-B*51:01
    #   9: train NK NKG2A/CD94 on HLA-E
    #  10: train NK NKG2C/CD94 on HLA-E
    #  11: train pmhc_assays (includes deferred capture/stabilization endpoints)
    #  12: sealed TEST sample (must never be touched!)
    s_ids = list(range(1, 13))
    pq.write_table(
        pa.table(
            {
                "sample_id": pa.array(s_ids, type=pa.int32()),
                "study_id": [
                    "st_ms_tr",
                    "st_ms_val",
                    "st_erap_val",
                    "st_erap_val",
                    "st_proc",
                    "st_proc",
                    "st_yeast",
                    "st_yeast",
                    "st_nk",
                    "st_nk",
                    "st_cap",
                    "st_test_sealed",
                ],
                "dataset_id": [
                    "ds_ms_tr",
                    "ds_ms_val",
                    "ds_erap_val",
                    "ds_erap_val",
                    "ds_proc",
                    "ds_proc",
                    "ds_yeast",
                    "ds_yeast",
                    "ds_nk",
                    "ds_nk",
                    "ds_cap",
                    "ds_test_sealed",
                ],
                "split": [
                    "train",
                    "validation",
                    "validation",
                    "validation",
                    "train",
                    "train",
                    "train",
                    "train",
                    "train",
                    "train",
                    "train",
                    "test",
                ],
                "unseen_study_val": [
                    False,
                    True,
                    True,
                    True,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                ],
                "cell_line_name": [
                    "B cell",
                    "C1R",
                    "HeLa",
                    "HeLa",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "C1R",
                ],
                "expression_profile_id": [
                    "GTEx:Whole Blood",
                    "HeLa",
                    "HeLa",
                    "HeLa",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "mhc_ids": pa.array(
                    [[1], [1], [2], [2], [], [], [1], [2], [3], [3], [1], [1]],
                    type=pa.list_(pa.int32()),
                ),
                "mhc_class": ["I", "I", "I", "I", "", "", "I", "I", "I", "I", "I", "I"],
                "is_monoallelic": [
                    True,
                    True,
                    True,
                    True,
                    False,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                ],
                "species_apc": ["Homo sapiens"] * 12,
                "species_mhc": ["Homo sapiens"] * 12,
                "digestion_enzyme": [
                    "",
                    "",
                    "",
                    "",
                    "c20s",
                    "i20s",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "active_machinery": [
                    "",
                    "",
                    "",
                    "",
                    "c20s",
                    "i20s",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "perturbation_target": [
                    "",
                    "",
                    "ERAP1",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "perturbation_mode": [
                    "",
                    "",
                    "knockdown",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                "ms_acquisition_scheme": ["dda"] * 12,
                "ms_alkylation_state": ["alkylated"] * 12,
            }
        ),
        root / "samples.parquet",
    )

    # 6. mhc_ms_peptides.parquet (train + validation + sealed test)
    ms_rows_sid = [1] * 8 + [2] * 12 + [12] * 3
    ms_rows_pep = peps[:8] + peps[8:20] + peps[37:40]
    n_ms = len(ms_rows_sid)
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(1, n_ms + 1)), type=pa.int64()),
                "sample_id": pa.array(ms_rows_sid, type=pa.int32()),
                "peptide": ms_rows_pep,
                "peptide_proforma": ms_rows_pep,
                "mhc_ids": pa.array([[1]] * n_ms, type=pa.list_(pa.int32())),
                "is_primary_precursor": [True] * n_ms,
                "detected": [True] * n_ms,
                "is_predicted_restriction": [False] * n_ms,
                "is_potential_contaminant": [False] * n_ms,
                "intensity": [1000.0 * (i + 1) for i in range(n_ms)],
                "intensity_unit": ["arbitrary_intensity"] * n_ms,
                "is_below_lod": [False] * n_ms,
                "lod_value": [None] * n_ms,
                "lod_basis": [""] * n_ms,
                "precursor_charge": pa.array([2] * n_ms, type=pa.int32()),
            }
        ),
        root / "mhc_ms_peptides.parquet",
    )

    # 7. contrasts.parquet (validation ERAP1 knockdown pairs)
    n_ct = 8
    pq.write_table(
        pa.table(
            {
                "contrast_id": pa.array(list(range(1, n_ct + 1)), type=pa.int64()),
                "contrast_type": ["apc_perturbation"] * n_ct,
                "sample_id_a": pa.array([3] * n_ct, type=pa.int32()),
                "sample_id_b": pa.array([4] * n_ct, type=pa.int32()),
                "obs_id_a": pa.array(list(range(100, 100 + n_ct)), type=pa.int64()),
                "obs_id_b": pa.array(list(range(200, 200 + n_ct)), type=pa.int64()),
                "peptide": peps[20 : 20 + n_ct],
                "mhc_ids": pa.array([[2]] * n_ct, type=pa.list_(pa.int32())),
                "perturbation_target": ["ERAP1"] * n_ct,
                "condition_a": ["hela_erap1_shrna"] * n_ct,
                "condition_b": ["hela_control_shrna"] * n_ct,
                "value_a": [1000.0 * (i + 1) for i in range(n_ct)],
                "value_b": [500.0 * (i + 2) for i in range(n_ct)],
                "delta_value": [float(i - 3) * 0.4 for i in range(n_ct)],
                "delta_unit": ["log2_fold_change"] * n_ct,
                "fc_censor_status": ["exact"] * n_ct,
                "target_log2_fc": [float(i - 3) * 0.4 for i in range(n_ct)],
            }
        ),
        root / "contrasts.parquet",
    )

    # 8. processing_assays.parquet (80 peptides x 2 arms c20S/i20S, same substrate_protein_id)
    n_p = len(peps)
    p_sids = [5] * n_p + [6] * n_p
    p_peps = peps + peps
    p_vals = [100.0 * (i + 1) for i in range(n_p)] + [100.0 * (n_p - i) for i in range(n_p)]
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(1, 2 * n_p + 1)), type=pa.int64()),
                "sample_id": pa.array(p_sids, type=pa.int32()),
                "peptide": p_peps,
                "mhc_ids": pa.array([[]] * (2 * n_p), type=pa.list_(pa.int32())),
                "substrate_protein_id": pa.array([101] * (2 * n_p), type=pa.int32()),
                "endpoint": ["proteasome_cleavage"] * (2 * n_p),
                "value": p_vals,
                "qualifier": ["="] * (2 * n_p),
                "unit": ["peak_area"] * (2 * n_p),
            }
        ),
        root / "processing_assays.parquet",
    )

    # 9. pmhc_assays.parquet (80 peptides x 2 yeast alleles + 3 deferred capture/stabilization rows)
    y_sids = [7] * n_p + [8] * n_p + [11, 11, 11]
    y_peps = peps + peps + peps[:3]
    y_mids = [[1]] * n_p + [[2]] * n_p + [[1], [1], [1]]
    y_eps = ["yeast_display_mhc_binding"] * (2 * n_p) + [
        "mhc_capture_intensity",
        "mhc_capture_detection",
        "mhc_surface_stabilization",
    ]
    y_vals = (
        [float(i - n_p // 2) * 0.15 for i in range(n_p)]
        + [float(n_p // 2 - i) * 0.15 for i in range(n_p)]
        + [5.0e6, 85.0, 3.0]
    )
    y_units = ["log2_enrichment"] * (2 * n_p) + [
        "peak_area",
        "percent",
        "ordinal_stabilization_tier_0_to_3",
    ]
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(1, 2 * n_p + 4)), type=pa.int64()),
                "sample_id": pa.array(y_sids, type=pa.int32()),
                "peptide": y_peps,
                "mhc_ids": pa.array(y_mids, type=pa.list_(pa.int32())),
                "endpoint": y_eps,
                "value": y_vals,
                "qualifier": ["="] * (2 * n_p + 3),
                "unit": y_units,
            }
        ),
        root / "pmhc_assays.parquet",
    )

    # 10. receptor_assays.parquet (80 peptides x 2 NK arms: NKG2A vs NKG2C on HLA-E)
    n_sids = [9] * n_p + [10] * n_p
    n_peps = peps + peps
    n_rf = ["nkg2a_cd94"] * n_p + ["nkg2c_cd94"] * n_p
    n_vals = [10.0 * (i + 1) for i in range(n_p)] + [10.0 * (n_p - i) for i in range(n_p)]
    pq.write_table(
        pa.table(
            {
                "obs_id": pa.array(list(range(1, 2 * n_p + 1)), type=pa.int64()),
                "sample_id": pa.array(n_sids, type=pa.int32()),
                "peptide": n_peps,
                "mhc_ids": pa.array([[3]] * (2 * n_p), type=pa.list_(pa.int32())),
                "receptor_family": n_rf,
                "receptor_gene": ["NKG2A"] * n_p + ["NKG2C"] * n_p,
                "endpoint": ["nkg2_cd94_binding"] * (2 * n_p),
                "value": n_vals,
                "qualifier": ["="] * (2 * n_p),
                "unit": ["ngs_read_count"] * (2 * n_p),
            }
        ),
        root / "receptor_assays.parquet",
    )

    files_meta: dict[str, dict[str, object]] = {}
    for p in sorted(root.glob("*.parquet")):
        pf = pq.ParquetFile(p)
        files_meta[p.name] = {
            "n_rows": int(pf.metadata.num_rows),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "size_bytes": int(p.stat().st_size),
        }
    (root / "manifest.json").write_text(
        json.dumps({"format": "hitlist-release-v2", "schema_version": 4, "files": files_meta}),
        encoding="utf-8",
    )
    return root


def test_otf_decoy_sampler_supports_hitlist_v2_proteins_and_expression(tmp_path: Path) -> None:
    rel = _write_synthetic_v2_release(tmp_path / "v15")
    expr_idx = load_hitlist_v2_expression_index(rel)
    assert expr_idx.num_lines == 2
    assert expr_idx.lookup_tpm("GTEx:Whole Blood", protein_id="101") == pytest.approx(42.5)

    protected = ClassSeparatedProtectedIndex(cls1_peptides={"ACDEFGHIK"}, cls2_peptides=set())
    excl_il = frozenset(p.replace("I", "L") for p in protected.cls1.exact)

    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=rel / "proteins.parquet",
        excluded_il_keys=excl_il,
        k_uniform=2,
        k_same_protein=1,
        source_expression_index=expr_idx,
        matched_expression_dropout_p=0.0,
        apply_to_all_elution_positives=True,
    )
    # Viral protein (is_default_background=False) is kept in by_pid for same-protein decoys
    # while excluded from default background species sampling pools!
    assert "301" in otf.by_pid
    assert "homo sapiens" in otf.by_proteome
    assert "mus musculus" in otf.by_proteome
    assert "human betaherpesvirus 5" not in otf.by_proteome
    assert otf.default_proteome == "homo sapiens"

    # Species-aware proteome routing for Mouse vs Human
    mouse_obs = Observation(
        observation_id="m1",
        source="s",
        endpoint="elution_observation",
        peptide="ACDEFGHKL",
        mhc=(MHCInput(groove1=_A02_G1, groove2=_A02_G2, mhc_class="I", species1="Mus musculus"),),
        context=Context(species={"apc": "mouse"}),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    assert otf._resolve_proteome_key(mouse_obs) == "mus musculus"

    # Load real v2 elution row and verify expression_profile_id survived into provenance
    exp = load_hitlist_v2_release(rel, policy=HitlistV2LoadPolicy(splits=("train",)))
    elut_row = exp.streams["class1_elution_ms"][0]
    assert elut_row.provenance.get("expression_profile_id") == "GTEx:Whole Blood"
    assert elut_row.context.source_expression is None

    # Augment batch: on-the-fly parent + decoy TPM enrichment from v2 expression.parquet!
    aug = otf.augment_batch([elut_row], random.Random(42))
    assert len(aug) >= 3
    parent_out = aug[0]
    assert parent_out.context.source_expression is not None
    assert parent_out.context.source_expression > 0.0
    for dec in aug[1:]:
        assert dec.context.source_expression is not None
        assert dec.peptide.replace("I", "L") not in excl_il

    # Matched dropout = 1.0 drops expression symmetrically on parent AND decoys (0 shortcut!)
    otf_drop = OnTheFlyElutionDecoySampler(
        proteome_parquet=rel / "proteins.parquet",
        k_uniform=2,
        k_same_protein=1,
        source_expression_index=expr_idx,
        matched_expression_dropout_p=1.0,
        apply_to_all_elution_positives=True,
    )
    aug_drop = otf_drop.augment_batch([elut_row], random.Random(7))
    assert all(r.context.source_expression is None for r in aug_drop)

    # SourceExpressionIndex.enrich_observations also recognizes expression_profile_id
    enriched, st = SourceExpressionIndex(
        {"GTEx:Whole Blood": {"TP53": 42.5}}, protein_to_gene={"101": "TP53"}
    ).enrich_observations([elut_row])
    assert st["enriched"] == 1
    assert enriched[0].context.source_expression == pytest.approx(42.5)


def test_v2_deferred_capture_quarantine_and_zero_leak_il_holdout(tmp_path: Path) -> None:
    rel = _write_synthetic_v2_release(tmp_path / "v15")
    il_mods = ("antigen_processing", "yeast_display_binding", "nk_receptor_binding")

    tr_pol = HitlistV2LoadPolicy(
        splits=("train",),
        il_holdout_modalities=il_mods,
        il_holdout_val_mod=5,  # ~20% val so 40 synthetic peptides populate >=6 val peptides cleanly
    )
    va_pol = HitlistV2LoadPolicy(
        splits=("validation",),
        exclude_mhc_species=(),
        il_holdout_modalities=il_mods,
        il_holdout_val_mod=5,
    )

    tr_exp = load_hitlist_v2_release(rel, policy=tr_pol)
    va_exp = load_hitlist_v2_release(rel, policy=va_pol)
    assert tr_exp.test_accessed is False
    assert va_exp.test_accessed is False

    # Deferred capture/ordinal endpoints are explicitly tracked (never coerced to binary elution!)
    q_rows = tr_exp.normalization_receipt["quarantined_rows"]
    assert q_rows.get("deferred_cell_free_capture_or_ordinal") == 3
    assert q_rows.get("unsupported_endpoint", 0) == 0

    # Zero I/L-peptide overlap between train and validation across all 3 #278 streams!
    for sname in ("antigen_processing_cleavage", "yeast_display_binding", "nk_receptor_binding"):
        tr_peps = {r.peptide.replace("I", "L") for r in tr_exp.streams[sname]}
        va_peps = {r.peptide.replace("I", "L") for r in va_exp.streams[sname]}
        assert len(tr_peps) > 0 and len(va_peps) > 0
        assert tr_peps.isdisjoint(va_peps), f"IL peptide leak in {sname}"

    # Identical 0% overlap between IndirectAssaySampler(train) and IndirectAssaySampler(val)!
    tr_ias = IndirectAssaySampler.from_hitlist_v2_release(rel, policy=tr_pol)
    va_ias = IndirectAssaySampler.from_hitlist_v2_release(rel, policy=va_pol)
    for fam in ("processing", "yeast", "nk"):
        tr_p = {p.replace("I", "L") for p in getattr(tr_ias, fam).index.peptides}
        va_p = {p.replace("I", "L") for p in getattr(va_ias, fam).index.peptides}
        assert len(tr_p) > 0 and len(va_p) > 0
        assert tr_p.isdisjoint(va_p), f"IL peptide leak in IndirectAssaySampler.{fam}"


def test_primary_mu_routing_for_nk_yeast_and_ms_intensity(tmp_path: Path) -> None:
    """Regression guard: #278 NK/yeast & #243 intensity must use primary_mu, NOT row_obs_mu!"""
    rel = _write_synthetic_v2_release(tmp_path / "v15")
    model = _tiny_v8()
    model.train()
    assert model.ms_backbone is not None

    # 1. #278 NK double-difference MUST hit recog_interact (>0 grad) and NOT ms_backbone (0 grad)
    ias = IndirectAssaySampler.from_hitlist_v2_release(rel, policy=HitlistV2LoadPolicy())
    batch = ias.sample_bundle(random.Random(1), n_quads_per_family=4)
    assert len(batch.nk_double_diff_quads) > 0

    model.zero_grad(set_to_none=True)
    loss_nk, _ = compute_v8_indirect_assay_loss(
        model, batch, IndirectAssayObjectivesConfig(nk_double_diff_weight=1.0)
    )
    assert loss_nk is not None and torch.isfinite(loss_nk)
    loss_nk.backward()
    recog_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.recog_interact.parameters()
        if p.grad is not None
    )
    ms_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.ms_backbone.parameters()
        if p.grad is not None
    )
    assert recog_grad > 0.0, "NK 2x2 DD failed to backprop into recog_interact!"
    assert ms_grad == 0.0, "NK 2x2 DD leaked gradient into ms_backbone!"

    # 2. #278 Yeast display MUST hit binding readout (>0 grad) with 0 grad into ms/proc
    model.zero_grad(set_to_none=True)
    loss_y, _ = compute_v8_indirect_assay_loss(
        model,
        batch,
        IndirectAssayObjectivesConfig(yeast_double_diff_weight=1.0, yeast_rank_weight=1.0),
    )
    assert loss_y is not None and torch.isfinite(loss_y)
    loss_y.backward()
    ms_grad_y = sum(
        float(p.grad.abs().sum().item())
        for p in model.ms_backbone.parameters()
        if p.grad is not None
    )
    proc_grad_y = sum(
        float(p.grad.abs().sum().item()) for p in model.proc_proj.parameters() if p.grad is not None
    )
    assert ms_grad_y == 0.0
    assert proc_grad_y == 0.0

    # 3. #243 _predict_mhc_items_intensity MUST match forward_batch["primary_mu"] (Group 3)
    val_ms = build_indirect_ms_val_bundle(rel, seed=42)
    assert len(val_ms.within_sample_items) >= 5
    items = list(val_ms.within_sample_items[:4])
    model.eval()
    with torch.inference_mode():
        p_helper = _predict_mhc_items_intensity(model, items)
        obs = [_ms_item_to_observation(it, f"chk:{i}") for i, it in enumerate(items)]
        fb = model.forward_batch(obs)
        assert torch.allclose(p_helper, fb["primary_mu"].float(), atol=1e-5)


def test_v8_held_out_indirect_ms_and_assay_evaluators(tmp_path: Path) -> None:
    rel = _write_synthetic_v2_release(tmp_path / "v15")
    model = _tiny_v8()
    model.train()
    assert model.ms_backbone is not None

    ms_bundle = build_indirect_ms_val_bundle(rel, seed=42)
    assert ms_bundle.summary()["within_sample_items"] == 12
    assert ms_bundle.summary()["perturbation_pairs"] == 8
    assert ms_bundle.summary()["monoallelic_obs"] > 0

    ms_res = evaluate_v8_indirect_ms_suite(model, ms_bundle)
    assert ms_res["within_sample"]["n_samples"] == 1
    assert ms_res["perturbation_delta"]["n_pairs"] == 8
    assert ms_res["monoallelic_presentation"]["n_obs"] == len(ms_bundle.monoallelic_labels)
    assert model.training is True

    ia_pol = HitlistV2LoadPolicy(
        splits=("validation",),
        exclude_mhc_species=(),
        il_holdout_modalities=(
            "antigen_processing",
            "yeast_display_binding",
            "nk_receptor_binding",
        ),
        il_holdout_val_mod=5,
    )
    ia_bundle = build_indirect_assay_val_bundle(rel, policy=ia_pol, seed=42)
    assert ia_bundle.summary()["processing_items"] > 0
    assert ia_bundle.summary()["processing_dd_quads"] > 0
    assert ia_bundle.summary()["yeast_dd_quads"] > 0
    assert ia_bundle.summary()["nk_dd_quads"] > 0

    ia_res = evaluate_v8_indirect_assay_suite(model, ia_bundle)
    assert ia_res["processing"]["double_diff"]["n"] > 0
    assert ia_res["yeast_display"]["double_diff"]["n"] > 0
    assert ia_res["nk_receptor"]["double_diff"]["n"] > 0
    assert model.training is True


def test_runner_loads_matching_splits_and_validation_bundles(monkeypatch, tmp_path: Path) -> None:
    from unittest.mock import Mock, sentinel
    from presto.training import runner_data as runner

    ctx = Mock(release_dir=tmp_path)
    read = Mock(side_effect=[sentinel.train, sentinel.val])
    ms = Mock(return_value=sentinel.ms)
    assay = Mock(return_value=sentinel.assay)
    monkeypatch.setattr(runner, "load_hitlist_unified_export", read)
    monkeypatch.setattr(runner, "build_indirect_ms_val_bundle", ms)
    monkeypatch.setattr(runner, "build_indirect_assay_val_bundle", assay)
    policy = runner.RunnerDataPolicy(
        exclude_predicted_restriction=True,
        max_reference_year=2021,
        include_unknown_reference_year=False,
    )
    assert policy.load_splits(ctx, protected=sentinel.embargo, postprocess={}, cache_dir=None) == (
        sentinel.train,
        sentinel.val,
    )
    train, val = [call.kwargs for call in read.call_args_list]
    assert (train["split"], val["split"]) == ("train", "validation")
    assert train["protected"] is sentinel.embargo and val["protected"] is None
    assert train["exclude_mhc_species"] == ("gallus", "canis")
    assert val["exclude_mhc_species"] == ()
    for args in (train, val):
        assert args["shared_ctx"] is ctx
        assert args["load_contrasts"] is True and args["allow_test_split"] is False
        assert args["split_policy"] == "presto_canonical_embargo"
        assert args["max_reference_year"] == 2021
        assert args["il_holdout_modalities"] == (
            "antigen_processing",
            "yeast_display_binding",
            "nk_receptor_binding",
        )
    assert policy.validation_bundles(ctx, seed=13) == (sentinel.ms, sentinel.assay)
    for builder in (ms, assay):
        builder.assert_called_once()
        kwargs = builder.call_args.kwargs
        assert kwargs["shared_ctx"] is ctx and kwargs["seed"] == 13
        pol = kwargs["policy"]
        assert pol.splits == ("validation",) and not pol.allow_test_split
        assert pol.exclude_mhc_species == () and pol.max_reference_year == 2021
        assert pol.load_contrasts
    assert not ms.call_args.kwargs["policy"].load_bulk_ms
    assert assay.call_args.kwargs["policy"].il_holdout_modalities == val["il_holdout_modalities"]
    assert (
        policy.indirect_policy("train", "assay").il_holdout_modalities
        == train["il_holdout_modalities"]
    )


def test_runner_routes_only_populated_indirect_bundles(monkeypatch) -> None:
    from unittest.mock import Mock, sentinel
    from presto.training import runner_data as runner

    ms_eval = Mock(return_value={"ms": 1})
    assay_eval = Mock(return_value={"assay": 2})
    monkeypatch.setattr(runner, "evaluate_v8_indirect_ms_suite", ms_eval)
    monkeypatch.setattr(runner, "evaluate_v8_indirect_assay_suite", assay_eval)
    ms, assay = Mock(is_empty=False), Mock(is_empty=False)
    result = runner.evaluate_indirect_validation(sentinel.model, ms=ms, assay=assay, step=5)
    assert result == {"indirect_ms_val": {"ms": 1}, "indirect_assay_val": {"assay": 2}}
    for missing in (None, Mock(is_empty=True)):
        assert (
            runner.evaluate_indirect_validation(sentinel.model, ms=missing, assay=missing, step=5)
            == {}
        )
    ms_eval.assert_called_once_with(sentinel.model, ms, chunk_size=256)
    assay_eval.assert_called_once_with(sentinel.model, assay, chunk_size=256)


def test_wave11_phys_val_fallback_strictly_validation_only(tmp_path: Path) -> None:
    """Wave 11 RT/IM fallback strictly loads validation RT/IM rows (never train or test)."""
    from presto.data.modular import Observation, QuantitativeDomain
    from presto.data.modular_sources import write_observations_parquet
    from presto.scripts.runplz_presto_v6 import _load_wave11_phys_val_fallback

    q_rt = QuantitativeDomain("rt", "min", "identity", "within_run", "test")
    q_im = QuantitativeDomain("im", "inv_k0", "identity", "within_run", "test")
    obs = [
        Observation(
            observation_id="tr_rt",
            source="s1",
            endpoint="ms_quantity:retention_time",
            peptide="SIINFEKL",
            value=25.0,
            unit="min",
            quantity_contract=q_rt,
            split="train",
        ),
        Observation(
            observation_id="va_rt",
            source="s2",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            value=31.0,
            unit="min",
            quantity_contract=q_rt,
            split="validation",
        ),
        Observation(
            observation_id="va_im",
            source="s2",
            endpoint="ms_quantity:ion_mobility",
            peptide="NLVPMVATV",
            value=0.95,
            unit="inv_k0",
            quantity_contract=q_im,
            split="validation",
        ),
        Observation(
            observation_id="te_rt",
            source="s3",
            endpoint="ms_quantity:retention_time",
            peptide="YMLDLQPET",
            value=40.0,
            unit="min",
            quantity_contract=q_rt,
            split="test",
        ),
        Observation(
            observation_id="va_other",
            source="s2",
            endpoint="bulk_observation",
            peptide="ELAGIGILTV",
            value=1.0,
            unit="binary",
            split="validation",
        ),
    ]
    pq_path = tmp_path / "wave11_ms_physics_observations.parquet"
    write_observations_parquet(pq_path, obs)

    loaded = _load_wave11_phys_val_fallback(pq_path, max_val=10)
    assert [r.observation_id for r in loaded] == ["va_rt", "va_im"]


def test_shared_v2_context_bit_identical_and_single_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HitlistV2SharedContext gives bit-identical loaders/samplers/val bundles in one open."""
    import presto.data.hitlist_v2_loader as v2_mod
    import presto.data.indirect_assay_pairs as ia_mod
    import presto.data.ms_intensity_pairs as ms_mod
    from presto.data.hitlist_v2_loader import HitlistV2SharedContext
    from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler

    rel = _write_synthetic_v2_release(tmp_path / "v15_shared")
    tr_pol = HitlistV2LoadPolicy(
        splits=("train",),
        exclude_mhc_species=(),
        il_holdout_modalities=(
            "antigen_processing",
            "yeast_display_binding",
            "nk_receptor_binding",
        ),
        il_holdout_val_mod=5,
    )
    va_pol = HitlistV2LoadPolicy(
        splits=("validation",),
        exclude_mhc_species=(),
        il_holdout_modalities=(
            "antigen_processing",
            "yeast_display_binding",
            "nk_receptor_binding",
        ),
        il_holdout_val_mod=5,
    )

    # Standalone baselines (without shared_ctx)
    exp_plain = load_hitlist_v2_release(rel, policy=tr_pol)
    ms_plain = IndirectMSIntensitySampler.from_hitlist_v2_release(rel, policy=tr_pol)
    ia_plain = IndirectAssaySampler.from_hitlist_v2_release(rel, policy=tr_pol)
    ms_val_plain = build_indirect_ms_val_bundle(rel, seed=42)
    ia_val_plain = build_indirect_assay_val_bundle(rel, policy=va_pol, seed=42)

    # Open HitlistV2SharedContext ONCE, then forbid any further release re-open or re-index
    shared_ctx = HitlistV2SharedContext.open(rel)

    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("Re-opened Hitlist v2 release or rebuilt _PrimaryMappingIndex!")

    monkeypatch.setattr(v2_mod, "_open_v2_release", _forbid)
    monkeypatch.setattr(v2_mod, "_PrimaryMappingIndex", _forbid)
    monkeypatch.setattr(ms_mod, "_open_v2_release", _forbid)
    monkeypatch.setattr(ms_mod, "_PrimaryMappingIndex", _forbid)
    monkeypatch.setattr(ia_mod, "_open_v2_release", _forbid)
    monkeypatch.setattr(ia_mod, "_PrimaryMappingIndex", _forbid)

    exp_shared = load_hitlist_v2_release(rel, policy=tr_pol, shared_ctx=shared_ctx)
    ms_shared = IndirectMSIntensitySampler.from_hitlist_v2_release(
        rel, policy=tr_pol, shared_ctx=shared_ctx
    )
    ia_shared = IndirectAssaySampler.from_hitlist_v2_release(
        rel, policy=tr_pol, shared_ctx=shared_ctx
    )
    ms_val_shared = build_indirect_ms_val_bundle(rel, seed=42, shared_ctx=shared_ctx)
    ia_val_shared = build_indirect_assay_val_bundle(
        rel, policy=va_pol, seed=42, shared_ctx=shared_ctx
    )
    shared_ctx.close()

    assert {k: len(v) for k, v in exp_shared.streams.items()} == {
        k: len(v) for k, v in exp_plain.streams.items()
    }
    assert ms_shared.summary() == ms_plain.summary()
    assert ia_shared.summary() == ia_plain.summary()
    assert ms_val_shared.summary() == ms_val_plain.summary()
    assert ia_val_shared.summary() == ia_val_plain.summary()
