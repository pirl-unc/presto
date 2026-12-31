"""Tests for Hitlist MS vocabulary canonicalization, embargo sidecar, B2M, and NK aliases."""

from __future__ import annotations

from pathlib import Path

import pytest

from presto.data.arrow_pool import canonicalize_hitlist_ms_assay_value
from presto.data.corpus_loader import (
    is_hitlist_unified_export_dir,
    load_hitlist_unified_export,
    load_protected_embargo_sidecar,
    save_protected_embargo_sidecar,
)
from presto.data.ectodomain import resolve_b2m_sequence, resolve_receptor
from presto.data.embargo import ClassSeparatedProtectedIndex


def test_resolve_b2m_uses_mhcseqs_curated_vertebrate_table() -> None:
    human = resolve_b2m_sequence("Homo sapiens")
    pig = resolve_b2m_sequence("Sus scrofa")
    cattle = resolve_b2m_sequence("Bos taurus")
    dog = resolve_b2m_sequence("Canis lupus familiaris")
    assert len(human) == 99
    assert len(pig) == 98 and pig != human
    assert len(cattle) == 98 and cattle != human
    assert len(dog) == 98 and dog != human


def test_ms_vocab_nk_receptor_aliases_embargo_sidecar_and_v2_dir_guard(tmp_path: Path) -> None:
    assert canonicalize_hitlist_ms_assay_value("analyzer_family", "orbitrap") == "orbitrap_high_res"
    assert canonicalize_hitlist_ms_assay_value("ion_mobility", "tims") == "tims_pasef"
    assert canonicalize_hitlist_ms_assay_value("labeling_chemistry", "tmt") == "tmt_itraq"
    assert canonicalize_hitlist_ms_assay_value("rescoring_method", "percolator") == "ml_percolator"
    assert canonicalize_hitlist_ms_assay_value("acquisition_scheme", "mixed") is None

    # HGNC NK lectin heterodimer aliases (KLRC1/KLRD1 = NKG2A/CD94, KLRC2/KLRD1 = NKG2C/CD94)
    assert resolve_receptor("klrc1_klrd1").name == "human_NKG2A_CD94"
    assert resolve_receptor("klrc2_klrd1").name == "human_NKG2C_CD94"

    # Class-separated embargo sidecar round-trip
    emb = ClassSeparatedProtectedIndex(
        cls1_peptides={"SIINFEKL"},
        cls2_peptides={"PKYVKQNTLKLAT"},
        exclude_pmids_cls1={"999"},
    )
    sidecar_p = save_protected_embargo_sidecar(emb, tmp_path / "protected_embargo.json.gz")
    emb_rt = load_protected_embargo_sidecar(sidecar_p)
    assert emb_rt.is_protected("SIINFEKL", "I")
    assert not emb_rt.is_protected("SIINFEKL", "II")
    assert emb_rt.is_protected("PKYVKQNTLKLAT", "II")
    assert "999" in emb_rt.exclude_pmids_cls1

    # Non-Hitlist-v2 directory fails closed cleanly
    non_v2 = tmp_path / "legacy_4table"
    non_v2.mkdir()
    assert not is_hitlist_unified_export_dir(non_v2)
    with pytest.raises(FileNotFoundError, match="Hitlist v2 open_release"):
        load_hitlist_unified_export(non_v2, split="train")
