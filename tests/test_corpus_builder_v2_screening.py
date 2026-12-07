"""Regression tests for split-v2 class-separated protection and T-cell screening."""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
import zipfile

from presto.data.corpus_builder import (
    ClassSeparatedProtectedIndex,
    _build_tcell_and_tcr_shards,
    _load_protected,
)


def test_load_protected_v2_class_agnostic_panels_block_both_classes(tmp_path: Path) -> None:
    embargo_dir = tmp_path / "embargo"
    panels_dir = tmp_path / "panels"
    split_dir = tmp_path / "split_v2"
    embargo_dir.mkdir()
    panels_dir.mkdir()
    split_dir.mkdir()

    # 1. Class-specific val panel (Class I and Class II)
    (panels_dir / "mixed-val.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"peptide": "GILGFVFTL", "mhc": [{"mhc_class": "I"}]}),
                json.dumps({"peptide": "PKYVKQNTLKLAT", "mhc": [{"mhc_class": "II"}]}),
                json.dumps({"peptide": "NLVPMVATV", "mhc": [{"class_override": "I"}]}),
                json.dumps(
                    {
                        "peptide": "LLGATCMFV",
                        "mhc": [],
                        "provenance": {"processing_mhc_class": "I"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 2. Class-agnostic bulk proteomics val panel (mhc=[]): both short & long must block I and II
    (panels_dir / "bulk-proteomics-val.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"peptide": "ACDEFGHIK", "mhc": []}),  # 9-mer
                json.dumps({"peptide": "MNPQRSTVWYACDEF", "mhc": []}),  # 15-mer
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with gzip.open(split_dir / "t1.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write("YLQPRTFLL\n")
    with gzip.open(split_dir / "t2.txt.gz", "wt", encoding="utf-8") as fh:
        fh.write("AAYAAAKAAALAA\n")
    (split_dir / "split_manifest.json").write_text(
        json.dumps(
            {
                "class_I_test": {"pmids": ["40466865"], "peptides_file": "t1.txt.gz"},
                "class_II_test": {"pmids": ["42797554"], "peptides_file": "t2.txt.gz"},
            }
        ),
        encoding="utf-8",
    )

    (idx, meta), _ = _load_protected(embargo_dir, panels_dir, split_dir)
    assert meta["mode"] == "class_separated_split_v2"
    assert meta["test_accessed"] is False

    # Strict within-class separation for class-labeled panels & test sets
    assert idx.is_protected("GILGFVFTL", "I", "") is True
    assert idx.is_protected("GILGFVFTL", "II", "") is False
    assert idx.is_protected("PKYVKQNTLKLAT", "II", "") is True
    assert idx.is_protected("PKYVKQNTLKLAT", "I", "") is False
    assert idx.is_protected("NLVPMVATV", "I", "") is True
    assert idx.is_protected("NLVPMVATV", "II", "") is False
    assert idx.is_protected("LLGATCMFV", "I", "") is True
    assert idx.is_protected("LLGATCMFV", "II", "") is False

    # Class-agnostic bulk-proteomics val peptides must block BOTH Class I and Class II
    assert idx.is_protected("ACDEFGHIK", "I", "") is True
    assert idx.is_protected("ACDEFGHIK", "II", "") is True
    assert idx.is_protected("MNPQRSTVWYACDEF", "I", "") is True
    assert idx.is_protected("MNPQRSTVWYACDEF", "II", "") is True

    # Within-class PMID exclusion
    assert idx.is_protected("ZZZZZZZZZ", "I", "40466865") is True
    assert idx.is_protected("ZZZZZZZZZ", "II", "40466865") is False
    assert idx.is_protected("ZZZZZZZZZ", "II", "42797554") is True
    assert idx.is_protected("ZZZZZZZZZ", "I", "42797554") is False


class _StubResolver:
    def resolve_allele_set(
        self, allele_set: str, mhc_class: str, *, restriction: str = "", max_alleles: int = 16
    ):
        g1 = "A" * 80
        g2 = "C" * 80
        return [(restriction or allele_set, g1, g2)], "stub"

    def resolve_bag(self, allele_str: str, mhc_class: str):
        g1 = "A" * 80
        g2 = "C" * 80
        return [(allele_str, g1, g2)]


def test_tcell_screening_reclassifies_before_embargo_and_checks_pmids(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "data/iedb").mkdir(parents=True)
    (repo / "data/vdjdb").mkdir(parents=True)
    (repo / "data/mcpas").mkdir(parents=True)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    # Build a minimal IEDB tcell_full_v3.zip with:
    #  1) Class II peptide mis-tagged as Class I ("HLA-DRB1*04:01") -> must reclassify & drop!
    #  2) Clean Class I peptide with excluded Class I PMID -> must drop!
    #  3) Clean Class I peptide with clean PMID -> must be admitted!
    headers1 = [f"H{i}" for i in range(150)]
    headers2 = [f"C{i}" for i in range(150)]
    cols = {
        3: ("Reference", "PMID"),
        10: ("Epitope", "Object Type"),
        11: ("Epitope", "Name"),
        14: ("Epitope", "Modifications"),
        44: ("Host", "Name"),
        50: ("Host", "MHC Present"),
        52: ("1st in vivo Process", "Disease"),
        119: ("Assay", "Method"),
        120: ("Assay", "Response measured"),
        123: ("Assay", "Qualitative Measurement"),
        126: ("Assay", "Number of Subjects Tested"),
        127: ("Assay", "Number of Subjects Positive"),
        130: ("Effector Cell", "Source Tissue"),
        132: ("Effector Cell", "Name"),
        142: ("MHC Restriction", "Name"),
        146: ("MHC Restriction", "Class"),
    }
    for idx_c, (a, b) in cols.items():
        headers1[idx_c], headers2[idx_c] = a, b

    def _iedb_row(pep: str, cls: str, mhc_name: str, pmid: str) -> list[str]:
        r = [""] * 150
        r[3] = pmid
        r[10] = "Linear peptide"
        r[11] = pep
        r[44] = "Homo sapiens"
        r[119] = "ELISPOT"
        r[120] = "IFNg release"
        r[123] = "Positive"
        r[132] = "T cell CD8+"
        r[142] = mhc_name
        r[146] = cls
        return r

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(headers1)
    w.writerow(headers2)
    w.writerow(_iedb_row("PKYVKQNTLKLAT", "I", "HLA-DRB1*04:01", "11111111"))  # mistagged II
    w.writerow(_iedb_row("KLMNPQRST", "I", "HLA-A*02:01", "40466865"))  # excluded PMID I
    w.writerow(_iedb_row("VWYACDEFG", "I", "HLA-A*02:01", "99999999"))  # clean I
    with zipfile.ZipFile(repo / "data/iedb/tcell_full_v3.zip", "w") as zf:
        zf.writestr("tcell.csv", buf.getvalue())

    # VDJdb with excluded PMID I vs clean PMID
    (repo / "data/vdjdb/vdjdb.txt").write_text(
        "\t".join(
            [
                "complex.id",
                "gene",
                "cdr3",
                "v.segm",
                "antigen.epitope",
                "mhc.class",
                "mhc.a",
                "mhc.b",
                "species",
                "reference.id",
                "vdjdb.score",
                "antigen.species",
                "antigen.gene",
            ]
        )
        + "\n"
        + "\t".join(
            [
                "0",
                "TRB",
                "CASSIRSSYEQYF",
                "TRBV19",
                "HIKLMNPQR",
                "MHCI",
                "HLA-A*02:01",
                "B2M",
                "HomoSapiens",
                "PMID:40466865",
                "3",
                "Flu",
                "M1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # McPAS with excluded PMID II
    (repo / "data/mcpas/McPAS-TCR.csv").write_text(
        "Epitope.peptide,CDR3.alpha.aa,CDR3.beta.aa,MHC,T.Cell.Type,Species,PubMed.ID,Category,Pathology,Tissue\n"
        "DEFGHIKLMNPQ,CAVRD,CASSL,HLA-DRB1*04:01,CD4,Human,42797554,Pathogens,Flu,Blood\n",
        encoding="utf-8",
    )

    protected = ClassSeparatedProtectedIndex(
        cls1_peptides={"GILGFVFTL"},
        cls2_peptides={"PKYVKQNTLKLAT"},
        exclude_pmids_cls1={"40466865"},
        exclude_pmids_cls2={"42797554"},
    )
    res = _build_tcell_and_tcr_shards(
        repo_root=repo,
        out_dir=out_dir,
        protected=protected,
        resolver=_StubResolver(),  # type: ignore[arg-type]
    )
    assert res["counts"]["drop_embargo:iedb_tcell_v3"] == 2
    assert res["counts"]["drop_embargo:vdjdb"] == 1
    assert res["counts"]["drop_embargo:mcpas"] == 1
    assert res["shards"]["tcell_and_tcr_cls1"]["rows"] == 1
    assert res["shards"]["tcell_and_tcr_cls2"]["rows"] == 0


def test_fast_groove_resolver_resolves_chicken_b2_class2() -> None:
    from presto.data.hitlist_binding_expansion import FastGrooveResolver

    resolver = FastGrooveResolver()
    g1_1, g2_1 = resolver.resolve("Gaga-BLB1*02:01", "II") or ("", "")
    g1_2, g2_2 = resolver.resolve("Gaga-BLB2*02:01", "II") or ("", "")
    assert len(g1_1) >= 80 and len(g2_1) >= 90
    assert g1_1 == g1_2  # Monomorphic Gaga-BLA alpha chain
    assert g2_1 != g2_2  # Distinct BLB1 vs BLB2 beta chains
    bag, status = resolver.resolve_allele_set("Gaga-BLB1*02:01;Gaga-BLB2*02:01", "II")
    assert len(bag) == 2
    assert {name for name, _, _ in bag} == {"Gaga-BLB1*02:01", "Gaga-BLB2*02:01"}
