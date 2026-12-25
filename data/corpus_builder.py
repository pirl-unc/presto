"""Build the zero-cap ZSTD Parquet Master Corpus from Hitlist 2.73.1 + local T-cell/TCR sources.

Strict anti-leakage contract (`test_accessed = False`):
  - Every real observation (positive AND negative) is checked against the canonical
    `ProtectedIdentityIndex` (exact + 8-mer + equal-length Hamming-1 across all 15
    validation panels + sealed held-out TEST set).
  - `excluded_ms_and_protected_il_keys.txt.gz` records the union of ALL I/L-isobaric
    keys from ALL 6.17M raw MS observations (before any filtering) plus all protected
    VAL/TEST peptides and 8-mers, ensuring on-the-fly elution decoys can NEVER collide
    with any observed MS ligand or held-out peptide.

Zero arbitrary row caps — emits complete, self-describing ZSTD `.parquet` shards:
  1. `elution_ms_positives_cls1.parquet`  (100% clean Class I + non-classical complete/resolved MS)
  2. `elution_ms_positives_cls2.parquet`  (100% clean Class II complete/resolved MS)
  3. `elution_ms_untyped_mhc.parquet`     (100% clean untyped / pooled / allele-less MHC elution MS;
     NOTE: NOT focal proteasome/ERAP processing assays — those live in MAPP / digestion / APM KO)
  4. `binding_and_stability_cls1.parquet` (100% clean Class I binding/stability/other)
  5. `binding_and_stability_cls2.parquet` (100% clean Class II binding/stability/468k HT/other)
  6. `tcell_and_tcr_cls1.parquet`         (100% clean Class I IEDB + CEDAR + VDJdb + McPAS)
  7. `tcell_and_tcr_cls2.parquet`         (100% clean Class II IEDB + CEDAR + VDJdb + McPAS)
  8. `excluded_ms_and_protected_il_keys.txt.gz`
  9. `corpus_receipt.json`
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import time
from collections.abc import Mapping
from typing import Any, cast
import zipfile

import pandas as pd
import pyarrow.parquet as pq

from presto.data.allele_recovery import (
    CellLineHLARegistry,
    MultiTierAlleleRecovery,
    classify_ptm_tokens,
)
from presto.data.assay_measurement import AssayMethod, normalize_assay_method
from presto.data.hitlist_binding_expansion import (
    AA_SET,
    CONC_RESPONSE_TO_ENDPOINT,
    NEGATIVE_QUAL,
    POSITIVE_QUAL,
    FastGrooveResolver,
    ProtectedIdentityIndex,
    _convert_to_nm,
    load_protected_identity_index,
)
from presto.data.measurement_curation import (
    CensorScreenPolicy,
    curated_measurement,
    reported_measurement,
    screen_censoring,
)
from presto.data.modular import SCHEMA, Observation
from presto.data.modular_context import canonical_perturbation_gene
from presto.data.modular_sources import (
    ParquetObservationWriter,
    file_sha256,
    write_observation_dicts_parquet,
)
from presto.data.tcell_assay import TCellTrack
from presto.models.ms_assay import MS_ASSAY_VOCAB

_BASE_CONTEXT_DICT: dict[str, Any] = Observation(
    observation_id="_template", source="_template", endpoint="elution_observation"
).to_dict()["context"]


def _mhc_bag_dicts(cls: str, bag: tuple[tuple[str, str, str], ...]) -> list[dict[str, Any]]:
    return [
        {
            "groove1": g1,
            "groove2": g2,
            "mhc_class": cls,
            "class_override": None,
            "species1": None,
            "species2": None,
            "provenance": {"reported_restriction": name},
        }
        for name, g1, g2 in bag
    ]


def _obs_dict(
    *,
    observation_id: str,
    source: str,
    group_id: str,
    endpoint: str,
    peptide: str,
    mhc_dicts: list[dict[str, Any]],
    value: float,
    context_dict: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "observation_id": observation_id,
        "source": source,
        "endpoint": endpoint,
        "peptide": peptide,
        "mhc": mhc_dicts,
        "tcr_a": "",
        "tcr_b": "",
        "value": value,
        "unit": "binary",
        "qualifier": "=",
        "split": "train",
        "group_id": group_id,
        "context": context_dict,
        "identity_labels": {},
        "provenance": provenance,
        "schema": SCHEMA,
        "quantity_contract": None,
        "value_encoding": "linear",
        "assay_method": None,
    }


def map_canonical_cell_type(
    *,
    is_monoallelic: bool = False,
    src_ebv_lcl: bool = False,
    src_healthy_tissue: bool = False,
    src_activated_apc: bool = False,
    src_cancer: bool = False,
    raw_cell_type: str = "",
    disease: str = "",
) -> str | None:
    """Map hitlist sample annotations into Presto's canonical cell-type vocabulary."""
    if is_monoallelic:
        return "monoallelic_host"
    if src_ebv_lcl:
        return "ebv_lcl"
    ct = str(raw_cell_type or "").strip().lower()
    dis = str(disease or "").strip().lower()
    if "dendritic" in ct or "modc" in ct or ct == "dc":
        return "moDC"
    if "macrophage" in ct or "monocyte" in ct:
        return "macrophage_monocyte"
    if "b cell" in ct or "b-cell" in ct or "b_cell" in ct:
        return "primary_b_cell"
    if "t cell" in ct or "t-cell" in ct or "t_cell" in ct or "jurkat" in ct:
        return "t_cell_lineage"
    if "pbmc" in ct or "leukocyte" in ct or "peripheral blood" in ct:
        return "pbmc_leukocyte"
    if src_activated_apc:
        return "moDC"
    if src_cancer:
        if "melanoma" in ct or "melanoma" in dis:
            return "melanoma"
        if any(k in ct or k in dis for k in ("glioma", "glioblastoma", "neuroblastoma", "neural")):
            return "glioma_neural_tumor"
        if any(k in ct or k in dis for k in ("sarcoma", "osteosarcoma", "fibrosarcoma")):
            return "sarcoma_stromal_tumor"
        if any(
            k in ct or k in dis
            for k in (
                "leukemia",
                "lymphoma",
                "myeloma",
                "aml",
                "cll",
                "dlbcl",
                "hematologic",
                "b-cell lymphoma",
                "t-cell lymphoma",
            )
        ):
            return "hematologic_tumor"
        if any(
            k in ct or k in dis
            for k in (
                "carcinoma",
                "adenocarcinoma",
                "breast",
                "lung",
                "colon",
                "colorectal",
                "ovarian",
                "renal",
                "prostate",
                "pancreatic",
                "gastric",
                "liver",
                "hepatocellular",
                "cervical",
                "hela",
            )
        ):
            return "carcinoma"
        return "tumor_unspecified"
    if src_healthy_tissue:
        return "healthy_tissue"
    return None


APM_EXPR_GENES: frozenset[str] = frozenset(
    {
        "PSMB5",
        "PSMB8",
        "PSMB9",
        "PSMB10",
        "PSME1",
        "PSME2",
        "TAP1",
        "TAP2",
        "TAPBP",
        "TAPBPL",
        "ERAP1",
        "ERAP2",
        "B2M",
        "NLRC5",
        "CALR",
        "CANX",
        "PDIA3",
        "GANAB",
        "SPPL3",
        "IRF2",
        "CIITA",
        "CD74",
        "CTSS",
        "CTSL",
        "CTSB",
        "LGMN",
        "IFI30",
        "HLA-DMA",
        "HLA-DMB",
        "HLA-DOA",
        "HLA-DOB",
    }
)

_CYTOKINE_CANON: dict[str, str] = {
    "IFNG": "IFNG",
    "IFN-G": "IFNG",
    "IFN-GAMMA": "IFNG",
    "IFNGAMMA": "IFNG",
    "IFNA": "IFNA",
    "IFN-A": "IFNA",
    "IFNB": "IFNB",
    "IFN-B": "IFNB",
    "TNFA": "TNFA",
    "TNF-A": "TNFA",
    "TNF": "TNFA",
    "IL2": "IL2",
    "IL-2": "IL2",
    "IL4": "IL4",
    "IL-4": "IL4",
    "IL6": "IL6",
    "IL-6": "IL6",
    "IL10": "IL10",
    "IL-10": "IL10",
    "IL12": "IL12",
    "IL-12": "IL12",
    "IL15": "IL15",
    "IL-15": "IL15",
    "GMCSF": "GMCSF",
    "GM-CSF": "GMCSF",
    "CSF2": "GMCSF",
    "TGFB": "TGFB",
    "TGF-B": "TGFB",
}

_CLEAN_PTM_CATEGORIES = frozenset(
    {"", "none", "unknown", "oxidation", "cysteinylation", "deamidation", "pyroglutamate"}
)

_SPECIES_MAP: dict[str, str] = {
    "homo sapiens": "human",
    "human": "human",
    "mus musculus": "mouse",
    "mouse": "mouse",
    "rattus norvegicus": "rat",
    "rat": "rat",
    "macaca mulatta": "macaque",
    "macaca fascicularis": "macaque",
    "macaca nemestrina": "macaque",
    "pan troglodytes": "chimpanzee",
    "bos taurus": "cattle",
    "sus scrofa": "pig",
    "equus caballus": "horse",
    "canis lupus familiaris": "dog",
    "canis lupus": "dog",
    "gallus gallus": "chicken",
}


def _s(v: Any) -> str:
    if type(v) is str:
        return v.strip()
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else str(v).strip()
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def _il_key(pep: str) -> str:
    return pep.replace("I", "L")


def _short_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(x) for x in parts).encode("utf-8")).hexdigest()[:20]


def _norm_species(raw: Any) -> str | None:
    s = _s(raw).lower()
    if not s:
        return None
    for k, v in _SPECIES_MAP.items():
        if k in s:
            return v
    return None


def _normalize_ms_assay(row_dict: dict[str, Any]) -> dict[str, str]:
    """Map Hitlist 2.73.1 #1037 MS acquisition metadata to valid `MS_ASSAY_VOCAB` entries."""
    out: dict[str, str] = {}

    frag = _s(row_dict.get("fragmentation")).lower()
    if frag:
        if "ethcd" in frag or "etd" in frag or "etcid" in frag:
            out["fragmentation_mode"] = "ethcd_etd"
        elif "hcd" in frag:
            out["fragmentation_mode"] = "hcd"
        elif "cid" in frag:
            out["fragmentation_mode"] = "cid"

    alk_direct = _s(row_dict.get("alkylation_state")).lower()
    if alk_direct in ("alkylated", "unalkylated", "open_cysteinylation"):
        out["alkylation_state"] = alk_direct
    else:
        alk = (
            _s(row_dict.get("preparation_alkylation_reagent"))
            or _s(row_dict.get("alkylation"))
            or _s(row_dict.get("search_modifications"))
        ).lower()
        if alk:
            if any(
                tok in alk
                for tok in ("c_cam", "carbamidomethyl", "iaa", "caa", "iodo", "chloro", "alkyl")
            ):
                out["alkylation_state"] = "alkylated"
            elif any(tok in alk for tok in ("cysteinyl", "cystl")):
                out["alkylation_state"] = "open_cysteinylation"
            elif any(
                tok in alk
                for tok in ("none", "unalkyl", "no_alkyl", "absent", "ox:m", "m:oxidation")
            ):
                out["alkylation_state"] = "unalkylated"

    prep = _s(row_dict.get("prep_protocol")).lower()
    if prep in (
        "acid_elution_ip",
        "mild_acid_surface",
        "soluble_mhc",
        "strep_tag_ip",
        "mapp_proteasome_ip",
        "enzymatic_digest",
        "ultrafiltration",
        "whole_cell_lysate",
        "synthetic_assay",
    ):
        out["prep_protocol"] = prep

    smode = _s(row_dict.get("search_mode")).lower()
    if smode in ("database_search", "de_novo", "hybrid"):
        out["search_mode"] = smode

    eng = (
        _s(row_dict.get("search_engine")) + " " + _s(row_dict.get("search_engine_family"))
    ).lower()
    if any(tok in eng for tok in ("ms2rescore", "msbooster", "prosit", "dia-nn", "diann")):
        out["rescoring_method"] = "dl_neural_rescore"
    elif any(tok in eng for tok in ("percolator", "mokapot")):
        out["rescoring_method"] = "ml_percolator"

    tier = _s(row_dict.get("ms1_resolution_tier")).lower()
    acq = _s(row_dict.get("acquisition_mode")).lower()
    inst = _s(row_dict.get("instrument")).lower()
    inst_fam = _s(row_dict.get("instrument_family")).lower()
    if acq or inst or inst_fam or tier:
        is_dia = "dia" in acq or "independent" in acq or "swath" in acq
        is_dda = "dda" in acq or "dependent" in acq
        is_tims = "timstof" in inst or "pasef" in acq or "pasef" in inst or inst_fam == "timstof"
        is_faims = "faims" in inst or "faims" in acq
        is_orbi = inst_fam == "orbitrap" or any(
            tok in inst
            for tok in (
                "orbitrap",
                "q exactive",
                "lumos",
                "fusion",
                "exploris",
                "astral",
                "velos",
                "elite",
            )
        )
        if is_dia and is_tims:
            out["acquisition_scheme"] = "dia_pasef"
        elif is_dia:
            out["acquisition_scheme"] = "dia"
        elif is_dda and is_tims:
            out["acquisition_scheme"] = "dda_pasef"
        elif is_dda:
            out["acquisition_scheme"] = "dda"
        elif "prm" in acq or "mrm" in acq or "srm" in acq or "surequant" in acq:
            out["acquisition_scheme"] = "targeted_ms2"
        elif "tomahaq" in acq:
            out["acquisition_scheme"] = "targeted_ms3"

        if is_tims:
            out["analyzer_family"] = "timstof"
            out["ion_mobility"] = "tims_pasef"
        elif is_faims:
            out["ion_mobility"] = "faims"
        elif acq or inst:
            out["ion_mobility"] = "none"

        if "analyzer_family" not in out:
            if "tripletof" in inst or "q-tof" in inst or "qtof" in inst or inst_fam == "tof":
                out["analyzer_family"] = "qtof_medium_res"
            elif "qqq" in inst or "tsq" in inst or "triple quad" in inst:
                out["analyzer_family"] = "triple_quad"
            elif "ion trap" in inst or inst_fam == "ion_trap" or tier == "low_res":
                out["analyzer_family"] = "ion_trap_low_res"
            elif is_orbi or tier == "high_res":
                out["analyzer_family"] = "orbitrap_high_res"
            elif tier == "medium_res":
                out["analyzer_family"] = "qtof_medium_res"

    lbl = (_s(row_dict.get("labeling")) or _s(row_dict.get("quantification_method"))).lower()
    if lbl:
        if "tmt" in lbl or "itraq" in lbl:
            out["labeling_chemistry"] = "tmt_itraq"
        elif "dimethyl" in lbl or "silac" in lbl:
            out["labeling_chemistry"] = "dimethyl_silac"
        elif "label_free" in lbl or "label-free" in lbl or "lfq" in lbl:
            out["labeling_chemistry"] = "label_free"

    return {k: v for k, v in out.items() if k in MS_ASSAY_VOCAB and v in MS_ASSAY_VOCAB[k]}


class ClassSeparatedProtectedIndex:
    """Strict within-class anti-leakage index (zero Class I <-> Class II cross-blocking)."""

    def __init__(
        self,
        *,
        cls1_peptides: set[str],
        cls2_peptides: set[str],
        exclude_pmids_cls1: set[str] | None = None,
        exclude_pmids_cls2: set[str] | None = None,
    ) -> None:
        self.cls1 = ProtectedIdentityIndex(cls1_peptides)
        self.cls2 = ProtectedIdentityIndex(cls2_peptides)
        self.exclude_pmids_cls1 = frozenset(exclude_pmids_cls1 or ())
        self.exclude_pmids_cls2 = frozenset(exclude_pmids_cls2 or ())
        self.exact = self.cls1.exact | self.cls2.exact
        self.eightmers = self.cls1.eightmers | self.cls2.eightmers

    def is_protected(self, peptide: str, mhc_class: str = "", pmid: str = "") -> bool:
        cls = mhc_class.strip().upper()
        if cls == "I":
            if pmid and pmid in self.exclude_pmids_cls1:
                return True
            return self.cls1.is_protected(peptide)
        if cls == "II":
            if pmid and pmid in self.exclude_pmids_cls2:
                return True
            return self.cls2.is_protected(peptide)
        if pmid and (pmid in self.exclude_pmids_cls1 or pmid in self.exclude_pmids_cls2):
            return True
        return self.cls1.is_protected(peptide) or self.cls2.is_protected(peptide)


class _LegacyProtectedAdapter:
    """Adapter giving legacy single-class ProtectedIdentityIndex the 3-arg signature."""

    def __init__(self, inner: ProtectedIdentityIndex) -> None:
        self._inner = inner
        self.exact = inner.exact
        self.eightmers = inner.eightmers

    def is_protected(self, peptide: str, mhc_class: str = "", pmid: str = "") -> bool:
        return self._inner.is_protected(peptide)


def _load_extra_embargo_peptides(path: Path) -> tuple[set[str], set[str]]:
    """Load extra class-separated held-out peptides from .jsonl, .parquet, or .txt/.gz."""
    c1: set[str] = set()
    c2: set[str] = set()
    name = path.name.lower()
    if name.endswith(".parquet"):
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            pep = str(rec.get("peptide") or "").strip().upper()
            if not pep:
                continue
            mhc_list = rec.get("mhc")
            classes: set[str] = set()
            if isinstance(mhc_list, (list, tuple)):
                for m in mhc_list:
                    if isinstance(m, dict):
                        mc = (
                            str(m.get("class_override") or m.get("mhc_class") or "").strip().upper()
                        )
                        if mc in ("I", "II"):
                            classes.add(mc)
            elif isinstance(rec.get("mhc_class"), str):
                mc = str(rec.get("mhc_class")).strip().upper()
                if mc in ("I", "II"):
                    classes.add(mc)
            if "I" in classes or not classes:
                c1.add(pep)
            if "II" in classes or not classes:
                c2.add(pep)
        return c1, c2
    opener = gzip.open if name.endswith(".gz") else open
    if ".jsonl" in name:
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                pep = str(row.get("peptide") or "").strip().upper()
                if not pep:
                    continue
                mhc = row.get("mhc") or []
                classes = {
                    str(m.get("class_override") or m.get("mhc_class") or "").strip().upper()
                    for m in mhc
                    if isinstance(m, dict)
                } - {""}
                if "I" in classes or not classes:
                    c1.add(pep)
                if "II" in classes or not classes:
                    c2.add(pep)
        return c1, c2
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip().upper()
            if s:
                c1.add(s)
                c2.add(s)
    return c1, c2


def _load_protected(
    embargo_dir: Path,
    panels_dir: Path,
    split_v2_dir: Path | None = None,
    extra_embargo_path: Path | None = None,
):
    panels = sorted(
        [
            *embargo_dir.rglob("*-validation*.jsonl"),
            *embargo_dir.rglob("*-val*.jsonl"),
            *panels_dir.glob("*.jsonl"),
        ],
        key=lambda p: p.name,
    )
    uniq, seen = [], set()
    for p in panels:
        if p.name not in seen:
            seen.add(p.name)
            uniq.append(p)

    extra_c1: set[str] = set()
    extra_c2: set[str] = set()
    if extra_embargo_path is not None and extra_embargo_path.is_file():
        extra_c1, extra_c2 = _load_extra_embargo_peptides(extra_embargo_path)

    if split_v2_dir is not None:
        manifest_path = split_v2_dir / "split_manifest.json"
        split_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        val_c1: set[str] = set(extra_c1)
        val_c2: set[str] = set(extra_c2)
        for p in uniq:
            opener = gzip.open if p.name.endswith(".gz") else open
            with opener(p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    pep = str(row.get("peptide") or "").strip().upper()
                    if not pep:
                        continue
                    mhc = row.get("mhc") or []
                    classes = {
                        str(m.get("class_override") or m.get("mhc_class") or "").strip().upper()
                        for m in mhc
                        if isinstance(m, dict)
                    } - {""}
                    if not classes:
                        pcls = (
                            str((row.get("provenance") or {}).get("processing_mhc_class") or "")
                            .strip()
                            .upper()
                        )
                        if pcls in ("I", "II"):
                            classes = {pcls}
                    if "I" in classes:
                        val_c1.add(pep)
                    if "II" in classes:
                        val_c2.add(pep)
                    if not classes:
                        # Class-agnostic validation panels (e.g. bulk-proteomics-val) evaluate
                        # shared processing across both classes and must be protected in both.
                        val_c1.add(pep)
                        val_c2.add(pep)

        def _read_gz_peps(path: Path) -> set[str]:
            out: set[str] = set()
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip().upper()
                    if s:
                        out.add(s)
            return out

        t1_peps = _read_gz_peps(split_v2_dir / split_meta["class_I_test"]["peptides_file"])
        t2_peps = _read_gz_peps(split_v2_dir / split_meta["class_II_test"]["peptides_file"])
        pmids_1 = {str(x) for x in split_meta["class_I_test"]["pmids"]}
        pmids_2 = {str(x) for x in split_meta["class_II_test"]["pmids"]}
        idx = ClassSeparatedProtectedIndex(
            cls1_peptides=val_c1 | t1_peps,
            cls2_peptides=val_c2 | t2_peps,
            exclude_pmids_cls1=pmids_1,
            exclude_pmids_cls2=pmids_2,
        )
        prot_meta = {
            "mode": "class_separated_split_v2",
            "split_v2_dir": str(split_v2_dir.resolve()),
            "test_accessed": False,
            "class_separated_protection": True,
            "n_val_panels": len(uniq),
            "n_unique_protected_peptides": len(idx.exact),
            "n_unique_protected_cls1": len(idx.cls1.exact),
            "n_unique_protected_cls2": len(idx.cls2.exact),
            "n_test_cls1_peptides": len(t1_peps),
            "n_test_cls2_peptides": len(t2_peps),
            "n_extra_embargo_cls1": len(extra_c1),
            "n_extra_embargo_cls2": len(extra_c2),
            "extra_embargo_path": str(extra_embargo_path.resolve())
            if (extra_embargo_path is not None and extra_embargo_path.is_file())
            else None,
            "exclude_pmids_cls1": sorted(pmids_1),
            "exclude_pmids_cls2": sorted(pmids_2),
        }
        return (idx, prot_meta), uniq

    (sealed,) = embargo_dir.rglob("sealed-identity-embargo.txt.gz")
    legacy_idx, legacy_meta = load_protected_identity_index(sealed, uniq)
    return (_LegacyProtectedAdapter(legacy_idx), legacy_meta), uniq


def _build_line_apm_expression(bundle_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load `line_expression.parquet` APM gene TPMs -> `line_key -> {gene: Component dict}`."""
    le_path = bundle_dir / "line_expression.parquet"
    if not le_path.is_file():
        return {}
    df = pd.read_parquet(le_path, columns=["line_key", "gene_name", "tpm"])
    df = df[df["gene_name"].isin(APM_EXPR_GENES) & df["tpm"].notna()]
    out: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in df.itertuples(index=False):
        lk = _s(row.line_key)
        gn = _s(row.gene_name)
        tpm = float(cast(Any, row.tpm))
        if not lk or not gn or not math.isfinite(tpm) or tpm < 0:
            continue
        out[lk][gn] = {
            "state": "intact",
            "activity": round(math.log1p(tpm), 4),
            "unit": "log1p_tpm",
            "evidence": {"source": "hitlist_line_expression", "line_key": lk},
        }
    return dict(out)


def parse_sample_conditions(
    rec: Mapping[str, Any],
    *,
    sample_id: str = "",
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse Hitlist sample perturbation, cytokine, drug, and genetic-variant columns."""
    components: dict[str, dict[str, Any]] = {}
    interventions: dict[str, dict[str, Any]] = {}
    cytokines: dict[str, dict[str, Any]] = {}
    sid = sample_id or _s(rec.get("sample_id")) or _s(rec.get("condition_id"))

    for col, kind, comp_state in (
        ("condition_knockout_genes", "knockout", "lost"),
        ("condition_knockdown_genes", "knockdown", "reduced"),
        ("condition_overexpression_genes", "overexpression", "intact"),
        ("condition_transduction", "transduction", "intact"),
        ("condition_transfection", "transfection", "intact"),
    ):
        raw_g = _s(rec.get(col))
        if not raw_g or raw_g.lower() in ("none", "null", "false", "na", "unspecified"):
            continue
        for tok in re.split(r"[;,|]+", raw_g):
            t = tok.strip()
            if not t or t.lower() in ("none", "unspecified"):
                continue
            cgene = canonical_perturbation_gene(t)
            if cgene is not None:
                interventions[f"{kind}:{cgene}"] = {
                    "state": "present",
                    "evidence": {"source": "hitlist_samples", "sample_id": sid},
                }
                if kind in ("knockout", "knockdown"):
                    comp_targets = ("HLA-DMA", "HLA-DMB") if cgene == "HLA-DM" else (cgene,)
                    for ct_gene in comp_targets:
                        components[ct_gene] = {
                            "state": comp_state,
                            "activity": None,
                            "unit": None,
                            "evidence": {"source": "hitlist_samples", "kind": kind},
                        }

    raw_gv = _s(rec.get("condition_genetic_variants"))
    if raw_gv and raw_gv.lower() not in ("none", "null", "na", "unspecified"):
        for tok in re.split(r"[;,|]+", raw_gv):
            t = tok.strip()
            if t and t.lower() not in ("none", "unspecified"):
                interventions[f"genetic_variant:{t}"] = {
                    "state": "present",
                    "evidence": {"source": "hitlist_samples", "sample_id": sid},
                }

    raw_cyt = _s(rec.get("condition_cytokines"))
    if raw_cyt and raw_cyt.lower() not in ("none", "null", "na"):
        for tok in re.split(r"[;,|+]+", raw_cyt):
            key = tok.strip().upper()
            canon = _CYTOKINE_CANON.get(key)
            if canon:
                cytokines[canon] = {
                    "state": "present",
                    "dose": None,
                    "unit": None,
                    "duration_hours": None,
                    "evidence": {"source": "hitlist_samples", "sample_id": sid},
                }

    raw_drugs = _s(rec.get("condition_drugs"))
    if raw_drugs and raw_drugs.lower() not in ("none", "null", "na"):
        for tok in re.split(r"[;,|]+", raw_drugs):
            d_tok = re.sub(r"[^a-z0-9_]+", "_", tok.strip().lower()).strip("_")
            if d_tok and d_tok != "none":
                interventions[f"drug:{d_tok}"] = {
                    "state": "present",
                    "evidence": {"source": "hitlist_samples", "sample_id": sid},
                }
    return components, interventions, cytokines


def _build_sample_context_cache(
    bundle_dir: Path,
    line_apm_expr: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Precompute sample-level context templates (cell_type, TPMs, cytokines, ms_assay)."""
    samp_path = bundle_dir / "samples.parquet"
    if not samp_path.is_file():
        return {}
    avail = set(pq.read_schema(samp_path).names)
    want = [
        c
        for c in (
            "sample_id",
            "line_key",
            "cell_line_name",
            "cell_type",
            "canonical_organ",
            "source_tissue",
            "disease",
            "mhc_allele_set",
            "mhc_allele_set_completeness",
            "mhc_typing_resolution",
            "is_over_diploid_pool",
            "apm_perturbed",
            "condition_knockout_genes",
            "condition_knockdown_genes",
            "condition_overexpression_genes",
            "condition_genetic_variants",
            "condition_transduction",
            "condition_transfection",
            "condition_cytokines",
            "condition_drugs",
            "fragmentation",
            "acquisition_mode",
            "ms1_resolution_tier",
            "instrument",
            "instrument_family",
            "prep_protocol",
            "ip_antibody",
            "search_engine",
            "search_engine_family",
            "search_mode",
            "search_modifications",
            "alkylation_state",
            "fdr_tier",
            "fdr_min_pct",
            "fdr_max_pct",
            "fdr_level",
            "preparation_alkylation_reagent",
            "alkylation",
            "labeling",
            "quantification_method",
        )
        if c in avail
    ]
    sdf = pd.read_parquet(samp_path, columns=want).drop_duplicates("sample_id")
    cache: dict[str, dict[str, Any]] = {}
    for rec in cast(list[dict[str, Any]], sdf.to_dict(orient="records")):
        sid = _s(rec.get("sample_id"))
        if not sid:
            continue
        lk = _s(rec.get("line_key"))
        components = dict(line_apm_expr.get(lk, {}))
        cond_comp, interventions, cytokines = parse_sample_conditions(rec, sample_id=sid)
        components.update(cond_comp)

        ms_assay = _normalize_ms_assay(rec)
        cache[sid] = {
            "line_key": lk,
            "cell_line_name": _s(rec.get("cell_line_name")),
            "cell_type_raw": _s(rec.get("cell_type")),
            "canonical_organ": _s(rec.get("canonical_organ")),
            "source_tissue": _s(rec.get("source_tissue")),
            "disease": _s(rec.get("disease")),
            "mhc_allele_set": _s(rec.get("mhc_allele_set")),
            "is_over_diploid_pool": bool(rec.get("is_over_diploid_pool"))
            if pd.notna(rec.get("is_over_diploid_pool"))
            else False,
            "apm_perturbed": _s(rec.get("apm_perturbed")),
            "components": components,
            "cytokines": cytokines,
            "interventions": interventions,
            "ms_assay": ms_assay,
            "fdr_tier": _s(rec.get("fdr_tier")),
            "fdr_level": _s(rec.get("fdr_level")),
            "search_engine_family": _s(rec.get("search_engine_family")),
        }
    return cache


def _build_primary_flanks_index(
    bundle_dir: Path,
) -> dict[tuple[str, str], tuple[str, str, bool, bool, str, str]]:
    """Index `primary_flanks.parquet` by `(peptide, proteome_id)` and `(peptide, '')` fallback."""
    pf_path = bundle_dir / "primary_flanks.parquet"
    if not pf_path.is_file():
        return {}
    pf = pq.read_table(
        pf_path,
        columns=[
            "peptide",
            "proteome_id",
            "n_flank",
            "c_flank",
            "protein_id",
            "gene_name",
            "position",
            "is_canonical_transcript",
        ],
    )
    # Prefer canonical transcript and Homo sapiens when building fallback entry
    idx: dict[tuple[str, str], tuple[str, str, bool, bool, str, str]] = {}
    aa_issup = AA_SET.issuperset
    for pep_r, org_r, nf_r, cf_r, pid_r, gn_r, pos, canon_r in zip(
        pf["peptide"].to_pylist(),
        pf["proteome_id"].to_pylist(),
        pf["n_flank"].to_pylist(),
        pf["c_flank"].to_pylist(),
        pf["protein_id"].to_pylist(),
        pf["gene_name"].to_pylist(),
        pf["position"].to_pylist(),
        pf["is_canonical_transcript"].to_pylist(),
        strict=True,
    ):
        pep = pep_r.strip().upper() if type(pep_r) is str else _s(pep_r).upper()
        if not pep:
            continue
        prot_org = org_r.strip() if type(org_r) is str else _s(org_r)
        nf = nf_r.strip().upper() if type(nf_r) is str else _s(nf_r).upper()
        cf = cf_r.strip().upper() if type(cf_r) is str else _s(cf_r).upper()
        if nf and not aa_issup(nf):
            nf = ""
        if cf and not aa_issup(cf):
            cf = ""
        n_term = (pos == 0) if (pos is not None and pos == pos) else (nf == "")
        c_term = cf == ""
        is_canon = bool(canon_r)
        pid_s = pid_r.strip() if type(pid_r) is str else _s(pid_r)
        gn_s = gn_r.strip() if type(gn_r) is str else _s(gn_r)
        val = (nf[-15:], cf[:15], bool(n_term), bool(c_term), pid_s, gn_s)
        k_exact = (pep, prot_org)
        if k_exact not in idx or is_canon:
            idx[k_exact] = val
        k_any = (pep, "")
        if k_any not in idx or (prot_org == "Homo sapiens" and is_canon):
            idx[k_any] = val
    return idx


def _build_ms_shards(
    *,
    bundle_dir: Path,
    out_dir: Path,
    protected,
    resolver: FastGrooveResolver,
    sample_cache: dict[str, dict[str, Any]],
    flank_idx: dict[tuple[str, str], tuple[str, str, bool, bool, str, str]],
) -> dict[str, Any]:
    """Stream all 6.17M MS rows -> cls1, cls2, processing-only ZSTD Parquet + excluded il_keys."""
    t0 = time.monotonic()
    obs_path = bundle_dir / "mhc_ligand_ms_observations.parquet"
    pf = pq.ParquetFile(obs_path)
    avail = set(pf.schema_arrow.names)

    # Pass 1: Collect ALL observed MS il_keys before ANY filter so zero MS hits become decoys
    print("[corpus:ms] Pass 1: collecting global MS il_keys + protected keys...", flush=True)
    all_ms_il_keys: set[str] = set()
    for batch in pf.iter_batches(batch_size=262144, columns=["peptide"]):
        for raw_p in batch.column(0).to_pylist():
            if not raw_p:
                continue
            p = str(raw_p).strip().upper()
            if p and AA_SET.issuperset(p):
                all_ms_il_keys.add(_il_key(p))

    excl_path = out_dir / "excluded_ms_and_protected_il_keys.txt.gz"
    n_excl_exact = 0
    n_excl_8mer = 0
    prot_il = {_il_key(p) for p in protected.exact}
    union_il = all_ms_il_keys | prot_il
    with gzip.open(excl_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        for k in sorted(union_il):
            fh.write(k + "\n")
            n_excl_exact += 1
        for k8 in sorted(protected.eightmers):
            fh.write("8:" + k8 + "\n")
            n_excl_8mer += 1
    print(
        f"[corpus:ms] Wrote {excl_path.name}: {n_excl_exact:,} il_keys "
        f"({len(all_ms_il_keys):,} MS + {len(prot_il):,} protected) + "
        f"{n_excl_8mer:,} protected 8-mers in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    # Pass 2: Stream MS observations with ZERO arbitrary row caps
    cols = [
        c
        for c in (
            "peptide",
            "peptide_modifications",
            "has_ptm",
            "ptm_category",
            "mhc_restriction",
            "mhc_allele_set",
            "mhc_species",
            "mhc_class",
            "host_mhc_types",
            "serotypes",
            "pmid",
            "source",
            "cell_line_name",
            "cell_type",
            "is_monoallelic",
            "src_ebv_lcl",
            "src_healthy_tissue",
            "src_activated_apc",
            "src_cancer",
            "disease",
            "sample_id",
            "is_non_peptide_ligand",
            "is_potential_contaminant",
            "is_predicted_restriction",
            "mhc_typing_resolution",
            "mhc_allele_set_completeness",
        )
        if c in avail
    ]

    blocked = lru_cache(500000)(protected.is_protected)
    registry = CellLineHLARegistry()
    recovery = MultiTierAlleleRecovery(
        resolver,
        registry=registry,
        pmid_line_index={},
        max_alleles=32,
    )

    # Cache allele bag resolution by unique typing tuple (~15k unique combos across 6.17M rows!)
    allele_bag_cache: dict[tuple[str, ...], tuple[str, tuple[tuple[str, str, str], ...]]] = {}

    def _resolve_bag_cached(
        *,
        cls_raw: str,
        allele_set: str,
        restriction: str,
        host_mhc: str,
        serotypes: str,
        cell_line: str,
        pmid: str,
        completeness: str,
        typing_res: str,
        is_over_diploid: bool,
    ) -> tuple[str, tuple[tuple[str, str, str], ...]]:
        # Map non-classical peptide-binding MHC-I (HLA-E/F/G) to Class I
        cls = "II" if cls_raw == "II" else "I"
        key = (
            cls_raw,
            allele_set,
            restriction,
            host_mhc,
            serotypes,
            cell_line,
            pmid,
            completeness,
            typing_res,
            "1" if is_over_diploid else "0",
        )
        cached = allele_bag_cache.get(key)
        if cached is not None:
            return cached

        # Pooled/over-diploid or untyped -> route to untyped_mhc shard (do not fabricate bags!)
        if is_over_diploid or completeness in ("pooled_or_over_diploid", "untyped"):
            res = ("untyped_mhc", ())
            allele_bag_cache[key] = res
            return res

        # Complete single/multi-allele (or non-classical complete) -> exact resolver
        if completeness == "complete" and typing_res in ("single_allele", "multi_allele"):
            bag, _ = resolver.resolve_allele_set(
                allele_set,
                cls,
                restriction=restriction,
                max_alleles=32,
            )
            if bag:
                res = ("complete", tuple(bag))
                allele_bag_cache[key] = res
                return res

        # Otherwise try MultiTierAlleleRecovery (e.g., serotype_only or clonal cell-line HLA)
        tier_res = recovery.resolve_observation(
            mhc_class=cls_raw,
            mhc_allele_set=allele_set,
            mhc_restriction=restriction,
            host_mhc_types=host_mhc,
            serotypes=serotypes,
            cell_line_name=cell_line,
            pmid=int(pmid) if pmid.isdigit() else None,
        )
        if tier_res.bag:
            res = (f"recovered:{tier_res.tier}", tuple(tier_res.bag))
        else:
            res = ("untyped_mhc", ())
        allele_bag_cache[key] = res
        return res

    counts: Counter[str] = Counter()
    seen_cls1: set[tuple[str, str, str]] = set()
    seen_cls2: set[tuple[str, str, str]] = set()
    seen_proc: set[tuple[str, str, str]] = set()

    # Stream directly to ZSTD Parquet row-group-by-row-group (O(row_group_size) RAM instead
    # of buffering 4.7M+ nested Python observation dicts in memory / macOS swap).
    w_cls1 = ParquetObservationWriter(
        out_dir / "elution_ms_positives_cls1.parquet",
        compact_mhc_catalog=True,
        overwrite=True,
    )
    w_cls2 = ParquetObservationWriter(
        out_dir / "elution_ms_positives_cls2.parquet",
        compact_mhc_catalog=True,
        overwrite=True,
    )
    w_untyped = ParquetObservationWriter(
        out_dir / "elution_ms_untyped_mhc.parquet",
        compact_mhc_catalog=True,
        overwrite=True,
    )

    # Cache MHC dicts by (cls, bag_tuple, species)
    mhc_dict_cache: dict[
        tuple[str, tuple[tuple[str, str, str], ...], str | None], list[dict[str, Any]]
    ] = {}

    def _get_mhc_dicts(cls: str, bag: tuple[tuple[str, str, str], ...], sp: str | None):
        ck = (cls, bag, sp)
        if ck not in mhc_dict_cache:
            dicts = _mhc_bag_dicts(cls, bag)
            if sp:
                for d in dicts:
                    d["species1"] = sp
                    d["species2"] = sp
            mhc_dict_cache[ck] = dicts
        return mhc_dict_cache[ck]

    n_seen = 0
    try:
        for batch in pf.iter_batches(batch_size=131072, columns=cols):
            bdict = {name: batch.column(i).to_pylist() for i, name in enumerate(cols)}
            c_pep = bdict["peptide"]
            nrows = len(c_pep)
            n_seen += nrows
            false_col = [False] * nrows
            empty_col = [""] * nrows
            none_col = [None] * nrows
            c_nonpep = bdict.get("is_non_peptide_ligand", false_col)
            c_contam = bdict.get("is_potential_contaminant", false_col)
            c_pred = bdict.get("is_predicted_restriction", false_col)
            c_cls = bdict["mhc_class"]
            c_ptm_cat = bdict.get("ptm_category", empty_col)
            c_has_ptm = bdict.get("has_ptm", false_col)
            c_ptm_mods = bdict.get("peptide_modifications", empty_col)
            c_sid = bdict.get("sample_id", empty_col)
            c_aset = bdict.get("mhc_allele_set", empty_col)
            c_rest = bdict.get("mhc_restriction", empty_col)
            c_host_mhc = bdict.get("host_mhc_types", empty_col)
            c_sero = bdict.get("serotypes", empty_col)
            c_cl = bdict.get("cell_line_name", empty_col)
            c_pmid = bdict.get("pmid", none_col)
            c_comp = bdict.get("mhc_allele_set_completeness", empty_col)
            c_tres = bdict.get("mhc_typing_resolution", empty_col)
            c_sp = bdict.get("mhc_species", empty_col)
            c_ct = bdict.get("cell_type", empty_col)
            c_mono = bdict.get("is_monoallelic", false_col)
            c_ebv = bdict.get("src_ebv_lcl", false_col)
            c_htis = bdict.get("src_healthy_tissue", false_col)
            c_apc = bdict.get("src_activated_apc", false_col)
            c_canc = bdict.get("src_cancer", false_col)
            c_dis = bdict.get("disease", empty_col)
            c_src = bdict.get("source", empty_col)

            for i in range(nrows):
                counts["raw_ms_rows"] += 1
                if c_nonpep[i]:
                    counts["drop_non_peptide"] += 1
                    continue
                if c_contam[i]:
                    counts["drop_contaminant"] += 1
                    continue
                is_pred_row = bool(c_pred[i])
                if is_pred_row:
                    # Hitlist 2.76+ (#1067) preserves complete biological donor polyallelic
                    # mhc_allele_set on predicted-restriction rows. Reclaim ONLY complete
                    # multi-allele donor bags (ignoring mhc_restriction completely so old
                    # NetMHC predictions are NEVER smuggled into training); drop single-allele
                    # or incomplete predicted-restriction rows.
                    if not (_s(c_comp[i]) == "complete" and _s(c_tres[i]) == "multi_allele"):
                        counts["drop_predicted_restriction"] += 1
                        continue

                raw_pep = c_pep[i]
                if not raw_pep:
                    counts["drop_invalid_peptide"] += 1
                    continue
                pep = str(raw_pep).strip().upper()
                cls_raw = _s(c_cls[i])
                if cls_raw not in ("I", "II", "non-classical"):
                    counts["drop_unknown_class"] += 1
                    continue
                cls = "II" if cls_raw == "II" else "I"
                plen = len(pep)
                if cls == "I" and not (7 <= plen <= 25):
                    counts["drop_length_cls1"] += 1
                    continue
                if cls == "II" and not (9 <= plen <= 40):
                    counts["drop_length_cls2"] += 1
                    continue
                if not AA_SET.issuperset(pep):
                    counts["drop_noncanonical_aa"] += 1
                    continue

                # PTM check: keep clean + MS-artifact PTMs; skip biological PTMs so unmodified
                # AA sequences are never conflated with phospho/glyco/cit/acetylligands
                ptm_cat = _s(c_ptm_cat[i]).lower()
                is_ms_artifact_ptm = False
                if ptm_cat not in _CLEAN_PTM_CATEGORIES:
                    counts[f"drop_bio_ptm:{ptm_cat}"] += 1
                    continue
                if c_has_ptm[i]:
                    ptm_mods = _s(c_ptm_mods[i])
                    if ptm_mods:
                        ptm_cls = classify_ptm_tokens(ptm_mods)
                        if ptm_cls == "biological":
                            counts["drop_bio_ptm:classified"] += 1
                            continue
                        is_ms_artifact_ptm = ptm_cls == "ms_artifact"
                    elif ptm_cat in ("oxidation", "cysteinylation", "deamidation", "pyroglutamate"):
                        is_ms_artifact_ptm = True

                pmid_raw = c_pmid[i]
                pmid = (
                    str(int(pmid_raw)) if (pmid_raw is not None and not pd.isna(pmid_raw)) else ""
                )
                cls_key = (
                    "II" if cls_raw == "II" else ("I" if cls_raw in ("I", "non-classical") else "")
                )
                # Strict held-out check (15 VAL panels + sealed TEST, strictly within MHC class)
                if blocked(pep, cls_key, pmid):
                    counts["drop_embargo"] += 1
                    continue

                sid = _s(c_sid[i])
                smeta = sample_cache.get(sid) or {}
                allele_set = _s(c_aset[i]) or smeta.get("mhc_allele_set", "")
                # Never touch mhc_restriction on predicted-restriction rows!
                restriction = "" if is_pred_row else _s(c_rest[i])
                host_mhc = _s(c_host_mhc[i])
                serotypes = _s(c_sero[i])
                cell_line = _s(c_cl[i]) or smeta.get("cell_line_name", "")
                completeness = _s(c_comp[i])
                typing_res = _s(c_tres[i])
                is_over_dip = bool(smeta.get("is_over_diploid_pool", False))

                status, bag = _resolve_bag_cached(
                    cls_raw=cls_raw,
                    allele_set=allele_set,
                    restriction=restriction,
                    host_mhc=host_mhc,
                    serotypes=serotypes,
                    cell_line=cell_line,
                    pmid=pmid,
                    completeness=completeness,
                    typing_res=typing_res,
                    is_over_diploid=is_over_dip,
                )
                if is_pred_row:
                    if len(bag) < 2:
                        counts["drop_predicted_restriction"] += 1
                        continue
                    counts["reclaimed_predicted_to_donor_bag"] += 1

                # Flanks & source protein from primary_flanks.parquet
                mhc_sp_raw = _s(c_sp[i])
                flank = flank_idx.get((pep, mhc_sp_raw)) or flank_idx.get((pep, ""))
                if flank is not None:
                    src_n, src_c, n_term, c_term, prot_id, gene_name = flank
                    has_flanks = True
                else:
                    src_n, src_c, n_term, c_term = None, None, None, None
                    prot_id, gene_name = "", ""
                    has_flanks = False

                dis_val = _s(c_dis[i]) or smeta.get("disease", "")
                # Canonical cell type
                ct = map_canonical_cell_type(
                    raw_cell_type=_s(c_ct[i]) or smeta.get("cell_type_raw", ""),
                    is_monoallelic=bool(c_mono[i]),
                    src_ebv_lcl=bool(c_ebv[i]),
                    src_healthy_tissue=bool(c_htis[i]),
                    src_activated_apc=bool(c_apc[i]),
                    src_cancer=bool(c_canc[i]),
                    disease=dis_val,
                )

                sp_norm = _norm_species(mhc_sp_raw)
                ctx: dict[str, Any] = {
                    **_BASE_CONTEXT_DICT,
                    "source_n": src_n,
                    "source_c": src_c,
                    "n_terminus": n_term,
                    "c_terminus": c_term,
                    "cell_type": ct,
                    "components": smeta.get("components", {}),
                    "cytokines": smeta.get("cytokines", {}),
                    "interventions": smeta.get("interventions", {}),
                    "ms_assay": smeta.get("ms_assay", {}),
                }
                if sp_norm:
                    ctx["species"] = {"apc": sp_norm}

                src_tag = _s(c_src[i])
                is_mono = len(bag) == 1
                sample_key = sid or f"pmid:{pmid}|cl:{cell_line}"

                if bag:
                    bag_sig = ";".join(a for a, _, _ in bag)
                    dedup_k = (pep, bag_sig, sample_key)
                    if cls == "I":
                        if dedup_k in seen_cls1:
                            counts["dedup_cls1"] += 1
                            continue
                        seen_cls1.add(dedup_k)
                    else:
                        if dedup_k in seen_cls2:
                            counts["dedup_cls2"] += 1
                            continue
                        seen_cls2.add(dedup_k)

                    hid = _short_hash("hl273_ms", cls, pep, bag_sig, sample_key)
                    prov = {
                        "study_id": f"pmid:{pmid}" if pmid else f"sample:{sample_key}",
                        "pmid": pmid,
                        "sample_id": sid,
                        "source_db": src_tag,
                        "line_key": smeta.get("line_key", ""),
                        "cell_line_name": cell_line,
                        "canonical_organ": smeta.get("canonical_organ", ""),
                        "source_tissue": smeta.get("source_tissue", ""),
                        "disease": dis_val,
                        "mhc_species": mhc_sp_raw,
                        "is_monoallelic": is_mono,
                        "is_nonclassical": cls_raw == "non-classical",
                        "mhc_allele_set_completeness": completeness,
                        "mhc_typing_resolution": typing_res,
                        "allele_resolution_status": status,
                        "ms_artifact_ptm": is_ms_artifact_ptm,
                        "fdr_tier": smeta.get("fdr_tier", ""),
                        "search_engine_family": smeta.get("search_engine_family", ""),
                        "il_key": _il_key(pep),
                        "has_source_flanks": has_flanks,
                        "protein_id": prot_id,
                        "gene_name": gene_name,
                        "proteome_id": mhc_sp_raw or "Homo sapiens",
                        "requires_on_the_fly_decoys": True,
                        "measurement_lineage": {
                            "namespace": f"hitlist273_ms_cls{cls}",
                            "measurement_id": hid,
                        },
                    }
                    row_d = _obs_dict(
                        observation_id=f"hl273_ms_{cls}_{hid}",
                        source=f"hitlist273_ms_cls{cls}",
                        group_id=f"pep:{pep}",
                        endpoint="elution_observation",
                        peptide=pep,
                        mhc_dicts=_get_mhc_dicts(cls, bag, sp_norm),
                        value=1.0,
                        context_dict=ctx,
                        provenance=prov,
                    )
                    if cls == "I":
                        w_cls1.append(row_d)
                        counts["admitted_cls1_total"] += 1
                        counts["admitted_cls1_mono" if is_mono else "admitted_cls1_poly"] += 1
                        if has_flanks:
                            counts["flank_hit_cls1"] += 1
                        if cls_raw == "non-classical":
                            counts["admitted_cls1_nonclassical"] += 1
                    else:
                        w_cls2.append(row_d)
                        counts["admitted_cls2_total"] += 1
                        counts["admitted_cls2_mono" if is_mono else "admitted_cls2_poly"] += 1
                        if has_flanks:
                            counts["flank_hit_cls2"] += 1
                else:
                    # Truly allele-less / pooled / untyped -> detached processing observation!
                    dedup_k = (pep, cls, sample_key)
                    if dedup_k in seen_proc:
                        counts["dedup_proc"] += 1
                        continue
                    seen_proc.add(dedup_k)
                    hid = _short_hash("hl273_untyped_mhc", cls, pep, sample_key)
                    prov = {
                        "study_id": f"pmid:{pmid}" if pmid else f"sample:{sample_key}",
                        "pmid": pmid,
                        "sample_id": sid,
                        "source_db": src_tag,
                        "line_key": smeta.get("line_key", ""),
                        "cell_line_name": cell_line,
                        "canonical_organ": smeta.get("canonical_organ", ""),
                        "mhc_species": mhc_sp_raw,
                        "processing_mhc_class": cls,
                        "mhc_allele_set_completeness": completeness,
                        "mhc_typing_resolution": typing_res,
                        "ms_artifact_ptm": is_ms_artifact_ptm,
                        "fdr_tier": smeta.get("fdr_tier", ""),
                        "search_engine_family": smeta.get("search_engine_family", ""),
                        "il_key": _il_key(pep),
                        "has_source_flanks": has_flanks,
                        "protein_id": prot_id,
                        "gene_name": gene_name,
                        "proteome_id": mhc_sp_raw or "Homo sapiens",
                        "requires_on_the_fly_decoys": True,
                        "measurement_lineage": {
                            "namespace": "hitlist273_ms_untyped_mhc",
                            "measurement_id": hid,
                        },
                    }
                    row_d = _obs_dict(
                        observation_id=f"hl273_untyped_{cls}_{hid}",
                        source="hitlist273_ms_untyped_mhc",
                        group_id=f"pep:{pep}",
                        endpoint="untyped_mhc_ms_observation",
                        peptide=pep,
                        mhc_dicts=[],
                        value=1.0,
                        context_dict=ctx,
                        provenance=prov,
                    )
                    w_untyped.append(row_d)
                    counts[f"admitted_untyped_mhc_cls{cls}"] += 1

            if n_seen % 1048576 < 131072:
                print(
                    f"[corpus:ms] Processed {n_seen:,}/{pf.metadata.num_rows:,} rows | "
                    f"cls1={w_cls1.total_rows:,} cls2={w_cls2.total_rows:,} "
                    f"untyped_mhc={w_untyped.total_rows:,} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )
    except Exception:
        w_cls1.abort()
        w_cls2.abort()
        w_untyped.abort()
        raise

    print(
        f"[corpus:ms] Finalizing ZSTD Parquet shards: cls1={w_cls1.total_rows:,}, "
        f"cls2={w_cls2.total_rows:,}, untyped_mhc={w_untyped.total_rows:,}...",
        flush=True,
    )
    del seen_cls1, seen_cls2, seen_proc
    meta_cls1 = w_cls1.close()
    meta_cls2 = w_cls2.close()
    meta_untyped = w_untyped.close()

    return {
        "counts": dict(counts),
        "excluded_il_keys": {
            "path": str(excl_path.resolve()),
            "sha256": file_sha256(excl_path),
            "n_il_keys": n_excl_exact,
            "n_protected_8mers": n_excl_8mer,
        },
        "shards": {
            "elution_ms_positives_cls1": meta_cls1,
            "elution_ms_positives_cls2": meta_cls2,
            "elution_ms_untyped_mhc": meta_untyped,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


_KIM2014_MIXED_RESP = "molar binding affinity (mixed IC50/EC50/KD)"
_NETMHCSTABPAN_FLOOR_MIN = 6.0  # 0.1 h SPA 37C detection floor (min positive = 0.1 h)


def _load_v12_binding_enrichment(
    v12_corpus_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load optional Hitlist v12 reviewed affinity/stability QC metadata keyed by provenance_id."""
    if v12_corpus_dir is None or not v12_corpus_dir.is_dir():
        return {}, {}
    aff_meta: dict[str, dict[str, Any]] = {}
    ba_path = v12_corpus_dir / "binding_affinity.parquet"
    if ba_path.is_file():
        ba_avail = set(pq.read_schema(ba_path).names)
        ba_cols = [
            c
            for c in (
                "provenance_id",
                "method_review_status",
                "reviewed_preparation",
                "reviewed_mechanism",
                "reviewed_detector",
                "unit_qc_flag",
            )
            if c in ba_avail
        ]
        if "provenance_id" in ba_cols:
            bdf = pd.read_parquet(ba_path, columns=ba_cols)
            for rec in bdf.to_dict(orient="records"):
                pid = _s(rec.get("provenance_id"))
                mrs = _s(rec.get("method_review_status"))
                uqc = _s(rec.get("unit_qc_flag"))
                if pid and ((mrs and mrs != "not_source_reviewed") or uqc):
                    aff_meta[pid] = {
                        "method_review_status": mrs,
                        "reviewed_preparation": _s(rec.get("reviewed_preparation")),
                        "reviewed_mechanism": _s(rec.get("reviewed_mechanism")),
                        "reviewed_detector": _s(rec.get("reviewed_detector")),
                        "unit_qc_flag": uqc,
                    }

    stab_meta: dict[str, dict[str, Any]] = {}
    st_path = v12_corpus_dir / "pmhc_stability.parquet"
    if st_path.is_file():
        st_avail = set(pq.read_schema(st_path).names)
        st_cols = [
            c
            for c in (
                "provenance_id",
                "unit_qc_flag",
                "assay_protocol",
                "assay_temperature_c",
                "assay_ph",
            )
            if c in st_avail
        ]
        if "provenance_id" in st_cols:
            sdf = pd.read_parquet(st_path, columns=st_cols)
            for rec in cast(list[dict[str, Any]], sdf.to_dict(orient="records")):
                pid = _s(rec.get("provenance_id"))
                if not pid:
                    continue
                temp_v = rec.get("assay_temperature_c")
                ph_v = rec.get("assay_ph")
                temp_f = (
                    float(temp_v)
                    if (
                        temp_v is not None
                        and not isinstance(temp_v, bool)
                        and not pd.isna(temp_v)
                        and math.isfinite(float(temp_v))
                    )
                    else None
                )
                ph_f = (
                    float(ph_v)
                    if (
                        ph_v is not None
                        and not isinstance(ph_v, bool)
                        and not pd.isna(ph_v)
                        and math.isfinite(float(ph_v))
                    )
                    else None
                )
                stab_meta[pid] = {
                    "unit_qc_flag": _s(rec.get("unit_qc_flag")),
                    "assay_protocol": _s(rec.get("assay_protocol")),
                    "assay_temperature_c": temp_f,
                    "assay_ph": ph_f,
                }
    return aff_meta, stab_meta


_NON_PMHC_STABILITY_TARGETS: frozenset[str] = frozenset(
    {
        "pmhc_association_on_rate_half_time",
        "tcr_pmhc_avidity_pentamer_staining",
    }
)

_STABILITY_RESPONSES: frozenset[str] = frozenset(
    {
        "half life",
        "50% dissociation temperature",
        "off rate",
        "on rate",
    }
)


def _concat_frames_safe(base: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Concatenate two DataFrames safely even when ``base`` uses pandas Categoricals."""
    if extra.empty:
        return base
    if base.empty:
        return extra.reset_index(drop=True)
    b = base.copy()
    e = extra.copy()
    for col in set(b.columns) & set(e.columns):
        if isinstance(b[col].dtype, pd.CategoricalDtype):
            b[col] = b[col].astype("object")
        if isinstance(e[col].dtype, pd.CategoricalDtype):
            e[col] = e[col].astype("object")
    return pd.concat([b, e], ignore_index=True)


def enrich_binding_dataframe_v14(
    df: pd.DataFrame,
    *,
    hitlist_cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply Hitlist >=2.205 idempotent binding & stability enrichments in memory.

    Adds (idempotently, without mutating ``~/.hitlist``):
      1. ``netmhciipan43_ba`` (+71k novel Class II quantitative BA, #1708),
      2. ``jappe_2020_thermostability`` (+2,720 Tm + 96 37C t1/2, #1709),
      3. ``pmc_open_stability_tables`` (I-Ad pH 7.4 t1/2 & HLA-E nanoDSF Tm, #1709),
      4. ``expand_stability_comparator_arms`` (+87 paired +1.0 uM HLA-DM arms, #1242),
      5. ``refresh_binding_targets`` (tags PMID 22394599 t1/2_on & 22737070, #1718/#1223),
      6. ``refresh_binding_units`` (#1142 & #1243 stability unit-QC flags),
      7. ``attach_physical_assay_covariates`` (pH, temperature, ±HLA-DM on stability rows).
    """
    import importlib

    binding_sources = importlib.import_module("hitlist.binding_sources")
    binding_assay_context = importlib.import_module("hitlist.binding_assay_context")
    stability_context = importlib.import_module("hitlist.stability_context")

    cache = hitlist_cache_dir or (Path.home() / ".hitlist")
    out = df.copy()
    stats: dict[str, Any] = {"base_rows": int(len(out))}
    existing_sources = (
        set(out["source"].astype("string").fillna("").str.lower().unique().tolist())
        if "source" in out.columns
        else set()
    )

    # 0. Paired +1.0 uM HLA-DM comparator arms (#1242) before external concats preserve dtypes
    n_before_dm = len(out)
    out = binding_sources.expand_stability_comparator_arms(out)
    stats["expanded_hladm_arms"] = int(len(out) - n_before_dm)

    # 1. NetMHCIIpan-4.3 Class II BA (#1708)
    n43_tar = cache / "netmhciipan-4.3-NetMHCIIpan_train.tar.gz"
    if "netmhciipan43_ba" not in existing_sources and n43_tar.is_file():
        n43_raw = binding_sources.scan_netmhciipan43_ba_binding(
            n43_tar, verify_pinned_digest=True, classify_source=True
        )
        n43_novel, n43_sum = binding_sources.deduplicate_netmhciipan43_ba_against_binding(
            n43_raw, out
        )
        out = _concat_frames_safe(out, n43_novel)
        stats["netmhciipan43_ba_raw"] = int(len(n43_raw))
        stats["netmhciipan43_ba_novel"] = int(len(n43_novel))
        stats["netmhciipan43_ba_summary"] = {
            k: int(v) if isinstance(v, (int, float)) else str(v)
            for k, v in (n43_sum or {}).items()
            if not isinstance(v, (dict, list))
        }
    else:
        stats["netmhciipan43_ba_novel"] = 0

    # 2. Jappe 2020 Thermostability (#1709)
    jappe_zip = cache / "jappe-2020-pmc7726561-supplementary.zip"
    if "jappe_2020_thermostability" not in existing_sources and jappe_zip.is_file():
        jappe_df = binding_sources.scan_jappe_2020_thermostability(
            jappe_zip, verify_pinned_digest=True, classify_source=True
        )
        out = _concat_frames_safe(out, jappe_df)
        stats["jappe_2020_rows"] = int(len(jappe_df))
    else:
        stats["jappe_2020_rows"] = 0

    # 3. CC-BY 4.0 PMC open stability tables (#1709)
    pmc_df = binding_sources.load_pmc_open_stability_tables()
    if not pmc_df.empty:
        existing_eids = (
            set(out["evidence_row_id"].astype("string").fillna("").tolist())
            if "evidence_row_id" in out.columns
            else set()
        )
        if "evidence_row_id" in pmc_df.columns and existing_eids:
            pmc_new = pmc_df[~pmc_df["evidence_row_id"].astype("string").isin(existing_eids)]
        else:
            pmc_new = pmc_df
        out = _concat_frames_safe(out, pmc_new)
        stats["pmc_open_stability_rows"] = int(len(pmc_new))
    else:
        stats["pmc_open_stability_rows"] = 0

    # 5 & 6. Non-destructive target & unit QC reviews (#1718, #1223, #1142, #1243)
    out = binding_assay_context.refresh_binding_targets(out)
    out = binding_assay_context.refresh_binding_units(out)
    n_target_excl = int(
        (
            out["target_review_status"].astype("string").fillna("")
            == "non_pmhc_stability_target_excluded"
        ).sum()
        if "target_review_status" in out.columns
        else 0
    )
    stats["target_review_excluded_rows"] = n_target_excl

    # 7. Physical assay covariates (pH, temperature, catalyst_context) on stability rows
    if "response_measured" in out.columns:
        stab_mask = out["response_measured"].astype("string").fillna("").isin(_STABILITY_RESPONSES)
        if bool(stab_mask.any()):
            stab_sub = out.loc[stab_mask].copy()
            stab_cov = stability_context.attach_physical_assay_covariates(
                stab_sub, is_stability=True
            )
            for col in (
                "assay_temperature_c",
                "assay_ph",
                "catalyst_context",
                "catalyst_conc_um",
                "assay_protocol",
            ):
                if col in stab_cov.columns:
                    if col not in out.columns:
                        out[col] = pd.NA
                    elif isinstance(out[col].dtype, pd.CategoricalDtype):
                        out[col] = out[col].astype("object")
                    vals = stab_cov[col]
                    if isinstance(vals.dtype, pd.CategoricalDtype):
                        vals = vals.astype("object")
                    out.loc[stab_mask, col] = vals.to_numpy()
            stats["stability_covariates_annotated"] = int(stab_mask.sum())

    stats["enriched_total_rows"] = int(len(out))
    return out, stats


def _build_binding_and_other_shards(
    *,
    bundle_dir: Path,
    out_dir: Path,
    protected,
    resolver: Any,
    v12_corpus_dir: Path | None = None,
    enrich_v14_binding: bool = False,
) -> dict[str, Any]:
    """Emit embargo-clean binding.parquet (IEDB + Kim2014 + NetMHCstabpan + v14) + other_assays."""
    t0 = time.monotonic()
    bd_path = bundle_dir / "binding.parquet"
    oa_path = bundle_dir / "other_assays.parquet"
    blocked = lru_cache(500000)(protected.is_protected)
    v12_aff_meta, v12_stab_meta = _load_v12_binding_enrichment(v12_corpus_dir)
    if v12_aff_meta or v12_stab_meta:
        print(
            f"[corpus:binding] Loaded Hitlist v12 QC enrichment: "
            f"{len(v12_aff_meta):,} affinity review conflicts, "
            f"{len(v12_stab_meta):,} stability protocol/QC rows",
            flush=True,
        )

    df = pd.read_parquet(bd_path)
    v14_enrich_stats: dict[str, Any] = {}
    if enrich_v14_binding:
        df, v14_enrich_stats = enrich_binding_dataframe_v14(df)
        print(
            f"[corpus:binding] Applied Hitlist v14 in-memory enrichment: "
            f"{v14_enrich_stats.get('base_rows', 0):,} -> "
            f"{v14_enrich_stats.get('enriched_total_rows', len(df)):,} rows "
            f"(+n43_ba={v14_enrich_stats.get('netmhciipan43_ba_novel', 0):,}, "
            f"+jappe={v14_enrich_stats.get('jappe_2020_rows', 0):,}, "
            f"+hladm={v14_enrich_stats.get('expanded_hladm_arms', 0):,}, "
            f"target_excl={v14_enrich_stats.get('target_review_excluded_rows', 0):,})",
            flush=True,
        )
    counts: Counter[str] = Counter()
    cls1_rows: list[dict[str, Any]] = []
    cls2_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    conflict_am = asdict(
        AssayMethod("purified", "competitive", "fluorescence", "protocol_citation_conflict")
    )

    # Pre-pass: study- & per-lab/assay length-aware censoring inference across
    # all valid concentration records in binding.parquet (never overrides explicit
    # inequalities; upgrades statistically confirmed unlabeled ceiling/floor heaps
    # to inclusive `>=` / `<=` bounds and writes a full audit receipt).
    raw_records = cast(list[dict[str, Any]], df.to_dict(orient="records"))
    censor_policy = CensorScreenPolicy.lab_assay_default()
    censor_candidates: list[dict[str, Any]] = []
    seen_iris: set[str] = set()
    for rec in raw_records:
        iri = _s(rec.get("assay_iri"))
        if not iri or iri in seen_iris:
            continue
        if _s(rec.get("response_measured")) not in CONC_RESPONSE_TO_ENDPOINT:
            continue
        qv = rec.get("quantitative_value")
        if qv is None or isinstance(qv, bool):
            continue
        try:
            qv_f = float(qv)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(qv_f) or qv_f <= 0:
            continue
        try:
            reported_measurement(rec)
        except Exception:  # noqa: BLE001
            continue
        seen_iris.add(iri)
        censor_candidates.append(rec)

    t_cs = time.monotonic()
    censor_decisions, censor_audit_panels = screen_censoring(
        censor_candidates, policy=censor_policy
    )
    inferred_decisions = {
        iri: dec
        for iri, dec in censor_decisions.items()
        if dec.status == "inferred_panel_limit" and dec.qualifier is not None
    }
    print(
        f"[corpus:binding] Screened {len(censor_candidates):,} conc rows in "
        f"{time.monotonic() - t_cs:.2f}s -> {len(inferred_decisions):,} inferred bounds "
        f"({Counter(d.qualifier for d in inferred_decisions.values())}), "
        f"{len(censor_decisions) - len(inferred_decisions):,} needs_review",
        flush=True,
    )

    print(f"[corpus:binding] Processing {len(raw_records):,} binding.parquet rows...", flush=True)
    for rec in raw_records:
        counts["raw_binding_rows"] += 1
        if rec.get("has_ptm") is True:
            counts["drop_ptm"] += 1
            continue
        is_mut_row = rec.get("is_mutant_mhc") is True
        src_ds = _s(rec.get("source")).lower()
        ov_status = _s(rec.get("iedb_overlap_status"))
        if (
            src_ds in ("kim2014", "netmhciipan43_ba")
            and ov_status
            and ov_status != "no_iedb_nm_overlap"
        ):
            counts[f"drop_{src_ds}_iedb_overlap"] += 1
            continue
        if src_ds == "netmhcstabpan" and ov_status == "cross_reference_exact_value_overlap_warning":
            counts["drop_stab_iedb_overlap"] += 1
            continue
        # Hard-exclude non-pMHC-dissociation targets (#1718 PMID 22394599 ProImmune REVEAL
        # on-rate half-times t1/2_on; #1223 PMID 22737070 TCR pentamer avidity decay).
        tgt_status = _s(rec.get("target_review_status"))
        tgt_meas = _s(rec.get("measured_complex_target"))
        resp_pre = _s(rec.get("response_measured"))
        pmid_pre_v = rec.get("pmid")
        pmid_pre = (
            str(int(pmid_pre_v))
            if (
                isinstance(pmid_pre_v, (int, float))
                and not isinstance(pmid_pre_v, bool)
                and pmid_pre_v == pmid_pre_v
            )
            else (_s(pmid_pre_v) if pmid_pre_v is not None else "")
        )
        if (
            tgt_status == "non_pmhc_stability_target_excluded"
            or tgt_meas in _NON_PMHC_STABILITY_TARGETS
            or (resp_pre == "half life" and pmid_pre == "22394599")
        ):
            counts["drop_non_pmhc_stability_target"] += 1
            continue
        cls_raw = _s(rec.get("mhc_class"))
        if cls_raw not in ("I", "II", "non-classical"):
            counts["drop_unknown_class"] += 1
            continue
        cls = "II" if cls_raw == "II" else "I"
        pep = _s(rec.get("peptide")).upper()
        if not pep or not AA_SET.issuperset(pep):
            counts["drop_invalid_pep"] += 1
            continue
        if cls == "I" and not (7 <= len(pep) <= 25):
            counts["drop_length"] += 1
            continue
        if cls == "II" and not (9 <= len(pep) <= 40):
            counts["drop_length"] += 1
            continue
        pmid = pmid_pre
        if blocked(pep, cls, pmid):
            counts["drop_embargo"] += 1
            continue

        al = _s(rec.get("mhc_restriction"))
        bag = resolver.resolve_bag(al, cls)
        if not bag:
            counts["drop_unresolved_allele"] += 1
            continue
        is_mut = is_mut_row or ("mutant" in al.lower())
        if is_mut:
            verify_fn = getattr(resolver, "verify_mutant_resolved", None)
            if callable(verify_fn) and not verify_fn(al, cls, bag):
                counts["drop_unverified_mutant_mhc"] += 1
                continue
            counts["admitted_mutant_mhc"] += 1

        resp = _s(rec.get("response_measured"))
        sp_raw = _s(rec.get("mhc_species"))
        sp_norm = _norm_species(sp_raw)
        assay_iri = _s(rec.get("assay_iri"))
        prov_id = _s(rec.get("provenance_id"))
        ref_iri = _s(rec.get("reference_iri"))
        comments = _s(rec.get("assay_comments"))
        method_raw = _s(rec.get("assay_method"))

        ep: str | None = None
        val: float | None = None
        unit = ""
        qual = "="
        am_dict: dict[str, Any] | None = None
        sub_cohort = "standard"
        obs_phys: dict[str, float] = {}
        obs_phys_units: dict[str, str] = {}
        extra_prov: dict[str, Any] = {}

        if resp in CONC_RESPONSE_TO_ENDPOINT and rec.get("quantitative_value") is not None:
            ep = CONC_RESPONSE_TO_ENDPOINT[resp]
            nm = _convert_to_nm(rec.get("quantitative_value"), rec.get("measurement_units"))
            if nm is None:
                counts["drop_bad_conc_value"] += 1
                continue
            val = float(nm)
            unit = "nM"
            censor_dec = inferred_decisions.get(assay_iri) if assay_iri else None
            censor_scope = ""
            try:
                if censor_dec is not None:
                    meas = curated_measurement(rec, censor_dec)
                    censor_scope = str(censor_dec.evidence.get("scope", ""))
                    counts[f"inferred_censor:{meas['effective_qualifier']}:{censor_scope}"] += 1
                else:
                    meas = reported_measurement(rec)
                qual = str(meas["effective_qualifier"])
            except Exception:  # noqa: BLE001
                ineq = _s(rec.get("measurement_inequality"))
                qual = ineq if ineq in ("=", "<", "<=", ">", ">=") else "="
            if "12135423" in comments and ep == "kd":
                am_dict = conflict_am
                sub_cohort = "pmid12135423_kd"
            else:
                am = normalize_assay_method(rec)
                am_dict = asdict(am)
            aff_enr = v12_aff_meta.get(prov_id) if prov_id else None
            if aff_enr is not None:
                mrs = aff_enr.get("method_review_status", "")
                if mrs:
                    extra_prov["method_review_status"] = mrs
                    if "conflict" in mrs and am_dict is not None:
                        am_dict = {**am_dict, "review_status": "protocol_citation_conflict"}
                        counts["flagged_v12_method_conflict"] += 1
        elif resp == _KIM2014_MIXED_RESP and rec.get("quantitative_value") is not None:
            qv_kim = rec.get("quantitative_value")
            if not isinstance(qv_kim, (int, float)) or isinstance(qv_kim, bool):
                counts["drop_bad_conc_value"] += 1
                continue
            nm = _convert_to_nm(float(qv_kim), rec.get("measurement_units"))
            if nm is None:
                counts["drop_bad_conc_value"] += 1
                continue
            ep = "kd_via_ic50"
            val = float(nm)
            unit = "nM"
            ineq = _s(rec.get("measurement_inequality"))
            qual = ineq if ineq in ("=", "<", "<=", ">", ">=") else "="
            am_dict = asdict(AssayMethod("purified", "unknown", "unknown", "database_curated"))
            sub_cohort = (
                "netmhciipan43_ba_mixed_affinity"
                if src_ds == "netmhciipan43_ba"
                else "kim2014_mixed_affinity"
            )
            bp = _s(rec.get("benchmark_partition"))
            if bp:
                extra_prov["benchmark_partition"] = bp
            ces = _s(rec.get("censoring_evidence_status"))
            if ces:
                extra_prov["censoring_evidence_status"] = ces
        elif resp == "half life" and rec.get("quantitative_value") is not None:
            qv = rec.get("quantitative_value")
            stab_status = _s(rec.get("stability_value_status"))
            if (
                isinstance(qv, (int, float))
                and not isinstance(qv, bool)
                and math.isfinite(qv)
                and qv > 0
            ):
                u_raw = _s(rec.get("measurement_units")).lower()
                mult = (
                    60.0
                    if ("hour" in u_raw or u_raw in ("h", "hr", "hrs"))
                    else (1.0 / 60.0 if "sec" in u_raw else 1.0)
                )
                val = float(qv) * mult
                if 1e-3 <= val <= 1e7:
                    ep = "half_life"
                    unit = "min"
                    ineq = _s(rec.get("measurement_inequality"))
                    qual = "<" if ineq in ("<", "<=") else (">" if ineq in (">", ">=") else "=")
                    sub_cohort = (
                        "jappe_2020_half_life"
                        if src_ds == "jappe_2020_thermostability"
                        else "stability_half_life"
                    )
                    am_dict = asdict(normalize_assay_method(rec))
            elif (
                stab_status == "zero_hour_nondetection_or_subthreshold"
                and isinstance(qv, (int, float))
                and not isinstance(qv, bool)
                and math.isfinite(qv)
                and qv == 0.0
            ):
                # Left-censored below SPA 37C assay floor (0.1 h = 6.0 min)
                ep = "half_life"
                val = _NETMHCSTABPAN_FLOOR_MIN
                unit = "min"
                qual = "<"
                sub_cohort = "stability_half_life_subthreshold"
                am_dict = asdict(normalize_assay_method(rec))
                extra_prov["stability_value_status"] = stab_status
        elif resp == "50% dissociation temperature" and rec.get("quantitative_value") is not None:
            qv = rec.get("quantitative_value")
            if (
                isinstance(qv, (int, float))
                and not isinstance(qv, bool)
                and math.isfinite(qv)
                and 0.0 < qv < 120.0
            ):
                ep = "td50"
                val = float(qv)
                unit = "C"
                ineq = _s(rec.get("measurement_inequality"))
                qual = ineq if ineq in ("=", "<", ">") else "="
                sub_cohort = (
                    "jappe_2020_tm" if src_ds == "jappe_2020_thermostability" else "stability_td50"
                )
                am_dict = asdict(normalize_assay_method(rec))
        elif resp == "off rate" and rec.get("quantitative_value") is not None:
            qv = rec.get("quantitative_value")
            if (
                isinstance(qv, (int, float))
                and not isinstance(qv, bool)
                and math.isfinite(qv)
                and qv > 0
            ):
                ep = "koff"
                val = float(qv)
                unit = "1/s"
                ineq = _s(rec.get("measurement_inequality"))
                qual = ineq if ineq in ("=", "<", ">") else "="
                sub_cohort = "stability_koff"
                am_dict = asdict(normalize_assay_method(rec))
        elif resp == "on rate" and rec.get("quantitative_value") is not None:
            qv = rec.get("quantitative_value")
            if (
                isinstance(qv, (int, float))
                and not isinstance(qv, bool)
                and math.isfinite(qv)
                and qv > 0
            ):
                u_raw = _s(rec.get("measurement_units")).lower().replace(" ", "")
                # Hitlist/IEDB `on rate` is typically stored in `nM^-1s^-1` (1/(nM*s));
                # convert explicitly to canonical `1/(M*s)` so Kd = koff / kon holds.
                if "nm" in u_raw:
                    kon_mult = 1e9
                elif "um" in u_raw or "µm" in u_raw or "μm" in u_raw:
                    kon_mult = 1e6
                elif "mm" in u_raw:
                    kon_mult = 1e3
                else:
                    kon_mult = 1.0
                ep = "kon"
                val = float(qv) * kon_mult
                unit = "1/(M*s)"
                ineq = _s(rec.get("measurement_inequality"))
                qual = ineq if ineq in ("=", "<", ">") else "="
                sub_cohort = "kinetics_kon"
                am_dict = asdict(normalize_assay_method(rec))
        elif resp in ("qualitative binding", "MHC binding"):
            qm = _s(rec.get("qualitative_measurement"))
            if qm in POSITIVE_QUAL:
                val = 1.0
            elif qm in NEGATIVE_QUAL:
                val = 0.0
            else:
                counts["drop_qual_label"] += 1
                continue
            ep = "qualitative_binding"
            unit = "binary"
            qual = "="
            sub_cohort = (
                "ht_multiplexed_binding"
                if (resp == "MHC binding" or "multiplexed" in method_raw.lower())
                else "qualitative_binding"
            )
        else:
            counts[f"drop_unsupported_resp:{resp}"] += 1
            continue

        if ep is None or val is None:
            counts["drop_invalid_val"] += 1
            continue

        stab_enr = (
            v12_stab_meta.get(prov_id)
            if (prov_id and ep in ("half_life", "td50", "koff", "kon"))
            else None
        )
        if stab_enr is not None:
            if stab_enr.get("unit_qc_flag"):
                extra_prov["unit_qc_flag"] = stab_enr["unit_qc_flag"]
            if stab_enr.get("assay_protocol"):
                extra_prov["assay_protocol"] = stab_enr["assay_protocol"]
            if stab_enr.get("assay_temperature_c") is not None:
                obs_phys["temperature_c"] = float(stab_enr["assay_temperature_c"])
                obs_phys_units["temperature_c"] = "C"
            if stab_enr.get("assay_ph") is not None:
                obs_phys["ph"] = float(stab_enr["assay_ph"])
                obs_phys_units["ph"] = "pH"

        # Propagate row-level Hitlist >=2.205 stability unit QC, physical covariates & ±HLA-DM
        row_uqc = _s(rec.get("unit_review_status")) or _s(rec.get("unit_qc_flag"))
        if row_uqc and "unit_review_status" not in extra_prov:
            extra_prov["unit_review_status"] = row_uqc
            if row_uqc.startswith("unit_suspect_") and "unit_qc_flag" not in extra_prov:
                extra_prov["unit_qc_flag"] = row_uqc
        row_proto = _s(rec.get("assay_protocol"))
        if row_proto and "assay_protocol" not in extra_prov:
            extra_prov["assay_protocol"] = row_proto
        for rk, ok, ou in (
            ("assay_temperature_c", "temperature_c", "C"),
            ("assay_ph", "ph", "pH"),
        ):
            rv = rec.get(rk)
            if (
                ok not in obs_phys
                and rv is not None
                and not isinstance(rv, bool)
                and not pd.isna(rv)
            ):
                try:
                    rf = float(rv)
                    if math.isfinite(rf):
                        obs_phys[ok] = rf
                        obs_phys_units[ok] = ou
                except (TypeError, ValueError):
                    pass

        cat_ctx = _s(rec.get("catalyst_context")).lower()
        cat_conc_v = rec.get("catalyst_conc_um")
        cat_conc: float | None = None
        if cat_conc_v is not None and not isinstance(cat_conc_v, bool) and not pd.isna(cat_conc_v):
            try:
                cf = float(cat_conc_v)
                if math.isfinite(cf):
                    cat_conc = cf
            except (TypeError, ValueError):
                pass
        if cat_ctx:
            extra_prov["catalyst_context"] = cat_ctx

        bag_sig = ";".join(a for a, _, _ in bag)
        val_r = round(val, 5)
        dk = (cls, ep, pep, bag_sig, val_r, qual, sub_cohort, cat_ctx)
        if dk in seen_keys:
            counts["dedup_binding"] += 1
            continue
        seen_keys.add(dk)

        hid = _short_hash("hl273_bd", cls, ep, pep, bag_sig, val_r, qual, sub_cohort, cat_ctx)
        mhc_dicts = _mhc_bag_dicts(cls, tuple(bag))
        if sp_norm:
            for d in mhc_dicts:
                d["species1"] = sp_norm
                d["species2"] = sp_norm

        ctx_bd = dict(_BASE_CONTEXT_DICT)
        if obs_phys:
            ctx_bd["observation"] = obs_phys
            ctx_bd["observation_units"] = obs_phys_units
        if (
            ep in ("half_life", "td50", "koff", "kon")
            and cls == "II"
            and cat_ctx in ("hla_dm", "none")
        ):
            is_dm_on = cat_ctx == "hla_dm"
            dm_state = "intact" if is_dm_on else "lost"
            dm_act = cat_conc if (is_dm_on and cat_conc is not None) else None
            dm_unit = "uM" if dm_act is not None else None
            ctx_bd["components"] = {
                "HLA-DMA": {
                    "state": dm_state,
                    "activity": dm_act,
                    "unit": dm_unit,
                    "evidence": {
                        "source": "hitlist_stability_context",
                        "catalyst_context": cat_ctx,
                    },
                },
                "HLA-DMB": {
                    "state": dm_state,
                    "activity": dm_act,
                    "unit": dm_unit,
                    "evidence": {
                        "source": "hitlist_stability_context",
                        "catalyst_context": cat_ctx,
                    },
                },
            }
            ctx_bd["processing_pathways"] = {
                "class2_dm_editing": {
                    "state": "present" if is_dm_on else "absent",
                    "evidence": {
                        "source": "hitlist_stability_context",
                        "catalyst_context": cat_ctx,
                    },
                }
            }

        row_d = {
            "observation_id": f"hl273_bd_{cls}_{ep}_{hid}",
            "source": f"hitlist273_binding_cls{cls}",
            "endpoint": ep,
            "peptide": pep,
            "mhc": mhc_dicts,
            "tcr_a": "",
            "tcr_b": "",
            "value": float(val),
            "unit": unit,
            "qualifier": qual,
            "split": "train",
            "group_id": f"pep:{pep}",
            "context": ctx_bd,
            "identity_labels": {},
            "provenance": {
                "study_id": f"pmid:{pmid}"
                if pmid
                else (f"ref:{ref_iri}" if ref_iri else f"bd:{sub_cohort}"),
                "pmid": pmid,
                "source_dataset": src_ds,
                "reference_iri": ref_iri,
                "assay_iri": assay_iri,
                "assay_method_raw": method_raw,
                "response_measured_raw": resp,
                "qualitative_measurement_raw": _s(rec.get("qualitative_measurement")),
                "mhc_species": sp_raw,
                "is_nonclassical": cls_raw == "non-classical",
                "is_mutant_mhc": is_mut,
                "is_allele_bag": len(bag) > 1,
                "sub_cohort": sub_cohort,
                **extra_prov,
                "measurement_lineage": {
                    "namespace": f"hitlist273_binding_cls{cls}",
                    "measurement_id": hid,
                },
            },
            "schema": SCHEMA,
            "quantity_contract": None,
            "value_encoding": "linear",
            "assay_method": am_dict,
        }
        if cls == "I":
            cls1_rows.append(row_d)
        else:
            cls2_rows.append(row_d)
        counts[f"admitted_cls{cls}:{ep}:{sub_cohort}"] += 1

    # Also ingest 100% of embargo-clean other_assays.parquet (ligand presentation + 3D structures)
    if oa_path.is_file():
        oa = pd.read_parquet(oa_path)
        print(
            f"[corpus:other_assays] Processing {len(oa):,} other_assays.parquet rows...", flush=True
        )
        for rec in oa.to_dict(orient="records"):
            counts["raw_other_rows"] += 1
            if rec.get("has_ptm") is True:
                counts["drop_other_ptm"] += 1
                continue
            cls_raw = _s(rec.get("mhc_class"))
            if cls_raw not in ("I", "II", "non-classical"):
                continue
            cls = "II" if cls_raw == "II" else "I"
            pep = _s(rec.get("peptide")).upper()
            if not pep or not AA_SET.issuperset(pep):
                continue
            if cls == "I" and not (7 <= len(pep) <= 25):
                continue
            if cls == "II" and not (9 <= len(pep) <= 40):
                continue
            pmid_v = rec.get("pmid")
            pmid = str(int(pmid_v)) if (pmid_v is not None and not pd.isna(pmid_v)) else ""
            if blocked(pep, cls, pmid):
                counts["drop_other_embargo"] += 1
                continue
            al = _s(rec.get("mhc_restriction"))
            bag = resolver.resolve_bag(al, cls)
            if not bag:
                counts["drop_other_allele"] += 1
                continue
            resp = _s(rec.get("response_measured"))
            qm = _s(rec.get("qualitative_measurement"))
            if qm in POSITIVE_QUAL:
                val = 1.0
            elif qm in NEGATIVE_QUAL:
                val = 0.0
            else:
                continue
            ep = "qualitative_binding"
            sub_cohort = "other_3d_structure" if "3D" in resp else "other_ligand_presentation"
            bag_sig = ";".join(a for a, _, _ in bag)
            dk = (cls, ep, pep, bag_sig, val, "=", sub_cohort)
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            pmid_v = rec.get("pmid")
            pmid = str(int(pmid_v)) if (pmid_v is not None and not pd.isna(pmid_v)) else ""
            hid = _short_hash("hl273_oa", cls, pep, bag_sig, val, sub_cohort)
            sp_raw = _s(rec.get("mhc_species"))
            sp_norm = _norm_species(sp_raw)
            mhc_dicts = _mhc_bag_dicts(cls, tuple(bag))
            if sp_norm:
                for d in mhc_dicts:
                    d["species1"] = sp_norm
                    d["species2"] = sp_norm
            row_d = {
                "observation_id": f"hl273_oa_{cls}_{hid}",
                "source": f"hitlist273_binding_cls{cls}",
                "endpoint": ep,
                "peptide": pep,
                "mhc": mhc_dicts,
                "tcr_a": "",
                "tcr_b": "",
                "value": float(val),
                "unit": "binary",
                "qualifier": "=",
                "split": "train",
                "group_id": f"pep:{pep}",
                "context": dict(_BASE_CONTEXT_DICT),
                "identity_labels": {},
                "provenance": {
                    "study_id": f"pmid:{pmid}" if pmid else f"oa:{sub_cohort}",
                    "pmid": pmid,
                    "response_measured_raw": resp,
                    "mhc_species": sp_raw,
                    "is_nonclassical": cls_raw == "non-classical",
                    "sub_cohort": sub_cohort,
                    "measurement_lineage": {
                        "namespace": f"hitlist273_binding_cls{cls}",
                        "measurement_id": hid,
                    },
                },
                "schema": SCHEMA,
                "quantity_contract": None,
                "value_encoding": "linear",
                "assay_method": None,
            }
            if cls == "I":
                cls1_rows.append(row_d)
            else:
                cls2_rows.append(row_d)
            counts[f"admitted_cls{cls}:{sub_cohort}"] += 1

    meta_cls1 = write_observation_dicts_parquet(
        out_dir / "binding_and_stability_cls1.parquet",
        cls1_rows,
        compact_mhc_catalog=True,
        overwrite=True,
    )
    meta_cls2 = write_observation_dicts_parquet(
        out_dir / "binding_and_stability_cls2.parquet",
        cls2_rows,
        compact_mhc_catalog=True,
        overwrite=True,
    )
    censor_audit_path = out_dir / "censoring_audit.json"
    censor_summary = {
        "policy": asdict(censor_policy),
        "n_screened_conc_rows": len(censor_candidates),
        "n_inferred_bounds": len(inferred_decisions),
        "n_needs_review": len(censor_decisions) - len(inferred_decisions),
        "by_qualifier": dict(Counter(d.qualifier for d in inferred_decisions.values())),
        "by_scope": dict(
            Counter(str(d.evidence.get("scope", "")) for d in inferred_decisions.values())
        ),
        "top_inferred_panels": sorted(
            [
                {
                    "scope": p.get("scope"),
                    "panel": p.get("panel"),
                    "direction": p.get("direction"),
                    "effective_qualifier": p.get("effective_qualifier"),
                    "value_nM": p.get("value_nM"),
                    "exact_heap_rows": p.get("exact_heap_rows"),
                    "panel_rows": p.get("panel_rows"),
                    "same_direction_explicit_bounds": p.get("same_direction_explicit_bounds"),
                    "qualitative_agreement": p.get("qualitative_agreement"),
                }
                for p in censor_audit_panels
                if p.get("status") == "inferred_panel_limit"
            ],
            key=lambda x: -int(x.get("exact_heap_rows") or 0),
        )[:200],
    }
    censor_audit_path.write_text(json.dumps(censor_summary, indent=2), encoding="utf-8")
    return {
        "counts": dict(counts),
        "v14_enrichment": v14_enrich_stats,
        "censoring": {
            "audit_path": str(censor_audit_path.resolve()),
            "n_screened_conc_rows": censor_summary["n_screened_conc_rows"],
            "n_inferred_bounds": censor_summary["n_inferred_bounds"],
            "n_needs_review": censor_summary["n_needs_review"],
            "by_qualifier": censor_summary["by_qualifier"],
            "by_scope": censor_summary["by_scope"],
        },
        "shards": {
            "binding_and_stability_cls1": meta_cls1,
            "binding_and_stability_cls2": meta_cls2,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def _slug_tok(raw: str, default: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    if not s:
        return default
    if not s[0].isalpha():
        s = f"method_{s}"
    return s


def _map_iedb_tcell_track(method_raw: str, resp_raw: str) -> dict[str, str]:
    m = method_raw.strip().lower()
    r = resp_raw.strip().lower()

    if "multimer" in m or "tetramer" in m or "dextramer" in m or "pentamer" in m:
        fam, resp, meth = "pmhc_multimer", "qualitative_binding", "multimer_tetramer"
    elif "cytotox" in r or "killing" in r or "51cr" in m or "chromium" in m:
        fam = "cytotoxicity"
        resp = "cytotoxicity"
        meth = (
            "method_51_chromium"
            if ("51cr" in m or "chromium" in m)
            else _slug_tok(m, "in_vitro_assay")
        )
    elif any(
        k in r
        for k in (
            "ifng",
            "ifn-g",
            "ifn gamma",
            "interferon gamma",
            "tnf",
            "il-2",
            "il2",
            "il-4",
            "il-5",
            "il-10",
            "il-17",
            "granzyme",
            "perforin",
            "cytokine",
            "release",
            "secretion",
        )
    ):
        fam = "soluble_factor_release"
        if "ifn" in r and "gamma" in r or "ifng" in r or "ifn-g" in r:
            resp = "ifng_release"
        elif "tnf" in r:
            resp = "tnfa_release"
        elif "il-2" in r or "il2" in r:
            resp = "il_2_release"
        else:
            resp = _slug_tok(r, "cytokine_release")
        if "elispot" in m:
            meth = "elispot"
        elif "ics" in m or "intracellular" in m:
            meth = "ics"
        elif "elisa" in m:
            meth = "elisa"
        else:
            meth = _slug_tok(m, "in_vitro_assay")
    else:
        fam = "activation_or_proliferation"
        if "prolif" in r:
            resp = "proliferation"
        elif "degran" in r or "cd107" in r:
            resp = "degranulation"
        elif "activ" in r or "aim" in m:
            resp = "activation"
        else:
            resp = _slug_tok(r, "activation")
        if "3h" in m or "thymidine" in m:
            meth = "method_3h_thymidine"
        elif "cfse" in m:
            meth = "cfse"
        elif "biological activity" in m:
            meth = "biological_activity"
        else:
            meth = _slug_tok(m, "biological_activity")
    track = TCellTrack(family=fam, response=resp, method=meth)
    return {"family": track.family, "response": track.response, "method": track.method}


def _infer_coreceptor(effector_name: str, mhc_class: str) -> str:
    e = effector_name.lower()
    has_cd8 = "cd8" in e or "ctl" in e or "cytotoxic" in e
    has_cd4 = "cd4" in e or "helper" in e or "treg" in e
    if has_cd8 and has_cd4:
        return "both"
    if has_cd8:
        return "CD8"
    if has_cd4:
        return "CD4"
    return "unknown"


def _build_tcell_and_tcr_shards(
    *,
    repo_root: Path,
    out_dir: Path,
    protected,
    resolver: FastGrooveResolver,
    flank_idx: dict[tuple[str, str], tuple[str, str, bool, bool, str, str]] | None = None,
) -> dict[str, Any]:
    """Ingest 100% of embargo-clean IEDB + CEDAR + VDJdb + McPAS-TCR + STCRDab T-cell/TCR data."""
    t0 = time.monotonic()
    blocked = lru_cache(500000)(protected.is_protected)
    counts: Counter[str] = Counter()
    cls1_rows: list[dict[str, Any]] = []
    cls2_rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    def _emit_row(
        *,
        cls: str,
        endpoint: str,
        pep: str,
        bag: list[tuple[str, str, str]],
        value: float,
        sp_norm: str | None,
        coreceptor: str,
        tcr_a: str,
        tcr_b: str,
        tcell_track: dict[str, str] | None,
        tcell_intensity: int | None,
        provenance: dict[str, Any],
        dedup_extra: tuple[Any, ...],
    ) -> None:
        bag_sig = ";".join(a for a, _, _ in bag)
        dk = (cls, endpoint, pep, bag_sig, value, tcr_a, tcr_b, dedup_extra)
        if dk in seen_keys:
            counts["dedup_tcell"] += 1
            return
        seen_keys.add(dk)
        hid = _short_hash("tcell", cls, endpoint, pep, bag_sig, value, tcr_a, tcr_b, dedup_extra)
        mhc_dicts = _mhc_bag_dicts(cls, tuple(bag))
        if sp_norm:
            for d in mhc_dicts:
                d["species1"] = sp_norm
                d["species2"] = sp_norm
        flank_hit = None
        if flank_idx:
            flank_hit = flank_idx.get((pep, sp_norm or "")) or flank_idx.get((pep, ""))
        if flank_hit is not None:
            _sn, _sc, _nt, _ct, _pid, _gene = flank_hit
            counts["tcell_flank_enriched"] += 1
        else:
            _sn, _sc, _nt, _ct, _pid, _gene = None, None, None, None, "", ""
        ctx = {
            **_BASE_CONTEXT_DICT,
            "source_n": _sn or None,
            "source_c": _sc or None,
            "n_terminus": _nt,
            "c_terminus": _ct,
            "coreceptor": coreceptor,
            **({"species": {"immune": sp_norm, "repertoire": sp_norm}} if sp_norm else {}),
        }
        provenance = {
            **provenance,
            "measurement_lineage": {
                "namespace": f"full_tcell_tcr_cls{cls}",
                "measurement_id": hid,
            },
        }
        row_d: dict[str, Any] = {
            "observation_id": f"tcell_{cls}_{hid}",
            "source": f"full_tcell_tcr_cls{cls}",
            "endpoint": endpoint,
            "peptide": pep,
            "mhc": mhc_dicts,
            "tcr_a": tcr_a,
            "tcr_b": tcr_b,
            "value": float(value),
            "unit": "binary",
            "qualifier": "=",
            "split": "train",
            "group_id": f"pep:{pep}",
            "context": ctx,
            "identity_labels": {},
            "provenance": provenance,
            "schema": SCHEMA,
            "quantity_contract": None,
            "value_encoding": "linear",
            "assay_method": None,
        }
        if tcell_track is not None:
            row_d["tcell_track"] = tcell_track
        if tcell_intensity is not None:
            row_d["tcell_intensity"] = tcell_intensity
        if cls == "I":
            cls1_rows.append(row_d)
        else:
            cls2_rows.append(row_d)
        counts[f"admitted_cls{cls}:{provenance.get('sub_source')}:{endpoint}"] += 1

    # 1 & 2. IEDB (`tcell_full_v3.zip`, 567k) + CEDAR (`cedar_tcell_full_v3.zip`, 151k)
    for zrel, sub_src in (
        ("data/iedb/tcell_full_v3.zip", "iedb_tcell_v3"),
        ("data/iedb/cedar_tcell_full_v3.zip", "cedar_tcell_v3"),
    ):
        zp = repo_root / zrel
        if not zp.is_file():
            continue
        print(f"[corpus:tcell] Reading {zrel}...", flush=True)
        with zipfile.ZipFile(zp) as zf:
            with zf.open(zf.namelist()[0]) as fh:
                reader = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))
                h1 = next(reader)
                h2 = next(reader)
                cols_map = {
                    f"{a.strip()}|{b.strip()}": idx for idx, (a, b) in enumerate(zip(h1, h2))
                }

                def _ci(
                    name: str,
                    fallback: int,
                    _cols_map: dict[str, int] = cols_map,
                ) -> int:
                    return _cols_map.get(name, fallback)

                i_pmid = _ci("Reference|PMID", 3)
                i_obj = _ci("Epitope|Object Type", 10)
                i_pep = _ci("Epitope|Name", 11)
                i_mod = _ci("Epitope|Modifications", 14)
                i_host = _ci("Host|Name", 44)
                i_host_mhc = _ci("Host|MHC Present", 50)
                i_dis = _ci("1st in vivo Process|Disease", 52)
                i_meth = _ci("Assay|Method", 119)
                i_resp = _ci("Assay|Response measured", 120)
                i_qual = _ci("Assay|Qualitative Measurement", 123)
                i_ntest = _ci("Assay|Number of Subjects Tested", 126)
                i_npos = _ci("Assay|Number of Subjects Positive", 127)
                i_eff_tis = _ci("Effector Cell|Source Tissue", 130)
                i_eff_name = _ci("Effector Cell|Name", 132)
                i_mhc_name = _ci("MHC Restriction|Name", 142)
                i_mhc_cls = _ci("MHC Restriction|Class", 146)

                for row in reader:
                    counts[f"raw:{sub_src}"] += 1
                    if len(row) <= i_mhc_cls:
                        continue
                    if row[i_obj].strip().lower() != "linear peptide":
                        continue
                    if row[i_mod].strip():
                        counts[f"drop_ptm:{sub_src}"] += 1
                        continue
                    pep = row[i_pep].strip().upper()
                    if not pep or not AA_SET.issuperset(pep):
                        continue
                    cls_raw = row[i_mhc_cls].strip().upper()
                    if cls_raw not in ("I", "II"):
                        continue
                    mhc_raw = row[i_mhc_name].strip()
                    # Guard against occasional IEDB class-column typos BEFORE embargo screening
                    # so mis-tagged Class II rows are screened against Class II holdouts.
                    if cls_raw == "I" and any(
                        tok in mhc_raw.upper()
                        for tok in ("HLA-DP", "HLA-DQ", "HLA-DR", "H2-IA", "H2-IE")
                    ):
                        cls_raw = "II"
                    if cls_raw == "I" and not (7 <= len(pep) <= 25):
                        continue
                    if cls_raw == "II" and not (9 <= len(pep) <= 40):
                        continue
                    pmid = row[i_pmid].strip()
                    if blocked(pep, cls_raw, pmid):
                        counts[f"drop_embargo:{sub_src}"] += 1
                        continue

                    qm = row[i_qual].strip()
                    intensity: int | None = None
                    if qm == "Positive-Low":
                        val, intensity = 1.0, 0
                    elif qm == "Positive-Intermediate":
                        val, intensity = 1.0, 1
                    elif qm == "Positive-High":
                        val, intensity = 1.0, 2
                    elif qm == "Positive":
                        val = 1.0
                    elif qm == "Negative":
                        val = 0.0
                    else:
                        continue

                    host_mhc = row[i_host_mhc].strip()
                    bag, _ = resolver.resolve_allele_set(
                        mhc_raw.replace(",", ";"),
                        cls_raw,
                        restriction=mhc_raw,
                        max_alleles=16,
                    )
                    if not bag and host_mhc:
                        bag, _ = resolver.resolve_allele_set(
                            host_mhc.replace(",", ";"),
                            cls_raw,
                            max_alleles=16,
                        )
                    if not bag:
                        counts[f"drop_allele:{sub_src}"] += 1
                        continue

                    track = _map_iedb_tcell_track(row[i_meth], row[i_resp])
                    corec = _infer_coreceptor(row[i_eff_name], cls_raw)
                    sp_norm = _norm_species(row[i_host])
                    _emit_row(
                        cls=cls_raw,
                        endpoint="tcell_response",
                        pep=pep,
                        bag=bag,
                        value=val,
                        sp_norm=sp_norm,
                        coreceptor=corec,
                        tcr_a="",
                        tcr_b="",
                        tcell_track=track,
                        tcell_intensity=intensity,
                        provenance={
                            "sub_source": sub_src,
                            "study_id": f"pmid:{pmid}" if pmid else sub_src,
                            "pmid": pmid,
                            "host": row[i_host].strip(),
                            "disease": row[i_dis].strip(),
                            "effector_tissue": row[i_eff_tis].strip(),
                            "effector_name": row[i_eff_name].strip(),
                            "subjects_tested": row[i_ntest].strip(),
                            "subjects_positive": row[i_npos].strip(),
                            "mhc_restriction_raw": mhc_raw,
                        },
                        dedup_extra=(
                            pmid,
                            track["family"],
                            track["response"],
                            track["method"],
                            intensity,
                        ),
                    )

    # 3. VDJdb (`data/vdjdb/vdjdb.txt`, 226k rows -> paired alpha/beta by complex.id)
    vdj_path = repo_root / "data/vdjdb/vdjdb.txt"
    if vdj_path.is_file():
        print("[corpus:tcell] Reading data/vdjdb/vdjdb.txt...", flush=True)
        complex_groups: dict[str, dict[str, Any]] = {}
        unpaired: list[dict[str, Any]] = []
        with vdj_path.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                counts["raw:vdjdb"] += 1
                cid = (row.get("complex.id") or "0").strip()
                gene = (row.get("gene") or "").strip().upper()
                cdr3 = (row.get("cdr3") or "").strip().upper()
                if cdr3 and not AA_SET.issuperset(cdr3):
                    cdr3 = ""
                if cid and cid != "0":
                    g = complex_groups.setdefault(
                        cid,
                        {"row": row, "TRA": "", "TRB": "", "trav": "", "trbv": ""},
                    )
                    if gene == "TRA" and cdr3:
                        g["TRA"] = cdr3
                        g["trav"] = (row.get("v.segm") or "").strip()
                    elif gene == "TRB" and cdr3:
                        g["TRB"] = cdr3
                        g["trbv"] = (row.get("v.segm") or "").strip()
                else:
                    unpaired.append(
                        {
                            "row": row,
                            "TRA": cdr3 if gene == "TRA" else "",
                            "TRB": cdr3 if gene == "TRB" else "",
                            "trav": (row.get("v.segm") or "").strip() if gene == "TRA" else "",
                            "trbv": (row.get("v.segm") or "").strip() if gene == "TRB" else "",
                        }
                    )

        for rec in [*complex_groups.values(), *unpaired]:
            row = rec["row"]
            tcr_a, tcr_b = rec["TRA"], rec["TRB"]
            if not (tcr_a or tcr_b):
                continue
            pep = (row.get("antigen.epitope") or "").strip().upper()
            if not pep or not AA_SET.issuperset(pep):
                continue
            cls_raw = "II" if "II" in (row.get("mhc.class") or "").upper() else "I"
            if cls_raw == "I" and not (7 <= len(pep) <= 25):
                continue
            if cls_raw == "II" and not (9 <= len(pep) <= 40):
                continue
            ref = (row.get("reference.id") or "").strip()
            pmid = ref.replace("PMID:", "").strip() if ref.startswith("PMID:") else ""
            if blocked(pep, cls_raw, pmid):
                counts["drop_embargo:vdjdb"] += 1
                continue
            mhc_a = (row.get("mhc.a") or "").strip()
            mhc_b = (row.get("mhc.b") or "").strip()
            al_str = (
                f"{mhc_a}/{mhc_b}"
                if (cls_raw == "II" and mhc_a and mhc_b and "B2M" not in mhc_b.upper())
                else mhc_a
            )
            bag = resolver.resolve_bag(al_str, cls_raw)
            if not bag:
                counts["drop_allele:vdjdb"] += 1
                continue
            sp_norm = _norm_species(row.get("species"))
            _emit_row(
                cls=cls_raw,
                endpoint="tcell_response",
                pep=pep,
                bag=bag,
                value=1.0,
                sp_norm=sp_norm,
                coreceptor="CD8" if cls_raw == "I" else "CD4",
                tcr_a=tcr_a,
                tcr_b=tcr_b,
                tcell_track={
                    "family": "pmhc_multimer",
                    "response": "qualitative_binding",
                    "method": "multimer_tetramer",
                },
                tcell_intensity=None,
                provenance={
                    "sub_source": "vdjdb",
                    "study_id": ref or "vdjdb",
                    "pmid": ref.replace("PMID:", ""),
                    "vdjdb_score": (row.get("vdjdb.score") or "").strip(),
                    "antigen_species": (row.get("antigen.species") or "").strip(),
                    "antigen_gene": (row.get("antigen.gene") or "").strip(),
                    "trav": rec["trav"],
                    "trbv": rec["trbv"],
                },
                dedup_extra=("vdjdb",),
            )

    # 4. McPAS-TCR (`data/mcpas/McPAS-TCR.csv`, 20k rows)
    mcpas_path = repo_root / "data/mcpas/McPAS-TCR.csv"
    if mcpas_path.is_file():
        print("[corpus:tcell] Reading data/mcpas/McPAS-TCR.csv...", flush=True)
        with mcpas_path.open("r", encoding="latin1", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                counts["raw:mcpas"] += 1
                pep = (row.get("Epitope.peptide") or "").strip().upper()
                if not pep or not AA_SET.issuperset(pep):
                    continue
                tcr_a = (row.get("CDR3.alpha.aa") or "").strip().upper()
                tcr_b = (row.get("CDR3.beta.aa") or "").strip().upper()
                if not AA_SET.issuperset(tcr_a):
                    tcr_a = ""
                if not AA_SET.issuperset(tcr_b):
                    tcr_b = ""
                if not (tcr_a or tcr_b):
                    continue
                mhc_raw = (row.get("MHC") or "").strip()
                if not mhc_raw:
                    continue
                tcell_type = (row.get("T.Cell.Type") or "").strip().upper()
                cls_raw = (
                    "II"
                    if (
                        "CD4" in tcell_type
                        or any(
                            x in mhc_raw.upper()
                            for x in ("DR", "DQ", "DP", "I-A", "I-E", "H2-IA", "H2-IE")
                        )
                    )
                    else "I"
                )
                if cls_raw == "I" and not (7 <= len(pep) <= 25):
                    continue
                if cls_raw == "II" and not (9 <= len(pep) <= 40):
                    continue
                pmid = (row.get("PubMed.ID") or "").strip()
                if blocked(pep, cls_raw, pmid):
                    counts["drop_embargo:mcpas"] += 1
                    continue
                bag = resolver.resolve_bag(mhc_raw, cls_raw)
                if not bag:
                    counts["drop_allele:mcpas"] += 1
                    continue
                sp_norm = _norm_species(row.get("Species"))
                _emit_row(
                    cls=cls_raw,
                    endpoint="tcell_response",
                    pep=pep,
                    bag=bag,
                    value=1.0,
                    sp_norm=sp_norm,
                    coreceptor="CD4" if cls_raw == "II" else "CD8",
                    tcr_a=tcr_a,
                    tcr_b=tcr_b,
                    tcell_track={
                        "family": "pmhc_multimer",
                        "response": "qualitative_binding",
                        "method": "multimer_tetramer",
                    },
                    tcell_intensity=None,
                    provenance={
                        "sub_source": "mcpas_tcr",
                        "study_id": f"pmid:{pmid}" if pmid else "mcpas_tcr",
                        "pmid": pmid,
                        "category": (row.get("Category") or "").strip(),
                        "pathology": (row.get("Pathology") or "").strip(),
                        "tissue": (row.get("Tissue") or "").strip(),
                    },
                    dedup_extra=("mcpas",),
                )

    meta_cls1 = write_observation_dicts_parquet(
        out_dir / "tcell_and_tcr_cls1.parquet",
        cls1_rows,
        compact_mhc_catalog=True,
        overwrite=True,
    )
    meta_cls2 = write_observation_dicts_parquet(
        out_dir / "tcell_and_tcr_cls2.parquet",
        cls2_rows,
        compact_mhc_catalog=True,
        overwrite=True,
    )
    return {
        "counts": dict(counts),
        "shards": {
            "tcell_and_tcr_cls1": meta_cls1,
            "tcell_and_tcr_cls2": meta_cls2,
        },
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def _stage_host_proteome_and_thymic_index(
    *,
    bundle_dir: Path,
    out_dir: Path,
    repo_root: Path,
    hitlist_version: str,
) -> dict[str, Any]:
    """Stage matching mapping-generation `host_protein_sequences.parquet` (#180) and build
    `human_thymic_index_v1.npz` (`HumanThymicIndex`) from reviewed human host sequences.
    """
    from presto.models.thymic_tolerance import HumanThymicIndex

    t0 = time.monotonic()
    src_prot = bundle_dir / "host_protein_sequences.parquet"
    if not src_prot.is_file():
        return {"status": "missing_host_protein_sequences"}

    dst_prot = out_dir / "host_protein_sequences.parquet"
    shutil.copy2(src_prot, dst_prot)
    pf = pq.ParquetFile(dst_prot)
    tbl = pq.read_table(dst_prot, columns=["proteome_id", "sequence"])
    prots = tbl.column("proteome_id").to_pylist()
    seqs = tbl.column("sequence").to_pylist()
    human_seqs = [
        str(s).strip().upper()
        for pid, s in zip(prots, seqs)
        if s and pid and ("homo" in str(pid).lower() or "human" in str(pid).lower())
    ]

    thymic_out = out_dir / "human_thymic_index_v1.npz"
    ref_out = repo_root / "data" / "reference" / "human_thymic_index_v1.npz"
    thymic_info: dict[str, Any] = {"n_human_proteins": len(human_seqs)}
    if human_seqs:
        idx = HumanThymicIndex.from_sequences(
            human_seqs,
            source_label=f"hitlist_{hitlist_version}_homo_sapiens",
        )
        idx.save(thymic_out)
        ref_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(thymic_out, ref_out)
        thymic_info["out_path"] = str(thymic_out)
        thymic_info["repo_ref_path"] = str(ref_out)
        thymic_info["bytes"] = thymic_out.stat().st_size
    print(
        f"[corpus:host] Staged host_protein_sequences.parquet ({pf.metadata.num_rows:,} total, "
        f"{len(human_seqs):,} human) + human_thymic_index_v1.npz in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {
        "status": "staged",
        "host_protein_sequences_path": str(dst_prot),
        "n_total_proteins": int(pf.metadata.num_rows),
        "thymic_index": thymic_info,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument(
        "--v12-corpus-dir",
        type=Path,
        default=None,
        help=(
            "Optional Hitlist training_corpus/v12 directory for reviewed method-conflict "
            "and stability QC/temperature/pH enrichment (auto-detected if present)."
        ),
    )
    parser.add_argument("--embargo-dir", type=Path, default=Path("/tmp/presto-v41-embargo"))
    parser.add_argument("--panels-dir", type=Path, default=Path("/tmp/presto-v41-omni-validation"))
    parser.add_argument(
        "--split-v2-dir",
        type=Path,
        default=None,
        help=(
            "Optional class-separated disjoint held-out split v2 directory "
            "(replaces legacy sealed-identity-embargo)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/2026-12-03_full-hitlist273-parquet"),
    )
    parser.add_argument(
        "--only-binding",
        action="store_true",
        help=(
            "Rebuild only binding_and_stability_cls{1,2}.parquet + censoring_audit.json "
            "and patch existing corpus_receipt.json in place (leaves MS & T-cell shards untouched)."
        ),
    )
    args = parser.parse_args(argv)

    t_all = time.monotonic()
    repo_root = Path(__file__).resolve().parents[1]
    import importlib.metadata

    import hitlist

    hitlist_ver = getattr(hitlist, "__version__", None) or importlib.metadata.version("hitlist")
    bundle_dir = args.bundle_dir or Path(
        hitlist.bundle_path() if hasattr(hitlist, "bundle_path") else hitlist.latest_bundle()
    )
    v12_corpus_dir = args.v12_corpus_dir
    if v12_corpus_dir is None:
        for cand_ver in ("v13", "v12"):
            cand_dir = Path.home() / ".hitlist" / "training_corpus" / cand_ver
            if cand_dir.is_dir():
                v12_corpus_dir = cand_dir
                break
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[corpus] Building zero-cap ZSTD Parquet corpus from hitlist={hitlist_ver} "
        f"({bundle_dir}) -> {args.out_dir} (only_binding={args.only_binding})",
        flush=True,
    )
    (protected, prot_meta), panels = _load_protected(
        args.embargo_dir, args.panels_dir, args.split_v2_dir
    )
    print(
        f"[corpus] Protected index: {prot_meta['n_unique_protected_peptides']:,} unique peptides "
        f"({len(panels)} panels + sealed TEST; test_accessed={prot_meta['test_accessed']})",
        flush=True,
    )

    resolver = FastGrooveResolver(None)
    if args.only_binding:
        bd_res = _build_binding_and_other_shards(
            bundle_dir=bundle_dir,
            out_dir=args.out_dir,
            protected=protected,
            resolver=resolver,
            v12_corpus_dir=v12_corpus_dir,
        )
        receipt_path = args.out_dir / "corpus_receipt.json"
        receipt = (
            json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt_path.is_file()
            else {
                "schema": "presto.full_hitlist_parquet_corpus.v1",
                "test_accessed": False,
                "protected_meta": prot_meta,
            }
        )
        receipt["binding_hitlist_version"] = hitlist_ver
        receipt["binding_bundle_dir"] = str(bundle_dir.resolve())
        receipt["binding_and_stability"] = bd_res
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
        print(
            f"\n[corpus] ONLY-BINDING DONE in {round(time.monotonic() - t_all, 1)}s -> "
            f"{receipt_path}",
            flush=True,
        )
        for sname, smeta in bd_res["shards"].items():
            p = Path(smeta["path"])
            mb = p.stat().st_size / (1024 * 1024)
            print(
                f"  {sname:32s}: {smeta['rows']:9,d} rows | {mb:7.1f} MB | "
                f"mhc_catalog={smeta['mhc_catalog_size']:5d} | counts={smeta['counts']}",
                flush=True,
            )
        return
    print(
        "[corpus] Loading line_expression (31 APM genes) + samples + primary_flanks...",
        flush=True,
    )
    line_apm_expr = _build_line_apm_expression(bundle_dir)
    sample_cache = _build_sample_context_cache(bundle_dir, line_apm_expr)
    flank_idx = _build_primary_flanks_index(bundle_dir)
    print(
        f"[corpus] Context caches ready: {len(line_apm_expr)} line_keys w/ APM TPMs, "
        f"{len(sample_cache):,} samples, {len(flank_idx):,} primary_flanks entries",
        flush=True,
    )

    ms_res = _build_ms_shards(
        bundle_dir=bundle_dir,
        out_dir=args.out_dir,
        protected=protected,
        resolver=resolver,
        sample_cache=sample_cache,
        flank_idx=flank_idx,
    )
    del sample_cache, line_apm_expr

    bd_res = _build_binding_and_other_shards(
        bundle_dir=bundle_dir,
        out_dir=args.out_dir,
        protected=protected,
        resolver=resolver,
        v12_corpus_dir=v12_corpus_dir,
    )

    tcell_res = _build_tcell_and_tcr_shards(
        repo_root=repo_root,
        out_dir=args.out_dir,
        protected=protected,
        resolver=resolver,
        flank_idx=flank_idx,
    )
    del flank_idx

    host_res = _stage_host_proteome_and_thymic_index(
        bundle_dir=bundle_dir,
        out_dir=args.out_dir,
        repo_root=repo_root,
        hitlist_version=hitlist_ver,
    )

    receipt = {
        "schema": "presto.full_hitlist_parquet_corpus.v1",
        "hitlist_version": hitlist_ver,
        "bundle_dir": str(bundle_dir.resolve()),
        "test_accessed": False,
        "protected_meta": prot_meta,
        "host_proteome": host_res,
        "ms": ms_res,
        "binding_and_stability": bd_res,
        "tcell_and_tcr": tcell_res,
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    receipt_path = args.out_dir / "corpus_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\n[corpus] DONE in {receipt['total_elapsed_s']}s -> {receipt_path}", flush=True)
    for _sec_name, sec in (
        ("ms", ms_res),
        ("binding_and_stability", bd_res),
        ("tcell_and_tcr", tcell_res),
    ):
        for sname, smeta in sec["shards"].items():
            p = Path(smeta["path"])
            mb = p.stat().st_size / (1024 * 1024)
            print(
                f"  {sname:32s}: {smeta['rows']:9,d} rows | {mb:7.1f} MB | "
                f"mhc_catalog={smeta['mhc_catalog_size']:5d} | counts={smeta['counts']}",
                flush=True,
            )


from presto.data.modular_sources import (  # noqa: E402, F401
    CANONICAL_CORPUS_SHARDS,
    compute_joint_class_stratum_weights,
    discover_corpus_sources,
)

if __name__ == "__main__":
    main()
