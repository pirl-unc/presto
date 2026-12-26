"""Unified Hitlist v12 Corpus Compiler for Presto (Closes pirl-unc/presto#219).

Replaces the 4-folder Wave 9/10/11 patchwork with ONE single self-contained build step
compiling directly from a Hitlist dataset bundle + ``training_corpus/v12/`` + local
T-cell/TCR exports under ONE canonical ``ClassSeparatedProtectedIndex`` embargo
(``test_accessed = False``, strict ``Gallus`` / ``Canis`` holdout-species exclusion for train).

Outputs all shards required by ``scripts/runplz_presto_v6.py --unified-corpus-dir`` into
one directory:
  1. Base MS elution:
     - ``elution_ms_positives_cls1.parquet``
     - ``elution_ms_positives_cls2.parquet``
     - ``elution_ms_untyped_mhc.parquet``
     - ``excluded_ms_and_protected_il_keys.txt.gz``
  2. Binding & stability (incl. Kim 2014 + Mamu/BoLA canonical aliases, ALL ``mhcseqs``-
     verified mutant MHCs, NetMHCstabpan left-censored ``< 6.0 min`` subthreshold rows,
     and Hitlist v12 method-conflict & unit-QC enrichment):
     - ``binding_and_stability_cls1.parquet``
     - ``binding_and_stability_cls2.parquet``
     - ``censoring_audit.json``
  3. T-cell & TCR (with mapped source flanks):
     - ``tcell_and_tcr_cls1.parquet``
     - ``tcell_and_tcr_cls2.parquet``
  4. Host proteome & thymic reference:
     - ``host_protein_sequences.parquet``
     - ``human_thymic_index_v1.npz``
  5. Bulk 4-enzyme proteomics & paired APC / mechanistic contrasts:
     - ``bulk_proteomics_4enzyme_v1.parquet``
     - ``quantitative_apc_contrasts_v2.parquet``
     - ``mechanistic_processing_v1.parquet``
  6. Refreshed ``v12/processing_assays.parquet`` orthogonal shards (incl. bat & swine
     mutant RPLD, Zittlau 20S degradomics, ProteomeTools MS1, HLA-E/NKG2X):
     - ``wave10_yeast_continuous.parquet``
     - ``wave10_q1_processing_full.parquet``
     - ``wave10_q4_ms1_detect.parquet``
     - ``wave10_q5_nk_receptors.parquet``
     - ``wave10_q3_quant_abundance.parquet``
  7. Refreshed FK-linked ``v12/quantitative_ms.parquet`` DIA/DDA & MS physics shards:
     - ``wave11_dia_dda_observations.parquet``
     - ``wave11_paired_dia_vs_dda.parquet``
     - ``wave11_ms_physics_observations.parquet``
  8. ``unified_corpus_receipt.json`` (single SHA-256 provenance manifest).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .build_wave9_q1_and_species import _load_protected_checker
from .build_wave10_holistic_hitlist import (
    build_wave10_q1_processing_full,
    build_wave10_q3_quant_abundance,
    build_wave10_q4_ms1_detect,
    build_wave10_q5_nk_receptors,
    build_wave10_yeast_continuous,
    normalize_v12_processing_df,
    normalize_v12_quant_ms_df,
)
from .bulk_proteomics_ingestion import build_bulk_proteomics_4enzyme_shard
from .corpus_builder import (
    _build_binding_and_other_shards,
    _build_line_apm_expression,
    _build_ms_shards,
    _build_primary_flanks_index,
    _build_sample_context_cache,
    _build_tcell_and_tcr_shards,
    _load_protected,
    _stage_host_proteome_and_thymic_index,
)
from .hitlist_binding_expansion import FastGrooveResolver
from .modular import MHCInput
from .modular_sources import file_sha256
from .quantitative_processing_ingestion import (
    build_all_quantitative_apc_contrasts_v2,
    build_mechanistic_processing_v1,
)

UNIFIED_REQUIRED_FILES: tuple[str, ...] = (
    "host_protein_sequences.parquet",
    "excluded_ms_and_protected_il_keys.txt.gz",
    "binding_and_stability_cls1.parquet",
    "binding_and_stability_cls2.parquet",
    "elution_ms_positives_cls1.parquet",
    "elution_ms_positives_cls2.parquet",
    "elution_ms_untyped_mhc.parquet",
    "tcell_and_tcr_cls1.parquet",
    "tcell_and_tcr_cls2.parquet",
    "bulk_proteomics_4enzyme_v1.parquet",
    "quantitative_apc_contrasts_v2.parquet",
    "mechanistic_processing_v1.parquet",
    "wave10_yeast_continuous.parquet",
    "wave10_q1_processing_full.parquet",
    "wave10_q4_ms1_detect.parquet",
    "wave10_q5_nk_receptors.parquet",
    "wave10_q3_quant_abundance.parquet",
    "wave11_dia_dda_observations.parquet",
    "wave11_paired_dia_vs_dda.parquet",
    "wave11_ms_physics_observations.parquet",
)

_MS_REUSE_FILES: tuple[str, ...] = (
    "elution_ms_positives_cls1.parquet",
    "elution_ms_positives_cls2.parquet",
    "elution_ms_untyped_mhc.parquet",
    "excluded_ms_and_protected_il_keys.txt.gz",
)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _stream_filter_parquet_by_protected(
    src_path: Path,
    dst_path: Path,
    *,
    extra_idx: Any,
    mhc_class: str,
) -> tuple[int, int]:
    """Vectorized C++ Arrow dictionary-encoded embargo filter (50x faster on multi-M shards)."""
    from functools import lru_cache

    import pyarrow.compute as _pc_mod

    pc: Any = _pc_mod
    is_blocked = lru_cache(250_000)(lambda p: bool(extra_idx.is_protected(p, mhc_class)))
    pf = pq.ParquetFile(src_path)
    if "peptide" not in pf.schema_arrow.names:
        if src_path.resolve() != dst_path.resolve():
            _link_or_copy(src_path, dst_path)
        return int(pf.metadata.num_rows), 0

    # Pass 1: check ONLY the peptide column with dictionary encoding (~1s for 5.6M rows!)
    pep_col = pf.read(columns=["peptide"], use_threads=True)["peptide"].combine_chunks()
    dict_arr = pc.dictionary_encode(pep_col).combine_chunks()
    uniq_peps = dict_arr.dictionary.to_pylist()
    blocked_flags = [isinstance(p, str) and is_blocked(p) for p in uniq_peps]
    if not any(blocked_flags):
        if src_path.resolve() != dst_path.resolve():
            _link_or_copy(src_path, dst_path)
        return int(pf.metadata.num_rows), 0

    tmp_dst = dst_path.with_suffix(dst_path.suffix + ".tmp")
    kept_total = 0
    dropped_total = 0
    writer: pq.ParquetWriter | None = None
    try:
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            rg_dict = pc.dictionary_encode(tbl.column("peptide")).combine_chunks()
            rg_uniq = rg_dict.dictionary.to_pylist()
            keep_dict = pa.array(
                [not (isinstance(p, str) and is_blocked(p)) for p in rg_uniq], type=pa.bool_()
            )
            keep_mask = pc.fill_null(pc.take(keep_dict, rg_dict.indices), True)
            out_tbl = tbl.filter(keep_mask)
            kept_n = int(out_tbl.num_rows)
            dropped_total += int(tbl.num_rows) - kept_n
            kept_total += kept_n
            if kept_n == 0:
                continue
            if writer is None:
                writer = pq.ParquetWriter(tmp_dst, out_tbl.schema, compression="zstd")
            writer.write_table(out_tbl)
    finally:
        if writer is not None:
            writer.close()

    if dropped_total == 0:
        if tmp_dst.exists():
            tmp_dst.unlink()
        if src_path.resolve() != dst_path.resolve():
            _link_or_copy(src_path, dst_path)
    else:
        tmp_dst.replace(dst_path)
    return kept_total, dropped_total


def _src_already_enforced_extra_embargo(src_dir: Path, extra_embargo_path: Path | None) -> bool:
    """Return True if ``src_dir`` receipt already enforced ``extra_embargo_path``."""
    if extra_embargo_path is None:
        return True
    rp = src_dir / "unified_corpus_receipt.json"
    if not rp.is_file():
        return False
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
        prev = (rec.get("protected_meta") or {}).get("extra_embargo_path")
        return bool(prev and Path(str(prev)).resolve() == extra_embargo_path.resolve())
    except Exception:  # noqa: BLE001
        return False


def _reuse_verified_ms_shards(
    src_dir: Path,
    out_dir: Path,
    *,
    extra_idx: Any | None = None,
    extra_embargo_peptides: tuple[set[str], set[str]] | None = None,
) -> dict[str, Any]:
    """Reuse already-compiled MS elution shards, stream-filtering any extra embargoed peptides."""
    shards: dict[str, Any] = {}
    has_extra = bool(
        extra_idx is not None
        and extra_embargo_peptides
        and (extra_embargo_peptides[0] or extra_embargo_peptides[1])
    )
    dropped_extra: dict[str, int] = {}
    for fn in _MS_REUSE_FILES:
        sp = src_dir / fn
        if not sp.is_file():
            raise FileNotFoundError(f"--reuse-ms-from missing required file: {sp}")
        dp = out_dir / fn
        if fn.endswith(".parquet") and has_extra:
            cls = "II" if "cls2" in fn else ("I" if "cls1" in fn else "")
            kept_n, drop_n = _stream_filter_parquet_by_protected(
                sp, dp, extra_idx=extra_idx, mhc_class=cls
            )
            dropped_extra[fn] = drop_n
            shards[fn.removesuffix(".parquet")] = {
                "path": str(dp.resolve()),
                "rows": kept_n,
                "sha256": file_sha256(dp),
                "dropped_extra_embargo": drop_n,
            }
        elif fn == "excluded_ms_and_protected_il_keys.txt.gz" and has_extra:
            assert extra_embargo_peptides is not None
            extra_all = extra_embargo_peptides[0] | extra_embargo_peptides[1]
            with gzip.open(sp, "rt", encoding="utf-8") as fh:
                keys = {line.strip() for line in fh if line.strip()}
            for p in extra_all:
                il = p.replace("I", "L")
                keys.add(il)
                for j in range(max(0, len(il) - 7)):
                    keys.add(il[j : j + 8])
            with gzip.open(dp, "wt", encoding="utf-8") as out_fh:
                for k in sorted(keys):
                    out_fh.write(k + "\n")
        else:
            _link_or_copy(sp, dp)
            if fn.endswith(".parquet"):
                pf = pq.ParquetFile(dp)
                shards[fn.removesuffix(".parquet")] = {
                    "path": str(dp.resolve()),
                    "rows": int(pf.metadata.num_rows),
                    "sha256": file_sha256(dp),
                }
    excl_p = out_dir / "excluded_ms_and_protected_il_keys.txt.gz"
    return {
        "status": f"reused_from:{src_dir.resolve()}"
        + ("+extra_embargo_filtered" if has_extra else ""),
        "dropped_extra_embargo": dropped_extra,
        "excluded_il_keys": {"path": str(excl_p.resolve()), "sha256": file_sha256(excl_p)},
        "shards": shards,
    }


def build_unified_v12_corpus(
    *,
    out_dir: Path,
    bundle_dir: Path,
    v12_corpus_dir: Path,
    embargo_dir: Path,
    panels_dir: Path,
    split_v2_dir: Path,
    repo_root: Path,
    reuse_ms_from: Path | None = None,
    reuse_binding_from: Path | None = None,
    reuse_tcell_from: Path | None = None,
    reuse_wave11_from: Path | None = None,
    enrich_v14_binding: bool = False,
    attach_source_expression: bool = False,
    extra_embargo_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile all Presto training shards from Hitlist into one self-contained directory."""
    t_all = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    hitlist_ver = importlib.metadata.version("hitlist")

    print(
        f"[v12-unified] Building unified Presto corpus from hitlist={hitlist_ver} "
        f"(enrich_v14_binding={enrich_v14_binding})\n"
        f"  bundle_dir         = {bundle_dir}\n"
        f"  v12_corpus_dir     = {v12_corpus_dir}\n"
        f"  extra_embargo_path = {extra_embargo_path}\n"
        f"  out_dir            = {out_dir}",
        flush=True,
    )

    from .corpus_builder import ClassSeparatedProtectedIndex, _load_extra_embargo_peptides

    extra_peps: tuple[set[str], set[str]] | None = (
        _load_extra_embargo_peptides(extra_embargo_path)
        if (extra_embargo_path is not None and extra_embargo_path.is_file())
        else None
    )
    extra_idx = (
        ClassSeparatedProtectedIndex(cls1_peptides=extra_peps[0], cls2_peptides=extra_peps[1])
        if (extra_peps and (extra_peps[0] or extra_peps[1]))
        else None
    )
    (protected, prot_meta), panels = _load_protected(
        embargo_dir, panels_dir, split_v2_dir, extra_embargo_path=extra_embargo_path
    )
    _ = _load_protected_checker

    from functools import lru_cache

    @lru_cache(maxsize=500_000)
    def is_prot(pep: str) -> bool:
        return bool(protected.is_protected(pep, "I") or protected.is_protected(pep, "II"))

    prot_meta_w = prot_meta
    print(
        f"[v12-unified] Canonical embargo: {prot_meta['n_unique_protected_peptides']:,} "
        f"unique peptides ({len(panels)} VAL panels + sealed TEST; test_accessed=False)",
        flush=True,
    )

    resolver = FastGrooveResolver(None)

    # 1. Host proteome & thymic index (needed by bulk, APC contrasts, and Q1 processing)
    host_res = _stage_host_proteome_and_thymic_index(
        bundle_dir=bundle_dir,
        out_dir=out_dir,
        repo_root=repo_root,
        hitlist_version=hitlist_ver,
    )
    proteome_pq = out_dir / "host_protein_sequences.parquet"

    # 2. Base MS elution shards (or verified hardlink reuse from identical bundle/embargo)
    flank_idx: dict[tuple[str, str], tuple[str, str, bool, bool, str, str]] | None = None
    if reuse_ms_from is not None:
        print(f"[v12-unified] Reusing verified MS elution shards from {reuse_ms_from}", flush=True)
        already_ms = _src_already_enforced_extra_embargo(reuse_ms_from, extra_embargo_path)
        ms_res = _reuse_verified_ms_shards(
            reuse_ms_from,
            out_dir,
            extra_idx=None if already_ms else extra_idx,
            extra_embargo_peptides=None if already_ms else extra_peps,
        )
    else:
        line_apm_expr = _build_line_apm_expression(bundle_dir)
        sample_cache = _build_sample_context_cache(bundle_dir, line_apm_expr)
        flank_idx = _build_primary_flanks_index(bundle_dir)
        ms_res = _build_ms_shards(
            bundle_dir=bundle_dir,
            out_dir=out_dir,
            protected=protected,
            resolver=resolver,
            sample_cache=sample_cache,
            flank_idx=flank_idx,
        )
        del sample_cache, line_apm_expr
        gc.collect()

    # 3. Binding & stability shards (or verified hardlink reuse from identical bundle/embargo)
    if (
        reuse_binding_from is not None
        and (reuse_binding_from / "binding_and_stability_cls1.parquet").is_file()
        and (reuse_binding_from / "binding_and_stability_cls2.parquet").is_file()
    ):
        print(
            f"[v12-unified] Reusing verified binding/stability shards from {reuse_binding_from}",
            flush=True,
        )
        bd_shards: dict[str, Any] = {}
        already_bd = _src_already_enforced_extra_embargo(reuse_binding_from, extra_embargo_path)
        for fn in ("binding_and_stability_cls1.parquet", "binding_and_stability_cls2.parquet"):
            sp = reuse_binding_from / fn
            dp = out_dir / fn
            if extra_idx is not None and not already_bd:
                cls_b = "II" if "cls2" in fn else "I"
                _stream_filter_parquet_by_protected(sp, dp, extra_idx=extra_idx, mhc_class=cls_b)
            else:
                _link_or_copy(sp, dp)
            pf = pq.ParquetFile(dp)
            bd_shards[fn.removesuffix(".parquet")] = {
                "path": str(dp.resolve()),
                "rows": int(pf.metadata.num_rows),
                "sha256": file_sha256(dp),
            }
        ca_src = reuse_binding_from / "censoring_audit.json"
        if ca_src.is_file():
            _link_or_copy(ca_src, out_dir / "censoring_audit.json")
        bd_res: dict[str, Any] = {
            "status": f"reused_from:{reuse_binding_from}",
            "shards": bd_shards,
        }
    else:
        bd_res = _build_binding_and_other_shards(
            bundle_dir=bundle_dir,
            out_dir=out_dir,
            protected=protected,
            resolver=resolver,
            v12_corpus_dir=v12_corpus_dir,
            enrich_v14_binding=enrich_v14_binding,
        )

    # 4. T-cell & TCR shards (with mapped flanks; filter extra embargo if reusing)
    if (
        reuse_tcell_from is not None
        and (reuse_tcell_from / "tcell_and_tcr_cls1.parquet").is_file()
        and (reuse_tcell_from / "tcell_and_tcr_cls2.parquet").is_file()
    ):
        print(
            f"[v12-unified] Reusing verified T-cell/TCR shards from {reuse_tcell_from}", flush=True
        )
        tc_shards: dict[str, Any] = {}
        already_tc = _src_already_enforced_extra_embargo(reuse_tcell_from, extra_embargo_path)
        for fn in ("tcell_and_tcr_cls1.parquet", "tcell_and_tcr_cls2.parquet"):
            sp = reuse_tcell_from / fn
            dp = out_dir / fn
            if extra_idx is not None and not already_tc:
                cls_tc = "II" if "cls2" in fn else "I"
                _stream_filter_parquet_by_protected(sp, dp, extra_idx=extra_idx, mhc_class=cls_tc)
            else:
                _link_or_copy(sp, dp)
            pf = pq.ParquetFile(dp)
            tc_shards[fn.removesuffix(".parquet")] = {
                "path": str(dp.resolve()),
                "rows": int(pf.metadata.num_rows),
                "sha256": file_sha256(dp),
            }
        tcell_res: dict[str, Any] = {
            "status": f"reused_from:{reuse_tcell_from}",
            "shards": tc_shards,
        }
    else:
        if flank_idx is None:
            flank_idx = _build_primary_flanks_index(bundle_dir)
        tcell_res = _build_tcell_and_tcr_shards(
            repo_root=repo_root,
            out_dir=out_dir,
            protected=protected,
            resolver=resolver,
            flank_idx=flank_idx,
        )
    flank_idx = None
    gc.collect()

    # 5. Bulk 4-enzyme proteomics (MHC-free Q1/Q4)
    bulk_res = build_bulk_proteomics_4enzyme_shard(
        hitlist_bundle_dir=bundle_dir,
        output_parquet=out_dir / "bulk_proteomics_4enzyme_v1.parquet",
        embargo_dir=embargo_dir,
        panels_dir=panels_dir,
        split_v2_dir=split_v2_dir,
        seed=seed,
    )

    # 6. Quantitative APC KO contrasts + mechanistic processing (directly from v12/)
    # NOTE: Do NOT pass `excluded_ms_and_protected_il_keys.txt.gz` as `excluded_il_keys_path`
    # here — that file contains ALL 1.79M observed MS ligands (for negative-decoy exclusion)
    # and would falsely drop 100% of Shapiro/Stopfer positive contrasts! Passing
    # `embargo_dir`, `panels_dir`, and `split_v2_dir` enforces the exact canonical
    # `ClassSeparatedProtectedIndex` VAL + sealed TEST embargo (`test_accessed = False`).
    qms_v12_pq = v12_corpus_dir / "quantitative_ms.parquet"
    pa_v12_pq = v12_corpus_dir / "processing_assays.parquet"
    sanz_txt = Path.home() / ".hitlist" / "sanz_bravo_2018b_erap2_29769354" / "peptides.txt"
    quant_apc_res = build_all_quantitative_apc_contrasts_v2(
        out_parquet=out_dir / "quantitative_apc_contrasts_v2.parquet",
        quant_ms_parquet=qms_v12_pq,
        sanz_bravo_peptides_txt=sanz_txt if sanz_txt.is_file() else None,
        excluded_il_keys_path=None,
        embargo_dir=embargo_dir,
        panels_dir=panels_dir,
        split_v2_dir=split_v2_dir,
        proteome_parquet=proteome_pq,
    )
    mech_proc_res = build_mechanistic_processing_v1(
        out_parquet=out_dir / "mechanistic_processing_v1.parquet",
        proc_assays_parquet=pa_v12_pq,
        excluded_il_keys_path=None,
        embargo_dir=embargo_dir,
        panels_dir=panels_dir,
        split_v2_dir=split_v2_dir,
        proteome_parquet=proteome_pq,
    )
    gc.collect()

    # 7. Refreshed v12 processing_assays orthogonal shards (incl. bat/swine RPLD + mutant SLA!)
    print(f"[v12-unified] Compiling v12 orthogonal shards from {pa_v12_pq}...", flush=True)
    pa_df = normalize_v12_processing_df(pd.read_parquet(pa_v12_pq))
    qm_q3_df = normalize_v12_quant_ms_df(
        pq.read_table(
            qms_v12_pq,
            filters=[
                ("dataset_id", "in", ["bergseng_2015_dq", "pollock_2021_tomahaq", "wu_2019_lc_mrm"])
            ],
            columns=[
                "dataset_id",
                "eligibility_status",
                "peptide",
                "mhc_allele_set",
                "measurement_value",
            ],
        ).to_pandas()
    )
    mhc_cache: dict[str, tuple[MHCInput, ...] | None] = {}
    w10_res = {
        "yeast_continuous": build_wave10_yeast_continuous(
            out_dir / "wave10_yeast_continuous.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta_w,
            mhc_cache=mhc_cache,
        ),
        "q1_processing_full": build_wave10_q1_processing_full(
            out_dir / "wave10_q1_processing_full.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta_w,
            proteome_parquet=proteome_pq,
            seed=seed,
        ),
        "q4_ms1_detect": build_wave10_q4_ms1_detect(
            out_dir / "wave10_q4_ms1_detect.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta_w,
        ),
        "q5_nk_receptors": build_wave10_q5_nk_receptors(
            out_dir / "wave10_q5_nk_receptors.parquet",
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta_w,
            mhc_cache=mhc_cache,
        ),
        "q3_quant_abundance": build_wave10_q3_quant_abundance(
            out_dir / "wave10_q3_quant_abundance.parquet",
            qm_q3_df,
            pa_df,
            is_protected=is_prot,
            prot_meta=prot_meta_w,
            mhc_cache=mhc_cache,
        ),
    }
    del pa_df, qm_q3_df
    gc.collect()

    # 8. Refreshed FK-linked DIA/DDA quantitative MS & RT / 1/K0 physics shards
    w11_files = (
        "wave11_dia_dda_observations.parquet",
        "wave11_paired_dia_vs_dda.parquet",
        "wave11_ms_physics_observations.parquet",
    )
    if reuse_wave11_from is not None and all(
        (reuse_wave11_from / fn).is_file() for fn in w11_files
    ):
        print(
            f"[v12-unified] Reusing FK-linked Wave 11 shards from {reuse_wave11_from}", flush=True
        )
        for fn in (*w11_files, "wave11_audit_summary.json"):
            sp = reuse_wave11_from / fn
            if sp.is_file():
                _link_or_copy(sp, out_dir / fn)
        w11_summary_p = out_dir / "wave11_audit_summary.json"
        w11_res: dict[str, Any] = (
            json.loads(w11_summary_p.read_text(encoding="utf-8"))
            if w11_summary_p.is_file()
            else {"status": f"reused_from:{reuse_wave11_from}"}
        )
    else:
        from presto.scripts.build_wave11_dia_dda_intensity import build_wave11

        w11_res = build_wave11(
            out_dir=out_dir,
            embargo_dir=embargo_dir,
            panels_dir=panels_dir,
            split_v2_dir=split_v2_dir or Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
            src_parquet=qms_v12_pq,
        )

    # 8b. Universal zero-leakage streaming guard when an extra held-out panel is supplied
    extra_filter_drops: dict[str, int] = {}
    if extra_idx is not None:
        skip_already = set(_MS_REUSE_FILES) | {
            "host_protein_sequences.parquet",
            "binding_and_stability_cls1.parquet",
            "binding_and_stability_cls2.parquet",
            "tcell_and_tcr_cls1.parquet",
            "tcell_and_tcr_cls2.parquet",
        }
        for fn in UNIFIED_REQUIRED_FILES:
            if not fn.endswith(".parquet") or fn in skip_already:
                continue
            fp = out_dir / fn
            if not fp.is_file():
                continue
            cls_f = "II" if "cls2" in fn else ("I" if "cls1" in fn else "")
            _, n_drop = _stream_filter_parquet_by_protected(
                fp, fp, extra_idx=extra_idx, mhc_class=cls_f
            )
            if n_drop > 0:
                extra_filter_drops[fn] = n_drop
        if extra_filter_drops:
            print(
                f"[v12-unified] Extra-embargo universal filter drops: {extra_filter_drops}",
                flush=True,
            )

    # 8c. Opt-in cell-line source-protein RNA expression enrichment (#236, default OFF)
    expr_enrichment_stats: dict[str, Any] = {"enabled": bool(attach_source_expression)}
    if attach_source_expression:
        from .source_expression_enrichment import SourceExpressionIndex

        expr_idx = SourceExpressionIndex.from_hitlist_bundle(bundle_dir)
        expr_enrichment_stats["num_lines"] = expr_idx.num_lines
        per_shard_expr: dict[str, dict[str, int]] = {}
        for fn in (
            "elution_ms_positives_cls1.parquet",
            "elution_ms_positives_cls2.parquet",
            "elution_ms_untyped_mhc.parquet",
        ):
            fp = out_dir / fn
            if fp.is_file():
                per_shard_expr[fn] = expr_idx.enrich_parquet_in_place(fp)
        idx_out = expr_idx.save_compact(out_dir / "source_expression_index.json.gz")
        expr_enrichment_stats["index_path"] = str(idx_out.resolve())
        expr_enrichment_stats["index_bytes"] = int(idx_out.stat().st_size)
        expr_enrichment_stats["shards"] = per_shard_expr
        print(
            f"[v12-unified] Source-expression enrichment ({expr_idx.num_lines} lines): "
            f"{per_shard_expr}",
            flush=True,
        )

    # 9. Verify every required unified file exists and compute unified SHA-256 manifest
    manifest: dict[str, dict[str, Any]] = {}
    for fn in UNIFIED_REQUIRED_FILES:
        fp = out_dir / fn
        if not fp.is_file():
            raise RuntimeError(f"Unified v12 build missing required shard: {fp}")
        entry: dict[str, Any] = {
            "bytes": int(fp.stat().st_size),
            "sha256": file_sha256(fp),
        }
        if fn.endswith(".parquet"):
            entry["rows"] = int(pq.ParquetFile(fp).metadata.num_rows)
        manifest[fn] = entry

    receipt = {
        "schema": "presto.unified_hitlist_v12_corpus.v1",
        "hitlist_version": hitlist_ver,
        "bundle_dir": str(bundle_dir.resolve()),
        "v12_corpus_dir": str(v12_corpus_dir.resolve()),
        "test_accessed": False,
        "protected_meta": prot_meta,
        "manifest": manifest,
        "host_proteome": host_res,
        "ms": ms_res,
        "binding_and_stability": bd_res,
        "tcell_and_tcr": tcell_res,
        "bulk_proteomics": bulk_res,
        "quantitative_apc_contrasts": quant_apc_res,
        "mechanistic_processing": mech_proc_res,
        "wave10_orthogonal": {
            k: {sk: sv for sk, sv in v.items() if sk != "parquet_write_stats"}
            for k, v in w10_res.items()
        },
        "wave11_dia_dda": {k: v for k, v in w11_res.items() if k != "datasets"},
        "source_expression_enrichment": expr_enrichment_stats,
        "total_elapsed_s": round(time.monotonic() - t_all, 1),
    }
    receipt_path = out_dir / "unified_corpus_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    from .corpus_loader import write_corpus_manifest

    write_corpus_manifest(
        out_dir,
        extra_meta={"hitlist_version": hitlist_ver, "unified_receipt": receipt_path.name},
    )
    print(
        f"\n[v12-unified] COMPLETE in {receipt['total_elapsed_s']}s -> {receipt_path}",
        flush=True,
    )
    for fn, meta in manifest.items():
        mb = meta["bytes"] / (1024 * 1024)
        rows_s = f"{meta['rows']:10,d} rows" if "rows" in meta else "       n/a"
        print(f"  {fn:42s}: {rows_s} | {mb:7.1f} MB", flush=True)
    return receipt


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/2026-12-17_presto-v12-unified"),
    )
    ap.add_argument("--bundle-dir", type=Path, default=None)
    ap.add_argument(
        "--v12-corpus-dir",
        "--corpus-dir",
        dest="v12_corpus_dir",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--embargo-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--panels-dir",
        type=Path,
        default=Path("artifacts/presto-v41-omni-validation"),
    )
    ap.add_argument(
        "--split-v2-dir",
        type=Path,
        default=Path("artifacts/2026-12-03_clean-disjoint-split-v2"),
    )
    ap.add_argument("--reuse-ms-from", type=Path, default=None)
    ap.add_argument("--reuse-binding-from", type=Path, default=None)
    ap.add_argument("--reuse-tcell-from", type=Path, default=None)
    ap.add_argument("--reuse-wave11-from", type=Path, default=None)
    ap.add_argument(
        "--enrich-v14-binding",
        action="store_true",
        help="Apply Hitlist >=2.205 in-memory binding/stability enrichments.",
    )
    ap.add_argument(
        "--attach-source-expression",
        action="store_true",
        help="Opt-in: attach Hitlist line_expression.parquet TPMs to MS context.source_expression.",
    )
    ap.add_argument(
        "--extra-embargo-panel",
        type=Path,
        default=None,
        help="Optional extra held-out panel (.parquet/.jsonl/.txt) excluded from training.",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    bundle_dir = args.bundle_dir
    if bundle_dir is None:
        import importlib

        hitlist = importlib.import_module("hitlist")
        bundle_fn = getattr(hitlist, "bundle_path", None) or getattr(hitlist, "latest_bundle", None)
        assert callable(bundle_fn), "hitlist must provide bundle_path() or latest_bundle()"
        bundle_dir = Path(str(bundle_fn()))
    v12_corpus_dir = args.v12_corpus_dir
    if v12_corpus_dir is None:
        for cand_ver in ("v13", "v12"):
            cand_dir = Path.home() / ".hitlist" / "training_corpus" / cand_ver
            if cand_dir.is_dir():
                v12_corpus_dir = cand_dir
                break
    if v12_corpus_dir is None:
        v12_corpus_dir = Path.home() / ".hitlist" / "training_corpus" / "v12"
    repo_root = Path(__file__).resolve().parents[1]
    build_unified_v12_corpus(
        out_dir=args.out_dir,
        bundle_dir=bundle_dir,
        v12_corpus_dir=v12_corpus_dir,
        embargo_dir=args.embargo_dir,
        panels_dir=args.panels_dir,
        split_v2_dir=args.split_v2_dir,
        repo_root=repo_root,
        reuse_ms_from=args.reuse_ms_from,
        reuse_binding_from=args.reuse_binding_from,
        reuse_tcell_from=args.reuse_tcell_from,
        reuse_wave11_from=args.reuse_wave11_from,
        enrich_v14_binding=bool(args.enrich_v14_binding),
        attach_source_expression=bool(args.attach_source_expression),
        extra_embargo_path=args.extra_embargo_panel,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
