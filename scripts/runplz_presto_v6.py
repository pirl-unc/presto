"""Presto v6 Backend-Agnostic Training & Full Held-Out Validation Runner (via ``runplz``).

Trains the 6-module, zero-sidecar ``PrestoV6`` from scratch across any ``runplz`` backend:

  - Google Colab: ``PRESTO_GPU=L4 runplz colab scripts/runplz_presto_v6.py ...``
  - Modal GPU:    ``PRESTO_GPU=H100! runplz modal scripts/runplz_presto_v6.py ...``
  - Local Docker: ``runplz local scripts/runplz_presto_v6.py ...``

Supports built-in scaling presets (``S_2.6M``, ``M_5.3M``, ``L_15M``, ``XL_32M``) plus
custom architecture overrides, immutable run identities (#212), collision-safe full-state
resume vs. weights-only warm-start (#211), canonical unit-aware & method-aware evaluation
(#203, #205, #209, #210), and explicit corpus/holdout manifests (#213).
"""

from __future__ import annotations

from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, replace
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence


def _load_runplz_bindings() -> tuple[Any, Any, Any, Any]:
    try:
        mod = importlib.import_module("runplz")
        return mod.App, mod.ColabConfig, mod.Image, mod.ModalConfig
    except ModuleNotFoundError:

        class _StubBuilder:
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            def __getattr__(self, _name: str) -> Any:
                return lambda *_a, **_kw: self

        class _StubApp(_StubBuilder):
            def function(self, *_args: Any, **_kwargs: Any) -> Any:
                return lambda fn: fn

            def local_entrypoint(self, *_args: Any, **_kwargs: Any) -> Any:
                return lambda fn: fn

        class _StubImage(_StubBuilder):
            @classmethod
            def from_registry(cls, *_args: Any, **_kwargs: Any) -> _StubImage:
                return cls()

        return _StubApp, _StubBuilder, _StubImage, _StubBuilder


App, ColabConfig, Image, ModalConfig = _load_runplz_bindings()

if TYPE_CHECKING:
    from presto.data.modular import MHCInput

EXP_NAME = "2026-12-12_presto-v6-unified-causal-dag"
CORPUS_MODE = "hitlist281_plus_bulk4enz_plus_quantapc2109_plus_wave9b_q1"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
KONFIXED_VOL_DIR = "2026-12-07_hitlist281-konfixed-binding"
QUANT_APC_V2_VOL_DIR = "2026-12-10_hitlist2109-quant-and-mech"
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
WAVE10_VOL_DIR = "2026-12-13_wave10-holistic-hitlist"
WAVE11_VOL_DIR = "2026-12-16_wave11-dia-dda-intensity"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"


def _load_wave11_phys_val_fallback(
    parquet_path: str | Path,
    *,
    max_val: int = 24_000,
    min_peptide_len: int = 5,
) -> list[Any]:
    """Load strictly validation-split RT/IM observations from a canonical Wave 11 parquet.

    Used strictly for held-out validation probes when a standalone Hitlist v2 release has
    zero ``split == 'validation'`` RT/IM samples. Never reads ``train`` or ``test`` rows.
    """
    from presto.data.modular_sources import read_observations_parquet

    rows = read_observations_parquet(Path(parquet_path))
    val_rows = [
        r
        for r in rows
        if str(r.split or "").strip().lower() == "validation"
        and len(r.peptide) >= int(min_peptide_len)
        and r.endpoint in ("ms_quantity:retention_time", "ms_quantity:ion_mobility")
    ]
    if max_val > 0 and len(val_rows) > int(max_val):
        step = max(1, len(val_rows) // int(max_val))
        val_rows = val_rows[::step][: int(max_val)]
    return val_rows


def resolve_training_shard_dirs(
    *,
    unified_corpus_dir: str = "",
    corpus_vol_dir: str = "",
    wave11_vol_dir: str = "",
) -> dict[str, Any]:
    """Resolve volume directories for all Presto training shards (#219).

    When ``unified_corpus_dir`` is set (e.g. ``2026-12-17_presto-v12-unified``), ALL
    training shards (base MS/binding/T-cell/proteome, bulk/APC/mech, Wave 10 orthogonal,
    and Wave 11 DIA/DDA/physics) resolve from that single self-contained directory.
    Otherwise preserves backward-compatible legacy 4-folder resolution.
    """
    uni = str(unified_corpus_dir or "").strip()
    if uni:
        return {
            "corpus": uni,
            "binding": uni,
            "quant_apc": uni,
            "wave10": uni,
            "wave11": uni,
            "is_unified": True,
        }
    eff_corpus = str(corpus_vol_dir or "").strip() or CORPUS_VOL_DIR
    eff_wave11 = str(wave11_vol_dir or "").strip() or WAVE11_VOL_DIR
    return {
        "corpus": eff_corpus,
        "binding": eff_corpus if eff_corpus != CORPUS_VOL_DIR else KONFIXED_VOL_DIR,
        "quant_apc": QUANT_APC_V2_VOL_DIR,
        "wave10": WAVE10_VOL_DIR,
        "wave11": eff_wave11,
        "is_unified": False,
    }


SIZE_PRESETS: dict[str, dict[str, int]] = {
    "S_2.6M": {
        "d_model": 192,
        "n_layers": 3,
        "n_heads": 6,
        "d_ff": 768,
        "pocket_rank": 24,
        "pocket_hidden": 128,
    },
    "M_5.3M": {
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 8,
        "d_ff": 1024,
        "pocket_rank": 32,
        "pocket_hidden": 192,
    },
    "L_15M": {
        "d_model": 384,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 1536,
        "pocket_rank": 48,
        "pocket_hidden": 256,
    },
    "XL_32M": {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 2048,
        "pocket_rank": 64,
        "pocket_hidden": 384,
    },
}

REQUESTED_GPU = (
    os.environ.get("PRESTO_GPU")
    or os.environ.get("PRESTO_MODAL_GPU")
    or os.environ.get("PRESTO_COLAB_GPU")
    or "L4"
)
_GPU_UPPER = REQUESTED_GPU.upper()
_MIN_VRAM_GB = (
    75
    if ("H100" in _GPU_UPPER or "H200" in _GPU_UPPER or "A100-80" in _GPU_UPPER)
    else (38 if "A100" in _GPU_UPPER else (14 if "T4" in _GPU_UPPER else 20))
)
_COLAB_HIGH_MEM = "A100" not in _GPU_UPPER and "H100" not in _GPU_UPPER

_REPO_EXCLUDES = (
    ".git",
    ".claude",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "artifacts",
    "experiments",
    "modal_runs",
    "brev_runs",
    "out",
    "output",
    "figures",
    "tasks",
    "tests",
    "docs",
    "site",
    "build",
    "data/iedb",
    "data/vdjdb",
    "data/imgt",
    "data/ipd_mhc",
    "data/10x",
    "data/mcpas",
    "data/stcrdab",
    "data/joint-apc-*",
    "data/shared-presentation-*",
    "data/presentation-*",
    "data/reference",
    "*.pt",
    "*.ckpt",
    "*.npz",
    "*.parquet",
    "*.jsonl",
    "*.jsonl.gz",
    "*.tsv",
    "*.zip",
    "*.tar.gz",
    "*.png",
    "*.pdf",
    "*.svg",
)


def _resolve_local_modal_env() -> dict[str, str]:
    tid = os.environ.get("MODAL_TOKEN_ID", "").strip()
    tsec = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if tid and tsec:
        return {"MODAL_TOKEN_ID": tid, "MODAL_TOKEN_SECRET": tsec}
    cfg = Path.home() / ".modal.toml"
    if not cfg.exists():
        return {}
    if sys.version_info < (3, 11):
        return {}
    try:
        import tomllib

        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
        for prof in data.values():
            if isinstance(prof, dict) and prof.get("token_id") and prof.get("token_secret"):
                if prof.get("active"):
                    return {
                        "MODAL_TOKEN_ID": str(prof["token_id"]),
                        "MODAL_TOKEN_SECRET": str(prof["token_secret"]),
                    }
        for prof in data.values():
            if isinstance(prof, dict) and prof.get("token_id") and prof.get("token_secret"):
                return {
                    "MODAL_TOKEN_ID": str(prof["token_id"]),
                    "MODAL_TOKEN_SECRET": str(prof["token_secret"]),
                }
    except Exception:
        return {}
    return {}


_BASE_ENV = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "PRESTO_MODAL_VOLUME": VOLUME_NAME,
    "PRESTO_GPU": REQUESTED_GPU,
    "PRESTO_MODAL_GPU": REQUESTED_GPU,
    "PRESTO_COLAB_GPU": REQUESTED_GPU,
    **_resolve_local_modal_env(),
}

image = (
    Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime")
    .apt_install("g++")
    .pip_install(
        "runplz",
        "modal>=1.1,<2",
        "pyyaml",
        "orjson",
        "pyarrow",
        "mhcgnomes>=3.107.2",
        "mhcseqs>=2.63.0",
        "scipy",
        "scikit-learn",
        "psutil",
    )
    .run_commands("mhcseqs data install catalog")
    .pip_install_local_dir(".", editable=True)
)

app = App(
    "presto-v6-unified-causal-dag",
    modal_config=ModalConfig(
        detach=False,
        exclude=_REPO_EXCLUDES,
    ),
    colab_config=ColabConfig(
        auth="oauth2",
        high_mem=_COLAB_HIGH_MEM,
        fallback_to_standard_mem=True,
        on_finish="stop",
        max_runtime_seconds=36000,
        exclude=_REPO_EXCLUDES,
    ),
)


def resolve_v6_model_config(
    size_preset: str = "M_5.3M",
    *,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
) -> dict[str, int]:
    """Resolve a named ``PrestoV6`` size preset plus optional positive integer overrides."""
    if size_preset not in SIZE_PRESETS:
        valid = ", ".join(sorted(SIZE_PRESETS))
        raise ValueError(f"Unknown size_preset {size_preset!r}; choose from: {valid}")
    cfg = dict(SIZE_PRESETS[size_preset])
    overrides = {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "pocket_rank": pocket_rank,
        "pocket_hidden": pocket_hidden,
    }
    for k, v in overrides.items():
        if v > 0:
            cfg[k] = int(v)
    return cfg


def resolve_run_identity(
    run_name: str,
    size_preset: str,
    arch_dims: Mapping[str, int],
    seed: int,
    *,
    warm_start_from: str = "",
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Build an immutable run identifier encoding name, size preset, seed, and config digest."""
    payload_obj: dict[str, Any] = {
        "size_preset": size_preset,
        "arch_dims": dict(sorted(arch_dims.items())),
        "seed": int(seed),
        "warm_start_from": str(warm_start_from),
    }
    if extra_config:
        payload_obj["extra_config"] = {str(k): extra_config[k] for k in sorted(extra_config)}
    payload = json.dumps(payload_obj, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    base = (run_name or "presto_v6").strip().replace("/", "_")
    return f"{base}__{size_preset}__s{int(seed)}__{digest}"


def fetch_volume_file_safe(
    vol: Any | None,
    volume_name: str,
    rel: str,
    stage_dir: Path,
    *,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    dst_rel: str | None = None,
    force_refresh: bool = False,
) -> Path:
    """Collision-safe artifact fetcher keyed by ``(volume_name, full rel path)`` (#211)."""
    if local_root is not None:
        cand = local_root / rel
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    if mounted_vol is not None:
        mounted_cand = mounted_vol / rel
        if mounted_cand.is_file() and mounted_cand.stat().st_size > 0:
            return mounted_cand
    if dst_rel is not None:
        dst = stage_dir / dst_rel
    else:
        path_hash = hashlib.sha256(f"{volume_name}:{rel}".encode("utf-8")).hexdigest()[:16]
        dst = stage_dir / "by_path" / f"{path_hash}_{Path(rel).name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not force_refresh and dst.is_file() and dst.stat().st_size > 0:
        return dst
    if vol is None:
        raise FileNotFoundError(
            f"Could not find {rel!r} locally, in /volume, or via Modal Volume {volume_name!r}"
        )
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("wb") as fh:
        for chunk in vol.read_file(rel):
            fh.write(chunk)
    tmp.replace(dst)
    return dst


def validate_part_b_suite(
    ppv_suite: Mapping[str, Any],
    allele_cat: Mapping[str, Any],
    *,
    include_999: bool = False,
) -> dict[str, dict[str, int]]:
    """Validate canonical Part B PPV schema upfront; fail loudly instead of returning 0 (#203)."""
    if not isinstance(ppv_suite, Mapping):
        raise ValueError("Part B suite must be a mapping")
    for req_key in ("class_I_alleles", "class_II_alleles", "positives", "decoy_pools"):
        if req_key not in ppv_suite:
            raise ValueError(
                f"Malformed Part B suite: missing required key {req_key!r} "
                f"(found keys: {sorted(ppv_suite.keys())})"
            )
    min_mult = 999 if include_999 else 99
    counts: dict[str, dict[str, int]] = {}
    for cls_k in ("I", "II"):
        alleles = list(ppv_suite.get(f"class_{cls_k}_alleles") or [])
        pos_list = list((ppv_suite.get("positives") or {}).get(cls_k) or [])
        dec_pool = list((ppv_suite.get("decoy_pools") or {}).get(cls_k) or [])
        if not alleles:
            raise ValueError(f"Part B suite has empty class_{cls_k}_alleles")
        if not pos_list:
            raise ValueError(f"Part B suite has empty positives[{cls_k!r}]")
        if not dec_pool:
            raise ValueError(f"Part B suite has empty decoy_pools[{cls_k!r}]")
        cat_cls = allele_cat.get(cls_k) or {}
        missing_al = [a for a in alleles if a not in cat_cls]
        if missing_al:
            raise ValueError(
                f"Part B class {cls_k} alleles missing from allele_catalog: {missing_al[:5]}"
            )
        max_pos_al = 0
        for al in alleles:
            n_p = sum(
                1 for r in pos_list if r.get("allele") == al and len(str(r.get("peptide", ""))) >= 5
            )
            if n_p <= 0:
                raise ValueError(f"Part B class {cls_k} allele {al!r} has zero valid positives")
            max_pos_al = max(max_pos_al, n_p)
        needed = max_pos_al * min_mult
        n_valid_dec = sum(1 for r in dec_pool if len(str(r.get("peptide", ""))) >= 5)
        if n_valid_dec < needed:
            raise ValueError(
                f"Part B class {cls_k} valid decoy pool too small for 1:{min_mult}: "
                f"have {n_valid_dec} valid (of {len(dec_pool)} raw), need >= {needed}"
            )
        counts[cls_k] = {
            "n_alleles": len(alleles),
            "n_positives": len(pos_list),
            "n_decoys": len(dec_pool),
            "n_valid_decoys": n_valid_dec,
        }
    return counts


def _catalog_mhc(allele_cat: Mapping[str, Any], cls_k: str, al: str) -> MHCInput:
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import MHCInput

    info = allele_cat[cls_k][al]
    return ensure_4domain_mhc(
        MHCInput(
            groove1=info["groove1"],
            groove2=info["groove2"],
            stalk1=info.get("stalk1"),
            stalk2=info.get("stalk2"),
            grooves_on_same_chain=info.get("grooves_on_same_chain"),
            mhc_class=cls_k,
            provenance={"allele": al},
        )
    )


def resolve_part_b_inputs(
    ppv_suite: Mapping[str, Any], allele_cat: Mapping[str, Any]
) -> tuple[dict[str, dict[str, MHCInput]], str]:
    """Fingerprint actual scoring inputs, including domains absent from the raw catalog."""
    resolved: dict[str, dict[str, MHCInput]] = {}
    for cls_k in ("I", "II"):
        resolved[cls_k] = {}
        for al in ppv_suite[f"class_{cls_k}_alleles"]:
            m = _catalog_mhc(allele_cat, cls_k, al)
            if not (m.groove1 and m.groove2 and m.stalk1 and m.stalk2):
                raise ValueError(
                    f"Incomplete Part B domains for {al}. Check mhcseqs or supply "
                    "a complete four-domain allele catalog."
                )
            resolved[cls_k][al] = m
    payload = json.dumps(resolved, default=asdict, sort_keys=True, separators=(",", ":"))
    return resolved, hashlib.sha256(payload.encode()).hexdigest()


def evaluate_v6_suites(
    model: Any,
    *,
    aff_val: Sequence[Any],
    hl_val: Sequence[Any],
    tc_val: Sequence[Any],
    ppv_suite: Mapping[str, Any],
    allele_cat: Mapping[str, Any],
    step_num: int,
    include_999: bool = False,
    chunk_size: int = 256,
    q1_proc_val: Sequence[Any] = (),
    cross_species_val: Sequence[Any] = (),
    expanded_stability_val: Sequence[Any] = (),
    val_history: Sequence[Mapping[str, Any]] = (),
    corpus_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run held-out validation with canonical targets, method tracks, Part B & 4 Release Gates."""
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    import torch

    from presto.data.modular import Context, Observation, observation_target
    from presto.training.isolated_assay_eval import (
        compute_isolated_affinity_metrics,
        compute_isolated_half_life_metrics,
        compute_isolated_tcell_metrics,
    )
    from presto.training.sota_scoreboard import clean_hl74_correlation, tcell_family_macro_auc
    from presto.training.v6_release_gates import (
        evaluate_cross_species_suite,
        evaluate_q1_direct_cleavage,
        expected_top_k_ppv,
        run_v6_mechanistic_audit,
        summarize_release_gates,
    )

    validate_part_b_suite(ppv_suite, allele_cat, include_999=include_999)
    resolved, digest = resolve_part_b_inputs(ppv_suite, allele_cat)
    for previous in [corpus_manifest or {}, *val_history]:
        if previous.get("ppv_mhc_sha256", digest) != digest:
            raise ValueError("Part B resolved MHC inputs changed within this run")
    model.eval()
    t_ev = time.monotonic()

    def _mhc_from_cat(cls_k: str, al: str) -> MHCInput:
        return resolved[cls_k].get(al) or _catalog_mhc(allele_cat, cls_k, al)

    @torch.inference_mode()
    def _score_batches(obs_list: Sequence[Observation]) -> dict[str, np.ndarray]:
        pres_l, phys_l, ms_l, prim_l, mm_l = [], [], [], [], []
        for i in range(0, len(obs_list), chunk_size):
            sub = obs_list[i : i + chunk_size]
            b = model.forward_batch(sub, compute_receptors=False)
            surf = b["row_log_n_surface"].float().cpu().numpy()
            phys = b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
            pres_l.append(surf)
            phys_l.append(phys)
            ms_l.append(b["q4"]["ms_observation"].float().cpu().numpy())
            prim_l.append(b["primary_values"].float().cpu().numpy())
            q5_c = b.get("q5_cands")
            rb_q0 = b.get("row_best_q0_cand") or b["row_best_cand"]
            if q5_c is not None:
                mm_arr = np.array(
                    [
                        float(q5_c["tcell_multimer_binding"][bc].item()) if bc >= 0 else 0.0
                        for bc in rb_q0
                    ],
                    dtype=np.float64,
                )
            else:
                mm_arr = np.zeros((len(sub),), dtype=np.float64)
            mm_l.append(mm_arr)
        return {
            "pres": np.concatenate(pres_l) if pres_l else np.array([], dtype=np.float64),
            "phys": np.concatenate(phys_l) if phys_l else np.array([], dtype=np.float64),
            "ms": np.concatenate(ms_l) if ms_l else np.array([], dtype=np.float64),
            "prim": np.concatenate(prim_l) if prim_l else np.array([], dtype=np.float64),
            "mm": np.concatenate(mm_l) if mm_l else np.array([], dtype=np.float64),
        }

    # 1. Exact + isolated binding assay metrics using canonical observation_target & primary_values
    aff_valid = [r for r in aff_val if r.mhc and len(r.peptide) >= 5]
    s_aff_all = _score_batches(aff_valid)["prim"] if aff_valid else np.array([], dtype=np.float64)
    iso_bind = compute_isolated_affinity_metrics(aff_valid, s_aff_all) if aff_valid else {}
    ic_i_idx = [
        i
        for i, r in enumerate(aff_valid)
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc[0].mhc_class == "I"
    ]
    ic_ii_idx = [
        i
        for i, r in enumerate(aff_valid)
        if r.endpoint == "ic50"
        and r.qualifier == "="
        and r.value is not None
        and r.mhc[0].mhc_class == "II"
    ]
    ic50_i_sp = (
        float(
            spearmanr(
                [observation_target(aff_valid[i]) for i in ic_i_idx],
                s_aff_all[ic_i_idx],
            ).statistic
        )
        if len(ic_i_idx) >= 2
        else 0.0
    )
    ic50_ii_sp = (
        float(
            spearmanr(
                [observation_target(aff_valid[i]) for i in ic_ii_idx],
                s_aff_all[ic_ii_idx],
            ).statistic
        )
        if len(ic_ii_idx) >= 2
        else 0.0
    )

    def _iso_sp(prefix: str) -> float | None:
        vals = [
            (float(v["n_exact"]), float(v["spearman"]))
            for k, v in iso_bind.items()
            if k.startswith(prefix)
            and v.get("spearman") is not None
            and int(v.get("n_exact", 0)) > 0
        ]
        if not vals:
            return None
        tot = sum(n for n, _ in vals)
        return round(sum(n * sp for n, sp in vals) / max(tot, 1.0), 4)

    ic50_i_radio = _iso_sp("I__ic50__competitive__radioactivity")
    ic50_i_fluor = _iso_sp("I__ic50__competitive__fluorescence")
    ic50_ii_radio = _iso_sp("II__ic50__competitive__radioactivity")
    ic50_ii_fluor = _iso_sp("II__ic50__competitive__fluorescence")

    # 2. Half-life Spearman (pooled + Clean HL74 via canonical observation_target)
    hl_ex = [
        r
        for r in hl_val
        if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
    ]
    s_hl = _score_batches(hl_ex)["prim"] if hl_ex else np.array([], dtype=np.float64)
    iso_hl = compute_isolated_half_life_metrics(hl_ex, s_hl) if hl_ex else {}
    hl_sp = (
        float(spearmanr([observation_target(r) for r in hl_ex], s_hl).statistic)
        if len(hl_ex) >= 2
        else 0.0
    )
    hl_clean_rho = clean_hl74_correlation(iso_hl, "spearman")
    hl_clean_pr = clean_hl74_correlation(iso_hl, "pearson")
    # Clean Class II dissociation half-life (excludes PMID 22394599 ProImmune REVEAL t1/2_on #1718)
    _hl_c2_clean_idx = [
        i
        for i, r in enumerate(hl_ex)
        if (r.mhc[0].class_override or r.mhc[0].mhc_class) == "II"
        and str((r.provenance or {}).get("study_id") or "") != "22394599"
        and str((r.provenance or {}).get("pmid") or "") != "22394599"
    ]
    hl_c2_clean17_rho = (
        round(
            float(
                spearmanr(
                    [observation_target(hl_ex[i]) for i in _hl_c2_clean_idx],
                    [float(s_hl[i]) for i in _hl_c2_clean_idx],
                ).statistic
            ),
            4,
        )
        if len(_hl_c2_clean_idx) >= 3
        else None
    )

    # Optional expanded peptide-disjoint stability validation panel (v14+: Class I t1/2 & Jappe Tm)
    exp_stab_summary: dict[str, Any] = {}
    if expanded_stability_val:
        exp_ex = [
            r
            for r in expanded_stability_val
            if r.qualifier == "=" and r.value is not None and r.mhc and len(r.peptide) >= 5
        ]
        if exp_ex:
            s_exp = _score_batches(exp_ex)["prim"]
            y_exp = np.array([observation_target(r) for r in exp_ex], dtype=np.float64)
            by_ep: dict[str, list[int]] = {}
            by_tm_al: dict[str, list[int]] = {}
            for i, r in enumerate(exp_ex):
                cls_e = r.mhc[0].class_override or r.mhc[0].mhc_class
                by_ep.setdefault(f"{cls_e}__{r.endpoint}", []).append(i)
                if r.endpoint == "td50":
                    al_e = str((r.mhc[0].provenance or {}).get("reported_restriction") or "unknown")
                    by_tm_al.setdefault(al_e, []).append(i)
            for k_ep, idxs in sorted(by_ep.items()):
                if len(idxs) >= 5:
                    rho_e = float(spearmanr(y_exp[idxs], s_exp[idxs]).statistic)
                    if math.isfinite(rho_e):
                        exp_stab_summary[k_ep] = {"n": len(idxs), "spearman": round(rho_e, 4)}
            tm_per_al: dict[str, dict[str, Any]] = {}
            for al_e, idxs in sorted(by_tm_al.items()):
                if len(idxs) >= 5:
                    rho_a = float(spearmanr(y_exp[idxs], s_exp[idxs]).statistic)
                    if math.isfinite(rho_a):
                        tm_per_al[al_e] = {"n": len(idxs), "spearman": round(rho_a, 4)}
            if tm_per_al:
                exp_stab_summary["td50_by_allele"] = tm_per_al

    # 3. Part B Proteome Decoy PPV (1:99 and optional 1:999) for Class I & II (Pres, Phys & MS_Obs)
    ppv_res: dict[str, float] = {}
    ppv_per_allele: dict[str, dict[str, float]] = {}
    ppv_counts: dict[str, dict[str, int]] = {}
    ratios = ((99, "1to99"), (999, "1to999")) if include_999 else ((99, "1to99"),)
    for cls_k in ("I", "II"):
        alleles_k = list(ppv_suite[f"class_{cls_k}_alleles"])
        pos_list_k = list(ppv_suite["positives"][cls_k])
        dec_pool_k = [
            r for r in ppv_suite["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5
        ]
        mhc_by_al = resolved[cls_k]
        valid_pos = [
            r
            for r in pos_list_k
            if r["allele"] in mhc_by_al and len(str(r.get("peptide", ""))) >= 5
        ]
        pos_obs = [
            Observation(
                observation_id=f"p:{cls_k}:{j}",
                source="val",
                endpoint="elution_observation",
                peptide=r["peptide"],
                mhc=(mhc_by_al[r["allele"]],),
                context=Context(source_n=r.get("source_n"), source_c=r.get("source_c")),
                split="validation",
            )
            for j, r in enumerate(valid_pos)
        ]
        pos_sc = _score_batches(pos_obs)
        pos_obs_zf = [
            Observation(
                observation_id=f"p_zf:{cls_k}:{j}",
                source="val",
                endpoint="elution_observation",
                peptide=r["peptide"],
                mhc=(mhc_by_al[r["allele"]],),
                context=Context(),
                split="validation",
            )
            for j, r in enumerate(valid_pos)
        ]
        pos_sc_zf = _score_batches(pos_obs_zf)
        pos_by_a = {
            al: [j for j, r in enumerate(valid_pos) if r["allele"] == al] for al in alleles_k
        }
        for mult, ratio_key in ratios:
            pres_ppvs, phys_ppvs, ms_ppvs = [], [], []
            pres_ppvs_zf, phys_ppvs_zf = [], []
            per_al_pres: dict[str, float] = {}
            tot_pos_scored = 0
            tot_dec_scored = 0
            max_cutoff_ties = 1
            for al_name in alleles_k:
                m_obj = mhc_by_al[al_name]
                p_idxs = pos_by_a[al_name]
                n_pos = len(p_idxs)
                n_dec = n_pos * mult
                if len(dec_pool_k) < n_dec:
                    raise ValueError(
                        f"Insufficient valid decoys for {ratio_key} {cls_k} {al_name}: "
                        f"{len(dec_pool_k)} < {n_dec}"
                    )
                dec_obs = [
                    Observation(
                        observation_id=f"d:{ratio_key}:{al_name}:{j}",
                        source="val",
                        endpoint="elution_observation",
                        peptide=dec_pool_k[j]["peptide"],
                        mhc=(m_obj,),
                        context=Context(
                            source_n=dec_pool_k[j].get("source_n"),
                            source_c=dec_pool_k[j].get("source_c"),
                        ),
                        split="validation",
                    )
                    for j in range(n_dec)
                ]
                dec_sc = _score_batches(dec_obs)
                tot_pos_scored += n_pos
                tot_dec_scored += len(dec_obs)
                labels = np.concatenate(
                    [np.ones(n_pos, dtype=np.float64), np.zeros(len(dec_obs), dtype=np.float64)]
                )
                for mode_k, arr_out in (
                    ("pres", pres_ppvs),
                    ("phys", phys_ppvs),
                    ("ms", ms_ppvs),
                ):
                    scores = np.concatenate([pos_sc[mode_k][p_idxs], dec_sc[mode_k]])
                    val_ppv, n_tie = expected_top_k_ppv(scores, labels, n_pos)
                    max_cutoff_ties = max(max_cutoff_ties, n_tie)
                    arr_out.append(val_ppv)
                    if mode_k == "pres" and ratio_key == "1to99":
                        per_al_pres[al_name] = round(val_ppv, 4)
                if ratio_key == "1to99":
                    dec_obs_zf = [
                        Observation(
                            observation_id=f"d_zf:{ratio_key}:{al_name}:{j}",
                            source="val",
                            endpoint="elution_observation",
                            peptide=dec_pool_k[j]["peptide"],
                            mhc=(m_obj,),
                            context=Context(),
                            split="validation",
                        )
                        for j in range(n_dec)
                    ]
                    dec_sc_zf = _score_batches(dec_obs_zf)
                    for mode_k, arr_zf in (("pres", pres_ppvs_zf), ("phys", phys_ppvs_zf)):
                        sc_zf = np.concatenate([pos_sc_zf[mode_k][p_idxs], dec_sc_zf[mode_k]])
                        val_ppv_zf, _ = expected_top_k_ppv(sc_zf, labels, n_pos)
                        arr_zf.append(val_ppv_zf)
            if not pres_ppvs:
                raise ValueError(f"Zero alleles scored for Part B {ratio_key} class {cls_k}")
            ppv_res[f"ppv_{ratio_key}_{cls_k}_pres"] = float(np.mean(pres_ppvs))
            ppv_res[f"ppv_{ratio_key}_{cls_k}_physics"] = float(np.mean(phys_ppvs))
            ppv_res[f"ppv_{ratio_key}_{cls_k}_ms"] = float(np.mean(ms_ppvs))
            if ratio_key == "1to99" and pres_ppvs_zf:
                ppv_res[f"ppv_{ratio_key}_{cls_k}_pres_zero_flank"] = float(np.mean(pres_ppvs_zf))
                ppv_res[f"ppv_{ratio_key}_{cls_k}_physics_zero_flank"] = float(
                    np.mean(phys_ppvs_zf)
                )
            if ratio_key == "1to99":
                ppv_per_allele[f"ppv_1to99_{cls_k}_per_allele"] = per_al_pres
            ppv_counts[f"{ratio_key}_{cls_k}"] = {
                "n_alleles": len(pres_ppvs),
                "n_pos": tot_pos_scored,
                "n_dec": tot_dec_scored,
                "max_cutoff_ties": max_cutoff_ties,
            }

    # 4. T-cell AUROC using delivery- & assay-causal primary_values (exogenous vs endogenous)
    tc_valid = [r for r in tc_val if r.value is not None and r.mhc and len(r.peptide) >= 5]
    sc_tc = (
        _score_batches(tc_valid)
        if tc_valid
        else {"mm": np.array([], dtype=np.float64), "prim": np.array([], dtype=np.float64)}
    )
    tc_track_sc = sc_tc["prim"]
    iso_tc = compute_isolated_tcell_metrics(tc_valid, sc_tc["mm"], tc_track_sc) if tc_valid else {}
    cd8_idx = [i for i, r in enumerate(tc_valid) if r.mhc[0].mhc_class == "I"]
    cd4_idx = [i for i, r in enumerate(tc_valid) if r.mhc[0].mhc_class == "II"]
    cd8_y = [int(tc_valid[i].value or 0) for i in cd8_idx]
    cd4_y = [int(tc_valid[i].value or 0) for i in cd4_idx]
    cd8_auc = float(roc_auc_score(cd8_y, tc_track_sc[cd8_idx])) if len(set(cd8_y)) >= 2 else None
    cd4_auc = float(roc_auc_score(cd4_y, tc_track_sc[cd4_idx])) if len(set(cd4_y)) >= 2 else None

    def _tc_fam(key: str) -> float | None:
        ent = iso_tc.get(key)
        if not ent or ent.get("track_auroc") is None:
            return None
        return round(float(ent["track_auroc"]), 4)

    cd8_macro_auc = tcell_family_macro_auc(iso_tc, "I")
    cd4_macro_auc = tcell_family_macro_auc(iso_tc, "II")

    # 5. GrooveGeometry audit (V6 GrooveGeometryModule OR V8 poly_grid_geom_attn)
    gg_audit: dict[str, dict[str, float]] = {}
    if (
        hasattr(model, "_encode_all")
        and hasattr(model, "groove_physics")
        and getattr(model.groove_physics, "geometry", None) is not None
    ):
        for cls_k, al_list in (
            ("I", ("HLA-A*02:01", "HLA-B*07:02", "HLA-A*11:01")),
            ("II", ("HLA-DRB1*01:01", "HLA-DRB1*04:01")),
        ):
            for al in al_list:
                if al not in (allele_cat.get(cls_k) or {}):
                    continue
                m_obj = _mhc_from_cat(cls_k, al)
                ep, _ = model._encode_all([m_obj.groove1, m_obj.groove2])
                gp = model.groove_physics.geometry.predict_allele_params(
                    ep[m_obj.groove1].unsqueeze(0), ep[m_obj.groove2].unsqueeze(0)
                )
                gg_audit[al] = {k: round(float(v.item()), 4) for k, v in gp.items()}
    elif (
        getattr(model, "q0_geom_attn", None) is not None
        or getattr(model, "q0_sliding_head", None) is not None
        or getattr(model, "q0_pairformer_head", None) is not None
    ) and hasattr(model, "forward_batch"):
        probe_obs: list[Observation] = []
        probe_als: list[tuple[str, str]] = []
        for cls_k, al_list, pep in (
            ("I", ("HLA-A*02:01", "HLA-B*07:02", "HLA-A*11:01", "HLA-B*57:01"), "NLVPMVATVKLG"),
            (
                "II",
                ("HLA-DRB1*01:01", "HLA-DRB1*04:01", "HLA-DPA1*01:03/DPB1*04:01"),
                "AAAAAPKYVKQNTLKLAGGG",
            ),
        ):
            for al in al_list:
                if al not in (allele_cat.get(cls_k) or {}):
                    continue
                probe_obs.append(
                    Observation(
                        observation_id=f"gg:{al}",
                        source="geom_audit",
                        endpoint="ic50",
                        peptide=pep,
                        mhc=(_mhc_from_cat(cls_k, al),),
                    )
                )
                probe_als.append((al, cls_k))
        if probe_obs:
            gb = model.forward_batch(probe_obs, compute_receptors=False)
            gd = (gb.get("q0") or {}).get("geom") or {}
            if gd:
                for i, (al, _ck) in enumerate(probe_als):
                    gg_audit[al] = {
                        "kappa_n": round(float(gd["kappa_n_u"][i].item()), 4),
                        "kappa_c": round(float(gd["kappa_c_u"][i].item()), 4),
                        "w0": round(float(gd["w0_u"][i].item()), 4),
                        "gamma_short": round(float(gd["gamma_short_u"][i].item()), 4),
                        "gamma_long": round(float(gd["gamma_long_u"][i].item()), 4),
                        "bulge_center": round(float(gd["bulge_center_u"][i].item()), 4),
                        "bulge_flex": round(float(gd["bulge_flex_u"][i].item()), 4),
                        "probe_span": round(float((gd["eff_t1"][i] - gd["eff_t0"][i]).item()), 4),
                        "probe_n_pfr": round(float(gd["n_pfr_mass"][i].item()), 4),
                        "probe_c_pfr": round(float(gd["c_pfr_mass"][i].item()), 4),
                        "probe_bulge_exc": round(float(gd["bulge_excess"][i].item()), 4),
                    }

    # 6. Codex Gate 3 (out-of-protein Q1 & cross-species) + Gate 4 mechanistic audit
    q1_cleave_val = (
        evaluate_q1_direct_cleavage(model, q1_proc_val, chunk_size=chunk_size)
        if q1_proc_val
        else {}
    )
    xsp_val = (
        evaluate_cross_species_suite(model, cross_species_val, chunk_size=chunk_size)
        if cross_species_val
        else {}
    )
    mech_audit: dict[str, Any] = {}
    paired_tcr_probe: dict[str, Any] = {}
    q1_enzyme_probe: dict[str, Any] = {}
    general_io_probe: dict[str, Any] = {}
    if hasattr(model, "forward_batch") and hasattr(model, "training"):
        c1_al = next(iter(ppv_suite["class_I_alleles"]), None)
        c2_al = next(iter(ppv_suite["class_II_alleles"]), None)
        if c1_al and c2_al:
            m_c1 = _mhc_from_cat("I", c1_al)
            m_c2 = _mhc_from_cat("II", c2_al)
            mech_audit = run_v6_mechanistic_audit(
                model,
                mhc_cls1=m_c1,
                mhc_cls2=m_c2,
                aff_val=aff_valid,
                chunk_size=chunk_size,
            )
            # 7. General I/O Health, Q1 Protease Specificity, & Paired-TCR CDR3 Probes (V8.7)
            if hasattr(model, "predict_panel"):
                from presto.data.modular import Context, ContextAssertion

                with torch.no_grad():
                    # 7a. Q1 Protease Specificity (trypsin K/R vs L, chymo F/L vs K/R)
                    enz_probe_rows = [
                        Observation(
                            observation_id=f"ez_{idx}",
                            source="val_probe",
                            endpoint="digest_observation",
                            peptide=pep,
                            context=Context(source_n="AAAA", source_c="AAAA", enzyme=ez),
                            value=0.0,
                        )
                        for idx, (pep, ez) in enumerate(
                            [
                                ("GILGFVFTK", "trypsin"),
                                ("GILGFVFTR", "trypsin"),
                                ("GILGFVFTL", "trypsin"),
                                ("GILGFVFTL", "chymotrypsin"),
                                ("GILGFVFTF", "chymotrypsin"),
                                ("GILGFVFTK", "chymotrypsin"),
                                ("GILGFVFTK", "lysc"),
                                ("GILGFVFTR", "lysc"),
                                ("GILGFVFTE", "gluc"),
                                ("GILGFVFTK", "gluc"),
                            ]
                        )
                    ]
                    ep_fb = model.forward_batch(enz_probe_rows, compute_receptors=False)
                    ec = [float(x) for x in ep_fb["primary_values"].detach().float().cpu().tolist()]
                    q1_enzyme_probe = {
                        "trypsin_KR_minus_L": round(0.5 * (ec[0] + ec[1]) - ec[2], 4),
                        "chymo_FL_minus_K": round(0.5 * (ec[3] + ec[4]) - ec[5], 4),
                        "lysc_K_minus_R": round(ec[6] - ec[7], 4),
                        "gluc_E_minus_K": round(ec[8] - ec[9], 4),
                    }

                    # 7b. General I/O sanity (C2 delta_load, tx:HLA-DM, exog, same_chain)
                    m_c1_sc_f = replace(m_c1, grooves_on_same_chain=False)
                    io_rows = [
                        Observation(
                            observation_id="io_c1_wt",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="GILGFVFTL",
                            mhc=(m_c1,),
                            context=Context(coreceptor="CD8"),
                            value=0.0,
                        ),
                        Observation(
                            observation_id="io_c1_exog",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="GILGFVFTL",
                            mhc=(m_c1,),
                            context=Context(coreceptor="CD8", delivery="peptide"),
                            value=0.0,
                        ),
                        Observation(
                            observation_id="io_c1_scF",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="GILGFVFTL",
                            mhc=(m_c1_sc_f,),
                            context=Context(coreceptor="CD8"),
                            value=0.0,
                        ),
                        Observation(
                            observation_id="io_c2_ha",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="PKYVKQNTLKLAT",
                            mhc=(m_c2,),
                            context=Context(coreceptor="CD4"),
                            value=0.0,
                        ),
                        Observation(
                            observation_id="io_c2_polyD",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="DDDDDDDDDDDDD",
                            mhc=(m_c2,),
                            context=Context(coreceptor="CD4"),
                            value=0.0,
                        ),
                        Observation(
                            observation_id="io_c2_txdm",
                            source="val_probe",
                            endpoint="elution_observation",
                            peptide="PKYVKQNTLKLAT",
                            mhc=(m_c2,),
                            context=Context(
                                coreceptor="CD4",
                                interventions={"transfection:HLA-DM": ContextAssertion("present")},
                            ),
                            value=0.0,
                        ),
                    ]
                    io_out = model.predict_panel(io_rows)
                    general_io_probe = {
                        "c2_ha_minus_polyD_pres": round(
                            float(io_out[3]["presentation"]["surface_presentation"][0].item())
                            - float(io_out[4]["presentation"]["surface_presentation"][0].item()),
                            4,
                        ),
                        "c2_ha_minus_polyD_phys": round(
                            float(
                                io_out[3]["presentation"]["surface_presentation_physics"][0].item()
                            )
                            - float(
                                io_out[4]["presentation"]["surface_presentation_physics"][0].item()
                            ),
                            4,
                        ),
                        "tx_hladm_dpres": round(
                            float(io_out[5]["presentation"]["surface_presentation"][0].item())
                            - float(io_out[3]["presentation"]["surface_presentation"][0].item()),
                            4,
                        ),
                        "exog_pep_dpres": round(
                            float(io_out[1]["presentation"]["surface_presentation"][0].item())
                            - float(io_out[0]["presentation"]["surface_presentation"][0].item()),
                            4,
                        ),
                        "same_chain_delta_kd": round(
                            abs(
                                float(io_out[2]["binding"]["canonical_kd"][0].item())
                                - float(io_out[0]["binding"]["canonical_kd"][0].item())
                            ),
                            4,
                        ),
                    }

                    # 7c. Paired-TCR CDR3 sensitivity + held-out TCR shuffle AUROC
                    _ta1 = (
                        "AQSVTQLDSHVSVSEGTPVLLRCNYSSSYSPSLFWYVQHPNKGLQLLLKYTSAATLVKGINGF"
                        "EAEFKKSETSFHLTKPSAHMSDAAEYFCAVSGAGSYQLTFGKGTKLSVIP"
                    )
                    _tb1 = (
                        "GVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYN"
                        "VSRSTTEDFPLRLLSAAPSQTSVYFCASSIRSSYEQYFGPGTRLTVT"
                    )
                    _tb1_mut = _tb1.replace("CASSIRSSYEQYF", "CASSGGGGGGGGF")
                    _ta2 = (
                        "KQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLN"
                        "ASLDKSSGRSTLYIAASQPGDSATYLCAVRPTSGGSYIPTFGRGTSLIVHP"
                    )
                    _tb2 = (
                        "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHNSMYWYRQDPGMGLRLIYYSASEGTTDKGEVPNG"
                        "YNVSRLNKREFSLRLESAAPSQTSVYFCASSEVGLAGGYNEQFFGPGTRLTVL"
                    )
                    tcr_p_rows = [
                        Observation(
                            observation_id="tp_wt",
                            source="val_probe",
                            endpoint="tcr_binding",
                            peptide="GILGFVFTL",
                            mhc=(m_c1,),
                            context=Context(coreceptor="CD8"),
                            tcr_a=_ta1,
                            tcr_b=_tb1,
                            value=0.0,
                        ),
                        Observation(
                            observation_id="tp_mutcdr3",
                            source="val_probe",
                            endpoint="tcr_binding",
                            peptide="GILGFVFTL",
                            mhc=(m_c1,),
                            context=Context(coreceptor="CD8"),
                            tcr_a=_ta1,
                            tcr_b=_tb1_mut,
                            value=0.0,
                        ),
                        Observation(
                            observation_id="tp_unrel",
                            source="val_probe",
                            endpoint="tcr_binding",
                            peptide="GILGFVFTL",
                            mhc=(m_c1,),
                            context=Context(coreceptor="CD8"),
                            tcr_a=_ta2,
                            tcr_b=_tb2,
                            value=0.0,
                        ),
                    ]
                    tp_out = model.predict_panel(tcr_p_rows)
                    paired_tcr_probe = {
                        "cdr3_mut_delta_bind": round(
                            abs(
                                float(tp_out[0]["receptors"]["pmhc_tcr_binding"][0].item())
                                - float(tp_out[1]["receptors"]["pmhc_tcr_binding"][0].item())
                            ),
                            4,
                        ),
                        "unrel_tcr_delta_bind": round(
                            abs(
                                float(tp_out[0]["receptors"]["pmhc_tcr_binding"][0].item())
                                - float(tp_out[2]["receptors"]["pmhc_tcr_binding"][0].item())
                            ),
                            4,
                        ),
                        "cdr3_mut_delta_resp": round(
                            abs(
                                float(tp_out[0]["receptors"]["pmhc_tcr_response"][0].item())
                                - float(tp_out[1]["receptors"]["pmhc_tcr_response"][0].item())
                            ),
                            4,
                        ),
                    }
                    # Held-out paired-TCR shuffle AUROC on real paired VAL positives (if >= 4 exist)
                    val_paired_pos = [
                        r
                        for r in tc_val
                        if r.mhc
                        and (r.tcr_a or r.tcr_b)
                        and r.value is not None
                        and float(r.value) > 0.5
                    ]
                    uniq_p_tcr: list[Observation] = []
                    seen_pt: set[tuple[str, str, str]] = set()
                    for r in val_paired_pos:
                        pk = (r.peptide, r.tcr_a or "", r.tcr_b or "")
                        if pk not in seen_pt:
                            seen_pt.add(pk)
                            uniq_p_tcr.append(r)
                        if len(uniq_p_tcr) >= 64:
                            break
                    if len(uniq_p_tcr) >= 4:
                        eval_tcr_rows: list[Observation] = []
                        eval_tcr_y: list[float] = []
                        n_pt = len(uniq_p_tcr)
                        for idx_p, r_p in enumerate(uniq_p_tcr):
                            eval_tcr_rows.append(replace(r_p, endpoint="tcr_binding"))
                            eval_tcr_y.append(1.0)
                            # Deterministic cyclic mismatched TCR (different peptide!)
                            r_neg = uniq_p_tcr[(idx_p + 1) % n_pt]
                            for off in range(1, n_pt):
                                cand_n = uniq_p_tcr[(idx_p + off) % n_pt]
                                if cand_n.peptide != r_p.peptide and (
                                    cand_n.tcr_a != r_p.tcr_a or cand_n.tcr_b != r_p.tcr_b
                                ):
                                    r_neg = cand_n
                                    break
                            eval_tcr_rows.append(
                                replace(
                                    r_p,
                                    observation_id=f"{r_p.observation_id}:shuf",
                                    endpoint="tcr_binding",
                                    tcr_a=r_neg.tcr_a,
                                    tcr_b=r_neg.tcr_b,
                                )
                            )
                            eval_tcr_y.append(0.0)
                        tcr_scores: list[float] = []
                        for s0 in range(0, len(eval_tcr_rows), chunk_size):
                            bo = model.forward_batch(
                                eval_tcr_rows[s0 : s0 + chunk_size], compute_receptors=False
                            )
                            tcr_scores.extend(bo["primary_mu"].detach().float().cpu().tolist())
                        paired_tcr_probe["val_paired_n"] = n_pt
                        paired_tcr_probe["val_tcr_shuffle_auroc"] = round(
                            float(roc_auc_score(eval_tcr_y, tcr_scores)), 4
                        )

    _hl_ii_entry = iso_hl.get("II__fluorescence__clean") or {}
    _hl_ii_rho = _hl_ii_entry.get("spearman") if isinstance(_hl_ii_entry, dict) else None
    _xsp_zf_aucs = [
        float(v["auroc_pres_zero_flank"])
        for v in xsp_val.values()
        if isinstance(v, dict) and v.get("auroc_pres_zero_flank") is not None
    ]
    _xsp_zf_mean = round(float(np.mean(_xsp_zf_aucs)), 4) if _xsp_zf_aucs else None

    rec = {
        "step": step_num,
        "eval_sec": round(time.monotonic() - t_ev, 1),
        "ic50_i": round(ic50_i_sp, 4),
        "ic50_i_radio": ic50_i_radio,
        "ic50_i_fluor": ic50_i_fluor,
        "ic50_ii": round(ic50_ii_sp, 4),
        "ic50_ii_radio": ic50_ii_radio,
        "ic50_ii_fluor": ic50_ii_fluor,
        "hl_rho": round(hl_sp, 4),
        "hl_clean74_rho": hl_clean_rho,
        "half_life_class_i": hl_clean_rho,
        "half_life_class_ii": _hl_ii_rho,
        "half_life_class_ii_clean17": hl_c2_clean17_rho,
        "expanded_stability_val": exp_stab_summary,
        "hl_clean74_pr": hl_clean_pr,
        "cross_species_zero_flank_mean_auroc": _xsp_zf_mean,
        "cd8_auc": round(cd8_auc, 4) if cd8_auc is not None else None,
        "cd8_macro_auc": cd8_macro_auc,
        "cd8_multimer_auc": _tc_fam("I__pmhc_multimer"),
        "cd8_soluble_auc": _tc_fam("I__soluble_factor_release"),
        "cd8_act_auc": _tc_fam("I__activation_or_proliferation"),
        "cd8_cyto_auc": _tc_fam("I__cytotoxicity"),
        "cd4_auc": round(cd4_auc, 4) if cd4_auc is not None else None,
        "cd4_macro_auc": cd4_macro_auc,
        "cd4_multimer_auc": _tc_fam("II__pmhc_multimer"),
        "cd4_soluble_auc": _tc_fam("II__soluble_factor_release"),
        "cd4_act_auc": _tc_fam("II__activation_or_proliferation"),
        **{k: round(v, 4) for k, v in ppv_res.items()},
        **ppv_per_allele,
        "ppv_eval_counts": ppv_counts,
        "ppv_mhc_sha256": digest,
        "isolated_binding": iso_bind,
        "isolated_half_life": iso_hl,
        "isolated_tcell": iso_tc,
        "q1_direct_cleavage_val": q1_cleave_val,
        "cross_species_val": xsp_val,
        "groove_geometry": gg_audit,
        "mechanistic_audit": mech_audit,
        "paired_tcr_probe": paired_tcr_probe,
        "q1_enzyme_probe": q1_enzyme_probe,
        "general_io_probe": general_io_probe,
    }
    rec["release_gates"] = summarize_release_gates(
        rec, val_history=val_history, corpus_manifest=corpus_manifest
    )
    flk_c = (mech_audit or {}).get("flank_missingness_shortcut") or {}
    print(
        f"[v6-val] step={step_num:4d} ({rec['eval_sec']}s) | "
        f"1:99 I={rec['ppv_1to99_I_pres']:.4f} "
        f"(zf={rec.get('ppv_1to99_I_pres_zero_flank')} Phys={rec['ppv_1to99_I_physics']:.4f}) | "
        f"II={rec['ppv_1to99_II_pres']:.4f} "
        f"(zf={rec.get('ppv_1to99_II_pres_zero_flank')} Phys={rec['ppv_1to99_II_physics']:.4f}) | "
        f"IC50 I={rec['ic50_i']:.4f} II={rec['ic50_ii']:.4f} | "
        f"HalfLife I={rec['half_life_class_i']} II={rec['half_life_class_ii']} "
        f"(c17={rec.get('half_life_class_ii_clean17')}) | "
        f"CD8={rec['cd8_macro_auc']} (MM={rec['cd8_multimer_auc']}) "
        f"CD4={rec['cd4_macro_auc']} | "
        f"XSp_zf={rec['cross_species_zero_flank_mean_auroc']} "
        f"flank_shift={flk_c.get('max_abs_shift')}",
        flush=True,
    )
    if general_io_probe or q1_enzyme_probe or paired_tcr_probe:
        print(
            f"[v6-io]  step={step_num:4d} | "
            f"C2_HA-polyD(pres={general_io_probe.get('c2_ha_minus_polyD_pres')}, "
            f"phys={general_io_probe.get('c2_ha_minus_polyD_phys')}) "
            f"txDM={general_io_probe.get('tx_hladm_dpres')} "
            f"exog={general_io_probe.get('exog_pep_dpres')} "
            f"sameChain={general_io_probe.get('same_chain_delta_kd')} | "
            f"Tryp={q1_enzyme_probe.get('trypsin_KR_minus_L')} "
            f"Chym={q1_enzyme_probe.get('chymo_FL_minus_K')} | "
            f"TCR_CDR3={paired_tcr_probe.get('cdr3_mut_delta_bind')} "
            f"TCR_shufAUC={paired_tcr_probe.get('val_tcr_shuffle_auroc')}",
            flush=True,
        )
    return rec


def save_v6_checkpoint(
    path: Path,
    *,
    step: int,
    run_id: str,
    run_name: str,
    size_preset: str,
    model_config: Mapping[str, Any],
    model: Any,
    optimizer: Any,
    famo: Any,
    rng: random.Random,
    val_history: Sequence[Mapping[str, Any]],
    ema: Any | None = None,
) -> None:
    """Save complete continuation checkpoint (weights + EMA + optimizer + FAMO + RNG) (#211)."""
    import numpy as np
    import torch

    rng_state: dict[str, Any] = {
        "py": rng.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
    from presto.models.presto_v8 import clean_v8_state_dict

    ema_sd: dict[str, Any] | None = None
    if ema is not None:
        raw_ema = ema.state()
        ema_sd = {
            **raw_ema,
            "shadow": clean_v8_state_dict(raw_ema.get("shadow") or {}),
        }
    payload = {
        "step": int(step),
        "run_id": str(run_id),
        "run_name": str(run_name),
        "size_preset": str(size_preset),
        "model_config": dict(model_config),
        "model_state_dict": clean_v8_state_dict(model.state_dict()),
        "ema_state_dict": ema_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "famo_state_dict": famo.state_dict() if famo is not None else None,
        "rng_state": rng_state,
        "val_history": list(val_history),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def restore_v6_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any | None,
    famo: Any | None,
    rng: random.Random | None,
    device: Any,
    ema: Any | None = None,
    weights_only_warm_start: bool = False,
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Restore full continuation state (or explicit weights-only warm start) (#211)."""
    import numpy as np
    import torch

    from presto.models.presto_v8 import clean_v8_state_dict

    ckpt = torch.load(path, map_location=device, weights_only=False)
    clean_sd = clean_v8_state_dict(ckpt["model_state_dict"])
    # Map clean keys onto compiled model keys if torch.compile wrapped submodules
    cur_keys = list(model.state_dict().keys())
    if any("._orig_mod." in k or k.startswith("_orig_mod.") for k in cur_keys):
        remapped = {
            k: clean_sd[k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")]
            for k in cur_keys
            if k.replace("._orig_mod.", ".").removeprefix("_orig_mod.") in clean_sd
        }
        model.load_state_dict(remapped, strict=True)
    else:
        model.load_state_dict(clean_sd, strict=True)
    if weights_only_warm_start:
        return 0, [], ckpt.get("run_id")
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        saved_ema = ckpt["ema_state_dict"]
        saved_shadow = clean_v8_state_dict(saved_ema.get("shadow") or {})
        if list(saved_shadow) == list(ema.names):
            ema.updates = int(saved_ema.get("updates", 0))
            ema.shadow = {n: saved_shadow[n].to(device) for n in ema.names}
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if famo is not None and ckpt.get("famo_state_dict") is not None:
        famo.load_state_dict(ckpt["famo_state_dict"])
    rs = ckpt.get("rng_state") or {}
    if rng is not None and "py" in rs:
        rng.setstate(rs["py"])
    if "np" in rs:
        np.random.set_state(rs["np"])
    if "torch_cpu" in rs and rs["torch_cpu"] is not None:
        torch.set_rng_state(rs["torch_cpu"].detach().cpu().to(dtype=torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in rs and rs["torch_cuda"]:
        cuda_states = [s.detach().cpu().to(dtype=torch.uint8) for s in rs["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
    return int(ckpt.get("step", 0)), list(ckpt.get("val_history") or []), ckpt.get("run_id")


def resolve_auto_resume_checkpoint(
    *,
    out_dir: Path,
    vol_out_prefix: str,
    fetch_fn: Any | None = None,
    resume_from: str = "",
    auto_resume: bool = False,
) -> tuple[str, Path | None, bool]:
    """Resolve an idempotent Spot auto-resume checkpoint without discarding prior progress.

    Returns ``(effective_resume_from, local_ckpt_path, did_auto_resume)``:
      1. Explicit ``resume_from`` always takes precedence (``did_auto_resume=False``).
      2. If ``auto_resume`` is False, returns ``("", None, False)``.
      3. Checks local ``out_dir / "last.pt"`` first (same-disk restart).
      4. Otherwise attempts ``fetch_fn(f"{vol_out_prefix}/last.pt")`` (Modal Volume recovery
         after Spot preemption onto a fresh VM); falls back cleanly to a fresh start if absent.
    """
    if resume_from:
        return resume_from, None, False
    if not auto_resume:
        return "", None, False
    local_last = out_dir / "last.pt"
    if local_last.is_file() and local_last.stat().st_size > 0:
        return str(local_last), local_last, True
    if fetch_fn is not None and vol_out_prefix:
        remote_rel = f"{vol_out_prefix}/last.pt"
        try:
            pulled = fetch_fn(remote_rel)
            if isinstance(pulled, Path) and pulled.is_file() and pulled.stat().st_size > 0:
                return str(pulled), pulled, True
        except Exception:
            pass
    return "", None, False


def _detect_backend() -> str:
    if Path("/volume").is_dir() and os.environ.get("MODAL_TASK_ID"):
        return "modal"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    if os.environ.get("RUNPLZ_OUT"):
        return "runplz_other"
    return "local"


_USE_MODAL_VOLUME_MOUNT = os.environ.get("PRESTO_MOUNT_VOLUME", "").strip().lower() in (
    "1",
    "true",
    "yes",
) or ("modal" in sys.argv[:3] and "colab" not in sys.argv[:3])
_VOLUMES = {"/out": VOLUME_NAME} if _USE_MODAL_VOLUME_MOUNT else None


def resolve_pool_cap_limits(pool_cap_mode: str, sys_ram_gb: float) -> dict[str, int | None]:
    """Resolve per-pool ``max_rows`` limits from ``pool_cap_mode`` and host RAM.

    ``"uncapped"`` / ``"full_uncapped"`` loads 100% of every shard (zero dropped rows;
    ~1.1 GB Zstd Arrow RAM for full Hitlist v14). Legacy modes remain unchanged.
    """
    mode = str(pool_cap_mode or "auto").strip().lower()
    if mode in ("uncapped", "full_uncapped"):
        return {
            "elut_i": None,
            "elut_ii": None,
            "untyped_elution_ms": None,
            "bind_ii": None,
            "tcell_i": None,
            "tcell_ii": None,
            "bulk": None,
            "quant_apc": None,
        }
    high_ram = (
        (sys_ram_gb >= 16.0)
        if mode == "auto"
        else (mode in ("full", "full_corpus") or sys_ram_gb >= 16.0)
    )
    tight_ram = sys_ram_gb < 16.0
    very_tight_ram = sys_ram_gb < 10.0
    return {
        "elut_i": (
            1_200_000
            if high_ram
            else (75_000 if very_tight_ram else (220_000 if tight_ram else 450_000))
        ),
        "elut_ii": (
            800_000
            if high_ram
            else (75_000 if very_tight_ram else (220_000 if tight_ram else 350_000))
        ),
        "untyped_elution_ms": (
            None
            if high_ram
            else (50_000 if very_tight_ram else (150_000 if tight_ram else 300_000))
        ),
        "bind_ii": 90_000 if very_tight_ram else (250_000 if tight_ram else None),
        "tcell_i": 60_000 if very_tight_ram else None,
        "tcell_ii": 40_000 if very_tight_ram else None,
        "bulk": 25_000 if very_tight_ram else (60_000 if tight_ram else 120_000),
        "quant_apc": (
            None
            if high_ram
            else (35_000 if very_tight_ram else (100_000 if tight_ram else 200_000))
        ),
    }


def compute_aux_batch_scale(batch_size: int, scale_aux_with_batch_size: bool) -> float:
    """Scale auxiliary pool draws proportionally to ``batch_size / 512`` when enabled."""
    if not scale_aux_with_batch_size:
        return 1.0
    return max(1.0, float(batch_size) / 512.0)


def _canonicalize_stability_value_unit(value: Any, unit: Any) -> tuple[Any, str]:
    """Normalize stability scalar measurement value + unit for duplicate comparison (#273)."""
    unit_norm = str(unit or "").strip().lower()
    if value is None:
        return None, unit_norm
    try:
        val_f = float(value)
    except (TypeError, ValueError):
        return str(value).strip(), unit_norm
    if not math.isfinite(val_f):
        return str(value), unit_norm
    if unit_norm in ("h", "hr", "hrs", "hour", "hours"):
        return round(val_f * 60.0, 9), "min"
    if unit_norm in ("s", "sec", "secs", "second", "seconds"):
        return round(val_f / 60.0, 9), "min"
    if unit_norm in ("m", "min", "mins", "minute", "minutes"):
        return round(val_f, 9), "min"
    if unit_norm in ("c", "degc", "celsius", "°c"):
        return round(val_f, 9), "c"
    if unit_norm in ("k", "kelvin"):
        return round(val_f - 273.15, 9), "c"
    if unit_norm in ("1/min", "min^-1", "min-1"):
        return round(val_f / 60.0, 9), "1/s"
    if unit_norm in ("1/s", "s^-1", "s-1", "1/sec"):
        return round(val_f, 9), "1/s"
    return round(val_f, 9), unit_norm


def _sortable_identity_token(obj: Any) -> str:
    """Produce a type-safe, deterministic string sort key for arbitrary nested identity tuples."""
    if obj is None:
        return "N:"
    if isinstance(obj, bool):
        return f"B:{int(obj)}"
    if isinstance(obj, (int, float)):
        return f"F:{obj!r}"
    if isinstance(obj, str):
        return f"S:{obj}"
    if isinstance(obj, (tuple, list)):
        return "(" + ",".join(_sortable_identity_token(x) for x in obj) + ")"
    return f"O:{obj!r}"


def stability_record_identity_keys(obs: Any) -> tuple[tuple[Any, ...], tuple[Any, ...] | None]:
    """Build complete record & candidate identity keys for stability supplement merging (#273).

    Includes peptide, endpoint, ALL MHC candidates (both grooves, stalks, class, and chain
    topology), source, study/reference provenance, measurement value/qualifier/unit, assay
    method descriptor, and record identity (``observation_id`` plus optional upstream
    ``assay_iri``).
    """
    peptide = str(getattr(obs, "peptide", "") or "").strip().upper()
    endpoint = str(getattr(obs, "endpoint", "") or "").strip().lower()

    mhc_raw = tuple(getattr(obs, "mhc", ()) or ())
    cand_tuples: list[tuple[Any, ...]] = []
    for m in mhc_raw:
        m_cls = (
            str(getattr(m, "class_override", None) or getattr(m, "mhc_class", None) or "")
            .strip()
            .upper()
        )
        g1 = str(getattr(m, "groove1", "") or "").strip().upper()
        g2 = str(getattr(m, "groove2", "") or "").strip().upper()
        s1 = str(getattr(m, "stalk1", None) or "").strip().upper()
        s2 = str(getattr(m, "stalk2", None) or "").strip().upper()
        same_chain = getattr(m, "grooves_on_same_chain", None)
        cand_tuples.append((m_cls, g1, g2, s1, s2, same_chain))
    candidates_key = tuple(sorted(cand_tuples, key=_sortable_identity_token))

    source = str(getattr(obs, "source", "") or "").strip().lower()
    prov_obj = getattr(obs, "provenance", None)
    prov: Mapping[str, Any] = prov_obj if isinstance(prov_obj, Mapping) else {}
    raw_obj = prov.get("raw_record")
    raw: Mapping[str, Any] = raw_obj if isinstance(raw_obj, Mapping) else {}

    study_id = ""
    for k in ("study_id", "study", "pmid", "reference_id", "reference_iri"):
        v = prov.get(k)
        if v is None:
            v = raw.get(k)
        if v is not None and str(v).strip():
            study_id = str(v).strip().lower()
            break

    source_dataset = ""
    for k in ("source_dataset", "dataset_id"):
        v = prov.get(k)
        if v is None:
            v = raw.get(k)
        if v is not None and str(v).strip():
            source_dataset = str(v).strip().lower()
            break

    assay_iri_val = prov.get("assay_iri")
    if assay_iri_val is None:
        assay_iri_val = raw.get("assay_iri")
    assay_iri = str(assay_iri_val or "").strip().lower()

    qualifier = str(getattr(obs, "qualifier", "=") or "=").strip()
    canon_val, canon_unit = _canonicalize_stability_value_unit(
        getattr(obs, "value", None), getattr(obs, "unit", None)
    )

    am = getattr(obs, "assay_method", None)
    if am is not None:
        assay_sig: tuple[Any, ...] | None = (
            str(getattr(am, "preparation", "") or "").strip().lower(),
            str(getattr(am, "mechanism", "") or "").strip().lower(),
            str(getattr(am, "detector", "") or "").strip().lower(),
        )
    else:
        assay_sig = None

    obs_id = str(getattr(obs, "observation_id", "") or "").strip()
    evidence_core = (
        peptide,
        endpoint,
        candidates_key,
        source,
        study_id,
        qualifier,
        canon_val,
        canon_unit,
        assay_sig,
    )
    exact_key = ("record", evidence_core, source_dataset, obs_id)
    assay_iri_key = ("assay_iri", evidence_core, assay_iri) if assay_iri else None
    return exact_key, assay_iri_key


def merge_stability_supplements(
    native_rows: Sequence[Any],
    *supplement_batches: Sequence[Any],
) -> tuple[list[Any], dict[str, Any]]:
    """Merge supplemental stability observations without dropping distinct evidence (#273).

    - Preserves all ``native_rows`` as the authoritative base pool.
    - Deduplicates supplemental rows ONLY when they match complete record + candidate +
      source/study + measurement identity (exact record key or shared upstream ``assay_iri``).
    - Guarantees deterministic row-order invariance across supplemental input permutations.
    - Returns ``(merged_rows, receipt)`` accounting for all inputs and exclusions.
    """
    merged: list[Any] = list(native_rows)
    seen_exact: set[tuple[Any, ...]] = set()
    seen_iri: set[tuple[Any, ...]] = set()
    for row in merged:
        exact_k, iri_k = stability_record_identity_keys(row)
        seen_exact.add(exact_k)
        if iri_k is not None:
            seen_iri.add(iri_k)

    all_supp: list[Any] = []
    for batch in supplement_batches:
        if batch:
            all_supp.extend(batch)

    # Sort supplemental candidates deterministically by complete identity so output and
    # duplicate resolution are 100% invariant to input row order.
    keyed_supp: list[tuple[str, tuple[Any, ...], tuple[Any, ...] | None, Any]] = []
    for row in all_supp:
        exact_k, iri_k = stability_record_identity_keys(row)
        sort_tok = (
            f"{_sortable_identity_token(exact_k)}|{_sortable_identity_token(iri_k)}|"
            f"{str(getattr(row, 'observation_id', '') or '')}"
        )
        keyed_supp.append((sort_tok, exact_k, iri_k, row))
    keyed_supp.sort(key=lambda item: item[0])

    kept_supp = 0
    dup_exact = 0
    dup_iri = 0
    dropped_ids: list[str] = []
    for _sort_tok, exact_k, iri_k, row in keyed_supp:
        if exact_k in seen_exact:
            dup_exact += 1
            dropped_ids.append(str(getattr(row, "observation_id", "") or ""))
            continue
        if iri_k is not None and iri_k in seen_iri:
            dup_iri += 1
            dropped_ids.append(str(getattr(row, "observation_id", "") or ""))
            continue
        seen_exact.add(exact_k)
        if iri_k is not None:
            seen_iri.add(iri_k)
        merged.append(row)
        kept_supp += 1

    receipt: dict[str, Any] = {
        "native_input_rows": len(native_rows),
        "supplement_input_rows": len(all_supp),
        "supplement_kept_rows": kept_supp,
        "supplement_duplicates_dropped": dup_exact + dup_iri,
        "duplicates_dropped_by_reason": {
            "exact_record_identity": dup_exact,
            "canonical_assay_iri": dup_iri,
        },
        "merged_before_quarantine_rows": len(merged),
        "dropped_observation_ids_sample": dropped_ids[:20],
    }
    return merged, receipt


class RunnerBatchAllocationConfig:
    """Shared effective allocation parameters driving both Step-0 projections and step draws."""

    __slots__ = (
        "apc_batch_size",
        "aux_every_k_steps",
        "balanced_wave11_phys",
        "batch_size",
        "boost_cls2_ba",
        "enzyme_contrast_weight",
        "is_v8",
        "nested_batch_pairs",
        "nested_consistency_weight",
        "progressive_curriculum",
        "protected_core_famo",
        "q1_num_buckets",
        "qabund_w10_rows",
        "qad_i_rows",
        "qad_ii_rows",
        "quant_allele_diff_pairs_i",
        "quant_allele_diff_pairs_ii",
        "quant_allele_diff_weight",
        "scale_aux_with_batch_size",
        "stage1b_mhc_weight",
        "stage_fracs",
        "suppress_raw_nk",
        "suppress_raw_qms",
        "suppress_raw_yeast",
        "tcr_paired_batch_size",
        "total_steps",
        "use_multipass_recipe",
        "use_untyped_elution_ms",
        "use_wave10_shards",
        "use_wave11_shards",
        "w11_phys_all_rows",
        "w11_phys_bucket_count",
        "w11_run_count",
        "w11_run_row_lengths",
    )

    def __init__(
        self,
        *,
        batch_size: int,
        total_steps: int,
        use_multipass_recipe: bool = True,
        protected_core_famo: bool = False,
        boost_cls2_ba: bool = False,
        is_v8: bool = True,
        use_untyped_elution_ms: bool = True,
        use_wave10_shards: bool = False,
        use_wave11_shards: bool = False,
        balanced_wave11_phys: bool = False,
        scale_aux_with_batch_size: bool = True,
        progressive_curriculum: bool = False,
        stage_fracs: tuple[float, float, float, float, float] = (0.05, 0.17, 0.54, 0.12, 0.12),
        stage1b_mhc_weight: float = 0.0,
        apc_batch_size: int = 32,
        tcr_paired_batch_size: int = 16,
        nested_consistency_weight: float = 0.0,
        nested_batch_pairs: int = 24,
        quant_allele_diff_weight: float = 0.0,
        quant_allele_diff_pairs_i: int = 12,
        quant_allele_diff_pairs_ii: int = 24,
        enzyme_contrast_weight: float = 0.0,
        q1_num_buckets: int = 0,
        qabund_w10_rows: int | None = None,
        w11_run_count: int = 0,
        w11_run_row_lengths: tuple[int, ...] = (),
        w11_phys_all_rows: int | None = None,
        w11_phys_bucket_count: int = 0,
        qad_i_rows: int | None = None,
        qad_ii_rows: int | None = None,
        suppress_raw_yeast: bool = False,
        suppress_raw_nk: bool = False,
        suppress_raw_qms: bool = False,
        aux_every_k_steps: int = 1,
    ) -> None:
        self.batch_size = int(batch_size)
        self.total_steps = int(total_steps)
        self.use_multipass_recipe = bool(use_multipass_recipe)
        self.protected_core_famo = bool(protected_core_famo)
        self.boost_cls2_ba = bool(boost_cls2_ba)
        self.is_v8 = bool(is_v8)
        self.use_untyped_elution_ms = bool(use_untyped_elution_ms)
        self.use_wave10_shards = bool(use_wave10_shards)
        self.use_wave11_shards = bool(use_wave11_shards)
        self.balanced_wave11_phys = bool(balanced_wave11_phys)
        self.scale_aux_with_batch_size = bool(scale_aux_with_batch_size)
        self.progressive_curriculum = bool(progressive_curriculum)
        self.stage_fracs = stage_fracs
        self.stage1b_mhc_weight = float(stage1b_mhc_weight)
        self.apc_batch_size = int(apc_batch_size)
        self.tcr_paired_batch_size = int(tcr_paired_batch_size)
        self.nested_consistency_weight = float(nested_consistency_weight)
        self.nested_batch_pairs = int(nested_batch_pairs)
        self.quant_allele_diff_weight = float(quant_allele_diff_weight)
        self.quant_allele_diff_pairs_i = int(quant_allele_diff_pairs_i)
        self.quant_allele_diff_pairs_ii = int(quant_allele_diff_pairs_ii)
        self.enzyme_contrast_weight = float(enzyme_contrast_weight)
        self.q1_num_buckets = int(q1_num_buckets)
        self.qabund_w10_rows = qabund_w10_rows
        self.w11_run_count = int(w11_run_count)
        self.w11_run_row_lengths = tuple(w11_run_row_lengths)
        self.w11_phys_all_rows = w11_phys_all_rows
        self.w11_phys_bucket_count = int(w11_phys_bucket_count)
        self.qad_i_rows = qad_i_rows
        self.qad_ii_rows = qad_ii_rows
        self.suppress_raw_yeast = bool(suppress_raw_yeast)
        self.suppress_raw_nk = bool(suppress_raw_nk)
        self.suppress_raw_qms = bool(suppress_raw_qms)
        self.aux_every_k_steps = max(1, int(aux_every_k_steps))


class StepStreamAllocation:
    """Exact per-step stream request counts produced by ``RunnerBatchAllocator``."""

    __slots__ = ("counts", "stage", "step", "sub_counts")

    def __init__(
        self,
        *,
        step: int,
        stage: dict[str, Any],
        counts: dict[str, int],
        sub_counts: dict[str, int],
    ) -> None:
        self.step = int(step)
        self.stage = stage
        self.counts = counts
        self.sub_counts = sub_counts


class RunnerBatchAllocator:
    """Single source of truth for Step-0 epoch projections AND per-step sampler draws (#255, #256).

    Incorporates CLI overrides (``apc_batch_size``, ``tcr_paired_batch_size``,
    ``nested_batch_pairs``, ``quant_allele_diff_*``, ``enzyme_contrast_weight``,
    ``scale_aux_with_batch_size``), Wave 10/11 flags, progressive curriculum stage gates,
    and run-wide ``max_target_epochs`` Bresenham budgets so projected and actual requests agree.
    """

    def __init__(
        self,
        recipe: Any,
        pool_sizes: Mapping[str, int],
        config: RunnerBatchAllocationConfig,
        *,
        exact_ligand_batch_size: int = 0,
    ) -> None:
        from presto.data.batch_recipe import CANONICAL_STREAM_NAMES, scheduled_draws_for_step
        from presto.training.train_v8 import resolve_v8_progressive_stage

        self.recipe = recipe
        self.config = config
        self._canonical_streams = CANONICAL_STREAM_NAMES
        self._scheduled_draws_for_step = scheduled_draws_for_step
        self._resolve_stage = resolve_v8_progressive_stage

        self.exact_ligand_batch_size = exact_ligand_batch_size
        self.total_steps = max(1, int(config.total_steps))
        self.batch_size = max(1, int(config.batch_size))
        self.aux_scale = compute_aux_batch_scale(
            self.batch_size, bool(config.scale_aux_with_batch_size)
        )
        self.pool_sizes: dict[str, int] = {
            name: max(0, int(pool_sizes.get(name, 0))) for name in CANONICAL_STREAM_NAMES
        }

        # Sub-pool capacities for streams split across multiple underlying samplers
        if config.qabund_w10_rows is not None:
            self._qabund_w10_rows = max(0, int(config.qabund_w10_rows))
        elif int(config.w11_run_count) == 0:
            self._qabund_w10_rows = self.pool_sizes["quantitative_ms_abundance"]
        else:
            self._qabund_w10_rows = 0
        self._w11_run_count = max(0, int(config.w11_run_count))
        self._w11_run_capped_lens = tuple(
            min(16, max(0, int(x))) for x in config.w11_run_row_lengths
        )
        if config.w11_phys_all_rows is not None:
            self._w11_phys_all_rows = max(0, int(config.w11_phys_all_rows))
        else:
            self._w11_phys_all_rows = (
                self.pool_sizes["ms_retention_time"] + self.pool_sizes["ms_ion_mobility"]
            )
        self._w11_phys_bucket_count = max(0, int(config.w11_phys_bucket_count))
        if config.qad_i_rows is not None or config.qad_ii_rows is not None:
            self._qad_i_rows = max(0, int(config.qad_i_rows or 0))
            self._qad_ii_rows = max(0, int(config.qad_ii_rows or 0))
        else:
            self._qad_i_rows = 0
            self._qad_ii_rows = self.pool_sizes["cross_allele_affinity_pairs"]

        # Exact stage boundary accounting
        self._use_progressive = bool(config.is_v8 and config.progressive_curriculum)
        if self._use_progressive:
            s1 = resolve_v8_progressive_stage(
                1,
                self.total_steps,
                stage_fracs=config.stage_fracs,
                stage1b_mhc_weight=float(config.stage1b_mhc_weight),
            )
            b1 = min(self.total_steps, int(s1["stage_end"]))
            b2 = b1
            if b1 < self.total_steps:
                s2 = resolve_v8_progressive_stage(
                    b1 + 1,
                    self.total_steps,
                    stage_fracs=config.stage_fracs,
                    stage1b_mhc_weight=float(config.stage1b_mhc_weight),
                )
                b2 = min(self.total_steps, int(s2["stage_end"]))
            b3 = b2
            if b2 < self.total_steps:
                s3 = resolve_v8_progressive_stage(
                    b2 + 1,
                    self.total_steps,
                    stage_fracs=config.stage_fracs,
                    stage1b_mhc_weight=float(config.stage1b_mhc_weight),
                )
                b3 = min(self.total_steps, int(s3["stage_end"]))
            b4 = b3
            if b3 < self.total_steps:
                s4 = resolve_v8_progressive_stage(
                    b3 + 1,
                    self.total_steps,
                    stage_fracs=config.stage_fracs,
                    stage1b_mhc_weight=float(config.stage1b_mhc_weight),
                )
                b4 = min(self.total_steps, int(s4["stage_end"]))
            self._b1, self._b2, self._b3, self._b4 = b1, b2, b3, b4
        else:
            self._b1 = 0
            self._b2 = 0
            self._b3 = 0
            self._b4 = 0

        self._n_stage1 = self._b1
        self._n_stage2 = max(0, self._b2 - self._b1)
        self._n_stage3 = max(0, self._b3 - self._b2)
        self._n_stage4 = max(0, self._b4 - self._b3)
        self._n_stage5 = max(0, self.total_steps - self._b4) if self._use_progressive else 0
        self._n_elution_steps = (
            max(0, self.total_steps - self._b2) if self._use_progressive else self.total_steps
        )
        self._n_stab_steps = (
            max(0, self.total_steps - self._b1) if self._use_progressive else self.total_steps
        )
        self._n_tcell_steps = (
            max(0, self.total_steps - self._b3) if self._use_progressive else self.total_steps
        )

        # Eligible steps per stream for recipe budget resolution (so epoch caps apply cleanly
        # across active steps only, e.g. T-cell streams active in Stages 4-5).
        self._eligible_steps_by_stream: dict[str, int] = {
            name: self._n_elution_steps for name in CANONICAL_STREAM_NAMES
        }
        self._eligible_steps_by_stream["peptide_mhc_stability"] = self._n_stab_steps
        self._eligible_steps_by_stream["class1_tcell_response"] = self._n_tcell_steps
        self._eligible_steps_by_stream["class2_tcell_response"] = self._n_tcell_steps
        self._eligible_steps_by_stream["nk_receptor_binding"] = self._n_tcell_steps
        self._eligible_steps_by_stream["paired_tcr_recognition"] = (
            self._n_stage5 if self._use_progressive else self.total_steps
        )
        self._eligible_steps_by_stream["antigen_processing_cleavage"] = self.total_steps
        self._eligible_steps_by_stream["bulk_proteomics_digests"] = self.total_steps
        self._eligible_steps_by_stream["paired_dia_vs_dda_ms"] = self.total_steps
        self._eligible_steps_by_stream["yeast_display_binding"] = self._n_stab_steps
        self._eligible_steps_by_stream["pdb_crystal_registers"] = self._n_stab_steps
        self._eligible_steps_by_stream["cross_allele_affinity_pairs"] = self._n_stab_steps

        self._recipe_plans = self.recipe.resolve_stream_budgets(
            self.batch_size,
            available_streams=self.pool_sizes,
            total_steps=self.total_steps,
            eligible_steps_by_stream=self._eligible_steps_by_stream,
        )

        # Precompute stability total-budget enforcement across Stage 2 + Stages 3-5
        self._stab_capped_budget: int | None = None
        if config.use_multipass_recipe and self.recipe.has("peptide_mhc_stability"):
            stab_plan = self._recipe_plans.get("peptide_mhc_stability")
            if (
                stab_plan is not None
                and stab_plan.max_total_draws is not None
                and self._n_stab_steps > 0
            ):
                avail_s = self.pool_sizes["peptide_mhc_stability"]
                st2_uncapped = (
                    min(avail_s, max(1, int(round(self.batch_size * 0.16)))) if avail_s > 0 else 0
                )
                uncapped_tot = (
                    self._n_stage2 * st2_uncapped
                    + self._n_elution_steps * stab_plan.desired_per_step
                )
                if uncapped_tot > stab_plan.max_total_draws:
                    self._stab_capped_budget = stab_plan.max_total_draws

    def stage_for_step(self, step: int) -> dict[str, Any]:
        """Resolve stage dictionary for 1-indexed ``step``."""
        if int(step) < 1:
            raise ValueError(f"step must be >= 1, got {step!r}")
        if self._use_progressive:
            return dict(
                self._resolve_stage(
                    int(step),
                    self.total_steps,
                    stage_fracs=self.config.stage_fracs,
                    stage1b_mhc_weight=float(self.config.stage1b_mhc_weight),
                )
            )
        return {
            "stage_id": 0,
            "stage_name": "joint",
            "q14_lr_scale": 1.0,
            "ms_dedicated_lr_scale": 1.0,
            "mhc_pretrain_weight": 0.0,
            "dia_dda_weight": 0.10 if self.config.use_wave11_shards else 0.0,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": bool(self.config.use_wave11_shards),
            "enable_tcell": True,
            "enable_tcr": True,
            "elution_stage_start": 1,
        }

    def unprojectable_streams(self) -> dict[str, str]:
        """Return streams whose exact per-row exposure cannot be projected deterministically."""
        cfg = self.config
        unproj: dict[str, str] = {}
        if (
            cfg.use_wave11_shards
            and (not cfg.suppress_raw_qms)
            and self._w11_run_count > 0
            and self._n_elution_steps > 0
        ):
            if not self._w11_run_capped_lens:
                unproj["quantitative_ms_abundance"] = (
                    "wave11 run-level sampling draws min(len(run), 16) rows per sampled run; "
                    "per-run lengths unavailable"
                )
            elif len(set(self._w11_run_capped_lens)) > 1:
                unproj["quantitative_ms_abundance"] = (
                    "wave11 run-level sampling draws heterogeneous row counts per sampled run "
                    f"(min={min(self._w11_run_capped_lens)}, max={max(self._w11_run_capped_lens)})"
                )

        if cfg.use_wave11_shards and self._w11_phys_all_rows > 0:
            has_rt = self.pool_sizes["ms_retention_time"] > 0
            has_im = self.pool_sizes["ms_ion_mobility"] > 0
            if has_rt and has_im and not cfg.balanced_wave11_phys and self._n_elution_steps > 0:
                reason = (
                    "sampled from combined w11_phys_all_pool (balanced_wave11_phys=False); "
                    "individual RT vs IM split is stochastic"
                )
                unproj["ms_retention_time"] = reason
                unproj["ms_ion_mobility"] = reason
            elif self._use_progressive and self._n_stage1 > 0 and self._w11_phys_bucket_count > 0:
                reason = (
                    "Stage 1 samples variable-length buckets from combined w11_phys_buckets; "
                    "per-stream RT/IM row exposure during Stage 1 is stochastic"
                )
                if has_rt:
                    unproj["ms_retention_time"] = reason
                if has_im:
                    unproj["ms_ion_mobility"] = reason
        return unproj

    def _recipe_draw_for_elig_step(self, stream_name: str, elig_step: int) -> int:
        plan = self._recipe_plans.get(stream_name)
        if plan is None or plan.desired_per_step <= 0:
            return 0
        if plan.total_budget is not None and plan.eligible_steps and plan.eligible_steps > 0:
            return self._scheduled_draws_for_step(plan.total_budget, plan.eligible_steps, elig_step)
        return plan.desired_per_step

    def step_allocation(self, step: int) -> StepStreamAllocation:
        """Compute exact per-stream sampler request counts for 1-indexed ``step``."""
        step_i = int(step)
        stg = self.stage_for_step(step_i)
        cfg = self.config
        bs = self.batch_size
        aux_scale = self.aux_scale
        avail = self.pool_sizes

        counts: dict[str, int] = {name: 0 for name in self._canonical_streams}
        sub_counts: dict[str, int] = {
            "qabund_w10": 0,
            "w11_runs": 0,
            "w11_phys_all": 0,
            "w10_ms1_half": 0,
            "qad_i": 0,
            "qad_ii": 0,
            "w11_phys_s1_buckets": 0,
            "w11_phys_s1_per_bucket": 0,
        }

        if cfg.progressive_curriculum and not stg["enable_q0"]:
            # Stage 1: MHC-free identifiability pre-anchor
            counts["antigen_processing_cleavage"] = (
                min(avail["antigen_processing_cleavage"], max(32, int(round(bs * 0.50))))
                if avail["antigen_processing_cleavage"] > 0
                else 0
            )
            counts["bulk_proteomics_digests"] = (
                min(avail["bulk_proteomics_digests"], max(16, int(round(bs * 0.25))))
                if avail["bulk_proteomics_digests"] > 0
                else 0
            )
            if cfg.use_wave10_shards:
                sub_counts["w10_ms1_half"] = max(16, int(round(bs * 0.125)))
            if cfg.use_wave11_shards and self._w11_phys_bucket_count > 0:
                sub_counts["w11_phys_s1_buckets"] = min(3, self._w11_phys_bucket_count)
                sub_counts["w11_phys_s1_per_bucket"] = 16
        elif cfg.progressive_curriculum and not stg["enable_elution"]:
            # Stage 2: Q0 Binding & Stability warmup + gentle Stage 1 replay
            n_aq1_raw = max(1, int(round(bs * 0.30)))
            n_al1_raw = max(1, int(round(bs * 0.05)))
            n_aq2_raw = max(1, int(round(bs * 0.32)))
            n_al2_raw = max(1, int(round(bs * 0.05)))
            n_st2_raw = max(1, int(round(bs * 0.16)))
            n_pr2_raw = (
                max(1, int(round(bs * 0.06))) if avail["antigen_processing_cleavage"] > 0 else 0
            )
            n_bk2_raw = max(
                1, bs - n_aq1_raw - n_al1_raw - n_aq2_raw - n_al2_raw - n_st2_raw - n_pr2_raw
            )
            counts["class1_quantitative_affinity"] = min(
                avail["class1_quantitative_affinity"], n_aq1_raw
            )
            counts["class1_qualitative_binding"] = min(
                avail["class1_qualitative_binding"], n_al1_raw
            )
            counts["class2_quantitative_affinity"] = min(
                avail["class2_quantitative_affinity"], n_aq2_raw
            )
            counts["class2_qualitative_binding"] = min(
                avail["class2_qualitative_binding"], n_al2_raw
            )
            if self._stab_capped_budget is not None and self._n_stab_steps > 0:
                stab_elig_idx = max(1, step_i - self._b1)
                counts["peptide_mhc_stability"] = self._scheduled_draws_for_step(
                    self._stab_capped_budget, self._n_stab_steps, stab_elig_idx
                )
            else:
                counts["peptide_mhc_stability"] = min(avail["peptide_mhc_stability"], n_st2_raw)
            counts["antigen_processing_cleavage"] = min(
                avail["antigen_processing_cleavage"], n_pr2_raw
            )
            counts["bulk_proteomics_digests"] = min(avail["bulk_proteomics_digests"], n_bk2_raw)
            if cfg.use_wave10_shards:
                if avail["yeast_display_binding"] > 0 and not cfg.suppress_raw_yeast:
                    counts["yeast_display_binding"] = min(avail["yeast_display_binding"], 48)
                sub_counts["w10_ms1_half"] = 12
            if avail["pdb_crystal_registers"] > 0:
                counts["pdb_crystal_registers"] = min(avail["pdb_crystal_registers"], 16)
        else:
            # Joint mode OR Progressive Stages 3 / 4 / 5
            elut_elig_idx = max(1, step_i - self._b2) if self._use_progressive else step_i
            stab_elig_idx = max(1, step_i - self._b1) if self._use_progressive else step_i
            tc_elig_idx = max(1, step_i - self._b3) if self._use_progressive else step_i

            if cfg.use_multipass_recipe:
                n_elut_i = self._recipe_draw_for_elig_step("class1_elution_ms", elut_elig_idx)
                n_elut_ii = self._recipe_draw_for_elig_step("class2_elution_ms", elut_elig_idx)
                n_elut_untyped = (
                    self._recipe_draw_for_elig_step("untyped_elution_ms", elut_elig_idx)
                    if cfg.use_untyped_elution_ms
                    else 0
                )
                n_aff_qi = self._recipe_draw_for_elig_step(
                    "class1_quantitative_affinity", elut_elig_idx
                )
                n_aff_li = self._recipe_draw_for_elig_step(
                    "class1_qualitative_binding", elut_elig_idx
                )
                n_aff_qii = self._recipe_draw_for_elig_step(
                    "class2_quantitative_affinity", elut_elig_idx
                )
                n_aff_lii = self._recipe_draw_for_elig_step(
                    "class2_qualitative_binding", elut_elig_idx
                )
                if self._stab_capped_budget is not None and self._n_stab_steps > 0:
                    n_stab = self._scheduled_draws_for_step(
                        self._stab_capped_budget, self._n_stab_steps, stab_elig_idx
                    )
                else:
                    n_stab = self._recipe_draw_for_elig_step("peptide_mhc_stability", stab_elig_idx)
                n_tc_i = (
                    self._recipe_draw_for_elig_step("class1_tcell_response", tc_elig_idx)
                    if stg["enable_tcell"]
                    else 0
                )
                n_tc_ii = (
                    self._recipe_draw_for_elig_step("class2_tcell_response", tc_elig_idx)
                    if stg["enable_tcell"]
                    else 0
                )
                n_proc = self._recipe_draw_for_elig_step("antigen_processing_cleavage", step_i)
                n_bulk_recipe = self._recipe_draw_for_elig_step("bulk_proteomics_digests", step_i)
            elif cfg.protected_core_famo:
                n_elut_i = max(1, int(round(bs * (0.23 if cfg.boost_cls2_ba else 0.25))))
                n_elut_ii = max(1, int(round(bs * (0.23 if cfg.boost_cls2_ba else 0.25))))
                n_elut_untyped = (
                    max(1, int(round(bs * 0.04)))
                    if (cfg.use_untyped_elution_ms and avail["untyped_elution_ms"] > 0)
                    else 0
                )
                n_aff_qi = max(1, int(round(bs * 0.14)))
                n_aff_li = max(1, int(round(bs * 0.02)))
                n_aff_qii = max(1, int(round(bs * (0.20 if cfg.boost_cls2_ba else 0.16))))
                n_aff_lii = max(1, int(round(bs * 0.02)))
                n_stab = max(1, int(round(bs * 0.08)))
                n_tc_i = max(1, int(round(bs * 0.04))) if stg["enable_tcell"] else 0
                n_tc_ii = max(1, int(round(bs * 0.03))) if stg["enable_tcell"] else 0
                n_proc = (
                    max(1, int(round(bs * 0.03))) if avail["antigen_processing_cleavage"] > 0 else 0
                )
                n_bulk_recipe = (
                    max(16, int(round(bs * 0.02))) if avail["bulk_proteomics_digests"] > 0 else 0
                )
            else:
                n_elut_i = max(1, int(round(bs * 0.22)))
                n_elut_ii = max(1, int(round(bs * (0.22 if cfg.is_v8 else 0.20))))
                n_elut_untyped = (
                    max(1, int(round(bs * 0.04)))
                    if (cfg.use_untyped_elution_ms and avail["untyped_elution_ms"] > 0)
                    else 0
                )
                n_aff_qi = max(1, int(round(bs * 0.12)))
                n_aff_li = max(1, int(round(bs * 0.03)))
                n_aff_qii = max(1, int(round(bs * (0.14 if cfg.is_v8 else 0.11))))
                n_aff_lii = max(1, int(round(bs * 0.03)))
                n_stab = max(1, int(round(bs * (0.10 if cfg.is_v8 else 0.08))))
                n_tc_i = max(1, int(round(bs * 0.07))) if stg["enable_tcell"] else 0
                n_tc_ii = max(1, int(round(bs * 0.07))) if stg["enable_tcell"] else 0
                proc_frac = 0.06 if int(cfg.q1_num_buckets) >= 5 else 0.04
                n_proc = (
                    max(1, int(round(bs * proc_frac)))
                    if avail["antigen_processing_cleavage"] > 0
                    else 0
                )
                n_bulk_recipe = 1

            if not stg["enable_tcell"]:
                extra_s3 = max(0, int(round(bs * 0.07)))
                n_elut_i += extra_s3 // 3
                n_elut_ii += extra_s3 // 3
                n_aff_qii += extra_s3 - 2 * (extra_s3 // 3)

            if cfg.use_multipass_recipe:
                n_bulk = int(n_bulk_recipe)
                used_prim = (
                    n_elut_i
                    + n_elut_ii
                    + n_elut_untyped
                    + n_aff_qi
                    + n_aff_li
                    + n_aff_qii
                    + n_aff_lii
                    + n_stab
                    + n_tc_i
                    + n_tc_ii
                    + n_proc
                    + n_bulk
                )
                surplus = max(0, bs - used_prim)
                if surplus > 0:
                    e1_plan = self._recipe_plans.get("class1_elution_ms")
                    e2_plan = self._recipe_plans.get("class2_elution_ms")
                    e1_uncapped = e1_plan is None or e1_plan.max_total_draws is None
                    e2_uncapped = e2_plan is None or e2_plan.max_total_draws is None
                    if e1_uncapped and e2_uncapped:
                        n_elut_i += surplus // 2
                        n_elut_ii += surplus - (surplus // 2)
                    elif e1_uncapped:
                        n_elut_i += surplus
                    elif e2_uncapped:
                        n_elut_ii += surplus
            else:
                n_bulk = max(
                    1,
                    bs
                    - n_elut_i
                    - n_elut_ii
                    - n_elut_untyped
                    - n_aff_qi
                    - n_aff_li
                    - n_aff_qii
                    - n_aff_lii
                    - n_stab
                    - n_tc_i
                    - n_tc_ii
                    - n_proc,
                )

            if float(cfg.enzyme_contrast_weight) > 0.0 and avail["bulk_proteomics_digests"] > 0:
                n_bulk = max(16, n_bulk)

            counts["class1_elution_ms"] = min(avail["class1_elution_ms"], n_elut_i)
            counts["class2_elution_ms"] = min(avail["class2_elution_ms"], n_elut_ii)
            counts["untyped_elution_ms"] = (
                min(avail["untyped_elution_ms"], n_elut_untyped)
                if cfg.use_untyped_elution_ms
                else 0
            )
            counts["class1_quantitative_affinity"] = min(
                avail["class1_quantitative_affinity"], n_aff_qi
            )
            counts["class1_qualitative_binding"] = min(
                avail["class1_qualitative_binding"], n_aff_li
            )
            counts["class2_quantitative_affinity"] = min(
                avail["class2_quantitative_affinity"], n_aff_qii
            )
            counts["class2_qualitative_binding"] = min(
                avail["class2_qualitative_binding"], n_aff_lii
            )
            counts["peptide_mhc_stability"] = min(avail["peptide_mhc_stability"], n_stab)
            counts["class1_tcell_response"] = min(avail["class1_tcell_response"], n_tc_i)
            counts["class2_tcell_response"] = min(avail["class2_tcell_response"], n_tc_ii)
            counts["antigen_processing_cleavage"] = min(
                avail["antigen_processing_cleavage"], n_proc
            )
            counts["bulk_proteomics_digests"] = min(avail["bulk_proteomics_digests"], n_bulk)

            # Auxiliary streams gated by stage and configured CLI overrides
            if stg["enable_tcr"] and avail["paired_tcr_recognition"] > 0:
                n_tp = max(1, int(round(int(cfg.tcr_paired_batch_size) * aux_scale)))
                counts["paired_tcr_recognition"] = min(avail["paired_tcr_recognition"], n_tp)
            if cfg.use_wave10_shards:
                if avail["yeast_display_binding"] > 0 and not cfg.suppress_raw_yeast:
                    n_yeast_base = (
                        72 if cfg.use_multipass_recipe else (48 if cfg.protected_core_famo else 80)
                    )
                    n_yeast = max(1, int(round(n_yeast_base * aux_scale)))
                    counts["yeast_display_binding"] = min(avail["yeast_display_binding"], n_yeast)
                sub_counts["w10_ms1_half"] = max(1, int(round(16 * aux_scale)))
                if (
                    avail["nk_receptor_binding"] > 0
                    and stg["enable_tcell"]
                    and not cfg.suppress_raw_nk
                ):
                    n_nk = max(1, int(round((24 if cfg.protected_core_famo else 32) * aux_scale)))
                    counts["nk_receptor_binding"] = min(avail["nk_receptor_binding"], n_nk)
                if self._qabund_w10_rows > 0 and not cfg.suppress_raw_qms:
                    n_qa = max(1, int(round((16 if cfg.protected_core_famo else 24) * aux_scale)))
                    sub_counts["qabund_w10"] = min(self._qabund_w10_rows, n_qa)
            if (
                cfg.use_wave11_shards
                and stg["enable_wave11_intensity"]
                and self._w11_run_count > 0
                and not cfg.suppress_raw_qms
            ):
                sub_counts["w11_runs"] = min(self._w11_run_count, max(2, int(round(2 * aux_scale))))
            w11_rows_exact = 0
            if sub_counts["w11_runs"] > 0 and self._w11_run_capped_lens:
                if len(set(self._w11_run_capped_lens)) == 1:
                    w11_rows_exact = sub_counts["w11_runs"] * self._w11_run_capped_lens[0]
            counts["quantitative_ms_abundance"] = sub_counts["qabund_w10"] + w11_rows_exact

            if cfg.use_wave11_shards and self._w11_phys_all_rows > 0:
                if cfg.balanced_wave11_phys:
                    n_phys = max(32, int(round(32 * aux_scale)))
                    counts["ms_retention_time"] = min(avail["ms_retention_time"], n_phys)
                    counts["ms_ion_mobility"] = min(avail["ms_ion_mobility"], n_phys)
                else:
                    sub_counts["w11_phys_all"] = min(self._w11_phys_all_rows, 24)
                    if avail["ms_retention_time"] > 0 and avail["ms_ion_mobility"] == 0:
                        counts["ms_retention_time"] = sub_counts["w11_phys_all"]
                    elif avail["ms_ion_mobility"] > 0 and avail["ms_retention_time"] == 0:
                        counts["ms_ion_mobility"] = sub_counts["w11_phys_all"]

            aux_k = max(1, int(cfg.aux_every_k_steps))
            run_aux_step = (aux_k <= 1) or (((step_i - 1) % aux_k) == 0)
            if avail["pdb_crystal_registers"] > 0:
                counts["pdb_crystal_registers"] = min(avail["pdb_crystal_registers"], 16)
            if run_aux_step and avail["apc_perturbation_contrasts"] > 0:
                n_apc = max(1, int(round(int(cfg.apc_batch_size) * aux_scale)))
                counts["apc_perturbation_contrasts"] = min(
                    avail["apc_perturbation_contrasts"], n_apc
                )

        aux_k = max(1, int(cfg.aux_every_k_steps))
        run_aux_step = (aux_k <= 1) or (((step_i - 1) % aux_k) == 0)

        # Pair / contrast streams shared across stages (each gated by its own stage flag)
        if (
            run_aux_step
            and cfg.use_wave11_shards
            and avail["paired_dia_vs_dda_ms"] > 0
            and float(stg["dia_dda_weight"]) > 0.0
        ):
            n_diadda = max(1, int(round(64 * aux_scale)))
            counts["paired_dia_vs_dda_ms"] = min(avail["paired_dia_vs_dda_ms"], n_diadda)
        if (
            run_aux_step
            and float(cfg.nested_consistency_weight) > 0.0
            and stg["enable_elution"]
            and avail["class2_nested_set_pairs"] > 0
        ):
            n_nested = max(1, int(round(int(cfg.nested_batch_pairs) * aux_scale)))
            counts["class2_nested_set_pairs"] = min(avail["class2_nested_set_pairs"], n_nested)
        if run_aux_step and stg["enable_q0"] and float(cfg.quant_allele_diff_weight) > 0.0:
            if self._qad_i_rows > 0 and int(cfg.quant_allele_diff_pairs_i) > 0:
                n_qad_i = max(1, int(round(int(cfg.quant_allele_diff_pairs_i) * aux_scale)))
                sub_counts["qad_i"] = min(self._qad_i_rows, n_qad_i)
            if self._qad_ii_rows > 0 and int(cfg.quant_allele_diff_pairs_ii) > 0:
                n_qad_ii = max(1, int(round(int(cfg.quant_allele_diff_pairs_ii) * aux_scale)))
                sub_counts["qad_ii"] = min(self._qad_ii_rows, n_qad_ii)
            counts["cross_allele_affinity_pairs"] = sub_counts["qad_i"] + sub_counts["qad_ii"]

        if self.exact_ligand_batch_size:
            from presto.training.ligand_epoch import ligand_cursor

            sizes = (avail["class1_elution_ms"], avail["class2_elution_ms"])
            prev = ligand_cursor(sizes, self.exact_ligand_batch_size, step_i - 1)
            end = ligand_cursor(sizes, self.exact_ligand_batch_size, step_i)
            counts["class1_elution_ms"] = end[0] - prev[0]
            counts["class2_elution_ms"] = end[1] - prev[1]

        return StepStreamAllocation(
            step=step_i,
            stage=stg,
            counts=counts,
            sub_counts=sub_counts,
        )

    def project_epoch_coverage(
        self,
        *,
        over_epoch_warn_threshold: float = 30.0,
    ) -> list[dict[str, Any]]:
        """Project exact run-wide per-stream draws and epochs from the shared step allocator."""
        unproj = self.unprojectable_streams()
        totals: dict[str, int] = {name: 0 for name in self._canonical_streams}
        for s in range(1, self.total_steps + 1):
            alloc_s = self.step_allocation(s)
            for name, cnt in alloc_s.counts.items():
                totals[name] += int(cnt)

        rows: list[dict[str, Any]] = []
        listed_names: list[str] = [cfg_s.stream_name for cfg_s in self.recipe.streams]
        listed_set = set(listed_names)
        for name in sorted(self._canonical_streams):
            if name not in listed_set and (totals.get(name, 0) > 0 or name in unproj):
                listed_names.append(name)

        for name in listed_names:
            cfg_s = self.recipe.get(name) if self.recipe.has(name) else None
            n_pool = self.pool_sizes.get(name, 0)
            unproj_reason = unproj.get(name)
            projectable = unproj_reason is None
            plan = self._recipe_plans.get(name)
            min_conflict = bool(plan.min_conflict) if plan is not None else False
            conflict_reason = plan.conflict_reason if plan is not None else None
            total_draws = int(totals.get(name, 0))
            per_step: int | float = (
                (total_draws // self.total_steps)
                if (total_draws % self.total_steps == 0)
                else round(float(total_draws) / float(self.total_steps), 4)
            )
            epochs = (float(total_draws) / float(n_pool)) if n_pool > 0 else 0.0
            if not projectable:
                status = "unprojectable"
            elif n_pool <= 0 or total_draws <= 0:
                status = "inactive"
            elif min_conflict:
                status = "min_rows_cap_conflict"
            elif epochs < 1.0:
                status = "under_1_epoch"
            elif epochs > float(over_epoch_warn_threshold):
                status = "high_repeat_warning"
            else:
                status = "ok"
            rows.append(
                {
                    "stream_name": name,
                    "pool_rows": n_pool,
                    "draws_per_step": None if not projectable else per_step,
                    "projected_total_draws": None if not projectable else total_draws,
                    "projected_epochs": None if not projectable else round(epochs, 2),
                    "stratify_by": cfg_s.stratify_by if cfg_s is not None else None,
                    "stratum_temperature": (
                        cfg_s.stratum_temperature if cfg_s is not None else 1.0
                    ),
                    "status": status,
                    "projectable": projectable,
                    "unprojectable_reason": unproj_reason,
                    "min_rows_conflict": min_conflict,
                    "conflict_reason": conflict_reason,
                }
            )
        return rows

    def format_projected_epoch_table(
        self,
        *,
        over_epoch_warn_threshold: float = 30.0,
    ) -> str:
        """Render the Step-0 projected epoch table using the exact runner allocation."""
        proj = self.project_epoch_coverage(over_epoch_warn_threshold=over_epoch_warn_threshold)
        return str(
            self.recipe.format_projected_epoch_table(
                self.pool_sizes,
                batch_size=self.batch_size,
                total_steps=self.total_steps,
                over_epoch_warn_threshold=over_epoch_warn_threshold,
                projected_rows=proj,
            )
        )


def summarize_batch_input_output_coverage(
    rows: Sequence[Any],
    *,
    apc_rows: Sequence[Any] = (),
    indirect_ms_batch: Any | None = None,
    indirect_assay_batch: Any | None = None,
) -> dict[str, Any]:
    """Audit active inputs and output endpoint families present in one assembled training step."""
    all_rows = list(rows) + list(apc_rows)
    ep_counts: dict[str, int] = {}
    inputs: dict[str, int] = {
        "peptides": 0,
        "flanks": 0,
        "mhc_grooves": 0,
        "mhc_stalks": 0,
        "tcr_paired": 0,
        "tcr_single_chain": 0,
        "enzyme": 0,
        "endolysosomal_enzyme": 0,
        "perturbations_components": 0,
        "cytokines": 0,
        "interventions": 0,
        "cell_type": 0,
        "source_expression": 0,
        "delivery_exogenous": 0,
        "delivery_endogenous": 0,
        "assay_method": 0,
        "ms_assay": 0,
        "precursor_charge": 0,
        "physical_prep_covariates": 0,
        "tcell_protocols": 0,
    }
    from presto.data.assay_routing import is_endolysosomal_observation

    for r in all_rows:
        ep = str(getattr(r, "endpoint", "") or "")
        ep_counts[ep] = ep_counts.get(ep, 0) + 1
        if getattr(r, "peptide", ""):
            inputs["peptides"] += 1
        mhc_t = getattr(r, "mhc", ()) or ()
        if mhc_t:
            inputs["mhc_grooves"] += 1
            if any(getattr(m, "stalk1", None) or getattr(m, "stalk2", None) for m in mhc_t):
                inputs["mhc_stalks"] += 1
        ta = bool(getattr(r, "tcr_a", ""))
        tb = bool(getattr(r, "tcr_b", ""))
        if ta and tb:
            inputs["tcr_paired"] += 1
        elif ta or tb:
            inputs["tcr_single_chain"] += 1
        ctx = getattr(r, "context", None)
        if ctx is not None:
            if ctx.source_n or ctx.source_c or ctx.candidate_junctions:
                inputs["flanks"] += 1
            if ctx.enzyme:
                inputs["enzyme"] += 1
            if is_endolysosomal_observation(r):
                inputs["endolysosomal_enzyme"] += 1
            if any(
                getattr(c, "state", "intact") != "intact" for c in (ctx.components or {}).values()
            ):
                inputs["perturbations_components"] += 1
            if ctx.cytokines:
                inputs["cytokines"] += 1
            if ctx.interventions:
                inputs["interventions"] += 1
            if ctx.cell_type_override or ctx.cell_type:
                inputs["cell_type"] += 1
            if ctx.source_expression is not None:
                inputs["source_expression"] += 1
            if ctx.delivery in ("peptide", "preformed_pmhc"):
                inputs["delivery_exogenous"] += 1
            elif ctx.delivery in ("endogenous", "protein"):
                inputs["delivery_endogenous"] += 1
            if ctx.ms_assay:
                inputs["ms_assay"] += 1
            if ctx.preparation or ctx.observation:
                inputs["physical_prep_covariates"] += 1
            if ctx.in_vivo_exposure or ctx.apc_context or ctx.culture_protocol:
                inputs["tcell_protocols"] += 1
        if getattr(r, "assay_method", None) is not None:
            inputs["assay_method"] += 1
        prov = getattr(r, "provenance", None) or {}
        if isinstance(prov, dict) and prov.get("precursor_charge") is not None:
            inputs["precursor_charge"] += 1

    indirect_summary: dict[str, int] = {}
    if indirect_ms_batch is not None:
        for attr in (
            "offset_tobit_samples",
            "bulk_same_protein_pairs",
            "mhc_same_protein_pairs",
            "double_diff_quads",
            "asymmetric_lod_pairs",
        ):
            val = getattr(indirect_ms_batch, attr, None)
            if val:
                indirect_summary[f"ms_{attr}"] = len(val)
    if indirect_assay_batch is not None:
        for attr in (
            "processing_same_substrate_groups",
            "processing_double_diff_quads",
            "yeast_samples",
            "yeast_double_diff_quads",
            "nk_samples",
            "nk_double_diff_quads",
        ):
            val = getattr(indirect_assay_batch, attr, None)
            if val:
                indirect_summary[f"assay_{attr}"] = len(val)

    return {
        "total_rows": len(all_rows),
        "endpoint_counts": dict(sorted(ep_counts.items())),
        "input_coverage": inputs,
        "indirect_batches": indirect_summary,
    }


def sample_auxiliary_streams_for_step(
    alloc: StepStreamAllocation,
    *,
    rng: random.Random,
    tc_paired_pool: Any = None,
    yeast_pool: Any = None,
    nk_pool: Any = None,
    qabund_pool: Any = None,
    w11_run_sampler: Any = None,
    w11_rt_pool: Any = None,
    w11_im_pool: Any = None,
    w11_phys_all_pool: Any = None,
    w11_phys_buckets: Sequence[Sequence[Any]] = (),
    crystal_pool: Any = None,
    apc_pool: Any = None,
    w11_diadda_pool: Any = None,
    nested_sampler: Any = None,
    qad_sampler_i: Any = None,
    qad_sampler_ii: Any = None,
    w10_ms1_pos: Sequence[Any] = (),
    w10_ms1_neg: Sequence[Any] = (),
    draw_seq_fn: Any = None,
    quant_allele_diff_hard_frac: float = 0.65,
    sample_aux_contrasts: bool = True,
) -> dict[str, list[Any]]:
    """Execute all auxiliary & pair stream draws strictly from a ``StepStreamAllocation`` (#256).

    Never calls ``.sample()`` on streams allocated 0 draws (including stage-gated auxiliaries),
    guaranteeing exact equality between projected and realized sampler requests.
    """
    c = alloc.counts
    sc = alloc.sub_counts
    raw_aux: list[Any] = []

    if tc_paired_pool is not None and c.get("paired_tcr_recognition", 0) > 0:
        raw_aux.extend(tc_paired_pool.sample(rng, int(c["paired_tcr_recognition"])))

    if yeast_pool is not None and c.get("yeast_display_binding", 0) > 0:
        raw_aux.extend(yeast_pool.sample(rng, int(c["yeast_display_binding"])))

    if sc.get("w10_ms1_half", 0) > 0 and w10_ms1_pos and w10_ms1_neg:
        n_ms1 = int(sc["w10_ms1_half"])
        if draw_seq_fn is not None:
            raw_aux.extend(draw_seq_fn(w10_ms1_pos, n_ms1, rng, name="w10_ms1_pos"))
            raw_aux.extend(draw_seq_fn(w10_ms1_neg, n_ms1, rng, name="w10_ms1_neg"))
        else:
            raw_aux.extend(rng.sample(w10_ms1_pos, min(n_ms1, len(w10_ms1_pos))))
            raw_aux.extend(rng.sample(w10_ms1_neg, min(n_ms1, len(w10_ms1_neg))))

    if nk_pool is not None and c.get("nk_receptor_binding", 0) > 0:
        raw_aux.extend(nk_pool.sample(rng, int(c["nk_receptor_binding"])))

    if qabund_pool is not None and sc.get("qabund_w10", 0) > 0:
        raw_aux.extend(qabund_pool.sample(rng, int(sc["qabund_w10"])))

    if w11_run_sampler is not None and sc.get("w11_runs", 0) > 0:
        raw_aux.extend(w11_run_sampler(n_runs=int(sc["w11_runs"]), max_per_run=16))

    if sc.get("w11_phys_s1_buckets", 0) > 0 and w11_phys_buckets:
        n_b = min(int(sc["w11_phys_s1_buckets"]), len(w11_phys_buckets))
        per_b = max(1, int(sc.get("w11_phys_s1_per_bucket", 16)))
        for pb in rng.sample(w11_phys_buckets, n_b):
            raw_aux.extend(rng.sample(pb, min(per_b, len(pb))))
    elif sc.get("w11_phys_all", 0) > 0 and w11_phys_all_pool is not None:
        raw_aux.extend(w11_phys_all_pool.sample(rng, int(sc["w11_phys_all"])))
    else:
        if w11_rt_pool is not None and c.get("ms_retention_time", 0) > 0:
            raw_aux.extend(w11_rt_pool.sample(rng, int(c["ms_retention_time"])))
        if w11_im_pool is not None and c.get("ms_ion_mobility", 0) > 0:
            raw_aux.extend(w11_im_pool.sample(rng, int(c["ms_ion_mobility"])))

    if crystal_pool is not None and c.get("pdb_crystal_registers", 0) > 0:
        raw_aux.extend(crystal_pool.sample(rng, int(c["pdb_crystal_registers"])))

    apc_batch = (
        list(apc_pool.sample(rng, int(c["apc_perturbation_contrasts"])))
        if (
            sample_aux_contrasts
            and apc_pool is not None
            and c.get("apc_perturbation_contrasts", 0) > 0
        )
        else []
    )
    dia_dda_batch = (
        list(w11_diadda_pool.sample(rng, int(c["paired_dia_vs_dda_ms"])))
        if (
            sample_aux_contrasts
            and w11_diadda_pool is not None
            and c.get("paired_dia_vs_dda_ms", 0) > 0
        )
        else []
    )
    nested_batch = (
        list(nested_sampler.sample(rng, int(c["class2_nested_set_pairs"])))
        if (
            sample_aux_contrasts
            and nested_sampler is not None
            and c.get("class2_nested_set_pairs", 0) > 0
        )
        else []
    )
    qad_batch: list[Any] = []
    if sample_aux_contrasts and qad_sampler_i is not None and sc.get("qad_i", 0) > 0:
        qad_batch.extend(
            qad_sampler_i.sample(
                rng,
                int(sc["qad_i"]),
                hard_close_fraction=float(quant_allele_diff_hard_frac),
            )
        )
    if sample_aux_contrasts and qad_sampler_ii is not None and sc.get("qad_ii", 0) > 0:
        qad_batch.extend(
            qad_sampler_ii.sample(
                rng,
                int(sc["qad_ii"]),
                hard_close_fraction=float(quant_allele_diff_hard_frac),
            )
        )

    return {
        "raw_aux": raw_aux,
        "apc_batch": apc_batch,
        "dia_dda_batch": dia_dda_batch,
        "nested_batch": nested_batch,
        "qad_batch": qad_batch,
    }


@contextmanager
def _training_attention(*, disable_cudnn_sdpa: bool) -> Generator[None, None, None]:
    """Avoid repeated cuDNN attention plan builds for variable sequence shapes."""
    if not disable_cudnn_sdpa:
        yield
        return

    import torch

    backend = torch.backends.cuda
    previous = backend.cudnn_sdp_enabled()
    try:
        backend.enable_cudnn_sdp(False)
        print("[v6] cuDNN SDPA disabled for training and validation", flush=True)
        yield
    finally:
        backend.enable_cudnn_sdp(previous)


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=48 if _MIN_VRAM_GB >= 75 else 24,
    timeout=86400,
    env=_BASE_ENV,
    volumes=_VOLUMES,
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 30},
)
def run_presto_v6(
    run_name: str = "V6_unified_6mod",
    size_preset: str = "M_5.3M",
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
    local_data_dir: str = "",
    sync_volume: bool = True,
    resume_from: str = "",
    auto_resume: bool = False,
    warm_start_from: str = "",
    use_thymic_tolerance: bool = False,
    arch_variant: str = "v5_biophys_fixed",
    pool_cap_mode: str = "auto",
    allele_swap_weight: float = 0.06,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    q1_parquet_name: str = "wave9b_q1_direct_cleavage_v1.parquet",
    apc_batch_size: int = 32,
    apc_stratify_by_target: bool = False,
    pocket_lr_mult: float = 2.5,
    pocket_weight_decay: float = 0.0,
    use_wave10_shards: bool = False,
    use_wave11_shards: bool = False,
    progressive_curriculum: bool = False,
    stage_fracs: str = "0.05,0.17,0.54,0.12,0.12",
    stage1b_mhc_weight: float = 0.0,
    coreceptor_swap_weight: float = 0.08,
    tcr_infonce_weight: float = 0.15,
    use_fp16_amp: bool = True,
    unified_famo: bool = False,
    parent_length_fraction: float = 0.55,
    hard_pool_size: int = 24,
    k_hard_final: int = 2,
    use_class2_short_curriculum: bool = False,
    use_crystal_registers: bool = False,
    core_align_weight: float = 0.0,
    protected_core_famo: bool = False,
    dedicated_ms_encoder: bool = False,
    detach_q5_upstream: bool = False,
    stage_anchor_weight: float = 0.0,
    distinct_binding_assay_heads: bool = False,
    use_core_groove_contact: bool = False,
    use_dense_shift_scan: bool = False,
    groove_conditioned_contact: bool = False,
    max_scan_shifts: int = 24,
    use_dual_processing: bool = False,
    anchor_pinned_bulge: bool = False,
    unified_register_priors: bool = False,
    groove_grid_per_chain: int = 32,
    groove_grid_mode: str = "resample",
    q5_tcr_kir_rim: bool = False,
    direct_pocket_bilinear: bool = False,
    physical_mz_im: bool = False,
    balanced_wave11_phys: bool = False,
    groove_topology_dropout_p: float = 0.0,
    pres_wt_delta_bound: float = 0.0,
    topology_split_presentation: bool = False,
    pres_wt_delta_bound_open: float = 0.0,
    topology_gated_aff_offset: bool = False,
    aff_fluor_open_bound: float = 0.5,
    aff_offset_l2_weight: float = 0.0,
    register_free_energy_mode: str = "",
    readout_mode: str = "split_linear",
    use_ms_biophys_protocol: bool = False,
    bag_agg_mode: str = "logmeanexp",
    presentation_binding_model: str = "linear",
    loading_half_max_kd_nm_init: float = 500.0,
    nonspecific_binding_kd_nm: float = 0.0,
    pres_kd_nonbinder_cap: float = 0.0,
    separate_nk_head: bool = False,
    sequence_pos_encoding: str = "sinusoidal",
    discrete_terminus_mode: str = "none",
    ms_encoder_mode: str = "default",
    groove_3d_contact_bias: bool = False,
    groove_cross_layers: int = 1,
    use_qk_norm: bool = False,
    use_rmsnorm: bool = False,
    dropout: float = 0.1,
    tcr_pep_surface_mode: str = "default",
    core_relative_pfr_pos: bool = False,
    pfr_pos_mode: str = "default",
    register_preserving_presentation: bool = False,
    core_relative_recognition: bool = False,
    mixed_affinity_dispersion: bool = False,
    apply_curated_band_intervals: bool = False,
    coupled_boltzmann_kd: bool = False,
    boltzmann_kd_residual_bound: float = 0.0,
    boltzmann_em_energy: bool = False,
    boltzmann_detached_geom: bool = False,
    flank_dropout_p: float = 0.0,
    direct_bilinear_rank: int = 16,
    openness_gated_direct_bilinear: bool = False,
    topology_gated_stab_offset: bool = False,
    use_lean_aligned_encoder: bool = False,
    use_streamlined_groove_surface: bool = False,
    thermodynamic_half_life_anchor: bool = False,
    half_life_kinetic_residual_bound: float = 1.5,
    thermodynamic_thermal_anchor: bool = False,
    thermal_residual_bound: float = 15.0,
    recog_supply_anchor: bool = False,
    recog_peptide_tcr_surface: bool = False,
    recog_pep_surface_bound: float = 0.0,
    nested_consistency_weight: float = 0.0,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    nested_batch_pairs: int = 24,
    binder_reg_entropy_weight: float = 0.0,
    binder_reg_entropy_start_frac: float = 0.25,
    binder_reg_entropy_open_only: bool = False,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    quant_allele_diff_weight: float = 0.0,
    quant_allele_diff_pairs_i: int = 12,
    quant_allele_diff_pairs_ii: int = 24,
    quant_allele_diff_hard_frac: float = 0.65,
    aff_qii_block_size: int = 0,
    ms_physics_direct_weight: float = 0.0,
    enable_teacher_heads: bool = False,
    teacher_distill_shard: str = "",
    teacher_distill_weight: float = 0.0,
    teacher_distill_schedule: str = "cosine_decay",
    teacher_distill_batch_size: int = 64,
    teacher_ba_weight: float = 1.0,
    teacher_el_weight: float = 1.0,
    teacher_core_weight: float = 1.0,
    teacher_proc_weight: float = 0.5,
    teacher_names_csv: str = "netmhcpan_4_2,netmhciipan_4_3,mhcflurry_2,pepsickle",
    pres_residual_l2_weight: float = 0.0,
    tcell_mod_l2_weight: float = 0.0,
    boost_cls2_ba: bool = False,
    quant_pairwise_weight: float = 0.35,
    enzyme_contrast_weight: float = 0.10,
    k_hard_cls2_max: int = -1,
    class2_parent_length_fraction: float = 0.0,
    monoallelic_cls2_warmup_frac: float = 0.0,
    tcr_paired_batch_size: int = 16,
    init_structural_priors: bool = False,
    stratified_primary_sampling: bool = True,
    primary_stratify_mode: str = "exogenous",
    primary_stratify_power: float = 0.70,
    class1_quant_stratify_power: float = 0.0,
    elut_i_mono_frac: float = 0.35,
    cyclic_epoch_sampling: bool = True,
    scale_aux_with_batch_size: bool = True,
    use_untyped_elution_ms: bool = True,
    strict_shard_accounting: bool = True,
    k_uniform_decoys: int = 4,
    k_uniform_final_decoys: int = 4,
    exact_ligand_batch_size: int = 0,
    hard_decoy_every_k_steps: int = 1,
    hard_decoy_shared_bank_size: int = 0,
    hard_decoy_prefilter_topk: int = 0,
    use_source_expression: bool = False,
    source_expression_matched_dropout: float = 0.50,
    use_multipass_recipe: bool = True,
    use_torch_compile: bool = False,
    torch_compile_mode: str = "default",
    pairformer_d_pair: int = 32,
    pairformer_n_layers: int = 3,
    bidirectional_rounds: int = 2,
    sinkhorn_iters: int = 5,
    openness_gated_pres_ctx: bool = False,
    use_mechanistic_erap_module: bool = False,
    wide_flank_conv: bool = False,
    separate_lab_digestion: bool = False,
    conformer_kernel_size: int = 0,
    aux_every_k_steps: int = 1,
    fast_peptide_ms_batch_size: int = 0,
    fast_peptide_ms_weight: float = 0.35,
    use_tensor_collation: bool = False,
    use_shared_bank_negatives: bool = False,
    shared_bank_k_neg: int = 50,
    shared_bank_hard_k: int = 8,
    shared_bank_size: int = 56,
    shared_bank_disjoint_sets: int = 500,
    optimizer_type: str = "adamw",
    adam_beta2: float = 0.999,
    bilinear_lr_mult: float = -1.0,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.25,
    unified_corpus_dir: str = "",
    corpus_vol_dir: str = "",
    wave11_vol_dir: str = "",
    hitlist_export_dir: str = "",
    supplement_corpus_dir: str = "",
    protected_embargo_file: str = "",
    exclude_predicted_restriction: bool = True,
    max_reference_year: int = 0,
    include_unknown_reference_year: bool = False,
    indirect_ms_offset_tobit_weight: float = 0.0,
    indirect_ms_bulk_same_protein_weight: float = 0.0,
    indirect_ms_mhc_same_protein_weight: float = 0.0,
    indirect_ms_rank_weight: float = 0.0,
    indirect_ms_huber_weight: float = 0.0,
    indirect_ms_rank_gauss_weight: float = 0.0,
    indirect_ms_double_diff_weight: float = 0.0,
    indirect_ms_asymmetric_lod_weight: float = 0.0,
    indirect_proc_same_substrate_weight: float = 0.0,
    indirect_proc_rank_weight: float = 0.0,
    indirect_proc_rank_gauss_weight: float = 0.0,
    indirect_proc_double_diff_weight: float = 0.0,
    indirect_yeast_offset_weight: float = 0.0,
    indirect_yeast_rank_weight: float = 0.0,
    indirect_yeast_rank_gauss_weight: float = 0.0,
    indirect_yeast_double_diff_weight: float = 0.0,
    indirect_nk_rank_weight: float = 0.0,
    indirect_nk_rank_gauss_weight: float = 0.0,
    indirect_nk_double_diff_weight: float = 0.0,
    dedup_indirect_raw_streams: bool = True,
    disable_cudnn_sdpa: bool = False,
) -> dict[str, Any]:
    import gc

    import numpy as np
    import pyarrow.parquet as pq
    import torch

    from presto.data.arrow_pool import (
        ArrowNestedSetSampler,
        ArrowObservationPool,
        ArrowPoolView,
        ArrowQuantAlleleDiffSampler,
        ConcatPoolView,
        CyclicDeckRegistry,
        SqrtStratifiedSampler,
        StepPrefetcher,
        build_binding_diversity_samplers,
        build_elut_i_diversity_samplers,
        build_elut_ii_diversity_samplers,
        build_nested_set_sister_sampler,
        build_quant_allele_diff_sampler,
        sample_class2_curriculum_stratified,
    )
    from presto.data.batch_recipe import (
        BatchRecipe,
        StratifiedCyclicPool,
        summarize_stream_telemetry,
    )
    from presto.data.corpus_loader import (
        assert_complete_partition,
        assert_no_cross_partition_contrast_leaks,
        build_apc_contrast_pool_from_contrasts,
        empty_arrow_pool,
        extract_dia_vs_dda_pairs_from_contrasts,
        is_hitlist_unified_export_dir,
        load_hitlist_unified_export,
        load_protected_embargo_sidecar,
        validate_corpus_directory_accounting,
    )
    from presto.data.curate_tcell_context import curate_tcell_observation
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.hitlist_normalizer import audit_tcell_pool_completeness
    from presto.data.tcell_context_mapping import enrich_tcell_observation_context
    from presto.data.modular import Observation
    from presto.data.modular_sources import read_observations_parquet
    from presto.models.execution_policy import HardwareRuntimePlanner
    from presto.models.presto_v6 import PrestoV6, PrestoV6Config
    from presto.models.presto_v8 import (
        PrestoV8,
        PrestoV8Config,
        compile_v8_submodules,
        initialize_v8_structural_priors,
    )
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
    from presto.training.causal_negatives import (
        CausalCrossEndpointNegativeGenerator,
        CausalNegativeConfig,
    )
    from presto.training.class2_core_bootstrap import (
        load_crystal_register_observations,
        sample_class2_curriculum,
    )
    from presto.training.famo import FAMOBalancer
    from presto.training.modular_controls import EMA
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.synthetic_negatives import SyntheticNegativeLayerer
    from presto.training.teacher_distill import TeacherDistillPool, TeacherDistillRecord
    from presto.training.train_v6 import (
        UNIFIED_FAMO_FAMILIES,
        AdaptiveMicrobatchController,
        build_v6_param_groups,
        is_unit_suspect_stability_row,
        train_step_v6,
    )
    from presto.training.sota_scoreboard import (
        compute_biological_causality_scorecard,
        compute_sota_scoreboard,
        compute_stage_interference_report,
        format_sota_summary_line,
    )
    from presto.training.train_v8 import (
        UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY,
        CompositeMuonAdamW,
        StageAnchorRegularizer,
        build_v8_optimizer,
        compute_v8_lr,
        train_step_v8,
    )

    if resume_from and warm_start_from:
        raise ValueError("Pass at most one of resume_from (full continuation) or warm_start_from")

    torch.manual_seed(seed)
    device = HardwareRuntimePlanner.resolve_device("auto")
    hw_profile = HardwareRuntimePlanner.probe_hardware(device)
    if hw_profile.supports_tf32:
        torch.set_float32_matmul_precision("high")
    np.random.seed(seed)
    rng = random.Random(seed)
    gpu_name = hw_profile.device_name
    vram_gb = hw_profile.total_vram_gb
    backend = _detect_backend()
    arch_dims = resolve_v6_model_config(
        size_preset,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        pocket_rank=pocket_rank,
        pocket_hidden=pocket_hidden,
    )
    extra_id_cfg: dict[str, Any] = {
        "arch_variant": str(arch_variant),
        "pool_cap_mode": str(pool_cap_mode),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "warmup_steps": int(warmup_steps),
        "use_thymic_tolerance": bool(use_thymic_tolerance),
        "corpus_mode": CORPUS_MODE,
        "allele_swap_weight": float(allele_swap_weight),
        "allele_swap_temperature": float(allele_swap_temperature),
        "allele_swap_margin": float(allele_swap_margin),
    }
    if q1_parquet_name != "wave9b_q1_direct_cleavage_v1.parquet":
        extra_id_cfg["q1_parquet_name"] = str(q1_parquet_name)
    if int(apc_batch_size) != 32:
        extra_id_cfg["apc_batch_size"] = int(apc_batch_size)
    if bool(apc_stratify_by_target):
        extra_id_cfg["apc_stratify_by_target"] = True
    if float(pocket_lr_mult) != 2.5:
        extra_id_cfg["pocket_lr_mult"] = float(pocket_lr_mult)
    if float(pocket_weight_decay) != 0.0:
        extra_id_cfg["pocket_weight_decay"] = float(pocket_weight_decay)
    if str(hitlist_export_dir or "").strip():
        # Native Hitlist v2 / 4-table releases always include yeast display, NK, qMS, RT, IM,
        # and DIA-vs-DDA streams; auto-enable them so runs never silently draw 0 rows/step!
        use_wave10_shards = True
        use_wave11_shards = True
        balanced_wave11_phys = True
    if bool(use_wave10_shards):
        extra_id_cfg["use_wave10_shards"] = True
    if bool(use_wave11_shards):
        extra_id_cfg["use_wave11_shards"] = True
    if bool(progressive_curriculum):
        extra_id_cfg["progressive_curriculum"] = True
        if float(stage1b_mhc_weight) > 0.0:
            extra_id_cfg["stage1b_mhc_w"] = float(stage1b_mhc_weight)
    if bool(unified_famo):
        extra_id_cfg["unified_famo"] = True
    is_v8 = str(arch_variant).startswith("v8_")
    v8_q0_arch = "poly_grid"
    v8_imode = "add_proj"
    if is_v8:
        v8_spec = str(arch_variant)[3:]
        if "__" in v8_spec:
            v8_q0_arch, v8_imode = v8_spec.split("__", 1)
        else:
            v8_imode = v8_spec
        extra_id_cfg["v8_q0_arch"] = v8_q0_arch
        extra_id_cfg["v8_readout_mode"] = str(readout_mode or "split_linear")
        extra_id_cfg["v8_param_groups"] = "v84"
    if abs(float(parent_length_fraction) - 0.55) > 1e-6:
        extra_id_cfg["parent_length_fraction"] = float(parent_length_fraction)
    if int(hard_pool_size) != 24 or int(k_hard_final) != 2:
        extra_id_cfg["hnm"] = f"{int(hard_pool_size)}to{int(k_hard_final)}"
    if bool(use_class2_short_curriculum):
        extra_id_cfg["cls2_short_curr"] = True
    if bool(use_crystal_registers):
        extra_id_cfg["crys_reg"] = True
    if float(core_align_weight) > 0.0:
        extra_id_cfg["core_align_w"] = float(core_align_weight)
    if bool(protected_core_famo):
        extra_id_cfg["protected_core_famo"] = True
    if bool(progressive_curriculum) and str(stage_fracs).strip() != "0.05,0.17,0.54,0.12,0.12":
        extra_id_cfg["stage_fracs"] = str(stage_fracs).strip()
    if disable_cudnn_sdpa:
        extra_id_cfg["disable_cudnn_sdpa"] = True
    if bool(dedicated_ms_encoder):
        extra_id_cfg["dedicated_ms_encoder"] = True
    if bool(detach_q5_upstream):
        extra_id_cfg["detach_q5_upstream"] = True
    if float(stage_anchor_weight) > 0.0:
        extra_id_cfg["stage_anchor_w"] = float(stage_anchor_weight)
    if bool(distinct_binding_assay_heads):
        extra_id_cfg["distinct_bind_heads"] = True
    if bool(use_core_groove_contact):
        extra_id_cfg["core_groove_contact"] = True
    if bool(use_dense_shift_scan):
        extra_id_cfg["dense_shift_scan"] = True
    if bool(groove_conditioned_contact):
        extra_id_cfg["groove_cond_contact"] = True
    if bool(use_dual_processing):
        extra_id_cfg["dual_proc"] = True
    if bool(anchor_pinned_bulge):
        extra_id_cfg["anchor_bulge"] = True
    if bool(unified_register_priors):
        extra_id_cfg["unified_reg_priors"] = True
    if int(groove_grid_per_chain) != 32:
        extra_id_cfg["grid_per_chain"] = int(groove_grid_per_chain)
    if str(groove_grid_mode) != "resample":
        extra_id_cfg["grid_mode"] = str(groove_grid_mode)
    if bool(q5_tcr_kir_rim):
        extra_id_cfg["q5_rim"] = True
    if bool(physical_mz_im):
        extra_id_cfg["phys_mz_im"] = True
    if bool(balanced_wave11_phys):
        extra_id_cfg["bal_w11_phys"] = True
    if float(groove_topology_dropout_p) > 0.0:
        extra_id_cfg["topo_drop_p"] = float(groove_topology_dropout_p)
    if float(pres_wt_delta_bound) > 0.0:
        extra_id_cfg["pres_wt_bound"] = float(pres_wt_delta_bound)
    if bool(topology_split_presentation):
        extra_id_cfg["topo_split_pres"] = True
    if float(pres_wt_delta_bound_open) > 0.0:
        extra_id_cfg["pres_wt_bound_open"] = float(pres_wt_delta_bound_open)
    if bool(topology_gated_aff_offset):
        extra_id_cfg["topo_gated_aff_off"] = True
        if abs(float(aff_fluor_open_bound) - 0.5) > 1e-6:
            extra_id_cfg["aff_fl_open_b"] = float(aff_fluor_open_bound)
    if float(aff_offset_l2_weight) > 0.0:
        extra_id_cfg["aff_off_l2"] = float(aff_offset_l2_weight)
    if str(register_free_energy_mode or "").strip():
        extra_id_cfg["reg_fe_mode"] = str(register_free_energy_mode).strip()
    if bool(coupled_boltzmann_kd):
        extra_id_cfg["boltzmann_kd"] = True
        if abs(float(boltzmann_kd_residual_bound) - 0.75) > 1e-6:
            extra_id_cfg["boltz_res_b"] = float(boltzmann_kd_residual_bound)
    if bool(boltzmann_em_energy):
        extra_id_cfg["boltz_em"] = True
    if bool(boltzmann_detached_geom):
        extra_id_cfg["boltz_det_g"] = True
    if float(flank_dropout_p) > 0.0:
        extra_id_cfg["flank_drop_p"] = float(flank_dropout_p)
    if int(direct_bilinear_rank) != 16:
        extra_id_cfg["dir_bilin_rank"] = int(direct_bilinear_rank)
    if bool(openness_gated_direct_bilinear):
        extra_id_cfg["open_dir_bilin"] = True
    if bool(topology_gated_stab_offset):
        extra_id_cfg["topo_gated_stab"] = True
    if bool(binder_reg_entropy_open_only):
        extra_id_cfg["bind_ent_open_only"] = True
    if bool(split_affinity_by_class):
        extra_id_cfg["split_aff_cls"] = True
    if abs(float(tobit_beta_nll) - 0.5) > 1e-6:
        extra_id_cfg["tobit_beta"] = float(tobit_beta_nll)
    if float(quant_allele_diff_weight) > 0.0:
        extra_id_cfg["qad_w"] = float(quant_allele_diff_weight)
    if int(aff_qii_block_size) > 0:
        extra_id_cfg["aff_qii_blk"] = int(aff_qii_block_size)
    if float(tcell_mod_l2_weight) > 0.0:
        extra_id_cfg["tc_mod_l2"] = float(tcell_mod_l2_weight)
    if bool(use_lean_aligned_encoder):
        extra_id_cfg["lean_enc"] = True
    if bool(use_streamlined_groove_surface):
        extra_id_cfg["streamlined_surf"] = True
    if bool(thermodynamic_half_life_anchor):
        extra_id_cfg["thermo_hl"] = True
        if abs(float(half_life_kinetic_residual_bound) - 1.5) > 1e-6:
            extra_id_cfg["hl_kin_b"] = float(half_life_kinetic_residual_bound)
    if bool(thermodynamic_thermal_anchor):
        extra_id_cfg["thermo_tm"] = True
        if abs(float(thermal_residual_bound) - 15.0) > 1e-6:
            extra_id_cfg["tm_res_b"] = float(thermal_residual_bound)
    if bool(recog_supply_anchor):
        extra_id_cfg["recog_sup"] = True
    if bool(recog_peptide_tcr_surface):
        extra_id_cfg["recog_pep"] = True
        if float(recog_pep_surface_bound) > 0.0:
            extra_id_cfg["recog_pep_b"] = float(recog_pep_surface_bound)
    if float(nested_consistency_weight) > 0.0:
        extra_id_cfg["nest_w"] = float(nested_consistency_weight)
        extra_id_cfg["nest_kd_w"] = float(nested_kd_weight)
        extra_id_cfg["nest_rkl_w"] = float(nested_register_kl_weight)
    if float(binder_reg_entropy_weight) > 0.0:
        extra_id_cfg["bind_ent_w"] = float(binder_reg_entropy_weight)
        if abs(float(binder_reg_entropy_start_frac) - 0.25) > 1e-6:
            extra_id_cfg["bind_ent_sf"] = float(binder_reg_entropy_start_frac)
    if float(ms_physics_direct_weight) > 0.0:
        extra_id_cfg["ms_phys_w"] = float(ms_physics_direct_weight)
    if bool(enable_teacher_heads) or float(teacher_distill_weight) > 0.0:
        extra_id_cfg["teacher_heads"] = True
        extra_id_cfg["teacher_w"] = float(teacher_distill_weight)
        extra_id_cfg["teacher_sched"] = str(teacher_distill_schedule)
        if teacher_distill_shard:
            extra_id_cfg["teacher_shard"] = Path(str(teacher_distill_shard)).name
    if float(pres_residual_l2_weight) > 0.0:
        extra_id_cfg["pres_res_l2"] = float(pres_residual_l2_weight)
    if float(enzyme_contrast_weight) > 0.0:
        extra_id_cfg["enz_contrast_w"] = float(enzyme_contrast_weight)
    if int(k_hard_cls2_max) >= 0:
        extra_id_cfg["k_hard_cls2_max"] = int(k_hard_cls2_max)
    if float(class2_parent_length_fraction) > 0.0:
        extra_id_cfg["cls2_plf"] = float(class2_parent_length_fraction)
    if float(monoallelic_cls2_warmup_frac) > 0.0:
        extra_id_cfg["mono_cls2_wf"] = float(monoallelic_cls2_warmup_frac)
    if bool(init_structural_priors):
        extra_id_cfg["init_struct_priors"] = True
    if bool(stratified_primary_sampling):
        strat_mode_norm = str(primary_stratify_mode or "exogenous").strip().lower()
        if strat_mode_norm not in ("exogenous", "legacy"):
            raise ValueError(
                "primary_stratify_mode must be 'exogenous' or 'legacy', "
                f"got {primary_stratify_mode!r}"
            )
        extra_id_cfg["strat_primary"] = True
        if strat_mode_norm != "legacy":
            extra_id_cfg["strat_mode"] = strat_mode_norm
        if abs(float(primary_stratify_power) - 0.5) > 1e-6:
            extra_id_cfg["strat_pow"] = float(primary_stratify_power)
        if float(class1_quant_stratify_power) > 0.0:
            extra_id_cfg["c1q_pow"] = float(class1_quant_stratify_power)
        if abs(float(elut_i_mono_frac) - 0.35) > 1e-6:
            extra_id_cfg["e1_mono_f"] = float(elut_i_mono_frac)
    if bool(cyclic_epoch_sampling):
        extra_id_cfg["cyclic_epoch"] = True
    if bool(scale_aux_with_batch_size):
        extra_id_cfg["scale_aux_bs"] = True
    if bool(use_untyped_elution_ms):
        extra_id_cfg["untyped_ms"] = True
    if int(k_uniform_decoys) != 8:
        extra_id_cfg["k_unif"] = int(k_uniform_decoys)
    if exact_ligand_batch_size:
        if (
            exact_ligand_batch_size < 1
            or not is_v8
            or not hitlist_export_dir
            or progressive_curriculum
            or use_shared_bank_negatives
            or pool_cap_mode != "uncapped"
            or int(k_hard_cls2_max) >= 0
            or (k_uniform_decoys, k_uniform_final_decoys, k_hard_final, hard_decoy_every_k_steps)
            != (6, 6, 2, 1)
        ):
            raise ValueError(
                "Exact ligand traversal requires uncapped Hitlist V8, no progressive "
                "curriculum or listwise bank, and fixed 6+2+2 decoys mined every step"
            )
        extra_id_cfg["exact_ligand_batch_size"] = int(exact_ligand_batch_size)
    if int(hard_decoy_every_k_steps) > 1:
        extra_id_cfg["hnm_every"] = int(hard_decoy_every_k_steps)
    if int(hard_decoy_shared_bank_size) > 0:
        extra_id_cfg["hnm_bank"] = int(hard_decoy_shared_bank_size)
    if int(hard_decoy_prefilter_topk) > 0:
        extra_id_cfg["hnm_pfk"] = int(hard_decoy_prefilter_topk)
    if bool(use_source_expression):
        extra_id_cfg["src_expr"] = 1
        extra_id_cfg["src_expr_drop"] = round(float(source_expression_matched_dropout), 2)
    if bool(use_multipass_recipe):
        extra_id_cfg["mp_recipe"] = True
    if bool(openness_gated_pres_ctx):
        extra_id_cfg["open_pres_ctx"] = True
    if bool(use_mechanistic_erap_module):
        extra_id_cfg["mech_erap"] = True
    if bool(wide_flank_conv):
        extra_id_cfg["wide_flank"] = True
    if bool(separate_lab_digestion):
        extra_id_cfg["sep_lab_dig"] = True
    if bool(use_ms_biophys_protocol):
        extra_id_cfg["ms_biophys"] = True
    if str(bag_agg_mode or "logmeanexp").strip() != "logmeanexp":
        extra_id_cfg["bag_agg"] = str(bag_agg_mode).strip()
    if str(presentation_binding_model or "linear").strip() != "linear":
        extra_id_cfg["pres_bind_model"] = str(presentation_binding_model).strip()
    if abs(float(loading_half_max_kd_nm_init) - 500.0) > 1e-3:
        extra_id_cfg["kd_half_init_nm"] = round(float(loading_half_max_kd_nm_init), 1)
    if float(nonspecific_binding_kd_nm) > 0.0:
        extra_id_cfg["nonspecific_kd_nm"] = round(float(nonspecific_binding_kd_nm), 1)
    if float(pres_kd_nonbinder_cap) > 0.0:
        extra_id_cfg["pres_kd_cap"] = round(float(pres_kd_nonbinder_cap), 2)
    if bool(separate_nk_head):
        extra_id_cfg["sep_nk"] = True
    if str(sequence_pos_encoding or "sinusoidal").strip() != "sinusoidal":
        extra_id_cfg["seq_pe"] = str(sequence_pos_encoding).strip()
    if str(discrete_terminus_mode or "none").strip() != "none":
        extra_id_cfg["disc_term"] = str(discrete_terminus_mode).strip()
    if str(ms_encoder_mode or "default").strip() != "default":
        extra_id_cfg["ms_enc"] = str(ms_encoder_mode).strip()
    if bool(groove_3d_contact_bias):
        extra_id_cfg["g3d"] = True
    if int(groove_cross_layers) != 1:
        extra_id_cfg["gc_layers"] = int(groove_cross_layers)
    if bool(use_qk_norm):
        extra_id_cfg["qknorm"] = True
    if bool(use_rmsnorm):
        extra_id_cfg["rmsnorm"] = True
    if abs(float(dropout) - 0.1) > 1e-6:
        extra_id_cfg["drop"] = round(float(dropout), 3)
    if str(tcr_pep_surface_mode or "default").strip() != "default":
        extra_id_cfg["tcr_surf"] = str(tcr_pep_surface_mode).strip()
    if bool(core_relative_pfr_pos):
        extra_id_cfg["core_rel_pfr"] = True
    if str(pfr_pos_mode or "default").strip() != "default":
        extra_id_cfg["pfr_pos"] = str(pfr_pos_mode).strip()
    if bool(register_preserving_presentation):
        extra_id_cfg["reg_pres"] = True
    if bool(core_relative_recognition):
        extra_id_cfg["core_rel_recog"] = True
    if bool(mixed_affinity_dispersion):
        extra_id_cfg["mixed_aff_disp"] = True
    if bool(apply_curated_band_intervals):
        extra_id_cfg["band_intervals"] = True
    if int(conformer_kernel_size) > 0:
        extra_id_cfg["conf_k"] = int(conformer_kernel_size)
    if int(aux_every_k_steps) > 1:
        extra_id_cfg["aux_every"] = int(aux_every_k_steps)
    if int(fast_peptide_ms_batch_size) > 0:
        extra_id_cfg["fast_pms_bs"] = int(fast_peptide_ms_batch_size)
    if bool(use_tensor_collation):
        extra_id_cfg["tensor_coll"] = True
    if bool(use_shared_bank_negatives):
        extra_id_cfg["sb_neg"] = {
            "k_neg": int(shared_bank_k_neg),
            "k_hard": int(shared_bank_hard_k),
            "bank_size": int(shared_bank_size),
            "n_sets": int(shared_bank_disjoint_sets),
        }
    if v8_q0_arch in ("pairformer_monotone_dp", "pairformer_sinkhorn"):
        extra_id_cfg["pf_dp"] = int(pairformer_d_pair)
        extra_id_cfg["pf_nl"] = int(pairformer_n_layers)
    if v8_q0_arch == "sliding_bidirectional":
        extra_id_cfg["bidir_r"] = int(bidirectional_rounds)
    if str(optimizer_type or "adamw").strip().lower() != "adamw":
        extra_id_cfg["opt_type"] = str(optimizer_type).strip().lower()
    if abs(float(adam_beta2) - 0.999) > 1e-6:
        extra_id_cfg["beta2"] = float(adam_beta2)
    if bilinear_lr_mult is not None and float(bilinear_lr_mult) > 0.0:
        extra_id_cfg["bilin_lr_m"] = float(bilinear_lr_mult)
        if float(bilinear_weight_decay) > 0.0:
            extra_id_cfg["bilin_wd"] = float(bilinear_weight_decay)
    if abs(float(muon_momentum) - 0.95) > 1e-6:
        extra_id_cfg["muon_mom"] = float(muon_momentum)
    if abs(float(muon_lr_mult) - 1.0) > 1e-6:
        extra_id_cfg["muon_lr_m"] = float(muon_lr_mult)
    if str(lr_schedule or "cosine").strip().lower() != "cosine":
        extra_id_cfg["lr_sched"] = str(lr_schedule).strip().lower()
        if abs(float(wsd_decay_frac) - 0.25) > 1e-6:
            extra_id_cfg["wsd_dec_f"] = float(wsd_decay_frac)
    shard_dirs = resolve_training_shard_dirs(
        unified_corpus_dir=unified_corpus_dir,
        corpus_vol_dir=corpus_vol_dir,
        wave11_vol_dir=wave11_vol_dir,
    )
    eff_corpus_vol_dir = shard_dirs["corpus"]
    eff_binding_vol_dir = shard_dirs["binding"]
    eff_quant_apc_vol_dir = shard_dirs["quant_apc"]
    eff_wave10_vol_dir = shard_dirs["wave10"]
    eff_wave11_vol_dir = shard_dirs["wave11"]
    if shard_dirs["is_unified"]:
        extra_id_cfg["unified_corpus_dir"] = eff_corpus_vol_dir
    else:
        if eff_corpus_vol_dir != CORPUS_VOL_DIR:
            extra_id_cfg["corpus_vol_dir"] = eff_corpus_vol_dir
        if bool(use_wave11_shards) and eff_wave11_vol_dir != WAVE11_VOL_DIR:
            extra_id_cfg["wave11_vol_dir"] = eff_wave11_vol_dir
    if str(hitlist_export_dir or "").strip():
        extra_id_cfg["hitlist_export_dir"] = str(hitlist_export_dir).strip().rstrip("/")
    if str(supplement_corpus_dir or "").strip():
        extra_id_cfg["supplement_corpus_dir"] = str(supplement_corpus_dir).strip().rstrip("/")
    run_id = resolve_run_identity(
        run_name,
        size_preset,
        arch_dims,
        seed,
        warm_start_from=warm_start_from,
        extra_config=extra_id_cfg,
    )
    print(
        f"[v6] Starting run_id={run_id} arch={arch_variant} backend={backend} "
        f"corpus_mode={CORPUS_MODE} preset={size_preset} dims={arch_dims} steps={steps} "
        f"bs={batch_size} lr={lr} requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} "
        f"({vram_gb:.2f} GB)",
        flush=True,
    )

    mounted_vol = Path("/volume") if Path("/volume").is_dir() else Path("/out")
    local_root = Path(local_data_dir) if local_data_dir else None
    compile_cache_dir = HardwareRuntimePlanner.configure_persistent_compile_cache(
        hw_profile, volume_root=mounted_vol
    )
    from presto.data.hitlist_v2_cache import (
        commit_mounted_cache_dir,
        load_or_build_npz_index_cache,
        resolve_default_pool_cache_dir,
    )

    pool_cache_dir = resolve_default_pool_cache_dir(mounted_vol)
    if compile_cache_dir is not None or pool_cache_dir is not None:
        print(
            f"[v6] Persistent caches: compile={compile_cache_dir} pool={pool_cache_dir}",
            flush=True,
        )
    vol: Any | None = None

    def _get_modal_volume() -> Any | None:
        nonlocal vol
        if vol is not None:
            return vol
        try:
            modal = importlib.import_module("modal")

            vol = modal.Volume.from_name(VOLUME_NAME)
            return vol
        except Exception as exc:
            print(f"[v6] Modal volume unavailable ({exc}); staying local-only.", flush=True)
            return None

    stage = Path("/tmp/presto_v6_stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_root = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto_v6_out"))
    out_dir = (out_root / EXP_NAME / run_id) if str(out_root) == "/out" else (out_root / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_out_prefix = f"{EXP_NAME}/{run_id}"

    # Prevent unrelated writes from silently overwriting a different run_id (#212)
    existing_summary = out_dir / "summary.json"
    if existing_summary.is_file() and not resume_from:
        prev = json.loads(existing_summary.read_text(encoding="utf-8"))
        if prev.get("run_id") and prev.get("run_id") != run_id:
            raise FileExistsError(
                f"Refusing to overwrite output directory {out_dir} owned by {prev.get('run_id')!r}"
            )

    def _fetch(rel: str, dst_rel: str | None = None, *, force_refresh: bool = False) -> Path:
        return fetch_volume_file_safe(
            _get_modal_volume(),
            VOLUME_NAME,
            rel,
            stage,
            local_root=local_root,
            mounted_vol=mounted_vol,
            dst_rel=dst_rel,
            force_refresh=force_refresh,
        )

    def _sync(files: list[Path]) -> None:
        if not sync_volume:
            return
        valid = [p for p in files if p.is_file() and p.stat().st_size > 0]
        if not valid:
            return
        v = _get_modal_volume()
        if v is None:
            return
        try:
            with v.batch_upload(force=True) as batch:
                for p in valid:
                    batch.put_file(str(p), f"{vol_out_prefix}/{p.name}")
        except Exception as exc:
            print(f"[v6] Warning: volume sync failed ({exc}); local outputs intact.", flush=True)

    def _sync_cache_dir(local_dir: Path | None) -> None:
        """Persist freshly populated compile/pool caches on a mounted Modal Volume safely."""
        if not sync_volume or local_dir is None or not local_dir.is_dir():
            return
        t_c = time.monotonic()
        ok, status = commit_mounted_cache_dir(_get_modal_volume(), local_dir, mounted_vol)
        if ok:
            print(
                f"[v6] Committed mounted volume cache: {status} ({time.monotonic() - t_c:.2f}s)",
                flush=True,
            )
        elif status not in ("inactive", "outside_mounted_volume"):
            print(f"[v6] Note: cache volume commit skipped ({status})", flush=True)

    t0 = time.monotonic()
    # Auto-detect Hitlist 2.210+ unified lossless 4-table export (--hitlist-export-dir OR
    # a local/mounted --unified-corpus-dir containing manifest.json + mhc_catalog.parquet)
    hl_export_spec = str(hitlist_export_dir or "").strip().rstrip("/")
    if not hl_export_spec and eff_corpus_vol_dir:
        for cand_hl in (
            Path(eff_corpus_vol_dir),
            (local_root / eff_corpus_vol_dir) if local_root is not None else None,
            mounted_vol / eff_corpus_vol_dir,
        ):
            if cand_hl is not None and is_hitlist_unified_export_dir(cand_hl):
                hl_export_spec = eff_corpus_vol_dir
                break
    use_hitlist_4table = bool(hl_export_spec)
    biology_catalog_receipt: dict[str, Any] | None = None
    if is_v8:
        from presto.data.biology_sequences import verify_training_catalog

        biology_catalog_receipt = verify_training_catalog()
        print(
            f"[v6] Bundled biology_sequences.json verified: "
            f"entries={biology_catalog_receipt['n_entries']} "
            f"sha256={str(biology_catalog_receipt['sha256'])[:12]} "
            f"controls={biology_catalog_receipt['resolved_controls']}",
            flush=True,
        )
    # Never silently overlay legacy v14b corpus shards onto a standalone Hitlist v2/4-table export;
    # supplements must be explicitly requested via --supplement-corpus-dir.
    eff_supp_dir = str(supplement_corpus_dir or "").strip().rstrip("/")
    hl_staged_dir: Path | None = None
    paths: dict[str, Path] = {}
    hl_train: Any | None = None
    hl_val: Any | None = None
    hl_protected: Any | None = None
    hl_v2_shared_ctx: Any | None = None
    if use_hitlist_4table:
        # Resolve directly from local/mounted directory OR stage all 4 tables from Modal Volume
        for cand_hl in (
            Path(hl_export_spec),
            (local_root / hl_export_spec) if local_root is not None else None,
            mounted_vol / hl_export_spec,
        ):
            if cand_hl is not None and is_hitlist_unified_export_dir(cand_hl):
                hl_staged_dir = cand_hl
                break
        if hl_staged_dir is None:
            hl_staged_dir = stage / hl_export_spec
            hl_staged_dir.mkdir(parents=True, exist_ok=True)
            mf_p = _fetch(f"{hl_export_spec}/manifest.json", f"{hl_export_spec}/manifest.json")
            mf_data = json.loads(mf_p.read_text(encoding="utf-8"))
            hl_rel_files: list[str] = []
            files_meta = mf_data.get("files")
            tables_meta = mf_data.get("tables") or {}
            if isinstance(files_meta, dict) and files_meta and not tables_meta:
                # Hitlist v2 open_release manifest lists all 11 star-schema Parquet files (#242)
                hl_rel_files = sorted(str(k) for k in files_meta if str(k).endswith(".parquet"))
            else:
                hl_rel_files = ["mhc_catalog.parquet"]
                if "proteomes" in tables_meta:
                    hl_rel_files.append(
                        str(tables_meta["proteomes"].get("path") or "proteomes.parquet")
                    )
                if "contrasts" in tables_meta:
                    hl_rel_files.append(
                        str(tables_meta["contrasts"].get("path") or "contrasts.parquet")
                    )
                obs_files_meta = (tables_meta.get("observations") or {}).get("files") or {}
                if obs_files_meta:
                    hl_rel_files.extend(sorted(str(k) for k in obs_files_meta))
                else:
                    hl_rel_files.append("observations.parquet")
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(
                    pool.map(
                        lambda rel_f: _fetch(
                            f"{hl_export_spec}/{rel_f}", f"{hl_export_spec}/{rel_f}"
                        ),
                        hl_rel_files,
                    )
                )
        val_stage_jobs = [
            ("allele_cat", f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
            ("ppv_suite", f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
            ("aff_val", f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
            ("hl_val", f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
            ("tc_val", f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
        ]
        if eff_supp_dir:
            val_stage_jobs.extend(
                [
                    ("excl", f"{eff_supp_dir}/excluded_ms_and_protected_il_keys.txt.gz", None),
                    ("supp_bind1", f"{eff_supp_dir}/binding_and_stability_cls1.parquet", None),
                    ("supp_bind2", f"{eff_supp_dir}/binding_and_stability_cls2.parquet", None),
                    ("supp_tc1", f"{eff_supp_dir}/tcell_and_tcr_cls1.parquet", None),
                    ("supp_tc2", f"{eff_supp_dir}/tcell_and_tcr_cls2.parquet", None),
                    ("supp_bulk", f"{eff_supp_dir}/bulk_proteomics_4enzyme_v1.parquet", None),
                    (
                        "supp_quant_apc",
                        f"{eff_supp_dir}/quantitative_apc_contrasts_v2.parquet",
                        None,
                    ),
                ]
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched_v = list(pool.map(lambda x: (x[0], _fetch(x[1], x[2])), val_stage_jobs))
        paths = dict(fetched_v)
        if (hl_staged_dir / "proteomes.parquet").is_file():
            paths["proteome"] = hl_staged_dir / "proteomes.parquet"
        elif (hl_staged_dir / "proteins.parquet").is_file():
            paths["proteome"] = hl_staged_dir / "proteins.parquet"
        elif eff_supp_dir:
            paths["proteome"] = _fetch(f"{eff_supp_dir}/host_protein_sequences.parquet", None)
        if str(protected_embargo_file or "").strip():
            ep_raw = Path(protected_embargo_file)
            paths["embargo_sidecar"] = (
                ep_raw if ep_raw.is_file() else _fetch(str(protected_embargo_file).strip(), None)
            )
        elif (hl_staged_dir / "protected_embargo_peptides.json.gz").is_file():
            paths["embargo_sidecar"] = hl_staged_dir / "protected_embargo_peptides.json.gz"
        else:
            try:
                paths["embargo_sidecar"] = _fetch(
                    f"{hl_export_spec}/protected_embargo_peptides.json.gz",
                    f"{hl_export_spec}/protected_embargo_peptides.json.gz",
                )
            except Exception:  # noqa: BLE001
                pass
        print(
            f"[v6] Using native Hitlist 4-table export: {hl_staged_dir} "
            f"(supplement={eff_supp_dir or 'none'})",
            flush=True,
        )
    else:
        stage_jobs = [
            ("proteome", f"{eff_corpus_vol_dir}/host_protein_sequences.parquet", None),
            ("excl", f"{eff_corpus_vol_dir}/excluded_ms_and_protected_il_keys.txt.gz", None),
            (
                "bind1",
                f"{eff_binding_vol_dir}/binding_and_stability_cls1.parquet",
                f"{eff_corpus_vol_dir}/bind1.parquet",
            ),
            (
                "bind2",
                f"{eff_binding_vol_dir}/binding_and_stability_cls2.parquet",
                f"{eff_corpus_vol_dir}/bind2.parquet",
            ),
            ("elut1", f"{eff_corpus_vol_dir}/elution_ms_positives_cls1.parquet", None),
            ("elut2", f"{eff_corpus_vol_dir}/elution_ms_positives_cls2.parquet", None),
            ("tc1", f"{eff_corpus_vol_dir}/tcell_and_tcr_cls1.parquet", None),
            ("tc2", f"{eff_corpus_vol_dir}/tcell_and_tcr_cls2.parquet", None),
            ("bulk", f"{eff_quant_apc_vol_dir}/bulk_proteomics_4enzyme_v1.parquet", None),
            ("quant_apc", f"{eff_quant_apc_vol_dir}/quantitative_apc_contrasts_v2.parquet", None),
            ("mech_proc", f"{eff_quant_apc_vol_dir}/mechanistic_processing_v1.parquet", None),
            (
                "q1_cleave",
                f"{eff_wave10_vol_dir}/wave10_q1_processing_full.parquet"
                if (use_wave10_shards or shard_dirs["is_unified"])
                else f"{WAVE9B_VOL_DIR}/{q1_parquet_name}",
                None,
            ),
            ("allele_cat", f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
            ("ppv_suite", f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
            ("aff_val", f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
            ("hl_val", f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
            ("tc_val", f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
        ]
        if use_wave10_shards:
            stage_jobs.extend(
                [
                    ("w10_yeast", f"{eff_wave10_vol_dir}/wave10_yeast_continuous.parquet", None),
                    ("w10_ms1", f"{eff_wave10_vol_dir}/wave10_q4_ms1_detect.parquet", None),
                    ("w10_nk", f"{eff_wave10_vol_dir}/wave10_q5_nk_receptors.parquet", None),
                    ("w10_qabund", f"{eff_wave10_vol_dir}/wave10_q3_quant_abundance.parquet", None),
                ]
            )
        if use_wave11_shards:
            stage_jobs.extend(
                [
                    ("w11_obs", f"{eff_wave11_vol_dir}/wave11_dia_dda_observations.parquet", None),
                    ("w11_diadda", f"{eff_wave11_vol_dir}/wave11_paired_dia_vs_dda.parquet", None),
                ]
            )
        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched = list(pool.map(lambda x: (x[0], _fetch(x[1], x[2])), stage_jobs))
        paths = dict(fetched)
        if bool(use_untyped_elution_ms):
            try:
                paths["elut_untyped"] = _fetch(
                    f"{eff_corpus_vol_dir}/elution_ms_untyped_mhc.parquet", None
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[v6] Note: elution_ms_untyped_mhc.parquet unavailable ({exc}); "
                    "continuing without untyped_elution_ms stream.",
                    flush=True,
                )
        if bool(strict_shard_accounting):
            acct_candidates = [
                local_root / eff_corpus_vol_dir if local_root is not None else None,
                local_root,
                mounted_vol / eff_corpus_vol_dir,
            ]
            acct_dir = next(
                (
                    c
                    for c in acct_candidates
                    if c is not None and c.is_dir() and any(c.glob("*.parquet"))
                ),
                None,
            )
            if acct_dir is not None:
                shard_acct = validate_corpus_directory_accounting(acct_dir)
                print(
                    f"[v6] Verified 100% corpus shard accounting ({len(shard_acct)} parquet files "
                    f"in {acct_dir.name})",
                    flush=True,
                )
    try:
        paths["xsp_val"] = _fetch(f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v2.parquet", None)
    except Exception:  # noqa: BLE001
        paths["xsp_val"] = _fetch(f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v1.parquet", None)
    exp_stab_val_rows: list[Observation] = []
    # Include the canonical read-only expanded stability eval parquet directory as final fallback
    # so standalone Hitlist v15/v16 runs always report Expanded Class I Half-Life (n=1,214) &
    # Jappe Td50 (n=400) online without touching any legacy training shards.
    _aux_asset_dirs: list[str] = []
    for _cand_dir in (
        eff_supp_dir,
        hl_export_spec,
        eff_corpus_vol_dir,
        "2026-12-25_presto-v14b-uncapped",
    ):
        _cs = str(_cand_dir or "").strip()
        if _cs and _cs not in _aux_asset_dirs:
            _aux_asset_dirs.append(_cs)
    for _ad in _aux_asset_dirs:
        try:
            p_exp_stab = _fetch(f"{_ad}/expanded_stability_val.parquet", None)
            exp_stab_val_rows = read_observations_parquet(p_exp_stab)
            print(
                f"[v6] Loaded expanded stability validation panel: "
                f"{len(exp_stab_val_rows):,} rows (from {_ad})",
                flush=True,
            )
            break
        except Exception:  # noqa: BLE001
            continue
    source_expr_idx = None
    if bool(use_source_expression):
        from presto.data.hitlist_v2_loader import (
            is_hitlist_v2_release_dir,
            load_hitlist_v2_expression_index,
        )
        from presto.data.source_expression_enrichment import SourceExpressionIndex

        if hl_staged_dir is not None and is_hitlist_v2_release_dir(hl_staged_dir):
            try:
                source_expr_idx = load_hitlist_v2_expression_index(hl_staged_dir)
                print(
                    f"[v6] Loaded Hitlist v2 expression.parquet index: "
                    f"{source_expr_idx.num_lines} profiles "
                    f"(from {hl_staged_dir.name}, "
                    f"matched_dropout={float(source_expression_matched_dropout):.2f})",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[v6] Note: Hitlist v2 expression.parquet load failed ({exc}); "
                    "checking legacy source_expression_index.json.gz fallback.",
                    flush=True,
                )
        if source_expr_idx is None:
            for _ad in _aux_asset_dirs:
                try:
                    p_expr = _fetch(f"{_ad}/source_expression_index.json.gz", None)
                    source_expr_idx = SourceExpressionIndex.load_compact(p_expr)
                    print(
                        f"[v6] Loaded compact source_expression_index: "
                        f"{source_expr_idx.num_lines} cell lines (from {_ad}, "
                        f"matched_dropout={float(source_expression_matched_dropout):.2f})",
                        flush=True,
                    )
                    break
                except Exception:  # noqa: BLE001
                    continue
        if source_expr_idx is None:
            print(
                "[v6] WARNING: --use-source-expression enabled but index unavailable; "
                "proceeding without decoy expression lookup.",
                flush=True,
            )
    print(f"[v6] Staged all shards & val suites in {time.monotonic() - t0:.1f}s", flush=True)

    # Validate Part B schema upfront before wasting GPU time (#203)
    allele_cat = json.loads(paths["allele_cat"].read_text(encoding="utf-8"))
    with gzip.open(paths["ppv_suite"], "rt", encoding="utf-8") as fh:
        ppv_suite = json.load(fh)
    part_b_check = validate_part_b_suite(ppv_suite, allele_cat, include_999=True)
    _, ppv_mhc_sha256 = resolve_part_b_inputs(ppv_suite, allele_cat)
    print(f"[v6] Verified Part B suite: {part_b_check} MHC sha256={ppv_mhc_sha256}", flush=True)

    # Load stratified training pools with explicit loaded/skipped/stalk-coverage telemetry (#213)
    # Enrich unique MHC entries ONCE per shard with 4-domain stalks + species metadata.
    pool_stats: dict[str, dict[str, Any]] = {}
    _mhc_4d_cache: dict[tuple[Any, ...], MHCInput] = {}

    def _enrich_mhc_4d(m: MHCInput) -> MHCInput:
        if m.stalk1 and m.stalk2:
            return m
        prov_al = (
            m.provenance.get("allele")
            or m.provenance.get("resolved_allele")
            or m.provenance.get("mhc_allele")
        )
        ckey = (m.groove1, m.groove2, m.mhc_class, m.species1, str(prov_al or ""))
        hit = _mhc_4d_cache.get(ckey)
        if hit is None:
            hit = ensure_4domain_mhc(m)
            _mhc_4d_cache[ckey] = hit
        return hit

    def _curate_tc_fn(obs: Observation) -> Observation:
        return enrich_tcell_observation_context(curate_tcell_observation(obs))

    def _load_pool(
        pool_key: str, path: Path, max_rows: int | None = None, curate_tc: bool = False
    ) -> ArrowObservationPool:
        pool = ArrowObservationPool.from_parquet(
            path,
            split="train",
            min_peptide_len=5,
            max_rows=max_rows,
            rng=rng,
            enrich_mhc_fn=_enrich_mhc_4d,
            postprocess=_curate_tc_fn if curate_tc else None,
        )
        pool_stats[pool_key] = dict(pool.stats)
        return pool

    t_load = time.monotonic()
    try:
        sys_ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    except Exception:  # noqa: BLE001
        sys_ram_gb = 32.0
    # ArrowObservationPool holds the full Hitlist v14 corpus in ~1.1 GB Zstd RAM (~20x smaller
    # than eager Python Observation inflation). ``pool_cap_mode="uncapped"`` loads 100% of every
    # shard with zero dropped rows.
    is_uncapped = str(pool_cap_mode or "auto").strip().lower() in ("uncapped", "full_uncapped")
    high_ram = (
        True
        if is_uncapped
        else (
            (sys_ram_gb >= 16.0)
            if pool_cap_mode == "auto"
            else (pool_cap_mode in ("full", "full_corpus") or sys_ram_gb >= 16.0)
        )
    )
    tight_ram = False if is_uncapped else (sys_ram_gb < 16.0)
    very_tight_ram = False if is_uncapped else (sys_ram_gb < 10.0)
    cap_limits = resolve_pool_cap_limits(pool_cap_mode, sys_ram_gb)
    supp_bind_i: ArrowObservationPool | None = None
    supp_bind_ii: ArrowObservationPool | None = None
    _aff_q_eps = frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"))
    _aff_q_method_matched_eps = frozenset(("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"))
    _stab_eps = frozenset(("half_life", "koff", "kon", "tm", "td50"))
    xsp_val_rows = read_observations_parquet(paths["xsp_val"])

    hl_train: Any | None = None
    hl_val: Any | None = None
    hl_protected: Any | None = None
    hl_v2_shared_ctx: Any | None = None
    if use_hitlist_4table:
        assert hl_staged_dir is not None
        from presto.data.corpus_builder import ClassSeparatedProtectedIndex

        if "embargo_sidecar" in paths:
            hl_protected = load_protected_embargo_sidecar(paths["embargo_sidecar"])
            print(
                f"[v6] Loaded label-free class-separated embargo sidecar "
                f"(cls1={len(hl_protected.cls1.exact):,}, cls2={len(hl_protected.cls2.exact):,})",
                flush=True,
            )
        else:
            # Build minimum held-out validation embargo from staged canonical val panels
            c1_val_peps: set[str] = set()
            c2_val_peps: set[str] = set()
            for v_obs in (
                read_observations_parquet(paths["aff_val"])
                + read_observations_parquet(paths["hl_val"])
                + read_observations_parquet(paths["tc_val"])
                + xsp_val_rows
                + exp_stab_val_rows
            ):
                cls_v = (
                    (v_obs.mhc[0].class_override or v_obs.mhc[0].mhc_class or "I")
                    if v_obs.mhc
                    else "I"
                )
                if str(cls_v).upper() == "II":
                    c2_val_peps.add(v_obs.peptide.upper())
                else:
                    c1_val_peps.add(v_obs.peptide.upper())
            for cls_k, entries in (ppv_suite.get("classes") or {}).items():
                dst_s = c2_val_peps if str(cls_k).upper() == "II" else c1_val_peps
                for ent in (entries or {}).values():
                    for p_s in ent.get("positives") or ():
                        dst_s.add(str(p_s).upper())
            hl_protected = ClassSeparatedProtectedIndex(
                cls1_peptides=c1_val_peps,
                cls2_peptides=c2_val_peps,
            )
            print(
                f"[v6] Built runtime val-panel embargo for Hitlist 4-table export "
                f"(cls1={len(c1_val_peps):,}, cls2={len(c2_val_peps):,})",
                flush=True,
            )

        hl_pp = {
            "class1_tcell_response": _curate_tc_fn,
            "class2_tcell_response": _curate_tc_fn,
            "paired_tcr_recognition": _curate_tc_fn,
        }
        use_supp_bind_ii = "supp_bind2" in paths
        hl_skip_mods: list[str] = []
        if "supp_bulk" in paths:
            hl_skip_mods.append("bulk_proteomics")
        from presto.data.hitlist_v2_loader import (
            HitlistV2SharedContext,
            is_hitlist_v2_release_dir,
        )

        _is_v2_dir = is_hitlist_v2_release_dir(hl_staged_dir)
        _v2_il_holdout_mods: tuple[str, ...] = (
            ("antigen_processing", "yeast_display_binding", "nk_receptor_binding")
            if _is_v2_dir
            else ()
        )
        if _is_v2_dir:
            t_ctx = time.monotonic()
            hl_v2_shared_ctx = HitlistV2SharedContext.open(hl_staged_dir)
            print(
                f"[v6] Opened shared Hitlist v2 context once in {time.monotonic() - t_ctx:.1f}s "
                f"(mhc={len(hl_v2_shared_ctx.mhc_by_id):,}, "
                f"samples={int(hl_v2_shared_ctx.samples_table.num_rows):,}, "
                f"peptide_mappings={len(hl_v2_shared_ctx.pmap_idx):,})",
                flush=True,
            )
        hl_train = load_hitlist_unified_export(
            hl_staged_dir,
            split="train",
            min_peptide_len=5,
            enrich_mhc_fn=_enrich_mhc_4d,
            protected=hl_protected,
            stream_postprocess=hl_pp,
            split_policy="presto_canonical_embargo",
            exclude_mhc_species=("Gallus", "Canis"),
            skip_modalities=hl_skip_mods,
            exclude_predicted_restriction=bool(exclude_predicted_restriction),
            max_reference_year=(int(max_reference_year) if int(max_reference_year) > 0 else None),
            include_unknown_reference_year=bool(include_unknown_reference_year),
            il_holdout_modalities=_v2_il_holdout_mods,
            apply_curated_band_intervals=bool(apply_curated_band_intervals),
            shared_ctx=hl_v2_shared_ctx,
            cache_dir=pool_cache_dir,
        )
        hl_val = load_hitlist_unified_export(
            hl_staged_dir,
            split="validation",
            min_peptide_len=5,
            enrich_mhc_fn=_enrich_mhc_4d,
            stream_postprocess=hl_pp,
            split_policy="presto_canonical_embargo",
            skip_modalities=hl_skip_mods,
            load_contrasts=True,
            exclude_predicted_restriction=bool(exclude_predicted_restriction),
            max_reference_year=(int(max_reference_year) if int(max_reference_year) > 0 else None),
            include_unknown_reference_year=bool(include_unknown_reference_year),
            il_holdout_modalities=_v2_il_holdout_mods,
            apply_curated_band_intervals=bool(apply_curated_band_intervals),
            shared_ctx=hl_v2_shared_ctx,
            cache_dir=pool_cache_dir,
        )
        for s_k, s_pool in hl_train.streams.items():
            pool_stats[s_k] = dict(s_pool.stats)
        pool_cache_written = bool(
            (hl_train.normalization_receipt or {}).get("disk_cache_written")
            or (hl_val.normalization_receipt or {}).get("disk_cache_written")
        )

        elut_i = hl_train.streams.get("class1_elution_ms") or empty_arrow_pool("class1_elution_ms")
        elut_ii = hl_train.streams.get("class2_elution_ms") or empty_arrow_pool("class2_elution_ms")
        elut_untyped = (
            hl_train.streams.get("untyped_elution_ms") if bool(use_untyped_elution_ms) else None
        )
        # Class I affinity: Hitlist 2.211+ has ~215k quant + ~46k qual (strictly larger than v14!)
        bind_i = hl_train.streams.get("class1_quantitative_affinity") or empty_arrow_pool(
            "class1_quantitative_affinity"
        )
        aff_quant_i = bind_i.view(list(range(len(bind_i))))
        hl_qual_i = hl_train.streams.get("class1_qualitative_binding")
        aff_qual_i = (
            hl_qual_i.view(list(range(len(hl_qual_i))))
            if (hl_qual_i is not None and len(hl_qual_i) > 0)
            else empty_arrow_pool("class1_qualitative_binding").view([])
        )
        if hl_qual_i is not None and len(hl_qual_i) > 0:
            supp_bind_i = hl_qual_i
        # Class II affinity: prefer v14b supp_bind2 when available (+48k NetMHCIIpan-4.3 BA!)
        if use_supp_bind_ii:
            bind_ii = _load_pool("bind_ii", paths["supp_bind2"], max_rows=cap_limits["bind_ii"])
            b2_eps = bind_ii.column_pylist("endpoint")
            aff_quant_ii = bind_ii.view([i for i, ep in enumerate(b2_eps) if ep in _aff_q_eps])
            aff_qual_ii = bind_ii.view(
                [i for i, ep in enumerate(b2_eps) if ep == "qualitative_binding"]
            )
            stab_ii_extra = list(
                bind_ii.view([i for i, ep in enumerate(b2_eps) if ep in _stab_eps])
            )
        else:
            bind_ii = hl_train.streams.get("class2_quantitative_affinity") or empty_arrow_pool(
                "class2_quantitative_affinity"
            )
            aff_quant_ii = bind_ii.view(list(range(len(bind_ii))))
            hl_qual_ii = hl_train.streams.get("class2_qualitative_binding")
            aff_qual_ii = (
                hl_qual_ii.view(list(range(len(hl_qual_ii))))
                if (hl_qual_ii is not None and len(hl_qual_ii) > 0)
                else empty_arrow_pool("class2_qualitative_binding").view([])
            )
            if hl_qual_ii is not None and len(hl_qual_ii) > 0:
                supp_bind_ii = hl_qual_ii
            stab_ii_extra = []
        # Stability: merge Hitlist 2.211 stability + v14b Jappe Tm & NetMHCstabpan <6 min rows
        # Also upgrade Class I qualitative binding when supp_bind1 has strictly more curated rows.
        stab_pool_raw = hl_train.streams.get("peptide_mhc_stability")
        stab_native = list(stab_pool_raw) if stab_pool_raw is not None else []
        sb1_stab_extra: list[Observation] = []
        if "supp_bind1" in paths:
            sb1 = _load_pool("supp_bind1", paths["supp_bind1"])
            sb1_eps = sb1.column_pylist("endpoint")
            sb1_qual_idxs = [i for i, ep in enumerate(sb1_eps) if ep == "qualitative_binding"]
            if len(sb1_qual_idxs) > len(aff_qual_i):
                aff_qual_i = sb1.view(sb1_qual_idxs)
                supp_bind_i = sb1
            sb1_stab_extra = list(sb1.view([i for i, ep in enumerate(sb1_eps) if ep in _stab_eps]))
        stab_all, stab_merge_receipt = merge_stability_supplements(
            stab_native,
            sb1_stab_extra,
            stab_ii_extra,
        )
        stab_rows = [r for r in stab_all if not is_unit_suspect_stability_row(r)]
        n_stab_quarantined = len(stab_all) - len(stab_rows)
        stab_merge_receipt["unit_suspect_quarantined_rows"] = n_stab_quarantined
        stab_merge_receipt["final_clean_rows"] = len(stab_rows)
        if stab_merge_receipt["supplement_input_rows"] > 0:
            print(
                f"[v6] Stability merge receipt: {stab_merge_receipt}",
                flush=True,
            )

        tcell_i = hl_train.streams.get("class1_tcell_response") or empty_arrow_pool(
            "class1_tcell_response"
        )
        tcell_ii = hl_train.streams.get("class2_tcell_response") or empty_arrow_pool(
            "class2_tcell_response"
        )
        tc_audit = audit_tcell_pool_completeness(
            {"class1_tcell_response": tcell_i, "class2_tcell_response": tcell_ii}
        )
        tc1_needs, tc1_reason = tc_audit["class1_tcell_response"]
        tc2_needs, tc2_reason = tc_audit["class2_tcell_response"]
        if tc1_needs and "supp_tc1" in paths:
            print(
                f"[v6] Hitlist class1_tcell_response lacks complete metadata ({tc1_reason}, "
                "hitlist#1771); overlaying curated supplement class1 T-cell shard.",
                flush=True,
            )
            tcell_i = _load_pool(
                "tcell_i", paths["supp_tc1"], max_rows=cap_limits["tcell_i"], curate_tc=True
            )
        if tc2_needs and "supp_tc2" in paths:
            print(
                f"[v6] Hitlist class2_tcell_response lacks complete metadata ({tc2_reason}, "
                "hitlist#1771); overlaying curated supplement class2 T-cell shard.",
                flush=True,
            )
            tcell_ii = _load_pool(
                "tcell_ii", paths["supp_tc2"], max_rows=cap_limits["tcell_ii"], curate_tc=True
            )
        if hl_train.normalization_receipt:
            print(
                f"[v6] Hitlist 4-table normalization receipt: {hl_train.normalization_receipt}",
                flush=True,
            )
        if "supp_bulk" in paths:
            bulk_rows = _load_pool("bulk", paths["supp_bulk"], max_rows=cap_limits["bulk"])
        else:
            bulk_rows = hl_train.streams.get("bulk_proteomics_digests") or empty_arrow_pool(
                "bulk_proteomics_digests"
            )
        mapp_rows = hl_train.streams.get("mapp_proteasome_ms") or empty_arrow_pool(
            "mapp_proteasome_ms"
        )
        apc_from_ctr = build_apc_contrast_pool_from_contrasts(
            hl_train.contrasts_table,
            mhc_by_id=hl_train.mhc_catalog,
            mhc_tuple=hl_train.mhc_tuple,
            id_to_slot=hl_train.mhc_id_to_slot,
            split="train",
            protected=hl_protected,
            max_rows=cap_limits["quant_apc"],
            split_policy="presto_canonical_embargo",
            exclude_mhc_species=("Gallus", "Canis"),
            flank_hydrator=hl_train.flank_hydrator,
        )
        apc_val_from_ctr = (
            build_apc_contrast_pool_from_contrasts(
                hl_val.contrasts_table,
                mhc_by_id=hl_val.mhc_catalog,
                mhc_tuple=hl_val.mhc_tuple,
                id_to_slot=hl_val.mhc_id_to_slot,
                split="validation",
                max_rows=4_096,
                split_policy="hitlist_native",
                flank_hydrator=hl_val.flank_hydrator,
                allow_test_split=False,
            )
            if hl_val is not None and hl_val.contrasts_table is not None
            else None
        )
        apc_contrast_val: list[Observation] = (
            list(apc_val_from_ctr)
            if (apc_val_from_ctr is not None and len(apc_val_from_ctr) > 0)
            else []
        )
        from presto.data.hitlist_v2_loader import (
            extract_nonoverlapping_val_observations,
            load_hitlist_v2_structural_registers,
            verify_loaded_overlap_sources,
        )
        from presto.training.isolated_assay_eval import (
            DISJOINT_CLASS1_ELUTION_EXCL,
            DISJOINT_CLASS1_TCELL_EXCL,
            DISJOINT_CLASS2_BA_EXCL,
            DISJOINT_CLASS2_ELUTION_EXCL,
            DISJOINT_CLASS2_TCELL_EXCL,
        )

        # Fail closed at Step 0 if any external-SoTA overlap archive wasn't loaded in Hitlist
        verify_loaded_overlap_sources(
            hl_staged_dir,
            (
                *DISJOINT_CLASS1_ELUTION_EXCL,
                *DISJOINT_CLASS2_ELUTION_EXCL,
                *DISJOINT_CLASS2_BA_EXCL,
                *DISJOINT_CLASS1_TCELL_EXCL,
                *DISJOINT_CLASS2_TCELL_EXCL,
            ),
        )

        structural_registers_val = load_hitlist_v2_structural_registers(
            hl_staged_dir,
            splits=("validation",),
            allow_test_split=False,
            shared_ctx=hl_v2_shared_ctx,
        )
        _v16_stab_va_p = hl_val.streams.get("peptide_mhc_stability")
        v16_native_stability_val: list[Observation] = (
            [
                r
                for r in _v16_stab_va_p.view(list(range(min(len(_v16_stab_va_p), 8_000))))
                if not is_unit_suspect_stability_row(r)
            ]
            if (_v16_stab_va_p is not None and len(_v16_stab_va_p) > 0)
            else []
        )
        v16_nonoverlap_cls2_ba_val: list[Observation] = extract_nonoverlapping_val_observations(
            hl_val.streams.get("class2_quantitative_affinity"),
            excluded_tool_tags=DISJOINT_CLASS2_BA_EXCL,
            max_rows=4_096,
        )
        _a1_va_p = hl_val.streams.get("class1_quantitative_affinity")
        _a2_va_p = hl_val.streams.get("class2_quantitative_affinity")
        _v16_elut_i_va_p = hl_val.streams.get("class1_elution_ms")
        _v16_elut_ii_va_p = hl_val.streams.get("class2_elution_ms")
        v16_native_cls1_ba_val: list[Observation] = (
            list(_a1_va_p.view(list(range(min(len(_a1_va_p), 4_096)))))
            if (_a1_va_p is not None and len(_a1_va_p) > 0)
            else []
        )
        v16_native_cls2_ba_val: list[Observation] = (
            list(_a2_va_p.view(list(range(min(len(_a2_va_p), 4_096)))))
            if (_a2_va_p is not None and len(_a2_va_p) > 0)
            else []
        )

        def _sample_native_tcell(pool_tc: Any, max_rows: int = 3_000) -> list[Observation]:
            if pool_tc is None or len(pool_tc) == 0:
                return []
            if len(pool_tc) <= max_rows:
                return list(pool_tc)
            step_tc = max(1, len(pool_tc) // max_rows)
            return list(pool_tc.view(list(range(0, len(pool_tc), step_tc))[:max_rows]))

        v16_native_tcell_i_val: list[Observation] = _sample_native_tcell(
            hl_val.streams.get("class1_tcell_response"), max_rows=3_000
        )
        v16_native_tcell_ii_val: list[Observation] = _sample_native_tcell(
            hl_val.streams.get("class2_tcell_response"), max_rows=3_000
        )
        v16_disjoint_tcell_i_val: list[Observation] = extract_nonoverlapping_val_observations(
            hl_val.streams.get("class1_tcell_response"),
            excluded_tool_tags=DISJOINT_CLASS1_TCELL_EXCL,
            max_rows=4_096,
        )
        v16_disjoint_tcell_ii_val: list[Observation] = extract_nonoverlapping_val_observations(
            hl_val.streams.get("class2_tcell_response"),
            excluded_tool_tags=DISJOINT_CLASS2_TCELL_EXCL,
            max_rows=8_192,
        )
        if (
            v16_native_stability_val
            or v16_nonoverlap_cls2_ba_val
            or v16_native_cls1_ba_val
            or v16_native_tcell_i_val
        ):
            print(
                f"[v6] Hitlist native Large-N val panels staged: "
                f"cls1_ba={len(v16_native_cls1_ba_val):,} "
                f"cls2_ba={len(v16_native_cls2_ba_val):,} "
                f"nonoverlap_cls2_ba={len(v16_nonoverlap_cls2_ba_val):,} (0% NetMHCIIpan4.3) "
                f"stability={len(v16_native_stability_val):,} "
                f"tcell_I={len(v16_native_tcell_i_val):,} "
                f"tcell_II={len(v16_native_tcell_ii_val):,}",
                flush=True,
            )
        cys_gate_binders_val: list[Observation] = []
        if _a1_va_p is not None and len(_a1_va_p) > 0:
            _cys_cand = [
                r
                for r in _a1_va_p.view(list(range(min(len(_a1_va_p), 20_000))))
                if r.value is not None
                and float(r.value) <= 500.0
                and r.qualifier in ("=", "<", "<=")
                and r.mhc
            ]
            cys_gate_binders_val = _cys_cand[:2_000]
        if apc_from_ctr is not None and len(apc_from_ctr) > 0:
            quant_apc_rows = apc_from_ctr
        elif "supp_quant_apc" in paths:
            quant_apc_rows = _load_pool(
                "quant_apc", paths["supp_quant_apc"], max_rows=cap_limits["quant_apc"]
            )
        else:
            quant_apc_rows = empty_arrow_pool("apc_perturbation_contrasts")
        mech_proc_rows = empty_arrow_pool("mechanistic_processing")
        apc_contrast_pool = ConcatPoolView([quant_apc_rows, mech_proc_rows])

        q1_proc_train = hl_train.streams.get("antigen_processing_cleavage") or empty_arrow_pool(
            "antigen_processing_cleavage"
        )
        q1_va_pool = hl_val.streams.get("antigen_processing_cleavage")
        q1_proc_val = (
            list(q1_va_pool.view(list(range(min(len(q1_va_pool), 16_000)))))
            if q1_va_pool is not None
            else []
        )
        gc.collect()
    else:
        elut_i = _load_pool("elut_i", paths["elut1"], max_rows=cap_limits["elut_i"])
        elut_ii = _load_pool("elut_ii", paths["elut2"], max_rows=cap_limits["elut_ii"])
        elut_untyped = (
            _load_pool(
                "untyped_elution_ms",
                paths["elut_untyped"],
                max_rows=cap_limits.get("untyped_elution_ms"),
            )
            if "elut_untyped" in paths
            else None
        )
        bind_i = _load_pool("bind_i", paths["bind1"])
        bind_ii = _load_pool("bind_ii", paths["bind2"], max_rows=cap_limits["bind_ii"])
        tcell_i = _load_pool(
            "tcell_i", paths["tc1"], max_rows=cap_limits["tcell_i"], curate_tc=True
        )
        tcell_ii = _load_pool(
            "tcell_ii", paths["tc2"], max_rows=cap_limits["tcell_ii"], curate_tc=True
        )
        bulk_rows = _load_pool("bulk", paths["bulk"], max_rows=cap_limits["bulk"])
        mapp_rows = empty_arrow_pool("mapp_proteasome_ms")
        quant_apc_rows = _load_pool(
            "quant_apc", paths["quant_apc"], max_rows=cap_limits["quant_apc"]
        )
        mech_proc_rows = _load_pool("mech_proc", paths["mech_proc"])
        apc_contrast_pool = ConcatPoolView([quant_apc_rows, mech_proc_rows])
        apc_contrast_val = []
        structural_registers_val = []
        v16_native_stability_val = []
        v16_nonoverlap_cls2_ba_val = []
        _v16_elut_i_va_p = None
        _v16_elut_ii_va_p = None
        v16_native_cls1_ba_val = []
        v16_native_cls2_ba_val = []
        v16_native_tcell_i_val = []
        v16_native_tcell_ii_val = []
        v16_disjoint_tcell_i_val = []
        v16_disjoint_tcell_ii_val = []
        cys_gate_binders_val = []
        q1_proc_train, q1_proc_val = ArrowObservationPool.from_parquet_train_val(
            paths["q1_cleave"], min_peptide_len=5
        )
        gc.collect()
        b1_eps = bind_i.column_pylist("endpoint")
        b2_eps = bind_ii.column_pylist("endpoint")
        aff_quant_i = bind_i.view([i for i, ep in enumerate(b1_eps) if ep in _aff_q_eps])
        aff_qual_i = bind_i.view([i for i, ep in enumerate(b1_eps) if ep == "qualitative_binding"])
        aff_quant_ii = bind_ii.view([i for i, ep in enumerate(b2_eps) if ep in _aff_q_eps])
        aff_qual_ii = bind_ii.view(
            [i for i, ep in enumerate(b2_eps) if ep == "qualitative_binding"]
        )
        stab_all = list(bind_i.view([i for i, ep in enumerate(b1_eps) if ep in _stab_eps])) + list(
            bind_ii.view([i for i, ep in enumerate(b2_eps) if ep in _stab_eps])
        )
        stab_rows = [r for r in stab_all if not is_unit_suspect_stability_row(r)]
        n_stab_quarantined = len(stab_all) - len(stab_rows)
        stab_merge_receipt: dict[str, Any] = {
            "native_input_rows": len(stab_all),
            "supplement_input_rows": 0,
            "supplement_kept_rows": 0,
            "supplement_duplicates_dropped": 0,
            "duplicates_dropped_by_reason": {
                "exact_record_identity": 0,
                "canonical_assay_iri": 0,
            },
            "merged_before_quarantine_rows": len(stab_all),
            "dropped_observation_ids_sample": [],
            "unit_suspect_quarantined_rows": n_stab_quarantined,
            "final_clean_rows": len(stab_rows),
        }

    # Stratify every output sub-family so EVERY minibatch supervises all heads cleanly
    def _group_buckets(rows_in: list[Observation], key_fn: Any) -> list[list[Observation]]:
        by_k: dict[Any, list[Observation]] = {}
        for r in rows_in:
            by_k.setdefault(key_fn(r), []).append(r)
        return [v for v in by_k.values() if v]

    cyclic_decks: CyclicDeckRegistry | None = (
        CyclicDeckRegistry(seed=int(seed) + 7919) if bool(cyclic_epoch_sampling) else None
    )
    aux_scale = compute_aux_batch_scale(int(batch_size), bool(scale_aux_with_batch_size))

    def _draw_seq(
        seq: Sequence[Any],
        n_req: int,
        sample_rng: random.Random = rng,
        *,
        name: str = "",
    ) -> list[Any]:
        if not seq or n_req <= 0:
            return []
        if cyclic_decks is not None:
            return cyclic_decks.draw(seq, n_req, name=name)
        return sample_rng.sample(seq, min(n_req, len(seq)))

    stab_buckets: list[Sequence[Observation]] = list(
        _group_buckets(
            stab_rows,
            lambda r: (
                (r.mhc[0].class_override or r.mhc[0].mhc_class) if r.mhc else "U",
                r.endpoint,
                r.assay_method.detector if r.assay_method else "unknown",
            ),
        )
    )

    def _tcell_fam_key(_i: int, d: dict[str, Any]) -> str:
        tt = d.get("tcell_track")
        if isinstance(tt, dict) and tt.get("family"):
            return str(tt["family"])
        return "soluble_factor_release"

    def _tcell_pop_fam_key(_i: int, d: dict[str, Any]) -> str | None:
        if d.get("tcr_a") or d.get("tcr_b"):
            return None
        return _tcell_fam_key(_i, d)

    def _tcell_paired_key(_i: int, d: dict[str, Any]) -> int | None:
        return 1 if (d.get("tcr_a") or d.get("tcr_b")) else None

    tc_i_buckets: list[Sequence[Observation]] = list(tcell_i.group_views_by_key(_tcell_fam_key))
    tc_ii_buckets: list[Sequence[Observation]] = list(tcell_ii.group_views_by_key(_tcell_fam_key))
    tc_i_pop_buckets: list[Sequence[Observation]] = (
        list(tcell_i.group_views_by_key(_tcell_pop_fam_key)) or tc_i_buckets
    )
    tc_ii_pop_buckets: list[Sequence[Observation]] = (
        list(tcell_ii.group_views_by_key(_tcell_pop_fam_key)) or tc_ii_buckets
    )
    tc_paired_parts: list[Sequence[Observation]] = [
        *tcell_i.group_views_by_key(_tcell_paired_key),
        *tcell_ii.group_views_by_key(_tcell_paired_key),
    ]
    if use_hitlist_4table and hl_train is not None:
        hl_paired_pool = hl_train.streams.get("paired_tcr_recognition")
        if hl_paired_pool is not None and len(hl_paired_pool) > 0:
            tc_paired_parts.append(hl_paired_pool)
        if not tc_paired_parts:
            for s_k in ("supp_tc1", "supp_tc2"):
                if s_k in paths:
                    sp_tc = _load_pool(s_k, paths[s_k], curate_tc=True)
                    tc_paired_parts.extend(sp_tc.group_views_by_key(_tcell_paired_key))
    tc_paired_rows = ConcatPoolView(tc_paired_parts)
    q1_buckets: list[Sequence[Observation]] = list(
        q1_proc_train.group_views_by_key(
            lambda _i, d: (
                str(d.get("source") or ""),
                str((d.get("context") or {}).get("enzyme") or "none").lower(),
                1 if (d.get("value") is not None and float(d["value"]) >= 0.5) else 0,
            )
        )
    )

    def _apc_bucket_key(_i: int, d: dict[str, Any]) -> Any:
        c = (d.get("provenance") or {}).get(QUANT_CONTRAST_KEY) or {}
        ds = str(c.get("dataset_id") or d.get("source") or "")
        mhcs = d.get("mhc") or ()
        m_cls = str(mhcs[0].get("mhc_class") or "I").upper() if mhcs else "U"
        if apc_stratify_by_target:
            tgt = str(c.get("perturbation_target") or c.get("condition_id") or "default")
            return (m_cls, ds, tgt)
        return (m_cls, ds)

    if quant_apc_rows.has_column("perturbation_target"):
        _apc_cols = (
            ("mhc_class", "source", "perturbation_target")
            if apc_stratify_by_target
            else ("mhc_class", "source")
        )
        apc_buckets: Sequence[Sequence[Observation]] = list(
            quant_apc_rows.group_views_by_columns(_apc_cols)
        ) + list(mech_proc_rows.group_views_by_key(_apc_bucket_key))
    else:
        apc_buckets = list(quant_apc_rows.group_views_by_key(_apc_bucket_key)) + list(
            mech_proc_rows.group_views_by_key(_apc_bucket_key)
        )

    # Optional Wave 10 holistic multi-modality pools (lazy Arrow pools -> ~0.3 GB RAM!)
    w10_yeast_buckets: list[Sequence[Observation]] = []
    w10_yeast_val: list[Observation] = []
    w10_ms1_pos: Sequence[Observation] = ()
    w10_ms1_neg: Sequence[Observation] = ()
    w10_ms1_val: list[Observation] = []
    w10_nk_buckets: list[Sequence[Observation]] = []
    w10_nk_val: list[Observation] = []
    w10_qabund_buckets: list[Sequence[Observation]] = []
    w10_qabund_val: list[Observation] = []

    def _split_obs_parquet(
        key: str, max_tr: int | None = None, max_val: int | None = None
    ) -> tuple[ArrowObservationPool, list[Observation]]:
        return ArrowObservationPool.from_parquet_train_val(
            paths[key],
            min_peptide_len=5,
            max_train=max_tr,
            max_val=max_val,
            rng=rng,
            enrich_mhc_fn=_enrich_mhc_4d,
        )

    def _cap_val_obs(pool_v: ArrowObservationPool | None, cap_n: int | None) -> list[Observation]:
        if pool_v is None or len(pool_v) == 0:
            return []
        if cap_n is not None and len(pool_v) > cap_n:
            return list(pool_v.view(list(range(cap_n))))
        return list(pool_v)

    if use_hitlist_4table and hl_train is not None and hl_val is not None:
        w10_yv_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else None)
        y_tr = hl_train.streams.get("yeast_display_binding") or empty_arrow_pool(
            "yeast_display_binding"
        )
        w10_yeast_val = _cap_val_obs(hl_val.streams.get("yeast_display_binding"), w10_yv_cap)
        if len(y_tr) > 0:
            w10_yeast_buckets = (
                list(
                    y_tr.group_views_by_columns(("source", "run_group_id", "unit", "first_mhc_id"))
                )
                if all(
                    y_tr.has_column(c) for c in ("source", "run_group_id", "unit", "first_mhc_id")
                )
                else (
                    list(y_tr.group_views_by_columns(("source", "first_mhc_id", "qualifier")))
                    if y_tr.has_column("first_mhc_id")
                    else list(
                        y_tr.group_views_by_key(
                            lambda _i, d: (
                                str(d.get("source") or ""),
                                str((d.get("provenance") or {}).get("run_group_id") or ""),
                                str(d.get("unit") or ""),
                                str((d.get("mhc_ids") or [None])[0])
                                if "mhc_ids" in d
                                else (str((d.get("mhc") or [{}])[0].get("groove1", ""))[:16]),
                            )
                        )
                    )
                )
            )
        m_tr = hl_train.streams.get("ms1_detectability") or empty_arrow_pool("ms1_detectability")
        w10_ms1_val = _cap_val_obs(hl_val.streams.get("ms1_detectability"), 12_000)
        if len(m_tr) > 0:
            m_vals = m_tr.column_numpy("value", dtype=np.float64)
            m_fin = np.isfinite(m_vals)
            w10_ms1_pos = m_tr.filter_view(m_fin & (m_vals >= 0.5))
            w10_ms1_neg = m_tr.filter_view(m_fin & (m_vals < 0.5))
        nk_tr = hl_train.streams.get("nk_receptor_binding") or empty_arrow_pool(
            "nk_receptor_binding"
        )
        w10_nk_val = _cap_val_obs(hl_val.streams.get("nk_receptor_binding"), 12_000)
        if len(nk_tr) > 0:
            w10_nk_buckets = (
                list(nk_tr.group_views_by_columns(("source", "run_group_id", "endpoint")))
                if nk_tr.has_column("run_group_id")
                else list(nk_tr.group_views_by_columns(("source", "endpoint")))
            )
        # When Wave 11 run-grouped qMS buckets are active on Hitlist 4-table/v2, keep
        # w10_qabund_buckets empty so quantitative_ms_abundance is owned by ONE unified
        # run-grouped pool (no duplicate bucketing, RAM, or double-counted epoch projections).
        qa_tr = hl_train.streams.get("quantitative_ms_abundance") or empty_arrow_pool(
            "quantitative_ms_abundance"
        )
        if not use_wave11_shards:
            w10_qabund_val = _cap_val_obs(hl_val.streams.get("quantitative_ms_abundance"), 12_000)
            if len(qa_tr) > 0:
                w10_qabund_buckets = list(qa_tr.group_views_by_columns(("source", "endpoint")))
        print(
            f"[v6] Hitlist 4-table Wave 10 pools loaded: "
            f"yeast={len(y_tr):,}/{len(w10_yeast_val):,} ({len(w10_yeast_buckets)} strata) "
            f"ms1_pos/neg={len(w10_ms1_pos):,}/{len(w10_ms1_neg):,} (val={len(w10_ms1_val):,}) "
            f"nk={len(nk_tr):,}/{len(w10_nk_val):,} "
            f"qabund_w10={len(w10_qabund_buckets)}b/{len(w10_qabund_val):,} "
            f"(qms_total={len(qa_tr):,}, run_grouped_via_w11={bool(use_wave11_shards)})",
            flush=True,
        )
    elif use_wave10_shards:
        w10_y_cap = (
            35_000
            if very_tight_ram
            else (100_000 if tight_ram else (200_000 if not high_ram else None))
        )
        w10_yv_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else None)
        y_tr, w10_yeast_val = _split_obs_parquet("w10_yeast", max_tr=w10_y_cap, max_val=w10_yv_cap)
        w10_yeast_buckets = list(
            y_tr.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("mhc_ids") or [None])[0])
                    if "mhc_ids" in d
                    else (str((d.get("mhc") or [{}])[0].get("groove1", ""))[:16]),
                    str(d.get("qualifier") or ""),
                )
            )
        )
        m_tr, w10_ms1_val = _split_obs_parquet("w10_ms1")
        m_vals = m_tr.column_numpy("value", dtype=np.float64)
        m_fin = np.isfinite(m_vals)
        w10_ms1_pos = m_tr.filter_view(m_fin & (m_vals >= 0.5))
        w10_ms1_neg = m_tr.filter_view(m_fin & (m_vals < 0.5))
        nk_tr, w10_nk_val = _split_obs_parquet("w10_nk")
        w10_nk_buckets = list(nk_tr.group_views_by_columns(("source", "endpoint")))
        qa_tr, w10_qabund_val = _split_obs_parquet("w10_qabund")
        w10_qabund_buckets = list(qa_tr.group_views_by_columns(("source", "endpoint")))
        print(
            f"[v6] Wave 10 holistic pools loaded: "
            f"yeast={len(y_tr):,}/{len(w10_yeast_val):,} ({len(w10_yeast_buckets)} strata) "
            f"ms1_pos/neg={len(w10_ms1_pos):,}/{len(w10_ms1_neg):,} (val={len(w10_ms1_val):,}) "
            f"nk={len(nk_tr):,}/{len(w10_nk_val):,} "
            f"qabund={len(qa_tr):,}/{len(w10_qabund_val):,}",
            flush=True,
        )

    # Pre-split each Wave 11 run bucket into (full_view, obs_view, lod_view) -> 0 full-bucket scans!
    w11_run_buckets: list[tuple[ArrowPoolView, ArrowPoolView, ArrowPoolView]] = []
    w11_val_obs: list[Observation] = []
    w11_phys_buckets: list[ArrowPoolView] = []
    w11_rt_buckets: list[ArrowPoolView] = []
    w11_im_buckets: list[ArrowPoolView] = []
    w11_phys_val: list[Observation] = []
    w11_diadda_train: list[tuple[str, float]] = []
    w11_diadda_val: list[tuple[str, float]] = []
    if use_hitlist_4table and hl_train is not None and hl_val is not None:
        w11_va_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else 24_000)
        w11_tr = hl_train.streams.get("quantitative_ms_abundance") or empty_arrow_pool(
            "quantitative_ms_abundance"
        )
        w11_val_obs = _cap_val_obs(hl_val.streams.get("quantitative_ms_abundance"), w11_va_cap)
        if len(w11_tr) > 0:
            w11_quals = w11_tr.column_pylist("qualifier")
            w11_views = (
                w11_tr.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
                if w11_tr.has_column("run_group_id")
                else w11_tr.group_views_by_key(
                    lambda _i, d: (
                        str(d.get("source") or ""),
                        str(
                            (d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""
                        ),
                    ),
                    min_bucket_size=4,
                )
            )
            for rb in w11_views:
                r_idxs = rb._raw_indices
                obs_i = np.asarray(
                    [i for i in r_idxs.tolist() if w11_quals[i] == "="], dtype=np.int32
                )
                lod_i = np.asarray(
                    [i for i in r_idxs.tolist() if w11_quals[i] != "="], dtype=np.int32
                )
                w11_run_buckets.append(
                    (rb, ArrowPoolView(w11_tr, obs_i), ArrowPoolView(w11_tr, lod_i))
                )
        rt_pool = hl_train.streams.get("ms_retention_time")
        im_pool = hl_train.streams.get("ms_ion_mobility")
        if rt_pool is not None and len(rt_pool) > 0:
            w11_rt_buckets = (
                rt_pool.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
                if rt_pool.has_column("run_group_id")
                else rt_pool.group_views_by_key(
                    lambda _i, d: (
                        str(d.get("source") or ""),
                        str(
                            (d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""
                        ),
                    ),
                    min_bucket_size=4,
                )
            )
        if im_pool is not None and len(im_pool) > 0:
            w11_im_buckets = (
                im_pool.group_views_by_columns(("source", "run_group_id"), min_bucket_size=4)
                if im_pool.has_column("run_group_id")
                else im_pool.group_views_by_key(
                    lambda _i, d: (
                        str(d.get("source") or ""),
                        str(
                            (d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""
                        ),
                    ),
                    min_bucket_size=4,
                )
            )
        w11_phys_buckets = list(w11_rt_buckets) + list(w11_im_buckets)
        phys_v_cap = 4_000 if very_tight_ram else 24_000
        w11_phys_val = _cap_val_obs(hl_val.streams.get("ms_retention_time"), phys_v_cap) + (
            _cap_val_obs(hl_val.streams.get("ms_ion_mobility"), phys_v_cap)
        )
        w11_phys_val_src = "hitlist_native"
        if not w11_phys_val:
            try:
                _w11_fb_path = _fetch(
                    f"{eff_wave11_vol_dir}/wave11_ms_physics_observations.parquet",
                    None,
                )
                w11_phys_val = _load_wave11_phys_val_fallback(
                    _w11_fb_path,
                    max_val=phys_v_cap * 2,
                )
                if w11_phys_val:
                    w11_phys_val_src = "wave11_canonical_val_fallback"
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[v6] Note: Wave 11 RT/IM val fallback unavailable ({exc})",
                    flush=True,
                )
        w11_diadda_train = extract_dia_vs_dda_pairs_from_contrasts(
            hl_train.contrasts_table,
            split="train",
            protected=hl_protected,
            split_policy="presto_canonical_embargo",
        )
        hl_val_ctr = hl_val.contrasts_table if hl_val is not None else None
        # Fail fast if any validation DIA/DDA comparison references a training qMS row (#271)
        _w11_tr_store_tbl = getattr(getattr(w11_tr, "_row_store", None), "_table", None)
        if (
            _w11_tr_store_tbl is not None
            and "observation_id" in _w11_tr_store_tbl.schema.names
            and int(_w11_tr_store_tbl.num_rows) > 0
        ):
            _tr_obs_ids = _w11_tr_store_tbl["observation_id"].to_pylist()
            assert_no_cross_partition_contrast_leaks(
                _tr_obs_ids,
                hl_train.contrasts_table,
                contrast_split="validation",
                contrast_types=("dia_vs_dda",),
                split_policy="presto_canonical_embargo",
                protected=hl_protected,
            )
            if hl_val_ctr is not None:
                assert_no_cross_partition_contrast_leaks(
                    _tr_obs_ids,
                    hl_val_ctr,
                    contrast_split="validation",
                    contrast_types=("dia_vs_dda",),
                    split_policy="hitlist_native",
                )
        w11_diadda_val_src = "hitlist_native"
        w11_diadda_val = (
            extract_dia_vs_dda_pairs_from_contrasts(
                hl_val_ctr,
                split="validation",
                split_policy="hitlist_native",
                allow_test_split=False,
            )
            if hl_val_ctr is not None
            else []
        )
        if not w11_diadda_val:
            w11_diadda_val_src = "presto_canonical_embargo"
            w11_diadda_val = extract_dia_vs_dda_pairs_from_contrasts(
                hl_train.contrasts_table,
                split="validation",
                split_policy="presto_canonical_embargo",
            )
        # Release validation export & 4M-row contrasts table now that all extracts are built
        hl_val = None
        hl_train.contrasts_table = None
        gc.collect()
        print(
            f"[v6] Hitlist 4-table Wave 11 pools loaded: "
            f"run_obs={len(w11_tr):,}/{len(w11_val_obs):,} ({len(w11_run_buckets)} runs>=4) "
            f"rt_runs={len(w11_rt_buckets)} im_runs={len(w11_im_buckets)} "
            f"(phys_val={len(w11_phys_val):,} [{w11_phys_val_src}]) "
            f"paired_dia_vs_dda={len(w11_diadda_train):,}/{len(w11_diadda_val):,} "
            f"[{w11_diadda_val_src}]",
            flush=True,
        )
    elif use_wave11_shards:
        w11_tr_cap = (
            40_000
            if very_tight_ram
            else (120_000 if tight_ram else (250_000 if not high_ram else None))
        )
        w11_va_cap = 6_000 if very_tight_ram else (12_000 if tight_ram else 24_000)
        w11_tr, w11_val_obs = _split_obs_parquet("w11_obs", max_tr=w11_tr_cap, max_val=w11_va_cap)
        w11_quals = w11_tr.column_pylist("qualifier")
        for rb in w11_tr.group_views_by_key(
            lambda _i, d: (
                str(d.get("source") or ""),
                str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
            ),
            min_bucket_size=4,
        ):
            r_idxs = rb._raw_indices
            obs_i = np.asarray([i for i in r_idxs.tolist() if w11_quals[i] == "="], dtype=np.int32)
            lod_i = np.asarray([i for i in r_idxs.tolist() if w11_quals[i] != "="], dtype=np.int32)
            w11_run_buckets.append((rb, ArrowPoolView(w11_tr, obs_i), ArrowPoolView(w11_tr, lod_i)))
        try:
            paths["w11_phys"] = _fetch(
                f"{eff_wave11_vol_dir}/wave11_ms_physics_observations.parquet", None
            )
            wp_tr, w11_phys_val = _split_obs_parquet(
                "w11_phys",
                max_tr=(
                    None
                    if is_uncapped
                    else (30_000 if very_tight_ram else (60_000 if tight_ram else 120_000))
                ),
                max_val=8_000 if very_tight_ram else 48_000,
            )
            w11_phys_buckets = wp_tr.group_views_by_key(
                lambda _i, d: (
                    str(d.get("source") or ""),
                    str((d.get("provenance") or {}).get("run_group_id") or d.get("source") or ""),
                    str(d.get("endpoint") or ""),
                ),
                min_bucket_size=4,
            )
            w11_rt_buckets = [
                b
                for b in w11_phys_buckets
                if b.first_column_value("endpoint") == "ms_quantity:retention_time"
            ]
            w11_im_buckets = [
                b
                for b in w11_phys_buckets
                if b.first_column_value("endpoint") == "ms_quantity:ion_mobility"
            ]
        except Exception as exc:  # noqa: BLE001
            print(f"[v6] Note: Wave 11 MS physics shard optional/unavailable ({exc})", flush=True)
        dd_tbl = pq.read_table(paths["w11_diadda"], columns=["peptide", "delta_centered", "split"])
        dd_by_tr: dict[str, list[float]] = {}
        dd_by_va: dict[str, list[float]] = {}
        for pep_d, del_d, sp_d in zip(
            dd_tbl.column("peptide").to_pylist(),
            dd_tbl.column("delta_centered").to_pylist(),
            dd_tbl.column("split").to_pylist(),
            strict=True,
        ):
            if pep_d is None or del_d is None or not math.isfinite(float(del_d)):
                continue
            if sp_d == "train":
                dd_by_tr.setdefault(str(pep_d), []).append(float(del_d))
            elif sp_d == "validation":
                dd_by_va.setdefault(str(pep_d), []).append(float(del_d))
        w11_diadda_train = [(p, float(np.median(vs))) for p, vs in sorted(dd_by_tr.items()) if vs]
        w11_diadda_val = [(p, float(np.median(vs))) for p, vs in sorted(dd_by_va.items()) if vs]
        print(
            f"[v6] Wave 11 DIA/DDA pools loaded: "
            f"run_obs={len(w11_tr):,}/{len(w11_val_obs):,} ({len(w11_run_buckets)} runs>=4) "
            f"ms_phys_runs={len(w11_phys_buckets)} (val={len(w11_phys_val):,}) "
            f"paired_dia_vs_dda={len(w11_diadda_train):,}/{len(w11_diadda_val):,}",
            flush=True,
        )

    from presto.training.indirect_ms_intensity import IndirectMSIntensityConfig

    indirect_ms_cfg = IndirectMSIntensityConfig(
        offset_tobit_weight=float(indirect_ms_offset_tobit_weight),
        bulk_same_protein_weight=float(indirect_ms_bulk_same_protein_weight),
        mhc_same_protein_weight=float(indirect_ms_mhc_same_protein_weight),
        within_sample_rank_weight=float(indirect_ms_rank_weight),
        within_sample_huber_weight=float(indirect_ms_huber_weight),
        rank_gauss_weight=float(indirect_ms_rank_gauss_weight),
        double_diff_weight=float(indirect_ms_double_diff_weight),
        asymmetric_lod_weight=float(indirect_ms_asymmetric_lod_weight),
    )
    if hl_staged_dir is not None and hl_v2_shared_ctx is None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2SharedContext,
            is_hitlist_v2_release_dir,
        )

        if is_hitlist_v2_release_dir(hl_staged_dir):
            hl_v2_shared_ctx = HitlistV2SharedContext.open(hl_staged_dir)

    indirect_ms_sampler: Any | None = None
    if indirect_ms_cfg.any_enabled and hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )
        from presto.data.ms_intensity_pairs import IndirectMSIntensitySampler

        if is_hitlist_v2_release_dir(hl_staged_dir):
            _ims_pol = HitlistV2LoadPolicy(
                splits=("train",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=("gallus", "canis"),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
            )
            indirect_ms_sampler = IndirectMSIntensitySampler.from_hitlist_v2_release(
                hl_staged_dir,
                policy=_ims_pol,
                protected=hl_protected,
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Indirect MS intensity sampler (#243) active: "
                f"{indirect_ms_sampler.summary()}",
                flush=True,
            )

    from presto.training.indirect_assay_objectives import IndirectAssayObjectivesConfig

    indirect_assay_cfg = IndirectAssayObjectivesConfig(
        processing_same_substrate_weight=float(indirect_proc_same_substrate_weight),
        processing_rank_weight=float(indirect_proc_rank_weight),
        processing_rank_gauss_weight=float(indirect_proc_rank_gauss_weight),
        processing_double_diff_weight=float(indirect_proc_double_diff_weight),
        yeast_offset_weight=float(indirect_yeast_offset_weight),
        yeast_rank_weight=float(indirect_yeast_rank_weight),
        yeast_rank_gauss_weight=float(indirect_yeast_rank_gauss_weight),
        yeast_double_diff_weight=float(indirect_yeast_double_diff_weight),
        nk_rank_weight=float(indirect_nk_rank_weight),
        nk_rank_gauss_weight=float(indirect_nk_rank_gauss_weight),
        nk_double_diff_weight=float(indirect_nk_double_diff_weight),
    )
    indirect_assay_sampler: Any | None = None
    _v2_indirect_holdout_mods: tuple[str, ...] = (
        "antigen_processing",
        "yeast_display_binding",
        "nk_receptor_binding",
    )
    if indirect_assay_cfg.any_enabled and hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )
        from presto.data.indirect_assay_pairs import IndirectAssaySampler

        if is_hitlist_v2_release_dir(hl_staged_dir):
            _ias_pol = HitlistV2LoadPolicy(
                splits=("train",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=("gallus", "canis"),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                il_holdout_modalities=_v2_indirect_holdout_mods,
            )
            indirect_assay_sampler = IndirectAssaySampler.from_hitlist_v2_release(
                hl_staged_dir,
                policy=_ias_pol,
                protected=hl_protected,
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Indirect assay sampler (#278: proc/yeast/NK) active: "
                f"{indirect_assay_sampler.summary()}",
                flush=True,
            )

    # Always build held-out #243 & #278 validation bundles on Hitlist v2 releases (even on
    # Anchor I0 where all #243/#278 weights are 0.0) so every arm logs identical val metrics!
    indirect_ms_val_bundle: Any | None = None
    indirect_assay_val_bundle: Any | None = None
    if hl_staged_dir is not None:
        from presto.data.hitlist_v2_loader import (
            HitlistV2LoadPolicy,
            is_hitlist_v2_release_dir,
        )

        if is_hitlist_v2_release_dir(hl_staged_dir):
            from presto.training.indirect_assay_objectives import build_indirect_assay_val_bundle
            from presto.training.indirect_ms_intensity import build_indirect_ms_val_bundle

            _ims_val_pol = HitlistV2LoadPolicy(
                splits=("validation",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=(),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                load_bulk_ms=False,
                load_contrasts=True,
            )
            indirect_ms_val_bundle = build_indirect_ms_val_bundle(
                hl_staged_dir,
                policy=_ims_val_pol,
                seed=int(seed),
                shared_ctx=hl_v2_shared_ctx,
            )
            _ias_val_pol = HitlistV2LoadPolicy(
                splits=("validation",),
                allow_test_split=False,
                max_reference_year=(
                    int(max_reference_year) if int(max_reference_year) > 0 else None
                ),
                include_unknown_reference_year=bool(include_unknown_reference_year),
                exclude_mhc_species=(),
                exclude_predicted_restriction=bool(exclude_predicted_restriction),
                il_holdout_modalities=_v2_indirect_holdout_mods,
            )
            indirect_assay_val_bundle = build_indirect_assay_val_bundle(
                hl_staged_dir,
                policy=_ias_val_pol,
                seed=int(seed),
                shared_ctx=hl_v2_shared_ctx,
            )
            print(
                f"[v6] Held-out #243/#278 val bundles ready: "
                f"ms={indirect_ms_val_bundle.summary()} "
                f"assays={indirect_assay_val_bundle.summary()}",
                flush=True,
            )
    if hl_v2_shared_ctx is not None:
        hl_v2_shared_ctx.close()
        hl_v2_shared_ctx = None
        gc.collect()
    e2_lens = elut_ii.column_numpy("peptide_len")
    e2_nals = elut_ii.column_numpy("n_alleles")
    elut_ii_short = elut_ii.filter_view(e2_lens <= 14)
    elut_ii_long = elut_ii.filter_view(e2_lens >= 15)
    elut_ii_mono = elut_ii.filter_view(e2_nals == 1)
    elut_ii_mono_short = elut_ii.filter_view((e2_nals == 1) & (e2_lens <= 14))
    elut_ii_mono_long = elut_ii.filter_view((e2_nals == 1) & (e2_lens >= 15))
    assert_complete_partition(
        "class2_elution_ms",
        len(elut_ii),
        {"length_le_14": len(elut_ii_short), "length_ge_15": len(elut_ii_long)},
    )
    assert_complete_partition(
        "class2_elution_ms_mono",
        len(elut_ii_mono),
        {"length_le_14": len(elut_ii_mono_short), "length_ge_15": len(elut_ii_mono_long)},
    )
    bulk_buckets: list[Sequence[Observation]] = list(
        bulk_rows.group_views_by_columns(["digestion_enzyme"])
        if bulk_rows.has_column("digestion_enzyme")
        else bulk_rows.group_views_by_key(
            lambda _i, d: str((d.get("context") or {}).get("enzyme") or "none").lower()
        )
    )
    # Unified StratifiedCyclicPool registry across aux, physics, and untyped streams (#227)
    _cyc = bool(cyclic_epoch_sampling)
    untyped_elut_pool: StratifiedCyclicPool[Observation] | None = (
        StratifiedCyclicPool(
            elut_untyped.group_views_by_columns(["study_id"])
            if elut_untyped.has_column("study_id")
            else elut_untyped.group_views_by_key(
                lambda _i, d: str(
                    (d.get("provenance") or {}).get("study_id") or d.get("source") or "unknown"
                )
            ),
            stream_name="untyped_elution_ms",
            stratum_temperature=float(primary_stratify_power),
            cyclic_without_replacement=_cyc,
            seed=int(seed) + 501,
        )
        if elut_untyped is not None and len(elut_untyped) > 0
        else None
    )
    stab_pool = StratifiedCyclicPool(
        stab_buckets,
        stream_name="peptide_mhc_stability",
        stratum_temperature=0.75,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 502,
    )
    tc_i_pool = StratifiedCyclicPool(
        tc_i_buckets,
        stream_name="class1_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 503,
    )
    tc_ii_pool = StratifiedCyclicPool(
        tc_ii_buckets,
        stream_name="class2_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 504,
    )
    tc_i_pop_pool = StratifiedCyclicPool(
        tc_i_pop_buckets,
        stream_name="class1_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 505,
    )
    tc_ii_pop_pool = StratifiedCyclicPool(
        tc_ii_pop_buckets,
        stream_name="class2_tcell_response",
        stratum_temperature=0.70,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 506,
    )
    tc_paired_pool = StratifiedCyclicPool.from_flat(
        tc_paired_rows,
        stream_name="paired_tcr_recognition",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 507,
    )
    q1_proc_pool = StratifiedCyclicPool(
        q1_buckets,
        stream_name="antigen_processing_cleavage",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 508,
    )
    bulk_pool = StratifiedCyclicPool(
        bulk_buckets if bulk_buckets else ([bulk_rows] if len(bulk_rows) > 0 else []),
        stream_name="bulk_proteomics_digests",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 509,
    )
    mapp_buckets: list[Sequence[Observation]] = (
        list(mapp_rows.group_views_by_columns(["source"]))
        if (len(mapp_rows) > 0 and mapp_rows.has_column("source"))
        else ([mapp_rows] if len(mapp_rows) > 0 else [])
    )
    mapp_pool: StratifiedCyclicPool[Observation] | None = (
        StratifiedCyclicPool(
            mapp_buckets,
            stream_name="mapp_proteasome_ms",
            stratum_temperature=0.50,
            cyclic_without_replacement=_cyc,
            seed=int(seed) + 518,
        )
        if mapp_buckets
        else None
    )
    apc_pool = StratifiedCyclicPool(
        apc_buckets,
        stream_name="apc_perturbation_contrasts",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 510,
    )
    yeast_pool = StratifiedCyclicPool(
        w10_yeast_buckets,
        stream_name="yeast_display_binding",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 511,
    )
    nk_pool = StratifiedCyclicPool(
        w10_nk_buckets,
        stream_name="nk_receptor_binding",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 512,
    )
    qabund_pool = StratifiedCyclicPool(
        w10_qabund_buckets,
        stream_name="quantitative_ms_abundance",
        stratum_temperature=0.50,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 513,
    )
    w11_rt_pool = StratifiedCyclicPool(
        w11_rt_buckets,
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 514,
    )
    w11_im_pool = StratifiedCyclicPool(
        w11_im_buckets,
        stream_name="ms_ion_mobility",
        stratum_temperature=0.50,
        examples_per_stratum_block=16,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 515,
    )
    w11_phys_all_pool = StratifiedCyclicPool(
        w11_phys_buckets,
        stream_name="ms_retention_time",
        stratum_temperature=0.50,
        examples_per_stratum_block=12,
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 516,
    )
    w11_diadda_pool = StratifiedCyclicPool.from_flat(
        w11_diadda_train,
        stream_name="paired_dia_vs_dda_ms",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 517,
    )
    w11_run_deck_pool = StratifiedCyclicPool.from_flat(
        w11_run_buckets,
        stream_name="quantitative_ms_abundance",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 518,
    )
    crystal_rows: list[Observation] = []
    if use_crystal_registers:
        if hl_staged_dir is not None and (hl_staged_dir / "structural_registers.parquet").is_file():
            from presto.data.hitlist_v2_loader import load_hitlist_v2_structural_registers
            from presto.data.modular import Context

            v16_tr_regs = load_hitlist_v2_structural_registers(
                hl_staged_dir,
                splits=("train",),
                allow_test_split=False,
                shared_ctx=hl_v2_shared_ctx,
            )
            for rec in v16_tr_regs:
                core_s = rec.core_9mer or rec.binding_span
                if not core_s or len(core_s) < 5:
                    continue
                crystal_rows.append(
                    Observation(
                        observation_id=f"v16_sreg:{rec.register_id}:{rec.pdb_id}",
                        endpoint="qualitative_binding",
                        source="hitlist_v16_structural_registers",
                        peptide=rec.peptide,
                        mhc=(_enrich_mhc_4d(rec.mhc),),
                        value=1.0,
                        unit="binary",
                        split="train",
                        context=Context(delivery="peptide"),
                        provenance={
                            "crystal_register": {
                                "core_start": int(rec.core_start),
                                "core_9mer": rec.core_9mer,
                                "core": core_s,
                                "pdb_id": rec.pdb_id,
                            }
                        },
                    )
                )
            print(
                f"[v6] Loaded {len(crystal_rows)} leak-free TRAIN PDB crystal registers from "
                f"{hl_staged_dir / 'structural_registers.parquet'} (val/test strictly held out)",
                flush=True,
            )
        else:
            crys_rel_uni = f"{eff_corpus_vol_dir}/crystal-registers-v41.jsonl.gz"
            crys_rel = (
                "2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh"
                "/prepared/crystal-registers-v41.jsonl.gz"
            )
            crys_candidates = [
                mounted_vol / crys_rel_uni,
                mounted_vol / crys_rel,
                Path("artifacts/2026-12-13_wave10-holistic-hitlist/crystal-registers-v41.jsonl.gz"),
            ]
            if local_root is not None:
                crys_candidates.insert(0, local_root / "crystal-registers-v41.jsonl.gz")
            cp_found = next((p for p in crys_candidates if p.is_file()), None)
            if cp_found is None:
                for rel_try in (crys_rel_uni, crys_rel):
                    try:
                        cp_found = _fetch(rel_try)
                        if cp_found.is_file():
                            break
                    except Exception as exc:
                        print(
                            f"[v6] Warning: could not fetch crystal registers {rel_try} ({exc})",
                            flush=True,
                        )
            if cp_found is not None and cp_found.is_file():
                crystal_rows = [
                    replace(r, mhc=tuple(_enrich_mhc_4d(m) for m in r.mhc)) if r.mhc else r
                    for r in load_crystal_register_observations(cp_found)
                ]
                print(
                    f"[v6] Loaded {len(crystal_rows)} PDB crystal registers from {cp_found}",
                    flush=True,
                )

    hl_train_cache_tag = (
        str((hl_train.normalization_receipt or {}).get("disk_cache_key") or "")
        if (use_hitlist_4table and hl_train is not None)
        else ""
    )
    nested_sampler: ArrowNestedSetSampler | None = None
    if float(nested_consistency_weight) > 0.0:
        t_ns = time.monotonic()
        if hl_train_cache_tag and pool_cache_dir is not None:
            ns_key = f"nested_{hl_train_cache_tag}_n{len(elut_ii)}"
            ns_arrs, ns_hit = load_or_build_npz_index_cache(
                pool_cache_dir,
                ns_key,
                lambda: {
                    f"b{i}": arr
                    for i, arr in enumerate(
                        build_nested_set_sister_sampler(
                            elut_ii,
                            power=0.5,
                            cyclic=bool(cyclic_epoch_sampling),
                            seed=int(seed) + 601,
                        )._buckets
                    )
                },
            )
            ordered_b = [ns_arrs[f"b{i}"] for i in range(len(ns_arrs))]
            nested_sampler = ArrowNestedSetSampler(
                elut_ii,
                ordered_b,
                power=0.5,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 601,
            )
            ns_src = "cache" if ns_hit else "built"
        else:
            nested_sampler = build_nested_set_sister_sampler(
                elut_ii, power=0.5, cyclic=bool(cyclic_epoch_sampling), seed=int(seed) + 601
            )
            ns_src = "built"
        print(
            f"[v6] Loaded Class II nested-set sister sampler ({ns_src}) in "
            f"{time.monotonic() - t_ns:.1f}s: {len(nested_sampler):,} exact-substring "
            f"pairs across {nested_sampler.num_alleles} monoallelic alleles",
            flush=True,
        )

    qad_sampler_i: ArrowQuantAlleleDiffSampler | None = None
    qad_sampler_ii: ArrowQuantAlleleDiffSampler | None = None
    if float(quant_allele_diff_weight) > 0.0:
        t_qad = time.monotonic()
        qad_srcs: list[str] = []
        if int(quant_allele_diff_pairs_i) > 0:
            if hl_train_cache_tag and pool_cache_dir is not None:
                q1_key = f"qad_i_{hl_train_cache_tag}_n{len(bind_i)}"

                def _mk_q1() -> dict[str, np.ndarray]:
                    s1 = build_quant_allele_diff_sampler(
                        bind_i,
                        quant_endpoints=_aff_q_method_matched_eps,
                        cyclic=bool(cyclic_epoch_sampling),
                        seed=int(seed) + 602,
                    )
                    return {"hard": s1._hard, "general": s1._general}

                q1_arrs, q1_hit = load_or_build_npz_index_cache(pool_cache_dir, q1_key, _mk_q1)
                qad_sampler_i = ArrowQuantAlleleDiffSampler(
                    bind_i,
                    q1_arrs["hard"],
                    q1_arrs["general"],
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 602,
                )
                qad_srcs.append("I:cache" if q1_hit else "I:built")
            else:
                qad_sampler_i = build_quant_allele_diff_sampler(
                    bind_i,
                    quant_endpoints=_aff_q_method_matched_eps,
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 602,
                )
                qad_srcs.append("I:built")
        if int(quant_allele_diff_pairs_ii) > 0:
            if hl_train_cache_tag and pool_cache_dir is not None:
                q2_key = f"qad_ii_{hl_train_cache_tag}_n{len(bind_ii)}"

                def _mk_q2() -> dict[str, np.ndarray]:
                    s2 = build_quant_allele_diff_sampler(
                        bind_ii,
                        quant_endpoints=_aff_q_method_matched_eps,
                        cyclic=bool(cyclic_epoch_sampling),
                        seed=int(seed) + 603,
                    )
                    return {"hard": s2._hard, "general": s2._general}

                q2_arrs, q2_hit = load_or_build_npz_index_cache(pool_cache_dir, q2_key, _mk_q2)
                qad_sampler_ii = ArrowQuantAlleleDiffSampler(
                    bind_ii,
                    q2_arrs["hard"],
                    q2_arrs["general"],
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 603,
                )
                qad_srcs.append("II:cache" if q2_hit else "II:built")
            else:
                qad_sampler_ii = build_quant_allele_diff_sampler(
                    bind_ii,
                    quant_endpoints=_aff_q_method_matched_eps,
                    cyclic=bool(cyclic_epoch_sampling),
                    seed=int(seed) + 603,
                )
                qad_srcs.append("II:built")
        print(
            f"[v6] Loaded quant AlleleDiff samplers ({','.join(qad_srcs)}) in "
            f"{time.monotonic() - t_qad:.1f}s: "
            f"ClsI={qad_sampler_i.counts if qad_sampler_i is not None else 'off'} "
            f"ClsII={qad_sampler_ii.counts if qad_sampler_ii is not None else 'off'}",
            flush=True,
        )
    if (
        pool_cache_dir is not None
        and use_hitlist_4table
        and (
            bool(locals().get("pool_cache_written", False))
            or bool(locals().get("ns_src", "") == "built")
            or any("built" in s for s in locals().get("qad_srcs", ()))
        )
    ):
        _sync_cache_dir(pool_cache_dir)

    teacher_pool: TeacherDistillPool | None = None
    eff_teacher_names = tuple(
        t.strip() for t in str(teacher_names_csv or "").split(",") if t.strip()
    )
    if float(teacher_distill_weight) > 0.0 and str(teacher_distill_shard or "").strip():
        t_td = time.monotonic()
        td_arg = str(teacher_distill_shard).strip()
        td_path = Path(td_arg)
        if not td_path.is_file():
            td_cands = [mounted_vol / td_arg, mounted_vol / f"{eff_corpus_vol_dir}/{td_arg}"]
            if local_root is not None:
                td_cands.insert(0, local_root / td_arg)
            td_found = next((p for p in td_cands if p.is_file()), None)
            td_path = td_found if td_found is not None else _fetch(td_arg)
        teacher_pool = TeacherDistillPool.from_parquet(
            td_path,
            teachers=eff_teacher_names or None,
            mhc_enricher=_enrich_mhc_4d,
            power=0.65,
        )
        print(
            f"[v6] Loaded embargoed train-only teacher distillation pool in "
            f"{time.monotonic() - t_td:.1f}s from {td_path}: "
            f"{len(teacher_pool):,} records across {teacher_pool.num_buckets} "
            f"(teacher, allele) buckets (meta={teacher_pool.metadata.get('license_tiers')})",
            flush=True,
        )
    print(
        f"[v6] Loaded pools in {time.monotonic() - t_load:.1f}s (sys_ram={sys_ram_gb:.1f}GB): "
        f"elut_I={len(elut_i):,} elut_II={len(elut_ii):,} "
        f"affQ_I={len(aff_quant_i):,} affQual_I={len(aff_qual_i):,} "
        f"affQ_II={len(aff_quant_ii):,} affQual_II={len(aff_qual_ii):,} "
        f"stab_clean={len(stab_rows):,} ({len(stab_buckets)} strata, "
        f"quarantined_1014192_194={n_stab_quarantined:,}) "
        f"tc_I={len(tcell_i):,} ({len(tc_i_buckets)} fams) "
        f"tc_II={len(tcell_ii):,} ({len(tc_ii_buckets)} fams) "
        f"bulk={len(bulk_rows):,} "
        f"apc_contrasts={len(apc_contrast_pool):,}/{len(apc_contrast_val):,} "
        f"({len(apc_buckets)} studies) "
        f"q1_proc={len(q1_proc_train):,}/{len(q1_proc_val):,} xsp_val={len(xsp_val_rows):,}",
        flush=True,
    )

    aff_qi_div: SqrtStratifiedSampler | None = None
    aff_li_div: SqrtStratifiedSampler | None = None
    aff_qii_div: SqrtStratifiedSampler | None = None
    aff_lii_div: SqrtStratifiedSampler | None = None
    elut_i_mono_div: SqrtStratifiedSampler | None = None
    elut_i_multi_div: SqrtStratifiedSampler | None = None
    elut_ii_div: dict[str, SqrtStratifiedSampler] | None = None
    if bool(stratified_primary_sampling):
        t_div = time.monotonic()
        p_pow = float(primary_stratify_power)
        c1q_pow = (
            float(class1_quant_stratify_power)
            if float(class1_quant_stratify_power) > 0.0
            else p_pow
        )
        strat_mode_norm = str(primary_stratify_mode or "exogenous").strip().lower()
        exo_only = strat_mode_norm == "exogenous"
        aff_qi_div, aff_li_div = build_binding_diversity_samplers(
            bind_i,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            quant_power=c1q_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 101,
        )
        if aff_li_div.num_buckets == 0 and supp_bind_i is not None:
            _, aff_li_div = build_binding_diversity_samplers(
                supp_bind_i,
                quant_endpoints=_aff_q_eps,
                power=p_pow,
                exogenous_only=exo_only,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 101,
            )
        aff_qii_div, aff_lii_div = build_binding_diversity_samplers(
            bind_ii,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 202,
        )
        if aff_lii_div.num_buckets == 0 and supp_bind_ii is not None:
            _, aff_lii_div = build_binding_diversity_samplers(
                supp_bind_ii,
                quant_endpoints=_aff_q_eps,
                power=p_pow,
                exogenous_only=exo_only,
                cyclic=bool(cyclic_epoch_sampling),
                seed=int(seed) + 202,
            )
        elut_i_mono_div, elut_i_multi_div = build_elut_i_diversity_samplers(
            elut_i,
            power=p_pow,
            exogenous_only=exo_only,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 303,
        )
        elut_ii_div = build_elut_ii_diversity_samplers(
            elut_ii, power=p_pow, cyclic=bool(cyclic_epoch_sampling), seed=int(seed) + 404
        )
        print(
            f"[v6] Built zero-RAM primary diversity samplers in {time.monotonic() - t_div:.1f}s "
            f"(mode={strat_mode_norm}, power={p_pow:.2f}, e1_mono={float(elut_i_mono_frac):.2f}): "
            f"affQ_I={aff_qi_div.num_buckets}b affQual_I={aff_li_div.num_buckets}b "
            f"affQ_II={aff_qii_div.num_buckets}b affQual_II={aff_lii_div.num_buckets}b "
            f"elut_I={elut_i_mono_div.num_buckets}m/{elut_i_multi_div.num_buckets}p "
            f"elut_II={elut_ii_div['mono_any'].num_buckets}m/{elut_ii_div['all_any'].num_buckets}all",
            flush=True,
        )
    elif int(aff_qii_block_size) > 1:
        t_div = time.monotonic()
        p_pow = float(primary_stratify_power)
        aff_qii_div, _ = build_binding_diversity_samplers(
            bind_ii,
            quant_endpoints=_aff_q_eps,
            power=p_pow,
            exogenous_only=True,
            cyclic=bool(cyclic_epoch_sampling),
            seed=int(seed) + 202,
        )
        print(
            f"[v6] Built exogenous Class II IC50 allele-block sampler in "
            f"{time.monotonic() - t_div:.1f}s (power={p_pow:.2f}, "
            f"block_size={int(aff_qii_block_size)}, buckets={aff_qii_div.num_buckets})",
            flush=True,
        )

    xsp_cohort_meta: dict[str, dict[str, Any]] = {}
    for xr in xsp_val_rows:
        xp = xr.provenance or {}
        cname = str(xp.get("cohort") or xr.source)
        if cname not in xsp_cohort_meta:
            xsp_cohort_meta[cname] = {
                "species": xp.get("species"),
                "decoy_proteome_id": xp.get("decoy_proteome_id"),
                "holdout_type": xp.get("holdout_type") or "unseen_peptide",
                "train_mhc_groove_overlap_rows": xp.get("train_mhc_groove_overlap_rows"),
            }

    corpus_manifest = {
        "run_id": run_id,
        "ppv_mhc_sha256": ppv_mhc_sha256,
        "biology_sequence_catalog": biology_catalog_receipt,
        "corpus_mode": CORPUS_MODE,
        "exact_microbatch_parity": True,
        "stability_quarantine_enabled": True,
        "stability_clean_rows": len(stab_rows),
        "stability_quarantined_1014192_194": n_stab_quarantined,
        "stability_merge_receipt": stab_merge_receipt,
        "staged_pools": pool_stats,
        "wave9_adapters_status": {
            "quantitative_apc_contrasts_v2": (
                f"staged_and_supervised ({len(quant_apc_rows):,} rows)"
            ),
            "mechanistic_processing_v1": f"staged_and_supervised ({len(mech_proc_rows):,} rows)",
            "bulk_proteomics_4enzyme_v1": f"staged_and_supervised ({len(bulk_rows):,} rows)",
            "wave9b_q1_direct_cleavage_v1": (
                f"staged_and_supervised (train={len(q1_proc_train):,}, val={len(q1_proc_val):,})"
            ),
            "wave9b_cross_species_val": (
                f"evaluated ({paths['xsp_val'].name}, {len(xsp_val_rows):,} rows)"
            ),
            "proteometools_ms1": "pending_upstream_staging",
        },
        "holdout_coverage": {
            "part_b_proteome_decoy_ppv": "evaluated (Pres + Pure-Physics + MS_Obs + per-allele)",
            "affinity_validation_isolated": "evaluated",
            "purified_half_life_clean74": "evaluated",
            "tcell_validation_isolated": "evaluated (4 distinct assay-family heads)",
            "mechanistic_ko_and_cys_audit": "evaluated",
            "out_of_protein_holdout": "evaluated (Q1 direct proteasome/TAP cleavage)",
            "cross_species_holdout": xsp_cohort_meta,
            "out_of_lab_holdout": "not_implemented",
        },
    }

    crystal_pool = StratifiedCyclicPool.from_flat(
        crystal_rows,
        stream_name="pdb_crystal_registers",
        cyclic_without_replacement=_cyc,
        seed=int(seed) + 519,
    )
    parsed_stage_fracs_list = [float(x.strip()) for x in str(stage_fracs).split(",") if x.strip()]
    if len(parsed_stage_fracs_list) != 5:
        raise ValueError(f"stage_fracs must have 5 comma-separated floats, got: {stage_fracs!r}")
    parsed_stage_fracs: tuple[float, float, float, float, float] = (
        parsed_stage_fracs_list[0],
        parsed_stage_fracs_list[1],
        parsed_stage_fracs_list[2],
        parsed_stage_fracs_list[3],
        parsed_stage_fracs_list[4],
    )
    batch_recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=bool(protected_core_famo),
        boost_class2_affinity=bool(boost_cls2_ba),
        include_untyped_elution_ms=bool(untyped_elut_pool is not None),
        include_wave10=bool(use_wave10_shards),
        include_wave11=bool(use_wave11_shards),
        stratum_temperature=float(primary_stratify_power),
        class2_affinity_block_size=max(1, int(aff_qii_block_size) or 4),
    )
    _pool_sizes_for_proj: dict[str, int] = {
        "class1_elution_ms": len(elut_i),
        "class2_elution_ms": len(elut_ii),
        "untyped_elution_ms": len(untyped_elut_pool) if untyped_elut_pool is not None else 0,
        "class1_quantitative_affinity": len(aff_quant_i),
        "class1_qualitative_binding": len(aff_qual_i),
        "class2_quantitative_affinity": len(aff_quant_ii),
        "class2_qualitative_binding": len(aff_qual_ii),
        "peptide_mhc_stability": len(stab_pool),
        "class1_tcell_response": len(tc_i_pool),
        "class2_tcell_response": len(tc_ii_pool),
        "paired_tcr_recognition": len(tc_paired_pool),
        "antigen_processing_cleavage": len(q1_proc_pool),
        "bulk_proteomics_digests": len(bulk_pool),
        "apc_perturbation_contrasts": len(apc_pool),
        "yeast_display_binding": len(yeast_pool),
        "nk_receptor_binding": len(nk_pool),
        "quantitative_ms_abundance": len(qabund_pool)
        + sum(len(rb) for rb, _, _ in w11_run_buckets),
        "ms_retention_time": len(w11_rt_pool),
        "ms_ion_mobility": len(w11_im_pool),
        "paired_dia_vs_dda_ms": len(w11_diadda_pool),
        "class2_nested_set_pairs": len(nested_sampler) if nested_sampler is not None else 0,
        "cross_allele_affinity_pairs": (
            (len(qad_sampler_i) if qad_sampler_i is not None else 0)
            + (len(qad_sampler_ii) if qad_sampler_ii is not None else 0)
        ),
        "pdb_crystal_registers": len(crystal_pool),
    }
    _suppress_raw_yeast = bool(
        dedup_indirect_raw_streams
        and indirect_assay_sampler is not None
        and (
            float(indirect_yeast_offset_weight) > 0.0
            or float(indirect_yeast_rank_weight) > 0.0
            or float(indirect_yeast_rank_gauss_weight) > 0.0
            or float(indirect_yeast_double_diff_weight) > 0.0
        )
    )
    _suppress_raw_nk = bool(
        dedup_indirect_raw_streams
        and indirect_assay_sampler is not None
        and (
            float(indirect_nk_rank_weight) > 0.0
            or float(indirect_nk_rank_gauss_weight) > 0.0
            or float(indirect_nk_double_diff_weight) > 0.0
        )
    )
    _suppress_raw_qms = bool(
        dedup_indirect_raw_streams
        and indirect_ms_sampler is not None
        and (
            float(indirect_ms_offset_tobit_weight) > 0.0
            or float(indirect_ms_mhc_same_protein_weight) > 0.0
            or float(indirect_ms_rank_weight) > 0.0
            or float(indirect_ms_huber_weight) > 0.0
            or float(indirect_ms_rank_gauss_weight) > 0.0
            or float(indirect_ms_double_diff_weight) > 0.0
            or float(indirect_ms_asymmetric_lod_weight) > 0.0
        )
    )
    step_allocator = RunnerBatchAllocator(
        batch_recipe,
        _pool_sizes_for_proj,
        RunnerBatchAllocationConfig(
            batch_size=int(batch_size),
            total_steps=int(steps),
            use_multipass_recipe=bool(use_multipass_recipe),
            protected_core_famo=bool(protected_core_famo),
            boost_cls2_ba=bool(boost_cls2_ba),
            is_v8=bool(is_v8),
            use_untyped_elution_ms=bool(untyped_elut_pool is not None),
            use_wave10_shards=bool(use_wave10_shards),
            use_wave11_shards=bool(use_wave11_shards),
            balanced_wave11_phys=bool(balanced_wave11_phys),
            scale_aux_with_batch_size=bool(scale_aux_with_batch_size),
            progressive_curriculum=bool(progressive_curriculum),
            stage_fracs=parsed_stage_fracs,
            stage1b_mhc_weight=float(stage1b_mhc_weight),
            apc_batch_size=int(apc_batch_size),
            tcr_paired_batch_size=int(tcr_paired_batch_size),
            nested_consistency_weight=float(nested_consistency_weight),
            nested_batch_pairs=int(nested_batch_pairs),
            quant_allele_diff_weight=float(quant_allele_diff_weight),
            quant_allele_diff_pairs_i=int(quant_allele_diff_pairs_i),
            quant_allele_diff_pairs_ii=int(quant_allele_diff_pairs_ii),
            enzyme_contrast_weight=float(enzyme_contrast_weight),
            q1_num_buckets=len(q1_buckets),
            qabund_w10_rows=len(qabund_pool),
            w11_run_count=len(w11_run_deck_pool),
            w11_run_row_lengths=tuple(len(rb) for rb, _, _ in w11_run_buckets),
            w11_phys_all_rows=len(w11_phys_all_pool),
            w11_phys_bucket_count=len(w11_phys_buckets),
            qad_i_rows=len(qad_sampler_i) if qad_sampler_i is not None else 0,
            qad_ii_rows=len(qad_sampler_ii) if qad_sampler_ii is not None else 0,
            suppress_raw_yeast=_suppress_raw_yeast,
            suppress_raw_nk=_suppress_raw_nk,
            suppress_raw_qms=_suppress_raw_qms,
            aux_every_k_steps=int(aux_every_k_steps),
        ),
        exact_ligand_batch_size=exact_ligand_batch_size,
    )
    projected_epochs = step_allocator.project_epoch_coverage()
    print(
        step_allocator.format_projected_epoch_table(),
        flush=True,
    )
    corpus_manifest["projected_epoch_coverage"] = projected_epochs
    corpus_manifest["untyped_elution_ms_rows"] = (
        len(untyped_elut_pool) if untyped_elut_pool is not None else 0
    )

    # ONE shared class-agnostic 5..40 OTF decoy sampler with parent-length matching
    # + gentle same-length online hard-negative mining (k_uniform: default 4 for 2x real rows!)
    eff_k_unif = max(1, int(k_uniform_decoys))
    eff_k_unif_final = max(1, min(eff_k_unif, int(k_uniform_final_decoys)))
    _otf_extra_excl_il: frozenset[str] = frozenset()
    if paths.get("excl") is None and hl_protected is not None:
        # Standalone Hitlist v2 without legacy excl file: guarantee OTF decoys NEVER synthesize
        # any held-out VAL or sealed TEST peptide from the class-separated embargo index!
        _prot_peps: set[str] = set()
        for _sub_idx in (
            getattr(hl_protected, "cls1", None),
            getattr(hl_protected, "cls2", None),
            hl_protected,
        ):
            if _sub_idx is not None and hasattr(_sub_idx, "exact"):
                for _p_ex in _sub_idx.exact:
                    _prot_peps.add(str(_p_ex).strip().upper().replace("I", "L"))
        _otf_extra_excl_il = frozenset(_prot_peps)
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=paths["proteome"],
        excluded_il_keys_path=paths.get("excl"),
        excluded_il_keys=_otf_extra_excl_il,
        k_uniform=eff_k_unif,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=float(parent_length_fraction),
        class2_parent_length_fraction=float(class2_parent_length_fraction),
        hard_pool_size=int(hard_pool_size),
        k_hard=int(k_hard_final) if exact_ligand_batch_size else 0,
        k_uniform_final=eff_k_unif_final,
        k_hard_final=int(k_hard_final),
        k_hard_cls2_max=(int(k_hard_cls2_max) if int(k_hard_cls2_max) >= 0 else None),
        curriculum_start_frac=0.20,
        hard_negative_weight=0.80 if protected_core_famo else 0.75,
        decoy_loss_weight=0.85,
        decoy_weight_schedule="cosine_decay",
        decoy_min_weight=0.50,
        mirror_parent_flank_missingness=True,
        matched_flank_dropout_p=float(flank_dropout_p),
        source_expression_index=source_expr_idx,
        matched_expression_dropout_p=float(source_expression_matched_dropout),
        apply_to_all_elution_positives=True,
    )

    sb_engine: Any | None = None
    if bool(use_shared_bank_negatives) and is_v8:
        from presto.training.shared_bank_negatives import SharedBankNegativeEngine

        sb_engine = SharedBankNegativeEngine(
            otf,
            k_neg=int(shared_bank_k_neg),
            k_hard=int(shared_bank_hard_k),
            bank_size_per_class=int(shared_bank_size),
            n_disjoint_sets=int(shared_bank_disjoint_sets),
        )
        print(
            f"[v6] Async Shared-Bank Negative Engine ENABLED: "
            f"k_neg={shared_bank_k_neg} (k_hard={shared_bank_hard_k} zero-pass replay), "
            f"bank_size={shared_bank_size}/class, disjoint_sets={shared_bank_disjoint_sets}",
            flush=True,
        )

    # Large-N unseen-study v16 elution validation suites (1:99 + top-0.1%, test_accessed=False)
    v16_largen_elut_i_suite: list[dict[str, Any]] = []
    v16_largen_elut_ii_suite: list[dict[str, Any]] = []
    v16_ma_elut_i_suite: list[dict[str, Any]] = []
    v16_ma_elut_ii_suite: list[dict[str, Any]] = []
    v16_disjoint_elut_i_suite: list[dict[str, Any]] = []
    v16_disjoint_elut_ii_suite: list[dict[str, Any]] = []
    v16_disjoint_ma_elut_i_suite: list[dict[str, Any]] = []
    v16_disjoint_ma_elut_ii_suite: list[dict[str, Any]] = []
    if use_hitlist_4table and (_v16_elut_i_va_p is not None or _v16_elut_ii_va_p is not None):
        from presto.training.isolated_assay_eval import (
            DISJOINT_ELUTION_SUITE_SPECS,
            build_v16_largen_elution_suite,
            build_v16_multiallele_elution_suite,
        )

        v16_largen_elut_i_suite = build_v16_largen_elution_suite(
            _v16_elut_i_va_p,
            otf,
            max_alleles=15,
            max_pos_per_allele=120,
            k_neg=99,
            seed=int(seed) + 101,
        )
        v16_largen_elut_ii_suite = build_v16_largen_elution_suite(
            _v16_elut_ii_va_p,
            otf,
            max_alleles=15,
            max_pos_per_allele=120,
            k_neg=99,
            seed=int(seed) + 202,
        )
        v16_ma_elut_i_suite = build_v16_multiallele_elution_suite(
            _v16_elut_i_va_p,
            otf,
            max_bags=12,
            max_pos_per_bag=100,
            min_pos_per_bag=30,
            k_neg=99,
            seed=int(seed) + 303,
        )
        v16_ma_elut_ii_suite = build_v16_multiallele_elution_suite(
            _v16_elut_ii_va_p,
            otf,
            max_bags=8,
            max_pos_per_bag=100,
            min_pos_per_bag=20,
            k_neg=99,
            seed=int(seed) + 404,
        )
        v16_disjoint_elut_i_suite = build_v16_largen_elution_suite(
            _v16_elut_i_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_i"]
        )
        v16_disjoint_elut_ii_suite = build_v16_largen_elution_suite(
            _v16_elut_ii_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["sa_ii"]
        )
        v16_disjoint_ma_elut_i_suite = build_v16_multiallele_elution_suite(
            _v16_elut_i_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_i"]
        )
        v16_disjoint_ma_elut_ii_suite = build_v16_multiallele_elution_suite(
            _v16_elut_ii_va_p, otf, **DISJOINT_ELUTION_SUITE_SPECS["ma_ii"]
        )
        _v16_elut_i_va_p = None
        _v16_elut_ii_va_p = None
        gc.collect()
        if v16_disjoint_elut_i_suite or v16_disjoint_elut_ii_suite:
            print(
                f"[v6] Staged Disjoint v16 SA elution val suites (0% ext-SoTA, 1:99): "
                f"Class I={sum(len(x['positives']) for x in v16_disjoint_elut_i_suite):,} pos/"
                f"{len(v16_disjoint_elut_i_suite)}al, "
                f"Class II={sum(len(x['positives']) for x in v16_disjoint_elut_ii_suite):,} pos/"
                f"{len(v16_disjoint_elut_ii_suite)}al",
                flush=True,
            )
        if v16_disjoint_ma_elut_i_suite or v16_disjoint_ma_elut_ii_suite:
            print(
                f"[v6] Staged Disjoint v16 MA elution val suites (0% ext-SoTA, 1:99): "
                f"Class I={sum(len(x['positives']) for x in v16_disjoint_ma_elut_i_suite):,} pos/"
                f"{len(v16_disjoint_ma_elut_i_suite)}bags, "
                f"Class II={sum(len(x['positives']) for x in v16_disjoint_ma_elut_ii_suite):,} pos/"
                f"{len(v16_disjoint_ma_elut_ii_suite)}bags",
                flush=True,
            )
        if v16_largen_elut_i_suite or v16_largen_elut_ii_suite:
            n_p1 = sum(len(x["positives"]) for x in v16_largen_elut_i_suite)
            n_p2 = sum(len(x["positives"]) for x in v16_largen_elut_ii_suite)
            print(
                f"[v6] Staged Large-N v16 unseen-study elution val suites (1:99): "
                f"Class I={n_p1:,} pos/{len(v16_largen_elut_i_suite)} alleles, "
                f"Class II={n_p2:,} pos/{len(v16_largen_elut_ii_suite)} alleles",
                flush=True,
            )
        if v16_ma_elut_i_suite or v16_ma_elut_ii_suite:
            n_ma1 = sum(len(x["positives"]) for x in v16_ma_elut_i_suite)
            n_ma2 = sum(len(x["positives"]) for x in v16_ma_elut_ii_suite)
            print(
                f"[v6] Staged Multi-Allele v16 unseen-study elution val suites (1:99): "
                f"Class I={n_ma1:,} pos/{len(v16_ma_elut_i_suite)} bags, "
                f"Class II={n_ma2:,} pos/{len(v16_ma_elut_ii_suite)} bags",
                flush=True,
            )

    # Smart biologically grounded negatives (cosine-decayed ratios, zero train-pos conflict):
    # 1. Causal cross-endpoint biophysical negatives (balanced across ClsI/ClsII/Stab + BS-scaled!)
    _elut_pos_pairs = elut_i.extract_positive_pair_keys(
        frozenset(("elution_observation",))
    ) | elut_ii.extract_positive_pair_keys(frozenset(("elution_observation",)))
    _tc_pos_pairs = tcell_i.extract_positive_pair_keys(
        frozenset(("tcell_response", "tcr_response", "tcr_binding"))
    ) | tcell_ii.extract_positive_pair_keys(
        frozenset(("tcell_response", "tcr_response", "tcr_binding"))
    )
    eff_causal_cap = max(24, int(round((24 if protected_core_famo else 48) * aux_scale)))
    causal_neg_gen = CausalCrossEndpointNegativeGenerator(
        positive_elution_pairs=_elut_pos_pairs,
        positive_tcell_pairs=_tc_pos_pairs,
        config=CausalNegativeConfig(
            enable_quant_nonbinder=True,
            quant_min_nm=20000.0,
            quant_elution_weight=0.25,
            quant_tcell_weight=0.20,
            enable_qual_nonbinder=False,
            enable_unstable_half_life=True,
            unstable_max_min=5.0,
            unstable_elution_weight=0.15,
            unstable_tcell_weight=0.15,
            emit_elution=True,
            emit_tcell=True,
            max_emitted_per_step=eff_causal_cap,
            schedule="cosine_decay",
            min_weight_scale=0.20,
        ),
        excluded_il_keys=otf.excluded_il_keys,
    )
    # 2. Full-catalog MHC pools in O(1) (0 MB RAM, 100% of studies instead of [:20_000] slice!)
    _full_mhc_seen: dict[tuple[str, str], MHCInput] = {}
    for _pool_m in (bind_i, bind_ii, elut_i, elut_ii):
        for _m0 in _pool_m.unique_mhc_catalog():
            _k0 = (_m0.groove1, _m0.groove2)
            if _k0 not in _full_mhc_seen:
                _full_mhc_seen[_k0] = _m0
    full_mhc_catalog: list[MHCInput] = list(_full_mhc_seen.values())
    synth_layerer = SyntheticNegativeLayerer(
        mhc_catalog=full_mhc_catalog,
        supported_interventions=(),
        avg_fraction=0.05 if protected_core_famo else 0.10,
        schedule="cosine_decay",
        include_tier2_ko=False,
        include_invariance=False,
        seed=seed,
    )
    # 3. Cross-allele MS-eluted binding InfoNCE pool with full-corpus false-negative exclusion
    #    and per-allele balanced reservoir (#229)
    allele_swap_pool = AlleleSwapPool(
        max_buffer_per_class=max(1024, int(round(1024 * aux_scale))),
        max_per_allele=32,
        positive_elution_pairs=_elut_pos_pairs,
    )
    allele_swap_pool.observe_batch(
        _draw_seq(elut_i, min(512, len(elut_i)), rng, name="as_seed_i")
        + _draw_seq(elut_ii, min(512, len(elut_ii)), rng, name="as_seed_ii")
    )

    aff_val = read_observations_parquet(paths["aff_val"])
    hl_val = read_observations_parquet(paths["hl_val"])
    tc_val = [
        enrich_tcell_observation_context(curate_tcell_observation(r))
        for r in read_observations_parquet(paths["tc_val"])
    ]

    model: Any
    model_cfg: PrestoV6Config | PrestoV8Config
    if is_v8:
        model_cfg = PrestoV8Config(
            d_model=arch_dims["d_model"],
            n_layers=arch_dims["n_layers"],
            n_heads=arch_dims["n_heads"],
            d_ff=arch_dims["d_ff"],
            dropout=float(dropout),
            interaction_mode=v8_imode,
            q0_arch=v8_q0_arch,
            readout_mode=str(readout_mode or "split_linear"),
            dedicated_ms_encoder=bool(dedicated_ms_encoder),
            detach_q5_upstream=bool(detach_q5_upstream),
            distinct_binding_assay_heads=bool(distinct_binding_assay_heads),
            use_core_groove_contact=bool(use_core_groove_contact),
            use_dense_shift_scan=bool(use_dense_shift_scan),
            groove_conditioned_contact=bool(groove_conditioned_contact),
            max_scan_shifts=int(max_scan_shifts),
            use_dual_processing=bool(use_dual_processing),
            anchor_pinned_bulge=bool(anchor_pinned_bulge),
            unified_register_priors=bool(unified_register_priors),
            groove_grid_per_chain=int(groove_grid_per_chain),
            groove_grid_mode=str(groove_grid_mode),
            q5_tcr_kir_rim=bool(q5_tcr_kir_rim),
            direct_pocket_bilinear=bool(direct_pocket_bilinear),
            physical_mz_im=bool(physical_mz_im),
            groove_topology_dropout_p=float(groove_topology_dropout_p),
            pres_wt_delta_bound=float(pres_wt_delta_bound),
            topology_split_presentation=bool(topology_split_presentation),
            pres_wt_delta_bound_open=float(pres_wt_delta_bound_open),
            topology_gated_aff_offset=bool(topology_gated_aff_offset),
            aff_fluor_open_bound=float(aff_fluor_open_bound),
            register_free_energy_mode=str(register_free_energy_mode),
            coupled_boltzmann_kd=bool(coupled_boltzmann_kd),
            boltzmann_kd_residual_bound=float(boltzmann_kd_residual_bound),
            boltzmann_em_energy=bool(boltzmann_em_energy),
            boltzmann_detached_geom=bool(boltzmann_detached_geom),
            direct_bilinear_rank=int(direct_bilinear_rank),
            openness_gated_direct_bilinear=bool(openness_gated_direct_bilinear),
            topology_gated_stab_offset=bool(topology_gated_stab_offset),
            use_lean_aligned_encoder=bool(use_lean_aligned_encoder),
            use_streamlined_groove_surface=bool(use_streamlined_groove_surface),
            thermodynamic_half_life_anchor=bool(thermodynamic_half_life_anchor),
            half_life_kinetic_residual_bound=float(half_life_kinetic_residual_bound),
            thermodynamic_thermal_anchor=bool(thermodynamic_thermal_anchor),
            thermal_residual_bound=float(thermal_residual_bound),
            recog_supply_anchor=bool(recog_supply_anchor),
            recog_peptide_tcr_surface=bool(recog_peptide_tcr_surface),
            recog_pep_surface_bound=float(recog_pep_surface_bound),
            pairformer_d_pair=int(pairformer_d_pair),
            pairformer_n_layers=int(pairformer_n_layers),
            bidirectional_rounds=int(bidirectional_rounds),
            sinkhorn_iters=int(sinkhorn_iters),
            openness_gated_pres_ctx=bool(openness_gated_pres_ctx),
            use_mechanistic_erap_module=bool(use_mechanistic_erap_module),
            wide_flank_conv=bool(wide_flank_conv),
            separate_lab_digestion=bool(separate_lab_digestion),
            use_ms_biophys_protocol=bool(use_ms_biophys_protocol),
            bag_agg_mode=str(bag_agg_mode or "logmeanexp"),
            presentation_binding_model=str(presentation_binding_model or "linear"),
            loading_half_max_kd_nm_init=float(loading_half_max_kd_nm_init),
            nonspecific_binding_kd_nm=float(nonspecific_binding_kd_nm),
            pres_kd_nonbinder_cap=float(pres_kd_nonbinder_cap),
            separate_nk_head=bool(separate_nk_head),
            sequence_pos_encoding=str(sequence_pos_encoding or "sinusoidal"),
            discrete_terminus_mode=str(discrete_terminus_mode or "none"),
            ms_encoder_mode=str(ms_encoder_mode or "default"),
            groove_3d_contact_bias=bool(groove_3d_contact_bias),
            groove_cross_layers=int(groove_cross_layers),
            use_qk_norm=bool(use_qk_norm),
            use_rmsnorm=bool(use_rmsnorm),
            tcr_pep_surface_mode=str(tcr_pep_surface_mode or "default"),
            core_relative_pfr_pos=bool(core_relative_pfr_pos),
            pfr_pos_mode=str(pfr_pos_mode or "default"),
            register_preserving_presentation=bool(register_preserving_presentation),
            core_relative_recognition=bool(core_relative_recognition),
            mixed_affinity_dispersion=bool(mixed_affinity_dispersion),
            conformer_kernel_size=int(conformer_kernel_size),
            enable_identity_heads=not bool(use_streamlined_groove_surface),
            enable_teacher_heads=bool(enable_teacher_heads or float(teacher_distill_weight) > 0.0),
            teacher_names=eff_teacher_names
            or ("netmhcpan_4_2", "netmhciipan_4_3", "mhcflurry_2", "pepsickle"),
        )
        model = PrestoV8(model_cfg).to(device)
        opt = build_v8_optimizer(
            model,
            optimizer_type=str(optimizer_type),
            lr=lr,
            weight_decay=1e-2,
            q0_lr_mult=1.5,
            scalar_lr_mult=4.0,
            adam_beta2=float(adam_beta2),
            bilinear_lr_mult=(
                float(bilinear_lr_mult)
                if (bilinear_lr_mult is not None and float(bilinear_lr_mult) > 0.0)
                else None
            ),
            bilinear_weight_decay=float(bilinear_weight_decay),
            muon_momentum=float(muon_momentum),
            muon_lr_mult=float(muon_lr_mult),
            fused_adamw=torch.cuda.is_available(),
        )
        if isinstance(opt, CompositeMuonAdamW):
            s_opt = opt.summary()
            print(
                f"[v6] Optimizer=CompositeMuonAdamW (lr_sched={lr_schedule}, "
                f"beta2={float(adam_beta2)}, muon_mom={float(muon_momentum)}, "
                f"muon={s_opt['muon_tensors']}t/{s_opt['muon_params']:,}p, "
                f"adamw={s_opt['adamw_tensors']}t/{s_opt['adamw_params']:,}p)",
                flush=True,
            )
    else:
        model_cfg = PrestoV6Config(
            d_model=arch_dims["d_model"],
            n_layers=arch_dims["n_layers"],
            n_heads=arch_dims["n_heads"],
            d_ff=arch_dims["d_ff"],
            arch_variant=str(arch_variant),
            pocket_rank=arch_dims["pocket_rank"],
            pocket_hidden=arch_dims["pocket_hidden"],
            use_thymic_tolerance=bool(use_thymic_tolerance),
        )
        thym_idx = None
        if use_thymic_tolerance:
            from presto.models.thymic_tolerance import HumanThymicIndex

            thym_p = _fetch("reference/human_thymic_index_v1.npz")
            os.environ["PRESTO_THYMIC_INDEX_PATH"] = str(thym_p)
            thym_idx = HumanThymicIndex.load(thym_p)
            print(
                f"[v6] Loaded HumanThymicIndex ({thym_idx.num_proteins:,} proteins) from {thym_p}",
                flush=True,
            )
        model = PrestoV6(model_cfg, thymic_index=thym_idx).to(device)
        opt = torch.optim.AdamW(
            build_v6_param_groups(
                model,
                lr=lr,
                weight_decay=1e-2,
                pocket_lr_mult=pocket_lr_mult,
                pocket_weight_decay=pocket_weight_decay,
            )
        )
    n_params = sum(p.numel() for p in model.parameters())
    ema = EMA(model, decay=0.995)
    if unified_famo and protected_core_famo:
        # 2-Tier Protected-Core FAMO:
        #   Tier 1 (Primary benchmark pillars): >=82% protected budget (elut/aff/stab/tc/proc)
        #   Tier 2 (Auxiliary Wave 10 mechanistic pins): <=18% capped (never starves Q0/Q3!)
        if bool(split_affinity_by_class) and is_v8:
            famo_fams: tuple[str, ...] = UNIFIED_FAMO_FAMILIES_SPLIT_AFFINITY
            famo_priors = {
                "elution": 0.36,
                "affinity_i": 0.11,
                "affinity_ii": 0.15,
                "stability": 0.11,
                "tcell": 0.09,
                "processing": 0.05,
                "yeast_continuous": 0.04,
                "apc_contrast": 0.03,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.010,
                "docking": 0.010,
            }
            famo_mins = {
                "elution": 0.34,
                "affinity_i": 0.09,
                "affinity_ii": 0.13,
                "stability": 0.10,
                "tcell": 0.08,
                "processing": 0.04,
                "yeast_continuous": 0.010,
                "apc_contrast": 0.010,
                "ms_detect": 0.008,
                "quant_abundance": 0.005,
                "nk_receptor": 0.005,
                "docking": 0.005,
            }
            famo_maxs = {
                "elution": 0.46,
                "affinity_i": 0.17,
                "affinity_ii": 0.21,
                "stability": 0.16,
                "tcell": 0.14,
                "processing": 0.08,
                "yeast_continuous": 0.045,
                "apc_contrast": 0.035,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.015,
                "docking": 0.015,
            }
        else:
            famo_fams = UNIFIED_FAMO_FAMILIES
            famo_priors = {
                "elution": 0.36,
                "affinity": 0.26,
                "stability": 0.11,
                "tcell": 0.09,
                "processing": 0.05,
                "yeast_continuous": 0.04,
                "apc_contrast": 0.03,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.010,
                "docking": 0.010,
            }
            famo_mins = {
                "elution": 0.34,
                "affinity": 0.24,
                "stability": 0.10,
                "tcell": 0.08,
                "processing": 0.04,
                "yeast_continuous": 0.010,
                "apc_contrast": 0.010,
                "ms_detect": 0.008,
                "quant_abundance": 0.005,
                "nk_receptor": 0.005,
                "docking": 0.005,
            }
            famo_maxs = {
                "elution": 0.46,
                "affinity": 0.34,
                "stability": 0.16,
                "tcell": 0.14,
                "processing": 0.08,
                "yeast_continuous": 0.045,
                "apc_contrast": 0.035,
                "ms_detect": 0.025,
                "quant_abundance": 0.015,
                "nk_receptor": 0.015,
                "docking": 0.015,
            }
        famo = FAMOBalancer(
            families=famo_fams,
            prior_weights=famo_priors,
            lr=0.06,
            gamma=0.01,
            min_weight=0.005,
            max_weight=0.48,
            min_weights=famo_mins,
            max_weights=famo_maxs,
        )
    elif unified_famo:
        famo_priors = (
            {
                "elution": 0.25,
                "affinity": 0.20,
                "yeast_continuous": 0.11,
                "stability": 0.13,
                "tcell": 0.08,
                "apc_contrast": 0.07,
                "processing": 0.06,
                "ms_detect": 0.04,
                "quant_abundance": 0.02,
                "nk_receptor": 0.02,
                "docking": 0.02,
            }
            if is_v8
            else {
                "elution": 0.28,
                "affinity": 0.18,
                "yeast_continuous": 0.10,
                "stability": 0.10,
                "tcell": 0.08,
                "apc_contrast": 0.08,
                "processing": 0.06,
                "ms_detect": 0.04,
                "quant_abundance": 0.03,
                "nk_receptor": 0.03,
                "docking": 0.02,
            }
        )
        famo = FAMOBalancer(
            families=UNIFIED_FAMO_FAMILIES,
            prior_weights=famo_priors,
            lr=0.10,
            gamma=0.005,
            min_weight=0.015,
            max_weight=0.45,
        )
    else:
        famo = FAMOBalancer(
            prior_weights={"elution": 0.44, "affinity": 0.28, "stability": 0.16, "tcell": 0.12},
            lr=0.10,
            gamma=0.005,
            min_weight=0.12,
            max_weight=0.58,
        )

    start_step = 0
    val_hist: list[dict[str, Any]] = []
    eff_resume_from, _, did_auto_resume = resolve_auto_resume_checkpoint(
        out_dir=out_dir,
        vol_out_prefix=vol_out_prefix,
        fetch_fn=lambda rel: _fetch(rel, force_refresh=True),
        resume_from=resume_from,
        auto_resume=bool(auto_resume),
    )
    if did_auto_resume:
        telem_local = out_dir / "telemetry.jsonl"
        if not telem_local.is_file():
            try:
                pulled_telem = _fetch(f"{vol_out_prefix}/telemetry.jsonl", force_refresh=True)
                if pulled_telem.is_file() and pulled_telem.stat().st_size > 0:
                    telem_local.write_bytes(pulled_telem.read_bytes())
            except Exception:
                pass
        print(
            f"[v6] auto_resume: found existing checkpoint {eff_resume_from} for run_id={run_id}",
            flush=True,
        )
    elif bool(auto_resume) and not resume_from:
        print(
            f"[v6] auto_resume: no checkpoint at {vol_out_prefix}/last.pt; starting fresh.",
            flush=True,
        )

    if eff_resume_from:
        ckpt_file = (
            Path(eff_resume_from)
            if Path(eff_resume_from).is_file()
            else _fetch(eff_resume_from, force_refresh=True)
        )
        start_step, val_hist, prev_rid = restore_v6_checkpoint(
            ckpt_file, model=model, optimizer=opt, famo=famo, rng=rng, device=device, ema=ema
        )
        print(
            f"[v6] Full continuation resume from {eff_resume_from} (prev_run_id={prev_rid}) "
            f"at step={start_step} (restored {len(val_hist)} val checkpoints)",
            flush=True,
        )
    elif warm_start_from:
        ckpt_file = (
            Path(warm_start_from)
            if Path(warm_start_from).is_file()
            else _fetch(warm_start_from, force_refresh=True)
        )
        _, _, prev_rid = restore_v6_checkpoint(
            ckpt_file,
            model=model,
            optimizer=None,
            famo=None,
            rng=None,
            device=device,
            weights_only_warm_start=True,
        )
        print(
            f"[v6] Weights-only warm start from {warm_start_from} (source_run_id={prev_rid}) "
            f"under fresh run_id={run_id}",
            flush=True,
        )

    arch_lbl = (
        f"PrestoV8({v8_q0_arch}/{v8_imode}/split_linear)" if is_v8 else f"PrestoV6({arch_variant})"
    )
    print(
        f"[v6] Built {arch_lbl} preset={size_preset} ({n_params:,} params, zero sidecars)",
        flush=True,
    )

    train_exec_plan = HardwareRuntimePlanner.plan_training(
        model,
        hardware=hw_profile,
        allow_fp16=bool(use_fp16_amp and is_v8),
        uses_shared_bank=bool(use_shared_bank_negatives),
    )
    can_bf16 = bool(train_exec_plan.use_bf16)
    use_fp16_cuda = bool(train_exec_plan.use_fp16)
    grad_scaler = torch.amp.GradScaler("cuda") if train_exec_plan.use_grad_scaler else None
    amp_mode_str = "bf16" if can_bf16 else ("fp16+GradScaler" if use_fp16_cuda else "fp32")
    print(f"[v6] Execution plan: {train_exec_plan.summary()}", flush=True)
    print(
        f"[v6] AMP precision={amp_mode_str} progressive_curriculum={bool(progressive_curriculum)} "
        f"wave11={bool(use_wave11_shards)} stage1b_mhc_w={float(stage1b_mhc_weight):.3f}",
        flush=True,
    )
    # Build unique 4-domain MHC catalog in O(1) directly from Arrow shard metadata!
    mhc_catalog: list[MHCInput] = []
    if (progressive_curriculum and float(stage1b_mhc_weight) > 0.0) or (
        is_v8 and bool(init_structural_priors) and start_step == 0
    ):
        seen_m_cat: dict[tuple[str, str], MHCInput] = {}
        for pool_src in (bind_i, bind_ii, elut_i, elut_ii):
            for m0 in pool_src.unique_mhc_catalog():
                k0 = (m0.groove1, m0.groove2)
                if k0 not in seen_m_cat:
                    seen_m_cat[k0] = m0
        mhc_catalog = list(seen_m_cat.values())
    if (
        is_v8
        and bool(init_structural_priors)
        and start_step == 0
        and not eff_resume_from
        and not warm_start_from
    ):
        init_rec = initialize_v8_structural_priors(model, mhc_catalog)
        ema = EMA(model, decay=0.995)
        print(
            f"[v6] Applied zero-sidecar pre-training structural priors ({len(mhc_catalog)} MHC): "
            f"{init_rec}",
            flush=True,
        )
    # Compile pure-tensor hot submodules AFTER structural prior init & checkpoint restore (#231).
    # EMA uses canonical uncompiled keys, so both fresh and --auto-resume runs stay 100% synced.
    if is_v8 and bool(use_torch_compile) and train_exec_plan.allow_torch_compile:
        compiled_mods = compile_v8_submodules(model, mode=str(torch_compile_mode or "default"))
        print(
            f"[v6] torch.compile enabled (mode={torch_compile_mode}): compiled {compiled_mods}",
            flush=True,
        )

    def _sample_wave11_runs(
        n_runs: int = 2, max_per_run: int = 16, sample_rng: random.Random = rng
    ) -> list[Observation]:
        if len(w11_run_deck_pool) == 0:
            return []
        chosen = w11_run_deck_pool.sample(sample_rng, min(n_runs, len(w11_run_deck_pool)))
        out_r: list[Observation] = []
        for rb, obs_r, lod_r in chosen:
            if len(rb) <= max_per_run:
                out_r.extend(rb)
            elif len(obs_r) > 0 and len(lod_r) > 0:
                n_lod = min(len(lod_r), max(2, max_per_run // 4))
                n_obs = min(len(obs_r), max_per_run - n_lod)
                out_r.extend(_draw_seq(obs_r, n_obs, sample_rng, name="w11_run_obs"))
                out_r.extend(_draw_seq(lod_r, n_lod, sample_rng, name="w11_run_lod"))
            else:
                out_r.extend(_draw_seq(rb, max_per_run, sample_rng, name="w11_run_all"))
        return out_r

    init_cap = int(train_exec_plan.initial_micro_cap)
    sb_skip_max = (
        max(int(train_exec_plan.sb_skip_ckpt_budget) * 4, 262144)
        if (bool(use_shared_bank_negatives) and hw_profile.total_vram_gb >= 70.0)
        else (
            max(int(train_exec_plan.sb_skip_ckpt_budget) * 2, 65536)
            if (bool(use_shared_bank_negatives) and hw_profile.total_vram_gb >= 35.0)
            else 0
        )
    )
    micro_ctrl = AdaptiveMicrobatchController(
        init_cap,
        min_cap=64,
        max_cap=16384,
        target_low=float(train_exec_plan.aimd_target_low),
        target_high=float(train_exec_plan.aimd_target_high),
        sb_skip_ckpt_budget=int(train_exec_plan.sb_skip_ckpt_budget),
        sb_skip_ckpt_max=int(sb_skip_max),
    )
    micro_cap = micro_ctrl.micro_cap
    telem_path = out_dir / "telemetry.jsonl"
    val_path = out_dir / "val_trajectory.jsonl"

    # Preserve restored val_history in val_trajectory.jsonl if resuming into a fresh local dir
    if val_hist and not val_path.is_file():
        with val_path.open("w", encoding="utf-8") as fh:
            for prev_rec in val_hist:
                fh.write(json.dumps(prev_rec) + "\n")

    t_train = time.monotonic()
    last_stage_id = -1
    stage_anchor: StageAnchorRegularizer | None = (
        StageAnchorRegularizer() if (is_v8 and float(stage_anchor_weight) > 0.0) else None
    )

    ligand_epoch = None
    if exact_ligand_batch_size:
        from presto.training.ligand_epoch import LigandEpoch

        ligand_epoch = LigandEpoch(
            (len(elut_i), len(elut_ii)),
            exact_ligand_batch_size,
            seed,
            out_dir / "ligand_epoch.jsonl",
            start_step=start_step,
        )
        if steps != ligand_epoch.steps:
            raise ValueError(
                f"Expected {ligand_epoch.steps} steps for "
                f"{ligand_epoch.sizes} typed ligand rows, got {steps}"
            )
        print(f"[v6] Exact ligand traversal {ligand_epoch.report()}", flush=True)

    def _build_cpu_step(step: int) -> dict[str, Any]:
        """Pure-CPU step assembly executed on the background prefetch worker."""
        alloc = step_allocator.step_allocation(step)
        stg = alloc.stage
        ac = alloc.counts
        elut_step = max(1, step - int(stg["elution_stage_start"]) + 1)
        elut_total = max(1, steps - int(stg["elution_stage_start"]) + 1)
        hard_groups: list[tuple[str, list[Observation]]] = []
        hard_mine_parents: list[Observation] = []
        hard_cache_parents: list[Observation] = []
        eff_k_hard = 0

        aux_k = max(1, int(aux_every_k_steps))
        run_aux_step = (aux_k <= 1) or (((step - 1) % aux_k) == 0)
        aux_draws = sample_auxiliary_streams_for_step(
            alloc,
            rng=rng,
            tc_paired_pool=tc_paired_pool,
            yeast_pool=yeast_pool,
            nk_pool=nk_pool,
            qabund_pool=qabund_pool,
            w11_run_sampler=_sample_wave11_runs,
            w11_rt_pool=w11_rt_pool,
            w11_im_pool=w11_im_pool,
            w11_phys_all_pool=w11_phys_all_pool,
            w11_phys_buckets=w11_phys_buckets,
            crystal_pool=crystal_pool,
            apc_pool=apc_pool,
            w11_diadda_pool=w11_diadda_pool,
            nested_sampler=nested_sampler,
            qad_sampler_i=qad_sampler_i,
            qad_sampler_ii=qad_sampler_ii,
            w10_ms1_pos=w10_ms1_pos,
            w10_ms1_neg=w10_ms1_neg,
            draw_seq_fn=_draw_seq,
            quant_allele_diff_hard_frac=float(quant_allele_diff_hard_frac),
            sample_aux_contrasts=run_aux_step,
        )
        apc_batch: list[Observation] = aux_draws["apc_batch"]
        dia_dda_batch = aux_draws["dia_dda_batch"]
        nested_batch: list[tuple[Observation, Observation]] = aux_draws["nested_batch"]
        qad_batch: list[tuple[Observation, Observation]] = aux_draws["qad_batch"]

        if progressive_curriculum and not stg["enable_q0"]:
            # Stage 1 (MHC-free identifiability pre-anchor: Q1 cleavage/TAP + Q4 MS1 + bulk)
            n_proc_s1 = ac["antigen_processing_cleavage"]
            n_bulk_s1 = ac["bulk_proteomics_digests"]
            raw_batch = (
                (q1_proc_pool.sample(rng, n_proc_s1) if n_proc_s1 > 0 else [])
                + (bulk_pool.sample(rng, n_bulk_s1) if n_bulk_s1 > 0 else [])
                + aux_draws["raw_aux"]
            )
            as_groups = []
            batch = list(raw_batch)
            focal_g = 0.0
        elif progressive_curriculum and not stg["enable_elution"]:
            # Stage 2 (Q0 Binding & Stability warmup + gentle Stage 1 replay, zero elution/TC!)
            n_aq1 = ac["class1_quantitative_affinity"]
            n_al1 = ac["class1_qualitative_binding"]
            n_aq2 = ac["class2_quantitative_affinity"]
            n_al2 = ac["class2_qualitative_binding"]
            n_st2 = ac["peptide_mhc_stability"]
            n_pr2 = ac["antigen_processing_cleavage"]
            n_bk2 = ac["bulk_proteomics_digests"]
            raw_batch = (
                (
                    (
                        aff_qi_div.sample(rng, min(n_aq1, len(aff_qi_div)))
                        if aff_qi_div is not None and len(aff_qi_div) > 0
                        else rng.sample(aff_quant_i, min(n_aq1, len(aff_quant_i)))
                    )
                    if n_aq1 > 0
                    else []
                )
                + (
                    (
                        aff_li_div.sample(rng, min(n_al1, len(aff_li_div)))
                        if aff_li_div is not None and len(aff_li_div) > 0
                        else rng.sample(aff_qual_i, min(n_al1, len(aff_qual_i)))
                    )
                    if n_al1 > 0
                    else []
                )
                + (
                    (
                        aff_qii_div.sample(rng, min(n_aq2, len(aff_qii_div)))
                        if aff_qii_div is not None and len(aff_qii_div) > 0
                        else rng.sample(aff_quant_ii, min(n_aq2, len(aff_quant_ii)))
                    )
                    if n_aq2 > 0
                    else []
                )
                + (
                    (
                        aff_lii_div.sample(rng, min(n_al2, len(aff_lii_div)))
                        if aff_lii_div is not None and len(aff_lii_div) > 0
                        else rng.sample(aff_qual_ii, min(n_al2, len(aff_qual_ii)))
                    )
                    if n_al2 > 0
                    else []
                )
                + (stab_pool.sample(rng, n_st2) if n_st2 > 0 else [])
                + (q1_proc_pool.sample(rng, n_pr2) if n_pr2 > 0 else [])
                + (bulk_pool.sample(rng, n_bk2) if n_bk2 > 0 else [])
                + aux_draws["raw_aux"]
            )
            as_anchors = 24 if batch_size >= 512 else 16
            as_negs = 20 if batch_size >= 512 else 16
            as_groups = allele_swap_pool.sample_groups(
                raw_batch, rng, anchors_per_class=as_anchors, negatives_per_anchor=as_negs
            )
            synth_aug, _ = synth_layerer.augment_batch(
                raw_batch, step=step, total_steps=steps, rng=rng
            )
            batch = list(raw_batch) + [
                r for r in synth_aug[len(raw_batch) :] if len(r.peptide) >= 5
            ]
            focal_g = 0.0
        else:
            # Joint mode OR Progressive Stages 3 / 4 / 5
            n_elut_i = ac["class1_elution_ms"]
            n_elut_ii = ac["class2_elution_ms"]
            n_elut_untyped = ac["untyped_elution_ms"]
            n_aff_qi = ac["class1_quantitative_affinity"]
            n_aff_li = ac["class1_qualitative_binding"]
            n_aff_qii = ac["class2_quantitative_affinity"]
            n_aff_lii = ac["class2_qualitative_binding"]
            n_stab = ac["peptide_mhc_stability"]
            n_tc_i = ac["class1_tcell_response"]
            n_tc_ii = ac["class2_tcell_response"]
            n_proc = ac["antigen_processing_cleavage"]
            n_bulk = ac["bulk_proteomics_digests"]
            n_e2_req = 0 if ligand_epoch else min(n_elut_ii, len(elut_ii))
            use_mono_e2 = (
                float(monoallelic_cls2_warmup_frac) > 0.0
                and len(elut_ii_mono) >= max(32, n_e2_req)
                and elut_step < int(float(monoallelic_cls2_warmup_frac) * elut_total)
            )
            if n_e2_req <= 0:
                elut_ii_batch: list[Observation] = []
            elif elut_ii_div is not None:
                if use_mono_e2:
                    prog_m = float(elut_step) / float(
                        max(1, int(float(monoallelic_cls2_warmup_frac) * elut_total))
                    )
                    mono_frac = 0.80 - 0.30 * prog_m  # 80% -> 50% mono-allelic over warmup
                    n_mono = min(len(elut_ii_mono), max(1, int(round(n_e2_req * mono_frac))))
                    n_rest = max(0, n_e2_req - n_mono)
                    e2_mono_part = (
                        sample_class2_curriculum_stratified(
                            elut_ii_div["mono_short"],
                            elut_ii_div["mono_long"],
                            n_mono,
                            rng,
                            step=elut_step,
                            warmup_steps=max(1, int(0.40 * elut_total)),
                            start_short_frac=0.65,
                        )
                        if (
                            use_class2_short_curriculum
                            and len(elut_ii_div["mono_short"]) > 0
                            and len(elut_ii_div["mono_long"]) > 0
                        )
                        else elut_ii_div["mono_any"].sample(rng, n_mono)
                    )
                    e2_rest_part = (
                        sample_class2_curriculum_stratified(
                            elut_ii_div["all_short"],
                            elut_ii_div["all_long"],
                            n_rest,
                            rng,
                            step=elut_step,
                            warmup_steps=max(1, int(0.40 * elut_total)),
                            start_short_frac=0.65,
                        )
                        if (
                            n_rest > 0
                            and use_class2_short_curriculum
                            and len(elut_ii_div["all_short"]) > 0
                            and len(elut_ii_div["all_long"]) > 0
                        )
                        else (elut_ii_div["all_any"].sample(rng, n_rest) if n_rest > 0 else [])
                    )
                    elut_ii_batch = e2_mono_part + e2_rest_part
                else:
                    elut_ii_batch = (
                        sample_class2_curriculum_stratified(
                            elut_ii_div["all_short"],
                            elut_ii_div["all_long"],
                            n_e2_req,
                            rng,
                            step=elut_step,
                            warmup_steps=max(1, int(0.40 * elut_total)),
                            start_short_frac=0.65,
                        )
                        if (
                            use_class2_short_curriculum
                            and len(elut_ii_div["all_short"]) > 0
                            and len(elut_ii_div["all_long"]) > 0
                        )
                        else elut_ii_div["all_any"].sample(rng, n_e2_req)
                    )
            elif use_mono_e2:
                prog_m = float(elut_step) / float(
                    max(1, int(float(monoallelic_cls2_warmup_frac) * elut_total))
                )
                mono_frac = 0.80 - 0.30 * prog_m  # 80% -> 50% mono-allelic over warmup
                n_mono = min(len(elut_ii_mono), max(1, int(round(n_e2_req * mono_frac))))
                n_rest = max(0, n_e2_req - n_mono)
                _e2_draw_fn = (
                    (lambda s, k: cyclic_decks.draw(s, k, name="elut_ii_curric"))
                    if cyclic_decks is not None
                    else None
                )
                e2_mono_part = (
                    sample_class2_curriculum(
                        elut_ii_mono_short,
                        elut_ii_mono_long,
                        n_mono,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                        draw_fn=_e2_draw_fn,
                    )
                    if (use_class2_short_curriculum and elut_ii_mono_short and elut_ii_mono_long)
                    else _draw_seq(elut_ii_mono, n_mono, rng, name="elut_ii_mono")
                )
                e2_rest_part = (
                    sample_class2_curriculum(
                        elut_ii_short,
                        elut_ii_long,
                        n_rest,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                        draw_fn=_e2_draw_fn,
                    )
                    if (
                        n_rest > 0
                        and use_class2_short_curriculum
                        and elut_ii_short
                        and elut_ii_long
                    )
                    else (_draw_seq(elut_ii, n_rest, rng, name="elut_ii") if n_rest > 0 else [])
                )
                elut_ii_batch = e2_mono_part + e2_rest_part
            else:
                _e2_draw_fn = (
                    (lambda s, k: cyclic_decks.draw(s, k, name="elut_ii_curric"))
                    if cyclic_decks is not None
                    else None
                )
                elut_ii_batch = (
                    sample_class2_curriculum(
                        elut_ii_short,
                        elut_ii_long,
                        n_e2_req,
                        rng,
                        step=elut_step,
                        warmup_steps=max(1, int(0.40 * elut_total)),
                        start_short_frac=0.65,
                        draw_fn=_e2_draw_fn,
                    )
                    if (use_class2_short_curriculum and elut_ii_short and elut_ii_long)
                    else _draw_seq(elut_ii, n_e2_req, rng, name="elut_ii")
                )
            tc_i_pool_eff = tc_i_pool if stg["enable_tcr"] else tc_i_pop_pool
            tc_ii_pool_eff = tc_ii_pool if stg["enable_tcr"] else tc_ii_pop_pool
            bulk_batch = bulk_pool.sample(rng, n_bulk) if n_bulk > 0 else []
            mapp_batch = (
                mapp_pool.sample(rng, min(len(mapp_pool), max(8, n_proc // 2)))
                if (mapp_pool is not None and len(mapp_pool) > 0 and n_proc > 0)
                else []
            )
            untyped_batch = (
                untyped_elut_pool.sample(rng, n_elut_untyped)
                if (untyped_elut_pool is not None and n_elut_untyped > 0)
                else []
            )
            n_e1_req = 0 if ligand_epoch else min(n_elut_i, len(elut_i))
            if n_e1_req <= 0:
                elut_i_batch: list[Observation] = []
            elif elut_i_mono_div is not None and elut_i_multi_div is not None:
                if len(elut_i_mono_div) > 0 and len(elut_i_multi_div) > 0:
                    n_e1_m = max(1, min(n_e1_req, int(round(n_e1_req * float(elut_i_mono_frac)))))
                    n_e1_p = max(0, n_e1_req - n_e1_m)
                    elut_i_batch = elut_i_mono_div.sample(rng, n_e1_m) + elut_i_multi_div.sample(
                        rng, n_e1_p
                    )
                elif len(elut_i_mono_div) > 0:
                    elut_i_batch = elut_i_mono_div.sample(rng, n_e1_req)
                else:
                    elut_i_batch = elut_i_multi_div.sample(rng, n_e1_req)
            else:
                elut_i_batch = _draw_seq(elut_i, n_e1_req, rng, name="elut_i")
            if ligand_epoch:
                idx_i, idx_ii = ligand_epoch.indices(step)
                elut_i_batch = elut_i.materialize_indices(idx_i)
                elut_ii_batch = elut_ii.materialize_indices(idx_ii)
            raw_batch = (
                elut_i_batch
                + elut_ii_batch
                + untyped_batch
                + (
                    (
                        aff_qi_div.sample(rng, min(n_aff_qi, len(aff_qi_div)))
                        if aff_qi_div is not None and len(aff_qi_div) > 0
                        else _draw_seq(aff_quant_i, n_aff_qi, rng, name="aff_quant_i")
                    )
                    if n_aff_qi > 0
                    else []
                )
                + (
                    (
                        aff_li_div.sample(rng, min(n_aff_li, len(aff_li_div)))
                        if aff_li_div is not None and len(aff_li_div) > 0
                        else _draw_seq(aff_qual_i, n_aff_li, rng, name="aff_qual_i")
                    )
                    if n_aff_li > 0
                    else []
                )
                + (
                    (
                        (
                            aff_qii_div.sample_blocks(
                                rng,
                                min(n_aff_qii, len(aff_qii_div)),
                                block_size=(
                                    int(aff_qii_block_size)
                                    if int(aff_qii_block_size) > 0
                                    else (4 if bool(use_multipass_recipe) else 1)
                                ),
                            )
                            if (int(aff_qii_block_size) > 1 or bool(use_multipass_recipe))
                            else aff_qii_div.sample(rng, min(n_aff_qii, len(aff_qii_div)))
                        )
                        if aff_qii_div is not None and len(aff_qii_div) > 0
                        else _draw_seq(aff_quant_ii, n_aff_qii, rng, name="aff_quant_ii")
                    )
                    if n_aff_qii > 0
                    else []
                )
                + (
                    (
                        aff_lii_div.sample(rng, min(n_aff_lii, len(aff_lii_div)))
                        if aff_lii_div is not None and len(aff_lii_div) > 0
                        else _draw_seq(aff_qual_ii, n_aff_lii, rng, name="aff_qual_ii")
                    )
                    if n_aff_lii > 0
                    else []
                )
                + (stab_pool.sample(rng, n_stab) if n_stab > 0 else [])
                + (tc_i_pool_eff.sample(rng, n_tc_i) if n_tc_i > 0 else [])
                + (tc_ii_pool_eff.sample(rng, n_tc_ii) if n_tc_ii > 0 else [])
                + (q1_proc_pool.sample(rng, n_proc) if n_proc > 0 else [])
                + mapp_batch
                + bulk_batch
                + aux_draws["raw_aux"]
            )
            # Smart cross-allele MS binding InfoNCE groups (pure Q0 pocket specificity)
            as_anchors = max(16, int(round(24 * aux_scale))) if batch_size >= 512 else 16
            as_negs = 20 if batch_size >= 512 else 16
            as_groups = (
                allele_swap_pool.sample_groups(
                    raw_batch, rng, anchors_per_class=as_anchors, negatives_per_anchor=as_negs
                )
                if run_aux_step
                else []
            )
            # Smart biologically grounded negatives: OTF proteome + balanced causal +
            # full-catalog pocket-scrambled binding & cross-class swaps (all cosine-decayed!)
            synth_aug, _ = synth_layerer.augment_batch(
                raw_batch, step=elut_step, total_steps=elut_total, rng=rng
            )
            synth_only = [r for r in synth_aug[len(raw_batch) :] if len(r.peptide) >= 5]
            batch = otf.augment_batch(
                raw_batch,
                rng,
                step=elut_step,
                total_steps=elut_total,
                include_uniform_elution=(sb_engine is None),
            )
            matched_parents = batch[: len(raw_batch)]
            batch, _ = causal_neg_gen.augment_batch(
                batch, step=elut_step, total_steps=elut_total, rng=rng
            )
            batch.extend(synth_only)
            if sb_engine is not None:
                eff_k_hard = 0
            else:
                _, eff_k_hard = otf.effective_counts(step=elut_step, total_steps=elut_total)
                hnm_every = max(1, int(hard_decoy_every_k_steps))
                do_mine_hard = (hnm_every <= 1) or (((step - 1) % hnm_every) == 0)
                if eff_k_hard > 0:
                    if do_mine_hard:
                        if int(hard_decoy_shared_bank_size) > 0:
                            hard_mine_parents = list(matched_parents)
                        else:
                            hard_groups = otf.sample_hard_candidates(
                                matched_parents, rng, step=elut_step, total_steps=elut_total
                            )
                    else:
                        hard_cache_parents = list(matched_parents)
            focal_g = 0.0 if elut_step < int(0.30 * elut_total) else 1.5

        mhc_pre_batch = (
            rng.sample(mhc_catalog, min(32, len(mhc_catalog)))
            if (run_aux_step and mhc_catalog and float(stg["mhc_pretrain_weight"]) > 0.0)
            else []
        )
        teacher_batch: list[TeacherDistillRecord] = (
            teacher_pool.sample(rng, int(teacher_distill_batch_size))
            if (
                run_aux_step
                and teacher_pool is not None
                and len(teacher_pool) > 0
                and stg["enable_q0"]
            )
            else []
        )
        indirect_ms_batch = (
            indirect_ms_sampler.sample_bundle(rng)
            if (run_aux_step and indirect_ms_sampler is not None and stg["enable_elution"])
            else None
        )
        indirect_assay_batch = (
            indirect_assay_sampler.sample_bundle(rng)
            if (run_aux_step and indirect_assay_sampler is not None and stg["enable_q0"])
            else None
        )
        fast_peptide_ms_rows: list[Observation] = []
        n_fp_req = int(fast_peptide_ms_batch_size)
        if n_fp_req > 0:
            n_fp_bulk_pos = (
                min(len(bulk_pool), max(1, int(round(n_fp_req * 0.14))))
                if len(bulk_pool) > 0
                else 0
            )
            if n_fp_bulk_pos > 0:
                fp_bulk_pos = bulk_pool.sample(rng, n_fp_bulk_pos)
                fast_peptide_ms_rows.extend(
                    otf.augment_batch(fp_bulk_pos, rng, step=elut_step, total_steps=elut_total)
                )
            n_fp_rt = (
                min(len(w11_rt_pool), max(0, int(round(n_fp_req * 0.24))))
                if len(w11_rt_pool) > 0
                else 0
            )
            if n_fp_rt > 0:
                fast_peptide_ms_rows.extend(w11_rt_pool.sample(rng, n_fp_rt))
            n_fp_im = (
                min(len(w11_im_pool), max(0, int(round(n_fp_req * 0.24))))
                if len(w11_im_pool) > 0
                else 0
            )
            if n_fp_im > 0:
                fast_peptide_ms_rows.extend(w11_im_pool.sample(rng, n_fp_im))
            n_fp_ms1_h = (
                min(len(w10_ms1_pos), len(w10_ms1_neg), max(0, int(round(n_fp_req * 0.05))))
                if (w10_ms1_pos and w10_ms1_neg)
                else 0
            )
            if n_fp_ms1_h > 0:
                fast_peptide_ms_rows.extend(
                    _draw_seq(w10_ms1_pos, n_fp_ms1_h, rng, name="fp_ms1_p")
                )
                fast_peptide_ms_rows.extend(
                    _draw_seq(w10_ms1_neg, n_fp_ms1_h, rng, name="fp_ms1_n")
                )
        shared_bank_cpu = (
            sb_engine.build_collated_bank(
                batch,
                model,
                random.Random(int(seed) * 1_000_039 + int(step)),
                step=step,
                total_steps=steps,
                pin_memory=train_exec_plan.pin_memory,
                training=True,
            )
            if (sb_engine is not None and stg["enable_elution"])
            else None
        )
        collated_batch_cpu = None
        fast_peptide_ms_collated_cpu = None
        apc_cswap_collated_cpu = None
        if bool(use_tensor_collation) and is_v8:
            from presto.data.tensor_batch import collate_observations_to_v8_batch

            # When not mining new hard decoys on GPU this step, fold cached hard decoys right
            # inside the CPU worker and pre-collate the entire batch asynchronously!
            if eff_k_hard > 0 and hard_cache_parents and not hard_mine_parents and not hard_groups:
                cached_decoys_cpu, _ = otf.sample_cached_hard_decoys(
                    hard_cache_parents,
                    random.Random(int(seed) * 1_000_003 + int(step)),
                    k_hard_override=eff_k_hard,
                )
                batch.extend(cached_decoys_cpu)
                hard_cache_parents = []
            if not hard_mine_parents and not hard_groups:
                collated_batch_cpu = collate_observations_to_v8_batch(
                    batch,
                    model,
                    receptors=("CD8", "CD4", "coreceptor_independent"),
                    compute_receptors=True,
                    training=True,
                    pin_memory=train_exec_plan.pin_memory,
                )
            if fast_peptide_ms_rows and float(fast_peptide_ms_weight) > 0.0:
                fast_peptide_ms_collated_cpu = collate_observations_to_v8_batch(
                    fast_peptide_ms_rows,
                    model,
                    receptors=(),
                    compute_receptors=False,
                    training=True,
                    pin_memory=train_exec_plan.pin_memory,
                )
            if run_aux_step:
                from presto.training.train_v8 import (
                    _prepare_apc_contrast_pairs,
                    _prepare_coreceptor_swap_rows,
                )

                apc_p_cpu, apc_c_cpu, _ = (
                    _prepare_apc_contrast_pairs(apc_batch) if apc_batch else ([], [], [])
                )
                csw_cpu = (
                    _prepare_coreceptor_swap_rows(batch)
                    if (
                        stg["enable_tcell"]
                        and float(coreceptor_swap_weight) > 0.0
                        and not hard_mine_parents
                        and not hard_groups
                    )
                    else []
                )
                comb_cpu = apc_p_cpu + apc_c_cpu + csw_cpu
                if comb_cpu:
                    apc_cswap_collated_cpu = collate_observations_to_v8_batch(
                        comb_cpu,
                        model,
                        receptors=(),
                        compute_receptors=False,
                        training=True,
                        pin_memory=train_exec_plan.pin_memory,
                    )
        return {
            "stg": stg,
            "batch": batch,
            "collated_batch": collated_batch_cpu,
            "shared_bank_batch": shared_bank_cpu,
            "as_groups": as_groups,
            "hard_groups": hard_groups,
            "hard_mine_parents": hard_mine_parents,
            "hard_cache_parents": hard_cache_parents,
            "eff_k_hard": int(eff_k_hard),
            "apc_batch": apc_batch,
            "apc_cswap_collated": apc_cswap_collated_cpu,
            "focal_g": float(focal_g),
            "mhc_pre_batch": mhc_pre_batch,
            "dia_dda_batch": dia_dda_batch,
            "nested_batch": nested_batch,
            "qad_batch": qad_batch,
            "teacher_batch": teacher_batch,
            "indirect_ms_batch": indirect_ms_batch,
            "indirect_assay_batch": indirect_assay_batch,
            "fast_peptide_ms_rows": fast_peptide_ms_rows,
            "fast_peptide_ms_collated": fast_peptide_ms_collated_cpu,
            "run_aux_step": bool(run_aux_step),
            "aux_weight_mult": float(min(aux_k, 4)) if run_aux_step else 0.0,
            "rng_state": rng.getstate(),
        }

    def _run_gpu_step(step: int, payload: dict[str, Any], wait_ms: float) -> None:
        nonlocal last_stage_id, micro_cap
        stg = payload["stg"]
        batch = payload["batch"]
        collated_batch = payload.get("collated_batch")
        shared_bank_batch = payload.get("shared_bank_batch")
        as_groups = payload["as_groups"]
        hard_groups = payload["hard_groups"]
        hard_mine_parents = payload.get("hard_mine_parents") or []
        hard_cache_parents = payload.get("hard_cache_parents") or []
        eff_k_hard = int(payload["eff_k_hard"])
        apc_batch = payload["apc_batch"]
        apc_cswap_collated = payload.get("apc_cswap_collated")
        focal_g = float(payload["focal_g"])
        mhc_pre_batch = payload["mhc_pre_batch"]
        dia_dda_batch = payload["dia_dda_batch"]
        nested_batch = payload["nested_batch"]
        qad_batch = payload["qad_batch"]
        teacher_batch = payload["teacher_batch"]
        indirect_ms_batch = payload.get("indirect_ms_batch")
        indirect_assay_batch = payload.get("indirect_assay_batch")
        fast_peptide_ms_rows = payload.get("fast_peptide_ms_rows") or []
        fast_peptide_ms_collated = payload.get("fast_peptide_ms_collated")
        aux_w_mult = float(payload.get("aux_weight_mult", 1.0))
        step_rng_state = payload["rng_state"]

        if step == start_step + 1:
            from presto.data.integrity_gates import (
                audit_assembled_batch_integrity,
                format_step0_endpoint_truth_table,
            )

            cov = summarize_batch_input_output_coverage(
                batch,
                apc_rows=apc_batch,
                indirect_ms_batch=indirect_ms_batch,
                indirect_assay_batch=indirect_assay_batch,
            )
            corpus_manifest["step1_input_output_coverage"] = cov
            active_in = {k: v for k, v in cov["input_coverage"].items() if v > 0}
            inactive_in = [k for k, v in cov["input_coverage"].items() if v == 0]
            print(
                f"[v6] Step-{step} Input/Output Coverage Receipt: "
                f"rows={cov['total_rows']} endpoints={len(cov['endpoint_counts'])} "
                f"active_inputs={active_in} zero_inputs={inactive_in} "
                f"indirect={cov['indirect_batches']}",
                flush=True,
            )
            step_audit = audit_assembled_batch_integrity(
                batch,
                has_tcr_infonce=bool(float(tcr_infonce_weight) > 0.0 and stg["enable_tcr"]),
                strict_bce_negatives=True,
                strict_scale_free_groups=False,
            )
            corpus_manifest["step1_label_integrity"] = step_audit
            print(format_step0_endpoint_truth_table(step_audit), flush=True)

        if stg["stage_id"] != last_stage_id and progressive_curriculum:
            prev_stg_id = last_stage_id
            last_stage_id = int(stg["stage_id"])
            if stage_anchor is not None and prev_stg_id == 2 and last_stage_id == 3 and is_v8:
                n_anc = stage_anchor.snapshot(model)
                print(
                    f"[v6] Snapshotted Stage-2 Q0 anchor ({n_anc} tensors, w={stage_anchor_weight})",  # noqa: E501
                    flush=True,
                )
            print(
                f"[v6] >>> Progressive Stage {stg['stage_id']}: {stg['stage_name']} "
                f"(step={step}/{steps}, q14_lr_scale={stg['q14_lr_scale']}, "
                f"ms_lr_scale={stg.get('ms_dedicated_lr_scale', stg['q14_lr_scale'])}, "
                f"q0={stg['enable_q0']}, elut={stg['enable_elution']}, "
                f"tc={stg['enable_tcell']}, tcr={stg['enable_tcr']})",
                flush=True,
            )

        cur_lr = compute_v8_lr(
            step,
            total_steps=steps,
            lr=lr,
            warmup_steps=warmup_steps,
            lr_schedule=str(lr_schedule),
            min_lr_ratio=0.05,
            wsd_decay_frac=float(wsd_decay_frac),
        )
        for pg in opt.param_groups:
            gtag = pg.get("group_tag")
            if gtag == "q14_anchor":
                tag_scale = float(stg["q14_lr_scale"])
            elif gtag == "ms_dedicated":
                tag_scale = float(stg.get("ms_dedicated_lr_scale", stg["q14_lr_scale"]))
            else:
                tag_scale = 1.0
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0)) * tag_scale

        eff_cswap_w = (float(coreceptor_swap_weight) * aux_w_mult) if stg["enable_tcell"] else 0.0
        eff_tcr_w = (float(tcr_infonce_weight) * aux_w_mult) if stg["enable_tcr"] else 0.0
        if float(binder_reg_entropy_weight) > 0.0:
            frac_s = float(step) / float(max(1, steps))
            ent_sf = max(0.0, min(0.95, float(binder_reg_entropy_start_frac)))
            ent_ramp = min(1.0, max(0.0, (frac_s - ent_sf) / 0.35))
            eff_bind_ent_w = float(binder_reg_entropy_weight) * ent_ramp
        else:
            eff_bind_ent_w = 0.0
        if float(teacher_distill_weight) > 0.0 and teacher_batch:
            if str(teacher_distill_schedule) == "cosine_decay":
                prog_td = min(1.0, float(step) / float(max(1, steps)))
                td_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog_td))
            else:
                td_mult = 1.0
            eff_td_w = float(teacher_distill_weight) * td_mult
        else:
            eff_td_w = 0.0

        t_s = time.monotonic()
        if eff_k_hard > 0 and hard_mine_parents and int(hard_decoy_shared_bank_size) > 0:
            hard_decoys, _ = otf.select_hard_decoys_shared_bank(
                model,
                hard_mine_parents,
                random.Random(int(seed) * 1_000_033 + int(step)),
                shared_bank_size=int(hard_decoy_shared_bank_size),
                prefilter_topk=int(hard_decoy_prefilter_topk),
                amp_bfloat16=can_bf16,
                amp_float16=use_fp16_cuda,
                chunk_size=micro_cap,
                k_hard_override=eff_k_hard,
            )
            batch.extend(hard_decoys)
        elif eff_k_hard > 0 and hard_groups:
            hard_decoys, _ = otf.select_hard_decoys(
                model,
                hard_groups,
                amp_bfloat16=can_bf16,
                amp_float16=use_fp16_cuda,
                chunk_size=micro_cap,
                k_hard_override=eff_k_hard,
            )
            batch.extend(hard_decoys)
        elif eff_k_hard > 0 and hard_cache_parents:
            cached_decoys, _ = otf.sample_cached_hard_decoys(
                hard_cache_parents,
                random.Random(int(seed) * 1_000_003 + int(step)),
                k_hard_override=eff_k_hard,
            )
            batch.extend(cached_decoys)
        ligand_counts = (
            ligand_epoch.verify(step, batch, otf.excluded_il_keys) if ligand_epoch else None
        )
        if bool(use_tensor_collation) and is_v8 and collated_batch is None:
            from presto.data.tensor_batch import collate_observations_to_v8_batch

            collated_batch = collate_observations_to_v8_batch(
                batch,
                model,
                receptors=("CD8", "CD4", "coreceptor_independent"),
                compute_receptors=True,
                training=True,
                pin_memory=train_exec_plan.pin_memory,
            )
        if hw_profile.device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(hw_profile.device_index)
        metrics: dict[str, float] = {}
        for _oom_try in range(6):
            micro_cap = micro_ctrl.micro_cap
            step_exec_plan = (
                train_exec_plan.with_sb_skip_ckpt_budget(micro_ctrl.sb_skip_ckpt_budget)
                if _oom_try == 0
                else train_exec_plan.backoff_for_oom(_oom_try)
            )
            try:
                if is_v8:
                    metrics = train_step_v8(
                        model,
                        opt,
                        batch,
                        neg_focal_gamma=focal_g,
                        elution_listwise_weight=0.25,
                        quant_pairwise_weight=float(quant_pairwise_weight),
                        docking_loss_weight=0.25,
                        tcell_rank_weight=0.15,
                        core_align_weight=float(core_align_weight),
                        pres_residual_l2_weight=float(pres_residual_l2_weight),
                        binder_reg_entropy_weight=eff_bind_ent_w,
                        binder_reg_entropy_open_only=bool(binder_reg_entropy_open_only),
                        split_affinity_by_class=bool(split_affinity_by_class),
                        tobit_beta_nll=float(tobit_beta_nll),
                        ms_physics_direct_weight=float(ms_physics_direct_weight),
                        tcell_mod_l2_weight=float(tcell_mod_l2_weight),
                        aff_offset_l2_weight=float(aff_offset_l2_weight),
                        enzyme_contrast_weight=float(enzyme_contrast_weight) * aux_w_mult,
                        nested_sister_pairs=nested_batch,
                        nested_consistency_weight=float(nested_consistency_weight) * aux_w_mult,
                        nested_kd_weight=float(nested_kd_weight),
                        nested_register_kl_weight=float(nested_register_kl_weight),
                        quant_allele_diff_pairs=qad_batch,
                        quant_allele_diff_weight=float(quant_allele_diff_weight) * aux_w_mult,
                        teacher_distill_records=teacher_batch,
                        teacher_distill_weight=eff_td_w * aux_w_mult,
                        teacher_ba_weight=float(teacher_ba_weight),
                        teacher_el_weight=float(teacher_el_weight),
                        teacher_core_weight=float(teacher_core_weight),
                        teacher_proc_weight=float(teacher_proc_weight),
                        apc_contrast_rows=apc_batch,
                        apc_contrast_weight=0.30 * aux_w_mult,
                        allele_swap_groups=as_groups,
                        allele_swap_weight=allele_swap_weight * aux_w_mult,
                        allele_swap_temperature=allele_swap_temperature,
                        allele_swap_margin=allele_swap_margin,
                        coreceptor_swap_weight=eff_cswap_w,
                        tcr_infonce_weight=eff_tcr_w,
                        mhc_pretrain_inputs=mhc_pre_batch,
                        mhc_pretrain_weight=float(stg["mhc_pretrain_weight"]) * aux_w_mult,
                        dia_dda_pairs=dia_dda_batch,
                        dia_dda_weight=float(stg["dia_dda_weight"]) * aux_w_mult,
                        indirect_ms_batch=indirect_ms_batch,
                        indirect_ms_config=(
                            indirect_ms_cfg if indirect_ms_cfg.any_enabled else None
                        ),
                        indirect_assay_batch=indirect_assay_batch,
                        indirect_assay_config=(
                            indirect_assay_cfg if indirect_assay_cfg.any_enabled else None
                        ),
                        fast_peptide_ms_rows=fast_peptide_ms_rows,
                        fast_peptide_ms_collated=fast_peptide_ms_collated,
                        fast_peptide_ms_weight=float(fast_peptide_ms_weight),
                        apc_cswap_collated=apc_cswap_collated,
                        stage_anchor=stage_anchor if stg["stage_id"] >= 3 else None,
                        stage_anchor_weight=(
                            float(stage_anchor_weight) if stg["stage_id"] >= 3 else 0.0
                        ),
                        micro_batch_max_rows=micro_cap,
                        use_bf16=can_bf16,
                        use_fp16=use_fp16_cuda,
                        grad_scaler=grad_scaler,
                        famo_balancer=famo if stg["enable_elution"] else None,
                        collated_batch=collated_batch,
                        shared_bank_batch=shared_bank_batch,
                        shared_bank_engine=sb_engine,
                        execution_plan=step_exec_plan,
                    )
                else:
                    metrics = train_step_v6(
                        model,
                        opt,
                        batch,
                        neg_focal_gamma=focal_g,
                        elution_listwise_weight=0.25,
                        quant_pairwise_weight=0.35,
                        docking_loss_weight=0.25,
                        tcell_rank_weight=0.15,
                        pres_residual_l2_weight=(
                            0.02 if arch_variant == "v5_biophys_fixed" else 0.0
                        ),
                        ms_response_elution_l2_weight=0.02,
                        apc_contrast_rows=apc_batch,
                        apc_contrast_weight=0.30,
                        allele_swap_groups=as_groups,
                        allele_swap_weight=allele_swap_weight,
                        allele_swap_temperature=allele_swap_temperature,
                        allele_swap_margin=allele_swap_margin,
                        micro_batch_max_rows=micro_cap,
                        use_bf16=can_bf16,
                        famo_balancer=famo,
                    )
                break
            except (torch.OutOfMemoryError, RuntimeError) as _oom_ex:
                if (
                    not isinstance(_oom_ex, torch.OutOfMemoryError)
                    and "out of memory" not in str(_oom_ex).lower()
                ):
                    raise
                opt.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                prev_cap = micro_cap
                new_cap = micro_ctrl.on_oom(batch_rows=len(batch))
                print(
                    f"[v6] OOM at step={step} micro_cap={prev_cap} -> backing off to "
                    f"micro_cap={new_cap} (oom_count={micro_ctrl.oom_count}, "
                    f"sb_pair={train_exec_plan.backoff_for_oom(_oom_try + 1).sb_pair_chunk_size})",
                    flush=True,
                )
                if new_cap == prev_cap and _oom_try >= 2:
                    raise
        else:
            raise RuntimeError(f"Exhausted all OOM retries at step {step}")
        step_vram_pk = (
            torch.cuda.max_memory_allocated(hw_profile.device_index) / (1024**3)
            if hw_profile.device_type == "cuda"
            else 0.0
        )
        prev_cap = micro_ctrl.micro_cap
        prev_sb_skip = micro_ctrl.sb_skip_ckpt_budget
        micro_cap = micro_ctrl.on_step_ok(
            peak_vram_gb=step_vram_pk,
            total_vram_gb=vram_gb,
            batch_rows=len(batch),
            micro_batches=int(metrics.get("micro_batches", 1.0)),
        )
        if micro_cap != prev_cap or micro_ctrl.sb_skip_ckpt_budget != prev_sb_skip:
            print(
                f"[v6] AIMD micro_cap {prev_cap}->{micro_cap} "
                f"sb_skip_ckpt {prev_sb_skip}->{micro_ctrl.sb_skip_ckpt_budget} "
                f"(peak_vram={step_vram_pk:.1f}/{vram_gb:.1f}GB, rows={len(batch)})",
                flush=True,
            )
        ema.update(model)
        dt_s = time.monotonic() - t_s
        if ligand_epoch and ligand_counts is not None:
            if not metrics.get("gnorm", 0.0) > 0:
                raise RuntimeError(f"Missing gradient at exact ligand step {step}")
            ligand_epoch.commit(step, ligand_counts, dt_s)

        if step == 1 or step % 25 == 0 or step == steps:
            vram_pk = step_vram_pk
            t_rec = {
                "run_id": run_id,
                "step": step,
                "stage": stg["stage_name"],
                "lr": round(cur_lr, 7),
                "s_per_step": round(dt_s, 2),
                "prefetch_wait_ms": round(wait_ms, 1),
                "batch_rows": len(batch),
                "micro_cap": int(micro_cap),
                "vram_gb": round(vram_pk, 2),
                **{k: round(v, 4) for k, v in metrics.items()},
            }
            with telem_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(t_rec) + "\n")
            if step in (1, 10, 25) or step % 100 == 0 or step == steps:
                fw = famo.weights()
                fw_aff = (
                    fw.get("affinity_i", 0.0) + fw.get("affinity_ii", 0.0)
                    if "affinity_ii" in fw
                    else fw.get("affinity", 0.0)
                )
                sb_str = (
                    f" sb={int(metrics['sb_k_neg'])}:1"
                    f"(Up={int(metrics.get('sb_u_pair', 0))},"
                    f"Upr={int(metrics.get('sb_u_pres', 0))},"
                    f"nce={metrics.get('loss_sb_infonce', 0.0):.2f},"
                    f"h={int(metrics.get('sb_hard_assigned', 0))})"
                    if metrics.get("sb_k_neg", 0.0) > 0.0
                    else ""
                )
                print(
                    f"[v6] step={step:4d}/{steps} [{stg['stage_name']}] "
                    f"loss={metrics['loss_total']:.4f} "
                    f"elut={metrics.get('loss_elution', 0.0):.4f} "
                    f"aff={metrics.get('loss_affinity', 0.0):.4f} "
                    f"stab={metrics.get('loss_stability', 0.0):.4f} "
                    f"tc={metrics.get('loss_tcell', 0.0):.4f} "
                    f"dd={metrics.get('loss_dia_dda_contrast', 0.0):.3f} "
                    f"asI={metrics.get('loss_allele_swap_I', 0.0):.3f} "
                    f"asII={metrics.get('loss_allele_swap_II', 0.0):.3f} "
                    f"fw(e/a/s/t)={fw.get('elution', 0):.2f}/{fw_aff:.2f}/"
                    f"{fw.get('stability', 0):.2f}/{fw.get('tcell', 0):.2f}"
                    f"{sb_str} "
                    f"s/step={dt_s:.2f} wait={wait_ms:.0f}ms "
                    f"rows={len(batch)} vram={vram_pk:.1f}GB",
                    flush=True,
                )

        if step == start_step + 1 and compile_cache_dir is not None and bool(use_torch_compile):
            # Persist fresh Inductor/Triton compile cache on Modal Volume right after Step 1
            # so sibling or follow-up containers skip the ~3 min cold compile!
            _sync_cache_dir(compile_cache_dir)

        # Periodic Spot/preemption safety checkpoint every 100 steps (in addition to eval steps)
        if step % 100 == 0 and step % eval_every_steps != 0 and step != steps:
            ckpt_p = out_dir / "last.pt"
            ckpt_rng_mid = random.Random()
            ckpt_rng_mid.setstate(step_rng_state)
            save_v6_checkpoint(
                ckpt_p,
                step=step,
                run_id=run_id,
                run_name=run_name,
                size_preset=size_preset,
                model_config=asdict(model_cfg),
                model=model,
                optimizer=opt,
                famo=famo,
                rng=ckpt_rng_mid,
                val_history=val_hist,
                ema=ema,
            )
            _sync([telem_path, ckpt_p])

        if step % eval_every_steps == 0 or step == steps:
            opt.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Save & sync trained checkpoint BEFORE running evaluation suites so a downstream
            # eval probe error can never discard hours of trained weights!
            ckpt_p = out_dir / "last.pt"
            ckpt_rng_pre = random.Random()
            ckpt_rng_pre.setstate(step_rng_state)
            save_v6_checkpoint(
                ckpt_p,
                step=step,
                run_id=run_id,
                run_name=run_name,
                size_preset=size_preset,
                model_config=asdict(model_cfg),
                model=model,
                optimizer=opt,
                famo=famo,
                rng=ckpt_rng_pre,
                val_history=val_hist,
                ema=ema,
            )
            _sync([telem_path, ckpt_p])
            with ema.swap(model):
                v_rec = evaluate_v6_suites(
                    model,
                    aff_val=aff_val,
                    hl_val=hl_val,
                    tc_val=tc_val,
                    ppv_suite=ppv_suite,
                    allele_cat=allele_cat,
                    step_num=step,
                    include_999=(step % 2000 == 0 or step == steps),
                    chunk_size=128,
                    q1_proc_val=q1_proc_val,
                    cross_species_val=xsp_val_rows,
                    expanded_stability_val=exp_stab_val_rows,
                    val_history=val_hist,
                    corpus_manifest=corpus_manifest,
                )
                if use_wave10_shards:
                    from presto.training.isolated_assay_eval import _safe_auroc, _safe_spearman

                    w10_probes: dict[str, Any] = {}
                    model.eval()
                    with torch.no_grad():

                        def _score_val_rows(
                            vrows: list[Observation], cap: int = 1024
                        ) -> list[float]:
                            sub = vrows[:cap]
                            preds_out: list[float] = []
                            for i0 in range(0, len(sub), 256):
                                ch = sub[i0 : i0 + 256]
                                fb = model.forward_batch(ch, compute_receptors=False)
                                preds_out.extend(
                                    fb["primary_values"].detach().float().cpu().tolist()
                                )
                            return preds_out

                        if w10_ms1_val:
                            m_sub = w10_ms1_val[:1024]
                            m_p = _score_val_rows(m_sub, cap=1024)
                            m_y = [float(r.value or 0.0) for r in m_sub]
                            au = _safe_auroc(np.asarray(m_y), np.asarray(m_p))
                            if au is not None:
                                w10_probes["ms1_val_auroc"] = round(float(au), 4)
                            obs_idx = [
                                i
                                for i, r in enumerate(m_sub)
                                if (r.provenance or {}).get("ms1_intensity_z") is not None
                            ]
                            if len(obs_idx) >= 10:
                                sp_m = _safe_spearman(
                                    np.asarray(
                                        [
                                            float((m_sub[i].provenance or {})["ms1_intensity_z"])
                                            for i in obs_idx
                                        ]
                                    ),
                                    np.asarray([m_p[i] for i in obs_idx]),
                                )
                                if sp_m is not None:
                                    w10_probes["ms1_val_intensity_spearman"] = round(float(sp_m), 4)
                        if w10_yeast_val:
                            y_ex = [
                                r
                                for r in w10_yeast_val
                                if r.qualifier == "=" and r.value is not None
                            ]
                            for cls_tag, ds_list in (
                                ("I", ("holec_2025_sct_class1_yeast",)),
                                (
                                    "II",
                                    (
                                        "huisman_2023_peptide_display_mhc2",
                                        "huisman_2022_pathogen_scmhc2",
                                    ),
                                ),
                            ):
                                y_sub = [r for r in y_ex if r.source in ds_list][:1024]
                                if len(y_sub) >= 10:
                                    yp = _score_val_rows(y_sub, cap=1024)
                                    yy = [float(r.value or 0.0) for r in y_sub]
                                    sp_y = _safe_spearman(np.asarray(yy), np.asarray(yp))
                                    if sp_y is not None:
                                        w10_probes[f"yeast_{cls_tag}_spearman"] = round(
                                            float(sp_y), 4
                                        )
                        if w10_nk_val:
                            for rec_eps, tag in (
                                (
                                    ("pmhc_quantity:nk_nkg2a_cd94", "pmhc_quantity:nk_klrc1_klrd1"),
                                    "nkg2a",
                                ),
                                (
                                    ("pmhc_quantity:nk_nkg2c_cd94", "pmhc_quantity:nk_klrc2_klrd1"),
                                    "nkg2c",
                                ),
                            ):
                                n_sub = [r for r in w10_nk_val if r.endpoint in rec_eps][:1024]
                                if len(n_sub) >= 10:
                                    np_p = _score_val_rows(n_sub, cap=1024)
                                    np_y = [float(r.value or 0.0) for r in n_sub]
                                    sp_n = _safe_spearman(np.asarray(np_y), np.asarray(np_p))
                                    if sp_n is not None:
                                        w10_probes[f"nk_{tag}_spearman"] = round(float(sp_n), 4)
                        _qa_val_src = w10_qabund_val or w11_val_obs
                        if _qa_val_src:
                            qa_sub = [
                                r for r in _qa_val_src if r.endpoint.startswith("elution_quantity:")
                            ][:1024]
                            if len(qa_sub) >= 10:
                                qp = _score_val_rows(qa_sub, cap=1024)
                                qy = [float(r.value or 0.0) for r in qa_sub]
                                sp_q = _safe_spearman(np.asarray(qy), np.asarray(qp))
                                if sp_q is not None:
                                    w10_probes["qabund_val_spearman"] = round(float(sp_q), 4)
                    v_rec["wave10_probes"] = w10_probes
                    print(f"[v6] step={step} Wave10 probes: {w10_probes}", flush=True)
                if use_wave11_shards and is_v8 and (w11_diadda_val or w11_phys_val):
                    from presto.training.isolated_assay_eval import _safe_spearman

                    w11_probes: dict[str, Any] = {}
                    model.eval()
                    with torch.no_grad():
                        if w11_diadda_val:
                            va_sub = w11_diadda_val[:1024]
                            va_peps = [p for p, _ in va_sub]
                            va_tgts = np.asarray([d for _, d in va_sub], dtype=np.float64)
                            dia_m = {
                                "acquisition_scheme": "dia",
                                "analyzer_family": "orbitrap_high_res",
                                "ion_mobility": "none",
                                "fragmentation_mode": "hcd",
                                "search_mode": "spectral_library_dia",
                            }
                            dda_m = {
                                "acquisition_scheme": "dda",
                                "analyzer_family": "orbitrap_high_res",
                                "ion_mobility": "none",
                                "fragmentation_mode": "hcd",
                                "search_mode": "hybrid",
                            }
                            dd_preds: list[float] = []
                            for i0 in range(0, len(va_peps), 256):
                                ch_p = va_peps[i0 : i0 + 256]
                                md, _ = model.predict_ms_intensity_component(
                                    ch_p, paradigm="dia", ms_assay=dia_m
                                )
                                ma, _ = model.predict_ms_intensity_component(
                                    ch_p, paradigm="dda", ms_assay=dda_m
                                )
                                dd_preds.extend((md - ma).detach().float().cpu().tolist())
                            sp_dd = _safe_spearman(va_tgts, np.asarray(dd_preds, dtype=np.float64))
                            if sp_dd is not None:
                                w11_probes["paired_dia_vs_dda_val_spearman"] = round(
                                    float(sp_dd), 4
                                )
                        from dataclasses import replace as _dc_replace

                        for ep_p, tag_p in (
                            ("ms_quantity:retention_time", "rt_val_within_run_spearman"),
                            ("ms_quantity:ion_mobility", "im_val_within_run_spearman"),
                        ):
                            by_r: dict[str, list[Observation]] = {}
                            by_r_unseen: dict[str, list[Observation]] = {}
                            for xr in w11_phys_val:
                                if xr.endpoint == ep_p:
                                    prov_x = xr.provenance or {}
                                    rg_k = str(prov_x.get("run_group_id") or xr.source)
                                    by_r.setdefault(rg_k, []).append(xr)
                                    if prov_x.get("unseen_study_val"):
                                        by_r_unseen.setdefault(rg_k, []).append(xr)
                            run_sps: list[float] = []
                            im_sq_errs: list[float] = []
                            im_nc_sps: list[float] = []
                            im_nc_sq_errs: list[float] = []
                            for r_rows in list(by_r.values())[:24]:
                                if len(r_rows) < 10:
                                    continue
                                r_sub = r_rows[:256]
                                fb_p = model.forward_batch(r_sub, compute_receptors=False)
                                pv = fb_p["primary_mu"].detach().float().cpu().numpy()
                                yv = np.asarray([float(x.value or 0.0) for x in r_sub])
                                sp_r = _safe_spearman(yv, pv)
                                if sp_r is not None:
                                    run_sps.append(float(sp_r))
                                if ep_p == "ms_quantity:ion_mobility":
                                    im_sq_errs.extend(((pv - yv) ** 2).tolist())
                                    # Also measure missing-charge generalization on identical rows!
                                    r_nc = [
                                        _dc_replace(
                                            x,
                                            provenance={
                                                k: v
                                                for k, v in (x.provenance or {}).items()
                                                if k != "precursor_charge"
                                            },
                                        )
                                        for x in r_sub
                                    ]
                                    pv_nc = (
                                        model.forward_batch(r_nc, compute_receptors=False)[
                                            "primary_mu"
                                        ]
                                        .detach()
                                        .float()
                                        .cpu()
                                        .numpy()
                                    )
                                    sp_nc = _safe_spearman(yv, pv_nc)
                                    if sp_nc is not None:
                                        im_nc_sps.append(float(sp_nc))
                                    im_nc_sq_errs.extend(((pv_nc - yv) ** 2).tolist())
                            if run_sps:
                                w11_probes[tag_p] = round(float(np.mean(run_sps)), 4)
                            if im_sq_errs:
                                w11_probes["im_val_rmse_inv_k0"] = round(
                                    float(np.sqrt(np.mean(im_sq_errs))), 4
                                )
                            if im_nc_sps:
                                w11_probes["im_val_no_charge_spearman"] = round(
                                    float(np.mean(im_nc_sps)), 4
                                )
                            if im_nc_sq_errs:
                                w11_probes["im_val_no_charge_rmse_inv_k0"] = round(
                                    float(np.sqrt(np.mean(im_nc_sq_errs))), 4
                                )
                            if ep_p == "ms_quantity:retention_time" and by_r_unseen:
                                uns_sps: list[float] = []
                                for r_rows in list(by_r_unseen.values())[:24]:
                                    if len(r_rows) < 10:
                                        continue
                                    r_sub = r_rows[:256]
                                    pv = (
                                        model.forward_batch(r_sub, compute_receptors=False)[
                                            "primary_mu"
                                        ]
                                        .detach()
                                        .float()
                                        .cpu()
                                        .numpy()
                                    )
                                    yv = np.asarray([float(x.value or 0.0) for x in r_sub])
                                    sp_u = _safe_spearman(yv, pv)
                                    if sp_u is not None:
                                        uns_sps.append(float(sp_u))
                                if uns_sps:
                                    w11_probes["rt_unseen_study_val_spearman"] = round(
                                        float(np.mean(uns_sps)), 4
                                    )
                    v_rec["wave11_probes"] = w11_probes
                    print(f"[v6] step={step} Wave11 probes: {w11_probes}", flush=True)
                if (
                    is_v8
                    and indirect_ms_val_bundle is not None
                    and not indirect_ms_val_bundle.is_empty
                ):
                    from presto.training.indirect_ms_intensity import (
                        evaluate_v8_indirect_ms_suite,
                    )

                    ims_eval = evaluate_v8_indirect_ms_suite(
                        model, indirect_ms_val_bundle, chunk_size=256
                    )
                    v_rec["indirect_ms_val"] = ims_eval
                    _ws = ims_eval.get("within_sample") or {}
                    _pd = ims_eval.get("perturbation_delta") or {}
                    _mp = ims_eval.get("monoallelic_presentation") or {}
                    print(
                        f"[v6] step={step} #243 indirect MS val: "
                        f"ws_rho={_ws.get('median_spearman', float('nan')):.4f} "
                        f"ndcg20={_ws.get('median_ndcg@20', float('nan')):.4f} "
                        f"(n={_ws.get('n_samples', 0)}) "
                        f"pert_rho={_pd.get('spearman', float('nan')):.4f} "
                        f"(n={_pd.get('n_pairs', 0)}) "
                        f"mono_auc={_mp.get('auroc', float('nan')):.4f}",
                        flush=True,
                    )
                if (
                    is_v8
                    and indirect_assay_val_bundle is not None
                    and not indirect_assay_val_bundle.is_empty
                ):
                    from presto.training.indirect_assay_objectives import (
                        evaluate_v8_indirect_assay_suite,
                    )

                    ias_eval = evaluate_v8_indirect_assay_suite(
                        model, indirect_assay_val_bundle, chunk_size=256
                    )
                    v_rec["indirect_assay_val"] = ias_eval
                    _pr_dd = (ias_eval.get("processing") or {}).get("double_diff") or {}
                    _pr_sub = (ias_eval.get("processing") or {}).get("same_substrate") or {}
                    _ye_ws = (ias_eval.get("yeast_display") or {}).get("within_sample") or {}
                    _ye_dd = (ias_eval.get("yeast_display") or {}).get("double_diff") or {}
                    _nk_ws = (ias_eval.get("nk_receptor") or {}).get("within_sample") or {}
                    _nk_dd = (ias_eval.get("nk_receptor") or {}).get("double_diff") or {}
                    print(
                        f"[v6] step={step} #278 indirect assay val: "
                        f"proc(sub_rho={_pr_sub.get('spearman', float('nan')):.3f}, "
                        f"dd_rho={_pr_dd.get('spearman', float('nan')):.3f}) "
                        f"yeast(ws_rho={_ye_ws.get('median_spearman', float('nan')):.3f}, "
                        f"dd_rho={_ye_dd.get('spearman', float('nan')):.3f}) "
                        f"nk(ws_rho={_nk_ws.get('median_spearman', float('nan')):.3f}, "
                        f"dd_rho={_nk_dd.get('spearman', float('nan')):.3f})",
                        flush=True,
                    )
                if is_v8 and apc_contrast_val:
                    from presto.training.train_v8 import evaluate_v8_apc_contrast_suite

                    apc_val_res = evaluate_v8_apc_contrast_suite(
                        model, apc_contrast_val, max_rows=4_096, batch_size=256
                    )
                    v_rec["apc_contrast_val"] = apc_val_res
                    _p2_auroc = apc_val_res.get("p2_pro_vs_ala_auroc")
                    _p2_gap = apc_val_res.get("p2_ala_minus_pro_pred_gap")
                    _p2_str = (
                        f" p2_a_vs_p_auroc={_p2_auroc:.4f} p2_gap={_p2_gap:+.4f}"
                        if _p2_auroc is not None and _p2_gap is not None
                        else ""
                    )
                    print(
                        f"[v6] step={step} held-out APC contrast val: "
                        f"n={apc_val_res.get('n_pairs', 0)} "
                        f"rho={apc_val_res.get('spearman', float('nan')):.4f} "
                        f"r={apc_val_res.get('pearson', float('nan')):.4f} "
                        f"rmse={apc_val_res.get('rmse_log2_fc', float('nan')):.4f} "
                        f"sign={apc_val_res.get('sign_accuracy_ge_0_5', float('nan')):.3f} "
                        f"nonzero={apc_val_res.get('frac_nonzero_pred_delta', float('nan')):.3f}"
                        f"{_p2_str}",
                        flush=True,
                    )
                if is_v8 and hasattr(model, "presentation_physics_summary"):
                    phys_sum = model.presentation_physics_summary()
                    v_rec["presentation_physics"] = phys_sum
                    print(
                        f"[v6] step={step} presentation loading physics (nM): {phys_sum}",
                        flush=True,
                    )
                if v_rec.get("expanded_stability_val"):
                    print(
                        f"[v6] step={step} expanded stability val (n>100): "
                        f"{v_rec['expanded_stability_val']}",
                        flush=True,
                    )
                if is_v8 and v16_native_stability_val:
                    from presto.training.isolated_assay_eval import evaluate_native_stability_panel

                    ns_res = evaluate_native_stability_panel(
                        model, v16_native_stability_val, batch_size=256
                    )
                    if ns_res:
                        v_rec["v16_native_stability_val"] = ns_res
                        print(
                            f"[v6] step={step} v16 native stability val: {ns_res}",
                            flush=True,
                        )
                if is_v8 and v16_nonoverlap_cls2_ba_val:
                    from presto.training.isolated_assay_eval import (
                        evaluate_nonoverlap_binding_panel,
                    )

                    no_c2 = evaluate_nonoverlap_binding_panel(
                        model, v16_nonoverlap_cls2_ba_val, batch_size=256
                    )
                    if no_c2:
                        v_rec["v16_nonoverlap_cls2_ba_val"] = no_c2
                        print(
                            f"[v6] step={step} v16 non-overlap Class II BA "
                            f"(0% NetMHCIIpan4.3, n_exact={no_c2.get('n_exact', 0)}, "
                            f"peps={no_c2.get('n_unique_peptides_exact', 0)}): "
                            f"rho={no_c2.get('spearman')} rmse={no_c2.get('rmse_log10_nm')} "
                            f"auroc500={no_c2.get('auroc_500nm')} "
                            f"auprc500={no_c2.get('auprc_500nm')}",
                            flush=True,
                        )
                if is_v8 and (v16_native_cls1_ba_val or v16_native_cls2_ba_val):
                    from presto.training.isolated_assay_eval import (
                        evaluate_nonoverlap_binding_panel,
                    )

                    if v16_native_cls1_ba_val:
                        nat_c1 = evaluate_nonoverlap_binding_panel(
                            model, v16_native_cls1_ba_val, batch_size=256
                        )
                        if nat_c1:
                            v_rec["v16_native_cls1_ba_val"] = nat_c1
                            print(
                                f"[v6] step={step} v16 Large-N Class I BA "
                                f"(n_exact={nat_c1.get('n_exact', 0)}, "
                                f"alleles={nat_c1.get('n_unique_alleles_exact', 0)}): "
                                f"rho={nat_c1.get('spearman')} rmse={nat_c1.get('rmse_log10_nm')} "
                                f"auroc500={nat_c1.get('auroc_500nm')}",
                                flush=True,
                            )
                    if v16_native_cls2_ba_val:
                        nat_c2 = evaluate_nonoverlap_binding_panel(
                            model, v16_native_cls2_ba_val, batch_size=256
                        )
                        if nat_c2:
                            v_rec["v16_native_cls2_ba_val"] = nat_c2
                            print(
                                f"[v6] step={step} v16 Large-N Class II BA "
                                f"(n_exact={nat_c2.get('n_exact', 0)}, "
                                f"alleles={nat_c2.get('n_unique_alleles_exact', 0)}): "
                                f"rho={nat_c2.get('spearman')} rmse={nat_c2.get('rmse_log10_nm')} "
                                f"auroc500={nat_c2.get('auroc_500nm')}",
                                flush=True,
                            )
                if is_v8 and (v16_native_tcell_i_val or v16_native_tcell_ii_val):
                    from presto.training.isolated_assay_eval import evaluate_native_tcell_panel

                    if v16_native_tcell_i_val:
                        tc1_nat = evaluate_native_tcell_panel(
                            model, v16_native_tcell_i_val, batch_size=256
                        )
                        if tc1_nat:
                            v_rec["v16_native_tcell_i_val"] = tc1_nat
                            print(
                                f"[v6] step={step} v16 Large-N Class I T-cell "
                                f"(n={tc1_nat.get('n_total', 0)}, "
                                f"fams={tc1_nat.get('n_families', 0)}): "
                                f"macro_auroc={tc1_nat.get('macro_auroc')} "
                                f"macro_auprc={tc1_nat.get('macro_auprc')}",
                                flush=True,
                            )
                    if v16_native_tcell_ii_val:
                        tc2_nat = evaluate_native_tcell_panel(
                            model, v16_native_tcell_ii_val, batch_size=256
                        )
                        if tc2_nat:
                            v_rec["v16_native_tcell_ii_val"] = tc2_nat
                            print(
                                f"[v6] step={step} v16 Large-N Class II T-cell "
                                f"(n={tc2_nat.get('n_total', 0)}, "
                                f"fams={tc2_nat.get('n_families', 0)}): "
                                f"macro_auroc={tc2_nat.get('macro_auroc')} "
                                f"macro_auprc={tc2_nat.get('macro_auprc')}",
                                flush=True,
                            )
                if is_v8 and (v16_largen_elut_i_suite or v16_largen_elut_ii_suite):
                    from presto.training.isolated_assay_eval import evaluate_largen_elution_suite

                    if v16_largen_elut_i_suite:
                        el1_nat = evaluate_largen_elution_suite(
                            model, v16_largen_elut_i_suite, batch_size=1024
                        )
                        if el1_nat:
                            v_rec["v16_largen_elution_i_val"] = el1_nat
                            print(
                                f"[v6] step={step} v16 Large-N Class I Elution 1:99 "
                                f"(n_pos={el1_nat.get('n_pos', 0)}/"
                                f"{el1_nat.get('n_alleles', 0)}al): "
                                f"ppv99={el1_nat.get('ppv_1to99_pres')} "
                                f"top0.1%={el1_nat.get('ppv_top0_1pct_pres')} "
                                f"auprc={el1_nat.get('auprc_pres')} "
                                f"phys={el1_nat.get('ppv_1to99_physics')}",
                                flush=True,
                            )
                    if v16_largen_elut_ii_suite:
                        el2_nat = evaluate_largen_elution_suite(
                            model, v16_largen_elut_ii_suite, batch_size=1024
                        )
                        if el2_nat:
                            v_rec["v16_largen_elution_ii_val"] = el2_nat
                            print(
                                f"[v6] step={step} v16 Large-N Class II Elution 1:99 "
                                f"(n_pos={el2_nat.get('n_pos', 0)}/"
                                f"{el2_nat.get('n_alleles', 0)}al): "
                                f"ppv99={el2_nat.get('ppv_1to99_pres')} "
                                f"top0.1%={el2_nat.get('ppv_top0_1pct_pres')} "
                                f"auprc={el2_nat.get('auprc_pres')} "
                                f"phys={el2_nat.get('ppv_1to99_physics')}",
                                flush=True,
                            )
                if is_v8 and (v16_ma_elut_i_suite or v16_ma_elut_ii_suite):
                    from presto.training.isolated_assay_eval import (
                        evaluate_multiallele_elution_suite,
                    )

                    if v16_ma_elut_i_suite:
                        ma1_nat = evaluate_multiallele_elution_suite(
                            model, v16_ma_elut_i_suite, batch_size=512
                        )
                        if ma1_nat:
                            v_rec["v16_multiallele_elution_i_val"] = ma1_nat
                            print(
                                f"[v6] step={step} v16 Multi-Allele Class I Elution 1:99 "
                                f"(n_pos={ma1_nat.get('n_pos', 0)}/"
                                f"{ma1_nat.get('n_bags', 0)}bags): "
                                f"ppv99={ma1_nat.get('ppv_1to99_pres')} "
                                f"top0.1%={ma1_nat.get('ppv_top0_1pct_pres')} "
                                f"auprc={ma1_nat.get('auprc_pres')} "
                                f"pos_mu={ma1_nat.get('mean_pos_pres_logit')} "
                                f"w1={ma1_nat.get('mean_top1_allele_resp')} "
                                f"loc={ma1_nat.get('locus_resp_share')}",
                                flush=True,
                            )
                    if v16_ma_elut_ii_suite:
                        ma2_nat = evaluate_multiallele_elution_suite(
                            model, v16_ma_elut_ii_suite, batch_size=512
                        )
                        if ma2_nat:
                            v_rec["v16_multiallele_elution_ii_val"] = ma2_nat
                            print(
                                f"[v6] step={step} v16 Multi-Allele Class II Elution 1:99 "
                                f"(n_pos={ma2_nat.get('n_pos', 0)}/"
                                f"{ma2_nat.get('n_bags', 0)}bags): "
                                f"ppv99={ma2_nat.get('ppv_1to99_pres')} "
                                f"top0.1%={ma2_nat.get('ppv_top0_1pct_pres')} "
                                f"auprc={ma2_nat.get('auprc_pres')} "
                                f"pos_mu={ma2_nat.get('mean_pos_pres_logit')} "
                                f"w1={ma2_nat.get('mean_top1_allele_resp')} "
                                f"loc={ma2_nat.get('locus_resp_share')}",
                                flush=True,
                            )
                if is_v8 and (v16_disjoint_tcell_i_val or v16_disjoint_tcell_ii_val):
                    from presto.training.isolated_assay_eval import evaluate_native_tcell_panel

                    if v16_disjoint_tcell_i_val:
                        tc1_disj = evaluate_native_tcell_panel(
                            model, v16_disjoint_tcell_i_val, batch_size=256
                        )
                        if tc1_disj:
                            v_rec["v16_disjoint_tcell_i_val"] = tc1_disj
                    if v16_disjoint_tcell_ii_val:
                        tc2_disj = evaluate_native_tcell_panel(
                            model, v16_disjoint_tcell_ii_val, batch_size=256
                        )
                        if tc2_disj:
                            v_rec["v16_disjoint_tcell_ii_val"] = tc2_disj
                if is_v8 and (v16_disjoint_elut_i_suite or v16_disjoint_elut_ii_suite):
                    from presto.training.isolated_assay_eval import evaluate_largen_elution_suite

                    if v16_disjoint_elut_i_suite:
                        el1_disj = evaluate_largen_elution_suite(
                            model, v16_disjoint_elut_i_suite, batch_size=1024
                        )
                        if el1_disj:
                            v_rec["v16_disjoint_elution_i_val"] = el1_disj
                    if v16_disjoint_elut_ii_suite:
                        el2_disj = evaluate_largen_elution_suite(
                            model, v16_disjoint_elut_ii_suite, batch_size=1024
                        )
                        if el2_disj:
                            v_rec["v16_disjoint_elution_ii_val"] = el2_disj
                if is_v8 and (v16_disjoint_ma_elut_i_suite or v16_disjoint_ma_elut_ii_suite):
                    from presto.training.isolated_assay_eval import (
                        evaluate_multiallele_elution_suite,
                    )

                    if v16_disjoint_ma_elut_i_suite:
                        ma1_disj = evaluate_multiallele_elution_suite(
                            model, v16_disjoint_ma_elut_i_suite, batch_size=512
                        )
                        if ma1_disj:
                            v_rec["v16_disjoint_multiallele_elution_i_val"] = ma1_disj
                    if v16_disjoint_ma_elut_ii_suite:
                        ma2_disj = evaluate_multiallele_elution_suite(
                            model, v16_disjoint_ma_elut_ii_suite, batch_size=512
                        )
                        if ma2_disj:
                            v_rec["v16_disjoint_multiallele_elution_ii_val"] = ma2_disj
                if is_v8 and structural_registers_val:
                    from presto.training.train_v8 import evaluate_v8_structural_registers

                    sreg_res = evaluate_v8_structural_registers(
                        model, structural_registers_val, batch_size=128
                    )
                    v_rec["v16_structural_registers_val"] = sreg_res
                    print(
                        f"[v6] step={step} v16 held-out PDB registers: "
                        f"n={sreg_res.get('n_total', 0)} "
                        f"combined={sreg_res.get('combined_exact_acc', 0.0):.4f} "
                        f"cls1={sreg_res.get('class1_exact_acc')} "
                        f"(n={sreg_res.get('class1_n', 0)}) "
                        f"cls2={sreg_res.get('class2_exact_acc')} "
                        f"cls2_nt={sreg_res.get('class2_nontethered_exact_acc')} "
                        f"(n={sreg_res.get('class2_nontethered_n', 0)})",
                        flush=True,
                    )
                if is_v8 and cys_gate_binders_val:
                    from presto.training.train_v8 import evaluate_v8_cysteine_debiasing_gate

                    cys_res = evaluate_v8_cysteine_debiasing_gate(
                        model, cys_gate_binders_val, batch_size=256
                    )
                    v_rec["cysteine_debiasing_gate"] = cys_res
                    _pn = cys_res.get("pres_neutrality") or {}
                    print(
                        f"[v6] step={step} #282 Cysteine gate (n={cys_res.get('n_binders', 0)}, "
                        f"cys={cys_res.get('n_cys', 0)}): "
                        f"Pres_inv={cys_res.get('pres_protocol_invariance_max_abs_diff', 0.0):.1e} "
                        f"Pres_ratio={_pn.get('cys_top25_enrichment_ratio')} "
                        f"Pres_auroc={_pn.get('cys_auroc')} "
                        f"MS_unalk_vs_tcep={cys_res.get('ms_obs_unalk_minus_alk_tcep_cys_delta')} "
                        f"MS_unalk_vs_lysis={cys_res.get('ms_obs_unalk_minus_alk_lysis_cys_delta')}",
                        flush=True,
                    )
            v_rec["stage_name"] = stg["stage_name"]
            v_rec["amp_mode"] = amp_mode_str
            v_rec["eval_ema"] = True
            v_rec["run_id"] = run_id
            v_rec["run_name"] = run_name
            v_rec["arch_variant"] = arch_variant
            v_rec["seed"] = seed
            v_rec["size_preset"] = size_preset
            v_rec["params"] = n_params
            v_rec["backend"] = backend
            v_rec["observed_gpu"] = gpu_name
            v_rec["sota_scoreboard"] = compute_sota_scoreboard(v_rec)
            v_rec["biological_causality"] = compute_biological_causality_scorecard(v_rec)
            val_hist.append(v_rec)
            v_rec["stage_interference"] = compute_stage_interference_report(val_hist)
            print(
                format_sota_summary_line(
                    v_rec["sota_scoreboard"],
                    v_rec["stage_interference"],
                    v_rec["biological_causality"],
                ),
                flush=True,
            )
            with val_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(v_rec) + "\n")
            ckpt_p = out_dir / "last.pt"
            ckpt_rng = random.Random()
            ckpt_rng.setstate(step_rng_state)
            save_v6_checkpoint(
                ckpt_p,
                step=step,
                run_id=run_id,
                run_name=run_name,
                size_preset=size_preset,
                model_config=asdict(model_cfg),
                model=model,
                optimizer=opt,
                famo=famo,
                rng=ckpt_rng,
                val_history=val_hist,
                ema=ema,
            )
            _sync([telem_path, val_path, ckpt_p])

    with (
        _training_attention(disable_cudnn_sdpa=disable_cudnn_sdpa),
        StepPrefetcher(range(start_step + 1, steps + 1), _build_cpu_step, maxsize=2) as prefetcher,
    ):
        for step, payload, wait_ms in prefetcher:
            _run_gpu_step(step, payload, wait_ms)

    stream_cov = summarize_stream_telemetry(
        {
            "class1_elution_ms_mono": elut_i_mono_div,
            "class1_elution_ms_multi": elut_i_multi_div,
            "class2_elution_ms": elut_ii_div["all_any"] if elut_ii_div is not None else None,
            "class2_elution_ms_mono_short": (
                elut_ii_div["mono_short"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_mono_long": (
                elut_ii_div["mono_long"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_all_short": (
                elut_ii_div["all_short"] if elut_ii_div is not None else None
            ),
            "class2_elution_ms_all_long": (
                elut_ii_div["all_long"] if elut_ii_div is not None else None
            ),
            "class1_quantitative_affinity": aff_qi_div,
            "class1_qualitative_binding": aff_li_div,
            "class2_quantitative_affinity": aff_qii_div,
            "class2_qualitative_binding": aff_lii_div,
            "untyped_elution_ms": untyped_elut_pool,
            "peptide_mhc_stability": stab_pool,
            "class1_tcell_response": tc_i_pool,
            "class2_tcell_response": tc_ii_pool,
            "paired_tcr_recognition": tc_paired_pool,
            "antigen_processing_cleavage": q1_proc_pool,
            "bulk_proteomics_digests": bulk_pool,
            "apc_perturbation_contrasts": apc_pool,
            "yeast_display_binding": yeast_pool,
            "nk_receptor_binding": nk_pool,
            "quantitative_ms_abundance": (
                qabund_pool if len(qabund_pool) > 0 else w11_run_deck_pool
            ),
            "ms_retention_time": w11_rt_pool,
            "ms_ion_mobility": w11_im_pool,
            "paired_dia_vs_dda_ms": w11_diadda_pool,
            "pdb_crystal_registers": crystal_pool,
            "class2_nested_set_pairs": nested_sampler,
            "cross_allele_affinity_pairs_i": qad_sampler_i,
            "cross_allele_affinity_pairs_ii": qad_sampler_ii,
        }
    )
    distinct_row_coverage: dict[str, dict[str, float | int]] = {}
    if elut_i_mono_div is not None and elut_i_multi_div is not None:
        m_cov = stream_cov.get("class1_elution_ms_mono") or {}
        p_cov = stream_cov.get("class1_elution_ms_multi") or {}
        tot_r = int(m_cov.get("total_rows", 0)) + int(p_cov.get("total_rows", 0))
        tot_d = int(m_cov.get("total_draws", 0)) + int(p_cov.get("total_draws", 0))
        uniq_r = int(m_cov.get("unique_rows_seen", 0)) + int(p_cov.get("unique_rows_seen", 0))
        distinct_row_coverage["class1_elution_ms"] = {
            "pool_rows": tot_r,
            "total_draws": tot_d,
            "unique_rows_seen": uniq_r,
            "overall_epochs": round(float(tot_d) / float(tot_r), 4) if tot_r > 0 else 0.0,
            "unique_coverage_pct": (
                round(100.0 * float(uniq_r) / float(tot_r), 2) if tot_r > 0 else 0.0
            ),
        }
    if elut_ii_div is not None:
        e2_tot = len(elut_ii_div["all_any"])
        e2_draws = sum(
            int((stream_cov.get(k) or {}).get("total_draws", 0))
            for k in (
                "class2_elution_ms",
                "class2_elution_ms_mono_short",
                "class2_elution_ms_mono_long",
                "class2_elution_ms_all_short",
                "class2_elution_ms_all_long",
            )
        )
        e2_uniq = elut_ii_div["all_any"].shared_unique_rows_seen()
        if e2_uniq is None:
            e2_uniq = min(
                e2_tot,
                sum(
                    int((stream_cov.get(k) or {}).get("unique_rows_seen", 0))
                    for k in ("class2_elution_ms_all_short", "class2_elution_ms_all_long")
                ),
            )
        distinct_row_coverage["class2_elution_ms"] = {
            "pool_rows": int(e2_tot),
            "total_draws": int(e2_draws),
            "unique_rows_seen": int(e2_uniq),
            "overall_epochs": round(float(e2_draws) / float(e2_tot), 4) if e2_tot > 0 else 0.0,
            "unique_coverage_pct": (
                round(100.0 * float(e2_uniq) / float(e2_tot), 2) if e2_tot > 0 else 0.0
            ),
        }
    for _sk, _sv in stream_cov.items():
        if _sk.startswith(("class1_elution_ms_", "class2_elution_ms")):
            continue
        _tr = int(_sv.get("total_rows", 0))
        _td = int(_sv.get("total_draws", 0))
        if _tr <= 0 and _td <= 0:
            continue
        _ur = int(_sv.get("unique_rows_seen", 0))
        distinct_row_coverage[_sk] = {
            "pool_rows": _tr,
            "total_draws": _td,
            "unique_rows_seen": _ur,
            "overall_epochs": float(_sv.get("overall_epochs", 0.0)),
            "unique_coverage_pct": float(_sv.get("unique_coverage_pct", 0.0)),
        }
    if ligand_epoch:
        distinct_row_coverage.update(ligand_epoch.stream_coverage())
    if distinct_row_coverage:
        _cov_brief = " | ".join(
            (
                f"{k}={v['unique_rows_seen']:,}/{v['pool_rows']:,}"
                f"({v['unique_coverage_pct']:.1f}%, {v['total_draws']:,}d)"
            )
            for k, v in distinct_row_coverage.items()
            if k
            in (
                "class1_elution_ms",
                "class2_elution_ms",
                "class1_quantitative_affinity",
                "class2_quantitative_affinity",
                "peptide_mhc_stability",
                "bulk_proteomics_digests",
            )
        )
        print(f"[v6] Distinct-row coverage: {_cov_brief}", flush=True)

    summary = {
        "run_id": run_id,
        "run_name": run_name,
        "arch_variant": arch_variant,
        "corpus_manifest": corpus_manifest,
        "backend": backend,
        "requested_gpu": REQUESTED_GPU,
        "observed_gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "size_preset": size_preset,
        "model_config": asdict(model_cfg) if is_v8 else arch_dims,
        "arch_dims": arch_dims,
        "params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "micro_cap": micro_cap,
        "auto_resumed_from_step": start_step if did_auto_resume else 0,
        **({"ligand_epoch": ligand_epoch.report()} if ligand_epoch else {}),
        "cyclic_epoch_sampling": bool(cyclic_epoch_sampling),
        "scale_aux_with_batch_size": bool(scale_aux_with_batch_size),
        "aux_batch_scale": round(aux_scale, 3),
        "cyclic_deck_coverage": cyclic_decks.summary() if cyclic_decks is not None else None,
        "stream_coverage_telemetry": stream_cov,
        "distinct_row_coverage": distinct_row_coverage,
        "elapsed_sec": round(time.monotonic() - t_train, 1),
        "final_val": val_hist[-1] if val_hist else None,
        "val_history": val_hist,
    }
    sum_p = out_dir / "summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _sync([telem_path, val_path, sum_p, out_dir / "last.pt"])
    return summary


@app.local_entrypoint()
def main(
    run_name: str = "V6_unified_6mod",
    size_preset: str = "M_5.3M",
    steps: int = 3000,
    batch_size: int = 128,
    lr: float = 3e-4,
    warmup_steps: int = 200,
    eval_every_steps: int = 500,
    seed: int = 42,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
    local_data_dir: str = "",
    sync_volume: bool = True,
    resume_from: str = "",
    auto_resume: bool = False,
    warm_start_from: str = "",
    use_thymic_tolerance: bool = False,
    arch_variant: str = "v5_biophys_fixed",
    pool_cap_mode: str = "auto",
    allele_swap_weight: float = 0.06,
    allele_swap_temperature: float = 0.50,
    allele_swap_margin: float = 1.5,
    q1_parquet_name: str = "wave9b_q1_direct_cleavage_v1.parquet",
    apc_batch_size: int = 32,
    apc_stratify_by_target: bool = False,
    pocket_lr_mult: float = 2.5,
    pocket_weight_decay: float = 0.0,
    use_wave10_shards: bool = False,
    use_wave11_shards: bool = False,
    progressive_curriculum: bool = False,
    stage_fracs: str = "0.05,0.17,0.54,0.12,0.12",
    stage1b_mhc_weight: float = 0.0,
    coreceptor_swap_weight: float = 0.08,
    tcr_infonce_weight: float = 0.15,
    use_fp16_amp: bool = True,
    unified_famo: bool = False,
    parent_length_fraction: float = 0.55,
    hard_pool_size: int = 24,
    k_hard_final: int = 2,
    use_class2_short_curriculum: bool = False,
    use_crystal_registers: bool = False,
    core_align_weight: float = 0.0,
    protected_core_famo: bool = False,
    dedicated_ms_encoder: bool = False,
    detach_q5_upstream: bool = False,
    stage_anchor_weight: float = 0.0,
    distinct_binding_assay_heads: bool = False,
    use_core_groove_contact: bool = False,
    use_dense_shift_scan: bool = False,
    groove_conditioned_contact: bool = False,
    max_scan_shifts: int = 24,
    use_dual_processing: bool = False,
    anchor_pinned_bulge: bool = False,
    unified_register_priors: bool = False,
    groove_grid_per_chain: int = 32,
    groove_grid_mode: str = "resample",
    q5_tcr_kir_rim: bool = False,
    direct_pocket_bilinear: bool = False,
    physical_mz_im: bool = False,
    balanced_wave11_phys: bool = False,
    groove_topology_dropout_p: float = 0.0,
    pres_wt_delta_bound: float = 0.0,
    topology_split_presentation: bool = False,
    pres_wt_delta_bound_open: float = 0.0,
    topology_gated_aff_offset: bool = False,
    aff_fluor_open_bound: float = 0.5,
    aff_offset_l2_weight: float = 0.0,
    register_free_energy_mode: str = "",
    readout_mode: str = "split_linear",
    use_ms_biophys_protocol: bool = False,
    bag_agg_mode: str = "logmeanexp",
    presentation_binding_model: str = "linear",
    loading_half_max_kd_nm_init: float = 500.0,
    nonspecific_binding_kd_nm: float = 0.0,
    pres_kd_nonbinder_cap: float = 0.0,
    separate_nk_head: bool = False,
    sequence_pos_encoding: str = "sinusoidal",
    discrete_terminus_mode: str = "none",
    ms_encoder_mode: str = "default",
    groove_3d_contact_bias: bool = False,
    groove_cross_layers: int = 1,
    use_qk_norm: bool = False,
    use_rmsnorm: bool = False,
    dropout: float = 0.1,
    tcr_pep_surface_mode: str = "default",
    core_relative_pfr_pos: bool = False,
    pfr_pos_mode: str = "default",
    register_preserving_presentation: bool = False,
    core_relative_recognition: bool = False,
    mixed_affinity_dispersion: bool = False,
    apply_curated_band_intervals: bool = False,
    coupled_boltzmann_kd: bool = False,
    boltzmann_kd_residual_bound: float = 0.0,
    boltzmann_em_energy: bool = False,
    boltzmann_detached_geom: bool = False,
    flank_dropout_p: float = 0.0,
    direct_bilinear_rank: int = 16,
    openness_gated_direct_bilinear: bool = False,
    topology_gated_stab_offset: bool = False,
    use_lean_aligned_encoder: bool = False,
    use_streamlined_groove_surface: bool = False,
    thermodynamic_half_life_anchor: bool = False,
    half_life_kinetic_residual_bound: float = 1.5,
    thermodynamic_thermal_anchor: bool = False,
    thermal_residual_bound: float = 15.0,
    recog_supply_anchor: bool = False,
    recog_peptide_tcr_surface: bool = False,
    recog_pep_surface_bound: float = 0.0,
    nested_consistency_weight: float = 0.0,
    nested_kd_weight: float = 1.0,
    nested_register_kl_weight: float = 1.0,
    nested_batch_pairs: int = 24,
    binder_reg_entropy_weight: float = 0.0,
    binder_reg_entropy_start_frac: float = 0.25,
    binder_reg_entropy_open_only: bool = False,
    split_affinity_by_class: bool = False,
    tobit_beta_nll: float = 0.5,
    quant_allele_diff_weight: float = 0.0,
    quant_allele_diff_pairs_i: int = 12,
    quant_allele_diff_pairs_ii: int = 24,
    quant_allele_diff_hard_frac: float = 0.65,
    aff_qii_block_size: int = 0,
    ms_physics_direct_weight: float = 0.0,
    enable_teacher_heads: bool = False,
    teacher_distill_shard: str = "",
    teacher_distill_weight: float = 0.0,
    teacher_distill_schedule: str = "cosine_decay",
    teacher_distill_batch_size: int = 64,
    teacher_ba_weight: float = 1.0,
    teacher_el_weight: float = 1.0,
    teacher_core_weight: float = 1.0,
    teacher_proc_weight: float = 0.5,
    teacher_names_csv: str = "netmhcpan_4_2,netmhciipan_4_3,mhcflurry_2,pepsickle",
    pres_residual_l2_weight: float = 0.0,
    tcell_mod_l2_weight: float = 0.0,
    boost_cls2_ba: bool = False,
    quant_pairwise_weight: float = 0.35,
    enzyme_contrast_weight: float = 0.10,
    k_hard_cls2_max: int = -1,
    class2_parent_length_fraction: float = 0.0,
    monoallelic_cls2_warmup_frac: float = 0.0,
    tcr_paired_batch_size: int = 16,
    init_structural_priors: bool = False,
    stratified_primary_sampling: bool = True,
    primary_stratify_mode: str = "exogenous",
    primary_stratify_power: float = 0.70,
    class1_quant_stratify_power: float = 0.0,
    elut_i_mono_frac: float = 0.35,
    cyclic_epoch_sampling: bool = True,
    scale_aux_with_batch_size: bool = True,
    use_untyped_elution_ms: bool = True,
    strict_shard_accounting: bool = True,
    k_uniform_decoys: int = 4,
    k_uniform_final_decoys: int = 4,
    exact_ligand_batch_size: int = 0,
    hard_decoy_every_k_steps: int = 1,
    hard_decoy_shared_bank_size: int = 0,
    hard_decoy_prefilter_topk: int = 0,
    use_source_expression: bool = False,
    source_expression_matched_dropout: float = 0.50,
    use_multipass_recipe: bool = True,
    use_torch_compile: bool = False,
    torch_compile_mode: str = "default",
    pairformer_d_pair: int = 32,
    pairformer_n_layers: int = 3,
    bidirectional_rounds: int = 2,
    sinkhorn_iters: int = 5,
    openness_gated_pres_ctx: bool = False,
    use_mechanistic_erap_module: bool = False,
    wide_flank_conv: bool = False,
    separate_lab_digestion: bool = False,
    conformer_kernel_size: int = 0,
    aux_every_k_steps: int = 1,
    fast_peptide_ms_batch_size: int = 0,
    fast_peptide_ms_weight: float = 0.35,
    use_tensor_collation: bool = False,
    use_shared_bank_negatives: bool = False,
    shared_bank_k_neg: int = 50,
    shared_bank_hard_k: int = 8,
    shared_bank_size: int = 56,
    shared_bank_disjoint_sets: int = 500,
    optimizer_type: str = "adamw",
    adam_beta2: float = 0.999,
    bilinear_lr_mult: float = -1.0,
    bilinear_weight_decay: float = 0.0,
    muon_momentum: float = 0.95,
    muon_lr_mult: float = 1.0,
    lr_schedule: str = "cosine",
    wsd_decay_frac: float = 0.25,
    unified_corpus_dir: str = "",
    corpus_vol_dir: str = "",
    wave11_vol_dir: str = "",
    hitlist_export_dir: str = "",
    supplement_corpus_dir: str = "",
    protected_embargo_file: str = "",
    exclude_predicted_restriction: bool = True,
    max_reference_year: int = 0,
    include_unknown_reference_year: bool = False,
    indirect_ms_offset_tobit_weight: float = 0.0,
    indirect_ms_bulk_same_protein_weight: float = 0.0,
    indirect_ms_mhc_same_protein_weight: float = 0.0,
    indirect_ms_rank_weight: float = 0.0,
    indirect_ms_huber_weight: float = 0.0,
    indirect_ms_rank_gauss_weight: float = 0.0,
    indirect_ms_double_diff_weight: float = 0.0,
    indirect_ms_asymmetric_lod_weight: float = 0.0,
    indirect_proc_same_substrate_weight: float = 0.0,
    indirect_proc_rank_weight: float = 0.0,
    indirect_proc_rank_gauss_weight: float = 0.0,
    indirect_proc_double_diff_weight: float = 0.0,
    indirect_yeast_offset_weight: float = 0.0,
    indirect_yeast_rank_weight: float = 0.0,
    indirect_yeast_rank_gauss_weight: float = 0.0,
    indirect_yeast_double_diff_weight: float = 0.0,
    indirect_nk_rank_weight: float = 0.0,
    indirect_nk_rank_gauss_weight: float = 0.0,
    indirect_nk_double_diff_weight: float = 0.0,
    dedup_indirect_raw_streams: bool = True,
    disable_cudnn_sdpa: bool = False,
) -> None:
    res = run_presto_v6.remote(
        run_name=run_name,
        size_preset=size_preset,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        warmup_steps=warmup_steps,
        eval_every_steps=eval_every_steps,
        seed=seed,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        pocket_rank=pocket_rank,
        pocket_hidden=pocket_hidden,
        local_data_dir=local_data_dir,
        sync_volume=sync_volume,
        resume_from=resume_from,
        auto_resume=auto_resume,
        warm_start_from=warm_start_from,
        use_thymic_tolerance=use_thymic_tolerance,
        arch_variant=arch_variant,
        pool_cap_mode=pool_cap_mode,
        allele_swap_weight=allele_swap_weight,
        allele_swap_temperature=allele_swap_temperature,
        allele_swap_margin=allele_swap_margin,
        q1_parquet_name=q1_parquet_name,
        apc_batch_size=apc_batch_size,
        apc_stratify_by_target=apc_stratify_by_target,
        pocket_lr_mult=pocket_lr_mult,
        pocket_weight_decay=pocket_weight_decay,
        use_wave10_shards=use_wave10_shards,
        use_wave11_shards=use_wave11_shards,
        progressive_curriculum=progressive_curriculum,
        stage_fracs=stage_fracs,
        stage1b_mhc_weight=stage1b_mhc_weight,
        coreceptor_swap_weight=coreceptor_swap_weight,
        tcr_infonce_weight=tcr_infonce_weight,
        use_fp16_amp=use_fp16_amp,
        unified_famo=unified_famo,
        parent_length_fraction=parent_length_fraction,
        hard_pool_size=hard_pool_size,
        k_hard_final=k_hard_final,
        use_class2_short_curriculum=use_class2_short_curriculum,
        use_crystal_registers=use_crystal_registers,
        core_align_weight=core_align_weight,
        protected_core_famo=protected_core_famo,
        dedicated_ms_encoder=dedicated_ms_encoder,
        detach_q5_upstream=detach_q5_upstream,
        stage_anchor_weight=stage_anchor_weight,
        distinct_binding_assay_heads=distinct_binding_assay_heads,
        use_core_groove_contact=use_core_groove_contact,
        use_dense_shift_scan=use_dense_shift_scan,
        groove_conditioned_contact=groove_conditioned_contact,
        max_scan_shifts=max_scan_shifts,
        use_dual_processing=use_dual_processing,
        anchor_pinned_bulge=anchor_pinned_bulge,
        unified_register_priors=unified_register_priors,
        groove_grid_per_chain=groove_grid_per_chain,
        groove_grid_mode=groove_grid_mode,
        q5_tcr_kir_rim=q5_tcr_kir_rim,
        direct_pocket_bilinear=direct_pocket_bilinear,
        physical_mz_im=physical_mz_im,
        balanced_wave11_phys=balanced_wave11_phys,
        groove_topology_dropout_p=groove_topology_dropout_p,
        pres_wt_delta_bound=pres_wt_delta_bound,
        topology_split_presentation=topology_split_presentation,
        pres_wt_delta_bound_open=pres_wt_delta_bound_open,
        topology_gated_aff_offset=topology_gated_aff_offset,
        aff_fluor_open_bound=aff_fluor_open_bound,
        aff_offset_l2_weight=aff_offset_l2_weight,
        register_free_energy_mode=register_free_energy_mode,
        readout_mode=readout_mode,
        use_ms_biophys_protocol=use_ms_biophys_protocol,
        bag_agg_mode=bag_agg_mode,
        presentation_binding_model=presentation_binding_model,
        loading_half_max_kd_nm_init=loading_half_max_kd_nm_init,
        nonspecific_binding_kd_nm=nonspecific_binding_kd_nm,
        pres_kd_nonbinder_cap=pres_kd_nonbinder_cap,
        separate_nk_head=separate_nk_head,
        sequence_pos_encoding=sequence_pos_encoding,
        discrete_terminus_mode=discrete_terminus_mode,
        ms_encoder_mode=ms_encoder_mode,
        groove_3d_contact_bias=groove_3d_contact_bias,
        groove_cross_layers=groove_cross_layers,
        use_qk_norm=use_qk_norm,
        use_rmsnorm=use_rmsnorm,
        dropout=dropout,
        tcr_pep_surface_mode=tcr_pep_surface_mode,
        core_relative_pfr_pos=core_relative_pfr_pos,
        pfr_pos_mode=pfr_pos_mode,
        register_preserving_presentation=register_preserving_presentation,
        core_relative_recognition=core_relative_recognition,
        mixed_affinity_dispersion=mixed_affinity_dispersion,
        apply_curated_band_intervals=apply_curated_band_intervals,
        coupled_boltzmann_kd=coupled_boltzmann_kd,
        boltzmann_kd_residual_bound=boltzmann_kd_residual_bound,
        boltzmann_em_energy=boltzmann_em_energy,
        boltzmann_detached_geom=boltzmann_detached_geom,
        flank_dropout_p=flank_dropout_p,
        direct_bilinear_rank=direct_bilinear_rank,
        openness_gated_direct_bilinear=openness_gated_direct_bilinear,
        topology_gated_stab_offset=topology_gated_stab_offset,
        use_lean_aligned_encoder=use_lean_aligned_encoder,
        use_streamlined_groove_surface=use_streamlined_groove_surface,
        thermodynamic_half_life_anchor=thermodynamic_half_life_anchor,
        half_life_kinetic_residual_bound=half_life_kinetic_residual_bound,
        thermodynamic_thermal_anchor=thermodynamic_thermal_anchor,
        thermal_residual_bound=thermal_residual_bound,
        recog_supply_anchor=recog_supply_anchor,
        recog_peptide_tcr_surface=recog_peptide_tcr_surface,
        recog_pep_surface_bound=recog_pep_surface_bound,
        nested_consistency_weight=nested_consistency_weight,
        nested_kd_weight=nested_kd_weight,
        nested_register_kl_weight=nested_register_kl_weight,
        nested_batch_pairs=nested_batch_pairs,
        binder_reg_entropy_weight=binder_reg_entropy_weight,
        binder_reg_entropy_start_frac=binder_reg_entropy_start_frac,
        binder_reg_entropy_open_only=binder_reg_entropy_open_only,
        split_affinity_by_class=split_affinity_by_class,
        tobit_beta_nll=tobit_beta_nll,
        quant_allele_diff_weight=quant_allele_diff_weight,
        quant_allele_diff_pairs_i=quant_allele_diff_pairs_i,
        quant_allele_diff_pairs_ii=quant_allele_diff_pairs_ii,
        quant_allele_diff_hard_frac=quant_allele_diff_hard_frac,
        aff_qii_block_size=aff_qii_block_size,
        ms_physics_direct_weight=ms_physics_direct_weight,
        enable_teacher_heads=enable_teacher_heads,
        teacher_distill_shard=teacher_distill_shard,
        teacher_distill_weight=teacher_distill_weight,
        teacher_distill_schedule=teacher_distill_schedule,
        teacher_distill_batch_size=teacher_distill_batch_size,
        teacher_ba_weight=teacher_ba_weight,
        teacher_el_weight=teacher_el_weight,
        teacher_core_weight=teacher_core_weight,
        teacher_proc_weight=teacher_proc_weight,
        teacher_names_csv=teacher_names_csv,
        pres_residual_l2_weight=pres_residual_l2_weight,
        tcell_mod_l2_weight=tcell_mod_l2_weight,
        boost_cls2_ba=boost_cls2_ba,
        quant_pairwise_weight=quant_pairwise_weight,
        enzyme_contrast_weight=enzyme_contrast_weight,
        k_hard_cls2_max=k_hard_cls2_max,
        class2_parent_length_fraction=class2_parent_length_fraction,
        monoallelic_cls2_warmup_frac=monoallelic_cls2_warmup_frac,
        tcr_paired_batch_size=tcr_paired_batch_size,
        init_structural_priors=init_structural_priors,
        stratified_primary_sampling=stratified_primary_sampling,
        primary_stratify_mode=primary_stratify_mode,
        primary_stratify_power=primary_stratify_power,
        class1_quant_stratify_power=class1_quant_stratify_power,
        elut_i_mono_frac=elut_i_mono_frac,
        cyclic_epoch_sampling=cyclic_epoch_sampling,
        scale_aux_with_batch_size=scale_aux_with_batch_size,
        use_untyped_elution_ms=use_untyped_elution_ms,
        strict_shard_accounting=strict_shard_accounting,
        k_uniform_decoys=k_uniform_decoys,
        k_uniform_final_decoys=k_uniform_final_decoys,
        exact_ligand_batch_size=exact_ligand_batch_size,
        hard_decoy_every_k_steps=hard_decoy_every_k_steps,
        hard_decoy_shared_bank_size=hard_decoy_shared_bank_size,
        hard_decoy_prefilter_topk=hard_decoy_prefilter_topk,
        use_source_expression=use_source_expression,
        source_expression_matched_dropout=source_expression_matched_dropout,
        use_multipass_recipe=use_multipass_recipe,
        use_torch_compile=use_torch_compile,
        torch_compile_mode=torch_compile_mode,
        disable_cudnn_sdpa=disable_cudnn_sdpa,
        pairformer_d_pair=pairformer_d_pair,
        pairformer_n_layers=pairformer_n_layers,
        bidirectional_rounds=bidirectional_rounds,
        sinkhorn_iters=sinkhorn_iters,
        openness_gated_pres_ctx=openness_gated_pres_ctx,
        use_mechanistic_erap_module=use_mechanistic_erap_module,
        wide_flank_conv=wide_flank_conv,
        separate_lab_digestion=separate_lab_digestion,
        conformer_kernel_size=conformer_kernel_size,
        aux_every_k_steps=aux_every_k_steps,
        fast_peptide_ms_batch_size=fast_peptide_ms_batch_size,
        fast_peptide_ms_weight=fast_peptide_ms_weight,
        use_tensor_collation=use_tensor_collation,
        use_shared_bank_negatives=use_shared_bank_negatives,
        shared_bank_k_neg=shared_bank_k_neg,
        shared_bank_hard_k=shared_bank_hard_k,
        shared_bank_size=shared_bank_size,
        shared_bank_disjoint_sets=shared_bank_disjoint_sets,
        optimizer_type=optimizer_type,
        adam_beta2=adam_beta2,
        bilinear_lr_mult=bilinear_lr_mult if bilinear_lr_mult > 0.0 else None,
        bilinear_weight_decay=bilinear_weight_decay,
        muon_momentum=muon_momentum,
        muon_lr_mult=muon_lr_mult,
        lr_schedule=lr_schedule,
        wsd_decay_frac=wsd_decay_frac,
        unified_corpus_dir=unified_corpus_dir,
        corpus_vol_dir=corpus_vol_dir,
        wave11_vol_dir=wave11_vol_dir,
        hitlist_export_dir=hitlist_export_dir,
        supplement_corpus_dir=supplement_corpus_dir,
        protected_embargo_file=protected_embargo_file,
        exclude_predicted_restriction=exclude_predicted_restriction,
        max_reference_year=max_reference_year,
        include_unknown_reference_year=include_unknown_reference_year,
        indirect_ms_offset_tobit_weight=indirect_ms_offset_tobit_weight,
        indirect_ms_bulk_same_protein_weight=indirect_ms_bulk_same_protein_weight,
        indirect_ms_mhc_same_protein_weight=indirect_ms_mhc_same_protein_weight,
        indirect_ms_rank_weight=indirect_ms_rank_weight,
        indirect_ms_huber_weight=indirect_ms_huber_weight,
        indirect_ms_rank_gauss_weight=indirect_ms_rank_gauss_weight,
        indirect_ms_double_diff_weight=indirect_ms_double_diff_weight,
        indirect_ms_asymmetric_lod_weight=indirect_ms_asymmetric_lod_weight,
        indirect_proc_same_substrate_weight=indirect_proc_same_substrate_weight,
        indirect_proc_rank_weight=indirect_proc_rank_weight,
        indirect_proc_rank_gauss_weight=indirect_proc_rank_gauss_weight,
        indirect_proc_double_diff_weight=indirect_proc_double_diff_weight,
        indirect_yeast_offset_weight=indirect_yeast_offset_weight,
        indirect_yeast_rank_weight=indirect_yeast_rank_weight,
        indirect_yeast_rank_gauss_weight=indirect_yeast_rank_gauss_weight,
        indirect_yeast_double_diff_weight=indirect_yeast_double_diff_weight,
        indirect_nk_rank_weight=indirect_nk_rank_weight,
        indirect_nk_rank_gauss_weight=indirect_nk_rank_gauss_weight,
        indirect_nk_double_diff_weight=indirect_nk_double_diff_weight,
        dedup_indirect_raw_streams=dedup_indirect_raw_streams,
    )
    print(json.dumps(res, indent=2))
