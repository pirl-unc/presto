#!/usr/bin/env python3
"""Controlled 4-arm Causal Non-Interference & % of External SoTA Ablation via ``runplz``.

Runs four apples-to-apples arms on the SAME GPU, SAME seed, and SAME canonical data pools
with native ``fp16 + GradScaler`` (T4) or ``bf16`` (L4/A100/H100), evaluating EVERY arm at
each stage boundary on ALL canonical held-out VAL suites (Part B 1:99 MHC-I & MHC-II,
Exact IC50 I & II, Clean HL74, CD8+ & CD4+ T-cell, Wave 10 MS1, Wave 11 RT / TIMS 1/K0 /
paired DIA-vs-DDA, Gate 4 Biological Causality Scorecard, and Cross-Stage Interference Drift;
strictly ``test_accessed = False``):

  1. ``joint_control``: Protected-Core FAMO joint training from Step 1.
  2. ``progressive_soft``: V8.5f 5-stage progressive curriculum (shared encoder, q14_lr=0.2x).
  3. ``progressive_causal_guarded``: 5-stage + dedicated MS backbone + Q5 stop-gradient.
  4. ``progressive_causal_ewc``: Arm 3 + Stage-2 diagonal-Fisher EWC anchor on Q0 in Stages 3-5.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import gc
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

from presto.scripts.runplz_presto_v6 import (
    _BASE_ENV,
    _COLAB_HIGH_MEM,
    _MIN_VRAM_GB,
    _REPO_EXCLUDES,
    CORPUS_VOL_DIR,
    KONFIXED_VOL_DIR,
    PPV_EXP_NAME,
    QUANT_APC_V2_VOL_DIR,
    REQUESTED_GPU,
    VAL_PARQUET_VOL_DIR,
    VOLUME_NAME,
    WAVE10_VOL_DIR,
    WAVE11_VOL_DIR,
    App,
    ColabConfig,
    ModalConfig,
    evaluate_v6_suites,
    fetch_volume_file_safe,
    image,
)

ABLATION_VOL_DIR = "2026-12-16_v85g-causal-noninterference-ablation"

app = App(
    "presto-v85g-causal-noninterference-ablation",
    modal_config=ModalConfig(detach=False, exclude=_REPO_EXCLUDES),
    colab_config=ColabConfig(
        auth="oauth2",
        high_mem=_COLAB_HIGH_MEM,
        fallback_to_standard_mem=True,
        on_finish="stop",
        max_runtime_seconds=21600,
        exclude=_REPO_EXCLUDES,
    ),
)


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=4,
    min_memory=12,
    timeout=21600,
    env=_BASE_ENV,
    volumes={"/out": VOLUME_NAME} if os.environ.get("PRESTO_MOUNT_VOLUME") == "1" else {},
    preconditions={"gpu_count": 1, "gpu_memory_gb": _MIN_VRAM_GB, "disk_free_gb": 16},
)
def run_v85g_ablation(
    steps: int = 300,
    d_model: int = 192,
    n_layers: int = 3,
    n_heads: int = 6,
    batch_size: int = 96,
    lr: float = 4.5e-4,
    seed: int = 42,
    ewc_weight: float = 5.0,
) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from presto.data.curate_tcell_context import curate_tcell_observation
    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import MHCInput, Observation
    from presto.data.modular_sources import (
        PARQUET_MHC_CATALOG_KEY,
        _inflate_parquet_row,
        _loads_json,
        read_observations_parquet,
    )
    from presto.models.presto_v8 import PrestoV8, PrestoV8Config
    from presto.training.allele_swap import AlleleSwapPool
    from presto.training.apc_contrasts import QUANT_CONTRAST_KEY
    from presto.training.class2_core_bootstrap import load_crystal_register_observations
    from presto.training.famo import FAMOBalancer
    from presto.training.isolated_assay_eval import _safe_spearman
    from presto.training.modular_controls import EMA
    from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
    from presto.training.sota_scoreboard import (
        compute_biological_causality_scorecard,
        compute_sota_scoreboard,
        compute_stage_interference_report,
        format_sota_summary_line,
    )
    from presto.training.train_v6 import is_unit_suspect_stability_row
    from presto.training.train_v8 import (
        UNIFIED_FAMO_FAMILIES,
        StageAnchorRegularizer,
        build_v8_param_groups,
        resolve_v8_progressive_stage,
        train_step_v8,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    can_bf16 = False
    if torch.cuda.is_available():
        try:
            can_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            can_bf16 = bool(torch.cuda.get_device_capability(0)[0] >= 8)
    use_fp16 = torch.cuda.is_available() and (not can_bf16)
    amp_mode = "bf16" if can_bf16 else ("fp16+GradScaler" if use_fp16 else "fp32")
    print(
        f"[v85g] Starting 4-arm ablation on {gpu_name} ({vram_gb:.1f} GB VRAM, AMP={amp_mode}) "
        f"steps={steps} d={d_model} L={n_layers} bs={batch_size} lr={lr} seed={seed}",
        flush=True,
    )

    modal = importlib.import_module("modal")

    vol = modal.Volume.from_name(VOLUME_NAME)
    stage = Path("/tmp/presto_v85g_stage")
    stage.mkdir(parents=True, exist_ok=True)
    out_dir = Path(os.environ.get("RUNPLZ_OUT", "/tmp/presto_v85g_out"))
    out_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(rel: str, dst: str | None = None) -> Path:
        return fetch_volume_file_safe(vol, VOLUME_NAME, rel, stage, dst_rel=dst)

    def _sync(p: Path) -> None:
        try:
            with vol.batch_upload(force=True) as bu:
                bu.put_file(str(p), f"{ABLATION_VOL_DIR}/{p.name}")
        except Exception as exc:  # noqa: BLE001
            print(f"[v85g] Warning: volume sync failed ({exc})", flush=True)

    t0 = time.monotonic()
    stage_jobs = [
        ("proteome", f"{CORPUS_VOL_DIR}/host_protein_sequences.parquet", None),
        ("excl", f"{CORPUS_VOL_DIR}/excluded_ms_and_protected_il_keys.txt.gz", None),
        ("bind1", f"{KONFIXED_VOL_DIR}/binding_and_stability_cls1.parquet", "bind1.parquet"),
        ("bind2", f"{KONFIXED_VOL_DIR}/binding_and_stability_cls2.parquet", "bind2.parquet"),
        ("elut1", f"{CORPUS_VOL_DIR}/elution_ms_positives_cls1.parquet", None),
        ("elut2", f"{CORPUS_VOL_DIR}/elution_ms_positives_cls2.parquet", None),
        ("tc1", f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls1.parquet", None),
        ("tc2", f"{CORPUS_VOL_DIR}/tcell_and_tcr_cls2.parquet", None),
        ("bulk", f"{QUANT_APC_V2_VOL_DIR}/bulk_proteomics_4enzyme_v1.parquet", None),
        ("quant_apc", f"{QUANT_APC_V2_VOL_DIR}/quantitative_apc_contrasts_v2.parquet", None),
        ("mech_proc", f"{QUANT_APC_V2_VOL_DIR}/mechanistic_processing_v1.parquet", None),
        ("q1", f"{WAVE10_VOL_DIR}/wave10_q1_processing_full.parquet", None),
        ("ms1", f"{WAVE10_VOL_DIR}/wave10_q4_ms1_detect.parquet", None),
        ("w11_obs", f"{WAVE11_VOL_DIR}/wave11_dia_dda_observations.parquet", None),
        ("w11_phys", f"{WAVE11_VOL_DIR}/wave11_ms_physics_observations.parquet", None),
        ("w11_dd", f"{WAVE11_VOL_DIR}/wave11_paired_dia_vs_dda.parquet", None),
        (
            "crystals",
            "2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh/prepared/crystal-registers-v41.jsonl.gz",
            None,
        ),
        ("allele_cat", f"{PPV_EXP_NAME}/inputs/allele_catalog.json", None),
        ("ppv_suite", f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz", None),
        ("aff_val", f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet", None),
        ("hl_val", f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet", None),
        ("tc_val", f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet", None),
    ]
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {k: ex.submit(_fetch, rel, dst) for k, rel, dst in stage_jobs}
        paths = {k: f.result() for k, f in futs.items()}
    print(f"[v85g] Staged 22 shards in {time.monotonic() - t0:.1f}s", flush=True)

    mhc_cache: dict[tuple[str, str, Any, Any, str], MHCInput] = {}

    def _enrich(m: MHCInput) -> MHCInput:
        prov_al = m.provenance.get("allele") or m.provenance.get("mhc_allele") or ""
        k = (m.groove1, m.groove2, m.mhc_class, m.species1, str(prov_al))
        hit = mhc_cache.get(k)
        if hit is None:
            hit = ensure_4domain_mhc(m)
            mhc_cache[k] = hit
        return hit

    def _stream_pool(
        path: Path,
        rng_p: random.Random,
        *,
        max_rows: int | None = None,
        split_filter: str | None = "train",
        curate_tc: bool = False,
    ) -> list[Observation]:
        pf = pq.ParquetFile(path)
        meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
        mhc_cat = (
            _loads_json(meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
            if PARQUET_MHC_CATALOG_KEY in meta
            else None
        )
        if mhc_cat is not None:
            mhc_cat = [asdict(_enrich(MHCInput(**e))) for e in mhc_cat]
        n_tot = int(pf.metadata.num_rows)
        target_idxs = (
            sorted(rng_p.sample(range(n_tot), max_rows))
            if (max_rows is not None and n_tot > max_rows)
            else None
        )
        n_samp = len(target_idxs) if target_idxs is not None else n_tot
        rows: list[Observation] = []
        ptr = 0
        rg_start = 0
        for rg_i in range(pf.num_row_groups):
            rg_n = int(pf.metadata.row_group(rg_i).num_rows)
            rg_end = rg_start + rg_n
            if target_idxs is not None:
                offs: list[int] = []
                while ptr < n_samp and target_idxs[ptr] < rg_end:
                    offs.append(target_idxs[ptr] - rg_start)
                    ptr += 1
                if not offs:
                    rg_start = rg_end
                    continue
                tbl = pf.read_row_group(rg_i, columns=["row_json"])
                col = tbl.column("row_json")
                raw_strs = [col[o].as_py() for o in offs]
                del tbl, col
            else:
                tbl = pf.read_row_group(rg_i, columns=["row_json"])
                raw_strs = tbl.column("row_json").to_pylist()
                del tbl
            for rs in raw_strs:
                obs = Observation.from_dict(_inflate_parquet_row(_loads_json(rs), mhc_cat))
                if split_filter is not None and obs.split != split_filter:
                    continue
                if len(obs.peptide) < 5:
                    continue
                if mhc_cat is None and obs.mhc:
                    obs = replace(obs, mhc=tuple(_enrich(m) for m in obs.mhc))
                rows.append(curate_tcell_observation(obs) if curate_tc else obs)
            del raw_strs
            rg_start = rg_end
        gc.collect()
        pa.default_memory_pool().release_unused()
        return rows

    def _group_buckets(rows: list[Observation], key_fn: Any) -> list[list[Observation]]:
        by_k: dict[Any, list[Observation]] = {}
        for r in rows:
            by_k.setdefault(key_fn(r), []).append(r)
        return [v for v in by_k.values() if v]

    def _sample_strat(
        buckets: list[list[Observation]], n_req: int, rng_s: random.Random
    ) -> list[Observation]:
        if not buckets or n_req <= 0:
            return []
        out: list[Observation] = []
        order = list(range(len(buckets)))
        rng_s.shuffle(order)
        base = max(1, n_req // len(buckets))
        for bi in order:
            b = buckets[bi]
            take = min(base, len(b), n_req - len(out))
            if take > 0:
                out.extend(rng_s.sample(b, take))
            if len(out) >= n_req:
                break
        while len(out) < n_req:
            b = buckets[rng_s.randrange(len(buckets))]
            out.append(b[rng_s.randrange(len(b))])
        return out[:n_req]

    t_ld = time.monotonic()
    rng_l = random.Random(seed)
    elut1 = _stream_pool(paths["elut1"], rng_l, max_rows=25_000)
    elut2 = _stream_pool(paths["elut2"], rng_l, max_rows=25_000)
    bind1 = _stream_pool(paths["bind1"], rng_l, max_rows=45_000)
    bind2 = _stream_pool(paths["bind2"], rng_l, max_rows=45_000)
    tc1 = _stream_pool(paths["tc1"], rng_l, max_rows=20_000, curate_tc=True)
    tc2 = _stream_pool(paths["tc2"], rng_l, max_rows=15_000, curate_tc=True)
    bulk = _stream_pool(paths["bulk"], rng_l, max_rows=10_000)
    apc_rows = _stream_pool(paths["quant_apc"], rng_l, max_rows=20_000) + _stream_pool(
        paths["mech_proc"], rng_l
    )
    q1_tr = _stream_pool(paths["q1"], rng_l, max_rows=15_000)
    ms1_all = _stream_pool(paths["ms1"], rng_l, split_filter=None)
    ms1_tr = [r for r in ms1_all if r.split == "train"]
    ms1_val = [r for r in ms1_all if r.split == "validation"]
    w11_obs_tr = _stream_pool(paths["w11_obs"], rng_l, max_rows=20_000)
    w11_phys_all = _stream_pool(paths["w11_phys"], rng_l, split_filter=None)
    w11_phys_tr = [r for r in w11_phys_all if r.split == "train"]
    w11_phys_val = [r for r in w11_phys_all if r.split == "validation"]

    dd_tbl = pq.read_table(paths["w11_dd"], columns=["peptide", "delta_centered", "split"])
    dd_tr_m: dict[str, list[float]] = {}
    dd_va_m: dict[str, list[float]] = {}
    for p, d, sp in zip(
        dd_tbl.column("peptide").to_pylist(),
        dd_tbl.column("delta_centered").to_pylist(),
        dd_tbl.column("split").to_pylist(),
        strict=True,
    ):
        if p is None or d is None or not math.isfinite(float(d)):
            continue
        if sp == "train":
            dd_tr_m.setdefault(str(p), []).append(float(d))
        elif sp == "validation":
            dd_va_m.setdefault(str(p), []).append(float(d))
    w11_diadda_train = [(p, float(np.median(vs))) for p, vs in sorted(dd_tr_m.items()) if vs]
    w11_diadda_val = [(p, float(np.median(vs))) for p, vs in sorted(dd_va_m.items()) if vs]

    crystals = load_crystal_register_observations(paths["crystals"])
    aff_q1 = [
        r for r in bind1 if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    aff_q2 = [
        r for r in bind2 if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    stab_clean = [
        r
        for r in (bind1 + bind2)
        if r.endpoint in ("half_life", "koff", "kon", "tm", "td50")
        and not is_unit_suspect_stability_row(r)
    ]
    otf = OnTheFlyElutionDecoySampler(
        proteome_parquet=paths["proteome"],
        excluded_il_keys_path=paths["excl"],
        k_uniform=6,
        k_same_protein=2,
        unified_lengths=tuple(range(5, 41)),
        unified_parent_length_fraction=0.85,
        hard_pool_size=0,
        k_hard=0,
        k_hard_final=0,
        apply_to_all_elution_positives=True,
    )
    as_pool = AlleleSwapPool(max_buffer_per_class=512)
    as_pool.observe_batch(
        rng_l.sample(elut1, min(512, len(elut1))) + rng_l.sample(elut2, min(512, len(elut2)))
    )

    pools = {
        "elut1": elut1,
        "elut2": elut2,
        "aff_q1": aff_q1,
        "aff_q2": aff_q2,
        "stab_buckets": _group_buckets(
            stab_clean,
            lambda r: (
                (r.mhc[0].class_override or r.mhc[0].mhc_class) if r.mhc else "U",
                r.endpoint,
                r.assay_method.detector if r.assay_method else "unknown",
            ),
        ),
        "tc1_buckets": _group_buckets(
            tc1, lambda r: r.tcell_track.family if r.tcell_track else "soluble_factor_release"
        ),
        "tc2_buckets": _group_buckets(
            tc2, lambda r: r.tcell_track.family if r.tcell_track else "soluble_factor_release"
        ),
        "bulk": bulk,
        "apc_buckets": _group_buckets(
            apc_rows,
            lambda r: str(
                ((r.provenance or {}).get(QUANT_CONTRAST_KEY) or {}).get("perturbation_target")
                or r.source
            ),
        ),
        "q1_buckets": _group_buckets(q1_tr, lambda r: (r.source, str(r.context.enzyme or "none"))),
        "ms1_pos": [r for r in ms1_tr if r.value is not None and float(r.value) >= 0.5],
        "ms1_neg": [r for r in ms1_tr if r.value is not None and float(r.value) < 0.5],
        "w11_run_buckets": [
            b
            for b in _group_buckets(
                w11_obs_tr,
                lambda r: (r.source, str((r.provenance or {}).get("run_group_id") or "")),
            )
            if len(b) >= 4
        ],
        "w11_phys_buckets": [
            b
            for b in _group_buckets(
                w11_phys_tr,
                lambda r: (
                    r.source,
                    str((r.provenance or {}).get("run_group_id") or ""),
                    r.endpoint,
                ),
            )
            if len(b) >= 4
        ],
        "w11_diadda_train": w11_diadda_train,
        "crystals": crystals,
    }
    with gzip.open(paths["ppv_suite"], "rt", encoding="utf-8") as fh:
        ppv_suite = json.load(fh)
    allele_cat = json.loads(paths["allele_cat"].read_text(encoding="utf-8"))
    aff_val = read_observations_parquet(paths["aff_val"])
    hl_val = read_observations_parquet(paths["hl_val"])
    tc_val = [curate_tcell_observation(r) for r in read_observations_parquet(paths["tc_val"])]
    print(
        f"[v85g] Loaded streaming pools + canonical VAL in {time.monotonic() - t_ld:.1f}s",
        flush=True,
    )

    def _eval_ms(model: PrestoV8) -> tuple[dict[str, float], dict[str, float]]:
        model.eval()
        w10_p: dict[str, float] = {}
        w11_p: dict[str, float] = {}
        with torch.no_grad():
            sub_m = [r for r in ms1_val if r.value is not None][:1024]
            if sub_m:
                preds: list[float] = []
                for i0 in range(0, len(sub_m), 256):
                    fb = model.forward_batch(sub_m[i0 : i0 + 256], compute_receptors=False)
                    preds.extend(fb["primary_mu"].detach().float().cpu().tolist())
                yv = np.asarray([float(r.value or 0.0) for r in sub_m], dtype=np.float64)
                sp = _safe_spearman(yv, np.asarray(preds, dtype=np.float64))
                if sp is not None:
                    w10_p["ms1_val_intensity_spearman"] = round(float(sp), 4)
            if w11_diadda_val:
                sub_dd = w11_diadda_val[:1024]
                peps = [p for p, _ in sub_dd]
                tgts = np.asarray([d for _, d in sub_dd], dtype=np.float64)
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
                dd_p: list[float] = []
                for i0 in range(0, len(peps), 256):
                    ch = peps[i0 : i0 + 256]
                    md, _ = model.predict_ms_intensity_component(ch, paradigm="dia", ms_assay=dia_m)
                    ma, _ = model.predict_ms_intensity_component(ch, paradigm="dda", ms_assay=dda_m)
                    dd_p.extend((md - ma).detach().float().cpu().tolist())
                sp_dd = _safe_spearman(tgts, np.asarray(dd_p, dtype=np.float64))
                if sp_dd is not None:
                    w11_p["paired_dia_vs_dda_val_spearman"] = round(float(sp_dd), 4)
            for ep_p, tag_p in (
                ("ms_quantity:retention_time", "rt_val_within_run_spearman"),
                ("ms_quantity:ion_mobility", "im_val_within_run_spearman"),
            ):
                by_r: dict[str, list[Observation]] = {}
                for xr in w11_phys_val:
                    if xr.endpoint == ep_p:
                        by_r.setdefault(
                            str((xr.provenance or {}).get("run_group_id") or xr.source), []
                        ).append(xr)
                sps: list[float] = []
                for r_rows in list(by_r.values())[:16]:
                    if len(r_rows) < 10:
                        continue
                    r_sub = r_rows[:256]
                    fb_p = model.forward_batch(r_sub, compute_receptors=False)
                    pv = fb_p["primary_mu"].detach().float().cpu().numpy()
                    yv = np.asarray([float(x.value or 0.0) for x in r_sub])
                    sp_r = _safe_spearman(yv, pv)
                    if sp_r is not None:
                        sps.append(float(sp_r))
                if sps:
                    w11_p[tag_p] = round(float(np.mean(sps)), 4)
        model.train()
        return w10_p, w11_p

    stage_fracs = (0.15, 0.25, 0.35, 0.15, 0.10)
    eval_steps = sorted(
        {
            max(1, int(round(steps * 0.15))),
            max(2, int(round(steps * 0.40))),
            max(3, int(round(steps * 0.75))),
            steps,
        }
    )
    s2_end = max(2, int(round(steps * (stage_fracs[0] + stage_fracs[1]))))
    warmup_steps = max(20, int(round(steps * 0.10)))

    arms = [
        ("joint_control", False, False, False, 0.0),
        ("progressive_soft", True, False, False, 0.0),
        ("progressive_causal_guarded", True, True, True, 0.0),
        ("progressive_causal_ewc", True, True, True, float(ewc_weight)),
    ]
    summary: dict[str, Any] = {
        "test_accessed": False,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "amp_mode": amp_mode,
        "steps": steps,
        "d_model": d_model,
        "n_layers": n_layers,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "eval_steps": eval_steps,
        "arms": {},
    }
    out_json = out_dir / "summary.json"

    for arm_name, prog, ded_ms, det_q5, anc_w in arms:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)
        cfg = PrestoV8Config(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_model * 4,
            dropout=0.1,
            n_q0_layers=2,
            n_core_slots=10,
            n_core_candidates=4,
            n_tcr_slots=16,
            d_ctx=96,
            q0_arch="poly_grid_geom_attn",
            interaction_mode="add_proj",
            readout_mode="split_linear",
            dedicated_ms_encoder=ded_ms,
            detach_q5_upstream=det_q5,
        )
        model = PrestoV8(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(
            build_v8_param_groups(
                model, lr=lr, weight_decay=1e-2, q0_lr_mult=1.5, scalar_lr_mult=4.0
            )
        )
        scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
        ema = EMA(model, decay=0.985)
        famo = FAMOBalancer(
            families=UNIFIED_FAMO_FAMILIES,
            prior_weights={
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
            },
            min_weights={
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
            },
            max_weights={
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
            },
        )
        anchor = StageAnchorRegularizer() if anc_w > 0.0 else None
        val_hist: list[dict[str, Any]] = []
        last_stage = -1
        t_arm = time.monotonic()
        print(
            f"\n=== Arm: {arm_name} (params={n_params:,}, prog={prog}, "
            f"ded_ms={ded_ms}, detach_q5={det_q5}, ewc={anc_w}) ===",
            flush=True,
        )

        for step in range(1, steps + 1):
            stg = (
                resolve_v8_progressive_stage(step, steps, stage_fracs=stage_fracs)
                if prog
                else {
                    "stage_id": 0,
                    "stage_name": "joint",
                    "q14_lr_scale": 1.0,
                    "dia_dda_weight": 0.10,
                    "enable_q0": True,
                    "enable_elution": True,
                    "enable_wave11_intensity": True,
                    "enable_tcell": True,
                    "enable_tcr": True,
                }
            )
            if prog and stg["stage_id"] != last_stage:
                prev_s = last_stage
                last_stage = int(stg["stage_id"])
                if anchor is not None and prev_s == 2 and last_stage == 3:
                    anchor.finalize_fisher()
                    print(
                        f"  [{arm_name}] Finalized Stage-2 Fisher EWC "
                        f"(steps={anchor._fisher_steps}, tensors={len(anchor.anchor_params)})",
                        flush=True,
                    )
            if anchor is not None and prog and stg["stage_id"] == 2 and step == max(1, s2_end - 10):
                anchor.snapshot(model)

            if step <= warmup_steps:
                cur_lr = lr * float(step) / float(warmup_steps)
            else:
                p_lr = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p_lr)))
            for pg in opt.param_groups:
                ts = float(stg["q14_lr_scale"]) if pg.get("group_tag") == "q14_anchor" else 1.0
                pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0)) * ts

            batch: list[Observation] = []
            apc_batch: list[Observation] = []
            as_groups: list[Any] = []
            dd_batch = rng.sample(
                pools["w11_diadda_train"], min(48, len(pools["w11_diadda_train"]))
            )
            if prog and not stg["enable_q0"]:
                batch.extend(_sample_strat(pools["q1_buckets"], batch_size // 2, rng))
                batch.extend(rng.sample(pools["bulk"], min(batch_size // 4, len(pools["bulk"]))))
                batch.extend(rng.sample(pools["ms1_pos"], min(16, len(pools["ms1_pos"]))))
                batch.extend(rng.sample(pools["ms1_neg"], min(16, len(pools["ms1_neg"]))))
                for pb in rng.sample(
                    pools["w11_phys_buckets"], min(3, len(pools["w11_phys_buckets"]))
                ):
                    batch.extend(rng.sample(pb, min(12, len(pb))))
            elif prog and not stg["enable_elution"]:
                batch.extend(rng.sample(pools["aff_q1"], min(28, len(pools["aff_q1"]))))
                batch.extend(rng.sample(pools["aff_q2"], min(28, len(pools["aff_q2"]))))
                batch.extend(_sample_strat(pools["stab_buckets"], 18, rng))
                batch.extend(rng.sample(pools["crystals"], min(8, len(pools["crystals"]))))
                batch.extend(_sample_strat(pools["q1_buckets"], 8, rng))
                batch.extend(rng.sample(pools["ms1_pos"], min(6, len(pools["ms1_pos"]))))
                batch.extend(rng.sample(pools["ms1_neg"], min(6, len(pools["ms1_neg"]))))
                for pb in rng.sample(
                    pools["w11_phys_buckets"], min(2, len(pools["w11_phys_buckets"]))
                ):
                    batch.extend(rng.sample(pb, min(10, len(pb))))
                as_groups = as_pool.sample_groups(
                    batch, rng, anchors_per_class=10, negatives_per_anchor=12
                )
            else:
                el_pos = rng.sample(pools["elut1"], min(24, len(pools["elut1"]))) + rng.sample(
                    pools["elut2"], min(24, len(pools["elut2"]))
                )
                batch.extend(otf.augment_batch(el_pos, rng, step=step, total_steps=steps))
                batch.extend(rng.sample(pools["aff_q1"], min(18, len(pools["aff_q1"]))))
                batch.extend(rng.sample(pools["aff_q2"], min(18, len(pools["aff_q2"]))))
                batch.extend(_sample_strat(pools["stab_buckets"], 14, rng))
                batch.extend(rng.sample(pools["crystals"], min(6, len(pools["crystals"]))))
                batch.extend(_sample_strat(pools["q1_buckets"], 8, rng))
                batch.extend(rng.sample(pools["bulk"], min(8, len(pools["bulk"]))))
                batch.extend(rng.sample(pools["ms1_pos"], min(6, len(pools["ms1_pos"]))))
                batch.extend(rng.sample(pools["ms1_neg"], min(6, len(pools["ms1_neg"]))))
                for pb in rng.sample(
                    pools["w11_phys_buckets"], min(2, len(pools["w11_phys_buckets"]))
                ):
                    batch.extend(rng.sample(pb, min(10, len(pb))))
                for rb in rng.sample(
                    pools["w11_run_buckets"], min(2, len(pools["w11_run_buckets"]))
                ):
                    batch.extend(rng.sample(rb, min(10, len(rb))))
                apc_batch = _sample_strat(pools["apc_buckets"], 32, rng)
                as_groups = as_pool.sample_groups(
                    batch, rng, anchors_per_class=10, negatives_per_anchor=12
                )
                if stg["enable_tcell"]:
                    batch.extend(_sample_strat(pools["tc1_buckets"], 16, rng))
                    batch.extend(_sample_strat(pools["tc2_buckets"], 14, rng))

            use_anc = anchor is not None and prog and stg["stage_id"] >= 3
            train_step_v8(
                model,
                opt,
                batch,
                neg_focal_gamma=1.5 if stg["enable_elution"] else 0.0,
                core_align_weight=0.12 if stg["enable_q0"] else 0.0,
                apc_contrast_rows=apc_batch,
                apc_contrast_weight=0.30 if stg["enable_elution"] else 0.0,
                allele_swap_groups=as_groups,
                allele_swap_weight=0.12 if stg["enable_q0"] else 0.0,
                coreceptor_swap_weight=0.08 if stg["enable_tcell"] else 0.0,
                tcr_infonce_weight=0.15 if stg["enable_tcr"] else 0.0,
                dia_dda_pairs=dd_batch,
                dia_dda_weight=float(stg["dia_dda_weight"]),
                stage_anchor=anchor if use_anc else None,
                stage_anchor_weight=anc_w if use_anc else 0.0,
                micro_batch_max_rows=512,
                use_bf16=can_bf16,
                use_fp16=use_fp16,
                grad_scaler=scaler,
                famo_balancer=famo if stg["enable_elution"] else None,
            )
            if anchor is not None and prog and stg["stage_id"] == 2 and anchor.anchor_params:
                anchor.accumulate_fisher(model)
                if step == s2_end:
                    for name, p in model.named_parameters():
                        if name in anchor.anchor_params:
                            anchor.anchor_params[name] = p.detach().float().clone()
            ema.update(model)

            if step in eval_steps:
                with ema.swap(model):
                    v_rec = evaluate_v6_suites(
                        model,
                        aff_val=aff_val,
                        hl_val=hl_val,
                        tc_val=tc_val,
                        ppv_suite=ppv_suite,
                        allele_cat=allele_cat,
                        step_num=step,
                        include_999=False,
                        chunk_size=256,
                        val_history=val_hist,
                    )
                    w10_p, w11_p = _eval_ms(model)
                v_rec["wave10_probes"] = w10_p
                v_rec["wave11_probes"] = w11_p
                v_rec["stage_name"] = stg["stage_name"]
                v_rec["sota_scoreboard"] = compute_sota_scoreboard(v_rec)
                v_rec["biological_causality"] = compute_biological_causality_scorecard(v_rec)
                val_hist.append(v_rec)
                v_rec["stage_interference"] = compute_stage_interference_report(val_hist)
                print(
                    f"  [{arm_name} step={step:3d} {stg['stage_name']}] "
                    + format_sota_summary_line(
                        v_rec["sota_scoreboard"],
                        v_rec["stage_interference"],
                        v_rec["biological_causality"],
                    ),
                    flush=True,
                )
                print(
                    f"     MS: ms1={w10_p.get('ms1_val_intensity_spearman')} "
                    f"rt={w11_p.get('rt_val_within_run_spearman')} "
                    f"im={w11_p.get('im_val_within_run_spearman')} "
                    f"dia_dda={w11_p.get('paired_dia_vs_dda_val_spearman')}",
                    flush=True,
                )

        summary["arms"][arm_name] = {
            "params": n_params,
            "elapsed_sec": round(time.monotonic() - t_arm, 1),
            "final": val_hist[-1],
            "trajectory": val_hist,
        }
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        _sync(out_json)
        del model, opt, ema, famo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    print(f"\n[v85g] Completed all 4 arms -> synced {ABLATION_VOL_DIR}/summary.json", flush=True)
    return {
        arm: {
            "elapsed_sec": info["elapsed_sec"],
            "sota": info["final"]["sota_scoreboard"],
            "causality": info["final"]["biological_causality"],
            "interference": info["final"]["stage_interference"],
            "ms": {**info["final"]["wave10_probes"], **info["final"]["wave11_probes"]},
        }
        for arm, info in summary["arms"].items()
    }


@app.local_entrypoint()
def main(
    steps: int = 300,
    d_model: int = 192,
    n_layers: int = 3,
    n_heads: int = 6,
    batch_size: int = 96,
    lr: float = 4.5e-4,
    seed: int = 42,
    ewc_weight: float = 5.0,
) -> None:
    res = run_v85g_ablation.remote(
        steps=steps,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        ewc_weight=ewc_weight,
    )
    print(json.dumps(res, indent=2))
