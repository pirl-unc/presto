"""Modal H100! 7-Arm Controlled Class II Binding-Core Speedup Ablation (via ``runplz``).

Benchmarks all three experimental Class II core-bootstrap mechanisms individually and
combined against both the live H100! ``V8.4 poly_grid`` baseline AND the IMGT-58-slot
``PrestoV6 v3_pocket_latent`` reference on identical batches (``test_accessed=False``):

  1. ``A_poly_grid_base``     : live H100! V8.4 ``poly_grid`` baseline
  2. ``B_equiv_reg_conv``     : shift-equivariant ``poly_grid_equiv`` (d=1+d=2 conv + g1/g2 LN)
  3. ``C_equiv_short_curr``   : B + 11–14mer Class II length warm-up curriculum
  4. ``D_equiv_nested_sets``  : B + nested-set MS core intersection masks & sister kd consistency
  5. ``E_equiv_pdb_crystals`` : B + 151 embargo-clean X-ray PDB Class II crystal cores
  6. ``F_all_three_combined`` : B + all three mechanisms combined
  7. ``REF_v6_pocket``        : IMGT-58-slot + 9-mer register ``PrestoV6`` reference
"""

from __future__ import annotations

from dataclasses import replace
import gzip
import importlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Sequence


def _load_runplz_bindings() -> tuple[Any, Any, Any]:
    try:
        mod = importlib.import_module("runplz")
        return mod.App, mod.Image, mod.ModalConfig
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

        return _StubApp, _StubImage, _StubBuilder


App, Image, ModalConfig = _load_runplz_bindings()

VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
REQUESTED_GPU = os.environ.get("PRESTO_GPU") or os.environ.get("PRESTO_MODAL_GPU") or "H100!"

_REPO_EXCLUDES = (
    ".git",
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

image = (
    Image.from_registry("pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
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
    "presto-v84-class2-core-ablation",
    modal_config=ModalConfig(detach=False, exclude=_REPO_EXCLUDES),
)

_SOTA = {
    "ic50_i": 0.7794,  # MHCflurry 2.5 (w2.3) BA
    "ic50_ii": 0.7779,  # NetMHCIIpan 4.3 BA
    "hl74_bigmhc": 0.4100,  # BigMHC_EL within-det
    "hl74_nmpstab": 0.2903,  # NetMHCstabpan 1.0 within-det
    "ppv_i_99": 0.5550,  # BigMHC_EL (NMP 4.2 EL = 0.5162)
    "ppv_ii_99": 0.4333,  # NetMHCIIpan 4.3 EL
}


@app.function(
    image=image,
    gpu=REQUESTED_GPU,
    min_cpu=8,
    min_memory=16,
    timeout=14400,
    env={
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PRESTO_MODAL_VOLUME": VOLUME_NAME,
        "PRESTO_GPU": REQUESTED_GPU,
        "PRESTO_MODAL_GPU": REQUESTED_GPU,
    },
    volumes={"/out": VOLUME_NAME},
    preconditions={"gpu_count": 1, "gpu_memory_gb": 75, "disk_free_gb": 20},
)
def run_class2_ablation(
    steps: int = 500,
    eval_every: int = 250,
    d_model: int = 192,
    n_layers: int = 3,
    n_heads: int = 6,
    d_ff: int = 768,
    lr: float = 3.5e-4,
    warmup_steps: int = 50,
    seed: int = 42,
    max_elut_cls2: int = 200000,
    arm_filter: str = "",
) -> dict[str, Any]:
    import numpy as np
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr
    import torch

    from presto.data.ectodomain import ensure_4domain_mhc
    from presto.data.modular import Context, MHCInput, Observation
    from presto.data.modular_sources import PARQUET_MHC_CATALOG_KEY, _inflate_parquet_row
    from presto.models.presto_v6 import PrestoV6, PrestoV6Config
    from presto.models.presto_v8 import PrestoV8, PrestoV8Config
    from presto.training.allele_swap import AlleleSwapGroup, AlleleSwapPool
    from presto.training.class2_core_bootstrap import (
        build_nested_set_annotations,
        load_crystal_register_observations,
        sample_class2_curriculum,
    )
    from presto.training.famo import FAMOBalancer
    from presto.training.train_v6 import (
        build_v6_param_groups,
        is_unit_suspect_stability_row,
        observation_target,
        train_step_v6,
    )
    from presto.training.train_v8 import build_v8_param_groups, train_step_v8
    from presto.training.v6_release_gates import expected_top_k_ppv

    out_dir = Path(os.environ.get("RUNPLZ_OUT", "/out/v84_class2_ablation"))
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = Path("/out")
    h281 = vol / "2026-12-06_full-hitlist281-maxdata-parquet"
    val_dir = vol / "2026-12-10_canonical-val-parquet"
    ppv_dir = vol / "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/inputs"
    crys_path = (
        vol / "2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh"
        "/prepared/crystal-registers-v41.jsonl.gz"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    print(
        f"[v84-cls2-h100] requested_gpu={REQUESTED_GPU} observed_gpu={gpu_name} "
        f"({vram_gb:.2f} GB) steps={steps} d={d_model} L={n_layers} lr={lr}",
        flush=True,
    )

    def _safe_sp(y: Sequence[float], p: Sequence[float]) -> float:
        if len(y) < 4 or float(np.std(y)) < 1e-9 or float(np.std(p)) < 1e-9:
            return 0.0
        return float(spearmanr(y, p).statistic)  # type: ignore[union-attr]

    def _load_obs(path: Path, max_rows: int, *, contiguous: bool = False) -> list[Observation]:
        pf = pq.ParquetFile(path)
        meta = {**(pf.metadata.metadata or {}), **(pf.schema_arrow.metadata or {})}
        mhc_cat = (
            json.loads(meta[PARQUET_MHC_CATALOG_KEY])["mhc"]
            if PARQUET_MHC_CATALOG_KEY in meta
            else None
        )
        n_tot = pf.metadata.num_rows
        out: list[Observation] = []
        if contiguous or max_rows <= 0 or max_rows >= n_tot:
            limit = n_tot if max_rows <= 0 else min(n_tot, max_rows)
            for rg in range(pf.num_row_groups):
                if len(out) >= limit:
                    break
                col = pf.read_row_group(rg, columns=["row_json"])["row_json"]
                for val in col:
                    if len(out) >= limit:
                        break
                    obs = Observation.from_dict(
                        _inflate_parquet_row(json.loads(val.as_py()), mhc_cat)
                    )
                    if obs.mhc:
                        obs = replace(obs, mhc=tuple(ensure_4domain_mhc(m) for m in obs.mhc))
                    out.append(obs)
            return out
        rr = random.Random(seed)
        idxs = sorted(rr.sample(range(n_tot), max_rows))
        row_off = 0
        ptr = 0
        for rg in range(pf.num_row_groups):
            if ptr >= len(idxs):
                break
            rg_n = pf.metadata.row_group(rg).num_rows
            rg_end = row_off + rg_n
            want: list[int] = []
            while ptr < len(idxs) and idxs[ptr] < rg_end:
                want.append(idxs[ptr] - row_off)
                ptr += 1
            if want:
                col = pf.read_row_group(rg, columns=["row_json"])["row_json"]
                for li in want:
                    obs = Observation.from_dict(
                        _inflate_parquet_row(json.loads(col[li].as_py()), mhc_cat)
                    )
                    if obs.mhc:
                        obs = replace(obs, mhc=tuple(ensure_4domain_mhc(m) for m in obs.mhc))
                    out.append(obs)
            row_off = rg_end
        return out

    t0 = time.monotonic()
    elut_i = _load_obs(h281 / "elution_ms_positives_cls1.parquet", 60000)
    # Contiguous load preserves real nested sets across all lengths (11-42mer)!
    elut_ii_raw = _load_obs(
        h281 / "elution_ms_positives_cls2.parquet", max_elut_cls2, contiguous=True
    )
    elut_ii_nested, sister_pairs = build_nested_set_annotations(elut_ii_raw)
    n_nested = sum(
        1 for r in elut_ii_nested if (r.provenance or {}).get("nested_core_span") is not None
    )
    elut_ii_s = [r for r in elut_ii_raw if 11 <= len(r.peptide) <= 14]
    elut_ii_l = [r for r in elut_ii_raw if len(r.peptide) >= 15]
    elut_ii_ns = [r for r in elut_ii_nested if 11 <= len(r.peptide) <= 14]
    elut_ii_nl = [r for r in elut_ii_nested if len(r.peptide) >= 15]
    crystal_rows = load_crystal_register_observations(crys_path)

    bind_i = _load_obs(h281 / "binding_and_stability_cls1.parquet", 40000)
    bind_ii = _load_obs(h281 / "binding_and_stability_cls2.parquet", 60000)
    aff_i = [
        r for r in bind_i if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    aff_ii = [
        r for r in bind_ii if r.endpoint in ("ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50")
    ]
    stab = [
        r
        for r in (bind_i + bind_ii)
        if r.endpoint in ("half_life", "tm", "td50") and not is_unit_suspect_stability_row(r)
    ]

    aff_val = _load_obs(val_dir / "affinity-validation.parquet", 0)
    ic1_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.qualifier == "=" and r.mhc and r.mhc[0].mhc_class == "I"
    ]
    ic2_val = [
        r
        for r in aff_val
        if r.endpoint == "ic50" and r.qualifier == "=" and r.mhc and r.mhc[0].mhc_class == "II"
    ]
    hl_val = _load_obs(val_dir / "purified-half_life-validation.parquet", 0)
    hl_1_flu = [
        r
        for r in hl_val
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "fluorescence"
    ]
    hl_1_rad = [
        r
        for r in hl_val
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "radioactivity"
    ]

    with gzip.open(ppv_dir / "part_b_proteome_decoy_suite.json.gz", "rt", encoding="utf-8") as fh:
        part_b = json.load(fh)
    allele_cat = json.loads((ppv_dir / "allele_catalog.json").read_text(encoding="utf-8"))
    allele_mhc_map: dict[str, MHCInput] = {}
    for cls_k in ("I", "II"):
        for al in part_b[f"class_{cls_k}_alleles"]:
            info = (allele_cat.get(cls_k) or {}).get(al)
            if info and info.get("groove1") and info.get("groove2"):
                allele_mhc_map[al] = ensure_4domain_mhc(
                    MHCInput(
                        groove1=str(info["groove1"]),
                        groove2=str(info["groove2"]),
                        mhc_class=cls_k,
                        grooves_on_same_chain=(cls_k == "I"),
                        species1="Homo sapiens",
                        species2="Homo sapiens",
                        provenance={"allele": al},
                    )
                )

    prot_pf = pq.ParquetFile(h281 / "host_protein_sequences.parquet")
    prot_seqs = [
        str(s)
        for s in prot_pf.read_row_group(0, columns=["sequence"])["sequence"].to_pylist()
        if isinstance(s, str) and len(s) >= 45
    ]

    rng_init = random.Random(seed)
    as_pool = AlleleSwapPool(max_buffer_per_class=2048)
    as_pool.observe_batch(
        rng_init.sample(elut_i, min(2048, len(elut_i)))
        + rng_init.sample(elut_ii_raw, min(2048, len(elut_ii_raw)))
    )

    print(
        f"[v84-cls2-h100] Loaded in {time.monotonic() - t0:.1f}s | "
        f"elut_ii={len(elut_ii_raw):,} (11-14mer={len(elut_ii_s):,}, "
        f"nested_masked={n_nested:,}, sister_pairs={len(sister_pairs):,}) | "
        f"pdb_crystals={len(crystal_rows)} | partB_al={len(allele_mhc_map)}",
        flush=True,
    )

    @torch.no_grad()
    def _eval_model(model: Any) -> dict[str, Any]:
        model.eval()

        def _pred(rows_in: Sequence[Observation]) -> list[float]:
            vals: list[float] = []
            for s0 in range(0, len(rows_in), 512):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    b = model.forward_batch(rows_in[s0 : s0 + 512], compute_receptors=False)
                prim = b["primary_mu"] if "primary_mu" in b else b["primary_values"]
                vals.extend(prim.float().cpu().tolist())
            return vals

        def _part_b(cls_k: str) -> dict[str, float]:
            alleles = list(part_b[f"class_{cls_k}_alleles"])
            pos_by_al: dict[str, list[dict[str, Any]]] = {a: [] for a in alleles}
            for r in part_b["positives"][cls_k]:
                if r["allele"] in pos_by_al and len(str(r.get("peptide", ""))) >= 5:
                    pos_by_al[r["allele"]].append(r)
            dec_pool = [
                r for r in part_b["decoy_pools"][cls_k] if len(str(r.get("peptide", ""))) >= 5
            ]
            p_ph, p_pr, p_ms = [], [], []
            for al in alleles:
                mhc = allele_mhc_map.get(al)
                plist = pos_by_al[al]
                if mhc is None or len(plist) < 3:
                    continue
                decs = dec_pool[: len(plist) * 99]
                obs_r: list[Observation] = []
                ys: list[float] = []
                for j, r in enumerate(plist):
                    obs_r.append(
                        Observation(
                            observation_id=f"p_{j}",
                            source="part_b",
                            endpoint="elution_observation",
                            peptide=str(r["peptide"]),
                            mhc=(mhc,),
                            context=Context(
                                source_n=str(r.get("source_n") or "") or None,
                                source_c=str(r.get("source_c") or "") or None,
                            ),
                        )
                    )
                    ys.append(1.0)
                for j, r in enumerate(decs):
                    obs_r.append(
                        Observation(
                            observation_id=f"d_{j}",
                            source="part_b",
                            endpoint="elution_observation",
                            peptide=str(r["peptide"]),
                            mhc=(mhc,),
                            context=Context(
                                source_n=str(r.get("source_n") or "") or None,
                                source_c=str(r.get("source_c") or "") or None,
                            ),
                        )
                    )
                    ys.append(0.0)
                s_ph, s_pr, s_ms = [], [], []
                for s0 in range(0, len(obs_r), 512):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                        out = model.forward_batch(obs_r[s0 : s0 + 512], compute_receptors=False)
                    if "row_pres_mu" in out:
                        s_ph.extend(out["row_log_n_surface_physics"].float().cpu().tolist())
                        s_pr.extend(out["row_pres_mu"].float().cpu().tolist())
                        s_ms.extend(out["row_obs_mu"].float().cpu().tolist())
                    else:
                        s_ph.extend(
                            out.get("row_log_n_surface_physics", out["row_log_n_surface"])
                            .float()
                            .cpu()
                            .tolist()
                        )
                        s_pr.extend(out["row_log_n_surface"].float().cpu().tolist())
                        s_ms.extend(out["q4"]["ms_observation"].float().cpu().tolist())
                y_arr = np.asarray(ys, dtype=np.float64)
                k = len(plist)
                p_ph.append(expected_top_k_ppv(np.asarray(s_ph), y_arr, k)[0])
                p_pr.append(expected_top_k_ppv(np.asarray(s_pr), y_arr, k)[0])
                p_ms.append(expected_top_k_ppv(np.asarray(s_ms), y_arr, k)[0])
            return {
                "phys": round(float(np.mean(p_ph)), 4),
                "pres": round(float(np.mean(p_pr)), 4),
                "ms": round(float(np.mean(p_ms)), 4),
            }

        p_ic1 = _pred(ic1_val)
        y_ic1 = [observation_target(r) for r in ic1_val]
        ic1_all = _safe_sp(y_ic1, p_ic1)
        ic1_canon = _safe_sp(y_ic1, _pred([replace(r, assay_method=None) for r in ic1_val]))
        rad_i = [
            i
            for i, r in enumerate(ic1_val)
            if r.assay_method and r.assay_method.detector == "radioactivity"
        ]
        ic1_rad = _safe_sp([y_ic1[i] for i in rad_i], [p_ic1[i] for i in rad_i])
        ic2_sp = _safe_sp([observation_target(r) for r in ic2_val], _pred(ic2_val))
        hl_f = _safe_sp([observation_target(r) for r in hl_1_flu], _pred(hl_1_flu))
        hl_r = _safe_sp([observation_target(r) for r in hl_1_rad], _pred(hl_1_rad))
        hl74 = (len(hl_1_flu) * hl_f + len(hl_1_rad) * hl_r) / (len(hl_1_flu) + len(hl_1_rad))
        pb1 = _part_b("I")
        pb2 = _part_b("II")
        geom_audit: dict[str, Any] = {}
        if getattr(model, "q0_geom_attn", None) is not None:
            cls1_als = [al for al in part_b["class_I_alleles"] if al in allele_mhc_map]
            cls2_als = [al for al in part_b["class_II_alleles"] if al in allele_mhc_map]
            probe_rows: list[Observation] = []
            probe_meta: list[tuple[str, str, str]] = []
            for al in cls1_als:
                m_obj = allele_mhc_map[al]
                for tag, pep in (("I_9mer", "NLVPMVATV"), ("I_12mer", "NLVPMVATVKLG")):
                    probe_rows.append(
                        Observation(
                            observation_id=f"ga:{al}:{tag}",
                            source="geom_audit",
                            endpoint="ic50",
                            peptide=pep,
                            mhc=(m_obj,),
                        )
                    )
                    probe_meta.append((al, "I", tag))
            for al in cls2_als:
                m_obj = allele_mhc_map[al]
                for tag, pep in (
                    ("II_15mer", "AAAPKYVKQNTLKLA"),
                    ("II_20mer", "AAAAAPKYVKQNTLKLAGGG"),
                ):
                    probe_rows.append(
                        Observation(
                            observation_id=f"ga:{al}:{tag}",
                            source="geom_audit",
                            endpoint="ic50",
                            peptide=pep,
                            mhc=(m_obj,),
                        )
                    )
                    probe_meta.append((al, "II", tag))
            if probe_rows:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    gb = model.forward_batch(probe_rows, compute_receptors=False)
                gd = (gb.get("q0") or {}).get("geom") or {}
                if gd:
                    eff_t0 = gd["eff_t0"].float().cpu().tolist()
                    eff_t1 = gd["eff_t1"].float().cpu().tolist()
                    n_pfr = gd["n_pfr_mass"].float().cpu().tolist()
                    c_pfr = gd["c_pfr_mass"].float().cpu().tolist()
                    b_exc = gd["bulge_excess"].float().cpu().tolist()
                    kn_u = gd["kappa_n_u"].float().cpu().tolist()
                    kc_u = gd["kappa_c_u"].float().cpu().tolist()
                    w0_u = gd["w0_u"].float().cpu().tolist()
                    gs_u = gd["gamma_short_u"].float().cpu().tolist()
                    gl_u = gd["gamma_long_u"].float().cpu().tolist()
                    bc_u = gd["bulge_center_u"].float().cpu().tolist()
                    bf_u = gd["bulge_flex_u"].float().cpu().tolist()
                    n_c1 = len(cls1_als)
                    geom_audit = {
                        "clsI_mean_kappa_n": round(float(np.mean(kn_u[:n_c1])), 3),
                        "clsI_mean_kappa_c": round(float(np.mean(kc_u[:n_c1])), 3),
                        "clsI_mean_w0": round(float(np.mean(w0_u[:n_c1])), 3),
                        "clsI_mean_gamma_short": round(float(np.mean(gs_u[:n_c1])), 3),
                        "clsI_mean_gamma_long": round(float(np.mean(gl_u[:n_c1])), 3),
                        "clsI_mean_bulge_flex": round(float(np.mean(bf_u[:n_c1])), 3),
                        "clsII_mean_kappa_n": round(float(np.mean(kn_u[n_c1:])), 3),
                        "clsII_mean_kappa_c": round(float(np.mean(kc_u[n_c1:])), 3),
                        "clsII_mean_w0": round(float(np.mean(w0_u[n_c1:])), 3),
                        "clsII_mean_gamma_short": round(float(np.mean(gs_u[n_c1:])), 3),
                        "clsII_mean_gamma_long": round(float(np.mean(gl_u[n_c1:])), 3),
                        "clsII_mean_bulge_flex": round(float(np.mean(bf_u[n_c1:])), 3),
                        "by_probe_tag": {
                            tag: {
                                "span": round(
                                    float(
                                        np.mean(
                                            [
                                                eff_t1[i] - eff_t0[i]
                                                for i, (_, _, t) in enumerate(probe_meta)
                                                if t == tag
                                            ]
                                        )
                                    ),
                                    3,
                                ),
                                "n_pfr": round(
                                    float(
                                        np.mean(
                                            [
                                                n_pfr[i]
                                                for i, (_, _, t) in enumerate(probe_meta)
                                                if t == tag
                                            ]
                                        )
                                    ),
                                    3,
                                ),
                                "c_pfr": round(
                                    float(
                                        np.mean(
                                            [
                                                c_pfr[i]
                                                for i, (_, _, t) in enumerate(probe_meta)
                                                if t == tag
                                            ]
                                        )
                                    ),
                                    3,
                                ),
                                "bulge_excess": round(
                                    float(
                                        np.mean(
                                            [
                                                b_exc[i]
                                                for i, (_, _, t) in enumerate(probe_meta)
                                                if t == tag
                                            ]
                                        )
                                    ),
                                    3,
                                ),
                            }
                            for tag in ("I_9mer", "I_12mer", "II_15mer", "II_20mer")
                        },
                        "per_allele": {
                            al: {
                                "kappa_n": round(kn_u[ai], 3),
                                "kappa_c": round(kc_u[ai], 3),
                                "w0": round(w0_u[ai], 3),
                                "gamma_long": round(gl_u[ai], 3),
                                "bulge_center": round(bc_u[ai], 3),
                            }
                            for ai, al in enumerate(cls1_als + cls2_als)
                        },
                    }
        return {
            "ic50_ii_sp": round(ic2_sp, 4),
            "ic50_ii_pct": round(100.0 * ic2_sp / _SOTA["ic50_ii"], 1),
            "part_b_ii": pb2,
            "part_b_ii_pres_pct": round(100.0 * pb2["pres"] / _SOTA["ppv_ii_99"], 1),
            "part_b_ii_phys_pct": round(100.0 * pb2["phys"] / _SOTA["ppv_ii_99"], 1),
            "ic50_i_sp": round(ic1_all, 4),
            "ic50_i_canon_sp": round(ic1_canon, 4),
            "ic50_i_rad_sp": round(ic1_rad, 4),
            "ic50_i_rad_pct": round(100.0 * ic1_rad / _SOTA["ic50_i"], 1),
            "part_b_i": pb1,
            "part_b_i_pres_pct": round(100.0 * pb1["pres"] / _SOTA["ppv_i_99"], 1),
            "part_b_i_phys_pct": round(100.0 * pb1["phys"] / _SOTA["ppv_i_99"], 1),
            "hl74_sp": round(hl74, 4),
            "hl74_pct_bigmhc": round(100.0 * hl74 / _SOTA["hl74_bigmhc"], 1),
            "hl74_pct_nmpstab": round(100.0 * hl74 / _SOTA["hl74_nmpstab"], 1),
            "geom_audit": geom_audit,
        }

    def _build_batches(
        *, use_curr: bool, use_nested: bool, use_crys: bool
    ) -> list[
        tuple[list[Observation], list[AlleleSwapGroup], list[tuple[Observation, Observation]]]
    ]:
        brng = random.Random(seed + 909)

        def _pick(pool: list[Observation], k: int) -> list[Observation]:
            return [pool[brng.randrange(len(pool))] for _ in range(k)] if pool else []

        def _decoy(length: int) -> tuple[str, str, str]:
            pseq = prot_seqs[brng.randrange(len(prot_seqs))]
            if len(pseq) <= length:
                return pseq[:length], "", ""
            st = brng.randrange(len(pseq) - length)
            return (
                pseq[st : st + length],
                pseq[max(0, st - 10) : st],
                pseq[st + length : st + length + 10],
            )

        def _bag(positives: list[Observation], k_neg: int = 5) -> list[Observation]:
            out: list[Observation] = []
            for pos in positives:
                out.append(pos)
                for j in range(k_neg):
                    dp, sn, sc = _decoy(len(pos.peptide))
                    out.append(
                        replace(
                            pos,
                            observation_id=f"{pos.observation_id}:d{j}",
                            peptide=dp,
                            value=0.0,
                            context=replace(
                                pos.context or Context(),
                                source_n=sn or None,
                                source_c=sc or None,
                            ),
                            provenance={"parent_observation_id": pos.observation_id},
                        )
                    )
            return out

        pool_ii = elut_ii_nested if use_nested else elut_ii_raw
        pool_s = elut_ii_ns if use_nested else elut_ii_s
        pool_l = elut_ii_nl if use_nested else elut_ii_l
        out_b: list[
            tuple[list[Observation], list[AlleleSwapGroup], list[tuple[Observation, Observation]]]
        ] = []
        for si in range(steps):
            pos_i = _pick(elut_i, 32)
            if use_curr:
                pos_ii = sample_class2_curriculum(
                    pool_s,
                    pool_l,
                    40,
                    brng,
                    step=si,
                    warmup_steps=max(1, steps // 2),
                    start_short_frac=0.65,
                )
            else:
                pos_ii = _pick(pool_ii, 40)
            rows = (
                _bag(pos_i, 5)
                + _bag(pos_ii, 5)
                + _pick(aff_i, 40)
                + _pick(aff_ii, 64)
                + _pick(stab, 24)
            )
            if use_crys and crystal_rows:
                rows.extend(_pick(crystal_rows, 16))
            as_grps = as_pool.sample_groups(
                rows, brng, anchors_per_class=16, negatives_per_anchor=16
            )
            sis = (
                [sister_pairs[brng.randrange(len(sister_pairs))] for _ in range(16)]
                if (use_nested and sister_pairs)
                else []
            )
            out_b.append((rows, as_grps, sis))
        return out_b

    all_arms = [
        ("A_poly_grid_base", "poly_grid", False, False, False),
        ("B_equiv_reg_conv", "poly_grid_equiv", False, False, False),
        ("C_equiv_short_curr", "poly_grid_equiv", True, False, False),
        ("D_equiv_nested_sets", "poly_grid_equiv", False, True, False),
        ("E_equiv_pdb_crystals", "poly_grid_equiv", False, False, True),
        ("F_all_three_combined", "poly_grid_equiv", True, True, True),
        ("G_geom_attn_base", "poly_grid_geom_attn", False, False, False),
        ("H_geom_attn_bootstrap", "poly_grid_geom_attn", True, True, True),
        ("REF_v6_pocket", "v6_ref", False, False, False),
    ]
    if arm_filter.strip():
        wanted = {x.strip() for x in arm_filter.split(",") if x.strip()}
        arms = [a for a in all_arms if a[0] in wanted]
    else:
        arms = [a for a in all_arms if a[0] not in ("G_geom_attn_base", "H_geom_attn_bootstrap")]

    summary: dict[str, Any] = {
        "hardware": {
            "requested_gpu": REQUESTED_GPU,
            "observed_gpu": gpu_name,
            "vram_gb": round(vram_gb, 2),
        },
        "dataset": {
            "elut_ii_rows": len(elut_ii_raw),
            "elut_ii_11_14mer": len(elut_ii_s),
            "nested_masked_rows": n_nested,
            "nested_sister_pairs": len(sister_pairs),
            "pdb_crystal_rows": len(crystal_rows),
        },
        "arms": {},
    }

    for name, q0_arch, use_curr, use_nested, use_crys in arms:
        batches = _build_batches(use_curr=use_curr, use_nested=use_nested, use_crys=use_crys)
        torch.manual_seed(seed)
        np.random.seed(seed)
        is_v6 = q0_arch == "v6_ref"
        if is_v6:
            model: Any = PrestoV6(
                PrestoV6Config(
                    d_model=d_model,
                    n_layers=n_layers,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=0.1,
                    arch_variant="v3_pocket_latent",
                    use_thymic_tolerance=False,
                )
            ).to(device)
            opt = torch.optim.AdamW(build_v6_param_groups(model, lr=lr, weight_decay=1e-2))
        else:
            model = PrestoV8(
                PrestoV8Config(
                    d_model=d_model,
                    n_layers=n_layers,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=0.1,
                    interaction_mode="add_proj",
                    q0_arch=q0_arch,
                    readout_mode="split_linear",
                    n_q0_layers=2,
                    n_pool_queries=4,
                    d_ctx=96,
                )
            ).to(device)
            opt = torch.optim.AdamW(
                build_v8_param_groups(
                    model, lr=lr, weight_decay=1e-2, q0_lr_mult=1.5, scalar_lr_mult=4.0
                )
            )
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        n_params = sum(p.numel() for p in model.parameters())
        famo = FAMOBalancer(prior_weights={"elution": 0.40, "affinity": 0.45, "stability": 0.15})

        t_arm = time.monotonic()
        as1_h: list[float] = []
        as2_h: list[float] = []
        evals: dict[str, Any] = {}
        for si, (rows, as_grps, sis) in enumerate(batches, start=1):
            w_sc = min(1.0, float(si) / float(max(1, warmup_steps)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * w_sc
            if isinstance(model, PrestoV6):
                m = train_step_v6(
                    model,
                    opt,
                    rows,
                    neg_focal_gamma=0.0,
                    elution_listwise_weight=0.25,
                    quant_pairwise_weight=0.35,
                    allele_swap_groups=as_grps,
                    allele_swap_weight=0.12,
                    max_grad_norm=5.0,
                    use_bf16=True,
                    famo_balancer=famo,
                )
            else:
                # Cosine-decay core alignment boost smoothly after step 50%
                ca_w = 0.30 if (use_nested or use_crys) else 0.0
                nc_w = 0.15 if use_nested else 0.0
                m = train_step_v8(
                    model,
                    opt,
                    rows,
                    neg_focal_gamma=0.0,
                    elution_listwise_weight=0.25,
                    quant_pairwise_weight=0.35,
                    core_align_weight=ca_w,
                    nested_sister_pairs=sis,
                    nested_consistency_weight=nc_w,
                    allele_swap_groups=as_grps,
                    allele_swap_weight=0.12,
                    max_grad_norm=5.0,
                    use_bf16=True,
                    famo_balancer=famo,
                )
            if "loss_allele_swap_I" in m:
                as1_h.append(m["loss_allele_swap_I"])
            if "loss_allele_swap_II" in m:
                as2_h.append(m["loss_allele_swap_II"])
            if si % eval_every == 0 or si == steps:
                ev = _eval_model(model)
                ev["asI_tail20"] = round(float(np.mean(as1_h[-20:])), 4) if as1_h else 0.0
                ev["asII_tail20"] = round(float(np.mean(as2_h[-20:])), 4) if as2_h else 0.0
                ev["loss_elut"] = round(m.get("loss_elution", 0.0), 4)
                ev["elapsed_s"] = round(time.monotonic() - t_arm, 1)
                evals[f"step_{si}"] = ev
                print(
                    f"==> [{name:21s}] step={si:3d}/{steps} ({ev['elapsed_s']:5.1f}s) | "
                    f"IC50_II={ev['ic50_ii_sp']:.3f} ({ev['ic50_ii_pct']:4.1f}% SoTA) | "
                    f"1:99 II={ev['part_b_ii']['pres']:.3f} ({ev['part_b_ii_pres_pct']:4.1f}%, "
                    f"Phys={ev['part_b_ii']['phys']:.3f}) | asII={ev['asII_tail20']:.3f} | "
                    f"1:99 I={ev['part_b_i']['pres']:.3f} ({ev['part_b_i_pres_pct']:4.1f}%) | "
                    f"asI={ev['asI_tail20']:.3f} | IC50_I_rad={ev['ic50_i_rad_sp']:.3f} | "
                    f"HL74={ev['hl74_sp']:.3f} ({ev['hl74_pct_nmpstab']:4.1f}% NMPstab)",
                    flush=True,
                )
                if ev.get("geom_audit"):
                    ga = ev["geom_audit"]
                    pt = ga.get("by_probe_tag") or {}
                    print(
                        f"    [geom_audit] ClsI(kN={ga['clsI_mean_kappa_n']:.2f}, "
                        f"kC={ga['clsI_mean_kappa_c']:.2f}, w0={ga['clsI_mean_w0']:.2f}, "
                        f"12m_bulge={pt.get('I_12mer', {}).get('bulge_excess', 0):.2f}) | "
                        f"ClsII(kN={ga['clsII_mean_kappa_n']:.2f}, "
                        f"kC={ga['clsII_mean_kappa_c']:.2f}, w0={ga['clsII_mean_w0']:.2f}, "
                        f"20m_span={pt.get('II_20mer', {}).get('span', 0):.2f}, "
                        f"20m_pfr={pt.get('II_20mer', {}).get('n_pfr', 0):.2f}/"
                        f"{pt.get('II_20mer', {}).get('c_pfr', 0):.2f})",
                        flush=True,
                    )

        summary["arms"][name] = {
            "params": n_params,
            "ms_per_step": round(1000.0 * (time.monotonic() - t_arm) / steps, 1),
            "evals": evals,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        try:
            modal = importlib.import_module("modal")

            modal.Volume.from_name(VOLUME_NAME).commit()
        except Exception:
            pass

    print(f"[v84-cls2-h100] ALL 7 ARMS COMPLETE -> {out_dir / 'summary.json'}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    steps: int = 500,
    eval_every: int = 250,
    d_model: int = 192,
    n_layers: int = 3,
    n_heads: int = 6,
    d_ff: int = 768,
    lr: float = 3.5e-4,
    warmup_steps: int = 50,
    seed: int = 42,
    max_elut_cls2: int = 200000,
    arm_filter: str = "",
) -> None:
    res = run_class2_ablation.remote(
        steps=steps,
        eval_every=eval_every,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        lr=lr,
        warmup_steps=warmup_steps,
        seed=seed,
        max_elut_cls2=max_elut_cls2,
        arm_filter=arm_filter,
    )
    print(json.dumps(res, indent=2))
