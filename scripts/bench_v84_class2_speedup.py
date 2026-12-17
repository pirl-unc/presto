#!/usr/bin/env python3
"""Controlled 6-arm Class II binding-core speedup ablation for Presto V8.4 (MPS/CUDA).

Tests all three proposed Class II core-alignment mechanisms individually and combined
under identical seed, LR, real human proteome decoys, and canonical validation suites
(``test_accessed=False``), reporting every metric in ``% of Best External Specialist SoTA``:

  A. ``A_poly_grid_base``        : current live H100! V8.4 ``poly_grid`` baseline
  B. ``B_equiv_reg_conv``        : shift-equivariant ``poly_grid_equiv`` (d=1+d=2 conv + g1/g2 LN)
  C. ``C_equiv_plus_short_curr`` : B + 11–14mer Class II length warm-up curriculum
  D. ``D_equiv_plus_nested_sets``: B + nested-set MS core intersection masks & sister consistency
  E. ``E_equiv_plus_pdb_crystals``: B + 151 embargo-clean X-ray PDB Class II crystal cores
  F. ``F_all_three_combined``    : B + all three mechanisms combined!
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from presto.data.ectodomain import ensure_4domain_mhc
from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.allele_swap import AlleleSwapGroup, AlleleSwapPool
from presto.training.class2_core_bootstrap import (
    build_nested_set_annotations,
    load_crystal_register_observations,
    sample_class2_curriculum,
)
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import is_unit_suspect_stability_row, observation_target
from presto.training.train_v8 import build_v8_param_groups, train_step_v8
from scripts.bench_v83_q0_falsification import (
    _ALLELE_CAT_PATH,
    _H281_DIR,
    _PART_B_PATH,
    _SOTA,
    _VAL_DIR,
    _W10_DIR,
    _eval_part_b_99,
    _load_obs,
    _predict_primary,
    _safe_spearman,
)

_CRYSTAL_PATH = _W10_DIR / "crystal-registers-v41.jsonl.gz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--part-b-ratio", type=int, default=99)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("/tmp/v84_class2_speedup_ablation.json"),
    )
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"[v84-cls2] device={device} steps={args.steps} d={args.d_model} lr={args.lr}",
        flush=True,
    )

    rng = random.Random(args.seed)
    mhc_cache: dict[tuple[Any, ...], MHCInput] = {}
    t0 = time.monotonic()

    elut_i = _load_obs(
        _H281_DIR / "elution_ms_positives_cls1.parquet",
        max_rows=10000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    elut_ii_raw = _load_obs(
        _H281_DIR / "elution_ms_positives_cls2.parquet",
        max_rows=20000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    elut_ii_nested, sister_pairs = build_nested_set_annotations(elut_ii_raw)
    n_nested_masked = sum(
        1 for r in elut_ii_nested if (r.provenance or {}).get("nested_core_span") is not None
    )
    elut_ii_short = [r for r in elut_ii_raw if 11 <= len(r.peptide) <= 14]
    elut_ii_long = [r for r in elut_ii_raw if len(r.peptide) >= 15]
    elut_ii_nested_short = [r for r in elut_ii_nested if 11 <= len(r.peptide) <= 14]
    elut_ii_nested_long = [r for r in elut_ii_nested if len(r.peptide) >= 15]

    crystal_rows = load_crystal_register_observations(_CRYSTAL_PATH)

    bind_i = _load_obs(
        _H281_DIR / "binding_and_stability_cls1.parquet",
        max_rows=8000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    bind_ii = _load_obs(
        _H281_DIR / "binding_and_stability_cls2.parquet",
        max_rows=10000,
        rng=rng,
        mhc_cache=mhc_cache,
    )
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

    aff_val = _load_obs(
        _VAL_DIR / "affinity-validation.parquet", max_rows=0, rng=rng, mhc_cache=mhc_cache
    )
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
    hl_val_all = _load_obs(
        _VAL_DIR / "purified-half_life-validation.parquet",
        max_rows=0,
        rng=rng,
        mhc_cache=mhc_cache,
    )
    hl_1_flu = [
        r
        for r in hl_val_all
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "fluorescence"
    ]
    hl_1_rad = [
        r
        for r in hl_val_all
        if r.qualifier == "="
        and not is_unit_suspect_stability_row(r)
        and r.mhc
        and r.mhc[0].mhc_class == "I"
        and r.assay_method
        and r.assay_method.detector == "radioactivity"
    ]

    with gzip.open(_PART_B_PATH, "rt", encoding="utf-8") as fh:
        part_b = json.load(fh)
    allele_cat = json.loads(_ALLELE_CAT_PATH.read_text(encoding="utf-8"))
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

    prot_pf = pq.ParquetFile(_H281_DIR / "host_protein_sequences.parquet")
    prot_seqs = [
        str(s)
        for s in prot_pf.read_row_group(0, columns=["sequence"])["sequence"].to_pylist()
        if isinstance(s, str) and len(s) >= 45
    ]

    as_pool = AlleleSwapPool(max_buffer_per_class=1024)
    as_pool.observe_batch(
        rng.sample(elut_i, min(1024, len(elut_i)))
        + rng.sample(elut_ii_raw, min(1024, len(elut_ii_raw)))
    )

    print(
        f"[v84-cls2] Loaded in {time.monotonic() - t0:.1f}s | "
        f"elut_ii={len(elut_ii_raw)} (11-14mer={len(elut_ii_short)}, "
        f"nested_masked={n_nested_masked}, sister_pairs={len(sister_pairs)}) | "
        f"pdb_crystals={len(crystal_rows)} | partB_al={len(allele_mhc_map)}",
        flush=True,
    )

    def _build_batches(
        *,
        use_short_curr: bool,
        use_nested: bool,
        use_crystals: bool,
    ) -> list[
        tuple[list[Observation], list[AlleleSwapGroup], list[tuple[Observation, Observation]]]
    ]:
        brng = random.Random(args.seed + 909)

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

        def _bag(positives: list[Observation], k_neg: int = 4) -> list[Observation]:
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

        out_batches: list[
            tuple[list[Observation], list[AlleleSwapGroup], list[tuple[Observation, Observation]]]
        ] = []
        pool_ii = elut_ii_nested if use_nested else elut_ii_raw
        pool_s = elut_ii_nested_short if use_nested else elut_ii_short
        pool_l = elut_ii_nested_long if use_nested else elut_ii_long

        for si in range(args.steps):
            pos_i = _pick(elut_i, 14)
            if use_short_curr:
                pos_ii = sample_class2_curriculum(
                    pool_s,
                    pool_l,
                    18,
                    brng,
                    step=si,
                    warmup_steps=max(1, args.steps // 2),
                    start_short_frac=0.65,
                )
            else:
                pos_ii = _pick(pool_ii, 18)
            rows = (
                _bag(pos_i, 4)
                + _bag(pos_ii, 4)
                + _pick(aff_i, 18)
                + _pick(aff_ii, 28)
                + _pick(stab, 10)
            )
            if use_crystals and crystal_rows:
                rows.extend(_pick(crystal_rows, 8))
            as_grps = as_pool.sample_groups(rows, brng, anchors_per_class=8, negatives_per_anchor=8)
            sis = (
                [sister_pairs[brng.randrange(len(sister_pairs))] for _ in range(8)]
                if (use_nested and sister_pairs)
                else []
            )
            out_batches.append((rows, as_grps, sis))
        return out_batches

    arms = [
        ("A_poly_grid_base", "poly_grid", False, False, False),
        ("B_equiv_reg_conv", "poly_grid_equiv", False, False, False),
        ("C_equiv_short_curr", "poly_grid_equiv", True, False, False),
        ("D_equiv_nested_sets", "poly_grid_equiv", False, True, False),
        ("E_equiv_pdb_crystals", "poly_grid_equiv", False, False, True),
        ("F_all_three_combined", "poly_grid_equiv", True, True, True),
    ]

    summary: dict[str, Any] = {}
    for name, q0_arch, use_curr, use_nested, use_crys in arms:
        batches = _build_batches(
            use_short_curr=use_curr, use_nested=use_nested, use_crystals=use_crys
        )
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cfg = PrestoV8Config(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=4,
            d_ff=args.d_model * 2,
            dropout=0.1,
            interaction_mode="add_proj",
            q0_arch=q0_arch,
            readout_mode="split_linear",
            n_q0_layers=2,
            n_pool_queries=2,
            d_ctx=64,
        )
        model = PrestoV8(cfg).to(device)
        opt = torch.optim.AdamW(
            build_v8_param_groups(
                model, lr=args.lr, weight_decay=1e-2, q0_lr_mult=1.5, scalar_lr_mult=4.0
            )
        )
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        famo = FAMOBalancer(prior_weights={"elution": 0.40, "affinity": 0.45, "stability": 0.15})
        t_c = time.monotonic()
        as2_hist: list[float] = []
        last_m: dict[str, float] = {}
        for si, (rows, as_grps, sis) in enumerate(batches, start=1):
            w_sc = min(1.0, float(si) / float(max(1, args.warmup)))
            for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                pg["lr"] = blr * w_sc
            m = train_step_v8(
                model,
                opt,
                rows,
                neg_focal_gamma=0.0,
                elution_listwise_weight=0.25,
                quant_pairwise_weight=0.35,
                core_align_weight=0.30 if (use_nested or use_crys) else 0.0,
                nested_sister_pairs=sis,
                nested_consistency_weight=0.15 if use_nested else 0.0,
                allele_swap_groups=as_grps,
                allele_swap_weight=0.15,
                max_grad_norm=5.0,
                use_bf16=False,
                famo_balancer=famo,
            )
            last_m = m
            if "loss_allele_swap_II" in m:
                as2_hist.append(m["loss_allele_swap_II"])
            if si in (1, args.steps // 2, args.steps):
                print(
                    f"  [{name:22s}] st={si:3d}/{args.steps} "
                    f"elut={m.get('loss_elution', 0):.3f} aff={m.get('loss_affinity', 0):.3f} "
                    f"asI={m.get('loss_allele_swap_I', 0):.3f} "
                    f"asII={m.get('loss_allele_swap_II', 0):.3f} "
                    f"ca={m.get('loss_core_align', 0):.3f} "
                    f"nc={m.get('loss_nested_consistency', 0):.3f}",
                    flush=True,
                )
        train_sec = time.monotonic() - t_c

        p_ic1 = _predict_primary(model, ic1_val)
        y_ic1 = [observation_target(r) for r in ic1_val]
        rad_i = [
            i
            for i, r in enumerate(ic1_val)
            if r.assay_method and r.assay_method.detector == "radioactivity"
        ]
        ic1_rad = _safe_spearman([y_ic1[i] for i in rad_i], [p_ic1[i] for i in rad_i])
        ic2_sp = _safe_spearman(
            [observation_target(r) for r in ic2_val], _predict_primary(model, ic2_val)
        )
        hl_f = _safe_spearman(
            [observation_target(r) for r in hl_1_flu], _predict_primary(model, hl_1_flu)
        )
        hl_r = _safe_spearman(
            [observation_target(r) for r in hl_1_rad], _predict_primary(model, hl_1_rad)
        )
        hl74 = (len(hl_1_flu) * hl_f + len(hl_1_rad) * hl_r) / (len(hl_1_flu) + len(hl_1_rad))
        pb1 = _eval_part_b_99(
            model, part_b, allele_mhc_map, "I", max_decoys_per_pos=args.part_b_ratio
        )
        pb2 = _eval_part_b_99(
            model, part_b, allele_mhc_map, "II", max_decoys_per_pos=args.part_b_ratio
        )
        as2_tail = float(np.mean(as2_hist[-10:])) if as2_hist else 0.0
        res = {
            "params": sum(p.numel() for p in model.parameters()),
            "ms_per_step": round(1000.0 * train_sec / args.steps, 1),
            "loss_elut_end": round(last_m.get("loss_elution", 0.0), 4),
            "loss_asII_tail10": round(as2_tail, 4),
            "ic50_ii_sp": round(ic2_sp, 4),
            "ic50_ii_pct": round(100.0 * ic2_sp / _SOTA["ic50_ii"], 1),
            "part_b_ii": pb2,
            "part_b_ii_pres_pct": round(100.0 * pb2["pres"] / _SOTA["ppv_ii_99"], 1),
            "part_b_ii_phys_pct": round(100.0 * pb2["phys"] / _SOTA["ppv_ii_99"], 1),
            "ic50_i_rad_sp": round(ic1_rad, 4),
            "ic50_i_rad_pct": round(100.0 * ic1_rad / _SOTA["ic50_i"], 1),
            "part_b_i": pb1,
            "part_b_i_pres_pct": round(100.0 * pb1["pres"] / _SOTA["ppv_i_99"], 1),
            "hl74_sp": round(hl74, 4),
            "hl74_pct_nmpstab": round(100.0 * hl74 / _SOTA["hl74_nmpstab"], 1),
        }
        summary[name] = res
        print(
            f"==> [{name:22s}] {res['ms_per_step']:6.1f}ms/st | "
            f"IC50_II={res['ic50_ii_sp']:.3f} ({res['ic50_ii_pct']:4.1f}% SoTA) | "
            f"1:99 II Pres={pb2['pres']:.3f} ({res['part_b_ii_pres_pct']:4.1f}%, "
            f"Phys={pb2['phys']:.3f}) | asII_10={as2_tail:.3f} | "
            f"1:99 I Pres={pb1['pres']:.3f} ({res['part_b_i_pres_pct']:4.1f}%) | "
            f"IC50_I_rad={res['ic50_i_rad_sp']:.3f} ({res['ic50_i_rad_pct']:4.1f}%) | "
            f"HL74={res['hl74_sp']:.3f} ({res['hl74_pct_nmpstab']:4.1f}% NMPstab)",
            flush=True,
        )

    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[v84-cls2] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
