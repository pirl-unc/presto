"""Held-out evaluation suites, Part-B validation helpers, and stability supplement merging."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from presto.data.modular import MHCInput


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


def evaluate_suites(
    model: Any,
    *,
    aff_val: Sequence[Any],
    hl_val: Sequence[Any],
    tc_val: Sequence[Any],
    ppv_suite: Mapping[str, Any] | None = None,
    allele_cat: Mapping[str, Any] | None = None,
    step_num: int = 0,
    include_999: bool = False,
    chunk_size: int = 256,
    q1_proc_val: Sequence[Any] = (),
    cross_species_val: Sequence[Any] = (),
    expanded_stability_val: Sequence[Any] = (),
    val_history: Sequence[Mapping[str, Any]] = (),
    corpus_manifest: Mapping[str, Any] | None = None,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Run held-out validation with canonical targets, method tracks, Part B & 4 Release Gates."""
    import torch

    with torch.no_grad():
        return _evaluate_suites_impl(
            model,
            aff_val=aff_val,
            hl_val=hl_val,
            tc_val=tc_val,
            ppv_suite=ppv_suite,
            allele_cat=allele_cat,
            step_num=step_num,
            include_999=include_999,
            chunk_size=chunk_size,
            q1_proc_val=q1_proc_val,
            cross_species_val=cross_species_val,
            expanded_stability_val=expanded_stability_val,
            val_history=val_history,
            corpus_manifest=corpus_manifest,
            use_bf16=use_bf16,
        )


def _evaluate_suites_impl(
    model: Any,
    *,
    aff_val: Sequence[Any],
    hl_val: Sequence[Any],
    tc_val: Sequence[Any],
    ppv_suite: Mapping[str, Any] | None = None,
    allele_cat: Mapping[str, Any] | None = None,
    step_num: int = 0,
    include_999: bool = False,
    chunk_size: int = 256,
    q1_proc_val: Sequence[Any] = (),
    cross_species_val: Sequence[Any] = (),
    expanded_stability_val: Sequence[Any] = (),
    val_history: Sequence[Mapping[str, Any]] = (),
    corpus_manifest: Mapping[str, Any] | None = None,
    use_bf16: bool = False,
) -> dict[str, Any]:
    """Run held-out validation with canonical targets, method tracks, Part B & 4 Release Gates."""
    from contextlib import nullcontext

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
    from presto.training.release_gates import (
        evaluate_cross_species_suite,
        evaluate_q1_direct_cleavage,
        expected_top_k_ppv,
        run_mechanistic_audit,
        summarize_release_gates,
    )

    has_part_b = ppv_suite is not None and allele_cat is not None
    resolved: dict[str, dict[str, MHCInput]] = {"I": {}, "II": {}}
    digest: str | None = None
    if has_part_b:
        assert ppv_suite is not None and allele_cat is not None
        validate_part_b_suite(ppv_suite, allele_cat, include_999=include_999)
        resolved, digest = resolve_part_b_inputs(ppv_suite, allele_cat)
        for previous in [corpus_manifest or {}, *val_history]:
            prev_dig = previous.get("ppv_mhc_sha256")
            if prev_dig is not None and prev_dig != digest:
                raise ValueError("Part B resolved MHC inputs changed within this run")
    model.eval()
    t_ev = time.monotonic()
    _first_p = next(model.parameters(), None)
    _eval_on_cuda = bool(_first_p is not None and _first_p.device.type == "cuda")
    _amp_ctx: Any = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=True,
            cache_enabled=False,
        )
        if (bool(use_bf16) and _eval_on_cuda)
        else nullcontext()
    )

    def _mhc_from_cat(cls_k: str, al: str) -> MHCInput:
        assert allele_cat is not None
        return resolved[cls_k].get(al) or _catalog_mhc(allele_cat, cls_k, al)

    @torch.no_grad()
    def _score_batches(obs_list: Sequence[Observation]) -> dict[str, np.ndarray]:
        pres_l, phys_l, ms_l, prim_l, mm_l = [], [], [], [], []
        with _amp_ctx:
            for i in range(0, len(obs_list), chunk_size):
                sub = obs_list[i : i + chunk_size]
                b = model.forward_batch(sub, compute_receptors=False)
                surf = b["row_log_n_surface"].float().cpu().numpy()
                phys = (
                    b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
                )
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
    for cls_k in ("I", "II") if has_part_b else ():
        assert ppv_suite is not None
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

    # 5. GrooveGeometry audit (V8 sliding softpocket)
    gg_audit: dict[str, dict[str, float]] = {}
    if (
        has_part_b
        and allele_cat is not None
        and getattr(model, "q0_sliding_head", None) is not None
        and hasattr(model, "forward_batch")
    ):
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
            with torch.no_grad(), _amp_ctx:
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
    if has_part_b and hasattr(model, "forward_batch") and hasattr(model, "training"):
        assert ppv_suite is not None
        c1_al = next(iter(ppv_suite["class_I_alleles"]), None)
        c2_al = next(iter(ppv_suite["class_II_alleles"]), None)
        if c1_al and c2_al:
            m_c1 = _mhc_from_cat("I", c1_al)
            m_c2 = _mhc_from_cat("II", c2_al)
            mech_audit = run_mechanistic_audit(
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

    def _fmt_f(x: Any) -> str:
        return f"{x:.4f}" if isinstance(x, (int, float)) else "n/a"

    print(
        f"[v6-val] step={step_num:4d} ({rec['eval_sec']}s) | "
        f"1:99 I={_fmt_f(rec.get('ppv_1to99_I_pres'))} "
        f"(zf={rec.get('ppv_1to99_I_pres_zero_flank')} "
        f"Phys={_fmt_f(rec.get('ppv_1to99_I_physics'))}) | "
        f"II={_fmt_f(rec.get('ppv_1to99_II_pres'))} "
        f"(zf={rec.get('ppv_1to99_II_pres_zero_flank')} "
        f"Phys={_fmt_f(rec.get('ppv_1to99_II_physics'))}) | "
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


# Backward-compatibility alias
evaluate_v6_suites = evaluate_suites
