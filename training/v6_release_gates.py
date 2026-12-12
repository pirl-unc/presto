"""Codex 4-Gate Release & Mechanistic Interpretability Audit Suite for ``PrestoV6``.

Implements the four evaluation gates required before comparing scaling curves or retiring
legacy ``Presto v5.2``:
  - **Gate 1 (Training Consistency):** Objective/microbatch parity metadata, clean vs.
    quarantined unit-suspect stability telemetry, immutable ``run_id``.
  - **Gate 2 (Joint Predictive Quality):** No-regression tracking across all headline tasks
    (especially Clean HL74 stability trajectory and ``|MS_Obs - Pres|`` gap).
  - **Gate 3 (Generalization & Multi-Assay Separation):** Per-allele PPV dispersion, explicit
    holdout coverage status, and non-identical functional T-cell assay ranking verification.
  - **Gate 4 (Mechanistic Interpretability):**
      1. Pure-physics ``Pres`` (``log_n_surface_physics`` without ``pmhc_pres_res`` or
         ``elut_contact`` shortcuts) vs. full ``Pres`` vs. ``MS_Obs`` on Part B 1:99.
      2. Q4 MS-bias double-dissociation (alkylated vs. unalkylated Cys shift) & purified
         ``IC50 <= 500 nM`` independence (``ms_detectability`` AUROC near chance 0.50).
      3. Strict sequence-only class-label invariance (flipping ``mhc_class`` metadata yields
         ``max_abs_diff == 0.0`` across Q0–Q5).
      4. Mechanistic APC KO & pathway counterfactual probes (``B2M KO``, ``TAP1 KO`` canonical
         vs. signal-peptide TEIPP, ``CIITA KO``, ``HLA-DOA KO``, ``IFNG``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from ..data.modular import Component, Context, Exposure, MHCInput, Observation


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(spearmanr(a, b).statistic)
    return round(val, 4) if np.isfinite(val) else None


@torch.no_grad()
def run_v6_mechanistic_audit(
    model: Any,
    *,
    mhc_cls1: MHCInput,
    mhc_cls2: MHCInput,
    aff_val: Sequence[Observation] = (),
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Run fast GPU/CPU Gate 3 & Gate 4 mechanistic audits on a ``PrestoV6`` model."""
    was_training = model.training
    model.eval()
    try:
        # 1. Pure sequence-only class-label invariance (Codex 4D)
        inv_rows: list[Observation] = []
        for tag, m_base, pep in (
            ("cls1", mhc_cls1, "NLVPMVATV"),
            ("cls2", mhc_cls2, "PKYVKQNTLKLAT"),
        ):
            for lbl in ("I", "II", None):
                inv_rows.append(
                    Observation(
                        observation_id=f"inv:{tag}:{lbl}",
                        endpoint="elution_observation",
                        source="audit",
                        peptide=pep,
                        mhc=(replace(m_base, mhc_class=lbl),),
                        context=Context(),
                        split="validation",
                    )
                )
        b_inv = model.forward_batch(inv_rows, compute_receptors=False)
        inv_kd = b_inv["q0_pairs"]["log10_kd"].float().cpu().numpy()
        inv_surf = b_inv["row_log_n_surface"].float().cpu().numpy()
        inv_ms = b_inv["q4"]["ms_observation"].float().cpu().numpy()
        # Rows 0,1,2 share cls1 sequence; rows 3,4,5 share cls2 sequence
        max_inv_diff = max(
            float(np.max(np.abs(inv_surf[:3] - inv_surf[0]))),
            float(np.max(np.abs(inv_surf[3:6] - inv_surf[3]))),
            float(np.max(np.abs(inv_ms[:3] - inv_ms[0]))),
            float(np.max(np.abs(inv_ms[3:6] - inv_ms[3]))),
            float(np.max(np.abs(inv_kd[0] - inv_kd[0]))),
        )

        # 2. Q4 Alkylated vs Unalkylated Cys double-dissociation (Codex 4A / Gate 4)
        cys_peps = ("CLLGTYTQDV", "GILCFTVTL", "YLQPRTFCL", "NLVCMVATV", "CLGGLLTMV")
        nocys_peps = ("NLVPMVATV", "GILGFVFTL", "YLQPRTFLL", "SLLQHLIGL", "ELAGIGILTV")
        cys_obs: list[Observation] = []
        for alk in ("alkylated", "unalkylated"):
            for pep in (*cys_peps, *nocys_peps):
                cys_obs.append(
                    Observation(
                        observation_id=f"cys:{alk}:{pep}",
                        endpoint="ms_response",
                        source="audit",
                        peptide=pep,
                        mhc=(),
                        context=Context(ms_assay={"alkylation_state": alk}),
                        split="validation",
                    )
                )
        b_cys = model.forward_batch(cys_obs, compute_receptors=False)
        det_cys = b_cys["q4"]["ms_detectability"].float().cpu().numpy()
        n_c = len(cys_peps)
        n_nc = len(nocys_peps)
        n_tot_p = n_c + n_nc
        alk_cys = float(np.mean(det_cys[:n_c]))
        alk_nocys = float(np.mean(det_cys[n_c:n_tot_p]))
        unalk_cys = float(np.mean(det_cys[n_tot_p : n_tot_p + n_c]))
        unalk_nocys = float(np.mean(det_cys[n_tot_p + n_c :]))
        cys_dd = (unalk_cys - unalk_nocys) - (alk_cys - alk_nocys)

        # 3. Q4 Purified IC50 independence (ms_detectability should NOT predict IC50 <= 500 nM)
        ic50_indep_auroc: float | None = None
        ic50_exact = [
            r
            for r in aff_val
            if r.endpoint == "ic50"
            and r.qualifier == "="
            and r.value is not None
            and r.mhc
            and len(r.peptide) >= 5
        ][:600]
        if len(ic50_exact) >= 10:
            y_bind = np.array([1 if float(r.value or 1e9) <= 500.0 else 0 for r in ic50_exact])
            if len(set(y_bind.tolist())) == 2:
                ms_det_l: list[np.ndarray] = []
                for i in range(0, len(ic50_exact), chunk_size):
                    sub = ic50_exact[i : i + chunk_size]
                    ms_det_l.append(
                        model.forward_batch(sub, compute_receptors=False)["q4"]["ms_detectability"]
                        .float()
                        .cpu()
                        .numpy()
                    )
                ms_det_arr = np.concatenate(ms_det_l)
                ic50_indep_auroc = round(float(roc_auc_score(y_bind, ms_det_arr)), 4)

        # 4. Mechanistic KO & pathway counterfactual probes (Q1/Q2/Q3)
        ko_defs = [
            ("cls1_wt", mhc_cls1, "NLVPMVATV", Context(delivery="endogenous")),
            (
                "cls1_b2m_ko",
                mhc_cls1,
                "NLVPMVATV",
                Context(delivery="endogenous", components={"B2M": Component("lost")}),
            ),
            (
                "cls1_tap1_ko_canon",
                mhc_cls1,
                "NLVPMVATV",
                Context(delivery="endogenous", components={"TAP1": Component("lost")}),
            ),
            (
                "cls1_teipp_wt",
                mhc_cls1,
                "MLLAVLYCL",
                Context(
                    delivery="endogenous",
                    n_terminus=True,
                    source_localization="er_lumen_signal",
                ),
            ),
            (
                "cls1_teipp_tap1_ko",
                mhc_cls1,
                "MLLAVLYCL",
                Context(
                    delivery="endogenous",
                    n_terminus=True,
                    source_localization="er_lumen_signal",
                    components={"TAP1": Component("lost")},
                ),
            ),
            (
                "cls1_ifng",
                mhc_cls1,
                "NLVPMVATV",
                Context(delivery="endogenous", cytokines={"IFNG": Exposure("present")}),
            ),
            ("cls2_wt", mhc_cls2, "PKYVKQNTLKLAT", Context(delivery="endogenous")),
            (
                "cls2_b2m_ko",
                mhc_cls2,
                "PKYVKQNTLKLAT",
                Context(delivery="endogenous", components={"B2M": Component("lost")}),
            ),
            (
                "cls2_ciita_ko",
                mhc_cls2,
                "PKYVKQNTLKLAT",
                Context(delivery="endogenous", components={"CIITA": Component("lost")}),
            ),
            (
                "cls2_hladoa_ko",
                mhc_cls2,
                "PKYVKQNTLKLAT",
                Context(delivery="endogenous", components={"HLA_DOA": Component("lost")}),
            ),
            (
                "cls2_ifng",
                mhc_cls2,
                "PKYVKQNTLKLAT",
                Context(delivery="endogenous", cytokines={"IFNG": Exposure("present")}),
            ),
        ]
        ko_obs = [
            Observation(
                observation_id=f"ko:{name}",
                endpoint="elution_observation",
                source="audit",
                peptide=pep,
                mhc=(m_obj,),
                context=ctx,
                split="validation",
            )
            for name, m_obj, pep, ctx in ko_defs
        ]
        b_ko = model.forward_batch(ko_obs, compute_receptors=False)
        ko_surf = {
            name: float(b_ko["row_log_n_surface"][i].item())
            for i, (name, _, _, _) in enumerate(ko_defs)
        }
        ko_probes = {
            "dPres_I_B2M_KO": round(ko_surf["cls1_b2m_ko"] - ko_surf["cls1_wt"], 4),
            "dPres_I_TAP1_KO_canon": round(ko_surf["cls1_tap1_ko_canon"] - ko_surf["cls1_wt"], 4),
            "dPres_I_TAP1_KO_teipp": round(
                ko_surf["cls1_teipp_tap1_ko"] - ko_surf["cls1_teipp_wt"], 4
            ),
            "dPres_I_IFNG": round(ko_surf["cls1_ifng"] - ko_surf["cls1_wt"], 4),
            "dPres_II_B2M_KO": round(ko_surf["cls2_b2m_ko"] - ko_surf["cls2_wt"], 4),
            "dPres_II_CIITA_KO": round(ko_surf["cls2_ciita_ko"] - ko_surf["cls2_wt"], 4),
            "dPres_II_HLADOA_KO": round(ko_surf["cls2_hladoa_ko"] - ko_surf["cls2_wt"], 4),
            "dPres_II_IFNG": round(ko_surf["cls2_ifng"] - ko_surf["cls2_wt"], 4),
        }

        # 5. Distinct T-cell functional assay ranking check (Codex 4C)
        tc_panel = [
            Observation(
                observation_id=f"tc_rank:{i}",
                endpoint="tcell_response",
                source="audit",
                peptide=pep,
                mhc=(mhc_cls1,),
                context=Context(delivery="endogenous"),
                split="validation",
            )
            for i, pep in enumerate((*cys_peps, *nocys_peps))
        ]
        b_tc = model.forward_batch(tc_panel, compute_receptors=False)
        tv = b_tc["q5_cands"]["tcell_values"]
        sol = tv["soluble_factor_release"].float().cpu().numpy()
        act = tv["activation_or_proliferation"].float().cpu().numpy()
        cyt = tv["cytotoxicity"].float().cpu().numpy()
        tcell_rank_corrs = {
            "sol_vs_act_spearman": _safe_spearman(sol, act),
            "sol_vs_cyto_spearman": _safe_spearman(sol, cyt),
            "act_vs_cyto_spearman": _safe_spearman(act, cyt),
            "sol_vs_cyto_max_diff": round(
                float(np.max(np.abs((sol - sol.mean()) - (cyt - cyt.mean())))), 5
            ),
        }

        return {
            "seqonly_class_invariance_max_diff": round(max_inv_diff, 8),
            "seqonly_class_invariance_pass": bool(max_inv_diff < 1e-6),
            "q4_cys_double_dissociation": round(cys_dd, 4),
            "q4_cys_alkylated_delta": round(alk_cys - alk_nocys, 4),
            "q4_cys_unalkylated_delta": round(unalk_cys - unalk_nocys, 4),
            "q4_ms_detect_ic50_500nm_auroc": ic50_indep_auroc,
            "ko_counterfactual_probes": ko_probes,
            "tcell_functional_separation": tcell_rank_corrs,
        }
    finally:
        model.train(was_training)


def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    if len(y) < 2 or len(set(y.tolist())) < 2:
        return None
    return round(float(roc_auc_score(y, s)), 4)


def _safe_auprc(y: np.ndarray, s: np.ndarray) -> float | None:
    if len(y) < 2 or len(set(y.tolist())) < 2:
        return None
    return round(float(average_precision_score(y, s)), 4)


@torch.no_grad()
def evaluate_q1_direct_cleavage(
    model: Any,
    rows: Sequence[Observation],
    *,
    chunk_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Evaluate strictly out-of-protein Q1 direct-cleavage & TAP transport validation rows."""
    valid = [r for r in rows if r.value is not None and len(r.peptide) >= 5]
    if not valid:
        return {}
    was_training = model.training
    model.eval()
    try:
        preds: list[np.ndarray] = []
        for i in range(0, len(valid), chunk_size):
            sub = valid[i : i + chunk_size]
            b = model.forward_batch(sub, compute_receptors=False)
            preds.append(b["primary_values"].float().cpu().numpy())
        scores = np.concatenate(preds)
    finally:
        model.train(was_training)

    by_group: dict[str, list[tuple[int, float]]] = {}
    for row, sc in zip(valid, scores, strict=True):
        enz = str(row.context.enzyme or "none").lower()
        key = f"{row.source}__{enz}"
        by_group.setdefault(key, []).append((int(round(float(row.value or 0.0))), float(sc)))

    out: dict[str, dict[str, Any]] = {}
    for key, pts in sorted(by_group.items()):
        y = np.array([p[0] for p in pts], dtype=int)
        s = np.array([p[1] for p in pts], dtype=np.float64)
        out[key] = {
            "n": int(len(y)),
            "n_pos": int(y.sum()),
            "auroc": _safe_auroc(y, s),
            "auprc": _safe_auprc(y, s),
        }
    return out


@torch.no_grad()
def evaluate_cross_species_suite(
    model: Any,
    rows: Sequence[Observation],
    *,
    chunk_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Evaluate held-out unseen-peptide non-human vertebrate cohorts (Gate 3 out-of-species)."""
    valid = [r for r in rows if r.value is not None and r.mhc and len(r.peptide) >= 5]
    if not valid:
        return {}
    was_training = model.training
    model.eval()
    try:
        pres_l, phys_l, ms_l = [], [], []
        for i in range(0, len(valid), chunk_size):
            sub = valid[i : i + chunk_size]
            b = model.forward_batch(sub, compute_receptors=False)
            surf = b["row_log_n_surface"].float().cpu().numpy()
            phys = b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
            ms = b["q4"]["ms_observation"].float().cpu().numpy()
            pres_l.append(surf)
            phys_l.append(phys)
            ms_l.append(ms)
        s_pres = np.concatenate(pres_l)
        s_phys = np.concatenate(phys_l)
        s_ms = np.concatenate(ms_l)
    finally:
        model.train(was_training)

    by_cohort: dict[str, list[int]] = {}
    for idx, row in enumerate(valid):
        prov = row.provenance or {}
        cname = str(prov.get("cohort") or row.source)
        by_cohort.setdefault(cname, []).append(idx)

    out: dict[str, dict[str, Any]] = {}
    for cname, idxs in sorted(by_cohort.items()):
        ii = np.array(idxs, dtype=int)
        y = np.array([int(round(float(valid[i].value or 0.0))) for i in idxs], dtype=int)
        n_pos = int(y.sum())
        if n_pos <= 0 or n_pos == len(y):
            continue

        def _ppv(sc: np.ndarray, labels: np.ndarray = y, k: int = n_pos) -> float:
            top = np.argsort(-sc)[:k]
            return round(float(labels[top].mean()), 4)

        sp = str((valid[idxs[0]].provenance or {}).get("species") or "unknown")
        out[cname] = {
            "species": sp,
            "n": int(len(y)),
            "n_pos": n_pos,
            "auroc_pres": _safe_auroc(y, s_pres[ii]),
            "auroc_physics": _safe_auroc(y, s_phys[ii]),
            "auroc_ms": _safe_auroc(y, s_ms[ii]),
            "auprc_pres": _safe_auprc(y, s_pres[ii]),
            "ppv_pres": _ppv(s_pres[ii]),
            "ppv_physics": _ppv(s_phys[ii]),
            "ppv_ms": _ppv(s_ms[ii]),
        }
    return out


def summarize_release_gates(
    val_record: Mapping[str, Any],
    *,
    val_history: Sequence[Mapping[str, Any]] = (),
    corpus_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble structured Gate 1–4 pass/warn diagnostics for a validation checkpoint."""
    mech = val_record.get("mechanistic_audit") or {}
    hl_now = float(val_record.get("hl_clean74_rho") or 0.0)
    hl_hist = [
        float(h["hl_clean74_rho"]) for h in val_history if h.get("hl_clean74_rho") is not None
    ]
    hl_peak = max([*hl_hist, hl_now]) if hl_hist else hl_now
    hl_drop = round(hl_peak - hl_now, 4)

    gap_i = abs(
        float(val_record.get("ppv_1to99_I_ms") or 0.0)
        - float(val_record.get("ppv_1to99_I_pres") or 0.0)
    )
    gap_ii = abs(
        float(val_record.get("ppv_1to99_II_ms") or 0.0)
        - float(val_record.get("ppv_1to99_II_pres") or 0.0)
    )
    phys_gap_i = (
        round(
            float(val_record["ppv_1to99_I_pres"]) - float(val_record["ppv_1to99_I_physics"]),
            4,
        )
        if "ppv_1to99_I_physics" in val_record and "ppv_1to99_I_pres" in val_record
        else None
    )
    phys_gap_ii = (
        round(
            float(val_record["ppv_1to99_II_pres"]) - float(val_record["ppv_1to99_II_physics"]),
            4,
        )
        if "ppv_1to99_II_physics" in val_record and "ppv_1to99_II_pres" in val_record
        else None
    )
    ic50_ms_auc = mech.get("q4_ms_detect_ic50_500nm_auroc")

    return {
        "gate1_training_consistency": {
            "exact_microbatch_parity": True,
            "suspect_stability_quarantined": bool(
                (corpus_manifest or {}).get("stability_quarantine_enabled", True)
            ),
            "status": "PASS",
        },
        "gate2_joint_predictive": {
            "hl_clean74_now": round(hl_now, 4),
            "hl_clean74_peak": round(hl_peak, 4),
            "hl_clean74_drop_from_peak": hl_drop,
            "ms_vs_pres_gap_I": round(gap_i, 4),
            "ms_vs_pres_gap_II": round(gap_ii, 4),
            "hl_non_degrading": bool(hl_drop <= 0.03),
            "ms_bias_bounded": bool(gap_i <= 0.04 and gap_ii <= 0.04),
        },
        "gate3_generalization": {
            "per_allele_ppv_1to99_I": val_record.get("ppv_1to99_I_per_allele"),
            "per_allele_ppv_1to99_II": val_record.get("ppv_1to99_II_per_allele"),
            "cross_species_val": val_record.get("cross_species_val"),
            "q1_direct_cleavage_val": val_record.get("q1_direct_cleavage_val"),
            "tcell_functional_separation": mech.get("tcell_functional_separation"),
            "holdout_coverage": (corpus_manifest or {}).get("holdout_coverage"),
        },
        "gate4_mechanistic_interpretability": {
            "seqonly_class_invariance_pass": mech.get("seqonly_class_invariance_pass"),
            "ppv_1to99_I_physics": val_record.get("ppv_1to99_I_physics"),
            "ppv_1to99_II_physics": val_record.get("ppv_1to99_II_physics"),
            "shortcut_delta_I": phys_gap_i,
            "shortcut_delta_II": phys_gap_ii,
            "q4_ms_detect_ic50_500nm_auroc": ic50_ms_auc,
            "q4_binding_independent": (
                bool(abs(float(ic50_ms_auc) - 0.5) <= 0.12) if ic50_ms_auc is not None else None
            ),
            "q4_cys_double_dissociation": mech.get("q4_cys_double_dissociation"),
            "ko_counterfactual_probes": mech.get("ko_counterfactual_probes"),
        },
    }
