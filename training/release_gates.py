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
from sklearn.metrics import roc_auc_score
import torch

from ..data.modular import Component, Context, Exposure, MHCInput, Observation


def expected_top_k_ppv(scores: np.ndarray, labels: np.ndarray, k: int) -> tuple[float, int]:
    """Compute exact tie-safe expected PPV@k under uniform random tie-breaking at cutoff.

    Returns ``(expected_ppv, cutoff_tie_count)`` where ``cutoff_tie_count`` is the number of
    examples sharing the exact k-th largest score (1 means no tie at the cutoff).
    A constant predictor receives exact chance PPV (``labels.mean()``) rather than 1.0.
    """
    sc = np.asarray(scores, dtype=np.float64)
    lb = np.asarray(labels, dtype=np.float64)
    if sc.shape != lb.shape or sc.ndim != 1:
        raise ValueError(f"Expected 1-D matching arrays, got {sc.shape} and {lb.shape}")
    if len(sc) == 0 or k <= 0 or k > len(sc):
        raise ValueError(f"Invalid k={k} for array of length {len(sc)}")
    if not np.all(np.isfinite(sc)):
        raise ValueError("Non-finite prediction scores encountered in expected_top_k_ppv")
    # Find k-th largest score using descending partition
    cutoff = float(np.partition(sc, len(sc) - k)[len(sc) - k])
    above = sc > cutoff
    at_tie = sc == cutoff
    n_above = int(above.sum())
    n_tie = int(at_tie.sum())
    pos_above = float(lb[above].sum())
    rem = k - n_above
    if rem > 0 and n_tie > 0:
        pos_tie = float(lb[at_tie].sum())
        exp_pos = pos_above + (float(rem) * pos_tie / float(n_tie))
    else:
        exp_pos = pos_above
    return float(exp_pos / float(k)), n_tie


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    from .metrics import safe_spearman

    return safe_spearman(a, b, min_n=3, decimals=4)


@torch.no_grad()
def run_mechanistic_audit(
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
        # 1. Pure sequence-only class-label invariance across Q0, Q3, Q4, AND Q5 (Codex 4D / #215)
        # Run each mhc_class label in an isolated forward_batch so sequence-pair deduplication
        # can never mask accidental class-label branching inside any module.
        inv_runs: list[dict[str, np.ndarray]] = []
        for lbl in ("I", "II", None):
            lbl_rows = [
                Observation(
                    observation_id=f"inv:{tag}:{lbl}",
                    endpoint="elution_observation",
                    source="audit",
                    peptide=pep,
                    mhc=(replace(m_base, mhc_class=lbl),),
                    context=Context(delivery="endogenous"),
                    split="validation",
                )
                for tag, m_base, pep in (
                    ("cls1", mhc_cls1, "NLVPMVATV"),
                    ("cls2", mhc_cls2, "PKYVKQNTLKLAT"),
                )
            ]
            b_lbl = model.forward_batch(lbl_rows, compute_receptors=False)
            c_idx = np.asarray(b_lbl["cand_pair_ids"], dtype=int)
            q0_kd = b_lbl["q0_pairs"]["log10_kd"].float().cpu().numpy()[c_idx]
            q0_hl = b_lbl["q0_pairs"]["log10_half_life"].float().cpu().numpy()[c_idx]
            q3_surf = b_lbl["row_log_n_surface"].float().cpu().numpy()
            q3_phys = (
                b_lbl.get("row_log_n_surface_physics", b_lbl["row_log_n_surface"])
                .float()
                .cpu()
                .numpy()
            )
            q4_ms = b_lbl["q4"]["ms_observation"].float().cpu().numpy()
            q4_det = b_lbl["q4"]["ms_detectability"].float().cpu().numpy()
            q5_c = b_lbl["q5_cands"]
            q5_parts = [
                q5_c["tcell_multimer_binding"].float().cpu().numpy(),
                q5_c["tcell_functional_endogenous"].float().cpu().numpy(),
            ]
            for fam_val in q5_c.get("tcell_values", {}).values():
                q5_parts.append(fam_val.float().cpu().numpy())
            inv_runs.append(
                {
                    "q0": np.concatenate([q0_kd, q0_hl]),
                    "q3": np.concatenate([q3_surf, q3_phys]),
                    "q4": np.concatenate([q4_ms, q4_det]),
                    "q5": np.concatenate(q5_parts),
                }
            )
        inv_by_stage: dict[str, float] = {}
        for st_k in ("q0", "q3", "q4", "q5"):
            ref_arr = inv_runs[0][st_k]
            inv_by_stage[st_k] = round(
                max(float(np.max(np.abs(run[st_k] - ref_arr))) for run in inv_runs[1:]),
                8,
            )
        max_inv_diff = max(inv_by_stage.values())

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

        # 5. Distinct T-cell functional assay ranking check (Codex 4C, n=30 diverse peptides)
        tc_extra_peps = (
            "FMYSDFHFI",
            "FLWGPRALV",
            "GLCTLVAML",
            "KLGGALQAK",
            "LLFGYPVYV",
            "RLRAEAQVK",
            "SLFNTVATL",
            "VLFGLGFAI",
            "YLDWLGMEV",
            "ALWGPDPAAA",
            "KVAELVHFL",
            "IMDQVPFSV",
            "SLLMWITQV",
            "KASEKIFYV",
            "NLVPMVATVA",
            "GILGFVFTLT",
            "RMFPNAPYL",
            "VLQELNVTV",
            "CLGGLLTMV",
            "FLPSDFFPSV",
        )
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
            for i, pep in enumerate((*cys_peps, *nocys_peps, *tc_extra_peps))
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

        # 6. Flank-missingness shortcut canary (Gate 4 / #223): stripping flanks from identical
        #    peptides must NOT give a systematic positive shortcut boost to presentation/physics.
        flank_c1_items = (
            ("NLVPMVATV", "ALVSKGQEFRTL", "GQNLKYQEFFWD"),
            ("GILGFVFTL", "DPLVVAASIIGL", "TVPSERGLQRRR"),
            ("YLQPRTFLL", "GAAAYYVGYLQP", "KYNENGTITDAV"),
            ("SLLQHLIGL", "EEAVAAKSSKAA", "VAAKSSKAAEEA"),
            ("ELAGIGILTV", "GHSYTTAEELAG", "ILGVLGGVLLVG"),
        )
        flank_c2_items = (
            ("PKYVKQNTLKLAT", "STGNLIAPRGYF", "GMRNVPEKQTRG"),
            ("KPLLIIAEDVEGEY", "DPLVVAASIIGL", "TVPSERGLQRRR"),
            ("GELIGILNAAKVPAD", "ALVSKGQEFRTL", "GQNLKYQEFFWD"),
            ("AAYSDQATPLLLSPR", "EEAVAAKSSKAA", "VAAKSSKAAEEA"),
            ("LPVVLENARILKNCV", "GHSYTTAEELAG", "ILGVLGGVLLVG"),
        )
        flank_obs: list[Observation] = []
        for tag, m_obj, items in (
            ("I", mhc_cls1, flank_c1_items),
            ("II", mhc_cls2, flank_c2_items),
        ):
            for idx_f, (pep, sn, sc) in enumerate(items):
                flank_obs.append(
                    Observation(
                        observation_id=f"flank_with:{tag}:{idx_f}",
                        endpoint="elution_observation",
                        source="audit",
                        peptide=pep,
                        mhc=(m_obj,),
                        context=Context(delivery="endogenous", source_n=sn, source_c=sc),
                        split="validation",
                    )
                )
            for idx_f, (pep, _sn, _sc) in enumerate(items):
                flank_obs.append(
                    Observation(
                        observation_id=f"flank_none:{tag}:{idx_f}",
                        endpoint="elution_observation",
                        source="audit",
                        peptide=pep,
                        mhc=(m_obj,),
                        context=Context(delivery="endogenous"),
                        split="validation",
                    )
                )
        b_flk = model.forward_batch(flank_obs, compute_receptors=False)
        flk_pres = b_flk["row_log_n_surface"].float().cpu().numpy()
        flk_phys = (
            b_flk.get("row_log_n_surface_physics", b_flk["row_log_n_surface"]).float().cpu().numpy()
        )
        n1 = len(flank_c1_items)
        n2 = len(flank_c2_items)
        c1_pres_d = float(np.mean(flk_pres[n1 : 2 * n1] - flk_pres[:n1]))
        c1_phys_d = float(np.mean(flk_phys[n1 : 2 * n1] - flk_phys[:n1]))
        o2 = 2 * n1
        c2_pres_d = float(np.mean(flk_pres[o2 + n2 : o2 + 2 * n2] - flk_pres[o2 : o2 + n2]))
        c2_phys_d = float(np.mean(flk_phys[o2 + n2 : o2 + 2 * n2] - flk_phys[o2 : o2 + n2]))
        flank_max_abs = max(abs(c1_pres_d), abs(c1_phys_d), abs(c2_pres_d), abs(c2_phys_d))
        # One-sided shortcut check: stripping native flanks must NOT boost presentation/physics
        # (a negative delta when removing native cathepsin/proteasome flanks is real biology!).
        flank_max_pos = max(0.0, c1_pres_d, c1_phys_d, c2_pres_d, c2_phys_d)
        flank_canary = {
            "cls1_pres_no_minus_with": round(c1_pres_d, 4),
            "cls1_phys_no_minus_with": round(c1_phys_d, 4),
            "cls2_pres_no_minus_with": round(c2_pres_d, 4),
            "cls2_phys_no_minus_with": round(c2_phys_d, 4),
            "max_abs_shift": round(flank_max_abs, 4),
            "max_pos_shift": round(flank_max_pos, 4),
            "pass": bool(flank_max_pos < 0.25),
        }

        return {
            "seqonly_class_invariance_max_diff": round(max_inv_diff, 8),
            "seqonly_class_invariance_by_stage": inv_by_stage,
            "seqonly_class_invariance_pass": bool(max_inv_diff < 1e-6),
            "q4_cys_double_dissociation": round(cys_dd, 4),
            "q4_cys_alkylated_delta": round(alk_cys - alk_nocys, 4),
            "q4_cys_unalkylated_delta": round(unalk_cys - unalk_nocys, 4),
            "q4_ms_detect_ic50_500nm_auroc": ic50_indep_auroc,
            "ko_counterfactual_probes": ko_probes,
            "tcell_functional_separation": tcell_rank_corrs,
            "flank_missingness_shortcut": flank_canary,
        }
    finally:
        model.train(was_training)


def _safe_auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    from .metrics import safe_auroc

    return safe_auroc(y, s, min_n=2, decimals=4)


def _safe_auprc(y: np.ndarray, s: np.ndarray) -> float | None:
    from .metrics import safe_auprc

    return safe_auprc(y, s, min_n=2, decimals=4)


@torch.no_grad()
def evaluate_q1_direct_cleavage(
    model: Any,
    rows: Sequence[Observation],
    *,
    chunk_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Evaluate strictly out-of-protein direct-cleavage, TAP transport & TAP IC50 val rows."""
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

    by_bin: dict[str, list[tuple[int, float]]] = {}
    by_quant: dict[str, list[tuple[float, float]]] = {}
    for row, sc in zip(valid, scores, strict=True):
        enz = str(row.context.enzyme or "none").lower()
        key = f"{row.source}__{enz}"
        if row.endpoint == "tap_ic50":
            if row.qualifier == "=" and float(row.value or 0.0) > 0.0:
                by_quant.setdefault(f"{key}__tap_ic50", []).append(
                    (float(np.log10(float(row.value or 1.0))), float(sc))
                )
        else:
            by_bin.setdefault(key, []).append((int(round(float(row.value or 0.0))), float(sc)))

    out: dict[str, dict[str, Any]] = {}
    for key, pts in sorted(by_bin.items()):
        y = np.array([p[0] for p in pts], dtype=int)
        s = np.array([p[1] for p in pts], dtype=np.float64)
        out[key] = {
            "n": int(len(y)),
            "n_pos": int(y.sum()),
            "auroc": _safe_auroc(y, s),
            "auprc": _safe_auprc(y, s),
        }
    for key, pts_q in sorted(by_quant.items()):
        y_q = np.array([p[0] for p in pts_q], dtype=np.float64)
        s_q = np.array([p[1] for p in pts_q], dtype=np.float64)
        rmse = float(np.sqrt(np.mean((s_q - y_q) ** 2))) if len(y_q) > 0 else float("nan")
        sp = _safe_spearman(y_q, s_q)
        pe = (
            float(np.corrcoef(y_q, s_q)[0, 1])
            if len(y_q) >= 3 and np.std(y_q) > 0 and np.std(s_q) > 0
            else float("nan")
        )
        out[key] = {
            "n": int(len(y_q)),
            "spearman": sp,
            "pearson": pe,
            "rmse_log10": rmse,
        }
    return out


def _strip_observation_flanks(row: Observation) -> Observation:
    """Return a shallow clone of ``row`` with all N/C flanks & terminal flags cleared."""
    ctx = row.context
    if (
        ctx.source_n is None
        and ctx.source_c is None
        and not ctx.n_terminus
        and not ctx.c_terminus
        and not ctx.candidate_junctions
    ):
        return row
    new_ctx = replace(
        ctx,
        source_n=None,
        source_c=None,
        n_terminus=False,
        c_terminus=False,
        candidate_junctions=(),
    )
    return replace(row, context=new_ctx)


@torch.no_grad()
def evaluate_cross_species_suite(
    model: Any,
    rows: Sequence[Observation],
    *,
    chunk_size: int = 256,
    flank_asymmetry_threshold: float = 0.02,
) -> dict[str, dict[str, Any]]:
    """Evaluate held-out unseen-peptide non-human vertebrate cohorts (Gate 3 out-of-species).

    Guards against flank-missingness shortcutting (#223): evaluates BOTH raw flanks and a
    matched zero-flank pass (stripping flanks identically on positives and decoys). Whenever a
    cohort has asymmetric positive vs. decoy flank coverage (``flank_rate_gap > 0.02``),
    canonical headline metrics (``auroc_pres``, ``ppv_pres``, ``auroc_physics``, ``auroc_ms``)
    automatically report the matched zero-flank scores while logging ``*_raw_flank`` and
    ``flank_shortcut_delta_pres`` transparently for auditability.
    """
    valid = [r for r in rows if r.value is not None and r.mhc and len(r.peptide) >= 5]
    if not valid:
        return {}
    valid_zf = [_strip_observation_flanks(r) for r in valid]
    was_training = model.training
    model.eval()
    try:

        def _score_rows(
            batch_rows: Sequence[Observation],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            pres_l, phys_l, ms_l = [], [], []
            for i in range(0, len(batch_rows), chunk_size):
                sub = batch_rows[i : i + chunk_size]
                b = model.forward_batch(sub, compute_receptors=False)
                surf = b["row_log_n_surface"].float().cpu().numpy()
                phys = (
                    b.get("row_log_n_surface_physics", b["row_log_n_surface"]).float().cpu().numpy()
                )
                ms = b["q4"]["ms_observation"].float().cpu().numpy()
                pres_l.append(surf)
                phys_l.append(phys)
                ms_l.append(ms)
            return np.concatenate(pres_l), np.concatenate(phys_l), np.concatenate(ms_l)

        s_pres_raw, s_phys_raw, s_ms_raw = _score_rows(valid)
        s_pres_zf, s_phys_zf, s_ms_zf = _score_rows(valid_zf)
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

        pos_rows = [valid[i] for i in idxs if int(round(float(valid[i].value or 0.0))) == 1]
        neg_rows = [valid[i] for i in idxs if int(round(float(valid[i].value or 0.0))) == 0]
        pos_n_rate = float(np.mean([1.0 if r.context.source_n else 0.0 for r in pos_rows]))
        pos_c_rate = float(np.mean([1.0 if r.context.source_c else 0.0 for r in pos_rows]))
        neg_n_rate = float(np.mean([1.0 if r.context.source_n else 0.0 for r in neg_rows]))
        neg_c_rate = float(np.mean([1.0 if r.context.source_c else 0.0 for r in neg_rows]))
        flank_gap = max(abs(pos_n_rate - neg_n_rate), abs(pos_c_rate - neg_c_rate))
        use_zf_headline = flank_gap > float(flank_asymmetry_threshold)

        def _ppv(sc: np.ndarray, labels: np.ndarray = y, k: int = n_pos) -> float:
            val, _ = expected_top_k_ppv(sc, labels, k)
            return round(val, 4)

        raw_auc_pres = _safe_auroc(y, s_pres_raw[ii])
        raw_auc_phys = _safe_auroc(y, s_phys_raw[ii])
        raw_auc_ms = _safe_auroc(y, s_ms_raw[ii])
        raw_ap_pres = _safe_auprc(y, s_pres_raw[ii])
        raw_ppv_pres = _ppv(s_pres_raw[ii])
        raw_ppv_phys = _ppv(s_phys_raw[ii])
        raw_ppv_ms = _ppv(s_ms_raw[ii])

        zf_auc_pres = _safe_auroc(y, s_pres_zf[ii])
        zf_auc_phys = _safe_auroc(y, s_phys_zf[ii])
        zf_auc_ms = _safe_auroc(y, s_ms_zf[ii])
        zf_ap_pres = _safe_auprc(y, s_pres_zf[ii])
        zf_ppv_pres = _ppv(s_pres_zf[ii])
        zf_ppv_phys = _ppv(s_phys_zf[ii])
        zf_ppv_ms = _ppv(s_ms_zf[ii])

        shortcut_delta = (
            round(float(raw_auc_pres) - float(zf_auc_pres), 4)
            if (raw_auc_pres is not None and zf_auc_pres is not None)
            else None
        )

        first_prov = valid[idxs[0]].provenance or {}
        sp = str(first_prov.get("species") or "unknown")
        out[cname] = {
            "species": sp,
            "decoy_proteome_id": first_prov.get("decoy_proteome_id"),
            "holdout_type": first_prov.get("holdout_type") or "unseen_peptide",
            "train_mhc_groove_overlap_rows": first_prov.get("train_mhc_groove_overlap_rows"),
            "n": int(len(y)),
            "n_pos": n_pos,
            "flank_eval_mode": "matched_zero_flank" if use_zf_headline else "raw_matched",
            "pos_n_flank_rate": round(pos_n_rate, 4),
            "pos_c_flank_rate": round(pos_c_rate, 4),
            "neg_n_flank_rate": round(neg_n_rate, 4),
            "neg_c_flank_rate": round(neg_c_rate, 4),
            "flank_rate_gap": round(flank_gap, 4),
            "auroc_pres": zf_auc_pres if use_zf_headline else raw_auc_pres,
            "auroc_physics": zf_auc_phys if use_zf_headline else raw_auc_phys,
            "auroc_ms": zf_auc_ms if use_zf_headline else raw_auc_ms,
            "auprc_pres": zf_ap_pres if use_zf_headline else raw_ap_pres,
            "ppv_pres": zf_ppv_pres if use_zf_headline else raw_ppv_pres,
            "ppv_physics": zf_ppv_phys if use_zf_headline else raw_ppv_phys,
            "ppv_ms": zf_ppv_ms if use_zf_headline else raw_ppv_ms,
            "auroc_pres_zero_flank": zf_auc_pres,
            "auroc_physics_zero_flank": zf_auc_phys,
            "auroc_ms_zero_flank": zf_auc_ms,
            "auprc_pres_zero_flank": zf_ap_pres,
            "ppv_pres_zero_flank": zf_ppv_pres,
            "ppv_physics_zero_flank": zf_ppv_phys,
            "ppv_ms_zero_flank": zf_ppv_ms,
            "auroc_pres_raw_flank": raw_auc_pres,
            "auroc_physics_raw_flank": raw_auc_phys,
            "auroc_ms_raw_flank": raw_auc_ms,
            "ppv_pres_raw_flank": raw_ppv_pres,
            "flank_shortcut_delta_pres": shortcut_delta,
        }
    return out


def summarize_release_gates(
    val_record: Mapping[str, Any],
    *,
    val_history: Sequence[Mapping[str, Any]] = (),
    corpus_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble evidence-backed Gate 1–4 diagnostics for a validation checkpoint (#215).

    Missing evidence is reported explicitly (``None`` / ``"UNVERIFIED"`` /
    ``"INSUFFICIENT_HISTORY"``) rather than silently defaulting to ``PASS``.
    """
    mech = val_record.get("mechanistic_audit") or {}
    manifest = corpus_manifest or {}

    # Gate 1: Training consistency requires explicit manifest evidence
    mb_parity = manifest.get("exact_microbatch_parity")
    mb_parity_val: bool | None = bool(mb_parity) if mb_parity is not None else None
    stab_q = manifest.get("stability_quarantine_enabled")
    stab_q_val: bool | None = bool(stab_q) if stab_q is not None else None
    if mb_parity_val is False or stab_q_val is False:
        gate1_status = "FAIL"
    elif mb_parity_val is True and stab_q_val is True:
        gate1_status = "PASS"
    else:
        gate1_status = "UNVERIFIED"

    # Gate 2: Joint predictive quality (requires prior trajectory for stability non-degradation)
    cur_step = val_record.get("step")
    hl_now_raw = val_record.get("hl_clean74_rho")
    hl_now: float | None = float(hl_now_raw) if hl_now_raw is not None else None
    prior_hl = [
        float(h["hl_clean74_rho"])
        for h in val_history
        if h.get("hl_clean74_rho") is not None and (cur_step is None or h.get("step") != cur_step)
    ]
    if hl_now is None:
        hl_peak: float | None = None
        hl_drop: float | None = None
        hl_non_degrading: bool | None = None
        hl_status = "MISSING_METRIC"
    elif not prior_hl:
        hl_peak = round(hl_now, 4)
        hl_drop = 0.0
        hl_non_degrading = None
        hl_status = "INSUFFICIENT_HISTORY"
    else:
        hl_peak = round(max([*prior_hl, hl_now]), 4)
        hl_drop = round(hl_peak - hl_now, 4)
        hl_non_degrading = bool(hl_drop <= 0.03)
        hl_status = "PASS" if hl_non_degrading else "FAIL"

    p1_ms = val_record.get("ppv_1to99_I_ms")
    p1_pr = val_record.get("ppv_1to99_I_pres")
    p2_ms = val_record.get("ppv_1to99_II_ms")
    p2_pr = val_record.get("ppv_1to99_II_pres")
    gap_i: float | None = (
        round(abs(float(p1_ms) - float(p1_pr)), 4)
        if p1_ms is not None and p1_pr is not None
        else None
    )
    gap_ii: float | None = (
        round(abs(float(p2_ms) - float(p2_pr)), 4)
        if p2_ms is not None and p2_pr is not None
        else None
    )
    ms_bias_bounded: bool | None = (
        bool(gap_i <= 0.04 and gap_ii <= 0.04) if gap_i is not None and gap_ii is not None else None
    )
    if hl_non_degrading is False or ms_bias_bounded is False:
        gate2_status = "FAIL"
    elif hl_non_degrading is True and ms_bias_bounded is True:
        gate2_status = "PASS"
    elif hl_status == "INSUFFICIENT_HISTORY" and ms_bias_bounded is True:
        gate2_status = "INSUFFICIENT_HISTORY"
    else:
        gate2_status = "UNVERIFIED"

    phys_gap_i = (
        round(
            float(val_record["ppv_1to99_I_pres"]) - float(val_record["ppv_1to99_I_physics"]),
            4,
        )
        if val_record.get("ppv_1to99_I_physics") is not None
        and val_record.get("ppv_1to99_I_pres") is not None
        else None
    )
    phys_gap_ii = (
        round(
            float(val_record["ppv_1to99_II_pres"]) - float(val_record["ppv_1to99_II_physics"]),
            4,
        )
        if val_record.get("ppv_1to99_II_physics") is not None
        and val_record.get("ppv_1to99_II_pres") is not None
        else None
    )
    ic50_ms_auc = mech.get("q4_ms_detect_ic50_500nm_auroc")
    q4_indep: bool | None = (
        bool(abs(float(ic50_ms_auc) - 0.5) <= 0.12) if ic50_ms_auc is not None else None
    )
    seq_inv_pass: bool | None = (
        bool(mech["seqonly_class_invariance_pass"])
        if mech.get("seqonly_class_invariance_pass") is not None
        else None
    )
    if seq_inv_pass is False or q4_indep is False:
        gate4_status = "FAIL"
    elif seq_inv_pass is True and q4_indep is True:
        gate4_status = "PASS"
    else:
        gate4_status = "UNVERIFIED"

    return {
        "gate1_training_consistency": {
            "exact_microbatch_parity": mb_parity_val,
            "suspect_stability_quarantined": stab_q_val,
            "status": gate1_status,
        },
        "gate2_joint_predictive": {
            "hl_clean74_now": round(hl_now, 4) if hl_now is not None else None,
            "hl_clean74_peak": hl_peak,
            "hl_clean74_drop_from_peak": hl_drop,
            "hl_history_points": len(prior_hl),
            "hl_status": hl_status,
            "ms_vs_pres_gap_I": gap_i,
            "ms_vs_pres_gap_II": gap_ii,
            "hl_non_degrading": hl_non_degrading,
            "ms_bias_bounded": ms_bias_bounded,
            "status": gate2_status,
        },
        "gate3_generalization": {
            "per_allele_ppv_1to99_I": val_record.get("ppv_1to99_I_per_allele"),
            "per_allele_ppv_1to99_II": val_record.get("ppv_1to99_II_per_allele"),
            "cross_species_val": val_record.get("cross_species_val"),
            "q1_direct_cleavage_val": val_record.get("q1_direct_cleavage_val"),
            "tcell_functional_separation": mech.get("tcell_functional_separation"),
            "holdout_coverage": manifest.get("holdout_coverage"),
        },
        "gate4_mechanistic_interpretability": {
            "seqonly_class_invariance_max_diff": mech.get("seqonly_class_invariance_max_diff"),
            "seqonly_class_invariance_by_stage": mech.get("seqonly_class_invariance_by_stage"),
            "seqonly_class_invariance_pass": seq_inv_pass,
            "ppv_1to99_I_physics": val_record.get("ppv_1to99_I_physics"),
            "ppv_1to99_II_physics": val_record.get("ppv_1to99_II_physics"),
            "shortcut_delta_I": phys_gap_i,
            "shortcut_delta_II": phys_gap_ii,
            "q4_ms_detect_ic50_500nm_auroc": ic50_ms_auc,
            "q4_binding_independent": q4_indep,
            "q4_cys_double_dissociation": mech.get("q4_cys_double_dissociation"),
            "ko_counterfactual_probes": mech.get("ko_counterfactual_probes"),
            "status": gate4_status,
        },
    }


# Backward-compatibility alias
run_v6_mechanistic_audit = run_mechanistic_audit
