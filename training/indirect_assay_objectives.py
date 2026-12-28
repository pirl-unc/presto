"""Generalized indirect nuisance-cancelling losses for processing, yeast & NK assays (#278).

Reuses the exact mathematical primitives from ``training/indirect_ms_intensity.py``
(``closed_form_sample_offset_tobit_loss``, ``deadbanded_pairwise_rank_loss``,
``pairwise_huber_log_ratio_loss``, ``within_sample_rank_gauss_loss``,
``double_difference_loss``) and routes each assay family to its exact causal head in
``PrestoV8`` with ZERO model checkpoint changes and ALL weights opt-in (default ``0.0``):

  - **Quantitative Processing (proteasome / ERAP):**
      - Within-sample / same-substrate intensity predicts ``q1_mu + g_theta`` (cancelling
        substrate loading & MS injection gain while sharing the MS flyability branch).
      - Cross-arm 2x2 double-differences (``c20S vs i20S``, ``ERAP1 vs ERAP2 vs IRAP vs
        no-enzyme``) supervise pure ``q1_mu`` because MS flyability ``g_theta`` AND tube
        gains cancel identically!
  - **Yeast Display MHC Binding:**
      - Supervises ``pmhc_quantity:yeast_display`` (Stage-1 binding ``z_bind``) across
        ordinal ``selection_round``, discrete ``read_count``, and continuous
        ``log2_enrichment`` via deadbanded rank, Rank-Gauss, closed-form offset, and
        cross-allele 2x2 double-differences (cancelling peptide display/PCR bias + depth).
  - **NK Receptor Binding (``NKG2A/CD94`` vs ``NKG2C/CD94``):**
      - Supervises ``pmhc_quantity:nk_nkg2a`` / ``pmhc_quantity:nk_nkg2c`` (Stage-5 NK
        docking head) via deadbanded rank, Rank-Gauss, and NKG2A-vs-NKG2C 2x2
        double-differences (cancelling HLA-E pMHC display efficiency + sort depth).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch

from ..data.indirect_assay_pairs import (
    IndirectAssayBatch,
    IndirectAssayDoubleDiffQuad,
    IndirectAssayGroupBatch,
    IndirectAssayItem,
    IndirectAssayPair,
    default_deadband_for_unit,
    is_rank_only_assay_unit,
)
from ..data.modular import Context, Observation
from ..data.modular_quantitative import QuantitativeDomain
from .indirect_ms_intensity import (
    _ndcg_at_k,
    _pearson_r,
    _spearman_rho,
    closed_form_sample_offset_tobit_loss,
    deadbanded_pairwise_rank_loss,
    double_difference_loss,
    pairwise_huber_log_ratio_loss,
    within_sample_rank_gauss_loss,
)


@dataclass(frozen=True)
class IndirectAssayObjectivesConfig:
    """Opt-in weights for generalized #278 indirect assay objectives (ALL default 0.0)."""

    processing_same_substrate_weight: float = 0.0
    processing_rank_weight: float = 0.0
    processing_rank_gauss_weight: float = 0.0
    processing_double_diff_weight: float = 0.0

    yeast_offset_weight: float = 0.0
    yeast_rank_weight: float = 0.0
    yeast_rank_gauss_weight: float = 0.0
    yeast_double_diff_weight: float = 0.0

    nk_rank_weight: float = 0.0
    nk_rank_gauss_weight: float = 0.0
    nk_double_diff_weight: float = 0.0

    rank_temperature: float = 2.0
    huber_beta: float = 0.30
    processing_include_flyability_in_within_sample: bool = True

    @property
    def any_enabled(self) -> bool:
        return any(
            float(w) > 0.0
            for w in (
                self.processing_same_substrate_weight,
                self.processing_rank_weight,
                self.processing_rank_gauss_weight,
                self.processing_double_diff_weight,
                self.yeast_offset_weight,
                self.yeast_rank_weight,
                self.yeast_rank_gauss_weight,
                self.yeast_double_diff_weight,
                self.nk_rank_weight,
                self.nk_rank_gauss_weight,
                self.nk_double_diff_weight,
            )
        )


def _assay_item_to_observation(item: IndirectAssayItem, obs_id: str) -> Observation:
    ref = item.dataset_id or item.study_id or f"sample_{item.sample_id}"
    ctx_kwargs: dict[str, Any] = {}
    if item.source_n:
        ctx_kwargs["source_n"] = item.source_n
    if item.source_c:
        ctx_kwargs["source_c"] = item.source_c
    if item.n_terminus is not None:
        ctx_kwargs["n_terminus"] = item.n_terminus
    if item.c_terminus is not None:
        ctx_kwargs["c_terminus"] = item.c_terminus
    if item.ms_assay:
        ctx_kwargs["ms_assay"] = dict(item.ms_assay)
    if item.family == "processing":
        if item.enzyme and item.enzyme != "none":
            ctx_kwargs["enzyme"] = item.enzyme
        return Observation(
            observation_id=obs_id,
            source=ref,
            endpoint=item.endpoint,
            peptide=item.peptide,
            mhc=(),
            context=Context(**ctx_kwargs),
            split="train",
            value=1.0,
            unit="binary",
            qualifier="=",
        )
    # Yeast display or NK receptor: pmhc_quantity:* routed cleanly to Group 5
    return Observation(
        observation_id=obs_id,
        source=ref,
        endpoint=item.endpoint,
        peptide=item.peptide,
        mhc=item.mhc_inputs,
        context=Context(**ctx_kwargs),
        split="train",
        value=float(item.transformed_value),
        unit=item.unit or "arbitrary",
        qualifier="=",
        quantity_contract=QuantitativeDomain(
            quantity=item.endpoint,
            unit=item.unit or "arbitrary",
            transform="identity",
            normalization=f"within_run:sample_{item.sample_id}",
            reference=ref,
        ),
    )


def _predict_processing_flyability(model: Any, items: Sequence[IndirectAssayItem]) -> torch.Tensor:
    dev = next(model.parameters()).device
    n = len(items)
    if n == 0:
        return torch.zeros((0,), device=dev, dtype=torch.float32)
    by_proto: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for idx, it in enumerate(items):
        by_proto.setdefault((it.paradigm, tuple(sorted(it.ms_assay.items()))), []).append(idx)
    preds = torch.empty((n,), device=dev, dtype=torch.float32)
    for (paradigm, assay_items), idxs in by_proto.items():
        peps = [items[i].peptide for i in idxs]
        mu, _ = model.predict_ms_intensity_component(
            peps, paradigm=paradigm, ms_assay=dict(assay_items)
        )
        idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
        preds = preds.index_copy(0, idx_t, mu.float())
    return preds


def compute_v8_indirect_assay_loss(
    model: Any,
    batch: IndirectAssayBatch | None,
    config: IndirectAssayObjectivesConfig | None = None,
    *,
    defer_metric_sync: bool = False,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Compute unified #278 indirect losses for processing, yeast display, and NK in 1 forward."""
    cfg = config if config is not None else IndirectAssayObjectivesConfig()
    if batch is None or batch.is_empty or not cfg.any_enabled:
        return None, {}
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype

    all_items: list[IndirectAssayItem] = []

    def _add(it: IndirectAssayItem) -> int:
        idx = len(all_items)
        all_items.append(it)
        return idx

    def _collect_groups(
        groups: Sequence[IndirectAssayGroupBatch], active: bool
    ) -> list[tuple[str, list[int], list[float], list[float]]]:
        if not active:
            return []
        res: list[tuple[str, list[int], list[float], list[float]]] = []
        for g in groups:
            if len(g.items) < 2:
                continue
            idxs = [_add(it) for it in g.items]
            vals = [float(it.transformed_value) for it in g.items]
            rgs = [
                float(it.rank_gauss) if it.rank_gauss is not None else float("nan")
                for it in g.items
            ]
            res.append((g.unit, idxs, vals, rgs))
        return res

    def _collect_pairs(
        pairs: Sequence[IndirectAssayPair], active: bool
    ) -> list[tuple[int, int, float, str]]:
        if not active:
            return []
        return [(_add(p.item_i), _add(p.item_j), float(p.delta), p.unit) for p in pairs]

    def _collect_quads(
        quads: Sequence[IndirectAssayDoubleDiffQuad], active: bool
    ) -> list[tuple[int, int, int, int, float, str]]:
        if not active:
            return []
        return [
            (
                _add(q.item_i_a),
                _add(q.item_i_b),
                _add(q.item_j_a),
                _add(q.item_j_b),
                float(q.target_dd),
                q.unit,
            )
            for q in quads
        ]

    # Collect indices across all 3 families for ONE shared model.forward_batch call
    proc_groups = _collect_groups(batch.processing_groups, cfg.processing_rank_gauss_weight > 0.0)
    proc_sub_pairs = _collect_pairs(
        batch.processing_same_substrate_pairs, cfg.processing_same_substrate_weight > 0.0
    )
    proc_ws_pairs = _collect_pairs(
        batch.processing_within_sample_pairs, cfg.processing_rank_weight > 0.0
    )
    proc_dd_quads = _collect_quads(
        batch.processing_double_diff_quads, cfg.processing_double_diff_weight > 0.0
    )

    yeast_groups = _collect_groups(
        batch.yeast_groups,
        cfg.yeast_offset_weight > 0.0 or cfg.yeast_rank_gauss_weight > 0.0,
    )
    yeast_ws_pairs = _collect_pairs(batch.yeast_within_sample_pairs, cfg.yeast_rank_weight > 0.0)
    yeast_dd_quads = _collect_quads(
        batch.yeast_double_diff_quads, cfg.yeast_double_diff_weight > 0.0
    )

    nk_groups = _collect_groups(batch.nk_groups, cfg.nk_rank_gauss_weight > 0.0)
    nk_ws_pairs = _collect_pairs(batch.nk_within_sample_pairs, cfg.nk_rank_weight > 0.0)
    nk_dd_quads = _collect_quads(batch.nk_double_diff_quads, cfg.nk_double_diff_weight > 0.0)

    if not all_items:
        return None, {}

    obs = [_assay_item_to_observation(it, f"ia:{i}") for i, it in enumerate(all_items)]
    if hasattr(model, "forward_collated"):
        from ..data.tensor_batch import collate_observations_to_v8_batch

        coll_ia = collate_observations_to_v8_batch(
            obs,
            model,
            compute_receptors=False,
            training=bool(getattr(model, "training", False)),
            pin_memory=False,
        )
        out = model.forward_collated(coll_ia)
    else:
        out = model.forward_batch(obs)
    # Use out["primary_mu"] for every endpoint:
    #   - processing (Group 1 g_q1) -> q1_mu
    #   - yeast display (Group 5 g_pmhc_q) -> pq_mu (pure Stage-1 z_bind, 0 grad to ms/proc!)
    #   - NK receptors (Group 5 g_nk) -> nk_mu (Stage-5 recog_interact + q5_rim_encoder!)
    bio_preds = out["primary_mu"].float()

    # For within-sample processing intensities (different peptides in same digest tube),
    # add MHC-free MS flyability g_theta so log10(peak_area) ~= q1_cleavage + g_theta + b_s!
    # (For cross-arm 2x2 double-differences, g_theta cancels analytically -> use pure bio_preds!)
    proc_ws_preds = bio_preds
    if cfg.processing_include_flyability_in_within_sample and (
        proc_groups or proc_sub_pairs or proc_ws_pairs
    ):
        proc_ws_indices = sorted(
            {i for _, idxs, _, _ in proc_groups for i in idxs}
            | {i for p in proc_sub_pairs for i in (p[0], p[1])}
            | {i for p in proc_ws_pairs for i in (p[0], p[1])}
        )
        if proc_ws_indices:
            g_fly = _predict_processing_flyability(model, [all_items[i] for i in proc_ws_indices])
            idx_t = torch.tensor(proc_ws_indices, device=dev, dtype=torch.long)
            fly_full = torch.zeros_like(bio_preds)
            fly_full = fly_full.index_copy(0, idx_t, g_fly)
            proc_ws_preds = bio_preds + fly_full

    loss_terms: list[torch.Tensor] = []
    raw_metrics: dict[str, torch.Tensor] = {}

    def _score_pairs_rank_and_huber(
        preds: torch.Tensor,
        pairs: Sequence[tuple[int, int, float, str]],
        *,
        include_huber: bool,
    ) -> torch.Tensor | None:
        if not pairs:
            return None
        # Evaluate per-unit deadband cleanly (e.g. 0.50 for selection_round, 0.30 for log10)
        parts: list[torch.Tensor] = []
        by_u: dict[str, list[tuple[int, int, float]]] = {}
        for i_r, j_r, dv, u_s in pairs:
            by_u.setdefault(u_s, []).append((i_r, j_r, dv))
        for u_s, plist in by_u.items():
            i_t = torch.tensor([x[0] for x in plist], device=dev, dtype=torch.long)
            j_t = torch.tensor([x[1] for x in plist], device=dev, dtype=torch.long)
            dy_t = torch.tensor([x[2] for x in plist], device=dev, dtype=torch.float32)
            p_i = preds.index_select(0, i_t)
            p_j = preds.index_select(0, j_t)
            l_rk = deadbanded_pairwise_rank_loss(
                p_i,
                p_j,
                dy_t,
                deadband=default_deadband_for_unit(u_s),
                temperature=cfg.rank_temperature,
            )
            if l_rk is not None:
                parts.append(l_rk)
            if include_huber and not is_rank_only_assay_unit(u_s):
                l_hb = pairwise_huber_log_ratio_loss(p_i, p_j, dy_t, huber_beta=cfg.huber_beta)
                if l_hb is not None:
                    parts.append(l_hb)
        return torch.stack(parts).mean() if parts else None

    def _score_quads(
        preds: torch.Tensor,
        quads: Sequence[tuple[int, int, int, int, float, str]],
    ) -> torch.Tensor | None:
        if not quads:
            return None
        parts: list[torch.Tensor] = []
        by_u: dict[str, list[tuple[int, int, int, int, float]]] = {}
        for ia, ib, ja, jb, dd, u_s in quads:
            by_u.setdefault(u_s, []).append((ia, ib, ja, jb, dd))
        for u_s, qlist in by_u.items():
            ia_t = torch.tensor([x[0] for x in qlist], device=dev, dtype=torch.long)
            ib_t = torch.tensor([x[1] for x in qlist], device=dev, dtype=torch.long)
            ja_t = torch.tensor([x[2] for x in qlist], device=dev, dtype=torch.long)
            jb_t = torch.tensor([x[3] for x in qlist], device=dev, dtype=torch.long)
            dd_t = torch.tensor([x[4] for x in qlist], device=dev, dtype=torch.float32)
            p_ia = preds.index_select(0, ia_t)
            p_ib = preds.index_select(0, ib_t)
            p_ja = preds.index_select(0, ja_t)
            p_jb = preds.index_select(0, jb_t)
            if is_rank_only_assay_unit(u_s):
                # Discrete read counts / psm_count / selection_round -> deadbanded rank on DD!
                l_dd = deadbanded_pairwise_rank_loss(
                    p_ia - p_ib,
                    p_ja - p_jb,
                    dd_t,
                    deadband=default_deadband_for_unit(u_s),
                    temperature=cfg.rank_temperature,
                )
            else:
                l_dd = double_difference_loss(
                    p_ia, p_ib, p_ja, p_jb, dd_t, huber_beta=cfg.huber_beta
                )
            if l_dd is not None:
                parts.append(l_dd)
        return torch.stack(parts).mean() if parts else None

    def _score_groups_rg(
        preds: torch.Tensor, groups: Sequence[tuple[str, list[int], list[float], list[float]]]
    ) -> torch.Tensor | None:
        rg_parts: list[torch.Tensor] = []
        for _, idxs, _, rgs in groups:
            idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
            rg_t = torch.tensor(rgs, device=dev, dtype=torch.float32)
            l_rg = within_sample_rank_gauss_loss(preds.index_select(0, idx_t), rg_t)
            if l_rg is not None:
                rg_parts.append(l_rg)
        return torch.stack(rg_parts).mean() if rg_parts else None

    # 1. Quantitative Processing (proteasome / ERAP)
    if proc_sub_pairs and cfg.processing_same_substrate_weight > 0.0:
        l_ps = _score_pairs_rank_and_huber(proc_ws_preds, proc_sub_pairs, include_huber=True)
        if l_ps is not None:
            loss_terms.append(float(cfg.processing_same_substrate_weight) * l_ps)
            raw_metrics["loss_proc_same_substrate"] = l_ps.detach()
    if proc_ws_pairs and cfg.processing_rank_weight > 0.0:
        l_pr = _score_pairs_rank_and_huber(proc_ws_preds, proc_ws_pairs, include_huber=False)
        if l_pr is not None:
            loss_terms.append(float(cfg.processing_rank_weight) * l_pr)
            raw_metrics["loss_proc_within_sample_rank"] = l_pr.detach()
    if proc_groups and cfg.processing_rank_gauss_weight > 0.0:
        l_prg = _score_groups_rg(proc_ws_preds, proc_groups)
        if l_prg is not None:
            loss_terms.append(float(cfg.processing_rank_gauss_weight) * l_prg)
            raw_metrics["loss_proc_rank_gauss"] = l_prg.detach()
    if proc_dd_quads and cfg.processing_double_diff_weight > 0.0:
        # Pure bio_preds (q1_mu): MS flyability g_theta cancels identically across enzyme arms!
        l_pdd = _score_quads(bio_preds, proc_dd_quads)
        if l_pdd is not None:
            loss_terms.append(float(cfg.processing_double_diff_weight) * l_pdd)
            raw_metrics["loss_proc_double_diff"] = l_pdd.detach()

    # 2. Yeast Display MHC Binding
    if yeast_groups and cfg.yeast_offset_weight > 0.0:
        off_parts: list[torch.Tensor] = []
        for u_s, idxs, vals, _ in yeast_groups:
            if is_rank_only_assay_unit(u_s):
                continue
            idx_t = torch.tensor(idxs, device=dev, dtype=torch.long)
            y_t = torch.tensor(vals, device=dev, dtype=torch.float32)
            l_off, _ = closed_form_sample_offset_tobit_loss(
                bio_preds.index_select(0, idx_t), y_t, huber_beta=cfg.huber_beta
            )
            if l_off is not None:
                off_parts.append(l_off)
        if off_parts:
            l_yo = torch.stack(off_parts).mean()
            loss_terms.append(float(cfg.yeast_offset_weight) * l_yo)
            raw_metrics["loss_yeast_offset"] = l_yo.detach()
    if yeast_ws_pairs and cfg.yeast_rank_weight > 0.0:
        l_yr = _score_pairs_rank_and_huber(bio_preds, yeast_ws_pairs, include_huber=True)
        if l_yr is not None:
            loss_terms.append(float(cfg.yeast_rank_weight) * l_yr)
            raw_metrics["loss_yeast_within_sample_rank"] = l_yr.detach()
    if yeast_groups and cfg.yeast_rank_gauss_weight > 0.0:
        l_yrg = _score_groups_rg(bio_preds, yeast_groups)
        if l_yrg is not None:
            loss_terms.append(float(cfg.yeast_rank_gauss_weight) * l_yrg)
            raw_metrics["loss_yeast_rank_gauss"] = l_yrg.detach()
    if yeast_dd_quads and cfg.yeast_double_diff_weight > 0.0:
        l_ydd = _score_quads(bio_preds, yeast_dd_quads)
        if l_ydd is not None:
            loss_terms.append(float(cfg.yeast_double_diff_weight) * l_ydd)
            raw_metrics["loss_yeast_double_diff"] = l_ydd.detach()

    # 3. Quantitative NK Receptor Binding (NKG2A/CD94 vs NKG2C/CD94)
    if nk_ws_pairs and cfg.nk_rank_weight > 0.0:
        l_nr = _score_pairs_rank_and_huber(bio_preds, nk_ws_pairs, include_huber=False)
        if l_nr is not None:
            loss_terms.append(float(cfg.nk_rank_weight) * l_nr)
            raw_metrics["loss_nk_within_sample_rank"] = l_nr.detach()
    if nk_groups and cfg.nk_rank_gauss_weight > 0.0:
        l_nrg = _score_groups_rg(bio_preds, nk_groups)
        if l_nrg is not None:
            loss_terms.append(float(cfg.nk_rank_gauss_weight) * l_nrg)
            raw_metrics["loss_nk_rank_gauss"] = l_nrg.detach()
    if nk_dd_quads and cfg.nk_double_diff_weight > 0.0:
        l_ndd = _score_quads(bio_preds, nk_dd_quads)
        if l_ndd is not None:
            loss_terms.append(float(cfg.nk_double_diff_weight) * l_ndd)
            raw_metrics["loss_nk_double_diff"] = l_ndd.detach()

    if not loss_terms:
        return None, {}
    total = torch.stack(loss_terms).sum().to(dtype=dt)
    raw_metrics["loss_indirect_assay_total"] = total.detach().float()
    if defer_metric_sync:
        return total, {k: v.float().reshape(()) for k, v in raw_metrics.items()}
    return total, {k: float(v.item()) for k, v in raw_metrics.items()}


@dataclass(frozen=True)
class IndirectAssayValBundle:
    """Strictly held-out peptide-disjoint validation bundle for #278 assays."""

    processing_items: tuple[IndirectAssayItem, ...] = ()
    processing_same_substrate_pairs: tuple[IndirectAssayPair, ...] = ()
    processing_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    yeast_items: tuple[IndirectAssayItem, ...] = ()
    yeast_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    nk_items: tuple[IndirectAssayItem, ...] = ()
    nk_double_diff_quads: tuple[IndirectAssayDoubleDiffQuad, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.processing_items
            or self.processing_same_substrate_pairs
            or self.processing_double_diff_quads
            or self.yeast_items
            or self.yeast_double_diff_quads
            or self.nk_items
            or self.nk_double_diff_quads
        )

    def summary(self) -> dict[str, int]:
        return {
            "processing_items": len(self.processing_items),
            "processing_same_sub_pairs": len(self.processing_same_substrate_pairs),
            "processing_dd_quads": len(self.processing_double_diff_quads),
            "yeast_items": len(self.yeast_items),
            "yeast_dd_quads": len(self.yeast_double_diff_quads),
            "nk_items": len(self.nk_items),
            "nk_dd_quads": len(self.nk_double_diff_quads),
        }


def build_indirect_assay_val_bundle(
    release_dir: str | Path,
    *,
    policy: Any | None = None,
    max_samples_per_family: int = 24,
    max_rows_per_sample: int = 256,
    max_same_substrate_pairs: int = 512,
    max_dd_quads_per_family: int = 256,
    seed: int = 42,
    shared_ctx: Any | None = None,
) -> IndirectAssayValBundle:
    """Build deterministic peptide-disjoint held-out validation sets for #278."""
    from ..data.hitlist_v2_loader import HitlistV2LoadPolicy, is_hitlist_v2_release_dir
    from ..data.indirect_assay_pairs import IndirectAssaySampler

    d = Path(release_dir)
    if shared_ctx is None and not is_hitlist_v2_release_dir(d):
        return IndirectAssayValBundle()
    pol = (
        policy
        if policy is not None
        else HitlistV2LoadPolicy(
            splits=("validation",),
            allow_test_split=False,
            exclude_mhc_species=(),
            il_holdout_modalities=(
                "antigen_processing",
                "yeast_display_binding",
                "nk_receptor_binding",
            ),
            il_holdout_val_mod=10,
        )
    )
    sampler = IndirectAssaySampler.from_hitlist_v2_release(d, policy=pol, shared_ctx=shared_ctx)
    rng = random.Random(int(seed))

    def _collect_items(router: Any) -> tuple[IndirectAssayItem, ...]:
        sids = sorted(sid for sid, idxs in router.sample_rows.items() if len(idxs) >= 5)
        if len(sids) > int(max_samples_per_family):
            sids = sorted(rng.sample(sids, int(max_samples_per_family)))
        out: list[IndirectAssayItem] = []
        for sid in sids:
            idxs = list(router.sample_rows[sid])
            if len(idxs) > int(max_rows_per_sample):
                idxs = sorted(rng.sample(idxs, int(max_rows_per_sample)))
            for r_i in idxs:
                out.append(router.index.materialize(r_i))
        return tuple(out)

    proc_items = _collect_items(sampler.processing)
    proc_sub_pairs = tuple(
        sampler.processing.sample_same_substrate_pairs(rng, int(max_same_substrate_pairs))
    )
    proc_dd = tuple(sampler.processing.sample_double_diff_quads(rng, int(max_dd_quads_per_family)))

    yeast_items = _collect_items(sampler.yeast)
    yeast_dd = tuple(sampler.yeast.sample_double_diff_quads(rng, int(max_dd_quads_per_family)))

    nk_items = _collect_items(sampler.nk)
    nk_dd = tuple(sampler.nk.sample_double_diff_quads(rng, int(max_dd_quads_per_family)))

    return IndirectAssayValBundle(
        processing_items=proc_items,
        processing_same_substrate_pairs=proc_sub_pairs,
        processing_double_diff_quads=proc_dd,
        yeast_items=yeast_items,
        yeast_double_diff_quads=yeast_dd,
        nk_items=nk_items,
        nk_double_diff_quads=nk_dd,
    )


def _eval_within_sample_metrics(
    records: Sequence[tuple[int | str, float, float]],
    *,
    ndcg_k: int = 20,
    min_sample_size: int = 5,
) -> dict[str, Any]:
    by_s: dict[int | str, tuple[list[float], list[float]]] = {}
    for sid, yt, yp in records:
        if math.isfinite(float(yt)) and math.isfinite(float(yp)):
            yl, pl = by_s.setdefault(sid, ([], []))
            yl.append(float(yt))
            pl.append(float(yp))
    rhos: list[float] = []
    ndcgs: list[float] = []
    for yl, pl in by_s.values():
        if len(yl) < int(min_sample_size):
            continue
        ya = np.asarray(yl, dtype=np.float64)
        pa = np.asarray(pl, dtype=np.float64)
        r = _spearman_rho(ya, pa)
        nd = _ndcg_at_k(ya, pa, k=ndcg_k)
        if math.isfinite(r):
            rhos.append(r)
        if math.isfinite(nd):
            ndcgs.append(nd)
    return {
        "n_samples": len(rhos),
        "median_spearman": float(np.median(rhos)) if rhos else float("nan"),
        "mean_spearman": float(np.mean(rhos)) if rhos else float("nan"),
        f"median_ndcg@{ndcg_k}": float(np.median(ndcgs)) if ndcgs else float("nan"),
    }


def _eval_delta_metrics(
    deltas: Sequence[tuple[float, float, str]],
) -> dict[str, Any]:
    yt_l: list[float] = []
    yp_l: list[float] = []
    sign_hits = 0
    sign_total = 0
    for yt, yp, unit in deltas:
        if not (math.isfinite(float(yt)) and math.isfinite(float(yp))):
            continue
        yt_f = float(yt)
        yp_f = float(yp)
        yt_l.append(yt_f)
        yp_l.append(yp_f)
        db = default_deadband_for_unit(unit)
        if abs(yt_f) >= db:
            sign_total += 1
            if (yt_f > 0.0 and yp_f > 0.0) or (yt_f < 0.0 and yp_f < 0.0):
                sign_hits += 1
    ya = np.asarray(yt_l, dtype=np.float64)
    pa = np.asarray(yp_l, dtype=np.float64)
    return {
        "n": int(len(ya)),
        "spearman": _spearman_rho(ya, pa),
        "pearson": _pearson_r(ya, pa),
        "n_deadbanded": int(sign_total),
        "sign_accuracy": (float(sign_hits) / float(sign_total)) if sign_total > 0 else float("nan"),
    }


def evaluate_indirect_assay_suite(
    *,
    processing_within_sample: Sequence[tuple[int | str, float, float]] = (),
    processing_same_substrate: Sequence[tuple[float, float, str]] = (),
    processing_double_diff: Sequence[tuple[float, float, str]] = (),
    yeast_within_sample: Sequence[tuple[int | str, float, float, str]] = (),
    yeast_double_diff: Sequence[tuple[float, float, str]] = (),
    nk_within_sample: Sequence[tuple[int | str, float, float, str]] = (),
    nk_double_diff: Sequence[tuple[float, float, str]] = (),
    ndcg_k: int = 20,
) -> dict[str, Any]:
    """Compute held-out evaluation metrics across #278 processing, yeast display & NK."""
    # Yeast breakdown by measurement scale (selection_round, read_count, log2_enrichment)
    yeast_by_u: dict[str, list[tuple[int | str, float, float]]] = {}
    for sid, yt, yp, u_s in yeast_within_sample:
        yeast_by_u.setdefault(str(u_s or "unknown"), []).append((sid, yt, yp))
    # NK breakdown by receptor family (nkg2a_cd94, nkg2c_cd94)
    nk_by_rf: dict[str, list[tuple[int | str, float, float]]] = {}
    for sid, yt, yp, rf in nk_within_sample:
        nk_by_rf.setdefault(str(rf or "unknown"), []).append((sid, yt, yp))

    return {
        "processing": {
            "within_sample": _eval_within_sample_metrics(processing_within_sample, ndcg_k=ndcg_k),
            "same_substrate": _eval_delta_metrics(processing_same_substrate),
            "double_diff": _eval_delta_metrics(processing_double_diff),
        },
        "yeast_display": {
            "within_sample": _eval_within_sample_metrics(
                [(s, y, p) for s, y, p, _ in yeast_within_sample], ndcg_k=ndcg_k
            ),
            "by_unit": {
                u: _eval_within_sample_metrics(recs, ndcg_k=ndcg_k)
                for u, recs in sorted(yeast_by_u.items())
            },
            "double_diff": _eval_delta_metrics(yeast_double_diff),
        },
        "nk_receptor": {
            "within_sample": _eval_within_sample_metrics(
                [(s, y, p) for s, y, p, _ in nk_within_sample], ndcg_k=ndcg_k
            ),
            "by_receptor": {
                rf: _eval_within_sample_metrics(recs, ndcg_k=ndcg_k)
                for rf, recs in sorted(nk_by_rf.items())
            },
            "double_diff": _eval_delta_metrics(nk_double_diff),
        },
    }


def evaluate_v8_indirect_assay_suite(
    model: Any,
    val_bundle: IndirectAssayValBundle,
    *,
    chunk_size: int = 256,
    ndcg_k: int = 20,
    processing_include_flyability_in_within_sample: bool = True,
) -> dict[str, Any]:
    """Score ``PrestoV8`` on held-out #278 processing, yeast display, and NK validation sets."""
    if val_bundle.is_empty:
        return evaluate_indirect_assay_suite(ndcg_k=ndcg_k)

    def _score_items(
        items: Sequence[IndirectAssayItem], *, add_flyability: bool = False
    ) -> list[float]:
        if not items:
            return []
        obs = [_assay_item_to_observation(it, f"iav:{i}") for i, it in enumerate(items)]
        preds: list[float] = []
        for i0 in range(0, len(obs), int(chunk_size)):
            ch_obs = obs[i0 : i0 + int(chunk_size)]
            ch_items = items[i0 : i0 + int(chunk_size)]
            fb = model.forward_batch(ch_obs)
            p_t = fb["primary_mu"].detach().float()
            if add_flyability:
                p_t = p_t + _predict_processing_flyability(model, ch_items).detach().float()
            preds.extend(p_t.cpu().tolist())
        return preds

    def _score_quad_list(
        quads: Sequence[IndirectAssayDoubleDiffQuad],
    ) -> list[tuple[float, float, str]]:
        if not quads:
            return []
        flat_items: list[IndirectAssayItem] = []
        for q in quads:
            flat_items.extend((q.item_i_a, q.item_i_b, q.item_j_a, q.item_j_b))
        # Pure biological score (q1_mu / yeast / NK): MS flyability cancels identically on 2x2 DD!
        p_all = _score_items(flat_items, add_flyability=False)
        out: list[tuple[float, float, str]] = []
        for idx, q in enumerate(quads):
            pred_dd = (p_all[4 * idx] - p_all[4 * idx + 1]) - (
                p_all[4 * idx + 2] - p_all[4 * idx + 3]
            )
            out.append((float(q.target_dd), float(pred_dd), q.unit))
        return out

    saved_modes = {m: m.training for m in model.modules()}
    model.eval()
    try:
        with torch.inference_mode():
            # 1. Processing
            p_ws_preds = _score_items(
                val_bundle.processing_items,
                add_flyability=bool(processing_include_flyability_in_within_sample),
            )
            proc_ws = [
                (it.sample_id, float(it.transformed_value), float(pv))
                for it, pv in zip(val_bundle.processing_items, p_ws_preds, strict=True)
            ]
            proc_sub: list[tuple[float, float, str]] = []
            if val_bundle.processing_same_substrate_pairs:
                sub_items: list[IndirectAssayItem] = []
                for pr in val_bundle.processing_same_substrate_pairs:
                    sub_items.append(pr.item_i)
                    sub_items.append(pr.item_j)
                sub_preds = _score_items(
                    sub_items,
                    add_flyability=bool(processing_include_flyability_in_within_sample),
                )
                for idx, pr in enumerate(val_bundle.processing_same_substrate_pairs):
                    proc_sub.append(
                        (
                            float(pr.delta),
                            float(sub_preds[2 * idx] - sub_preds[2 * idx + 1]),
                            pr.unit,
                        )
                    )
            proc_dd = _score_quad_list(val_bundle.processing_double_diff_quads)

            # 2. Yeast Display
            y_preds = _score_items(val_bundle.yeast_items, add_flyability=False)
            yeast_ws = [
                (it.sample_id, float(it.transformed_value), float(pv), it.unit)
                for it, pv in zip(val_bundle.yeast_items, y_preds, strict=True)
            ]
            yeast_dd = _score_quad_list(val_bundle.yeast_double_diff_quads)

            # 3. NK Libraries
            nk_preds = _score_items(val_bundle.nk_items, add_flyability=False)
            nk_ws = [
                (it.sample_id, float(it.transformed_value), float(pv), it.receptor_family)
                for it, pv in zip(val_bundle.nk_items, nk_preds, strict=True)
            ]
            nk_dd = _score_quad_list(val_bundle.nk_double_diff_quads)
    finally:
        for mod, was_train in saved_modes.items():
            mod.train(was_train)

    return evaluate_indirect_assay_suite(
        processing_within_sample=proc_ws,
        processing_same_substrate=proc_sub,
        processing_double_diff=proc_dd,
        yeast_within_sample=yeast_ws,
        yeast_double_diff=yeast_dd,
        nk_within_sample=nk_ws,
        nk_double_diff=nk_dd,
        ndcg_k=ndcg_k,
    )


__all__ = [
    "IndirectAssayObjectivesConfig",
    "IndirectAssayValBundle",
    "build_indirect_assay_val_bundle",
    "compute_v8_indirect_assay_loss",
    "evaluate_indirect_assay_suite",
    "evaluate_v8_indirect_assay_suite",
]
