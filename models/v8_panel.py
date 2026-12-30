"""Presto V8 panel evaluation, single-observation forward, and fast bilinear proxy helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from ..data.biology_sequences import resolve_enzyme_sequences
from ..data.ectodomain import STANDARD_RECEPTOR_BUNDLE, ReceptorInput
from ..data.modular import Observation
from .execution_policy import HardwareRuntimePlanner
from .lab_digestion import is_mapp_proteasome_observation
from .v8_binding import _extract_reg_info_cpu, decode_binding_register
from .v8_config import (
    _AA_ASCII_LUT,
    STABILITY_HALF_LIFE_HEADS,
    V8Prediction,
    _extract_precursor_charge,
    _hard_deadzone_open_gate,
)
from .v8_context import _peptide_im_physics_features
from .v8_priors import _add_allele_panel

if TYPE_CHECKING:
    from .presto_v8 import PrestoV8


def predict_panel_with_batch(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run deterministic eval-mode panel prediction and also return the underlying batch dict.

    Snapshots every submodule's ``.training`` flag on entry, switches to eval mode for
    deterministic inference, and restores exact per-submodule flags in ``finally:`` so
    mixed-mode models and exception paths never mutate submodule training states.
    """
    if not rows:
        return [], {"n": 0}
    prev_modes = [(mod, mod.training) for mod in model.modules()]
    model.eval()
    try:
        return model._predict_panel_eval_body(rows, receptors=receptors)
    finally:
        for mod, was_tr in prev_modes:
            mod.training = was_tr


def predict_panel(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    batch_size: int | None = None,
    use_autocast: bool = False,
) -> list[dict[str, Any]]:
    """Generate the complete simultaneous biological + assay output panel for every input row.

    Runs deterministically in evaluation mode while preserving exact per-submodule
    ``.training`` flags on exit (including on exceptions). Automatically chunks large
    row lists using ``HardwareRuntimePlanner.plan_inference`` with OOM backoff.

    Every row receives all causal outputs in one pass:
      - ``binding``: canonical Kd, IC50, Kd, EC50, qualitative binding
      - ``stability``: half_life, koff, kon, Tm (°C), Td50 (°C)
      - ``processing``: enzymatic cleavage (row enzyme) & TAP transport
      - ``ms``: strictly MHC-free peptide MS detectability & bulk proteomics observation
      - ``presentation``: APC surface presentation, physics anchor, APC MS obs, cellular qty
      - ``receptors``: MHC x coreceptor/NK docking, innate/population immunogenicity given
        coreceptor (all 4 T-cell assay families), and paired pMHC:TCR binding & response
      - ``groove_geometry``: learned continuous groove parameters & core span (when present)
    """
    if not rows:
        return []
    inf_plan = HardwareRuntimePlanner.plan_inference(model)
    cur_bs = (
        max(1, int(batch_size))
        if (batch_size is not None and int(batch_size) > 0)
        else max(1, int(inf_plan.panel_batch_size))
    )
    out_panels: list[dict[str, Any]] = []
    pos = 0
    n_total = len(rows)
    while pos < n_total:
        end = min(n_total, pos + cur_bs)
        try:
            if use_autocast:
                with torch.inference_mode(), inf_plan.autocast_context(enabled=True):
                    chunk_panels, _ = model._predict_panel_with_batch(
                        rows[pos:end], receptors=receptors
                    )
            else:
                chunk_panels, _ = model._predict_panel_with_batch(
                    rows[pos:end], receptors=receptors
                )
            out_panels.extend(chunk_panels)
            pos = end
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            if (
                not isinstance(exc, torch.OutOfMemoryError)
                and "out of memory" not in str(exc).lower()
            ) or cur_bs <= 1:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cur_bs = max(1, cur_bs // 2)
    return out_panels


def predict_panel_eval_body(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    b = model.forward_batch(rows, receptors=receptors, compute_receptors=True)
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    q0 = b["q0"]
    z_mhc_u: torch.Tensor | None = b.get("z_mhc_u")
    z_mhc_q5_u: torch.Tensor | None = b.get("z_mhc_q5_u")
    rim_bank_u: torch.Tensor | None = b.get("rim_bank_u")
    rim_pad_u: torch.Tensor | None = b.get("rim_pad_u")
    z_pres_c: torch.Tensor | None = b.get("z_pres_c")
    z_proc_ctx: torch.Tensor = b["z_proc_ctx"]
    z_proc_n_ctx: torch.Tensor = b["z_proc_n_ctx"]
    z_proc_c_ctx: torch.Tensor = b["z_proc_c_ctx"]
    row_cr_vecs: Sequence[torch.Tensor] = b["row_cr_vecs"]
    enc_pooled: Mapping[str, torch.Tensor] = b["enc_pooled"]
    enc_states: Mapping[str, torch.Tensor] | None = b.get("enc_states")
    if enc_states is None and any(r.tcr_a or r.tcr_b for r in rows):
        tcr_seqs = [s for r in rows for s in (r.tcr_a, r.tcr_b) if s]
        _, enc_states = model._encode_all(tcr_seqs)

    # Canonical MHC-free processing enzyme readouts (Class I cytosolic/ER, cross-presentation
    # IRAP, and Class II endolysosomal cathepsins/legumain): batch-encode once per call!
    z_proc_endo_ctx: torch.Tensor | None = b.get("endolysosomal_processing_state")
    endo_panel_enzymes: tuple[str, ...] = (
        ("cathepsin_s", "cathepsin_l", "cathepsin_b", "cathepsin_d", "legumain")
        if z_proc_endo_ctx is not None
        else ()
    )
    panel_enzymes = (
        "proteasome_20s",
        "immunoproteasome_20s",
        "erap1",
        "erap2",
        "irap",
        "tap",
        *endo_panel_enzymes,
    )
    enz_chunks_map = {en: resolve_enzyme_sequences(en) for en in panel_enzymes}
    enz_missing = list(
        dict.fromkeys(c for ch in enz_chunks_map.values() for c in ch if c and c not in enc_pooled)
    )
    if enz_missing:
        enz_pool, _ = model._encode_all((), aux_seqs=enz_missing)
        enz_lookup: dict[str, torch.Tensor] = {**enc_pooled, **enz_pool}
    else:
        enz_lookup = dict(enc_pooled)
    def_e = model.default_enzyme_vec.to(device=dev, dtype=dt)
    enz_vecs: dict[str, torch.Tensor] = {}
    for en, ch in enz_chunks_map.items():
        ev = model.ctx_encoder._pool_protein_chunks(ch, enz_lookup)
        enz_vecs[en] = (
            (ev.to(device=dev, dtype=dt) if ev is not None else def_e)
            .unsqueeze(0)
            .expand(len(rows), -1)
        )

    e_clv_p = model.output_types.embed_canonical("processing_cleavage", device=dev, dtype=dt)
    e_clv_n_p = model.output_types.embed_canonical("processing_cleavage_n", device=dev, dtype=dt)
    e_clv_c_p = model.output_types.embed_canonical("processing_cleavage_c", device=dev, dtype=dt)
    e_trans = model.output_types.embed_canonical("processing_transport", device=dev, dtype=dt)
    e_tap_ic50_p = model.output_types.embed_canonical("tap_ic50", device=dev, dtype=dt)
    b_tap_ic50_p = model.output_types.prior_bias("tap_ic50", device=dev, dtype=dt)
    e_endog_p = model.output_types.embed_canonical(
        "endogenous_processing_score", device=dev, dtype=dt
    )
    n_rows_p = len(rows)

    def _proc_ro(
        z_p: torch.Tensor,
        enz_k: str,
        e_out: torch.Tensor,
        pb: torch.Tensor | float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_pe = model.proc_enzyme_node(z_p, enz_vecs[enz_k])
        return model.readout(z_pe, e_out.unsqueeze(0).expand(n_rows_p, -1), prior_bias=pb)

    c20s_exc = _proc_ro(z_proc_ctx, "proteasome_20s", e_clv_p)
    c20s_n = _proc_ro(z_proc_n_ctx, "proteasome_20s", e_clv_n_p)
    c20s_c = _proc_ro(z_proc_c_ctx, "proteasome_20s", e_clv_c_p)
    i20s_exc = _proc_ro(z_proc_ctx, "immunoproteasome_20s", e_clv_p)
    i20s_n = _proc_ro(z_proc_n_ctx, "immunoproteasome_20s", e_clv_n_p)
    i20s_c = _proc_ro(z_proc_c_ctx, "immunoproteasome_20s", e_clv_c_p)
    erap1_trim = _proc_ro(z_proc_n_ctx, "erap1", e_clv_n_p)
    erap2_trim = _proc_ro(z_proc_n_ctx, "erap2", e_clv_n_p)
    irap_trim = _proc_ro(z_proc_n_ctx, "irap", e_clv_n_p)
    endo_enzyme_preds: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if z_proc_endo_ctx is not None:
        for en_k in endo_panel_enzymes:
            endo_enzyme_preds[f"{en_k}_cleavage"] = _proc_ro(z_proc_endo_ctx, en_k, e_clv_p)

    erap_panel_ro: dict[str, torch.Tensor] | None = None
    erap_rk = b.get("erap_row_kinetics")
    if model.erap_kinetics is not None and isinstance(erap_rk, dict):
        has_best = q0 is not None and any(bc >= 0 for bc in b["row_best_q0"])
        if has_best and q0 is not None:
            best_kds: list[torch.Tensor] = []
            best_ops: list[torch.Tensor] = []
            pair_op_all = q0.get("pair_open_prob")
            kd_all = q0["log10_kd"]
            kdc_raw = b.get("erap_kd_center")
            kdc_scalar = (
                kdc_raw.mean()
                if isinstance(kdc_raw, torch.Tensor)
                else model.pres_kd_center.to(device=dev, dtype=dt)
            )
            for bc_i in b["row_best_q0"]:
                if bc_i >= 0:
                    pi_i = b["cand_pair_ids"][bc_i]
                    best_kds.append(kd_all[pi_i])
                    if isinstance(pair_op_all, torch.Tensor):
                        best_ops.append(_hard_deadzone_open_gate(pair_op_all[pi_i]))
                    else:
                        best_ops.append(torch.zeros((), device=dev, dtype=dt))
                else:
                    best_kds.append(kdc_scalar)
                    best_ops.append(torch.ones((), device=dev, dtype=dt))
            row_endog_t = torch.tensor(
                [0.0 if r.context.delivery in ("peptide", "preformed_pmhc") else 1.0 for r in rows],
                device=dev,
                dtype=dt,
            )
            erap_panel_ro = model.erap_kinetics.compute_panel_readouts(
                erap_rk,
                best_cand_kd=torch.stack(best_kds, dim=0),
                kd_center=kdc_scalar,
                best_open_gate=torch.stack(best_ops, dim=0),
                row_endog=row_endog_t,
            )
        else:
            erap_panel_ro = model.erap_kinetics.compute_panel_readouts(erap_rk)
    trans_mu, trans_lv = _proc_ro(z_proc_ctx, "tap", e_trans)
    tap_ic50_mu, tap_ic50_lv = _proc_ro(z_proc_ctx, "tap", e_tap_ic50_p, b_tap_ic50_p)
    endog_res_mu, endog_res_lv = model.readout(
        z_proc_ctx, e_endog_p.unsqueeze(0).expand(n_rows_p, -1)
    )
    ep_w = F.softplus(model.endog_proc_weights_raw).to(device=dev, dtype=dt)
    ep_w = ep_w / ep_w.sum().clamp_min(1e-6)
    endog_proc_mu = (
        ep_w[0] * c20s_c[0]
        + ep_w[1] * trans_mu
        + ep_w[2] * erap1_trim[0]
        + model.endog_proc_res_scale.to(device=dev, dtype=dt) * endog_res_mu
    )
    endog_proc_lv = (c20s_c[1] + trans_lv + erap1_trim[1] + endog_res_lv) * 0.25

    z_pop_tcr = model.tcr_attn.population_repertoire_tcr.to(device=dev, dtype=dt)
    dock_unique: Mapping[str, torch.Tensor] = b["dock_unique"]
    z_ms_all: torch.Tensor = b["z_ms"]
    e_ms_mod_all: torch.Tensor = b["e_ms_mod"]
    e_ms_charge_all: torch.Tensor = b["e_ms_charge"]

    def _ms_head_batch(ep_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        return model._readout_ms_head(z_ms_all, ep_name, e_ms_mod_all, e_ms_charge_all)

    ms_det_dda = _ms_head_batch("ms_detectability_dda")
    ms_det_dia = _ms_head_batch("ms_detectability_dia")
    ms_det_targ = _ms_head_batch("ms_detectability_targeted")
    ms_int_dda = _ms_head_batch("elution_quantity_dda")
    ms_int_dia = _ms_head_batch("elution_quantity_dia")
    ms_int_targ = _ms_head_batch("elution_quantity_targeted")
    ms_rt = _ms_head_batch("ms_retention_time")
    if model.im_phys_head is not None:
        phi_im_all = torch.tensor(
            [_peptide_im_physics_features(r.peptide, _extract_precursor_charge(r)) for r in rows],
            device=dev,
            dtype=dt,
        )
        ms_im = model.im_phys_head(z_ms_all, phi_im_all, e_ms_mod_all)
    else:
        ms_im = _ms_head_batch("ms_ion_mobility")
    reg_cpu = _extract_reg_info_cpu(q0)
    lab_panel_pair: tuple[torch.Tensor, torch.Tensor] | None = (
        model.lab_digestion_head.forward_observations(rows, device=dev, dtype=dt)
        if model.lab_digestion_head is not None
        else None
    )

    panels: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        bc_q0 = b["row_best_q0"][i]
        bc_sf = b["row_best_sf"][i]
        ms_pair = (b["ms_det_mu"][i], b["ms_det_log_var"][i])
        cleave_pair = (b["q1_mu"][i], b["q1_log_var"][i])
        if lab_panel_pair is not None and not is_mapp_proteasome_observation(row):
            bulk_pair = (
                lab_panel_pair[0][i] + b["ms_det_mu"][i],
                0.5 * (lab_panel_pair[1][i] + b["ms_det_log_var"][i]),
            )
        else:
            bulk_pair = (
                b["q1_mu"][i] + b["ms_det_mu"][i],
                0.5 * (b["q1_log_var"][i] + b["ms_det_log_var"][i]),
            )
        panel: dict[str, Any] = {
            "observation_id": row.observation_id,
            "binding": None,
            "stability": None,
            "processing": {
                "cleavage": cleave_pair,
                "cleavage_n_term": (b["q1_n_mu"][i], b["q1_n_log_var"][i]),
                "cleavage_c_term": (b["q1_c_mu"][i], b["q1_c_log_var"][i]),
                **(
                    {"lab_digestion": (lab_panel_pair[0][i], lab_panel_pair[1][i])}
                    if lab_panel_pair is not None
                    else {}
                ),
                "proteasome_20s": (c20s_exc[0][i], c20s_exc[1][i]),
                "proteasome_20s_n_term": (c20s_n[0][i], c20s_n[1][i]),
                "proteasome_20s_c_term": (c20s_c[0][i], c20s_c[1][i]),
                "immunoproteasome_20s": (i20s_exc[0][i], i20s_exc[1][i]),
                "immunoproteasome_20s_n_term": (i20s_n[0][i], i20s_n[1][i]),
                "immunoproteasome_20s_c_term": (i20s_c[0][i], i20s_c[1][i]),
                "erap1_trimming": (erap1_trim[0][i], erap1_trim[1][i]),
                "erap2_trimming": (erap2_trim[0][i], erap2_trim[1][i]),
                "irap_trimming": (irap_trim[0][i], irap_trim[1][i]),
                "transport": (trans_mu[i], trans_lv[i]),
                "tap_transport": (trans_mu[i], trans_lv[i]),
                "tap_ic50": (tap_ic50_mu[i], tap_ic50_lv[i]),
                "endogenous_processing_score": (endog_proc_mu[i], endog_proc_lv[i]),
                **{k_en: (v_en[0][i], v_en[1][i]) for k_en, v_en in endo_enzyme_preds.items()},
                **(
                    {
                        "erap1_trimming_rate": erap_panel_ro["erap1_trimming_rate"][i],
                        "erap2_trimming_rate": erap_panel_ro["erap2_trimming_rate"][i],
                        "erap1_epitope_generation": erap_panel_ro["erap1_epitope_generation"][i],
                        "erap2_epitope_generation": erap_panel_ro["erap2_epitope_generation"][i],
                        "erap_epitope_generation": erap_panel_ro["erap_epitope_generation"][i],
                        **(
                            {
                                "erap_overtrimming_survival": erap_panel_ro[
                                    "erap_overtrimming_survival"
                                ][i],
                                "erap1_ko_presentation_delta": erap_panel_ro[
                                    "erap1_ko_presentation_delta"
                                ][i],
                                "erap2_ko_presentation_delta": erap_panel_ro[
                                    "erap2_ko_presentation_delta"
                                ][i],
                            }
                            if bc_q0 >= 0 and "erap_overtrimming_survival" in erap_panel_ro
                            else {}
                        ),
                    }
                    if erap_panel_ro is not None
                    else {}
                ),
            },
            "ms": {
                "peptide_detectability": ms_pair,
                "detectability_dda": (ms_det_dda[0][i], ms_det_dda[1][i]),
                "detectability_dia": (ms_det_dia[0][i], ms_det_dia[1][i]),
                "detectability_targeted": (ms_det_targ[0][i], ms_det_targ[1][i]),
                "intensity_bias_dda": (ms_int_dda[0][i], ms_int_dda[1][i]),
                "intensity_bias_dia": (ms_int_dia[0][i], ms_int_dia[1][i]),
                "intensity_bias_targeted": (ms_int_targ[0][i], ms_int_targ[1][i]),
                "retention_time": (ms_rt[0][i], ms_rt[1][i]),
                "ion_mobility": (ms_im[0][i], ms_im[1][i]),
                "bulk_observation": bulk_pair,
            },
            "presentation": None,
            "receptors": None,
            "binding_register": None,
            "groove_geometry": None,
        }
        if bc_q0 < 0 or q0 is None or z_mhc_u is None or z_pres_c is None:
            panels.append(panel)
            continue

        pi_q0 = b["cand_pair_ids"][bc_q0]
        mi_q0 = b["cand_mhc4d_ids"][bc_q0]
        pi_sf = b["cand_pair_ids"][bc_sf]
        mi_sf = b["cand_mhc4d_ids"][bc_sf]
        z_b_q0 = q0["z_bind"][pi_q0]
        z_m_q0 = z_mhc_u[mi_q0]
        z_b_sf = q0["z_bind"][pi_sf]
        z_m_sf = z_mhc_u[mi_sf]
        z_cr = row_cr_vecs[i]

        e_cont = model.output_types.embed_continuous(row.context, device=dev, dtype=dt)

        # Binding panel (canonical + assay-modulated endpoints + V8.6 physical assay heads)
        pair_op_p = q0.get("pair_open_prob")
        op_q0 = pair_op_p[pi_q0].detach() if isinstance(pair_op_p, torch.Tensor) else None
        pair_bfe_p = q0.get("boltzmann_fe")
        bfe_q0 = pair_bfe_p[pi_q0] if isinstance(pair_bfe_p, torch.Tensor) else None
        binding_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            "canonical_kd": (q0["log10_kd"][pi_q0], q0["log10_kd_logvar"][pi_q0]),
        }
        for ep_b in ("ic50", "kd", "ec50", "qualitative_binding"):
            binding_d[ep_b] = model._predict_binding_or_stability(
                ep_b,
                z_b_q0,
                z_m_q0,
                assay_method=row.assay_method,
                context=row.context,
                open_prob=op_q0,
                boltzmann_fe=bfe_q0,
            )
        if model.config.distinct_binding_assay_heads:
            for head_b in (
                "ic50_radio_purified",
                "ic50_fluor_purified",
                "ic50_cellular",
                "kd_direct_purified",
                "ec50_cellular",
            ):
                binding_d[head_b] = model._predict_binding_or_stability(
                    "ic50",
                    z_b_q0,
                    z_m_q0,
                    assay_method=row.assay_method,
                    context=row.context,
                    override_head=head_b,
                    open_prob=op_q0,
                    boltzmann_fe=bfe_q0,
                )
        panel["binding"] = binding_d

        # Stability panel (kinetic + thermal; distinct radio/fluor half-life when enabled)
        stab_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        kd_q0_p = q0["log10_kd"][pi_q0]
        for ep_s in ("half_life", "koff", "kon", "tm", "td50"):
            stab_d[ep_s] = model._predict_binding_or_stability(
                ep_s,
                z_b_q0,
                z_m_q0,
                assay_method=row.assay_method,
                context=row.context,
                open_prob=op_q0,
                boltzmann_fe=bfe_q0,
                kd_canon_mu=kd_q0_p,
            )
        if model.config.distinct_binding_assay_heads:
            for s_head in STABILITY_HALF_LIFE_HEADS:
                stab_d[s_head] = model._predict_binding_or_stability(
                    "half_life",
                    z_b_q0,
                    z_m_q0,
                    assay_method=row.assay_method,
                    context=row.context,
                    override_head=s_head,
                    open_prob=op_q0,
                    boltzmann_fe=bfe_q0,
                    kd_canon_mu=kd_q0_p,
                )
        panel["stability"] = stab_d

        # Presentation panel (APC surface presentation + paradigm-distinct MS intensities)
        p_mu_i = b["row_pres_mu"][i]
        p_lv_i = b["row_pres_log_var"][i]
        therm_s_all = b.get("row_thermal_log_survival")
        panel["presentation"] = {
            "surface_presentation": (p_mu_i, p_lv_i),
            "surface_presentation_physics": (b["row_log_n_surface_physics"][i], p_lv_i),
            "apc_ms_observation": (b["row_obs_mu"][i], b["row_obs_log_var"][i]),
            "ms_elution": (b["row_obs_mu"][i], b["row_obs_log_var"][i]),
            "cellular_quantity": (p_mu_i, p_lv_i),
            "elution_intensity_dda": model._combine_elution_intensity(
                p_mu_i, p_lv_i, ms_int_dda[0][i], ms_int_dda[1][i], "dda"
            ),
            "elution_intensity_dia": model._combine_elution_intensity(
                p_mu_i, p_lv_i, ms_int_dia[0][i], ms_int_dia[1][i], "dia"
            ),
            "elution_intensity_targeted": model._combine_elution_intensity(
                p_mu_i, p_lv_i, ms_int_targ[0][i], ms_int_targ[1][i], "targeted"
            ),
            **(
                {"thermal_log_survival": therm_s_all[i]}
                if isinstance(therm_s_all, torch.Tensor)
                else {}
            ),
        }

        # Receptors panel: docking + innate immunogenicity (given coreceptor) + pMHC:TCR
        dock_d = {rn: dv[mi_q0] for rn, dv in dock_unique.items()}
        z_m_q0_q5 = z_mhc_q5_u[mi_q0] if z_mhc_q5_u is not None else z_m_q0
        z_m_sf_q5 = z_mhc_q5_u[mi_sf] if z_mhc_q5_u is not None else z_m_sf
        e_tc_mod = model.output_types.embed_tcell_protocol(row.context, device=dev, dtype=dt) + (
            e_cont
        )
        is_exog_deliv = row.context.delivery in ("peptide", "preformed_pmhc")
        e_tc_func_mod = (
            e_tc_mod + model.output_types.exogenous_emb.to(device=dev, dtype=dt)
            if is_exog_deliv
            else e_tc_mod
        )
        if model.q5_rim_encoder is not None and rim_bank_u is not None and rim_pad_u is not None:
            z_pop_q0 = z_pop_tcr + model.q5_rim_encoder.attend_receptor(
                z_pop_tcr.unsqueeze(0),
                rim_bank_u[mi_q0 : mi_q0 + 1],
                rim_pad_u[mi_q0 : mi_q0 + 1],
            ).squeeze(0)
            z_pop_sf = (
                z_pop_q0
                if mi_sf == mi_q0
                else z_pop_tcr
                + model.q5_rim_encoder.attend_receptor(
                    z_pop_tcr.unsqueeze(0),
                    rim_bank_u[mi_sf : mi_sf + 1],
                    rim_pad_u[mi_sf : mi_sf + 1],
                ).squeeze(0)
            )
        else:
            z_pop_q0 = z_pop_tcr
            z_pop_sf = z_pop_tcr
        z_tcr_pep_p = (
            q0.get("z_tcr_pep_surf") if isinstance(q0.get("z_tcr_pep_surf"), torch.Tensor) else None
        )
        z_b_q0_q5 = z_b_q0 + z_tcr_pep_p[pi_q0] if z_tcr_pep_p is not None else z_b_q0
        z_b_sf_q5 = z_b_sf + z_tcr_pep_p[pi_sf] if z_tcr_pep_p is not None else z_b_sf
        z_rc_innate_q0 = model.recog_interact(z_b_q0_q5, z_m_q0_q5, z_cr, z_pop_q0)
        z_rc_innate_sf = model.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_pop_sf)
        use_unified_rc = bool(model.config.recog_supply_anchor or model.effector_interact is None)
        if is_exog_deliv:
            z_eff_innate = z_rc_innate_q0
        elif use_unified_rc:
            z_eff_innate = z_rc_innate_sf
        else:
            assert model.effector_interact is not None
            z_eff_innate = model.effector_interact(z_rc_innate_sf, z_pres_c[bc_sf])

        c_pres_all = b.get("c_pres_mu")
        c_pres_sf = c_pres_all[bc_sf] if isinstance(c_pres_all, torch.Tensor) else p_mu_i
        sup_p_ex = model._compute_recog_supply_anchor(q0["log10_kd"][pi_q0], is_endog=False)
        sup_p_func = (
            sup_p_ex
            if is_exog_deliv
            else model._compute_recog_supply_anchor(q0["log10_kd"][pi_sf], c_pres_sf, is_endog=True)
        )
        mm_mu_p, mm_lv_p = model.readout(
            z_rc_innate_q0,
            model.output_types.embed_canonical("pmhc_multimer", device=dev, dtype=dt),
            e_tc_mod,
            mod_bound=1.5,
        )
        if sup_p_ex is not None:
            mm_mu_p = mm_mu_p + sup_p_ex
        innate_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
            "pmhc_multimer": (mm_mu_p, mm_lv_p),
        }
        for fam_k in (
            "soluble_factor_release",
            "activation_or_proliferation",
            "cytotoxicity",
        ):
            f_mu_p, f_lv_p = model.readout(
                z_eff_innate,
                model.output_types.embed_canonical(fam_k, device=dev, dtype=dt),
                e_tc_func_mod,
                mod_bound=1.5,
            )
            if sup_p_func is not None:
                f_mu_p = f_mu_p + sup_p_func
            innate_d[fam_k] = (f_mu_p, f_lv_p)

        if (row.tcr_a or row.tcr_b) and enc_states is not None:
            z_tcr_q0 = model.tcr_attn.encode_batch(
                z_b_q0_q5.unsqueeze(0), [(row.tcr_a, row.tcr_b)], enc_pooled, enc_states
            ).squeeze(0)
            z_tcr_sf = (
                z_tcr_q0
                if pi_sf == pi_q0
                else model.tcr_attn.encode_batch(
                    z_b_sf_q5.unsqueeze(0), [(row.tcr_a, row.tcr_b)], enc_pooled, enc_states
                ).squeeze(0)
            )
            if (
                model.q5_rim_encoder is not None
                and rim_bank_u is not None
                and rim_pad_u is not None
            ):
                z_tcr_q0 = z_tcr_q0 + model.q5_rim_encoder.attend_receptor(
                    z_tcr_q0.unsqueeze(0),
                    rim_bank_u[mi_q0 : mi_q0 + 1],
                    rim_pad_u[mi_q0 : mi_q0 + 1],
                ).squeeze(0)
                z_tcr_sf = (
                    z_tcr_q0
                    if (pi_sf == pi_q0 and mi_sf == mi_q0)
                    else z_tcr_sf
                    + model.q5_rim_encoder.attend_receptor(
                        z_tcr_sf.unsqueeze(0),
                        rim_bank_u[mi_sf : mi_sf + 1],
                        rim_pad_u[mi_sf : mi_sf + 1],
                    ).squeeze(0)
                )
            z_rc_tcr_q0 = model.recog_interact(z_b_q0_q5, z_m_q0_q5, z_cr, z_tcr_q0)
            if is_exog_deliv:
                z_eff_tcr = z_rc_tcr_q0
            elif use_unified_rc:
                z_eff_tcr = model.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_tcr_sf)
            else:
                assert model.effector_interact is not None
                z_eff_tcr = model.effector_interact(
                    model.recog_interact(z_b_sf_q5, z_m_sf_q5, z_cr, z_tcr_sf), z_pres_c[bc_sf]
                )
        else:
            z_rc_tcr_q0 = z_rc_innate_q0
            z_eff_tcr = z_eff_innate
        tb_mu_p, tb_lv_p = model.readout(
            z_rc_tcr_q0,
            model.output_types.embed_canonical("tcr_binding", device=dev, dtype=dt),
            e_tc_mod,
            mod_bound=1.5,
        )
        if sup_p_ex is not None:
            tb_mu_p = tb_mu_p + sup_p_ex
        tcr_bind_pair = (tb_mu_p, tb_lv_p)
        tr_mu_p, tr_lv_p = model.readout(
            z_eff_tcr,
            model.output_types.embed_canonical("tcr_response", device=dev, dtype=dt),
            e_tc_func_mod,
            mod_bound=1.5,
        )
        if sup_p_func is not None:
            tr_mu_p = tr_mu_p + sup_p_func
        tcr_resp_pair = (tr_mu_p, tr_lv_p)
        panel["receptors"] = {
            "coreceptor_docking": dock_d,
            "innate_immunogenicity": innate_d,
            "pmhc_tcr_binding": tcr_bind_pair,
            "pmhc_tcr_response": tcr_resp_pair,
        }

        panel["binding_register"] = decode_binding_register(
            row.peptide, q0, pi_q0, cached_cpu=reg_cpu
        )
        if isinstance(q0.get("geom"), dict):
            gm = q0["geom"]
            panel["groove_geometry"] = {
                "eff_t0": gm["eff_t0"][pi_q0],
                "eff_t1": gm["eff_t1"][pi_q0],
                "n_pfr_mass": gm["n_pfr_mass"][pi_q0],
                "c_pfr_mass": gm["c_pfr_mass"][pi_q0],
                "bulge_excess": gm["bulge_excess"][pi_q0],
            }

        _add_allele_panel(panel, row, i, b, reg_cpu, model.config.bag_agg_mode)
        panels.append(panel)
    return panels, b


def forward_observations(
    model: PrestoV8,
    rows: Sequence[Observation],
    *,
    receptors: Sequence[str | ReceptorInput] = STANDARD_RECEPTOR_BUNDLE,
    compute_receptors: bool = True,
) -> list[V8Prediction]:
    if not rows:
        return []
    b = model.forward_batch(rows, receptors=receptors, compute_receptors=compute_receptors)
    out: list[V8Prediction] = []
    q0 = b["q0"]
    reg_cpu = _extract_reg_info_cpu(q0)
    for i, row in enumerate(rows):
        bc_q0 = b["row_best_q0"][i]
        q0_d = None
        reg_d = None
        if bc_q0 >= 0 and q0 is not None:
            pi = b["cand_pair_ids"][bc_q0]
            q0_d = {
                "log10_kd": q0["log10_kd"][pi],
                "log10_kd_logvar": q0["log10_kd_logvar"][pi],
                "log10_half_life": q0["log10_half_life"][pi],
                "log10_half_life_logvar": q0["log10_half_life_logvar"][pi],
            }
            reg_d = decode_binding_register(row.peptide, q0, pi, cached_cpu=reg_cpu)
        out.append(
            V8Prediction(
                observation_id=row.observation_id,
                primary_mu=b["primary_mu"][i],
                primary_log_var=b["primary_log_var"][i],
                q0_biophysics=q0_d,
                q1_processing={"mu": b["q1_mu"][i], "log_var": b["q1_log_var"][i]},
                q3_presentation={
                    "mu": b["row_pres_mu"][i],
                    "log_var": b["row_pres_log_var"][i],
                },
                q4_ms={
                    "ms_detectability": b["ms_det_mu"][i],
                    "ms_observation": b["row_obs_mu"][i],
                },
                binding_register=reg_d,
            )
        )
    return out


def score_fast_bilinear_proxy(
    model: PrestoV8,
    peptides: Sequence[str],
    unique_alleles: Sequence[Any],
) -> torch.Tensor | None:
    """Ultra-fast (<2 ms) raw-AA x IMGT-groove bilinear binding proxy ``[N_pep, U_al]``.

    Bypasses Transformer/Pairformer layers entirely so shared-bank hard-negative mining
    can optionally pre-filter a large (e.g. 128-peptide) candidate bank down to top-K
    survivors per unique allele before full-model re-ranking (``--hard-decoy-prefilter-topk``).
    Returns ``None`` cleanly when raw-AA groove tables are unavailable.
    """
    if not peptides or not unique_alleles:
        return None
    dev = next(model.parameters()).device
    al_tuples = [(m.groove1, m.groove2, m.grooves_on_same_chain) for m in unique_alleles]
    g_aa_ids = model._imgt_aa_ids_tensor(al_tuples, device=dev)
    if g_aa_ids is None:
        return None

    n_p = len(peptides)
    max_p = max(len(p) for p in peptides)
    p_raw_np = np.zeros((n_p, max_p), dtype=np.int64)
    p_lens = np.empty((n_p,), dtype=np.int64)
    for pi, pep in enumerate(peptides):
        bp = np.frombuffer(pep.encode("ascii"), dtype=np.uint8)
        p_raw_np[pi, : bp.size] = _AA_ASCII_LUT[bp]
        p_lens[pi] = bp.size
    p_raw_ids = torch.from_numpy(p_raw_np).to(device=dev)
    p_lens_t = torch.from_numpy(p_lens).to(device=dev)

    # Path 1: G0/G1/G2 sliding head direct pocket bilinear module (exact raw-AA x pocket!)
    sl_head = model.q0_sliding_head
    if sl_head is not None and sl_head.direct_bilinear is not None:
        db = getattr(sl_head.direct_bilinear, "_orig_mod", sl_head.direct_bilinear)
        m_slots = int(db.n_core_slots)
        dt = db.pep_emb.weight.dtype
        p_emb = db.pep_emb(p_raw_ids).to(dtype=dt)  # (P, L, R)
        pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
        valid = pos_f < p_lens_t.float().unsqueeze(1)
        # Linearly resample each peptide onto M=9 ordered core slots (zero window enumeration)
        u_slot = torch.linspace(0.0, 1.0, m_slots, device=dev, dtype=torch.float32).view(
            1, m_slots, 1
        )
        centers = u_slot * (p_lens_t.float() - 1.0).clamp_min(1.0).view(n_p, 1, 1)
        dist2 = (pos_f.unsqueeze(1) - centers).pow(2)
        w_core = F.softmax((-2.0 * dist2).masked_fill(~valid.unsqueeze(1), -1e4), dim=-1).to(
            dtype=dt
        )
        p_core = torch.bmm(w_core, p_emb)  # (P, M, R)
        m_emb = db.mhc_emb(g_aa_ids).to(dtype=dt)  # (U, G, R)
        m_slot = m_emb.unsqueeze(1) * db.slot_w.to(dtype=dt).unsqueeze(0)  # (U, M, G, R)
        inv_sr = 1.0 / math.sqrt(float(db.rank))
        # Contract over groove using core_groove_gate prior -> (U, M, R)
        assert sl_head.core_groove_gate is not None
        cg_w = F.softmax(sl_head.core_groove_gate.float(), dim=-1).to(dtype=dt)  # (M, G)
        m_agg = torch.einsum("umgr,mg->umr", m_slot, cg_w) * inv_sr  # (U, M, R)
        e_pum = torch.einsum("pmr,umr->pum", p_core, m_agg)  # (P, U, M)
        # Higher energy = tighter binding proxy (negate log10_kd-like sign if needed via head)
        return db.energy_head(e_pum).squeeze(-1).float()

    # Path 2: G3/G4 Pairformer raw-AA contact outer product proxy
    pf_head = model.q0_pairformer_head
    if pf_head is not None and hasattr(pf_head, "pair_raw_pep_emb"):
        p_raw = pf_head.pair_raw_pep_emb(p_raw_ids).float()  # (P, L, d_pair)
        m_raw = pf_head.pair_raw_mhc_emb(g_aa_ids).float()  # (U, G, d_pair)
        inv_sd = 1.0 / math.sqrt(float(p_raw.size(-1)))
        # Pool raw peptide & groove interaction through contact_logit_head linear weights
        w_c = pf_head.contact_logit_head.weight.float().squeeze(0)  # (d_pair,)
        p_w = p_raw * w_c.view(1, 1, -1) * inv_sd  # (P, L, d_pair)
        pos_f = torch.arange(max_p, device=dev, dtype=torch.float32).unsqueeze(0)
        valid = (pos_f < p_lens_t.float().unsqueeze(1)).float().unsqueeze(-1)
        p_mean = (p_w * valid).sum(dim=1) / p_lens_t.float().clamp_min(1.0).unsqueeze(-1)
        m_mean = m_raw.mean(dim=1)  # (U, d_pair)
        return torch.matmul(p_mean, m_mean.transpose(0, 1))
    return None
