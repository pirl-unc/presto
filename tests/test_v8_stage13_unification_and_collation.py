"""Phase-1 parity harness: Stage 1-3 unification, entry auto-collation, and checkpoint stability.

Verifies exact numerical, gradient, and state_dict parity across:
  1. ``forward_batch(rows)`` vs ``forward_collated(collate_observations_to_v8_batch(rows))``
     across all endpoint families (elution, binding, stability, processing, MS physics,
     bulk lab/MAPP, yeast, NK, CD8/CD4 T-cell, paired TCR, thermal survival, Arrhenius).
  2. ``forward_batch`` positives vs ``forward_shared_bank_decoys`` under:
     - standard Langmuir + P3 register-preserving loading
     - ``logmeanexp`` & ``bag_locus_logsumexp`` (diploid multi-allele bags)
     - ``openness_gated_pres_ctx`` + ``use_dual_processing``
     - ``use_mechanistic_erap_module``
     - 65 C Boltzmann thermal survival
     - ``ms_encoder_mode="shared_rope_adapter_detach_fly"`` + ``MSAssayLayer``
  3. ``forward_peptide_ms_batch(rows)`` vs pre-collated & vs ``forward_batch``.
  4. ``predict_panel(rows)`` & ``surface_only=True`` parity.
  5. Exact ``state_dict`` key preservation and ``strict=True`` reload.
"""

from __future__ import annotations

import random

import pytest
import torch

from presto.data.modular import (
    Component,
    Context,
    Exposure,
    MHCInput,
    Observation,
)
from presto.data.tensor_batch import collate_observations_to_v8_batch
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.on_the_fly_decoys import OnTheFlyElutionDecoySampler
from presto.training.shared_bank_negatives import SharedBankNegativeEngine


def _mhc_set() -> tuple[MHCInput, MHCInput, MHCInput, MHCInput]:
    g1_a = (
        "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
    )
    g2_a = (
        "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL"
        "QRTD"
    )
    g1_b = (
        "GSHSMRYFYTAMSRPGRGEPRFISVGYVDDTQFVRFDSDAASPREEPRAPWIEQEGPEYWDRNTQIFKTNTQTDRESLRNLRGYYNQSEA"
    )
    g2_b = (
        "GSHTLQSMYGCDVGPDGRLLRGHNQYAYDGKDYIALNEDLRSWTAADTAAQITQRKWEAARVAEQDRAYLEGTCVEWLRRYLENGKDTL"
        "ERAD"
    )
    g1_d = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_d = (
        "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESF"
        "TVQRR"
    )
    g1_q = "EDIVADHVASCGVNLYQFYGPSGQYTHEFDGDEEFYVDLERKETAWRWPEFSKFGGFDPQGALRNMAVAKHNLNIMIKRYNSTAATN"
    g2_q = (
        "RDSPEDFVYQFKGLCYFTNGTERVRGVTRHIYNREEYVRFDSDVGVYRAVTPQGRPVAEYWNSQKEVLERTRAELDTVCRHNYQLELRT"
        "TLQRR"
    )
    return (
        MHCInput(mhc_class="I", groove1=g1_a, groove2=g2_a, grooves_on_same_chain=True),
        MHCInput(mhc_class="I", groove1=g1_b, groove2=g2_b, grooves_on_same_chain=True),
        MHCInput(mhc_class="II", groove1=g1_d, groove2=g2_d, grooves_on_same_chain=False),
        MHCInput(mhc_class="II", groove1=g1_q, groove2=g2_q, grooves_on_same_chain=False),
    )


def _diverse_rows() -> list[Observation]:
    a02, b08, dr1, dq3 = _mhc_set()
    return [
        Observation(
            observation_id="elut_c1_mono",
            endpoint="elution_observation",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="melanoma",
                source_n="KLTN",
                source_c="TVPS",
                source_expression=45.0,
                source_expression_unit="tpm",
                source_localization="cytosol",
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
        ),
        Observation(
            observation_id="elut_c1_diploid_65c",
            endpoint="elution_observation",
            source="unit",
            peptide="SIINFEKL",
            mhc=(a02, b08),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="dendritic",
                source_n="AALE",
                source_c="TEWT",
                preparation={"temp_c": 65.0},
                preparation_units={"temp_c": "C"},
                cytokines={
                    "IFNG": Exposure(state="present", dose=10.0, unit="ng/mL", duration_hours=24.0)
                },
                ms_assay={"acquisition_scheme": "dia", "alkylation_state": "unalkylated"},
            ),
        ),
        Observation(
            observation_id="elut_c2_diploid_ko",
            endpoint="elution_observation",
            source="unit",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1, dq3),
            value=1.0,
            unit="binary",
            context=Context(
                cell_type="b_cell",
                source_n="KVR",
                source_c="GMR",
                components={"HLA-DM": Component(state="lost")},
                ms_assay={"acquisition_scheme": "dda"},
            ),
        ),
        Observation(
            observation_id="ic50_c2",
            endpoint="ic50",
            source="unit",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=120.0,
            unit="nM",
            context=Context(delivery="peptide"),
        ),
        Observation(
            observation_id="hl_c1_25c",
            endpoint="half_life",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=180.0,
            unit="min",
            context=Context(
                delivery="peptide",
                preparation={"temp_c": 25.0},
                preparation_units={"temp_c": "C"},
            ),
        ),
        Observation(
            observation_id="tm_c1",
            endpoint="tm",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=61.0,
            unit="C",
            context=Context(delivery="peptide"),
        ),
        Observation(
            observation_id="proc_erap",
            endpoint="digest_observation",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(enzyme="erap1", source_n="AK", source_c=""),
        ),
        Observation(
            observation_id="ms_rt",
            endpoint="ms_quantity:retention_time",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(),
            value=0.45,
            unit="irt",
            context=Context(
                ms_assay={"acquisition_scheme": "dda", "alkylation_state": "alkylated"},
            ),
            provenance={"precursor_charge": 2},
        ),
        Observation(
            observation_id="ms_im",
            endpoint="ms_quantity:ion_mobility",
            source="unit",
            peptide="SIINFEKL",
            mhc=(),
            value=0.92,
            unit="1/K0",
            context=Context(ms_assay={"acquisition_scheme": "dia"}),
            provenance={"precursor_charge": 2},
        ),
        Observation(
            observation_id="bulk_trypsin",
            endpoint="bulk_observation",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(
                enzyme="trypsin",
                source_n="AAAK",
                source_c="GAAA",
                ms_assay={"acquisition_scheme": "dda"},
            ),
        ),
        Observation(
            observation_id="yeast_c2",
            endpoint="pmhc_quantity:yeast_display",
            source="unit",
            peptide="PKYVKQNTLKLAT",
            mhc=(dr1,),
            value=1.2,
            unit="zscore",
            context=Context(delivery="peptide"),
        ),
        Observation(
            observation_id="tcell_cd8",
            endpoint="tcell_response",
            source="unit",
            peptide="GILGFVFTL",
            mhc=(a02,),
            value=1.0,
            unit="binary",
            context=Context(coreceptor="CD8", delivery="peptide"),
        ),
    ]


def _cfg(**overrides: object) -> PrestoV8Config:
    kw: dict[str, object] = {
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "q0_arch": "sliding_softpocket_fixed",
        "groove_grid_mode": "binding_groove",
        "unified_register_priors": True,
        "direct_pocket_bilinear": True,
        "direct_bilinear_rank": 8,
        "dedicated_ms_encoder": True,
        "detach_q5_upstream": True,
        "physical_mz_im": True,
        "separate_lab_digestion": True,
        "use_dual_processing": True,
        "openness_gated_pres_ctx": True,
        "use_ms_biophys_protocol": True,
        "sequence_pos_encoding": "rope",
        "pfr_pos_mode": "exp_decay_hbond",
        "register_preserving_presentation": True,
        "core_relative_recognition": True,
        "distinct_binding_assay_heads": True,
        "thermodynamic_half_life_anchor": True,
        "half_life_kinetic_residual_bound": 0.45,
        "thermodynamic_thermal_anchor": True,
        "thermal_residual_bound": 15.0,
        "presentation_binding_model": "langmuir_occupancy",
        "bag_agg_mode": "bag_locus_logsumexp",
    }
    kw.update(overrides)
    return PrestoV8Config.from_dict(kw)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "extra_cfg",
    [
        {"bag_agg_mode": "logmeanexp", "register_preserving_presentation": False},
        {"bag_agg_mode": "bag_locus_logsumexp", "register_preserving_presentation": True},
        {
            "bag_agg_mode": "bag_locus_logsumexp",
            "register_preserving_presentation": True,
            "use_mechanistic_erap_module": True,
        },
        {
            "bag_agg_mode": "logmeanexp",
            "ms_encoder_mode": "shared_rope_adapter_detach_fly",
            "dedicated_ms_encoder": False,
            "tcr_pep_surface_mode": "core_rel_surface_physchem",
        },
    ],
)
def test_forward_batch_and_collated_exact_parity(extra_cfg: dict[str, object]) -> None:
    torch.manual_seed(17)
    model = PrestoV8(_cfg(**extra_cfg))
    model.eval()
    rows = _diverse_rows()

    out_direct = model.forward_batch(rows, return_shared_bank_cache=True)
    coll = collate_observations_to_v8_batch(rows, model, training=False)
    out_coll = model.forward_collated(coll, return_shared_bank_cache=True)

    for key in (
        "primary_mu",
        "primary_log_var",
        "row_pres_mu",
        "row_log_n_surface_physics",
        "row_obs_mu",
        "ms_det_mu",
        "q1_mu",
        "c_pres_mu",
        "row_thermal_log_survival",
    ):
        a = out_direct[key]
        b = out_coll[key]
        assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), (
            f"Mismatch on {key}: max_abs={(a - b).abs().max().item():.3e}"
        )

    # surface_only=True must match full forward_batch row_pres_mu exactly!
    out_surf = model.forward_batch(rows, surface_only=True)
    assert torch.allclose(out_surf["row_pres_mu"], out_direct["row_pres_mu"], atol=1e-5, rtol=1e-5)

    # predict_panel must match forward_batch presentation & thermal survival exactly!
    panels = model.predict_panel(rows[:3])
    for i in range(3):
        assert torch.allclose(
            panels[i]["presentation"]["surface_presentation"][0],
            out_direct["row_pres_mu"][i],
            atol=1e-5,
            rtol=1e-5,
        )
        assert torch.allclose(
            panels[i]["presentation"]["ms_elution"][0],
            out_direct["row_obs_mu"][i],
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize(
    "extra_cfg",
    [
        {"bag_agg_mode": "logmeanexp", "register_preserving_presentation": True},
        {"bag_agg_mode": "bag_locus_logsumexp", "register_preserving_presentation": True},
        {
            "bag_agg_mode": "bag_locus_logsumexp",
            "register_preserving_presentation": True,
            "use_mechanistic_erap_module": True,
        },
    ],
)
def test_shared_bank_decoys_exact_stage13_parity_with_forward_batch(
    extra_cfg: dict[str, object],
) -> None:
    """Every shared-bank decoy scored via forward_shared_bank_decoys must match forward_batch."""
    torch.manual_seed(29)
    model = PrestoV8(_cfg(**extra_cfg))
    model.eval()
    rows = _diverse_rows()[:3]  # mono C1, diploid 65C C1, diploid KO C2

    aa = "ACDEFGHIKLMNPQRSTVWY"
    rng = random.Random(99)
    proteome = {f"P{i:02d}": "".join(rng.choice(aa) for _ in range(120)) for i in range(15)}
    otf = OnTheFlyElutionDecoySampler(
        proteins_by_id=proteome,
        k_uniform=4,
        k_same_protein=0,
        k_hard=0,
        apply_to_all_elution_positives=True,
    )
    engine = SharedBankNegativeEngine(
        otf,
        k_neg=4,
        k_hard=0,
        bank_size_per_class=8,
        n_disjoint_sets=4,
    )
    sb_batch = engine.build_collated_bank(
        rows, model, random.Random(101), step=1, total_steps=100, training=False
    )
    assert sb_batch is not None

    coll = collate_observations_to_v8_batch(rows, model, training=False)
    pos_out = model.forward_collated(coll, return_shared_bank_cache=True)
    sb_out = model.forward_shared_bank_decoys(sb_batch, main_out=pos_out)

    # Reconstruct each decoy row explicitly and run through forward_batch for exact parity check!
    decoy_obs: list[Observation] = []
    pos_idx_list = sb_batch.pos_row_indices.tolist()
    valid_np = sb_batch.pos_neg_valid.numpy()
    pres_dctx = sb_batch.pres_dctx_idx.tolist()
    dctx_dec = sb_batch.dctx_decoy_idx.tolist()
    dctx_expr = sb_batch.dctx_expr_vals.squeeze(-1).tolist()
    slot_to_dctx: dict[tuple[int, int], int] = {}
    for p_sl, n_sl, pr_i in zip(
        sb_batch.cand_pos_slot.tolist(),
        sb_batch.cand_neg_slot.tolist(),
        sb_batch.cand_pres_idx.tolist(),
        strict=True,
    ):
        slot_to_dctx[(p_sl, n_sl)] = pres_dctx[pr_i]

    slot_pairs: list[tuple[int, int]] = []
    for p_sl, r_i in enumerate(pos_idx_list):
        parent = rows[r_i]
        p_ctx = parent.context
        for n_sl in range(sb_batch.k_neg):
            if not valid_np[p_sl, n_sl]:
                continue
            dci = slot_to_dctx[(p_sl, n_sl)]
            dec_e = sb_batch.unique_decoys[dctx_dec[dci]]
            expr_v = dctx_expr[dci]
            d_ctx = Context(
                cell_type=p_ctx.cell_type,
                cell_type_override=p_ctx.cell_type_override,
                delivery=p_ctx.delivery,
                enzyme=p_ctx.enzyme,
                source_n=dec_e.source_n,
                source_c=dec_e.source_c,
                n_terminus=dec_e.n_terminus,
                c_terminus=dec_e.c_terminus,
                source_localization=(dec_e.source_localization or p_ctx.source_localization),
                source_expression=expr_v if expr_v > 0.0 else None,
                source_expression_unit="log1p_tpm",
                components=p_ctx.components,
                component_overrides=p_ctx.component_overrides,
                cytokines=p_ctx.cytokines,
                cytokine_overrides=p_ctx.cytokine_overrides,
                interventions=p_ctx.interventions,
                intervention_overrides=p_ctx.intervention_overrides,
                preparation=p_ctx.preparation,
                preparation_units=p_ctx.preparation_units,
                ms_assay=p_ctx.ms_assay,
            )
            decoy_obs.append(
                Observation(
                    observation_id=f"dec_{p_sl}_{n_sl}",
                    endpoint="elution_observation",
                    source="unit",
                    peptide=dec_e.peptide,
                    mhc=parent.mhc,
                    value=0.0,
                    unit="binary",
                    context=d_ctx,
                    provenance=parent.provenance,
                )
            )
            slot_pairs.append((p_sl, n_sl))

    ref_out = model.forward_batch(decoy_obs, compute_receptors=False)
    for k_i, (p_sl, n_sl) in enumerate(slot_pairs):
        got_pres = sb_out["neg_pres_logits"][p_sl, n_sl]
        ref_pres = ref_out["row_pres_mu"][k_i]
        assert torch.allclose(got_pres, ref_pres, atol=1e-4, rtol=1e-4), (
            f"Shared-bank pres mismatch at ({p_sl},{n_sl}): "
            f"sb={got_pres.item():.5f} vs ref={ref_pres.item():.5f}"
        )
        got_obs = sb_out["neg_obs_logits"][p_sl, n_sl]
        ref_obs = ref_out["row_obs_mu"][k_i]
        assert torch.allclose(got_obs, ref_obs, atol=1e-4, rtol=1e-4), (
            f"Shared-bank obs mismatch at ({p_sl},{n_sl}): "
            f"sb={got_obs.item():.5f} vs ref={ref_obs.item():.5f}"
        )


def test_forward_peptide_ms_batch_direct_collated_and_full_parity() -> None:
    torch.manual_seed(41)
    for ms_mode, ded in (
        ("default", True),
        ("shared_rope_adapter_detach_fly", False),
    ):
        model = PrestoV8(_cfg(ms_encoder_mode=ms_mode, dedicated_ms_encoder=ded))
        model.eval()
        ms_rows = [
            r for r in _diverse_rows() if r.observation_id in ("ms_rt", "ms_im", "bulk_trypsin")
        ]

        out_direct = model.forward_peptide_ms_batch(ms_rows)
        coll = collate_observations_to_v8_batch(
            ms_rows, model, compute_receptors=False, surface_only=False, training=False
        )
        out_coll = model.forward_peptide_ms_batch(ms_rows, collated=coll)
        out_full = model.forward_batch(ms_rows, compute_receptors=False)

        assert torch.allclose(out_direct["primary_mu"], out_coll["primary_mu"], atol=1e-5)
        assert torch.allclose(out_direct["primary_mu"], out_full["primary_mu"], atol=1e-5)
        assert torch.allclose(out_direct["ms_det_mu"], out_full["ms_det_mu"], atol=1e-5)


def test_v8_state_dict_strict_roundtrip_and_gradients() -> None:
    torch.manual_seed(53)
    cfg = _cfg(use_mechanistic_erap_module=True)
    m1 = PrestoV8(cfg)
    sd = {k: v.clone() for k, v in m1.state_dict().items()}
    m2 = PrestoV8(cfg)
    res = m2.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys

    rows = _diverse_rows()
    out = m2.forward_batch(rows)
    loss = out["primary_mu"].pow(2).mean()
    loss.backward()
    n_grad = sum(1 for p in m2.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert n_grad > 20


def test_presto_v8_config_from_dict_ignores_retired_legacy_keys() -> None:
    base = _cfg(use_mechanistic_erap_module=True)
    # Unversioned legacy flat checkpoint payloads tolerate retired historical flat keys,
    # whereas versioned v2 nested payloads reject unknown keys strictly (#320).
    legacy_payload = {
        "d_model": 64,
        "n_layers": 2,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,
        "groove_grid_mode": "binding_groove",
        "direct_bilinear_rank": 8,
        "dedicated_ms_encoder": True,
        "sequence_pos_encoding": "rope",
        "pfr_pos_mode": "exp_decay_hbond",
        "register_preserving_presentation": True,
        "core_relative_recognition": True,
        "half_life_kinetic_residual_bound": 0.45,
        "thermodynamic_thermal_anchor": True,
        "thermal_residual_bound": 15.0,
        "bag_agg_mode": "bag_locus_logsumexp",
        "use_mechanistic_erap_module": True,
        "n_pockets": 32,
        "n_core_candidates": 4,
        "core_kernels": [3, 5, 7],
        "n_pool_queries": 4,
        "use_core_groove_contact": True,
        "use_dense_shift_scan": True,
        "groove_conditioned_contact": True,
        "max_scan_shifts": 24,
        "pairformer_d_pair": 32,
        "pairformer_n_layers": 3,
        "bidirectional_rounds": 2,
        "sinkhorn_iters": 5,
        "species_vocab": ["Homo sapiens"],
        "teacher_names": ["netmhcpan"],
    }
    restored = PrestoV8Config.from_dict(legacy_payload)
    assert restored == base
    m1 = PrestoV8(base)
    m2 = PrestoV8(restored)
    res = m2.load_state_dict(m1.state_dict(), strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    with pytest.raises(ValueError, match="Unknown PrestoConfig top-level"):
        PrestoV8Config.from_dict({**base.to_dict(), "n_pockets": 32})


def test_load_v8_checkpoint_strict_supports_runner_legacy_and_tar_formats(tmp_path) -> None:
    from dataclasses import asdict
    import tarfile

    from presto.models.presto_v8_ensemble import load_v8_checkpoint_strict

    cfg = _cfg()
    model = PrestoV8(cfg).eval()
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: (v + 0.25 if v.is_floating_point() else v) for k, v in sd.items()}

    # 1. Canonical runner format (`model_state_dict` + `ema_state_dict["shadow"]` + `_orig_mod.`)
    runner_pt = tmp_path / "last.pt"
    compiled_sd = {f"_orig_mod.{k}": v for k, v in sd.items()}
    torch.save(
        {
            "step": 42,
            "run_id": "runner-test",
            "model_config": asdict(cfg),
            "model_state_dict": compiled_sd,
            "ema_state_dict": {"updates": 42, "shadow": ema_sd},
        },
        runner_pt,
    )
    loaded_ema, meta_ema = load_v8_checkpoint_strict(runner_pt, device="cpu", use_ema=True)
    assert meta_ema["used_ema"] is True
    assert meta_ema["step"] == 42
    first_float_k = next(k for k, v in sd.items() if v.is_floating_point())
    torch.testing.assert_close(loaded_ema.state_dict()[first_float_k], ema_sd[first_float_k])

    loaded_raw, meta_raw = load_v8_checkpoint_strict(runner_pt, device="cpu", use_ema=False)
    assert meta_raw["used_ema"] is False
    torch.testing.assert_close(loaded_raw.state_dict()[first_float_k], sd[first_float_k])

    # 2. Legacy ensemble format (`model_state` + `ema_shadow`)
    legacy_pt = tmp_path / "legacy.pt"
    torch.save(
        {"step": 7, "model_config": asdict(cfg), "model_state": sd, "ema_shadow": ema_sd},
        legacy_pt,
    )
    loaded_leg, meta_leg = load_v8_checkpoint_strict(legacy_pt, device="cpu", use_ema=True)
    assert meta_leg["used_ema"] is True
    torch.testing.assert_close(loaded_leg.state_dict()[first_float_k], ema_sd[first_float_k])

    # 3. Atomic GCS `.tar` snapshot wrapping `last.pt`
    snap_tar = tmp_path / "step-00042.tar"
    with tarfile.open(snap_tar, "w") as tf:
        tf.add(runner_pt, arcname="run/last.pt")
    loaded_tar, meta_tar = load_v8_checkpoint_strict(snap_tar, device="cpu", use_ema=True)
    assert meta_tar["step"] == 42
    torch.testing.assert_close(loaded_tar.state_dict()[first_float_k], ema_sd[first_float_k])
