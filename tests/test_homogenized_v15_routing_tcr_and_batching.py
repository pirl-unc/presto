"""Tests for homogenized assay routing, biological context, single-chain TCR, and v15 batching."""

from __future__ import annotations

import pytest
import torch

from presto.data.assay_routing import (
    is_endolysosomal_enzyme,
    is_endolysosomal_observation,
    resolve_assay_route,
)
from presto.data.biological_context import (
    canonicalize_cell_type,
    extract_sample_biology,
    infer_processing_enzyme,
)
from presto.data.modular import AssayMethod, Context, MHCInput, Observation
from presto.data.modular import QuantitativeDomain
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import compute_v8_tcr_infonce_loss

_G1 = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
_G2 = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
_MHC1 = MHCInput(groove1=_G1, groove2=_G2, mhc_class="I", species1="human", species2="human")


def _tiny_v8() -> PrestoV8:
    return PrestoV8(
        PrestoV8Config(
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            q0_arch="sliding_softpocket_fixed",
            groove_grid_mode="resample",
            use_dual_processing=True,
            dedicated_ms_encoder=True,
        )
    )


def test_declarative_assay_routing_separates_non_ms_rpld_and_whole_cell() -> None:
    # 1a. Non-MS cell-free fluorescence polarization capture -> MS-free exogenous pmhc_quantity
    dec_fp = resolve_assay_route(
        "antigen_processing",
        "mhc_capture_intensity",
        raw_unit="mP",
        assay_detector="fluorescence_polarization_competition",
        processing_pathway="cell_free_chaperone",
        has_mhc=True,
        value=5.2,
    )
    assert dec_fp.canonical_endpoint == "pmhc_quantity:cell_free_capture"
    assert dec_fp.includes_ms_flyability is False
    assert dec_fp.includes_processing is False
    assert dec_fp.delivery_override == "peptide"

    # 1b. TAPBPR kinetic dissociation time-courses (mcshan_morozov_2021_tapbpr) -> quarantined
    dec_tp_tc = resolve_assay_route(
        "antigen_processing",
        "mhc_capture_intensity",
        raw_unit="mP",
        assay_detector="fluorescence_polarization_competition",
        processing_pathway="tapbpr_bound_intermediate",
        has_mhc=True,
        value=5.2,
    )
    assert dec_tp_tc.canonical_endpoint is None
    assert dec_tp_tc.quarantine_reason == "deferred_kinetic_timecourse"

    # 2. Whole-cell LC-MS capture (e.g. chicken / HLA-G IP-MS) -> endogenous binary elution
    dec_wc = resolve_assay_route(
        "antigen_processing",
        "mhc_capture_detection",
        raw_unit="peaks_minus10lgp",
        assay_detector="lc_ms_ms",
        processing_pathway="endogenous_whole_cell",
        has_mhc=True,
        value=42.5,
    )
    assert dec_wc.canonical_endpoint == "elution_observation"
    assert dec_wc.includes_ms_flyability is True
    assert dec_wc.includes_processing is True
    assert dec_wc.delivery_override == "endogenous"
    assert dec_wc.binarize_positive is True

    # 3. Cell-free RPLD refolding + LC-MS: WT & verified mutant pass as exogenous delivery="peptide"
    dec_wt = resolve_assay_route(
        "binding_and_stability",
        "mhc_capture_intensity",
        raw_unit="peak_area",
        assay_detector="lc_ms_ms",
        processing_pathway="purified_mhc_binding",
        perturbation_mode="none",
        perturbation_target="Mylu-B*67:01_MQQPW_insertion",
        is_mhc_mutant=False,
        has_mhc=True,
        value=1.2e6,
    )
    assert dec_wt.canonical_endpoint == "elution_observation"
    assert dec_wt.delivery_override == "peptide"
    assert dec_wt.includes_processing is False
    assert dec_wt.includes_ms_flyability is True

    dec_mut_ok = resolve_assay_route(
        "binding_and_stability",
        "mhc_capture_detection",
        raw_unit="percent",
        assay_detector="lc_ms_ms",
        processing_pathway="purified_mhc_binding",
        perturbation_mode="allotype_variant",
        perturbation_target="SLA-1*04:01_R156A",
        is_mhc_mutant=True,
        has_mhc=True,
        value=88.0,
    )
    assert dec_mut_ok.canonical_endpoint == "elution_observation"
    assert dec_mut_ok.delivery_override == "peptide"

    # 4. Unmutated MHC deletion construct (#221) & zero-intensity RPLD -> cleanly quarantined
    dec_del = resolve_assay_route(
        "binding_and_stability",
        "mhc_capture_intensity",
        raw_unit="peak_area",
        assay_detector="lc_ms_ms",
        processing_pathway="purified_mhc_binding",
        perturbation_mode="loss_of_function",
        perturbation_target="Mylu-B*67:01_MQQPW_insertion",
        is_mhc_mutant=False,
        has_mhc=True,
        value=5e5,
    )
    assert dec_del.canonical_endpoint is None
    assert dec_del.quarantine_reason == "unmutated_mhc_deletion_construct"

    dec_zero = resolve_assay_route(
        "binding_and_stability",
        "mhc_capture_intensity",
        raw_unit="peak_area",
        assay_detector="lc_ms_ms",
        processing_pathway="purified_mhc_binding",
        has_mhc=True,
        value=0.0,
    )
    assert dec_zero.canonical_endpoint is None
    assert dec_zero.quarantine_reason == "rpld_zero_intensity"

    # 5. Allele-only tapasin_dependence_score & ordinal stabilization -> cleanly quarantined
    dec_tpn = resolve_assay_route("antigen_processing", "tapasin_dependence_score", has_mhc=True)
    assert dec_tpn.canonical_endpoint is None
    assert dec_tpn.quarantine_reason == "allele_level_no_peptide"

    dec_ord = resolve_assay_route(
        "binding_and_stability", "mhc_surface_stabilization", has_mhc=True
    )
    assert dec_ord.canonical_endpoint is None
    assert dec_ord.quarantine_reason == "deferred_cell_free_capture_or_ordinal"

    # 6. Semicolon-separated heterodimer NK gene tokens normalize to valid domain names
    dec_nk = resolve_assay_route(
        "nk_receptor_binding",
        "nkg2_cd94_binding",
        receptor_gene="KLRC1;KLRD1",
        has_mhc=True,
    )
    assert dec_nk.canonical_endpoint == "pmhc_quantity:nk_klrc1_klrd1"


def test_non_ms_cell_free_capture_has_zero_ms_and_processing_gradient() -> None:
    model = _tiny_v8()
    row = Observation(
        observation_id="tapbpr_fp_1",
        source="mcshan_morozov_2021_tapbpr",
        endpoint="pmhc_quantity:cell_free_capture",
        peptide="GILGFVFTL",
        mhc=(_MHC1,),
        value=5.2,
        unit="mP",
        context=Context(delivery="peptide"),
        quantity_contract=QuantitativeDomain(
            quantity="cell_free_capture",
            unit="mP",
            transform="identity",
            normalization="sample_relative",
            reference="mcshan_morozov_2021_tapbpr",
        ),
    )
    row.validate()
    out = model.forward_batch([row], compute_receptors=False)
    out["primary_mu"].sum().backward()
    assert model.ms_backbone is not None
    ms_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.ms_backbone.parameters()
        if p.grad is not None
    )
    proc_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.cytosolic_flank_projector.parameters()
        if p.grad is not None
    )
    assert model.sliding_register_binding_head is not None
    bind_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.sliding_register_binding_head.parameters()
        if p.grad is not None
    )
    assert ms_grad == 0.0
    assert proc_grad == 0.0
    assert bind_grad > 0.0


def test_biological_context_cell_type_and_enzyme_centralization() -> None:
    assert canonicalize_cell_type(cell_line_name="JY") == "ebv_lcl"
    assert canonicalize_cell_type(cell_line_name="HeLa") == "carcinoma"
    assert canonicalize_cell_type(cell_line_name="A375") == "melanoma"
    assert canonicalize_cell_type(cell_line_name="T2") == "t2_tap_deficient"
    assert canonicalize_cell_type(source_tissue="blood_immune") == "pbmc_leukocyte"
    assert canonicalize_cell_type(source_tissue="brain_cns") == "glioma_neural_tumor"
    assert infer_processing_enzyme(active_toks=["CTSV"]) == "ctsv"
    assert is_endolysosomal_enzyme("ctsv") is True
    assert is_endolysosomal_enzyme("erap1") is False

    bio = extract_sample_biology(
        {
            "cell_line_name": "C1R",
            "active_machinery": "CTSB",
            "delivery_mode": "exogenous_peptide",
            "ph": 5.5,
            "incubation_time_min": 30.0,
        }
    )
    assert bio.cell_type == "ebv_lcl"
    assert bio.enzyme == "ctsb"
    assert bio.delivery == "peptide"
    assert bio.preparation["ph"] == pytest.approx(5.5)


def test_endolysosomal_protease_routes_strictly_to_endolysosomal_branch() -> None:
    model = _tiny_v8()
    assert model.endolysosomal_flank_projector is not None

    # 1. Endolysosomal cathepsin B cleavage -> >0 grad in endolysosomal projector, 0 in cytosolic
    endo_row = Observation(
        observation_id="merops_ctsb_1",
        source="merops_2022_endolysosomal_proteases",
        endpoint="digest_observation",
        peptide="GILGFVFTL",
        value=1.0,
        unit="binary",
        context=Context(enzyme="ctsb", source_n="AAAAA", source_c="KKKKK"),
    )
    assert is_endolysosomal_observation(endo_row) is True
    model.zero_grad(set_to_none=True)
    out_e = model.forward_batch([endo_row], compute_receptors=False)
    out_e["primary_mu"].sum().backward()
    grad_endo = sum(
        float(p.grad.abs().sum().item())
        for p in model.endolysosomal_flank_projector.parameters()
        if p.grad is not None
    )
    grad_cyto = sum(
        float(p.grad.abs().sum().item())
        for p in model.cytosolic_flank_projector.parameters()
        if p.grad is not None
    )
    assert grad_endo > 0.0
    assert grad_cyto == 0.0

    # 2. Cytosolic ERAP1 cleavage -> >0 grad in cytosolic projector, 0 in endolysosomal
    cyto_row = Observation(
        observation_id="erap1_1",
        source="stamatakis_2020",
        endpoint="digest_observation",
        peptide="GILGFVFTL",
        value=1.0,
        unit="binary",
        context=Context(enzyme="erap1", source_n="AAAAA", source_c="KKKKK"),
    )
    assert is_endolysosomal_observation(cyto_row) is False
    model.zero_grad(set_to_none=True)
    out_c = model.forward_batch([cyto_row], compute_receptors=False)
    out_c["primary_mu"].sum().backward()
    grad_endo_2 = sum(
        float(p.grad.abs().sum().item())
        for p in model.endolysosomal_flank_projector.parameters()
        if p.grad is not None
    )
    grad_cyto_2 = sum(
        float(p.grad.abs().sum().item())
        for p in model.cytosolic_flank_projector.parameters()
        if p.grad is not None
    )
    assert grad_cyto_2 > 0.0
    assert grad_endo_2 == 0.0


def test_single_chain_tcr_validation_and_stratified_infonce() -> None:
    model = _tiny_v8()
    rows = [
        # Two paired (alpha + beta) rows
        Observation(
            observation_id="tcr_pair_1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GILGFVFTL",
            mhc=(_MHC1,),
            tcr_a="CAVGGSQGNLIF",
            tcr_b="CASSIRSSYEQYF",
            value=1.0,
            unit="binary",
            context=Context(delivery="preformed_pmhc", coreceptor="CD8"),
        ),
        Observation(
            observation_id="tcr_pair_2",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="NLVPMVATV",
            mhc=(_MHC1,),
            tcr_a="CAASDTGRRALTF",
            tcr_b="CASSLAPGATNEKLFF",
            value=1.0,
            unit="binary",
            context=Context(delivery="preformed_pmhc", coreceptor="CD8"),
        ),
        # Two beta-only single-chain rows (must validate & enter stratified InfoNCE!)
        Observation(
            observation_id="tcr_beta_1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="GLCTLVAML",
            mhc=(_MHC1,),
            tcr_a="",
            tcr_b="CSARVGVGNTIYF",
            value=1.0,
            unit="binary",
            context=Context(delivery="preformed_pmhc", coreceptor="CD8"),
        ),
        Observation(
            observation_id="tcr_beta_2",
            source="vdjdb",
            endpoint="tcr_response",
            peptide="ELAGIGILTV",
            mhc=(_MHC1,),
            tcr_a="",
            tcr_b="CASSLGGTEAFF",
            value=1.0,
            unit="binary",
            context=Context(delivery="peptide", coreceptor="CD8"),
        ),
        # One alpha-only single-chain row (must validate cleanly)
        Observation(
            observation_id="tcr_alpha_1",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="YLQPRTFLL",
            mhc=(_MHC1,),
            tcr_a="CAVNFGNEKLTF",
            tcr_b="",
            value=1.0,
            unit="binary",
            context=Context(delivery="preformed_pmhc", coreceptor="CD8"),
        ),
    ]
    for r in rows:
        r.validate()

    # Forward + stratified InfoNCE backward
    model.zero_grad(set_to_none=True)
    loss, met = compute_v8_tcr_infonce_loss(model, rows)
    assert loss is not None and torch.isfinite(loss)
    assert met["tcr_infonce_single_chain_pairs"] == 3.0
    loss.backward()
    tcr_grad = sum(
        float(p.grad.abs().sum().item()) for p in model.tcr_attn.parameters() if p.grad is not None
    )
    assert tcr_grad > 0.0

    # Pure single-chain beta-only batch with shared beta chain -> cleanly masked, still finite
    beta_only_shared = [
        rows[2],
        rows[3],
        Observation(
            observation_id="tcr_beta_dup_chain",
            source="vdjdb",
            endpoint="tcr_binding",
            peptide="FMYSDFHFI",
            mhc=(_MHC1,),
            tcr_a="",
            tcr_b="CSARVGVGNTIYF",  # shares beta with rows[2]
            value=1.0,
            unit="binary",
            context=Context(delivery="preformed_pmhc", coreceptor="CD8"),
        ),
    ]
    loss_b, met_b = compute_v8_tcr_infonce_loss(model, beta_only_shared)
    assert loss_b is not None and torch.isfinite(loss_b)
    assert met_b["tcr_infonce_single_chain_pairs"] == 3.0


def test_runner_allocator_dedup_indirect_streams_and_bulk_floor() -> None:
    from presto.data.batch_recipe import BatchRecipe
    from presto.scripts.runplz_presto_v6 import (
        RunnerBatchAllocationConfig,
        RunnerBatchAllocator,
        summarize_batch_input_output_coverage,
    )

    recipe = BatchRecipe.default_multipass_recipe(
        protected_core_famo=True,
        include_untyped_elution_ms=True,
        include_wave10=True,
        include_wave11=True,
    )
    pool_sizes = {
        "class1_elution_ms": 200_000,
        "class2_elution_ms": 150_000,
        "untyped_elution_ms": 50_000,
        "class1_quantitative_affinity": 40_000,
        "class2_quantitative_affinity": 35_000,
        "peptide_mhc_stability": 10_000,
        "class1_tcell_response": 10_000,
        "class2_tcell_response": 10_000,
        "antigen_processing_cleavage": 25_000,
        "bulk_proteomics_digests": 30_000,
        "yeast_display_binding": 80_000,
        "nk_receptor_binding": 20_000,
        "quantitative_ms_abundance": 50_000,
        "ms_retention_time": 40_000,
        "ms_ion_mobility": 40_000,
    }
    alloc = RunnerBatchAllocator(
        recipe,
        pool_sizes,
        RunnerBatchAllocationConfig(
            batch_size=512,
            total_steps=100,
            use_multipass_recipe=True,
            protected_core_famo=True,
            use_wave10_shards=True,
            use_wave11_shards=True,
            balanced_wave11_phys=True,
            qabund_w10_rows=50_000,
            w11_run_count=100,
            w11_phys_all_rows=80_000,
            suppress_raw_yeast=True,
            suppress_raw_nk=True,
            suppress_raw_qms=True,
        ),
    )
    step1 = alloc.step_allocation(1)
    assert step1.counts["yeast_display_binding"] == 0
    assert step1.counts["nk_receptor_binding"] == 0
    assert step1.counts["quantitative_ms_abundance"] == 0
    assert step1.sub_counts["w11_runs"] == 0
    assert step1.counts["bulk_proteomics_digests"] >= 16
    assert step1.counts["ms_retention_time"] >= 32
    assert step1.counts["ms_ion_mobility"] >= 32

    cov = summarize_batch_input_output_coverage(
        [
            Observation(
                observation_id="cov1",
                source="ds1",
                endpoint="elution_observation",
                peptide="GILGFVFTL",
                mhc=(_MHC1,),
                value=1.0,
                unit="binary",
                context=Context(
                    delivery="endogenous",
                    cell_type="ebv_lcl",
                    source_n="AAAAA",
                    source_c="KKKKK",
                    ms_assay={"acquisition_scheme": "dda"},
                ),
                provenance={"precursor_charge": 2},
            )
        ]
    )
    assert cov["input_coverage"]["cell_type"] == 1
    assert cov["input_coverage"]["precursor_charge"] == 1
    assert cov["input_coverage"]["ms_assay"] == 1
    assert cov["endpoint_counts"]["elution_observation"] == 1

    # Verify indirect MS and assay batch telemetry counts match actual dataclass field names
    from presto.data.indirect_assay_pairs import IndirectAssayBatch, IndirectAssayGroupBatch
    from presto.data.ms_intensity_pairs import IndirectMSIntensityBatch, WithinSampleGroupBatch

    ims_b = IndirectMSIntensityBatch(
        within_sample_groups=(WithinSampleGroupBatch(1, "log10_intensity", ()),)
    )
    ias_b = IndirectAssayBatch(
        processing_groups=(IndirectAssayGroupBatch("processing", 1, "log10", ()),),
        yeast_groups=(IndirectAssayGroupBatch("yeast", 2, "zscore", ()),),
        nk_groups=(IndirectAssayGroupBatch("nk", 3, "zscore", ()),),
    )
    cov_ind = summarize_batch_input_output_coverage(
        [], indirect_ms_batch=ims_b, indirect_assay_batch=ias_b
    )
    assert cov_ind["indirect_batches"]["ms_within_sample_groups"] == 1
    assert cov_ind["indirect_batches"]["assay_processing_groups"] == 1
    assert cov_ind["indirect_batches"]["assay_yeast_groups"] == 1
    assert cov_ind["indirect_batches"]["assay_nk_groups"] == 1


def test_run_id_auto_hashes_all_hparams_and_ignores_runtime_knobs() -> None:
    """Every non-default model/loss/data flag changes run_id; infra knobs do not."""
    from presto.scripts.runplz_presto_v6 import (
        _run_presto_v6_defaults,
        build_run_id_extra_config,
        resolve_run_identity,
    )

    defaults = _run_presto_v6_defaults()
    shard_dirs = {"corpus": "/out/c", "wave11": "/out/w11", "is_unified": True}
    arch_dims = {"d_model": 128, "n_layers": 2, "n_heads": 4, "d_ff": 256}

    def _rid(**overrides: object) -> str:
        params = dict(defaults)
        params.update(overrides)
        extra = build_run_id_extra_config(
            params, v8_q0_arch="sliding_softpocket_fixed", shard_dirs=shard_dirs, defaults=defaults
        )
        return resolve_run_identity("arm", "M_5.3M", arch_dims, 42, extra_config=extra)

    base = _rid()
    # Runtime / infra knobs MUST NOT alter run_id
    assert (
        _rid(eval_every_steps=100, use_torch_compile=True, sync_volume=False, use_fp16_amp=False)
        == base
    )
    # Previously omitted active hparams MUST produce distinct run_ids
    for flag, val in (
        ("direct_pocket_bilinear", True),
        ("indirect_ms_offset_tobit_weight", 0.25),
        ("indirect_yeast_rank_weight", 0.15),
        ("boost_cls2_ba", True),
        ("coreceptor_swap_weight", 0.20),
        ("max_reference_year", 2023),
        ("fast_peptide_ms_weight", 0.50),
    ):
        assert _rid(**{flag: val}) != base, f"Flag {flag} failed to affect run_id!"


def test_biologist_friendly_properties_and_output_aliases() -> None:
    model = _tiny_v8()
    assert model.binding_architecture == "sliding_softpocket_fixed"
    assert model.sliding_register_binding_head is model.q0_sliding_head
    assert model.cytosolic_flank_projector is model.proc_proj
    assert model.endolysosomal_flank_projector is model.proc_proj_endo
    assert model.cellular_state_encoder is model.ctx_encoder
    assert model.mhc_receptor_rim_encoder is model.q5_rim_encoder

    row = Observation(
        observation_id="alias_1",
        source="ds1",
        endpoint="elution_observation",
        peptide="GILGFVFTL",
        mhc=(_MHC1,),
        value=1.0,
        unit="binary",
        context=Context(delivery="endogenous", cell_type="ebv_lcl"),
    )
    out = model.forward_batch([row], compute_receptors=False)
    assert out["cytosolic_processing_state"] is out["z_proc_ctx"]
    assert out["endolysosomal_processing_state"] is not None
    assert out["cellular_state"] is out["z_ctx"]
    assert out["ms_flyability_score"] is out["ms_det_mu"]
    assert out["surface_presentation_state"] is out["z_pres_c"]


def test_single_vs_batched_binding_stability_exact_parity() -> None:
    """Single-row _predict_binding_or_stability must match batched path to <1e-6 on all heads."""
    model = _tiny_v8()
    model.eval()
    rows = [
        Observation(
            observation_id="p_ic50",
            source="iedb",
            endpoint="ic50",
            peptide="GILGFVFTL",
            mhc=(_MHC1,),
            value=10.0,
            unit="nM",
            assay_method=AssayMethod(
                preparation="purified", mechanism="competitive", detector="radioactivity"
            ),
        ),
        Observation(
            observation_id="p_hl",
            source="netmhcstabpan",
            endpoint="half_life",
            peptide="NLVPMVATV",
            mhc=(_MHC1,),
            value=240.0,
            unit="min",
        ),
        Observation(
            observation_id="p_td50",
            source="jappe",
            endpoint="td50",
            peptide="GLCTLVAML",
            mhc=(_MHC1,),
            value=62.5,
            unit="C",
        ),
        Observation(
            observation_id="p_tm",
            source="jappe",
            endpoint="tm",
            peptide="ELAGIGILTV",
            mhc=(_MHC1,),
            value=58.0,
            unit="C",
        ),
        Observation(
            observation_id="p_koff",
            source="spr",
            endpoint="koff",
            peptide="LLWNGPMAV",
            mhc=(_MHC1,),
            value=1e-4,
            unit="1/s",
        ),
        Observation(
            observation_id="p_kon",
            source="spr",
            endpoint="kon",
            peptide="YLQPRTFLL",
            mhc=(_MHC1,),
            value=1e4,
            unit="1/Ms",
        ),
    ]
    with torch.inference_mode():
        d_m = int(model.config.d_model)
        z_bind_b = torch.randn(len(rows), d_m)
        z_bind_m = torch.randn(len(rows), d_m)
        eps = [r.endpoint for r in rows]
        ams = [r.assay_method for r in rows]
        ctxs = [r.context for r in rows]
        mu_b, lv_b = model._predict_binding_or_stability_batch(
            eps, z_bind_b, z_bind_m, assay_methods=ams, contexts=ctxs
        )
        for i, row in enumerate(rows):
            mu_s, lv_s = model._predict_binding_or_stability(
                row.endpoint,
                z_bind_b[i],
                z_bind_m[i],
                assay_method=row.assay_method,
                context=row.context,
                override_head=None,
            )
            assert torch.allclose(mu_s, mu_b[i], atol=1e-6), f"mu mismatch on {row.endpoint}"
            assert torch.allclose(lv_s, lv_b[i], atol=1e-6), f"lv mismatch on {row.endpoint}"

        # Also verify explicit override_head parity
        mu_ov_b, lv_ov_b = model._predict_binding_or_stability_batch(
            eps[:1],
            z_bind_b[:1],
            z_bind_m[:1],
            assay_methods=ams[:1],
            contexts=ctxs[:1],
            override_heads=["ic50_fluor"],
        )
        mu_ov_s, lv_ov_s = model._predict_binding_or_stability(
            eps[0],
            z_bind_b[0],
            z_bind_m[0],
            assay_method=ams[0],
            context=ctxs[0],
            override_head="ic50_fluor",
        )
        assert torch.allclose(mu_ov_s, mu_ov_b[0], atol=1e-6)
        assert torch.allclose(lv_ov_s, lv_ov_b[0], atol=1e-6)


def test_centralized_biological_context_ms_assay_and_rank_gauss() -> None:
    """Perturbation mapping, 10-axis MS assay extraction, cell types, and Rank-Gauss are unified."""
    import numpy as np

    from presto.data.biological_context import (
        extract_ms_assay_from_row,
        map_perturbation_to_context,
    )
    from presto.data.ms_intensity_pairs import compute_within_sample_rank_gauss
    from presto.models.presto_v8 import _normalize_cell_type

    # Perturbation mapping lives in biological_context (gene alias + overexpression + cytokine)
    mapped_ko = map_perturbation_to_context("erap1;b2m", "knockout", "erap1_ko")
    assert mapped_ko is not None
    intervs, cyts, comps, ctrl_i, _, _ = mapped_ko
    assert "knockout:ERAP1" in intervs and ctrl_i["knockout:ERAP1"] == "absent"
    assert "knockout:B2M" in intervs and ctrl_i["knockout:B2M"] == "absent"
    assert not cyts and not comps

    mapped_oe = map_perturbation_to_context("erap2", "overexpression", "pf_erap2")
    assert mapped_oe is not None
    intervs_oe, _, comps_oe, _, _, ctrl_comp = mapped_oe
    assert "transfection:ERAP2" in intervs_oe
    assert comps_oe["ERAP2"].state == "intact"
    assert ctrl_comp == {"ERAP2": "lost"}

    mapped_cyt = map_perturbation_to_context("IFNG", "cytokine", "ifng_24h")
    assert mapped_cyt is not None
    _, cyts_c, comps_c, _, ctrl_c, _ = mapped_cyt
    assert not comps_c and "IFNG" in cyts_c and ctrl_c["IFNG"] == "absent"

    # 10-axis MS assay extractor supports flat Hitlist columns and nested dicts
    ms_flat = extract_ms_assay_from_row(
        {
            "ms_acquisition_scheme": "dia",
            "ms_analyzer_family": "orbitrap_high_res",
            "ms_fragmentation_mode": "hcd",
        }
    )
    assert ms_flat is not None
    assert ms_flat["acquisition_scheme"] == "dia"
    assert ms_flat["fragmentation_mode"] == "hcd"

    # Model cell-type normalization delegates cleanly to biological_context
    assert _normalize_cell_type("EBV-LCL") == "ebv_lcl"
    assert _normalize_cell_type("SK-MEL-5") == "melanoma"
    assert _normalize_cell_type("macrophage") == "macrophage_monocyte"

    # Unified Rank-Gauss handles signed (allow_nonpositive=True) vs positive-only values
    sids = np.array([1, 1, 1, 1, 1], dtype=np.int64)
    signed = np.array([-2.5, -0.1, 0.0, 1.5, 3.2], dtype=np.float64)
    rg_signed = compute_within_sample_rank_gauss(
        sids, signed, min_group_size=4, allow_nonpositive=True
    )
    assert np.all(np.isfinite(rg_signed))
    assert list(np.argsort(rg_signed)) == [0, 1, 2, 3, 4]
    rg_pos = compute_within_sample_rank_gauss(
        sids, signed, min_group_size=2, allow_nonpositive=False
    )
    assert np.isnan(rg_pos[0]) and np.isnan(rg_pos[2]) and np.isfinite(rg_pos[4])
