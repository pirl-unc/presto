"""Biophysical invariant, allotype-sequence, and gradient tests for MechanisticERAPModule (#280)."""

from __future__ import annotations

import torch

from presto.data.biological_context import extract_sample_biology
from presto.data.biology_sequences import (
    ERAP1_HAPLOTYPE_MUTATIONS,
    extract_erap1_polymorphic_residues,
    offline_context_signature,
    resolve_enzyme_sequences,
    resolve_erap1_haplotype_sequence,
)
from presto.data.modular import Component, Context, ContextAssertion, MHCInput, Observation
from presto.models.erap_kinetics import MechanisticERAPModule, resolve_erap_state
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import train_step_v8

_MHC_C1 = MHCInput(
    mhc_class="I",
    groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSE",
    groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETL",
    species1="Homo sapiens",
    species2="Homo sapiens",
)
_MHC_C1_MOUSE = MHCInput(
    mhc_class="I",
    groove1="GPHSLRYFVTAVSRPGLGEPRYMEVGYVDDTEFVRFDSDAENPRYEPRARWMEQEGPEYWERETQKAKGNEQSFRVDLRTLLGYYNQSK",
    groove2="GSHTIQVISGCEVGSDGRLLRGYQQYAYDGCDYIALNEDLKTWTAADMAALITKHKWEQAGEAERLRAYLEGTCVEWLRRYLKNGNATL",
    species1="Mus musculus",
    species2="Mus musculus",
)
_MHC_C2 = MHCInput(
    mhc_class="II",
    groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
    groove2="GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
    species1="Homo sapiens",
    species2="Homo sapiens",
)


def test_erap1_allotype_sequences_hap1_to_hap10_and_context_extraction() -> None:
    """All 10 Ombrello/Stamatakis ERAP1 haplotypes resolve to distinct 948-aa protein sequences."""
    seqs: dict[str, str] = {}
    sigs: set[tuple[object, ...]] = set()
    poly_strings: set[str] = set()
    for hap in sorted(ERAP1_HAPLOTYPE_MUTATIONS):
        seq = resolve_erap1_haplotype_sequence(hap)
        assert seq is not None and len(seq) == 948
        seqs[hap] = seq
        poly_strings.add(extract_erap1_polymorphic_residues(seq))
        chunks = resolve_enzyme_sequences(hap)
        assert len(chunks) == 2 and "".join(chunks) == seq
        sigs.add(offline_context_signature(enzyme=hap))

    assert len(set(seqs.values())) == 10
    assert len(poly_strings) == 10
    assert len(sigs) == 10
    # Verify canonical Hap2 vs hypofunctional Hap10 exact 9-site signatures
    assert extract_erap1_polymorphic_residues(seqs["erap1_hap2"]) == "ERIGMKDRQ"
    assert extract_erap1_polymorphic_residues(seqs["erap1_hap10"]) == "EPIGVRNQE"

    # Extract haplotype and nanomolar enzyme concentration directly from Stamatakis sample metadata
    bio = extract_sample_biology(
        {
            "dataset_id": "stamatakis_2021_erap1_allotypes",
            "sample_key": (
                "proc:stamatakis_2021_erap1_allotypes:"
                "stamatakis2021_high_300nm_erap1_hap10:cell_free_erap_digest"
            ),
            "active_machinery": "ERAP1",
            "processing_pathway": "cell_free_erap_digest",
            "endpoint": "erap_endpoint_fraction",
        }
    )
    assert bio.enzyme == "erap1_hap10"
    assert abs(bio.preparation["concentration_uM"] - 0.3) < 1e-6


def test_xpro_stop_gate_and_molecular_ruler_biophysics() -> None:
    """X-Pro halts trimming (~10,000x), protects P2-Pro, & ERAP1 trims >9-mers faster."""
    torch.manual_seed(0)
    mod = MechanisticERAPModule(max_precursor_ext=8, d_aa=16, d_hidden=32)

    # 1. Mature P2=Pro vs P2=Ala (HLA-B*51:01 protection motif)
    r_pro = Observation(
        observation_id="p2_pro",
        source="test",
        endpoint="elution_observation",
        peptide="APGDEFGHI",
        mhc=(_MHC_C1,),
        context=Context(source_n="KLMN", delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_ala = Observation(
        observation_id="p2_ala",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGHI",
        mhc=(_MHC_C1,),
        context=Context(source_n="KLMN", delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    # 2. Upstream X-Pro roadblock in N-flank ("LP" -> step k=2 has P2='P') vs clean flank ("LA")
    r_up_pro = Observation(
        observation_id="up_pro",
        source="test",
        endpoint="digest_observation",
        peptide="AAGDEFGHI",
        mhc=(),
        context=Context(source_n="LP", enzyme="erap1"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_up_ala = Observation(
        observation_id="up_ala",
        source="test",
        endpoint="digest_observation",
        peptide="AAGDEFGHI",
        mhc=(),
        context=Context(source_n="LA", enzyme="erap1"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    # 3. Length ruler: 8-mer vs 13-mer with same flanking/terminal composition
    r_short8 = Observation(
        observation_id="len8",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGL",
        mhc=(_MHC_C1,),
        context=Context(delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_long13 = Observation(
        observation_id="len13",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGAAAFGL",
        mhc=(_MHC_C1,),
        context=Context(delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )

    with torch.no_grad():
        rk = mod.compute_row_kinetics(
            [r_pro, r_ala, r_up_pro, r_up_ala, r_short8, r_long13],
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
    # Mature P2=Pro suppressed by >1,000x for both ERAP1 and ERAP2
    assert float(rk["lam_erap1"][0, 0]) < 1e-3 * float(rk["lam_erap1"][1, 0])
    assert float(rk["lam_erap2"][0, 0]) < 1e-3 * float(rk["lam_erap2"][1, 0])
    # Upstream X-Pro blocks sequential precursor generation dramatically
    assert float(rk["epitope_generation"][2]) < 1e-2 * float(rk["epitope_generation"][3])
    # ERAP1 molecular ruler trims 13-mer strictly faster than 8-mer (unlike ERAMER!)
    assert float(rk["lam_erap1"][5, 0]) > 2.0 * float(rk["lam_erap1"][4, 0])


def test_mhc_capture_race_class2_invariance_and_mouse_erap2_null() -> None:
    """Tighter MHC-I boosts survival; Class II/exog get exact 0.0; mouse lacks ERAP2."""
    torch.manual_seed(1)
    mod = MechanisticERAPModule(max_precursor_ext=8, d_aa=16, d_hidden=32)

    r_human_c1 = Observation(
        observation_id="h_c1",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGHI",
        mhc=(_MHC_C1,),
        context=Context(source_n="KLMN", delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_mouse_c1 = Observation(
        observation_id="m_c1",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGHI",
        mhc=(_MHC_C1_MOUSE,),
        context=Context(source_n="KLMN", delivery="endogenous", species={"apc": "Mus musculus"}),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_human_c2 = Observation(
        observation_id="h_c2",
        source="test",
        endpoint="elution_observation",
        peptide="PKYVKQNTLKLAT",
        mhc=(_MHC_C2,),
        context=Context(source_n="KLMN", delivery="endogenous"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_exog_c1 = Observation(
        observation_id="exog_c1",
        source="test",
        endpoint="elution_observation",
        peptide="AAGDEFGHI",
        mhc=(_MHC_C1,),
        context=Context(source_n="KLMN", delivery="peptide"),
        value=1.0,
        unit="binary",
        qualifier="=",
    )

    assert resolve_erap_state(r_human_c1).erap2_mode == 1
    assert resolve_erap_state(r_mouse_c1).erap2_mode == 0

    rows = [r_human_c1, r_mouse_c1, r_human_c2, r_exog_c1]
    with torch.no_grad():
        rk = mod.compute_row_kinetics(rows, device=torch.device("cpu"), dtype=torch.float32)

        # Affinity monotonicity: strong binder (log10 Kd=0.5) survives better than weak (3.5)
        sc_pair = mod.score_candidates(
            rk,
            cand_row_t=torch.tensor([0, 0], dtype=torch.long),
            c_kd=torch.tensor([0.5, 3.5], dtype=torch.float32),
            kd_center=torch.tensor(2.5, dtype=torch.float32),
            c_endog=torch.tensor([1.0, 1.0], dtype=torch.float32),
            c_open_gate=torch.tensor([0.0, 0.0], dtype=torch.float32),
        )
        assert float(sc_pair["overtrimming_survival"][0]) > float(
            sc_pair["overtrimming_survival"][1]
        )

        # Strict Class-II (open_gate=1.0) and exogenous (c_endog=0.0) invariance -> exact 0.0 delta!
        sc_all = mod.score_candidates(
            rk,
            cand_row_t=torch.tensor([0, 1, 2, 3], dtype=torch.long),
            c_kd=torch.tensor([1.5, 1.5, 1.5, 1.5], dtype=torch.float32),
            kd_center=torch.tensor(2.5, dtype=torch.float32),
            c_endog=torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32),
            c_open_gate=torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
        )
        assert float(sc_all["delta_pres"][0]) != 0.0
        assert float(sc_all["delta_pres"][2]) == 0.0  # MHC-II exact 0.0
        assert float(sc_all["delta_pres"][3]) == 0.0  # Exogenous peptide exact 0.0

        # Analytical KO deltas: human has non-zero ERAP2 KO delta, mouse/Class II/exog exact 0.0
        panel_ro = mod.compute_panel_readouts(
            rk,
            best_cand_kd=torch.tensor([1.5, 1.5, 1.5, 1.5], dtype=torch.float32),
            kd_center=torch.tensor(2.5, dtype=torch.float32),
            best_open_gate=torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32),
            row_endog=torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float32),
        )
        assert abs(float(panel_ro["erap1_ko_presentation_delta"][0])) > 1e-4
        assert abs(float(panel_ro["erap2_ko_presentation_delta"][0])) > 1e-4
        assert float(panel_ro["erap2_ko_presentation_delta"][1]) == 0.0  # Mouse lacks ERAP2
        assert float(panel_ro["erap1_ko_presentation_delta"][2]) == 0.0  # MHC-II unaffected
        assert float(panel_ro["erap2_ko_presentation_delta"][2]) == 0.0  # MHC-II unaffected
        assert float(panel_ro["erap1_ko_presentation_delta"][3]) == 0.0  # Exogenous unaffected


def test_presto_v8_mechanistic_erap_panel_outputs_and_gradients() -> None:
    """PrestoV8 wires MechanisticERAPModule cleanly, exposes all pathway panels, and backprops."""
    torch.manual_seed(7)
    cfg_base = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="resample",
        use_dual_processing=True,
        openness_gated_pres_ctx=True,
        use_mechanistic_erap_module=False,
    )
    m_base = PrestoV8(cfg_base)
    assert m_base.erap_kinetics is None

    cfg_erap = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="resample",
        use_dual_processing=True,
        openness_gated_pres_ctx=True,
        use_mechanistic_erap_module=True,
    )
    m_erap = PrestoV8(cfg_erap)
    assert m_erap.erap_kinetics is not None

    batch = [
        # Endogenous Class I positive & decoy
        Observation(
            observation_id="el_pos",
            source="shapiro_2025_hap1",
            endpoint="elution_observation",
            peptide="AAGDEFGHI",
            mhc=(_MHC_C1,),
            context=Context(source_n="KLMN", delivery="endogenous"),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="el_neg",
            source="shapiro_2025_hap1",
            endpoint="elution_observation",
            peptide="GGGGGGGGG",
            mhc=(_MHC_C1,),
            context=Context(source_n="KLMN", delivery="endogenous"),
            value=0.0,
            unit="binary",
            qualifier="=",
        ),
        # Cellular ERAP1 KO & ERAP2 OE
        Observation(
            observation_id="el_e1ko",
            source="a375_2025_erap1_ko_inh",
            endpoint="elution_observation",
            peptide="APGDEFGHI",
            mhc=(_MHC_C1,),
            context=Context(
                source_n="KLMN",
                delivery="endogenous",
                interventions={"knockout:ERAP1": ContextAssertion("present")},
            ),
            value=0.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="el_e2oe",
            source="sanz_bravo_2018b_erap2_oe",
            endpoint="elution_observation",
            peptide="RAGDEFGHI",
            mhc=(_MHC_C1,),
            context=Context(
                source_n="RKLM",
                delivery="endogenous",
                interventions={"transfection:ERAP2": ContextAssertion("present")},
                components={"ERAP2": Component("intact")},
            ),
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        # Cell-free ERAP1 allotype Hap2 vs Hap10 + ERAP2 + IRAP digests
        Observation(
            observation_id="dig_hap2",
            source="stamatakis_2021_erap1_allotypes",
            endpoint="digest_observation",
            peptide="AAAYYVGYLQ",
            mhc=(),
            context=Context(
                source_n="G",
                enzyme="erap1_hap2",
                preparation={"concentration_uM": 0.3},
                preparation_units={"concentration_uM": "uM"},
            ),
            provenance={"cut_boundary": "n_term"},
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="dig_hap10",
            source="stamatakis_2021_erap1_allotypes",
            endpoint="digest_observation",
            peptide="AAAYYVGYLQ",
            mhc=(),
            context=Context(
                source_n="G",
                enzyme="erap1_hap10",
                preparation={"concentration_uM": 0.1},
                preparation_units={"concentration_uM": "uM"},
            ),
            provenance={"cut_boundary": "n_term"},
            value=0.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="dig_erap2",
            source="stamatakis_2020_erap1_erap2_irap",
            endpoint="digest_observation",
            peptide="AAAYYVGYLQ",
            mhc=(),
            context=Context(source_n="R", enzyme="erap2"),
            provenance={"cut_boundary": "n_term"},
            value=1.0,
            unit="binary",
            qualifier="=",
        ),
        Observation(
            observation_id="dig_irap",
            source="stamatakis_2020_erap1_erap2_irap",
            endpoint="digest_observation",
            peptide="AAAYYVGYLQ",
            mhc=(),
            context=Context(source_n="K", enzyme="irap"),
            provenance={"cut_boundary": "n_term"},
            value=0.0,
            unit="binary",
            qualifier="=",
        ),
    ]

    # 1. Verify plain-English panel outputs on both base (IRAP + Class II cathepsins) and ERAP model
    m_base.eval()
    m_erap.eval()
    with torch.no_grad():
        p_base = m_base.predict_panel(batch[:1])[0]["processing"]
        for expected_k in (
            "proteasome_20s",
            "immunoproteasome_20s",
            "erap1_trimming",
            "erap2_trimming",
            "irap_trimming",
            "cathepsin_s_cleavage",
            "cathepsin_l_cleavage",
            "cathepsin_b_cleavage",
            "cathepsin_d_cleavage",
            "legumain_cleavage",
        ):
            assert expected_k in p_base
        assert "erap1_trimming_rate" not in p_base

        p_erap = m_erap.predict_panel(batch[:1])[0]["processing"]
        for expected_k in (
            "erap1_trimming_rate",
            "erap2_trimming_rate",
            "erap1_epitope_generation",
            "erap2_epitope_generation",
            "erap_epitope_generation",
            "erap_overtrimming_survival",
            "erap1_ko_presentation_delta",
            "erap2_ko_presentation_delta",
        ):
            assert expected_k in p_erap
            assert torch.isfinite(p_erap[expected_k])
        assert not any("flux" in k for k in p_erap)

    # 2. Live train_step_v8 proves strictly positive finite gradients into every ERAP submodule!
    m_erap.train()
    opt = torch.optim.AdamW(m_erap.parameters(), lr=1e-3)
    met = train_step_v8(m_erap, opt, batch, enzyme_contrast_weight=0.10)
    assert met["loss_total"] > 0.0 and torch.isfinite(torch.tensor(met["loss_total"]))
    ek = m_erap.erap_kinetics
    for sub_name, mod_or_param in (
        ("erap1_step_net", ek.erap1_step_net),
        ("erap2_step_net", ek.erap2_step_net),
        ("irap_step_net", ek.irap_step_net),
        ("poly_site_proj", ek.poly_site_proj),
        ("erap1_length_curve", ek.erap1_length_curve),
        ("erap2_length_curve", ek.erap2_length_curve),
        ("mhc_capture_slope_raw", ek.mhc_capture_slope_raw),
        ("pres_scale_raw", ek.pres_scale_raw),
    ):
        if isinstance(mod_or_param, torch.nn.Parameter):
            gn = float(mod_or_param.grad.norm().item()) if mod_or_param.grad is not None else 0.0
        else:
            gn = sum(
                float(p.grad.norm().item()) for p in mod_or_param.parameters() if p.grad is not None
            )
        assert gn > 0.0, f"Zero gradient into erap_kinetics.{sub_name}"

    from presto.training.train_v8 import v8_stage_grad_norms

    stage_gn = v8_stage_grad_norms(m_erap)
    assert stage_gn["grad_processing"] > 0.0


def test_evaluate_v8_apc_contrast_suite_p2_pro_vs_ala_split() -> None:
    """evaluate_v8_apc_contrast_suite reports P2-Pro vs P2-Ala AUROC & gap on ERAP1 KD pairs."""
    from presto.data.quantitative_processing_ingestion import QUANT_CONTRAST_KEY
    from presto.training.train_v8 import evaluate_v8_apc_contrast_suite

    torch.manual_seed(11)
    cfg = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="resample",
        use_dual_processing=True,
        openness_gated_pres_ctx=True,
        use_mechanistic_erap_module=True,
    )
    model = PrestoV8(cfg)
    rows: list[Observation] = []
    # 6 P2-Pro peptides (ERAP1-protected -> drop in ERAP1 KD) and 6 P2-Ala peptides (spared -> gain)
    pro_peps = ["LPYDEFGHI", "IPFDEFGHV", "VPKDEFGHL", "FPNDEFGHI", "APQDEFGHV", "YPRDEFGHL"]
    ala_peps = ["LAYDEFGHI", "IAFDEFGHV", "VAKDEFGHL", "FANDEFGHI", "AAQDEFGHV", "YARDEFGHL"]
    for idx, pep in enumerate(pro_peps):
        rows.append(
            Observation(
                observation_id=f"pro_{idx}",
                source="chen_2020_b51_erap1_kd",
                endpoint="elution_observation",
                peptide=pep,
                mhc=(_MHC_C1,),
                context=Context(
                    source_n="KLMN",
                    delivery="endogenous",
                    components={"ERAP1": Component(state="reduced")},
                ),
                value=1.0,
                unit="binary",
                qualifier="=",
                provenance={
                    QUANT_CONTRAST_KEY: {
                        "dataset_id": "chen_2020_b51_erap1_kd",
                        "perturbation_target": "ERAP1",
                        "perturbation_mode": "knockdown",
                        "target_log2_fc": -1.2,
                        "fc_censor_status": "exact",
                        "calibration_mode": "dia_lfq_relative",
                        "weight": 1.0,
                        "control_components": {"ERAP1": {"state": "intact"}},
                    }
                },
            )
        )
    for idx, pep in enumerate(ala_peps):
        rows.append(
            Observation(
                observation_id=f"ala_{idx}",
                source="chen_2020_b51_erap1_kd",
                endpoint="elution_observation",
                peptide=pep,
                mhc=(_MHC_C1,),
                context=Context(
                    source_n="KLMN",
                    delivery="endogenous",
                    components={"ERAP1": Component(state="reduced")},
                ),
                value=1.0,
                unit="binary",
                qualifier="=",
                provenance={
                    QUANT_CONTRAST_KEY: {
                        "dataset_id": "chen_2020_b51_erap1_kd",
                        "perturbation_target": "ERAP1",
                        "perturbation_mode": "knockdown",
                        "target_log2_fc": 0.4,
                        "fc_censor_status": "exact",
                        "calibration_mode": "dia_lfq_relative",
                        "weight": 1.0,
                        "control_components": {"ERAP1": {"state": "intact"}},
                    }
                },
            )
        )

    res = evaluate_v8_apc_contrast_suite(model, rows, max_rows=100, batch_size=32)
    assert res["n_pairs"] == 12
    assert res["frac_nonzero_pred_delta"] == 1.0
    assert res["n_p2_pro"] == 6
    assert res["n_p2_ala"] == 6
    assert 0.0 <= float(res["p2_pro_vs_ala_auroc"]) <= 1.0
    assert abs(float(res["p2_ala_minus_pro_tgt_gap_exact"]) - 1.6) < 1e-4
    # Even at initialization, X-Pro suppression (1e-4) means P2-Pro has near-zero mature
    # destruction in WT while P2-Ala suffers mature ERAP1 destruction -> spared more under KD!
    assert float(res["p2_ala_minus_pro_pred_gap"]) > 0.0
    assert float(res["p2_pro_vs_ala_auroc"]) > 0.8
    ds_res = res["by_dataset"]["chen_2020_b51_erap1_kd"]
    assert ds_res["p2_pro_vs_ala_auroc"] == res["p2_pro_vs_ala_auroc"]


def test_wide_flank_conv_reaches_distal_12aa_flanks_and_backprops() -> None:
    """wide_flank_conv=True sees N-10 / C+10 flank mutations invisible to default ±3 aa conv."""
    torch.manual_seed(17)
    cfg_narrow = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="resample",
        wide_flank_conv=False,
    )
    cfg_wide = PrestoV8Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        q0_arch="sliding_softpocket_fixed",
        groove_grid_mode="resample",
        wide_flank_conv=True,
    )
    m_narrow = PrestoV8(cfg_narrow).eval()
    m_wide = PrestoV8(cfg_wide).eval()

    # Mutate ONLY distal flank positions (N-10 and C+10), keeping ±7 aa around junctions identical!
    r_a = Observation(
        observation_id="wf_a",
        source="test",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(_MHC_C1,),
        context=Context(
            source_n="WWWWWAAAAAAA",  # N-12..N-8 = W, N-7..N-1 = A
            source_c="AAAAAAAWWWWW",  # C+1..C+7 = A, C+8..C+12 = W
            delivery="endogenous",
        ),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    r_b = Observation(
        observation_id="wf_b",
        source="test",
        endpoint="elution_observation",
        peptide="SIINFEKL",
        mhc=(_MHC_C1,),
        context=Context(
            source_n="DDDDDAAAAAAA",  # N-12..N-8 mutated W -> D
            source_c="AAAAAAADDDDD",  # C+8..C+12 mutated W -> D
            delivery="endogenous",
        ),
        value=1.0,
        unit="binary",
        qualifier="=",
    )
    with torch.no_grad():
        out_n = m_narrow.forward_batch([r_a, r_b], compute_receptors=False)
        out_w = m_wide.forward_batch([r_a, r_b], compute_receptors=False)
        diff_n = float((out_n["q1_mu"][0] - out_n["q1_mu"][1]).abs().item())
        diff_w = float((out_w["q1_mu"][0] - out_w["q1_mu"][1]).abs().item())
        assert diff_n < 1e-6, f"Narrow ±3 aa conv should be blind at N-10/C+10, got {diff_n}"
        assert diff_w > 1e-4, f"Wide ±13 aa conv must respond to N-10/C+10 flanks, got {diff_w}"

    # Verify gradients reach dilated_block and fuse cleanly during training
    m_wide.train()
    opt = torch.optim.AdamW(m_wide.parameters(), lr=1e-3)
    met = train_step_v8(m_wide, opt, [r_a, r_b])
    assert torch.isfinite(torch.tensor(met["loss_total"]))
    dil_block = getattr(m_wide.flank_conv, "dilated_block", None)
    assert isinstance(dil_block, torch.nn.Module)
    g_dil = sum(float(p.grad.norm().item()) for p in dil_block.parameters() if p.grad is not None)
    assert g_dil > 0.0
