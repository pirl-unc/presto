"""Regression tests for Hitlist v21 MS/DIA vocab parity, drift audit, per-pair DIA/DDA & eval."""

from __future__ import annotations

import pyarrow as pa
import pytest
import torch

from presto.data.arrow_pool import (
    audit_unmapped_hitlist_ms_assay_tokens,
    canonicalize_hitlist_ms_assay_value,
)
from presto.data.corpus_loader import extract_dia_vs_dda_pairs_from_contrasts
from presto.data.ms_intensity_pairs import infer_ms_paradigm
from presto.models.ms_assay import (
    MS_ASSAY_VOCAB,
    MSAssayLayer,
    canonicalize_ms_assay_context,
    infer_ms_acquisition_paradigm,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.v8_contrasts import compute_v8_dia_dda_contrast_loss
from presto.training.v8_step import train_step_v8


def _tiny_v8_cfg() -> PrestoV8Config:
    return PrestoV8Config.from_flat(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        d_ctx=16,
        dropout=0.0,
        pos_encoding="rope",
        pfr_pos_mode="exp_decay_hbond",
        bag_agg_mode="bag_locus_logsumexp",
        register_preserving=True,
        core_relative=True,
        direct_bilinear_rank=8,
        ms_encoder_mode="shared_rope_adapter_detach_fly",
    )


def test_v21_dia_and_ms_tokens_preserve_first_class_physics_without_silent_drops() -> None:
    """Every Hitlist v20/v21 DIA & MS protocol token must map cleanly with zero silent drops."""
    expected = [
        ("acquisition_scheme", "narrow_window_dia", "narrow_window_dia"),
        ("acquisition_scheme", "dia_pasef", "dia_pasef"),
        ("acquisition_scheme", "dia", "dia"),
        ("acquisition_scheme", "tomahaq", "targeted_ms3"),
        ("analyzer_family", "orbitrap_astral", "orbitrap_astral"),
        ("analyzer_family", "zenotof", "zenotof"),
        ("analyzer_family", "zenotof_7600", "zenotof"),
        ("analyzer_family", "orbitrap", "orbitrap_high_res"),
        ("fragmentation_mode", "excid", "excid"),
        ("search_mode", "direct_dia", "library_free_dia"),
        ("search_mode", "spectral_library", "spectral_library_dia"),
        ("id_evidence", "dia_direct_fragment", "msms_direct"),
        ("id_evidence", "dia_library_match", "msms_direct"),
        ("rescoring_method", "inspire", "dl_neural_rescore"),
        ("rescoring_method", "msbooster", "dl_neural_rescore"),
        ("rescoring_method", "tims2rescore", "dl_neural_rescore"),
        ("rescoring_method", "iprophet", "ml_percolator"),
        ("prep_protocol", "mild_acid_elution", "mild_acid_surface"),
        ("prep_protocol", "secreted_mhc_ip", "soluble_mhc"),
        ("prep_protocol", "low_input_micro_ip", "acid_elution_ip"),
        ("prep_protocol", "sequential_ip", "acid_elution_ip"),
        ("prep_protocol", "acid_elution_ip_brp_fractionated", "acid_elution_ip"),
    ]
    for axis, raw, want in expected:
        assert canonicalize_hitlist_ms_assay_value(axis, raw) == want
        assert canonicalize_ms_assay_context({axis: raw})[axis] == want

    # All DIA acquisition schemes & direct_dia search mode route to coarse paradigm "dia"
    for assay in (
        {"acquisition_scheme": "dia"},
        {"acquisition_scheme": "narrow_window_dia", "analyzer_family": "orbitrap_astral"},
        {"acquisition_scheme": "dia_pasef", "analyzer_family": "timstof"},
        {"search_mode": "direct_dia"},
    ):
        assert infer_ms_paradigm(assay) == "dia"
        assert infer_ms_acquisition_paradigm(ms_assay=assay) == "dia"

    assert infer_ms_paradigm({"acquisition_scheme": "dda_pasef"}) == "dda"
    assert infer_ms_paradigm({"acquisition_scheme": "tomahaq"}) == "targeted"
    assert infer_ms_paradigm({"acquisition_scheme": "srm"}) == "targeted"


def test_audit_unmapped_hitlist_ms_assay_tokens_fails_loudly_on_drift() -> None:
    clean_tbl = pa.table(
        {
            "ms_acquisition_scheme": ["narrow_window_dia", "dia_pasef", "mixed", "", "unknown"],
            "ms_analyzer_family": ["orbitrap_astral", "zenotof", "maldi", "orbitrap", ""],
            "ms_search_mode": ["direct_dia", "spectral_library", "database_search", "", "unknown"],
            "ms_rescoring_method": ["tims2rescore", "inspire", "msbooster", "iprophet", "none"],
            "ms_prep_protocol": [
                "mild_acid_elution",
                "secreted_mhc_ip",
                "low_input_micro_ip",
                "sequential_ip",
                "acid_elution_ip_brp_fractionated",
            ],
            "ms_fragmentation_mode": ["excid", "hcd", "ethcd", "cid", ""],
            "ms_id_evidence": ["dia_direct_fragment", "dia_library_match", "mbr_transfer", "", ""],
        }
    )
    assert audit_unmapped_hitlist_ms_assay_tokens(clean_tbl, raise_on_unmapped=True) == {}

    drifted_tbl = pa.table(
        {
            "ms_acquisition_scheme": ["narrow_window_dia", "brand_new_future_dia"],
            "ms_analyzer_family": ["orbitrap_astral", "quantum_tof_9000"],
        }
    )
    found = audit_unmapped_hitlist_ms_assay_tokens(drifted_tbl, raise_on_unmapped=False)
    assert found == {
        "ms_acquisition_scheme": {"brand_new_future_dia": 1},
        "ms_analyzer_family": {"quantum_tof_9000": 1},
    }
    with pytest.raises(ValueError, match="brand_new_future_dia"):
        audit_unmapped_hitlist_ms_assay_tokens(drifted_tbl, raise_on_unmapped=True)


def test_new_ms_vocab_keys_load_strict_from_legacy_checkpoints_with_zero_init() -> None:
    """Older checkpoints missing new DIA vocab keys must load strict=True with exact 0.0 fill."""
    torch.manual_seed(0)
    model = PrestoV8(_tiny_v8_cfg())
    legacy_sd = dict(model.state_dict())
    new_keys = [
        "output_types.ms_axis_emb.acquisition_scheme__narrow_window_dia",
        "output_types.ms_axis_emb.analyzer_family__orbitrap_astral",
        "output_types.ms_axis_emb.analyzer_family__zenotof",
        "output_types.ms_axis_emb.fragmentation_mode__excid",
    ]
    for k in new_keys:
        assert k in legacy_sd
        del legacy_sd[k]

    reloaded = PrestoV8(_tiny_v8_cfg())
    reloaded.load_state_dict(legacy_sd, strict=True)
    for k in new_keys:
        assert torch.all(reloaded.state_dict()[k] == 0.0)

    # MSAssayLayer standalone also zero-fills missing keys cleanly
    layer = MSAssayLayer(MS_ASSAY_VOCAB)
    lsd = {
        k: v
        for k, v in layer.state_dict().items()
        if "narrow_window_dia" not in k and "orbitrap_astral" not in k and "zenotof" not in k
    }
    layer2 = MSAssayLayer(MS_ASSAY_VOCAB)
    layer2.load_state_dict(lsd, strict=True)
    assert float(layer2.biases["acquisition_scheme"]["narrow_window_dia"].item()) == 0.0


def test_extract_dia_vs_dda_pairs_preserves_per_arm_ms_context_and_backward_compat() -> None:
    ctr = pa.table(
        {
            "comparison_type": ["dia_vs_dda"] * 4,
            "split": ["train"] * 4,
            "peptide": ["GILGFVFTL", "GILGFVFTL", "NLVPMVATV", "SIINFEKL"],
            "delta_value": [2.0, -1.0, 1.0, 0.5],
            "delta_unit": ["median_centered_log2_delta"] * 4,
            "ms_acquisition_scheme": ["narrow_window_dia", "dia", "narrow_window_dia", "dia"],
            "ms_analyzer_family": ["orbitrap_astral", "zenotof", "orbitrap_astral", "zenotof"],
            "ms_search_mode": ["direct_dia", "spectral_library", "direct_dia", "spectral_library"],
            "ms_prep_protocol": [
                "mild_acid_elution",
                "acid_elution_ip",
                "mild_acid_elution",
                "acid_elution_ip",
            ],
            "arm_b_ms_acquisition_scheme": ["dda", "dda", "dda", "dda"],
            "arm_b_ms_analyzer_family": ["orbitrap", "zenotof", "orbitrap", "zenotof"],
            "arm_b_ms_search_mode": [
                "database_search",
                "database_search",
                "database_search",
                "database_search",
            ],
        }
    )
    # Default include_ms_assay=False preserves legacy 2-tuple contract
    legacy = extract_dia_vs_dda_pairs_from_contrasts(ctr, split="train", include_ms_assay=False)
    assert len(legacy) == 3
    assert all(len(x) == 2 for x in legacy)

    # include_ms_assay=True keeps GILGFVFTL separate across Astral nDIA vs ZenoTOF DIA!
    rich = extract_dia_vs_dda_pairs_from_contrasts(ctr, split="train", include_ms_assay=True)
    assert len(rich) == 4
    by_key = {(p, dm["analyzer_family"]): (d, dm, am) for p, d, dm, am in rich}
    assert ("GILGFVFTL", "orbitrap_astral") in by_key
    assert ("GILGFVFTL", "zenotof") in by_key
    d_ast, dm_ast, am_ast = by_key[("GILGFVFTL", "orbitrap_astral")]
    assert dm_ast["acquisition_scheme"] == "narrow_window_dia"
    assert dm_ast["search_mode"] == "library_free_dia"
    assert dm_ast["prep_protocol"] == "mild_acid_surface"
    assert am_ast["acquisition_scheme"] == "dda"
    assert am_ast["analyzer_family"] == "orbitrap_high_res"
    assert am_ast["prep_protocol"] == "mild_acid_surface"
    assert d_ast == pytest.approx(2.0 * 0.3010299956639812)


def test_per_pair_dia_dda_contrast_loss_distinct_modalities_and_offset_cancel() -> None:
    torch.manual_seed(42)
    model = PrestoV8(_tiny_v8_cfg())
    model.train()

    astral_dia = {
        "acquisition_scheme": "narrow_window_dia",
        "analyzer_family": "orbitrap_astral",
        "search_mode": "library_free_dia",
    }
    astral_dda = {
        "acquisition_scheme": "dda",
        "analyzer_family": "orbitrap_high_res",
        "search_mode": "database_search",
    }
    zeno_dia = {
        "acquisition_scheme": "dia",
        "analyzer_family": "zenotof",
        "search_mode": "spectral_library_dia",
    }
    zeno_dda = {
        "acquisition_scheme": "dda",
        "analyzer_family": "zenotof",
        "search_mode": "database_search",
    }
    peps = ["GILGFVFTL", "NLVPMVATV", "SIINFEKL", "FLPSDFFPSV", "YLQPRTFLL", "KLGGALQAK"]
    tgts = [0.6, -0.4, 0.2, -0.5, 0.8, -0.1]
    dia_l = [astral_dia, astral_dia, astral_dia, zeno_dia, zeno_dia, zeno_dia]
    dda_l = [astral_dda, astral_dda, astral_dda, zeno_dda, zeno_dda, zeno_dda]

    # Within-modality constant offset shift must leave centered loss bit-identical!
    loss0, _ = compute_v8_dia_dda_contrast_loss(
        model, peps, tgts, dia_assays=dia_l, dda_assays=dda_l
    )
    tgts_shifted = [t + 10.0 if i < 3 else t - 7.5 for i, t in enumerate(tgts)]
    loss_sh, _ = compute_v8_dia_dda_contrast_loss(
        model, peps, tgts_shifted, dia_assays=dia_l, dda_assays=dda_l
    )
    assert loss0 is not None and loss_sh is not None
    assert float((loss0 - loss_sh).abs().item()) < 1e-6

    # Step-0 backprop must flow non-zero grads into every axis differing across arms!
    model.zero_grad(set_to_none=True)
    loss0.backward()
    for emb_key in (
        "acquisition_scheme__narrow_window_dia",
        "acquisition_scheme__dia",
        "analyzer_family__orbitrap_astral",
        "search_mode__library_free_dia",
        "search_mode__spectral_library_dia",
    ):
        g = model.output_types.ms_axis_emb[emb_key].grad
        assert g is not None and float(g.abs().sum().item()) > 0.0, f"Zero grad on {emb_key}"

    # Verify train_step_v8 accepts 4-tuple dia_dda_pairs cleanly and, after 1 step breaks
    # zero-init symmetry between DIA/DDA axes, shared-instrument zenotof also gets grad!
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    pairs_4 = list(zip(peps, tgts, dia_l, dda_l, strict=True))
    mets = train_step_v8(model, opt, [], dia_dda_pairs=pairs_4, dia_dda_weight=0.2)
    assert mets.get("loss_dia_dda_contrast", 0.0) > 0.0
    model.zero_grad(set_to_none=True)
    loss1, _ = compute_v8_dia_dda_contrast_loss(
        model, peps, tgts, dia_assays=dia_l, dda_assays=dda_l
    )
    assert loss1 is not None
    loss1.backward()
    gz = model.output_types.ms_axis_emb["analyzer_family__zenotof"].grad
    assert gz is not None and float(gz.abs().sum().item()) > 0.0


def test_eval_autocast_no_grad_avoids_inference_tensor_cache_crash() -> None:
    """Reproduces the Step-800 Wave G2 eval bug: autocast + inference_mode cache -> probes."""
    from presto.data.modular import MHCInput, Observation
    from presto.training.runner_eval import evaluate_v6_suites

    torch.manual_seed(1)
    model = PrestoV8(_tiny_v8_cfg())
    model.eval()
    g1_i = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRG"
    g2_i = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLE"
    g1_ii = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
    g2_ii = "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYG"
    s1_i = (
        "DPPKTHMTHHPISDHEATLRCWALGFYPAEITLTWQRDGEDQTQDTELVETRPAGDGTFQK"
        "WAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWE"
    )
    s2_i = (
        "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDWSF"
        "YLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
    )
    s1_ii = (
        "VTVLTNSPVELREPNVLICFIDKFTPPVVNVTWLRNGKPVTTGVSETVFLPREDHLFRKFHY"
        "LPFLPSTEDVYDCRVEHWGLDEPLLKHWE"
    )
    s2_ii = (
        "VTVYPSKTQPLQHHNLLVCSVSGFYPGSIEVRWFRNGQEEKAGVVSTGLIQNGDWTFQTLVM"
        "LETVPRSGEVYTCQVEHPSVTSPLTVEWR"
    )
    m1 = MHCInput(
        groove1=g1_i,
        groove2=g2_i,
        stalk1=s1_i,
        stalk2=s2_i,
        mhc_class="I",
        species1="human",
        provenance={"allele": "HLA-A*02:01"},
    )
    obs = Observation(
        observation_id="o1",
        source="t",
        endpoint="ic50",
        peptide="GILGFVFTL",
        mhc=(m1,),
        value=50.0,
        unit="nM",
    )
    allele_cat = {
        "I": {
            "HLA-A*02:01": {
                "groove1": g1_i,
                "groove2": g2_i,
                "stalk1": s1_i,
                "stalk2": s2_i,
                "grooves_on_same_chain": True,
            }
        },
        "II": {
            "HLA-DRB1*01:01": {
                "groove1": g1_ii,
                "groove2": g2_ii,
                "stalk1": s1_ii,
                "stalk2": s2_ii,
                "grooves_on_same_chain": False,
            }
        },
    }
    aa = "ACDEFGHIKLMNPQRSTVWY"
    dec_i = [{"peptide": f"GILG{aa[i % 20]}{aa[(i // 20) % 20]}FTL"} for i in range(100)]
    dec_ii = [{"peptide": f"PKYVKQN{aa[i % 20]}{aa[(i // 20) % 20]}KLATAA"} for i in range(100)]
    ppv = {
        "class_I_alleles": ["HLA-A*02:01"],
        "class_II_alleles": ["HLA-DRB1*01:01"],
        "positives": {
            "I": [{"allele": "HLA-A*02:01", "peptide": "GILGFVFTL"}],
            "II": [{"allele": "HLA-DRB1*01:01", "peptide": "PKYVKQNTLKLAT"}],
        },
        "decoy_pools": {"I": dec_i, "II": dec_ii},
    }
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True, cache_enabled=True):
        # Poison outer autocast weight cache with inference tensors (same as isolated_assay_eval)
        with torch.inference_mode():
            model.forward_batch([obs], compute_receptors=False)
        model.train()
        frozen = next(model.children())
        frozen.eval()
        rec = evaluate_v6_suites(
            model,
            aff_val=[obs, obs],
            hl_val=[],
            tc_val=[],
            ppv_suite=ppv,
            allele_cat=allele_cat,
            step_num=800,
            use_bf16=False,
        )
    assert model.training and not frozen.training
    assert rec["ic50_i"] is None  # Constant targets.
    assert rec["ic50_ii"] is None and rec["hl_rho"] is None  # Absent cohorts.
    assert rec["step"] == 800
    assert "HLA-A*02:01" in rec["groove_geometry"]
    assert rec["q1_enzyme_probe"]
    assert rec["general_io_probe"]
