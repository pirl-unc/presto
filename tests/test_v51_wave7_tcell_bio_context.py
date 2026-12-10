"""Unit tests for Wave 7 PR 3: Biological T-cell context, delivery gating, and distinct outputs."""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from presto.data.modular import (
    Context,
    MHCInput,
    Observation,
    TargetScale,
    TCellTrack,
    endpoint_spec,
)
from presto.data.tcell_context_mapping import (
    enrich_tcell_observation_context,
    infer_tcell_biological_context,
)
from presto.models.defaults import default_model_config
from presto.models.presto import Presto, PrestoConfig
from presto.models.tcell_assay import resolve_tcell_pres_gate
from presto.training.modular import initialize_from_checkpoint, save_checkpoint


def _mhc(cls: str = "I") -> MHCInput:
    if cls == "I":
        return MHCInput(
            groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
            groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR",
            mhc_class="I",
        )
    return MHCInput(
        groove1="IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN",
        groove2="PRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV",
        mhc_class="II",
    )


def test_wave7_pr3_tcell_context_mapping_and_validation():
    """Hitlist/IEDB/CEDAR raw fields map cleanly to structured biological T-cell context."""
    # Multimer -> preformed_pmhc + none_multimer + infection + direct_ex_vivo
    m = infer_tcell_biological_context(
        tcell_family="pmhc_multimer",
        disease="COVID-19",
        effector_culture="Direct Ex Vivo",
    )
    assert m == {
        "delivery": "preformed_pmhc",
        "in_vivo_exposure": "infection",
        "culture_protocol": "direct_ex_vivo",
        "apc_context": "none_multimer",
    }

    # T2 pulsing in melanoma TIL -> peptide + cancer + in_vitro_restimulated + t2_tap_deficient
    t2 = infer_tcell_biological_context(
        tcell_family="soluble_factor_release",
        disease="melanoma",
        effector_cell="tumor infiltrating lymphocyte",
        apc_name="T2 cell (B cell)",
    )
    assert t2 == {
        "delivery": "peptide",
        "in_vivo_exposure": "cancer",
        "culture_protocol": "in_vitro_restimulated",
        "apc_context": "t2_tap_deficient",
    }

    # Endogenous viral antigen on moDC -> delivery="endogenous", apc_context="modc"
    endo = infer_tcell_biological_context(
        tcell_family="soluble_factor_release",
        antigen_format="viral_vector",
        disease="hepatitis C",
        apc_name="dendritic cell",
        effector_culture="in vitro restimulated",
    )
    assert endo["delivery"] == "endogenous"
    assert endo["apc_context"] == "modc"
    assert endo["in_vivo_exposure"] == "infection"

    # Validation & byte-preserving omission when None
    m1 = _mhc("I")
    plain = Observation(
        "p",
        "iedb",
        "tcell_response",
        "NLVPMVATV",
        (m1,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        provenance={"disease": "melanoma", "apc_name_raw": "T2 cell (B cell)"},
    )
    d_plain = plain.to_dict()
    assert "in_vivo_exposure" not in d_plain["context"]
    assert "culture_protocol" not in d_plain["context"]
    assert "apc_context" not in d_plain["context"]

    enriched = enrich_tcell_observation_context(plain)
    assert enriched.context.delivery == "peptide"
    assert enriched.context.in_vivo_exposure == "cancer"
    assert enriched.context.apc_context == "t2_tap_deficient"
    rt = Observation.from_dict(enriched.to_dict())
    assert rt.context == enriched.context

    with pytest.raises(ValueError, match="in_vivo_exposure"):
        Context(in_vivo_exposure="martian").validate()
    with pytest.raises(ValueError, match="culture_protocol"):
        Context(culture_protocol="unknown_proto").validate()
    with pytest.raises(ValueError, match="apc_context"):
        Context(apc_context="unknown_apc").validate()


def test_wave7_pr3_delivery_gating_lossless_warmstart_and_distinct_outputs(tmp_path):
    """Lossless warm-start, delivery-gated supply, distinct multimer/functional outputs & grads."""
    torch.manual_seed(703)
    m1 = _mhc("I")
    track_el = TCellTrack("soluble_factor_release", "ifng_release", "elispot")
    track_mm = TCellTrack("pmhc_multimer", "qualitative_binding", "multimer_tetramer")

    # 1. Pres gate biology
    assert resolve_tcell_pres_gate(Context(delivery="unknown"), track_mm) == 0.0
    assert resolve_tcell_pres_gate(Context(delivery="peptide"), track_el) == 0.0
    assert resolve_tcell_pres_gate(Context(apc_context="t2_tap_deficient"), track_el) == 0.0
    assert resolve_tcell_pres_gate(Context(delivery="endogenous"), track_el) == 1.0
    assert resolve_tcell_pres_gate(Context(delivery="unknown"), track_el) == 1.0

    # 2. Lossless warm-start from Wave 6 parent (tcell_bio_context=False -> True)
    parent_d = default_model_config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        apc_expressive_asinh=True,
        apc_adaln_swiglu=True,
        continuous_length_encoder=True,
        composable_processing_pathways=True,
        source_context_abundance=True,
        imgt_pocket_slot_scheme="mhcseqs_union58",
    )
    parent_d["tcell_tracks"] = [asdict(track_el), asdict(track_mm)]
    parent = Presto(PrestoConfig.from_dict(parent_d))
    ckpt = tmp_path / "parent_w6.pt"
    scales = {
        ep: TargetScale(2.0, 1.0, 10)
        for ep in parent.config.endpoints
        if not endpoint_spec(ep).binary
    }
    save_checkpoint(ckpt, parent, scales)

    child_d = dict(parent_d)
    child_d["tcell_bio_context"] = True
    child = Presto(PrestoConfig.from_dict(child_d))
    initialize_from_checkpoint(child, ckpt, allow_interaction_expansion=True)

    obs_plain_el = Observation(
        "el_plain",
        "iedb",
        "tcell_response",
        "NLVPMVATV",
        (m1,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=track_el,
    )
    parent.eval()
    child.eval()
    with torch.no_grad():
        p_out = parent([obs_plain_el])[0]
        c_out = child([obs_plain_el])[0]
        assert float(c_out.value) == pytest.approx(float(p_out.value), abs=1e-5)
        assert "tcell_multimer_binding" in c_out.components
        assert "tcell_functional_response" in c_out.components
        assert "tcell_recognition" in c_out.components

    # 3. Distinct biological context effects + gradient flow into all new parameters
    obs_rich_mm = Observation(
        "mm_inf",
        "iedb",
        "tcell_response",
        "NLVPMVATV",
        (m1,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=track_mm,
        context=Context(
            delivery="preformed_pmhc",
            in_vivo_exposure="infection",
            culture_protocol="direct_ex_vivo",
            apc_context="none_multimer",
        ),
    )
    obs_rich_fn = Observation(
        "fn_cancer",
        "iedb",
        "tcell_response",
        "NLVPMVATV",
        (m1,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=track_el,
        context=Context(
            delivery="endogenous",
            in_vivo_exposure="cancer",
            culture_protocol="in_vitro_restimulated",
            apc_context="modc",
        ),
    )
    child.train()
    child.zero_grad()
    outs = child([obs_rich_mm, obs_rich_fn])
    loss = (outs[0].value - 1.0).square() + (outs[1].value + 1.0).square()
    loss.backward()
    head = child.tcell_staged_head
    assert float(head.exposure_offsets["I"].grad.abs().sum()) > 0.0
    assert float(head.culture_offsets["I"].grad.abs().sum()) > 0.0
    assert float(head.apc_ctx_offsets["I"].grad.abs().sum()) > 0.0
    assert float(head.multimer_offset["I"].grad.abs().sum()) > 0.0

    # 4. Automatic provenance enrichment inside Presto.forward() & optional dependency scoping
    obs_raw_prov = Observation(
        "fn_prov",
        "iedb",
        "tcell_response",
        "NLVPMVATV",
        (m1,),
        value=1.0,
        unit="binary",
        split="train",
        tcell_track=track_el,
        provenance={"disease": "melanoma", "apc_name_raw": "T2 cell (B cell)"},
    )
    child.zero_grad()
    out_prov = child([obs_raw_prov])[0]
    (out_prov.value - 1.0).square().backward()
    assert float(head.exposure_offsets["I"].grad.abs().sum()) > 0.0
    assert float(head.apc_ctx_offsets["I"].grad.abs().sum()) > 0.0
    deps = head.dependencies(track_el)
    assert all("exposure_offsets" not in d and "multimer_offset" not in d for d in deps)
