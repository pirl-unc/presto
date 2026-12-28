"""Tests for dedicated ``LabDigestionHead``, MAPP vs. tryptic separation, and gradient routing."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from presto.data.hitlist_v2_loader import HitlistV2LoadPolicy, load_hitlist_v2_release
from presto.data.modular import Context, MHCInput, Observation
from presto.models.lab_digestion import (
    LAB_DIGESTION_ENZYMES,
    LabDigestionHead,
    canonicalize_lab_digestion_enzyme,
    collate_lab_digestion_observations,
    is_mapp_proteasome_observation,
)
from presto.models.presto_v8 import PrestoV8, PrestoV8Config
from presto.training.train_v8 import compute_v8_enzyme_contrast_loss, v8_stage_grad_norms


def _compact_v8_config(*, separate_lab_digestion: bool) -> PrestoV8Config:
    return PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_groove87",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=True,
        use_dual_processing=True,
        separate_lab_digestion=separate_lab_digestion,
    )


def _dummy_mhc_i() -> MHCInput:
    return MHCInput(
        groove1="GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA",
        groove2="GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRT",
        mhc_class="I",
        grooves_on_same_chain=True,
    )


def _obs(
    oid: str,
    *,
    peptide: str,
    endpoint: str,
    value: float = 1.0,
    enzyme: str | None = None,
    source_n: str = "MKKK",
    source_c: str = "AAAA",
    prep_protocol: str = "unknown",
    mhc: tuple[MHCInput, ...] = (),
) -> Observation:
    ms_assay = {"prep_protocol": prep_protocol} if prep_protocol != "unknown" else {}
    return Observation(
        observation_id=oid,
        source="unit_test",
        endpoint=endpoint,
        peptide=peptide,
        mhc=mhc,
        value=value,
        unit="binary",
        qualifier="=",
        context=Context(
            enzyme=enzyme,
            source_n=source_n,
            source_c=source_c,
            ms_assay=ms_assay,
        ),
    )


def _module_grad_norm(mod: torch.nn.Module | None) -> float:
    if mod is None:
        return 0.0
    total = 0.0
    for p in mod.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum().item())
    return total**0.5


def test_canonicalize_lab_digestion_enzyme() -> None:
    assert canonicalize_lab_digestion_enzyme("Trypsin/P (cleaves K/R except before P)") == "trypsin"
    assert canonicalize_lab_digestion_enzyme("Chymotrypsin") == "chymotrypsin"
    assert canonicalize_lab_digestion_enzyme("LysC") == "lysc"
    assert canonicalize_lab_digestion_enzyme("Lys-C") == "lysc"
    assert canonicalize_lab_digestion_enzyme("Glu-C") == "gluc"
    assert canonicalize_lab_digestion_enzyme("V8") == "gluc"
    assert canonicalize_lab_digestion_enzyme("Asp-N") == "aspn"
    assert canonicalize_lab_digestion_enzyme("Arg-C") == "argc"
    assert canonicalize_lab_digestion_enzyme("") == "unknown"
    assert canonicalize_lab_digestion_enzyme("proteasome") == "unknown"
    assert len(LAB_DIGESTION_ENZYMES) == 7


def test_lab_digestion_head_tensor_vs_observation_parity() -> None:
    torch.manual_seed(0)
    head = LabDigestionHead()
    head.eval()
    rows = [
        _obs(
            "b1",
            peptide="SIINFEKLK",
            endpoint="bulk_observation",
            enzyme="trypsin",
            source_n="AAAK",
            source_c="GAAA",
        ),
        _obs(
            "b2",
            peptide="YLQPRTFLLF",
            endpoint="bulk_observation",
            enzyme="chymotrypsin",
            source_n="VVVF",
            source_c="LGGG",
        ),
        _obs(
            "b3",
            peptide="GILGFVTLE",
            endpoint="bulk_observation",
            enzyme="gluc",
            source_n="",
            source_c="",
        ),
    ]
    mu_obs, lv_obs = head.forward_observations(
        rows, device=torch.device("cpu"), dtype=torch.float32
    )
    coll = collate_lab_digestion_observations(rows)
    mu_t, lv_t = head.forward_tensors(coll, dtype=torch.float32)
    assert torch.allclose(mu_obs, mu_t, atol=1e-6)
    assert torch.allclose(lv_obs, lv_t, atol=1e-6)
    # Different enzymes produce distinct predictions for the exact same peptide/flanks
    mu_try, _ = head.forward_observations(
        [rows[0]], device=torch.device("cpu"), dtype=torch.float32, enzyme_override="trypsin"
    )
    mu_chy, _ = head.forward_observations(
        [rows[0]], device=torch.device("cpu"), dtype=torch.float32, enzyme_override="chymotrypsin"
    )
    assert abs(float((mu_try - mu_chy).item())) > 1e-4


def test_strict_gradient_isolation_lab_bulk_vs_mapp_vs_synthetic_ms() -> None:
    """Verify exact gradient routing across lab digest, MAPP proteasome, and synthetic MS1."""
    torch.manual_seed(42)
    model = PrestoV8(_compact_v8_config(separate_lab_digestion=True))
    model.train()
    assert model.lab_digestion_head is not None
    assert model.ms_backbone is not None

    # 1. Laboratory protease bulk_observation (trypsin, chymotrypsin, Lys-C, Glu-C):
    #    MUST train lab_digestion_head + ms_backbone and give EXACT 0.0 grad to cellular
    #    cytosolic processing, endolysosomal processing, ctx_encoder, and MHC binding!
    model.zero_grad(set_to_none=True)
    lab_rows = [
        _obs(
            "l1",
            peptide="SIINFEKLK",
            endpoint="bulk_observation",
            enzyme="trypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "l2",
            peptide="YLQPRTFLLF",
            endpoint="bulk_observation",
            enzyme="chymotrypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "l3",
            peptide="NLVPMVATVK",
            endpoint="bulk_observation",
            enzyme="lysc",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "l4",
            peptide="ELAGIGILTE",
            endpoint="bulk_observation",
            enzyme="gluc",
            prep_protocol="enzymatic_digest",
        ),
    ]
    out_lab = model.forward_batch(lab_rows, compute_receptors=False)
    loss_lab = out_lab["primary_mu"].pow(2).mean()
    loss_lab.backward()

    assert _module_grad_norm(model.lab_digestion_head) > 0.0
    assert _module_grad_norm(model.ms_backbone) > 0.0
    assert _module_grad_norm(model.flank_conv) == 0.0
    assert _module_grad_norm(model.proc_proj) == 0.0
    assert _module_grad_norm(model.proc_proj_endo) == 0.0
    assert _module_grad_norm(model.proc_enzyme_node) == 0.0
    assert _module_grad_norm(model.ctx_encoder) == 0.0
    assert _module_grad_norm(model.q0_sliding_head) == 0.0
    gn_lab = v8_stage_grad_norms(model)
    assert gn_lab["grad_lab_digestion"] > 0.0
    assert gn_lab["grad_processing"] == 0.0
    assert gn_lab["grad_binding"] == 0.0

    # 2. Endogenous MAPP proteasome IP (both elution_processing_observation and bulk_observation
    #    tagged with prep_protocol='mapp_proteasome_ip'):
    #    MUST train cytosolic processing + ms_backbone and give EXACT 0.0 grad to lab_digestion_head
    #    and MHC binding!
    model.zero_grad(set_to_none=True)
    mapp_rows = [
        _obs(
            "m1",
            peptide="SIINFEKLV",
            endpoint="elution_processing_observation",
            enzyme="proteasome",
            prep_protocol="mapp_proteasome_ip",
        ),
        _obs(
            "m2",
            peptide="GILGFVFTL",
            endpoint="bulk_observation",
            enzyme=None,
            prep_protocol="mapp_proteasome_ip",
        ),
    ]
    assert all(is_mapp_proteasome_observation(r) for r in mapp_rows)
    out_mapp = model.forward_batch(mapp_rows, compute_receptors=False)
    out_mapp["primary_mu"].pow(2).mean().backward()

    assert _module_grad_norm(model.lab_digestion_head) == 0.0
    assert _module_grad_norm(model.flank_conv) > 0.0
    assert _module_grad_norm(model.proc_proj) > 0.0
    assert _module_grad_norm(model.ms_backbone) > 0.0
    assert _module_grad_norm(model.q0_sliding_head) == 0.0

    # 3. Synthetic MS1 peptide library (ms_response):
    #    MUST train ms_backbone ONLY — EXACT 0.0 grad on lab_digestion_head, cellular processing,
    #    and MHC binding!
    model.zero_grad(set_to_none=True)
    synth_rows = [
        _obs(
            "s1",
            peptide="GLCTLVAML",
            endpoint="ms_response",
            value=1.0,
            prep_protocol="synthetic_assay",
        ),
        _obs(
            "s2",
            peptide="LLFGYPVYV",
            endpoint="ms_response",
            value=0.0,
            prep_protocol="synthetic_assay",
        ),
    ]
    out_synth = model.forward_batch(synth_rows, compute_receptors=False)
    out_synth["primary_mu"].pow(2).mean().backward()

    assert _module_grad_norm(model.ms_backbone) > 0.0
    assert _module_grad_norm(model.lab_digestion_head) == 0.0
    assert _module_grad_norm(model.flank_conv) == 0.0
    assert _module_grad_norm(model.proc_proj) == 0.0
    assert _module_grad_norm(model.q0_sliding_head) == 0.0


def test_enzyme_contrast_isolates_lab_vs_cellular_proteases() -> None:
    torch.manual_seed(7)
    model = PrestoV8(_compact_v8_config(separate_lab_digestion=True))
    model.train()

    # Pure laboratory protease contrast -> ONLY lab_digestion_head gets gradients!
    model.zero_grad(set_to_none=True)
    lab_rows = [
        _obs(
            "ec1",
            peptide="SIINFEKLK",
            endpoint="bulk_observation",
            enzyme="trypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "ec2",
            peptide="YLQPRTFLLF",
            endpoint="bulk_observation",
            enzyme="chymotrypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "ec3",
            peptide="ELAGIGILTE",
            endpoint="bulk_observation",
            enzyme="gluc",
            prep_protocol="enzymatic_digest",
        ),
    ]
    loss, met = compute_v8_enzyme_contrast_loss(model, lab_rows)
    assert loss is not None
    assert met["enzyme_contrast_n"] == 3.0
    loss.backward()
    assert _module_grad_norm(model.lab_digestion_head) > 0.0
    assert _module_grad_norm(model.flank_conv) == 0.0
    assert _module_grad_norm(model.proc_proj) == 0.0
    assert _module_grad_norm(model.proc_enzyme_node) == 0.0


def test_predict_panel_exposes_lab_digestion_and_backward_compat() -> None:
    torch.manual_seed(11)
    m_off = PrestoV8(_compact_v8_config(separate_lab_digestion=False))
    m_on = PrestoV8(_compact_v8_config(separate_lab_digestion=True))
    m_off.eval()
    m_on.eval()

    row = _obs(
        "p1",
        peptide="SIINFEKLK",
        endpoint="elution_observation",
        enzyme="trypsin",
        mhc=(_dummy_mhc_i(),),
    )
    panel_off = m_off.predict_panel([row])[0]
    panel_on = m_on.predict_panel([row])[0]
    assert "lab_digestion" not in panel_off["processing"]
    assert "lab_digestion" in panel_on["processing"]
    lab_mu, _ = panel_on["processing"]["lab_digestion"]
    ms_mu, _ = panel_on["ms"]["peptide_detectability"]
    bulk_mu, _ = panel_on["ms"]["bulk_observation"]
    assert torch.allclose(bulk_mu, lab_mu + ms_mu, atol=1e-5)


@pytest.mark.skipif(
    not (Path.home() / ".hitlist" / "releases" / "v15" / "bulk_ms_peptides.parquet").exists()
    or os.environ.get("PRESTO_SKIP_LIVE_HITLIST", "") == "1",
    reason="Local Hitlist v15 release not available",
)
def test_live_v15_bulk_ms_three_way_protocol_split(tmp_path: Path) -> None:
    """Verify real Hitlist v15 bulk_ms_peptides splits into lab digests, MAPP, and synthetic MS1."""
    import pyarrow.parquet as pq

    v15_dir = Path.home() / ".hitlist" / "releases" / "v15"
    mini = tmp_path / "v15_bulk_only"
    mini.mkdir()
    for fn in ("mhc.parquet", "samples.parquet", "bulk_ms_peptides.parquet"):
        (mini / fn).symlink_to(v15_dir / fn)
    # Empty 0-row mhc_ms_peptides so we exercise the real 3.62M-row bulk_ms_peptides in ~3s!
    mhc_ms_schema = pq.read_schema(v15_dir / "mhc_ms_peptides.parquet")
    pq.write_table(mhc_ms_schema.empty_table(), mini / "mhc_ms_peptides.parquet")

    pol = HitlistV2LoadPolicy(
        splits=("train",),
        load_bulk_ms=True,
        load_contrasts=False,
        verify_integrity=True,
    )
    exp = load_hitlist_v2_release(mini, policy=pol)
    split_rec = exp.normalization_receipt.get("bulk_ms_protocol_split") or {}
    assert split_rec.get("lab_enzymatic_digests", 0) > 1_900_000
    assert split_rec.get("mapp_proteasome_ms", 0) > 180_000
    assert split_rec.get("synthetic_ms1_pos", 0) > 65_000
    assert split_rec.get("synthetic_ms1_neg", 0) > 5_000

    assert "bulk_proteomics_digests" in exp.streams
    assert "mapp_proteasome_ms" in exp.streams
    assert "ms1_detectability" in exp.streams

    # Spot-check hydrated rows from each of the 3 streams
    b0 = exp.streams["bulk_proteomics_digests"][0]
    m0 = exp.streams["mapp_proteasome_ms"][0]
    s0 = exp.streams["ms1_detectability"][0]
    assert b0.endpoint == "bulk_observation"
    assert not is_mapp_proteasome_observation(b0)
    assert m0.endpoint == "elution_processing_observation"
    assert is_mapp_proteasome_observation(m0)
    assert str(m0.context.enzyme or "").lower() == "proteasome"
    assert s0.endpoint == "ms_response"
    assert s0.value in (0.0, 1.0)


def test_forward_peptide_ms_batch_parity_and_readout_compile_invariance() -> None:
    """Verify forward_peptide_ms_batch matches forward_batch (<1e-5) and readout has <=4 graphs."""
    from presto.training.train_v8 import compute_v8_fast_peptide_ms_loss

    torch.manual_seed(19)
    cfg = PrestoV8Config(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        dropout=0.0,
        q0_arch="sliding_softpocket",
        groove_grid_mode="imgt_groove87",
        use_streamlined_groove_surface=True,
        dedicated_ms_encoder=True,
        physical_mz_im=True,
        separate_lab_digestion=True,
    )
    model = PrestoV8(cfg)
    model.eval()
    rows = [
        _obs(
            "fp1",
            peptide="SIINFEKLK",
            endpoint="bulk_observation",
            value=1.0,
            enzyme="trypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs(
            "fp2",
            peptide="YLQPRTFLLF",
            endpoint="bulk_observation",
            value=0.0,
            enzyme="chymotrypsin",
            prep_protocol="enzymatic_digest",
        ),
        _obs("fp3", peptide="GLCTLVAML", endpoint="ms_response", value=1.0),
        _obs("fp4", peptide="LLFGYPVYV", endpoint="ms_response", value=0.0),
        Observation(
            observation_id="fp5",
            source="rt_run",
            endpoint="ms_quantity:retention_time",
            peptide="GILGFVFTL",
            value=42.5,
            unit="min",
            qualifier="=",
            provenance={"run_group_id": "r1"},
        ),
        Observation(
            observation_id="fp6",
            source="rt_run",
            endpoint="ms_quantity:retention_time",
            peptide="NLVPMVATV",
            value=55.1,
            unit="min",
            qualifier="=",
            provenance={"run_group_id": "r1"},
        ),
        Observation(
            observation_id="fp7",
            source="rt_run",
            endpoint="ms_quantity:retention_time",
            peptide="ELAGIGILTV",
            value=61.0,
            unit="min",
            qualifier="=",
            provenance={"run_group_id": "r1"},
        ),
        Observation(
            observation_id="fp8",
            source="im_run",
            endpoint="ms_quantity:ion_mobility",
            peptide="SIINFEKL",
            value=0.92,
            unit="1/K0",
            qualifier="=",
            provenance={"run_group_id": "i1", "precursor_charge": 2},
        ),
    ]
    with torch.no_grad():
        o_full = model.forward_batch(rows, compute_receptors=False)
        o_fast = model.forward_peptide_ms_batch(rows)
    assert torch.allclose(o_full["primary_mu"], o_fast["primary_mu"], atol=1e-5)
    assert torch.allclose(o_full["primary_log_var"], o_fast["primary_log_var"], atol=1e-5)

    model.train()
    model.zero_grad(set_to_none=True)
    loss_fp, met_fp = compute_v8_fast_peptide_ms_loss(model, rows)
    assert loss_fp is not None and torch.isfinite(loss_fp)
    assert met_fp["fast_peptide_ms_n"] == float(len(rows))
    loss_fp.backward()
    assert _module_grad_norm(model.ms_backbone) > 0.0
    assert _module_grad_norm(model.lab_digestion_head) > 0.0
    assert _module_grad_norm(model.im_phys_head) > 0.0
    assert _module_grad_norm(model.flank_conv) == 0.0
    assert _module_grad_norm(model.q0_sliding_head) == 0.0

    # Verify HeteroscedasticAssayReadout compiled cores handle mixed prior_bias, e_mod & ranks
    # without recompiling past 4 frames and with exact numerical parity!
    torch._dynamo.reset()
    ro = model.readout
    ro.eval()
    z1 = torch.randn(64)
    z2 = torch.randn(5, 64)
    z3 = torch.randn(3, 4, 64)
    eo = torch.randn(64)
    em = torch.randn(5, 64)
    pb_param = torch.nn.Parameter(torch.tensor(0.25))
    with torch.no_grad():
        ref1 = ro(z1, eo, prior_bias=0.0)
        ref2 = ro(z2, eo.expand(5, 64), prior_bias=pb_param)
        ref3 = ro(z2, eo.expand(5, 64), em, mod_bound=1.5, prior_bias=0.0)
        ref4 = ro(z3, eo.expand(3, 4, 64), prior_bias=pb_param)
    ro.enable_compiled_core(compile_fn=torch.compile, mode="default", dynamic=True)
    with torch.no_grad():
        c1 = ro(z1, eo, prior_bias=0.0)
        c2 = ro(z2, eo.expand(5, 64), prior_bias=pb_param)
        c3 = ro(z2, eo.expand(5, 64), em, mod_bound=1.5, prior_bias=0.0)
        c4 = ro(z3, eo.expand(3, 4, 64), prior_bias=pb_param)
        # Second pass with different batch shapes + flipped prior_bias types: 0 new frames!
        f_before = int(torch._dynamo.utils.counters["frames"].get("total", 0))
        _ = ro(torch.randn(7, 64), eo.expand(7, 64), prior_bias=0.0)
        _ = ro(torch.randn(9, 64), eo.expand(9, 64), prior_bias=pb_param)
        _ = ro(torch.randn(6, 64), eo.expand(6, 64), torch.randn(6, 64), prior_bias=pb_param)
        f_after = int(torch._dynamo.utils.counters["frames"].get("total", 0))
    for (rm, rl), (cm, cl) in zip((ref1, ref2, ref3, ref4), (c1, c2, c3, c4), strict=True):
        assert torch.allclose(rm, cm, atol=1e-5)
        assert torch.allclose(rl, cl, atol=1e-5)
    assert f_after == f_before
    assert f_before <= 4
