"""Unit tests for HarmonizedAPCState.monotonic_tpm_gate (Presto-Omni v3.6)."""

from types import SimpleNamespace
import torch

from presto.models.apc_state import HarmonizedAPCState


def _make_cfg(monotonic_tpm_gate: bool) -> SimpleNamespace:
    return SimpleNamespace(
        components=("ERAP1", "TAP1", "CIITA", "HLA-DMA", "CTSS", "HLA-DO"),
        component_activity_units={
            "ERAP1": "TPM",
            "TAP1": "TPM",
            "CIITA": "TPM",
            "HLA-DMA": "TPM",
            "CTSS": "TPM",
            "HLA-DO": "TPM",
        },
        cell_types=("B-cell",),
        cytokines=("IFNG",),
        cytokine_dose_units={},
        cytokine_duration_features=(),
        interventions=(),
        processing_pathways=(),
        state_bottleneck=16,
        d_model=8,
        source_context=False,
        monotonic_tpm_gate=monotonic_tpm_gate,
    )


def _make_inputs(tpm_values: dict[str, float]):
    comps = {}
    for g in ("ERAP1", "TAP1", "CIITA", "HLA-DMA", "CTSS", "HLA-DO"):
        comps[g] = SimpleNamespace(
            state="unknown",
            activity=tpm_values.get(g),
            unit="TPM",
            evidence={},
        )
    cell = SimpleNamespace(
        cell_type=SimpleNamespace(probabilities=[0.0]),
        cytokines={"IFNG": SimpleNamespace(state="unknown", dose=None, duration_hours=None)},
        interventions={},
        processing_pathways={},
    )
    return comps, cell


def test_monotonic_tpm_gate_step0_invariance_and_class_isolation():
    torch.manual_seed(0)
    base = HarmonizedAPCState(_make_cfg(False))
    gated = HarmonizedAPCState(_make_cfg(True))
    gated.load_state_dict(base.state_dict(), strict=False)

    src = torch.randn(4, 8)
    mhc = torch.randn(4, 8)
    comps, cell = _make_inputs(
        {"ERAP1": 200.0, "CIITA": 500.0, "HLA-DMA": 300.0, "CTSS": 400.0, "HLA-DO": 100.0}
    )

    # 1. Exact 0.0 step-0 warm-start invariance
    for cls in ("I", "II"):
        s0, sel0, _ = base(comps, cell, cls, src, mhc)
        s1, sel1, _ = gated(comps, cell, cls, src, mhc)
        assert torch.allclose(s0, s1, atol=1e-7)
        assert torch.allclose(sel0, sel1, atol=1e-7)

    # 2. Positive gradient at step-0 & monotonic response when tpm_mono_raw > 0
    with torch.no_grad():
        gated.tpm_mono_raw.fill_(1.0)
        gated.encoder.weight.zero_()  # isolate monotonic gate cleanly

    # Class II genes (CIITA, HLA-DMA, CTSS) boost Class II and have EXACT 0.0 bleed to Class I
    lo_ii, c_lo = _make_inputs({"CIITA": 1.0, "HLA-DMA": 1.0, "CTSS": 1.0})
    hi_ii, c_hi = _make_inputs({"CIITA": 500.0, "HLA-DMA": 500.0, "CTSS": 500.0})
    s_i_lo, _, _ = gated(lo_ii, c_lo, "I", src, mhc)
    s_i_hi, _, _ = gated(hi_ii, c_hi, "I", src, mhc)
    assert torch.allclose(s_i_lo, s_i_hi, atol=1e-7), (
        "Class II TPM must have 0.0 bleed into Class I"
    )

    s_ii_lo, _, _ = gated(lo_ii, c_lo, "II", src, mhc)
    s_ii_hi, _, _ = gated(hi_ii, c_hi, "II", src, mhc)
    assert (s_ii_hi - s_ii_lo).min().item() > 0.5, (
        "Class II high TPM must strictly increase Class II supply"
    )

    # Inhibitory gene HLA-DO must NOT be in the positive monotonic gate
    lo_do, c0 = _make_inputs({"HLA-DO": 1.0})
    hi_do, c1 = _make_inputs({"HLA-DO": 500.0})
    assert torch.allclose(
        gated(lo_do, c0, "II", src, mhc)[0],
        gated(hi_do, c1, "II", src, mhc)[0],
        atol=1e-7,
    )
