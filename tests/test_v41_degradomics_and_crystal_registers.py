"""Unit tests for v4.1 proteasome_observation (MAPP) and 3D crystal register supervision."""

from __future__ import annotations

import torch

from presto.data.modular import Context, MHCInput, Observation
from presto.models.presto import Presto, PrestoConfig
from presto.training.modular import train_step

_G1_I = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
_G2_I = (
    "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQRTD"
)
_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRA"
    "VTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)


def _mini_config() -> PrestoConfig:
    return PrestoConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
        endpoints=("ic50", "qualitative_binding", "elution_observation", "proteasome_observation"),
        mhc_classes=("I", "II"),
        cell_types=("carcinoma", "ebv_lcl"),
        source_context=True,
        state_bottleneck=8,
        state_mode="harmonized",
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_junction_processing=True,
        elution_shared_processing=True,
        elution_flank_cnn_w12=True,
        direct_pocket_bilinear=True,
        register_pooling_mode="thermodynamic",
    )


def test_proteasome_observation_trains_processing_with_exact_zero_binding_grad():
    torch.manual_seed(0)
    model = Presto(_mini_config())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    rows = [
        Observation(
            observation_id="mapp:pos",
            source="goldberg_2025_mapp_v41",
            split="train",
            group_id="g1",
            endpoint="proteasome_observation",
            peptide="GILGFVFTL",
            mhc=(),
            value=1.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="MAAAAAGGGGGPPPPP",
                source_c="KKKKKKKKKKKKKKKK",
                n_terminus=False,
                c_terminus=False,
                cell_type="carcinoma",
            ),
        ),
        Observation(
            observation_id="mapp:neg",
            source="goldberg_2025_mapp_v41",
            split="train",
            group_id="g1",
            endpoint="proteasome_observation",
            peptide="AAVVLLIIK",
            mhc=(),
            value=0.0,
            unit="binary",
            qualifier="=",
            context=Context(
                source_n="RRRRRRRRRRRRRRRR",
                source_c="DDDDDEEEEEFFFFF",
                n_terminus=False,
                c_terminus=False,
                cell_type="carcinoma",
            ),
        ),
    ]

    out = model(rows)
    assert len(out) == 2
    assert "processing" in out[0].components and "ms_response" in out[0].components

    model.zero_grad(set_to_none=True)
    loss = (out[0].value - 1.0).pow(2) + (out[1].value - 0.0).pow(2)
    loss.backward()

    # Exact 0.0 gradient to MHC binding heads & encoder (detached peptide embedding)
    for name, p in model.named_parameters():
        if any(
            k in name for k in ("direct_pocket_bilinear", "assay_layer", "pmhc_fusion", "encoder.")
        ):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0, (
                f"unexpected binding/encoder grad on {name}"
            )

    # Non-zero gradient reaches processing heads & ms_score
    proc_grads = [
        float(p.grad.abs().max())
        for name, p in model.named_parameters()
        if p.grad is not None
        and any(k in name for k in ("elution_flank_cnn", "elution_processing"))
    ]
    assert proc_grads and max(proc_grads) > 0.0

    # Full train_step integration works cleanly
    report = train_step(model, opt, rows, {})
    assert report["loss"] > 0.0


def test_crystal_register_loss_supervises_class2_register_posterior():
    torch.manual_seed(1)
    model = Presto(_mini_config())
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)

    row = Observation(
        observation_id="pdb:1DLH",
        source="rcsb_crystal_registers_v41",
        split="train",
        group_id="1DLH",
        endpoint="qualitative_binding",
        peptide="PKYVKQNTLKLAT",
        mhc=(MHCInput(mhc_class="II", groove1=_G1_II, groove2=_G2_II),),
        value=1.0,
        unit="binary",
        qualifier="=",
        context=Context(),
        provenance={"crystal_register": {"core_start": 2, "core_9mer": "YVKQNTLKL"}},
    )

    rep_off = train_step(model, opt, [row], {}, crystal_register_loss_weight=0.0)
    assert "crystal_register_ce" not in rep_off["loss_parts"]

    rep1 = train_step(model, opt, [row], {}, crystal_register_loss_weight=0.5)
    assert "crystal_register_ce" in rep1["loss_parts"]
    assert rep1["loss_parts"]["crystal_register_n"] == 1
    assert rep1["loss_parts"]["crystal_register_ce"] > 0.0
    ce_start = rep1["loss_parts"]["crystal_register_ce"]

    for _ in range(12):
        rep_last = train_step(model, opt, [row], {}, crystal_register_loss_weight=0.5)
    assert rep_last["loss_parts"]["crystal_register_ce"] < ce_start
