"""Unit and regression tests for Presto-Omni v3.2 architectural upgrades.

Verifies all 6 opt-in v3.2 capabilities:
  1. `direct_pocket_bilinear_shared`: pan-class `shared + Δ_class` DirectPocketBilinearHead
     + exact lossless `(I+II)/2` warm-start decomposition from v3.1 checkpoints.
  2. `imgt_pocket_allele_encoder`: direct 46-slot 3D IMGT pocket allele encoder residual.
  3. `ms_elution_alkylation_delta`: composition-only un-alkylated HLA-elution MS delta
     (active ONLY on `elution_observation`, strictly zero on `bulk_observation`).
  4. `bulk_digest_boundary_only`: restricted 4-cut-residue `BoundaryDigestHead` replacing
     full-peptide `digest_fusion` (preventing Bulk MS flyability leakage out of `ms_response`).
  5. `elution_flank_cnn_w12`: multi-scale 12+6 junction cleavage CNN with separate Class I/II
     zero-init readouts + `processing_bulk_decorr_weight` & `flank_dropout_prob`.
  6. `tcell_thymic_tolerance`: compact O(1) `HumanThymicIndex` exact 6-mer bitset + 8/9-mer
     Bloom filter wired as strictly non-negative monotonic thymic selection in `TCellStagedHead`.
"""

from __future__ import annotations

import torch

from presto.data.assay_measurement import AssayTrack
from presto.data.modular import Context, MHCInput, Observation, TargetScale
from presto.data.tcell_assay import TCellTrack
from presto.models.presto import Presto as ModularPresto, PrestoConfig
from presto.models.thymic_tolerance import HumanThymicIndex
from presto.training.modular import (
    initialize_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    train_step,
)

# Synthetic >=50aa grooves so mhcseqs alignment runs cleanly without hitting short fallback
_G1_I = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEAG"
)
_G2_I = "SHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQR"
_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEYRAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQ"
    "RRV"
)


def _make_config(**overrides) -> PrestoConfig:
    base = dict(
        endpoints=(
            "ic50",
            "half_life",
            "elution_observation",
            "bulk_observation",
            "tcell_response",
        ),
        assay_tracks=(AssayTrack("ic50", "purified", "competitive", "radioactivity"),),
        tcell_tracks=(TCellTrack("cytokine", "ifng", "elispot"),),
        tcell_staged=True,
        tcell_class_specific_tcr=True,
        tcell_register_aligned_supply=True,
        mhc_classes=("I", "II"),
        enzymes=("trypsin", "chymotrypsin"),
        source_context=True,
        elution_staging="affinity_downstream",
        elution_affinity_endpoint="ic50",
        elution_pmhc_residual=True,
        elution_mhc_abundance=True,
        elution_shared_processing=True,
        shared_processing_v2=True,
        interaction_mode="anchor_v3",
        groove_segment_embedding=True,
        imgt_groove_embedding=True,
        imgt_pocket_cross=True,
        direct_pocket_bilinear=True,
        groove_cross_chain=True,
        query_anchor_embedding=True,
        groove_pocket_pool=True,
        interaction_cooperativity=True,
        pmhc_pfr_conditioning=True,
        pmhc_refine=True,
        class1_overhang_registers=True,
        class_conditioned_assay_offset=True,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    base.update(overrides)
    return PrestoConfig(**base)


def _sample_rows() -> list[Observation]:
    mhc_i = (MHCInput(groove1=_G1_I, groove2=_G2_I, mhc_class="I"),)
    mhc_ii = (MHCInput(groove1=_G1_II, groove2=_G2_II, mhc_class="II"),)
    tc_track = TCellTrack("cytokine", "ifng", "elispot")
    return [
        Observation(
            observation_id="ic50_i",
            endpoint="ic50",
            source="test",
            peptide="SIINFEKL",
            mhc=mhc_i,
            value=100.0,
            unit="nM",
            split="train",
        ),
        Observation(
            observation_id="ic50_ii",
            endpoint="ic50",
            source="test",
            peptide="PKYVKQNTLKLAT",
            mhc=mhc_ii,
            value=250.0,
            unit="nM",
            split="train",
        ),
        Observation(
            observation_id="hl_i",
            endpoint="half_life",
            source="test",
            peptide="SIINFEKL",
            mhc=mhc_i,
            value=60.0,
            unit="min",
            split="train",
        ),
        Observation(
            observation_id="elut_i",
            endpoint="elution_observation",
            source="test",
            peptide="GILGFVFTL",
            mhc=mhc_i,
            value=1.0,
            unit="binary",
            context=Context(
                source_n="MLLSVPLLLGLL",
                source_c="TVPSERGLQRRR",
                n_terminus=False,
                c_terminus=False,
            ),
            split="train",
        ),
        Observation(
            observation_id="elut_ii",
            endpoint="elution_observation",
            source="test",
            peptide="PKYVKQNTLKLAT",
            mhc=mhc_ii,
            value=1.0,
            unit="binary",
            context=Context(
                source_n="AAAAANNNNNNN",
                source_c="RRRRRGGGGGGG",
                n_terminus=False,
                c_terminus=False,
            ),
            split="train",
        ),
        Observation(
            observation_id="bulk_1",
            endpoint="bulk_observation",
            source="test",
            peptide="GILGFVFTK",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(source_n="AAK", source_c="GGG", enzyme="trypsin"),
            split="train",
        ),
        Observation(
            observation_id="bulk_2",
            endpoint="bulk_observation",
            source="test",
            peptide="CLVCDDDCR",
            mhc=(),
            value=0.0,
            unit="binary",
            context=Context(source_n="AAR", source_c="AAA", enzyme="trypsin"),
            split="train",
        ),
        Observation(
            observation_id="bulk_3",
            endpoint="bulk_observation",
            source="test",
            peptide="YLQPRTFLL",
            mhc=(),
            value=1.0,
            unit="binary",
            context=Context(source_n="AAF", source_c="TTT", enzyme="chymotrypsin"),
            split="train",
        ),
        Observation(
            observation_id="bulk_4",
            endpoint="bulk_observation",
            source="test",
            peptide="NLVPMVATV",
            mhc=(),
            value=0.0,
            unit="binary",
            context=Context(source_n="AAY", source_c="SSS", enzyme="chymotrypsin"),
            split="train",
        ),
        Observation(
            observation_id="tc_i",
            endpoint="tcell_response",
            source="test",
            peptide="GILGFVFTL",
            mhc=mhc_i,
            value=0.0,
            unit="binary",
            tcell_track=tc_track,
            split="train",
        ),
        Observation(
            observation_id="tc_i_foreign",
            endpoint="tcell_response",
            source="test",
            peptide="WYHMQCWDK",
            mhc=mhc_i,
            value=1.0,
            unit="binary",
            tcell_track=tc_track,
            split="train",
        ),
        Observation(
            observation_id="tc_ii",
            endpoint="tcell_response",
            source="test",
            peptide="PKYVKQNTLKLAT",
            mhc=mhc_ii,
            value=1.0,
            unit="binary",
            tcell_track=tc_track,
            split="train",
        ),
    ]


def test_human_thymic_index_roundtrip_and_exact_6mer(tmp_path):
    idx = HumanThymicIndex.from_sequences(
        ["MAAAAAGILGFVFTLZZZZZ", "MKLPQRSTPKYVKQNTLKLATVVV"],
        source_label="unit_test",
    )
    out_npz = idx.save(tmp_path / "thymic.npz")
    loaded = HumanThymicIndex.load(out_npz)

    # Exact self peptide -> all 0.0 foreignness
    f_self = loaded.foreignness_features("GILGFVFTL")
    assert f_self == (0.0, 0.0, 0.0, 0.0)

    # Completely foreign peptide -> all 1.0 foreignness
    f_foreign = loaded.foreignness_features("WYHMQCWDK")
    assert f_foreign == (1.0, 1.0, 1.0, 1.0)

    # Point mutant in central position -> 9-mer & 8-mer foreign (1.0), partial 6-mer foreignness > 0
    f_mut = loaded.foreignness_features("GILGWVFTL")
    assert f_mut[0] == 1.0
    assert f_mut[1] == 1.0
    assert f_mut[2] > 0.0
    assert f_mut[3] == 1.0


def test_v31_to_v32_lossless_warmstart_step0_equivalence_and_train_step(tmp_path):
    torch.manual_seed(7)
    rows = _sample_rows()
    scales = {
        "ic50": TargetScale(mean=2.0, scale=1.0, exact_count=2),
        "half_life": TargetScale(mean=1.0, scale=1.0, exact_count=2),
    }
    v31 = ModularPresto(_make_config())
    opt31 = torch.optim.Adam(v31.parameters(), lr=1e-2)
    # Take 2 steps on v3.1 so DirectPocketBilinearHead weights are non-zero & distinct across I/II
    for _ in range(2):
        train_step(v31, opt31, rows, scales=scales)

    ckpt_path = tmp_path / "v31.pt"
    save_checkpoint(ckpt_path, v31, scales)

    v32 = ModularPresto(
        _make_config(
            direct_pocket_bilinear_shared=True,
            imgt_pocket_allele_encoder=True,
            ms_elution_alkylation_delta=True,
            bulk_digest_boundary_only=True,
            elution_flank_cnn_w12=True,
            tcell_thymic_tolerance=True,
        )
    )
    v32._thymic_index = HumanThymicIndex.from_sequences(["MAAAAAGILGFVFTLZZZZZ"])
    initialize_from_checkpoint(v32, ckpt_path, allow_interaction_expansion=True)

    # Verify exact step-0 warm-start equivalence on pmhc, elution, and tcell endpoints!
    v31.eval()
    v32.eval()
    non_bulk = [r for r in rows if r.endpoint != "bulk_observation"]
    with torch.no_grad():
        out31 = v31(non_bulk)
        out32 = v32(non_bulk)
    for r, o1, o2 in zip(non_bulk, out31, out32, strict=True):
        diff = abs(float(o1.value) - float(o2.value))
        assert diff < 1e-4, f"Step-0 warm-start drift on {r.observation_id}: {diff}"

    # Verify real train_step succeeds with v3.2 losses (elution_delta L2 + bulk decorr + flank drop)
    opt32 = torch.optim.AdamW(v32.parameters(), lr=1e-3)
    res = train_step(
        v32,
        opt32,
        rows,
        scales=scales,
        ms_elution_delta_l2_weight=0.002,
        processing_bulk_decorr_weight=0.5,
        flank_dropout_prob=0.1,
    )
    assert "ms_elution_delta_l2" in res["loss_parts"]
    assert res["loss_parts"]["primary"] >= 0.0

    # Verify gradient flow reached all 6 new modules!
    for prefix in (
        "direct_pocket_bilinear.shared_pep_u",
        "direct_pocket_bilinear.shared_mhc_v",
        "imgt_pocket_allele_encoder.mlp.5.weight",
        "ms_elution_alkylation.biophys.3.weight",
        "ms_elution_alkylation.elution_delta.3.weight",
        "boundary_digest.term_emb.weight",
        "elution_flank_cnn.readout.I.6.weight",
        "elution_flank_cnn.readout.II.6.weight",
        "tcell_staged_head.thymic_theta_raw.I",
        "tcell_staged_head.thymic_theta_raw.II",
    ):
        assert prefix in v32.trained_parameters, f"No gradient update recorded for {prefix}"

    # Verify save_checkpoint -> load_checkpoint roundtrip preserves exact v3.2 config & predictions
    ckpt32 = tmp_path / "v32.pt"
    save_checkpoint(ckpt32, v32, scales)
    reloaded, _, _ = load_checkpoint(ckpt32, device="cpu")
    reloaded._thymic_index = v32._thymic_index
    assert reloaded.config.direct_pocket_bilinear_shared is True
    assert reloaded.config.imgt_pocket_allele_encoder is True
    assert reloaded.config.ms_elution_alkylation_delta is True
    assert reloaded.config.bulk_digest_boundary_only is True
    assert reloaded.config.elution_flank_cnn_w12 is True
    assert reloaded.config.tcell_thymic_tolerance is True
    v32.eval()
    reloaded.eval()
    with torch.no_grad():
        for o_orig, o_rel in zip(v32(rows), reloaded(rows), strict=True):
            assert abs(float(o_orig.value) - float(o_rel.value)) < 1e-5


def test_v32_mechanistic_invariants_alkylation_and_thymic_monotonicity():
    torch.manual_seed(11)
    model = ModularPresto(
        _make_config(
            direct_pocket_bilinear_shared=True,
            imgt_pocket_allele_encoder=True,
            ms_elution_alkylation_delta=True,
            bulk_digest_boundary_only=True,
            elution_flank_cnn_w12=True,
            tcell_thymic_tolerance=True,
        )
    )
    model._thymic_index = HumanThymicIndex.from_sequences(["MAAAAAGILGFVFTLZZZZZ"])

    # 1. Perturb elution_delta: must shift elution ms_response, NEVER bulk_observation!
    with torch.no_grad():
        model.ms_elution_alkylation.elution_delta[-1].bias.fill_(-2.5)
    mhc_i = (MHCInput(groove1=_G1_I, groove2=_G2_I, mhc_class="I"),)
    elut_row = Observation(
        observation_id="e1",
        endpoint="elution_observation",
        source="test",
        peptide="CLVCDDDCR",
        mhc=mhc_i,
        split="validation",
    )
    bulk_row = Observation(
        observation_id="b1",
        endpoint="bulk_observation",
        source="test",
        peptide="CLVCDDDCR",
        mhc=(),
        context=Context(enzyme="trypsin"),
        split="validation",
    )
    model.eval()
    with torch.no_grad():
        o_e, o_b = model([elut_row, bulk_row])
    assert abs(float(o_e.components["ms_response"] - o_b.components["ms_response"]) - (-2.5)) < 1e-4
    assert "ms_elution_delta" in o_e.diagnostics
    assert "ms_elution_delta" not in o_b.diagnostics

    # 2. Strict affinity context/flank invariance (pmhc never invokes flank CNN or MS delta!)
    ic50_plain = Observation(
        observation_id="a1",
        endpoint="ic50",
        source="test",
        peptide="GILGFVFTL",
        mhc=mhc_i,
        split="validation",
    )
    ic50_flank = Observation(
        observation_id="a2",
        endpoint="ic50",
        source="test",
        peptide="GILGFVFTL",
        mhc=mhc_i,
        context=Context(source_n="WWWWWWWWWWWW", source_c="KKKKKKKKKKKK"),
        split="validation",
    )
    with torch.no_grad():
        model.elution_flank_cnn.readout["I"][-1].weight.fill_(0.5)
        oa1, oa2 = model([ic50_plain, ic50_flank])
    assert abs(float(oa1.value) - float(oa2.value)) == 0.0

    # 3. Monotonic negative thymic selection: raising thymic_theta_raw boosts foreign over self!
    tc_self = Observation(
        observation_id="ts",
        endpoint="tcell_response",
        source="test",
        peptide="GILGFVFTL",
        mhc=mhc_i,
        split="validation",
    )
    tc_foreign = Observation(
        observation_id="tf",
        endpoint="tcell_response",
        source="test",
        peptide="WYHMQCWDK",
        mhc=mhc_i,
        split="validation",
    )
    with torch.no_grad():
        model.tcell_staged_head.thymic_theta_raw["I"].zero_()
        os0, of0 = model([tc_self, tc_foreign])
        model.tcell_staged_head.thymic_theta_raw["I"].fill_(1.0)
        os1, of1 = model([tc_self, tc_foreign])
    # Self peptide has foreign=(0,0,0,0) -> delta == 0.0; foreign peptide -> delta > 1.0!
    self_diff = abs(
        float(os1.components["tcell_recognition"]) - float(os0.components["tcell_recognition"])
    )
    assert self_diff < 1e-6
    assert (
        float(of1.components["tcell_recognition"])
        > float(of0.components["tcell_recognition"]) + 1.0
    )
