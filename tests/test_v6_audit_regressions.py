"""Regression test suite for all 11 Codex audit findings on PR #202 (#203–#213)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest
import torch

from presto.data.assay_measurement import AssayMethod, AssayTrack
from presto.data.hitlist_v6_adapter import (
    adapt_proteometools_ms1_rows,
    adapt_proteasome_or_mapp_rows,
)
from presto.data.modular import Context, MHCInput, Observation
from presto.data.tcell_assay import TCellTrack
from presto.models.presto_v6 import PrestoV6, PrestoV6Config
from presto.training.famo import FAMOBalancer
from presto.training.train_v6 import compute_v6_batch_loss, train_step_v6


def _load_script(name: str) -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"presto_test_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plot_v6 = _load_script("plot_v6_scaling")
runner_v6 = _load_script("runplz_presto_v6")

# Deterministic synthetic 4-domain MHC fixtures
_G1_I = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDLGTLRGYYNQSEA"
_G2_I = "GSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ"
_G1_I_SAME16 = _G1_I[:16] + "WWWWWWWWWWWWWWWW" + _G1_I[32:]
_G2_I_ALT = "GSHTVQRMYGCDVGSD" + "CCCCCCCCCCCCCCCC" + _G2_I[32:]
_S1_I = (
    "RTDPPKTHMTHHPISDHEATLRCWALGFYPAEITLTWQRDGEDQTQD"
    "TELVETRPAGDGTFQKWAAVVVPSGEEQRYTCHVQHEGLPKPLTLRWEP"
)
_S2_I = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEH"
    "SDLSFSKDWSFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)

_G1_II = "IKEEHVIIQAEFYLNPDQSGEFMFDFDGDEIFHVDMAKKETVWRLEEFGRFASFEAQGALANIAVDKANLEIMTKRSNYTPITN"
_G2_II = (
    "GDTRPRFLWQLKFECHFFNGTERVRLLERCIYNQEESVRFDSDVGEY"
    "RAVTELGRPDAEYWNSQKDLLEQRRAAVDTYCRHNYGVGESFTVQRRV"
)
_S1_II = (
    "VPPEVTVLTNSPVELREPNVLICFIDKFTPPVVNVTWLRNGKPVTTGV"
    "SETVFLPREDHLFRKFHYLPFLPSTEDVYDCRVEHWGLDEPLLKHWEF"
)
_S2_II = (
    "EPKVTVYPSKTQPLQHHNLLVCSVSGFYPGSIEVRWFRNGQEEKAGVV"
    "STGLIQNGDWTFQTLVMLETVPRSGEVYTCQVEHPSVTSPLTVEWRA"
)


def _mini_v6(**kwargs: Any) -> PrestoV6:
    torch.manual_seed(7)
    cfg = PrestoV6Config(
        d_model=32,
        n_layers=1,
        n_heads=4,
        d_ff=64,
        dropout=0.0,
        pocket_rank=8,
        pocket_hidden=32,
        apc_dim=16,
        **kwargs,
    )
    return PrestoV6(cfg)


def _mhc1(with_stalks: bool = True, species: str = "Homo sapiens") -> MHCInput:
    return MHCInput(
        groove1=_G1_I,
        groove2=_G2_I,
        stalk1=_S1_I if with_stalks else None,
        stalk2=_S2_I if with_stalks else None,
        mhc_class="I",
        species1=species,
        species2=species,
    )


def _mhc2(with_stalks: bool = True, species: str = "Homo sapiens") -> MHCInput:
    return MHCInput(
        groove1=_G1_II,
        groove2=_G2_II,
        stalk1=_S1_II if with_stalks else None,
        stalk2=_S2_II if with_stalks else None,
        mhc_class="II",
        species1=species,
        species2=species,
    )


# ---------------------------------------------------------------------------
# Issue #203: Canonical Part B PPV reader + loud validation on malformed suite
# ---------------------------------------------------------------------------
def test_part_b_fingerprints_resolved_inputs_and_rejects_missing_domains(monkeypatch) -> None:
    from presto.data import ectodomain

    # Simulate an unavailable lookup, including the partial Class I fallback.
    monkeypatch.setattr(ectodomain, "ensure_4domain_mhc", lambda m: m)
    suite = {"class_I_alleles": ["a", "b"], "class_II_alleles": ["c"]}
    complete = dict(groove1=_G1_I, groove2=_G2_I, stalk1=_S1_I, stalk2=_S2_I)
    cat = {
        "I": {"a": complete.copy(), "b": complete.copy()},
        "II": {"c": dict(groove1=_G1_II, groove2=_G2_II, stalk1=_S1_II, stalk2=_S2_II)},
    }
    resolved, digest = runner_v6.resolve_part_b_inputs(suite, cat)
    assert resolved["I"]["a"].stalk1 == _S1_I
    suite["class_I_alleles"].reverse()
    assert runner_v6.resolve_part_b_inputs(suite, cat)[1] == digest
    cat["I"]["a"]["stalk1"] = _S1_I[:-1]
    assert runner_v6.resolve_part_b_inputs(suite, cat)[1] != digest
    del cat["I"]["a"]["stalk1"]
    with pytest.raises(ValueError, match="Incomplete Part B domains for a"):
        runner_v6.resolve_part_b_inputs(suite, cat)


def test_issue_203_part_b_ppv_perfect_ranker_and_malformed_rejection() -> None:
    allele_cat = {
        "I": {"HLA-A*02:01": {"groove1": _G1_I, "groove2": _G2_I}},
        "II": {"HLA-DRB1*01:01": {"groove1": _G1_II, "groove2": _G2_II}},
    }
    suite = {
        "class_I_alleles": ["HLA-A*02:01"],
        "class_II_alleles": ["HLA-DRB1*01:01"],
        "positives": {
            "I": [{"allele": "HLA-A*02:01", "peptide": "GILGFVFTL"}],
            "II": [{"allele": "HLA-DRB1*01:01", "peptide": "PKYVKQNTLKLAT"}],
        },
        "decoy_pools": {
            "I": [
                {
                    "peptide": f"AAAAA{i:04d}".replace("0", "A")
                    .replace("1", "C")
                    .replace("2", "D")
                    .replace("3", "E")
                    .replace("4", "F")
                    .replace("5", "G")
                    .replace("6", "H")
                    .replace("7", "I")
                    .replace("8", "K")
                    .replace("9", "L")
                }
                for i in range(999)
            ],
            "II": [
                {
                    "peptide": f"GGGGGGGGG{i:04d}".replace("0", "A")
                    .replace("1", "C")
                    .replace("2", "D")
                    .replace("3", "E")
                    .replace("4", "F")
                    .replace("5", "G")
                    .replace("6", "H")
                    .replace("7", "I")
                    .replace("8", "K")
                    .replace("9", "L")
                }
                for i in range(999)
            ],
        },
    }

    class _PerfectRankerStub:
        def eval(self) -> None:
            pass

        def forward_batch(self, rows: list[Observation], **_: Any) -> dict[str, Any]:
            scores = torch.tensor(
                [10.0 if r.observation_id.startswith("p:") else -10.0 for r in rows],
                dtype=torch.float32,
            )
            return {
                "row_log_n_surface": scores,
                "q4": {"ms_observation": scores},
                "primary_values": scores,
                "row_best_cand": [0] * len(rows),
                "row_best_q0_cand": [0] * len(rows),
            }

    res = runner_v6.evaluate_v6_suites(
        _PerfectRankerStub(),
        aff_val=[],
        hl_val=[],
        tc_val=[],
        ppv_suite=suite,
        allele_cat=allele_cat,
        step_num=10,
        include_999=True,
        val_history=[{"step": 1}],
    )
    assert res["ppv_mhc_sha256"] == runner_v6.resolve_part_b_inputs(suite, allele_cat)[1]
    with pytest.raises(ValueError, match="resolved MHC inputs changed"):
        runner_v6.evaluate_v6_suites(
            _PerfectRankerStub(),
            aff_val=[],
            hl_val=[],
            tc_val=[],
            ppv_suite=suite,
            allele_cat=allele_cat,
            step_num=20,
            val_history=[{"ppv_mhc_sha256": "different"}],
        )
    for key in (
        "ppv_1to99_I_pres",
        "ppv_1to99_I_ms",
        "ppv_1to99_II_pres",
        "ppv_1to99_II_ms",
        "ppv_1to999_I_pres",
        "ppv_1to999_I_ms",
        "ppv_1to999_II_pres",
        "ppv_1to999_II_ms",
    ):
        assert res[key] == pytest.approx(1.0), f"{key}={res[key]}"
    assert res["ppv_eval_counts"]["1to999_I"] == {
        "n_alleles": 1,
        "n_pos": 1,
        "n_dec": 999,
        "max_cutoff_ties": 1,
    }
    assert res["ppv_eval_counts"]["1to999_II"] == {
        "n_alleles": 1,
        "n_pos": 1,
        "n_dec": 999,
        "max_cutoff_ties": 1,
    }

    # Malformed suite must fail loudly instead of silently returning 0.0
    with pytest.raises(ValueError, match="Malformed Part B suite"):
        runner_v6.evaluate_v6_suites(
            _PerfectRankerStub(),
            aff_val=[],
            hl_val=[],
            tc_val=[],
            ppv_suite={"1to99": {"I": {}}},
            allele_cat=allele_cat,
            step_num=10,
            include_999=False,
        )


# ---------------------------------------------------------------------------
# Issue #204: Exact microbatch parity (FAMO, denominators, InfoNCE, gradients)
# ---------------------------------------------------------------------------
def test_issue_204_microbatch_exact_parity_famo_infonce_and_gradients() -> None:
    mhc = _mhc1()
    rows = [
        Observation(
            observation_id="el_pos_1",
            source="ms",
            endpoint="elution_observation",
            peptide="GILGFVFTL",
            mhc=(mhc,),
            value=1,
            unit="binary",
        ),
        Observation(
            observation_id="el_neg_1",
            source="ms",
            endpoint="elution_observation",
            peptide="AAAAAAAAAAAAA",  # longer than positive -> spans lengths!
            mhc=(mhc,),
            value=0,
            unit="binary",
            provenance={"parent_observation_id": "el_pos_1"},
        ),
        Observation(
            observation_id="aff_1",
            source="iedb",
            endpoint="ic50",
            peptide="NLVPMVATV",
            mhc=(mhc,),
            value=10.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod("purified", "competitive", "radioactivity", "verified"),
            provenance={"study_id": "S1"},
        ),
        Observation(
            observation_id="aff_2",
            source="iedb",
            endpoint="ic50",
            peptide="GGGGGGGGGGGGGG",  # longer than aff_1 -> spans lengths!
            mhc=(mhc,),
            value=5000.0,
            unit="nM",
            qualifier="=",
            assay_method=AssayMethod("purified", "competitive", "radioactivity", "verified"),
            provenance={"study_id": "S1"},
        ),
    ]

    def _run_step(
        cap: int, priors: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, torch.Tensor], dict[str, float]]:
        m = _mini_v6()
        m.eval()  # dropout=0.0 already, deterministic
        opt = torch.optim.SGD(m.parameters(), lr=0.0)  # capture exact gradients
        famo = FAMOBalancer(prior_weights=priors, lr=0.1, gamma=0.005)
        met = train_step_v6(
            m,
            opt,
            rows,
            neg_focal_gamma=0.0,
            elution_listwise_weight=0.25,
            quant_pairwise_weight=0.35,
            micro_batch_max_rows=cap,
            famo_balancer=famo,
        )
        grads = {k: p.grad.detach().clone() for k, p in m.named_parameters() if p.grad is not None}
        return met, grads, famo.weights()

    priors_a = {"elution": 0.60, "affinity": 0.15, "stability": 0.15, "tcell": 0.10}
    priors_b = {"elution": 0.15, "affinity": 0.60, "stability": 0.15, "tcell": 0.10}
    m0, g0, fw0 = _run_step(0, priors_a)
    m1, g1, fw1 = _run_step(1, priors_a)
    m2, g2, fw2 = _run_step(2, priors_a)

    for mc, gc, fwc in ((m1, g1, fw1), (m2, g2, fw2)):
        assert mc["loss_total"] == pytest.approx(m0["loss_total"], abs=1e-5)
        assert mc["loss_elution"] == pytest.approx(m0["loss_elution"], abs=1e-5)
        assert mc["loss_elution_infonce"] == pytest.approx(m0["loss_elution_infonce"], abs=1e-5)
        assert mc["loss_affinity"] == pytest.approx(m0["loss_affinity"], abs=1e-5)
        assert mc["infonce_bags"] == m0["infonce_bags"] == 1.0
        assert mc["aff_rank_groups"] == m0["aff_rank_groups"] == 1.0
        for fam in fw0:
            assert fwc[fam] == pytest.approx(fw0[fam], abs=1e-6)
        for k in g0:
            assert torch.allclose(gc[k], g0[k], atol=1e-5, rtol=1e-4), f"grad mismatch on {k}"

    # Verify FAMO prior change shifts gradients identically at cap=0 and cap=1!
    mb0, gb0, _ = _run_step(0, priors_b)
    mb1, gb1, _ = _run_step(1, priors_b)
    assert abs(mb0["loss_total"] - m0["loss_total"]) > 1e-3
    assert mb1["loss_total"] == pytest.approx(mb0["loss_total"], abs=1e-5)
    for k in gb0:
        assert torch.allclose(gb1[k], gb0[k], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# Issue #205: Inclusive bounds (<=, >=) and canonical unit conversions
# ---------------------------------------------------------------------------
def test_issue_205_censoring_inclusive_bounds_and_unit_conversion() -> None:
    mhc = _mhc1()

    class _ConstStub:
        def __init__(self, val: float) -> None:
            self.val = val
            self.p = torch.nn.Parameter(torch.tensor(val))

        def forward_batch(self, rows: list[Observation], **_: Any) -> dict[str, Any]:
            n = len(rows)
            return {
                "primary_values": self.p.expand(n),
                "dock_unique": {},
                "row_best_q0_cand": [0] * n,
                "cand_mhc4d_ids": [0] * n,
            }

    def _loss(obs_list: list[Observation], pred: float) -> tuple[float, dict[str, float]]:
        loss, met = compute_v6_batch_loss(_ConstStub(pred), obs_list, quant_pairwise_weight=0.25)  # type: ignore[arg-type]
        return float(loss.item()), met

    r_nm = Observation(
        "1", "s", "ic50", "GILGFVFTL", (mhc,), value=1000.0, unit="nM", qualifier="="
    )
    r_um = Observation("2", "s", "ic50", "GILGFVFTL", (mhc,), value=1.0, unit="uM", qualifier="=")
    r_gt = Observation(
        "3", "s", "ic50", "GILGFVFTL", (mhc,), value=1000.0, unit="nM", qualifier=">"
    )
    r_ge = Observation(
        "4", "s", "ic50", "GILGFVFTL", (mhc,), value=1000.0, unit="nM", qualifier=">="
    )
    r_le = Observation(
        "5", "s", "ic50", "GILGFVFTL", (mhc,), value=1000.0, unit="nM", qualifier="<="
    )
    r_hl_min = Observation(
        "6", "s", "half_life", "GILGFVFTL", (mhc,), value=60.0, unit="min", qualifier="="
    )
    r_hl_hr = Observation(
        "7", "s", "half_life", "GILGFVFTL", (mhc,), value=1.0, unit="h", qualifier="="
    )

    assert _loss([r_nm], 3.0)[0] == pytest.approx(0.0, abs=1e-6)
    assert _loss([r_um], 3.0)[0] == pytest.approx(0.0, abs=1e-6)
    assert _loss([r_gt], 4.0)[0] == pytest.approx(0.0, abs=1e-6)
    assert _loss([r_ge], 4.0)[0] == pytest.approx(0.0, abs=1e-6)
    assert _loss([r_le], 2.0)[0] == pytest.approx(0.0, abs=1e-6)
    # Bound violations must incur positive loss!
    assert _loss([r_ge], 2.0)[0] > 0.5
    assert _loss([r_le], 4.0)[0] > 0.5
    # Stability unit equivalence (60 min == 1 h -> log10(60) = 1.77815)
    assert _loss([r_hl_min], 1.0)[0] == pytest.approx(_loss([r_hl_hr], 1.0)[0], abs=1e-6)
    # Inclusive bounds must NOT enter exact-only pairwise ranking!
    r_ge_s = Observation(
        "8",
        "s",
        "ic50",
        "GILGFVFTL",
        (mhc,),
        value=10.0,
        unit="nM",
        qualifier=">=",
        provenance={"study_id": "S1"},
    )
    r_le_s = Observation(
        "9",
        "s",
        "ic50",
        "NLVPMVATV",
        (mhc,),
        value=10000.0,
        unit="nM",
        qualifier="<=",
        provenance={"study_id": "S1"},
    )
    _, met_cens = _loss([r_ge_s, r_le_s], 2.0)
    assert "aff_rank_groups" not in met_cens


# ---------------------------------------------------------------------------
# Issue #206: Collision-safe ranking keys & parent-scoped InfoNCE
# ---------------------------------------------------------------------------
def test_issue_206_collision_safe_ranking_keys_and_study_scope() -> None:
    mhc_a = MHCInput(groove1=_G1_I, groove2=_G2_I, mhc_class="I")
    mhc_b_same16 = MHCInput(groove1=_G1_I_SAME16, groove2=_G2_I, mhc_class="I")

    class _ConstStub:
        def __init__(self, val: float = 2.0) -> None:
            self.p = torch.nn.Parameter(torch.tensor(val))

        def forward_batch(self, rows: list[Observation], **_: Any) -> dict[str, Any]:
            n = len(rows)
            return {
                "primary_values": self.p.expand(n),
                "dock_unique": {},
                "row_best_q0_cand": [0] * n,
                "cand_mhc4d_ids": [0] * n,
            }

    # 1. Same source, DIFFERENT study_id -> zero pairwise ranking!
    r1 = Observation(
        "a1",
        "iedb",
        "ic50",
        "GILGFVFTL",
        (mhc_a,),
        value=10.0,
        unit="nM",
        qualifier="=",
        provenance={"study_id": "ST1"},
    )
    r2 = Observation(
        "a2",
        "iedb",
        "ic50",
        "NLVPMVATV",
        (mhc_a,),
        value=1000.0,
        unit="nM",
        qualifier="=",
        provenance={"study_id": "ST2"},
    )
    loss_diff_st, m_diff_st = compute_v6_batch_loss(
        _ConstStub(2.0), [r1, r2], quant_pairwise_weight=0.25
    )  # type: ignore[arg-type]
    assert "aff_rank_groups" not in m_diff_st
    assert float(loss_diff_st.item()) == pytest.approx(0.75, abs=1e-5)

    # 2. Missing study_id -> zero pairwise ranking!
    r1_nost = Observation(
        "b1", "iedb", "ic50", "GILGFVFTL", (mhc_a,), value=10.0, unit="nM", qualifier="="
    )
    r2_nost = Observation(
        "b2", "iedb", "ic50", "NLVPMVATV", (mhc_a,), value=1000.0, unit="nM", qualifier="="
    )
    _, m_nost = compute_v6_batch_loss(
        _ConstStub(2.0), [r1_nost, r2_nost], quant_pairwise_weight=0.25
    )  # type: ignore[arg-type]
    assert "aff_rank_groups" not in m_nost

    # 3. Distinct groove1 sharing 16-char prefix -> zero pairwise ranking!
    r_pref1 = Observation(
        "c1",
        "iedb",
        "ic50",
        "GILGFVFTL",
        (mhc_a,),
        value=10.0,
        unit="nM",
        qualifier="=",
        provenance={"study_id": "ST1"},
    )
    r_pref2 = Observation(
        "c2",
        "iedb",
        "ic50",
        "NLVPMVATV",
        (mhc_b_same16,),
        value=1000.0,
        unit="nM",
        qualifier="=",
        provenance={"study_id": "ST1"},
    )
    _, m_pref = compute_v6_batch_loss(
        _ConstStub(2.0), [r_pref1, r_pref2], quant_pairwise_weight=0.25
    )  # type: ignore[arg-type]
    assert "aff_rank_groups" not in m_pref

    # 4. True matched pair (full groove1+groove2, same study) -> 1 pairwise group!
    r_m2 = Observation(
        "d2",
        "iedb",
        "ic50",
        "NLVPMVATV",
        (mhc_a,),
        value=1000.0,
        unit="nM",
        qualifier="=",
        provenance={"study_id": "ST1"},
    )
    _, m_ok = compute_v6_batch_loss(_ConstStub(2.0), [r1, r_m2], quant_pairwise_weight=0.25)  # type: ignore[arg-type]
    assert m_ok["aff_rank_groups"] == 1.0

    # 5. Elution InfoNCE: unrelated parent bags sharing groove prefixes -> zero InfoNCE!
    ep = Observation(
        "bag_1", "ms", "elution_observation", "GILGFVFTL", (mhc_a,), value=1, unit="binary"
    )
    en_other = Observation(
        "neg_other",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_b_same16,),
        value=0,
        unit="binary",
        provenance={"parent_observation_id": "bag_2"},
    )
    _, m_no_nce = compute_v6_batch_loss(
        _ConstStub(0.0), [ep, en_other], elution_listwise_weight=0.25
    )  # type: ignore[arg-type]
    assert "loss_elution_infonce" not in m_no_nce

    # Matched parent_observation_id + full MHC -> InfoNCE active!
    en_match = Observation(
        "neg_1",
        "ms",
        "elution_observation",
        "NLVPMVATV",
        (mhc_a,),
        value=0,
        unit="binary",
        provenance={"parent_observation_id": "bag_1"},
    )
    _, m_yes_nce = compute_v6_batch_loss(
        _ConstStub(0.0), [ep, en_match], elution_listwise_weight=0.25
    )  # type: ignore[arg-type]
    assert m_yes_nce["infonce_bags"] == 1.0
    assert m_yes_nce["loss_elution_infonce"] == pytest.approx(float(np.log(2.0)), abs=1e-5)


# ---------------------------------------------------------------------------
# Issue #207: Q0 and multimer bag readout strictly invariant to Q3 surface order
# ---------------------------------------------------------------------------
def test_issue_207_q0_and_multimer_bag_readout_invariant_to_q3() -> None:
    model = _mini_v6().eval()
    m1 = MHCInput(groove1=_G1_I, groove2=_G2_I, mhc_class="I")
    m2 = MHCInput(groove1=_G1_I_SAME16, groove2=_G2_I_ALT, mhc_class="I")
    obs_mm = Observation(
        "mm_bag",
        "tcell",
        "tcell_response",
        "GILGFVFTL",
        (m1, m2),
        tcell_track=TCellTrack("pmhc_multimer", "multimer_binding", "multimer"),
        context=Context(delivery="preformed_pmhc"),
    )
    obs_ic = Observation("ic_bag", "aff", "ic50", "GILGFVFTL", (m1, m2))

    orig_fb = model.loading_surface.forward_batch

    def _run_with_q3(surf_vals: list[float]) -> tuple[dict[str, Any], list[Any]]:
        def _stub(*args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
            out = orig_fb(*args, **kwargs)
            t = torch.tensor(
                surf_vals * (out["log_n_surface"].numel() // 2), dtype=out["log_n_surface"].dtype
            )
            return {**out, "log_n_surface": t}

        model.loading_surface.forward_batch = _stub  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                fb = model.forward_batch([obs_mm, obs_ic], compute_receptors=False)
                pub = model.forward([obs_mm, obs_ic], compute_receptors=False)
            return fb, pub
        finally:
            model.loading_surface.forward_batch = orig_fb  # type: ignore[method-assign]

    fb_a, pub_a = _run_with_q3([5.0, -5.0])
    fb_b, pub_b = _run_with_q3([-5.0, 5.0])

    assert torch.allclose(fb_a["primary_values"], fb_b["primary_values"], atol=1e-6)
    assert torch.allclose(
        pub_a[0].q0_biophysics["log10_kd"], pub_b[0].q0_biophysics["log10_kd"], atol=1e-6
    )
    assert torch.allclose(
        pub_a[0].q5_effector_and_tcell["tcell_multimer_binding"],
        pub_b[0].q5_effector_and_tcell["tcell_multimer_binding"],
        atol=1e-6,
    )
    assert torch.allclose(pub_a[1].primary_value, pub_b[1].primary_value, atol=1e-6)
    assert len(pub_a[1].diagnostics["per_candidate_q0"]) == 2


# ---------------------------------------------------------------------------
# Issue #208: Batch-independent missing-stalk flags in trafficking & docking
# ---------------------------------------------------------------------------
def test_issue_208_batch_independent_missing_stalks_loading_and_docking() -> None:
    model = _mini_v6().eval()
    # Set nonzero readout weights & distinct route scales so any leakage shows up!
    with torch.no_grad():
        for mod in (model.loading_surface.trafficking.net, model.effector_tcell.docking.joint_mlp):
            for p in mod.parameters():
                p.copy_(torch.linspace(-0.2, 0.2, p.numel()).view_as(p))
        model.loading_surface.route_avail_scale.copy_(torch.tensor([0.2, 0.8, 1.5, 2.2, 0.5]))
        model.loading_surface.trafficking.missing_stalk1.fill_(0.3)
        model.loading_surface.trafficking.missing_stalk2.fill_(-0.3)
        model.effector_tcell.docking.missing_stalk1.fill_(-0.4)
        model.effector_tcell.docking.missing_stalk2.fill_(0.4)

    r_nostalk = Observation(
        "no_s", "s", "elution_observation", "GILGFVFTL", (_mhc1(with_stalks=False),)
    )
    r_partial = Observation(
        "part_s",
        "s",
        "elution_observation",
        "GILGFVFTL",
        (MHCInput(groove1=_G1_I, groove2=_G2_I, stalk1=_S1_I, stalk2=None, mhc_class="I"),),
    )
    r_full = Observation(
        "full_s", "s", "elution_observation", "NLVPMVATV", (_mhc1(with_stalks=True),)
    )

    with torch.no_grad():
        alone = model.forward([r_nostalk])[0]
        first = model.forward([r_nostalk, r_full])[0]
        last = model.forward([r_full, r_nostalk])[1]
        part_alone = model.forward([r_partial])[0]
        part_mixed = model.forward([r_full, r_partial, r_nostalk])[1]

    for other in (first, last):
        assert torch.allclose(
            alone.q3_surface_abundance["log_n_surface"],
            other.q3_surface_abundance["log_n_surface"],
            atol=1e-5,
        )
        assert torch.allclose(
            alone.q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"],
            other.q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"],
            atol=1e-5,
        )
    assert torch.allclose(
        part_alone.q3_surface_abundance["log_n_surface"],
        part_mixed.q3_surface_abundance["log_n_surface"],
        atol=1e-5,
    )
    assert torch.allclose(
        part_alone.q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"],
        part_mixed.q5_effector_and_tcell["receptor_docking"]["human_CD8"]["logit"],
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# Issue #209: Exogenous T-cell routing + host-species-exact receptor resolution
# ---------------------------------------------------------------------------
def test_issue_209_exogenous_tcell_routing_and_host_species_receptors() -> None:
    model = _mini_v6()
    m_mouse = _mhc1(with_stalks=True, species="Mus musculus")
    m_human = _mhc1(with_stalks=True, species="Homo sapiens")
    r_mouse_exog = Observation(
        "m_exog",
        "tcell",
        "tcell_response",
        "SIINFEKL",
        (m_mouse,),
        tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        context=Context(delivery="peptide", coreceptor="CD8"),
        value=1,
        unit="binary",
    )
    r_human_endog = Observation(
        "h_endog",
        "tcell",
        "tcell_response",
        "GILGFVFTL",
        (m_human,),
        tcell_track=TCellTrack("soluble_factor_release", "ifng_release", "elispot"),
        context=Context(delivery="endogenous", coreceptor="CD8"),
        value=1,
        unit="binary",
    )
    b = model.forward_batch([r_mouse_exog, r_human_endog], compute_receptors=True)
    # 1. Exogenous peptide row must select exogenous functional track (not endogenous!)
    exog_expected = b["q5_cands"]["tcell_values_exogenous"]["soluble_factor_release"][0]
    endog_val = b["q5_cands"]["tcell_values"]["soluble_factor_release"][0]
    assert torch.allclose(b["primary_values"][0], exog_expected, atol=1e-6)
    assert not torch.allclose(exog_expected, endog_val, atol=1e-4)
    # 2. Mixed human + mouse batch must resolve BOTH mouse_CD8/CD4 AND human_CD8/CD4
    assert "mouse_CD8" in b["dock_unique"] and "mouse_CD4" in b["dock_unique"]
    assert "human_CD8" in b["dock_unique"] and "human_CD4" in b["dock_unique"]
    # 3. Backprop on exogenous peptide row populates soluble_factor_release exog weight!
    model.zero_grad()
    loss, _ = compute_v6_batch_loss(model, [r_mouse_exog])
    loss.backward()
    exog_w = model.effector_tcell.family_exog_aff_w["soluble_factor_release"]
    assert exog_w.grad is not None
    assert abs(float(exog_w.grad.item())) > 1e-6


# ---------------------------------------------------------------------------
# Issue #210: Configured AssayTrack supervision & distinct endpoint evaluation
# ---------------------------------------------------------------------------
def test_issue_210_configured_assay_tracks_and_endpoint_eval() -> None:
    track = AssayTrack("ic50", "purified", "competitive", "fluorescence")
    model = _mini_v6(assay_tracks=(track,))
    with torch.no_grad():
        model.groove_physics.method_axis_bias["detector__fluorescence"].fill_(2.0)
        model.groove_physics.endpoint_bias["kd"].fill_(-3.0)

    r_fl = Observation(
        "ic_fl",
        "iedb",
        "ic50",
        "GILGFVFTL",
        (_mhc1(),),
        assay_method=AssayMethod("purified", "competitive", "fluorescence", "verified"),
        value=50.0,
        unit="nM",
        qualifier="=",
    )
    r_kd = Observation(
        "kd_row",
        "iedb",
        "kd",
        "GILGFVFTL",
        (_mhc1(),),
        value=50.0,
        unit="nM",
        qualifier="=",
    )
    b = model.forward_batch([r_fl, r_kd], compute_receptors=False)
    base_ic = b["q0_pairs"]["binding_assays"]["ic50"][0]
    track_ic = b["q0_pairs"]["binding_assays"][track.key][0]
    assert torch.allclose(track_ic, base_ic + 2.0, atol=1e-5)
    assert torch.allclose(b["primary_values"][0], track_ic, atol=1e-5)
    # Distinct endpoint sentinel: kd primary must match kd head (not ic50!)
    assert torch.allclose(
        b["primary_values"][1], b["q0_pairs"]["binding_assays"]["kd"][0], atol=1e-5
    )
    assert not torch.allclose(b["primary_values"][0], b["primary_values"][1], atol=1.0)

    model.zero_grad()
    loss, _ = compute_v6_batch_loss(model, [r_fl])
    loss.backward()
    grad_fl = model.groove_physics.method_axis_bias["detector__fluorescence"].grad
    assert grad_fl is not None and abs(float(grad_fl.item())) > 1e-6


# ---------------------------------------------------------------------------
# Issue #211: Collision-safe resume cache + exact full-state continuation
# ---------------------------------------------------------------------------
def test_issue_211_collision_safe_resume_and_exact_continuation(tmp_path: Path) -> None:
    class _FakeVol:
        def __init__(self, store: dict[str, bytes]) -> None:
            self.store = store

        def read_file(self, rel: str):
            yield self.store[rel]

    vol = _FakeVol({"run_a/last.pt": b"payload_A", "run_b/last.pt": b"payload_B"})
    stage = tmp_path / "stage"
    pa = runner_v6.fetch_volume_file_safe(vol, "vol", "run_a/last.pt", stage, force_refresh=True)
    pb = runner_v6.fetch_volume_file_safe(vol, "vol", "run_b/last.pt", stage, force_refresh=True)
    assert pa != pb
    assert pa.read_bytes() == b"payload_A"
    assert pb.read_bytes() == b"payload_B"
    # Updating remote file at same path must be picked up with force_refresh=True
    vol.store["run_a/last.pt"] = b"payload_A_v2"
    pa2 = runner_v6.fetch_volume_file_safe(vol, "vol", "run_a/last.pt", stage, force_refresh=True)
    assert pa2.read_bytes() == b"payload_A_v2"

    # Full continuation parity: 4 uninterrupted steps == 2 steps + save/restore + 2 steps
    pool = [
        Observation(
            f"o{i}",
            "s",
            "ic50",
            f"GILGFVF{chr(65 + i)}L",
            (_mhc1(),),
            value=10.0 * (i + 1),
            unit="nM",
        )
        for i in range(6)
    ]

    def _run_uninterrupted() -> tuple[list[str], float, dict[str, float], dict[str, torch.Tensor]]:
        torch.manual_seed(11)
        np.random.seed(11)
        rng = random.Random(11)
        m = _mini_v6()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        famo = FAMOBalancer(lr=0.1)
        sampled_ids: list[str] = []
        last_loss = 0.0
        for _ in range(4):
            batch = rng.sample(pool, 3)
            sampled_ids.extend(r.observation_id for r in batch)
            met = train_step_v6(m, opt, batch, famo_balancer=famo)
            last_loss = met["loss_total"]
        return (
            sampled_ids,
            last_loss,
            famo.weights(),
            {k: v.detach().clone() for k, v in m.state_dict().items()},
        )

    ids_full, loss_full, famo_full, sd_full = _run_uninterrupted()

    # Now split at step 2 -> save -> fresh model/opt/famo/rng -> restore -> steps 3..4
    torch.manual_seed(11)
    np.random.seed(11)
    rng1 = random.Random(11)
    m1 = _mini_v6()
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    famo1 = FAMOBalancer(lr=0.1)
    ids_split: list[str] = []
    for _ in range(2):
        batch = rng1.sample(pool, 3)
        ids_split.extend(r.observation_id for r in batch)
        train_step_v6(m1, opt1, batch, famo_balancer=famo1)
    ckpt_p = tmp_path / "cont.pt"
    runner_v6.save_v6_checkpoint(
        ckpt_p,
        step=2,
        run_id="r1",
        run_name="r1",
        size_preset="M_5.3M",
        model_config={},
        model=m1,
        optimizer=opt1,
        famo=famo1,
        rng=rng1,
        val_history=[{"step": 2}],
    )

    m2 = _mini_v6()
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
    famo2 = FAMOBalancer(lr=0.1)
    rng2 = random.Random(999)  # intentionally different seed before restore
    st_restored, vh_restored, _ = runner_v6.restore_v6_checkpoint(
        ckpt_p, model=m2, optimizer=opt2, famo=famo2, rng=rng2, device=torch.device("cpu")
    )
    assert st_restored == 2 and len(vh_restored) == 1
    last_loss_split = 0.0
    for _ in range(2):
        batch = rng2.sample(pool, 3)
        ids_split.extend(r.observation_id for r in batch)
        met = train_step_v6(m2, opt2, batch, famo_balancer=famo2)
        last_loss_split = met["loss_total"]

    assert ids_split == ids_full
    assert last_loss_split == pytest.approx(loss_full, abs=1e-5)
    assert famo2.weights() == pytest.approx(famo_full, abs=1e-6)
    for k in sd_full:
        assert torch.allclose(m2.state_dict()[k], sd_full[k], atol=1e-5)


# ---------------------------------------------------------------------------
# Issue #212: Immutable run_ids, duplicate conflict rejection & mean ± SD plots
# ---------------------------------------------------------------------------
def test_issue_212_immutable_run_ids_and_plot_replicates(tmp_path: Path) -> None:
    id_s = runner_v6.resolve_run_identity("V6", "S_2.6M", runner_v6.SIZE_PRESETS["S_2.6M"], 42)
    id_m = runner_v6.resolve_run_identity("V6", "M_5.3M", runner_v6.SIZE_PRESETS["M_5.3M"], 42)
    id_s2 = runner_v6.resolve_run_identity("V6", "S_2.6M", runner_v6.SIZE_PRESETS["S_2.6M"], 43)
    assert len({id_s, id_m, id_s2}) == 3

    # Exact Codex reproduction: two subdirs with same run_name, step=500, different param counts
    d1 = tmp_path / "run_small"
    d2 = tmp_path / "run_med"
    d1.mkdir()
    d2.mkdir()
    (d1 / "val_trajectory.jsonl").write_text(
        json.dumps(
            {
                "run_name": "V6_unified_6mod_scratch",
                "step": 500,
                "params": 2_500_000,
                "ppv_1to99_I_ms": 0.45,
            }
        )
        + "\n"
    )
    (d2 / "val_trajectory.jsonl").write_text(
        json.dumps(
            {
                "run_name": "V6_unified_6mod_scratch",
                "step": 500,
                "params": 5_500_000,
                "ppv_1to99_I_ms": 0.52,
            }
        )
        + "\n"
    )
    recs, _ = plot_v6.load_scaling_records([tmp_path])
    assert sorted(r["params"] for r in recs) == [2_500_000, 5_500_000]

    # Conflicting duplicate with same explicit run_id & step must raise ValueError
    d3 = tmp_path / "dup_conflict"
    d3.mkdir()
    (d3 / "val_trajectory.jsonl").write_text(
        json.dumps({"run_id": "same_id", "step": 500, "params": 2_500_000, "ppv_1to99_I_ms": 0.45})
        + "\n"
        + json.dumps(
            {"run_id": "same_id", "step": 500, "params": 2_500_000, "ppv_1to99_I_ms": 0.55}
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        plot_v6.load_scaling_records([d3])

    # Render all 4 figures with multiple seeds cleanly
    d_rep = tmp_path / "reps"
    (d_rep / "s1").mkdir(parents=True)
    (d_rep / "s2").mkdir(parents=True)
    (d_rep / "s1" / "val_trajectory.jsonl").write_text(
        json.dumps(
            {
                "run_id": "m_s1",
                "size_preset": "M_5.3M",
                "step": 500,
                "params": 5_300_000,
                "ppv_1to99_I_pres": 0.48,
                "ppv_1to99_I_ms": 0.50,
                "ic50_i": 0.74,
                "hl_clean74_rho": 0.34,
                "cd8_auc": 0.65,
            }
        )
        + "\n"
    )
    (d_rep / "s2" / "val_trajectory.jsonl").write_text(
        json.dumps(
            {
                "run_id": "m_s2",
                "size_preset": "M_5.3M",
                "step": 500,
                "params": 5_300_000,
                "ppv_1to99_I_pres": 0.52,
                "ppv_1to99_I_ms": 0.54,
                "ic50_i": 0.78,
                "hl_clean74_rho": 0.36,
                "cd8_auc": 0.67,
            }
        )
        + "\n"
    )
    rep_recs, rep_telem = plot_v6.load_scaling_records([d_rep])
    assert len(rep_recs) == 2
    figs = plot_v6.render_all_figures(rep_recs, rep_telem, tmp_path / "figs")
    assert len(figs) == 5 and all(p.is_file() and p.stat().st_size > 15_000 for p in figs)


# ---------------------------------------------------------------------------
# Issue #213: Adapter split preservation, strict binary parsing & protected guard
# ---------------------------------------------------------------------------
def test_issue_213_adapter_split_label_and_protected_guards() -> None:
    mixed = [
        {"peptide": "GILGFVFTL", "detected": "0", "split": "validation"},
        {"peptide": "NLVPMVATV", "detected": "1", "split": "test"},
    ]
    # Unannounced mixed splits raise ValueError
    with pytest.raises(ValueError, match="Mixed splits"):
        adapt_proteometools_ms1_rows(mixed)

    # With allow_mixed_splits=True, original splits preserved & "0" -> 0 (NOT 1!)
    out = adapt_proteometools_ms1_rows(mixed, allow_mixed_splits=True)
    assert [r.split for r in out] == ["validation", "test"]
    assert [r.value for r in out] == [0, 1]

    # Conflicting explicit split raises ValueError
    with pytest.raises(ValueError, match="Split conflict"):
        adapt_proteometools_ms1_rows(
            [{"peptide": "GILGFVFTL", "detected": 1, "split": "test"}], split="train"
        )

    # Ambiguous string binary label raises ValueError
    with pytest.raises(ValueError, match="Ambiguous string binary label"):
        adapt_proteasome_or_mapp_rows(
            [{"peptide": "GILGFVFTL", "detected": "maybe"}], split="train"
        )

    # Protected held-out I/L identity overlap on train raises (or drops when requested)
    prot = {"GLLGFVFTL"}  # I->L equivalent of GILGFVFTL
    with pytest.raises(ValueError, match="Protected held-out peptide identity"):
        adapt_proteometools_ms1_rows(
            [{"peptide": "GILGFVFTL", "detected": 1, "split": "train"}],
            protected_il_keys=prot,
        )
    dropped = adapt_proteometools_ms1_rows(
        [{"peptide": "GILGFVFTL", "detected": 1, "split": "train"}],
        protected_il_keys=prot,
        on_protected_overlap="drop",
    )
    assert dropped == []
