"""Check the report independently against the stored input receipts."""

import csv
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
report = runpy.run_path(str(HERE / "compare.py"))
exposure = report["exposure"]


def test_matching_counts():
    a, b = exposure("G1", 2000), exposure("K0", 1000)
    assert (a["typed_I"], a["typed_II"]) == (1452225, 595775)
    assert (b["typed_I"], b["typed_II"]) == (1147000, 860000)
    for x in (a, b):
        assert x["quant_II"] == 532000
        assert x["apc_deltas"] == 64000
        assert x["stability"] == 164000
        assert x["all_est"] - x["direct_est"] == 304000
    assert a["all_est"] - b["all_est"] == 52000
    assert a["structure"] == 2 * b["structure"] == 32000


def test_different_negative_policies_are_excluded():
    totals = [exposure(x, 500)["all_est"] for x in ("J0", "J1", "J2")]
    assert len(set(totals)) == 1
    assert exposure("K0", 500)["fast"] == 1475 * 500
    assert exposure("G1", 500)["fast"] == 737 * 500


def test_truncated_primary_batch_and_cadence():
    g = exposure("G1", 2972)
    assert g["typed_I"] + g["typed_II"] == 2971 * 1024 + 71
    assert g["aux_batches"] == 743
    assert exposure("K0", 500)["aux_batches"] == 125
    assert exposure("L0", 500)["aux_batches"] == 250
    assert exposure("K4", 500)["nk"] == 0
    assert exposure("J1", 250)["aux_batches"] == 63


def test_interpolations_in_range():
    with (HERE.parent / "results/aligned.csv").open() as f:
        matches = list(csv.DictReader(f))
    expected = {(arm, "500") for arm in ("J7", "K0", "K1", "K2", "K3", "K4", "L0")}
    expected.add(("K0", "1000"))
    assert len(matches) == 2 * len(expected)
    for basis in ("all_est", "direct_est"):
        assert {(r["arm"], r["step"]) for r in matches if r["counting"] == basis} == expected
    for r in matches:
        assert int(r["G1_from"]) <= float(r["G1_step_est"]) <= int(r["G1_to"])
        assert int(r["G1_to"]) - int(r["G1_from"]) == 500
    assert {r["G1_step_est"] for r in matches if r["arm"] == "K0" and r["step"] == "1000"} == {
        "1986.9",
        "1986.4",
    }
