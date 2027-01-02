"""Extract aggregate validation metrics and batch receipts. No weight deserialization."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
META = json.loads((HERE / "launch.json").read_text())
KEYS = [
    "ppv_1to99_I_pres",
    "ppv_1to99_II_pres",
    "ic50_i",
    "ic50_ii",
    "hl_clean74_rho",
    "cd8_macro_auc",
]


def load_lines(content):
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def read_tar(archive, suffix):
    members = [m for m in archive if m.isfile() and m.name.endswith("/" + suffix)]
    assert len(members) == 1
    stream = archive.extractfile(members[0])
    assert stream is not None
    return stream.read()


def extract():
    results = {}
    references = {}
    journal = {}
    with tarfile.open(sys.argv[1]) as archive:
        val = read_tar(archive, "val_trajectory.jsonl")
        tel = read_tar(archive, "telemetry.jsonl")
        n = 0
        for step, record in enumerate(load_lines(read_tar(archive, "ligand_epoch.jsonl")), start=1):
            c = record["counts"]
            assert record["step"] == step and c["primary_positive"] == (1024 if step < 2972 else 71)
            assert (
                c["whole_protein_disjoint"] + c["same_protein_fallback"]
                == 2 * c["primary_positive"]
            )
            assert c["hard_mined_proteome"] == 2 * c["primary_positive"]
            assert (
                sum(
                    c[key]
                    for key in (
                        "whole_protein_disjoint",
                        "parent_length_proteome",
                        "unified_length_proteome",
                    )
                )
                == 8 * c["primary_positive"]
            )
            n += c["primary_positive"]
            assert sum(record["unique"]) == n
            if step % 500 == 0 or step == 2972:
                journal[step] = record["unique"]
        assert journal[2972] == [2157332, 885043]
    for wave, source in META["sources"].items():
        for arm, max_step in source["through"].items():
            path = ROOT / source["directory"]
            if arm != "G1":
                [trajectory] = path.glob(f"results/{arm}_*/val_trajectory.jsonl")
                val = trajectory.read_bytes()
                tel = trajectory.with_name("telemetry.jsonl").read_bytes()
            observations = [x for x in load_lines(tel) if x["step"] <= max_step]
            assert observations and all(
                "loss_dia_dda" not in x or not x["loss_dia_dda"] for x in observations
            )

            def distinct(key, source_rows=observations):
                return sorted({int(r[key]) for r in source_rows if key in r})

            trace = {
                "n": len(observations),
                "fast": distinct("fast_peptide_ms_n"),
                "qad": distinct("quant_allele_diff_pairs"),
                "nested": distinct("nested_reg_kl_pairs"),
                "apc": distinct("apc_contrast_pairs"),
                "k": distinct("sb_k_neg"),
                "assigned": sorted(
                    {
                        int(r.get("sb_hard_assigned", 0) + r.get("sb_fresh_assigned", 0))
                        for r in observations
                    }
                ),
                "replayed": distinct("sb_hard_assigned"),
            }
            scores = []
            for x in load_lines(val):
                if x["step"] > max_step:
                    continue
                board = x["sota_scoreboard"]
                for key in KEYS:
                    m = board["metrics"][key]
                    ref = [m["ref_tool"], m["ref_score"]]
                    assert references.setdefault(key, ref) == ref and x[key] == m['raw']
                regs = x["v16_structural_registers_val"]
                assert (regs['class1_n'], regs['class2_n']) == (70, 32)
                scores.append(
                    {
                        "step": x["step"],
                        "six": board["matched_6metric_avg_pct"],
                        **{k: x[k] for k in [*KEYS, "cd4_macro_auc"]},
                        "exact": round(102 * regs["combined_exact_acc"]),
                    }
                )
            assert scores[-1]["step"] == max_step
            results[arm] = {
                "wave": wave,
                "telemetry": trace,
                "scores": scores,
                "trajectory_sha256": hashlib.sha256(val).hexdigest(),
            }
    data = {"gcp_unique": journal, "references": references, "runs": results}
    (HERE / "receipts.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    extract()
