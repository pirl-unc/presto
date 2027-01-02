"""Frozen register readout comparison. No training or test-set access."""

from dataclasses import replace
from pathlib import Path
import random
import gzip
import hashlib
import json
import math
import platform
import subprocess
import time

import numpy as np
import torch

from presto.data.hitlist_v2_loader import load_hitlist_v2_structural_registers
from presto.data.modular import Observation, Context
from presto.models.presto_v8 import _extract_reg_info_cpu
from presto.scripts.eval_register_accuracy import _load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LEGACY = Path("artifacts/2026-12-25_presto-v14-unified/crystal-registers-v41.jsonl.gz")
V16 = Path.home() / ".hitlist/releases/v16"
BANK = Path("/tmp/presto_wave_g_raw")
WAVE_J = Path("experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/results")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def get_rows():
    with gzip.open(LEGACY, "rt") as src:
        old = [r for r in map(json.loads, src) if r["split"] == "train"]
    assert len(old) == 151
    ids = {r["provenance"]["pdb_id"].upper() for r in old}
    peps = {r["peptide"].replace("I", "L") for r in old}
    cores = {r["provenance"]["crystal_register"]["core_9mer"].replace("I", "L") for r in old}
    records = load_hitlist_v2_structural_registers(
        V16, splits=("validation",), allow_test_split=False
    )
    rows, meta = [], []
    for rec in records:
        assert rec.split == "validation"
        overlap = dict(
            pdb=rec.pdb_id.upper() in ids,
            peptide=rec.peptide.replace("I", "L") in peps,
            core=rec.core_9mer.replace("I", "L") in cores,
        )
        rows.append(
            Observation(
                observation_id=str(rec.register_id),
                source="structural_registers",
                endpoint="kd",
                peptide=rec.peptide,
                mhc=(rec.mhc,),
                value=100.0,
                unit="nM",
                context=Context(delivery="peptide"),
            )
        )
        meta.append(
            dict(
                id=rec.register_id,
                pdb=rec.pdb_id,
                mhc=rec.mhc_class,
                allele=rec.mhc_allele,
                length=len(rec.peptide),
                tether=rec.is_tethered,
                start=rec.core_start,
                width=len(rec.binding_span or rec.core_9mer) or min(9, len(rec.peptide)),
                overlap=overlap,
                filtered=not any(overlap.values()),
                cluster=hashlib.sha256(
                    (rec.core_9mer or rec.peptide).replace("I", "L").encode()
                ).hexdigest()[:16],
            )
        )
    print(
        "Validation",
        len(meta),
        "Class II after overlap screen",
        sum(x["filtered"] and x["mhc"] == "II" for x in meta),
        flush=True,
    )
    return rows, meta


def decode(candidates, row):
    start, width, p, energy = map(np.asarray, zip(*candidates, strict=True))
    assert np.isfinite(energy).all() and np.isfinite(p).all() and p.min() >= 0
    mass = float(p.sum())
    assert abs(mass - 1.0) < 0.02, mass
    p = p / mass
    best = int(p.argmax())
    starts = np.bincount(start, weights=p, minlength=row["length"])
    order = np.argsort(-starts, kind="stable")
    nine = np.flatnonzero(width == 9)
    given = row["start"]
    return dict(
        native=int(start[best]),
        span=int(width[best]),
        marginal=int(order[0]),
        median=int(np.searchsorted(starts.cumsum(), 0.5)),
        nine=int(start[nine[p[nine].argmax()]]) if len(nine) else None,
        center=max(0, (row["length"] - 9) // 2),
        top3=bool(given in order[:3] and starts[given] > 0),
        target_mass=float(starts[given]),
        max_mass=float(starts.max()),
        candidate_count=len(p),
        residual=abs(mass - 1.0),
        posterior=starts.tolist(),
    )


@torch.no_grad()
def predict(model, rows, meta, bf16):
    output, types = [], {}

    def trace(label):
        def record(module, args, result):
            if isinstance(result, torch.Tensor):
                types[label] = dict(input=str(args[0].dtype), output=str(result.dtype))

        return record

    hooks = [
        m.register_forward_hook(trace(n))
        for n, m in model.named_modules()
        if n
        in (
            "q0_sliding_head.core_norm",
            "q0_sliding_head.cand_energy_head",
            "q0_sliding_head.cand_fuse",
            "q0_sliding_head.to_u",
            "q0_sliding_head.pocket_slot_proj",
        )
    ]
    then = time.perf_counter()
    try:
        for i in range(0, len(rows), 16):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                pred = model.forward_batch(rows[i : i + 16], compute_receptors=False)
            q = pred["q0"]
            for name in ("cand_probs", "cand_log_probs", "cand_energies", "reg_entropy"):
                t = q["reg_info"][name]
                types[name] = str(t.dtype)
                assert torch.isfinite(t).all(), name
            for name in ("z_bind", "boltzmann_fe", "pos_w"):
                types[name] = str(q[name].dtype)
                assert torch.isfinite(q[name]).all(), name
            pool = _extract_reg_info_cpu(q)["by_pair"]
            for j, idx in enumerate(pred["row_best_q0"]):
                assert idx >= 0
                pair = pred["cand_pair_ids"][idx]
                output.append(decode(pool[pair], meta[i + j]))
    finally:
        for hook in hooks:
            hook.remove()
    assert len(output) == len(rows)
    return output, types, time.perf_counter() - then


def paired_ci(delta, groups):
    unique = sorted(set(groups))
    by_group = [delta[np.array(groups) == g] for g in unique]
    if len(unique) < 2:
        return None
    ix = np.random.default_rng(42).integers(len(unique), size=(4000, len(unique)))
    numer = np.array([x.sum() for x in by_group])[ix].sum(1)
    denom = np.array([len(x) for x in by_group])[ix].sum(1)
    return np.percentile(numer / denom, [2.5, 97.5]).tolist()


def metrics(rows, preds):
    summary = {}
    sel = {
        "II": lambda r: r["mhc"] == "II",
        "II_excluding_legacy": lambda r: r["mhc"] == "II" and r["filtered"],
        "II_untethered": lambda r: r["mhc"] == "II" and not r["tether"],
        "II_untethered_excluding_legacy": lambda r: (
            r["mhc"] == "II" and not r["tether"] and r["filtered"]
        ),
        "I": lambda r: r["mhc"] == "I",
    }
    for scope, keep in sel.items():
        indices = [i for i, r in enumerate(rows) if keep(r)]
        if not indices:
            continue
        true = np.array([rows[i]["start"] for i in indices])
        groups = [rows[i]["cluster"] for i in indices]
        anchor = np.array([preds["G1"]["fp32"][i]["native"] for i in indices]) == true
        tab = summary[scope] = dict(n=len(indices), clusters=len(set(groups)), heads={})
        for head, model in preds.items():
            fp = [model["fp32"][i] for i in indices]
            bf = [model["bf16"][i] for i in indices]
            native = np.array([r["native"] for r in fp]) == true
            details = tab["heads"][head] = dict(
                bf16_flips=sum(a["native"] != b["native"] for a, b in zip(fp, bf, strict=True)),
                bf16_span_flips=sum(
                    (a["native"], a["span"]) != (b["native"], b["span"])
                    for a, b in zip(fp, bf, strict=True)
                ),
                bf16_max_abs_prob=max(
                    float(np.max(np.abs(np.array(a["posterior"]) - b["posterior"])))
                    for a, b in zip(fp, bf, strict=True)
                ),
                bf16_mass_error=max(r["residual"] for r in bf),
                bf16_correct=sum(
                    p["native"] == rows[i]["start"] for i, p in zip(indices, bf, strict=True)
                ),
                nll=float(-np.log(np.maximum([r["target_mass"] for r in fp], 1e-30)).mean()),
                top3=sum(r["top3"] for r in fp),
                mean_confidence=float(np.mean([r["max_mass"] for r in fp])),
                exact_span=sum(
                    rows[i]["start"] == p["native"] and rows[i]["width"] == p["span"]
                    for i, p in zip(indices, fp, strict=True)
                ),
                vs_g1_ci=paired_ci(native.astype(float) - anchor, groups),
                readouts={},
            )
            for mode in ["native", "marginal", "median", "nine", "center"]:
                if any(p[mode] is None for p in fp):
                    continue
                calls = np.array([p[mode] for p in fp])
                correct = calls == true
                details["readouts"][mode] = dict(
                    exact=int(correct.sum()),
                    within_one=int((abs(calls - true) <= 1).sum()),
                    mae=float(abs(calls - true).mean()),
                    vs_native_ci=paired_ci(correct.astype(float) - native, groups),
                )
    return summary


def telemetry():
    data = {}
    for file in sorted(WAVE_J.glob("*/telemetry.jsonl")):
        rows = [json.loads(x) for x in file.read_text().splitlines() if x]
        fields = {k for r in rows for k in r if k.startswith("loss_") or "gnorm" in k}
        vals = [r[k] for r in rows for k in fields if isinstance(r.get(k), (int, float))]
        data[file.parent.name] = dict(
            records=len(rows),
            fields=sorted(fields),
            readings=len(vals),
            nonfinite=sum(not math.isfinite(v) for v in vals),
        )
    return data


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = dict(
        commit=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--porcelain")),
        code_diff=git(
            "diff", "HEAD", "--name-only", "models", "training", "data", "scripts", "inference"
        ),
        host=platform.machine(),
        torch=torch.__version__,
        test_accessed=False,
        env={"OMP_NUM_THREADS": 1},
        agent="Codex GPT-6",
        device="cpu",
        argv="reproduce/launch.sh",
        split="validation",
        inputs={str(p): digest(p) for p in (LEGACY, V16 / "structural_registers.parquet")},
        variants={},
    )
    rows, meta = get_rows()
    preds = {}
    shifted_rows, shifted_meta = [], []
    rng = random.Random(42)
    for obs, r in zip(rows, meta, strict=True):
        if r["mhc"] != "II" or not r["filtered"]:
            continue
        for side in ("N", "C"):
            tail = "".join(rng.choices("ACDEFGHIKLMNPQRSTVWY", k=5))
            seq = tail + obs.peptide if side == "N" else obs.peptide + tail
            shifted_rows.append(replace(obs, peptide=seq))
            shifted_meta.append(
                dict(r, side=side, start=r["start"] + 5 * (side == "N"), length=len(seq))
            )
    shifted = {}
    for label in ("G1", "G0", "G2", "G3", "G4"):
        path = BANK / label / "last.pt"
        model = _load_model(path)
        log = config["variants"][label] = dict(
            source=str(path), sha256=digest(path), arch=model.q0_arch
        )
        preds[label] = {}
        for precision in ("fp32", "bf16"):
            calls, types, seconds = predict(model, rows, meta, precision == "bf16")
            preds[label][precision] = calls
            log[precision] = dict(dtypes=types, seconds=seconds)
            print(label, precision, round(seconds, 2), flush=True)
        calls, _, seconds = predict(model, shifted_rows, shifted_meta, False)
        log["extension_seconds"] = seconds
        shifted[label] = calls
        del model
        save(OUT / "predictions.json", dict(validation=meta, models=preds))
        save(ROOT / "reproduce/launch.json", config)
    save(OUT / "extension_predictions.json", dict(rows=shifted_meta, models=shifted))
    save(
        OUT / "extension_summary.json",
        {
            h: {
                side: {
                    choice: sum(
                        p[choice] == r["start"]
                        for r, p in zip(shifted_meta, calls, strict=True)
                        if r["side"] == side
                    )
                    for choice in ("native", "marginal", "median", "nine", "center")
                }
                for side in ("N", "C")
            }
            for h, calls in shifted.items()
        },
    )
    save(OUT / "metrics.json", metrics(meta, preds))
    save(OUT / "wave_j_telemetry.json", telemetry())


if __name__ == "__main__":
    main()
