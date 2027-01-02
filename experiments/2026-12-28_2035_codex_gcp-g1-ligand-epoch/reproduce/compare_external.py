"""Replay an isolated post-validation GCP EMA on the frozen assay panel."""

import argparse
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
PREVIOUS = HERE.parents[1] / "2026-12-28_0907_codex_longer-register-comparison"
sys.path.insert(0, str(PREVIOUS / "reproduce"))

from affinity_audit import AFFINITY, SHA, stats  # noqa: E402
from learning_audit import REFERENCES, digest, paired, rho, strata  # noqa: E402

CFG = json.loads((HERE / "launch.json").read_text())
PIN = "5b9fae863e02574b2874b4b6d16489aaaaeb596a76fa31ca06ad302ed91d2eb1"


def panel():
    from presto.data.modular import observation_target
    from presto.data.modular_sources import read_observations_parquet

    cache = PREVIOUS / "results" / "learning-audit.npz"
    if digest(cache.read_bytes()) != PIN or digest(AFFINITY.read_bytes()) != SHA:
        raise ValueError("Archived benchmark mismatch")
    with np.load(cache, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    rows = read_observations_parquet(AFFINITY)
    if not all(row.split == "validation" for row in rows):
        raise ValueError("Expected validation only")
    selected = [rows[i] for i in data["row_index"]]
    if not all(r.mhc and r.endpoint == "ic50" and r.qualifier == "=" for r in selected):
        raise ValueError("Expected exact IC50")
    np.testing.assert_array_equal([r.mhc[0].mhc_class for r in selected], data["class_id"])
    np.testing.assert_array_equal([r.assay_method.detector for r in selected], data["detector"])
    np.testing.assert_array_equal(
        [observation_target(r) for r in selected], data["measured_log10_nm"]
    )
    for k, (cls, expected, _) in REFERENCES.items():
        mask = data["class_id"] == cls
        value = rho(data["measured_log10_nm"][mask], data[k])
        if abs(value - expected) > 0.0001 or not np.isfinite(value):
            raise ValueError(k)
        print(k, int(mask.sum()), value)
    return selected, data


def load_checkpoint(path):
    with tarfile.open(path) as archive:
        (member,) = [m for m in archive if m.isfile() and m.name.endswith("/last.pt")]
        handle = archive.extractfile(member)
        if handle is None:
            raise ValueError("Invalid checkpoint member")
        with handle:
            raw = handle.read()
    # Only these private, self-produced training snapshots contain the RNG and optimizer.
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    args = CFG["training_args"]
    step = ck["step"]
    rec = ck["val_history"][-1]
    if not (
        ck["run_name"] == args["run_name"]
        and step == rec["step"]
        and rec["seed"] == args["seed"]
        and rec["arch_variant"] == args["arch_variant"]
        and rec["eval_ema"]
        and ck["ema_state_dict"]["shadow"]
    ):
        raise ValueError("Expected a post-eval EMA from the registered run")
    return ck, digest(raw)


def replay(path, selected, data):
    from presto.models.presto_v8 import PrestoV8, PrestoV8Config

    ck, sha = load_checkpoint(path)
    step = ck["step"]
    rec = ck["val_history"][-1]
    model = PrestoV8(PrestoV8Config(**ck["model_config"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    watched = {
        k: v.float().numpy()
        for k, v in ck["model_state_dict"].items()
        if "ctx_encoder." in k or k.startswith("aff_assay_")
    }
    first = path.parent / f"{ck['run_id']}-weights-00500.npz"
    moves = {}
    if step == 500:
        np.savez_compressed(first, **watched)
    if first.exists():
        with np.load(first, allow_pickle=False) as prior:
            moves = {k: float(np.max(np.abs(v - prior[k]))) for k, v in watched.items() if v.size}
    missing = model.load_state_dict(ck["ema_state_dict"]["shadow"], strict=False)
    if missing.unexpected_keys or set(missing.missing_keys) & {
        name for name, param in model.named_parameters() if param.requires_grad
    }:
        raise ValueError("Incomplete EMA")
    model.eval()
    preds = []
    with torch.inference_mode():
        for start in range(0, len(selected), 64):
            out = model.forward_batch(selected[start : start + 64], compute_receptors=False)
            if min(out["row_best_q0"]) < 0:
                raise ValueError("Missing binding output")
            idx = [out["cand_pair_ids"][i] for i in out["row_best_q0"]]
            kd = out["q0"]["log10_kd"][idx]
            preds.append(
                np.column_stack([x.float().numpy().ravel() for x in (out["primary_values"], kd)])
            )
    assay, canonical = np.vstack(preds).astype(float).T
    if not np.isfinite(assay).all() or not np.isfinite(canonical).all():
        raise ValueError("Non-finite prediction")
    doc = dict(
        step=step,
        run_id=ck["run_id"],
        test_accessed=False,
        checkpoint_sha256=sha,
        validation_sha256=SHA,
        max_abs_change_since_500=moves,
    )
    for cls in ["I", "II"]:
        s = data["class_id"] == cls
        y = data["measured_log10_nm"][s]
        scores = {"assay": assay[s], "canonical": canonical[s]}
        prev = f"G1_{step}_assay"
        if prev in data:
            scores["previous_g1_same_step"] = data[prev][s]
        scores["previous_g1_final"] = data["G1_3000_assay"][s]
        scores.update({k: data[k] for k, (c, _, _) in REFERENCES.items() if c == cls})
        ranks = {k: rho(y, v) for k, v in scores.items()}
        if abs(ranks["assay"] - rec[f"ic50_{cls.lower()}"]) >= 0.002:
            raise ValueError(f"Replay drift for {cls}: {ranks}")
        print(step, cls, ranks, flush=True)
        doc[cls] = dict(
            assay=stats(y, assay[s]),
            rank=ranks,
            paired=paired(y, scores, data["peptide_cluster"][s]),
            detector=strata(y, scores, data["detector"][s]),
            allele=strata(y, scores, data["allele"][s]),
        )
    np.savez_compressed(
        RESULTS / f"external-{step:05d}.npz",
        row_index=data["row_index"],
        measured_log10_nm=data["measured_log10_nm"],
        class_id=data["class_id"],
        assay=assay,
        canonical=canonical,
    )
    (RESULTS / f"external-{step:05d}.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    selected, data = panel()
    for path in args.snapshots:
        replay(path, selected, data)
