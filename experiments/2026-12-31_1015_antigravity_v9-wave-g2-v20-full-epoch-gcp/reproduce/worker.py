"""Run one Wave G (`2,400`-step full-epoch Hitlist `v20` arm on consolidated `0b0ebfcb`) + remote H100 eval."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import torch

from presto.scripts import runplz_presto_v6 as runner


def cp(src: Path, dst: str) -> None:
    for pause in (0, 5, 20):
        if pause:
            time.sleep(pause)
        if (
            subprocess.run(["gcloud", "storage", "cp", "--quiet", str(src), str(dst)]).returncode
            == 0
        ):
            return
    raise RuntimeError(f"Unable to transfer {src} -> {dst}")


def main() -> None:
    root = Path(__file__).resolve().parent
    arm = os.environ["PRESTO_EXP_ARM"].strip()
    output = root / "output"
    output.mkdir(exist_ok=True)
    os.environ["RUNPLZ_OUT"] = str(output)

    cfg = json.loads((root / "launch.json").read_text(encoding="utf-8"))
    arm_cfg = cfg["arms"][arm]
    run_prefix = str(cfg["run_prefix_uri"]).rstrip("/")
    arm_prefix = f"{run_prefix}/arms/{arm}"
    args = dict(arm_cfg["training_args"])

    gpu = torch.cuda.get_device_name()
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    if (
        torch.cuda.device_count() != 1
        or "H100" not in gpu
        or mem < 75
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"Unexpected GPU {gpu} ({mem:.1f} GiB)")
    print(
        f"[wave-g:{arm}] Runtime: {gpu} ({mem:.1f} GiB), "
        f"torch={torch.__version__} cuda={torch.version.cuda}",
        flush=True,
    )

    input_root = Path(args["local_data_dir"])
    for rel_path, expected in json.loads((root / "input-sha256.json").read_text()).items():
        with (input_root / rel_path).open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Input SHA-256 mismatch: {rel_path}")
    print(f"[wave-g:{arm}] Verified all 23 Hitlist v20 (schema=12) input SHA-256 digests cleanly.", flush=True)

    runner.EXP_NAME = "wave-g2-v20-full-epoch-gcp"
    orig_save = runner.save_v6_checkpoint

    recovery = root / "resume.tar"
    if recovery.is_file():
        with tarfile.open(recovery) as archive:
            archive.extractall(output, filter="data")
        print(f"[wave-g:{arm}] Extracted recovery snapshot from {recovery}", flush=True)

        # Run mid-epoch 14-panel + Codex 676 eval on resumed snapshot right away (if not
        # already uploaded) so mid-epoch % SoTA metrics publish within ~15 min of boot.
        eval_script = root / "presto" / "scripts" / "eval_v16_disjoint_checkpoints.py"
        eval_assets = root / "eval_assets"
        v20_dir = input_root / str(args["hitlist_export_dir"])
        resumed_ckpts = sorted(output.glob("*/last.pt"))
        if resumed_ckpts and eval_script.is_file() and eval_assets.is_dir():
            r_ckpt = resumed_ckpts[0]
            try:
                r_step = int(
                    torch.load(r_ckpt, map_location="cpu", weights_only=False).get("step", 0)
                )
            except Exception:
                r_step = 0
            if r_step > 0:
                mid_name = f"disjoint_14panel_eval_step{r_step:05d}.json"
                mid_gcs = f"{arm_prefix}/result/{mid_name}"
                already = subprocess.run(
                    ["gcloud", "storage", "ls", mid_gcs],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if already.returncode != 0:
                    mid_out = r_ckpt.parent / mid_name
                    print(
                        f"[wave-g:{arm}] Running mid-epoch H100 14-panel + Codex 676 eval "
                        f"on resumed step={r_step} snapshot...",
                        flush=True,
                    )
                    eval_cmd = [
                        sys.executable,
                        "-u",
                        str(eval_script),
                        "--ckpt",
                        f"{arm}={r_ckpt}",
                        "--out",
                        str(mid_out),
                        "--device",
                        "cuda",
                        "--hitlist-dir",
                        str(v20_dir),
                        "--pf289-path",
                        str(eval_assets / "peptide_family_val_panel.parquet"),
                        "--stab-val-path",
                        str(v20_dir / "expanded_stability_val.parquet"),
                        "--stabpan-peps-json",
                        str(eval_assets / "stabpan_train_peps.json"),
                        "--codex-val-pickle",
                        str(eval_assets / "codex_676_val.pickle"),
                        "--codex-replay-npz",
                        str(eval_assets / "codex_676_replay.npz"),
                        "--sota-json",
                        str(eval_assets / "verified_external_sota_v16_disjoint_2026-12-29.json"),
                    ]
                    subprocess.run(eval_cmd, check=True, env={**os.environ, "PYTHONPATH": str(root)})
                    cp(mid_out, mid_gcs)
                    res_j = json.loads(mid_out.read_text(encoding="utf-8"))
                    arm_rec = (res_j.get("checkpoints") or {}).get(arm) or {}
                    s14 = arm_rec.get("sota_14panel_summary") or {}
                    c676 = arm_rec.get("codex_676_cls2") or {}
                    print(
                        f"[wave-g:{arm}] MID_EVAL_COMPLETE (step={r_step}): "
                        f"Mean-14={s14.get('mean14_pct_sota')}% "
                        f"Median-14={s14.get('median14_pct_sota')}% "
                        f"Codex676_WA={c676.get('within_allele_spearman')} "
                        f"({c676.get('pct_sota_within_allele')}% SoTA) -> {mid_gcs}",
                        flush=True,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()

    def atomic_snapshot(path: Path, **kwargs: object) -> None:
        if not path.is_relative_to(output):
            raise ValueError(f"Unexpected checkpoint path: {path}")
        orig_save(path, **kwargs)
        step = int(kwargs["step"])  # type: ignore[arg-type]
        tmp = root / f"checkpoint_{step:05d}.tar"
        with tarfile.open(tmp, "w") as tf:
            for item in path.parent.iterdir():
                if item == path or item.suffix in (".json", ".jsonl", ".npz"):
                    tf.add(item, arcname=item.relative_to(output))
        cp(tmp, f"{arm_prefix}/snapshots/step-{step:05d}.tar")
        tmp.unlink(missing_ok=True)
        print(f"[wave-g:{arm}] Published atomic GCS snapshot step={step}", flush=True)

    runner.save_v6_checkpoint = atomic_snapshot
    run_fn = runner.run_presto_v6
    for attr in ("fn", "func", "__wrapped__"):
        if hasattr(run_fn, attr):
            run_fn = getattr(run_fn, attr)
    run_fn(**args)

    summaries = list(output.glob("*/summary.json"))
    if not summaries:
        raise RuntimeError("Training exited without writing summary.json")
    summary_dir = summaries[0].parent
    for item in sorted(summary_dir.iterdir()):
        if item.is_file() and item.suffix in (".json", ".jsonl", ".npz", ".parquet"):
            cp(item, f"{arm_prefix}/result/{item.name}")
    print(f"[wave-g:{arm}] TRAINING_COMPLETE uploaded to {arm_prefix}/result/", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    ckpt_path = summary_dir / "last.pt"
    eval_script = root / "presto" / "scripts" / "eval_v16_disjoint_checkpoints.py"
    eval_assets = root / "eval_assets"
    v20_dir = input_root / str(args["hitlist_export_dir"])
    disjoint_out = summary_dir / "disjoint_14panel_eval.json"
    if ckpt_path.is_file() and eval_script.is_file() and eval_assets.is_dir():
        print(
            f"[wave-g:{arm}] Launching remote H100 14-panel + Codex 676 eval on {ckpt_path}...",
            flush=True,
        )
        eval_cmd = [
            sys.executable,
            "-u",
            str(eval_script),
            "--ckpt",
            f"{arm}={ckpt_path}",
            "--out",
            str(disjoint_out),
            "--device",
            "cuda",
            "--hitlist-dir",
            str(v20_dir),
            "--pf289-path",
            str(eval_assets / "peptide_family_val_panel.parquet"),
            "--stab-val-path",
            str(v20_dir / "expanded_stability_val.parquet"),
            "--stabpan-peps-json",
            str(eval_assets / "stabpan_train_peps.json"),
            "--codex-val-pickle",
            str(eval_assets / "codex_676_val.pickle"),
            "--codex-replay-npz",
            str(eval_assets / "codex_676_replay.npz"),
            "--sota-json",
            str(eval_assets / "verified_external_sota_v16_disjoint_2026-12-29.json"),
        ]
        env_eval = {**os.environ, "PYTHONPATH": str(root)}
        subprocess.run(eval_cmd, check=True, env=env_eval)
        cp(disjoint_out, f"{arm_prefix}/result/disjoint_14panel_eval.json")
        res_j = json.loads(disjoint_out.read_text(encoding="utf-8"))
        arm_rec = (res_j.get("checkpoints") or {}).get(arm) or {}
        s14 = arm_rec.get("sota_14panel_summary") or {}
        c676 = arm_rec.get("codex_676_cls2") or {}
        print(
            f"[wave-g:{arm}] REMOTE_EVAL_COMPLETE: "
            f"Mean-14={s14.get('mean14_pct_sota')}% Median-14={s14.get('median14_pct_sota')}% "
            f"Codex676_WA={c676.get('within_allele_spearman')} "
            f"({c676.get('pct_sota_within_allele')}% SoTA) "
            f"-> uploaded {arm_prefix}/result/disjoint_14panel_eval.json",
            flush=True,
        )
    else:
        print(
            f"[wave-g:{arm}] WARNING: Skipping remote 14-panel eval "
            f"(ckpt={ckpt_path.is_file()}, script={eval_script.is_file()}, assets={eval_assets.is_dir()})",
            flush=True,
        )


if __name__ == "__main__":
    main()
