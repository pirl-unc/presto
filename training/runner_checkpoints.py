"""Runner configuration constants, size presets, checkpoint I/O, and volume staging helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

EXP_NAME = "2026-12-12_presto-v6-unified-causal-dag"
CORPUS_MODE = "hitlist281_plus_bulk4enz_plus_quantapc2109_plus_wave9b_q1"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
CORPUS_VOL_DIR = "2026-12-06_full-hitlist281-maxdata-parquet"
KONFIXED_VOL_DIR = "2026-12-07_hitlist281-konfixed-binding"
QUANT_APC_V2_VOL_DIR = "2026-12-10_hitlist2109-quant-and-mech"
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
WAVE10_VOL_DIR = "2026-12-13_wave10-holistic-hitlist"
WAVE11_VOL_DIR = "2026-12-16_wave11-dia-dda-intensity"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"


def resolve_training_shard_dirs(
    *,
    unified_corpus_dir: str = "",
    corpus_vol_dir: str = "",
    wave11_vol_dir: str = "",
) -> dict[str, Any]:
    """Resolve volume directories for all Presto training shards (#219).

    When ``unified_corpus_dir`` is set (e.g. ``2026-12-17_presto-v12-unified``), ALL
    training shards (base MS/binding/T-cell/proteome, bulk/APC/mech, Wave 10 orthogonal,
    and Wave 11 DIA/DDA/physics) resolve from that single self-contained directory.
    Otherwise preserves backward-compatible legacy 4-folder resolution.
    """
    uni = str(unified_corpus_dir or "").strip()
    if uni:
        return {
            "corpus": uni,
            "binding": uni,
            "quant_apc": uni,
            "wave10": uni,
            "wave11": uni,
            "is_unified": True,
        }
    eff_corpus = str(corpus_vol_dir or "").strip() or CORPUS_VOL_DIR
    eff_wave11 = str(wave11_vol_dir or "").strip() or WAVE11_VOL_DIR
    return {
        "corpus": eff_corpus,
        "binding": eff_corpus if eff_corpus != CORPUS_VOL_DIR else KONFIXED_VOL_DIR,
        "quant_apc": QUANT_APC_V2_VOL_DIR,
        "wave10": WAVE10_VOL_DIR,
        "wave11": eff_wave11,
        "is_unified": False,
    }


SIZE_PRESETS: dict[str, dict[str, int]] = {
    "S_2.6M": {
        "d_model": 192,
        "n_layers": 3,
        "n_heads": 6,
        "d_ff": 768,
        "pocket_rank": 24,
        "pocket_hidden": 128,
    },
    "M_5.3M": {
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 8,
        "d_ff": 1024,
        "pocket_rank": 32,
        "pocket_hidden": 192,
    },
    "L_15M": {
        "d_model": 384,
        "n_layers": 6,
        "n_heads": 8,
        "d_ff": 1536,
        "pocket_rank": 48,
        "pocket_hidden": 256,
    },
    "XL_32M": {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 2048,
        "pocket_rank": 64,
        "pocket_hidden": 384,
    },
}


def resolve_v6_model_config(
    size_preset: str = "M_5.3M",
    *,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    pocket_rank: int = 0,
    pocket_hidden: int = 0,
) -> dict[str, int]:
    """Resolve a named ``PrestoV6`` size preset plus optional positive integer overrides."""
    if size_preset not in SIZE_PRESETS:
        valid = ", ".join(sorted(SIZE_PRESETS))
        raise ValueError(f"Unknown size_preset {size_preset!r}; choose from: {valid}")
    cfg = dict(SIZE_PRESETS[size_preset])
    overrides = {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "pocket_rank": pocket_rank,
        "pocket_hidden": pocket_hidden,
    }
    for k, v in overrides.items():
        if v > 0:
            cfg[k] = int(v)
    return cfg


def resolve_run_identity(
    run_name: str,
    size_preset: str,
    arch_dims: Mapping[str, int],
    seed: int,
    *,
    warm_start_from: str = "",
    extra_config: Mapping[str, Any] | None = None,
) -> str:
    """Build an immutable run identifier encoding name, size preset, seed, and config digest."""
    payload_obj: dict[str, Any] = {
        "size_preset": size_preset,
        "arch_dims": dict(sorted(arch_dims.items())),
        "seed": int(seed),
        "warm_start_from": str(warm_start_from),
    }
    if extra_config:
        payload_obj["extra_config"] = {str(k): extra_config[k] for k in sorted(extra_config)}
    payload = json.dumps(payload_obj, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    base = (run_name or "presto_v6").strip().replace("/", "_")
    return f"{base}__{size_preset}__s{int(seed)}__{digest}"


def fetch_volume_file_safe(
    vol: Any | None,
    volume_name: str,
    rel: str,
    stage_dir: Path,
    *,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    dst_rel: str | None = None,
    force_refresh: bool = False,
) -> Path:
    """Collision-safe artifact fetcher keyed by ``(volume_name, full rel path)`` (#211)."""
    if local_root is not None:
        cand = local_root / rel
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    if mounted_vol is not None:
        mounted_cand = mounted_vol / rel
        if mounted_cand.is_file() and mounted_cand.stat().st_size > 0:
            return mounted_cand
    if dst_rel is not None:
        dst = stage_dir / dst_rel
    else:
        path_hash = hashlib.sha256(f"{volume_name}:{rel}".encode("utf-8")).hexdigest()[:16]
        dst = stage_dir / "by_path" / f"{path_hash}_{Path(rel).name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not force_refresh and dst.is_file() and dst.stat().st_size > 0:
        return dst
    if vol is None:
        raise FileNotFoundError(
            f"Could not find {rel!r} locally, in /volume, or via Modal Volume {volume_name!r}"
        )
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("wb") as fh:
        for chunk in vol.read_file(rel):
            fh.write(chunk)
    tmp.replace(dst)
    return dst


def save_v6_checkpoint(
    path: Path,
    *,
    step: int,
    run_id: str,
    run_name: str,
    size_preset: str,
    model_config: Mapping[str, Any],
    model: Any,
    optimizer: Any,
    famo: Any,
    rng: random.Random,
    val_history: Sequence[Mapping[str, Any]],
    ema: Any | None = None,
) -> None:
    """Save complete continuation checkpoint (weights + EMA + optimizer + FAMO + RNG) (#211)."""
    import numpy as np
    import torch

    rng_state: dict[str, Any] = {
        "py": rng.getstate(),
        "np": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
    from presto.models.presto_v8 import clean_v8_state_dict

    ema_sd: dict[str, Any] | None = None
    if ema is not None:
        raw_ema = ema.state()
        ema_sd = {
            **raw_ema,
            "shadow": clean_v8_state_dict(raw_ema.get("shadow") or {}),
        }
    payload = {
        "step": int(step),
        "run_id": str(run_id),
        "run_name": str(run_name),
        "size_preset": str(size_preset),
        "model_config": dict(model_config),
        "model_state_dict": clean_v8_state_dict(model.state_dict()),
        "ema_state_dict": ema_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "famo_state_dict": famo.state_dict() if famo is not None else None,
        "rng_state": rng_state,
        "val_history": list(val_history),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def restore_v6_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any | None,
    famo: Any | None,
    rng: random.Random | None,
    device: Any,
    ema: Any | None = None,
    weights_only_warm_start: bool = False,
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Restore full continuation state (or explicit weights-only warm start) (#211)."""
    import numpy as np
    import torch

    from presto.models.presto_v8 import clean_v8_state_dict

    ckpt = torch.load(path, map_location=device, weights_only=False)
    clean_sd = clean_v8_state_dict(ckpt["model_state_dict"])
    # Map clean keys onto compiled model keys if torch.compile wrapped submodules
    cur_keys = list(model.state_dict().keys())
    if any("._orig_mod." in k or k.startswith("_orig_mod.") for k in cur_keys):
        remapped = {
            k: clean_sd[k.replace("._orig_mod.", ".").removeprefix("_orig_mod.")]
            for k in cur_keys
            if k.replace("._orig_mod.", ".").removeprefix("_orig_mod.") in clean_sd
        }
        model.load_state_dict(remapped, strict=True)
    else:
        model.load_state_dict(clean_sd, strict=True)
    if weights_only_warm_start:
        return 0, [], ckpt.get("run_id")
    if ema is not None and ckpt.get("ema_state_dict") is not None:
        saved_ema = ckpt["ema_state_dict"]
        saved_shadow = clean_v8_state_dict(saved_ema.get("shadow") or {})
        if list(saved_shadow) == list(ema.names):
            ema.updates = int(saved_ema.get("updates", 0))
            ema.shadow = {n: saved_shadow[n].to(device) for n in ema.names}
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if famo is not None and ckpt.get("famo_state_dict") is not None:
        famo.load_state_dict(ckpt["famo_state_dict"])
    rs = ckpt.get("rng_state") or {}
    if rng is not None and "py" in rs:
        rng.setstate(rs["py"])
    if "np" in rs:
        np.random.set_state(rs["np"])
    if "torch_cpu" in rs and rs["torch_cpu"] is not None:
        torch.set_rng_state(rs["torch_cpu"].detach().cpu().to(dtype=torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in rs and rs["torch_cuda"]:
        cuda_states = [s.detach().cpu().to(dtype=torch.uint8) for s in rs["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
    return int(ckpt.get("step", 0)), list(ckpt.get("val_history") or []), ckpt.get("run_id")


def resolve_auto_resume_checkpoint(
    *,
    out_dir: Path,
    vol_out_prefix: str,
    fetch_fn: Any | None = None,
    resume_from: str = "",
    auto_resume: bool = False,
) -> tuple[str, Path | None, bool]:
    """Resolve an idempotent Spot auto-resume checkpoint without discarding prior progress.

    Returns ``(effective_resume_from, local_ckpt_path, did_auto_resume)``:
      1. Explicit ``resume_from`` always takes precedence (``did_auto_resume=False``).
      2. If ``auto_resume`` is False, returns ``("", None, False)``.
      3. Checks local ``out_dir / "last.pt"`` first (same-disk restart).
      4. Otherwise attempts ``fetch_fn(f"{vol_out_prefix}/last.pt")`` (Modal Volume recovery
         after Spot preemption onto a fresh VM); falls back cleanly to a fresh start if absent.
    """
    if resume_from:
        return resume_from, None, False
    if not auto_resume:
        return "", None, False
    local_last = out_dir / "last.pt"
    if local_last.is_file() and local_last.stat().st_size > 0:
        return str(local_last), local_last, True
    if fetch_fn is not None and vol_out_prefix:
        remote_rel = f"{vol_out_prefix}/last.pt"
        try:
            pulled = fetch_fn(remote_rel)
            if isinstance(pulled, Path) and pulled.is_file() and pulled.stat().st_size > 0:
                return str(pulled), pulled, True
        except Exception:
            pass
    return "", None, False


def _detect_backend() -> str:
    if Path("/volume").is_dir() and os.environ.get("MODAL_TASK_ID"):
        return "modal"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    if os.environ.get("RUNPLZ_OUT"):
        return "runplz_other"
    return "local"
