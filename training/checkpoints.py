"""Runner configuration constants, size presets, checkpoint I/O, and volume staging helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from ..models.config import (
    MODEL_SIZE_PRESETS,
    PRESTO_MODEL_VERSION,
    _SIZE_PRESET_ALIASES,
)

CHECKPOINT_SCHEMA_VERSION: int = 2
EXP_NAME = "2026-12-12_presto-v6-unified-causal-dag"
CORPUS_MODE = "hitlist_v2_open_release"
VOLUME_NAME = os.environ.get("PRESTO_MODAL_VOLUME", "presto-checkpoints")
WAVE9B_VOL_DIR = "2026-12-12_wave9b-q1-cleavage-and-species"
WAVE11_VOL_DIR = "2026-12-16_wave11-dia-dda-intensity"
VAL_PARQUET_VOL_DIR = "2026-12-10_canonical-val-parquet"
PPV_EXP_NAME = "2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark"


SIZE_PRESETS: dict[str, dict[str, int]] = {
    **{k: dict(v) for k, v in MODEL_SIZE_PRESETS.items()},
    **{alias: dict(MODEL_SIZE_PRESETS[canon]) for alias, canon in _SIZE_PRESET_ALIASES.items()},
}


def resolve_model_config(
    size_preset: str = "M",
    *,
    d_model: int = 0,
    n_layers: int = 0,
    n_heads: int = 0,
    d_ff: int = 0,
    d_ctx: int = 0,
) -> dict[str, int]:
    """Resolve a named Presto size preset (``XS``/``S``/``M``/``L``/``XL``) + positive overrides."""
    if size_preset not in SIZE_PRESETS:
        valid = ", ".join(sorted(MODEL_SIZE_PRESETS))
        raise ValueError(f"Unknown size_preset {size_preset!r}; choose from: {valid}")
    cfg = dict(SIZE_PRESETS[size_preset])
    overrides = {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "d_ctx": d_ctx,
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


def _canonical_param_name(name: str) -> str:
    return str(name).replace("._orig_mod.", ".").removeprefix("_orig_mod.")


def _extract_optimizer_param_names(model: Any, optimizer: Any) -> Any:
    """Record canonical model parameter names per optimizer group for resilient resume."""
    id_to_name = {id(p): _canonical_param_name(n) for n, p in model.named_parameters()}

    def _single_names(opt: Any) -> list[list[str]]:
        return [
            [id_to_name.get(id(p), f"__unknown_{i}") for i, p in enumerate(g["params"])]
            for g in opt.param_groups
        ]

    if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw"):
        return {
            "composite_type": "muon_adamw",
            "muon": _single_names(optimizer.muon),
            "adamw": _single_names(optimizer.adamw),
        }
    return _single_names(optimizer)


def _restore_single_optimizer_by_name(
    sub_opt: Any,
    saved_sd: Mapping[str, Any],
    *,
    id_to_name: Mapping[int, str],
    saved_group_names: Sequence[Sequence[str]] | None,
    saved_trainable_names: set[str],
    label: str = "optimizer",
) -> int:
    """Restore one PyTorch optimizer by canonical param name via native ``load_state_dict``.

    Returns the count of newly added parameters that start with fresh optimizer moments.
    Takes the direct ``load_state_dict`` fast path when all group layouts match identically.
    """
    import torch

    cur_groups = list(sub_opt.param_groups)
    sav_groups = list(saved_sd.get("param_groups") or [])
    if len(cur_groups) != len(sav_groups):
        raise ValueError(
            f"{label}: saved param_group count ({len(sav_groups)}) != active ({len(cur_groups)})"
        )

    cur_group_names = [[id_to_name[id(p)] for p in g["params"]] for g in cur_groups]
    sizes_match = all(
        len(cg["params"]) == len(sg["params"])
        for cg, sg in zip(cur_groups, sav_groups, strict=True)
    )
    if sizes_match and (
        saved_group_names is None or [list(x) for x in saved_group_names] == cur_group_names
    ):
        sub_opt.load_state_dict(dict(saved_sd))
        return 0

    if saved_group_names is not None and len(saved_group_names) != len(sav_groups):
        raise ValueError(
            f"{label}: saved optimizer_param_names groups ({len(saved_group_names)}) "
            f"!= saved param_groups ({len(sav_groups)})"
        )

    saved_state_raw = saved_sd.get("state") or {}
    sav_name_to_state: dict[str, dict[str, Any]] = {}
    for gi, (cur_names, sg) in enumerate(zip(cur_group_names, sav_groups, strict=True)):
        sav_ids = list(sg["params"])
        if saved_group_names is not None:
            sav_names = [_canonical_param_name(n) for n in saved_group_names[gi]]
        else:
            # Deterministic fallback for checkpoints written before optimizer_param_names:
            # strictly additive vocab/head params preserve exact relative order of existing params.
            sav_names = [n for n in cur_names if n in saved_trainable_names]
        if len(sav_names) != len(sav_ids):
            raise ValueError(
                f"{label} group {gi}: cannot align saved params ({len(sav_ids)}) to active "
                f"model ({len(cur_names)}, matched {len(sav_names)} existing names)"
            )
        cur_name_set = set(cur_names)
        missing_in_active = [n for n in sav_names if n not in cur_name_set]
        if missing_in_active:
            raise ValueError(
                f"{label} group {gi}: saved parameter(s) missing from active group: "
                f"{missing_in_active[:5]}"
            )
        for sid, pname in zip(sav_ids, sav_names, strict=True):
            st = saved_state_raw.get(sid)
            if st is None and isinstance(sid, int):
                st = saved_state_raw.get(str(sid))
            if isinstance(st, Mapping):
                sav_name_to_state[pname] = dict(st)

    # Rebuild a native PyTorch optimizer state_dict indexed 0..N-1 for the active layout.
    # Newly added parameters are omitted from remapped_state so native load_state_dict()
    # handles all device/dtype/fused-AdamW/Muon rules while leaving new params fresh.
    remapped_state: dict[int, dict[str, Any]] = {}
    remapped_groups: list[dict[str, Any]] = []
    next_id = 0
    newly_added = 0
    for cg, sg, cur_names in zip(cur_groups, sav_groups, cur_group_names, strict=True):
        new_ids: list[int] = []
        for p, pname in zip(cg["params"], cur_names, strict=True):
            pid = next_id
            next_id += 1
            new_ids.append(pid)
            st = sav_name_to_state.get(pname)
            if st is not None:
                for sk, sv in st.items():
                    if (
                        isinstance(sv, torch.Tensor)
                        and sv.ndim > 0
                        and tuple(sv.shape) != tuple(p.shape)
                    ):
                        raise ValueError(
                            f"{label} param {pname!r} state {sk!r} shape mismatch: "
                            f"saved={tuple(sv.shape)} != active={tuple(p.shape)}"
                        )
                remapped_state[pid] = st
            else:
                newly_added += 1
        new_g = {k: v for k, v in sg.items() if k != "params"}
        new_g["params"] = new_ids
        remapped_groups.append(new_g)

    sub_opt.load_state_dict({"state": remapped_state, "param_groups": remapped_groups})
    return newly_added


def _restore_optimizer_state_by_name(
    optimizer: Any,
    saved_opt_sd: Mapping[str, Any],
    *,
    model: Any,
    saved_param_names: Any,
    saved_trainable_names: set[str],
) -> int:
    """Restore standard or ``CompositeMuonAdamW`` optimizer state by canonical parameter name."""
    id_to_name = {id(p): _canonical_param_name(n) for n, p in model.named_parameters()}
    if hasattr(optimizer, "muon") and hasattr(optimizer, "adamw"):
        if saved_opt_sd.get("composite_type") != "muon_adamw":
            raise ValueError(
                f"Expected composite_type='muon_adamw', got {saved_opt_sd.get('composite_type')!r}"
            )
        pnames_m = saved_param_names.get("muon") if isinstance(saved_param_names, Mapping) else None
        pnames_a = (
            saved_param_names.get("adamw") if isinstance(saved_param_names, Mapping) else None
        )
        n_m = _restore_single_optimizer_by_name(
            optimizer.muon,
            saved_opt_sd["muon"],
            id_to_name=id_to_name,
            saved_group_names=pnames_m,
            saved_trainable_names=saved_trainable_names,
            label="muon",
        )
        n_a = _restore_single_optimizer_by_name(
            optimizer.adamw,
            saved_opt_sd["adamw"],
            id_to_name=id_to_name,
            saved_group_names=pnames_a,
            saved_trainable_names=saved_trainable_names,
            label="adamw",
        )
        return n_m + n_a
    pnames_s = saved_param_names if isinstance(saved_param_names, Sequence) else None
    return _restore_single_optimizer_by_name(
        optimizer,
        saved_opt_sd,
        id_to_name=id_to_name,
        saved_group_names=pnames_s,
        saved_trainable_names=saved_trainable_names,
        label="optimizer",
    )


def save_checkpoint(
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
    sampler_state: Mapping[str, Any] | None = None,
    scaler: Any | None = None,
    continuation_fingerprint: Mapping[str, Any] | None = None,
    committed_rng_state: Mapping[str, Any] | None = None,
) -> None:
    """Save complete continuation checkpoint (weights, EMA, opt, RNG, samplers) (#211, #310)."""
    import numpy as np
    import torch

    if committed_rng_state is not None:
        rng_state: dict[str, Any] = dict(committed_rng_state)
        rng_state.setdefault("torch_cpu", torch.get_rng_state())
        if torch.cuda.is_available() and "torch_cuda" not in rng_state:
            rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
    else:
        rng_state = {
            "py": rng.getstate(),
            "np": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state["torch_cuda"] = torch.cuda.get_rng_state_all()
    from presto.models.presto import clean_state_dict

    ema_sd: dict[str, Any] | None = None
    if ema is not None:
        raw_ema = ema.state()
        ema_sd = {
            **raw_ema,
            "shadow": clean_state_dict(raw_ema.get("shadow") or {}),
        }
    model_version = str(model_config.get("model_version") or PRESTO_MODEL_VERSION)
    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_version": model_version,
        "step": int(step),
        "run_id": str(run_id),
        "run_name": str(run_name),
        "size_preset": str(size_preset),
        "model_config": dict(model_config),
        "continuation_fingerprint": (
            dict(continuation_fingerprint) if continuation_fingerprint is not None else None
        ),
        "model_state_dict": clean_state_dict(model.state_dict()),
        "ema_state_dict": ema_sd,
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_param_names": _extract_optimizer_param_names(model, optimizer),
        "famo_state_dict": famo.state_dict() if famo is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "sampler_state": dict(sampler_state) if sampler_state is not None else None,
        "rng_state": rng_state,
        "val_history": list(val_history),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _normalize_legacy_fp_value(key: str, val: Any) -> Any:
    """Fill default ``model_version`` on legacy fingerprints so pre-v9.0-tag resumes succeed."""
    if key == "model_config" and isinstance(val, Mapping) and "model_version" not in val:
        return {**val, "model_version": PRESTO_MODEL_VERSION}
    if key == "train_config" and isinstance(val, Mapping):
        mc = val.get("model")
        if isinstance(mc, Mapping) and "model_version" not in mc:
            return {**val, "model": {**mc, "model_version": PRESTO_MODEL_VERSION}}
    return val


def restore_checkpoint(
    path: Path,
    *,
    model: Any,
    optimizer: Any | None,
    famo: Any | None,
    rng: random.Random | None,
    device: Any,
    ema: Any | None = None,
    weights_only_warm_start: bool = False,
    expected_fingerprint: Mapping[str, Any] | None = None,
    scaler: Any | None = None,
    sampler_state_out: dict[str, Any] | None = None,
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Restore full continuation state (or explicit weights-only warm start) (#211, #310)."""
    import numpy as np
    import torch

    from presto.models.presto import clean_state_dict

    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Validate continuation fingerprint BEFORE mutating model/optimizer/EMA/RNG/sampler state (#310)
    if (not weights_only_warm_start) and expected_fingerprint is not None:
        saved_fp = ckpt.get("continuation_fingerprint")
        if not isinstance(saved_fp, Mapping):
            raise ValueError(
                f"Checkpoint {path} is missing continuation_fingerprint required to verify "
                "data/embargo/recipe parity on full resume (use warm_start_from for weights-only)."
            )
        mismatches: list[str] = []
        for k, exp_v in sorted(expected_fingerprint.items()):
            got_v = _normalize_legacy_fp_value(k, saved_fp.get(k))
            norm_exp = _normalize_legacy_fp_value(k, exp_v)
            if got_v != norm_exp:
                mismatches.append(f"{k}: checkpoint={got_v!r} != active={norm_exp!r}")
        if mismatches:
            raise ValueError(
                f"Continuation checkpoint {path} does not match active run configuration "
                f"({len(mismatches)} mismatch(es)): {'; '.join(mismatches)}. "
                "Pass warm_start_from instead for an explicit weights-only warm start (#310)."
            )

    clean_sd = clean_state_dict(ckpt["model_state_dict"])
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
        # Always reset EMA shadow from loaded warm-start weights with updates=0 (#310)
        if ema is not None:
            reset_fn = getattr(ema, "reset_from_model", None)
            if callable(reset_fn):
                reset_fn(model)
            else:
                ema.updates = 0
                params = {
                    str(n).replace("._orig_mod.", ".").removeprefix("_orig_mod."): p
                    for n, p in model.named_parameters()
                    if p.requires_grad
                }
                ema.shadow = {n: params[n].detach().clone() for n in ema.names if n in params}
        return 0, [], ckpt.get("run_id")
    saved_ema = ckpt.get("ema_state_dict")
    saved_shadow_clean = (
        clean_state_dict(saved_ema.get("shadow") or {}) if isinstance(saved_ema, Mapping) else {}
    )
    if ema is not None and isinstance(saved_ema, Mapping):
        if callable(getattr(ema, "load_state", None)):
            ema.load_state(
                {"updates": saved_ema.get("updates", 0), "shadow": saved_shadow_clean},
                model,
            )
        elif list(saved_shadow_clean) == list(ema.names):
            ema.updates = int(saved_ema.get("updates", 0))
            ema.shadow = {n: saved_shadow_clean[n].to(device) for n in ema.names}
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        saved_trainable_names = (
            set(saved_shadow_clean.keys()) if saved_shadow_clean else set(clean_sd.keys())
        )
        _restore_optimizer_state_by_name(
            optimizer,
            ckpt["optimizer_state_dict"],
            model=model,
            saved_param_names=ckpt.get("optimizer_param_names"),
            saved_trainable_names=saved_trainable_names,
        )
    if famo is not None and ckpt.get("famo_state_dict") is not None:
        famo.load_state_dict(ckpt["famo_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if sampler_state_out is not None and isinstance(ckpt.get("sampler_state"), Mapping):
        sampler_state_out.clear()
        sampler_state_out.update(ckpt["sampler_state"])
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


# Backward-compatibility aliases
resolve_v6_model_config = resolve_model_config
save_v6_checkpoint = save_checkpoint
restore_v6_checkpoint = restore_checkpoint
