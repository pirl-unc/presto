"""Runner configuration constants, size presets, checkpoint I/O, and volume staging helpers."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence

from ..models.config import (
    MODEL_SIZE_PRESETS,
    PRESTO_MODEL_VERSION,
    _SIZE_PRESET_ALIASES,
)
from .runner_hooks import notify_checkpoint_saved

CHECKPOINT_SCHEMA_VERSION: int = 2
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: frozenset[int] = frozenset({1, 2})


class VolumeUnavailableError(RuntimeError):
    """Raised when a configured remote volume backend cannot be initialized or reached (#317)."""


class CheckpointLookupError(RuntimeError):
    """Raised when an auto-resume checkpoint lookup fails operationally (#317)."""


def _is_confirmed_remote_not_found(exc: BaseException) -> bool:
    """Return True strictly for confirmed missing-file errors, never timeouts or auth errors."""
    if isinstance(exc, FileNotFoundError):
        return True
    for cls in type(exc).__mro__:
        if cls.__name__ in {"NotFoundError", "NotFound", "NoSuchKey"}:
            return True
    return False


def init_modal_volume(
    volume_name: str,
    *,
    required: bool = False,
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> Any | None:
    """Initialize a Modal Volume, distinguishing local-only absence from backend failures (#317)."""
    try:
        modal_mod = import_fn("modal")
    except ImportError as exc:
        if required:
            raise VolumeUnavailableError(
                f"Configured Modal Volume {volume_name!r} is unavailable ('modal' not installed): "
                f"{exc}"
            ) from exc
        return None
    try:
        return modal_mod.Volume.from_name(volume_name)
    except Exception as exc:
        if required:
            raise VolumeUnavailableError(
                f"Configured Modal Volume {volume_name!r} failed to initialize: {exc}"
            ) from exc
        return None


def validate_checkpoint_payload_schema(
    ckpt: Any,
    *,
    path: Path | str = "<checkpoint>",
) -> int:
    """Enforce supported checkpoint format schema versions before mutating any state (#320)."""
    if not isinstance(ckpt, Mapping):
        raise ValueError(f"Checkpoint {path} payload must be a mapping, got {type(ckpt).__name__}")
    raw_ver = ckpt.get("checkpoint_schema_version")
    if raw_ver is None:
        return 1  # Explicit unversioned legacy v1 checkpoint policy
    if isinstance(raw_ver, bool) or not isinstance(raw_ver, int):
        raise ValueError(
            f"Invalid checkpoint_schema_version={raw_ver!r} in {path}; expected an integer in "
            f"{sorted(SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS)}."
        )
    if raw_ver not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported checkpoint_schema_version={raw_ver} in {path}; supported versions: "
            f"{sorted(SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS)}."
        )
    return int(raw_ver)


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
    require_volume: bool = False,
) -> Path:
    """Collision-safe artifact fetcher keyed by ``(volume_name, full rel path)`` (#211, #317)."""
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
        if require_volume:
            raise VolumeUnavailableError(
                f"Configured volume {volume_name!r} is unavailable while fetching {rel!r}"
            )
        raise FileNotFoundError(
            f"Could not find {rel!r} locally, in /volume, or via Modal Volume {volume_name!r}"
        )
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    try:
        with tmp.open("wb") as fh:
            for chunk in vol.read_file(rel):
                fh.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        if _is_confirmed_remote_not_found(exc):
            raise FileNotFoundError(
                f"Remote artifact {rel!r} not found on volume {volume_name!r}: {exc}"
            ) from exc
        raise CheckpointLookupError(
            f"Failed to read {rel!r} from volume {volume_name!r}: {exc}"
        ) from exc
    if not tmp.is_file() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise CheckpointLookupError(
            f"Downloaded empty (0-byte) artifact {rel!r} from volume {volume_name!r}"
        )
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


def build_continuation_fingerprint(
    *,
    run_id: str,
    manifest_sha256: str,
    embargo_sha256: str,
    model_config: Mapping[str, Any],
    train_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Full resume continues the original schedule, including its total step budget."""
    run = dict(train_config["run"])
    for key in (
        "resume_from",
        "auto_resume",
        "warm_start_from",
        "local_data_dir",
        "eval_every_steps",
        "sync_volume",
    ):
        run.pop(key, None)
    return {
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "embargo_sha256": embargo_sha256,
        "model_config": dict(model_config),
        "train_config": {**train_config, "run": run},
    }


def _check_step_budget(saved: Mapping[str, Any], expected: Mapping[str, Any]) -> Mapping[str, Any]:
    """Older fingerprints encoded steps only in run_id. Preserve same-ID resumes."""
    active_cfg = expected.get("train_config")
    old_cfg = saved.get("train_config")
    if not isinstance(active_cfg, Mapping) or not isinstance(old_cfg, Mapping):
        return saved
    active = active_cfg.get("run")
    old = old_cfg.get("run")
    if not isinstance(active, Mapping) or "steps" not in active or not isinstance(old, Mapping):
        return saved
    if "steps" not in old and expected.get("run_id") and saved.get("run_id") == expected["run_id"]:
        return {**saved, "train_config": {**old_cfg, "run": {**old, "steps": active["steps"]}}}
    if old.get("steps") != active["steps"]:
        raise ValueError(
            f"Full resume requires the original run ID and --steps budget "
            f"(checkpoint={old.get('steps', 'legacy run ID')}, requested={active['steps']}). "
            "Use --warm-start-from to load weights and start a new schedule."
        )
    return saved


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
    pending_eval_step: int | None = None,
    pending_eval_id: str | None = None,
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
        "pending_eval_id": pending_eval_id if pending_eval_step is not None else None,
        "pending_eval_step": int(pending_eval_step) if pending_eval_step is not None else None,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    notify_checkpoint_saved(path, step)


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
    ckpt_meta_out: dict[str, Any] | None = None,
) -> tuple[int, list[dict[str, Any]], str | None]:
    """Restore full continuation state (or explicit weights-only warm start) (#211, #310, #320)."""
    import numpy as np
    import torch

    from presto.models.presto import clean_state_dict

    ckpt = torch.load(path, map_location=device, weights_only=False)
    # Enforce checkpoint payload schema version BEFORE any fingerprint or state mutation (#320)
    schema_ver = validate_checkpoint_payload_schema(ckpt, path=path)
    # Validate continuation fingerprint BEFORE mutating model/optimizer/EMA/RNG/sampler state (#310)
    if (not weights_only_warm_start) and expected_fingerprint is not None:
        saved_fp = ckpt.get("continuation_fingerprint")
        if not isinstance(saved_fp, Mapping):
            raise ValueError(
                f"Checkpoint {path} is missing continuation_fingerprint required to verify "
                "data/embargo/recipe parity on full resume (use warm_start_from for weights-only)."
            )
        saved_fp = _check_step_budget(saved_fp, expected_fingerprint)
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
    if ckpt_meta_out is not None:
        ckpt_meta_out.clear()
        ckpt_meta_out["checkpoint_schema_version"] = schema_ver
        ckpt_meta_out["model_version"] = ckpt.get("model_version")
        ckpt_meta_out["has_pending_eval_marker"] = "pending_eval_step" in ckpt
        ckpt_meta_out["pending_eval_id"] = ckpt.get("pending_eval_id")
        raw_pending = ckpt.get("pending_eval_step")
        ckpt_meta_out["pending_eval_step"] = int(raw_pending) if raw_pending is not None else None
    return int(ckpt.get("step", 0)), list(ckpt.get("val_history") or []), ckpt.get("run_id")


def determine_pending_eval_step(
    restored_step: int,
    val_history: Sequence[Mapping[str, Any]],
    *,
    pending_eval_step: int | None,
    has_explicit_marker: bool,
    eval_every_steps: int,
    total_steps: int,
) -> int | None:
    """Determine whether a resumed checkpoint has unfinished evaluation work (#318).

    - Checkpoints written with an explicit ``pending_eval_step`` marker are authoritative:
      an integer step requires evaluation recovery before advancing/finalizing; ``None`` means
      no evaluation is pending (ordinary periodic saves and completed checkpoints).
    - Older checkpoints lacking the ``pending_eval_step`` key infer pending evaluation ONLY
      when ``restored_step`` falls on an evaluation boundary (``% eval_every_steps == 0`` or
      ``== total_steps``) AND no record for ``restored_step`` exists in ``val_history``.
    """
    if has_explicit_marker:
        return int(pending_eval_step) if pending_eval_step is not None else None
    step_i = int(restored_step)
    if step_i <= 0:
        return None
    is_eval_boundary = (eval_every_steps > 0 and step_i % int(eval_every_steps) == 0) or (
        step_i == int(total_steps)
    )
    if not is_eval_boundary:
        return None
    for rec in val_history:
        if isinstance(rec, Mapping) and rec.get("step") is not None:
            try:
                if int(rec["step"]) == step_i:
                    return None
            except (TypeError, ValueError):
                continue
    return step_i


def _trajectory_row_matches(
    rec: Mapping[str, Any],
    *,
    run_id: str,
    target_step: int,
    allow_missing_run_id: bool = False,
) -> bool:
    if rec.get("step") is None:
        return False
    try:
        rec_step = int(rec["step"])
    except (TypeError, ValueError):
        return False
    if rec_step != target_step:
        return False
    rec_rid = rec.get("run_id")
    if rec_rid is None:
        return bool(allow_missing_run_id)
    return str(rec_rid) == str(run_id)


def read_val_trajectory_record(
    val_path: Path,
    *,
    run_id: str,
    step: int,
    allow_missing_run_id: bool = False,
) -> dict[str, Any] | None:
    """Return the latest persisted trajectory record for ``(run_id, step)`` (#318, #335, #336)."""
    if not val_path.is_file():
        return None
    match: dict[str, Any] | None = None
    target_step = int(step)
    for raw_ln in val_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if isinstance(rec, dict) and _trajectory_row_matches(
            rec, run_id=run_id, target_step=target_step, allow_missing_run_id=allow_missing_run_id
        ):
            match = rec
    return match


def upsert_val_history_record(
    val_history: list[dict[str, Any]],
    record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Apply the JSONL identity and duplicate policy to checkpoint history in place."""
    val_history[:] = _upsert_evaluation_records(
        val_history, dict(record), allow_missing_run_id=record.get("run_id") is None
    )
    return val_history


def _upsert_evaluation_records(
    records: list[dict[str, Any]], record: dict[str, Any], *, allow_missing_run_id: bool
) -> list[dict[str, Any]]:
    run_id = str(record.get("run_id"))
    step = int(record["step"])
    out = []
    replaced = False
    for prev in records:
        if not _trajectory_row_matches(
            prev, run_id=run_id, target_step=step, allow_missing_run_id=allow_missing_run_id
        ):
            out.append(prev)
        elif not replaced:
            out.append(record)
            replaced = True
    if not replaced:
        out.append(record)
    return out


def upsert_val_trajectory_record(
    val_path: Path,
    record: Mapping[str, Any],
    *,
    run_id: str,
    allow_missing_run_id: bool = False,
) -> None:
    """Atomically upsert a ``val_trajectory.jsonl`` row keyed by ``(run_id, step)`` (#318, #336).

    Deduplicates any prior matching rows for ``(run_id, step)`` while preserving unrelated runs so
    reads and writes always obey the exact same row-identity contract.
    """
    rec_d = dict(record)
    rec_d["run_id"] = str(run_id)
    records: list[dict[str, Any]] = []
    if val_path.is_file():
        for raw_ln in val_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    out_records = _upsert_evaluation_records(
        records, rec_d, allow_missing_run_id=allow_missing_run_id
    )
    val_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = val_path.with_suffix(val_path.suffix + ".tmp")
    tmp.write_text(
        "".join(json.dumps(r) + "\n" for r in out_records),
        encoding="utf-8",
    )
    tmp.replace(val_path)


def run_durable_evaluation_step(
    *,
    step: int,
    run_id: str,
    val_history: list[dict[str, Any]],
    val_path: Path,
    save_checkpoint_fn: Callable[[int, int | None, bool], None],
    evaluate_fn: Callable[[int], dict[str, Any]],
    already_saved_pending: bool = False,
    evaluation_id: str | None = None,
    on_result_fn: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run or recover one evaluation step durably without stale replay or split state (#318/#335).

    State transitions:
      1. On a fresh evaluation (``already_saved_pending=False``), persist checkpoint with
         ``pending_eval_step=step`` and ALWAYS invoke ``evaluate_fn(step)`` — never silently reuse
         a stale ``val_trajectory.jsonl`` row from an earlier run.
      2. On interrupted-evaluation recovery (``already_saved_pending=True``), replay an exact
         ``(run_id, step, evaluation_id)`` row only. The caller saves the same unique ID in the
         pending checkpoint. Legacy checkpoints without an ID must evaluate again.
      3. Run ``on_result_fn(v_rec)`` after inserting ``v_rec`` into ``val_history``, then re-upsert
         the finalized record into ``val_history`` and ``val_path`` so history, JSONL, and the
         final checkpoint store the exact same finalized record.
      4. Persist checkpoint with ``pending_eval_step=None`` and ``include_val=True``.
    """
    step_i = int(step)
    existing: dict[str, Any] | None = None
    if not already_saved_pending:
        save_checkpoint_fn(step_i, step_i, False)
    elif evaluation_id:
        candidate = read_val_trajectory_record(val_path, run_id=run_id, step=step_i)
        if candidate is not None and candidate.get("evaluation_id") == evaluation_id:
            existing = candidate
    if existing is not None:
        v_rec = dict(existing)
    else:
        v_rec = dict(evaluate_fn(step_i))
    if evaluation_id:
        v_rec["evaluation_id"] = evaluation_id
    v_rec["step"] = step_i
    v_rec["run_id"] = str(run_id)
    upsert_val_history_record(val_history, v_rec)
    if on_result_fn is not None:
        on_result_fn(v_rec)
        # Re-upsert so any fields attached by on_result_fn (e.g. stage_interference) live in
        # val_history, val_trajectory.jsonl, AND the final checkpoint snapshot identically (#336).
        upsert_val_history_record(val_history, v_rec)
    upsert_val_trajectory_record(val_path, v_rec, run_id=run_id)
    save_checkpoint_fn(step_i, None, True)
    return v_rec


def resolve_auto_resume_checkpoint(
    *,
    out_dir: Path,
    vol_out_prefix: str,
    fetch_fn: Any | None = None,
    resume_from: str = "",
    auto_resume: bool = False,
    require_remote_backend: bool = False,
) -> tuple[str, Path | None, bool]:
    """Resolve an idempotent Spot auto-resume checkpoint without discarding prior progress (#317).

    Returns ``(effective_resume_from, local_ckpt_path, did_auto_resume)``:
      1. Explicit ``resume_from`` always takes precedence (``did_auto_resume=False``).
      2. If ``auto_resume`` is False, returns ``("", None, False)``.
      3. Checks local ``out_dir / "last.pt"`` first (same-disk restart); fails loudly if empty.
      4. Otherwise queries ``fetch_fn(f"{vol_out_prefix}/last.pt")``:
         - Confirmed absence (``FileNotFoundError`` / remote ``NotFoundError`` / ``None``)
           returns ``("", None, False)`` for a clean fresh start.
         - Operational read/backend failures (timeouts, auth/permission errors, runtime errors,
           unavailable configured volume, or empty downloaded files) raise
           ``CheckpointLookupError`` with the remote path and original cause instead of
           silently restarting from step 0.
    """
    if resume_from:
        return resume_from, None, False
    if not auto_resume:
        return "", None, False
    local_last = out_dir / "last.pt"
    if local_last.exists():
        if local_last.is_file() and local_last.stat().st_size > 0:
            return str(local_last), local_last, True
        raise CheckpointLookupError(
            f"Local auto-resume checkpoint is empty or unreadable: {local_last}"
        )
    if vol_out_prefix:
        remote_rel = f"{vol_out_prefix}/last.pt"
        if fetch_fn is None:
            if require_remote_backend:
                raise CheckpointLookupError(
                    f"Auto-resume requested remote recovery for {remote_rel!r}, "
                    "but the configured remote volume backend is unavailable."
                )
            return "", None, False
        try:
            pulled = fetch_fn(remote_rel)
        except Exception as exc:
            if _is_confirmed_remote_not_found(exc):
                return "", None, False
            raise CheckpointLookupError(
                f"Auto-resume checkpoint lookup failed for {remote_rel!r}: {exc}"
            ) from exc
        if pulled is None:
            return "", None, False
        if isinstance(pulled, Path) and pulled.is_file() and pulled.stat().st_size > 0:
            return str(pulled), pulled, True
        raise CheckpointLookupError(
            f"Auto-resume checkpoint lookup for {remote_rel!r} returned empty or missing file: "
            f"{pulled!r}"
        )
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
