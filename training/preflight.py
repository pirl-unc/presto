"""Local Hitlist v2 preflight, split-protection verification, and external panel resolution (#311).

Separates a self-contained Hitlist v20+ release from optional historical comparison bundles so:
  1. An offline local Hitlist v2 release + protection file runs end-to-end with zero historical
     volume access.
  2. Explicitly requested comparison panels and mandatory protection are verified together BEFORE
     provisioning compute or sampling, reporting ALL missing dependencies in a single error.
  3. Every resolved release, embargo sidecar, and external evaluation file records exact paths,
     sizes, and SHA-256 digests in the run manifest while keeping canonical ``TEST`` sealed.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from pathlib import Path
from typing import Any

from ..data.corpus_loader import load_protected_embargo_sidecar
from ..data.hitlist_v2_cache import _hash_protected_embargo
from ..data.hitlist_v2_loader import (
    is_hitlist_v2_release_dir,
    verify_hitlist_v2_release_integrity,
)
from .checkpoints import (
    PPV_EXP_NAME,
    VAL_PARQUET_VOL_DIR,
    WAVE9B_VOL_DIR,
)
from .train_config import TrainConfig

# Versioned external comparison panels (optional relative to a standalone Hitlist v20+ release).
# Each entry maps resource_key -> ordered candidate relative paths (preferred version first).
HISTORICAL_COMPARISON_PANELS: dict[str, dict[str, tuple[str, ...]]] = {
    "part_b": {
        "allele_cat": (f"{PPV_EXP_NAME}/inputs/allele_catalog.json",),
        "ppv_suite": (f"{PPV_EXP_NAME}/inputs/part_b_proteome_decoy_suite.json.gz",),
    },
    "affinity": {
        "aff_val": (f"{VAL_PARQUET_VOL_DIR}/affinity-validation.parquet",),
    },
    "half_life": {
        "hl_val": (f"{VAL_PARQUET_VOL_DIR}/purified-half_life-validation.parquet",),
    },
    "tcell": {
        "tc_val": (f"{VAL_PARQUET_VOL_DIR}/tcell-val.parquet",),
    },
    "cross_species": {
        "xsp_val": (
            f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v2.parquet",
            f"{WAVE9B_VOL_DIR}/wave9b_cross_species_val_v1.parquet",
        ),
    },
    "expanded_stability": {
        "exp_stab_val": (
            "expanded_stability_val.parquet",
            "2026-12-25_presto-v14b-uncapped/expanded_stability_val.parquet",
        ),
    },
}

ALL_COMPARISON_PANEL_NAMES: frozenset[str] = frozenset(HISTORICAL_COMPARISON_PANELS.keys())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_comparison_panels_spec(spec: str) -> tuple[str, tuple[str, ...]]:
    """Parse ``comparison_panels`` into ``(mode, panel_names)``.

    Modes:
      - ``"none"``: zero external comparison bundles (pure Hitlist v2 native evaluation).
      - ``"auto"``: load and verify any panels present locally/on volume; mark absent ones
        ``disabled_not_staged`` without failing offline runs.
      - ``"required"``: fail fast before sampling if ANY requested panel is missing.
    """
    raw = str(spec or "auto").strip().lower()
    if raw in ("none", "native", "native_only", "off", "disabled"):
        return "none", ()
    if raw == "auto":
        return "auto", tuple(HISTORICAL_COMPARISON_PANELS.keys())
    if raw in ("historical", "all", "required"):
        return "required", tuple(HISTORICAL_COMPARISON_PANELS.keys())
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = [p for p in parts if p not in ALL_COMPARISON_PANEL_NAMES]
    if unknown:
        valid = ", ".join(sorted(ALL_COMPARISON_PANEL_NAMES))
        raise ValueError(
            f"Unknown comparison_panels entry {unknown!r}; use 'none', 'auto', 'historical', "
            f"or a comma-separated subset of: {valid}"
        )
    deduped = tuple(dict.fromkeys(parts))
    return "required", deduped


def _locate_existing_file(
    rel_candidates: tuple[str, ...],
    *,
    release_dir: Path | None = None,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    fetch_fn: Callable[[str], Path] | None = None,
) -> tuple[Path | None, str | None]:
    for rel in rel_candidates:
        p_direct = Path(rel)
        if p_direct.is_file() and p_direct.stat().st_size > 0:
            return p_direct, rel
        for base in (release_dir, local_root, mounted_vol):
            if base is None:
                continue
            cand = base / rel
            if cand.is_file() and cand.stat().st_size > 0:
                return cand, rel
        if fetch_fn is not None:
            try:
                pulled = fetch_fn(rel)
                if isinstance(pulled, Path) and pulled.is_file() and pulled.stat().st_size > 0:
                    return pulled, rel
            except Exception:  # noqa: BLE001
                continue
    return None, None


def resolve_embargo_sidecar(
    explicit_file: str,
    *,
    release_dir: Path | None,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    fetch_fn: Callable[[str], Path] | None = None,
    release_export_spec: str = "",
) -> Path | None:
    """Resolve explicit files in preflight order. Implicit protection belongs to the release."""
    explicit = explicit_file.strip()
    if explicit:
        path, _ = _locate_existing_file(
            (explicit,), release_dir=release_dir, local_root=local_root, mounted_vol=mounted_vol
        )
        if path is not None:
            return path
        remote_name = explicit
    else:
        filename = "protected_embargo_peptides.json.gz"
        if release_dir is not None and (release_dir / filename).is_file():
            return release_dir / filename
        if not release_export_spec:
            return None
        remote_name = f"{release_export_spec}/{filename}"

    if fetch_fn is not None:
        try:
            fetched = fetch_fn(remote_name)
        except FileNotFoundError:
            pass
        else:
            if fetched.is_file() and fetched.stat().st_size > 0:
                return fetched
            raise FileNotFoundError(f"Missing or empty protected embargo sidecar: {remote_name!r}")
    if explicit:
        raise FileNotFoundError(f"Explicit --protected-embargo-file not found: {explicit!r}")
    return None


def resolve_release_dir(
    hitlist_export_dir: str,
    *,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
) -> Path | None:
    """Locate an already-staged Hitlist v2 release directory locally or on mounted volume."""
    spec = str(hitlist_export_dir or "").strip().rstrip("/")
    if not spec:
        return None
    for cand in (
        Path(spec),
        (local_root / spec) if local_root is not None else None,
        (mounted_vol / spec) if mounted_vol is not None else None,
    ):
        if cand is not None and is_hitlist_v2_release_dir(cand):
            return cand
    return None


def resolve_external_comparison_panels(
    spec: str,
    *,
    release_dir: Path | None = None,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    fetch_fn: Callable[[str], Path] | None = None,
    release_export_spec: str = "",
) -> tuple[dict[str, Path], dict[str, Any], list[str]]:
    """Resolve and verify requested external comparison panels without short-circuiting (#311)."""
    mode, panels = parse_comparison_panels_spec(spec)
    paths: dict[str, Path] = {}
    panel_records: dict[str, Any] = {}
    missing_errors: list[str] = []

    if mode == "none":
        for pname in HISTORICAL_COMPARISON_PANELS:
            panel_records[pname] = {"status": "disabled_by_config", "files": {}}
        return paths, {"mode": mode, "panels": panel_records}, missing_errors

    for pname in HISTORICAL_COMPARISON_PANELS:
        if pname not in panels:
            panel_records[pname] = {"status": "disabled_by_config", "files": {}}
            continue
        file_specs = HISTORICAL_COMPARISON_PANELS[pname]
        resolved_files: dict[str, Any] = {}
        panel_missing: list[str] = []
        panel_paths: dict[str, Path] = {}
        for key, rel_cands in file_specs.items():
            eff_cands = rel_cands
            if pname == "expanded_stability" and release_export_spec:
                eff_cands = (
                    f"{release_export_spec}/expanded_stability_val.parquet",
                    *rel_cands,
                )
            found_p, matched_rel = _locate_existing_file(
                eff_cands,
                release_dir=release_dir,
                local_root=local_root,
                mounted_vol=mounted_vol,
                fetch_fn=fetch_fn,
            )
            if found_p is None:
                panel_missing.append(f"{pname}.{key} (candidates: {', '.join(eff_cands)})")
            else:
                panel_paths[key] = found_p
                resolved_files[key] = {
                    "matched_rel": matched_rel,
                    "path": str(found_p),
                    "size_bytes": int(found_p.stat().st_size),
                    "sha256": _sha256_file(found_p),
                }
        if panel_missing:
            if mode == "required":
                missing_errors.extend(panel_missing)
                panel_records[pname] = {
                    "status": "missing_required",
                    "missing": panel_missing,
                    "files": resolved_files,
                }
            else:
                panel_records[pname] = {
                    "status": "disabled_not_staged",
                    "missing": panel_missing,
                    "files": {},
                }
        else:
            paths.update(panel_paths)
            panel_records[pname] = {
                "status": "staged_and_verified",
                "files": resolved_files,
            }

    return paths, {"mode": mode, "panels": panel_records}, missing_errors


def preflight_hitlist_v2_run(
    cfg: TrainConfig,
    *,
    local_root: Path | None = None,
    mounted_vol: Path | None = None,
    fetch_fn: Callable[[str], Path] | None = None,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Run fail-closed local preflight verifying release, protection, and requested panels (#311).

    Reports ALL missing dependencies together in a single error rather than failing piecemeal.
    Never touches canonical ``TEST`` (``test_accessed=False``).
    """
    cfg.validate_for_launch()
    errors: list[str] = []
    eff_local = (
        local_root
        if local_root is not None
        else (Path(cfg.run.local_data_dir) if cfg.run.local_data_dir else None)
    )
    release_spec = str(cfg.run.hitlist_export_dir or "").strip().rstrip("/")
    release_dir = resolve_release_dir(
        release_spec,
        local_root=eff_local,
        mounted_vol=mounted_vol,
    )
    release_integrity: dict[str, Any] | None = None
    if not release_spec:
        errors.append("Missing required --hitlist-export-dir pointing to a Hitlist v2 release.")
    elif release_dir is None:
        errors.append(f"Hitlist v2 release directory not found or incomplete: {release_spec!r}")
    else:
        try:
            release_integrity = verify_hitlist_v2_release_integrity(
                release_dir, verify_checksums=bool(verify_checksums)
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Hitlist v2 release integrity check failed: {exc}")

    # Mandatory/bundled split protection is ALWAYS verified even when comparison_panels='none'
    embargo_info: dict[str, Any] = {
        "source": "native_hitlist_splits_only",
        "path": None,
        "sha256": "none",
        "cls1_exact": 0,
        "cls2_exact": 0,
    }
    explicit_embargo = str(cfg.run.protected_embargo_file or "").strip()
    try:
        embargo_path = resolve_embargo_sidecar(
            explicit_embargo,
            release_dir=release_dir,
            local_root=eff_local,
            mounted_vol=mounted_vol,
            fetch_fn=fetch_fn,
            release_export_spec=release_spec,
        )
    except FileNotFoundError as exc:
        errors.append(str(exc))
        embargo_path = None

    if embargo_path is not None:
        try:
            prot = load_protected_embargo_sidecar(embargo_path)
            embargo_info = {
                "source": "explicit_sidecar" if explicit_embargo else "release_bundled_sidecar",
                "path": str(embargo_path),
                "file_sha256": _sha256_file(embargo_path),
                "sha256": _hash_protected_embargo(prot),
                "cls1_exact": len(prot.cls1.exact),
                "cls2_exact": len(prot.cls2.exact),
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Failed to load protected embargo sidecar {embargo_path}: {exc}")

    _, ext_manifest, panel_missing = resolve_external_comparison_panels(
        cfg.run.comparison_panels,
        release_dir=release_dir,
        local_root=eff_local,
        mounted_vol=mounted_vol,
        fetch_fn=fetch_fn,
        release_export_spec=release_spec,
    )
    errors.extend(f"Missing requested comparison panel: {m}" for m in panel_missing)

    if errors:
        joined = "\n  - ".join(errors)
        raise FileNotFoundError(
            f"Presto v20 preflight failed with {len(errors)} dependency error(s):\n  - {joined}"
        )

    return {
        "status": "ok",
        "test_accessed": False,
        "release_dir": str(release_dir),
        "release_integrity": release_integrity,
        "embargo": embargo_info,
        "external_comparison_panels": ext_manifest,
        "resolved_model_config": cfg.model.to_dict(),
        "effective_train_config": cfg.to_dict(),
    }


def format_stream_supervision_status(
    *,
    staged_rows: int,
    drawn_rows: int | None,
    supervised_rows: int | None,
    disabled_reason: str | None = None,
) -> dict[str, Any]:
    """Derive honest per-stream status from actual loader, sampler, and training counts (#311)."""
    staged = max(0, int(staged_rows))
    drawn = None if drawn_rows is None else max(0, int(drawn_rows))
    sup = None if supervised_rows is None else max(0, int(supervised_rows))
    if disabled_reason:
        status = f"disabled:{disabled_reason}"
    elif staged == 0:
        status = "empty"
    elif drawn is None:
        status = "draws_unmeasured"
    elif drawn == 0:
        status = "staged_not_drawn"
    elif sup is None:
        status = "drawn_supervision_unmeasured"
    elif sup == 0:
        status = "drawn_not_supervised"
    else:
        status = "staged_and_supervised"
    return {
        "status": status,
        "staged_rows": staged,
        "drawn_rows": drawn,
        "supervised_rows": sup,
    }


__all__ = [
    "ALL_COMPARISON_PANEL_NAMES",
    "HISTORICAL_COMPARISON_PANELS",
    "format_stream_supervision_status",
    "parse_comparison_panels_spec",
    "preflight_hitlist_v2_run",
    "resolve_embargo_sidecar",
    "resolve_external_comparison_panels",
    "resolve_release_dir",
]
