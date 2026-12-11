#!/usr/bin/env python3
"""Lightweight auto-updating live metrics dashboard for Presto v5.0 Phase 1+2.

Zero external Python dependencies (stdlib only, ~25 MB RSS). Serves a dark scientific
dashboard on http://127.0.0.1:8765 auto-refreshing every 10s from:
  1. Live local runplz driver logs (`modal_runs/2026-12-09_presto-v50-p12*/*.log`)
  2. Background Modal Volume sync of `metrics.json`, `val_trajectory.jsonl`, `telemetry.jsonl`
     across all arms (`V0`, `V1`, `V1_warm..V4_warm`).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
EXP_NAME = EXP_DIR.name
SYNC_DIR = EXP_DIR / "results" / "live_sync"
MODAL_BIN = "/Users/iskander/code/shared-virtual-env/bin/modal"

ARMS = [
    "V0_ctrl_monotone_legacy",
    "V1_uni_biophys_hard",
    "V1_warm_biophys_hard",
    "V2_warm_biophys_soft",
    "V3_warm_biophys_cneg",
    "V4_warm_biophys_qapc",
    "W2A_legacy_otfnorm_asinh",
    "W2B_legacy_per_endpoint_asinh",
    "W2C_legacy_focal25_asinh",
    "W2D_v5fix_per_endpoint_asinh",
    "W3A_famo_adaln_swiglu",
    "W3B_wmean_adaln_focal25",
    "W3C_famo_adaln_longlen",
    "W4A_famo_contlen_emplen",
    "W4B_famo_contlen_union58",
    "W4C_wmean_focal25_union58",
    "W5A_w4b_infonce_rank",
    "W5B_w4b_infonce_rank_curr",
    "W5C_w4c_wmean_infonce_curr",
    "W6A_w5b_scoped_lowinfonce",
    "W6B_w5c_scoped_lowinfonce",
    "W6C_w6a_composable_sourcectx",
    "W7A_w6c_hitlist2109_v2_mech",
    "W7S_scale_d384_L6_4k",
    "W7B1_datadriven_structural_priors",
    "W7B2_hybrid_ms_bulk_priors",
    "W7B3_strong_decorr_sharpreg_priors",
    "W8A1_unified_groove_topo",
    "W8A2_unified_groove_seqonly",
]

ARM_COLORS = {
    "V0_ctrl_monotone_legacy": "#94a3b8",
    "V1_uni_biophys_hard": "#f87171",
    "V1_warm_biophys_hard": "#38bdf8",
    "V2_warm_biophys_soft": "#34d399",
    "V3_warm_biophys_cneg": "#fbbf24",
    "V4_warm_biophys_qapc": "#c084fc",
    "W2A_legacy_otfnorm_asinh": "#22d3ee",
    "W2B_legacy_per_endpoint_asinh": "#4ade80",
    "W2C_legacy_focal25_asinh": "#fb923c",
    "W2D_v5fix_per_endpoint_asinh": "#f472b6",
    "W3A_famo_adaln_swiglu": "#a3e635",
    "W3B_wmean_adaln_focal25": "#e879f9",
    "W3C_famo_adaln_longlen": "#facc15",
    "W4A_famo_contlen_emplen": "#2dd4bf",
    "W4B_famo_contlen_union58": "#60a5fa",
    "W4C_wmean_focal25_union58": "#fb7185",
    "W5A_w4b_infonce_rank": "#38bdf8",
    "W5B_w4b_infonce_rank_curr": "#34d399",
    "W5C_w4c_wmean_infonce_curr": "#f59e0b",
    "W6A_w5b_scoped_lowinfonce": "#06b6d4",
    "W6B_w5c_scoped_lowinfonce": "#8b5cf6",
    "W6C_w6a_composable_sourcectx": "#10b981",
    "W7A_w6c_hitlist2109_v2_mech": "#f43f5e",
    "W7S_scale_d384_L6_4k": "#eab308",
    "W7B1_datadriven_structural_priors": "#38bdf8",
    "W7B2_hybrid_ms_bulk_priors": "#22c55e",
    "W7B3_strong_decorr_sharpreg_priors": "#d946ef",
    "W8A1_unified_groove_topo": "#14b8a6",
    "W8A2_unified_groove_seqonly": "#f97316",
}

SOTA_BASELINES = [
    {
        "name": "v4.9 B3 (parent)",
        "ppv99_i": 0.5125,
        "ppv99_ii": 0.3917,
        "ppv999_i": 0.2046,
        "ppv999_ii": 0.2667,
        "ic50_i": 0.7689,
        "ic50_ii": 0.5900,
        "hl_rho": 0.5560,
        "cd8": 0.6612,
        "cd4": 0.5820,
    },
    {
        "name": "v4.10 C4 (best Cls I)",
        "ppv99_i": 0.5314,
        "ppv99_ii": 0.4000,
        "ppv999_i": 0.2166,
        "ppv999_ii": 0.2417,
        "ic50_i": 0.8053,
        "ic50_ii": 0.6229,
        "hl_rho": 0.5796,
        "cd8": 0.6590,
        "cd4": 0.5850,
    },
    {
        "name": "NetMHCpan 4.2 — EL (%Rank_EL)",
        "ppv99_i": 0.5162,
        "ppv99_ii": None,
        "ppv999_i": 0.2288,
        "ppv999_ii": None,
        "ic50_i": None,
        "ic50_ii": None,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "NetMHCpan 4.2 — BA (%Rank_BA)",
        "ppv99_i": 0.4088,
        "ppv99_ii": None,
        "ppv999_i": 0.1586,
        "ppv999_ii": None,
        "ic50_i": 0.7584,
        "ic50_ii": None,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "MHCflurry 2.3 — Presentation",
        "ppv99_i": 0.5051,
        "ppv99_ii": None,
        "ppv999_i": 0.2321,
        "ppv999_ii": None,
        "ic50_i": None,
        "ic50_ii": None,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "MHCflurry 2.3 — Affinity",
        "ppv99_i": 0.4659,
        "ppv99_ii": None,
        "ppv999_i": 0.1502,
        "ppv999_ii": None,
        "ic50_i": 0.7794,
        "ic50_ii": None,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "NetMHCIIpan 4.3 — EL (%Rank_EL)",
        "ppv99_i": None,
        "ppv99_ii": 0.4333,
        "ppv999_i": None,
        "ppv999_ii": 0.2417,
        "ic50_i": None,
        "ic50_ii": None,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "NetMHCIIpan 4.3 — BA (%Rank_BA)",
        "ppv99_i": None,
        "ppv99_ii": 0.2333,
        "ppv999_i": None,
        "ppv999_ii": 0.0938,
        "ic50_i": None,
        "ic50_ii": 0.7705,
        "hl_rho": None,
        "cd8": None,
        "cd4": None,
    },
    {
        "name": "NetMHCstabpan 1.0 (clean74)",
        "ppv99_i": None,
        "ppv99_ii": None,
        "ppv999_i": None,
        "ppv999_ii": None,
        "ic50_i": None,
        "ic50_ii": None,
        "hl_rho": 0.3423,
        "hl_clean74": 0.3423,
        "cd8": None,
        "cd4": None,
    },
]

_STEP_RE = re.compile(
    r"modular step=(\d+)/(\d+)\s+loss=([0-9.eE+-]+)\s+lr=([0-9.eE+-]+)\s+gnorm=([0-9.eE+-]+)\s+"
    r"s/step=([0-9.]+)\s+wait=([0-9.]+)ms(?:\s+gpu_busy=([0-9.]+)%)?"
    r"\s+vram=([0-9.]+)(?:/([0-9.]+))?GB\s+elapsed=([0-9.]+)s"
)
_ARM_READY_RE = re.compile(r"\[v50-p12:([^\]]+)\]\s+Ready Index=")
_VAL_LINE_RE = re.compile(
    r"\[v50-val:([^\]]+)\]\s+step=\s*(\d+).*?1:99 I=([0-9.]+)\s+\(MS=([0-9.]+)\)\s*\|\s*"
    r"II=([0-9.]+)\s*\|\s*IC50 I=([0-9.]+)\s+II=([0-9.]+)\s+HL=([0-9.]+)"
)
_GPU_RE = re.compile(r"observed_gpu=([^\n]+)")
_PROBE_RE = re.compile(r"vram-probe:.*auto_micro_max_rows=(\d+)")
_GC_RE = re.compile(r"grad-checkpoint:\s*enabled=(True|False)")
_CACHE_RE = re.compile(r"Loaded shared ObservationIndex\(.*?\).*?cached=(True|False)")

_last_modal_sync = 0.0
_sync_lock = threading.Lock()


def _sync_modal_small_files() -> None:
    """Pull lightweight metrics.json / val_trajectory.jsonl / telemetry.jsonl from Modal Volume."""
    global _last_modal_sync
    if not Path(MODAL_BIN).is_file():
        return
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        arm_dir = SYNC_DIR / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("metrics.json", "val_trajectory.jsonl", "telemetry.jsonl"):
            # Skip already-complete files on finished historical arms to keep sync fast
            dst = arm_dir / fn
            if (
                dst.is_file()
                and dst.stat().st_size > 10
                and not arm.startswith(("W5", "W6", "W7"))
                and (arm_dir / "metrics.json").is_file()
            ):
                continue
            remote = f"{EXP_NAME}/fits/{arm}/{fn}"
            subprocess.run(
                [MODAL_BIN, "volume", "get", "--force", "presto-checkpoints", remote, str(dst)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
    _last_modal_sync = time.time()


def _modal_sync_loop() -> None:
    while True:
        try:
            with _sync_lock:
                _sync_modal_small_files()
        except Exception:
            pass
        time.sleep(60)


def _find_latest_log() -> Path | None:
    candidates: list[Path] = []
    for pat in ("modal_runs/2026-12-09_presto-v50-p12*/*.log", "modal_runs/2026-12-08_presto-v50-p12*/*.log"):
        candidates.extend(REPO_ROOT.glob(pat))
    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _parse_live_log(log_path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "log_file": str(log_path.name) if log_path else None,
        "log_mtime": log_path.stat().st_mtime if log_path else None,
        "observed_gpu": None,
        "active_arm": None,
        "auto_cap": None,
        "grad_ckpt": None,
        "index_cached": None,
        "steps_by_arm": {},
        "vals_by_arm": {},
        "tail": [],
    }
    if log_path is None:
        return out
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    out["tail"] = lines[-25:]
    cur_arm: str | None = None
    for ln in lines:
        if m := _GPU_RE.search(ln):
            out["observed_gpu"] = m.group(1).strip()
        if m := _ARM_READY_RE.search(ln):
            cur_arm = m.group(1).strip()
            out["active_arm"] = cur_arm
        if m := _PROBE_RE.search(ln):
            out["auto_cap"] = int(m.group(1))
        if m := _GC_RE.search(ln):
            out["grad_ckpt"] = m.group(1) == "True"
        if m := _CACHE_RE.search(ln):
            out["index_cached"] = m.group(1) == "True"
        if cur_arm and (m := _STEP_RE.search(ln)):
            rec = {
                "step": int(m.group(1)),
                "max_steps": int(m.group(2)),
                "loss": float(m.group(3)),
                "lr": float(m.group(4)),
                "gnorm": float(m.group(5)),
                "s_per_step": float(m.group(6)),
                "wait_ms": float(m.group(7)),
                "gpu_busy": float(m.group(8)) if m.group(8) else None,
                "vram_gb": float(m.group(9)),
                "vram_peak_gb": float(m.group(10)) if m.group(10) else float(m.group(9)),
                "elapsed_s": float(m.group(11)),
            }
            out["steps_by_arm"].setdefault(cur_arm, []).append(rec)
        if m := _VAL_LINE_RE.search(ln):
            arm_v = m.group(1).strip()
            out["vals_by_arm"].setdefault(arm_v, []).append(
                {
                    "step": int(m.group(2)),
                    "ppv99_i": float(m.group(3)),
                    "ms99_i": float(m.group(4)),
                    "ppv99_ii": float(m.group(5)),
                    "ic50_i": float(m.group(6)),
                    "ic50_ii": float(m.group(7)),
                    "hl_rho": float(m.group(8)),
                }
            )
    return out


def _extract_val_point(step: int, m: dict[str, Any]) -> dict[str, Any]:
    pb = m.get("part_b_ppv", {})
    af = m.get("affinity", {})
    hl = m.get("half_life_clsI", {})
    hl_clean = m.get("half_life_clsI_clean74", {})
    tc = m.get("tcell", {})
    bp = m.get("bio_priors", {})
    return {
        "step": int(step),
        "ppv99_i": pb.get("clsI_1to99", {}).get("mean_pres"),
        "ms99_i": pb.get("clsI_1to99", {}).get("mean_ms_obs"),
        "ppv99_ii": pb.get("clsII_1to99", {}).get("mean_pres"),
        "ms99_ii": pb.get("clsII_1to99", {}).get("mean_ms_obs"),
        "ppv999_i": pb.get("clsI_1to999", {}).get("mean_pres"),
        "ms999_i": pb.get("clsI_1to999", {}).get("mean_ms_obs"),
        "ppv999_ii": pb.get("clsII_1to999", {}).get("mean_pres"),
        "ms999_ii": pb.get("clsII_1to999", {}).get("mean_ms_obs"),
        "ic50_i": af.get("ic50_clsI", {}).get("spearman"),
        "ic50_ii": af.get("ic50_clsII", {}).get("spearman"),
        "hl_rho": hl.get("spearman"),
        "hl_clean74": hl_clean.get("spearman"),
        "hl_r": hl.get("pearson"),
        "cd8": (tc.get("clsI_cd8_recog") or tc.get("cd8") or {}).get("auroc")
        if isinstance(tc, dict)
        else None,
        "cd4": (tc.get("clsII_cd4_recog") or tc.get("cd4") or {}).get("auroc")
        if isinstance(tc, dict)
        else None,
        "bio_priors_pass": _count_bio_priors(bp) if bp else None,
    }


def _count_bio_priors(bp: dict[str, float]) -> str:
    checks = [
        bp.get("dPres_I_B2M_KO", 0) < -0.1,
        bp.get("dPres_I_TAP1_KO", 0) < -0.1,
        bp.get("dPres_I_TAP2_KO", 0) < -0.1,
        bp.get("dPres_I_IFNG", 0) > 0,
        abs(bp.get("dPres_II_B2M_KO", 1.0)) < 1e-6,
        bp.get("dPres_II_CIITA_KO", 0) < -0.1,
        bp.get("dPres_II_HLADM_transduction", 0) > 0.1,
        bp.get("dPres_II_HLA_DOA_KO", 0) > 0.1,
        bp.get("dPres_II_IFNG", 0) > 0,
    ]
    return f"{sum(checks)}/9"


def collect_state() -> dict[str, Any]:
    live = _parse_live_log(_find_latest_log())
    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        arm_dir = SYNC_DIR / arm
        telem_pts: list[dict[str, Any]] = []
        tf = arm_dir / "telemetry.jsonl"
        if tf.is_file():
            for ln in tf.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                    lp = r.get("loss_parts") or {}
                    telem_pts.append(
                        {
                            "step": int(r.get("step", 0)),
                            "loss": float(r.get("loss", 0.0)),
                            "loss_ma100": (
                                float(r["loss_ma100"])
                                if r.get("loss_ma100") is not None
                                else float(r.get("loss", 0.0))
                            ),
                            "primary_loss": (
                                float(lp["primary"]) if lp.get("primary") is not None else None
                            ),
                            "apc_loss": (
                                float(lp["apc_contrast_loss"])
                                if lp.get("apc_contrast_loss") is not None
                                else None
                            ),
                            "gnorm": float(r.get("grad_norm", r.get("gnorm", 0.0))),
                            "s_per_step": float(r.get("sec_per_step", r.get("s_per_step", 0.0))),
                            "vram_gb": float(r.get("vram_gb", 0.0)),
                            "gpu_busy": r.get("gpu_busy_pct"),
                            "wait_ms": r.get("prep_wait_ms"),
                        }
                    )
                except Exception:
                    pass
        # Merge live driver log steps (overrides/appends newer steps not yet synced to Modal Volume)
        live_steps = live["steps_by_arm"].get(arm, [])
        if live_steps:
            by_step = {p["step"]: p for p in telem_pts}
            for p in live_steps:
                prev = by_step.get(p["step"], {})
                merged = {**prev, **p}
                by_step[p["step"]] = merged
            telem_pts = [by_step[s] for s in sorted(by_step)]
        # Compute rolling EMA fallback where loss_ma100 is missing (live driver-log points)
        ema_val: float | None = None
        for p in telem_pts:
            if p.get("loss_ma100") is not None:
                ema_val = float(p["loss_ma100"])
            else:
                v_l = float(p["loss"])
                ema_val = v_l if ema_val is None else (0.35 * v_l + 0.65 * ema_val)
                p["loss_ma100"] = round(ema_val, 5)

        val_pts: list[dict[str, Any]] = []
        vf = arm_dir / "val_trajectory.jsonl"
        if vf.is_file():
            for ln in vf.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                    val_pts.append(_extract_val_point(int(r.get("step", 0)), r.get("metrics", {})))
                except Exception:
                    pass
        for vp in live["vals_by_arm"].get(arm, []):
            if not any(x["step"] == vp["step"] for x in val_pts):
                val_pts.append(vp)
        val_pts.sort(key=lambda x: x["step"])

        final_m = None
        for cand_m in (arm_dir / "metrics.json", EXP_DIR / "results" / f"{arm}_metrics.json"):
            if cand_m.is_file():
                try:
                    raw = json.loads(cand_m.read_text(encoding="utf-8"))
                    final_m = _extract_val_point(int(raw.get("steps", 2000)), raw.get("metrics", {}))
                    final_m["gpu"] = raw.get("observed_gpu")
                    final_m["sec_per_step"] = raw.get("sec_per_step")
                    final_m["peak_vram_gb"] = raw.get("peak_vram_gb")
                    if not any(x["step"] == final_m["step"] for x in val_pts):
                        val_pts.append(final_m)
                    break
                except Exception:
                    pass

        status = "DONE" if final_m else ("RUNNING" if arm == live["active_arm"] else ("PARTIAL" if telem_pts else "PENDING"))
        arms_out[arm] = {
            "color": ARM_COLORS.get(arm, "#e2e8f0"),
            "status": status,
            "telemetry": telem_pts,
            "val": val_pts,
            "final": final_m,
            "latest_step": telem_pts[-1] if telem_pts else None,
        }

    return {
        "timestamp": time.time(),
        "last_modal_sync": _last_modal_sync,
        "live": {k: v for k, v in live.items() if k not in ("steps_by_arm", "vals_by_arm")},
        "arms": arms_out,
        "sota": SOTA_BASELINES,
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Presto v5.0 Live Training Dashboard</title>
<style>
  :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --accent:#38bdf8; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--text); padding:20px; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:12px; }
  h1 { margin:0; font-size:20px; font-weight:700; letter-spacing:-0.01em; }
  .pill { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; color:#93c5fd; }
  .pill.ok { background:#064e3b; color:#6ee7b7; }
  .pill.run { background:#1e3a8a; color:#93c5fd; }
  .kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:12px; margin-bottom:18px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .kpi .label { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }
  .kpi .val { font-size:22px; font-weight:700; margin-top:4px; font-variant-numeric: tabular-nums; }
  .kpi .sub { font-size:11px; color:var(--muted); margin-top:2px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:16px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }
  .card h2 { margin:0 0 10px 0; font-size:14px; font-weight:600; color:#cbd5e1; display:flex; justify-content:space-between; }
  .legend { display:flex; flex-wrap:wrap; gap:10px; font-size:11px; margin-bottom:8px; color:var(--muted); }
  .legend span { display:inline-flex; align-items:center; gap:5px; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  svg { width:100%; height:220px; display:block; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; font-variant-numeric: tabular-nums; }
  th, td { padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; }
  tr.sota td { color:#94a3b8; font-style:italic; }
  pre { margin:0; background:#030712; border:1px solid var(--border); border-radius:8px; padding:10px; font-size:11px; overflow-x:auto; max-height:240px; color:#cbd5e1; line-height:1.45; }
  button { background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:6px; padding:5px 10px; cursor:pointer; font-size:12px; }
  button:hover { background:#334155; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Presto v5.0 Phase 1+2 — Live Training &amp; SoTA Dashboard</h1>
    <div id="subtitle" style="font-size:12px;color:#9ca3af;margin-top:3px;">Loading...</div>
  </div>
  <div style="display:flex;align-items:center;gap:8px;">
    <span id="status-pill" class="pill">CONNECTING</span>
    <button onclick="refreshNow()">Refresh</button>
  </div>
</header>

<div class="kpis" id="kpis"></div>

<div class="grid">
  <div class="card"><h2>Smoothed Loss (loss_ma100, zoomed 0.06–0.22)</h2><div class="legend" id="leg-loss"></div><svg id="svg-loss"></svg></div>
  <div class="card"><h2>Primary Loss vs APC Contrast Loss (synced)</h2><div class="legend" id="leg-parts"></div><svg id="svg-parts"></svg></div>
  <div class="card"><h2>Gradient Norm</h2><div class="legend" id="leg-gnorm"></div><svg id="svg-gnorm"></svg></div>
  <div class="card"><h2>Class I 1:99 MS_Obs PPV (vs NetMHCpan 4.2 EL / MHCflurry 2.3 Pres)</h2><div class="legend" id="leg-ppv1"></div><svg id="svg-ppv1"></svg></div>
  <div class="card"><h2>Class II 1:99 MS_Obs PPV (vs NetMHCIIpan 4.3 EL)</h2><div class="legend" id="leg-ppv2"></div><svg id="svg-ppv2"></svg></div>
  <div class="card"><h2>Exact IC50 Spearman (Class I)</h2><div class="legend" id="leg-ic1"></div><svg id="svg-ic1"></svg></div>
  <div class="card"><h2>Purified Half-Life Class I Spearman</h2><div class="legend" id="leg-hl"></div><svg id="svg-hl"></svg></div>
</div>

<div class="card" style="margin-bottom:18px;">
  <h2>
    <span>Main Benchmark Table — Mass Spec uses MS_Obs (<span id="mode-label">% of Best-in-Class External SoTA</span>)</span>
    <button id="mode-btn" onclick="togglePctMode()">Show Raw</button>
  </h2>
  <div style="overflow-x:auto;"><table id="cmp-table"></table></div>
</div>

<div class="card" style="margin-bottom:18px;">
  <h2><span>Separate Analysis: Unbiased Presentation Pres (no MS) vs. MS_Obs (&Delta; = MS_Obs &minus; Pres)</span></h2>
  <div style="overflow-x:auto;"><table id="pres-ms-table"></table></div>
</div>

<div class="card">
  <h2><span>Active Driver Log Tail</span><span id="log-name" style="font-size:11px;color:#64748b;"></span></h2>
  <pre id="log-tail"></pre>
</div>

<script>
const fmt = (v, d=4) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const BEST_EXT_SOTA = {
  ppv99_i:  { val: 0.5162, tool: 'NetMHCpan 4.2' },
  ppv99_ii: { val: 0.4333, tool: 'NetMHCIIpan 4.3' },
  ppv999_i: { val: 0.2321, tool: 'MHCflurry 2.3' },
  ppv999_ii:{ val: 0.2417, tool: 'NetMHCIIpan 4.3' },
  ic50_i:   { val: 0.7794, tool: 'MHCflurry 2.3' },
  ic50_ii:  { val: 0.7705, tool: 'NetMHCIIpan 4.3*' },
  hl_rho:   { val: 0.3423, tool: 'NetMHCstabpan 1.0 (clean74)' },
  hl_clean74: { val: 0.3423, tool: 'NetMHCstabpan 1.0 (clean74)' },
};
let showPct = true;
function togglePctMode() {
  showPct = !showPct;
  document.getElementById('mode-label').textContent = showPct ? '% of Best-in-Class External SoTA' : 'Raw Metrics';
  document.getElementById('mode-btn').textContent = showPct ? 'Show Raw' : 'Show % of SoTA';
  refreshNow();
}
function fmtCell(v, key) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const num = Number(v);
  const ref = BEST_EXT_SOTA[key];
  if (!showPct || !ref) return fmt(num, 4);
  const pct = (100.0 * num) / ref.val;
  const col = pct >= 100.0 ? '#4ade80' : (pct >= 92.0 ? '#facc15' : '#f87171');
  return `<span title="Raw: ${num.toFixed(4)} vs ${ref.tool} (${ref.val.toFixed(4)})" style="color:${col};font-weight:600;">${pct.toFixed(1)}%</span>`;
}

function renderSVG(svgId, legId, seriesList, refs, opts={}) {
  const svg = document.getElementById(svgId);
  const leg = document.getElementById(legId);
  const W = 520, H = 220, pad = {l:46, r:16, t:14, b:28};
  const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;

  let xs = [], ys = [];
  seriesList.forEach(s => s.pts.forEach(p => { if (p.y !== null && p.y !== undefined && Number.isFinite(p.y)) { xs.push(p.x); ys.push(p.y); } }));
  (refs || []).forEach(r => ys.push(r.y));

  leg.innerHTML = seriesList.filter(s => s.pts.length).map(s => `<span><i class="dot" style="background:${s.color}"></i>${s.name}</span>`).join('');
  if (!xs.length) {
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#64748b" font-size="13">Waiting for data...</text>`;
    return;
  }
  const xmin = opts.xmin ?? Math.min(0, ...xs), xmax = Math.max(opts.xmax ?? 2000, ...xs);
  let ymin = opts.ymin ?? Math.min(...ys), ymax = opts.ymax ?? Math.max(...ys);
  if (ymax <= ymin) { ymax = ymin + 0.1; }
  const ypad = (ymax - ymin) * 0.08;
  ymin = Math.max(0, ymin - ypad); ymax = ymax + ypad;

  const sx = x => pad.l + ((x - xmin) / Math.max(1e-9, xmax - xmin)) * iw;
  const sy = y => pad.t + ih - ((y - ymin) / Math.max(1e-9, ymax - ymin)) * ih;

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const yv = ymin + (ymax - ymin) * (i / 4);
    const yp = sy(yv);
    html += `<line x1="${pad.l}" y1="${yp}" x2="${W-pad.r}" y2="${yp}" stroke="#1f2937" stroke-width="1"/>`;
    html += `<text x="${pad.l-6}" y="${yp+3}" text-anchor="end" fill="#64748b" font-size="10">${yv.toFixed(opts.ydec ?? 2)}</text>`;
  }
  for (let x = 0; x <= xmax; x += Math.max(250, Math.round(xmax/4/250)*250)) {
    const xp = sx(x);
    html += `<text x="${xp}" y="${H-8}" text-anchor="middle" fill="#64748b" font-size="10">${x}</text>`;
  }
  (refs || []).forEach(r => {
    const yp = sy(r.y);
    html += `<line x1="${pad.l}" y1="${yp}" x2="${W-pad.r}" y2="${yp}" stroke="${r.color}" stroke-dasharray="4,4" stroke-width="1.2" opacity="0.8"/>`;
    html += `<text x="${W-pad.r-3}" y="${yp-3}" text-anchor="end" fill="${r.color}" font-size="9.5">${r.label} (${r.y.toFixed(4)})</text>`;
  });
  seriesList.forEach(s => {
    const valid = s.pts.filter(p => p.y !== null && p.y !== undefined && Number.isFinite(p.y));
    if (!valid.length) return;
    const d = valid.map((p, i) => `${i===0?'M':'L'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(' ');
    html += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.1"/>`;
    if (valid.length <= 12) {
      valid.forEach(p => { html += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="${s.color}"/>`; });
    }
  });
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = html;
}

async function refreshNow() {
  try {
    const res = await fetch('/api/state?t=' + Date.now());
    const data = await res.json();
    const live = data.live || {};
    const activeArm = live.active_arm;
    const activeInfo = activeArm ? data.arms[activeArm] : null;
    const st = activeInfo && activeInfo.latest_step ? activeInfo.latest_step : null;

    const pill = document.getElementById('status-pill');
    pill.textContent = activeArm ? `LIVE: ${activeArm}` : 'IDLE / SYNCED';
    pill.className = 'pill ' + (activeArm ? 'run' : 'ok');

    const syncAge = data.last_modal_sync ? Math.round((Date.now()/1000) - data.last_modal_sync) + 's ago' : 'syncing...';
    document.getElementById('subtitle').textContent =
      `GPU: ${live.observed_gpu || '—'} | grad_ckpt=${live.grad_ckpt ?? '—'} | cap=${live.auto_cap ?? '—'} | index_cached=${live.index_cached ?? '—'} | Modal sync: ${syncAge}`;

    const sinceLogS = live.log_mtime ? Math.max(0, (Date.now() / 1000) - live.log_mtime) : 0;
    const estStep = (st && st.s_per_step > 0 && st.step < 2000 && sinceLogS > 15 && sinceLogS < 1800)
      ? Math.min(2000, st.step + Math.floor(sinceLogS / Math.max(3.0, st.s_per_step)))
      : (st ? st.step : null);
    const stepDisp = st ? (estStep && estStep > st.step ? `${st.step} (~${estStep}) / 2000` : `${st.step} / 2000`) : '—';
    const etaMin = (st && st.s_per_step && estStep < 2000) ? Math.round(((2000 - estStep) * st.s_per_step) / 60) + 'm' : '—';
    const kpiItems = [
      {label:'Active Step', val: stepDisp, sub: `ETA arm: ${etaMin} (stdout every 100)`},
      {label:'Loss / MA100 / GNorm', val: st ? `${fmt(st.loss,4)} / ${fmt(st.loss_ma100,4)}` : '—', sub: st ? `gnorm=${fmt(st.gnorm,2)} | ${activeArm || ''}` : ''},
      {label:'Speed', val: st ? `${fmt(st.s_per_step,2)} s/step` : '—', sub: st && st.wait_ms!=null ? `prep wait: ${fmt(st.wait_ms,1)}ms` : ''},
      {label:'GPU Busy', val: st && st.gpu_busy!=null ? `${fmt(st.gpu_busy,0)}%` : '—', sub: live.observed_gpu || ''},
      {label:'VRAM (Win / Peak)', val: st ? `${fmt(st.vram_gb,1)} / ${fmt(st.vram_peak_gb ?? st.vram_gb,1)} GB` : '—', sub: `auto_cap=${live.auto_cap ?? '—'}`},
      {label:'Completed Arms', val: `${Object.values(data.arms).filter(a=>a.status==='DONE').length} / ${Object.keys(data.arms).length}`, sub: 'Modal Volume synced'},
    ];
    document.getElementById('kpis').innerHTML = kpiItems.map(k =>
      `<div class="kpi"><div class="label">${k.label}</div><div class="val">${k.val}</div><div class="sub">${k.sub}</div></div>`
    ).join('');

    const armEntries = Object.entries(data.arms);
    renderSVG('svg-loss', 'leg-loss', armEntries.map(([n,a]) => ({
      name: n.replace('_biophys',''),
      color: a.color,
      pts: a.telemetry.map(p => ({x:p.step, y: Math.min(0.22, p.loss_ma100 ?? p.loss)}))
    })), [], {ymin:0.06, ymax:0.22, ydec:3});
    const partSeries = [];
    armEntries.forEach(([n, a]) => {
      const prim = a.telemetry.filter(p => p.primary_loss != null).map(p => ({x:p.step, y: Math.min(0.25, p.primary_loss)}));
      const apc = a.telemetry.filter(p => p.apc_loss != null).map(p => ({x:p.step, y: Math.min(0.35, p.apc_loss)}));
      if (prim.length) partSeries.push({name: n.split('_')[0] + ' primary', color: a.color, pts: prim});
      if (apc.length && n === 'V0_ctrl_monotone_legacy') partSeries.push({name: 'V0 apc_contrast', color: '#f472b6', pts: apc});
    });
    renderSVG('svg-parts', 'leg-parts', partSeries, [], {ymin:0.04, ymax:0.26, ydec:3});
    renderSVG('svg-gnorm', 'leg-gnorm', armEntries.map(([n,a]) => ({name:n.replace('_biophys',''), color:a.color, pts:a.telemetry.map(p=>({x:p.step,y:Math.min(6.0, p.gnorm)}))})), [], {ymin:0, ymax:6, ydec:1});
    renderSVG('svg-ppv1', 'leg-ppv1', armEntries.map(([n,a]) => ({name:n.replace('_biophys',''), color:a.color, pts:a.val.map(p=>({x:p.step,y:(p.ms99_i ?? p.ppv99_i)}))})), [
      {y:0.5162, label:'NetMHCpan 4.2 EL', color:'#fb923c'},
      {y:0.5051, label:'MHCflurry 2.3 Pres', color:'#a78bfa'},
    ], {ymin:0.44, ymax:0.56, ydec:3});
    renderSVG('svg-ppv2', 'leg-ppv2', armEntries.map(([n,a]) => ({name:n.replace('_biophys',''), color:a.color, pts:a.val.map(p=>({x:p.step,y:(p.ms99_ii ?? p.ppv99_ii)}))})), [
      {y:0.4333, label:'NetMHCIIpan 4.3 EL', color:'#fb923c'},
      {y:0.3917, label:'v4.9 B3', color:'#94a3b8'},
    ], {ymin:0.28, ymax:0.45, ydec:3});
    renderSVG('svg-ic1', 'leg-ic1', armEntries.map(([n,a]) => ({name:n.replace('_biophys',''), color:a.color, pts:a.val.map(p=>({x:p.step,y:p.ic50_i}))})), [
      {y:0.7794, label:'MHCflurry 2.3', color:'#a78bfa'},
      {y:0.8053, label:'v4.10 C4', color:'#94a3b8'},
    ], {ymin:0.70, ymax:0.83, ydec:3});
    renderSVG('svg-hl', 'leg-hl', armEntries.map(([n,a]) => ({name:n.replace('_biophys',''), color:a.color, pts:a.val.map(p=>({x:p.step,y:(p.hl_clean74 ?? p.hl_rho)}))})), [
      {y:0.3423, label:'NetMHCstabpan 1.0 (clean74)', color:'#fb923c'},
    ], {ymin:0.20, ymax:0.65, ydec:3});

    let rows = `<thead><tr><th>Arm / Baseline</th><th>Status</th><th>Step</th><th>1:99 I MS_Obs<br><span style="font-size:9px;color:#64748b">vs NMP4.2 EL</span></th><th>1:99 II MS_Obs<br><span style="font-size:9px;color:#64748b">vs NMPII4.3 EL</span></th><th>1:999 I MS_Obs<br><span style="font-size:9px;color:#64748b">vs MHCf Pres</span></th><th>1:999 II MS_Obs<br><span style="font-size:9px;color:#64748b">vs NMPII4.3 EL</span></th><th>IC50 I<br><span style="font-size:9px;color:#64748b">MHCf Aff</span></th><th>IC50 II<br><span style="font-size:9px;color:#64748b">NMPII4.3*</span></th><th>HL I &rho;<br><span style="font-size:9px;color:#64748b">NetMHCstab</span></th><th>BioPriors</th></tr></thead><tbody>`;
    let pmRows = `<thead><tr><th>Arm</th><th>Step</th><th>1:99 I Pres</th><th>1:99 I MS_Obs</th><th>&Delta; (I 1:99)</th><th>1:99 II Pres</th><th>1:99 II MS_Obs</th><th>&Delta; (II 1:99)</th><th>1:999 I Pres</th><th>1:999 I MS_Obs</th><th>&Delta; (I 1:999)</th><th>1:999 II Pres</th><th>1:999 II MS_Obs</th><th>&Delta; (II 1:999)</th></tr></thead><tbody>`;
    const fmtDelta = (m, p) => (m == null || p == null) ? '—' : ((m - p) >= 0 ? `+${(m-p).toFixed(4)}` : (m-p).toFixed(4));
    armEntries.forEach(([n, a]) => {
      const v = a.final || (a.val.length ? a.val[a.val.length - 1] : {});
      const stepNum = a.final ? 2000 : (a.latest_step ? a.latest_step.step : (v.step ?? '—'));
      const hlVal = v.hl_clean74 ?? v.hl_rho;
      const hlKey = v.hl_clean74 != null ? 'hl_clean74' : 'hl_rho';
      rows += `<tr><td><i class="dot" style="background:${a.color};margin-right:6px;"></i>${n}</td><td>${a.status}</td><td>${stepNum}</td><td>${fmtCell(v.ms99_i ?? v.ppv99_i,'ppv99_i')}</td><td>${fmtCell(v.ms99_ii ?? v.ppv99_ii,'ppv99_ii')}</td><td>${fmtCell(v.ms999_i ?? v.ppv999_i,'ppv999_i')}</td><td>${fmtCell(v.ms999_ii ?? v.ppv999_ii,'ppv999_ii')}</td><td>${fmtCell(v.ic50_i,'ic50_i')}</td><td>${fmtCell(v.ic50_ii,'ic50_ii')}</td><td>${fmtCell(hlVal, hlKey)}</td><td>${v.bio_priors_pass ?? '—'}</td></tr>`;
      if (v.ppv99_i != null || v.ms99_i != null) {
        pmRows += `<tr><td><i class="dot" style="background:${a.color};margin-right:6px;"></i>${n}</td><td>${stepNum}</td><td>${fmt(v.ppv99_i,4)}</td><td>${fmt(v.ms99_i,4)}</td><td>${fmtDelta(v.ms99_i, v.ppv99_i)}</td><td>${fmt(v.ppv99_ii,4)}</td><td>${fmt(v.ms99_ii,4)}</td><td>${fmtDelta(v.ms99_ii, v.ppv99_ii)}</td><td>${fmt(v.ppv999_i,4)}</td><td>${fmt(v.ms999_i,4)}</td><td>${fmtDelta(v.ms999_i, v.ppv999_i)}</td><td>${fmt(v.ppv999_ii,4)}</td><td>${fmt(v.ms999_ii,4)}</td><td>${fmtDelta(v.ms999_ii, v.ppv999_ii)}</td></tr>`;
      }
    });
    (data.sota || []).forEach(s => {
      rows += `<tr class="sota"><td>${s.name}</td><td>REF</td><td>—</td><td>${fmtCell(s.ppv99_i,'ppv99_i')}</td><td>${fmtCell(s.ppv99_ii,'ppv99_ii')}</td><td>${fmtCell(s.ppv999_i,'ppv999_i')}</td><td>${fmtCell(s.ppv999_ii,'ppv999_ii')}</td><td>${fmtCell(s.ic50_i,'ic50_i')}</td><td>${fmtCell(s.ic50_ii,'ic50_ii')}</td><td>${fmtCell(s.hl_rho,'hl_rho')}</td><td>—</td></tr>`;
    });
    rows += '</tbody>';
    pmRows += '</tbody>';
    document.getElementById('cmp-table').innerHTML = rows;
    document.getElementById('pres-ms-table').innerHTML = pmRows;
    document.getElementById('log-name').textContent = live.log_file || '';
    document.getElementById('log-tail').textContent = (live.tail || []).join('\n');
  } catch (e) {
    console.error(e);
  }
}

refreshNow();
setInterval(refreshNow, 10000);
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/state"):
            body = json.dumps(collect_state()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Presto v5.0 Live Metrics Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    t = threading.Thread(target=_modal_sync_loop, daemon=True)
    t.start()
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[presto-dashboard] Serving live metrics at http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
