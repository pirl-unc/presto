"""Hardware-aware GPU VRAM, CPU core, Host RAM, and OpenMP thread auto-budgeting.

Designed for single-process GPU training with exact microbatch gradient accumulation:
- Keeps logical batch size and optimization dynamics invariant across 15-80 GB GPUs.
- Measures real per-row VRAM cost via a 1-step worst-case forward+backward probe
  (including CUDA context / driver overhead via nvidia-smi when available), falling back
  cleanly to an analytical budget if probing is skipped or unsupported.
- Uses a gentle 0.75x OOM backoff step instead of halving aggressively.
- Sizes CPU prefetch workers, prefetch queue depth, and OpenMP/BLAS/PyTorch intra-op
  threads jointly from ``os.cpu_count()`` and available host RAM while respecting any
  caller-owned environment variables.
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
import sys
from typing import Any

import torch

from .cpu_budget import available_cpus, cpu_slots, recent_load

_GIB = float(1 << 30)
_MIB = float(1 << 20)


def microbatch_bucket_key(row: Any) -> tuple[int, int, int, int]:
    """Deterministic sort key grouping rows by ``(is_class2, peptide_len, n_mhc, flank_len)``.

    Sorting expanded rows by class, sequence length, and multi-allele bag size before
    slicing microbatches eliminates worst-case padding waste (e.g., 9-mer Class I rows
    padded to 25-mer Class II rows) and isolates heavy Class II / multi-allele rows into
    dedicated chunks while preserving exact mathematical gradient accumulation parity.
    """
    mhc_tuple = getattr(row, "mhc", ()) or ()
    is_cls2 = 1 if any(getattr(m, "mhc_class", None) == "II" for m in mhc_tuple) else 0
    pep_len = len(getattr(row, "peptide", "") or "")
    ctx = getattr(row, "context", None)
    flank_len = len(getattr(ctx, "source_n", None) or "") + len(
        getattr(ctx, "source_c", None) or ""
    )
    return (is_cls2, pep_len, len(mhc_tuple), flank_len)


def estimate_row_work_units(
    row: Any,
    *,
    class1_overhang: bool = True,
    unified_groove_geometry: bool = False,
) -> float:
    """Continuous relative VRAM/compute cost of one row across all peptide lengths (7..42+).

    Normalized so a single-allele 9-mer Class I row with 30-aa flanks costs ~1.0 unit:
    - 8-14mer Class I (1 reg): ~1.0 unit
    - 15mer Class II (7 regs): ~2.27 units
    - 25mer Class I overhang (17 regs): ~4.85 units
    - 42mer Class II (34 regs): ~10.5 units
    - 6-allele donor bag: scales by 1 + 0.65 * (n_alleles - 1)
    """
    mhc_tuple = getattr(row, "mhc", ()) or ()
    is_cls2 = any(getattr(m, "mhc_class", None) == "II" for m in mhc_tuple)
    n_alleles = max(1, len(mhc_tuple))
    pep_len = len(getattr(row, "peptide", "") or "")
    ctx = getattr(row, "context", None)
    flank_len = len(getattr(ctx, "source_n", None) or "") + len(
        getattr(ctx, "source_c", None) or ""
    )
    if unified_groove_geometry:
        if pep_len <= 9:
            n_regs = 1
        elif pep_len == 10:
            n_regs = 3
        elif pep_len <= 15:
            n_regs = (pep_len - 8) + 3
        else:
            n_regs = pep_len - 8
    else:
        n_regs = max(1, pep_len - 8) if (is_cls2 or (class1_overhang and pep_len >= 15)) else 1
    reg_factor = 1.0 + 0.18 * float(max(0, n_regs - 1))
    len_factor = 1.0 + float(max(0, pep_len + flank_len - 39)) / 64.0
    allele_factor = 1.0 + 0.65 * float(max(0, n_alleles - 1))
    return reg_factor * len_factor * allele_factor


_QUANT_GROUP_ENDPOINTS = frozenset(
    {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "half_life"}
)


def _microbatch_group_key(row: Any, idx: int) -> tuple[Any, ...]:
    """Atomic grouping key so listwise elution bags and quant allele pairs stay intact."""
    ep = getattr(row, "endpoint", "")
    if ep == "elution_observation":
        val = getattr(row, "value", None)
        prov = getattr(row, "provenance", None) or {}
        if val is not None and float(val) < 0.5:
            pid = prov.get("parent_observation_id")
            if isinstance(pid, str) and pid:
                return ("elut_bag", pid)
        oid = getattr(row, "observation_id", None)
        if isinstance(oid, str) and oid:
            return ("elut_bag", oid)
    elif ep in _QUANT_GROUP_ENDPOINTS:
        mhc = getattr(row, "mhc", ()) or ()
        if len(mhc) == 1:
            return ("quant", ep, getattr(mhc[0], "groove1", ""), getattr(mhc[0], "groove2", ""))
    return ("row", idx)


def pack_microbatch_indices(
    rows: list[Any] | tuple[Any, ...],
    max_rows: int,
    *,
    class1_overhang: bool = True,
    unified_groove_geometry: bool = False,
    bucket: bool = True,
    work_multiplier: float = 1.5,
    keep_groups: bool = False,
) -> list[list[int]]:
    """Pack row indices into length-sorted, register-work-budgeted microbatch chunks.

    Each chunk holds at most ``max_rows`` rows AND at most ``max_rows * work_multiplier``
    estimated work units (always at least 1 row or atomic group per chunk), preventing long
    Class I (15-25mer) or Class II (25-42mer) rows from concentrating into an OOM-inducing
    tail chunk while keeping short Class I chunks wide and compute-saturated.

    When ``keep_groups=True``, elution positive+decoy bags (``parent_observation_id``) and
    same-``(endpoint, groove1, groove2)`` quantitative groups are kept intact inside one
    microbatch so in-bag InfoNCE and within-allele pairwise ranking have exact gradient parity.
    """
    n = len(rows)
    if n == 0:
        return []
    cap_rows = max(1, int(max_rows))
    max_work = float(cap_rows) * max(1.0, float(work_multiplier))
    if not keep_groups:
        order = (
            sorted(range(n), key=lambda idx: microbatch_bucket_key(rows[idx]))
            if (bucket and n > 1)
            else list(range(n))
        )
        chunks: list[list[int]] = []
        cur: list[int] = []
        cur_work = 0.0
        for idx in order:
            w = estimate_row_work_units(
                rows[idx],
                class1_overhang=class1_overhang,
                unified_groove_geometry=unified_groove_geometry,
            )
            if cur and (len(cur) >= cap_rows or cur_work + w > max_work):
                chunks.append(cur)
                cur = [idx]
                cur_work = w
            else:
                cur.append(idx)
                cur_work += w
        if cur:
            chunks.append(cur)
        return chunks

    groups_map: dict[tuple[Any, ...], list[int]] = {}
    for idx in range(n):
        gkey = _microbatch_group_key(rows[idx], idx)
        groups_map.setdefault(gkey, []).append(idx)
    groups: list[list[int]] = list(groups_map.values())
    if bucket and len(groups) > 1:
        groups.sort(key=lambda g: max(microbatch_bucket_key(rows[i]) for i in g))
    chunks = []
    cur = []
    cur_work = 0.0
    for grp in groups:
        gw = sum(
            estimate_row_work_units(
                rows[i],
                class1_overhang=class1_overhang,
                unified_groove_geometry=unified_groove_geometry,
            )
            for i in grp
        )
        if cur and (len(cur) + len(grp) > cap_rows or cur_work + gw > max_work):
            chunks.append(cur)
            cur = list(grp)
            cur_work = gw
        else:
            cur.extend(grp)
            cur_work += gw
    if cur:
        chunks.append(cur)
    return chunks


def available_host_ram_gb() -> float | None:
    """Return available host RAM in GiB on Linux or macOS, or None if unreadable."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(int(parts[1]) * 1024) / _GIB
        except (OSError, ValueError):
            return None
        return None
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
            page_size = 4096
            free_pages = 0
            for line in out.splitlines():
                if "page size of" in line:
                    tokens = line.split("page size of", 1)[1].strip().split()
                    if tokens and tokens[0].isdigit():
                        page_size = int(tokens[0])
                elif line.startswith(
                    ("Pages free:", "Pages inactive:", "Pages speculative:", "Pages purgeable:")
                ):
                    val = line.split(":", 1)[1].strip().rstrip(".")
                    if val.isdigit():
                        free_pages += int(val)
            if free_pages > 0:
                return float(free_pages * page_size) / _GIB
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    return None


def _process_namespace_pids() -> set[int]:
    pids = {os.getpid()}
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("NSpid:"):
                    for tok in line.split()[1:]:
                        if tok.isdigit():
                            pids.add(int(tok))
                    break
    except OSError:
        pass
    return pids


def cuda_driver_process_bytes(pid: int | None = None) -> int | None:
    """Return driver-reported GPU memory for this process via nvidia-smi, or None."""
    pids = _process_namespace_pids() if pid is None else {int(pid)}
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    total_mib = 0.0
    found = False
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            row_pid = int(fields[0])
            used_mib = float(fields[1].split()[0])
        except ValueError:
            continue
        if row_pid in pids:
            total_mib += used_mib
            found = True
    return int(total_mib * _MIB) if found else None


def analytic_micro_batch_max_rows(
    total_vram_gb: float,
    *,
    reserve_gb: float = 5.0,
    usable_fraction: float = 0.78,
    mb_per_row: float = 36.0,
    min_rows: int = 64,
    step: int = 32,
) -> int:
    """Conservative analytical microbatch row cap from total GPU VRAM."""
    safe_gb = max(4.0, (float(total_vram_gb) - float(reserve_gb)) * float(usable_fraction))
    gb_per_row = max(1e-3, float(mb_per_row) / 1024.0)
    raw = int(safe_gb / gb_per_row)
    rounded = (raw // max(1, int(step))) * max(1, int(step))
    return max(int(min_rows), rounded)


def next_oom_backoff_rows(
    prev_cap: int,
    batch_rows: int,
    *,
    factor: float = 0.75,
    min_rows: int = 32,
    step: int = 16,
) -> int:
    """Compute a gentler OOM backoff microbatch cap guaranteed to shrink when above floor."""
    eff_prev = min(max(1, int(prev_cap)), max(1, int(batch_rows)))
    if eff_prev <= int(min_rows):
        return max(1, int(min_rows))
    scaled = int(math.floor(eff_prev * float(factor)))
    step_i = max(1, int(step))
    rounded = (scaled // step_i) * step_i
    if rounded >= eff_prev:
        rounded = eff_prev - step_i
    return max(int(min_rows), rounded)


def auto_prefetch_budget(
    *,
    is_cuda: bool,
    cpu_count: int | None = None,
    available_ram_gb: float | None = None,
    hard_cap: int = 4,
) -> tuple[int, int]:
    """Choose ``(prefetch_workers, prefetch_depth)`` from vCPUs and available host RAM."""
    vcpus = available_cpus() if cpu_count is None else max(1, int(cpu_count))
    ram_gb = available_ram_gb if available_ram_gb is not None else available_host_ram_gb()

    if is_cuda:
        cpu_cap = max(1, (vcpus - 2) // 2) if vcpus >= 4 else 1
        if ram_gb is None or ram_gb >= 16.0:
            ram_workers_cap = int(hard_cap)
            depth = 4
        elif ram_gb >= 8.0:
            ram_workers_cap = 2
            depth = 2
        else:
            ram_workers_cap = 1
            depth = 1
        workers = max(1, min(int(hard_cap), cpu_cap, ram_workers_cap))
    else:
        if cpu_count is None:
            vcpus = cpu_slots(vcpus, recent_load())
        workers = max(1, min(2, vcpus // 4))
        depth = 2 if (ram_gb is None or ram_gb >= 8.0) else 1

    env_w = os.environ.get("PRESTO_PREFETCH_WORKERS", "").strip()
    if env_w:
        workers = max(1, int(env_w))
    env_d = os.environ.get("PRESTO_PREFETCH_DEPTH", "").strip()
    if env_d:
        depth = max(1, int(env_d))
    return workers, depth


def configure_cpu_thread_budget(
    *,
    prefetch_workers: int,
    is_cuda: bool,
    cpu_count: int | None = None,
    apply_torch_threads: bool = True,
) -> tuple[int, bool]:
    """Set unset OpenMP/BLAS/PyTorch thread limits without overriding user-owned env vars."""
    vcpus = available_cpus() if cpu_count is None else max(1, int(cpu_count))
    # Explicit budgets and GPU jobs keep their fixed allocation. Local auto mode
    # samples the load on each budget request, never during a tensor operation.
    if cpu_count is None and not is_cuda:
        slots = cpu_slots(vcpus, recent_load())
    else:
        slots = vcpus - 2
    avail = max(1, slots - max(0, int(prefetch_workers)))
    target = min(avail, 8) if is_cuda else avail

    auto_owned = True
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        marker = f"PRESTO_{var}_AUTO"
        cur_val = os.environ.get(var)
        mark_val = os.environ.get(marker)
        if cur_val is None or (mark_val is not None and mark_val == cur_val):
            os.environ[var] = str(target)
            os.environ[marker] = str(target)
        else:
            auto_owned = False

    if apply_torch_threads and auto_owned:
        try:
            torch.set_num_threads(target)
        except RuntimeError:
            pass
    return target, auto_owned


def probe_micro_batch_max_rows(
    model: Any,
    sample_rows: list[Any],
    scales: dict[str, Any],
    device: Any,
    *,
    analytic_cap: int,
    amp_ctx: Any,
    safety_multiplier: float = 1.25,
    reserve_fraction: float = 0.10,
    min_reserve_gb: float = 1.5,
    probe_rows: int = 64,
    min_rows: int = 64,
    step: int = 32,
) -> tuple[int, dict[str, float]]:
    """Run a 1-step worst-case forward+backward probe on CUDA to calibrate microbatch rows.

    Sorts ``sample_rows`` descending by sequence length (prioritizing Class II long peptides)
    so the probe reflects true worst-case activation footprint. Restores ``requires_grad`` /
    gradients cleanly via ``zero_grad(set_to_none=True)`` without touching optimizer state or
    parameters. Falls back to ``analytic_cap`` if CUDA is unavailable or probing OOMs.
    """
    info: dict[str, float] = {"probed": 0.0, "analytic_cap": float(analytic_cap)}
    if not (str(device).startswith("cuda") and torch.cuda.is_available()) or not sample_rows:
        return int(analytic_cap), info

    from .modular import batch_loss, feature_inputs

    # Pick the worst-case (Class II longest-sequence / largest-bag) rows from sample_rows
    ranked = sorted(sample_rows, key=microbatch_bucket_key, reverse=True)
    n_probe = min(len(ranked), max(16, int(probe_rows)), max(16, int(analytic_cap)))
    probe_slice = ranked[:n_probe]
    if not probe_slice:
        return int(analytic_cap), info

    dev_idx = torch.device(device).index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    total_bytes = int(torch.cuda.get_device_properties(dev_idx).total_memory)
    reserve_bytes = max(int(min_reserve_gb * _GIB), int(total_bytes * float(reserve_fraction)))

    was_training = bool(model.training)
    prev_fast_diag = bool(getattr(model, "_fast_train_diagnostics", False))
    try:
        model.train(True)
        model._fast_train_diagnostics = True
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(dev_idx)
        torch.cuda.empty_cache()
        base_alloc = int(torch.cuda.memory_allocated(dev_idx))
        base_reserved = int(torch.cuda.memory_reserved(dev_idx))
        driver_bytes = cuda_driver_process_bytes()
        non_torch_bytes = (
            max(0, int(driver_bytes) - base_reserved)
            if driver_bytes is not None
            else int(0.8 * _GIB)
        )
        torch.cuda.reset_peak_memory_stats(dev_idx)

        trainable = [p for p in model.parameters() if p.requires_grad]
        with feature_inputs(model):
            with amp_ctx:
                out = model(probe_slice)
            loss, _ = batch_loss(model, probe_slice, out, scales)
            grads = (
                torch.autograd.grad(loss, trainable, allow_unused=True)
                if (loss.requires_grad and trainable)
                else ()
            )
        torch.cuda.synchronize(dev_idx)
        peak_alloc = int(torch.cuda.max_memory_allocated(dev_idx))
        del grads, out, loss
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev_idx)

        alloc_delta = max(0, peak_alloc - base_alloc)
        if alloc_delta <= 0:
            return int(analytic_cap), info

        # Subtract fixed O(1) gradient-buffer allocation from torch.autograd.grad so dividing by
        # n_probe doesn't attribute fixed model overhead to every row, then apply a 1.20x caching-
        # allocator fragmentation factor instead of raw cold-slab peak_reserved.
        param_bytes = sum(int(p.nelement()) * int(p.element_size()) for p in model.parameters())
        act_bytes = max(float(n_probe) * _MIB, float(alloc_delta - param_bytes)) * 1.20
        class1_overhang = bool(getattr(model.config, "class1_overhang_registers", True))
        unified_groove = bool(getattr(model.config, "unified_groove_geometry", False))
        probe_work = sum(
            estimate_row_work_units(
                r, class1_overhang=class1_overhang, unified_groove_geometry=unified_groove
            )
            for r in probe_slice
        )
        probe_work = max(float(n_probe), float(probe_work))
        bytes_per_work = act_bytes / probe_work
        # Account for AdamW optimizer states (~2x param bytes) + grad buffers (~1x param bytes).
        fixed_bytes = base_alloc + non_torch_bytes + reserve_bytes + 3 * param_bytes
        usable_bytes = max(0.0, float(total_bytes - fixed_bytes)) / max(
            1.0, float(safety_multiplier)
        )
        # pack_microbatch_indices uses max_work = 1.5 * max_rows, so convert usable work budget
        # back to max_rows in the exact same scale (no double-penalizing worst-case rows).
        probed_max_work = usable_bytes / max(1.0, bytes_per_work)
        probed_raw = int(probed_max_work / 1.5)
        step_i = max(1, int(step))
        probed_cap = (probed_raw // step_i) * step_i
        # Allow much larger microbatches (up to K=1) when activation checkpointing is active.
        grad_ckpt_on = bool(getattr(model, "_gradient_checkpointing", False))
        upper = (
            min(2048, max(int(analytic_cap) * 4, 1024))
            if grad_ckpt_on
            else max(int(analytic_cap), int(analytic_cap * 1.5))
        )
        upper = (upper // step_i) * step_i
        calibrated = max(int(min_rows), min(upper, probed_cap))
        info.update(
            {
                "probed": 1.0,
                "probe_rows": float(n_probe),
                "probe_work": round(probe_work, 1),
                "peak_alloc_gb": round(peak_alloc / _GIB, 2),
                "mb_per_row": round(bytes_per_work / _MIB, 2),
                "non_torch_gb": round(non_torch_bytes / _GIB, 2),
                "probed_cap": float(probed_cap),
                "calibrated_cap": float(calibrated),
            }
        )
        return calibrated, info
    except Exception as exc:
        logging.warning("vram-probe skipped (%s); using analytic_cap=%d", exc, analytic_cap)
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev_idx)
        return int(analytic_cap), info
    finally:
        model._fast_train_diagnostics = prev_fast_diag
        model.train(was_training)
