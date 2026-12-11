"""Multi-worker CPU prepacking and two-stream CUDA H2D/compute overlap for Presto training.

Combines two proven GPU-occupancy patterns:
  - Background multi-worker CPU collation + pinned host tensor packing (MHCflurry DataLoader
    pattern): validates observations, generates on-the-fly elution decoys, warms deterministic
    IMGT/junction/biophysics caches, and runs NumPy SIMD sequence tokenization into pinned host
    memory completely off the main GPU dispatch thread.
  - Dedicated CUDA H2D copy stream + CUDA event handoff (Parakeet TwoStreamChunkPipeline
    pattern): overlaps PCIe DMA transfer of batch ``t+1`` on ``copy_stream`` with forward,
    backward, and optimizer compute of batch ``t`` on the default compute stream.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
from dataclasses import dataclass
import time
from typing import Any, Callable, Generator, Sequence

import numpy as np
import torch

from ..data.modular import AA, Observation, endpoint_spec
from ..models.flank_cleavage_cnn import _encode_junction_windows_cached
from ..models.imgt_groove import _align_groove_cached, peptide_core_aa_ids
from ..models.ms_assay import _peptide_biophys_25_cached

_AA_ASCII_LUT = np.zeros(256, dtype=np.int64)
for _i, _aa in enumerate(AA):
    _AA_ASCII_LUT[ord(_aa)] = _i + 1


@dataclass
class PreparedBatch:
    """CPU-prepacked (and optionally async-H2D-staged) batch payload for `Presto.forward()`."""

    rows: list[Observation]
    encode_buckets: list[tuple[list[str], torch.Tensor]]
    validated_row_ids: frozenset[int]
    row_ids_tuple: tuple[int, ...] = ()
    payload: Any = None
    copy_event: Any = None


def collect_encode_sequences(
    rows: Sequence[Observation],
    *,
    identity_tasks: Sequence[str],
    mhc_classes: Sequence[str],
    class1_overhang_registers: bool,
    source_context: bool,
    candidate_junction_mode: str,
    unified_groove_geometry: bool = False,
    groove_geometry_v2: bool = False,
) -> list[str]:
    """Collect deduplicated sequences in exact `Presto._encode` order."""
    from ..models.groove_geometry import unified_candidates_cached, unified_candidates_v2_cached

    has_tcr_id = any(name.startswith("tcr") for name in identity_tasks)
    has_c2 = "II" in mhc_classes
    sequences: dict[str, None] = {}
    for row in rows:
        route = endpoint_spec(row.endpoint).route if row.endpoint != "identity" else "identity"
        receptor = route in ("tcr", "tcr_cellular") or has_tcr_id
        if row.peptide:
            sequences[row.peptide] = None
        if receptor:
            if row.tcr_a:
                sequences[row.tcr_a] = None
            if row.tcr_b:
                sequences[row.tcr_b] = None
        if route in ("pmhc", "cellular", "tcr", "tcr_cellular", "identity"):
            pep = row.peptide
            pep_len = len(pep)
            for mhc in row.mhc:
                if mhc.groove1:
                    sequences[mhc.groove1] = None
                if mhc.groove2:
                    sequences[mhc.groove2] = None
                if unified_groove_geometry:
                    if pep:
                        cand_fn = (
                            unified_candidates_v2_cached
                            if groove_geometry_v2
                            else unified_candidates_cached
                        )
                        for _, core_seq, _ in cand_fn(pep):
                            sequences[core_seq] = None
                else:
                    known = mhc.class_override or mhc.mhc_class
                    need_sliding_9mers = (has_c2 and known != "I") or (
                        class1_overhang_registers and pep_len >= 15
                    )
                    if pep and need_sliding_9mers:
                        for start in range(max(0, pep_len - 8)):
                            sequences[pep[start : start + 9]] = None
        if source_context and route in (
            "cellular",
            "tcr_cellular",
            "bulk",
            "digest",
            "proteasome",
            "elution_processing",
        ):
            if row.context.source_n:
                sequences[row.context.source_n] = None
            if row.context.source_c:
                sequences[row.context.source_c] = None
            if candidate_junction_mode != "masked":
                for cand_j in row.context.candidate_junctions:
                    if cand_j.source_n:
                        sequences[cand_j.source_n] = None
                    if cand_j.source_c:
                        sequences[cand_j.source_c] = None
    return list(sequences)


def prepack_batch_cpu(
    rows: list[Observation],
    *,
    config: Any,
    pin_memory: bool = False,
    warm_caches: bool = True,
    payload: Any = None,
) -> PreparedBatch:
    """Validate rows, warm CPU caches, and pack NumPy-tokenized pinned sequence buckets."""
    max_length = int(config.max_length)
    valid_ids: list[int] = []
    for row in rows:
        row.validate(max_length)
        valid_ids.append(id(row))

    names = collect_encode_sequences(
        rows,
        identity_tasks=config.identity_tasks,
        mhc_classes=config.mhc_classes,
        class1_overhang_registers=bool(config.class1_overhang_registers),
        source_context=bool(config.source_context),
        candidate_junction_mode=str(config.candidate_junction_mode),
        unified_groove_geometry=bool(getattr(config, "unified_groove_geometry", False)),
        groove_geometry_v2=bool(getattr(config, "groove_geometry_v2", False)),
    )

    buckets: dict[int, list[str]] = {}
    for value in names:
        length = len(value)
        b = (
            0
            if length == 9
            else 1
            if length == 15
            else 2
            if length <= 16
            else 3
            if length <= 32
            else 4
            if length <= 128
            else 5
        )
        buckets.setdefault(b, []).append(value)

    encode_buckets: list[tuple[list[str], torch.Tensor]] = []
    for b_names in buckets.values():
        max_len = max(map(len, b_names))
        arr = np.zeros((len(b_names), max_len), dtype=np.int64)
        for row_i, val in enumerate(b_names):
            raw_b = np.frombuffer(val.encode("ascii"), dtype=np.uint8)
            arr[row_i, : raw_b.size] = _AA_ASCII_LUT[raw_b]
        t_cpu = torch.from_numpy(arr)
        if pin_memory:
            t_cpu = t_cpu.pin_memory()
        encode_buckets.append((b_names, t_cpu))

    if warm_caches:
        # Warm deterministic @lru_cache CPU lookups off the main GPU thread!
        has_flank_cnn = bool(getattr(config, "elution_flank_cnn_w12", False))
        has_ms_assay = bool(getattr(config, "ms_assay_layer", False))
        has_imgt = bool(
            getattr(config, "imgt_groove_embedding", False)
            or getattr(config, "direct_pocket_bilinear", False)
            or getattr(config, "imgt_pocket_cross", False)
            or getattr(config, "unified_pocket_bilinear", False)
        )
        c1_overhang = bool(config.class1_overhang_registers)
        for row in rows:
            if row.endpoint == "identity":
                continue
            pep = row.peptide
            if has_ms_assay and "ms_response" in endpoint_spec(row.endpoint).parts:
                _peptide_biophys_25_cached(pep)
            if has_flank_cnn and row.endpoint in (
                "elution_observation",
                "elution_processing_observation",
            ):
                _encode_junction_windows_cached(
                    pep,
                    row.context.source_n,
                    row.context.source_c,
                    row.context.n_terminus,
                    row.context.c_terminus,
                )
            if has_imgt and row.mhc:
                for mhc in row.mhc:
                    mc = mhc.class_override or mhc.mhc_class
                    if mc in ("I", "II"):
                        _align_groove_cached(mhc.groove1, mhc.groove2, mc)
                        if mc == "I" and not (c1_overhang and len(pep) >= 15):
                            peptide_core_aa_ids(pep)
                        elif len(pep) >= 9:
                            for st in range(len(pep) - 8):
                                peptide_core_aa_ids(pep[st : st + 9])

    return PreparedBatch(
        rows=rows,
        encode_buckets=encode_buckets,
        validated_row_ids=frozenset(valid_ids),
        row_ids_tuple=tuple(valid_ids),
        payload=payload,
    )


class CudaBatchPrefetcher:
    """Overlaps multi-worker CPU batch prep + async CUDA copy-stream H2D with GPU compute."""

    def __init__(
        self,
        *,
        config: Any,
        device: torch.device | str,
        max_workers: int = 2,
        prefetch_depth: int = 4,
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.prefetch_depth = max(1, int(prefetch_depth))
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        self._cpu_q: deque[Future[PreparedBatch]] = deque()
        self._staged_next: PreparedBatch | None = None
        self._copy_stream = torch.cuda.Stream(self.device) if self.is_cuda else None
        self.last_wait_ms: float = 0.0

    def submit(self, fn: Callable[[], tuple[list[Observation], Any]]) -> None:
        """Schedule a background CPU job returning ``(rows, payload)`` -> ``PreparedBatch``."""

        def _work() -> PreparedBatch:
            rows, payload = fn()
            return prepack_batch_cpu(
                rows,
                config=self.config,
                pin_memory=self.is_cuda,
                warm_caches=True,
                payload=payload,
            )

        self._cpu_q.append(self._pool.submit(_work))

    def pending_count(self) -> int:
        return len(self._cpu_q) + (1 if self._staged_next is not None else 0)

    def _stage_one_h2d(self, prepared: PreparedBatch) -> PreparedBatch:
        if not self.is_cuda or self._copy_stream is None:
            return prepared
        event = torch.cuda.Event()
        with torch.cuda.stream(self._copy_stream):
            gpu_buckets = [
                (names, tok.to(self.device, non_blocking=True))
                for names, tok in prepared.encode_buckets
            ]
            event.record(self._copy_stream)
        prepared.encode_buckets = gpu_buckets
        prepared.copy_event = event
        return prepared

    def kick_h2d(self) -> None:
        """If the next CPU future is ready (or on initial prime), start async H2D on copy_stream."""
        if not self.is_cuda or self._staged_next is not None or not self._cpu_q:
            return
        if self._cpu_q[0].done():
            self._staged_next = self._stage_one_h2d(self._cpu_q.popleft().result())

    def pop_ready(self) -> PreparedBatch:
        """Return next batch ready on compute stream and immediately kick async H2D for N+1."""
        t0 = time.perf_counter()
        if self._staged_next is not None:
            ready = self._staged_next
            self._staged_next = None
        else:
            ready = self._stage_one_h2d(self._cpu_q.popleft().result())
        self.last_wait_ms = (time.perf_counter() - t0) * 1000.0

        if self.is_cuda and ready.copy_event is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_event(ready.copy_event)
            for _names, tok in ready.encode_buckets:
                tok.record_stream(compute_stream)

        # Immediately overlap next batch H2D transfer with current batch compute!
        self.kick_h2d()
        return ready

    def close(self) -> None:
        self._staged_next = None
        self._cpu_q.clear()
        self._pool.shutdown(wait=False, cancel_futures=True)


@contextlib.contextmanager
def prepared_batch_context(
    model: Any, prepared: PreparedBatch | None
) -> Generator[None, None, None]:
    """Attach prepacked GPU/pinned encode buckets & prevalidated row IDs to `model`."""
    if prepared is None:
        yield
        return
    prev_buckets = getattr(model, "_prepacked_encode_buckets", None)
    prev_valid = getattr(model, "_prevalidated_row_ids", None)
    prev_row_ids = getattr(model, "_prepacked_row_ids", None)
    model._prepacked_encode_buckets = prepared.encode_buckets
    model._prevalidated_row_ids = prepared.validated_row_ids
    model._prepacked_row_ids = prepared.row_ids_tuple or None
    try:
        yield
    finally:
        model._prepacked_encode_buckets = prev_buckets
        model._prevalidated_row_ids = prev_valid
        model._prepacked_row_ids = prev_row_ids
