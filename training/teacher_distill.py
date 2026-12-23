"""Calibrated external-teacher assay & binding-register distillation for ``PrestoV8`` / V9.

Strictly opt-in training-only supervision attaching external predictors as calibrated auxiliary
assay heads onto Presto's causal latents (zero runtime sidecars and zero extra parameters in
``Presto-V9-Pure``):
  - ``Q0`` Binding Affinity (``ba_log10_nm``): ``canonical_kd + bounded allele offset``
    (``SmoothL1`` + within-allele pairwise ranking).
  - ``Q0`` Binding Core / Register (``core_start``, ``core_len``, ``core_rel``): exact
    confidence-weighted candidate-register cross-entropy directly on native
    ``q0["reg_info"]["cand_log_probs"]`` (strictly on predicted binders, skipping inverted cores).
  - ``Q1`` Processing / Cleavage (``proc_prob``): strictly MHC-free ``z_proc_cyto`` readout.
  - ``Q4`` Eluted Presentation (``el_prob``): positive-monotonic affine calibration on
    ``row_obs_mu`` (Q4 MS observation, keeping external MS detectability bias out of Q3!).

Two-track hygiene:
  - Always tag every shard with ``license_tier`` (``permissive_apache_mit`` for
    ``mhcflurry_2`` / ``pepsickle`` vs ``academic_dtu`` for ``netmhcpan_4_2`` /
    ``netmhciipan_4_3``) and screen every peptide through ``ClassSeparatedProtectedIndex``
    so zero VAL/TEST peptides ever enter teacher distillation shards.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from ..data.ectodomain import ensure_4domain_mhc
from ..data.modular import Context, MHCInput, Observation
from ..models.presto_v8 import PrestoV8

TEACHER_LICENSE_TIERS: dict[str, str] = {
    "netmhcpan_4_2": "academic_dtu",
    "netmhciipan_4_3": "academic_dtu",
    "mhcflurry_2": "permissive_apache_mit",
    "pepsickle": "permissive_apache_mit",
}


@dataclass(frozen=True)
class TeacherDistillRecord:
    """Single embargo-clean external teacher supervision record."""

    peptide: str
    mhc: tuple[MHCInput, ...]
    teacher: str
    license_tier: str = "academic_dtu"
    ba_log10_nm: float | None = None
    el_prob: float | None = None
    el_rank: float | None = None
    proc_prob: float | None = None
    core_start: int | None = None
    core_len: int | None = None
    core_rel: float | None = None
    core_inverted: bool = False
    source_n: str | None = None
    source_c: str | None = None
    n_terminus: bool | None = None
    c_terminus: bool | None = None

    def to_observation(self, idx: int) -> Observation:
        ctx = Context(
            source_n=self.source_n,
            source_c=self.source_c,
            n_terminus=self.n_terminus,
            c_terminus=self.c_terminus,
        )
        ep = "elution_observation" if self.mhc else "digest_observation"
        return Observation(
            observation_id=f"td_{self.teacher}_{idx}",
            source=f"teacher:{self.teacher}",
            split="train",
            endpoint=ep,
            peptide=self.peptide,
            mhc=self.mhc,
            context=ctx,
            provenance={"teacher": self.teacher, "license_tier": self.license_tier},
        )


class TeacherDistillPool:
    """Compact Parquet-backed allele-stratified sampler for train-only teacher distillation."""

    def __init__(
        self,
        records_by_bucket: Sequence[list[TeacherDistillRecord]],
        *,
        power: float = 0.65,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._buckets = [b for b in records_by_bucket if b]
        self._total = sum(len(b) for b in self._buckets)
        weights = [float(len(b)) ** float(power) for b in self._buckets]
        self._cum_weights = list(accumulate(weights)) if weights else []
        self.metadata = dict(metadata or {})

    def __len__(self) -> int:
        return self._total

    @property
    def num_buckets(self) -> int:
        return len(self._buckets)

    def sample(self, rng: random.Random, n: int) -> list[TeacherDistillRecord]:
        if n <= 0 or not self._buckets:
            return []
        nb = len(self._buckets)
        chosen_bi = rng.choices(range(nb), cum_weights=self._cum_weights, k=int(n))
        counts: dict[int, int] = {}
        for bi in chosen_bi:
            counts[bi] = counts.get(bi, 0) + 1
        out: list[TeacherDistillRecord] = []
        for bi, k in counts.items():
            b = self._buckets[bi]
            if k <= len(b):
                out.extend(rng.sample(b, k))
            else:
                out.extend(rng.choices(b, k=k))
        return out

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        teachers: Sequence[str] | None = None,
        mhc_enricher: Callable[[MHCInput], MHCInput] | None = None,
        power: float = 0.65,
    ) -> TeacherDistillPool:
        """Load a teacher distillation Parquet shard with deduplicated MHC catalog."""
        import pyarrow.parquet as pq

        p = Path(path)
        pf = pq.ParquetFile(p)
        meta_raw = (pf.schema_arrow.metadata or {}).get(b"presto.teacher_distill_meta")
        meta = json.loads(meta_raw.decode("utf-8")) if meta_raw else {}
        mhc_cat_raw = (pf.schema_arrow.metadata or {}).get(b"presto.mhc_catalog")
        mhc_cat_dicts = json.loads(mhc_cat_raw.decode("utf-8")) if mhc_cat_raw else []
        mhc_catalog: list[MHCInput] = []
        for md in mhc_cat_dicts:
            mi = MHCInput(**md)
            if mhc_enricher is not None:
                mi = mhc_enricher(mi)
            else:
                mi = ensure_4domain_mhc(mi)
            mhc_catalog.append(mi)

        allow_t = {str(t) for t in teachers} if teachers else None
        tbl = pf.read()
        cols = {name: tbl.column(name).to_pylist() for name in tbl.schema.names}
        n_rows = tbl.num_rows
        by_bkt: dict[tuple[str, int], list[TeacherDistillRecord]] = {}

        def _opt_float(val: Any) -> float | None:
            if val is None:
                return None
            fv = float(val)
            return fv if math.isfinite(fv) else None

        def _opt_int(val: Any) -> int | None:
            if val is None:
                return None
            return int(val)

        for i in range(n_rows):
            tname = str(cols["teacher"][i])
            if allow_t is not None and tname not in allow_t:
                continue
            mid = _opt_int(cols["mhc_id"][i]) if "mhc_id" in cols else None
            mhc_t = (mhc_catalog[mid],) if (mid is not None and 0 <= mid < len(mhc_catalog)) else ()
            rec = TeacherDistillRecord(
                peptide=str(cols["peptide"][i]),
                mhc=mhc_t,
                teacher=tname,
                license_tier=str(
                    cols["license_tier"][i]
                    if "license_tier" in cols and cols["license_tier"][i]
                    else TEACHER_LICENSE_TIERS.get(tname, "academic_dtu")
                ),
                ba_log10_nm=_opt_float(cols["ba_log10_nm"][i]) if "ba_log10_nm" in cols else None,
                el_prob=_opt_float(cols["el_prob"][i]) if "el_prob" in cols else None,
                el_rank=_opt_float(cols["el_rank"][i]) if "el_rank" in cols else None,
                proc_prob=_opt_float(cols["proc_prob"][i]) if "proc_prob" in cols else None,
                core_start=_opt_int(cols["core_start"][i]) if "core_start" in cols else None,
                core_len=_opt_int(cols["core_len"][i]) if "core_len" in cols else None,
                core_rel=_opt_float(cols["core_rel"][i]) if "core_rel" in cols else None,
                core_inverted=bool(cols["core_inverted"][i]) if "core_inverted" in cols else False,
                source_n=cols["source_n"][i] if "source_n" in cols else None,
                source_c=cols["source_c"][i] if "source_c" in cols else None,
                n_terminus=cols["n_terminus"][i] if "n_terminus" in cols else None,
                c_terminus=cols["c_terminus"][i] if "c_terminus" in cols else None,
            )
            by_bkt.setdefault((tname, mid if mid is not None else -1), []).append(rec)
        return cls(list(by_bkt.values()), power=power, metadata=meta)


def compute_v8_teacher_distill_loss(
    model: PrestoV8,
    records: Sequence[TeacherDistillRecord],
    *,
    ba_weight: float = 1.0,
    el_weight: float = 1.0,
    core_weight: float = 1.0,
    proc_weight: float = 0.5,
    core_min_rel: float = 0.5,
    core_max_ba_log10: float = 3.7,
    core_max_el_rank: float = 5.0,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Compute calibrated auxiliary teacher assay + binding-register distillation loss.

    Routes each teacher output strictly onto its causal Presto latent:
      - ``ba_log10_nm`` -> ``Q0`` ``canonical_kd`` + bounded allele offset
      - ``core_start``/``core_len``/``core_rel`` -> ``Q0`` ``reg_info["cand_log_probs"]``
      - ``proc_prob`` -> strictly MHC-free ``Q1`` ``z_proc_ctx``
      - ``el_prob`` -> ``Q4`` ``row_obs_mu`` + positive-monotonic affine calibration
    """
    if not records or model.teacher_heads is None:
        return None, {}
    obs_rows = [rec.to_observation(i) for i, rec in enumerate(records)]
    b = model.forward_batch(obs_rows, compute_receptors=False)
    dev = b["row_obs_mu"].device
    dt = b["row_obs_mu"].dtype
    q0 = b.get("q0")
    z_mhc_u: torch.Tensor | None = b.get("z_mhc_u")
    z_proc_ctx: torch.Tensor = b["z_proc_ctx"]
    row_obs_mu: torch.Tensor = b["row_obs_mu"]
    cand_pair_ids: Sequence[int] = b["cand_pair_ids"]
    cand_mhc4d_ids: Sequence[int] = b["cand_mhc4d_ids"]
    row_best_q0: Sequence[int] = b["row_best_q0"]

    total_parts: list[torch.Tensor] = []
    metrics: dict[str, float] = {}

    # 1. Q0 Binding Affinity (Smooth-L1 + within-(teacher, allele) pairwise ranking)
    if float(ba_weight) > 0.0 and q0 is not None and z_mhc_u is not None:
        kd_all: torch.Tensor = q0["log10_kd"]
        ba_by_t: dict[str, list[tuple[int, int, float]]] = {}
        for i, rec in enumerate(records):
            if rec.ba_log10_nm is None or not rec.mhc:
                continue
            bc = row_best_q0[i]
            if bc < 0:
                continue
            ba_by_t.setdefault(rec.teacher, []).append(
                (cand_pair_ids[bc], cand_mhc4d_ids[bc], float(rec.ba_log10_nm))
            )
        ba_terms: list[torch.Tensor] = []
        ba_rank_terms: list[torch.Tensor] = []
        ba_n = 0
        for tname, items in ba_by_t.items():
            pi_t = torch.tensor([x[0] for x in items], dtype=torch.long, device=dev)
            mi_t = torch.tensor([x[1] for x in items], dtype=torch.long, device=dev)
            y_t = torch.tensor([x[2] for x in items], dtype=dt, device=dev)
            pred_t = model.teacher_heads.predict_kd(
                tname, kd_all.index_select(0, pi_t), z_mhc_u.index_select(0, mi_t)
            )
            ba_terms.append(F.smooth_l1_loss(pred_t, y_t, reduction="sum", beta=0.25))
            ba_n += len(items)
            # Within-allele pairwise rank transfer
            by_mi: dict[int, list[int]] = {}
            for local_i, (_, mi_v, _) in enumerate(items):
                by_mi.setdefault(mi_v, []).append(local_i)
            for l_idxs in by_mi.values():
                if len(l_idxs) < 2:
                    continue
                li_t = torch.tensor(l_idxs, dtype=torch.long, device=dev)
                pl = pred_t.index_select(0, li_t).float()
                yl = y_t.index_select(0, li_t).float()
                dy = yl.unsqueeze(1) - yl.unsqueeze(0)
                mask = dy > 0.35
                if bool(mask.any()):
                    dp = pl.unsqueeze(1) - pl.unsqueeze(0)
                    ba_rank_terms.append(F.softplus(0.25 - dp[mask]).mean())
        if ba_terms and ba_n > 0:
            ba_loss = (torch.stack(ba_terms).sum() / float(ba_n)).to(dtype=dt)
            if ba_rank_terms:
                ba_loss = ba_loss + 0.25 * torch.stack(ba_rank_terms).mean().to(dtype=dt)
            total_parts.append(float(ba_weight) * ba_loss)
            metrics["loss_teacher_ba"] = float(ba_loss.detach().item())
            metrics["teacher_ba_n"] = float(ba_n)

    # 2. Q0 Binding Register / Core CE (confidence-weighted by Core_Rel, binders only!)
    if float(core_weight) > 0.0 and q0 is not None and isinstance(q0.get("reg_info"), dict):
        ri = q0["reg_info"]
        cand_log_probs: torch.Tensor = ri["cand_log_probs"]
        pair_l = ri["cand_pair_ids"].detach().cpu().tolist()
        start_l = ri["cand_starts"].detach().cpu().tolist()
        len_l = ri["cand_lens"].detach().cpu().tolist()
        exact_map: dict[tuple[int, int, int], int] = {}
        by_pair_cands: dict[int, list[tuple[int, int, int]]] = {}
        for ci, (pi_v, st_v, ln_v) in enumerate(zip(pair_l, start_l, len_l, strict=True)):
            key3 = (int(pi_v), int(st_v), int(ln_v))
            exact_map.setdefault(key3, ci)
            by_pair_cands.setdefault(int(pi_v), []).append((int(st_v), int(ln_v), ci))

        core_terms: list[torch.Tensor] = []
        core_weights: list[float] = []
        for i, rec in enumerate(records):
            if (
                rec.core_start is None
                or rec.core_len is None
                or rec.core_inverted
                or not rec.mhc
                or len(rec.peptide) <= rec.core_len
            ):
                continue
            rel = 1.0 if rec.core_rel is None else float(rec.core_rel)
            if rel < float(core_min_rel):
                continue
            # Supervise register ONLY on predicted binders (never force peak on non-binders!)
            is_binder = False
            if rec.el_rank is not None and float(rec.el_rank) <= float(core_max_el_rank):
                is_binder = True
            elif rec.ba_log10_nm is not None and float(rec.ba_log10_nm) <= float(core_max_ba_log10):
                is_binder = True
            elif rec.el_rank is None and rec.ba_log10_nm is None:
                is_binder = True
            if not is_binder:
                continue
            bc = row_best_q0[i]
            if bc < 0:
                continue
            pi = cand_pair_ids[bc]
            s0 = int(rec.core_start)
            cl = int(rec.core_len)
            exact_ci = exact_map.get((pi, s0, cl))
            if exact_ci is not None:
                core_terms.append(-cand_log_probs[exact_ci] * rel)
                core_weights.append(rel)
            else:
                # Fallback: log-marginal over candidates contained within [s0, s0 + cl]
                s1 = s0 + cl
                hit_cis = [
                    ci_c
                    for st_c, ln_c, ci_c in by_pair_cands.get(pi, ())
                    if st_c >= s0 and (st_c + ln_c) <= s1
                ]
                if hit_cis:
                    idx_t = torch.tensor(hit_cis, dtype=torch.long, device=dev)
                    lse_c = torch.logsumexp(cand_log_probs.index_select(0, idx_t), dim=0)
                    core_terms.append(-lse_c * rel)
                    core_weights.append(rel)
        if core_terms:
            w_sum = max(1e-6, sum(core_weights))
            c_loss = (torch.stack(core_terms).sum() / float(w_sum)).to(dtype=dt)
            total_parts.append(float(core_weight) * c_loss)
            metrics["loss_teacher_core"] = float(c_loss.detach().item())
            metrics["teacher_core_n"] = float(len(core_terms))

    # 3. Q4 Eluted Presentation (calibrated strictly on Q4 row_obs_mu, NEVER Q3!)
    if float(el_weight) > 0.0:
        el_by_t: dict[str, list[tuple[int, float]]] = {}
        for i, rec in enumerate(records):
            if rec.el_prob is None or not rec.mhc:
                continue
            p_clamped = min(1.0 - 1e-5, max(1e-5, float(rec.el_prob)))
            el_by_t.setdefault(rec.teacher, []).append((i, p_clamped))
        el_terms: list[torch.Tensor] = []
        el_n = 0
        for tname, items in el_by_t.items():
            ri_t = torch.tensor([x[0] for x in items], dtype=torch.long, device=dev)
            y_t = torch.tensor([x[1] for x in items], dtype=dt, device=dev)
            logits_t = model.teacher_heads.predict_el_logit(tname, row_obs_mu.index_select(0, ri_t))
            el_terms.append(F.binary_cross_entropy_with_logits(logits_t, y_t, reduction="sum"))
            el_n += len(items)
        if el_terms and el_n > 0:
            el_loss = (torch.stack(el_terms).sum() / float(el_n)).to(dtype=dt)
            total_parts.append(float(el_weight) * el_loss)
            metrics["loss_teacher_el"] = float(el_loss.detach().item())
            metrics["teacher_el_n"] = float(el_n)

    # 4. Q1 MHC-Free Processing / Cleavage (MHCflurry processing_score, Pepsickle)
    if float(proc_weight) > 0.0:
        proc_by_t: dict[str, list[tuple[int, float]]] = {}
        for i, rec in enumerate(records):
            if rec.proc_prob is None:
                continue
            p_clamped = min(1.0 - 1e-5, max(1e-5, float(rec.proc_prob)))
            proc_by_t.setdefault(rec.teacher, []).append((i, p_clamped))
        proc_terms: list[torch.Tensor] = []
        proc_n = 0
        if proc_by_t:
            base_proc_emb = model.output_types.embed_canonical(
                "processing_cleavage", device=dev, dtype=dt
            )
            for tname, items in proc_by_t.items():
                ri_t = torch.tensor([x[0] for x in items], dtype=torch.long, device=dev)
                y_t = torch.tensor([x[1] for x in items], dtype=dt, device=dev)
                logits_t = model.teacher_heads.predict_proc_logit(
                    tname, z_proc_ctx.index_select(0, ri_t), model.readout, base_proc_emb
                )
                proc_terms.append(
                    F.binary_cross_entropy_with_logits(logits_t, y_t, reduction="sum")
                )
                proc_n += len(items)
        if proc_terms and proc_n > 0:
            p_loss = (torch.stack(proc_terms).sum() / float(proc_n)).to(dtype=dt)
            total_parts.append(float(proc_weight) * p_loss)
            metrics["loss_teacher_proc"] = float(p_loss.detach().item())
            metrics["teacher_proc_n"] = float(proc_n)

    if not total_parts:
        return None, {}
    total = torch.stack(total_parts).sum()
    metrics["loss_teacher_total"] = float(total.detach().item())
    return total, metrics


__all__ = [
    "TEACHER_LICENSE_TIERS",
    "TeacherDistillPool",
    "TeacherDistillRecord",
    "compute_v8_teacher_distill_loss",
]
