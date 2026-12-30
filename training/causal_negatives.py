"""Zero-storage on-the-fly causal cross-endpoint negative generator (Presto v5.0).

Propagates ONLY strictly biologically valid one-way negative implications dynamically from
real ``split == "train"`` rows already present in the current minibatch, reusing cached
`(peptide, mhc)` encoder/groove representations at near-zero extra GPU cost:

  - **Rule C1a (`quant_nonbinder`):** Single-allele severe quantitative non-binder
    (`ic50`/`kd`/`ec50`/`kd_via_*`, `qualifier in ("=", ">")`, `value >= 20,000 nM`)
    -> soft negative `elution_observation` (`y=0`, `w=0.25`) + concordant `tcell_response`
    (`y=0`, `w=0.20`, `delivery="peptide"`).
  - **Rule C1b (`qual_nonbinder`, opt-in):** Single-allele `qualitative_binding == 0.0`
    -> downweighted `elution_observation` (`w=0.10` for Class II HT multiplexed assays to
    guard against yeast-display false negatives; `0.20` otherwise) + `tcell_response` (`w=0.10`).
  - **Rule C2 (`unstable_hl`):** Single-allele Class I ultra-unstable complex
    (`half_life`, `qualifier in ("=", "<")`, `value <= 5.0 min`)
    -> soft negative `elution_observation` (`y=0`, `w=0.15`) + `CD8+ tcell_response` (`w=0.15`).

Biologically INVALID reverse implications (`tcell=0 -> non-binder`, `elution=0 -> non-binder`,
`binder=1 -> presented/immunogenic`) are NEVER emitted. Any `(il_key(peptide), allele_key)`
observed as positive in training MS elution or T-cell data is strictly excluded.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
import threading
from typing import Iterable, Sequence

from ..data.modular import Context, MHCInput, Observation, TCellTrack
from ..data.ms_equivalence import il_key

_QUANT_BINDING_ENDPOINTS = frozenset(
    {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"}
)


def _mhc_groove_key(mhc: MHCInput) -> tuple[str, str, str]:
    cls = str(mhc.class_override or mhc.mhc_class or "I").upper()
    return (cls, mhc.groove1, mhc.groove2)


def _pair_key(peptide: str, mhc: MHCInput) -> tuple[str, str, str, str]:
    cls, g1, g2 = _mhc_groove_key(mhc)
    return (il_key(peptide), cls, g1, g2)


@dataclass(frozen=True)
class CausalNegativeConfig:
    """Configuration for on-the-fly causal cross-endpoint negatives."""

    enable_quant_nonbinder: bool = True
    quant_min_nm: float = 20000.0
    quant_elution_weight: float = 0.25
    quant_tcell_weight: float = 0.20

    enable_qual_nonbinder: bool = False
    qual_elution_weight: float = 0.20
    qual_ht_cls2_elution_weight: float = 0.10
    qual_tcell_weight: float = 0.10

    enable_unstable_half_life: bool = True
    unstable_max_min: float = 5.0
    unstable_elution_weight: float = 0.15
    unstable_tcell_weight: float = 0.15

    emit_elution: bool = True
    emit_tcell: bool = True
    max_emitted_per_step: int = 96
    schedule: str = "constant"
    min_weight_scale: float = 0.20


class CausalCrossEndpointNegativeGenerator:
    """Batch-level causal negative emitter backed by a train-positive exclusion index."""

    def __init__(
        self,
        train_rows: Iterable[Observation] = (),
        *,
        config: CausalNegativeConfig | None = None,
        excluded_il_keys: set[str] | frozenset[str] | None = None,
        default_tcell_track: TCellTrack | None = None,
        positive_elution_pairs: Iterable[tuple[str, str, str, str]] | None = None,
        positive_tcell_pairs: Iterable[tuple[str, str, str, str]] | None = None,
    ) -> None:
        self.config = config or CausalNegativeConfig()
        self.default_tcell_track = default_tcell_track
        self.positive_elution_pairs: set[tuple[str, str, str, str]] = (
            set(positive_elution_pairs) if positive_elution_pairs is not None else set()
        )
        self.positive_tcell_pairs: set[tuple[str, str, str, str]] = (
            set(positive_tcell_pairs) if positive_tcell_pairs is not None else set()
        )
        self.excluded_il_keys: frozenset[str] = (
            frozenset(excluded_il_keys) if excluded_il_keys is not None else frozenset()
        )
        self.counts: Counter[str] = Counter()
        self._counts_lock = threading.Lock()
        for row in train_rows:
            if row.split != "train" or row.value is None or float(row.value) < 0.5:
                continue
            if row.endpoint == "elution_observation":
                for mhc in row.mhc:
                    self.positive_elution_pairs.add(_pair_key(row.peptide, mhc))
            elif row.endpoint in ("tcell_response", "tcr_response", "tcr_binding"):
                for mhc in row.mhc:
                    self.positive_tcell_pairs.add(_pair_key(row.peptide, mhc))

    def weight_scale(self, step: int | None = None, total_steps: int | None = None) -> float:
        """Schedule multiplier for causal negative loss weights (`constant` or `cosine_decay`)."""
        cfg = self.config
        if cfg.schedule != "cosine_decay" or step is None or not total_steps or total_steps <= 0:
            return 1.0
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        floor = min(1.0, max(0.0, float(cfg.min_weight_scale)))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def augment_batch(
        self,
        real_rows: Sequence[Observation],
        *,
        supported_endpoints: set[str] | frozenset[str] | None = None,
        step: int | None = None,
        total_steps: int | None = None,
        rng: random.Random | None = None,
        max_emitted_override: int | None = None,
    ) -> tuple[list[Observation], Counter[str]]:
        """Append causally justified virtual negative observations balanced across strata.

        Partitions eligible rows into ``{class1_quant, class2_quant, unstable_hl, qual}``
        and interleaves round-robin so Class I non-binders appearing early in ``real_rows``
        never exhaust ``max_emitted_per_step`` before Class II or unstable half-life rows.
        """
        cfg = self.config
        emitted: list[Observation] = []
        step_counts: Counter[str] = Counter()
        sched_scale = self.weight_scale(step=step, total_steps=total_steps)
        eff_cap = (
            int(max_emitted_override)
            if max_emitted_override is not None
            else int(cfg.max_emitted_per_step)
        )
        if sched_scale <= 0.0:
            return list(real_rows), step_counts

        allow_elut = cfg.emit_elution and (
            supported_endpoints is None or "elution_observation" in supported_endpoints
        )
        allow_tc = cfg.emit_tcell and (
            supported_endpoints is None or "tcell_response" in supported_endpoints
        )
        if not (allow_elut or allow_tc) or eff_cap <= 0:
            return list(real_rows), step_counts

        # Collect eligible candidates into balanced strata first so ordering in real_rows
        # never starves Class II non-binders or unstable half-life rows (#229).
        strata: dict[str, list[tuple[Observation, MHCInput, str, str, float, float]]] = {
            "class1_quant": [],
            "class2_quant": [],
            "unstable_hl": [],
            "class1_qual": [],
            "class2_qual": [],
        }

        for row in real_rows:
            if row.split != "train" or row.value is None or len(row.mhc) != 1:
                continue
            if (row.provenance or {}).get("synthetic"):
                continue

            mhc = row.mhc[0]
            cls_k = str(mhc.class_override or mhc.mhc_class or "I").upper()
            if cls_k not in ("I", "II"):
                continue
            val = float(row.value)
            qual = str(row.qualifier or "=")

            rule_tag: str | None = None
            stratum_k: str | None = None
            w_elut = 0.0
            w_tc = 0.0

            if (
                cfg.enable_quant_nonbinder
                and row.endpoint in _QUANT_BINDING_ENDPOINTS
                and qual in ("=", ">", ">=")
                and val >= cfg.quant_min_nm
            ):
                rule_tag = "c1a_quant_nonbinder"
                stratum_k = "class1_quant" if cls_k == "I" else "class2_quant"
                w_elut = cfg.quant_elution_weight
                w_tc = cfg.quant_tcell_weight
            elif (
                cfg.enable_qual_nonbinder
                and row.endpoint == "qualitative_binding"
                and qual == "="
                and val < 0.5
            ):
                rule_tag = "c1b_qual_nonbinder"
                stratum_k = "class1_qual" if cls_k == "I" else "class2_qual"
                is_ht_c2 = cls_k == "II" and (
                    "ht_multiplex" in str(row.source or "").lower()
                    or "ht_multiplex" in str((row.provenance or {}).get("sub_cohort", "")).lower()
                )
                w_elut = cfg.qual_ht_cls2_elution_weight if is_ht_c2 else cfg.qual_elution_weight
                w_tc = cfg.qual_tcell_weight
            elif (
                cfg.enable_unstable_half_life
                and row.endpoint == "half_life"
                and cls_k == "I"
                and qual in ("=", "<", "<=")
                and 0.0 < val <= cfg.unstable_max_min
            ):
                rule_tag = "c2_unstable_hl"
                stratum_k = "unstable_hl"
                w_elut = cfg.unstable_elution_weight
                w_tc = cfg.unstable_tcell_weight

            if rule_tag is None or stratum_k is None:
                continue
            strata[stratum_k].append((row, mhc, cls_k, rule_tag, w_elut, w_tc))

        active_lists = [lst for lst in strata.values() if lst]
        if not active_lists:
            return list(real_rows), step_counts

        if rng is not None:
            for lst in active_lists:
                rng.shuffle(lst)
            rng.shuffle(active_lists)

        # Round-robin interleave across populated strata so every stratum gets fair coverage.
        interleaved: list[tuple[Observation, MHCInput, str, str, float, float]] = []
        max_len = max(len(lst) for lst in active_lists)
        for pos in range(max_len):
            for lst in active_lists:
                if pos < len(lst):
                    interleaved.append(lst[pos])

        seen_batch: set[tuple[str, tuple[str, str, str, str]]] = set()

        for row, mhc, row_cls, rule_tag, w_elut, w_tc in interleaved:
            if len(emitted) >= eff_cap:
                break

            pkey = _pair_key(row.peptide, mhc)
            pep_il = pkey[0]

            if (
                allow_elut
                and w_elut > 0.0
                and len(emitted) < eff_cap
                and pep_il not in self.excluded_il_keys
                and pkey not in self.positive_elution_pairs
                and ("elution_observation", pkey) not in seen_batch
            ):
                seen_batch.add(("elution_observation", pkey))
                emitted.append(
                    Observation(
                        observation_id=f"cneg_elut:{row.observation_id}",
                        source=f"{row.source}:causal_neg",
                        endpoint="elution_observation",
                        peptide=row.peptide,
                        mhc=(mhc,),
                        value=0.0,
                        unit="binary",
                        qualifier="=",
                        split="train",
                        context=Context(),
                        provenance={
                            "synthetic": True,
                            "causal_neg": f"{rule_tag}_to_elution",
                            "parent_observation_id": row.observation_id,
                            "loss_weight": float(w_elut * sched_scale),
                        },
                    )
                )
                step_counts[f"{rule_tag}:elution"] += 1

            if (
                allow_tc
                and w_tc > 0.0
                and len(emitted) < eff_cap
                and pkey not in self.positive_tcell_pairs
                and ("tcell_response", pkey) not in seen_batch
            ):
                seen_batch.add(("tcell_response", pkey))
                emitted.append(
                    Observation(
                        observation_id=f"cneg_tc:{row.observation_id}",
                        source=f"{row.source}:causal_neg",
                        endpoint="tcell_response",
                        peptide=row.peptide,
                        mhc=(mhc,),
                        value=0.0,
                        unit="binary",
                        qualifier="=",
                        split="train",
                        context=Context(coreceptor="CD8" if row_cls == "I" else "CD4"),
                        tcell_track=self.default_tcell_track,
                        provenance={
                            "synthetic": True,
                            "causal_neg": f"{rule_tag}_to_tcell",
                            "parent_observation_id": row.observation_id,
                            "loss_weight": float(w_tc * sched_scale),
                        },
                    )
                )
                step_counts[f"{rule_tag}:tcell"] += 1

        if step_counts:
            with self._counts_lock:
                self.counts.update(step_counts)
        return [*real_rows, *emitted], step_counts
