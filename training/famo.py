"""Fast Adaptive Multi-task Optimization (FAMO) for heterogeneous Presto assay families.

Implements the O(1) multi-task loss balancer from Liu et al. (NeurIPS 2023,
"FAMO: Fast Adaptive Multitask Optimization") adapted to Presto's four assay families:

  - ``elution``   : elution_observation, elution_processing_observation
  - ``affinity``  : ic50, kd, ec50, kd_via_ic50, kd_via_ec50, affinity_mixed, qualitative_binding
  - ``stability`` : half_life, koff, kon, td50
  - ``tcell``     : tcell_response, tcr_response, tcr_binding

Unlike GradNorm / PCGrad (which require K backward passes per step), FAMO maintains a
K-vector of task logits updated in O(1) from the change in per-family log-loss across
steps, dynamically boosting slower-improving modalities while clamping every family
within ``[min_weight, max_weight]`` so no modality can starve or hijack training.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

FAMO_FAMILIES: tuple[str, ...] = ("elution", "affinity", "stability", "tcell")

_ENDPOINT_TO_FAMILY: dict[str, str] = {
    "elution_observation": "elution",
    "elution_processing_observation": "elution",
    "bulk_observation": "ms_detect",
    "untyped_mhc_ms_observation": "ms_detect",
    "ic50": "affinity",
    "kd": "affinity",
    "ec50": "affinity",
    "kd_via_ic50": "affinity",
    "kd_via_ec50": "affinity",
    "affinity_mixed": "affinity",
    "qualitative_binding": "affinity",
    "half_life": "stability",
    "koff": "stability",
    "kon": "stability",
    "td50": "stability",
    "tcell_response": "tcell",
    "tcr_response": "tcell",
    "tcr_binding": "tcell",
}

DEFAULT_FAMO_PRIOR: dict[str, float] = {
    "elution": 0.40,
    "affinity": 0.28,
    "stability": 0.18,
    "tcell": 0.14,
}


def endpoint_family(endpoint: str) -> str:
    """Map an endpoint name to its canonical FAMO modality family."""
    return _ENDPOINT_TO_FAMILY.get(endpoint, "other")


class FAMOBalancer:
    """O(1) adaptive multi-modal loss weighter across Presto assay families."""

    def __init__(
        self,
        *,
        families: tuple[str, ...] | None = None,
        prior_weights: Mapping[str, float] | None = None,
        lr: float = 0.025,
        gamma: float = 0.01,
        ema_beta: float = 0.90,
        min_weight: float = 0.06,
        max_weight: float = 0.60,
        min_weights: Mapping[str, float] | None = None,
        max_weights: Mapping[str, float] | None = None,
        eps: float = 1e-4,
    ) -> None:
        if families is None:
            self.families = (
                tuple(prior_weights.keys()) if prior_weights is not None else FAMO_FAMILIES
            )
        else:
            self.families = tuple(families)
        raw_prior = {
            f: max(
                1e-4,
                float(
                    (prior_weights or DEFAULT_FAMO_PRIOR).get(f, 1.0 / max(1, len(self.families)))
                ),
            )
            for f in self.families
        }
        p_sum = sum(raw_prior.values())
        self.prior_probs = {f: raw_prior[f] / p_sum for f in self.families}
        self.prior_logits = {f: math.log(self.prior_probs[f]) for f in self.families}
        self.logits = dict(self.prior_logits)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.ema_beta = float(ema_beta)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.min_weights: dict[str, float] = {
            f: float(min_weights[f]) if (min_weights and f in min_weights) else self.min_weight
            for f in self.families
        }
        self.max_weights: dict[str, float] = {
            f: float(max_weights[f]) if (max_weights and f in max_weights) else self.max_weight
            for f in self.families
        }
        self.eps = float(eps)
        self._ema_log_loss: dict[str, float] = {}
        self._prev_ema_log_loss: dict[str, float] = {}
        self.step_count: int = 0

    def weights(self) -> dict[str, float]:
        """Return current clamped, simplex-normalized family weights."""
        mx = max(self.logits.values())
        exps = {f: math.exp(self.logits[f] - mx) for f in self.families}
        tot = sum(exps.values())
        probs = {f: exps[f] / tot for f in self.families}
        # Exact capped-simplex projection via monotone bisection on log-multiplier tau:
        # guarantees min_weights[f] <= w[f] <= max_weights[f] and sum(w) == 1.0!
        lo_sum = sum(self.min_weights.values())
        hi_sum = sum(self.max_weights.values())
        if lo_sum <= 1.0 + 1e-9 and hi_sum >= 1.0 - 1e-9:
            t_lo, t_hi = -30.0, 30.0
            for _ in range(36):
                t_mid = 0.5 * (t_lo + t_hi)
                s_mid = sum(
                    min(self.max_weights[f], max(self.min_weights[f], probs[f] * math.exp(t_mid)))
                    for f in self.families
                )
                if s_mid < 1.0:
                    t_lo = t_mid
                else:
                    t_hi = t_mid
            t_star = 0.5 * (t_lo + t_hi)
            probs = {
                f: min(self.max_weights[f], max(self.min_weights[f], probs[f] * math.exp(t_star)))
                for f in self.families
            }
            tot_p = sum(probs.values())
            if tot_p > 0.0:
                probs = {f: probs[f] / tot_p for f in self.families}
        else:
            for _ in range(4):
                probs = {
                    f: min(self.max_weights[f], max(self.min_weights[f], probs[f]))
                    for f in self.families
                }
                tot_p = sum(probs.values())
                probs = {f: probs[f] / tot_p for f in self.families}
        return probs

    def update(self, family_losses: Mapping[str, float]) -> dict[str, float]:
        """Update FAMO logits from observed per-family mean losses in O(1)."""
        self.step_count += 1
        present = [
            f
            for f in self.families
            if f in family_losses
            and math.isfinite(float(family_losses[f]))
            and float(family_losses[f]) > 0.0
        ]
        if not present:
            return self.weights()

        deltas: dict[str, float] = {}
        for f in present:
            log_l = math.log(float(family_losses[f]) + self.eps)
            if f not in self._ema_log_loss:
                self._ema_log_loss[f] = log_l
                self._prev_ema_log_loss[f] = log_l
                deltas[f] = 0.0
            else:
                prev = self._ema_log_loss[f]
                cur = self.ema_beta * prev + (1.0 - self.ema_beta) * log_l
                self._prev_ema_log_loss[f] = prev
                self._ema_log_loss[f] = cur
                # Positive delta means loss decreased SLOWER (or increased) relative to prev
                deltas[f] = cur - prev

        if len(present) >= 2:
            mean_d = sum(deltas[f] for f in present) / float(len(present))
            old_mean_p = sum(self.logits[f] - self.prior_logits[f] for f in present) / float(
                len(present)
            )
            # Softmax Jacobian step: upweight families whose relative log-loss drop lags behind
            w_cur = self.weights()
            for f in present:
                rel_lag = max(-0.5, min(0.5, deltas[f] - mean_d))
                # Pull gently toward prior_logits with weight decay gamma
                reg = self.gamma * (self.logits[f] - self.prior_logits[f])
                self.logits[f] = self.logits[f] + self.lr * (w_cur[f] * rel_lag - reg)
            # Re-center strictly across present families so absent families (e.g. odd/even
            # aux_every_k_steps=2 apc_contrast) suffer exact 0.0 logit drift while preserving
            # overall zero-sum deviation around prior_logits.
            new_mean_p = sum(self.logits[f] - self.prior_logits[f] for f in present) / float(
                len(present)
            )
            shift = new_mean_p - old_mean_p
            for f in present:
                self.logits[f] -= shift
        return self.weights()

    def state_dict(self) -> dict[str, Any]:
        return {
            "logits": dict(self.logits),
            "ema_log_loss": dict(self._ema_log_loss),
            "prev_ema_log_loss": dict(self._prev_ema_log_loss),
            "step_count": int(self.step_count),
        }

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if not isinstance(state, Mapping):
            return
        if isinstance(state.get("logits"), Mapping):
            for f in self.families:
                if f in state["logits"]:
                    self.logits[f] = float(state["logits"][f])
        if isinstance(state.get("ema_log_loss"), Mapping):
            self._ema_log_loss = {
                str(k): float(v) for k, v in state["ema_log_loss"].items() if k in self.families
            }
        if isinstance(state.get("prev_ema_log_loss"), Mapping):
            self._prev_ema_log_loss = {
                str(k): float(v)
                for k, v in state["prev_ema_log_loss"].items()
                if k in self.families
            }
        if state.get("step_count") is not None:
            self.step_count = int(state["step_count"])
