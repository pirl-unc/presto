"""Shared training helpers, EMA, AIMD microbatching, and perturbation utilities for Presto V8/V9."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from typing import Any, Sequence

import torch
from torch.nn import functional as F

from ..data.assay_measurement import observation_method
from ..data.ectodomain import resolve_receptor
from ..data.modular import (
    Component,
    ContextAssertion,
    Exposure,
    MHCInput,
    Observation,
    observation_target,
)
from ..models.v8_config import resolve_row_immune_species

QUANT_CONTRAST_KEY = "apc_quantitative_contrast"

_AFFINITY_EPS = frozenset({"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "affinity_mixed"})
_STABILITY_EPS = frozenset({"half_life", "koff", "kon", "tm", "td50"})
_STABILITY_CELSIUS_EPS = frozenset({"tm", "td50"})
_STABILITY_CELSIUS_SCALE = 0.1  # 10 C == 1.0 log10 unit in SmoothL1 loss
_SUSPECT_STABILITY_STUDY_SUBSTRS = ("1014192", "1014194")
# Verified zero-overlap IEDB assay_iri numeric range for 1014192/1014194 (~60x hrs-as-min)
_SUSPECT_STABILITY_ASSAY_ID_MIN = 1621688
_SUSPECT_STABILITY_ASSAY_ID_MAX = 1630645
_PROCESSING_EPS = frozenset(
    {
        "digest_observation",
        "proteasome_observation",
        "elution_processing_observation",
        "tap_transport",
    }
)
_TAP_QUANT_EPS = frozenset({"tap_ic50"})
_ELUTION_EPS = frozenset({"elution_observation", "untyped_mhc_ms_observation"})
_MS_DETECT_EPS = frozenset({"bulk_observation", "ms_response"})

UNIFIED_FAMO_FAMILIES: tuple[str, ...] = (
    "elution",
    "affinity",
    "yeast_continuous",
    "stability",
    "processing",
    "quant_abundance",
    "ms_detect",
    "nk_receptor",
    "tcell",
    "docking",
    "apc_contrast",
)

# Repertoire trimmers/editors remodel specificity rather than collapsing bulk surface yield.
REPERTOIRE_EDITOR_APM_GENES = frozenset({"ERAP1", "ERAP2", "TAPBPL", "TAPBPR"})

# Canonical inhibitory / negative-regulator APM genes whose overexpression suppresses
# canonical antigen presentation and whose knockout relieves suppression (HLA-DO, USP7).
INHIBITORY_APM_GENES = frozenset({"HLA-DO", "HLA-DOA", "HLA-DOB", "USP7"})

ASSAY_CELL_FIELDS = (
    "endpoint",
    "mhc_class",
    "source",
    "study",
    "preparation",
    "mechanism",
    "detector",
    "mhc_key",
)


def apm_gene_direction(gene: str) -> float:
    """Return +1.0 for presentation-supporting APM genes, -1.0 for inhibitory regulators."""
    norm = gene.strip().upper().replace("_", "-")
    return -1.0 if norm in INHIBITORY_APM_GENES else 1.0


_APM_GENE_STEPS: dict[str, tuple[str, ...]] = {
    "PSMB5": ("c_cleavage",),
    "PSMB8": ("c_cleavage",),
    "PSMB9": ("c_cleavage",),
    "PSMB10": ("c_cleavage",),
    "PSME1": ("c_cleavage",),
    "PSME2": ("c_cleavage",),
    "TAP1": ("transport",),
    "TAP2": ("transport",),
    "ERAP1": ("n_trimming",),
    "ERAP2": ("n_trimming",),
    "TAPBP": ("loading",),
    "CALR": ("loading",),
    "CANX": ("loading",),
    "PDIA3": ("loading",),
    "GANAB": ("loading",),
    "SPPL3": ("loading",),
    "TAPBPL": ("loading",),
    "IRF2": ("other_apm",),
    "B2M": ("class_i_gate",),
    "NLRC5": ("class_i_gate",),
    "CIITA": ("class_ii_gate",),
    "CD74": ("class_ii_gate", "class_ii_loading"),
    "CTSS": ("class_ii_cleavage", "xp_cleavage"),
    "CTSL": ("class_ii_cleavage",),
    "CTSB": ("class_ii_cleavage",),
    "LGMN": ("class_ii_cleavage",),
    "IFI30": ("class_ii_cleavage",),
    "HLA_DM": ("class_ii_loading",),
    "HLA_DO": ("class_ii_loading",),
    "CYBB": ("xp_cleavage",),
    "SEC22B": ("xp_transfer",),
    "SEC61": ("xp_transfer",),
    "BATF3": ("xp_transfer",),
}
_PATHWAY_STEPS: dict[str, tuple[str, ...]] = {
    "class_i": ("c_cleavage", "n_trimming", "transport", "loading", "class_i_gate", "other_apm"),
    "class_ii": ("class_ii_gate", "class_ii_cleavage", "class_ii_loading"),
    "cross_presentation": ("xp_cleavage", "xp_transfer", "transport", "c_cleavage"),
}


def factor_classes(name: str) -> tuple[str, ...]:
    """Direct pathway scope; unclassified exposures retain both class routes."""
    target = name.split(":", 1)[-1].split(":", 1)[0].upper().replace("-", "_")
    target = {"TAPBPR": "TAPBPL", "ERAAP": "ERAP1", "GILT": "IFI30"}.get(target, target)
    if target in {"HLA_A", "HLA_B", "HLA_C", "HLA_E", "HLA_F", "HLA_G"}:
        return ("I",)
    if target.startswith(
        ("HLA_DRA", "HLA_DRB", "HLA_DPA", "HLA_DPB", "HLA_DQA", "HLA_DQB", "HLA_DM", "HLA_DO")
    ):
        return ("II",)
    if target == "TAX1BP1":
        return ("I", "II")
    if target not in _APM_GENE_STEPS:
        return ("I", "II")
    steps = set(_APM_GENE_STEPS[target])
    result = tuple(
        c
        for c, p in (("I", "class_i"), ("II", "class_ii"))
        if steps.intersection(_PATHWAY_STEPS[p])
    )
    return result or ("I", "II")


def study_of(provenance: dict[str, Any]) -> Any:
    """Source-defined study identity; None when the row does not declare one."""
    raw = provenance.get("raw_record", {})
    return provenance.get("study_id") or raw.get("pmid") or raw.get("reference_iri") or None


def assay_allele_key(row: Observation) -> tuple[str, ...] | None:
    """A resolved single-pMHC assay cell; unknown methods/ambiguous MHCs are excluded."""
    study, method = study_of(row.provenance), observation_method(row)
    if study is None or not method.usable or len(row.mhc) != 1:
        return None
    mhc = row.mhc[0]
    mhc_class = mhc.class_override or mhc.mhc_class
    if mhc_class not in ("I", "II"):
        return None
    mhc_key = hashlib.sha256((mhc.groove1 + "|" + mhc.groove2).encode()).hexdigest()
    return (
        row.endpoint,
        mhc_class,
        row.source,
        str(study),
        method.preparation,
        method.mechanism,
        method.detector,
        mhc_key,
    )


def _canonical_param_name(name: str) -> str:
    return str(name).replace("._orig_mod.", ".").removeprefix("_orig_mod.")


class EMA:
    """Exponential moving average of trainable parameters; raw weights stay authoritative.

    Keys are stored in canonical uncompiled form (stripping any ``_orig_mod.`` prefix
    added by ``torch.compile``) so ``update()`` and ``swap()`` work seamlessly across
    eager, compiled, and resumed models.
    """

    def __init__(self, model: torch.nn.Module, decay: float, saved: dict[str, Any] | None = None):
        self.decay = decay
        parameters = {
            _canonical_param_name(name): value
            for name, value in model.named_parameters()
            if value.requires_grad
        }
        self.names = list(parameters.keys())
        if saved is None:
            self.updates = 0
            self.shadow = {name: parameters[name].detach().clone() for name in self.names}
        else:
            saved_shadow = {
                _canonical_param_name(k): v for k, v in (saved.get("shadow") or {}).items()
            }
            if list(saved_shadow) != self.names:
                raise ValueError("resume EMA parameter set changed")
            self.updates = saved["updates"]
            self.shadow = {
                name: saved_shadow[name].to(parameters[name].device) for name in self.names
            }

    def state(self) -> dict[str, Any]:
        return {"updates": self.updates, "shadow": self.shadow}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        # Standard bias-corrected warmup so early averages do not retain the random init.
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        parameters = {_canonical_param_name(n): p for n, p in model.named_parameters()}
        alpha = 1.0 - float(decay)
        by_key: dict[
            tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]
        ] = {}
        for name in self.names:
            sh = self.shadow[name]
            pr = parameters[name].detach()
            if sh.device == pr.device and sh.dtype == pr.dtype:
                pair = by_key.get((sh.device, sh.dtype))
                if pair is None:
                    pair = ([], [])
                    by_key[(sh.device, sh.dtype)] = pair
                pair[0].append(sh)
                pair[1].append(pr)
            else:
                sh.mul_(decay).add_(pr, alpha=alpha)
        for sh_list, pr_list in by_key.values():
            torch._foreach_lerp_(sh_list, pr_list, alpha)

    def swap(self, model: torch.nn.Module) -> _EMAWeights:
        return _EMAWeights(self, model)


class _EMAWeights:
    def __init__(self, ema: EMA, model: torch.nn.Module) -> None:
        self.ema, self.model = ema, model
        self.raw: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def __enter__(self) -> None:
        parameters = {_canonical_param_name(n): p for n, p in self.model.named_parameters()}
        self.raw = {name: parameters[name].detach().clone() for name in self.ema.names}
        for name in self.ema.names:
            parameters[name].copy_(self.ema.shadow[name])

    @torch.no_grad()
    def __exit__(self, *exc: Any) -> None:
        parameters = {_canonical_param_name(n): p for n, p in self.model.named_parameters()}
        for name in self.ema.names:
            parameters[name].copy_(self.raw[name])


def is_unit_suspect_stability_row(row: Observation) -> bool:
    """Detect unit-suspect stability studies (#1142 IEDB 1014192/1014194 & #1243 reviews).

    Checks explicit ``unit_qc_flag`` / ``unit_review_status`` (``unit_suspect_*``), study /
    reference provenance strings, AND the verified zero-overlap IEDB ``assay_iri`` ID range
    ``[1621688, 1630645]`` (for legacy shards where missing PMIDs collapsed ``study_id``).
    """
    if row.endpoint not in ("half_life", "koff", "kon", "tm", "td50"):
        return False
    prov = row.provenance or {}
    for flag_k in ("unit_review_status", "unit_qc_flag"):
        if str(prov.get(flag_k) or "").startswith("unit_suspect_"):
            return True
    if row.endpoint != "half_life":
        return False
    raw_obj = prov.get("raw_record")
    raw: dict[str, Any] = raw_obj if isinstance(raw_obj, dict) else {}
    for k in ("study_id", "study", "reference_id", "reference_iri"):
        val = prov.get(k)
        if val is None:
            val = raw.get(k)
        if val is not None:
            s = str(val)
            if any(tok in s for tok in _SUSPECT_STABILITY_STUDY_SUBSTRS):
                return True
    airi = prov.get("assay_iri") or raw.get("assay_iri")
    if airi is not None:
        tail = str(airi).rstrip("/").rsplit("/", 1)[-1]
        if tail.isdigit():
            aid = int(tail)
            if _SUSPECT_STABILITY_ASSAY_ID_MIN <= aid <= _SUSPECT_STABILITY_ASSAY_ID_MAX:
                return True
    return False


def _qualifier_code(qualifier: str) -> int:
    """Map canonical observation qualifier to censoring code (0='=', 1='>'/'>=', -1='<'/'<=')."""
    if qualifier in (">", ">="):
        return 1
    if qualifier in ("<", "<="):
        return -1
    if qualifier == "=":
        return 0
    raise ValueError(f"Unsupported qualifier {qualifier!r}")


def _mhc_bag_identity(row: Observation) -> tuple[tuple[str, str], ...]:
    """Collision-safe full molecular identity for an observation's MHC groove(s)."""
    return tuple((m.groove1, m.groove2) for m in row.mhc)


def _study_scope_key(row: Observation) -> str | None:
    """Extract explicit study provenance key (never conflating distinct studies in one source)."""
    prov = row.provenance or {}
    raw_obj = prov.get("raw_record")
    raw: dict[str, Any] = raw_obj if isinstance(raw_obj, dict) else {}
    for k in ("study_id", "study", "reference_id", "pmid"):
        v = prov.get(k)
        if v is None:
            v = raw.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _parent_bag_key(row: Observation) -> str | None:
    """Parent positive ID linking OTF decoys to their originating elution positive."""
    prov = row.provenance or {}
    for k in ("parent_observation_id", "parent_id"):
        v = prov.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return None


def _row_host_species(row: Observation) -> str | None:
    return resolve_row_immune_species(row)


def _weighted_sum_over(values: torch.Tensor, weights: torch.Tensor, denom: float) -> torch.Tensor:
    return (values * weights).sum() / max(float(denom), 1e-6)


def _pairwise_rank_terms(
    preds: torch.Tensor,
    targets: torch.Tensor,
    group_keys: Sequence[tuple[Any, ...] | None],
    *,
    min_diff: float = 0.5,
    margin: float = 0.25,
) -> tuple[torch.Tensor | None, int]:
    """Sum of per-group within-group pairwise ranking losses plus matched group count."""
    by_grp: dict[tuple[Any, ...], list[int]] = {}
    for idx, k in enumerate(group_keys):
        if k is not None:
            by_grp.setdefault(k, []).append(idx)
    terms: list[torch.Tensor] = []
    for idxs in by_grp.values():
        if len(idxs) < 2:
            continue
        ii = torch.tensor(idxs, dtype=torch.long, device=preds.device)
        p = preds.index_select(0, ii)
        y = targets.index_select(0, ii)
        dy = y.unsqueeze(1) - y.unsqueeze(0)
        dp = p.unsqueeze(1) - p.unsqueeze(0)
        mask = dy.abs() >= min_diff
        if not bool(mask.any()):
            continue
        sgn = torch.sign(dy[mask])
        terms.append(F.softplus(margin - sgn * dp[mask]).mean())
    if not terms:
        return None, 0
    return torch.stack(terms).sum(), len(terms)


def _in_bag_listwise_infonce_terms(
    prim: torch.Tensor,
    rows: Sequence[Observation],
    elut_indices: Sequence[int],
    *,
    temperature: float = 1.0,
) -> tuple[torch.Tensor | None, int]:
    """Parent-scoped in-bag listwise InfoNCE sum + matched bag count.

    Each elution positive is compared ONLY against negatives carrying its exact
    ``parent_observation_id`` AND matching full ``(groove1, groove2)`` identity.
    """
    pos_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    neg_by_key: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
    for idx in elut_indices:
        r = rows[idx]
        if r.value is None or not r.mhc:
            continue
        bag_mhc = _mhc_bag_identity(r)
        if float(r.value) >= 0.5:
            pos_by_key.setdefault((r.observation_id, bag_mhc), []).append(idx)
        else:
            pid = _parent_bag_key(r)
            if pid is not None:
                neg_by_key.setdefault((pid, bag_mhc), []).append(idx)

    losses: list[torch.Tensor] = []
    for key, p_idxs in pos_by_key.items():
        n_idxs = neg_by_key.get(key)
        if not n_idxs:
            continue
        n_sc = prim[torch.tensor(n_idxs, dtype=torch.long, device=prim.device)] / temperature
        for pi in p_idxs:
            p_sc = prim[pi].unsqueeze(0) / temperature
            all_sc = torch.cat([p_sc, n_sc], dim=0)
            losses.append(torch.logsumexp(all_sc, dim=0) - p_sc.squeeze(0))
    if not losses:
        return None, 0
    return torch.stack(losses).sum(), len(losses)


def _count_eligible_pair_groups(
    targets: Sequence[float],
    group_keys: Sequence[tuple[Any, ...] | None],
    *,
    min_diff: float = 0.5,
) -> int:
    by_grp: dict[tuple[Any, ...], list[float]] = {}
    for y, k in zip(targets, group_keys, strict=True):
        if k is not None:
            by_grp.setdefault(k, []).append(float(y))
    count = 0
    for ys in by_grp.values():
        if len(ys) >= 2 and (max(ys) - min(ys)) >= min_diff:
            count += 1
    return count


def _count_eligible_infonce_bags(rows: Sequence[Observation]) -> int:
    pos_keys: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    neg_keys: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
    for r in rows:
        if r.endpoint != "elution_observation" or r.value is None or not r.mhc:
            continue
        bm = _mhc_bag_identity(r)
        if float(r.value) >= 0.5:
            pos_keys[(r.observation_id, bm)] = pos_keys.get((r.observation_id, bm), 0) + 1
        else:
            pid = _parent_bag_key(r)
            if pid is not None:
                neg_keys.add((pid, bm))
    return sum(cnt for k, cnt in pos_keys.items() if k in neg_keys)


def _dock_host_keys(row: Observation) -> tuple[str, str] | None:
    """Resolve exact host-species CD8/CD4 receptor names (returns None if species lacks them)."""
    sp = _row_host_species(row)
    try:
        cd8_k = resolve_receptor("CD8", species=sp).name
        cd4_k = resolve_receptor("CD4", species=sp).name
    except KeyError:
        return None
    return cd8_k, cd4_k


def _make_control_observation(row: Observation, contrast: dict[str, Any]) -> Observation:
    """Construct the paired biological control Observation for an ``apc_quantitative_contrast``."""
    ctx = row.context
    ctrl_comps = dict(ctx.components)
    for k, st in (contrast.get("control_components") or {}).items():
        if st in ("absent", "none", None):
            ctrl_comps.pop(str(k), None)
        elif isinstance(st, dict):
            ctrl_comps[str(k)] = Component(
                state=str(st.get("state") or "unknown"),
                activity=st.get("activity"),
                unit=st.get("unit"),
            )
        else:
            ctrl_comps[str(k)] = Component(state=str(st))
    ctrl_cyto = dict(ctx.cytokines)
    for k, st in (contrast.get("control_cytokines") or {}).items():
        if st in ("absent", "none", None):
            ctrl_cyto.pop(str(k), None)
        else:
            ctrl_cyto[str(k)] = Exposure(state=str(st))
    raw_ctrl_i = contrast.get("control_interventions")
    if isinstance(raw_ctrl_i, dict) and raw_ctrl_i:
        ctrl_interv = dict(ctx.interventions)
        for k, st in raw_ctrl_i.items():
            if st in ("absent", "none", None):
                ctrl_interv.pop(str(k), None)
            else:
                ctrl_interv[str(k)] = ContextAssertion(state=str(st))
    elif isinstance(raw_ctrl_i, dict):
        # Empty control_interventions={} denotes an unperturbed WT control arm
        # (matching training/apc_contrasts.py:_apply_apc_condition; fixes silent 0-delta bug).
        ctrl_interv = {}
    else:
        ctrl_interv = dict(ctx.interventions)
    ctrl_pw = dict(ctx.processing_pathways)
    for k, st in (contrast.get("control_pathways") or {}).items():
        if st in ("none", None):
            ctrl_pw.pop(str(k), None)
        else:
            ctrl_pw[str(k)] = ContextAssertion(state=str(st))
    ctrl_kwargs: dict[str, Any] = {
        "components": ctrl_comps,
        "component_overrides": {},
        "cytokines": ctrl_cyto,
        "cytokine_overrides": {},
        "interventions": ctrl_interv,
        "intervention_overrides": {},
        "processing_pathways": ctrl_pw,
        "pathway_overrides": {},
    }
    if "control_enzyme" in contrast:
        raw_enz = contrast.get("control_enzyme")
        ctrl_kwargs["enzyme"] = str(raw_enz) if raw_enz else None
    if "control_preparation" in contrast and isinstance(contrast.get("control_preparation"), dict):
        ctrl_kwargs["preparation"] = dict(contrast["control_preparation"])
        if isinstance(contrast.get("control_preparation_units"), dict):
            ctrl_kwargs["preparation_units"] = dict(contrast["control_preparation_units"])
    raw_ctrl_temp = contrast.get("control_temp_c", contrast.get("control_temperature_c"))
    if isinstance(raw_ctrl_temp, (int, float)) and math.isfinite(float(raw_ctrl_temp)):
        ctrl_prep = dict(ctrl_kwargs.get("preparation", ctx.preparation) or {})
        for tk in (
            "thermal_temp_c",
            "melt_temp_c",
            "temperature_c",
            "temp_c",
            "temperature",
            "temp",
        ):
            ctrl_prep.pop(tk, None)
        ctrl_prep["temp_c"] = float(raw_ctrl_temp)
        ctrl_kwargs["preparation"] = ctrl_prep
        if ctx.acquisition:
            ctrl_acq = {
                k: v
                for k, v in ctx.acquisition.items()
                if str(k).strip().lower()
                not in (
                    "thermal_temp_c",
                    "melt_temp_c",
                    "temperature_c",
                    "temp_c",
                    "temperature",
                    "temp",
                    "assay_temp",
                )
            }
            ctrl_kwargs["acquisition"] = ctrl_acq
        if ctx.observation:
            ctrl_obs = {
                k: v
                for k, v in ctx.observation.items()
                if str(k).strip().lower()
                not in (
                    "thermal_temp_c",
                    "melt_temp_c",
                    "temperature_c",
                    "temp_c",
                    "temperature",
                    "temp",
                    "assay_temp",
                )
            }
            ctrl_kwargs["observation"] = ctrl_obs
    ctrl_ctx = replace(ctx, **ctrl_kwargs)
    raw_ctrl_mhc = contrast.get("control_mhc")
    if isinstance(raw_ctrl_mhc, (list, tuple)) and raw_ctrl_mhc:
        ctrl_mhc = tuple(
            m
            if isinstance(m, MHCInput)
            else MHCInput(
                groove1=str(m["groove1"]),
                groove2=str(m["groove2"]),
                stalk1=m.get("stalk1"),
                stalk2=m.get("stalk2"),
                mhc_class=str(m.get("mhc_class") or "I"),
                species1=m.get("species1"),
                species2=m.get("species2"),
            )
            for m in raw_ctrl_mhc
        )
        return replace(
            row,
            observation_id=f"{row.observation_id}:ctrl",
            mhc=ctrl_mhc,
            context=ctrl_ctx,
        )
    return replace(row, observation_id=f"{row.observation_id}:ctrl", context=ctrl_ctx)


class AdaptiveMicrobatchController:
    """AIMD VRAM controller for exact-parity microbatching + lossless OOM retry."""

    def __init__(
        self,
        initial_cap: int,
        *,
        min_cap: int = 64,
        max_cap: int = 16384,
        step_align: int = 32,
        target_low: float = 0.78,
        target_high: float = 0.88,
        grow_factor: float = 1.5,
        shrink_factor: float = 0.85,
        probe_interval: int = 5,
        sb_skip_ckpt_budget: int = 0,
        sb_skip_ckpt_max: int = 0,
        sb_skip_ckpt_step: int = 8192,
    ) -> None:
        self.min_cap = max(32, int(min_cap))
        self.max_cap = max(self.min_cap, int(max_cap))
        self.step_align = max(1, int(step_align))
        self.target_low = float(target_low)
        self.target_high = float(target_high)
        self.grow_factor = float(grow_factor)
        self.shrink_factor = float(shrink_factor)
        self.probe_interval = max(1, int(probe_interval))
        self.micro_cap = self._align(max(self.min_cap, min(self.max_cap, int(initial_cap))))
        self.max_safe_cap = self.max_cap
        self.sb_skip_ckpt_step = max(1024, int(sb_skip_ckpt_step))
        self.sb_skip_ckpt_budget = max(0, int(sb_skip_ckpt_budget))
        self.sb_skip_ckpt_max = max(self.sb_skip_ckpt_budget, int(sb_skip_ckpt_max))
        self.max_safe_sb_skip_ckpt = self.sb_skip_ckpt_max
        self.oom_count = 0
        self.steps_since_change = 0

    def _align(self, val: int) -> int:
        a = self.step_align
        return max(self.min_cap, int(round(val / float(a))) * a)

    def _align_sb(self, val: int) -> int:
        if val <= 0:
            return 0
        a = self.sb_skip_ckpt_step
        return max(a, int(round(val / float(a))) * a)

    def on_step_ok(
        self,
        *,
        peak_vram_gb: float,
        total_vram_gb: float,
        batch_rows: int,
        micro_batches: int,
    ) -> int:
        """Update ``micro_cap`` and ``sb_skip_ckpt_budget`` from observed GPU VRAM."""
        self.steps_since_change += 1
        if total_vram_gb <= 0.0 or peak_vram_gb <= 0.0:
            return self.micro_cap
        frac = peak_vram_gb / total_vram_gb
        if frac > self.target_high:
            changed = False
            if self.sb_skip_ckpt_budget > 0:
                shrunk_sb = self._align_sb(int(self.sb_skip_ckpt_budget * 0.75))
                if shrunk_sb >= self.sb_skip_ckpt_budget:
                    shrunk_sb = max(0, self.sb_skip_ckpt_budget - self.sb_skip_ckpt_step)
                self.sb_skip_ckpt_budget = shrunk_sb
                self.max_safe_sb_skip_ckpt = min(self.max_safe_sb_skip_ckpt, shrunk_sb)
                changed = True
            elif self.micro_cap > self.min_cap:
                new_cap = self._align(int(self.micro_cap * self.shrink_factor))
                if new_cap < self.micro_cap:
                    self.micro_cap = new_cap
                    if micro_batches == 1:
                        self.max_safe_cap = min(self.max_safe_cap, new_cap)
                    changed = True
            if changed:
                self.steps_since_change = 0
            return self.micro_cap
        if frac < self.target_low and self.steps_since_change >= self.probe_interval:
            if micro_batches > 1 and self.micro_cap < min(batch_rows, self.max_safe_cap):
                padded_rows = ((max(batch_rows, self.min_cap) + 511) // 512) * 512
                ceiling = min(padded_rows, self.max_safe_cap)
                grown = self._align(int(self.micro_cap * self.grow_factor))
                if grown <= self.micro_cap:
                    grown = self._align(self.micro_cap + self.step_align)
                new_cap = min(ceiling, grown)
                if new_cap > self.micro_cap:
                    self.micro_cap = new_cap
                    self.steps_since_change = 0
            elif self.sb_skip_ckpt_budget < self.max_safe_sb_skip_ckpt:
                grown_sb = self.sb_skip_ckpt_budget + self.sb_skip_ckpt_step
                new_sb = min(self.max_safe_sb_skip_ckpt, grown_sb)
                if new_sb > self.sb_skip_ckpt_budget:
                    self.sb_skip_ckpt_budget = new_sb
                    self.steps_since_change = 0
        return self.micro_cap

    def on_oom(self, *, batch_rows: int | None = None) -> int:
        """Disable skip-ckpt first (preserving single-chunk fusion), then halve cleanly."""
        self.oom_count += 1
        prev = self.micro_cap
        if self.sb_skip_ckpt_budget > 0:
            self.max_safe_sb_skip_ckpt = min(
                self.max_safe_sb_skip_ckpt, max(0, self.sb_skip_ckpt_budget // 2)
            )
            self.sb_skip_ckpt_budget = 0
            if batch_rows is not None and prev >= int(batch_rows):
                self.steps_since_change = 0
                return self.micro_cap
        eff_prev = prev
        if batch_rows is not None and int(batch_rows) > self.min_cap and prev >= int(batch_rows):
            eff_prev = int(batch_rows)
        a = self.step_align
        half_raw = max(self.min_cap, (eff_prev + 1) // 2)
        halved = max(self.min_cap, ((half_raw + a - 1) // a) * a)
        if halved >= prev and prev > self.min_cap:
            halved = max(self.min_cap, prev - a)
        self.micro_cap = halved
        self.max_safe_cap = min(self.max_safe_cap, halved)
        self.steps_since_change = 0
        return self.micro_cap


__all__ = [
    "ASSAY_CELL_FIELDS",
    "INHIBITORY_APM_GENES",
    "QUANT_CONTRAST_KEY",
    "REPERTOIRE_EDITOR_APM_GENES",
    "UNIFIED_FAMO_FAMILIES",
    "AdaptiveMicrobatchController",
    "EMA",
    "_AFFINITY_EPS",
    "_ELUTION_EPS",
    "_MS_DETECT_EPS",
    "_PROCESSING_EPS",
    "_STABILITY_CELSIUS_EPS",
    "_STABILITY_CELSIUS_SCALE",
    "_STABILITY_EPS",
    "_SUSPECT_STABILITY_ASSAY_ID_MAX",
    "_SUSPECT_STABILITY_ASSAY_ID_MIN",
    "_SUSPECT_STABILITY_STUDY_SUBSTRS",
    "_TAP_QUANT_EPS",
    "_count_eligible_infonce_bags",
    "_count_eligible_pair_groups",
    "_dock_host_keys",
    "_in_bag_listwise_infonce_terms",
    "_make_control_observation",
    "_mhc_bag_identity",
    "_pairwise_rank_terms",
    "_parent_bag_key",
    "_qualifier_code",
    "_row_host_species",
    "_study_scope_key",
    "_weighted_sum_over",
    "apm_gene_direction",
    "assay_allele_key",
    "factor_classes",
    "is_unit_suspect_stability_row",
    "observation_target",
    "study_of",
]
