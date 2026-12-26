"""Opt-in affinity-first training controls for the common modular trainer.

Every option defaults to the historical behavior. Unset options are never written into the
resolved ``training`` dict (`control` reads through `CONTROL_DEFAULTS`), so default manifests keep
their resolved config and resume contract. See tasks/affinity-first-training-spec.md.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
from typing import Any

import torch
from torch.nn import functional as F

from ..data.assay_measurement import observation_method
from ..data.modular import Observation, endpoint_spec, observation_target
from .modular_sampling import validate_stratum_weights

CONTROL_DEFAULTS = {
    "sampling_mode": "epoch",
    "loss_normalization": "observation_mean",
    "endpoint_loss_weights": {},
    "famo_options": None,
    "schedule": [],
    "lr_schedule": None,
    "new_module_lr_scale": None,
    "grad_clip_norm": None,
    "ema_decay": None,
    "within_group_ranking_loss": None,
    "state_contrast_loss": None,
    "processing_pair_training": None,
    "apc_contrast_training": None,
    "allele_swap_training": None,
    "allele_diff_training": None,
    "synthetic_negative_training": None,
    "causal_cross_endpoint_negatives": None,
    "on_the_fly_elution_decoys": None,
    "elution_listwise_weight": 0.0,
    "elution_listwise_temp": 1.0,
    "elution_listwise_target": "presentation",
    "quant_pairwise_rank_weight": 0.0,
    "quant_pairwise_min_diff": 0.5,
    "quant_pairwise_same_assay": False,
    "tcell_ranking_weight": 0.0,
    "tcr_raw_l2_weight": 0.0,
    "tcell_track_bias_l2_weight": 0.0,
    "bio_prior_anchor_weight": 0.0,
    "tcell_tcr_drop_prob": 0.0,
    "tcell_coreceptor_swap_prob": 0.0,
    "crystal_register_loss_weight": 0.0,
    "amp_bfloat16": False,
    "gradient_checkpointing": False,
    "compile_hot_modules": False,
    "pool_cache_dir": None,
    "elution_pmhc_residual_l2_weight": 0.0,
    "ms_response_elution_l2_weight": 0.0,
    "ms_elution_delta_l2_weight": 0.0,
    "processing_bulk_decorr_weight": 0.0,
    "flank_dropout_prob": 0.0,
    "cell_batching": None,
    "selection_metric": "validation_loss",
    "selection_spearman_endpoints": [],
    "selection_min_cell_rows": 20,
}


def control(training, key):
    return training.get(key, CONTROL_DEFAULTS[key])


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_options(options, allowed, name):
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError(f"{name} must be an object with only {sorted(allowed)}")


def validate_controls(training, config, balance_by):
    """Reject malformed or contradictory options; mirrors `preflight` strictness."""
    pairs = control(training, "processing_pair_training")
    if pairs is not None:
        _check_options(
            pairs,
            {"weight", "pairs_per_class", "logit_weight", "selection_weight", "margin"},
            "processing_pair_training",
        )
        if not _number(pairs.get("weight")) or pairs["weight"] <= 0:
            raise ValueError("processing_pair_training requires positive finite weight")
        if "logit_weight" in pairs and (
            not _number(pairs["logit_weight"]) or pairs["logit_weight"] < 0
        ):
            raise ValueError("processing_pair_training logit_weight must be nonnegative finite")
        if "selection_weight" in pairs and (
            not _number(pairs["selection_weight"]) or pairs["selection_weight"] < 0
        ):
            raise ValueError("processing_pair_training selection_weight must be nonnegative finite")
        if "margin" in pairs and (not _number(pairs["margin"]) or pairs["margin"] < 0):
            raise ValueError("processing_pair_training margin must be nonnegative finite")
        if type(pairs.get("pairs_per_class")) is not int or pairs["pairs_per_class"] <= 0:
            raise ValueError("processing_pair_training requires positive integer pairs_per_class")
        if (
            config.elution_staging != "affinity_downstream"
            or control(training, "sampling_mode") != "weighted_steps"
        ):
            raise ValueError(
                "processing_pair_training requires staged presentation and weighted_steps"
            )
    if type(control(training, "amp_bfloat16")) is not bool:
        raise ValueError("amp_bfloat16 must be boolean")
    gc_opt = control(training, "gradient_checkpointing")
    if not (type(gc_opt) is bool or gc_opt == "auto"):
        raise ValueError("gradient_checkpointing must be boolean or 'auto'")
    if type(control(training, "compile_hot_modules")) is not bool:
        raise ValueError("compile_hot_modules must be boolean")
    pc_opt = control(training, "pool_cache_dir")
    if pc_opt is not None and (not isinstance(pc_opt, str) or not pc_opt.strip()):
        raise ValueError("pool_cache_dir must be a non-empty string or null")
    for reg_key in (
        "elution_pmhc_residual_l2_weight",
        "ms_response_elution_l2_weight",
        "ms_elution_delta_l2_weight",
        "processing_bulk_decorr_weight",
        "tcell_ranking_weight",
        "elution_listwise_weight",
        "quant_pairwise_rank_weight",
        "tcr_raw_l2_weight",
        "tcell_track_bias_l2_weight",
    ):
        val = control(training, reg_key)
        if not _number(val) or val < 0:
            raise ValueError(f"{reg_key} must be nonnegative finite")
    for pos_key in ("elution_listwise_temp", "quant_pairwise_min_diff"):
        pval = control(training, pos_key)
        if not _number(pval) or pval <= 0:
            raise ValueError(f"{pos_key} must be positive finite")
    if control(training, "elution_listwise_target") not in ("presentation", "ms_observation"):
        raise ValueError("elution_listwise_target must be 'presentation' or 'ms_observation'")
    if type(control(training, "quant_pairwise_same_assay")) is not bool:
        raise ValueError("quant_pairwise_same_assay must be boolean")
    swap_prob = control(training, "tcell_coreceptor_swap_prob")
    if not _number(swap_prob) or not 0 <= swap_prob <= 1:
        raise ValueError("tcell_coreceptor_swap_prob must be in [0, 1]")
    if swap_prob and not config.tcell_class_coreceptor:
        raise ValueError("coreceptor augmentation requires tcell_class_coreceptor")
    synth_neg = control(training, "synthetic_negative_training")
    if synth_neg is not None:
        _check_options(
            synth_neg,
            {"avg_fraction", "schedule", "include_tier2_ko", "include_invariance"},
            "synthetic_negative_training",
        )
        avg_f = synth_neg.get("avg_fraction")
        if not _number(avg_f) or not (0.0 < avg_f <= 1.0):
            raise ValueError("synthetic_negative_training avg_fraction must be in (0, 1]")
        sched = synth_neg.get("schedule", "cosine_decay")
        if sched not in ("cosine_decay", "constant"):
            raise ValueError(
                "synthetic_negative_training schedule must be 'cosine_decay' or 'constant'"
            )
        for flag_k in ("include_tier2_ko", "include_invariance"):
            if flag_k in synth_neg and type(synth_neg[flag_k]) is not bool:
                raise ValueError(f"synthetic_negative_training {flag_k} must be boolean")
    otf_decoys = control(training, "on_the_fly_elution_decoys")
    if otf_decoys is not None:
        _check_options(
            otf_decoys,
            {
                "proteome_parquet",
                "excluded_il_keys_path",
                "k_uniform",
                "k_same_protein",
                "class1_lengths",
                "class1_long_lengths",
                "class1_long_fraction",
                "class1_parent_length_fraction",
                "class2_lengths",
                "class2_core_lengths",
                "class2_core_fraction",
                "class2_parent_length_fraction",
                "empirical_length_range",
                "empirical_min_count",
                "unified_length_range",
                "unified_lengths",
                "unified_parent_length_fraction",
                "unified_pad_below_min",
                "hard_pool_size",
                "k_hard",
                "k_uniform_final",
                "k_hard_final",
                "curriculum_start_frac",
                "hard_negative_weight",
                "hard_score_chunk_size",
                "decoy_loss_weight",
                "decoy_weight_schedule",
                "decoy_min_weight",
                "flank_len",
                "apply_to_all_elution_positives",
                "target_sources",
            },
            "on_the_fly_elution_decoys",
        )
        if not isinstance(otf_decoys.get("proteome_parquet"), str) or not otf_decoys.get(
            "proteome_parquet"
        ):
            raise ValueError("on_the_fly_elution_decoys requires non-empty proteome_parquet path")
        ku = int(otf_decoys.get("k_uniform", 4))
        ks = int(otf_decoys.get("k_same_protein", 2))
        kh = int(otf_decoys.get("k_hard", 0))
        hp = int(otf_decoys.get("hard_pool_size", 0))
        kuf = otf_decoys.get("k_uniform_final")
        khf = otf_decoys.get("k_hard_final")
        cstart = float(otf_decoys.get("curriculum_start_frac", 0.40))
        if ku < 0 or ks < 0 or kh < 0 or hp < 0 or (ku + ks + kh) <= 0:
            raise ValueError(
                "on_the_fly_elution_decoys requires k_uniform, k_same_protein, k_hard >= 0 "
                "with positive sum"
            )
        if kuf is not None and (type(kuf) is not int or kuf < 0):
            raise ValueError("on_the_fly_elution_decoys k_uniform_final must be integer >= 0")
        if khf is not None and (type(khf) is not int or khf < 0):
            raise ValueError("on_the_fly_elution_decoys k_hard_final must be integer >= 0")
        if not _number(cstart) or not (0.0 <= cstart < 1.0):
            raise ValueError("on_the_fly_elution_decoys curriculum_start_frac must be in [0, 1)")
        max_kh = max(kh, int(khf) if khf is not None else 0)
        if max_kh > 0 and hp < max_kh:
            raise ValueError(
                "on_the_fly_elution_decoys requires hard_pool_size >= max(k_hard, k_hard_final)"
            )
        hw = float(otf_decoys.get("hard_negative_weight", 1.0))
        if not _number(hw) or hw <= 0:
            raise ValueError("on_the_fly_elution_decoys hard_negative_weight must be positive")
    for prob_key in ("flank_dropout_prob", "tcell_tcr_drop_prob"):
        pval = control(training, prob_key)
        if not _number(pval) or not (0.0 <= pval < 1.0):
            raise ValueError(f"{prob_key} must be in [0, 1)")
    bio_anchor_w = control(training, "bio_prior_anchor_weight")
    if not _number(bio_anchor_w) or bio_anchor_w < 0:
        raise ValueError("bio_prior_anchor_weight must be nonnegative finite")
    allele_swap = control(training, "allele_swap_training")
    if allele_swap is not None:
        _check_options(
            allele_swap,
            {"weight", "anchors_per_class", "negatives_per_anchor", "temperature", "max_buffer"},
            "allele_swap_training",
        )
        if not _number(allele_swap.get("weight")) or allele_swap["weight"] <= 0:
            raise ValueError("allele_swap_training requires positive finite weight")
        for int_k in ("anchors_per_class", "negatives_per_anchor", "max_buffer"):
            if int_k in allele_swap and (
                type(allele_swap[int_k]) is not int or allele_swap[int_k] <= 0
            ):
                raise ValueError(f"allele_swap_training {int_k} must be a positive integer")
        if "temperature" in allele_swap and (
            not _number(allele_swap["temperature"]) or allele_swap["temperature"] <= 0
        ):
            raise ValueError("allele_swap_training temperature must be positive finite")
    allele_diff = control(training, "allele_diff_training")
    if allele_diff is not None:
        _check_options(
            allele_diff,
            {
                "weight",
                "pairs_per_class",
                "hard_close_fraction",
                "beta",
                "min_diff_log10",
                "close_identity_threshold",
                "max_pairs_per_group",
            },
            "allele_diff_training",
        )
        if not _number(allele_diff.get("weight")) or allele_diff["weight"] <= 0:
            raise ValueError("allele_diff_training requires positive finite weight")
        for int_k in ("pairs_per_class", "max_pairs_per_group"):
            if int_k in allele_diff and (
                type(allele_diff[int_k]) is not int or allele_diff[int_k] <= 0
            ):
                raise ValueError(f"allele_diff_training {int_k} must be a positive integer")
        for pos_k in ("beta", "min_diff_log10"):
            if pos_k in allele_diff and (
                not _number(allele_diff[pos_k]) or allele_diff[pos_k] <= 0
            ):
                raise ValueError(f"allele_diff_training {pos_k} must be positive finite")
        for frac_k in ("hard_close_fraction", "close_identity_threshold"):
            if frac_k in allele_diff and (
                not _number(allele_diff[frac_k]) or not 0.0 <= allele_diff[frac_k] <= 1.0
            ):
                raise ValueError(f"allele_diff_training {frac_k} must be in [0, 1]")
    apc_contrast = control(training, "apc_contrast_training")
    if apc_contrast is not None:
        _check_options(
            apc_contrast,
            {
                "weight",
                "selectivity_per_step",
                "yield_per_step",
                "yield_weight",
                "margin",
                "quant_per_step",
                "quant_weight",
                "quant_rank_weight",
                "quant_scale",
            },
            "apc_contrast_training",
        )
        if not _number(apc_contrast.get("weight")) or apc_contrast["weight"] <= 0:
            raise ValueError("apc_contrast_training requires positive finite weight")
        sel_n = apc_contrast.get("selectivity_per_step", 4)
        yld_n = apc_contrast.get("yield_per_step", 4)
        qnt_n = apc_contrast.get("quant_per_step", 0)
        if (
            type(sel_n) is not int
            or sel_n < 0
            or type(yld_n) is not int
            or yld_n < 0
            or type(qnt_n) is not int
            or qnt_n < 0
        ):
            raise ValueError("apc_contrast_training draw counts must be nonnegative integers")
        if sel_n == 0 and yld_n == 0 and qnt_n == 0:
            raise ValueError("apc_contrast_training requires at least one active contrast draw")
        for opt_key in (
            "yield_weight",
            "margin",
            "quant_weight",
            "quant_rank_weight",
            "quant_scale",
        ):
            if opt_key in apc_contrast and (
                not _number(apc_contrast[opt_key]) or apc_contrast[opt_key] < 0
            ):
                raise ValueError(f"apc_contrast_training {opt_key} must be nonnegative finite")
        if config.elution_staging != "affinity_downstream":
            raise ValueError("apc_contrast_training requires staged presentation")
    if control(training, "loss_normalization") not in ("observation_mean", "per_endpoint", "famo"):
        raise ValueError("unsupported loss_normalization")
    famo_opts = control(training, "famo_options")
    if famo_opts is not None:
        if not isinstance(famo_opts, dict):
            raise ValueError("famo_options must be an object or null")
        _check_options(
            famo_opts,
            {"prior_weights", "lr", "gamma", "ema_beta", "min_weight", "max_weight"},
            "famo_options",
        )
    weights = control(training, "endpoint_loss_weights")
    if not isinstance(weights, dict):
        raise ValueError("endpoint_loss_weights must be an object")
    if weights and control(training, "loss_normalization") != "per_endpoint":
        raise ValueError("endpoint_loss_weights requires loss_normalization per_endpoint")
    for name, weight in weights.items():
        if name not in config.endpoints or not _number(weight) or weight <= 0:
            raise ValueError("endpoint_loss_weights need active endpoints and positive weights")

    schedule = control(training, "schedule")
    if not isinstance(schedule, list):
        raise ValueError("schedule must be a list")
    if schedule and not balance_by:
        raise ValueError("schedule requires balance_by fields")
    previous = 0
    for segment in schedule:
        _check_options(segment, {"until_step", "stratum_weights"}, "schedule segment")
        until = segment.get("until_step")
        if type(until) is not int or until <= previous or "stratum_weights" not in segment:
            raise ValueError("schedule needs increasing positive integer until_step values")
        previous = until
        if not validate_stratum_weights(balance_by, segment["stratum_weights"]):
            raise ValueError("schedule segments need explicit stratum_weights")

    lr = control(training, "lr_schedule")
    if lr is not None:
        _check_options(
            lr, {"warmup_steps", "decay", "min_lr_fraction", "decay_steps"}, "lr_schedule"
        )
        warmup, decay = lr.get("warmup_steps", 0), lr.get("decay", "none")
        fraction, span = lr.get("min_lr_fraction", 0.0), lr.get("decay_steps")
        if type(warmup) is not int or warmup < 0 or decay not in ("none", "cosine"):
            raise ValueError("lr_schedule needs integer warmup_steps >= 0 and decay none|cosine")
        if not _number(fraction) or not 0 <= fraction <= 1:
            raise ValueError("min_lr_fraction must be in [0, 1]")
        if span is not None and (type(span) is not int or span <= warmup):
            raise ValueError("decay_steps must be an integer greater than warmup_steps")
        if decay == "cosine" and span is None and training["max_steps"] is None:
            raise ValueError("cosine decay needs decay_steps or max_steps")
        if decay == "cosine" and span is None and training["max_steps"] <= warmup:
            raise ValueError("max_steps must exceed warmup_steps for cosine decay")
    lr_scale = control(training, "new_module_lr_scale")
    if lr_scale is not None and (not _number(lr_scale) or lr_scale <= 0):
        raise ValueError("new_module_lr_scale must be positive and finite or null")
    clip = control(training, "grad_clip_norm")
    if clip is not None and (not _number(clip) or clip <= 0):
        raise ValueError("grad_clip_norm must be positive and finite or null")
    decay = control(training, "ema_decay")
    if decay is not None and (not _number(decay) or not 0 < decay < 1):
        raise ValueError("ema_decay must be in (0, 1) or null")

    contrast = control(training, "state_contrast_loss")
    if contrast is not None:
        _check_options(contrast, {"weight"}, "state_contrast_loss")
        if not _number(contrast.get("weight")) or contrast["weight"] <= 0:
            raise ValueError("state contrast weight must be positive and finite")

    ranking = control(training, "within_group_ranking_loss")
    if ranking is not None:
        _check_options(
            ranking,
            {"weight", "endpoints", "grouping", "include_censored"},
            "within_group_ranking_loss",
        )
        if "include_censored" in ranking and type(ranking["include_censored"]) is not bool:
            raise ValueError("ranking include_censored must be boolean")
        if ranking.get("grouping", "study") not in ("study", "assay_allele"):
            raise ValueError("unsupported ranking grouping")
        endpoints = ranking.get("endpoints")
        if not _number(ranking.get("weight")) or ranking["weight"] <= 0:
            raise ValueError("ranking weight must be positive and finite")
        if not isinstance(endpoints, list) or not endpoints:
            raise ValueError("ranking endpoints must be a non-empty list")
        for name in endpoints:
            if name not in config.endpoints or endpoint_spec(name).binary:
                raise ValueError("ranking endpoints must be active non-binary assay endpoints")
    batching = control(training, "cell_batching")
    if batching is not None:
        _check_options(batching, {"rows_per_cell", "grouping"}, "cell_batching")
        if batching.get("grouping", "study") not in ("study", "assay_allele"):
            raise ValueError("unsupported cell batching grouping")
        if ranking and batching.get("grouping", "study") != ranking.get("grouping", "study"):
            raise ValueError("ranking and cell batching grouping must agree")
        rows = batching.get("rows_per_cell")
        if type(rows) is not int or not 2 <= rows <= training["batch_size"]:
            raise ValueError("rows_per_cell must be an integer in [2, batch_size]")

    metric = control(training, "selection_metric")
    if metric not in ("validation_loss", "within_study_spearman", "within_assay_allele_spearman"):
        raise ValueError("unsupported selection_metric")
    names, minimum = (
        control(training, "selection_spearman_endpoints"),
        control(training, "selection_min_cell_rows"),
    )
    if type(minimum) is not int or minimum < 2:
        raise ValueError("selection_min_cell_rows must be an integer >= 2")
    if metric in ("within_study_spearman", "within_assay_allele_spearman"):
        if (
            not isinstance(names, list)
            or not names
            or len(set(names)) != len(names)
            or any(name not in config.endpoints or endpoint_spec(name).binary for name in names)
        ):
            raise ValueError("selection_spearman_endpoints must name distinct affinity endpoints")
        if training["selection_endpoint"] is not None or (
            training["selection_reduction"] != "observation_mean"
        ):
            raise ValueError("selection_metric cannot be combined with other selection overrides")
    elif names:
        raise ValueError("selection_spearman_endpoints requires selection_metric")


def study_of(provenance):
    """Source-defined study identity; None when the row does not declare one."""
    raw = provenance.get("raw_record", {})
    return provenance.get("study_id") or raw.get("pmid") or raw.get("reference_iri") or None


def cell_key(row, grouping="study"):
    """(endpoint, source, assay method, study) comparison cell; None without a study."""
    if grouping == "assay_allele":
        return assay_allele_key(row)
    if grouping != "study":
        raise ValueError("unsupported comparison grouping")
    study = study_of(row.provenance)
    if study is None:
        return None
    method = observation_method(row)
    return (
        row.endpoint,
        row.source,
        method.preparation,
        method.mechanism,
        method.detector,
        str(study),
    )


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


def assay_allele_key(row):
    """A resolved single-pMHC assay cell; unknown methods/ambiguous MHCs are excluded."""
    study, method = study_of(row.provenance), observation_method(row)
    if study is None or not method.usable or len(row.mhc) != 1:
        return None
    mhc = row.mhc[0]
    mhc_class = mhc.class_override or mhc.mhc_class
    if mhc_class not in ("I", "II"):
        return None
    # Sequence identity avoids spelling/alias artifacts without conflating alleles.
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


def selection_cell(key, count):
    fields = ASSAY_CELL_FIELDS if len(key) == len(ASSAY_CELL_FIELDS) else ("endpoint", "study")
    return {**dict(zip(fields, key, strict=True)), "n": count}


def cell_blocks(order, keys, size, rng):
    """Regroup an epoch order into shuffled blocks of up to `size` same-cell rows.

    The multiset of rows (hence stratum frequencies and epoch length) is unchanged.
    Rows without a cell share one pool, so they are blocked but never form ranking pairs.
    """
    pools = defaultdict(list)
    for i in order:
        pools[keys[i]].append(i)
    blocks = [
        pool[start : start + size]
        for key in sorted(pools, key=repr)
        for pool in (pools[key],)
        for start in range(0, len(pool), size)
    ]
    rng.shuffle(blocks)
    return [i for block in blocks for i in block]


def segment_for(schedule, steps):
    """Index of the active schedule segment; len(schedule) means the top-level weights."""
    for position, segment in enumerate(schedule):
        if steps < segment["until_step"]:
            return position
    return len(schedule)


def learning_rate(base, schedule, steps, max_steps):
    """Learning rate for the update that follows `steps` completed updates."""
    if schedule is None:
        return base
    warmup = schedule.get("warmup_steps", 0)
    if steps < warmup:
        return base * (steps + 1) / (warmup + 1)
    if schedule.get("decay", "none") == "none":
        return base
    span = schedule.get("decay_steps") or max_steps
    floor = schedule.get("min_lr_fraction", 0.0)
    progress = min(1.0, (steps - warmup) / (span - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def _canonical_param_name(name: str) -> str:
    return str(name).replace("._orig_mod.", ".").removeprefix("_orig_mod.")


class EMA:
    """Exponential moving average of trainable parameters; raw weights stay authoritative.

    Keys are stored in canonical uncompiled form (stripping any ``_orig_mod.`` prefix
    added by ``torch.compile``) so ``update()`` and ``swap()`` work seamlessly across
    eager, compiled, and resumed models.
    """

    def __init__(self, model, decay, saved=None):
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

    def state(self):
        return {"updates": self.updates, "shadow": self.shadow}

    @torch.no_grad()
    def update(self, model):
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

    def swap(self, model):
        return _EMAWeights(self, model)


class _EMAWeights:
    def __init__(self, ema, model):
        self.ema, self.model = ema, model

    @torch.no_grad()
    def __enter__(self):
        parameters = {_canonical_param_name(n): p for n, p in self.model.named_parameters()}
        self.raw = {name: parameters[name].detach().clone() for name in self.ema.names}
        for name in self.ema.names:
            parameters[name].copy_(self.ema.shadow[name])

    @torch.no_grad()
    def __exit__(self, *exc):
        parameters = {_canonical_param_name(n): p for n, p in self.model.named_parameters()}
        for name in self.ema.names:
            parameters[name].copy_(self.raw[name])


def ranking_loss(rows, outputs, endpoints, *, grouping="study", include_censored=False):
    """RankNet-style pairwise logistic loss within same-cell rows of one batch.

    Returns (mean loss or None, pair count). Only training rows/labels are touched.
    When `include_censored=True`, also pairs exact/left-censored binders against
    strictly weaker right-censored non-binders within the same cell.
    """
    cells = defaultdict(list)
    for row, output in zip(rows, outputs, strict=True):
        if row.endpoint not in endpoints or row.value is None:
            continue
        if not include_censored and row.qualifier != "=":
            continue
        if row.qualifier not in ("=", "<", "<=", ">", ">="):
            continue
        key = cell_key(row, grouping)
        if key is not None:
            cells[key].append((observation_target(row), row.qualifier, output.value))
    losses = []
    for members in cells.values():
        if len(members) < 2:
            continue
        targets = torch.tensor([target for target, _, _ in members])
        scores = torch.stack([score for _, _, score in members])
        if not include_censored:
            lower = targets[:, None] < targets[None, :]
        else:
            n = len(members)
            lower = torch.zeros((n, n), dtype=torch.bool)
            for i in range(n):
                ti, qi, _ = members[i]
                for j in range(n):
                    if i == j:
                        continue
                    tj, qj, _ = members[j]
                    if qi == "=" and qj == "=" and ti < tj:
                        lower[i, j] = True
                    elif qi in ("=", "<", "<=") and qj in (">", ">="):
                        if ti < tj or (ti == tj and (qi == "<" or qj == ">")):
                            lower[i, j] = True
                    elif qi in ("<", "<=") and qj == "=" and ti < tj:
                        lower[i, j] = True
        difference = scores[:, None] - scores[None, :]
        if lower.any():
            losses.append(F.softplus(difference[lower]))
    if not losses:
        return None, 0
    losses = torch.cat(losses)
    return losses.mean(), int(losses.numel())


def tcell_ranking_loss(rows, outputs):
    """Pairwise AUROC ranking loss for binary `tcell_response` observations.

    Scores `output.components["tcell_recognition"]` when staged (track-free biological
    immunogenicity) or `output.value` otherwise, contrasting positive (`1.0`) vs negative
    (`0.0`) rows within each `(mhc_class, study)`, `(mhc_class, track_family)`, and global
    `(mhc_class,)` group (so foreign-vs-self peptides across studies supervise thymic
    central tolerance cleanly without track bias).
    """
    by_family = defaultdict(list)
    by_study = defaultdict(list)
    by_class = defaultdict(list)
    for row, output in zip(rows, outputs, strict=True):
        if row.endpoint != "tcell_response" or row.value is None:
            continue
        if row.value not in (0.0, 1.0):
            continue
        mhc_cls = (row.mhc[0].class_override or row.mhc[0].mhc_class) if row.mhc else "none"
        score = output.components.get("tcell_recognition", output.value)
        if score is None:
            continue
        fam = row.tcell_track.family if row.tcell_track is not None else "default"
        by_family[(mhc_cls, fam)].append((float(row.value), score))
        by_class[mhc_cls].append((float(row.value), score))
        study = study_of(row.provenance)
        if study is not None:
            by_study[(mhc_cls, str(study))].append((float(row.value), score))

    losses = []
    for bucket in (*by_study.values(), *by_family.values(), *by_class.values()):
        pos = [sc for y, sc in bucket if y == 1.0]
        neg = [sc for y, sc in bucket if y == 0.0]
        if not pos or not neg:
            continue
        p_t = torch.stack(pos)
        n_t = torch.stack(neg)
        diff = n_t[:, None] - p_t[None, :]
        losses.append(F.softplus(diff).reshape(-1))
    if not losses:
        return None, 0
    all_pairs = torch.cat(losses)
    return all_pairs.mean(), int(all_pairs.numel())


_QUANT_RANK_ENDPOINTS = frozenset({"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50", "half_life"})


def count_elution_listwise_bags(rows, *, min_decoys: int = 2) -> int:
    """Count valid positive+decoy InfoNCE bags purely from rows (for exact microbatch scaling)."""
    pos_ids: set[str] = set()
    neg_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.endpoint != "elution_observation" or row.value is None:
            continue
        if float(row.value) >= 0.5:
            pos_ids.add(row.observation_id)
        else:
            parent_id = row.provenance.get("parent_observation_id")
            if isinstance(parent_id, str) and parent_id:
                neg_counts[parent_id] += 1
    return sum(1 for pid in pos_ids if neg_counts.get(pid, 0) >= min_decoys)


def elution_listwise_loss(
    rows,
    outputs,
    *,
    temperature: float = 1.0,
    target: str = "presentation",
    fast_elut_aux=None,
    min_decoys: int = 2,
):
    """In-bag listwise InfoNCE ranking loss for MS elution positives vs same-parent decoys.

    Supports ``target="presentation"`` (biological ``elution_presentation`` logits) and
    ``target="ms_observation"`` (full ``output.value = Pres + ms_response + offset``, allowing
    the MS transmission gate to absorb LC-MS detectability / Cysteine dropout while keeping
    ``elution_presentation`` deconfounded for non-MS T-cell biology).
    """
    tau = max(1e-4, float(temperature))
    use_ms_obs = str(target) == "ms_observation"
    fast_pres = (
        None
        if use_ms_obs
        else (fast_elut_aux.get("elution_presentation") if fast_elut_aux is not None else None)
    )
    fast_slot = fast_elut_aux.get("row_id_to_slot") if fast_elut_aux is not None else None

    pos_scores: dict[str, torch.Tensor] = {}
    neg_groups: dict[str, list[torch.Tensor]] = defaultdict(list)

    for row, output in zip(rows, outputs, strict=True):
        if row.endpoint != "elution_observation" or row.value is None:
            continue
        score = None
        if use_ms_obs:
            score = output.value
        else:
            if fast_pres is not None and fast_slot is not None:
                slot = fast_slot.get(id(row))
                if slot is not None:
                    score = fast_pres[slot]
            if score is None:
                score = output.components.get("elution_presentation", output.value)
        if score is None:
            continue
        val = float(row.value)
        if val >= 0.5:
            pos_scores[row.observation_id] = score
        else:
            parent_id = row.provenance.get("parent_observation_id")
            if isinstance(parent_id, str) and parent_id:
                neg_groups[parent_id].append(score)

    if not pos_scores or not neg_groups:
        return None, 0

    bag_losses: list[torch.Tensor] = []
    for pid, s_pos in pos_scores.items():
        negs = neg_groups.get(pid)
        if not negs or len(negs) < min_decoys:
            continue
        logits = torch.stack([s_pos, *negs]).float() / tau
        # -log softmax(logits)[0] = logsumexp(logits) - logits[0]
        bag_losses.append(torch.logsumexp(logits, dim=0) - logits[0])
    if not bag_losses:
        return None, 0
    return torch.stack(bag_losses).mean(), len(bag_losses)


def count_quant_pairwise_pairs(
    rows,
    *,
    min_diff: float = 0.5,
    include_censored: bool = True,
    same_assay_for_affinity: bool = False,
) -> int:
    """Count valid within-allele quantitative ranking pairs purely from rows."""
    groups: dict[tuple[Any, ...], list[tuple[float, str]]] = defaultdict(list)
    for row in rows:
        if row.endpoint not in _QUANT_RANK_ENDPOINTS or row.value is None:
            continue
        if len(row.mhc) != 1:
            continue
        if row.qualifier not in ("=", "<", "<=", ">", ">="):
            continue
        if not include_censored and row.qualifier != "=":
            continue
        mhc = row.mhc[0]
        if same_assay_for_affinity and row.endpoint != "half_life":
            method = observation_method(row)
            study = study_of(row.provenance)
            key: tuple[Any, ...] = (
                row.endpoint,
                mhc.groove1,
                mhc.groove2,
                method.detector,
                method.mechanism,
                str(study) if study is not None else "",
            )
        else:
            key = (row.endpoint, mhc.groove1, mhc.groove2)
        groups[key].append((float(observation_target(row)), row.qualifier))

    md = float(min_diff)
    total = 0
    for members in groups.values():
        n = len(members)
        if n < 2:
            continue
        for i in range(n):
            ti, qi = members[i]
            if include_censored and qi not in ("=", "<", "<="):
                continue
            for j in range(n):
                if i == j:
                    continue
                tj, qj = members[j]
                if (tj - ti) < md:
                    continue
                if not include_censored:
                    total += 1
                elif qj in ("=", ">", ">=") and (
                    (qi == "=" and qj == "=")
                    or (qi in ("=", "<", "<=") and qj in (">", ">="))
                    or (qi in ("<", "<=") and qj == "=")
                ):
                    total += 1
    return total


def quant_allele_pairwise_ranking_loss(
    rows,
    outputs,
    *,
    min_diff: float = 0.5,
    margin: float = 0.15,
    beta: float = 4.0,
    include_censored: bool = True,
    same_assay_for_affinity: bool = False,
):
    """Within-(endpoint, allele-groove[, assay, study]) pairwise ranking loss.

    When ``same_assay_for_affinity=True`` (Wave 6 default), quantitative affinity endpoints
    (``ic50``, ``kd``, ``ec50``, ``kd_via_*``) are grouped by
    ``(endpoint, groove1, groove2, detector, mechanism, study)`` so radioactivity and
    fluorescence assays (which carry a ~1.0 log10 scale offset) never form noisy cross-assay
    ranking pairs, while ``half_life`` retains cross-study allele pairing (which drove +20 pp
    gains past NetMHCstabpan 1.0 in Wave 5).
    """
    groups: dict[tuple[Any, ...], list[tuple[float, str, torch.Tensor]]] = defaultdict(list)
    for row, output in zip(rows, outputs, strict=True):
        if row.endpoint not in _QUANT_RANK_ENDPOINTS or row.value is None or output.value is None:
            continue
        if len(row.mhc) != 1:
            continue
        if row.qualifier not in ("=", "<", "<=", ">", ">="):
            continue
        if not include_censored and row.qualifier != "=":
            continue
        mhc = row.mhc[0]
        if same_assay_for_affinity and row.endpoint != "half_life":
            method = observation_method(row)
            study = study_of(row.provenance)
            key: tuple[Any, ...] = (
                row.endpoint,
                mhc.groove1,
                mhc.groove2,
                method.detector,
                method.mechanism,
                str(study) if study is not None else "",
            )
        else:
            key = (row.endpoint, mhc.groove1, mhc.groove2)
        groups[key].append((float(observation_target(row)), row.qualifier, output.value))

    pair_losses: list[torch.Tensor] = []
    md = float(min_diff)
    mrg = float(margin)
    b = float(beta)
    for members in groups.values():
        n = len(members)
        if n < 2:
            continue
        preds = torch.stack([m[2] for m in members]).float()
        targets = torch.tensor([m[0] for m in members], dtype=torch.float32, device=preds.device)
        quals = [m[1] for m in members]
        if not include_censored or all(q == "=" for q in quals):
            # Pair (i, j) where target[j] - target[i] >= min_diff => want pred[j] > pred[i]
            valid = (targets[None, :] - targets[:, None]) >= md
        else:
            valid = torch.zeros((n, n), dtype=torch.bool, device=preds.device)
            for i in range(n):
                ti, qi = members[i][0], quals[i]
                if qi not in ("=", "<", "<="):
                    continue
                for j in range(n):
                    if i == j:
                        continue
                    tj, qj = members[j][0], quals[j]
                    if qj not in ("=", ">", ">="):
                        continue
                    if qi == "=" and qj == "=" and (tj - ti) >= md:
                        valid[i, j] = True
                    elif (qi in ("=", "<", "<=") and qj in (">", ">=")) and (tj - ti) >= md:
                        valid[i, j] = True
                    elif (qi in ("<", "<=") and qj == "=") and (tj - ti) >= md:
                        valid[i, j] = True
        if valid.any():
            pred_diff = preds[None, :] - preds[:, None]
            pair_losses.append(F.softplus(mrg - pred_diff[valid], beta=b))
    if not pair_losses:
        return None, 0
    all_p = torch.cat(pair_losses)
    return all_p.mean(), int(all_p.numel())


def spearman_cells(records, endpoints, minimum):
    """Within-study validation Spearman cells from evaluation records (exact rows only).

    Cells are (endpoint, study). Studies with fewer than `minimum` exact rows are listed as
    skipped; constant predictions have no ranking information and score 0.
    """
    from .modular_evaluation import _correlation, _ranks  # evaluation imports training.modular

    grouped = defaultdict(list)
    for record in records:
        if (
            record["endpoint"] in endpoints
            and "identity_task" not in record
            and record["qualifier"] == "="
        ):
            study = study_of(record["observation"].get("provenance", {}))
            if study is not None:
                grouped[(record["endpoint"], str(study))].append(record)
    used, skipped = [], []
    for (endpoint, study), rows in sorted(grouped.items()):
        cell = {"endpoint": endpoint, "study": study, "n": len(rows)}
        if len(rows) < minimum:
            skipped.append(cell)
            continue
        correlation = _correlation(
            _ranks([row["target"] for row in rows]), _ranks([row["prediction"] for row in rows])
        )
        used.append({**cell, "spearman": 0.0 if correlation is None else correlation})
    return used, skipped


def spearman_score(records, endpoints, minimum):
    """Lower is better: negative mean within-study Spearman, with the cells that entered."""
    used, skipped = spearman_cells(records, endpoints, minimum)
    if not used:
        raise ValueError("no validation cell meets selection_min_cell_rows")
    score = -sum(cell["spearman"] for cell in used) / len(used)
    return score, {"metric": "within_study_spearman", "cells": used, "skipped": skipped}


def assay_allele_spearman_score(records, endpoints, minimum, required_classes):
    """Equal-class/endpoint/allele mean of within-assay-study peptide correlations.

    Historical within-study scoring is unchanged. This prospective mode cannot
    gain ranking credit merely from offsets between assays, classes or alleles.
    Constant targets are not evaluable; constant predictions on varying targets
    score zero. Every requested class/endpoint must have an evaluable cell.
    """
    from .modular_evaluation import _correlation, _ranks

    grouped, excluded = defaultdict(list), 0
    for record in records:
        if record["endpoint"] not in endpoints or record["qualifier"] != "=":
            continue
        key = assay_allele_key(Observation.from_dict(record["observation"]))
        if key is None:
            excluded += 1
        else:
            grouped[key].append(record)
    used, skipped = [], []
    alleles = defaultdict(list)
    for key, rows in sorted(grouped.items()):
        cell = selection_cell(key, len(rows))
        targets = [row["target"] for row in rows]
        if len(rows) < minimum or len(set(targets)) < 2:
            skipped.append(
                {**cell, "reason": "too_small" if len(rows) < minimum else "constant_target"}
            )
            continue
        rho = _correlation(_ranks(targets), _ranks([row["prediction"] for row in rows]))
        rho = 0.0 if rho is None else rho
        used.append({**cell, "spearman": rho})
        alleles[(key[1], key[0], key[-1])].append(rho)
    by_endpoint = defaultdict(list)
    for (mhc_class, endpoint, _), values in alleles.items():
        by_endpoint[(mhc_class, endpoint)].append(sum(values) / len(values))
    required = {(cls, endpoint) for cls in required_classes for endpoint in endpoints}
    if required - by_endpoint.keys():
        raise ValueError(
            f"no evaluable assay/allele validation cell for {sorted(required - by_endpoint.keys())}"
        )
    by_class = {
        cls: sum(sum(by_endpoint[(cls, ep)]) / len(by_endpoint[(cls, ep)]) for ep in endpoints)
        / len(endpoints)
        for cls in required_classes
    }
    return -sum(by_class.values()) / len(by_class), {
        "metric": "within_assay_allele_spearman",
        "by_class": by_class,
        "cells": used,
        "skipped": skipped,
        "unresolved_rows": excluded,
    }


def state_contrast_loss(model, rows):
    """Paired counterfactual supervision of the APM state term.

    Rows carry ``provenance['contrast_state']`` ({"interventions": {GENE: "absent"|"present"},
    "cytokines": {name: "present"}}) and ``provenance['contrast_label']`` (1 = observed in the
    perturbed arm, 0 = observed in its same-study control). For each such positive peptide the
    loss is BCE(s(x | contrast state) - s(x | null state), label): the state-induced logit shift
    must separate perturbed-arm peptides from control peptides, which the pair-ranking objective
    cannot see.
    Returns (loss or None, n_rows).
    """
    from dataclasses import replace

    import torch
    from torch.nn import functional as F

    from ..data.modular import ContextAssertion, Exposure

    chosen = [
        row
        for row in rows
        if row.endpoint == "elution_observation"
        and row.value == 1.0
        and "contrast_state" in row.provenance
    ]
    if not chosen or not getattr(model.config, "state_bottleneck", 0):
        return None, 0
    with_state, null, labels = [], [], []
    for row in chosen:
        spec = row.provenance["contrast_state"]
        interventions = {g: ContextAssertion(v) for g, v in spec.get("interventions", {}).items()}
        cytokines = {k: Exposure(v) for k, v in spec.get("cytokines", {}).items()}
        with_state.append(
            replace(
                row,
                context=replace(row.context, interventions=interventions, cytokines=cytokines),
            )
        )
        null.append(replace(row, context=replace(row.context, interventions={}, cytokines={})))
        labels.append(float(row.provenance["contrast_label"]))
    shift = torch.stack(
        [a.value - b.value for a, b in zip(model(with_state), model(null), strict=True)]
    )
    target = torch.tensor(labels, dtype=shift.dtype, device=shift.device)
    return F.binary_cross_entropy_with_logits(shift, target), len(chosen)
