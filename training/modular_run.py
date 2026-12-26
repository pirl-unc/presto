"""Manifest-driven implementation behind the existing unified training command."""

from __future__ import annotations

from collections import Counter, defaultdict
from .cuda_prefetch import CudaBatchPrefetcher, prepared_batch_context
import contextlib
from dataclasses import asdict, replace as _dc_replace
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import torch

from ..data.modular import (
    endpoint_spec,
    is_endpoint,
    TargetScaleFitter,
    identity_head,
    supervised_targets,
)
from ..data.modular_quantitative import quantity_domain
from ..data.modular_context import resolve_cell_context
from ..data.modular_sources import ObservationIndex, file_sha256
from ..data.tcell_assay import TCellTrack
from ..models.modular import ModularConfig, ModularPresto
from ..models.modular_support import feature_report, parameter_report
from ..models.modular_dependencies import freeze_dependencies, frozen_output
from .modular import (
    identity_targets,
    initialize_from_checkpoint,
    load_checkpoint,
    save_checkpoint,
    train_step,
)
from .modular_controls import (
    assay_allele_key,
    assay_allele_spearman_score,
    CONTROL_DEFAULTS,
    EMA,
    cell_blocks,
    cell_key,
    control,
    learning_rate,
    segment_for,
    spearman_score,
    selection_cell,
    study_of,
    validate_controls,
)
from .modular_evaluation import evaluate
from .modular_resume import (
    SOURCE_FILES,
    atomic_bytes,
    atomic_json,
    cached_evaluation,
    check_contract,
    complete_run,
    completed_result,
    digest,
    execution_contract,
    host_drift,
    host_profile,
    optimizer_names,
    restore_rng,
    run_lock,
    save_resume,
)

from .modular_sampling import (
    epoch_order,
    index_stratum,
    validate_balance_by,
    validate_stratum_weights,
    weighted_quotas,
    weighted_step_order,
)


DEFAULT_TRAINING: dict[str, Any] = {
    "balance_by": [],
    "stratum_weights": [],
    "seed": 42,
    "batch_size": 64,
    "max_epochs": 100,
    "max_steps": None,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "identity_weight": 0.1,
    "patience": 15,
    "min_epochs": 10,
    "identity_batch_size": 64,
    "test_policy": "evaluate_selected_once",
    "no_test_reason": None,
    "coverage_policy": "required",
    "coverage_exception_reason": None,
    "checkpoint_every_steps": 100,
    "validation_every_steps": None,
    "selection_endpoint": None,
    "selection_reduction": "observation_mean",
    "train_evaluation_max_rows": None,
}

OPTIONAL_TRAINING_KEYS = {"selection_tcell_tracks", "context_support_policy"}


def _json(path, value):
    atomic_json(path, value)


def _jsonl(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def initialized_model(config, index, *, device="cpu"):
    model = ModularPresto(config).to(device)
    inherited = None
    reference = index.manifest.get("pretrained")
    if reference:
        if set(reference) - {
            "path",
            "sha256",
            "allow_task_removal",
            "allow_apc_expansion",
            "allow_apc_vocab_expansion",
            "allow_pathway_expansion",
            "allow_junction_expansion",
            "allow_shared_processing_expansion",
            "allow_interaction_expansion",
            "allow_tcell_staging_expansion",
            "freeze",
        }:
            raise ValueError("unknown pretrained transfer option")
        if type(reference.get("allow_task_removal", False)) is not bool:
            raise ValueError("allow_task_removal must be boolean")
        if type(reference.get("allow_apc_expansion", False)) is not bool:
            raise ValueError("allow_apc_expansion must be boolean")
        if type(reference.get("allow_apc_vocab_expansion", False)) is not bool:
            raise ValueError("allow_apc_vocab_expansion must be boolean")
        if type(reference.get("allow_pathway_expansion", False)) is not bool:
            raise ValueError("allow_pathway_expansion must be boolean")
        if type(reference.get("allow_junction_expansion", False)) is not bool:
            raise ValueError("allow_junction_expansion must be boolean")
        if type(reference.get("allow_shared_processing_expansion", False)) is not bool:
            raise ValueError("allow_shared_processing_expansion must be boolean")
        if type(reference.get("allow_interaction_expansion", False)) is not bool:
            raise ValueError("allow_interaction_expansion must be boolean")
        if type(reference.get("allow_tcell_staging_expansion", False)) is not bool:
            raise ValueError("allow_tcell_staging_expansion must be boolean")
        targets = reference.get("freeze", [])
        if not isinstance(targets, list) or any(not isinstance(value, str) for value in targets):
            raise ValueError("pretrained freeze must be a list of dependency targets")
        path = (index.manifest_path.parent / reference["path"]).resolve()
        if file_sha256(path) != reference["sha256"]:
            raise ValueError("pretrained checkpoint hash mismatch")
        inherited = initialize_from_checkpoint(
            model,
            path,
            allow_task_removal=reference.get("allow_task_removal", False),
            allow_apc_expansion=reference.get("allow_apc_expansion", False),
            allow_apc_vocab_expansion=reference.get("allow_apc_vocab_expansion", False),
            allow_pathway_expansion=reference.get("allow_pathway_expansion", False),
            allow_junction_expansion=reference.get("allow_junction_expansion", False),
            allow_shared_processing_expansion=reference.get(
                "allow_shared_processing_expansion", False
            ),
            allow_interaction_expansion=reference.get("allow_interaction_expansion", False),
            allow_tcell_staging_expansion=reference.get("allow_tcell_staging_expansion", False),
        )
        freeze_dependencies(model, targets)
    return model, inherited


def check_training_strata(index, training, indices):
    """Every sampling regime (base weights and each schedule segment) must be realizable."""
    regimes = [training["stratum_weights"]] + [
        segment["stratum_weights"] for segment in control(training, "schedule")
    ]
    sizes = None
    for declared in regimes:
        weights = validate_stratum_weights(training["balance_by"], declared)
        if weights is None:
            continue
        if sizes is None:
            if hasattr(index, "verify_files"):
                index.verify_files()
            sizes = Counter(
                index_stratum(index, i, training["balance_by"], verified=True) for i in indices
            )
        validate_stratum_weights(training["balance_by"], declared, sizes)
        weighted_quotas(sizes, weights)


def preflight(index: ObservationIndex):
    config = ModularConfig.from_dict(index.manifest["model"])
    supplied = index.manifest.get("training", {})
    if set(supplied) - DEFAULT_TRAINING.keys() - CONTROL_DEFAULTS.keys() - OPTIONAL_TRAINING_KEYS:
        raise ValueError("unknown modular training option")
    training: dict[str, Any] = {**DEFAULT_TRAINING, **supplied}
    if training.get("context_support_policy", "contrasted") not in {"contrasted", "predictive"}:
        raise ValueError("context_support_policy must be contrasted or predictive")
    # Context associations can be learned without an isolated intervention contrast.
    # Missing/unknown inputs are never converted to controls; untrained feature
    # values remain protected by the standard checkpoint input-support checks.
    require_contrasts = training.get("context_support_policy", "contrasted") == "contrasted"
    validate_balance_by(training["balance_by"])
    validate_stratum_weights(training["balance_by"], training["stratum_weights"])
    for key in (
        "batch_size",
        "max_epochs",
        "patience",
        "min_epochs",
        "identity_batch_size",
        "checkpoint_every_steps",
    ):
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    interval = training["validation_every_steps"]
    if interval is not None and (type(interval) is not int or interval <= 0):
        raise ValueError("validation_every_steps must be a positive integer or null")
    if training["max_steps"] is not None and (
        type(training["max_steps"]) is not int or training["max_steps"] <= 0
    ):
        raise ValueError("max_steps must be a positive integer")
    limit = training["train_evaluation_max_rows"]
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("train_evaluation_max_rows must be a positive integer or null")
    if control(training, "sampling_mode") not in {"epoch", "weighted_steps"}:
        raise ValueError("unsupported sampling_mode")
    if control(training, "sampling_mode") == "weighted_steps" and (
        training["max_steps"] is None
        or not training["stratum_weights"]
        or control(training, "schedule")
    ):
        raise ValueError("weighted_steps requires max_steps, explicit weights and no schedule")
    if training["selection_reduction"] not in (
        "observation_mean",
        "endpoint_mean",
        "study_mean",
        "class_study_mean",
        "tcell_track_study_mean",
    ):
        raise ValueError("unsupported selection_reduction")
    if (
        training["selection_reduction"] == "class_study_mean"
        and training["selection_endpoint"] is None
    ):
        raise ValueError("class_study_mean requires an explicit selection_endpoint")
    if (
        training["selection_endpoint"] is not None
        and training["selection_reduction"] == "endpoint_mean"
    ):
        raise ValueError(
            "selection_endpoint and selection_reduction cannot both override selection"
        )
    selected_tcell_tracks = training.get("selection_tcell_tracks", [])
    configured_tcell_tracks = {track.key for track in config.tcell_tracks}
    if training["selection_reduction"] == "tcell_track_study_mean":
        if (
            training["selection_endpoint"] != "tcell_response"
            or not isinstance(selected_tcell_tracks, list)
            or not selected_tcell_tracks
            or len(selected_tcell_tracks) != len(set(selected_tcell_tracks))
            or any(
                not isinstance(track, str) or track not in configured_tcell_tracks
                for track in selected_tcell_tracks
            )
        ):
            raise ValueError(
                "tcell_track_study_mean requires tcell_response selection and distinct "
                "configured selection_tcell_tracks"
            )
    elif selected_tcell_tracks:
        raise ValueError("selection_tcell_tracks requires tcell_track_study_mean selection")
    if (
        not all(
            math.isfinite(training[key])
            for key in ("learning_rate", "weight_decay", "identity_weight")
        )
        or training["learning_rate"] <= 0
        or training["weight_decay"] < 0
        or training["identity_weight"] < 0
    ):
        raise ValueError("invalid optimizer or identity replay weights")
    validate_controls(training, config, training["balance_by"])
    # Freezing removes rows from the trained strata, and the frozen set needs the
    # built model; `_fit_index` repeats this check on the rows it actually trains.
    if training["balance_by"] and not (index.manifest.get("pretrained") or {}).get("freeze"):
        check_training_strata(
            index,
            training,
            index.partitions.get("train:assay", []) or index.partitions.get("train:identity", []),
        )
    if training["test_policy"] not in ("evaluate_selected_once", "no_test_training_diagnostic"):
        raise ValueError("explicit supported test-use policy required")
    if training["coverage_policy"] not in ("required", "diagnostic"):
        raise ValueError("unsupported coverage gate policy")
    if training["coverage_policy"] == "diagnostic" and (
        training["test_policy"] != "no_test_training_diagnostic"
        or not training["coverage_exception_reason"]
    ):
        raise ValueError("coverage exception requires a justified, declared no-test diagnostic")
    if training["test_policy"] == "no_test_training_diagnostic":
        if not training["no_test_reason"] or any(
            key.startswith("test:") for key in index.partitions
        ):
            raise ValueError("no-test diagnostic requires a reason and no test split")
    else:
        if not any(key.startswith("validation:") for key in index.partitions) or not any(
            key.startswith("test:") for key in index.partitions
        ):
            raise ValueError(
                "selected-checkpoint evaluation requires validation and test partitions"
            )
    validator, inherited = initialized_model(config, index)
    primary = training["selection_endpoint"]
    if primary is not None:
        if not isinstance(primary, str) or primary not in config.endpoints:
            raise ValueError("selection_endpoint must name an active assay endpoint or be null")
        if frozen_output(validator, primary):
            raise ValueError("selection_endpoint cannot name a frozen outcome")
    inherited_scales = inherited["scales"] if inherited else {}
    scale_fitter = TargetScaleFitter()
    trainable_targets = {
        target
        for target in (*config.endpoints, *config.identity_tasks)
        if not frozen_output(validator, target)
    }
    validation_primary = validation_trainable = validation_assay = False
    selection_classes = set()
    strict_spearman = control(training, "selection_metric") == "within_assay_allele_spearman"
    spearman_enabled = (
        strict_spearman or control(training, "selection_metric") == "within_study_spearman"
    )
    spearman_rows = defaultdict(int)
    spearman_targets = defaultdict(set)
    counts, label_values, feature_states = Counter(), defaultdict(set), defaultdict(set)
    component_activities = defaultdict(set)
    source_label_values = defaultdict(set)
    observed_features = {"acquisition": set(), "observation": set(), "preparation": set()}
    preparation_values = defaultdict(set)
    cell_types, cytokine_states, cytokine_numeric = set(), defaultdict(set), defaultdict(set)
    assertion_states = {"pathway": defaultdict(set), "intervention": defaultdict(set)}
    ordinal_levels = defaultdict(set)
    assay_classes = set()
    # Label and capability inspection is sequence-only; no training or random model scores.
    assay_track_counts = Counter()
    tcell_track_counts = Counter()
    tcell_intensity_levels = defaultdict(set)
    # Fast strided preflight for giant binary training shards in diagnostic mode:
    # ALWAYS inspect 100% of quantitative endpoints (for exact TargetScaleFitter),
    # 100% of validation/test/identity rows, and up to 16,384 evenly-strided rows
    # per large binary training (source, endpoint) shard.
    fast_binary_preflight = training["coverage_policy"] == "diagnostic" and len(index) > 50_000
    if fast_binary_preflight:
        if hasattr(index, "verify_files"):
            index.verify_files()
        _meta_fn = (
            index.metadata_unchecked if hasattr(index, "metadata_unchecked") else index.metadata
        )
        by_bin_bucket: dict[tuple[str, str], list[int]] = defaultdict(list)
        scan_indices: list[int] = []
        for idx_i in range(len(index)):
            meta = _meta_fn(idx_i)
            if meta.split == "train" and meta.endpoint in (
                "elution_observation",
                "elution_processing_observation",
                "untyped_mhc_ms_observation",
                "qualitative_binding",
            ):
                by_bin_bucket[(meta.source, meta.endpoint)].append(idx_i)
            else:
                scan_indices.append(idx_i)
        max_per_bin = 16384
        for idxs in by_bin_bucket.values():
            if len(idxs) <= max_per_bin:
                scan_indices.extend(idxs)
            else:
                step = len(idxs) / max_per_bin
                scan_indices.extend(idxs[int(k * step)] for k in range(max_per_bin))
        scan_indices.sort()
        row_iter = (index[idx_i] for idx_i in scan_indices)
    else:
        row_iter = iter(index)
    for row in row_iter:
        if "processing_pair_positive_id" in row.provenance:
            if row.split != "train" or control(training, "processing_pair_training") is None:
                raise ValueError(
                    "auxiliary processing backgrounds require explicit TRAIN pair control"
                )
            # These are auxiliary contrasts, not additional ordinary supervised rows.
            continue
        if "apc_quantitative_contrast" in row.provenance:
            if row.split != "train" or control(training, "apc_contrast_training") is None:
                raise ValueError(
                    "auxiliary quantitative APC contrasts require TRAIN apc_contrast_training"
                )
            qmeta = row.provenance["apc_quantitative_contrast"]
            for k, v in row.context.interventions.items():
                if k in config.interventions:
                    assertion_states["intervention"][k].add(v.state)
            for k, state in (qmeta.get("control_interventions") or {}).items():
                if k in config.interventions:
                    assertion_states["intervention"][k].add(state)
            for k, v in row.context.cytokines.items():
                if k in config.cytokines:
                    cytokine_states[k].add(v.state)
            for k, state in (qmeta.get("control_cytokines") or {}).items():
                if k in config.cytokines:
                    cytokine_states[k].add(state)
            continue
        if row.endpoint not in inherited_scales:
            scale_fitter.add(row)
        if row.split == "validation":
            validation_primary |= row.endpoint == primary
            if training["selection_reduction"] == "class_study_mean" and row.endpoint == primary:
                classes = {mhc.class_override or mhc.mhc_class for mhc in row.mhc}
                if len(classes) != 1 or not classes <= {"I", "II"}:
                    raise ValueError("class_study_mean requires one observed MHC class per outcome")
                if not study_of(row.provenance):
                    raise ValueError("class_study_mean requires explicit study provenance")
                selection_classes.update(classes)
            validation_trainable |= bool(supervised_targets(row) & trainable_targets)
            validation_assay |= (
                row.endpoint in config.endpoints
                and row.endpoint in trainable_targets
                and (primary is None or row.endpoint == primary)
            )
            if (
                spearman_enabled
                and row.endpoint in control(training, "selection_spearman_endpoints")
                and row.qualifier == "="
                and row.value is not None
                and study_of(row.provenance) is not None
            ):
                key = (
                    assay_allele_key(row)
                    if strict_spearman
                    else (row.endpoint, str(study_of(row.provenance)))
                )
                if key is not None:
                    spearman_rows[key] += 1
                    spearman_targets[key].add(row.value)
        if row.endpoint == "identity":
            targets = identity_targets(row, validator)
            for name in targets:
                if row.split == "train":
                    counts[identity_head(name)] += 1
                    label_values[identity_head(name)].add(row.identity_labels[name])
                    if name.startswith("peptide_source:"):
                        source_label_values[name.split(":", 1)[1]].add(row.identity_labels[name])
        else:
            if row.endpoint not in config.endpoints:
                raise ValueError(f"admitted row targets an unallocated endpoint: {row.endpoint}")
            selected_track = validator.assay_selection(row)
            if selected_track is not None and row.split == "train" and row.value is not None:
                assay_track_counts[selected_track.key] += 1
            selected_tcell_track = validator.tcell_selection(row)
            if selected_tcell_track is not None and row.split == "train" and row.value is not None:
                tcell_track_counts[selected_tcell_track.key] += 1
                if row.tcell_intensity is not None:
                    tcell_intensity_levels[selected_tcell_track.key].add(row.tcell_intensity)
            spec = endpoint_spec(row.endpoint)
            route = spec.route
            if spec.quantitative:
                domain = quantity_domain(row.endpoint)
                assert domain is not None
                if row.quantity_contract != config.quantity_domains[domain]:
                    raise ValueError("quantity measurement contract differs from configured domain")
            if route in ("cellular", "tcr_cellular"):
                cell = resolve_cell_context(
                    row.context,
                    config.cell_types,
                    config.cytokines,
                    config.cytokine_dose_units,
                    config.cytokine_duration_features,
                    processing_pathways=config.processing_pathways,
                    interventions=config.interventions,
                    ordinal_scales=config.ordinal_scales,
                    shared_gene_perturbations=config.elution_shared_processing,
                )
                if row.split == "train":
                    for name, value in cell.ordinal_values.items():
                        ordinal_levels[name].add(value.level or "unknown")
                    for family, assertions in (
                        ("pathway", cell.processing_pathways),
                        ("intervention", cell.interventions),
                    ):
                        for name, assertion in assertions.items():
                            assertion_states[family][name].add(assertion.state)
                    if cell.cell_type.value is not None:
                        cell_types.add(cell.cell_type.value)
                    for name, exposure in cell.cytokines.items():
                        cytokine_states[name].add(exposure.state)
                        if exposure.dose is not None:
                            cytokine_numeric[f"{name}:dose"].add(exposure.dose)
                        if exposure.duration_hours is not None:
                            cytokine_numeric[f"{name}:duration_hours"].add(exposure.duration_hours)
            if "ms_response" in spec.parts:
                validator._covariates(
                    config.acquisition_features,
                    row.context.acquisition,
                    row.context.acquisition_units,
                    config.acquisition_units,
                )
                if row.split == "train":
                    observed_features["acquisition"].update(row.context.acquisition)
            if spec.observation_covariates:
                validator._covariates(
                    config.observation_features,
                    row.context.observation,
                    row.context.observation_units,
                    config.observation_units,
                )
                if row.split == "train":
                    observed_features["observation"].update(row.context.observation)
            if route in ("bulk", "digest"):
                if row.context.enzyme is not None and row.context.enzyme not in config.enzymes:
                    raise ValueError("enzyme outside checkpoint vocabulary")
                validator._covariates(
                    config.preparation_features,
                    row.context.preparation,
                    row.context.preparation_units,
                    config.preparation_units,
                )
                if row.split == "train":
                    observed_features["preparation"].update(row.context.preparation)
                    for name, value in row.context.preparation.items():
                        preparation_values[name].add(value)
            for mhc in row.mhc:
                known = mhc.class_override or mhc.mhc_class
                if known is None and "mhc_class" not in config.identity_tasks:
                    raise ValueError("inferred class requires an allocated identity task")
                if known is not None and known not in config.mhc_classes:
                    raise ValueError("row MHC class outside configured branches")
                if known != "I" and len(row.peptide) < 9:
                    raise ValueError("class-II/uncertain class requires complete 9-residue cores")
                if row.split == "train":
                    assay_classes.update((known,) if known else config.mhc_classes)
            if row.split == "train":
                counts[row.endpoint] += 1
                if endpoint_spec(row.endpoint).route in ("cellular", "tcr_cellular"):
                    for name in config.components:
                        component = row.context.component_overrides.get(
                            name
                        ) or row.context.components.get(name)
                        feature_states[name].add(component.state if component else "unknown")
                        if (
                            component is not None
                            and component.activity is not None
                            and math.isfinite(component.activity)
                        ):
                            component_activities[name].add(round(float(component.activity), 6))
    if spearman_enabled:
        for name in control(training, "selection_spearman_endpoints"):
            if frozen_output(validator, name):
                raise ValueError("selection_spearman_endpoints cannot name a frozen outcome")
        minimum = control(training, "selection_min_cell_rows")
        if not any(count >= minimum for count in spearman_rows.values()):
            raise ValueError("no validation study cell meets selection_min_cell_rows")
        if strict_spearman:
            covered = {
                (key[1], key[0])
                for key, count in spearman_rows.items()
                if count >= minimum and len(spearman_targets[key]) > 1
            }
            required = {
                (cls, ep)
                for cls in config.mhc_classes
                for ep in control(training, "selection_spearman_endpoints")
            }
            if required - covered:
                raise ValueError(
                    f"no evaluable assay/allele validation cell for {sorted(required - covered)}"
                )
    if primary is not None and not validation_primary:
        raise ValueError("selection_endpoint has no validation outcomes")
    if training["selection_reduction"] == "class_study_mean" and selection_classes != set(
        config.mhc_classes
    ):
        raise ValueError("class_study_mean requires every configured MHC class")
    if training["selection_reduction"] == "study_mean" and not validation_assay:
        raise ValueError("study_mean selection requires trainable assay validation outcomes")
    scales = {
        **inherited_scales,
        **scale_fitter.finish(allow_degenerate=training["coverage_policy"] == "diagnostic"),
    }
    for track in config.assay_tracks:
        if not assay_track_counts[track.key] and not frozen_output(validator, track.endpoint):
            raise ValueError(f"declared assay track has no training observations: {track.key}")
    for track in config.tcell_tracks:
        if not tcell_track_counts[track.key] and not frozen_output(validator, "tcell_response"):
            raise ValueError(f"declared T-cell track has no training observations: {track.key}")
        if (
            config.tcell_ordinal_loss_weight > 0
            and len(tcell_intensity_levels[track.key]) < 2
            and not frozen_output(validator, "tcell_response")
        ):
            raise ValueError(f"T-cell track needs two conditional intensity levels: {track.key}")
    for endpoint in config.endpoints:
        if not counts[endpoint] and not frozen_output(validator, endpoint):
            raise ValueError(f"allocated endpoint has no training labels: {endpoint}")
    for task in config.identity_tasks:
        if counts[task] == 0 and not frozen_output(validator, task):
            raise ValueError(f"identity task has no labels or inherited weights: {task}")
        if counts[task] and len(label_values[task]) < 2 and not frozen_output(validator, task):
            raise ValueError(f"identity task needs varied training labels: {task}")
    if "peptide_source" in config.identity_tasks and not frozen_output(validator, "peptide_source"):
        for category in config.source_categories:
            if source_label_values[category] != {"present", "absent"}:
                raise ValueError(
                    "peptide source category needs positive and negative reference labels: "
                    f"{category}"
                )
    if any(not frozen_output(validator, name) for name in config.endpoints) and any(
        not frozen_output(validator, task) for task in config.identity_tasks
    ):
        if not index.partitions.get("train:identity") or training["identity_weight"] <= 0:
            raise ValueError("fine-tuning the shared encoder requires explicit identity replay")
    context_frozen = all(
        name in validator.frozen_parameters
        for name in (
            "context_fusion.0.weight",
            "elution_processing.0.weight",
            "apm_state.encoder.weight",
        )
        if name in validator.feature_layout
    ) and any(
        name in validator.feature_layout
        for name in (
            "context_fusion.0.weight",
            "elution_processing.0.weight",
            "apm_state.encoder.weight",
        )
    )
    for name, states in feature_states.items():
        has_activity_contrast = (
            name in config.component_activity_units and len(component_activities[name]) >= 2
        )
        if (
            len(states - {"unknown", "reference"}) < 2
            and not has_activity_contrast
            and not context_frozen
        ):
            raise ValueError(f"component effect lacks contrasted training states: {name}")
    missing_cells = set(config.cell_types) - cell_types
    if missing_cells and not context_frozen and not fast_binary_preflight:
        raise ValueError(f"cell types have no observed training labels: {sorted(missing_cells)}")
    for name, scale in config.ordinal_scales.items():
        missing = set(scale.levels) - ordinal_levels[name]
        if missing and not context_frozen:
            raise ValueError(f"ordinal levels lack training support: {name}: {sorted(missing)}")
    for name in config.cytokines:
        required = {"present", "absent"} if require_contrasts else set()
        if (
            (not required <= cytokine_states[name] or not cytokine_states[name] - {"unknown"})
            and not context_frozen
            and not fast_binary_preflight
        ):
            raise ValueError(f"cytokine effect lacks present/absent training contrast: {name}")
    for family, configured in (
        ("pathway", config.processing_pathways),
        ("intervention", config.interventions),
    ):
        for name in configured:
            required = {"present", "absent"} if require_contrasts else set()
            if (
                (
                    not required <= assertion_states[family][name]
                    or not assertion_states[family][name] - {"unknown"}
                )
                and not context_frozen
                and not fast_binary_preflight
            ):
                raise ValueError(f"{family} lacks present/absent training contrast: {name}")
    for suffix, names in (
        ("dose", config.cytokine_dose_units),
        ("duration_hours", config.cytokine_duration_features),
    ):
        for name in names:
            if len(cytokine_numeric[f"{name}:{suffix}"]) < 2 and not context_frozen:
                raise ValueError(
                    f"cytokine numeric feature lacks varied training values: {name}:{suffix}"
                )
    for family, configured in (
        ("acquisition", config.acquisition_features),
        ("observation", config.observation_features),
        ("preparation", config.preparation_features),
    ):
        dependencies = {
            "acquisition": ["ms_fusion.0.weight"],
            "preparation": ["digest_fusion.0.weight"],
            "observation": [
                name for name in validator.feature_layout if name.startswith("offsets.")
            ],
        }
        missing = set(configured) - observed_features[family]
        if all(name in validator.frozen_parameters for name in dependencies[family]):
            missing = set()
        if missing:
            raise ValueError(
                f"{family} features have no observed training values: {sorted(missing)}"
            )
    for name in config.preparation_features:
        if (
            len(preparation_values[name]) < 2
            and "digest_fusion.0.weight" not in validator.frozen_parameters
        ):
            raise ValueError(f"preparation feature lacks varied training values: {name}")
    pruning = []
    if (
        validator.has_pmhc
        and "pmhc_fusion.0.weight" not in validator.frozen_parameters
        and training["coverage_policy"] != "diagnostic"
    ):
        if set(config.mhc_classes) - assay_classes:
            raise ValueError("declared MHC branch has no admitted assay training support")
    if training["test_policy"] == "evaluate_selected_once" and not validation_trainable:
        raise ValueError("validation has no outcomes for a trainable task")
    return (
        config,
        training,
        scales,
        {
            "census": dict(index.census),
            "training_labels": dict(counts),
            "component_states": {key: sorted(value) for key, value in feature_states.items()},
            "manifest_sha256": index.manifest_sha256,
            "module_pruning": pruning,
            "source_label_values": {
                key: sorted(value) for key, value in source_label_values.items()
            },
            "cell_types": sorted(cell_types),
            "ordinal_levels": {key: sorted(value) for key, value in ordinal_levels.items()},
            "cytokine_states": {key: sorted(value) for key, value in cytokine_states.items()},
            "cytokine_numeric": {key: sorted(value) for key, value in cytokine_numeric.items()},
            "context_assertion_states": {
                family: {name: sorted(states) for name, states in values.items()}
                for family, values in assertion_states.items()
            },
            "observed_numeric_features": {
                key: sorted(value) for key, value in observed_features.items()
            },
            "frozen_targets": list(validator.frozen_targets),
            "frozen_parameters": sorted(validator.frozen_parameters),
            "inherited_scalers": sorted(inherited_scales),
            **(
                {
                    "selection_cells": [
                        selection_cell(key, count)
                        for key, count in sorted(spearman_rows.items())
                        if count >= control(training, "selection_min_cell_rows")
                    ],
                    "selection_cells_skipped": [
                        selection_cell(key, count)
                        for key, count in sorted(spearman_rows.items())
                        if count < control(training, "selection_min_cell_rows")
                    ],
                }
                if spearman_enabled
                else {}
            ),
        },
    )


def _selection_score(
    metrics,
    model=None,
    primary_endpoint=None,
    reduction="observation_mean",
    *,
    records=None,
    selection_tcell_tracks=(),
):
    if model is not None:
        metrics = {
            key: value
            for key, value in metrics.items()
            if not frozen_output(model, key if is_endpoint(key) else identity_head(key))
        }
    if reduction == "class_study_mean":
        if primary_endpoint not in metrics or records is None:
            raise ValueError("class_study_mean requires an evaluated endpoint and records")
        groups = defaultdict(lambda: defaultdict(list))
        for row in records:
            if "identity_task" in row or row["endpoint"] != primary_endpoint:
                continue
            classes = set(row.get("mhc_classes", []))
            if len(classes) != 1 or not classes <= {"I", "II"}:
                raise ValueError("class_study_mean requires one observed MHC class per outcome")
            provenance = row.get("observation", {}).get("provenance", {})
            raw = provenance.get("raw_record", {})
            study = provenance.get("study_id") or provenance.get("pmid") or raw.get("pmid")
            if study is None or not str(study).strip():
                raise ValueError("class_study_mean requires explicit study provenance")
            loss = row.get("loss")
            if (
                isinstance(loss, bool)
                or not isinstance(loss, (int, float))
                or not math.isfinite(loss)
            ):
                raise ValueError("class_study_mean requires finite observation losses")
            groups[next(iter(classes))][str(study)].append(loss)
        expected = set(model.config.mhc_classes) if model is not None else {"I", "II"}
        if set(groups) != expected:
            raise ValueError("class_study_mean requires every configured MHC class")
        count = sum(len(values) for studies in groups.values() for values in studies.values())
        if count != metrics[primary_endpoint]["n"]:
            raise ValueError("class_study_mean requires every evaluated endpoint record")
        return sum(
            sum(sum(values) / len(values) for values in studies.values()) / len(studies)
            for studies in groups.values()
        ) / len(groups)
    if reduction == "tcell_track_study_mean":
        if primary_endpoint != "tcell_response" or records is None:
            raise ValueError("tcell_track_study_mean requires tcell_response records")
        declared = set(selection_tcell_tracks)
        if not declared or len(declared) != len(selection_tcell_tracks):
            raise ValueError("tcell_track_study_mean requires distinct declared tracks")
        groups = defaultdict(lambda: defaultdict(list))
        for row in records:
            if "identity_task" in row or row["endpoint"] != "tcell_response":
                continue
            descriptor = row.get("tcell_track")
            track = TCellTrack(**descriptor).key if descriptor else None
            if track not in declared:
                continue
            group, loss = row.get("group_id"), row.get("loss")
            if not isinstance(group, str) or not group.strip():
                raise ValueError("tcell_track_study_mean requires canonical study group IDs")
            if not isinstance(loss, (int, float)) or not math.isfinite(loss):
                raise ValueError("tcell_track_study_mean requires finite losses")
            groups[track][group].append(loss)
        if set(groups) != declared:
            raise ValueError("tcell_track_study_mean records do not cover declared tracks")
        track_metrics = metrics.get("tcell_response", {}).get("by_tcell_track", {})
        if any(
            track not in track_metrics
            or sum(map(len, groups[track].values())) != track_metrics[track]["n"]
            for track in declared
        ):
            raise ValueError(
                "tcell_track_study_mean requires every evaluated selected-track record"
            )
        return sum(
            sum(sum(values) / len(values) for values in studies.values()) / len(studies)
            for studies in groups.values()
        ) / len(groups)
    if reduction == "study_mean":
        eligible = {key for key in metrics if is_endpoint(key)}
        if primary_endpoint is not None:
            eligible &= {primary_endpoint}
        if not eligible or records is None:
            raise ValueError("study_mean selection requires evaluated assay records")
        groups = defaultdict(lambda: defaultdict(list))
        for row in records:
            if "identity_task" in row or row["endpoint"] not in eligible:
                continue
            group, loss = row.get("group_id"), row.get("loss")
            if not isinstance(group, str) or not group.strip():
                raise ValueError("study_mean selection requires canonical study group IDs")
            if not isinstance(loss, (int, float)) or not math.isfinite(loss):
                raise ValueError("study_mean selection requires finite observation losses")
            groups[row["endpoint"]][group].append(loss)
        if set(groups) != eligible:
            raise ValueError("study_mean selection records do not cover selected endpoints")
        if any(
            sum(map(len, groups[endpoint].values())) != metrics[endpoint]["n"]
            for endpoint in eligible
        ):
            raise ValueError("study_mean selection requires every evaluated assay record")
        return sum(
            sum(sum(values) / len(values) for values in studies.values()) / len(studies)
            for studies in groups.values()
        ) / len(groups)
    if primary_endpoint is not None:
        if primary_endpoint not in metrics:
            raise ValueError("selection_endpoint has no evaluated validation outcomes")
        primary = metrics[primary_endpoint]
        return primary["exact"]["rmse"] if "exact" in primary else primary["loss"]
    assays = {key: value for key, value in metrics.items() if is_endpoint(key)}
    metrics = assays or metrics
    if reduction == "endpoint_mean":
        return sum(value["loss"] for value in metrics.values()) / len(metrics) if metrics else None
    if reduction != "observation_mean":
        raise ValueError("unsupported selection reduction")
    count = sum(value["n"] for value in metrics.values())
    return sum(value["loss"] * value["n"] for value in metrics.values()) / count if count else None


def evaluation_indices(index, split, training, *, auxiliary_indices=()):
    """Optionally sample TRAIN diagnostics; every held-out outcome stays included."""
    indices = index.partitions.get(f"{split}:assay", []) + index.partitions.get(
        f"{split}:identity", []
    )
    if auxiliary_indices:
        indices = [i for i in indices if i not in auxiliary_indices]
    available = len(indices)
    limit = training.get("train_evaluation_max_rows") if split == "train" else None
    if limit is not None and available > limit:
        indices = sorted(random.Random(training["seed"] + 0xA114).sample(indices, limit))
    return indices, {
        "available_rows": available,
        "evaluated_rows": len(indices),
        "policy": "seeded_uniform_train_diagnostic" if len(indices) < available else "all_rows",
    }


def _accumulate_coverage(total, step):
    for name, evidence in step["coverage"].items():
        record = total.setdefault(
            name,
            {
                "gradient_steps": 0,
                "update_steps": 0,
                "gradient_and_update_steps": 0,
                "max_gradient_norm": 0.0,
                "frozen_steps": 0,
            },
        )
        record["gradient_steps"] += evidence["gradient_norm"] > 0
        record["frozen_steps"] += evidence.get("frozen", False)
        record["update_steps"] += evidence["update_norm"] > 0
        record["gradient_and_update_steps"] += evidence["gradient_and_update"]
        record["max_gradient_norm"] = max(record["max_gradient_norm"], evidence["gradient_norm"])


def fit_index(
    index,
    output_dir,
    *,
    device="cpu",
    resume=False,
    on_checkpoint=None,
    shared_pools: dict[str, Any] | None = None,
):
    """Library training core; launchers must register experiments before calling."""
    with run_lock(output_dir):
        return _fit_index(
            index,
            output_dir,
            device=device,
            resume=resume,
            on_checkpoint=on_checkpoint,
            shared_pools=shared_pools,
        )


def trainable_indices(index, model):
    """Resolve fixed model dependencies once, then filter admitted task metadata."""
    targets = {
        target
        for target in (*model.config.endpoints, *model.config.identity_tasks)
        if not frozen_output(model, target)
    }
    if hasattr(index, "verify_files"):
        index.verify_files()
    _meta_fn = index.metadata_unchecked if hasattr(index, "metadata_unchecked") else index.metadata
    return tuple(
        [i for i in index.partitions.get(f"train:{family}", []) if _meta_fn(i).targets & targets]
        for family in ("assay", "identity")
    )


def _record_host(output_dir, host, drift):
    """Append where each segment of a run executed; resume stays allowed across hosts."""
    entry = {"time_ns": time.time_ns(), "drift": drift, "host": host}
    with (output_dir / "host-history.jsonl").open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")


def _fit_index(index, output_dir, *, device, resume, on_checkpoint=None, shared_pools=None):
    config, training, scales, admission = preflight(index)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = execution_contract(index, config, training, scales, device)
    host = host_profile(device)
    snapshot_path = output_dir / "resume.pt"
    saved = None
    if resume:
        if not snapshot_path.exists():
            raise ValueError("resume requires an existing durable resume.pt snapshot")
        saved_payload = torch.load(snapshot_path, map_location="cpu", weights_only=True)
        saved = check_contract(saved_payload, contract)
        drift = host_drift(saved.get("host"), host)
        if drift:
            logging.warning("resuming on a different host; changed: %s", ", ".join(drift))
        _record_host(output_dir, host, drift)
        closed = completed_result(output_dir, contract)
        if closed is not None:
            _check_coverage_result(closed)
            return closed
        for name, expected in saved["state"]["initial_artifacts"].items():
            if file_sha256(output_dir / name) != expected:
                raise ValueError(f"initial run artifact changed: {name}")
    else:
        if any(
            (output_dir / name).exists()
            for name in (
                "initial.pt",
                "resume.pt",
                "selected.pt",
                "history.json",
                "completed.json",
            )
        ):
            raise ValueError("refusing to overwrite a run; use explicit resume")
        _json(output_dir / "admission.json", admission)
        _record_host(output_dir, host, [])
        _json(
            output_dir / "resolved-config.json",
            {
                "model": config.to_dict(),
                "training": training,
                "scales": {key: asdict(value) for key, value in scales.items()},
            },
        )
    torch.manual_seed(training["seed"])
    rng = random.Random(training["seed"])
    identity_rng = random.Random(training["seed"] + 1)
    if saved is None:
        model, inherited = initialized_model(config, index, device=device)
        if hasattr(model, "biophysics_core"):
            model.biophysics_core.set_target_scales(scales)
    else:
        model, restored_scales, saved_payload = load_checkpoint(snapshot_path, device=device)
        if model.config.to_dict() != config.to_dict() or restored_scales != scales:
            raise ValueError("resume model/scalers differ from the frozen execution contract")
        if hasattr(model, "biophysics_core"):
            model.biophysics_core.set_target_scales(scales)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError(
            "no trainable parameters; use checkpoint inference for a fully frozen model"
        )
    new_lr_scale = control(training, "new_module_lr_scale")
    if new_lr_scale is not None:
        thymic_prefixes = ("tcell_staged_head.thymic_theta_raw.",)
        tcell_scalar_prefixes = (
            "tcell_staged_head.class_biases.",
            "tcell_staged_head.bind_weight_raw.",
            "tcell_staged_head.stab_weight_raw.",
            "tcell_staged_head.elut_weight_raw.",
            "apm_state.tpm_mono_raw",
            "stability_dg_coupling.",
            "stability_class_offset.",
            "stability_method_offset.",
            "assay_layer.scale_factors.",
            "assay_layer.bias_factors.",
            "elution_proc_gate_",
            "elution_ms_gate_",
            "elution_shared.yield_theta",
            "elution_shared.hla_locus_gain",
        )
        gate_scalar_prefixes = (
            "interaction_self_gate",
            "groove_self_gate",
            "elution_shared.pmhc_adaln_alpha",
        )
        flank_prefixes = ("elution_flank_cnn.",)
        abundance_prefixes = ("elution_mhc_abundance_", "qual_binding_allele_offset.")
        fast_prefixes = (
            "elution_shared.",
            "elution_junction.",
            "elution_pmhc_mlp.",
            "elution_pocket_bilinear.",
            "stability_pocket_bilinear.",
            "unified_pocket_bilinear.",
            "biophysics_core.",
            "elution_binding_",
            "heads.half_life.",
            "offsets.half_life.",
            "elution_stability_weight",
            "elution_stability_class_weight",
            "groove_segment.",
            "groove_topology_emb.",
            "pmhc_topology_emb.",
            "imgt_slot_embedding.",
            "imgt_pocket_cross.",
            "direct_pocket_bilinear.",
            "assay_class_offset.",
            "tcell_staged_head.tcr_norm_ii.",
            "tcell_staged_head.tcr_mlp_ii.",
            "imgt_pocket_allele_encoder.",
            "ms_elution_alkylation.",
            "ms_assay.",
            "assay_layer.allele_method_weights.",
            "assay_layer.pep_artifact_weights.",
            "boundary_digest.",
            "interaction_anchor_proj.",
            "interaction_anchor_norm.",
        )
        mid_prefixes = ("apm_state.", "elution_processing.", "tcell_staged_head.")
        (
            backbone_params,
            mid_params,
            fast_params,
            gate_scalar_params,
            abundance_params,
            flank_params,
            tcell_scalar_params,
            thymic_params,
        ) = ([], [], [], [], [], [], [], [])
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith(thymic_prefixes):
                thymic_params.append(parameter)
            elif name.startswith(tcell_scalar_prefixes):
                tcell_scalar_params.append(parameter)
            elif name.startswith(gate_scalar_prefixes):
                gate_scalar_params.append(parameter)
            elif name.startswith(flank_prefixes):
                flank_params.append(parameter)
            elif name.startswith(abundance_prefixes):
                abundance_params.append(parameter)
            elif name.startswith(fast_prefixes):
                fast_params.append(parameter)
            elif name.startswith(mid_prefixes):
                mid_params.append(parameter)
            else:
                backbone_params.append(parameter)
        base_wd = float(training["weight_decay"])
        mid_scale = math.sqrt(float(new_lr_scale))
        fast_scale = float(new_lr_scale)
        gate_scalar_scale = max(fast_scale, 10.0)
        abundance_scale = max(fast_scale, 25.0)
        flank_scale = max(fast_scale, 35.0)
        tcell_scalar_scale = max(fast_scale, 40.0)
        thymic_scale = max(fast_scale, 150.0)
        # Normalize decoupled AdamW weight_decay by lr scale (wd = base_wd / scale) so
        # boosted sparse-batch heads get identical physical decay (lr * wd) to the backbone
        # instead of 8x-35x weight-decay suppression.
        param_groups = [
            {
                "params": group_params,
                "lr": training["learning_rate"] * scale,
                "lr_scale": scale,
                "weight_decay": wd,
            }
            for group_params, scale, wd in (
                (backbone_params, 1.0, base_wd),
                (mid_params, mid_scale, base_wd / mid_scale),
                (fast_params, fast_scale, base_wd / fast_scale),
                (gate_scalar_params, gate_scalar_scale, 0.0),
                (abundance_params, abundance_scale, base_wd / abundance_scale),
                (flank_params, flank_scale, base_wd / flank_scale),
                (tcell_scalar_params, tcell_scalar_scale, 0.0),
                (thymic_params, thymic_scale, 0.0),
            )
            if group_params
        ]
        use_fused_adam = str(device).startswith("cuda") and torch.cuda.is_available()
        optimizer = torch.optim.AdamW(param_groups, fused=use_fused_adam)
    else:
        use_fused_adam = str(device).startswith("cuda") and torch.cuda.is_available()
        optimizer = torch.optim.AdamW(
            trainable,
            lr=training["learning_rate"],
            weight_decay=training["weight_decay"],
            fused=use_fused_adam,
        )
    if saved is not None:
        if saved["optimizer_names"] != optimizer_names(model, optimizer):
            raise ValueError("resume optimizer parameter order or membership changed")
        optimizer.load_state_dict(saved_payload["optimizer"])
    trainable_assays, trainable_identity = trainable_indices(index, model)
    base_indices = trainable_assays or trainable_identity
    pair_options = control(training, "processing_pair_training")
    pair_pool = None
    if pair_options is not None:
        from .processing_pairs import PairPool

        if model.frozen_parameters:
            raise ValueError("processing pair training requires an unfrozen model")
        pair_pool = PairPool(index)
        base_indices = [i for i in base_indices if i not in pair_pool.auxiliary_indices]
    pool_cache_dir = control(training, "pool_cache_dir") or (
        os.environ.get("PRESTO_POOL_CACHE_DIR", "").strip() or None
    )
    apc_options = control(training, "apc_contrast_training")
    apc_pool = None
    if apc_options is not None:
        from .apc_contrasts import APCContrastPool

        if model.frozen_parameters:
            raise ValueError("APC contrast training requires an unfrozen model")
        apc_cache_key = APCContrastPool.cache_key(index, config)
        if (
            shared_pools is not None
            and apc_cache_key is not None
            and shared_pools.get("apc_pool_key") == apc_cache_key
            and shared_pools.get("apc_pool") is not None
        ):
            apc_pool = shared_pools["apc_pool"]
        else:
            apc_pool = APCContrastPool.load_or_build(index, config, cache_dir=pool_cache_dir)
            if shared_pools is not None and apc_cache_key is not None:
                shared_pools["apc_pool_key"] = apc_cache_key
                shared_pools["apc_pool"] = apc_pool
        if apc_pool.auxiliary_indices:
            base_indices = [i for i in base_indices if i not in apc_pool.auxiliary_indices]
    allele_swap_options = control(training, "allele_swap_training")
    allele_swap_pool = None
    if allele_swap_options is not None:
        from .allele_swap import AlleleSwapPool

        if model.frozen_parameters:
            raise ValueError("allele swap training requires an unfrozen model")
        allele_swap_pool = AlleleSwapPool(
            max_buffer_per_class=int(allele_swap_options.get("max_buffer", 512))
        )
    allele_diff_options = control(training, "allele_diff_training")
    allele_diff_pool = None
    if allele_diff_options is not None:
        from .allele_diff import AlleleDiffPool

        if model.frozen_parameters:
            raise ValueError("allele diff training requires an unfrozen model")
        allele_diff_pool = AlleleDiffPool.load_or_build(
            index,
            trainable_assays,
            min_diff_log10=float(allele_diff_options.get("min_diff_log10", 0.15)),
            close_identity_threshold=float(
                allele_diff_options.get("close_identity_threshold", 0.78)
            ),
            max_pairs_per_group=int(allele_diff_options.get("max_pairs_per_group", 12)),
            cache_dir=pool_cache_dir,
        )
        logging.info("allele_diff_pool initialized: %s", allele_diff_pool.counts)
    synth_neg_options = control(training, "synthetic_negative_training")
    synth_neg_layerer = None
    if synth_neg_options is not None:
        from .synthetic_negatives import SyntheticNegativeLayerer

        pool_stride = max(1, len(trainable_assays) // 8192)
        pool_seed_rows = [index[i] for i in trainable_assays[::pool_stride]]
        synth_neg_layerer = SyntheticNegativeLayerer(
            pool_seed_rows,
            supported_interventions=getattr(config, "interventions", ()),
            avg_fraction=float(synth_neg_options["avg_fraction"]),
            schedule=str(synth_neg_options.get("schedule", "cosine_decay")),
            include_tier2_ko=bool(synth_neg_options.get("include_tier2_ko", True)),
            include_invariance=bool(synth_neg_options.get("include_invariance", True)),
            seed=int(training["seed"]),
        )
        logging.info(
            "synthetic_negative_layerer initialized: avg_fraction=%.3f schedule=%s "
            "mhc_pools={I:%d, II:%d} ko_vocab=%d",
            synth_neg_layerer.avg_fraction,
            synth_neg_layerer.schedule,
            len(synth_neg_layerer.mhc_pools.get("I", ())),
            len(synth_neg_layerer.mhc_pools.get("II", ())),
            len(synth_neg_layerer.supported_interventions),
        )
    otf_decoy_options = control(training, "on_the_fly_elution_decoys")
    otf_decoy_sampler = None
    otf_hard_chunk_size = 512
    if otf_decoy_options is not None:
        from .on_the_fly_decoys import (
            OnTheFlyElutionDecoySampler,
            derive_empirical_elution_lengths,
        )

        otf_kwargs: dict[str, Any] = {
            "proteome_parquet": otf_decoy_options["proteome_parquet"],
            "excluded_il_keys_path": otf_decoy_options.get("excluded_il_keys_path"),
            "k_uniform": int(otf_decoy_options.get("k_uniform", 4)),
            "k_same_protein": int(otf_decoy_options.get("k_same_protein", 2)),
            "flank_len": int(otf_decoy_options.get("flank_len", 15)),
            "apply_to_all_elution_positives": bool(
                otf_decoy_options.get("apply_to_all_elution_positives", False)
            ),
            "target_sources": tuple(otf_decoy_options.get("target_sources") or ()),
        }
        if bool(otf_decoy_options.get("unified_length_range", False)):
            from .on_the_fly_decoys import derive_unified_elution_lengths

            emp_min_count = int(otf_decoy_options.get("empirical_min_count", 5))
            pad_below = int(otf_decoy_options.get("unified_pad_below_min", 2))
            u_lens, u_counts = derive_unified_elution_lengths(
                index, min_count=emp_min_count, pad_below_min=pad_below
            )
            otf_kwargs["unified_lengths"] = u_lens
            logging.info(
                "on_the_fly_elution_decoys unified_length_range (min_count=%d, pad_below=%d): "
                "shared=%d..%d (I=%d pos, II=%d pos)",
                emp_min_count,
                pad_below,
                u_lens[0],
                u_lens[-1],
                sum(u_counts.get("I", {}).values()),
                sum(u_counts.get("II", {}).values()),
            )
        elif otf_decoy_options.get("unified_lengths"):
            otf_kwargs["unified_lengths"] = tuple(
                int(x) for x in otf_decoy_options["unified_lengths"]
            )
        if "unified_parent_length_fraction" in otf_decoy_options:
            otf_kwargs["unified_parent_length_fraction"] = float(
                otf_decoy_options["unified_parent_length_fraction"]
            )
        if bool(otf_decoy_options.get("empirical_length_range", False)) and not bool(
            otf_decoy_options.get("unified_length_range", False)
        ):
            emp_min_count = int(otf_decoy_options.get("empirical_min_count", 5))
            emp_c1, emp_c2, emp_counts = derive_empirical_elution_lengths(
                index, min_count=emp_min_count
            )
            otf_kwargs["class1_lengths"] = emp_c1
            otf_kwargs["class2_lengths"] = emp_c2
            logging.info(
                "on_the_fly_elution_decoys empirical_length_range (min_count=%d): "
                "Class I=%d..%d (%d pos) Class II=%d..%d (%d pos)",
                emp_min_count,
                emp_c1[0],
                emp_c1[-1],
                sum(emp_counts.get("I", {}).values()),
                emp_c2[0],
                emp_c2[-1],
                sum(emp_counts.get("II", {}).values()),
            )
        if otf_decoy_options.get("class1_lengths") and not bool(
            otf_decoy_options.get("empirical_length_range", False)
        ):
            otf_kwargs["class1_lengths"] = tuple(
                int(x) for x in otf_decoy_options["class1_lengths"]
            )
        if otf_decoy_options.get("class1_long_lengths"):
            otf_kwargs["class1_long_lengths"] = tuple(
                int(x) for x in otf_decoy_options["class1_long_lengths"]
            )
        if "class1_long_fraction" in otf_decoy_options:
            otf_kwargs["class1_long_fraction"] = float(otf_decoy_options["class1_long_fraction"])
        if "class1_parent_length_fraction" in otf_decoy_options:
            otf_kwargs["class1_parent_length_fraction"] = float(
                otf_decoy_options["class1_parent_length_fraction"]
            )
        if otf_decoy_options.get("class2_lengths") and not bool(
            otf_decoy_options.get("empirical_length_range", False)
        ):
            otf_kwargs["class2_lengths"] = tuple(
                int(x) for x in otf_decoy_options["class2_lengths"]
            )
        if otf_decoy_options.get("class2_core_lengths"):
            otf_kwargs["class2_core_lengths"] = tuple(
                int(x) for x in otf_decoy_options["class2_core_lengths"]
            )
        if "class2_core_fraction" in otf_decoy_options:
            otf_kwargs["class2_core_fraction"] = float(otf_decoy_options["class2_core_fraction"])
        if "class2_parent_length_fraction" in otf_decoy_options:
            otf_kwargs["class2_parent_length_fraction"] = float(
                otf_decoy_options["class2_parent_length_fraction"]
            )
        if "hard_pool_size" in otf_decoy_options:
            otf_kwargs["hard_pool_size"] = int(otf_decoy_options["hard_pool_size"])
        if "k_hard" in otf_decoy_options:
            otf_kwargs["k_hard"] = int(otf_decoy_options["k_hard"])
        if otf_decoy_options.get("k_uniform_final") is not None:
            otf_kwargs["k_uniform_final"] = int(otf_decoy_options["k_uniform_final"])
        if otf_decoy_options.get("k_hard_final") is not None:
            otf_kwargs["k_hard_final"] = int(otf_decoy_options["k_hard_final"])
        if "curriculum_start_frac" in otf_decoy_options:
            otf_kwargs["curriculum_start_frac"] = float(otf_decoy_options["curriculum_start_frac"])
        if "hard_negative_weight" in otf_decoy_options:
            otf_kwargs["hard_negative_weight"] = float(otf_decoy_options["hard_negative_weight"])
        if "decoy_loss_weight" in otf_decoy_options:
            otf_kwargs["decoy_loss_weight"] = float(otf_decoy_options["decoy_loss_weight"])
        if "decoy_weight_schedule" in otf_decoy_options:
            otf_kwargs["decoy_weight_schedule"] = str(otf_decoy_options["decoy_weight_schedule"])
        if "decoy_min_weight" in otf_decoy_options:
            otf_kwargs["decoy_min_weight"] = float(otf_decoy_options["decoy_min_weight"])
        otf_hard_chunk_size = int(otf_decoy_options.get("hard_score_chunk_size", 512))
        otf_cache_key = json.dumps(otf_kwargs, sort_keys=True, default=str)
        if (
            shared_pools is not None
            and shared_pools.get("otf_key") == otf_cache_key
            and shared_pools.get("otf_sampler") is not None
        ):
            otf_decoy_sampler = shared_pools["otf_sampler"]
        else:
            otf_decoy_sampler = OnTheFlyElutionDecoySampler(**otf_kwargs)
            if shared_pools is not None:
                shared_pools["otf_key"] = otf_cache_key
                shared_pools["otf_sampler"] = otf_decoy_sampler
        logging.info(
            "on_the_fly_elution_decoys initialized: proteomes=%d proteins=%d excluded_il=%d "
            "k_uniform=%d k_same_protein=%d k_hard=%d hard_pool=%d hard_w=%.2f",
            len(otf_decoy_sampler.by_proteome),
            len(otf_decoy_sampler.by_pid),
            len(otf_decoy_sampler.excluded_il_keys),
            otf_decoy_sampler.k_uniform,
            otf_decoy_sampler.k_same_protein,
            otf_decoy_sampler.k_hard,
            otf_decoy_sampler.hard_pool_size,
            otf_decoy_sampler.hard_negative_weight,
        )
    causal_neg_options = control(training, "causal_cross_endpoint_negatives")
    causal_neg_gen = None
    if causal_neg_options is not None:
        import gzip as _gzip

        from .causal_negatives import (
            CausalCrossEndpointNegativeGenerator,
            CausalNegativeConfig,
        )

        excl_il: set[str] | frozenset[str] | None = None
        excl_path = causal_neg_options.get("excluded_il_keys_path") or (
            (control(training, "on_the_fly_elution_decoys") or {}).get("excluded_il_keys_path")
        )
        # Reuse already-parsed excluded_il_keys from OnTheFlyElutionDecoySampler when paths match.
        if (
            otf_decoy_sampler is not None
            and excl_path
            and excl_path == (otf_decoy_options or {}).get("excluded_il_keys_path")
        ):
            excl_il = otf_decoy_sampler.excluded_il_keys
        elif excl_path and Path(excl_path).is_file():
            opener = _gzip.open if str(excl_path).endswith(".gz") else open
            with opener(excl_path, "rt", encoding="utf-8") as fh:
                excl_il = {line.strip() for line in fh if line.strip()}
        if hasattr(index, "verify_files"):
            index.verify_files()
        _meta_fn_c = (
            index.metadata_unchecked if hasattr(index, "metadata_unchecked") else index.metadata
        )
        # Always scan T-cell/TCR positives (even on multi-million-row corpora) so known positive
        # T-cell (peptide, allele) pairs are never turned into synthetic tcell_response=0 negatives;
        # scan elution positives only when excluded_il_keys was not already supplied.
        scan_eps = (
            ("elution_observation", "tcell_response", "tcr_response")
            if (excl_il is None or len(trainable_assays) <= 50000)
            else ("tcell_response", "tcr_response")
        )
        cand_pos_indices = [i for i in trainable_assays if _meta_fn_c(i).endpoint in scan_eps]
        pos_excl_rows = []
        for _, r_i in index.iter_indices(cand_pos_indices):
            if r_i.value is not None and float(r_i.value) >= 0.5:
                pos_excl_rows.append(r_i)
        c_cfg = CausalNegativeConfig(
            enable_quant_nonbinder=bool(causal_neg_options.get("enable_quant_nonbinder", True)),
            quant_min_nm=float(causal_neg_options.get("quant_min_nm", 20000.0)),
            quant_elution_weight=float(causal_neg_options.get("quant_elution_weight", 0.25)),
            quant_tcell_weight=float(causal_neg_options.get("quant_tcell_weight", 0.20)),
            enable_qual_nonbinder=bool(causal_neg_options.get("enable_qual_nonbinder", False)),
            qual_elution_weight=float(causal_neg_options.get("qual_elution_weight", 0.20)),
            qual_ht_cls2_elution_weight=float(
                causal_neg_options.get("qual_ht_cls2_elution_weight", 0.10)
            ),
            qual_tcell_weight=float(causal_neg_options.get("qual_tcell_weight", 0.10)),
            enable_unstable_half_life=bool(
                causal_neg_options.get("enable_unstable_half_life", True)
            ),
            unstable_max_min=float(causal_neg_options.get("unstable_max_min", 5.0)),
            unstable_elution_weight=float(causal_neg_options.get("unstable_elution_weight", 0.15)),
            unstable_tcell_weight=float(causal_neg_options.get("unstable_tcell_weight", 0.15)),
            max_emitted_per_step=int(causal_neg_options.get("max_emitted_per_step", 96)),
            schedule=str(causal_neg_options.get("schedule", "constant")),
            min_weight_scale=float(causal_neg_options.get("min_weight_scale", 0.20)),
        )
        default_tc_track = None
        if model.config.tcell_tracks:
            default_tc_track = next(
                (
                    t
                    for t in model.config.tcell_tracks
                    if "ifn" in str(getattr(t, "readout", "")).lower()
                    or "elispot" in str(getattr(t, "assay_method", "")).lower()
                ),
                model.config.tcell_tracks[0],
            )
        causal_neg_gen = CausalCrossEndpointNegativeGenerator(
            pos_excl_rows,
            config=c_cfg,
            excluded_il_keys=excl_il,
            default_tcell_track=default_tc_track,
        )
        logging.info(
            "causal_cross_endpoint_negatives initialized: excl_il=%d pos_elut=%d pos_tc=%d",
            len(causal_neg_gen.excluded_il_keys),
            len(causal_neg_gen.positive_elution_pairs),
            len(causal_neg_gen.positive_tcell_pairs),
        )
    replay_indices = trainable_identity if trainable_assays else []
    if not base_indices:
        raise ValueError("no observations with a trainable supervised loss")
    if training["balance_by"]:
        check_training_strata(index, training, base_indices)
    validation = index.partitions.get("validation:assay", []) + index.partitions.get(
        "validation:identity", []
    )
    start_time = time.monotonic()
    state: dict[str, Any]
    if saved is None:
        initial_metadata = {
            "manifest_sha256": index.manifest_sha256,
            "module_pruning": admission["module_pruning"],
            "training": training,
            "source_contract": index.manifest["sources"],
            "inherited": bool(inherited),
            "pretrained_contract": index.manifest.get("pretrained"),
            "inherited_parameters": inherited["inherited_parameters"] if inherited else [],
            "frozen_targets": list(model.frozen_targets),
            "frozen_parameters": sorted(model.frozen_parameters),
        }
        save_checkpoint(
            output_dir / "initial.pt", model, scales, optimizer=optimizer, metadata=initial_metadata
        )
        state = {
            "phase": "training",
            "epoch": 1,
            "last_epoch": 0,
            "order": [],
            "position": 0,
            "replay_order": [],
            "replay_position": 0,
            "epoch_losses": [],
            "epoch_exposures": {},
            "coverage": {},
            "history": [],
            "exposures": {},
            "steps": 0,
            "best": float("inf"),
            "best_epoch": 0,
            "stale": 0,
            "elapsed_seconds": 0,
            "selected_bytes": None,
            "initial_artifacts": {
                name: file_sha256(output_dir / name)
                for name in ("initial.pt", "admission.json", "resolved-config.json")
            },
        }
    else:
        state = saved["state"]
        initial_metadata = {
            key: value for key, value in saved_payload["metadata"].items() if key != "resume"
        }
        # Construction/loading can consume RNG. Restore only after both are complete.
        restore_rng(saved["rng"], rng, identity_rng, device=device)
        _json(output_dir / "history.json", state["history"])
    elapsed_before = state["elapsed_seconds"]
    if pair_pool is not None:
        state.setdefault("processing_pair_draws", [])
    schedule = control(training, "schedule")
    lr_schedule = control(training, "lr_schedule")
    batching = control(training, "cell_batching")
    ranking = control(training, "within_group_ranking_loss")
    state_contrast = control(training, "state_contrast_loss")
    ema = (
        EMA(model, control(training, "ema_decay"), saved=state.get("ema"))
        if control(training, "ema_decay") is not None
        else None
    )
    # Lazily populated row -> comparison-cell map (only touches rows actually drawn in `order`).
    cell_keys = {}
    extra_step_options: dict[str, Any] = {}
    famo_balancer = None
    if control(training, "loss_normalization") != "observation_mean":
        extra_step_options["normalization"] = control(training, "loss_normalization")
        extra_step_options["endpoint_weights"] = control(training, "endpoint_loss_weights")
        if control(training, "loss_normalization") == "famo":
            from .famo import FAMOBalancer

            famo_opts = dict(control(training, "famo_options") or {})
            famo_balancer = FAMOBalancer(**famo_opts)
            famo_balancer.load_state_dict(state.get("famo"))
            extra_step_options["famo_balancer"] = famo_balancer
    if ranking is not None:
        extra_step_options["ranking"] = ranking
    if state_contrast is not None:
        extra_step_options["state_contrast"] = state_contrast
    if str(device).startswith("cuda"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    if control(training, "amp_bfloat16"):
        extra_step_options["amp_bfloat16"] = True
    if control(training, "grad_clip_norm") is not None:
        extra_step_options["grad_clip_norm"] = control(training, "grad_clip_norm")
    if control(training, "elution_pmhc_residual_l2_weight") > 0:
        extra_step_options["elution_pmhc_residual_l2_weight"] = float(
            control(training, "elution_pmhc_residual_l2_weight")
        )
    if control(training, "ms_response_elution_l2_weight") > 0:
        extra_step_options["ms_response_elution_l2_weight"] = float(
            control(training, "ms_response_elution_l2_weight")
        )
    if control(training, "ms_elution_delta_l2_weight") > 0:
        extra_step_options["ms_elution_delta_l2_weight"] = float(
            control(training, "ms_elution_delta_l2_weight")
        )
    if control(training, "processing_bulk_decorr_weight") > 0:
        extra_step_options["processing_bulk_decorr_weight"] = float(
            control(training, "processing_bulk_decorr_weight")
        )
    if control(training, "flank_dropout_prob") > 0:
        extra_step_options["flank_dropout_prob"] = float(control(training, "flank_dropout_prob"))
    if control(training, "tcell_ranking_weight") > 0:
        extra_step_options["tcell_ranking_weight"] = float(
            control(training, "tcell_ranking_weight")
        )
    if control(training, "elution_listwise_weight") > 0:
        extra_step_options["elution_listwise_weight"] = float(
            control(training, "elution_listwise_weight")
        )
        extra_step_options["elution_listwise_temp"] = float(
            control(training, "elution_listwise_temp")
        )
        extra_step_options["elution_listwise_target"] = str(
            control(training, "elution_listwise_target")
        )
    if control(training, "quant_pairwise_rank_weight") > 0:
        extra_step_options["quant_pairwise_rank_weight"] = float(
            control(training, "quant_pairwise_rank_weight")
        )
        extra_step_options["quant_pairwise_min_diff"] = float(
            control(training, "quant_pairwise_min_diff")
        )
        extra_step_options["quant_pairwise_same_assay"] = bool(
            control(training, "quant_pairwise_same_assay")
        )
    if control(training, "tcr_raw_l2_weight") > 0:
        extra_step_options["tcr_raw_l2_weight"] = float(control(training, "tcr_raw_l2_weight"))
    if control(training, "tcell_track_bias_l2_weight") > 0:
        extra_step_options["tcell_track_bias_l2_weight"] = float(
            control(training, "tcell_track_bias_l2_weight")
        )
    if control(training, "bio_prior_anchor_weight") > 0:
        extra_step_options["bio_prior_anchor_weight"] = float(
            control(training, "bio_prior_anchor_weight")
        )
    if control(training, "tcell_coreceptor_swap_prob") > 0:
        extra_step_options["tcell_coreceptor_swap_prob"] = control(
            training, "tcell_coreceptor_swap_prob"
        )
    if control(training, "tcell_tcr_drop_prob") > 0:
        extra_step_options["tcell_tcr_drop_prob"] = float(control(training, "tcell_tcr_drop_prob"))
    if control(training, "crystal_register_loss_weight") > 0:
        extra_step_options["crystal_register_loss_weight"] = float(
            control(training, "crystal_register_loss_weight")
        )

    def snapshot():
        state["elapsed_seconds"] = elapsed_before + time.monotonic() - start_time
        if ema is not None:
            state["ema"] = ema.state()
        if famo_balancer is not None:
            state["famo"] = famo_balancer.state_dict()
        save_resume(
            snapshot_path,
            model,
            scales,
            optimizer,
            state,
            contract,
            rng,
            identity_rng,
            initial_metadata,
            host,
            device=device,
        )
        if on_checkpoint is not None:
            with ema.swap(model) if ema is not None else contextlib.nullcontext():
                on_checkpoint(output_dir, int(state.get("steps", 0)), model, scales)

    if saved is None:
        snapshot()
    coverage, history = state["coverage"], state["history"]
    exposures = Counter(state["exposures"])
    validation_interval = training["validation_every_steps"]
    hot_modules_compiled = False
    while state["phase"] == "training":
        epoch = state["epoch"]
        if not state["order"]:
            weights = training["stratum_weights"]
            if schedule:
                state["segment"] = segment_for(schedule, state["steps"])
                if state["segment"] < len(schedule):
                    weights = schedule[state["segment"]]["stratum_weights"]
            if control(training, "sampling_mode") == "weighted_steps":
                state["order"] = weighted_step_order(
                    index,
                    base_indices,
                    training["balance_by"],
                    rng,
                    weights,
                    (training["max_steps"] - state["steps"]) * training["batch_size"],
                )
            else:
                state["order"] = epoch_order(
                    index, base_indices, training["balance_by"], rng, weights
                )
            if batching:
                grouping = batching.get("grouping", "study")
                for i in set(state["order"]):
                    if i not in cell_keys:
                        cell_keys[i] = cell_key(index[i], grouping)
                state["order"] = cell_blocks(
                    state["order"], cell_keys, batching["rows_per_cell"], rng
                )
        order = state["order"]
        epoch_exposures = Counter(state["epoch_exposures"])
        is_cuda_dev = str(device).startswith("cuda") and torch.cuda.is_available()
        from .resource_budget import (
            analytic_micro_batch_max_rows,
            auto_prefetch_budget,
            available_host_ram_gb,
            configure_cpu_thread_budget,
            next_oom_backoff_rows,
            probe_micro_batch_max_rows,
        )

        auto_micro_max_rows: int | None = None
        _env_mb_pinned = False
        vram_probed = False
        _total_vram_gb = (
            torch.cuda.get_device_properties(device).total_memory / (1024**3)
            if is_cuda_dev
            else 0.0
        )
        _env_gc = os.environ.get("PRESTO_GRADIENT_CHECKPOINTING", "").strip().lower()
        _gc_opt = (
            True
            if _env_gc in ("1", "true", "yes")
            else False
            if _env_gc in ("0", "false", "no")
            else "auto"
            if _env_gc == "auto"
            else control(training, "gradient_checkpointing")
        )
        _use_grad_ckpt = bool(
            _gc_opt is True or (_gc_opt == "auto" and is_cuda_dev and _total_vram_gb <= 45.0)
        )
        if hasattr(model, "set_gradient_checkpointing"):
            model.set_gradient_checkpointing(_use_grad_ckpt)
        if _use_grad_ckpt or _gc_opt == "auto":
            logging.info(
                "grad-checkpoint: enabled=%s (opt=%s total_vram=%.2fGB)",
                _use_grad_ckpt,
                _gc_opt,
                _total_vram_gb,
            )
        if is_cuda_dev:
            _env_mb = os.environ.get("PRESTO_MICRO_BATCH_MAX_ROWS", "").strip()
            if _env_mb:
                auto_micro_max_rows = max(32, int(_env_mb))
                _env_mb_pinned = True
            else:
                auto_micro_max_rows = analytic_micro_batch_max_rows(_total_vram_gb)
            logging.info(
                "vram-budget: total_vram=%.2fGB -> analytic_micro_max_rows=%d%s",
                _total_vram_gb,
                auto_micro_max_rows,
                " (env-pinned)" if _env_mb_pinned else "",
            )
        use_prefetch = (
            is_cuda_dev
            and not replay_indices
            and len(order) - state["position"] >= training["batch_size"] * 2
        )
        _avail_ram_gb = available_host_ram_gb()
        prefetch_workers, prefetch_depth = auto_prefetch_budget(
            is_cuda=is_cuda_dev,
            available_ram_gb=_avail_ram_gb,
        )
        if is_cuda_dev or os.environ.get("PRESTO_CPU_THREADS", "").strip():
            _cpu_threads, _cpu_threads_auto = configure_cpu_thread_budget(
                prefetch_workers=prefetch_workers if use_prefetch else 0,
                is_cuda=is_cuda_dev,
            )
        else:
            _cpu_threads, _cpu_threads_auto = torch.get_num_threads(), False
        logging.info(
            "host-budget: cpus=%d avail_ram=%s -> prefetch_workers=%d prefetch_depth=%d "
            "cpu_threads=%d (%s)",
            os.cpu_count() or 1,
            f"{_avail_ram_gb:.1f}GB" if _avail_ram_gb is not None else "unknown",
            prefetch_workers if use_prefetch else 0,
            prefetch_depth if use_prefetch else 0,
            _cpu_threads,
            "auto" if _cpu_threads_auto else "env",
        )
        lifetime_peak_vram_gb = 0.0
        last_win_vram_gb = 0.0
        prefetcher = (
            CudaBatchPrefetcher(
                config=model.config,
                device=device,
                max_workers=prefetch_workers,
                prefetch_depth=prefetch_depth,
            )
            if use_prefetch
            else None
        )
        prefetch_pos = state["position"]
        flank_drop_p = float(extra_step_options.get("flank_dropout_prob", 0.0))
        supported_endpoints_set = frozenset(model.config.endpoints)
        planned_steps_for_prefetch = training["max_steps"] or max(
            1,
            int(training["max_epochs"])
            * max(1, math.ceil(len(base_indices) / max(1, int(training["batch_size"])))),
        )
        from .allele_diff import flatten_allele_diff_queries
        from .allele_swap import flatten_allele_swap_pairs
        from .apc_contrasts import flatten_apc_contrast_rows

        def _prepare_batch(
            sel_indices: list[int],
            batch_seed: int,
            step_num: int,
            _planned_steps: int = planned_steps_for_prefetch,
            _supported_eps: frozenset[str] = supported_endpoints_set,
            _flank_drop_p: float = flank_drop_p,
        ):
            local_rng = random.Random(batch_seed)
            base_rows = [index[i] for i in sel_indices]
            step_rows_loc = base_rows
            hard_cands_loc = []
            eff_kh_loc = 0
            eff_ku_loc = 0
            if otf_decoy_sampler is not None:
                eff_ku_loc, eff_kh_loc = otf_decoy_sampler.effective_counts(
                    step=step_num,
                    total_steps=_planned_steps,
                )
                step_rows_loc = otf_decoy_sampler.augment_batch(
                    step_rows_loc,
                    local_rng,
                    step=step_num,
                    total_steps=_planned_steps,
                )
                if eff_kh_loc > 0:
                    hard_cands_loc = otf_decoy_sampler.sample_hard_candidates(
                        base_rows,
                        local_rng,
                        step=step_num,
                        total_steps=_planned_steps,
                    )
            proc_pairs_loc = (
                pair_pool.draw(index, local_rng, pair_options["pairs_per_class"])
                if pair_pool is not None
                else ()
            )
            apc_contrasts_loc = (
                apc_pool.draw(
                    index,
                    local_rng,
                    apc_options.get("selectivity_per_step", 4),
                    apc_options.get("yield_per_step", 4),
                    apc_options.get("quant_per_step", 0),
                )
                if apc_pool is not None
                else None
            )
            swap_groups_loc = (
                allele_swap_pool.sample_groups(
                    base_rows,
                    local_rng,
                    anchors_per_class=int(allele_swap_options.get("anchors_per_class", 12)),
                    negatives_per_anchor=int(allele_swap_options.get("negatives_per_anchor", 16)),
                )
                if allele_swap_pool is not None
                else ()
            )
            diff_pairs_loc = (
                allele_diff_pool.sample_pairs(
                    local_rng,
                    pairs_per_class=int(allele_diff_options.get("pairs_per_class", 12)),
                    hard_close_fraction=float(allele_diff_options.get("hard_close_fraction", 0.65)),
                )
                if allele_diff_pool is not None
                else ()
            )
            if synth_neg_layerer is not None:
                step_rows_loc, _ = synth_neg_layerer.augment_batch(
                    step_rows_loc,
                    step=step_num,
                    total_steps=_planned_steps,
                    rng=local_rng,
                )
            if causal_neg_gen is not None:
                step_rows_loc, _ = causal_neg_gen.augment_batch(
                    step_rows_loc,
                    supported_endpoints=_supported_eps,
                    step=step_num,
                    total_steps=_planned_steps,
                )
            pre_dropped_loc = False
            if _flank_drop_p > 0.0:
                pre_dropped_loc = True
                dropped_rows = []
                for r in step_rows_loc:
                    if (
                        r.endpoint == "elution_observation"
                        and (r.context.source_n or r.context.source_c)
                        and local_rng.random() < _flank_drop_p
                    ):
                        dropped_rows.append(
                            _dc_replace(
                                r,
                                context=_dc_replace(
                                    r.context,
                                    source_n=None,
                                    source_c=None,
                                    n_terminus=None,
                                    c_terminus=None,
                                    candidate_junctions=(),
                                ),
                            )
                        )
                    else:
                        dropped_rows.append(r)
                step_rows_loc = dropped_rows
            pair_rows_loc = [r for pair in proc_pairs_loc for r in pair] if proc_pairs_loc else []
            apc_flat_loc = (
                flatten_apc_contrast_rows(*apc_contrasts_loc)
                if (apc_contrasts_loc is not None and any(apc_contrasts_loc))
                else []
            )
            swap_rows_loc = []
            if swap_groups_loc and float(allele_swap_options["weight"]) > 0:
                swap_pairs_loc, _ = flatten_allele_swap_pairs(swap_groups_loc)
                swap_rows_loc = model.build_binding_pair_rows(
                    swap_pairs_loc, id_prefix="allele_swap"
                )
            diff_rows_loc = []
            if diff_pairs_loc and float(allele_diff_options["weight"]) > 0:
                diff_queries_loc = flatten_allele_diff_queries(diff_pairs_loc)
                diff_rows_loc = model.build_binding_pair_rows(
                    diff_queries_loc, id_prefix="allele_diff"
                )
            combined_rows_loc = [
                *step_rows_loc,
                *pair_rows_loc,
                *apc_flat_loc,
                *swap_rows_loc,
                *diff_rows_loc,
            ]
            return combined_rows_loc, {
                "selected": sel_indices,
                "step_rows": step_rows_loc,
                "hard_cands": hard_cands_loc,
                "eff_k_hard": eff_kh_loc,
                "eff_k_uniform": eff_ku_loc,
                "processing_pairs": proc_pairs_loc,
                "apc_contrasts": apc_contrasts_loc,
                "apc_flat_rows": apc_flat_loc,
                "allele_swap_groups": swap_groups_loc,
                "swap_rows": swap_rows_loc,
                "allele_diff_pairs": diff_pairs_loc,
                "diff_rows": diff_rows_loc,
                "pre_dropped_flanks": pre_dropped_loc,
            }

        def _refill_prefetch(
            in_flight: int = 0,
            pf_ref=prefetcher,
            ord_ref=order,
            depth_ref=prefetch_depth,
        ) -> None:
            nonlocal prefetch_pos
            if pf_ref is None:
                return
            bs_local = training["batch_size"]
            max_st = training["max_steps"]
            ckpt_every = int(training.get("checkpoint_every_steps") or 0)
            base_step = state["steps"] + in_flight
            while pf_ref.pending_count() < depth_ref and prefetch_pos < len(ord_ref):
                pend = pf_ref.pending_count()
                q_step = base_step + pend
                if max_st is not None and q_step >= max_st:
                    break
                if (
                    validation_interval
                    and q_step > state["steps"]
                    and q_step % validation_interval == 0
                ):
                    break
                if ckpt_every and q_step > state["steps"] and q_step % ckpt_every == 0:
                    break
                if segment_for(schedule, q_step) != state.get("segment", 0):
                    break
                sel_i = ord_ref[prefetch_pos : prefetch_pos + bs_local]
                b_seed = rng.randrange(2**63)
                pf_ref.submit(lambda _s=sel_i, _b=b_seed, _n=q_step: _prepare_batch(_s, _b, _n))
                prefetch_pos += len(sel_i)

        step_wait_ms_hist: list[float] = []
        step_wall_ms_hist: list[float] = []
        step_gpu_ms_hist: list[float] = []
        roll25_hist: dict[str, list[float]] = {}
        try:
            _refill_prefetch()
            while (
                not state.get("validation_pending", False)
                and state["position"] < len(order)
                and (training["max_steps"] is None or state["steps"] < training["max_steps"])
                and segment_for(schedule, state["steps"]) == state.get("segment", 0)
            ):
                t_step_wall_0 = time.perf_counter()
                prepared_batch = None
                hard_cands = []
                eff_k_hard = 0
                eff_k_uniform = 0
                pre_dropped_flanks = False
                pre_apc_flat_rows = None
                pre_swap_rows = None
                pre_diff_rows = None
                step_wait_ms = 0.0
                if prefetcher is not None and prefetcher.pending_count() > 0:
                    prepared_batch = prefetcher.pop_ready()
                    step_wait_ms = prefetcher.last_wait_ms
                    pl = prepared_batch.payload
                    selected = pl["selected"]
                    step_rows = pl["step_rows"]
                    hard_cands = pl["hard_cands"]
                    eff_k_hard = int(pl.get("eff_k_hard", 0))
                    eff_k_uniform = int(pl.get("eff_k_uniform", 0))
                    processing_pairs = pl["processing_pairs"]
                    apc_contrasts = pl["apc_contrasts"]
                    pre_apc_flat_rows = pl["apc_flat_rows"]
                    allele_swap_groups = pl["allele_swap_groups"]
                    pre_swap_rows = pl["swap_rows"]
                    allele_diff_pairs = pl["allele_diff_pairs"]
                    pre_diff_rows = pl["diff_rows"]
                    pre_dropped_flanks = bool(pl["pre_dropped_flanks"])
                    identity_rows = []
                    _refill_prefetch(in_flight=1)
                    prefetcher.kick_h2d()
                else:
                    t_prep_sync_0 = time.perf_counter()
                    selected = order[state["position"] : state["position"] + training["batch_size"]]
                    rows = [index[i] for i in selected]
                    identity_rows = []
                    if replay_indices:
                        for _ in range(training["identity_batch_size"]):
                            if state["replay_position"] == len(state["replay_order"]):
                                state["replay_order"] = list(replay_indices)
                                identity_rng.shuffle(state["replay_order"])
                                state["replay_position"] = 0
                            identity_rows.append(
                                index[state["replay_order"][state["replay_position"]]]
                            )
                            state["replay_position"] += 1
                    step_rows = rows
                    if otf_decoy_sampler is not None:
                        eff_k_uniform, eff_k_hard = otf_decoy_sampler.effective_counts(
                            step=state["steps"],
                            total_steps=planned_steps_for_prefetch,
                        )
                        step_rows = otf_decoy_sampler.augment_batch(
                            step_rows,
                            rng,
                            step=state["steps"],
                            total_steps=planned_steps_for_prefetch,
                        )
                        if eff_k_hard > 0:
                            hard_cands = otf_decoy_sampler.sample_hard_candidates(
                                rows,
                                rng,
                                step=state["steps"],
                                total_steps=planned_steps_for_prefetch,
                            )
                    processing_pairs = (
                        pair_pool.draw(index, rng, pair_options["pairs_per_class"])
                        if pair_pool is not None
                        else ()
                    )
                    apc_contrasts = (
                        apc_pool.draw(
                            index,
                            rng,
                            apc_options.get("selectivity_per_step", 4),
                            apc_options.get("yield_per_step", 4),
                            apc_options.get("quant_per_step", 0),
                        )
                        if apc_pool is not None
                        else None
                    )
                    allele_swap_groups = (
                        allele_swap_pool.sample_groups(
                            rows,
                            rng,
                            anchors_per_class=int(allele_swap_options.get("anchors_per_class", 12)),
                            negatives_per_anchor=int(
                                allele_swap_options.get("negatives_per_anchor", 16)
                            ),
                        )
                        if allele_swap_pool is not None
                        else ()
                    )
                    allele_diff_pairs = (
                        allele_diff_pool.sample_pairs(
                            rng,
                            pairs_per_class=int(allele_diff_options.get("pairs_per_class", 12)),
                            hard_close_fraction=float(
                                allele_diff_options.get("hard_close_fraction", 0.65)
                            ),
                        )
                        if allele_diff_pool is not None
                        else ()
                    )
                    if synth_neg_layerer is not None:
                        step_rows, _ = synth_neg_layerer.augment_batch(
                            step_rows,
                            step=state["steps"],
                            total_steps=planned_steps_for_prefetch,
                            rng=rng,
                        )
                    if causal_neg_gen is not None:
                        step_rows, _ = causal_neg_gen.augment_batch(
                            step_rows,
                            supported_endpoints=supported_endpoints_set,
                            step=state["steps"],
                            total_steps=planned_steps_for_prefetch,
                        )
                    step_wait_ms = (time.perf_counter() - t_prep_sync_0) * 1000.0
                _hnm_stats: dict[str, float] = {}
                if otf_decoy_sampler is not None and hard_cands and eff_k_hard > 0:
                    hard_selected, _hnm_stats = otf_decoy_sampler.select_hard_decoys(
                        model,
                        hard_cands,
                        amp_bfloat16=bool(control(training, "amp_bfloat16")),
                        chunk_size=otf_hard_chunk_size,
                        k_hard_override=eff_k_hard,
                    )
                    if hard_selected:
                        step_rows = list(step_rows) + hard_selected
                        prepared_batch = None
                if lr_schedule is not None:
                    rate = learning_rate(
                        training["learning_rate"],
                        lr_schedule,
                        state["steps"],
                        training["max_steps"],
                    )
                    for group in optimizer.param_groups:
                        group["lr"] = rate * group.get("lr_scale", 1.0)
                next_step_num = state["steps"] + 1
                track_cov = (
                    training["coverage_policy"] != "diagnostic"
                    or next_step_num <= 64
                    or next_step_num % 25 == 0
                    or next_step_num % training["checkpoint_every_steps"] == 0
                    or (
                        training["max_steps"] is not None and next_step_num >= training["max_steps"]
                    )
                )
                log_telem_now = next_step_num == 1 or next_step_num % 25 == 0
                ev_gpu_start = (
                    torch.cuda.Event(enable_timing=True)
                    if (is_cuda_dev and log_telem_now)
                    else None
                )
                ev_gpu_end = (
                    torch.cuda.Event(enable_timing=True)
                    if (is_cuda_dev and log_telem_now)
                    else None
                )
                if ev_gpu_start is not None:
                    ev_gpu_start.record()
                step_kwargs: dict[str, Any] = {
                    "identity_rows": identity_rows,
                    "identity_weight": training["identity_weight"],
                    **({"pre_dropped_flanks": pre_dropped_flanks} if pre_dropped_flanks else {}),
                    **(
                        {"pre_apc_flat_rows": pre_apc_flat_rows}
                        if pre_apc_flat_rows is not None
                        else {}
                    ),
                    **({"pre_swap_rows": pre_swap_rows} if pre_swap_rows is not None else {}),
                    **({"pre_diff_rows": pre_diff_rows} if pre_diff_rows is not None else {}),
                    **({"track_coverage": False} if not track_cov else {}),
                    **(
                        {
                            "processing_pairs": processing_pairs,
                            "processing_pair_weight": pair_options["weight"],
                            "processing_pair_logit_weight": pair_options.get("logit_weight", 0.0),
                            "processing_pair_selection_weight": pair_options.get(
                                "selection_weight", 0.0
                            ),
                            "processing_pair_margin": pair_options.get("margin", 0.0),
                        }
                        if pair_pool is not None
                        else {}
                    ),
                    **(
                        {
                            "apc_contrasts": apc_contrasts,
                            "apc_contrast_options": apc_options,
                        }
                        if apc_pool is not None
                        else {}
                    ),
                    **(
                        {
                            "allele_swap_groups": allele_swap_groups,
                            "allele_swap_weight": float(allele_swap_options["weight"]),
                            "allele_swap_temperature": float(
                                allele_swap_options.get("temperature", 0.5)
                            ),
                        }
                        if allele_swap_pool is not None
                        else {}
                    ),
                    **(
                        {
                            "allele_diff_pairs": allele_diff_pairs,
                            "allele_diff_weight": float(allele_diff_options["weight"]),
                            "allele_diff_beta": float(allele_diff_options.get("beta", 0.5)),
                        }
                        if allele_diff_pool is not None
                        else {}
                    ),
                    **extra_step_options,
                }
                if (
                    is_cuda_dev
                    and not vram_probed
                    and not _env_mb_pinned
                    and auto_micro_max_rows is not None
                    and os.environ.get("PRESTO_DISABLE_VRAM_PROBE", "").strip() != "1"
                ):
                    vram_probed = True
                    _probe_amp = (
                        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if bool(control(training, "amp_bfloat16"))
                        else contextlib.nullcontext()
                    )
                    _probed_cap, _probe_info = probe_micro_batch_max_rows(
                        model,
                        step_rows,
                        scales,
                        device,
                        analytic_cap=auto_micro_max_rows,
                        amp_ctx=_probe_amp,
                    )
                    if _probe_info.get("probed"):
                        logging.info(
                            "vram-probe: probe_rows=%d work=%.1f peak_alloc=%.2fGB "
                            "mb_per_work=%.2f non_torch=%.2fGB -> "
                            "auto_micro_max_rows=%d (analytic=%d)",
                            int(_probe_info.get("probe_rows", 0)),
                            float(_probe_info.get("probe_work", 0.0)),
                            float(_probe_info.get("peak_alloc_gb", 0.0)),
                            float(_probe_info.get("mb_per_row", 0.0)),
                            float(_probe_info.get("non_torch_gb", 0.0)),
                            _probed_cap,
                            auto_micro_max_rows,
                        )
                        auto_micro_max_rows = _probed_cap
                if (
                    is_cuda_dev
                    and not hot_modules_compiled
                    and (
                        bool(control(training, "compile_hot_modules"))
                        or os.environ.get("PRESTO_COMPILE_HOT_MODULES", "").strip() == "1"
                    )
                    and os.environ.get("PRESTO_DISABLE_COMPILE", "").strip() != "1"
                    and hasattr(model, "compile_hot_submodules")
                ):
                    hot_modules_compiled = True
                    _compiled_mods = model.compile_hot_submodules(dynamic=True)
                    logging.info(
                        "torch-compile: compiled %d hot submodules: %s",
                        len(_compiled_mods),
                        ", ".join(_compiled_mods),
                    )
                step = None
                for _oom_attempt in range(5):
                    try:
                        with prepared_batch_context(model, prepared_batch):
                            call_kwargs = dict(step_kwargs)
                            if auto_micro_max_rows is not None:
                                call_kwargs["micro_batch_max_rows"] = auto_micro_max_rows
                            step = train_step(
                                model,
                                optimizer,
                                step_rows,
                                scales,
                                **call_kwargs,
                            )
                        break
                    except torch.OutOfMemoryError:
                        if not is_cuda_dev or _oom_attempt >= 4:
                            raise
                        optimizer.zero_grad(set_to_none=True)
                        prepared_batch = None
                        torch.cuda.empty_cache()
                        prev_cap = auto_micro_max_rows or len(step_rows)
                        auto_micro_max_rows = next_oom_backoff_rows(
                            prev_cap,
                            len(step_rows),
                            factor=0.75,
                            min_rows=32,
                            step=16,
                        )
                        print(
                            f"[oom-backoff] step={next_step_num} OOM at rows={len(step_rows)} "
                            f"cap={prev_cap} -> retrying with micro_batch_max_rows="
                            f"{auto_micro_max_rows}",
                            flush=True,
                        )
                assert step is not None
                if ev_gpu_end is not None:
                    ev_gpu_end.record()
                if pair_pool is not None:
                    state["processing_pair_draws"].append(
                        [b.observation_id for _, b in processing_pairs]
                    )
                if ema is not None:
                    ema.update(model)
                _accumulate_coverage(coverage, step)
                exposures.update(step["counts"])
                epoch_exposures.update(step["counts"])
                state["exposures"] = dict(exposures)
                state["epoch_exposures"] = dict(epoch_exposures)
                state["position"] += len(selected)
                state["epoch_losses"].append(step["loss"])
                state["steps"] += 1
                _cur_step = state["steps"]
                _el = elapsed_before + (time.monotonic() - start_time)
                _cur_lr = float(optimizer.param_groups[0]["lr"])
                _cur_gn = step.get("grad_norm")
                _step_wall_ms = (time.perf_counter() - t_step_wall_0) * 1000.0
                step_wait_ms_hist.append(step_wait_ms)
                step_wall_ms_hist.append(_step_wall_ms)
                if len(step_wait_ms_hist) > 100:
                    del step_wait_ms_hist[:-100]
                    del step_wall_ms_hist[:-100]
                _lp_step = step.get("loss_parts") or {}
                for _rk in (
                    "raw_fam_elution",
                    "raw_fam_affinity",
                    "raw_fam_stability",
                    "raw_fam_tcell",
                    "elution_listwise_loss",
                    "quant_pairwise_rank_loss",
                    "apc_quant_loss",
                    "apc_selectivity_loss",
                ):
                    _rv = _lp_step.get(_rk)
                    if isinstance(_rv, (int, float)) and math.isfinite(_rv):
                        _buf = roll25_hist.setdefault(_rk, [])
                        _buf.append(float(_rv))
                        if len(_buf) > 25:
                            del _buf[:-25]
                if _cur_step == 1 or _cur_step % 25 == 0:
                    _gpu_ms = 0.0
                    if ev_gpu_start is not None and ev_gpu_end is not None:
                        ev_gpu_end.synchronize()
                        _gpu_ms = float(ev_gpu_start.elapsed_time(ev_gpu_end))
                        step_gpu_ms_hist.append(_gpu_ms)
                        if len(step_gpu_ms_hist) > 20:
                            del step_gpu_ms_hist[:-20]
                    _avg_wait_ms = sum(step_wait_ms_hist) / max(1, len(step_wait_ms_hist))
                    _avg_wall_ms = sum(step_wall_ms_hist) / max(1, len(step_wall_ms_hist))
                    _gpu_util_pct = (
                        round(min(100.0, 100.0 * _gpu_ms / max(1e-3, _step_wall_ms)), 1)
                        if _gpu_ms > 0.0
                        else 0.0
                    )
                    _recent = state["epoch_losses"][-100:]
                    _rmean = sum(_recent) / len(_recent) if _recent else step["loss"]
                    _vram_gb = 0.0
                    if is_cuda_dev:
                        _vram_raw = torch.cuda.max_memory_allocated(device) / (1024**3)
                        lifetime_peak_vram_gb = max(lifetime_peak_vram_gb, _vram_raw)
                        last_win_vram_gb = _vram_raw
                        _vram_gb = round(_vram_raw, 2)
                        torch.cuda.reset_peak_memory_stats(device)
                    _telem_row = {
                        "step": _cur_step,
                        "loss": float(step["loss"]),
                        "loss_ma100": float(_rmean),
                        "loss_parts": {
                            k: float(v)
                            for k, v in (step.get("loss_parts") or {}).items()
                            if isinstance(v, (int, float))
                        },
                        "roll25": {
                            k: round(sum(vals) / len(vals), 5)
                            for k, vals in roll25_hist.items()
                            if vals
                        },
                        **(
                            {
                                "otf_curriculum": {
                                    "k_uniform": int(eff_k_uniform),
                                    "k_hard": int(eff_k_hard),
                                    **{k: round(float(v), 4) for k, v in _hnm_stats.items()},
                                }
                            }
                            if otf_decoy_sampler is not None
                            else {}
                        ),
                        "lr": _cur_lr,
                        "grad_norm": None if _cur_gn is None else float(_cur_gn),
                        "elapsed_s": round(_el, 2),
                        "cum_s_per_step": round(_el / max(1, _cur_step), 4),
                        "step_rows": int(sum((step.get("counts") or {}).values())),
                        "total_rows_seen": int(sum(exposures.values())),
                        "vram_gb": _vram_gb,
                        "vram_peak_gb": round(lifetime_peak_vram_gb, 2),
                        "micro_batch_max_rows": auto_micro_max_rows,
                        "prefetch_enabled": bool(prefetcher is not None),
                        "prep_wait_ms_ma": round(_avg_wait_ms, 2),
                        "step_wall_ms_ma": round(_avg_wall_ms, 2),
                        "gpu_step_ms": round(_gpu_ms, 2),
                        "gpu_busy_pct": _gpu_util_pct,
                        "counts": dict(step.get("counts") or {}),
                    }
                    with (output_dir / "telemetry.jsonl").open("a", encoding="utf-8") as _tf:
                        _tf.write(json.dumps(_telem_row, sort_keys=True) + "\n")
                if _cur_step in (1, 10, 25) or _cur_step % 100 == 0:
                    _recent = state["epoch_losses"][-100:]
                    _rmean = sum(_recent) / len(_recent) if _recent else step["loss"]
                    _tgt = f"/{training['max_steps']}" if training.get("max_steps") else ""
                    _gn_str = f" gnorm={_cur_gn:.2f}" if _cur_gn is not None else ""
                    _avg_wait_ms = sum(step_wait_ms_hist) / max(1, len(step_wait_ms_hist))
                    _avg_wall_ms = sum(step_wall_ms_hist) / max(1, len(step_wall_ms_hist))
                    _gpu_str = ""
                    if is_cuda_dev:
                        if _cur_step == 1 or _cur_step % 25 == 0:
                            _vram_now = last_win_vram_gb
                        else:
                            _vram_now = torch.cuda.max_memory_allocated(device) / (1024**3)
                            lifetime_peak_vram_gb = max(lifetime_peak_vram_gb, _vram_now)
                        _vram_txt = f"vram={_vram_now:.1f}/{lifetime_peak_vram_gb:.1f}GB"
                        if step_gpu_ms_hist:
                            _avg_gpu_ms = sum(step_gpu_ms_hist) / len(step_gpu_ms_hist)
                            _busy_pct = min(100.0, 100.0 * _avg_gpu_ms / max(1e-3, _avg_wall_ms))
                            _gpu_str = (
                                f" wait={_avg_wait_ms:.1f}ms gpu_busy={_busy_pct:.0f}% {_vram_txt}"
                            )
                        else:
                            _gpu_str = f" wait={_avg_wait_ms:.1f}ms {_vram_txt}"
                    print(
                        f"modular step={_cur_step}{_tgt} loss={_rmean:.4f} "
                        f"lr={_cur_lr:.2e}{_gn_str} "
                        f"s/step={_el / max(1, _cur_step):.2f}{_gpu_str} elapsed={_el:.0f}s",
                        flush=True,
                    )
                if validation_interval and state["steps"] % validation_interval == 0:
                    state["validation_pending"] = True
                if state["steps"] % training["checkpoint_every_steps"] == 0:
                    snapshot()
                if validation_interval and state["steps"] % validation_interval == 0:
                    break
                if prefetcher is not None and prefetcher.pending_count() == 0:
                    _refill_prefetch(in_flight=0)
        finally:
            if prefetcher is not None:
                prefetcher.close()
        if (
            schedule
            and not state.get("validation_pending", False)
            and state["position"] < len(order)
            and (training["max_steps"] is None or state["steps"] < training["max_steps"])
            and segment_for(schedule, state["steps"]) != state["segment"]
        ):
            # A schedule boundary discards the unconsumed order; it is rebuilt with the
            # new segment's weights from the restored sampler RNG (not a validation event).
            state.update(order=[], position=0)
            continue
        complete_epoch = state["position"] == len(order)
        budget_done = (complete_epoch and epoch == training["max_epochs"]) or (
            training["max_steps"] is not None and state["steps"] >= training["max_steps"]
        )
        if validation_interval and not budget_done and state["steps"] % validation_interval:
            # Reaching a data epoch is not a validation event in step-cadence mode.
            state.update(epoch=epoch + 1, order=[], position=0)
            continue
        with ema.swap(model) if ema is not None else contextlib.nullcontext():
            validation_metrics, validation_records = evaluate(
                model, index, validation, scales, batch_size=training["batch_size"]
            )
        selection_report = None
        if control(training, "selection_metric") == "within_assay_allele_spearman":
            score, selection_report = assay_allele_spearman_score(
                validation_records,
                control(training, "selection_spearman_endpoints"),
                control(training, "selection_min_cell_rows"),
                config.mhc_classes,
            )
        elif control(training, "selection_metric") == "within_study_spearman":
            score, selection_report = spearman_score(
                validation_records,
                control(training, "selection_spearman_endpoints"),
                control(training, "selection_min_cell_rows"),
            )
        else:
            selection_options = (
                {
                    "records": validation_records,
                    "selection_tcell_tracks": training["selection_tcell_tracks"],
                }
                if training["selection_reduction"] == "tcell_track_study_mean"
                else {"records": validation_records}
                if training["selection_reduction"] in {"study_mean", "class_study_mean"}
                else {}
            )
            score = _selection_score(
                validation_metrics,
                model,
                training["selection_endpoint"],
                training["selection_reduction"],
                **selection_options,
            )
        if score is None:
            # A declared training-only diagnostic selects its last executed update.
            improved = True
        else:
            improved = score < state["best"]
        if improved:
            state["best"] = score if score is not None else state["best"]
            state["best_epoch"], state["stale"] = epoch, 0
            with ema.swap(model) if ema is not None else contextlib.nullcontext():
                save_checkpoint(
                    output_dir / "selected.pt",
                    model,
                    scales,
                    optimizer=optimizer,
                    metadata={
                        **initial_metadata,
                        "epoch": epoch,
                        "steps": state["steps"],
                        **(
                            {
                                "processing_pair_training": {
                                    "options": pair_options,
                                    "pool": pair_pool.counts,
                                    "draw_steps": len(state["processing_pair_draws"]),
                                }
                            }
                            if pair_pool is not None
                            else {}
                        ),
                        **(
                            {
                                "apc_contrast_training": {
                                    "options": apc_options,
                                    "pool": apc_pool.counts,
                                    "draw_steps": state["steps"],
                                }
                            }
                            if apc_pool is not None
                            else {}
                        ),
                        **(
                            {
                                "synthetic_negative_training": {
                                    "options": synth_neg_options,
                                    "counts": dict(synth_neg_layerer.counts),
                                    "draw_steps": state["steps"],
                                }
                            }
                            if synth_neg_layerer is not None
                            else {}
                        ),
                        "coverage": coverage,
                        "selection_metric": score,
                        **(
                            {"selection_reduction": training["selection_reduction"]}
                            if training["selection_reduction"] in {"study_mean", "class_study_mean"}
                            else {}
                        ),
                        **({"weights": "ema"} if ema is not None else {}),
                        **({"selection_cells": selection_report} if selection_report else {}),
                    },
                )
            state["selected_bytes"] = (output_dir / "selected.pt").read_bytes()
        else:
            state["stale"] += 1
        history.append(
            {
                "epoch": epoch,
                "steps": state["steps"],
                "training_loss": sum(state["epoch_losses"]) / len(state["epoch_losses"]),
                "validation": validation_metrics,
                "selected": improved,
                "complete_epoch": complete_epoch,
                "label_exposures": dict(epoch_exposures),
                **(
                    {"learning_rate": optimizer.param_groups[0]["lr"]}
                    if lr_schedule is not None
                    else {}
                ),
                **({"selection": selection_report} if selection_report else {}),
            }
        )
        _json(output_dir / "history.json", history)
        print(
            f"modular epoch={epoch} steps={state['steps']} "
            f"loss={history[-1]['training_loss']:.6f} validation={score}",
            flush=True,
        )
        state["last_epoch"] = epoch
        if validation_interval:
            state["validation_pending"] = False
        if budget_done or (
            epoch >= training["min_epochs"] and state["stale"] >= training["patience"]
        ):
            state["phase"] = "evaluation"
        else:
            state.update(epoch_losses=[], epoch_exposures={})
            if complete_epoch:
                state.update(epoch=epoch + 1, order=[], position=0)
        snapshot()
    with ema.swap(model) if ema is not None else contextlib.nullcontext():
        save_checkpoint(
            output_dir / "last.pt",
            model,
            scales,
            optimizer=optimizer,
            metadata={
                **initial_metadata,
                "epoch": state["last_epoch"],
                "steps": state["steps"],
                "coverage": coverage,
                **({"weights": "ema"} if ema is not None else {}),
            },
        )
    # Recover the selection committed with this snapshot, even if a crash left a newer file.
    if state["selected_bytes"] is None:
        raise ValueError("evaluation phase has no selected checkpoint")
    atomic_bytes(output_dir / "selected.pt", state["selected_bytes"])
    if on_checkpoint is not None:
        on_checkpoint(output_dir, int(state.get("steps", 0)), model, scales)
    selected, scales, payload = load_checkpoint(output_dir / "selected.pt", device=device)
    metrics, overall_losses, evaluation_populations = {}, {}, {}
    aux_all = set()
    if pair_pool is not None:
        aux_all.update(pair_pool.auxiliary_indices)
    if apc_pool is not None:
        aux_all.update(apc_pool.auxiliary_indices)
    for split in ("train", "validation", "test"):
        indices, evaluation_populations[split] = evaluation_indices(
            index,
            split,
            training,
            auxiliary_indices=aux_all,
        )
        metrics[split], records = cached_evaluation(
            output_dir,
            split,
            {
                "contract_sha256": digest(contract),
                "selected_sha256": file_sha256(output_dir / "selected.pt"),
                "split": split,
            },
            lambda indices=indices: evaluate(
                selected, index, indices, scales, batch_size=training["batch_size"]
            ),
        )
        _jsonl(output_dir / f"{split}-predictions.jsonl", records)
        assay = [row["loss"] for row in records if "identity_task" not in row]
        identity = [row["loss"] for row in records if "identity_task" in row]
        assay_mean = sum(assay) / len(assay) if assay else None
        identity_mean = sum(identity) / len(identity) if identity else None
        overall_losses[split] = {
            "assay_observation_mean": assay_mean,
            "identity_label_mean": identity_mean,
            "combined": (
                assay_mean + training["identity_weight"] * (identity_mean or 0.0)
                if assay_mean is not None
                else identity_mean
            ),
        }
    # Qualification requires scientific gates beyond these software/training reports.
    selected_coverage = payload["metadata"]["coverage"]
    intentionally_inactive: set[str] = set()
    if selected.config.tcell_tracks:
        if selected.config.tcell_ordinal_loss_weight == 0:
            intentionally_inactive.update(
                selected.tcell_assay_layer.dependencies(ordinal=True)
                - selected.tcell_assay_layer.dependencies(ordinal=False)
            )
        if getattr(selected.config, "tcell_staged", False):
            # Under tcell_staged=True, positivity is routed through tcell_staged_head;
            # rare legacy tcell_assay_layer factor embeddings may see zero ordinal draws
            # in shorter/early checkpoints even though all tracks are trained in staged head.
            intentionally_inactive.update(
                f"tcell_assay_layer.{pname}"
                for pname, _ in selected.tcell_assay_layer.named_parameters()
                if pname.startswith("factors.")
            )
    unsupported = [
        name
        for name, evidence in selected_coverage.items()
        if not evidence["gradient_and_update_steps"]
        and name not in selected.frozen_parameters
        and name not in intentionally_inactive
    ]
    features = feature_report(selected)
    missing_features = {
        name: value["exposed_without_update"]
        for name, value in features.items()
        if value["exposed_without_update"]
    }
    missing_auxiliaries = [
        f"peptide_source:{category}"
        for category, values in selected.source_label_support.items()
        if "peptide_source" in config.identity_tasks and not values
    ]
    assay_support = selected.assay_capabilities()
    missing_assays = [
        key for key, value in assay_support.items() if value["status"] == "random/untrained"
    ]
    tcell_support = selected.tcell_capabilities()
    missing_tcell = [
        key
        for key, value in tcell_support.items()
        if value["status"] == "random/untrained"
        or (
            selected.config.tcell_ordinal_loss_weight > 0
            and value["conditional_ordinal_status"] == "random/untrained"
        )
    ]
    coverage_gate = {
        "status": "failed"
        if unsupported or missing_features or missing_auxiliaries or missing_assays or missing_tcell
        else "passed",
        "untrained_assay_tracks": missing_assays,
        "untrained_tcell_tracks": missing_tcell,
        "untrained_parameters": unsupported,
        "intentionally_inactive_parameters": sorted(intentionally_inactive),
        "exposed_features_without_updates": missing_features,
        "policy": training["coverage_policy"],
        "exception_reason": training["coverage_exception_reason"],
        "untrained_auxiliary_outputs": missing_auxiliaries,
        "frozen_dependencies_with_inherited_support": sorted(selected.frozen_parameters),
    }
    summary = {
        "metrics": metrics,
        "overall_losses": overall_losses,
        "evaluation_populations": evaluation_populations,
        "elapsed_seconds": elapsed_before + time.monotonic() - start_time,
        "steps": state["steps"],
        "selected_epoch": state["best_epoch"],
        "training_exposures": dict(exposures),
        "unique_training_labels": admission["training_labels"],
        "support": selected.support,
        "assay_tracks": assay_support,
        "tcell_tracks": tcell_support,
        "untrained_selected_parameters": unsupported,
        "coverage_gate": coverage_gate,
        "qualification": "not_qualified",
        "test_policy": training["test_policy"],
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None,
    }
    if pair_pool is not None:
        summary["processing_pair_training"] = {
            "options": pair_options,
            "pool": pair_pool.counts,
            "draw_steps": len(state["processing_pair_draws"]),
            "draws_by_class": {
                cls: len(state["processing_pair_draws"]) * pair_options["pairs_per_class"]
                for cls in ("I", "II")
            },
            "draw_ids": "processing-pair-draws.json",
        }
        _json(output_dir / "processing-pair-draws.json", state["processing_pair_draws"])
    if apc_pool is not None:
        summary["apc_contrast_training"] = {
            "options": apc_options,
            "pool": apc_pool.counts,
            "draw_steps": state["steps"],
        }
    if synth_neg_layerer is not None:
        summary["synthetic_negative_training"] = {
            "options": synth_neg_options,
            "counts": dict(synth_neg_layerer.counts),
            "draw_steps": state["steps"],
        }
    if otf_decoy_sampler is not None:
        summary["on_the_fly_elution_decoys"] = {
            "options": otf_decoy_options,
            "counts": dict(otf_decoy_sampler.counts),
            "draw_steps": state["steps"],
        }
    _json(output_dir / "summary.json", summary)
    _json(
        output_dir / "coverage.json",
        {
            "all_steps": coverage,
            "selected": selected_coverage,
            "input_features": features,
            "parameter_elements": parameter_report(selected),
        },
    )
    complete_run(output_dir, contract)
    _check_coverage_result(summary)
    return summary


class CoverageGateError(ValueError):
    """A completed run whose required training-coverage gate failed."""


def _check_coverage_result(summary):
    gate = summary["coverage_gate"]
    if gate["status"] == "failed" and gate["policy"] == "required":
        raise CoverageGateError(
            "training coverage gate failed; inspect summary.json and coverage.json"
        )


def _metric_table(summary):
    lines = [
        "| Split | Endpoint | N | Loss | Exact RMSE | Spearman | Pearson | AUROC | AUPRC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, endpoints in summary["metrics"].items():
        for endpoint, metrics in endpoints.items():
            exact = metrics.get("exact", {})
            binary = exact.get("binding_at_500_nM", metrics)
            values = (
                metrics["n"],
                metrics["loss"],
                exact.get("rmse"),
                exact.get("spearman"),
                exact.get("pearson"),
                binary.get("auroc"),
                binary.get("auprc"),
            )
            cells = ["—" if value is None else f"{value:.6g}" for value in values]
            lines.append(f"| {split} | {endpoint} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _agent(args):
    return getattr(args, "agent", None) or os.environ.get("PRESTO_AGENT") or "unspecified"


def _register_run(index, output, args, registry):
    if output.exists():
        raise ValueError("experiment directory already exists; choose a fresh registered run")
    git_state = registry.capture_git_state()
    output = registry.initialize_experiment_dir(
        out_dir=str(output),
        slug="modular-model-fit",
        title="Modular directly supervised fit",
        source_script="training/modular_run.py",
        agent_label=_agent(args),
        metadata={
            "dataset_contract": index.manifest["sources"],
            "training": index.manifest.get("training", {}),
            "tested": ["one declared modular source/subset contract"],
        },
        git_state=git_state,
    )
    # Freeze an executable manifest with absolute input references and exact hashes.
    # A replay creates a fresh experiment directory rather than overwriting evidence.
    frozen = json.loads(json.dumps(index.manifest))
    for source, source_path in zip(frozen["sources"], index.source_paths, strict=True):
        source["path"] = str(source_path)
    if frozen.get("pretrained"):
        frozen["pretrained"]["path"] = str(
            (index.manifest_path.parent / frozen["pretrained"]["path"]).resolve()
        )
    frozen_path = output / "reproduce" / "source-manifest.json"
    _json(frozen_path, frozen)
    _json(
        output / "reproduce" / "manifest-origin.json",
        {
            "original_path": str(index.manifest_path),
            "original_sha256": index.manifest_sha256,
            "frozen_sha256": file_sha256(frozen_path),
            "change": (
                "make source and pretrained paths absolute; model/data/training contracts unchanged"
            ),
        },
    )
    index = ObservationIndex(frozen_path)
    registry.write_reproducibility_bundle(
        out_dir=output,
        source_script="training/modular_run.py",
        argv=[
            "-m",
            "presto.cli.main",
            "train",
            "unified",
            "--model-kind",
            "modular",
            "--observations-manifest",
            str(frozen_path),
            "--device",
            getattr(args, "device", None) or "cpu",
            "--agent",
            _agent(args),
        ],
        git_state=git_state,
    )
    source_root = Path(__file__).resolve().parent.parent
    for path in SOURCE_FILES:
        target = output / "reproduce" / "source" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / path, target)
    return index


def run_manifest(args):
    """Dispatch from both canonical CLIs; modular settings live in the frozen manifest."""
    allowed = {
        "model_kind",
        "observations_manifest",
        "modular_preflight",
        "modular_resume",
        "run_dir",
        "device",
        "agent",
    }
    explicit = set(getattr(args, "_explicit_cli_dests", ()) or ())
    if explicit - allowed - {"func", "command", "train_command"}:
        raise ValueError(
            "modular training settings belong in the manifest, not legacy CLI flags: "
            + ", ".join(sorted(explicit - allowed))
        )
    if not getattr(args, "observations_manifest", None):
        raise ValueError("modular model requires --observations-manifest")
    resume = getattr(args, "modular_resume", False)
    if resume and (not getattr(args, "run_dir", None) or getattr(args, "modular_preflight", False)):
        raise ValueError("modular resume requires --run-dir and cannot be combined with preflight")
    index = ObservationIndex(args.observations_manifest)
    _, _, _, admission = preflight(index)
    if getattr(args, "modular_preflight", False):
        print(json.dumps(admission, indent=2, sort_keys=True))
        return admission
    from ..scripts import experiment_registry as registry

    agent = _agent(args)
    output = (
        Path(args.run_dir).resolve()
        if getattr(args, "run_dir", None)
        else registry.default_experiment_dir(slug="modular-model-fit", agent_label=agent)
    )
    root = registry.EXPERIMENTS_ROOT.resolve()
    if output.parent != root or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}_\d{4}_[a-z0-9_]+_[a-z0-9-]+", output.name
    ):
        raise ValueError("modular fits must use a timestamped top-level experiments directory")
    if resume:
        origin_path = output / "reproduce" / "manifest-origin.json"
        if not origin_path.exists():
            raise ValueError("resume requires an existing registered modular experiment")
        origin = json.loads(origin_path.read_text())
        if index.manifest_sha256 not in (origin["original_sha256"], origin["frozen_sha256"]):
            raise ValueError("resume manifest differs from the registered original/frozen manifest")
        frozen_path = output / "reproduce" / "source-manifest.json"
        if file_sha256(frozen_path) != origin["frozen_sha256"]:
            raise ValueError("frozen registered manifest changed")
        source_root = Path(__file__).resolve().parent.parent
        for name in SOURCE_FILES:
            if file_sha256(source_root / name) != file_sha256(
                output / "reproduce" / "source" / name
            ):
                raise ValueError(f"registered resume implementation changed: {name}")
        index = ObservationIndex(frozen_path)
        _json(
            output / "reproduce" / f"resume-attempt-{time.time_ns()}.json",
            {
                "manifest": str(frozen_path),
                "resume_snapshot_sha256": file_sha256(output / "resume.pt"),
                "device": getattr(args, "device", None) or "cpu",
            },
        )
    else:
        index = _register_run(index, output, args, registry)
    device = getattr(args, "device", None) or "cpu"
    gate_error = None
    try:
        summary = fit_index(index, output, device=device, resume=resume)
    except Exception as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        _json(output / "failures" / f"{time.time_ns()}.json", failure)
        if not (output / "failure.json").exists():
            _json(output / "failure.json", failure)
        if not isinstance(error, CoverageGateError):
            raise
        # The fit finished and wrote its summary; close it out, then surface the gate.
        gate_error = error
        summary = json.loads((output / "summary.json").read_text())
    narrative = (
        "# Modular directly supervised fit\n\n"
        f"Agent: {agent}. Python: `{sys.version.split()[0]}`. Device: `{device}`.\n\n"
        "## Frozen contract\n\n"
        "See `reproduce/launch.json`, `reproduce/source-manifest.json`, `resolved-config.json` "
        "and `admission.json` for source hashes, splits, units, admitted labels "
        "and training settings. "
        "One exact/censored loss per assay observation; one binary loss per observation bag; "
        "identity CE has separately declared replay. "
        "No generated labels are added by the trainer.\n\n"
        "## Results and decision\n\n"
        "`summary.json` contains train/validation/test metrics, endpoint support, "
        "runtime and coverage. "
        "All three prediction dumps retain the targets needed to recompute metrics. "
        "This run does not automatically qualify a biological endpoint. Compare the prespecified "
        "baseline, memorization and noninferiority gates before promotion.\n\n"
        f"Coverage gate: `{summary['coverage_gate']['status']}` "
        f"(policy `{summary['coverage_gate']['policy']}`). "
        f"Test-use policy: `{summary['test_policy']}`. "
        f"No-test reason: {index.manifest.get('training', {}).get('no_test_reason')}.\n\n"
        "Selected/initial/last checkpoints and optimizer states are local raw artifacts "
        "in this directory. "
        "`coverage.json` separates genuine gradients from parameter movement.\n"
    )
    (output / "README.md").write_text(narrative + "\n" + _metric_table(summary))
    heading = f"\n#### Closure: {output.name}\n"
    with registry.registry_lock():
        existing = (
            registry.REGISTRY_MD.read_text(encoding="utf-8")
            if registry.REGISTRY_MD.exists()
            else ""
        )
        if heading not in existing:
            closure = (
                f"\n#### Closure: {output.name}\n\n"
                f"Agent: {agent}. Results: "
                f"[{output.name}/summary.json]({output.name}/summary.json). "
                f"Selected epoch {summary['selected_epoch']}; {summary['steps']} updates; "
                f"{summary['elapsed_seconds']:.2f} seconds on {device}. "
                "One tested condition; no comparative winner or biological qualification. "
                f"Test policy `{summary['test_policy']}`; reason: "
                f"{index.manifest.get('training', {}).get('no_test_reason')}.\n\n"
                + _metric_table(summary)
            )
            atomic_bytes(registry.REGISTRY_MD, (existing + closure).encode("utf-8"))
    if gate_error is not None:
        raise gate_error
    return summary
