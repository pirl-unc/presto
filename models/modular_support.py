"""Evidence for input columns/categories, distinct from tensor-level training."""

from contextlib import contextmanager

import torch


from ..data.modular import AA, CORECEPTORS, DELIVERY, EXPOSURE_STATES, STATES, identity_vocabulary
from .apc_state import APC_PREFIXES


def tcell_context_feature_names(model) -> list[str]:
    """Return exact ordered feature names matching `model.tcell_context_width`."""
    config = model.config

    def vector(name):
        return [f"{name}:representation:{i}" for i in range(getattr(config, "d_model", 128))]

    def numeric(prefix, items):
        return [f"{prefix}:{name}:{part}" for name in items for part in ("value", "known")]

    source = (
        vector("source_n")
        + vector("source_c")
        + [
            "source_n:known",
            "source_c:known",
            "n_terminus:value",
            "n_terminus:known",
            "c_terminus:value",
            "c_terminus:known",
        ]
    )
    names: list[str] = []
    if model.has_tcr:
        names += vector("full_peptide") + vector("tcr_a") + vector("tcr_b")
    if config.source_context and model.has_cellular:
        names += source
    names += [
        f"{role}:species:{species}" for role in config.context_species for species in config.species
    ]
    for component in config.components:
        names += [f"component:{component}:{state}" for state in STATES]
        if component in config.component_activity_units:
            names += numeric("activity", [component])
    if config.cell_types:
        names += [f"cell_type:{name}" for name in (*config.cell_types, "unknown")]
    for cytokine in config.cytokines:
        names += [f"cytokine:{cytokine}:{state}" for state in EXPOSURE_STATES]
        if cytokine in config.cytokine_dose_units:
            names += [f"cytokine:{cytokine}:log1p_dose", f"cytokine:{cytokine}:dose_known"]
        if cytokine in config.cytokine_duration_features:
            names += [
                f"cytokine:{cytokine}:log1p_duration_hours",
                f"cytokine:{cytokine}:duration_known",
            ]
    for family, configured in (
        ("pathway", config.processing_pathways),
        ("intervention", config.interventions),
    ):
        names += [f"{family}:{name}:{state}" for name in configured for state in EXPOSURE_STATES]
    for name in sorted(config.ordinal_scales):
        names += [
            f"ordinal:{name}:{level}" for level in (*config.ordinal_scales[name].levels, "unknown")
        ]
    if model.has_cellular:
        names += [f"delivery:{value}" for value in DELIVERY]
    if model.shared_has_coreceptor:
        names += [f"coreceptor:{value}" for value in CORECEPTORS]
    for name in config.auxiliary_context:
        if name != "mhc_pairing":
            names += [
                f"auxiliary:{name}:{value}"
                for value in identity_vocabulary(
                    name,
                    config.species,
                    config.source_categories,
                )
            ]
    if not model.shared_has_coreceptor and model.has_coreceptor:
        names += [f"coreceptor:{value}" for value in CORECEPTORS]
    return names


def feature_layout(model):
    """Name the externally selectable columns and residue embedding rows."""
    config = model.config

    def vector(name):
        return [f"{name}:representation:{i}" for i in range(getattr(config, "d_model", 128))]

    def numeric(prefix, names):
        return [f"{prefix}:{name}:{part}" for name in names for part in ("value", "known")]

    source = (
        vector("source_n")
        + vector("source_c")
        + [
            "source_n:known",
            "source_c:known",
            "n_terminus:value",
            "n_terminus:known",
            "c_terminus:value",
            "c_terminus:known",
        ]
    )
    result = {"encoder.embedding.weight": (0, ["padding", *AA])}
    if model.has_pmhc:
        names = vector("peptide") + vector("mhc1") + vector("mhc2")
        names += [
            f"{role}:species:{species}" for role in ("mhc1", "mhc2") for species in config.species
        ]
        if "mhc_pairing" in config.auxiliary_context:
            names += ["auxiliary:mhc_pairing:matched", "auxiliary:mhc_pairing:mismatched"]
        result["pmhc_fusion.0.weight"] = (1, names)
    staged = hasattr(model, "elution_processing")
    if hasattr(model, "elution_pathway"):
        result["elution_pathway.weight"] = (1, ["processing_class:I", "processing_class:II"])
    if hasattr(model, "elution_junction"):
        result["elution_junction.input.weight"] = (1, model.elution_junction.feature_names())
    if hasattr(model, "elution_shared"):
        result["elution_shared.boundary_input.weight"] = (
            1,
            model.elution_shared.boundary_feature_names(),
        )
        result["elution_shared.length_input.weight"] = (
            1,
            model.elution_shared.length_feature_names(),
        )
        result["elution_shared.register_input.weight"] = (
            1,
            model.elution_shared.register_feature_names(),
        )
        if model.elution_shared.apc_columns:
            result["elution_shared.apc_encoder.weight"] = (
                1,
                model.elution_shared.apc_feature_names(),
            )
    if model.has_context or staged:
        names = []
        if model.has_tcr:
            names += vector("full_peptide") + vector("tcr_a") + vector("tcr_b")
        if config.source_context and model.has_cellular:
            names += source
        names += [
            f"{role}:species:{species}"
            for role in config.context_species
            for species in config.species
        ]
        for component in config.components:
            names += [f"component:{component}:{state}" for state in STATES]
            if component in config.component_activity_units:
                names += numeric("activity", [component])
        if config.cell_types:
            names += [f"cell_type:{name}" for name in (*config.cell_types, "unknown")]
        for cytokine in config.cytokines:
            names += [f"cytokine:{cytokine}:{state}" for state in EXPOSURE_STATES]
            if cytokine in config.cytokine_dose_units:
                names += [f"cytokine:{cytokine}:log1p_dose", f"cytokine:{cytokine}:dose_known"]
            if cytokine in config.cytokine_duration_features:
                names += [
                    f"cytokine:{cytokine}:log1p_duration_hours",
                    f"cytokine:{cytokine}:duration_known",
                ]
        for family, configured in (
            ("pathway", config.processing_pathways),
            ("intervention", config.interventions),
        ):
            names += [
                f"{family}:{name}:{state}" for name in configured for state in EXPOSURE_STATES
            ]
        for name in sorted(config.ordinal_scales):
            names += [
                f"ordinal:{name}:{level}"
                for level in (*config.ordinal_scales[name].levels, "unknown")
            ]
        if model.has_cellular:
            names += [f"delivery:{value}" for value in DELIVERY]
        if model.shared_has_coreceptor:
            names += [f"coreceptor:{value}" for value in CORECEPTORS]
        for name in config.auxiliary_context:
            if name != "mhc_pairing":
                names += [
                    f"auxiliary:{name}:{value}"
                    for value in identity_vocabulary(
                        name,
                        config.species,
                        config.source_categories,
                    )
                ]
        if model.has_context:
            result["context_fusion.0.weight"] = (1, vector("pmhc") + names)
        if staged:
            processing_names = (
                [n for n in names if not n.startswith(APC_PREFIXES)]
                if getattr(model, "harmonized_apc", False)
                else names
            )
            result["elution_processing.0.weight"] = (1, vector("peptide") + processing_names)
            if getattr(model, "harmonized_apc", False):
                result["apm_state.encoder.weight"] = (1, [c[0] for c in model.apm_state.columns])
    if model.has_digest and not getattr(config, "bulk_digest_boundary_only", False):
        names = vector("peptide") + (source if config.source_context else [])
        names += [f"enzyme:{value}" for value in (*config.enzymes, "unknown")]
        names += numeric("preparation", config.preparation_features)
        result["digest_fusion.0.weight"] = (1, names)
    if model.has_ms:
        names = vector("peptide") + numeric("acquisition", config.acquisition_features)
        result["ms_fusion.0.weight"] = (1, names)
    for endpoint, offset in model.offsets.items():
        if offset.covariates is not None:
            result[f"offsets.{endpoint}.covariates.weight"] = (
                1,
                numeric("observation", config.observation_features),
            )
    for name, (axis, labels) in result.items():
        if len(labels) != model.get_parameter(name).shape[axis]:
            raise ValueError(f"input feature layout disagrees with allocated weights: {name}")
    return result


@contextmanager
def feature_inputs(model, *, enforce=False):
    """Observe actual endpoint-masked inputs, or reject untrained active columns."""
    handles = []
    deferred_masks: dict[str, tuple[int, list[torch.Tensor | None]]] = {}
    try:
        for name, (axis, labels) in model.feature_layout.items():
            param = model.get_parameter(name)
            must_check = enforce or not param.requires_grad
            n_labels = len(labels)
            if not must_check:
                # Skip once all non-padding indices have already been observed.
                expected_active = n_labels - (1 if axis == 0 else 0)
                if len(model.exposed_features[name]) >= expected_active:
                    continue
                slot: list[torch.Tensor | None] = [None]
                deferred_masks[name] = (axis, slot)
                module = model.get_submodule(name.rsplit(".", 1)[0])

                def record_async(_module, args, axis=axis, n_labels=n_labels, slot=slot):
                    values = args[0].detach()
                    if axis == 0:
                        buf = slot[0]
                        if buf is None or buf.device != values.device:
                            buf = torch.zeros(n_labels, dtype=torch.bool, device=values.device)
                            slot[0] = buf
                        buf.index_fill_(0, values.reshape(-1).long(), True)
                    else:
                        col_active = values.reshape(-1, n_labels).ne(0).any(0)
                        if slot[0] is None:
                            slot[0] = col_active
                        else:
                            slot[0] = slot[0] | col_active

                handles.append(module.register_forward_pre_hook(record_async))
                continue

            module = model.get_submodule(name.rsplit(".", 1)[0])

            def inspect(_module, args, name=name, axis=axis, labels=labels):
                values = args[0].detach()
                if axis == 0:
                    active = set(values.unique().cpu().tolist()) - {0}
                else:
                    active = set(
                        values.reshape(-1, len(labels))
                        .ne(0)
                        .any(0)
                        .nonzero()
                        .flatten()
                        .cpu()
                        .tolist()
                    )
                missing = active - model.trained_features[name]
                if missing:
                    raise ValueError(
                        "untrained input features: " + ", ".join(labels[i] for i in sorted(missing))
                    )

            handles.append(module.register_forward_pre_hook(inspect))
        yield
    finally:
        for handle in handles:
            handle.remove()
        for name, (axis, slot) in deferred_masks.items():
            mask = slot[0]
            if mask is None:
                continue
            if axis == 0:
                mask[0] = False
            idx_list = mask.nonzero().flatten().cpu().tolist()
            if idx_list:
                model.exposed_features[name].update(idx_list)


def record_feature_updates(model, before):
    pending: list[tuple[str, torch.Tensor]] = []
    for name, (axis, _) in model.feature_layout.items():
        parameter = model.get_parameter(name)
        if parameter.grad is None:
            continue
        # Require a gradient and actual movement on the same weight element.
        evidence = parameter.grad.ne(0) & parameter.detach().ne(before[name])
        pending.append((name, evidence.any(dim=1 - axis)))
    for name, active_mask in pending:
        trained = active_mask.nonzero().flatten().cpu().tolist()
        if trained:
            model.trained_features[name].update(trained)


def feature_report(model):
    report = {}
    for name, (axis, labels) in model.feature_layout.items():
        fixed = {0} if name == "encoder.embedding.weight" else set()
        exposed, trained = model.exposed_features[name], model.trained_features[name]
        report[name] = {
            "axis": axis,
            "trained": [labels[i] for i in sorted(trained)],
            "exposed_without_update": [labels[i] for i in sorted(exposed - trained - fixed)],
            "unobserved": [labels[i] for i in sorted(set(range(len(labels))) - exposed - fixed)],
            "fixed": [labels[i] for i in sorted(fixed)],
        }
    return report


def parameter_report(model):
    """Coordinate update evidence; nonzero updates do not prove identifiability."""
    result = {}
    for name, parameter in model.named_parameters():
        mask = model.trained_elements[name]
        fixed = parameter.shape[1] if name == "encoder.embedding.weight" else 0
        redundant = parameter.numel() // 3 if name.endswith("in_proj_bias") else 0
        result[name] = {
            "elements": parameter.numel(),
            "elements_with_gradient_and_update": int(mask.sum()),
            "complete_history": name in model.element_history_complete,
            "elements_without_recorded_update": parameter.numel() - int(mask.sum()),
            "fixed_padding_elements": fixed,
            "structurally_redundant_key_bias_elements": redundant,
            "frozen": name in model.frozen_parameters,
        }
    return result
