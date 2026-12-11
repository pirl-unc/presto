"""Declared function dependencies for transfer, freezing and training admission."""

from ..data.modular import endpoint_spec, supervised_targets
from ..data.modular_quantitative import quantity_domain

# Core intrinsic thermodynamic/kinetic parameters shared by binding, stability, and elution.
# Excludes optional per-assay-method / td50-only / training-only study offsets so predict()
# on elution or binding never flags unobserved kinetic AssayMethod tokens as untrained.
_BIOPHYSICS_CORE_PREFIXES = (
    "biophysics_core.koff_head.",
    "biophysics_core.kon_head.",
    "biophysics_core.kon_pocket_scale",
    "biophysics_core.coop_head.",
)

# Optional missing-safe conditional residuals on SharedProcessingModule (zero-initialized;
# only receive gradients when training rows explicitly carry TAPBPR / source-abundance /
# subcellular-localization / exogenous-loading annotations).
_OPTIONAL_SHARED_PROCESSING_PREFIXES = (
    "elution_shared.tapbpr_edit_groove.",
    "elution_shared.source_expr_mlp.",
    "elution_shared.source_loc_table",
    "elution_shared.source_loc_tap_escape",
    "elution_shared.exogenous_bypass_logit",
)


def staged_elution_parameters(model):
    """Parameters on the staged elution path: affinity decoder, stability head, processing."""
    names = {
        name
        for name in dict(model.named_parameters())
        if name.startswith(
            (
                "elution_processing.",
                "elution_pathway.",
                "elution_junction.",
                "elution_shared.",
                "elution_flank_cnn.",
                "elution_pmhc_mlp.",
                "elution_pocket_bilinear.",
                "unified_pocket_bilinear.",
                *_BIOPHYSICS_CORE_PREFIXES,
                "elution_mhc_abundance_",
                "qual_binding_allele_offset.",
                "elution_binding_",
                "groove_segment.",
                "groove_topology_emb.",
                "pmhc_topology_emb.",
                "imgt_slot_embedding.",
                "imgt_pocket_cross.",
                "imgt_pocket_allele_encoder.",
                "direct_pocket_bilinear.",
                "groove_self_attn.",
                "groove_self_norm.",
                "groove_self_gate",
                "query_n_anchor.",
                "query_c_anchor.",
                "query_class_emb.",
                "groove_pocket_",
                "groove_geometry.",
                "pmhc_fusion.",
                "pmhc_pfr_mlp.",
                "pmhc_refine.",
                "residue_interaction.",
                "residue_interaction_2.",
                "interaction_ffn.",
                "interaction_ffn_norm.",
                "interaction_self_attn.",
                "interaction_self_norm.",
                "interaction_self_gate",
                "interaction_norm_2.",
                "interaction_anchor_proj.",
                "interaction_anchor_norm.",
                "apm_state.",
            )
        )
        or name.startswith("interaction_norm.")
        or name
        in (
            "elution_affinity_weight",
            "elution_stability_weight",
            "elution_stability_class_weight",
        )
        or (
            model.elution_stability
            and name.startswith(
                (
                    "heads.half_life.",
                    "stability_pocket_bilinear.",
                    "stability_dg_coupling.",
                    "stability_class_offset.",
                )
            )
        )
    }
    if hasattr(model, "register_score"):
        names.update(n for n in dict(model.named_parameters()) if n.startswith("register_score."))
    names.update(model.assay_layer.dependencies(model.config.elution_affinity_endpoint))
    names = {n for n in names if not n.startswith(_OPTIONAL_SHARED_PROCESSING_PREFIXES)}
    return names


def parameter_dependencies(model, target):
    """Conservative full input-domain dependency set, not only a scalar head."""
    cache = getattr(model, "_param_dep_cache", None)
    if cache is not None and target in cache:
        return set(cache[target])
    parameters = dict(model.named_parameters())
    prefixes = {"encoder."}
    exact = set()

    def pmhc(contextual=False, receptor=False):
        prefixes.update(
            (
                "groove_segment.",
                "groove_topology_emb.",
                "pmhc_topology_emb.",
                "imgt_slot_embedding.",
                "imgt_pocket_cross.",
                "imgt_pocket_allele_encoder.",
                "direct_pocket_bilinear.",
                "unified_pocket_bilinear.",
                *_BIOPHYSICS_CORE_PREFIXES,
                "groove_self_attn.",
                "groove_self_norm.",
                "groove_self_gate",
                "query_n_anchor.",
                "query_c_anchor.",
                "query_class_emb.",
                "groove_pocket_",
                "groove_geometry.",
                "pmhc_fusion.",
                "pmhc_pfr_mlp.",
                "pmhc_refine.",
                "residue_interaction.",
                "residue_interaction_2.",
                "interaction_norm.",
                "interaction_norm_2.",
                "interaction_ffn.",
                "interaction_ffn_norm.",
                "interaction_self_attn.",
                "interaction_self_norm.",
                "interaction_self_gate",
                "interaction_anchor_proj.",
                "interaction_anchor_norm.",
            )
        )
        if hasattr(model, "register_score"):
            prefixes.add("register_score.")
        if hasattr(model, "groove_geometry"):
            prefixes.add("groove_geometry.")
        if contextual:
            prefixes.add("context_fusion.")
        for name in model.config.identity_tasks:
            if name.startswith("mhc") or (receptor and name.startswith("tcr")):
                prefixes.add(f"identity_heads.{name}.")
            if contextual and name == "peptide_source":
                prefixes.add(f"identity_heads.{name}.")

    def component(part, domain=None):
        if domain is None:
            name = "ms_score" if part == "ms_response" else f"{part}_score"
            staged = (
                (part == "cellular" and getattr(model, "staged_elution", False))
                or (part == "processing" and hasattr(model, "elution_processing"))
                or (part == "untyped_mhc_nuisance" and hasattr(model, "untyped_mhc_nuisance"))
            )
            if not staged and not hasattr(model, name):
                raise ValueError(f"component is not allocated: {part}")
            if not staged:
                prefixes.add(f"{name}.")
        else:
            if domain not in model.quantity_scores or part not in model.quantity_scores[domain]:
                raise ValueError(f"quantity component is not allocated: {part}:{domain}")
            prefixes.add(f"quantity_scores.{domain}.{part}.")
        if part == "ms_response":
            prefixes.add("ms_fusion.")
            if getattr(model.config, "ms_elution_alkylation_delta", False):
                if target in (
                    "elution_observation",
                    "elution_processing_observation",
                    "untyped_mhc_ms_observation",
                ):
                    prefixes.add("ms_elution_alkylation.")
                else:
                    prefixes.add("ms_elution_alkylation.biophys.")
            if getattr(model.config, "ms_assay_layer", False):
                prefixes.add("ms_assay.")
            if getattr(model.config, "elution_transmission_gating", False):
                prefixes.update(("elution_ms_gate_", "elution_proc_gate_"))
        elif part == "digest":
            if getattr(model.config, "bulk_digest_boundary_only", False):
                prefixes.add("boundary_digest.")
            else:
                prefixes.add("digest_fusion.")
        elif part == "processing":
            prefixes.add("elution_processing.")
            if getattr(model.config, "elution_junction_processing", False):
                prefixes.add("elution_junction.")
            if getattr(model.config, "elution_shared_processing", False):
                prefixes.add("elution_shared.")
            if getattr(model.config, "elution_flank_cnn_w12", False):
                prefixes.add("elution_flank_cnn.")
        elif part == "untyped_mhc_nuisance":
            prefixes.add("untyped_mhc_nuisance.")
        elif part == "cellular":
            pmhc(contextual=True)
            if getattr(model, "staged_elution", False):
                # Context reaches elution through elution_processing, not context_fusion.
                exact.update(staged_elution_parameters(model))
                prefixes.discard("context_fusion.")
        else:
            raise ValueError(f"unsupported component: {part}")

    if target in model.config.identity_tasks:
        prefixes.add(f"identity_heads.{target}.")
    elif target in model.config.endpoints:
        spec = endpoint_spec(target)
        staged = getattr(model, "staged_elution", False) and target == "elution_observation"
        if spec.route in ("pmhc", "cellular", "tcr", "tcr_cellular"):
            pmhc(spec.route != "pmhc", spec.route in ("tcr", "tcr_cellular"))
            if staged:
                prefixes.discard("context_fusion.")
        for part in spec.parts:
            component(part, quantity_domain(target))
        if spec.parts:
            prefixes.add(f"offsets.{target}.")
        elif target == "tcell_response" and model.config.tcell_tracks:
            exact.update(
                model.tcell_assay_layer.dependencies(
                    ordinal=model.config.tcell_ordinal_loss_weight > 0
                )
            )
            if getattr(model.config, "tcell_staged", False):
                exact.update(model.tcell_staged_head.dependencies())
        elif target in getattr(model, "assay_endpoints", ()):
            exact.update(model.assay_layer.dependencies(target))
            if hasattr(model, "direct_pocket_bilinear"):
                prefixes.add("direct_pocket_bilinear.")
            if hasattr(model, "unified_pocket_bilinear"):
                prefixes.add("unified_pocket_bilinear.")
            if hasattr(model, "biophysics_core"):
                prefixes.update(_BIOPHYSICS_CORE_PREFIXES)
            if hasattr(model, "assay_class_offset"):
                for cls_key in (f"{target}__I", f"{target}__II"):
                    if cls_key in model.assay_class_offset:
                        exact.add(f"assay_class_offset.{cls_key}")
        else:
            prefixes.add(f"heads.{target}.")
            if hasattr(model, "biophysics_core") and target in (
                "half_life",
                "koff",
                "kon",
                "td50",
            ):
                prefixes.update(_BIOPHYSICS_CORE_PREFIXES)
                prefixes.update(
                    (
                        f"biophysics_core.kinetic_endpoint_bias.{target}",
                        f"biophysics_core.kinetic_log_scale.{target}",
                        f"biophysics_core.kinetic_class_offset.{target}__",
                    )
                )
                if target == "td50":
                    prefixes.update(
                        (
                            "biophysics_core.tm0_base.",
                            "biophysics_core.tm0_pocket.",
                            "biophysics_core.td50_alpha_raw",
                            "biophysics_core.td50_beta_raw",
                        )
                    )
                if hasattr(model, "unified_pocket_bilinear"):
                    prefixes.add("unified_pocket_bilinear.")
            if target == "half_life" and getattr(model.config, "stability_pocket_bilinear", False):
                prefixes.update(
                    (
                        "stability_pocket_bilinear.",
                        "stability_dg_coupling.",
                        "stability_class_offset.",
                        "stability_method_offset.",
                    )
                )
    elif target.startswith("component:"):
        parts = target.split(":")
        if len(parts) not in (2, 3):
            raise ValueError("component target must name a component and optional domain")
        component(parts[1], parts[2] if len(parts) == 3 else None)
    else:
        raise ValueError(f"unknown dependency target: {target}")
    result = frozenset(
        exact | {name for name in parameters if any(name.startswith(prefix) for prefix in prefixes)}
    )
    cache = getattr(model, "_param_dep_cache", None)
    if cache is None:
        cache = {}
        model._param_dep_cache = cache
    cache[target] = result
    return set(result)


def frozen_output(model, target):
    return parameter_dependencies(model, target) <= model.frozen_parameters


def freeze_dependencies(model, targets):
    """Freeze previously trained functions; no validation claim is created."""
    if any(not isinstance(target, str) for target in targets):
        raise ValueError("freeze targets must be strings")
    targets = tuple(sorted(set(targets)))
    frozen = set().union(*(parameter_dependencies(model, target) for target in targets))
    missing = frozen - model.trained_parameters
    if missing:
        raise ValueError(
            "cannot freeze dependencies without trained support: " + ", ".join(sorted(missing))
        )
    model.frozen_targets = targets
    model.frozen_parameters = frozen
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name not in frozen)
        parameter.grad = None
    for name, support in model.support.items():
        if frozen_output(model, name) and support["status"] != "random/untrained":
            support["status"] = "pretrained_frozen"
        elif support["status"] == "pretrained_frozen":
            support["status"] = "directly_supervised"
            support["validation"] = "requires_requalification_after_finetuning"
    model.train(model.training)
    return {"targets": list(targets), "parameters": sorted(frozen)}


def validate_freezing(model):
    expected = set().union(
        *(parameter_dependencies(model, target) for target in model.frozen_targets)
    )
    actual = {name for name, parameter in model.named_parameters() if not parameter.requires_grad}
    if actual != expected or model.frozen_parameters != expected:
        raise ValueError("parameter freeze flags disagree with declared dependency targets")
    if expected - model.trained_parameters:
        raise ValueError("frozen dependency lacks inherited training support")


def row_has_trainable_loss(model, row):
    return any(not frozen_output(model, target) for target in supervised_targets(row))
