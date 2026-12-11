"""Canonical modern Presto architecture and training defaults.

Provides a single source of truth for the proven modern Presto configuration
(IMGT-46 groove + DirectPocketBilinear, thermodynamic register pooling, staged
downstream elution with ceiling-0 transmission gating, #1037 MSAssayLayer,
32-d harmonized APC state with 31 APM genes, staged T-cell tracks, and
on-the-fly uniform-length 8-15 Class I / 11-30 Class II elution decoys).

Existing checkpoints loaded via ``PrestoConfig.from_dict()`` retain exact
backward-compatible contract digests; all new experiments should build configs
via ``default_model_config(**overrides)`` and ``default_training_config(**overrides)``.
"""

from __future__ import annotations

from typing import Any

CANONICAL_SPECIES: tuple[str, ...] = (
    "human",
    "mouse",
    "rat",
    "macaque",
    "chimpanzee",
    "cattle",
    "pig",
    "horse",
    "dog",
    "chicken",
)

APM_EXPR_GENES: tuple[str, ...] = (
    "PSMB5",
    "PSMB8",
    "PSMB9",
    "PSMB10",
    "PSME1",
    "PSME2",
    "TAP1",
    "TAP2",
    "TAPBP",
    "TAPBPL",
    "ERAP1",
    "ERAP2",
    "B2M",
    "NLRC5",
    "CALR",
    "CANX",
    "PDIA3",
    "GANAB",
    "SPPL3",
    "IRF2",
    "CIITA",
    "CD74",
    "CTSS",
    "CTSL",
    "CTSB",
    "LGMN",
    "IFI30",
    "HLA-DMA",
    "HLA-DMB",
    "HLA-DOA",
    "HLA-DOB",
)

CANONICAL_CELL_TYPES: tuple[str, ...] = (
    "moDC",
    "ebv_lcl",
    "primary_b_cell",
    "macrophage_monocyte",
    "pbmc_leukocyte",
    "melanoma",
    "carcinoma",
    "hematologic_tumor",
    "glioma_neural_tumor",
    "sarcoma_stromal_tumor",
    "tumor_unspecified",
    "healthy_tissue",
    "monoallelic_host",
    "t_cell_lineage",
)

CANONICAL_CYTOKINES: tuple[str, ...] = (
    "IFNG",
    "IFNA",
    "IFNB",
    "TNFA",
    "IL2",
    "IL4",
    "IL6",
    "IL10",
    "IL12",
    "IL15",
    "GMCSF",
    "TGFB",
)


CANONICAL_ASSAY_TRACKS: tuple[dict[str, str], ...] = (
    {
        "endpoint": "ec50",
        "preparation": "cellular",
        "mechanism": "direct",
        "detector": "fluorescence",
    },
    {
        "endpoint": "ec50",
        "preparation": "purified",
        "mechanism": "direct",
        "detector": "fluorescence",
    },
    {
        "endpoint": "ic50",
        "preparation": "cellular",
        "mechanism": "competitive",
        "detector": "fluorescence",
    },
    {
        "endpoint": "ic50",
        "preparation": "cellular",
        "mechanism": "competitive",
        "detector": "radioactivity",
    },
    {
        "endpoint": "ic50",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "fluorescence",
    },
    {
        "endpoint": "ic50",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "radioactivity",
    },
    {
        "endpoint": "kd",
        "preparation": "cellular",
        "mechanism": "competitive",
        "detector": "fluorescence",
    },
    {
        "endpoint": "kd",
        "preparation": "cellular",
        "mechanism": "competitive",
        "detector": "radioactivity",
    },
    {
        "endpoint": "kd",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "fluorescence",
    },
    {
        "endpoint": "kd",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "radioactivity",
    },
    {
        "endpoint": "kd",
        "preparation": "purified",
        "mechanism": "direct",
        "detector": "radioactivity",
    },
    {
        "endpoint": "kd_via_ec50",
        "preparation": "purified",
        "mechanism": "direct",
        "detector": "fluorescence",
    },
    {
        "endpoint": "kd_via_ic50",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "fluorescence",
    },
    {
        "endpoint": "kd_via_ic50",
        "preparation": "purified",
        "mechanism": "competitive",
        "detector": "radioactivity",
    },
)

CANONICAL_TCELL_TRACKS: tuple[dict[str, str], ...] = (
    {"family": "pmhc_multimer", "response": "qualitative_binding", "method": "multimer_tetramer"},
    {"family": "soluble_factor_release", "response": "ifng_release", "method": "elispot"},
    {"family": "soluble_factor_release", "response": "ifng_release", "method": "ics"},
    {"family": "soluble_factor_release", "response": "ifng_release", "method": "elisa"},
    {"family": "soluble_factor_release", "response": "tnfa_release", "method": "ics"},
    {"family": "soluble_factor_release", "response": "il_2_release", "method": "ics"},
    {"family": "cytotoxicity", "response": "cytotoxicity", "method": "method_51_chromium"},
    {"family": "cytotoxicity", "response": "cytotoxicity", "method": "in_vitro_assay"},
    {
        "family": "activation_or_proliferation",
        "response": "activation",
        "method": "biological_activity",
    },
    {
        "family": "activation_or_proliferation",
        "response": "proliferation",
        "method": "method_3h_thymidine",
    },
    {
        "family": "activation_or_proliferation",
        "response": "degranulation",
        "method": "biological_activity",
    },
    {"family": "activation_or_proliferation", "response": "proliferation", "method": "cfse"},
)

CANONICAL_ENDPOINTS: tuple[str, ...] = (
    "ic50",
    "kd",
    "ec50",
    "kd_via_ic50",
    "kd_via_ec50",
    "koff",
    "kon",
    "half_life",
    "td50",
    "qualitative_binding",
    "elution_observation",
    "elution_processing_observation",
    "untyped_mhc_ms_observation",
    "tcell_response",
    "tcr_binding",
    "tcr_response",
)


def default_model_config(**overrides: Any) -> dict[str, Any]:
    """Return the canonical modern Presto model config dict with optional overrides."""
    cfg: dict[str, Any] = {
        "endpoints": list(CANONICAL_ENDPOINTS),
        "assay_tracks": [dict(t) for t in CANONICAL_ASSAY_TRACKS],
        "tcell_tracks": [dict(t) for t in CANONICAL_TCELL_TRACKS],
        "d_model": 256,
        "n_layers": 4,
        "n_heads": 8,
        "d_ff": 1024,
        "dropout": 0.1,
        "mhc_classes": ["I", "II"],
        "species": list(CANONICAL_SPECIES),
        "context_species": ["apc"],
        "components": list(APM_EXPR_GENES),
        "component_activity_units": {g: "log1p_tpm" for g in APM_EXPR_GENES},
        "cell_types": list(CANONICAL_CELL_TYPES),
        "cytokines": list(CANONICAL_CYTOKINES),
        "source_context": True,
        "interaction_mode": "anchor_v3",
        "groove_segment_embedding": True,
        "groove_topology_embedding": True,
        "groove_cross_chain": True,
        "interaction_cooperativity": True,
        "query_anchor_embedding": True,
        "groove_pocket_pool": True,
        "pmhc_pfr_conditioning": True,
        "pmhc_refine": True,
        "imgt_groove_embedding": True,
        "imgt_pocket_cross": True,
        "imgt_pocket_slot_scheme": "mhcseqs_union46",
        "imgt_pocket_allele_encoder": True,
        "imgt_allele_assay_offset": True,
        "direct_pocket_bilinear": True,
        "direct_pocket_bilinear_shared": True,
        "direct_dg_polarity_aligned": True,
        "register_pooling_mode": "thermodynamic",
        "elution_staging": "affinity_downstream",
        "elution_affinity_endpoint": "ic50",
        "elution_pmhc_residual": True,
        "elution_pocket_bilinear": True,
        "stability_pocket_bilinear": True,
        "elution_transmission_gating": True,
        "elution_pmhc_residual_cap": 0.5,
        "elution_proc_gate_max_scale": 1.0,
        "elution_affinity_grad_scale": 0.55,
        "elution_bag_pooling": "power_norm",
        "elution_bag_norm_power": 0.5,
        "elution_shared_processing": True,
        "elution_junction_processing": True,
        "elution_flank_cnn_w12": True,
        "elution_mhc_abundance": True,
        "class1_overhang_registers": True,
        "monotonic_tpm_gate": True,
        "state_bottleneck": 32,
        "state_mode": "harmonized",
        "ms_assay_layer": True,
        "ms_elution_alkylation_delta": True,
        "class_conditioned_assay_offset": True,
        "tcell_ordinal_loss_weight": 0.0,
        "tcell_staged": True,
        "tcell_class_specific_tcr": True,
        "tcell_register_aligned_supply": True,
        "tcell_thymic_tolerance": True,
        "tcell_class_bias": True,
        "tcell_class_coreceptor": True,
    }
    cfg.update(overrides)
    return cfg


def default_training_config(
    *,
    steps: int = 4000,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    seed: int = 42,
    proteome_parquet: str | None = None,
    excluded_il_keys_path: str | None = None,
    target_otf_sources: list[str] | tuple[str, ...] = (),
    **overrides: Any,
) -> dict[str, Any]:
    """Return the canonical modern Presto training config dict with optional overrides."""
    cfg: dict[str, Any] = {
        "max_steps": int(steps),
        "max_epochs": 1000,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": 1e-4,
        "seed": int(seed),
        "sampling_mode": "weighted_steps",
        "balance_by": ["endpoint", "mhc_class"],
        "stratum_weights": [],
        "lr_schedule": {
            "warmup_steps": min(200, max(20, int(steps) // 20)),
            "decay": "cosine",
            "min_lr_fraction": 0.05,
        },
        "grad_clip_norm": 1.0,
        "amp_bfloat16": True,
        "checkpoint_every_steps": min(500, max(100, int(steps) // 4)),
        "train_evaluation_max_rows": 4096,
        "flank_dropout_prob": 0.10,
        "tcr_raw_l2_weight": 0.025,
        "tcell_tcr_drop_prob": 0.25,
        "ms_elution_delta_l2_weight": 0.002,
        "context_support_policy": "predictive",
        "coverage_policy": "diagnostic",
        "coverage_exception_reason": "Single-class or full-corpus ablation diagnostic.",
        "test_policy": "no_test_training_diagnostic",
        "no_test_reason": (
            "Canonical TEST remains strictly sealed (test_accessed=False) until "
            "all external SoTA targets are beaten on held-out validation."
        ),
    }
    if proteome_parquet is not None:
        cfg["on_the_fly_elution_decoys"] = {
            "proteome_parquet": str(proteome_parquet),
            "excluded_il_keys_path": str(excluded_il_keys_path) if excluded_il_keys_path else None,
            "k_uniform": 2,
            "k_same_protein": 1,
            "class1_lengths": list(range(8, 16)),
            "class2_lengths": list(range(11, 31)),
            "flank_len": 15,
            "target_sources": list(target_otf_sources),
        }
    cfg.update(overrides)
    return cfg


def populate_manifest_vocab_from_index(manifest: dict[str, Any], index: Any) -> dict[str, Any]:
    """Populate a manifest's model vocab (`assay_tracks`, `tcell_tracks`, `interventions`)
    directly from the admitted rows in an ``ObservationIndex``.

    Ensures every observed track/intervention in the index is declared and no undeclared
    or zero-observation track fails preflight (works cleanly for Class I-only, Class II-only,
    and Joint corpora alike).
    """
    import json as _json

    from ..data.assay_measurement import AssayMethod, AssayTrack

    try:
        import orjson as _orjson
    except ImportError:  # pragma: no cover
        _orjson = None

    model_cfg = manifest["model"]
    loads = _orjson.loads if _orjson is not None else _json.loads

    # 0. Observed training endpoints (always include elution_affinity_endpoint when staged)
    obs_eps: set[str] = set()
    for meta in getattr(index, "_metadata_values", ()):
        if getattr(meta, "split", None) == "train" and meta.endpoint != "identity":
            obs_eps.add(meta.endpoint)
    if obs_eps:
        aff_ep = model_cfg.get("elution_affinity_endpoint")
        if aff_ep:
            obs_eps.add(aff_ep)
        model_cfg["endpoints"] = sorted(obs_eps)

    # 1. Observed T-cell tracks (instant from interned ObservationMetadata!)
    obs_tt: dict[tuple[str, str, str], dict[str, str]] = {}
    for meta in getattr(index, "_metadata_values", ()):
        if getattr(meta, "split", None) != "train":
            continue
        tk = getattr(meta, "tcell_track", None)
        if tk and tk.startswith("tcell/"):
            parts = tk.split("/")
            if len(parts) == 4:
                key = (parts[1], parts[2], parts[3])
                obs_tt[key] = {"family": parts[1], "response": parts[2], "method": parts[3]}
    if obs_tt:
        model_cfg["tcell_tracks"] = [obs_tt[k] for k in sorted(obs_tt)]

    # 2. Observed usable assay_tracks from binding Parquet rows + cell context from elution rows
    obs_at: dict[tuple[str, str, str, str], dict[str, str]] = {}
    obs_cells: set[str] = set()
    obs_cyts: set[str] = set()
    obs_intervs: set[str] = set()
    tracked_eps = {"ic50", "kd", "ec50", "kd_via_ic50", "kd_via_ec50"}
    for path, row_arr in getattr(index, "_parquet_rows", {}).items():
        pname = path.name
        if "binding" in pname:
            for i in range(len(row_arr)):
                s = row_arr[i].as_py()
                if '"assay_method":null' in s:
                    continue
                d = loads(s)
                ep = d.get("endpoint")
                am = d.get("assay_method")
                if ep in tracked_eps and isinstance(am, dict):
                    m = AssayMethod(**am)
                    if m.usable:
                        t = AssayTrack(ep, m.preparation, m.mechanism, m.detector)
                        key = (t.endpoint, t.preparation, t.mechanism, t.detector)
                        obs_at[key] = {
                            "endpoint": t.endpoint,
                            "preparation": t.preparation,
                            "mechanism": t.mechanism,
                            "detector": t.detector,
                        }
        elif "elution" in pname or "apc" in pname or "processing" in pname:
            n_rows = len(row_arr)
            ct_stride = max(1, n_rows // 32768)
            for i in range(n_rows):
                s = row_arr[i].as_py()
                has_cy = '"cytokines":{}' not in s
                has_iv = '"interventions":{}' not in s
                has_qc = '"quant_apc_contrast"' in s
                if not has_cy and not has_iv and not has_qc and (i % ct_stride != 0):
                    continue
                d = loads(s)
                ctx = d.get("context") or {}
                ct = ctx.get("cell_type")
                if ct:
                    obs_cells.add(str(ct))
                if has_cy:
                    cy = ctx.get("cytokines")
                    if cy:
                        obs_cyts.update(cy.keys())
                if has_iv:
                    iv = ctx.get("interventions")
                    if iv:
                        obs_intervs.update(iv.keys())
                if has_qc:
                    qc = (d.get("provenance") or {}).get("quant_apc_contrast") or {}
                    for qk in ("control_cytokines", "perturb_cytokines"):
                        qv = qc.get(qk)
                        if isinstance(qv, dict):
                            obs_cyts.update(qv.keys())
                    for qk in ("control_interventions", "perturb_interventions"):
                        qv = qc.get(qk)
                        if isinstance(qv, dict):
                            obs_intervs.update(qv.keys())
    if obs_at:
        model_cfg["assay_tracks"] = [obs_at[k] for k in sorted(obs_at)]
    model_cfg["cell_types"] = sorted(obs_cells)
    model_cfg["cytokines"] = sorted(obs_cyts)
    model_cfg["interventions"] = sorted(obs_intervs)
    return manifest
