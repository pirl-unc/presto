"""Canonical biological T-cell context mapping from Hitlist / IEDB / CEDAR metadata.

Maps raw immunological metadata (``antigen_format``, ``disease``, ``effector_culture_condition``,
``in_vitro_process_type``, ``effector_cell_name``, ``apc_name``, ``tcell_track``) into Presto's
structured, missing-safe ``Context`` fields:
  - ``delivery``: ``preformed_pmhc`` | ``peptide`` | ``protein`` | ``endogenous`` | ``unknown``
  - ``in_vivo_exposure``: ``infection`` | ``vaccination`` | ``cancer`` | ``autoimmunity`` |
    ``healthy_naive`` | ``allergy_or_transplant`` | ``None``
  - ``culture_protocol``: ``direct_ex_vivo`` | ``in_vitro_restimulated`` | ``in_vitro_primed`` |
    ``clone_or_hybridoma`` | ``None``
  - ``apc_context``: ``none_multimer`` | ``t2_tap_deficient`` | ``modc`` | ``pbmc`` | ``b_lcl`` |
    ``monoallelic_line`` | ``tumor_target`` | ``None``
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .modular import Observation


def infer_tcell_biological_context(
    *,
    tcell_family: str | None = None,
    antigen_format: str | None = None,
    disease: str | None = None,
    in_vivo_process: str | None = None,
    effector_culture: str | None = None,
    in_vitro_process: str | None = None,
    effector_cell: str | None = None,
    apc_name: str | None = None,
    existing_delivery: str = "unknown",
) -> dict[str, str | None]:
    """Infer canonical biological T-cell context fields from raw Hitlist/IEDB/CEDAR strings."""
    fam = str(tcell_family or "").strip().lower()
    afmt = str(antigen_format or "").strip().lower()
    dis = f"{disease or ''} {in_vivo_process or ''}".strip().lower()
    cult = (
        f"{effector_culture or ''} {in_vitro_process or ''} {effector_cell or ''}".strip().lower()
    )
    apc = str(apc_name or "").strip().lower()

    # 1. APC context
    apc_ctx: str | None = None
    if fam == "pmhc_multimer":
        apc_ctx = "none_multimer"
    elif "t2" in apc:
        apc_ctx = "t2_tap_deficient"
    elif "dendritic" in apc or "modc" in apc or apc == "dc":
        apc_ctx = "modc"
    elif "pbmc" in apc:
        apc_ctx = "pbmc"
    elif any(k in apc for k in ("c1r", "k-562", "k562", "721", "hek293", "tisi", "monoallelic")):
        apc_ctx = "monoallelic_line"
    elif any(k in apc for k in ("b cell", "b_cell", "lcl", "lymphoblast")):
        apc_ctx = "b_lcl"
    elif any(k in apc for k in ("melanoma", "tumor", "carcinoma", "cancer")):
        apc_ctx = "tumor_target"

    # 2. Antigen delivery (gates endogenous processing supply!)
    delivery = (
        existing_delivery if existing_delivery and existing_delivery != "unknown" else "unknown"
    )
    if delivery == "unknown":
        if fam == "pmhc_multimer":
            delivery = "preformed_pmhc"
        elif any(k in afmt for k in ("peptide", "synthetic")):
            delivery = "peptide"
        elif any(k in afmt for k in ("protein", "lysate", "recombinant")):
            delivery = "protein"
        elif any(k in afmt for k in ("virus", "viral", "mrna", "dna", "organism", "cell", "tumor")):
            delivery = "endogenous"
        elif apc_ctx == "t2_tap_deficient":
            delivery = "peptide"

    # 3. In-vivo immunological exposure
    exposure: str | None = None
    if dis:
        if any(k in dis for k in ("vaccin", "immuniz", "adjuvant")):
            exposure = "vaccination"
        elif any(
            k in dis
            for k in (
                "melanoma",
                "carcinoma",
                "cancer",
                "tumor",
                "leukemia",
                "lymphoma",
                "sarcoma",
                "glioma",
                "myeloma",
                "neoplasm",
            )
        ):
            exposure = "cancer"
        elif any(
            k in dis
            for k in (
                "diabetes",
                "sclerosis",
                "eae",
                "arthritis",
                "lupus",
                "celiac",
                "narcolepsy",
                "autoimmun",
                "psoriasis",
                "vitiligo",
            )
        ):
            exposure = "autoimmunity"
        elif any(k in dis for k in ("allergy", "pollen", "asthma", "transplant", "graft")):
            exposure = "allergy_or_transplant"
        elif any(
            k in dis
            for k in (
                "covid",
                "sars",
                "hepatitis",
                "hiv",
                "dengue",
                "influenza",
                "ebv",
                "cmv",
                "tuberculosis",
                "chickenpox",
                "zika",
                "malaria",
                "viral",
                "infect",
                "virus",
                "bacter",
            )
        ):
            exposure = "infection"
        elif "healthy" in dis or "naive" in dis or "normal" in dis:
            exposure = "healthy_naive"

    # 4. Effector culture / expansion protocol
    protocol: str | None = None
    if cult:
        if any(k in cult for k in ("direct ex vivo", "ex vivo", "fresh")):
            protocol = "direct_ex_vivo"
        elif any(k in cult for k in ("clone", "hybridoma", "jurkat", "t cell line")):
            protocol = "clone_or_hybridoma"
        elif any(k in cult for k in ("prim", "naive")):
            protocol = "in_vitro_primed"
        elif any(
            k in cult
            for k in ("restimul", "in vitro", "short term", "expanded", "til", "tumor infiltrating")
        ):
            protocol = "in_vitro_restimulated"

    return {
        "delivery": delivery,
        "in_vivo_exposure": exposure,
        "culture_protocol": protocol,
        "apc_context": apc_ctx,
    }


def enrich_tcell_observation_context(
    obs: Observation,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Observation:
    """Populate biological T-cell context fields without overwriting already-set values."""
    if obs.endpoint != "tcell_response":
        return obs
    prov = dict(obs.provenance or {})
    if extra_meta:
        prov.update(extra_meta)
    inferred = infer_tcell_biological_context(
        tcell_family=obs.tcell_track.family if obs.tcell_track is not None else None,
        antigen_format=prov.get("antigen_format"),
        disease=prov.get("disease"),
        in_vivo_process=prov.get("in_vivo_process"),
        effector_culture=prov.get("effector_culture_condition"),
        in_vitro_process=prov.get("in_vitro_process_type"),
        effector_cell=prov.get("effector_cell_raw") or prov.get("effector_name"),
        apc_name=prov.get("apc_name_raw") or prov.get("apc_name") or obs.context.cell_type,
        existing_delivery=obs.context.delivery,
    )
    new_ctx = replace(
        obs.context,
        delivery=str(inferred["delivery"] or obs.context.delivery),
        in_vivo_exposure=(
            obs.context.in_vivo_exposure
            if obs.context.in_vivo_exposure is not None
            else inferred["in_vivo_exposure"]
        ),
        culture_protocol=(
            obs.context.culture_protocol
            if obs.context.culture_protocol is not None
            else inferred["culture_protocol"]
        ),
        apc_context=(
            obs.context.apc_context
            if obs.context.apc_context is not None
            else inferred["apc_context"]
        ),
    )
    return replace(obs, context=new_ctx)
