"""Decode paired contrast metadata once per row and resolve plans independently of labels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Literal

from .biological_context import map_perturbation_to_context
from .biology_sequences import offline_context_signature
from .modular import MHCInput


@dataclass(frozen=True, slots=True, kw_only=True)
class ContrastArm:
    condition: str
    active: str
    absent: str
    cytokines: str
    incubation: float | None
    temperature: float | None
    ph: float | None
    mhc_ids: tuple[int, ...]

    @classmethod
    def decode(
        cls, row: Mapping[str, Any], side: Literal["A", "B"], catalog_ids: set[int]
    ) -> ContrastArm:
        prefix = "" if side == "A" else "arm_b_"
        ids = row.get(prefix + "mhc_ids") or ()
        # A missing optional list is allowed, a missing entry inside a supplied list is not.
        for mid in ids:
            if mid is None or int(mid) not in catalog_ids:
                raise KeyError(
                    f"Contrast arm {side} references missing mhc_id(s) not in catalog: {mid!r}"
                )
        return cls(
            condition=str(row.get("condition_" + side.lower()) or "").strip(),
            active=str(row.get(prefix + "active_machinery") or ""),
            absent=str(row.get(prefix + "absent_machinery") or ""),
            cytokines=str(row.get(prefix + "cytokines") or ""),
            incubation=_opt_finite_float(row.get(prefix + "incubation_time_min")),
            temperature=_opt_finite_float(row.get(prefix + "temperature_c")),
            ph=_opt_finite_float(row.get(prefix + "ph")),
            mhc_ids=tuple(int(mid) for mid in ids),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ContrastPair:
    """Cache identity includes both ordered arms and never contains a label or peptide."""

    kind: str
    target: str
    mode: str
    a: ContrastArm
    b: ContrastArm

    @classmethod
    def decode(
        cls, row: Mapping[str, Any], type_column: str, catalog_ids: set[int]
    ) -> ContrastPair:
        return cls(
            kind=str(row.get(type_column) or "").strip().lower(),
            target=str(row.get("perturbation_target") or "").strip(),
            mode=str(row.get("perturbation_mode") or "").strip().lower(),
            a=ContrastArm.decode(row, "A", catalog_ids),
            b=ContrastArm.decode(row, "B", catalog_ids),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ContrastPlan:
    mode: str
    interventions: Mapping[str, Any] = field(default_factory=dict)
    cytokines: Mapping[str, Any] = field(default_factory=dict)
    components: Mapping[str, Any] = field(default_factory=dict)
    control_interventions: Mapping[str, Any] = field(default_factory=dict)
    control_cytokines: Mapping[str, Any] = field(default_factory=dict)
    control_components: Mapping[str, Any] = field(default_factory=dict)
    enzyme: str | None = None
    control_enzyme: str | None = None
    has_control_enzyme: bool = False
    preparation: Mapping[str, float] | None = None
    control_preparation: Mapping[str, float] | None = None
    control_mhc: list[dict[str, Any]] | None = None
    endpoint_override: str | None = None


PlanResult = tuple[ContrastPlan | None, str]


def _infer_pert_mode(ctype_s: str, cond_a_s: str, pert_s: str) -> str:
    c_low = f"{cond_a_s} {pert_s}".lower()
    if ctype_s == "cytokine_stimulation" or any(
        k in c_low for k in ("ifng", "ifn_g", "tnfa", "gmcsf", "il4")
    ):
        return "cytokine"
    if any(k in c_low for k in ("inhib", "epox", "carfilz", "bortez", "mg132", "palbo")):
        return "inhibitor"
    if any(k in c_low for k in ("oe", "overexpr", "transfect", "transduc", "+dm", "erap2_oe")):
        return "overexpression"
    if any(k in c_low for k in ("kd", "sirna", "shrna", "knockdown")):
        return "knockdown"
    return "knockout"


def _tok_upper_set(raw: Any) -> frozenset[str]:
    if raw is None:
        return frozenset()
    s = str(raw).strip()
    if not s:
        return frozenset()
    return frozenset(t.strip().upper() for t in s.split(";") if t.strip())


def _opt_finite_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _serialize_mhc_min(m_obj: MHCInput) -> dict[str, Any]:
    d_m: dict[str, Any] = {
        "groove1": m_obj.groove1,
        "groove2": m_obj.groove2,
        "mhc_class": m_obj.mhc_class,
    }
    if m_obj.stalk1:
        d_m["stalk1"] = m_obj.stalk1
    if m_obj.stalk2:
        d_m["stalk2"] = m_obj.stalk2
    if m_obj.species1:
        d_m["species1"] = m_obj.species1
    if m_obj.species2:
        d_m["species2"] = m_obj.species2
    return d_m


def _apply_ctrl_state(
    pert_d: dict[str, Any], ctrl_spec: Mapping[str, Any] | None, *, is_interv: bool = False
) -> dict[str, Any]:
    if is_interv and isinstance(ctrl_spec, Mapping) and not ctrl_spec:
        return {}
    out_d = dict(pert_d)
    for k, st in (ctrl_spec or {}).items():
        if st in ("absent", "none", None):
            out_d.pop(str(k), None)
        elif isinstance(st, dict):
            out_d[str(k)] = dict(st)
        else:
            out_d[str(k)] = {"state": str(st)}
    return out_d


@dataclass(frozen=True, slots=True)
class _Conditions:
    temperature_a: float | None
    temperature_b: float | None
    ph_a: float | None
    ph_b: float | None
    temperature_changed: bool
    ph_changed: bool
    time_changed: bool


def _conditions(a: ContrastArm, b: ContrastArm) -> _Conditions:
    eff_ta = (
        a.temperature
        if a.temperature is not None
        else (37.0 if b.temperature is not None else None)
    )
    eff_tb = (
        b.temperature
        if b.temperature is not None
        else (37.0 if a.temperature is not None else None)
    )
    has_temp_delta = eff_ta is not None and eff_tb is not None and abs(eff_ta - eff_tb) > 1e-3
    eff_pha = a.ph if a.ph is not None else (7.4 if b.ph is not None else None)
    eff_phb = b.ph if b.ph is not None else (7.4 if a.ph is not None else None)
    has_ph_delta = eff_pha is not None and eff_phb is not None and abs(eff_pha - eff_phb) > 1e-3
    has_inc_delta = (
        a.incubation is not None
        and b.incubation is not None
        and abs(a.incubation - b.incubation) > 1e-6
    )

    return _Conditions(
        eff_ta, eff_tb, eff_pha, eff_phb, has_temp_delta, has_ph_delta, has_inc_delta
    )


def _physical_plan(pair: ContrastPair, conditions: _Conditions) -> PlanResult | None:
    a, b = pair.a, pair.b
    active_a, active_b = _tok_upper_set(a.active), _tok_upper_set(b.active)
    absent_a, absent_b = _tok_upper_set(a.absent), _tok_upper_set(b.absent)
    cytokines_a, cytokines_b = _tok_upper_set(a.cytokines), _tok_upper_set(b.cytokines)
    if (
        pair.mode
        in (
            "none",
            "",
            "thermal",
            "thermal_ramp",
            "temperature",
            "thermostability",
            "heat",
            "cetsa",
            "ph",
            "ph_shift",
        )
        and active_a == active_b
        and absent_a == absent_b
        and cytokines_a == cytokines_b
        and (not b.mhc_ids or a.mhc_ids == b.mhc_ids)
    ):
        if conditions.temperature_changed or conditions.ph_changed:
            pa_phys: dict[str, float] = {}
            pb_phys: dict[str, float] = {}
            if conditions.temperature_a is not None and conditions.temperature_b is not None:
                pa_phys["temperature_c"] = float(conditions.temperature_a)
                pb_phys["temperature_c"] = float(conditions.temperature_b)
            if conditions.ph_a is not None and conditions.ph_b is not None:
                pa_phys["ph"] = float(conditions.ph_a)
                pb_phys["ph"] = float(conditions.ph_b)
            if a.incubation is not None:
                pa_phys["incubation_time_min"] = float(a.incubation)
            if b.incubation is not None:
                pb_phys["incubation_time_min"] = float(b.incubation)
            return ContrastPlan(
                preparation=pa_phys,
                control_preparation=pb_phys,
                mode="thermal_ramp" if conditions.temperature_changed else "ph_shift",
            ), "ok_thermal_ramp" if conditions.temperature_changed else "ok_ph_shift"
        if conditions.time_changed and a.incubation is not None and b.incubation is not None:
            if {"PSMB8", "PSMB9", "PSMB10", "I20S"} & active_a:
                enz_a = enz_b = "i20s"
            elif {"PSMB5", "PSMB6", "PSMB7", "C20S"} & active_a:
                enz_a = enz_b = "c20s"
            elif "ERAP1" in active_a:
                enz_a = enz_b = "erap1"
            elif "ERAP2" in active_a:
                enz_a = enz_b = "erap2"
            elif "LNPEP" in active_a or "IRAP" in active_a:
                enz_a = enz_b = "irap"
            else:
                enz_a = enz_b = "proteasome"
            has_ctrl_enz = True
            prep_a = {"incubation_time_min": a.incubation}
            prep_b = {"incubation_time_min": b.incubation}
            if a.temperature is not None:
                prep_a["temperature_c"] = float(a.temperature)
            if b.temperature is not None:
                prep_b["temperature_c"] = float(b.temperature)
            if a.ph is not None:
                prep_a["ph"] = float(a.ph)
            if b.ph is not None:
                prep_b["ph"] = float(b.ph)
            return ContrastPlan(
                enzyme=enz_a,
                control_enzyme=enz_b,
                has_control_enzyme=has_ctrl_enz,
                preparation=prep_a,
                control_preparation=prep_b,
                mode="timecourse",
            ), "ok_timecourse"
        if pair.mode == "none":
            return None, "non_perturbation_none_mode"

    return None


def _enzyme_plan(pair: ContrastPair) -> PlanResult | None:
    a, b = pair.a, pair.b
    active_a, active_b = _tok_upper_set(a.active), _tok_upper_set(b.active)
    intervs_d: dict[str, dict[str, Any]] = {}
    comps_d: dict[str, dict[str, Any]] = {}
    ctrl_i: dict[str, str] = {}
    ctrl_comp: dict[str, Any] = {}
    enz_a: str | None = None
    enz_b: str | None = None
    has_ctrl_enz = False
    # 3. MHC-free proteasome isoform swap / i20S induction (winter_2017, invitrospi, goldberg)
    a_has_i20s = bool({"PSMB8", "PSMB9", "PSMB10", "I20S"} & active_a)
    b_has_i20s = bool({"PSMB8", "PSMB9", "PSMB10", "I20S"} & active_b)
    a_has_c20s = bool({"PSMB5", "PSMB6", "PSMB7", "C20S"} & active_a)
    b_has_c20s = bool({"PSMB5", "PSMB6", "PSMB7", "C20S"} & active_b)
    if not a.mhc_ids and pair.kind == "proteasome_isoform" and a_has_i20s and not b_has_i20s:
        enz_a = "i20s"
        enz_b = "c20s"
        has_ctrl_enz = True
        if not a_has_c20s and b_has_c20s:
            # Pure i20S vs c20S swap (winter_2017, invitrospi_2023)
            for g in ("PSMB8", "PSMB9", "PSMB10"):
                comps_d[g] = {"state": "intact"}
                ctrl_comp[g] = "lost"
            for g in ("PSMB5", "PSMB6", "PSMB7"):
                comps_d[g] = {"state": "lost"}
                ctrl_comp[g] = "intact"
        else:
            # Immunoproteasome induction on top of c20S (goldberg_2025_mapp)
            for g in ("PSMB8", "PSMB9", "PSMB10"):
                k_int = f"transfection:{g}"
                intervs_d[k_int] = {"state": "present"}
                ctrl_i[k_int] = "absent"
                comps_d[g] = {"state": "intact"}
                ctrl_comp[g] = "lost"
        return ContrastPlan(
            interventions=intervs_d,
            components=comps_d,
            control_interventions=ctrl_i,
            control_components=ctrl_comp,
            enzyme=enz_a,
            control_enzyme=enz_b,
            has_control_enzyme=has_ctrl_enz,
            mode="overexpression",
            endpoint_override="proteasome_observation",
        ), "ok_proteasome_isoform_diff"

    # 4. MHC-free ERAP/IRAP enzyme addition or allotype comparison (stamatakis_2020/2021)
    from .biology_sequences import (
        extract_enzyme_concentration_uM,
        extract_erap1_haplotype_token,
    )

    hap_a = extract_erap1_haplotype_token(a.condition)
    hap_b = extract_erap1_haplotype_token(b.condition)
    conc_a = extract_enzyme_concentration_uM(a.condition)
    conc_b = extract_enzyme_concentration_uM(b.condition)
    gained_trim = [g for g in ("ERAP1", "ERAP2", "LNPEP") if g in active_a and g not in active_b]
    if (
        not a.mhc_ids
        and pair.kind == "erap_allotype"
        and (gained_trim or (hap_a and hap_a != hap_b))
    ):
        if gained_trim:
            for g in gained_trim:
                k_int = f"transfection:{g}"
                intervs_d[k_int] = {"state": "present"}
                ctrl_i[k_int] = "absent"
                comps_d[g] = {"state": "intact"}
                ctrl_comp[g] = "lost"
            if len(gained_trim) == 1:
                enz_map = {"ERAP1": hap_a or "erap1", "ERAP2": "erap2", "LNPEP": "irap"}
                enz_a = enz_map[gained_trim[0]]
                enz_b = hap_b
                has_ctrl_enz = True
            elif set(gained_trim) == {"ERAP1", "ERAP2"}:
                enz_a = "erap1_erap2"
                enz_b = None
                has_ctrl_enz = True
        else:
            enz_a = hap_a
            enz_b = hap_b or "erap1"
            has_ctrl_enz = True
        prep_a_e = {"concentration_uM": conc_a} if conc_a is not None else None
        prep_b_e = (
            {"concentration_uM": conc_b} if (conc_b is not None and not gained_trim) else None
        )
        return ContrastPlan(
            interventions=intervs_d,
            components=comps_d,
            control_interventions=ctrl_i,
            control_components=ctrl_comp,
            enzyme=enz_a,
            control_enzyme=enz_b,
            has_control_enzyme=has_ctrl_enz,
            preparation=prep_a_e,
            control_preparation=prep_b_e,
            mode="absent_vs_present" if gained_trim else "allotype_variant",
            endpoint_override="digest_observation",
        ), "ok_erap_enzyme_addition"

    return None


def _structured_plan(pair: ContrastPair, conditions: _Conditions) -> PlanResult:
    a, b = pair.a, pair.b
    a_has_i20s = bool({"PSMB8", "PSMB9", "PSMB10", "I20S"} & _tok_upper_set(a.active))
    enz_a: str | None = None
    enz_b: str | None = None
    has_ctrl_enz = False
    prep_a: dict[str, float] | None = None
    prep_b: dict[str, float] | None = None
    endpoint_override: str | None = None
    # 5. Structured perturbation_mode (prefer samples.parquet; fallback to heuristic if empty)
    eff_pmode = pair.mode if pair.mode else _infer_pert_mode(pair.kind, a.condition, pair.target)
    eff_target = pair.target
    cond_a_low = a.condition.lower()
    if eff_pmode == "inhibitor" and "torin" in f"{cond_a_low} {pair.target.lower()}":
        eff_target = "MTOR"
    mapped = map_perturbation_to_context(eff_target, eff_pmode, a.condition)
    if mapped is None:
        return None, "unmapped_perturbation"
    intervs_o, cytos_o, comps_o, ctrl_i_m, ctrl_c_m, ctrl_comp_m = mapped
    intervs_d = {k: {"state": v.state} for k, v in intervs_o.items()}
    cytos_d = {k: {"state": v.state} for k, v in cytos_o.items()}
    comps_d = {
        k: (
            {"state": v.state, "activity": v.activity}
            if v.activity is not None
            else {"state": v.state}
        )
        for k, v in comps_o.items()
    }
    ctrl_i = dict(ctrl_i_m)
    ctrl_c = dict(ctrl_c_m)
    ctrl_comp = dict(ctrl_comp_m or {})

    # Preserve HLA-DO dose tiers on overexpression ratio contrasts (olsson_2022_dodm_ratio);
    # use valid Component state "unknown" + continuous activity (0.5/1.0/2.0) alongside
    # positive transfection:HLA-DO so PhysiologicalContextEncoder encodes exact dose ordering!
    if eff_pmode == "overexpression" and "HLA-DO" in comps_d:
        if "_do_low" in cond_a_low:
            comps_d["HLA-DO"] = {
                "state": "unknown",
                "activity": 0.5,
                "unit": "relative_expression",
            }
        elif "_do_med" in cond_a_low:
            comps_d["HLA-DO"] = {
                "state": "unknown",
                "activity": 1.0,
                "unit": "relative_expression",
            }
        elif "_do_high" in cond_a_low:
            comps_d["HLA-DO"] = {
                "state": "unknown",
                "activity": 2.0,
                "unit": "relative_expression",
            }

    # Keep MHC-free arms on the same processing_cleavage head (avoid is_tap_bin mismatch!)
    if not a.mhc_ids:
        if pair.kind == "erap_allotype":
            enz_a = enz_b = "erap1"
            has_ctrl_enz = True
            endpoint_override = "digest_observation"
        elif pair.kind == "proteasome_isoform":
            enz_a = enz_b = "i20s" if a_has_i20s else "c20s"
            has_ctrl_enz = True
        elif pair.kind == "cytokine_stimulation":
            enz_a = "i20s" if a_has_i20s else "c20s"
            enz_b = "c20s"
            has_ctrl_enz = True

    # Preserve explicit physical conditions (temperature_c, pH, incubation_time_min) on
    # structured biological contrasts too (e.g. perturbation assayed at non-37 C or acidic pH)
    if conditions.temperature_changed or conditions.ph_changed or conditions.time_changed:
        pa_m = dict(prep_a or {})
        pb_m = dict(prep_b or {})
        if (
            conditions.temperature_a is not None
            and conditions.temperature_b is not None
            and conditions.temperature_changed
        ):
            pa_m["temperature_c"] = float(conditions.temperature_a)
            pb_m["temperature_c"] = float(conditions.temperature_b)
        if conditions.ph_a is not None and conditions.ph_b is not None and conditions.ph_changed:
            pa_m["ph"] = float(conditions.ph_a)
            pb_m["ph"] = float(conditions.ph_b)
        if conditions.time_changed and a.incubation is not None and b.incubation is not None:
            pa_m["incubation_time_min"] = float(a.incubation)
            pb_m["incubation_time_min"] = float(b.incubation)
        if pa_m:
            prep_a = pa_m
        if pb_m:
            prep_b = pb_m

    # 6. Offline non-zero-delta invariant gate (guarantees non-zero PrestoV8 input diff!)
    eff_ctrl_i = _apply_ctrl_state(intervs_d, ctrl_i, is_interv=True)
    eff_ctrl_c = _apply_ctrl_state(cytos_d, ctrl_c)
    eff_ctrl_comp = _apply_ctrl_state(comps_d, ctrl_comp)
    sig_a = offline_context_signature(
        interventions=intervs_d,
        cytokines=cytos_d,
        components=comps_d,
        enzyme=enz_a,
        preparation=prep_a,
    )
    sig_b = offline_context_signature(
        interventions=eff_ctrl_i,
        cytokines=eff_ctrl_c,
        components=eff_ctrl_comp,
        enzyme=(enz_b if has_ctrl_enz else enz_a),
        preparation=prep_b,
    )
    if sig_a == sig_b:
        return None, "zero_resolvable_delta"

    return ContrastPlan(
        interventions=intervs_d,
        cytokines=cytos_d,
        components=comps_d,
        control_interventions=ctrl_i,
        control_cytokines=ctrl_c,
        control_components=ctrl_comp,
        enzyme=enz_a,
        control_enzyme=enz_b,
        has_control_enzyme=has_ctrl_enz,
        preparation=prep_a,
        control_preparation=prep_b,
        mode=eff_pmode,
        endpoint_override=endpoint_override,
    ), "ok_structured"


def resolve_contrast_plan(pair: ContrastPair, catalog: Mapping[int, MHCInput]) -> PlanResult:
    """Resolve metadata only. A rejection reason is cached just like a successful plan."""
    a, b = pair.a, pair.b
    if pair.mode == "allotype_variant" and a.mhc_ids and b.mhc_ids and a.mhc_ids != b.mhc_ids:
        return ContrastPlan(
            control_mhc=[_serialize_mhc_min(catalog[mid]) for mid in b.mhc_ids],
            mode=pair.mode,
        ), "ok_cross_mhc"
    conditions = _conditions(a, b)
    physical = _physical_plan(pair, conditions)
    if physical is not None:
        return physical
    if not a.mhc_ids and pair.kind in ("proteasome_isoform", "erap_allotype"):
        enzyme = _enzyme_plan(pair)
        if enzyme is not None:
            return enzyme
    return _structured_plan(pair, conditions)
