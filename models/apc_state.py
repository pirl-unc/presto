"""One APC representation for measured state, cell identity and interventions.

Categorical interventions never become invented expression fold changes.
Namespaced factors preserve concurrent knockout backgrounds and rescue constructs.
The shared state feeds supply and MHC-dependent selection, never intrinsic affinity.
"""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from ..data.modular import STATES, EXPOSURE_STATES
from . import apm_state as biology


APC_PREFIXES = ("component:", "activity:", "cell_type:", "cytokine:", "pathway:", "intervention:")

# Canonical positive antigen-processing / presentation machinery genes whose continuous RNA
# abundance (log1p TPM) biologically supports presentation in their scoped MHC class.
# Explicitly excludes inhibitory regulators such as HLA-DO (HLA-DOA / HLA-DOB).
POSITIVE_APM_TPM_GENES = frozenset(
    {
        "B2M",
        "TAP1",
        "TAP2",
        "TAPBP",
        "ERAP1",
        "ERAP2",
        "PSMB8",
        "PSMB9",
        "PSMB10",
        "CALR",
        "CANX",
        "PDIA3",
        "CIITA",
        "HLA_DMA",
        "HLA_DMB",
        "HLA_DM",
        "CTSS",
        "CD74",
    }
)

# Repertoire trimmers & kinetic editors remodel peptide length and motif selectivity rather
# than acting as uniform positive bulk-yield multipliers (e.g. ERAP1 KO increases 10-25mer
# abundance; TAPBPR catalyzes non-ER kinetic proofreading). Under `apc_expressive_asinh=True`,
# exempt them from hardcoded monotonic supply gates so direction & length are learned from data.
REPERTOIRE_EDITOR_APM_GENES = frozenset({"ERAP1", "ERAP2", "TAPBPL", "TAPBPR"})

# Canonical inhibitory / negative-regulator APM genes whose overexpression suppresses
# canonical antigen presentation and whose knockout relieves suppression (e.g. HLA-DO
# inhibits HLA-DM peptide editing; USP7 KO increases Class I yield to ~132% of WT in
# Shapiro 2025 HAP1 immunopeptidomics).
INHIBITORY_APM_GENES = frozenset({"HLA-DO", "HLA-DOA", "HLA-DOB", "USP7"})


def apm_gene_direction(gene: str) -> float:
    """Return +1.0 for presentation-supporting APM genes, -1.0 for inhibitory regulators."""
    norm = gene.strip().upper().replace("_", "-")
    return -1.0 if norm in INHIBITORY_APM_GENES else 1.0


def factor_classes(name):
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
    if target not in biology.APM_GENE_STEPS:
        return ("I", "II")
    steps = set(biology.APM_GENE_STEPS[target])
    result = tuple(
        c
        for c, p in (("I", "class_i"), ("II", "class_ii"))
        if steps.intersection(biology.PATHWAY_STEPS[p])
    )
    return result or ("I", "II")


def apc_columns(config):
    """Ordered external feature contract, also used by checkpoint support."""
    columns = []

    def add(key, family, name, part, classes=("I", "II")):
        columns.append((key, family, name, part, classes))

    for name in config.components:
        classes = factor_classes(name)
        for state in STATES:
            if state != "unknown":
                add(f"component:{name}:{state}", "component", name, state, classes)
        if name in config.component_activity_units:
            for part in ("value", "known", "reference"):
                add(f"activity:{name}:{part}", "activity", name, part, classes)
    for name in config.cell_types:
        add(f"cell_type:{name}", "cell", name, "probability")
    for name in config.cytokines:
        for state in EXPOSURE_STATES:
            if state != "unknown":
                add(f"cytokine:{name}:{state}", "cytokine", name, state)
        if name in config.cytokine_dose_units:
            for part in ("dose", "dose_known"):
                add(f"cytokine:{name}:{part}", "cytokine", name, part)
        if name in config.cytokine_duration_features:
            for part in ("duration", "duration_known"):
                add(f"cytokine:{name}:{part}", "cytokine", name, part)
    for family, names in (
        ("intervention", config.interventions),
        ("pathway", config.processing_pathways),
    ):
        for name in names:
            classes = factor_classes(name) if family == "intervention" else ("I", "II")
            for state in EXPOSURE_STATES:
                if state != "unknown":
                    add(f"{family}:{name}:{state}", family, name, state, classes)
    return tuple(columns)


class HarmonizedAPCState(nn.Module):
    mask_i: torch.Tensor
    mask_ii: torch.Tensor
    tpm_mono_mask: torch.Tensor
    discrete_mono_sign: torch.Tensor

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.expressive_asinh = bool(getattr(config, "apc_expressive_asinh", False))
        self.columns = apc_columns(config)
        if not self.columns:
            raise ValueError("harmonized APC state requires allocated context inputs")
        self.encoder = nn.Linear(len(self.columns), config.state_bottleneck, bias=False)
        for c, key in (("I", "mask_i"), ("II", "mask_ii")):
            self.register_buffer(key, torch.tensor([float(c in col[4]) for col in self.columns]))
        width = config.d_model + (2 * config.d_model + 6 if config.source_context else 0)
        self.supply = nn.Linear(width, config.state_bottleneck)
        self.selection = nn.Linear(config.d_model, config.state_bottleneck, bias=False)
        nn.init.zeros_(self.supply.weight)
        nn.init.zeros_(self.supply.bias)
        nn.init.zeros_(self.selection.weight)
        self.monotonic_tpm_gate = bool(getattr(config, "monotonic_tpm_gate", False))
        exempt_editors = self.expressive_asinh
        if self.monotonic_tpm_gate:
            mono_mask = []
            for _, family, name, part, _ in self.columns:
                norm_name = name.upper().replace("-", "_")
                norm_name = {"ERAAP": "ERAP1", "GILT": "IFI30", "TAPBPR": "TAPBPL"}.get(
                    norm_name, norm_name
                )
                is_pos_tpm = (
                    family == "activity"
                    and part == "value"
                    and norm_name in POSITIVE_APM_TPM_GENES
                    and not (exempt_editors and norm_name in REPERTOIRE_EDITOR_APM_GENES)
                )
                mono_mask.append(1.0 if is_pos_tpm else 0.0)
            self.register_buffer("tpm_mono_mask", torch.tensor(mono_mask, dtype=torch.float32))
            self.tpm_mono_raw = nn.Parameter(torch.zeros(len(self.columns)))
        self.monotonic_discrete_apm_gate = bool(
            getattr(config, "monotonic_discrete_apm_gate", False)
        )
        if self.monotonic_discrete_apm_gate:
            disc_signs = []
            for _, family, name, part, _ in self.columns:
                sign = 0.0
                if family == "component" and part in ("lost", "reduced"):
                    norm_name = name.upper().replace("-", "_")
                    norm_name = {"ERAAP": "ERAP1", "GILT": "IFI30", "TAPBPR": "TAPBPL"}.get(
                        norm_name, norm_name
                    )
                    scale = 1.0 if part == "lost" else 0.5
                    if exempt_editors and norm_name in REPERTOIRE_EDITOR_APM_GENES:
                        sign = 0.0
                    elif norm_name in POSITIVE_APM_TPM_GENES:
                        sign = -scale
                    elif name.upper().replace("_", "-") in INHIBITORY_APM_GENES:
                        sign = +scale
                elif family == "cytokine" and name.upper() == "IFNG":
                    if part == "present":
                        sign = +1.0
                    elif part == "absent":
                        sign = -1.0
                elif family == "intervention" and part == "present" and ":" in name:
                    kind, raw_g = name.split(":", 1)
                    norm_h = raw_g.strip().upper().replace("_", "-")
                    norm_u = norm_h.replace("-", "_")
                    norm_u = {"ERAAP": "ERAP1", "GILT": "IFI30", "TAPBPR": "TAPBPL"}.get(
                        norm_u, norm_u
                    )
                    g_dir = 0.0
                    if exempt_editors and norm_u in REPERTOIRE_EDITOR_APM_GENES:
                        g_dir = 0.0
                    elif norm_u in POSITIVE_APM_TPM_GENES:
                        g_dir = +1.0
                    elif norm_h in INHIBITORY_APM_GENES:
                        g_dir = -1.0
                    if g_dir != 0.0:
                        if kind == "knockout":
                            sign = -1.0 * g_dir
                        elif kind in ("knockdown", "inhibitor"):
                            sign = -0.5 * g_dir
                        elif kind in ("overexpression", "transduction"):
                            sign = +0.5 * g_dir
                disc_signs.append(sign)
            self.register_buffer(
                "discrete_mono_sign", torch.tensor(disc_signs, dtype=torch.float32)
            )
            self.discrete_mono_raw = nn.Parameter(torch.zeros(len(self.columns)))

    def residual_penalty(self):
        return self.encoder.weight.square().sum()

    def _feature_values(self, components, cell) -> list[float]:
        values = []
        for _, family, name, part, _ in self.columns:
            if family == "component":
                value = float(components[name].state == part)
            elif family == "activity":
                claim = components[name]
                if (
                    claim.activity is not None
                    and claim.unit != self.config.component_activity_units[name]
                ):
                    raise ValueError(f"APC activity unit mismatch for {name}")
                if part == "known":
                    value = float(claim.activity is not None)
                elif part == "reference":
                    value = float(
                        claim.activity is not None
                        and (claim.state == "reference" or bool(claim.evidence.get("assumption")))
                    )
                else:
                    value = claim.activity or 0.0
                    if claim.unit == "TPM":
                        if value < 0:
                            raise ValueError("APC RNA abundance cannot be negative")
                        value = math.log1p(value)
            elif family == "cell":
                value = cell.cell_type.probabilities[self.config.cell_types.index(name)]
            elif family == "cytokine":
                exposure = cell.cytokines[name]
                if part in EXPOSURE_STATES:
                    value = float(exposure.state == part)
                else:
                    numeric = exposure.dose if part.startswith("dose") else exposure.duration_hours
                    value = (
                        float(numeric is not None)
                        if part.endswith("known")
                        else math.log1p(numeric or 0)
                    )
            else:
                claims = (
                    cell.interventions if family == "intervention" else cell.processing_pathways
                )
                value = float(claims[name].state == part)
            values.append(value)
        return values

    def features(self, components, cell):
        return self.encoder.weight.new_tensor(self._feature_values(components, cell))

    def compute_state_and_supply_flat(
        self,
        meta_items: list[tuple[dict, object, str]],
        source_vecs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat-tensor equivalent of ``compute_state_and_supply_batch`` (zero unbind/re-stack)."""
        feat_rows = [self._feature_values(comps, cell) for comps, cell, _ in meta_items]
        features = self.encoder.weight.new_tensor(feat_rows)
        cls_idx = torch.tensor(
            [0 if mc == "I" else 1 for _, _, mc in meta_items],
            dtype=torch.long,
            device=features.device,
        )
        masks_2 = torch.stack([self.mask_i, self.mask_ii], dim=0)
        masks = masks_2.index_select(0, cls_idx)
        masked_feats = features * masks
        states = (
            torch.asinh(self.encoder(masked_feats))
            if self.expressive_asinh
            else torch.tanh(self.encoder(masked_feats))
        )
        supplies = (self.supply(source_vecs) * states).sum(-1)
        if self.monotonic_tpm_gate:
            raw = F.softplus(self.tpm_mono_raw) - math.log(2.0)
            pos = raw.clamp_min(0.0)
            ste = pos + (raw - pos) - (raw - pos).detach()
            w_pos = 0.5 * torch.tanh(ste)
            tpm_bonus = (masked_feats * self.tpm_mono_mask.unsqueeze(0) * w_pos.unsqueeze(0)).sum(
                -1
            )
            supplies = supplies + tpm_bonus
        if self.monotonic_discrete_apm_gate:
            d_raw = F.softplus(self.discrete_mono_raw) - math.log(2.0)
            d_pos = d_raw.clamp_min(0.0)
            d_ste = d_pos + (d_raw - d_pos) - (d_raw - d_pos).detach()
            d_w = 1.0 * torch.tanh(d_ste)
            disc_bonus = (
                masked_feats * self.discrete_mono_sign.unsqueeze(0) * d_w.unsqueeze(0)
            ).sum(-1)
            supplies = supplies + disc_bonus
        return supplies, states

    def compute_state_and_supply_batch(
        self,
        items: list[tuple[dict, object, str, torch.Tensor]],
    ) -> list[tuple[torch.Tensor, dict]]:
        """Batched equivalent of ``compute_state_and_supply`` across multiple rows."""
        if not items:
            return []
        feat_rows = [self._feature_values(comps, cell) for comps, cell, _, _ in items]
        features = self.encoder.weight.new_tensor(feat_rows)
        masks = torch.stack(
            [self.mask_i if mc == "I" else self.mask_ii for _, _, mc, _ in items], dim=0
        )
        source_vecs = torch.stack([sv for _, _, _, sv in items], dim=0)
        masked_feats = features * masks
        states = (
            torch.asinh(self.encoder(masked_feats))
            if self.expressive_asinh
            else torch.tanh(self.encoder(masked_feats))
        )
        supplies = (self.supply(source_vecs) * states).sum(-1)
        if self.monotonic_tpm_gate:
            raw = F.softplus(self.tpm_mono_raw) - math.log(2.0)
            pos = raw.clamp_min(0.0)
            ste = pos + (raw - pos) - (raw - pos).detach()
            w_pos = 0.5 * torch.tanh(ste)
            tpm_bonus = (masked_feats * self.tpm_mono_mask.unsqueeze(0) * w_pos.unsqueeze(0)).sum(
                -1
            )
            supplies = supplies + tpm_bonus
        if self.monotonic_discrete_apm_gate:
            d_raw = F.softplus(self.discrete_mono_raw) - math.log(2.0)
            d_pos = d_raw.clamp_min(0.0)
            d_ste = d_pos + (d_raw - d_pos) - (d_raw - d_pos).detach()
            d_w = 1.0 * torch.tanh(d_ste)
            disc_bonus = (
                masked_feats * self.discrete_mono_sign.unsqueeze(0) * d_w.unsqueeze(0)
            ).sum(-1)
            supplies = supplies + disc_bonus
        feat_names = [c[0] for c in self.columns]
        sup_u = supplies.unbind(0)
        feat_u = features.unbind(0)
        st_u = states.unbind(0)
        return [
            (
                sup_u[i],
                {
                    "feature_names": feat_names,
                    "features": feat_u[i],
                    "pathway_mask": self.mask_i if items[i][2] == "I" else self.mask_ii,
                    "state": st_u[i],
                },
            )
            for i in range(len(items))
        ]

    def compute_state_and_supply(self, components, cell, mhc_class, source_vector):
        features = self.features(components, cell)
        mask = self.mask_i if mhc_class == "I" else self.mask_ii
        state = (
            torch.asinh(self.encoder(features * mask))
            if self.expressive_asinh
            else torch.tanh(self.encoder(features * mask))
        )
        supply = (self.supply(source_vector) * state).sum(-1)
        if self.monotonic_tpm_gate:
            raw = F.softplus(self.tpm_mono_raw) - math.log(2.0)
            pos = raw.clamp_min(0.0)
            ste = pos + (raw - pos) - (raw - pos).detach()
            w_pos = 0.5 * torch.tanh(ste)
            tpm_bonus = (features * mask * self.tpm_mono_mask * w_pos).sum(-1)
            supply = supply + tpm_bonus
        if self.monotonic_discrete_apm_gate:
            d_raw = F.softplus(self.discrete_mono_raw) - math.log(2.0)
            d_pos = d_raw.clamp_min(0.0)
            d_ste = d_pos + (d_raw - d_pos) - (d_raw - d_pos).detach()
            d_w = 1.0 * torch.tanh(d_ste)
            disc_bonus = (features * mask * self.discrete_mono_sign * d_w).sum(-1)
            supply = supply + disc_bonus
        return (
            supply,
            {
                "feature_names": [c[0] for c in self.columns],
                "features": features,
                "pathway_mask": mask,
                "state": state,
            },
        )

    def compute_selection(self, state, mhc_hidden):
        return (self.selection(mhc_hidden) * state).sum(-1)

    def forward(self, components, cell, mhc_class, source_vector, mhc_hidden):
        supply, diagnostics = self.compute_state_and_supply(
            components, cell, mhc_class, source_vector
        )
        selection = self.compute_selection(diagnostics["state"], mhc_hidden)
        return supply, selection, diagnostics
