"""Effective MIL observations shared by loss, support counting and holdout export.

Assay descriptors select output columns only. A bag has one response label;
its candidate molecules never inherit individual positive response labels.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from ..data.vocab import (
    TCELL_ASSAY_METHODS,
    TCELL_ASSAY_READOUTS,
    TCELL_APC_TYPES,
    TCELL_CULTURE_CONTEXTS,
    TCELL_STIM_CONTEXTS,
    TCELL_PEPTIDE_FORMATS,
)


def get_mil_channel(
    batch,
    prefix: str,
) -> Optional[Dict[str, Any]]:
    channel = {
        "pep_tok": getattr(batch, f"{prefix}_pep_tok", None),
        "mhc_a_tok": getattr(batch, f"{prefix}_mhc_a_tok", None),
        "mhc_b_tok": getattr(batch, f"{prefix}_mhc_b_tok", None),
        "mhc_class": getattr(batch, f"{prefix}_mhc_class", None),
        "species": getattr(batch, f"{prefix}_species", None),
        "flank_n_tok": getattr(batch, f"{prefix}_flank_n_tok", None),
        "flank_c_tok": getattr(batch, f"{prefix}_flank_c_tok", None),
        "flank_n_is_terminus": getattr(batch, f"{prefix}_flank_n_is_terminus", None),
        "flank_c_is_terminus": getattr(batch, f"{prefix}_flank_c_is_terminus", None),
        "instance_to_bag": getattr(batch, f"{prefix}_instance_to_bag", None),
        "instance_peptide_group": getattr(batch, f"{prefix}_instance_peptide_group", None),
        "bag_label": getattr(batch, f"{prefix}_bag_label", None),
        "bag_weight": getattr(batch, f"{prefix}_bag_weight", None),
        "bag_sample_ids": getattr(batch, f"{prefix}_bag_sample_ids", []),
        "bag_sample_indices": getattr(batch, f"{prefix}_bag_sample_indices", []),
        "tcell_context": getattr(batch, f"{prefix}_context", {}),
        "provenance": getattr(batch, f"{prefix}_provenance", None),
        "machinery_idx": getattr(batch, f"{prefix}_machinery_idx", None),
    }
    required = (
        channel["pep_tok"],
        channel["mhc_a_tok"],
        channel["mhc_b_tok"],
        channel["instance_to_bag"],
        channel["bag_label"],
    )
    if all(value is None for value in required):
        return None
    if any(value is None for value in required):
        raise ValueError(f"Incomplete MIL channel: {prefix}")
    return channel


def slice_mil_channel(
    channel: Dict[str, Any],
    keep: torch.Tensor,
) -> Dict[str, Any]:
    keep_list = keep.tolist()
    sliced = dict(channel)
    for key in (
        "pep_tok",
        "mhc_a_tok",
        "mhc_b_tok",
        "flank_n_tok",
        "flank_c_tok",
        "flank_n_is_terminus",
        "flank_c_is_terminus",
        "instance_to_bag",
        "instance_peptide_group",
        "machinery_idx",
    ):
        value = channel.get(key)
        if isinstance(value, torch.Tensor):
            sliced[key] = value[keep]
    for key in ("mhc_class", "species"):
        value = channel.get(key)
        if isinstance(value, list):
            sliced[key] = [value[i] for i in keep_list]
    # Provenance is per-instance too. `sliced = dict(channel)` shallow-copies
    # it, so without this the capped forward gets full-length condition
    # tensors against truncated inputs and dies in torch.cat -- which any run
    # with max_mil_instances set and a bag larger than the cap would hit.
    provenance = channel.get("provenance")
    if isinstance(provenance, dict):
        sliced["provenance"] = {
            name: (tensor[keep] if isinstance(tensor, torch.Tensor) else tensor)
            for name, tensor in provenance.items()
        }
    context = channel.get("tcell_context")
    if isinstance(context, dict):
        sliced["tcell_context"] = {name: value[keep] for name, value in context.items()}
    return sliced


def run_mil_forward(
    model,
    *,
    channel: Dict[str, Any],
    device: str,
    tcell_context: Optional[Dict[str, torch.Tensor]] = None,
    provenance: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    # Declared per-instance machinery. Omitting it makes the model fall back to
    # a threshold on *predicted* class, which now feeds the elution loss via
    # the excision -> presentation edge.
    channel_machinery = channel.get("machinery_idx")
    return model(
        pep_tok=channel["pep_tok"].to(device),
        mhc_a_tok=channel["mhc_a_tok"].to(device),
        mhc_b_tok=channel["mhc_b_tok"].to(device),
        mhc_class=channel["mhc_class"],
        species=channel["species"],
        flank_n_tok=(
            channel["flank_n_tok"].to(device)
            if isinstance(channel.get("flank_n_tok"), torch.Tensor)
            else None
        ),
        flank_c_tok=(
            channel["flank_c_tok"].to(device)
            if isinstance(channel.get("flank_c_tok"), torch.Tensor)
            else None
        ),
        flank_n_is_terminus=(
            channel["flank_n_is_terminus"].to(device)
            if channel.get("flank_n_is_terminus") is not None
            else None
        ),
        flank_c_is_terminus=(
            channel["flank_c_is_terminus"].to(device)
            if channel.get("flank_c_is_terminus") is not None
            else None
        ),
        # tcell_context is deliberately not forwarded, matching the row path
        # and both holdout forwards. Passing it here would make predict_panel
        # sweep from the observed context on the bag path and from the
        # all-unknown baseline everywhere else, so the same panel outputs
        # would be two different functions averaged into one loss.
        machinery=(
            channel_machinery.to(device) if isinstance(channel_machinery, torch.Tensor) else None
        ),
        provenance=(
            {name: value.to(device) for name, value in provenance.items()} if provenance else None
        ),
    )


@dataclass(frozen=True)
class MILTaskSpec:
    name: str
    output_path: tuple[str, ...]
    axis: str = ""
    columns: tuple[str, ...] = ()
    base_weight: float = 1.0

    @property
    def selector_key(self):
        return f"{self.axis}_idx" if self.axis else ""


MIL_TASKS = {
    "mil": (
        MILTaskSpec("elution", ("elution_logit",)),
        MILTaskSpec("presentation", ("presentation_logit",)),
        # Preserve the existing alias objective and its weight.
        MILTaskSpec("ms", ("ms_logit",)),
    ),
    "tcell_mil": (
        MILTaskSpec("tcell_mil", ("tcell_logit",)),
        MILTaskSpec("immunogenicity_mil", ("immunogenicity_logit",)),
        *(
            MILTaskSpec(f"tcell_{axis}_mil", ("tcell_panel_logits", axis), axis, tuple(columns))
            for axis, columns in (
                ("assay_method", TCELL_ASSAY_METHODS),
                ("assay_readout", TCELL_ASSAY_READOUTS),
                ("apc_type", TCELL_APC_TYPES),
                ("culture_context", TCELL_CULTURE_CONTEXTS),
                ("stim_context", TCELL_STIM_CONTEXTS),
                ("peptide_format", TCELL_PEPTIDE_FORMATS),
            )
        ),
    ),
}
MIL_TASK_BASE_WEIGHTS = {
    spec.name: spec.base_weight for specs in MIL_TASKS.values() for spec in specs
}
# Memory control for final evaluation; it never discards an instance.
DEFAULT_MIL_EVAL_CHUNK_SIZE = 128


@dataclass(frozen=True)
class MILTarget:
    spec: MILTaskSpec
    labels: torch.Tensor
    mask: torch.Tensor
    selectors: Optional[torch.Tensor]
    instance_counts: torch.Tensor
    weights: Optional[torch.Tensor] = None

    @property
    def support(self) -> int:
        return int(self.mask.sum().item())

    @property
    def weight_sum(self) -> float:
        if self.weights is None:
            return float(self.support)
        return float(self.weights[self.mask].sum().item())


@dataclass(frozen=True)
class MILPrediction:
    target: MILTarget
    probabilities: torch.Tensor
    instance_probability_sums: torch.Tensor
    evaluated_counts: torch.Tensor

    @property
    def logits(self):
        return torch.logit(self.probabilities.clamp(1e-7, 1 - 1e-7))

    @property
    def losses(self):
        # Match mil_bag_loss's existing clipping and probability-space BCE.
        p = self.probabilities.clamp(1e-7, 1 - 1e-7)
        y = self.target.labels
        return -y * torch.log(p) - (1 - y) * torch.log(1 - p)

    def loss(self):
        masked_losses = self.losses[self.target.mask]
        if self.target.weights is None:
            return masked_losses.mean()
        w = self.target.weights[self.target.mask].to(
            device=masked_losses.device, dtype=masked_losses.dtype
        )
        return (masked_losses * w).sum() / w.sum().clamp_min(1e-8)


def resolve_mil_targets(channel, specs) -> Dict[str, MILTarget]:
    """Resolve bag labels/selectors/support without evaluating a model.

    Targets are resolved before training sampling. Every selector must be
    constant within its bag, including candidates omitted by a training cap.
    Unknown column zero is explicitly unsupported; named OTHER is supported.
    """
    labels = channel["bag_label"].reshape(-1).float()
    membership = channel["instance_to_bag"].long()
    n_bags = labels.numel()
    if not n_bags:
        return {}
    if (
        membership.ndim != 1
        or membership.numel() != channel["pep_tok"].shape[0]
        or membership.numel() == 0
        or bool((membership < 0).any())
        or bool((membership >= n_bags).any())
    ):
        raise ValueError("Invalid MIL instance-to-bag membership")
    counts = torch.bincount(membership, minlength=n_bags)
    if bool((counts == 0).any()):
        raise ValueError("MIL bags must contain at least one instance")
    bag_weight = channel.get("bag_weight")
    if bag_weight is not None:
        bag_weight = bag_weight.reshape(-1).float().to(labels.device)
        if bag_weight.numel() != n_bags:
            raise ValueError("Invalid MIL bag_weight length")
    targets = {}
    for spec in specs:
        selectors = None
        mask = torch.ones_like(labels, dtype=torch.bool)
        if spec.axis:
            index = channel.get("tcell_context", {}).get(spec.selector_key)
            if index is None:
                index = torch.zeros_like(membership)
            index = index.reshape(-1).long().to(labels.device)
            if (
                index.numel() != membership.numel()
                or bool((index < 0).any())
                or bool((index >= len(spec.columns)).any())
            ):
                raise ValueError(f"Invalid MIL selector {spec.selector_key}")
            selectors = torch.full(
                (n_bags,), len(spec.columns), device=labels.device, dtype=torch.long
            )
            selectors.scatter_reduce_(0, membership, index, reduce="amin", include_self=True)
            maximum = torch.zeros_like(selectors).scatter_reduce_(
                0, membership, index, reduce="amax", include_self=True
            )
            if not torch.equal(selectors, maximum):
                raise ValueError(f"Inconsistent {spec.selector_key} within a MIL bag")
            mask = selectors != 0
        targets[spec.name] = MILTarget(spec, labels, mask, selectors, counts, weights=bag_weight)
    return targets


def mil_observation_slots(channel, *, source_rows: int) -> list[int]:
    """Stable within-row bag ordinals, including class-split elution bags."""
    rows = channel["bag_sample_indices"]
    if len(rows) != channel["bag_label"].numel():
        raise ValueError("MIL evidence requires explicit source positions for every bag")
    seen, slots = {}, []
    for row in rows:
        if type(row) is not int or not 0 <= row < source_rows:
            raise ValueError("MIL evidence source position is outside the original batch")
        slots.append(seen.get(row, 0))
        seen[row] = seen.get(row, 0) + 1
    return slots


MIL_PEPTIDE_POOLING_MODES = ("logmeanexp", "noisy_or", "mean")


def _pool_peptide_groups(
    group_log_survival: torch.Tensor,
    group_to_bag: torch.Tensor,
    n_bags: int,
    *,
    peptide_pooling: str = "logmeanexp",
    peptide_pool_temp: float = 1.0,
) -> torch.Tensor:
    """Pool per-(bag, candidate-peptide) allele Noisy-OR probabilities across peptides.

    - ``logmeanexp`` (default): converts each candidate peptide's allele-pooled
      probability to logit space and computes normalized
      ``tau * log(mean_g exp(logit_g / tau))``. Collapses identically to allele
      Noisy-OR when ``|P_i| == 1`` and has **zero bag-size inflation** when
      ``|P_i| >= 2`` vs. singleton negative decoys.
    - ``noisy_or``: ``1 - prod_g (1 - p_g)`` (exact flat Noisy-OR over ``P_i x A_i``).
    - ``mean``: arithmetic mean of candidate peptide probabilities.
    """
    if peptide_pooling not in MIL_PEPTIDE_POOLING_MODES:
        raise ValueError(
            f"Unsupported peptide_pooling {peptide_pooling!r}; expected one of "
            f"{MIL_PEPTIDE_POOLING_MODES}"
        )
    if peptide_pooling == "noisy_or":
        bag_logs = group_log_survival.new_zeros(n_bags).index_add(
            0, group_to_bag, group_log_survival
        )
        return -torch.expm1(bag_logs)

    group_probs = (-torch.expm1(group_log_survival)).clamp(1e-7, 1.0 - 1e-7)
    group_counts = torch.bincount(group_to_bag, minlength=n_bags).clamp_min(1).to(group_probs.dtype)
    if peptide_pooling == "mean":
        bag_sum = group_probs.new_zeros(n_bags).index_add(0, group_to_bag, group_probs)
        return bag_sum / group_counts

    tau = float(peptide_pool_temp)
    if tau <= 0.0:
        raise ValueError(f"peptide_pool_temp must be > 0, got {peptide_pool_temp!r}")
    group_logits = torch.logit(group_probs) / tau
    bag_max = torch.full(
        (n_bags,), -float("inf"), device=group_logits.device, dtype=group_logits.dtype
    )
    bag_max.scatter_reduce_(0, group_to_bag, group_logits, reduce="amax", include_self=True)
    shifted_exp = torch.exp(group_logits - bag_max[group_to_bag])
    sum_exp = shifted_exp.new_zeros(n_bags).index_add(0, group_to_bag, shifted_exp)
    mean_logit = tau * (bag_max + torch.log((sum_exp / group_counts).clamp_min(1e-30)))
    return torch.sigmoid(mean_logit)


def predict_mil_channel(
    model,
    *,
    channel,
    targets,
    device,
    chunk_size=0,
    peptide_pooling: str = "logmeanexp",
    peptide_pool_temp: float = 1.0,
) -> Dict[str, MILPrediction]:
    """Forward complete/capped channel and accumulate bag sufficient statistics.

    Only selected scalar predictions survive each forward. Float32 log-survival
    sums implement the same clamped Noisy-OR as the original dense bag loss,
    without a bag-by-largest-bag matrix. When ``channel["instance_peptide_group"]``
    contains multiple candidate peptides within a bag (joint ``P_i x A_i`` MS
    equivalence bags), allele probabilities are pooled via Noisy-OR within each
    candidate peptide and then aggregated across candidate peptides via
    ``peptide_pooling`` (default normalized ``logmeanexp``, avoiding bag-size
    shortcuts relative to singleton decoys). Chunking is intended for
    ``model.eval()``; dropout makes training forwards depend on chunk boundaries.
    """
    n_instances = channel["pep_tok"].shape[0]
    if not targets or not n_instances:
        return {}
    chunk_size = int(chunk_size) if chunk_size > 0 else n_instances
    active = {name: target for name, target in targets.items() if target.support > 0}
    if not active:
        return {}
    n_bags = next(iter(targets.values())).labels.numel()
    membership = channel["instance_to_bag"].to(device=device, dtype=torch.long)
    counts = torch.bincount(membership, minlength=n_bags)
    if counts.numel() != n_bags or bool((counts == 0).any()):
        raise ValueError("MIL prediction channel dropped a bag")

    raw_pep_group = channel.get("instance_peptide_group")
    use_peptide_groups = (
        isinstance(raw_pep_group, torch.Tensor)
        and raw_pep_group.numel() == n_instances
        and bool((raw_pep_group > 0).any())
    )
    if use_peptide_groups:
        pep_group = raw_pep_group.to(device=device, dtype=torch.long)
        if bool((pep_group < 0).any()):
            raise ValueError("MIL instance_peptide_group must be non-negative")
        stride = int(pep_group.max().item()) + 1
        pair_keys = membership * stride + pep_group
        unique_keys, group_index = torch.unique(pair_keys, sorted=True, return_inverse=True)
        n_groups = int(unique_keys.numel())
        group_to_bag = torch.div(unique_keys, stride, rounding_mode="floor")
    else:
        group_index = None
        n_groups = n_bags
        group_to_bag = None

    log_survival, probability_sums = {}, {}
    available = None
    for start in range(0, n_instances, chunk_size):
        keep = torch.arange(
            start, min(start + chunk_size, n_instances), device=channel["pep_tok"].device
        )
        chunk = slice_mil_channel(channel, keep)
        outputs = run_mil_forward(
            model, channel=chunk, device=device, provenance=chunk.get("provenance")
        )
        bag_index = membership[keep]
        accum_index = (
            group_index[keep] if (use_peptide_groups and group_index is not None) else bag_index
        )
        present = set()
        for name, target in active.items():
            logits = outputs
            for part in target.spec.output_path:
                logits = logits.get(part) if isinstance(logits, dict) else None
            # Some model configurations omit optional heads. The target view
            # still reports their observed support for the coverage registry.
            if logits is None:
                continue
            if not isinstance(logits, torch.Tensor):
                raise ValueError(f"MIL output {target.spec.output_path} is not a tensor")
            present.add(name)
            if target.selectors is not None:
                if logits.ndim != 2 or logits.shape[1] != len(target.spec.columns):
                    raise ValueError(f"Invalid MIL panel shape for {name}: {tuple(logits.shape)}")
                logits = logits.gather(1, target.selectors[bag_index].unsqueeze(1))
            if logits.numel() != keep.numel():
                raise ValueError(f"MIL output {name} must have one selected logit per instance")
            probabilities = logits.reshape(-1).float().sigmoid()
            survival = torch.log1p(-probabilities.clamp(0, 1 - 1e-7))
            logs = probabilities.new_zeros(n_groups).index_add(0, accum_index, survival)
            sums = probabilities.new_zeros(n_bags).index_add(0, bag_index, probabilities)
            log_survival[name] = log_survival.get(name, 0) + logs
            probability_sums[name] = probability_sums.get(name, 0) + sums
        if available is not None and available != present:
            raise ValueError("MIL output availability changed between forward chunks")
        available = present
        del outputs

    if use_peptide_groups and group_to_bag is not None:
        return {
            name: MILPrediction(
                active[name],
                _pool_peptide_groups(
                    logs,
                    group_to_bag,
                    n_bags,
                    peptide_pooling=peptide_pooling,
                    peptide_pool_temp=peptide_pool_temp,
                ),
                probability_sums[name],
                counts,
            )
            for name, logs in log_survival.items()
        }
    return {
        name: MILPrediction(active[name], -torch.expm1(logs), probability_sums[name], counts)
        for name, logs in log_survival.items()
    }
