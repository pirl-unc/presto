"""Release loading and validation contracts shared by the training runner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..data.corpus_loader import HitlistUnifiedExport, load_hitlist_unified_export
from ..data.hitlist_v2_loader import HitlistV2LoadPolicy, HitlistV2SharedContext
from .indirect_assay_objectives import (
    IndirectAssayValBundle,
    build_indirect_assay_val_bundle,
    evaluate_v8_indirect_assay_suite,
)
from .indirect_ms_intensity import (
    IndirectMSValBundle,
    build_indirect_ms_val_bundle,
    evaluate_v8_indirect_ms_suite,
)

_ASSAY_HOLDOUTS = ("antigen_processing", "yeast_display_binding", "nk_receptor_binding")
_TRAIN_EXCLUSIONS = ("gallus", "canis")


@dataclass(frozen=True)
class RunnerDataPolicy:
    exclude_predicted_restriction: bool
    max_reference_year: int | None
    include_unknown_reference_year: bool

    def load_splits(
        self,
        ctx: HitlistV2SharedContext,
        *,
        protected: Any,
        postprocess: Mapping[str, Callable[[Any], Any]],
        cache_dir: Path | str | None,
    ) -> tuple[HitlistUnifiedExport, HitlistUnifiedExport]:
        """Use one release and holdout policy. Apply the embargo only to training."""

        def load(split: Literal["train", "validation"]) -> HitlistUnifiedExport:
            return load_hitlist_unified_export(
                ctx.release_dir,
                split=split,
                min_peptide_len=5,
                protected=protected if split == "train" else None,
                stream_postprocess=postprocess,
                split_policy="presto_canonical_embargo",
                allow_test_split=False,
                load_contrasts=True,
                exclude_mhc_species=_TRAIN_EXCLUSIONS if split == "train" else (),
                exclude_predicted_restriction=self.exclude_predicted_restriction,
                max_reference_year=self.max_reference_year,
                include_unknown_reference_year=self.include_unknown_reference_year,
                il_holdout_modalities=_ASSAY_HOLDOUTS,
                shared_ctx=ctx,
                cache_dir=cache_dir,
            )

        return load("train"), load("validation")

    def indirect_policy(
        self, split: Literal["train", "validation"], family: Literal["assay", "ms"]
    ) -> HitlistV2LoadPolicy:
        return HitlistV2LoadPolicy(
            splits=(split,),
            allow_test_split=False,
            max_reference_year=self.max_reference_year,
            include_unknown_reference_year=self.include_unknown_reference_year,
            exclude_mhc_species=_TRAIN_EXCLUSIONS if split == "train" else (),
            exclude_predicted_restriction=self.exclude_predicted_restriction,
            il_holdout_modalities=_ASSAY_HOLDOUTS if family == "assay" else (),
            load_bulk_ms=family == "assay" or split == "train",
            load_contrasts=True,
        )

    def validation_bundles(
        self, ctx: HitlistV2SharedContext, *, seed: int
    ) -> tuple[IndirectMSValBundle, IndirectAssayValBundle]:
        """Include the same held-out metrics even when an auxiliary weight is zero."""
        ms = build_indirect_ms_val_bundle(
            ctx.release_dir,
            policy=self.indirect_policy("validation", "ms"),
            seed=seed,
            shared_ctx=ctx,
        )
        assay = build_indirect_assay_val_bundle(
            ctx.release_dir,
            policy=self.indirect_policy("validation", "assay"),
            seed=seed,
            shared_ctx=ctx,
        )
        return ms, assay


def evaluate_indirect_validation(
    model: Any,
    *,
    ms: IndirectMSValBundle | None,
    assay: IndirectAssayValBundle | None,
    step: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if ms is not None and not ms.is_empty:
        ims_eval = evaluate_v8_indirect_ms_suite(model, ms, chunk_size=256)
        results["indirect_ms_val"] = ims_eval
        _ws = ims_eval.get("within_sample") or {}
        _pd = ims_eval.get("perturbation_delta") or {}
        _mp = ims_eval.get("monoallelic_presentation") or {}
        print(
            f"[v6] step={step} #243 indirect MS val: "
            f"ws_rho={_ws.get('median_spearman', float('nan')):.4f} "
            f"ndcg20={_ws.get('median_ndcg@20', float('nan')):.4f} "
            f"(n={_ws.get('n_samples', 0)}) "
            f"pert_rho={_pd.get('spearman', float('nan')):.4f} "
            f"(n={_pd.get('n_pairs', 0)}) "
            f"mono_auc={_mp.get('auroc', float('nan')):.4f}",
            flush=True,
        )
    if assay is not None and not assay.is_empty:
        ias_eval = evaluate_v8_indirect_assay_suite(model, assay, chunk_size=256)
        results["indirect_assay_val"] = ias_eval
        _pr_dd = (ias_eval.get("processing") or {}).get("double_diff") or {}
        _pr_sub = (ias_eval.get("processing") or {}).get("same_substrate") or {}
        _ye_ws = (ias_eval.get("yeast_display") or {}).get("within_sample") or {}
        _ye_dd = (ias_eval.get("yeast_display") or {}).get("double_diff") or {}
        _nk_ws = (ias_eval.get("nk_receptor") or {}).get("within_sample") or {}
        _nk_dd = (ias_eval.get("nk_receptor") or {}).get("double_diff") or {}
        print(
            f"[v6] step={step} #278 indirect assay val: "
            f"proc(sub_rho={_pr_sub.get('spearman', float('nan')):.3f}, "
            f"dd_rho={_pr_dd.get('spearman', float('nan')):.3f}) "
            f"yeast(ws_rho={_ye_ws.get('median_spearman', float('nan')):.3f}, "
            f"dd_rho={_ye_dd.get('spearman', float('nan')):.3f}) "
            f"nk(ws_rho={_nk_ws.get('median_spearman', float('nan')):.3f}, "
            f"dd_rho={_nk_dd.get('spearman', float('nan')):.3f})",
            flush=True,
        )
    return results
