"""Batch-recipe allocation, auxiliary stream sampling, pool caps, and attention context."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import random
from typing import Any, Mapping, Sequence


def resolve_pool_cap_limits(pool_cap_mode: str, sys_ram_gb: float) -> dict[str, int | None]:
    """Resolve active APC contrast pool cap from ``pool_cap_mode`` and host RAM (#312).

    ``"uncapped"`` / ``"full_uncapped"`` loads 100% of every table (zero dropped rows).
    Only ``quant_apc`` remains capped on tight-RAM hosts; retired per-shard caps are removed.
    """
    mode = str(pool_cap_mode or "auto").strip().lower()
    if mode in ("uncapped", "full_uncapped"):
        return {"quant_apc": None}
    high_ram = (
        (sys_ram_gb >= 16.0)
        if mode == "auto"
        else (mode in ("full", "full_corpus") or sys_ram_gb >= 16.0)
    )
    tight_ram = sys_ram_gb < 16.0
    very_tight_ram = sys_ram_gb < 10.0
    return {
        "quant_apc": (
            None
            if high_ram
            else (35_000 if very_tight_ram else (100_000 if tight_ram else 200_000))
        ),
    }


def compute_aux_batch_scale(batch_size: int, scale_aux_with_batch_size: bool) -> float:
    """Scale auxiliary pool draws proportionally to ``batch_size / 512`` when enabled."""
    if not scale_aux_with_batch_size:
        return 1.0
    return max(1.0, float(batch_size) / 512.0)


class RunnerBatchAllocationConfig:
    """Shared effective allocation parameters driving both Step-0 projections and step draws."""

    __slots__ = (
        "apc_batch_size",
        "aux_every_k_steps",
        "balanced_wave11_phys",
        "batch_size",
        "boost_cls2_ba",
        "enzyme_contrast_weight",
        "fast_peptide_ms_batch_size",
        "fast_peptide_ms_weight",
        "is_v8",
        "mapp_batch_size",
        "nested_batch_pairs",
        "nested_consistency_weight",
        "protected_core_famo",
        "q1_num_buckets",
        "qabund_w10_rows",
        "qad_i_rows",
        "qad_ii_rows",
        "quant_allele_diff_pairs_i",
        "quant_allele_diff_pairs_ii",
        "quant_allele_diff_weight",
        "scale_aux_with_batch_size",
        "suppress_raw_nk",
        "suppress_raw_qms",
        "suppress_raw_yeast",
        "tcr_paired_batch_size",
        "total_steps",
        "use_multipass_recipe",
        "use_untyped_elution_ms",
        "use_wave10_shards",
        "use_wave11_shards",
        "w10_ms1_neg_rows",
        "w10_ms1_pos_rows",
        "w11_phys_all_rows",
        "w11_phys_bucket_count",
        "w11_run_count",
        "w11_run_row_lengths",
    )

    def __init__(
        self,
        *,
        batch_size: int,
        total_steps: int,
        use_multipass_recipe: bool = True,
        protected_core_famo: bool = False,
        boost_cls2_ba: bool = False,
        is_v8: bool = True,
        use_untyped_elution_ms: bool = True,
        use_wave10_shards: bool = False,
        use_wave11_shards: bool = False,
        balanced_wave11_phys: bool = False,
        scale_aux_with_batch_size: bool = True,
        apc_batch_size: int = 32,
        tcr_paired_batch_size: int = 16,
        nested_consistency_weight: float = 0.0,
        nested_batch_pairs: int = 24,
        quant_allele_diff_weight: float = 0.0,
        quant_allele_diff_pairs_i: int = 12,
        quant_allele_diff_pairs_ii: int = 24,
        enzyme_contrast_weight: float = 0.0,
        q1_num_buckets: int = 0,
        qabund_w10_rows: int | None = None,
        w11_run_count: int = 0,
        w11_run_row_lengths: tuple[int, ...] = (),
        w11_phys_all_rows: int | None = None,
        w11_phys_bucket_count: int = 0,
        qad_i_rows: int | None = None,
        qad_ii_rows: int | None = None,
        suppress_raw_yeast: bool = False,
        suppress_raw_nk: bool = False,
        suppress_raw_qms: bool = False,
        aux_every_k_steps: int = 1,
        fast_peptide_ms_batch_size: int = 0,
        fast_peptide_ms_weight: float = 0.0,
        mapp_batch_size: int = 0,
        w10_ms1_pos_rows: int = 0,
        w10_ms1_neg_rows: int = 0,
    ) -> None:
        self.batch_size = int(batch_size)
        self.total_steps = int(total_steps)
        self.use_multipass_recipe = bool(use_multipass_recipe)
        self.protected_core_famo = bool(protected_core_famo)
        self.boost_cls2_ba = bool(boost_cls2_ba)
        self.is_v8 = bool(is_v8)
        self.use_untyped_elution_ms = bool(use_untyped_elution_ms)
        self.use_wave10_shards = bool(use_wave10_shards)
        self.use_wave11_shards = bool(use_wave11_shards)
        self.balanced_wave11_phys = bool(balanced_wave11_phys)
        self.scale_aux_with_batch_size = bool(scale_aux_with_batch_size)
        self.apc_batch_size = int(apc_batch_size)
        self.tcr_paired_batch_size = int(tcr_paired_batch_size)
        self.nested_consistency_weight = float(nested_consistency_weight)
        self.nested_batch_pairs = int(nested_batch_pairs)
        self.quant_allele_diff_weight = float(quant_allele_diff_weight)
        self.quant_allele_diff_pairs_i = int(quant_allele_diff_pairs_i)
        self.quant_allele_diff_pairs_ii = int(quant_allele_diff_pairs_ii)
        self.enzyme_contrast_weight = float(enzyme_contrast_weight)
        self.q1_num_buckets = int(q1_num_buckets)
        self.qabund_w10_rows = qabund_w10_rows
        self.w11_run_count = int(w11_run_count)
        self.w11_run_row_lengths = tuple(w11_run_row_lengths)
        self.w11_phys_all_rows = w11_phys_all_rows
        self.w11_phys_bucket_count = int(w11_phys_bucket_count)
        self.qad_i_rows = qad_i_rows
        self.qad_ii_rows = qad_ii_rows
        self.suppress_raw_yeast = bool(suppress_raw_yeast)
        self.suppress_raw_nk = bool(suppress_raw_nk)
        self.suppress_raw_qms = bool(suppress_raw_qms)
        self.aux_every_k_steps = max(1, int(aux_every_k_steps))
        self.fast_peptide_ms_batch_size = max(0, int(fast_peptide_ms_batch_size))
        self.fast_peptide_ms_weight = float(fast_peptide_ms_weight)
        self.mapp_batch_size = max(0, int(mapp_batch_size))
        self.w10_ms1_pos_rows = max(0, int(w10_ms1_pos_rows))
        self.w10_ms1_neg_rows = max(0, int(w10_ms1_neg_rows))


class StepStreamAllocation:
    """Exact per-step stream request counts produced by ``RunnerBatchAllocator``."""

    __slots__ = ("counts", "stage", "step", "sub_counts")

    def __init__(
        self,
        *,
        step: int,
        stage: dict[str, Any],
        counts: dict[str, int],
        sub_counts: dict[str, int],
    ) -> None:
        self.step = int(step)
        self.stage = stage
        self.counts = counts
        self.sub_counts = sub_counts


class RunnerBatchAllocator:
    """Single source of truth for Step-0 epoch projections AND per-step sampler draws (#255, #256).

    Incorporates CLI overrides (``apc_batch_size``, ``tcr_paired_batch_size``,
    ``nested_batch_pairs``, ``quant_allele_diff_*``, ``enzyme_contrast_weight``,
    ``scale_aux_with_batch_size``), Wave 10/11 flags, progressive curriculum stage gates,
    and run-wide ``max_target_epochs`` Bresenham budgets so projected and actual requests agree.
    """

    def __init__(
        self,
        recipe: Any,
        pool_sizes: Mapping[str, int],
        config: RunnerBatchAllocationConfig,
        *,
        exact_ligand_batch_size: int = 0,
    ) -> None:
        from presto.data.batch_recipe import CANONICAL_STREAM_NAMES, scheduled_draws_for_step

        self.recipe = recipe
        self.config = config
        self._canonical_streams = CANONICAL_STREAM_NAMES
        self._scheduled_draws_for_step = scheduled_draws_for_step

        self.exact_ligand_batch_size = exact_ligand_batch_size
        self.total_steps = max(1, int(config.total_steps))
        self.batch_size = max(1, int(config.batch_size))
        self.aux_scale = compute_aux_batch_scale(
            self.batch_size, bool(config.scale_aux_with_batch_size)
        )
        self.pool_sizes: dict[str, int] = {
            name: max(0, int(pool_sizes.get(name, 0))) for name in CANONICAL_STREAM_NAMES
        }

        # Sub-pool capacities for streams split across multiple underlying samplers
        if config.qabund_w10_rows is not None:
            self._qabund_w10_rows = max(0, int(config.qabund_w10_rows))
        elif int(config.w11_run_count) == 0:
            self._qabund_w10_rows = self.pool_sizes["quantitative_ms_abundance"]
        else:
            self._qabund_w10_rows = 0
        self._w11_run_count = max(0, int(config.w11_run_count))
        self._w11_run_capped_lens = tuple(
            min(16, max(0, int(x))) for x in config.w11_run_row_lengths
        )
        if config.w11_phys_all_rows is not None:
            self._w11_phys_all_rows = max(0, int(config.w11_phys_all_rows))
        else:
            self._w11_phys_all_rows = (
                self.pool_sizes["ms_retention_time"] + self.pool_sizes["ms_ion_mobility"]
            )
        self._w11_phys_bucket_count = max(0, int(config.w11_phys_bucket_count))
        if config.qad_i_rows is not None or config.qad_ii_rows is not None:
            self._qad_i_rows = max(0, int(config.qad_i_rows or 0))
            self._qad_ii_rows = max(0, int(config.qad_ii_rows or 0))
        else:
            self._qad_i_rows = 0
            self._qad_ii_rows = self.pool_sizes["cross_allele_affinity_pairs"]

        self._eligible_steps_by_stream: dict[str, int] = {
            name: self.total_steps for name in CANONICAL_STREAM_NAMES
        }

        self._recipe_plans = self.recipe.resolve_stream_budgets(
            self.batch_size,
            available_streams=self.pool_sizes,
            total_steps=self.total_steps,
            eligible_steps_by_stream=self._eligible_steps_by_stream,
        )

    def stage_for_step(self, step: int) -> dict[str, Any]:
        """Resolve joint-training stage dictionary for 1-indexed ``step``."""
        if int(step) < 1:
            raise ValueError(f"step must be >= 1, got {step!r}")
        return {
            "stage_id": 0,
            "stage_name": "joint",
            "q14_lr_scale": 1.0,
            "ms_dedicated_lr_scale": 1.0,
            "dia_dda_weight": 0.10 if self.config.use_wave11_shards else 0.0,
            "enable_q0": True,
            "enable_elution": True,
            "enable_wave11_intensity": bool(self.config.use_wave11_shards),
            "enable_tcell": True,
            "enable_tcr": True,
            "elution_stage_start": 1,
        }

    def unprojectable_streams(self) -> dict[str, str]:
        """Return streams whose exact per-row exposure cannot be projected deterministically."""
        cfg = self.config
        unproj: dict[str, str] = {}
        if cfg.use_wave11_shards and (not cfg.suppress_raw_qms) and self._w11_run_count > 0:
            if not self._w11_run_capped_lens:
                unproj["quantitative_ms_abundance"] = (
                    "wave11 run-level sampling draws min(len(run), 16) rows per sampled run; "
                    "per-run lengths unavailable"
                )
            elif len(set(self._w11_run_capped_lens)) > 1:
                unproj["quantitative_ms_abundance"] = (
                    "wave11 run-level sampling draws heterogeneous row counts per sampled run "
                    f"(min={min(self._w11_run_capped_lens)}, max={max(self._w11_run_capped_lens)})"
                )

        if cfg.use_wave11_shards and self._w11_phys_all_rows > 0:
            has_rt = self.pool_sizes["ms_retention_time"] > 0
            has_im = self.pool_sizes["ms_ion_mobility"] > 0
            if has_rt and has_im and not cfg.balanced_wave11_phys:
                reason = (
                    "sampled from combined w11_phys_all_pool (balanced_wave11_phys=False); "
                    "individual RT vs IM split is stochastic"
                )
                unproj["ms_retention_time"] = reason
                unproj["ms_ion_mobility"] = reason
        return unproj

    def _recipe_draw_for_elig_step(self, stream_name: str, elig_step: int) -> int:
        plan = self._recipe_plans.get(stream_name)
        if plan is None or plan.desired_per_step <= 0:
            return 0
        if plan.total_budget is not None and plan.eligible_steps and plan.eligible_steps > 0:
            return self._scheduled_draws_for_step(plan.total_budget, plan.eligible_steps, elig_step)
        return plan.desired_per_step

    def _cap_aux_draw(
        self,
        stream_name: str,
        req_per_step: int,
        step_i: int,
        *,
        elig_steps: int | None = None,
        elig_step_idx: int | None = None,
    ) -> int:
        req = max(0, int(req_per_step))
        if req <= 0 or not self.config.use_multipass_recipe:
            return req
        plan = self._recipe_plans.get(stream_name)
        if plan is not None and plan.total_budget is not None and plan.eligible_steps > 0:
            n_elig = int(elig_steps) if elig_steps is not None else int(plan.eligible_steps)
            s_idx = int(elig_step_idx) if elig_step_idx is not None else int(step_i)
            eff_budget = min(int(plan.total_budget), req * max(1, n_elig))
            return self._scheduled_draws_for_step(eff_budget, max(1, n_elig), s_idx)
        return req

    def step_allocation(self, step: int) -> StepStreamAllocation:
        """Compute exact per-stream sampler request counts for 1-indexed ``step``."""
        step_i = int(step)
        stg = self.stage_for_step(step_i)
        cfg = self.config
        bs = self.batch_size
        aux_scale = self.aux_scale
        avail = self.pool_sizes

        counts: dict[str, int] = {name: 0 for name in self._canonical_streams}
        sub_counts: dict[str, int] = {
            "qabund_w10": 0,
            "w11_runs": 0,
            "w11_phys_all": 0,
            "w10_ms1_half": 0,
            "qad_i": 0,
            "qad_ii": 0,
            "w11_phys_s1_buckets": 0,
            "w11_phys_s1_per_bucket": 0,
            "mapp_draw": 0,
            "fast_ms_bulk_pos": 0,
            "fast_ms_rt": 0,
            "fast_ms_im": 0,
            "fast_ms_ms1_half": 0,
        }

        if cfg.use_multipass_recipe:
            n_elut_i = self._recipe_draw_for_elig_step("class1_elution_ms", step_i)
            n_elut_ii = self._recipe_draw_for_elig_step("class2_elution_ms", step_i)
            n_elut_untyped = (
                self._recipe_draw_for_elig_step("untyped_elution_ms", step_i)
                if cfg.use_untyped_elution_ms
                else 0
            )
            n_aff_qi = self._recipe_draw_for_elig_step("class1_quantitative_affinity", step_i)
            n_aff_li = self._recipe_draw_for_elig_step("class1_qualitative_binding", step_i)
            n_aff_qii = self._recipe_draw_for_elig_step("class2_quantitative_affinity", step_i)
            n_aff_lii = self._recipe_draw_for_elig_step("class2_qualitative_binding", step_i)
            n_stab = self._recipe_draw_for_elig_step("peptide_mhc_stability", step_i)
            n_tc_i = self._recipe_draw_for_elig_step("class1_tcell_response", step_i)
            n_tc_ii = self._recipe_draw_for_elig_step("class2_tcell_response", step_i)
            n_proc = self._recipe_draw_for_elig_step("antigen_processing_cleavage", step_i)
            n_bulk_recipe = self._recipe_draw_for_elig_step("bulk_proteomics_digests", step_i)
        elif cfg.protected_core_famo:
            n_elut_i = max(1, int(round(bs * (0.23 if cfg.boost_cls2_ba else 0.25))))
            n_elut_ii = max(1, int(round(bs * (0.23 if cfg.boost_cls2_ba else 0.25))))
            n_elut_untyped = (
                max(1, int(round(bs * 0.04)))
                if (cfg.use_untyped_elution_ms and avail["untyped_elution_ms"] > 0)
                else 0
            )
            n_aff_qi = max(1, int(round(bs * 0.14)))
            n_aff_li = max(1, int(round(bs * 0.02)))
            n_aff_qii = max(1, int(round(bs * (0.20 if cfg.boost_cls2_ba else 0.16))))
            n_aff_lii = max(1, int(round(bs * 0.02)))
            n_stab = max(1, int(round(bs * 0.08)))
            n_tc_i = max(1, int(round(bs * 0.04)))
            n_tc_ii = max(1, int(round(bs * 0.03)))
            n_proc = (
                max(1, int(round(bs * 0.03))) if avail["antigen_processing_cleavage"] > 0 else 0
            )
            n_bulk_recipe = (
                max(16, int(round(bs * 0.02))) if avail["bulk_proteomics_digests"] > 0 else 0
            )
        else:
            n_elut_i = max(1, int(round(bs * 0.22)))
            n_elut_ii = max(1, int(round(bs * (0.22 if cfg.is_v8 else 0.20))))
            n_elut_untyped = (
                max(1, int(round(bs * 0.04)))
                if (cfg.use_untyped_elution_ms and avail["untyped_elution_ms"] > 0)
                else 0
            )
            n_aff_qi = max(1, int(round(bs * 0.12)))
            n_aff_li = max(1, int(round(bs * 0.03)))
            n_aff_qii = max(1, int(round(bs * (0.14 if cfg.is_v8 else 0.11))))
            n_aff_lii = max(1, int(round(bs * 0.03)))
            n_stab = max(1, int(round(bs * (0.10 if cfg.is_v8 else 0.08))))
            n_tc_i = max(1, int(round(bs * 0.07)))
            n_tc_ii = max(1, int(round(bs * 0.07)))
            proc_frac = 0.06 if int(cfg.q1_num_buckets) >= 5 else 0.04
            n_proc = (
                max(1, int(round(bs * proc_frac)))
                if avail["antigen_processing_cleavage"] > 0
                else 0
            )
            n_bulk_recipe = 1

        if cfg.use_multipass_recipe:
            n_bulk = int(n_bulk_recipe)
            used_prim = (
                n_elut_i
                + n_elut_ii
                + n_elut_untyped
                + n_aff_qi
                + n_aff_li
                + n_aff_qii
                + n_aff_lii
                + n_stab
                + n_tc_i
                + n_tc_ii
                + n_proc
                + n_bulk
            )
            surplus = max(0, bs - used_prim)
            if surplus > 0:
                e1_plan = self._recipe_plans.get("class1_elution_ms")
                e2_plan = self._recipe_plans.get("class2_elution_ms")
                e1_uncapped = e1_plan is None or e1_plan.max_total_draws is None
                e2_uncapped = e2_plan is None or e2_plan.max_total_draws is None
                if e1_uncapped and e2_uncapped:
                    n_elut_i += surplus // 2
                    n_elut_ii += surplus - (surplus // 2)
                elif e1_uncapped:
                    n_elut_i += surplus
                elif e2_uncapped:
                    n_elut_ii += surplus
        else:
            n_bulk = max(
                1,
                bs
                - n_elut_i
                - n_elut_ii
                - n_elut_untyped
                - n_aff_qi
                - n_aff_li
                - n_aff_qii
                - n_aff_lii
                - n_stab
                - n_tc_i
                - n_tc_ii
                - n_proc,
            )

        if float(cfg.enzyme_contrast_weight) > 0.0 and avail["bulk_proteomics_digests"] > 0:
            n_bulk = max(16, n_bulk)

        counts["class1_elution_ms"] = min(avail["class1_elution_ms"], n_elut_i)
        counts["class2_elution_ms"] = min(avail["class2_elution_ms"], n_elut_ii)
        counts["untyped_elution_ms"] = (
            min(avail["untyped_elution_ms"], n_elut_untyped) if cfg.use_untyped_elution_ms else 0
        )
        counts["class1_quantitative_affinity"] = min(
            avail["class1_quantitative_affinity"], n_aff_qi
        )
        counts["class1_qualitative_binding"] = min(avail["class1_qualitative_binding"], n_aff_li)
        counts["class2_quantitative_affinity"] = min(
            avail["class2_quantitative_affinity"], n_aff_qii
        )
        counts["class2_qualitative_binding"] = min(avail["class2_qualitative_binding"], n_aff_lii)
        counts["peptide_mhc_stability"] = min(avail["peptide_mhc_stability"], n_stab)
        counts["class1_tcell_response"] = min(avail["class1_tcell_response"], n_tc_i)
        counts["class2_tcell_response"] = min(avail["class2_tcell_response"], n_tc_ii)
        counts["antigen_processing_cleavage"] = min(avail["antigen_processing_cleavage"], n_proc)
        counts["bulk_proteomics_digests"] = min(avail["bulk_proteomics_digests"], n_bulk)

        # MAPP proteasome degradomics is owned by the allocator and works even when
        # independent antigen_processing_cleavage is empty (#309).
        n_mapp_avail = avail["mapp_proteasome_ms"]
        if n_mapp_avail > 0:
            if int(cfg.mapp_batch_size) > 0:
                mapp_req = int(cfg.mapp_batch_size)
            elif counts["antigen_processing_cleavage"] > 0:
                mapp_req = max(8, counts["antigen_processing_cleavage"] // 2)
            else:
                mapp_req = max(1, min(8, bs))
            if bs < 8:
                mapp_req = min(mapp_req, bs)
            mapp_draw = min(n_mapp_avail, mapp_req)
            sub_counts["mapp_draw"] = mapp_draw
            counts["mapp_proteasome_ms"] = mapp_draw

        aux_k = max(1, int(cfg.aux_every_k_steps))
        run_aux_step = (aux_k <= 1) or (((step_i - 1) % aux_k) == 0)
        aux_elig_steps = (self.total_steps + aux_k - 1) // aux_k
        aux_elig_idx = ((step_i - 1) // aux_k) + 1

        # Auxiliary streams gated by configured CLI overrides + multipass epoch caps
        if run_aux_step and avail["paired_tcr_recognition"] > 0:
            n_tp = max(1, int(round(int(cfg.tcr_paired_batch_size) * aux_scale)))
            n_tp = self._cap_aux_draw(
                "paired_tcr_recognition",
                min(avail["paired_tcr_recognition"], n_tp),
                step_i,
                elig_steps=aux_elig_steps,
                elig_step_idx=aux_elig_idx,
            )
            counts["paired_tcr_recognition"] = min(avail["paired_tcr_recognition"], n_tp)
        if cfg.use_wave10_shards:
            if avail["yeast_display_binding"] > 0 and not cfg.suppress_raw_yeast:
                n_yeast_base = (
                    72 if cfg.use_multipass_recipe else (48 if cfg.protected_core_famo else 80)
                )
                n_yeast = max(1, int(round(n_yeast_base * aux_scale)))
                counts["yeast_display_binding"] = min(avail["yeast_display_binding"], n_yeast)
            sub_counts["w10_ms1_half"] = max(1, int(round(16 * aux_scale)))
            if avail["nk_receptor_binding"] > 0 and not cfg.suppress_raw_nk:
                n_nk = max(1, int(round((24 if cfg.protected_core_famo else 32) * aux_scale)))
                n_nk = self._cap_aux_draw(
                    "nk_receptor_binding", min(avail["nk_receptor_binding"], n_nk), step_i
                )
                counts["nk_receptor_binding"] = min(avail["nk_receptor_binding"], n_nk)
            if self._qabund_w10_rows > 0 and not cfg.suppress_raw_qms:
                n_qa = max(1, int(round((16 if cfg.protected_core_famo else 24) * aux_scale)))
                sub_counts["qabund_w10"] = min(self._qabund_w10_rows, n_qa)
        if cfg.use_wave11_shards and self._w11_run_count > 0 and not cfg.suppress_raw_qms:
            sub_counts["w11_runs"] = min(self._w11_run_count, max(2, int(round(2 * aux_scale))))
        w11_rows_exact = 0
        if sub_counts["w11_runs"] > 0 and self._w11_run_capped_lens:
            if len(set(self._w11_run_capped_lens)) == 1:
                w11_rows_exact = sub_counts["w11_runs"] * self._w11_run_capped_lens[0]
        counts["quantitative_ms_abundance"] = sub_counts["qabund_w10"] + w11_rows_exact

        if cfg.use_wave11_shards and self._w11_phys_all_rows > 0:
            if cfg.balanced_wave11_phys:
                n_phys = max(32, int(round(32 * aux_scale)))
                counts["ms_retention_time"] = min(avail["ms_retention_time"], n_phys)
                counts["ms_ion_mobility"] = min(avail["ms_ion_mobility"], n_phys)
            else:
                sub_counts["w11_phys_all"] = min(self._w11_phys_all_rows, 24)
                if avail["ms_retention_time"] > 0 and avail["ms_ion_mobility"] == 0:
                    counts["ms_retention_time"] = sub_counts["w11_phys_all"]
                elif avail["ms_ion_mobility"] > 0 and avail["ms_retention_time"] == 0:
                    counts["ms_ion_mobility"] = sub_counts["w11_phys_all"]

        if avail["pdb_crystal_registers"] > 0:
            n_pdb = self._cap_aux_draw(
                "pdb_crystal_registers", min(avail["pdb_crystal_registers"], 16), step_i
            )
            counts["pdb_crystal_registers"] = min(avail["pdb_crystal_registers"], n_pdb)
        if run_aux_step and avail["apc_perturbation_contrasts"] > 0:
            n_apc = max(1, int(round(int(cfg.apc_batch_size) * aux_scale)))
            counts["apc_perturbation_contrasts"] = min(avail["apc_perturbation_contrasts"], n_apc)

        # Pair / contrast streams
        if (
            run_aux_step
            and cfg.use_wave11_shards
            and avail["paired_dia_vs_dda_ms"] > 0
            and float(stg["dia_dda_weight"]) > 0.0
        ):
            n_diadda = max(1, int(round(64 * aux_scale)))
            counts["paired_dia_vs_dda_ms"] = min(avail["paired_dia_vs_dda_ms"], n_diadda)
        if (
            run_aux_step
            and float(cfg.nested_consistency_weight) > 0.0
            and avail["class2_nested_set_pairs"] > 0
        ):
            n_nested = max(1, int(round(int(cfg.nested_batch_pairs) * aux_scale)))
            counts["class2_nested_set_pairs"] = min(avail["class2_nested_set_pairs"], n_nested)
        if run_aux_step and float(cfg.quant_allele_diff_weight) > 0.0:
            if self._qad_i_rows > 0 and int(cfg.quant_allele_diff_pairs_i) > 0:
                n_qad_i = max(1, int(round(int(cfg.quant_allele_diff_pairs_i) * aux_scale)))
                sub_counts["qad_i"] = min(self._qad_i_rows, n_qad_i)
            if self._qad_ii_rows > 0 and int(cfg.quant_allele_diff_pairs_ii) > 0:
                n_qad_ii = max(1, int(round(int(cfg.quant_allele_diff_pairs_ii) * aux_scale)))
                sub_counts["qad_ii"] = min(self._qad_ii_rows, n_qad_ii)
            counts["cross_allele_affinity_pairs"] = sub_counts["qad_i"] + sub_counts["qad_ii"]

        if self.exact_ligand_batch_size:
            from presto.training.ligand_epoch import ligand_cursor

            sizes = (avail["class1_elution_ms"], avail["class2_elution_ms"])
            prev = ligand_cursor(sizes, self.exact_ligand_batch_size, step_i - 1)
            end = ligand_cursor(sizes, self.exact_ligand_batch_size, step_i)
            counts["class1_elution_ms"] = end[0] - prev[0]
            counts["class2_elution_ms"] = end[1] - prev[1]

        # Fast peptide-only MS pass is gated strictly by BOTH batch_size > 0 AND weight > 0 (#309).
        n_fp_req = (
            int(cfg.fast_peptide_ms_batch_size)
            if (int(cfg.fast_peptide_ms_batch_size) > 0 and float(cfg.fast_peptide_ms_weight) > 0.0)
            else 0
        )
        if n_fp_req > 0:
            if avail["bulk_proteomics_digests"] > 0:
                sub_counts["fast_ms_bulk_pos"] = min(
                    avail["bulk_proteomics_digests"],
                    max(1, int(round(n_fp_req * 0.14))),
                )
            if avail["ms_retention_time"] > 0:
                sub_counts["fast_ms_rt"] = min(
                    avail["ms_retention_time"],
                    max(0, int(round(n_fp_req * 0.24))),
                )
            if avail["ms_ion_mobility"] > 0:
                sub_counts["fast_ms_im"] = min(
                    avail["ms_ion_mobility"],
                    max(0, int(round(n_fp_req * 0.24))),
                )
            n_ms1_min = min(int(cfg.w10_ms1_pos_rows), int(cfg.w10_ms1_neg_rows))
            if n_ms1_min > 0:
                sub_counts["fast_ms_ms1_half"] = min(
                    n_ms1_min,
                    max(0, int(round(n_fp_req * 0.05))),
                )

        return StepStreamAllocation(
            step=step_i,
            stage=stg,
            counts=counts,
            sub_counts=sub_counts,
        )

    def project_epoch_coverage(
        self,
        *,
        over_epoch_warn_threshold: float = 30.0,
    ) -> list[dict[str, Any]]:
        """Project exact run-wide per-stream draws and epochs from the shared step allocator."""
        unproj = self.unprojectable_streams()
        totals: dict[str, int] = {name: 0 for name in self._canonical_streams}
        fast_totals: dict[str, int] = {name: 0 for name in self._canonical_streams}
        for s in range(1, self.total_steps + 1):
            alloc_s = self.step_allocation(s)
            for name, cnt in alloc_s.counts.items():
                totals[name] += int(cnt)
            sc = alloc_s.sub_counts
            if sc.get("fast_ms_bulk_pos", 0) > 0:
                fast_totals["bulk_proteomics_digests"] += int(sc["fast_ms_bulk_pos"])
            if sc.get("fast_ms_rt", 0) > 0:
                fast_totals["ms_retention_time"] += int(sc["fast_ms_rt"])
            if sc.get("fast_ms_im", 0) > 0:
                fast_totals["ms_ion_mobility"] += int(sc["fast_ms_im"])
        for name, fcnt in fast_totals.items():
            totals[name] += fcnt

        rows: list[dict[str, Any]] = []
        listed_names: list[str] = [cfg_s.stream_name for cfg_s in self.recipe.streams]
        listed_set = set(listed_names)
        for name in sorted(self._canonical_streams):
            if name not in listed_set and (totals.get(name, 0) > 0 or name in unproj):
                listed_names.append(name)

        for name in listed_names:
            cfg_s = self.recipe.get(name) if self.recipe.has(name) else None
            n_pool = self.pool_sizes.get(name, 0)
            unproj_reason = unproj.get(name)
            projectable = unproj_reason is None
            plan = self._recipe_plans.get(name)
            min_conflict = bool(plan.min_conflict) if plan is not None else False
            conflict_reason = plan.conflict_reason if plan is not None else None
            total_draws = int(totals.get(name, 0))
            per_step: int | float = (
                (total_draws // self.total_steps)
                if (total_draws % self.total_steps == 0)
                else round(float(total_draws) / float(self.total_steps), 4)
            )
            epochs = (float(total_draws) / float(n_pool)) if n_pool > 0 else 0.0
            if not projectable:
                status = "unprojectable"
            elif n_pool <= 0 or total_draws <= 0:
                status = "inactive"
            elif min_conflict:
                status = "min_rows_cap_conflict"
            elif epochs < 1.0:
                status = "under_1_epoch"
            elif epochs > float(over_epoch_warn_threshold):
                status = "high_repeat_warning"
            else:
                status = "ok"
            rows.append(
                {
                    "stream_name": name,
                    "pool_rows": n_pool,
                    "draws_per_step": None if not projectable else per_step,
                    "projected_total_draws": None if not projectable else total_draws,
                    "fast_ms_projected_draws": int(fast_totals.get(name, 0)),
                    "projected_epochs": None if not projectable else round(epochs, 2),
                    "stratify_by": cfg_s.stratify_by if cfg_s is not None else None,
                    "stratum_temperature": (
                        cfg_s.stratum_temperature if cfg_s is not None else 1.0
                    ),
                    "status": status,
                    "projectable": projectable,
                    "unprojectable_reason": unproj_reason,
                    "min_rows_conflict": min_conflict,
                    "conflict_reason": conflict_reason,
                }
            )
        return rows

    def format_projected_epoch_table(
        self,
        *,
        over_epoch_warn_threshold: float = 30.0,
    ) -> str:
        """Render the Step-0 projected epoch table using the exact runner allocation."""
        proj = self.project_epoch_coverage(over_epoch_warn_threshold=over_epoch_warn_threshold)
        return str(
            self.recipe.format_projected_epoch_table(
                self.pool_sizes,
                batch_size=self.batch_size,
                total_steps=self.total_steps,
                over_epoch_warn_threshold=over_epoch_warn_threshold,
                projected_rows=proj,
            )
        )


def summarize_batch_input_output_coverage(
    rows: Sequence[Any],
    *,
    apc_rows: Sequence[Any] = (),
    indirect_ms_batch: Any | None = None,
    indirect_assay_batch: Any | None = None,
) -> dict[str, Any]:
    """Audit active inputs and output endpoint families present in one assembled training step."""
    all_rows = list(rows) + list(apc_rows)
    ep_counts: dict[str, int] = {}
    inputs: dict[str, int] = {
        "peptides": 0,
        "flanks": 0,
        "mhc_grooves": 0,
        "mhc_stalks": 0,
        "tcr_paired": 0,
        "tcr_single_chain": 0,
        "enzyme": 0,
        "endolysosomal_enzyme": 0,
        "perturbations_components": 0,
        "cytokines": 0,
        "interventions": 0,
        "cell_type": 0,
        "source_expression": 0,
        "delivery_exogenous": 0,
        "delivery_endogenous": 0,
        "assay_method": 0,
        "ms_assay": 0,
        "precursor_charge": 0,
        "physical_prep_covariates": 0,
        "tcell_protocols": 0,
    }
    from presto.data.assay_routing import is_endolysosomal_observation

    for r in all_rows:
        ep = str(getattr(r, "endpoint", "") or "")
        ep_counts[ep] = ep_counts.get(ep, 0) + 1
        if getattr(r, "peptide", ""):
            inputs["peptides"] += 1
        mhc_t = getattr(r, "mhc", ()) or ()
        if mhc_t:
            inputs["mhc_grooves"] += 1
            if any(getattr(m, "stalk1", None) or getattr(m, "stalk2", None) for m in mhc_t):
                inputs["mhc_stalks"] += 1
        ta = bool(getattr(r, "tcr_a", ""))
        tb = bool(getattr(r, "tcr_b", ""))
        if ta and tb:
            inputs["tcr_paired"] += 1
        elif ta or tb:
            inputs["tcr_single_chain"] += 1
        ctx = getattr(r, "context", None)
        if ctx is not None:
            if ctx.source_n or ctx.source_c or ctx.candidate_junctions:
                inputs["flanks"] += 1
            if ctx.enzyme:
                inputs["enzyme"] += 1
            if is_endolysosomal_observation(r):
                inputs["endolysosomal_enzyme"] += 1
            if any(
                getattr(c, "state", "intact") != "intact" for c in (ctx.components or {}).values()
            ):
                inputs["perturbations_components"] += 1
            if ctx.cytokines:
                inputs["cytokines"] += 1
            if ctx.interventions:
                inputs["interventions"] += 1
            if ctx.cell_type_override or ctx.cell_type:
                inputs["cell_type"] += 1
            if ctx.source_expression is not None:
                inputs["source_expression"] += 1
            if ctx.delivery in ("peptide", "preformed_pmhc"):
                inputs["delivery_exogenous"] += 1
            elif ctx.delivery in ("endogenous", "protein"):
                inputs["delivery_endogenous"] += 1
            if ctx.ms_assay:
                inputs["ms_assay"] += 1
            if ctx.preparation or ctx.observation:
                inputs["physical_prep_covariates"] += 1
            if ctx.in_vivo_exposure or ctx.apc_context or ctx.culture_protocol:
                inputs["tcell_protocols"] += 1
        if getattr(r, "assay_method", None) is not None:
            inputs["assay_method"] += 1
        prov = getattr(r, "provenance", None) or {}
        if isinstance(prov, dict) and prov.get("precursor_charge") is not None:
            inputs["precursor_charge"] += 1

    indirect_summary: dict[str, int] = {}
    if indirect_ms_batch is not None:
        for attr in (
            "within_sample_groups",
            "bulk_same_protein_pairs",
            "mhc_same_protein_pairs",
            "within_sample_pairs",
            "double_diff_quads",
            "asymmetric_lod_pairs",
        ):
            val = getattr(indirect_ms_batch, attr, None)
            if val:
                indirect_summary[f"ms_{attr}"] = len(val)
    if indirect_assay_batch is not None:
        for attr in (
            "processing_groups",
            "processing_same_substrate_pairs",
            "processing_within_sample_pairs",
            "processing_double_diff_quads",
            "yeast_groups",
            "yeast_within_sample_pairs",
            "yeast_double_diff_quads",
            "nk_groups",
            "nk_within_sample_pairs",
            "nk_double_diff_quads",
        ):
            val = getattr(indirect_assay_batch, attr, None)
            if val:
                indirect_summary[f"assay_{attr}"] = len(val)

    return {
        "total_rows": len(all_rows),
        "endpoint_counts": dict(sorted(ep_counts.items())),
        "input_coverage": inputs,
        "indirect_batches": indirect_summary,
    }


def sample_auxiliary_streams_for_step(
    alloc: StepStreamAllocation,
    *,
    rng: random.Random,
    tc_paired_pool: Any = None,
    yeast_pool: Any = None,
    nk_pool: Any = None,
    qabund_pool: Any = None,
    w11_run_sampler: Any = None,
    w11_rt_pool: Any = None,
    w11_im_pool: Any = None,
    w11_phys_all_pool: Any = None,
    w11_phys_buckets: Sequence[Sequence[Any]] = (),
    crystal_pool: Any = None,
    apc_pool: Any = None,
    w11_diadda_pool: Any = None,
    nested_sampler: Any = None,
    qad_sampler_i: Any = None,
    qad_sampler_ii: Any = None,
    w10_ms1_pos: Sequence[Any] = (),
    w10_ms1_neg: Sequence[Any] = (),
    mapp_pool: Any = None,
    draw_seq_fn: Any = None,
    quant_allele_diff_hard_frac: float = 0.65,
    sample_aux_contrasts: bool = True,
) -> dict[str, list[Any]]:
    """Execute all auxiliary & pair stream draws strictly from a ``StepStreamAllocation`` (#256).

    Never calls ``.sample()`` on streams allocated 0 draws (including stage-gated auxiliaries),
    guaranteeing exact equality between projected and realized sampler requests.
    """
    c = alloc.counts
    sc = alloc.sub_counts
    raw_aux: list[Any] = []

    if tc_paired_pool is not None and c.get("paired_tcr_recognition", 0) > 0:
        raw_aux.extend(tc_paired_pool.sample(rng, int(c["paired_tcr_recognition"])))

    if yeast_pool is not None and c.get("yeast_display_binding", 0) > 0:
        raw_aux.extend(yeast_pool.sample(rng, int(c["yeast_display_binding"])))

    if sc.get("w10_ms1_half", 0) > 0 and w10_ms1_pos and w10_ms1_neg:
        n_ms1 = int(sc["w10_ms1_half"])
        if draw_seq_fn is not None:
            raw_aux.extend(draw_seq_fn(w10_ms1_pos, n_ms1, rng, name="w10_ms1_pos"))
            raw_aux.extend(draw_seq_fn(w10_ms1_neg, n_ms1, rng, name="w10_ms1_neg"))
        else:
            raw_aux.extend(rng.sample(w10_ms1_pos, min(n_ms1, len(w10_ms1_pos))))
            raw_aux.extend(rng.sample(w10_ms1_neg, min(n_ms1, len(w10_ms1_neg))))

    if nk_pool is not None and c.get("nk_receptor_binding", 0) > 0:
        raw_aux.extend(nk_pool.sample(rng, int(c["nk_receptor_binding"])))

    if qabund_pool is not None and sc.get("qabund_w10", 0) > 0:
        raw_aux.extend(qabund_pool.sample(rng, int(sc["qabund_w10"])))

    if w11_run_sampler is not None and sc.get("w11_runs", 0) > 0:
        raw_aux.extend(w11_run_sampler(n_runs=int(sc["w11_runs"]), max_per_run=16))

    if sc.get("w11_phys_s1_buckets", 0) > 0 and w11_phys_buckets:
        n_b = min(int(sc["w11_phys_s1_buckets"]), len(w11_phys_buckets))
        per_b = max(1, int(sc.get("w11_phys_s1_per_bucket", 16)))
        for pb in rng.sample(w11_phys_buckets, n_b):
            raw_aux.extend(rng.sample(pb, min(per_b, len(pb))))
    elif sc.get("w11_phys_all", 0) > 0 and w11_phys_all_pool is not None:
        raw_aux.extend(w11_phys_all_pool.sample(rng, int(sc["w11_phys_all"])))
    else:
        if w11_rt_pool is not None and c.get("ms_retention_time", 0) > 0:
            raw_aux.extend(w11_rt_pool.sample(rng, int(c["ms_retention_time"])))
        if w11_im_pool is not None and c.get("ms_ion_mobility", 0) > 0:
            raw_aux.extend(w11_im_pool.sample(rng, int(c["ms_ion_mobility"])))

    if crystal_pool is not None and c.get("pdb_crystal_registers", 0) > 0:
        raw_aux.extend(crystal_pool.sample(rng, int(c["pdb_crystal_registers"])))

    mapp_rows = (
        list(mapp_pool.sample(rng, int(c["mapp_proteasome_ms"])))
        if (mapp_pool is not None and c.get("mapp_proteasome_ms", 0) > 0)
        else []
    )
    if mapp_rows:
        raw_aux.extend(mapp_rows)

    apc_batch = (
        list(apc_pool.sample(rng, int(c["apc_perturbation_contrasts"])))
        if (
            sample_aux_contrasts
            and apc_pool is not None
            and c.get("apc_perturbation_contrasts", 0) > 0
        )
        else []
    )
    dia_dda_batch = (
        list(w11_diadda_pool.sample(rng, int(c["paired_dia_vs_dda_ms"])))
        if (
            sample_aux_contrasts
            and w11_diadda_pool is not None
            and c.get("paired_dia_vs_dda_ms", 0) > 0
        )
        else []
    )
    nested_batch = (
        list(nested_sampler.sample(rng, int(c["class2_nested_set_pairs"])))
        if (
            sample_aux_contrasts
            and nested_sampler is not None
            and c.get("class2_nested_set_pairs", 0) > 0
        )
        else []
    )
    qad_batch: list[Any] = []
    if sample_aux_contrasts and qad_sampler_i is not None and sc.get("qad_i", 0) > 0:
        qad_batch.extend(
            qad_sampler_i.sample(
                rng,
                int(sc["qad_i"]),
                hard_close_fraction=float(quant_allele_diff_hard_frac),
            )
        )
    if sample_aux_contrasts and qad_sampler_ii is not None and sc.get("qad_ii", 0) > 0:
        qad_batch.extend(
            qad_sampler_ii.sample(
                rng,
                int(sc["qad_ii"]),
                hard_close_fraction=float(quant_allele_diff_hard_frac),
            )
        )

    return {
        "raw_aux": raw_aux,
        "mapp_rows": mapp_rows,
        "apc_batch": apc_batch,
        "dia_dda_batch": dia_dda_batch,
        "nested_batch": nested_batch,
        "qad_batch": qad_batch,
    }


def sample_fast_peptide_ms_for_step(
    alloc: StepStreamAllocation,
    *,
    rng: random.Random,
    bulk_pool: Any = None,
    w11_rt_pool: Any = None,
    w11_im_pool: Any = None,
    w10_ms1_pos: Sequence[Any] = (),
    w10_ms1_neg: Sequence[Any] = (),
    draw_seq_fn: Any = None,
    augment_bulk_fn: Any = None,
) -> dict[str, Any]:
    """Execute allocator-owned fast peptide-only MS draws with separate aug counts (#309).

    Guarantees ZERO pool or RNG consumption whenever the allocator requested 0 fast MS rows
    (e.g., when ``fast_peptide_ms_weight == 0`` or ``fast_peptide_ms_batch_size == 0``).
    """
    sc = alloc.sub_counts
    n_bulk = int(sc.get("fast_ms_bulk_pos", 0))
    n_rt = int(sc.get("fast_ms_rt", 0))
    n_im = int(sc.get("fast_ms_im", 0))
    n_ms1 = int(sc.get("fast_ms_ms1_half", 0))
    raw_rows: list[Any] = []
    rows: list[Any] = []
    augmented_added = 0
    realized = {"bulk_pos": 0, "rt": 0, "im": 0, "ms1_pos": 0, "ms1_neg": 0}

    if n_bulk > 0 and bulk_pool is not None and len(bulk_pool) > 0:
        fp_bulk_pos = list(bulk_pool.sample(rng, n_bulk))
        realized["bulk_pos"] = len(fp_bulk_pos)
        raw_rows.extend(fp_bulk_pos)
        if callable(augment_bulk_fn):
            aug_out = list(augment_bulk_fn(fp_bulk_pos))
            augmented_added += max(0, len(aug_out) - len(fp_bulk_pos))
            rows.extend(aug_out)
        else:
            rows.extend(fp_bulk_pos)
    if n_rt > 0 and w11_rt_pool is not None and len(w11_rt_pool) > 0:
        rt_out = list(w11_rt_pool.sample(rng, n_rt))
        realized["rt"] = len(rt_out)
        raw_rows.extend(rt_out)
        rows.extend(rt_out)
    if n_im > 0 and w11_im_pool is not None and len(w11_im_pool) > 0:
        im_out = list(w11_im_pool.sample(rng, n_im))
        realized["im"] = len(im_out)
        raw_rows.extend(im_out)
        rows.extend(im_out)
    if n_ms1 > 0 and w10_ms1_pos and w10_ms1_neg:
        if draw_seq_fn is not None:
            p_out = list(draw_seq_fn(w10_ms1_pos, n_ms1, rng, name="fp_ms1_p"))
            n_out = list(draw_seq_fn(w10_ms1_neg, n_ms1, rng, name="fp_ms1_n"))
        else:
            p_out = list(rng.sample(w10_ms1_pos, min(n_ms1, len(w10_ms1_pos))))
            n_out = list(rng.sample(w10_ms1_neg, min(n_ms1, len(w10_ms1_neg))))
        realized["ms1_pos"] = len(p_out)
        realized["ms1_neg"] = len(n_out)
        raw_rows.extend(p_out)
        raw_rows.extend(n_out)
        rows.extend(p_out)
        rows.extend(n_out)

    return {
        "rows": rows,
        "raw_rows": raw_rows,
        "requests": {
            "bulk_pos": n_bulk,
            "rt": n_rt,
            "im": n_im,
            "ms1_pos": n_ms1,
            "ms1_neg": n_ms1,
        },
        "realized": realized,
        "augmented_rows_added": int(augmented_added),
    }


@contextmanager
def _training_attention(*, disable_cudnn_sdpa: bool) -> Generator[None, None, None]:
    """Avoid repeated cuDNN attention plan builds for variable sequence shapes."""
    if not disable_cudnn_sdpa:
        yield
        return

    import torch

    backend = torch.backends.cuda
    previous = backend.cudnn_sdp_enabled()
    try:
        backend.enable_cudnn_sdp(False)
        print("[v6] cuDNN SDPA disabled for training and validation", flush=True)
        yield
    finally:
        backend.enable_cudnn_sdp(previous)
