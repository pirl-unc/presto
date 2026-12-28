"""One-hour budgets using aggregate counts from the Wave I I0 console and summary."""

import json
import math
from pathlib import Path

POOL = {
    "class1_elution_mono": 953666,
    "class1_elution_multi": 1465410,
    "class2_elution": 885043,
    "untyped_elution": 513599,
    "class1_quant_affinity": 219581,
    "class1_qual_binding": 45108,
    "class2_quant_affinity": 107108,
    "class2_qual_binding": 457821,
    "stability": 19625,
    "class1_t_cell": 96422,
    "class2_t_cell": 56856,
    "paired_tcr": 20814,
    "processing": 342644,
    "bulk": 2105127,
    "apc_pairs": 1915625,
    "crystal": 151,
    "nested_pairs": 323668,
    "cross_allele_pairs": 852235,
    "yeast": 728695,
    "nk": 46493,
    "quantitative_ms_rows": 3792080,
    "retention": 2782384,
    "mobility": 1319562,
    "dia_dda_pairs": 7545,
}


def hours_to_ms(steps, reserve_s):
    return round((3600 - reserve_s) * 1000 / steps, 3)


def budget(size):
    mono = POOL["class1_elution_mono"]
    multi = POOL["class1_elution_multi"]
    draws = round(size * 0.28)
    mono_draws = round(draws * 0.35)
    multi_draws = draws - mono_draws
    steps = math.ceil((mono + multi) / draws)
    split_steps = max(math.ceil(mono / mono_draws), math.ceil(multi / multi_draws))
    return {
        "base_batch": size,
        "draws_i": draws,
        "mono_per_step": mono_draws,
        "multi_per_step": multi_draws,
        "steps_i_draw_equivalent": steps,
        "max_mono_coverage_at_draw_equivalent": min(1.0, steps * mono_draws / mono),
        "ms_i_draw_equivalent": hours_to_ms(steps, 0),
        "ms_i_draw_equivalent_reserving_6min": hours_to_ms(steps, 360),
        "steps_i_both_pools_lower_bound": split_steps,
        "ms_i_both_pools": hours_to_ms(split_steps, 0),
        "ms_i_both_pools_reserving_6min": hours_to_ms(split_steps, 360),
        "minimum_constant_draws_per_step_at_draw_equivalent": {
            k: math.ceil(rows / steps) for k, rows in POOL.items()
        },
    }


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "results" / "budget.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "basis": "I0 28% class I, 35% mono. Overlapping pools. Zero replay.",
                "pool_rows_or_pairs": POOL,
                "targets": [budget(size) for size in (1024, 2048, 4096)],
            },
            indent=2,
        )
        + "\n"
    )
