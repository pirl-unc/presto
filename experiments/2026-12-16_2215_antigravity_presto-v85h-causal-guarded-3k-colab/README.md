# Presto V8.5h — Full-Scale 3,000-Step Causal-Guarded Comparison (`compact_prog` vs `joint_causal`) on Colab GPU

- **Experiment ID:** `2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab`
- **Date:** `2026-12-16`
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **Arm 2 (`V85h_joint_causal_s42`) LIVE on Colab NVIDIA L4 (`bf16`, past Step 1,400/3,000, `10/10` Causality at Steps 500 & 1,000); Arm 1 (`V85h_compact_prog_causal_s42`) TERMINATED at Step 1,500 on Colab T4 (`fp16`) after confirming symmetry collapse (`A*02:01 == B*07:02`, `asI=1.50` flat, `IC50_II=-21.9%`).** (`test_accessed = False`, `use_thymic_tolerance = False`).
- **Motivation (directly promoted from V8.5g 4-arm ablation):**
  - `V8.5g` (`2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`) proved that combining **`dedicated_ms_encoder=True`** + **`detach_q5_upstream=True`** (`ewc=0.0`) eliminated MS→MHC Stage-1 poisoning and T-cell→Q0/Q3 Stage-4/5 drift, winning **`All-7 = 40.5%`** vs `35.4%` (`joint_control`) and `32.7%` (`progressive_soft`).
  - Two small refinements for full `3,000`-step scale:
    1. Give `ms_backbone.` / `ms_seq_encoder.` a dedicated optimizer group (`group_tag="ms_dedicated"`) with `0.5×` LR scale in Stages 2–5 (instead of `0.2×`), so `Q4_ms` learns Cys alkylation dissociation & DIA/DDA physics quickly without ever touching MHC `SequenceEncoder`.
    2. Use compact warm-up **`stage_fracs=(0.05, 0.10, 0.55, 0.15, 0.15)`** (`150` S1 → `300` S2 → `2,550` S3–S5 = **`85%`** of steps on elution!) and compare head-to-head against **`joint_causal`** (`100%` of steps on elution with the exact same causal non-interference guards).

## Tested Conditions (`M_5.3M`, `3,000` steps, `bs=256`, `lr=3.5e-4`, `seed=42`, `full_corpus`, Protected-Core FAMO + Wave 10 + refreshed 10-axis low-rank Wave 11 DIA/DDA)
1. **`V85h_compact_prog_causal_s42`**: 5-stage progressive (`stage_fracs=0.05,0.10,0.55,0.15,0.15`) + `dedicated_ms_encoder=True` + `detach_q5_upstream=True` + `stage_anchor_weight=0.0`.
2. **`V85h_joint_causal_s42`**: Joint Protected-Core FAMO + `dedicated_ms_encoder=True` + `detach_q5_upstream=True` + `stage_anchor_weight=0.0`.

## Reproducibility
- `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/runplz_presto_v6.py`
- Run metrics, `% of Best External SoTA` scoreboards, interference reports, and 10-check biological causality scorecards will be populated upon completion.
