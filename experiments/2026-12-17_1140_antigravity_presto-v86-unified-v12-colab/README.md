# Presto V8.6 (Frozen Architecture) on Unified Hitlist v12 Corpus — Colab Run

- **Experiment ID:** `2026-12-17_1140_antigravity_presto-v86-unified-v12-colab`
- **Date:** 2026-12-17
- **Agent / Model:** Antigravity
- **Git Branch / Commit:** `feat/unified-hitlist-v12-corpus` (`b1aa81d2`, PR `#220`, closes `#219`)
- **Reproducibility Bundle:** `experiments/2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}`

## Goal

Run the **architecture-frozen Presto V8.6 (`ff0e064a`)** model on our **unified, single-folder Hitlist v12 corpus** (`presto-checkpoints:/2026-12-17_presto-v12-unified/`, 0-leakage verified, `test_accessed = False`, `use_thymic_tolerance = False`) for 3,000 steps (`M_5.3M`, seed 42) — combining:
1. V8.5h's proven `10/10` causality configuration (`joint_causal`: `--dedicated-ms-encoder --detach-q5-upstream --protected-core-famo`, no progressive staging collapse),
2. V8.6's 3 targeted upgrades (`--distinct-binding-assay-heads`, `--use-core-groove-contact`, `--init-structural-priors`), and
3. Unified Hitlist v12 data (`+51.6k` Kim 2014 / MHCflurry Class I quantitative affinity incl. Mamu/BoLA canonical aliases, `1,596` verified human & non-human mutant MHCs + `9,514` swine SLA-1 point mutants, `26,388` half-life rows incl. `4,495` `<6 min` left-censored subthreshold rows, `25,477` v12 method-conflict tags, `399,331` paired APC KO contrasts, `800,080` display/RPLD binding curves incl. `8,248` bat `Ptal-N*01:01`, and `4.06M` FK-linked DIA/DDA quantitative MS).

## Dataset & Embargo Contract

- **Source:** Hitlist bundle `2026-12-17T00-22-52Z` + `training_corpus/v12/` (`hitlist==2.155.0`), compiled by `data/build_v12_unified_corpus.py` into `presto-checkpoints:/2026-12-17_presto-v12-unified/`.
- **Embargo:** Exact canonical `ClassSeparatedProtectedIndex` (`64,189` protected peptides across 15 canonical VAL panels + sealed TEST `2026-12-03_clean-disjoint-split-v2`, `test_accessed = False`), independently verified `0` train leakage across all 19 shards; `Gallus` and `Canis` strictly excluded from train.

## Status

- Launched on Colab (see live log & Modal sync `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V86_unified_v12_s42__*`). Closeout metrics, val/test tables, and canonical `experiments/experiment_log.md` entry will be added upon completion.
