# Spec: Presto V9 Forensics-Driven Tier-1 Fast Screen (`mhcseqs==2.63.0`, `F0`–`F3`)

- **Date:** 2026-12-22
- **Experiment ID:** `2026-12-22_1115_antigravity_v9-forensics-fast-screen`
- **Tier:** **Tier 1 — Fast Screen** (`M11M`, `d=256, L=4, h=8, ff=1024`, `1,500` steps × `bs=512`, `~2.2–2.8h`, `~$6–$7/arm` on GCP Spot A100-40GB)
- **Dataset & Embargo:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `test_accessed = False`, zero sidecars, zero `run_id` tables, zero runtime provenance enrichment, `mhcseqs==2.63.0`.
- **Motivation (From 2026-12-22 CPU Error Forensics):**
  Per-example `.npz` forensics ([v9_forensics_2026-12-22.json](../../reports/v9_forensics_2026-12-22.json)) pinpointed four exact root causes behind Track 2 V9's remaining gap to Track 1 `B1`:
  1. **Smoking Gun #1 (`aff_assay_offset["ic50_fluor_purified"]`):** `+1.96 log10(nM)` Class I FITC offset leaked onto Class II DELFIA fluorescence (`+2.85` bias on `V9_C`), crushing `HLA-DRB1*04:01` (`0.525 → 0.340`) and costing `2.1–2.9 pp` Class II IC50 SoTA.
  2. **Smoking Gun #2 (Shared Class I/II `pres_kd_slope` & inverted Class II `c_delta_wt`):** `PrestoV8` forced a single `pres_kd_slope`/`pres_proc_scale` onto Class I & II, causing `c_delta_wt` to damp Class II positives (`Δ = -0.346` on `HLA-DQ2.2`, `-0.443` on `HLA-DPB1*11:01`, `-0.084` on `DRB3*02:02`), losing `-5.8 pp` (`Phys → Pres`) while `B1`'s processing/loading gained `+15.4 pp`.
  3. **Smoking Gun #3 (Silent `tcell_mod_l2` typo):** Fixed in `training/train_v8.py` (`e7e14d82`: `tcell_mod` → `tcell_proto_emb`), curing the `CD8+ Multimer = 0.5039` collapse across ALL 4 arms (`F0`–`F3`).
  4. **Smoking Gun #4 (Multi-factor bundling tax):** Stripped `boost_cls2_ba=True` and reduced `allele_swap_weight` from `0.12 → 0.05` across ALL 4 arms (`F0`–`F3`) to reclaim `HL74 > 115%` and `IC50 I > 104%`.

## Strict Single-Factor Ablation Matrix

| Arm | Groove (`mhcseqs==2.63.0`) | Single Factor Changed vs `F0` | Hypothesis & Pass Gate |
|---|---|---|---|
| **`F0_anchor_surface100`** | `imgt_surface100` (100 slots) | Frozen anchor (`direct_pocket_bilinear=True`, fixed `tcell_proto_emb` L2 `0.02`, `allele_swap=0.05`, `boost_cls2_ba=False`, `surface_only` fast decoys, `--auto-resume`) | Should immediately beat `A8` (`84.0%` @1.5k) on Matched-6, `IC50 II`, `HL74`, `CD8+`, and `CD4+†` while holding `RT/IM > 100%`. |
| **`F1_core72`** | `imgt_core72` (72 slots) | Groove tier `100 → 72` only | Tests compact 72-slot zero-overflow core vs 100-slot surface at matched capacity. Promote if M6/IC50 II improves without losing CD4+/CD8+ TCR-rim signal. |
| **`F2_topopres`** | `imgt_surface100` (100 slots) | `topology_split_presentation=True`, `pres_wt_delta_bound_open=0.35` only | Eliminates inverted Class II `c_delta_wt` and lets Class II learn its own `(pres_kd_slope, pres_kd_center, pres_proc_scale)`. Promote if `1:99 II` (and `Pres >= Phys`) improves meaningfully over `F0` without hurting Class I `1:99`. |
| **`F3_cleanfluor`** | `imgt_surface100` (100 slots) | `topology_gated_aff_offset=True`, `aff_fluor_open_bound=0.5`, `aff_offset_l2_weight=0.02` only | Eliminates `+1.96` Class II fluorescence bias. Promote if Class II fluorescence bias drops near `~0`, `HLA-DRB1*04:01` & pooled `IC50 II` improve over `F0`, and Class I FITC accuracy holds. |

## Promotion Rule to Tier 2 (`Detailed`, `L18M`, `3,500` steps)
Only single-factor changes beating `F0` on their targeted forensics metric (with zero regressions on rolling last-3-eval Matched-6, `RT_unseen`, `IM`, or `9/10+` causality) will be combined into the Tier-2 `Detailed` confirmation before Tier-3 `Hero` (`5,000+` steps, 2–3 seeds).
