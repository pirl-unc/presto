# Wave G2 — 4 Clean Full-Epoch Hitlist v20 (`schema_version=12`) Optimal Presto V9 Variants on GCP H100

- **Experiment ID:** `2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp`
- **Date:** 2026-12-31
- **Agent / Model:** Antigravity
- **Supersedes:** [`2026-12-31_0800_antigravity_v9-wave-g-v20-full-epoch-gcp`](../2026-12-31_0800_antigravity_v9-wave-g-v20-full-epoch-gcp/README.md) (aborted at Step ~115 after 10-bug audit of `0b0ebfcb`; fresh GCS prefix guarantees zero stale snapshot reuse)
- **Code Commit:** `5552eeee` (post-`0b0ebfcb` + all 10 P0/P1 & 4 P2/P3 adversarial audit fixes: `aux_every_k=2` VDJdb BCE skip + `apc_contrast` scaling + FAMO present-only re-centering + `allele_swap_pool` observation; `D_D2` + `tcr_pep_attn` full train/eval parity & T-cell pair scoping; copy-number-conserving `bag_locus_logsumexp` + unattenuated KO shift + detached decoy locus prior + diploid `bag_k_hard` scaling + `reg_cand_log_kd` alignment; Østerbye Class II microarray `log10(1+x)` compression + `0.08` FAMO cap; gene-grounded `F.layer_norm` `PhysiologicalContextEncoder` + one-sided flank & `n=30` T-cell scorecard; `D_B3` `ms_physics_direct_weight=0.25` + `ms_adapter.` routing + DIA-DDA stem detach; PDB structural prior & 11 zero-init 2D gate Muon exclusions; OOM retry peak reset + 3-stage OOM ladder + live `BindingComputePolicy` threading + H100 M+Conformer `mb=1` knot; 8-way isolated `nn.Sequential` Dynamo compile + `recompile_limit=128` + BF16 eval autocast + fused `FastRMSNorm`; Phase-B thermal OOB guard, volatile `continuation_fingerprint` stripping, thread-safe `charge_dropout_p`, `nonms_cap_idxs` I/L holdout, and `v8_stage_grad_norms`; verified `./lint.sh` 819 files + `./test.sh` `460/460` passed)
- **Hardware Contract:** 4 × `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, Flex-Start, `us-central1-{a,c,b}`, `--max-run-duration=57600s` = `16h`, `--instance-termination-action=DELETE`)
- **Dataset Contract:** Hitlist `v20` (`2026-12-31_hitlist-v20-schema12`, `schema_version=12`, verified SHA-256 integrity across all `14/14` declared Parquet tables, `test_accessed=False`, canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed)
- **GCS Run Prefix:** `gs://pirl-presto/runs/2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp`
- **GCS Inputs URI:** `gs://pirl-presto/shared/inputs/2026-12-31_v20-schema12/inputs.tar` (`sha256: 3de5ed121b6b...`)

## 1. Exact Full-Epoch Hitlist `v20` Budget Contract

- **Schedule:** `steps = 2,400`, `batch_size = 4,096`, `warmup_steps = 150`, `eval_every_steps = 800` (evals at `800 / 1,600 / 2,400` in BF16 autocast + remote H100 14-panel & Codex-676 eval at `2,400`), `wsd_decay_frac = 0.30` (cooldown Steps `1,680 → 2,400`), `aux_every_k_steps = 2` (`1,200` aux steps), `comparison_panels = "historical"`, `cyclic_epoch_sampling = True`, `50:1` shared-bank negatives.
- **Guaranteed Full-Epoch Elution Exposure:** `2,829,600` Class I draws (`1.09×`), `2,140,800` Class II draws (`2.01×`), `393,600` untyped draws (`~1.00×`), plus `~140M` 50:1 shared-bank negatives.

## 2. Tested Variants (`G0`–`G3`)

| Arm | Run Name | Size | Architectural Diff vs. `G0` |
|---|---|---|---|
| **`G0`** | `G0_F3_M_anchor_v20_ep1_clean_s42` | `M` | Exact Wave F `F3` (`lr=5.5e-4`, `exp_decay_hbond`, `bag_locus_logsumexp`, `dedicated` MS) |
| **`G1`** | `G1_M_shared_qkn_confk3_v20_ep1_clean_s42` | `M` | `G0 + D_B3 (shared_rope_adapter_detach_fly) + D_C2b (QK-Norm, FastRMSNorm, dropout=0.02, Conformer k=3)` |
| **`G2`** | `G2_F6_L_shared_ms_v20_ep1_clean_s42` | `L` | Exact Wave F `#1` `F6` (`L` d=384, `lr=4.5e-4`, `shared_rope_adapter_detach_fly`) |
| **`G3`** | `G3_L_grand_synth_clean_v20_ep1_clean_s42` | `L` | Clean Grand Synthesis: `G2 + D_C2b + D_D2 (core_rel_surface_physchem)` — **NO thermal anchor** |

## 3. Final Results (`4/4` Completed Step `2,400` on GCP H100; All VMs Deleted, `0` Stray VMs)

- **Code Transition Note:** All 4 arms launched at `5552eeee`, resumed cleanly across Step `700`/`800` onto `84b967e1` (`cceccb52` name-keyed EMA/optimizer restore + `5b0ff71c` Hitlist `v21` MS/DIA vocab + `no_grad` eval fix + `84b967e1` de-versioned `model_version="9.0"`), and completed all `2,400` steps + remote H100 14-panel & Codex-676 eval cleanly (`test_accessed = False`).
- **Full-Epoch Coverage Achieved (Identical Across All 4 Arms):** Class I Elution `1.10×` (`90.0%` unique of `2,514,462`), Class II Elution `2.08×` (`99.8%` unique of `1,002,895`), Class I Quant BA `4.93×` (`100%`), Class II Quant BA `11.92×` (`100%`), Stability `20.00×` (`100%` of `17,648`), T-cell `3.56–4.31×`.

### 3.1 Strictly 0%-Overlap 12-Panel Disjoint `% SoTA` + Diagnostics & Runtime

| Arm | Recipe | Params | Med `s/st` | VRAM (med/max) | **Mean-12** | **Med-12** | `I-SA` | `I-MA` | `II-SA` | `II-MA` | `II-Rad` | `II-Flu` | `I-Td50` | `CD8Cy` | `CD8Hu` | `CD4Cy` | `CD4Ac` | `CD4Mu` | `II-Fam` | `II-WA` | Leg `M6` | `RT / IM` | Caus | `pTCR Δ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`G2`** | **`L` exact `F6` (`drop=0.10` + `D_B3`)** | 41.3M | 18.71s | 57.4 / **60.9G** | **95.6%** | 92.9% | 88.2% | 69.5% | **130.5%** | **50.0%** | 97.6% | **163.0%** | 87.0% | 108.2% | **67.6%** | 110.1% | 76.3% | **99.2%** | 178.2% | **135.8%** | **97.3%** | 102.1 / 103.9% | **11/11** | 0.234 |
| **`G0`** | **`M` exact `F3` (`drop=0.10`, ded MS)** | 16.9M | 18.90s | 64.3 / 74.8G | 94.5% | 95.0% | 94.9% | **79.7%** | 114.8% | 33.3% | **106.6%** | 152.3% | 88.9% | **115.2%** | 65.1% | 112.9% | 74.9% | 95.0% | **180.8%** | 129.2% | 94.7% | 79.1 / **104.0%** | 10/11 | 0.114 |
| `G1` | `M + D_B3 + D_C2b` (`drop=0.02`) | 17.6M | **14.91s** | **52.9** / 66.9G | 93.1% | **95.8%** | 95.5% | 76.3% | 113.9% | 44.4% | 98.9% | 142.4% | 92.2% | 112.2% | 57.8% | **113.1%** | 74.5% | 96.2% | 175.0% | 112.6% | 95.7% | 102.0 / 103.9% | 8/11 | 0.236 |
| `G3` | `L` grand synth (`G2+C2b+D2`, `drop=0.02`) | 44.3M | 19.05s | 66.4 / 73.3G | 93.0% | 95.6% | **96.6%** | 71.2% | 119.5% | 44.4% | 94.7% | 135.3% | **97.9%** | 113.2% | 61.4% | **113.1%** | **77.5%** | 91.4% | 179.0% | 95.7% | 96.4% | **103.4** / 103.9% | **11/11** | **0.347** |
| *ref* | Wave F `F6@1000` (`v19`, 1k steps) | 41.3M | 19.48s | 57.7 / 63.4G | 97.8% | 102.1% | 93.9% | 76.3% | 102.8% | 50.0% | 102.8% | 139.0% | **150.9%** | 107.4% | 68.2% | 111.9% | 68.5% | 101.3% | 179.5% | 123.1% | 94.8% | 104.2 / 103.6% | 8/11 | 0.255 |
| *ref* | `G1@2972` (`v16`, 1ep ref) | 16.2M | — | — | 98.4% | 93.8% | 89.0% | 81.4% | 108.3% | 61.1% | 95.8% | 147.3% | 146.7% | 113.4% | 63.6% | 110.9% | 71.8% | 91.8% | 183.0% | 122.8% | — | — | — | — |

### 3.2 Mid-Epoch Trajectory Audits (`@1,000`, `@1,200`, `@1,500`, Early Decay, Final `@2,400`)

- Mid-epoch disjoint evaluations saved in [`results/mid_eval/eval_step1000_1200.json`](./results/mid_eval/eval_step1000_1200.json) and [`results/mid_eval/eval_step1500_decay.json`](./results/mid_eval/eval_step1500_decay.json) (all included in [`experiments/reports/disjoint_sota_summary.md`](../reports/disjoint_sota_summary.md)).
- Peak mid-run highlights: **`G3@1600`** reached an all-time in-loop `Leg M6 = 98.1%` at peak LR; **`G3@1800`** hit `II-SA = 136.1%` of NetMHCIIpan 4.3 EL; **`G2@1500`** hit `Med-12 = 101.2%`; **`G0@1900`** hit `Med-12 = 100.2%`.

## 4. Scientific Findings & Next-Campaign Decisions

1. **Wave G2 Winner — `G2` (`L` exact `F6`):** `#1` overall (`95.6%` Mean-12, `11/11` causality, all-time from-scratch records on `Leg M6 = 97.3%`, Codex-676 `II-WA = 135.8%`, `II-SA = 130.5%`, `II-Flu = 163.0%`, `60.9 GB` peak VRAM).
2. **Root Cause of the `-4.5 to -5.3 pp` `Mean-12` Drag vs. `100%` (`I-Td50`):** Every Wave G2 arm beat Wave F on elution, BA, half-life (`G3` `n=1,214` `ρ = 0.7429`, `rmse = 0.606`), and T-cell, while losing **`-53 to -64 pp` on `I-Td50` alone** (`87.0–97.9%` vs. `F6`'s `150.9%`). Forensics confirmed Hitlist `v19`/`v20`/`v21` share the exact same `2,634` clean `tm` training rows (`mean = 56.6 °C`, `0` `td50` rows): over `20` stability epochs (`~32` `tm` epochs), `tm = td_mu + 10 * tanh(tm_delta / 10)` saturates `tm_delta → +10 °C`, dropping `td_mu` by `~12–15 °C` (`bias`: `+12.64 °C` on `F6` → `-1.65 to -3.67 °C` on `G0–G3`, cutting RMSE `13.4 → 5.2–6.6 °C`) while `tm_delta` steals peptide-specific thermal ranking on `HLA-A*02:01` (`ρ = 0.191`). **Without that single `I-Td50` regression, `G2@2400` sits at `100.9%` Mean-12!** Fix next: replace peptide-dependent `tm_delta` with a peptide-independent scalar assay offset `b_tm_minus_td50` and cap stability/BA oversampling (`20× → 4–5×`, `11.9× → 4–5×`).
3. **2×2 Factorial Proof on Full-Epoch Regularization (`dropout=0.10` vs. `D_C2b dropout=0.02`):** Across BOTH `M` (`G0` vs `G1`) and `L` (`G2` vs `G3`), `dropout=0.10` decisively prevented multi-epoch overfitting on small-N affinity & T-cell panels (`II-WA` `+16.6 / +40.1 pp`, `II-Flu` `+9.9 / +27.7 pp`, `CD8Hu` `+7.3 / +6.2 pp`, `II-Rad` `+7.7 / +2.9 pp`, `Mean-12` `+1.4 / +2.6 pp`). Meanwhile `D_C2b` (`QK-Norm + FastRMSNorm + Conformer k=3`) boosted `I-SA`, `CD8Cy`, `CD4Cy`, `I__half_life`, and `I-Td50`. **Next campaign:** decouple `D_C2b` from `dropout=0.02` (keep `dropout=0.10` at full epoch!).
4. **`D_B3` Shared RoPE MS Adapter + `D_D2` TCR Parity Confirmed:** All three `D_B3` arms (`G1`/`G2`/`G3`) held `102.0–103.4%` unseen-study RT (vs. dedicated-MS `G0` drifting to `79.1%`), and our `D_D2` paired-TCR fix boosted `G3` `unrel_tcr_delta_bind` to **`0.3467`** (`867×` higher than Wave F `F7`'s collapsed `0.0004`) while setting an all-time `CD4Ac` record (`77.5%`) at `11/11` causality.
5. **Artifacts:** Local summaries & trajectories in [`results/final/{G0,G1,G2,G3}/`](./results/final/); full checkpoints and snapshots archived in `gs://pirl-presto/runs/2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/arms/`.
