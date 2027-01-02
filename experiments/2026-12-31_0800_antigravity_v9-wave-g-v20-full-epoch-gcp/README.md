# Wave G — 4 Full-Epoch Hitlist v20 (`schema_version=12`) Optimal Presto V9 Variants on GCP H100

- **Experiment ID:** `2026-12-31_0800_antigravity_v9-wave-g-v20-full-epoch-gcp`
- **Date:** 2026-12-31
- **Agent / Model:** Antigravity
- **Code Commit:** `0b0ebfcb` (clean post-`#299`–`#314` consolidation: pre-dedup MS role/eligibility guards, single `PrestoConfig.preset()`/`TrainConfig` parity, policy-hashed v5 cache + release integrity SHA-256 verification, destination-stream-first I/L holdout recovering `39,033` microarray rows, observation-ID indirect deduplication, table-qualified zero-leak contrasts, continuation-fingerprint + full sampler-state auto-resume, honest preflight & comparison panel separation)
- **Hardware Contract:** 4 × `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, Flex-Start, `us-central1-{c,a,b}`, `--max-run-duration=57600s` = `16h`, `--instance-termination-action=DELETE`)
- **Dataset Contract:** Hitlist `v20` (`2026-12-31_hitlist-v20-schema12`, `schema_version=12`, verified SHA-256 integrity across all `14/14` declared Parquet tables, `test_accessed=False`, canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed)
- **GCS Run Prefix:** `gs://pirl-presto/runs/2026-12-31_0800_antigravity_v9-wave-g-v20-full-epoch-gcp`
- **GCS Inputs URI:** `gs://pirl-presto/shared/inputs/2026-12-31_v20-schema12/inputs.tar` (`sha256: 3de5ed121b6b...`)

## 1. Design Rationale (Synthesized from Wave F `% SoTA` + `s/step` + VRAM Pareto Frontier)

Wave F (`1,000` steps on Hitlist `v19`, `8/8` arms) established four decisive architectural and runtime findings:
1. **`F6` (`L` d=384 + `M3b` + `M2b_bag` + `D_B3` `shared_rope_adapter_detach_fly`) won #1 overall (`97.77%` Mean-14, `102.07%` Med-14, `94.8%` M6)** while using **14.4 GB LESS peak VRAM** than `M`-scale `F3` (`63.4 GB` vs. `77.8 GB`) because sharing the RoPE peptide stem removes the duplicate dedicated MS Transformer.
2. **`F3` (`M` + `M3b` + `M2b_bag`) was super-additive (`+8.77 pp` Mean-14 → `97.41%`, `#1` SA-I `101.8%`, `#1` `#289` `0.4932`, `10/11` Causality)** and **22% faster** (`15.21 s/step` vs. `19.48 s/step`).
3. **`F5` (`F3 + D_C2b`: QK-Norm + RMSNorm + `dropout=0.02` + Conformer `k=3`) slashed VRAM by `18.0 GB` (`59.8 GB`)** while winning `#1` MA-II (`55.6%`), `#2` M6 (`94.5%`), `#2` XSp (`98.0%`), and `10/11` Causality.
4. **`--thermodynamic-thermal-anchor` caused BOTH `F4` (`-5.79 pp`, Td50 `-20.2 pp`) and `F7` (`-5.37 pp`, Td50 `-29.3 pp`) drops.** Removing `--thermodynamic-thermal-anchor` rescues `F7` while preserving its `#1` wins on CD8 Soluble (`114.6%`), CD4 Act (`73.4%`), BA2 Fluor (`152.0%`), RT (`0.9598`), and IM (`0.9898`).

## 2. Exact Full-Epoch Hitlist `v20` Budget Contract

- **Study-deduped Hitlist `v20` train elution pool (pre-embargo):** `2,584,172` Class I + `1,067,180` Class II + `400,047` untyped (`3,651,352` typed).
- **Schedule:** `steps = 2,400`, `batch_size = 4,096`, `warmup_steps = 150`, `eval_every_steps = 800` (evals at `800 / 1,600 / 2,400` + remote H100 14-panel & Codex-676 eval at `2,400`), `wsd_decay_frac = 0.30` (cooldown Steps `1,680 → 2,400`), `aux_every_k_steps = 2` (`1,200` aux steps — `20%` more aux steps than Wave F while cutting step latency by ~15–20%), `comparison_panels = "historical"`, `cyclic_epoch_sampling = True`, `50:1` shared-bank negatives.
- **Guaranteed Full-Epoch Elution Exposure:** `2,829,600` Class I draws (`1.09×` full epoch), `2,140,800` Class II draws (`2.01×` full epoch), `393,600` untyped draws (`~1.00×` full epoch), plus `~140M` 50:1 shared-bank negatives.

## 3. Tested Variants (`G0`–`G3`)

| Arm | Run Name | Size | Params | Architectural Diff vs. `G0` | Projected `s/st` | Projected VRAM | Projected Wall |
|---|---|---|---:|---|---:|---:|---:|
| **`G0`** | `G0_F3_M_anchor_v20_ep1_s42` | `M` | ~16.9M | Exact Wave F `F3` (`lr=5.5e-4`, `exp_decay_hbond`, `bag_locus_logsumexp`, `dedicated` MS) | ~13.0s | ~77 GB | ~9.3h |
| **`G1`** | `G1_M_shared_qkn_confk3_v20_ep1_s42` | `M` | ~17.5M | `G0 + D_B3 (shared_rope_adapter_detach_fly) + D_C2b (QK-Norm, RMSNorm, dropout=0.02, Conformer k=3)` | ~13.5s | ~50 GB | ~9.6h |
| **`G2`** | `G2_F6_L_shared_ms_v20_ep1_s42` | `L` | ~41.3M | Exact Wave F `#1` `F6` (`L` d=384, `lr=4.5e-4`, `shared_rope_adapter_detach_fly`) | ~16.0s | ~63 GB | ~11.5h |
| **`G3`** | `G3_L_grand_synth_clean_v20_ep1_s42` | `L` | ~44.3M | Clean Grand Synthesis: `G2 + D_C2b + D_D2 (core_rel_surface_physchem)` — **NO thermal anchor** | ~16.0s | ~68 GB | ~11.4h |

## 4. Results (Aborted at Step ~115 & Superseded)

- **Status:** Intentionally aborted after ~45 min (Step ~115 / 2,400; all 4 VMs `presto-wg-g{0..3}-20261231` cleanly deleted, **0 stray VMs**, saving ~40 H100-hours).
- **Reason for Abort:** Adversarial code audit of `0b0ebfcb` uncovered 10 P0/P1 bugs actively impacting these runs (`aux_every_k=2` VDJdb all-positive BCE leak & `0.5×` APC, `D_D2` + `tcr_pep_attn` 638× TCR specificity mismatch on `G3`, `M2b_bag` HLA-C inversion & 6× diploid hard-neg starvation & `pi_bg` KO clamping, raw 0–255 Østerbye microarrays, Class II KO constant collapse, `D_B3` skipping `ms_physics_direct_weight` & DIA-DDA stem leak, Muon eroding PDB priors & jolting 11 zero-init gates, stale OOM peak trapping runs in `mb=2`, and `torch.compile` 8-way `Sequential` Frame-1 + FP32 eval eager-fallback storm + unfused BF16 `RMSNorm`).
- **Superseded By:** [`2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp`](../2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/README.md) on verified commit `5552eeee` (fresh GCS prefix; zero stale snapshot reuse).
