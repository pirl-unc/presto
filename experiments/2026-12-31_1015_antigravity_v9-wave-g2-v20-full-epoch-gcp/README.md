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

## 3. Results

_Pending completion of the 4 clean full-epoch GCP H100 runs (`G0`–`G3`). Will be populated with complete `% of External SoTA` across all 14 mutually-disjoint panels, Codex-676, `#289`, Matched-6, XSp, Causality, `s/step`, VRAM, and full-epoch unique coverage upon completion._
