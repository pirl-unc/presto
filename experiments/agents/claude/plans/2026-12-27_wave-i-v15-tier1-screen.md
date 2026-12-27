# Wave I: Standalone Hitlist `v15` (`SCHEMA_VERSION = 6`) Tier-1 Single-Factor Screen (`I0`–`I12`)

- **Date:** 2026-12-27
- **Experiment Directory:** `experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/`
- **Launcher:** `scripts/launch_wave_i_v15_tier1_screen.py`
- **Dataset Contract:** 100% standalone `presto-checkpoints/2026-12-27_hitlist-v15-open-release/` (`SCHEMA_VERSION = 6`, `13/13` byte-verified files, `710.1 MiB`, `protected_embargo_peptides.json.gz`, `test_accessed = False`, zero legacy `v14b` supplement overlay, zero external teachers, zero `run_id` tables, zero runtime inference sidecars).
- **Hardware & Budget:** Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`), `13` strictly single-factor arms × `1,000` steps × `bs=1024` (`~1.02M` primary examples/arm), `eval_every=250` (4 eval snapshots → last-3-eval rolling median over `500/750/1000` + per-example `val_predictions.npz` dumps), full WSD cooldown (`lr=4.0e-4`, `warmup=100`, `wsd_decay_frac=0.30`), `seed=42`, `~1.5–2.2h/arm`, `~$75–$90` total.

## Frozen Anchor (`I0`)
- Wave G All-14 champion **`G1` (`sliding_softpocket_fixed`, `13.85M`, `11/11` causality)** with `class1_quant_stratify_power=0.80`, fast-HNM (`shared_bank=128, prefilter_topk=24, every_k=1`), `dedicated_ms_encoder=True`, `enzyme_contrast_weight=0.10`, `tcr_infonce_weight=0.15`, `torch.compile`, and ALL new `#243` / `#278` / `#280` / `source_expression` / `wide_flank_conv` flags OFF.

## Strict Single-Factor Ablation Matrix (`I0`–`I12`)
| Arm | Single Factor Changed vs. `I0` | Primary Hypothesis & Held-Out Readout |
|---|---|---|
| `I0` | *(Frozen Anchor)* | Clean standalone `v15` `SCHEMA_VERSION = 6` baseline |
| `I1` | `G1 → G3` (`pairformer_monotone_dp`, `18.2M`) | Clean `G1` vs. `G3` head-to-head with `pf=24` HNM + `power=0.80` |
| `I2` | `G1 → G0` (`sliding_softpocket`, `12.2M`) | Wave G `IC50 II` champion (`77.3%`) sanity check on `v15` |
| `I3` | `M_5.3M → L_15M` (`~30M`) | Immediate `2×` capacity scaling reward on larger clean `v15` corpus |
| `I4` | `--dedicated-ms-encoder` OFF | Cross-modality peptide encoder sharing (`#281` Axis A preview) |
| `I5` | `--use-mechanistic-erap-module` (`#280`) | Class-I sequential ERAP1/2 + `X–Pro` + `Hap1–10` + MHC capture race (`chen_2020_b51` `P2-Pro` vs. `P2-Ala`) |
| `I6` | `--use-source-expression` | `v15/expression.parquet` (`90.4%`-linked RNA) elution gain vs. expression-free calibration |
| `I7` | `#243` Elution & Bulk MS Intensity (`0.10/0.10/0.10/0.15/0.10`) | Nuisance-cancelling qMS supervision on `f_θ` & `g_θ` without distorting `<=500 nM` calibration |
| `I8` | `#278` In-Vitro Processing (`0.12/0.08/0.15`) | Pure Stage-2 cleavage supervision cancelling MS flyability (`c20S/i20S/ERAP/IRAP`) |
| `I9` | `#278` Yeast Display (`0.08/0.08/0.08/0.12`) | Pure Stage-1 `z_bind` supervision across `780k` yeast rows (cross-allele 2×2 DD) |
| `I10` | `#278` NK Libraries (`0.10/0.08/0.15`) | Pure Stage-5 NK docking supervision (`NKG2A` vs. `NKG2C` 2×2 DD) |
| `I11` | `--tcr-infonce-weight 0.30` (2×) | Up-weighting symmetric TCR InfoNCE on `198k` full Vα/Vβ variable domains |
| `I12` | `--wide-flank-conv` (`_WideFlankConv`) | Dilated `±13 aa` multi-scale flank conv covering full `flank_window = 12` (tsamerge Pepsickle/NRDC lesson) |

## Closeout & Promotion Criteria
1. Extract `val_trajectory.jsonl`, `val_predictions.npz` (`4,000`-resample paired bootstraps), Step-0 truth table, `#243`/`#278` held-out suites, and `apc_contrast_val` (`chen_2020_b51` `P2-Pro` vs. `P2-Ala` AUROC/gap) for all 13 arms.
2. Compute unlabeled background `std(logit)`, Guo temperature `T`, per-locus `HLA-A/B/C` calibration, and reference-proteome `%Rank` on top winners (per `tsamerge` findings).
3. Promote only statistically verified single-factor winners to Tier-2 (`3,000–5,000` steps × `bs=1024–2048`), then run zero-leakage external evaluation on COLO829/HCC1395 + unpublished UNC NUT carcinoma (`TC-797`/`10-15`/`14169`/`PER403` Biognosys DIA, MS Bioworks Astral DIA & PRM copies/cell).
