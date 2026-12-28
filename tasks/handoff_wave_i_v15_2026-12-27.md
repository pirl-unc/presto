# Handoff: Presto `v15` Wave I Tier-1 Screen & Post-`v15` All-Atom PTM Plan

**Date:** 2026-12-27
**Repo:** `/Users/iskander/code/presto`
**Branch:** `feat/v15-runner-proteome-expression-and-indirect-eval` (stacked on `#279`; code commit `86594435`)
**Canonical `TEST`:** Strictly sealed (`test_accessed = False` across all runs and sidecars).

---

## 1. What Is Already Done & Verified

1. **Hitlist `v15` (`SCHEMA_VERSION = 6`) Rebuilt & Synced to Modal Volume:**
   - Local: `~/.hitlist/releases/v15` (`698.6 MB`, 11 Parquet tables + `manifest.json`).
   - Modal Volume: `presto-checkpoints/2026-12-27_hitlist-v15-open-release/` (`13/13` byte-verified files, `710.1 MiB`, stale `contrasts.parquet` removed, `protected_embargo_peptides.json.gz` intact).
   - Fully self-contained (zero legacy `v14b` supplement needed): includes NetMHCIIpan-4.3 Class II BA (`+71k`), Jappe `Tm` (`3,975`), `198,226` full reconstructed Vα/Vβ TCR V-domains (`+1,837` CDR3-only), `74,847` HPA/UniProt subcellular localizations, `90.4%` expression-linked MS rows, `100%` non-blank T-cell `delivery_mode`, and `4.10M` `paired_comparisons.parquet` (`2.11M` active non-zero-delta train pairs + `19,281` held-out `chen_2020_b51_erap1_kd` val pairs).
2. **Code Stack Ready & Verified on Live `v15` (`9` commits on `feat/v15-runner-proteome-expression-and-indirect-eval`):**
   - Prior 5 stacked PRs are **20/20 GREEN CI** (`#276`, `#241`, `#275`, `#277`, `#279`).
   - New branch adds: standalone `v15` proteome/`expression.parquet` wiring, `#243`/`#278` held-out evaluators & `primary_mu` fix (`6a7bcd86`), paired-comparison zero-delta control fix + arm-B diffing + held-out contrast eval (`dba16a76`), unified assay routing + single-chain TCR + endolysosomal protease routing + plain-English internal naming (`07644d5b`), active-path centralization + single-open `HitlistV2SharedContext` (`a0ce369b`), fail-closed label/within-sample/batch integrity gates (`data/integrity_gates.py`) fixing `94,216` inverted `<LoD` labels + `SCHEMA_VERSION = 6` support (`4ed08a47`), mechanistic Class-I ERAP1/ERAP2 module (`#280`, `--use-mechanistic-erap-module`, `models/erap_kinetics.py`, `Hap1`–`Hap10` sequences, full processing panel readouts, `7776fa54`), `P2-Pro` vs. `P2-Ala` ERAP1 subpeptidome split eval (`da9941d7`), and standalone `v15` `eff_supp_dir` fix + `--wide-flank-conv` (`_WideFlankConv`, full `±13 aa` coverage of `flank_window = 12`) + `Wave I` launcher (`e50d61a6`).
3. **Post-`v15` All-Atom PTM & Shared-Capacity Plan Tracked (Non-Blocking):**
   - Issue: **[pirl-unc/presto#281](https://github.com/pirl-unc/presto/issues/281)**
   - Full two-stage spec: `experiments/agents/claude/plans/2026-12-27_all-atom-ptm-and-shared-capacity-plan.md`
   - Covers `AllAtomResidueEncoder` (`G_mono` unique-monomer batching `<0.3 ms/step`) vs. `LocalAllAtomPeptideEncoder` (`G_local_atom`), strict pre-elution biological PTM vs. post-elution prep (`Carbamidomethyl`/`TMT`/`iTRAQ`/`SILAC`) causal split, exact monoisotopic PTM `m/z` in `_PhysicalIonMobilityHead`, Axis-A sharing (`P0`/`P1`/`P2`/`P2b`/`P3`), and matched `(base, base + PTM)` `ΔiRT`/`ΔCCS` supervision once ProteomeTools/PROSPECT PTMs land in Hitlist.

---

## 2. Active Run: Wave I (`I0`–`I12`, 13 Single-Factor Arms on Standalone `v15`)

- **Experiment Dir:** `experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/`
- **Plan Spec:** `experiments/agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md`
- **Launcher:** `scripts/launch_wave_i_v15_tier1_screen.py`
- **Frozen Recipe:** `1,000` steps × `bs=1024`, `eval_every=250` (`250, 500, 750, 1000`), `lr=4.0e-4`, WSD `decay=0.30`, `PRESTO_MODAL_GPU=H100!`, `seed=42`, standalone `2026-12-27_hitlist-v15-open-release`, `test_accessed = False`, `~1.5–2.2h/arm`.

### Launched Modal Apps (`13/13` Active on `NVIDIA H100 80GB HBM3`, Commit `86594435`)

| Arm | Modal App ID | Run Name | Single Factor vs. `I0` |
|---|---|---|---|
| `I0` | `ap-U6fpGoPHhcH6cgZtb3Gc7M` | `I0_anchor_G1_v15_1k_bs1024_s42` | Frozen Anchor (`G1`, standalone `v15`) |
| `I1` | `ap-PtqZwPxI8yYaGZYNV24OJ0` | `I1_arch_G3_pairformer_v15_1k_bs1024_s42` | `G1 → G3` (`pairformer_monotone_dp`) |
| `I2` | `ap-K0aRe7XKLjW1NoryyWhXrx` | `I2_arch_G0_sliding_v15_1k_bs1024_s42` | `G1 → G0` (`sliding_softpocket`) |
| `I3` | `ap-UbgXUyVFvdx4LU8tdAAeNp` | `I3_scale_L15M_G1_v15_1k_bs1024_s42` | `M_5.3M → L_15M` (`~30M`) |
| `I4` | `ap-jzQKe1swAzrC7TN7Expqm9` | `I4_shared_enc_G1_v15_1k_bs1024_s42` | `--dedicated-ms-encoder` OFF (Axis-A preview) |
| `I5` | `ap-0Kr0QEUwnq3fg4Kj8zPuLB` | `I5_mech_erap_G1_v15_1k_bs1024_s42` | `--use-mechanistic-erap-module` (`#280`) |
| `I6` | `ap-YriLDd3oJsTtd8wzczDuUw` | `I6_src_expr_G1_v15_1k_bs1024_s42` | `--use-source-expression` (`expression.parquet`) |
| `I7` | `ap-OtIdXUh2FVO0cAl0Dxi2da` | `I7_ind_ms_243_G1_v15_1k_bs1024_s42` | `#243` Indirect Elution & Bulk MS Intensity |
| `I8` | `ap-wlZRg1HlnBFcSoRlmPxKtW` | `I8_ind_proc_278_G1_v15_1k_bs1024_s42` | `#278` Indirect In-Vitro Processing |
| `I9` | `ap-oeT0YWsnu53yfbR2r6CikT` | `I9_ind_yeast_278_G1_v15_1k_bs1024_s42` | `#278` Indirect Yeast Display Binding |
| `I10` | `ap-YzvTIWPb5Y2gEH6iLPHjnl` | `I10_ind_nk_278_G1_v15_1k_bs1024_s42` | `#278` Indirect NK Libraries (`NKG2A` vs `NKG2C`) |
| `I11` | `ap-44i6UgF36qJHhmPTATChcF` | `I11_tcr_2x_G1_v15_1k_bs1024_s42` | `--tcr-infonce-weight 0.30` (2× on full V-domains) |
| `I12` | `ap-MVtUega15NF7trCFKgrpb3` | `I12_wide_flank_G1_v15_1k_bs1024_s42` | `--wide-flank-conv` (`±13 aa` full `flank_window=12`) |

**Live `I0` Startup Verification:** Cleared all 18-stream fail-closed label/within-sample audits (`3,693` stratified parity checks, `0` violations, `test_accessed = False`), `22` active endpoints, `18` active inputs (`flanks=3499`, `cell_type=3271`, `tcr_paired=32`, `endolysosomal_enzyme=42`, `yeast_display=100 pos / 28 neg / 16 <LoD`), balanced OTF decoys on `bulk_observation` (`31/62`) & endolysosomal `digest_observation` (`7/14`), and `torch.compile` enabled cleanly on `NVIDIA H100 80GB HBM3 (79.19 GB)`.

---

## 3. Exact Commands for Next Session

### A. Monitor Running Modal Apps & Logs
```bash
/Users/iskander/code/shared-virtual-env/bin/modal app list
# Inspect any specific arm's live log:
/Users/iskander/code/shared-virtual-env/bin/modal app logs <app_id>
# Check checkpoints / val_trajectory.jsonl written to Modal Volume:
/Users/iskander/code/shared-virtual-env/bin/modal volume ls presto-checkpoints 2026-12-12_presto-v6-unified-causal-dag
```

### B. Close Out Wave I Once All 13 Arms Finish (`~2h`)
1. Pull `val_trajectory.jsonl` + `val_predictions.npz` for all 13 runs from `presto-checkpoints` into `experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/`.
2. Check **Step-0 endpoint truth table** & **observed GPU hardware** in every arm's log, verify `test_accessed = False` and zero NaNs.
3. Compute:
   - Full `All-14` / `Mean6` `% SoTA` table (final `@1000` + last-3-eval rolling median across `500/750/1000`),
   - **4,000-resample paired bootstraps** (`val_predictions.npz`) vs. `I0_anchor` for every arm `I1`–`I12`,
   - Specialized readouts: `#243` 4-metric qMS suite (`I7`), `#278` processing/yeast/NK held-out suites (`I8`–`I10`), `apc_contrast_val` `chen_2020_b51_erap1_kd` (`P2-Pro` vs. `P2-Ala` AUROC & gap on `I5`), `I4` shared vs. dedicated encoder transfer/interference, `I12` wide-flank processing lift, and `I1` (`G3`) vs. `I0` (`G1`) vs. `I3` (`L_15M`).
4. **Apply `tsamerge` Calibration & Zero-Leakage External Benchmark on Top 2–3 Winners:**
   - Compute unlabeled human-proteome background `std(pres_logit)` (check logit overconfidence vs. MHCflurry `1.34` / BigMHC `2.50`), fit Guo temperature `T` on held-out `val` NLL, check per-locus `HLA-A/B/C` calibration, and emit reference-proteome `%Rank` tables.
   - Evaluate top winners blindly on COLO829 / HCC1395 + **unpublished UNC NUT carcinoma (`TC-797`, `10-15`, `14169`, `PER403` Biognosys DIA, MS Bioworks Astral DIA & Targeted PRM copies/cell)** head-to-head against Topiary Preset 1 / 1c / 3.
5. Update `experiments/2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/README.md` and `experiments/experiment_log.md`, then synthesize proven Tier-1 winners into a **Tier-2 (`3,000–5,000` steps)** run.

### C. Open PR for This Branch (Optional Parallel Task)
```bash
git push -u origin feat/v15-runner-proteome-expression-and-indirect-eval
gh pr create --repo pirl-unc/presto \
  --base feat/indirect-assay-objectives-processing-yeast-nk \
  --title "feat(v15): standalone v15 runner, fail-closed integrity gates, SCHEMA_VERSION 6, mechanistic ERAP (#280) & Wave I launcher"
```
(Or merge the already-green `#276 → #241 → #275 → #277 → #279` stack into `main` first.)

### D. Post-`v15` Follow-Ups (When Ready)
- **Axis A Stage-1 Canonical Screen (`P0`–`P3`)** from `experiments/agents/claude/plans/2026-12-27_all-atom-ptm-and-shared-capacity-plan.md` (`#281`).
- **Paralog-summed `peptide_tpm`** in `data/source_expression_enrichment.py` if `I6_src_expr` wins.
- **Stage 2 ±PTM Benchmark (`G_mono` vs. `G_local_atom`)** once Hitlist exposes ProteomeTools/PROSPECT PTMs + endogenous ±PTM pairs.
