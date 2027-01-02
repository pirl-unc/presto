# Wave J — Single-Factor Tier-1 Comparative Screen on Standalone Hitlist `v16` (`SCHEMA_VERSION = 8`)

- **Date:** `2026-12-28`
- **Agent:** Antigravity
- **Experiment Directory:** `experiments/2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/`
- **Launcher:** `scripts/launch_wave_j_v16_tier1_screen.py`
- **Dataset Contract:** Standalone `SCHEMA_VERSION = 8` Hitlist `v16` (`presto-checkpoints/2026-12-28_hitlist-v16-open-release/`, `14/14` byte-verified, zero legacy supplement, `test_accessed = False`, canonical `TEST` and unpublished UNC NUT carcinoma strictly sealed).
  - Unlocks `#1792`/`#1793` balanced Cysteine chemistry (`unalkylated` `19.51%`, `open_cysteinylation` `19.80%`, `alkylated` `19.97%`, `mixed` preserved + `ms_reduction_reagent` + `ms_alkylation_timing`, `0` normalizer remapped rows).
  - Unlocks `#1794` unseen-study MS physics validation (`806,965` val RT + `558,387` val TIMS IM, `0` PMID overlap).
  - Unlocks `#1795` leak-free `structural_registers.parquet` (`463` train / **`102` held-out validation** PDB complexes [`70` Class I + `32` Class II, `27` non-tethered], `0` I/L overlap; legacy PDB-151 disabled on `v16`).
  - Unlocks `98.01%` proteome flanking coverage and 3-way `bulk_ms_peptides.parquet` split (`2.05M` lab digests via `LabDigestionHead`, `209k` MAPP proteasome IP, `79k` synthetic MS1).
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`, `seed=42`).

---

## 1. Strict Single-Factor Comparative Matrix (`J0`–`J7`)

Base fast recipe (`J1` anchor): `G1` (`sliding_softpocket_fixed__add_proj`, `M_5.3M`, `~13.85M` params), `bs=2048`, `steps=2000` (`~0.39` Class I epoch — `4×` more data than Wave I `1k × bs=1024`), `eval_every=500`, `lr=5.6e-4`, `warmup=150`, WSD `decay=0.30`, `muon_adamw`, `--use-tensor-collation`, `--separate-lab-digestion`, `--aux-every-k-steps 4`, `--fast-peptide-ms-batch-size 1024`, `--use-crystal-registers` (`v16` train-only `463` PDB complexes), `--use-shared-bank-negatives --shared-bank-k-neg 50 --shared-bank-hard-k 8 --shared-bank-size 56 --shared-bank-disjoint-sets 500`.

| Arm | Run Name | Single Factor Varied | Reference Anchor | Est. Wall Clock / Cost (`H100!`) | Question Answered |
|---|---|---|---|---:|---|
| **`J0`** | `J0_ctrl_10x_G1_v16_2k_bs2048_s42` | `--use-shared-bank-negatives` OFF (`10:1` OTF + `hnm_every=4`) | Control vs. `J1` | `~2.7 h / $10.70` | Does `50:1` rotating shared-bank + zero-pass replay beat `10:1` OTF+HNM on accuracy AND cost? |
| **`J1`** | `J1_anchor_sb50x_G1_v16_2k_bs2048_s42` | **Base Fast Anchor** (`50:1`, `42` fresh + `8` hard, `500` disjoint sets) | Base Anchor | `~2.1 h / $8.40` | Baseline `v16` + `50:1` performance, Cysteine gate (`Pres` vs. `MS_Obs`), & `102` PDB registers |
| **`J2`** | `J2_sb64x_G1_v16_2k_bs2048_s42` | `k_neg: 50 → 64` (`54` fresh + `10` hard, `bank=70`) | Single factor vs. `J1` | `~2.3 h / $9.10` | Does `64:1` improve extreme-tail `1:999` PPV over `50:1` (`#282` Item 1)? |
| **`J3`** | `J3_conf_k3_sb50x_G1_v16_2k_bs2048_s42` | `--conformer-kernel-size 3` (`SequenceEncoder` local conv) | Single factor vs. `J1` | `~2.2 h / $8.70` | Does Conformer `k=3` capture local anchor/sub-anchor motifs (`#282` Item 2)? |
| **`J4`** | `J4_conf_k5_sb50x_G1_v16_2k_bs2048_s42` | `--conformer-kernel-size 5` (`SequenceEncoder` local conv) | Single factor vs. `J1` | `~2.2 h / $8.70` | Does wider Conformer `k=5` outperform `k=3` or baseline Transformer (`#282` Item 2)? |
| **`J5`** | `J5_scale_L15M_sb50x_G1_v16_2k_bs2048_s42` | `--size-preset L_15M` (`~33.5M` shared trunk) | Single factor vs. `J1` | `~3.0 h / $11.85` | Does scaling to `~33.5M` lift `v16` + `50:1` accuracy (`#282` Item 2)? |
| **`J6`** | `J6_waveI_bio_synth_sb50x_G1_v16_2k_bs2048_s42` | Wave-I proven zero-regression bio winners (`I5` ERAP `#280` + `I6` RNA expr + `I10` `#278` NK) | Synthesis vs. `J1` | `~2.4 h / $9.50` | Do Wave I's 3 zero-regression biological wins stack additively on `v16` + `50:1`? |
| **`J7`** | `J7_full1ep_bs4096_sb50x_G1_v16_2548_s42` | `bs=4096 × 2,548 steps` (`1.00` full Class I epoch, `lr=8.0e-4`, `pms=2048`) | Horizon/mega-batch vs. `J1` | `~3.3 h / $13.04` | Does training a full `1.00` Class I epoch at `bs=4096` (`$13`) beat `0.39` epoch (`J1`) & rival `L_15M` (`J5`)? |

**Estimated Total Wave J Compute:** **`~$80` total** across all 8 arms (`~2.1–3.3 h` wall clock in parallel).

---

## 2. Evaluation & Promotion Contract

Every arm automatically logs at every `eval_every_steps` checkpoint (all `n >= 100` headline slices; canonical `TEST` and UNC NUT strictly sealed):
1. Core `n >= 100` predictive benchmarks: Class I/II `1:99` & `1:999` elution PPV, Class I/II exact IC50/Kd Spearman/Pearson/RMSE & `<=500 nM` AUROC/AUPRC, Exp HL I (`n=1,214`), OOS Jappe `Tm` (`n=400`), CD8/CD4 immunogenicity.
2. **`v16` Unseen-Study MS Physics (`#1794`):** held-out RT (`806k`) + TIMS `1/K0` (`558k`).
3. **`v16` Leak-Free Experimental PDB Crystal Registers (`#1795`):** `102` held-out validation complexes (`70` Class I + `32` Class II [`27` non-tethered], `0` I/L overlap).
4. **`#282` Item 4 Cysteine De-Biasing Validation Gate:** exact `0.0` `Pres` protocol invariance, biological `Pres` Cys neutrality ratio & AUROC on held-out in-vitro BA binders (`<=500 nM`), and 5-protocol `MS_Obs` Cys sensitivity (`unalkylated`, `alkylated+lysis_only`, `alkylated+post_elution+tcep`, `open_cysteinylation`, `mixed`).
5. **`chen_2020_b51` ERAP1-KD held-out contrasts (`19,281` pairs):** Spearman + `P2-Pro vs. P2-Ala` AUROC.
6. **Closeout:** Paired 4,000-resample bootstrap CIs on `val_predictions.npz` (`1:99`, `1:999`, `IC50`, `Exp HL`, `Tm`), plus public dev-only external check (`COLO829`/`HCC1395`, keeping UNC NUT & canonical `TEST` strictly sealed for final Hero confirmation).
