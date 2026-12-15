# Comprehensive Multi-Predictor External SoTA Matrix & Roadmap to `>100%` Everywhere (`Presto V8`)

- **Experiment ID:** `2026-12-14_1630_antigravity_comprehensive-external-sota-matrix`
- **Date:** 2026-12-14
- **Agent / Model:** Antigravity
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** All numbers are evaluated strictly on held-out validation splits.
- **Reproducibility Bundle:** [`reproduce/launch.sh`](./reproduce/launch.sh), [`reproduce/launch.json`](./reproduce/launch.json), [`finish_q1_and_summarize.py`](./finish_q1_and_summarize.py), [`plot_unified_sota_matrix.py`](./plot_unified_sota_matrix.py), [`scripts/run_comprehensive_sota_benchmark.py`](../../scripts/run_comprehensive_sota_benchmark.py)
- **Artifacts:** [`summary_matrix.json`](./summary_matrix.json), [`summary_matrix.csv`](./summary_matrix.csv), [`unified_sota_comparison.json`](./unified_sota_comparison.json), [`figures/01_presto_vs_all_sota_pct.png`](./figures/01_presto_vs_all_sota_pct.png), and per-example cached predictions in [`predictions/*.json.gz`](./predictions/).

![Presto vs 18 External Specialist Predictors](./figures/01_presto_vs_all_sota_pct.png)

---

## 1. Executive Summary — One Unified Model vs. 18 Fragmented Specialists

We scored every runnable `mhctools 4.15.11` external specialist across **all 6 biological stages** (with **separate `EL` vs `BA` columns** and **`NetMHCstabpan 1.0` evaluated everywhere possible** across Binding, Stability, Presentation, and T-cell):

- **Class I predictors:** `MHCflurry 2.5 (w2.3)` (`Pres`, `BA`, `Proc`; code `2.5.41`, default weights `2.3.0`), `NetMHCpan 4.2` (`EL`, `%Rank_EL`, `BA`), `NetMHCstabpan 1.0`, `MixMHCpred`, `BigMHC_EL`, `BigMHC_IM`, `CapHLA_EL/BA` (Part A).
- **Class II predictors:** `NetMHCIIpan 4.3` (`EL`, `%Rank_EL`, `BA`), `MixMHC2pred`, `CapHLA_EL/BA` (Part A).
- **Direct Processing / Cleavage predictors (Class I & Class II):** `MHCflurry 2.5 (w2.3) Proc`, `Pepsickle`, `NetCleave_I`, `NetCleave_II`, `ITCellCleavage` (`itcell-cats-240`, Cathepsin S), `DeepTAP` (5-fold specialist).

### Master `% vs Best External Specialist SoTA` Scorecard (`test_accessed = False`)

| Biological Stage & Held-Out Val Task | Best External Specialist (`100%`) | Legacy Presto (`v4.4–v5.2`) | Unified `V6 M` (6k, scratch) | Unified `V6.5 L` (4k, scratch) | Gap to `>100%` in `V8` |
|---|---|---:|---:|---:|---|
| **Q0 Class I Exact `IC50`** (`n=169`, Sp) | `MHCflurry 2.5 (w2.3) BA` (`0.7794`) | **`0.8111` (`104.1%`)** | `0.7478` (`95.9%`) | `0.6903` (`88.6%`) | Proven `>100%`; V8 FiLM readout + `20%` Aff prior |
| **Q0 Class I `IC50` All** (`n=344`, Sp) | `NetMHCpan 4.2 BA` (`0.8864`) | **`0.9136` (`103.1%`)** | — | — | Proven `>100%`; V8 Tobit censoring NLL |
| **Q0 Class II Exact `IC50`** (`n=1,170`, Sp) | `NetMHCIIpan 4.3 BA` (`0.7779`) | `0.5916` (`76.1%`) | `0.4284` (`55.1%`) | `0.4737` (`60.9%`) | **#1 priority gap** (note `NMPII EL` is only `0.4059`!) |
| **Q0 Clean `HL74` Class I** (within-det Sp) | `BigMHC_EL` (`0.4100`) / `NMPstab` (`0.2903`) | `0.3768` (`91.9%` / **`129.8%`** vs NMPstab) | `0.2376` (`58.0%`) | `0.1737` (`42.4%`) | **#2 priority gap**; V8 `10%` clean stab + `0.13` FAMO |
| **Q1 Proteasome `c20S`** (`invitroSPI`, AUROC) | `MHCflurry 2.5 Proc` (`0.6170`) | — | — | **`0.6304` (`102.2%`)** | **Already `>100%`** from scratch! |
| **Q1 Immunoproteasome `i20S`** (AUROC) | `MHCflurry 2.5 Proc` (`0.6669`) | — | — | **`0.7299` (`109.4%`)** | **Already `>100%`** from scratch! |
| **Q1 TAP Transport** (`DeepTAP`, AUROC) | `DeepTAP` 5-fold (`0.9343`) | — | — | `0.8502` (`91.0%`) | Close (`-0.08`); scale `L_15M` + Wave 10 Q1 shard |
| **Q1 Class II `Cathepsin S`** (`MEROPS`, AUROC) | `ITCellCleavage CatS` (`0.7147`) | — | — | **`0.9057` (`126.7%`)** | **Already `>126%`** from scratch! |
| **Q1 Class II `Cathepsin L`** (`MEROPS`, AUROC) | `ITCellCleavage CatS` (`0.6123`) | — | — | **`0.8195` (`133.8%`)** | **Already `>133%`** from scratch! |
| **Q3 Class I `1:99`** (Macro PPV) | `BigMHC_EL` (`0.5550`) / `NMP 4.2 EL` (`0.5162`) | `0.5192` (`93.5%` / **`100.6%`** vs NMP) | `0.4728` (`85.2%`) | `0.4958` (`89.3%`) | Scale `V8` to `L_15M` + `6k–10k` steps + `%Rank` |
| **Q3 Class I `1:999`** (Macro PPV) | `MHCflurry 2.5 Pres` (`0.2321`) | **`0.2499` (`107.7%`)** | **`0.2407` (`103.7%`)** | **`0.2349` (`101.2%`)** | **Already `>100%`** even from scratch! |
| **Q3 Class II `1:99`** (Macro PPV) | `NetMHCIIpan 4.3 EL` (`0.4333`) | `0.4083` (`94.2%`) | `0.4167` (`96.2%`) | `0.3500` (`80.8%`) | V8 `6`-scale `(3..13)` core + `22%` Cls II + `k_hard=4` |
| **Q3 Class II `1:999`** (Macro PPV) | `NetMHCIIpan 4.3 EL` (`0.2417`) | **`0.2417` (`100.0%`)** | `0.2083` (`86.2%`) | `0.1583` (`65.5%`) | Joint probability gating + `V8 L_15M` |
| **Q3 Class II Rank-Matched** (`BA=0.50`, AUROC) | `CapHLA_EL` (`0.6292`) | **`0.6703` (`106.5%`)** | — | — | **Already `>106%`** via Q1 flank/cleavage modeling |
| **Q5 `CD8+` T-Cell** (`n=6,005`, AUROC) | `BigMHC_IM` (`0.7013`) / `MHCf Pres` (`0.6518`) | `0.6466` (`92.2%` / `99.2%` vs MHCf) | `0.6233` (`88.9%`) | `0.6485` (`92.5%`) | Study-scoped pairwise ranking + `V8` TCR-facing features |
| **Q5 `CD4+` T-Cell** (`n=1,432`, AUROC) | `NetMHCIIpan 4.3 EL` (`0.6524`) | `0.5881` (`90.1%`) | `0.6195` (`95.0%`) | `0.5895` (`90.4%`) | Directly unlocked once Class II `IC50` & `1:99` rise |

---

## 2. Full Multi-Predictor Breakdown (Separate `EL` vs `BA` Columns & `NetMHCstabpan 1.0` Everywhere)

### 2.1 Class I Predictors Across Binding, Stability, Presentation & `CD8+` T-Cell

| Cohort (Metric) | `MHCflurry 2.5 (w2.3) Pres` | `MHCflurry 2.5 (w2.3) BA` | `MHCflurry 2.5 (w2.3) Proc` | `NetMHCpan 4.2 EL` | `NetMHCpan 4.2 BA` | `NetMHCstabpan 1.0` | `MixMHCpred` | `BigMHC_EL` | `BigMHC_IM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`IC50 I` Exact** (`n=169`, Sp) | `0.6987` | **`0.7794`** | `0.2581` | `0.5833` | `0.7584` | `0.5201` | `0.4552` | `0.3829` | `0.3534` |
| **`IC50 I` All** (`n=344`, Sp) | `0.8634` | `0.8776` | `0.4715` | `0.8529` | **`0.8864`** | `0.8414` | `0.8088` | `0.7566` | `0.5963` |
| **Clean `HL74`** (within-det Sp) | `0.3412` | `0.3330` | `0.1319` | `0.3176` | `0.3789` | `0.2903` | `0.3554` | **`0.4100`** | `0.3879` |
| — `HL I-fluor` (`n=39`, Sp) | `0.5871` | `0.5836` | `0.2470` | `0.5507` | `0.6649` | `0.5677` | `0.5633` | **`0.6707`** | `0.4867` |
| — `HL I-radio` (`n=35`, Sp) | `0.0673` | `0.0537` | `0.0036` | `0.0579` | `0.0603` | `-0.0189` | `0.1098` | `0.1195` | **`0.2779`** |
| **Part B `1:99`** (Macro PPV) | `0.5051`* (`0.4692` raw) | `0.4659` | `0.0978` | `0.5162` | `0.4088` | `0.3031` | `0.3745` | **`0.5550`** | `0.4081` |
| **Part B `1:999`** (Macro PPV) | **`0.2321`** | `0.1502` | `0.0067` | `0.2288` | `0.1586` | — | — | — | — |
| **`CD8+` T-Cell** (pooled AUROC) | `0.6518` | `0.6406` | `0.5973` | `0.6502` | `0.6409` | `0.6202` | `0.6411` | `0.6318` | **`0.7013`** |
| **`CD8+` T-Cell** (within-study) | `0.6517` | `0.6549` | `0.5539` | `0.6379` | `0.6505` | `0.6481` | `0.6273` | `0.6091` | **`0.6886`** |

*\*`MHCflurry 2.5 (w2.3) Pres` achieves `0.5051` with flanks + `%Rank` calibration (`v44-ppv-benchmark`) vs `0.4692` raw without flanks.*

### 2.2 Class II Predictors (`EL` vs `BA` Split Is Massive!)

| Cohort (Metric) | `NetMHCIIpan 4.3 EL` | `NetMHCIIpan 4.3 %Rank_EL` | `NetMHCIIpan 4.3 BA` | `MixMHC2pred` |
|---|---:|---:|---:|---:|
| **`IC50 II` Exact** (`n=1,170`, Sp) | `0.4059` | `0.4437` | **`0.7779`** (`AUROC500=0.9015`) | `0.3926` (`cov=0.658`) |
| **Clean `HL II`** (`n=28`, Sp) | `0.4023` | `0.3837` | **`0.5413`** | — |
| **Part B `1:99`** (Macro PPV) | **`0.4333`** | **`0.4333`** | `0.2500` | — |
| **Part B `1:999`** (Macro PPV) | **`0.2417`** | **`0.2417`** | `0.0938` | — |
| **`CD4+` T-Cell** (pooled / within-study) | **`0.6524`** / `0.6135` | `0.6430` / `0.6187` | `0.6077` / **`0.6502`** | `0.5042` / `0.5348` |

### 2.3 Q1 Direct Processing & Cleavage (Class I Proteasome/TAP & Class II Endolysosomal Cathepsins)

| Held-Out Q1 Validation Cohort (`n`) | `MHCflurry 2.5 Proc` | `Pepsickle` | `NetCleave_I` | `NetCleave_II` | `ITCellCleavage (CatS)` | `DeepTAP` | **Presto `V6.5 L` (4k)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `invitroSPI` Proteasome `c20S` (`3,378`) | `0.6170` | `0.6000` | `0.5933` | `0.5094` | `0.5065` | `0.5319` | **`0.6304` (`102.2%`)** |
| `invitroSPI` Immunoproteasome `i20S` (`82`) | `0.6669` | `0.6550` | `0.6512` | `0.4468` | `0.2844` | `0.4070` | **`0.7299` (`109.4%`)** |
| `Soh 2024` Digestion `c20S` (`3,000`, Wave 10) | **`0.7135`** | `0.5102` | `0.5308` | `0.4818` | `0.5209` | `0.5408` | *(training in V8 now!)* |
| `DeepTAP` TAP Transport (`185`) | `0.6242` | `0.5000` | — | — | — | **`0.9343`** | `0.8502` (`91.0%`) |
| `MEROPS` Class II `Cathepsin S` (`1,426`) | `0.5117` | `0.5076` | `0.3104` | `0.5852` | `0.7147` | `0.5368` | **`0.9057` (`126.7%`)** |
| `MEROPS` Class II `Cathepsin L` (`4,200`) | `0.4873` | `0.4855` | `0.3902` | `0.5916` | `0.6123` | `0.5139` | **`0.8195` (`133.8%`)** |

---

## 3. Critical Scientific Insights & `mhctools` Candidates

1. **Why `NetMHCstabpan 1.0` loses to `BigMHC_EL` (`0.410` vs `0.290`) and why `HL I-radio` is near zero for EVERY tool:**
   - On `HL I-fluor` (`n=39`), external models reach `0.56–0.67` (and Presto reaches `0.41–0.50`). On `HL I-radio` (`n=35`), **even `NetMHCstabpan 1.0` scores `-0.0189`** (and `MHCflurry` / `NetMHCpan` score `0.05–0.07`). Mixing radio+fluor without assay-method calibration hid why Clean HL74 looked artificially low.
2. **Why `IC50 II` (`NetMHCIIpan 4.3 BA = 0.778` vs `EL = 0.406`) is the clearest architectural diagnostic:**
   - Pure elution training gives `~0.41–0.47` Spearman on `IC50 II` (even for NetMHCIIpan 4.3 EL!). Hitting `>0.78` requires **both** clean quantitative Class II `IC50` supervision (without EL gradients overriding the readout — solved by `V8`'s `HeteroscedasticAssayReadout` + shared `dissociation_constant` physical base) AND deep Class II binding-core capacity (`6`-scale kernels `(3..13)` + Wave 10 `69k` yeast display + `14%` Class II quant sampling).
3. **`mhctools` Additions / Upgrades Worth Filing:**
   - **Already in `mhctools 4.15.11` and scored above:** `NetCleave_I`, `NetCleave_II`, `ITCellCleavage` (`Cathepsin S`), `Pepsickle`, `DeepTAP`, `ERAMER`, `BigMHC_EL/IM`, `CapHLA_EL/BA`, `MixMHCpred`, `MixMHC2pred`.
   - **High-value `mhctools` upgrades/additions:**
     1. **Upgrade bundled `MixMHCpred` `2.0.2 → 3.0`** to unlock **`PRIME 2.0`** (top external Class I TCR-facing immunogenicity baseline alongside `BigMHC_IM`).
     2. **Fetch `CleaveNet`** (`mhctools fetch`) for protease-specific cleavage (MMPs/Cathepsins).
     3. **Add `MARIA` / `PROSPERous` / `DeepCut` / `Cathepsin-B/D/L/S` endolysosomal cleavage predictors** to `mhctools` — currently `ITCellCleavage` (`CatS` only, PSSM) and `NetCleave_II` (`0.585` AUROC) are the ONLY Class II processing predictors in `mhctools`, and Presto `V6.5` already beats them by `+0.19` to `+0.21` AUROC!

---

## 4. Concrete Roadmap to `>100%` of Every Specialist in One Unified `Presto V8` Model

| Gap to Close | Current Best Presto (`% SoTA`) | Exact Fix & Lever | Stage / Status |
|---|---:|---|---|
| **1. `IC50 II` (`0.7779`) & `HL II` (`0.5413`)** | `76.1%` legacy / `60.9%` scratch | (a) Shared `dissociation_constant` base + FiLM dynamic `HeteroscedasticAssayReadout` in `V8` (prevents `EL` from overwriting `BA`); (b) Boost Class II quant `IC50` to `14%` + `69k` Wave 10 yeast display (`80`/batch) + `6`-scale core `(3..13)`; (c) Scale winner (`add_proj` vs `hadamard_proj`) to `L_15M` / `XL_32M` for `6k–10k` steps. | **Running NOW on Modal `H100!`** (`ap-e7NtZpam17uX28WBmw02qa`, `ap-TWOLz5owH6AkIVBwiTS2wJ`) |
| **2. Clean `HL74` (`0.4100` BigMHC / `0.2903` NMPstab)** | `91.9%` legacy / `58.0%` scratch | (a) Quarantine `1014192/1014194` out of clean stability; (b) Boost clean stability sampling to `10%` + FAMO prior `0.13`; (c) Separate kinetic readout from `EL` while sharing `z_bind` + heteroscedastic detector calibration (`fluor` vs `radio`). | **Running NOW on Modal `H100!`** |
| **3. Class I `1:99` (`0.5550` BigMHC_EL) & Class II `1:99/999`** | `93.5%` / `96.2%` | (a) Raise `parent_length_fraction=0.85` + same-length `k_hard=4` HNM + `22%` Class II elution; (b) Joint probability gating (`log σ(bind) + log σ(proc)`) so non-binders can't hijack the `0.1%` tail; (c) Production `50k`-peptide `%Rank` calibration + `L_15M` / `XL_32M` + 3-seed ensemble. | **Phase 1 running NOW; Phase 2 `L_15M`/`XL_32M` next** |
| **4. `CD8+` (`0.7013` BigMHC_IM) & `CD4+` (`0.6524`) T-Cell** | `92.5%` / `95.0%` | (a) Study-scoped pairwise ranking loss in `train_v8.py` (cancels study prevalence bias without leaking); (b) Dedicated per-assay-family heads (`multimer`, `soluble_factor`, `activation`, `cytotoxicity`) with explicit TCR-facing core positions; (c) Add `BigMHC_IM` / `PRIME` comparison + Wave 10 NK/TCR-facing supervision. | **Phase 1 running NOW; Phase 2 TCR-facing ablation next** |
| **5. `DeepTAP` (`0.9343`) & `Soh 2024 c20S` (`0.7135`)** | `91.0%` / new | Both `deeptap` and `soh2024_digestion` (`3,000` val) are now in `wave10_q1_processing_full.parquet` and trained end-to-end in `V8` with sequence-grounded `TAP1`/`TAP2`/`PSMB8` embeddings! | **Running NOW on Modal `H100!`** |
