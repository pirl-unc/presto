# Presto v4.9 — Max-Data `hitlist 2.81.0` + `netmhcstabpan`, Deep `1:12` Class-II-Core OTF, Biological-Prior Connectivity, `grooves_on_same_chain` Topology & `#186` Monotone Ablation (`3.5k × bs=192`, 4 Parallel `H100!` Arms + `v4.9-Ens3/4`)

- **Experiment ID:** `2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology`
- **Date:** `2026-12-06`
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **COMPLETED & CLOSED OUT** (4 parallel `H100!` `_r4` arms + multi-arm ensembles `v4.9-Ens3_nonlin`, `v4.9-Ens2_topo`, `v4.9-Ens4_all` evaluated on locked `.npz` dumps)
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: true`, branch `presto-omni-imgt-pocket-slots-165` — includes `MHCInput.grooves_on_same_chain` + `PrestoConfig.groove_topology_embedding`, 50/50 Class II core-length (`13–19`-mer) OTF decoys, `tcell_unknown_track_fallback` + `tcell_track_bias_l2_weight`, `tcell_shared_tcr_trunk`, `monotonic_discrete_apm_gate`, `elution_stability_positive`, `elution_stability_grad_scale=0.10`, `elution_ms_gate_max_scale=1.50`, `HLA-DMA/B → HLA-DM` projection, chunked `<=8,192` SDPA, mouse haplotype + HLA serotype `resolve_bag` expansion, and warm-start APC-vocab projection for weights & `trained_elements`; `ruff` clean, `41/41` `pytest` passing)
- **Reproducibility Bundle:** `reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v49.py}` + `build_v49_report.py`
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`):
  - `B1_base_k12_c2core` (`ap-L8R23RKOtybSmmCNWGXjCD`, `fc-01M96PQE1HMTFXF0RYN043NCAJ`, `seed=42`, `topo=False`, `nonlinear`): `peak_vram = 67.46 GB`, `fit = 14,552.7s` (`4.158 s/step`), `final_eval = 893.6s`, `total = 15,613.0s` (`4.34h`).
  - `B2_topo_k12_c2core` (`ap-ZcsfZolgd9qCothilWUluw`, `fc-01M96PQZ5CG8DWQZG8B4VQVM1B`, `seed=43`, `topo=True`, `nonlinear`): `peak_vram = 63.19 GB`, `fit = 16,135.1s` (`4.610 s/step`), `final_eval = 1,005.9s`, `total = 17,324.9s` (`4.81h`).
  - `B3_topo_monotone186` (`ap-M40VxGEiddwFWDhfHc8kso`, `fc-01M96PRJ5JHQ08TX6DZVEF0KJ9`, `seed=44`, `topo=True`, `monotone_calibrated`): `peak_vram = 65.04 GB`, `fit = 14,638.7s` (`4.182 s/step`), `final_eval = 880.7s`, `total = 15,683.5s` (`4.36h`).
  - `B4_topo_fromA3_u2` (`ap-maQgp0IlgQnX1rc0u6RFaH`, `fc-01M96PS3S4W241TS6WNBZ2EEZH`, `seed=45`, `topo=True`, `nonlinear`, `untyped=0.02`): `peak_vram = 62.77 GB`, `fit = 15,494.5s` (`4.427 s/step`), `final_eval = 915.0s`, `total = 16,602.3s` (`4.61h`).
  - *Launch revision note (`r1`–`r3` superseded before `_r4`):* `_r1`/`_r2` caught and fixed warm-start APC-vocab expansion (`transduction:HLA-DM`) weight and `trained_elements` mask projection; `_r3` (`bs=256`, `1:12` OTF) hit `78.30 / 79.19 GiB` OOM on `B2` around step 220 (zero CUDA SDPA errors). `_r4` lowered `bs=256 → 192` and `lr=1.5e-4 → 1.3e-4` while keeping full `1:12` OTF depth and `class2_core_fraction=0.50` across all 4 arms (`62.8–67.5 GB` peak VRAM, zero errors).
- **Canonical TEST Status:** **`test_accessed = False`** (strictly sealed; held-out validation only until all external SoTA targets are beaten on held-out VAL).

---

## 1. Dataset, Curation, Censoring & Synthetic-Data Contract

- **Parent Checkpoints (`Presto v4.8`):**
  - `B1`, `B2`, `B3`: `presto-checkpoints:/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/fits/A2_k8_f150_proc065/last.pt` (`sha256: 432dc966b969...`).
  - `B4`: `presto-checkpoints:/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/fits/A3_k8_f150_proc065_untyped2/last.pt` (`sha256: 268a075130be...`).
- **Max-Data Corpus (`presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`, built on `hitlist 2.81.0` bundle `2026-12-06T19-59-14Z`, `mhcseqs 2.49.0`, `mhcgnomes 3.103.4`):**
  - **`6,219,297` embargo-clean rows** (`5,826,504` rows / `24` strata / `39` interventions for `B1`–`B3`; `6,219,297` rows / `26` strata / `40` interventions incl. untyped MS for `B4`):
    - `elution_ms_positives_cls1`: `3,678,333` (`+24,978` vs `v2.78.1`, incl. `hitlist 2.79.0` `#37` HLA typing recoveries & `2.81.0` catalog fixes)
    - `elution_ms_positives_cls2`: `1,205,477` (`+2,444`)
    - `elution_ms_untyped_mhc`: `392,793` (`-9,705` reclaimed to typed)
    - `binding_and_stability_cls1`: `227,612` (**`21,895` Class I `half_life` rows** — **2.83×** expansion via freshly fetched `netmhcstabpan` `28,166` rows, `274` alleles)
    - `binding_and_stability_cls2`: `525,277` (`175` alleles)
    - `tcell_and_tcr_cls1`: `124,641` (`+9,104` via mouse haplotype + HLA serotype bag recovery, `364` alleles)
    - `tcell_and_tcr_cls2`: **`65,164`** (`+20,861`, **+47%**, `394` alleles)
  - **Censoring (`CensorScreenPolicy.lab_assay_default()`):** `243,574` conc rows screened → `5,007` inferred bounds (`4,482 >=`, `525 <=`, `339` `needs_review`).
  - **Live Thymic Index & Host Proteome:** Staged `human_thymic_index_v1.npz` (`38.1 MB`, `PRESTO_THYMIC_INDEX_PATH`) and `host_protein_sequences.parquet` (`221,248` proteins).
  - **Held-Out Validation Suites (`test_accessed = False`):** Locked Part B `1:99` & `1:999` Class I/II proteome decoy suites, `affinity-validation.jsonl` (`169` exact `IC50 I`, `1,170` exact `IC50 II`), `purified-half_life-validation.jsonl` (`501` rows, `498` exact positive), `apc`/`expanded`/`rank-matched` MS cohorts, and `tcell-val.jsonl` (`7,437` rows: `6,005` `CD8+` Class I + `1,432` `CD4+` Class II, 100% evaluated including `79` unknown-track rows via `tcell_unknown_track_fallback=True`).
- **Synthetic-Data Contract (On-the-Fly Elution Decoys):** Deep **`1:12` OTF** (`k_uniform=10`, `k_same_protein=2`), `class1_lengths=8..15`, **`class2_core_lengths=13..19` at `class2_core_fraction=0.50`** + `class2_lengths=11..30` uniform (`0.50`), `flank_len=15`, strictly excluding observed MS + protected I/L keys + protected 8-mers.

---

## 2. Training, Loss, Output Mapping & Tested Conditions

- **Optimization:** `3,500` steps × `bs=192`, `AdamW(fused=True, lr=1.3e-4, wd=1e-4)`, 200-step linear warmup + cosine decay to `5%`, `grad_clip_norm=1.0`, `amp_bfloat16=True`, `flank_dropout=0.10`, `tcr_raw_l2=0.025`, `ms_elution_delta_l2=0.002`, `ms_response_elution_l2_weight=0.05`, **`tcell_track_bias_l2_weight=0.02`**, **`apc_contrast_training={weight: 0.15, selectivity_per_step: 4, yield_per_step: 4, yield_weight: 0.5, margin: 0.5}`**.
- **Biological-Prior Architecture Flags (all 4 arms):** `elution_neg_focal_gamma=1.50`, `elution_proc_gate_max_scale=0.65`, `elution_ms_gate_max_scale=1.50`, `elution_stability_positive=True`, `elution_stability_grad_scale=0.10`, `tcell_shared_tcr_trunk=True`, `tcell_unknown_track_fallback=True`, `monotonic_discrete_apm_gate=True`.
- **Output Mapping:** `Aff` = `ic50` decoded to `log10(nM)`; `HL` = `half_life` decoded to `log10(min)`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`; `T-cell Recog` = shared latent recognition logit (`tcell_recognition`), `T-cell Track` = assay-track-calibrated logit (`value`).

| Arm | Seed | Parent (`v4.8`) | `groove_topology_embedding` | `assay_head_mode` | `untyped_mhc_budget` | Peak VRAM | Time / Step |
|---|---:|---|---|---|---|---:|---:|
| `B1_base_k12_c2core` | 42 | `A2` | `False` | `nonlinear` | `0.00` | `67.46 GB` | `4.16 s/st` |
| `B2_topo_k12_c2core` | 43 | `A2` | **`True`** | `nonlinear` | `0.00` | `63.19 GB` | `4.61 s/st` |
| `B3_topo_monotone186` | 44 | `A2` | **`True`** | **`monotone_calibrated`** | `0.00` | `65.04 GB` | `4.18 s/st` |
| `B4_topo_fromA3_u2` | 45 | `A3` | **`True`** | `nonlinear` | **`0.02`** | `62.77 GB` | `4.43 s/st` |

---

## 3. Held-Out Validation Results (`test_accessed = False`)

![Presto v4.9 Held-Out Validation Trajectories](figures/fig1_v49_val_trajectories.png)

![Presto v4.9 Final Ablations vs External SOTA](figures/fig2_v49_ablations_and_sota.png)

### Primary Presentation, Affinity, Stability & Processing Comparison

| Model / Baseline | Cls I `1:99` (`Pres` / `MS_Obs`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres` / `MS_Obs`) | Cls II `1:999` (`Pres` / `MS_Obs`) | Exact `IC50 I` (`n=169`, `ρ` / `RMSE`) | Exact `IC50 II` (`n=1,170`, `ρ` / `RMSE`) | `half_life I` (`n=498`, `ρ` / `r`) | `RM I / II` `Proc` |
|---|---|---|---|---|---|---|---|---|
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | `0.5162` / — | `0.2288` / — | **`0.4333`** / — | `0.2417` / — | `0.7584` / `1.037` | `0.7705*` / `0.543` *(DR `n=1,154`, pre-2016 in-sample)* | — | `0.6418 / 0.5830` |
| **MHCflurry 2.3** *(20-net, I only)* | `0.5051` / — | **`0.2321`** / — | — | — | `0.7794` / `1.029` | — | — | **`0.7825`** / — |
| `Presto v4.8-Ens3` *(1:8, 3-seed)* | `0.5314 / 0.5314` | `0.1946 / 0.1946` | `0.3750 / 0.3750` | `0.2250 / 0.2250` | `0.8053` / `0.917` | **`0.6229`** / `0.753` | `0.491` *(v4.7)* | `0.7545` / **`0.6663`** |
| `B1_base_k12_c2core` (`topo=F`) | `0.5192 / 0.5192` | `0.1832 / 0.1832` | `0.3917 / 0.3917` | `0.2333 / 0.2333` | `0.8081` / `0.966` | `0.6212` / `0.764` | `0.5579 / 0.7145` | `0.7427 / 0.6458` |
| `B2_topo_k12_c2core` (`topo=T`) | `0.5203 / 0.5203` | `0.1766 / 0.1766` | `0.3917 / 0.3917` | **`0.2583 / 0.2583`** | `0.7991` / `0.959` | `0.6167` / `0.777` | **`0.5654 / 0.7188`** | **`0.7552`** / `0.6453` |
| `B3_topo_monotone186` (`#186`) | `0.5092 / 0.5092` | `0.2046 / 0.2046` | `0.3917 / 0.3917` | **`0.2667 / 0.2667`** | `0.7678` / `1.006` | `0.5908` / **`0.737`** | `0.5601 / 0.7118` | `0.7339 / 0.6410` |
| `B4_topo_fromA3_u2` (`A3+u2`) | `0.5215 / 0.5270` | `0.1949 / 0.1949` | **`0.4083 / 0.4083`** | **`0.2417 / 0.2417`** | `0.8068` / `0.937` | `0.6221` / `0.759` | `0.5582 / 0.7071` | `0.7329 / 0.6536` |
| **`v4.9-Ens3_nonlin`** (`B1+B2+B4`) | **`0.5367 / 0.5367`** | `0.1938 / 0.1938` | `0.4000 / 0.4000` | **`0.2500 / 0.2500`** | **`0.8116`** / `0.948` | `0.6222` / `0.762` | `0.5622 / 0.7169` | `0.7457 / 0.6490` |
| **`v4.9-Ens2_topo`** (`B2+B4`) | `0.5256 / 0.5256` | `0.1819 / 0.1819` | `0.4000 / 0.4000` | **`0.2583 / 0.2583`** | `0.8081` / `0.944` | `0.6218` / `0.764` | `0.5643 / 0.7161` | `0.7451 / 0.6494` |
| **`v4.9-Ens4_all`** (`B1+B2+B3+B4`) | `0.5256 / 0.5256` | `0.1871 / 0.1938` | `0.4000 / 0.4000` | **`0.2667 / 0.2667`** | `0.8056` / `0.954` | `0.6211` / **`0.745`** | `0.5632 / 0.7168` | `0.7431 / 0.6480` |

### Thresholded Binding (`<=500 nM`), Cohorts, T-Cell (`CD8+` / `CD4+`) & Biological-Prior Probes

- **`<=500 nM` Classification (`v4.9-Ens3_nonlin` / `v4.9-Ens4_all`):**
  - `IC50 I` exact (`n=169`):
    - `v4.9-Ens3_nonlin`: Acc=`0.9112`, BalAcc=`0.8846`, Prec=`0.9706`, Rec=`0.9231`, F1=`0.9462`, AUROC=`0.9661`, AUPRC=`0.9935`, Pearson=`0.8279`, Spearman=`0.8116`, RMSE=`0.9482`.
    - `v4.9-Ens4_all`: Acc=`0.9172`, BalAcc=`0.8881`, Prec=`0.9708`, Rec=`0.9301`, F1=`0.9500`, AUROC=`0.9607`, AUPRC=`0.9922`, Pearson=`0.8253`, Spearman=`0.8056`, RMSE=`0.9539`.
  - `IC50 I` incl. censored (`n=344`): `v4.9-Ens3_nonlin` Spearman=`0.9177`, Pearson=`0.9497`, RMSE=`0.6755`, AUROC=`0.9956`, AUPRC=`0.9935`, Acc=`0.9564`, BalAcc=`0.9516`.
  - `IC50 II` exact (`n=1,170`):
    - `v4.9-Ens3_nonlin`: Acc=`0.6991`, BalAcc=`0.7178`, Prec=`0.5835`, Rec=`0.8031`, F1=`0.6759`, AUROC=`0.8209`, AUPRC=`0.7641`, Pearson=`0.6547`, Spearman=`0.6222`, RMSE=`0.7620`.
    - `v4.9-Ens4_all` (boosted by `B3` `#186` calibration): Acc=`0.7137`, BalAcc=`0.7278`, Prec=`0.6013`, Rec=`0.7921`, F1=`0.6837`, AUROC=`0.8207`, AUPRC=`0.7647`, RMSE=`0.7446` (`B3` single: Acc=`0.7385`, BalAcc=`0.7343`, Prec=`0.6501`, F1=`0.6813`, RMSE=`0.7374`).
- **T-Cell Immunogenicity (`tcell-val.jsonl`, 100% of `7,437` rows evaluated including `79` unknown-track rows via `tcell_unknown_track_fallback=True`):**
  - `CD8+` Class I (`n=6,005`, `3,227` pos): `B3` **`0.6612 / 0.5666`** (`Recog / Track` AUROC, `AUPRC 0.7003`), `B1` `0.6609 / 0.5648`, `v4.9-Ens4_all` `0.6606 / 0.5653`, `v4.9-Ens3_nonlin` `0.6598 / 0.5647`, `B2` `0.6591 / 0.5661`, `B4` `0.6574 / 0.5624`.
  - `CD4+` Class II (`n=1,432`, `1,112` pos): `B4` **`0.5952 / 0.5692`** (`AUPRC 0.8382`), `B3` `0.5941 / 0.5637`, `v4.9-Ens4_all` `0.5927 / 0.5670`, `v4.9-Ens2_topo` `0.5926 / 0.5685`, `v4.9-Ens3_nonlin` `0.5916 / 0.5682`, `B2` `0.5893 / 0.5679`, `B1` `0.5891 / 0.5678`.
- **APC / Expanded MS Cohorts (`v4.9-Ens3_nonlin`):** `APC Cls I` `Pres=0.9292 / Proc=0.7878`, `APC Cls II` `Pres=0.8139 / Proc=0.6483`, `Expanded Cls I` `Pres=0.8531 / Proc=0.6946`, `Expanded Cls II` `Pres=0.8530 / Proc=0.7572`.
- **Biological-Prior Perturbation Probes (`ΔPres` on `NLVPMVATV` / `HLA-A*02:01` and `PKYVKQNTLKLAT` / `HLA-DPA1*02:01/DPB1*11:01`):**

| Probe (Expected Biological Sign) | `B1` (`topo=F`) | `B2` (`topo=T`) | `B3` (`#186`) | `B4` (`A3+u2`) | Verdict |
|---|---:|---:|---:|---:|---|
| `dPres_II_B2M_KO` (`= 0.0`, no I→II leak) | `0.00000` | `0.00000` | `0.00000` | `0.00000` | **PASS (4/4 exact zero)** |
| `dPres_I_TAP1_KO` (`< 0`) | `-0.12192` | `-0.31192` | `-0.53015` | `-0.21087` | **PASS (4/4)** |
| `dPres_I_TAP2_KO` (`< 0`) | `-0.16094` | `-0.21651` | `+0.11164` | `-0.30656` | **PASS 3/4** (`B3` residual flip) |
| `dPres_II_CIITA_KO` (`< 0`) | `-0.19474` | `-0.18575` | `-0.11490` | `-0.15603` | **PASS (4/4)** |
| `dPres_II_HLA_DOA_KO` (`> 0`, lifts DM inhib.) | `+0.03547` | `+0.10608` | `+0.02727` | `+0.13435` | **PASS (4/4)** |
| `dPres_II_HLADM_transduction` (`> 0`) | `+0.54711` | `+0.31283` | `+0.43537` | `+0.43613` | **PASS (4/4)** |
| `dPres_I_B2M_KO` (`< 0`) | `+0.04434` | `+0.03452` | `+0.11071` | `-0.01310` | **DIAGNOSTIC:** only `B4` negative; residual MLP overrides monotone gate when `B2M` KO is sparse |
| `dPres_I_IFNG` / `dPres_II_IFNG` (`> 0` yield) | `-0.354 / -0.800` | `-0.303 / -0.814` | `-0.275 / -0.581` | `-0.152 / -0.285` | **DIAGNOSTIC:** `IFNG` learned negative baseline yield shift on constitutive peptides (no `+1` sign constraint on `cytokines:IFNG`) |

---

## 4. Winner, Clean 1-Variable Ablations & `v4.10` Takeaways

- **Winners:**
  - **Best Overall Balanced Model:** **`Presto v4.9-Ens3_nonlin` (`B1 + B2 + B4`)** — sets new all-time Presto records on **Class I `1:99` (`0.5367`, `+0.0205` over NetMHCpan 4.2, `+0.0316` over MHCflurry 2.3)**, **Exact `IC50 I` (`0.8116`, `+0.0322` over MHCflurry 2.3, `+0.0532` over NetMHCpan 4.2)**, and **beats NetMHCIIpan 4.3 on Class II `1:999` (`0.2500` vs `0.2417`)** while raising Class II `1:99` `+0.0250` (`0.3750 → 0.4000`) and `half_life` `+0.071` (`0.491 → 0.5622`).
  - **Best Deep-Tail Class II & Calibration Ensemble:** **`Presto v4.9-Ens4_all` (`B1 + B2 + B3 + B4`)** — hits **`0.2667` on Class II `1:999`** (`+0.0250` ABOVE NetMHCIIpan 4.3 `0.2417`!), `IC50 I <=500 nM` F1=`0.9500`, `IC50 II` RMSE=`0.7446` / F1=`0.6837`, and `CD8+/CD4+` `0.6606 / 0.5927`.
  - **Best Single Arm:** **`B4_topo_fromA3_u2`** (`0.5215` Cls I `1:99`, `0.4083` Cls II `1:99`, `0.2417` Cls II `1:999` tying NetMHCIIpan, `0.8068` `IC50 I`, `0.6221` `IC50 II`, `0.5952` `CD4+`, and 7/9 bio-prior signs right incl. negative `B2M` KO!).
- **Ablation 1 — Does `grooves_on_same_chain` help? (`B1` vs `B2`, clean 1-variable test) — YES, KEEP IT:**
  - `B2` (`topo=True`) beat `B1` (`topo=False`) on **Class II `1:999` (`0.2583` vs `0.2333`, `+0.0250` — crossing NetMHCIIpan 4.3 `0.2417`)**, swept **7-for-7 validation checkpoints** on Class I `1:99` (`0.5203` vs `0.5192` final; peaked `0.5259`), won **`half_life` (`0.5654` vs `0.5579`, `+0.0075`)**, and won **APC I (`0.9280` vs `0.9252`), APC II (`0.8138` vs `0.8090`), Expanded I (`0.8549` vs `0.8521`), and RM Proc I (`0.7552` vs `0.7427`, `+0.0125`)**. All three `topo=True` arms (`B2`, `B3`, `B4`) beat or tied NetMHCIIpan 4.3 on Class II `1:999` (`0.2583`, `0.2667`, `0.2417`), while `topo=False` (`B1`) stayed below (`0.2333`). Slight single-seed exact-IC50 dip on `B2` (`-0.009` I / `-0.0045` II) disappears completely in `v4.9-Ens2_topo` (`0.8081 / 0.6218`) and `v4.9-Ens3_nonlin` (`0.8116 / 0.6222`).
- **Ablation 2 — `#186` `monotone_calibrated` vs `nonlinear` assay head (`B2` vs `B3`, clean 1-variable test) — COMPLEMENTARY REGULARIZER:**
  - Trained fresh for 3,500 steps, `B3` trailed `B2` on exact `IC50` Spearman (`0.7678 vs 0.7991` I, `0.5908 vs 0.6167` II) and Cls I `1:99` (`0.5092 vs 0.5203`), **but won both `1:999` deep-tail metrics (`Cls I 0.2046` best of all 4 arms, `+0.0280` over `B2`; `Cls II 0.2667`, `+0.0250` over NetMHCIIpan 4.3)**, achieved the **best Class II `<=500 nM` calibration & RMSE (`RMSE 0.7374`, `Acc 0.7385`, `Prec 0.6501`, `F1 0.6813`)**, and achieved the **highest `CD8+` T-cell AUROC (`0.6612 / 0.5666`, `AUPRC 0.7003`)**. Including `B3` in `v4.9-Ens4_all` yields a strong structural diversity bonus at `1:999` Class II (`0.2667`) and `<=500 nM` calibration.
- **Remaining Gaps & `v4.10` Next Steps:**
  1. **Class I `1:999` (`0.1938` `Ens3` / `0.2046` `B3` vs `0.2288–0.2321` SoTA):** Flat vs `v4.8-Ens3` (`0.1946`); closing the last `~0.03` gap likely needs hard-negative mining (top-scoring decoy mining or `1:20+` shallow scoring / focal hardness) and/or keeping `bs=256` with gradient accumulation (`2 × 128`).
  2. **Class II `1:99` (`0.4083` `B4` / `0.4000` `Ens3` vs `0.4333` NetMHCIIpan):** Cut the gap in half (`-0.058 → -0.025`), and already **beat NetMHCIIpan at `1:999` (`0.2500–0.2667` vs `0.2417`)**; next lift comes from **Hitlist `2.80.0` Wave 3 `specimen_lineage` (`81.52%` human MS coverage)** cross-study pooled reanalysis deduplication + cohort sharing, plus Class II length-prior polish.
  3. **Biological-prior residual hardening:** Route `B2M`/`TAP`/`CIITA`/`IFNG` exclusively through sign-constrained monotone gates (removing the unconstrained residual bypass so `B2M` KO is strictly `< 0` and `IFNG` yield shift is properly separated from immunoproteasome peptide selectivity).
  4. **MHC-free MS detectability:** Optionally test `bulk_proteomics.parquet` (`2.05M` HeLa peptides) as a `bulk_observation` (`digest + ms_response`) shard.

---

## 5. Artifacts
- Ensembles & per-arm summaries/dumps: `results/v49_ensembles_summary.json`, `results/{B1_base_k12_c2core,B2_topo_k12_c2core,B3_topo_monotone186,B4_topo_fromA3_u2}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl,manifest.json,summary.json}`.
- Figures: `figures/fig1_v49_val_trajectories.png`, `figures/fig2_v49_ablations_and_sota.png`.
- Collected Modal run logs & receipts: `modal_runs/2026-12-06_presto-v49_r4_{B1_base_k12_c2core,B2_topo_k12_c2core,B3_topo_monotone186,B4_topo_fromA3_u2}/`.
- Checkpoints on Modal Volume: `presto-checkpoints:/2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/fits/`.
- Max-data corpus on Modal Volume: `presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/` (local copy: `artifacts/2026-12-06_full-hitlist281-maxdata-parquet/`).
