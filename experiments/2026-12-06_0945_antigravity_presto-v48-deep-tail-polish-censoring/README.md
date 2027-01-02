# Presto v4.8 — Per-Lab/Assay Censorship Inference, Deep `1:8` Tail Polish & `ms_response` Decoupling (`3k × bs=256`, 3 Parallel `H100!` Arms + `v4.8-Ens3`)

- **Experiment ID:** `2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring`
- **Date:** `2026-12-06`
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **COMPLETED & CLOSED OUT** (3 parallel `H100!` arms + 3-seed `v4.8-Ens3` evaluated on locked `.npz` dumps)
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: true`, branch `presto-omni-imgt-pocket-slots-165` — with per-lab/assay + peptide-length-aware `CensorScreenPolicy.lab_assay_default()` in `data/measurement_curation.py` + `data/corpus_builder.py`)
- **Reproducibility Bundle:** `reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v48_tail_polish.py}` + `build_v48_report.py`
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`):
  - `A1_k8_f125_msl2` (`ap-mHj6uvgG1EkHsmxPAGiEhr`, `seed=42`): `peak_vram = 61.13 GB`, `fit = 10,111.0s` (`3.370 s/step`), `final_eval = 541.1s`, `total = 10,820.7s` (`3.01h`).
  - `A2_k8_f150_proc065` (`ap-0FBaRJBE5ZAEb5XEjmJ5ac`, `seed=43`): `peak_vram = 62.59 GB`, `fit = 10,903.4s` (`3.634 s/step`), `final_eval = 569.3s`, `total = 11,670.6s` (`3.24h`).
  - `A3_k10_f125_untyped2` (`ap-WDVHuqlpobtvhHhKT1Co4q`, `seed=44`, `1:10` OTF): **FAILED early** with `RuntimeError: CUDA error: invalid configuration argument` inside `interaction_self_attn` (`models/presto.py:2881`) because `11×` OTF expansion × Class II registers × 4 heads exceeded CUDA's `gridDim.y <= 65,535` ceiling. (Fixed permanently via `<=8,192` SDPA chunking for `v4.9`.)
  - `A3_k8_f150_proc065_untyped2` (`ap-v970wlminltYy7Ed7fKbUj`, `seed=44`, controlled `untyped=0.02` replacement): `peak_vram = 62.28 GB`, `fit = 10,310.0s` (`3.437 s/step`), `final_eval = 535.0s`, `total = 11,026.7s` (`3.06h`).
- **Canonical TEST Status:** **`test_accessed = False`** (strictly sealed; held-out validation only until all external SoTA targets are beaten on held-out VAL).

---

## 1. Dataset, Curation, Censoring & Synthetic-Data Contract

- **Parent Checkpoint:** `Presto v4.7` `last.pt` (`presto-checkpoints:/2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint/fits/joint_v2_10k_bs256/last.pt`, `sha256: 0fb8c360e7a34f399e1e3cf8921dbb52f6fcb852932c5ba2a44dae528d17d049`).
- **Corpus:** `presto-checkpoints:/2026-12-04_full-hitlist276-v2-parquet/` (`5,754,420` rows without untyped MS for `A1`/`A2`; `6,156,961` rows with untyped MS for `A3`) with **`binding_and_stability_cls{1,2}.parquet` rebuilt on `hitlist 2.78.1`** (`2026-12-06T04-13-19Z`) under `CensorScreenPolicy.lab_assay_default()`:
  - Screened `243,574` quantitative binding rows → **`5,007` inferred bounds** (`4,482 >=` ceilings + `525 <=` floors, `339` `needs_review`; `study_len=3,955`, `lab_allele_len=565`, `study=254`, `lab_allele=135`, `lab_assay_len=84`, `lab_assay=14`), catching Sette/Sidney length-dependent Cheng-Prusoff ceilings (`78.1k` 9-mer, `69.8k` 10-mer, `46.7k` 15-mer, `22.6k` `H2-K*b`) and Buus `1.0 / 0.1 nM` tight-binding floors.
  - Exact within-class embargo across all 15 validation panels + sealed TEST (`64,189` unique protected peptides; `test_accessed = False`).
- **Synthetic-Data Contract (On-the-Fly Elution Decoys):** `k_uniform=6`, `k_same_protein=2` (`1:8` ratio vs `v4.7`'s `1:3`), `class1_lengths=8..15`, `class2_lengths=11..30`, `flank_len=15`, strictly excluding `1,773,937` observed MS + protected I/L keys + `208,987` protected 8-mers (`~3.39M–3.44M` fresh decoys drawn per arm across `3,000` steps).

---

## 2. Training, Loss, Output Mapping & Tested Conditions

- **Optimization:** `3,000` steps × `bs=256`, `AdamW(fused=True, lr=1.5e-4, wd=1e-4)`, 200-step linear warmup + cosine decay to `5%`, `grad_clip_norm=1.0`, `amp_bfloat16=True`, `flank_dropout=0.10`, `tcr_raw_l2=0.025`, `ms_elution_delta_l2=0.002`, **`ms_response_elution_l2_weight=0.05`**.
- **Output Mapping:** `Aff` = `ic50` decoded to `log10(nM)`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`.

| Arm | Seed | OTF Decoys (`unif`, `same`) | Tail Negative Focal (`γ`) | `proc_gate_max_scale` | `ms_response` L2 | `untyped_mhc_budget` | Status |
|---|---:|---|---:|---:|---:|---:|---|
| `A1_k8_f125_msl2` | 42 | `(6, 2)` (`1:8`) | `1.25` | `1.00` | `0.05` | `0.00` | Completed (`3,000/3,000`) |
| `A2_k8_f150_proc065` | 43 | `(6, 2)` (`1:8`) | `1.50` | `0.65` | `0.05` | `0.00` | Completed (`3,000/3,000`) |
| `A3_k10_f125_untyped2` | 44 | `(8, 2)` (`1:10`) | `1.25` | `1.00` | `0.05` | `0.02` | Failed (CUDA SDPA `gridDim.y > 65535`) |
| `A3_k8_f150_proc065_untyped2` | 44 | `(6, 2)` (`1:8`) | `1.50` | `0.65` | `0.05` | `0.02` | Completed (`3,000/3,000`) |

---

## 3. Held-Out Validation Results (`test_accessed = False`)

![Presto v4.8 Held-Out Validation Trajectories](figures/fig1_v48_val_trajectories.png)

| Model / Baseline | Cls I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls II `1:999` (`Pres` / `MS_Obs`) | Exact `IC50 I` (`n=169`, `ρ` / `RMSE`) | Exact `IC50 II` (`n=1,170`, `ρ` / `RMSE`) | `RM I / II` `Proc` |
|---|---|---|---|---|---|---|---|
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | `0.5162` / — / `0.4088` | `0.2288` / — | **`0.4333`** / — / `0.2333` | **`0.2417`** / — | `0.7584` / `1.037` | `0.7705*` / `0.543` *(DR `n=1,154`, pre-2016 in-sample)* | `0.6418 / 0.5830` |
| **MHCflurry 2.3** *(20-net, I only)* | `0.5051` / — / **`0.4659`** | **`0.2321`** / — | — | — | `0.7794` / `1.029` | — | **`0.7825`** / — |
| `Presto v4.7` *(10k parent, `1:3`, `f=0`)* | `0.4587 / 0.4762 / 0.4276` | `0.1638 / 0.1727` | `0.3417 / 0.3417 / 0.3833` | `0.2083 / 0.2167` | **`0.8089`** / `0.918` | `0.6220` / `0.751` | `0.6801 / 0.6558` |
| `A1_k8_f125_msl2` *(loss `0.0809`)* | `0.5104 / 0.5104 / 0.4296` | `0.1958 / 0.1958` | `0.3667 / 0.3667 / 0.3417` | `0.2000 / 0.2000` | `0.8042` / `0.918` | `0.6227` / `0.756` | **`0.7563`** / `0.6619` |
| **`A2_k8_f150_proc065`** *(loss `0.0778`)* | `0.5300 / 0.5300 / 0.4168` | `0.1930 / 0.1930` | **`0.3833 / 0.3833`** / `0.3750` | `0.2083 / 0.2083` | `0.8044` / **`0.916`** | `0.6218` / **`0.751`** | `0.7514` / `0.6601` |
| **`A3_k8_f150_proc065_untyped2`** *(loss `0.0834`)* | `0.5264 / 0.5264 / 0.4171` | **`0.2116 / 0.2116`** | `0.3750 / 0.3750 / 0.3667` | `0.2083 / 0.2083` | `0.7977` / `0.928` | `0.6193` / `0.760` | `0.7515` / **`0.6684`** |
| **`Presto v4.8-Ens3`** *(3-seed avg)* | **`0.5314 / 0.5314`** / `0.4279` | `0.1946 / 0.1946` | `0.3750 / 0.3750 / 0.3583` | **`0.2250 / 0.2250`** | `0.8053` / `0.917` | **`0.6229`** / `0.753` | `0.7545` / `0.6663` |

### Thresholded Binding Metrics (`<=500 nM`) for `Presto v4.8-Ens3`
- **`IC50 I` exact (`n=169`):** Acc=`0.9231`, BalAcc=`0.8759`, Prec=`0.9643`, Rec=`0.9441`, F1=`0.9541`, AUROC=`0.9551`, AUPRC=`0.9910`, Pearson=`0.8361`, Spearman=`0.8053`, RMSE=`0.9172` (`A2` single: Acc=`0.9349`, BalAcc=`0.8829`, F1=`0.9614`).
- **`IC50 I` incl. censored (`n=344`):** Acc=`0.9622`, BalAcc=`0.9596`, AUROC=`0.9942`, AUPRC=`0.9910`, Pearson=`0.9523`, Spearman=`0.9170`, RMSE=`0.6525`.
- **`ALL Class I` exact (`n=427`):** Acc=`0.8361`, BalAcc=`0.8130`, Prec=`0.8531`, Rec=`0.8971`, F1=`0.8746`, AUROC=`0.8919`, AUPRC=`0.9288`, Pearson=`0.7682`, Spearman=`0.7848`, RMSE=`0.9656`.
- **`IC50 II` exact (`n=1,170`):** Acc=`0.7128`, BalAcc=`0.7278`, Prec=`0.5997`, Rec=`0.7965`, F1=`0.6842`, AUROC=`0.8214`, AUPRC=`0.7629`, Pearson=`0.6559`, Spearman=`0.6229`, RMSE=`0.7532`.

---

## 4. Winner, Within-Experiment Comparisons & Next Steps (`v4.9`)

- **Winner:** **`A2_k8_f150_proc065` / `Presto v4.8-Ens3`** (with `A3` winning `1:999` Class I at **`0.2116`** and `RM II Proc` at **`0.6684`**).
- **What Worked Decisively:**
  1. **Class I `1:99` beats both NetMHCpan 4.2 and MHCflurry 2.3:** `v4.8-Ens3` **`0.5314`** (`+0.0727` over `v4.7` `Pres`, `+0.0152` over NetMHCpan `0.5162`, `+0.0263` over MHCflurry `0.5051`); both `f=1.50, procMax=0.65` seeds (`A2` `0.5300`, `A3` `0.5264`) clear NetMHCpan individually.
  2. **`ms_response_elution_l2_weight=0.05` cleanly decoupled `Pres` from `MS_Obs`:** exact `0.0000` `Pres`–`MS_Obs` gap on all 3 arms and `Ens3` (eliminating `v4.7`'s `+0.0175` MS-head absorption) while jumping `RM I Proc` **`+0.0744`** (`0.6801 → 0.7545`).
  3. **`focal=1.50` + `proc_gate_max_scale=0.65` beat `focal=1.25` + `proc_max=1.0`:** `A2`/`A3` beat `A1` on Class I `1:99` (`0.5300`/`0.5264` vs `0.5104`), Class II `1:99` (`0.3833`/`0.3750` vs `0.3667`, restoring `Pres > Aff`), and `A3` jumped to **`0.2116`** on Class I `1:999` (`+0.0478` vs `v4.7`).
  4. **Class II `1:999` jumped to `0.2250` on `v4.8-Ens3`** (cutting the gap to NetMHCIIpan `0.2417` in half: `-0.0334 → -0.0167`).
  5. **Exact `IC50 I` held above `0.805`** (`0.8053` `Ens3`, beating MHCflurry `0.7794` & NetMHCpan `0.7584`).
- **Remaining Gaps Guiding `v4.9`:**
  1. **Class I `1:999` (`0.2116` `A3` / `0.1946` `Ens3` vs `0.2288–0.2321`):** Still `-0.017` to `-0.037` below SoTA; with our new chunked SDPA (`<=8,192` rows), `v4.9` can safely train at `1:12–1:16` OTF decoys.
  2. **Class II `1:99` (`0.3833` `A2` / `0.3750` `Ens3` vs `0.4333` NetMHCIIpan):** Still `-0.050` below SoTA; uniform `11..30` Class II OTF decoys spend ~60% of decoy budget outside the `13–19`-mer core (`v4.9` will add length-matched Class II OTF decoys + full `v2.78.1` corpus + biological-prior fixes).

## 5. Artifacts
- Summary & ensemble JSON: `results/v48_ensemble_summary.json`, `results/{A1_k8_f125_msl2,A2_k8_f150_proc065,A3_k8_f150_proc065_untyped2}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl}`.
- Figure: `figures/fig1_v48_val_trajectories.png`.
- Collected Modal run logs & receipts: `modal_runs/2026-12-06_presto-v48_{A1_k8_f125_msl2,A2_k8_f150_proc065,A3_k8_f150_proc065_untyped2}/`.
- Checkpoints on Modal Volume: `presto-checkpoints:/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/fits/`.
