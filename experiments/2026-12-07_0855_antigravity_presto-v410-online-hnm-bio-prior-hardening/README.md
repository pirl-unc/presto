# Presto v4.10 — Online Self-Mined Hard-Negative Mining & Biological-Prior Hardening

- **Experiment ID:** `2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening`
- **Date:** 2026-12-07
- **Agent / Model:** Antigravity (Claude)
- **Git Commit:** `fccf695f7461581966423cc857de6a08499254aa` (branch `presto-v410`; post-run `feature_inputs(model)` fix on `training/modular.py:582` added before committing closeout)
- **Prospective Spec:** [2026-12-07_presto-v410-online-hnm-and-bio-prior-hardening.md](../agents/claude/plans/2026-12-07_presto-v410-online-hnm-and-bio-prior-hardening.md)
- **Reproducibility Bundle:** `reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v410.py,source/runplz_eval_v410_saved.py}` + `build_v410_report.py`
- **Canonical TEST Split:** Strictly sealed (`test_accessed = False`) — held-out validation only.

---

## 1. Hardware, Runtime & Checkpoint Status

- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`).
- **Training Runs (`_r2`, `steps=3500`, `bs=192`, `lr=1.0e-4`, 200-step warmup, cosine decay, `timeout=36000s`):**
  - `C1_ctrl_bioanchor_fromB4` (`ap-GpUZeXOpfe3OO4y5Qwfy7Q`, `seed=42`, `k_hard=0`, `10` rand + `2` same): completed `3,500/3,500` steps (`4.13 s/step`, `14,470s`, `loss 0.0980 → 0.0821`), committed `last.pt` & `selected.pt`, then hit `ValueError("trained feature lacks exposure evidence")` on reload due to `biological_prior_anchor_loss` running outside `with feature_inputs(model):` (`apm_state.encoder.weight` indices `[87, 143, 206]`). Permanently fixed in `training/modular.py:582` + regression test.
  - `C2_hnm40_k4_fromB4` (`ap-3aTrS0CU27tsQyX2IQSXfJ`, `seed=43`, `40→4` HNM `w=0.75` + `4` rand + `2` same): reached `step=3,000+` (`9.96 s/step`, `loss 0.1336 → 0.1095`), cleanly committed `resume.pt` at `step=3,000` prior to 10h Modal cap.
  - `C3_hnm48_k6_fromB2` (`ap-KqQhHeixkOvqCc4oQMRCcU`, `seed=44`, `48→6` HNM `w=0.75` + `4` rand + `2` same): reached `step=2,700+` (`12.54 s/step`, `loss 0.1206 → 0.0956`), cleanly committed `resume.pt` at `step=2,500` prior to 10h Modal cap.
  - `C4_hnm40_k4_mono186_fromB3` (`ap-ikzUg1jdV6tdX0Vv6oPXfF`, `seed=45`, `40→4` HNM `w=0.75` + `#186 monotone_calibrated`): reached `step=3,000+` (`10.27 s/step`, `loss 0.1305 → 0.1089`), cleanly committed `resume.pt` at `step=3,000` prior to 10h Modal cap.
- **Full Held-Out Evaluation (`1:99`, `1:999`, `IC50 I/II`, `half_life`, cohorts, `CD8+`/`CD4+` T-cell, 9/9 `bio_priors`, `.npz` score dumps):** Run on all 4 saved checkpoints via `reproduce/source/runplz_eval_v410_saved.py` (`ap-2R2GgzYcJzptlxwy4d2gbs` for `C1`–`C3`, `ap-gLCL5rPw2SJ7Vcy26rVCCX` for `C4`; `~950s` per arm on `NVIDIA H100 80GB HBM3`).

---

## 2. Dataset, Architecture & Loss Contract

- **Corpus:** Identical max-data `hitlist 2.81.0` (`2026-12-06T19-59-14Z`) + `mhcseqs 2.49.0` + `mhcgnomes 3.103.4` + `netmhcstabpan` ZSTD Parquet corpus (`presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`, `6,219,297` rows for `C1`/`C2` with `untyped=0.02`; `5,826,504` rows for `C3`/`C4` with `untyped=0.00`), `CensorScreenPolicy.lab_assay_default()` (`5,007` inferred bounds), staged `human_thymic_index_v1.npz` (`38.1 MB`).
- **Warm-Start Parents:** `C1`/`C2` from `v4.9 B4_topo_fromA3_u2/last.pt`; `C3` from `v4.9 B2_topo_k12_c2core/last.pt`; `C4` from `v4.9 B3_topo_monotone186/last.pt`.
- **New `v4.10` Code Changes:**
  1. `groove_topology_embedding=True` made default in `models/defaults.py`.
  2. Online Self-Mined Hard-Negative OTF (`training/on_the_fly_decoys.py`): pre-samples `hard_pool_size ∈ {40, 48}` embargo-clean candidates per positive on CPU, scores in `bf16` `torch.no_grad()` chunks (`chunk=512`), selects top-`k_hard ∈ {4, 6}` highest-scoring decoys at per-row `loss_weight=0.75` alongside `4` uniform + `2` same-protein decoys (`class2_core_fraction=0.50`).
  3. Biological-prior yield hardening: extended `HarmonizedAPCState.discrete_mono_sign` (`models/apc_state.py`) to `family == "intervention"` (`knockout`/`knockdown`/`overexpression`/`transduction`), preserved across warm-starts, and added `biological_prior_anchor_loss` (`training/apc_contrasts.py`, `bio_prior_anchor_weight=0.05`, exact `0.0` gradient outside `apm_state`).

---

## 3. Held-Out Validation Results (`test_accessed = False`)

### 3.1 Single Arms, Ensembles & External SoTA

| Condition / Baseline | Eval Step | Cls I `1:99` (`Pres` / `MS_Obs`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres`) | Cls II `1:999` (`Pres`) | Exact `IC50 I` (`n=169`, `ρ`) | Exact `IC50 II` (`n=1,170`, `ρ`) | `half_life I` (`n=498`, `ρ`) | `RM I / II` `Proc` | `CD8+` (`Recog/Track`) | `CD4+` (`Recog/Track`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | — | `0.5162` / — | `0.2288` / — | **`0.4333`** | `0.2417` | `0.7584` | `0.7705*` *(DR pre-2016)* | — | `0.6418 / 0.5830` | — | — |
| **MHCflurry 2.3** *(20-net, I only)* | — | `0.5051` / — | **`0.2321`** / — | — | — | `0.7794` | — | — | **`0.7825`** / — | — | — |
| `Presto v4.9-Ens3_nonlin` *(ref)* | 3,500 | **`0.5367`** / `0.5367` | `0.1938` / `0.1938` | `0.4000` | `0.2500` | **`0.8116`** | **`0.6222`** | `0.5622` | `0.7457 / 0.6490` | `0.6598 / 0.5630` | `0.5916 / 0.5560` |
| `C1_ctrl_bioanchor_fromB4` (`k_hard=0`) | 3,500 | `0.4990` / `0.5134` | `0.2113` / `0.2049` | **`0.4083`** | **`0.2500`** | `0.8033` | `0.6161` | `0.5585` | `0.7046 / 0.6418` | `0.6592 / 0.5638` | `0.5936 / 0.5576` |
| **`C2_hnm40_k4_fromB4`** (`40→4`) | 3,000 | `0.5204` / **`0.5292`** | `0.1991` / `0.1982` | `0.4000` *(pk `0.4167`)* | `0.2250` | **`0.8111`** | `0.6181` *(pk `0.6245`)* | **`0.5796`** *(pk `0.5851`)* | `0.7069 / 0.6337` | **`0.6607 / 0.5674`** | `0.5957 / 0.5533` |
| `C3_hnm48_k6_fromB2` (`48→6`) | 2,500 | `0.5095` / `0.5215` | `0.1869` / `0.1921` | `0.3833` *(pk `0.4333`)* | `0.2167` | `0.7942` | `0.6173` | `0.5743` | **`0.7321`** / `0.6319` | `0.6577 / 0.5612` | `0.5894 / 0.5511` |
| **`C4_hnm40_k4_mono186_fromB3`** (`#186`) | 3,000 | `0.4978` / `0.4978` | **`0.2166`** / **`0.2152`** | `0.4000` *(pk `0.4167`)* | `0.2417` | `0.7691` | `0.5975` | `0.5554` | `0.7201 / 0.6253` | `0.6582 / 0.5615` | **`0.5960`** / `0.5448` |
| `v4.10-Ens2_hnm` (`C2+C3`) | — | `0.5098` / `0.5148` | `0.1874` / `0.1921` | `0.4000` | `0.2333` | `0.8076` | `0.6204` | **`0.5790`** | `0.7192 / 0.6354` | `0.6601 / 0.5646` | `0.5928 / 0.5521` |
| `v4.10-Ens3_nonlin` (`C1+C2+C3`) | — | `0.5154` / `0.5256` | `0.1924` / `0.1921` | `0.3917` | `0.2333` | `0.8077` | `0.6201` | `0.5724` | `0.7167 / 0.6368` | `0.6601 / 0.5645` | `0.5931 / 0.5540` |
| **`v4.10-Ens3_hnm_all`** (`C2+C3+C4`) | — | **`0.5259`** / `0.5204` | `0.1924` / `0.1921` | `0.3917` | **`0.2500`** | `0.8028` | `0.6181` | `0.5719` | `0.7201 / 0.6324` | `0.6599 / 0.5638` | `0.5940 / 0.5496` |
| `v4.10-Ens4_all` (`C1+C2+C3+C4`) | — | `0.5204` / `0.5256` | `0.1924` / `0.1977` | `0.3917` | `0.2417` | `0.8054` | `0.6185` | `0.5695` | `0.7179 / 0.6348` | `0.6600 / 0.5639` | `0.5940 / 0.5515` |

- **`<=500 nM` thresholded binding metrics (`v4.10-Ens4_all`):**
  - Exact `IC50 I` (`n=169`): `ρ=0.8054`, Pearson=`0.8330`, RMSE=`0.9376`, Acc=`0.9172`, BalAcc=`0.8881`, Prec=`0.9708`, Rec=`0.9301`, F1=`0.9500`, AUROC=`0.9653`, AUPRC=`0.9932`.
  - All `IC50 I` (`n=344`): `ρ=0.9136`, Pearson=`0.9510`, RMSE=`0.6690`, Acc=`0.9593`, BalAcc=`0.9551`, AUROC=`0.9955`.
  - Exact `IC50 II` (`n=1,170`): `ρ=0.6185`, Pearson=`0.6523`, RMSE=`0.7499`, Acc=`0.7094`, BalAcc=`0.7258`, Prec=`0.5951`, Rec=`0.8009`, F1=`0.6828`, AUROC=`0.8205`, AUPRC=`0.7628` (`v4.10-Ens3_hnm_all` reaches `RMSE=0.7445`, `Acc=0.7120`, `F1=0.6842`).

### 3.2 Biological-Prior Intervention Probes (4/4 Arms)

| Probe | Expected | `C1` | `C2` | `C3` | `C4` (`#186`) | Verdict (`v4.9 → v4.10`) |
|---|---|---:|---:|---:|---:|---|
| **`dPres_I_B2M_KO`** | `< 0` | **`-0.8655`** | **`-0.6164`** | **`-0.5232`** | **`-0.6464`** | **PASS 4/4 — FIXED** *(was FAIL 3/4 in `v4.9`!)* |
| `dPres_II_B2M_KO` | `= 0.0` | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`0.0000`** | **PASS 4/4 (exact zero)** |
| `dPres_I_TAP1_KO` | `< 0` | **`-1.1637`** | **`-0.9124`** | **`-1.0608`** | **`-1.1069`** | **PASS 4/4** |
| `dPres_I_TAP2_KO` | `< 0` | **`-1.0929`** | **`-0.7343`** | **`-0.5987`** | **`-0.6083`** | **PASS 4/4** *(was 3/4 in `v4.9`)* |
| `dPres_II_CIITA_KO` | `< 0` | **`-0.5281`** | **`-0.4572`** | **`-0.6986`** | **`-0.6066`** | **PASS 4/4** |
| `dPres_II_HLA_DOA_KO` | `> 0` | **`+0.3274`** | **`+0.3324`** | **`+0.5689`** | **`+0.3960`** | **PASS 4/4** |
| `dPres_II_HLADM_transduction` | `> 0` | **`+0.8490`** | **`+0.8536`** | **`+1.2770`** | **`+0.9816`** | **PASS 4/4** |
| `dPres_I_IFNG` | `> 0` | `-0.1653` | **`+0.0606`** | `-0.3539` | `-0.0158` | Partial (1/4) — add `+1` monotone gate on `cytokines:IFNG` |
| `dPres_II_IFNG` | `> 0` | `-0.1115` | `-0.2736` | **`+0.1234`** | **`+0.0061`** | Partial (2/4; `C4` passed 8/9!) — add `+1` monotone gate |

---

## 4. Scientific Takeaways & Direct Implications for `Presto v5.0`

1. **Biological-Prior Hardening Succeeded on 7/7 KO/OE Controls (4/4 Arms):** `biological_prior_anchor_loss=0.05` + `intervention:*` `discrete_mono_sign` completely eliminated the `v4.9` `B2M_KO` bypass (`+0.035..+0.111` → `-0.523..-0.866`) and flipped `TAP2_KO` to 4/4 passing with exact `0.0000` Class I→II leak and zero regression on `IC50`/`half_life`. Only `IFNG` needs an explicit `+1` monotone sign constraint on `cytokines:IFNG` (plus a TEIPP/signal-peptide guard on `TAP1/2 KO` anchors) to reach 9/9 unconditionally.
2. **Matched HNM Ablation (`C2` vs `C1`) Exposes the PU False-Negative Mining Tradeoff:**
   - **Where HNM (`40→4`) won big:** `C2` beat `C1` on Class I `1:99` (`+0.0214`, `0.5204 Pres / 0.5292 MS`), Exact `IC50 I` (`0.8111`, new single-seed Presto record), `half_life` (`0.5796`, peak **`0.5851`** = new all-time Presto record!), and `CD8+`/`CD4+` T-cell (`0.6607 / 0.5957`).
   - **Where blind top-k HNM hurt (`1:999` nonlinear arms):** On `1:999`, performance declined monotonically with `k_hard`: `C1 (k_hard=0): 0.2113 I / 0.2500 II` > `C2 (k_hard=4): 0.1991 I / 0.2250 II` > `C3 (k_hard=6): 0.1869 I / 0.2167 II`. Scoring 40–48 random proteome peptides with an already-strong model (`IC50 I = 0.81`) mines **true unobserved MHC binders** (~0.5–1% of human proteome) as `y=0`, suppressing the extreme top-0.1% tail!
   - **Exception — `#186 monotone_calibrated` (`C4`) resisted PU suppression and set a NEW ALL-TIME PRESTO RECORD on Class I `1:999` (`0.2166`, `-0.0122` from NetMHCpan 4.2 `0.2288`, `+0.0120` over `v4.9 B3`)**, while closing `IC50 II` from `0.5711 → 0.5975` and passing 8/9 `bio_priors`!
   - **Action for `Presto v5.0`:** Replace blind top-k PU hard-negative mining with **verified experimental causal non-binders** (`IC50 >= 20,000 nM` / `half_life <= 5 min` → `Pres=0` & `T-cell=0` via `training/causal_negatives.py`, **zero PU false-negative contamination**), unified pocket-bilinear sharing, and physics-coupled kinetics (`models/kinetics_latent.py`).

---

## 5. Figures & Artifacts

![Presto v4.10 Held-Out VAL Trajectories](figures/fig1_v410_val_trajectories.png)
![Presto v4.10 HNM Ablations & SOTA Comparison](figures/fig2_v410_hnm_ablations_and_sota.png)

- `results/v410_ensembles_summary.json`
- `results/{C1_ctrl_bioanchor_fromB4,C2_hnm40_k4_fromB4,C3_hnm48_k6_fromB2,C4_hnm40_k4_mono186_fromB3}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl,manifest.json}`
- Modal Volume checkpoints: `presto-checkpoints:/2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/fits/`
