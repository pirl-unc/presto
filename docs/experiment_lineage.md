# Presto Experiment Lineage & Normalized SoTA Trajectory

This document traces the full architectural and experimental lineage of **Presto** across five major eras (Nov–Dec 2026), normalized to **one fixed external specialist SoTA denominator table** so regressions and breakthroughs are visible without moving goalposts.

- **Canonical Experiment Registry:** [`experiments/experiment_log.md`](https://github.com/pirl-unc/presto/blob/main/experiments/experiment_log.md)
- **Canonical External SoTA Matrix (18 predictors):** [`experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/README.md`](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/README.md)
- **Code Contract:** [`training/sota_scoreboard.py`](https://github.com/pirl-unc/presto/blob/main/training/sota_scoreboard.py) · **Plot Reproducer:** [`scripts/plot_experiment_lineage.py`](https://github.com/pirl-unc/presto/blob/main/scripts/plot_experiment_lineage.py)
- **Split Policy:** All metrics below are strictly **held-out VAL** (`test_accessed = False`, `use_thymic_tolerance = False`).

---

## 1. Architectural Lineage at a Glance

```mermaid
flowchart TD
    E1["Era 1: Presto-Omni v2.6-v4.10 (Nov 25 - Dec 7)<br/>Warm-started + IMGT 58-slot + hardcoded KO anchors<br/>Peak IC50 I 104.1%, 1:99 I 95.4%"]
    E2["Era 2: Unified Biophysics v5.0 (Dec 8 - Dec 10)<br/>FAMO + InfoNCE + real-data decoy curriculum<br/>First >100% 1:999 I (100.8%) & HL74 (129.8%)"]
    E3["Era 3: Scratch Causal DAG V6 / V6.5 (Dec 12 - Dec 13)<br/>From scratch, 5.3M-16M, Codex Gates 1-4<br/>1:999 I 103.7%, 1:99 II 96.2%, Q1 102-134%, Chk II 0.876"]
    E4["Era 4: Zero-Sidecar V8.0-V8.5c (Dec 14 - Dec 15)<br/>Zero IMGT, zero 9-mer slicer, sequence-only APC/KO<br/>poly_grid_geom_attn + Protected-Core FAMO<br/>HL74 143.8% @ Step 500 + native CRISPR KO/TEIPP"]
    E5["Era 5: Wave 11 DIA/DDA & Causal Non-Interference V8.5d-h (Dec 16 - Dec 17)<br/>4-way Q5 + localized TCR + 10-axis MS + dedicated_ms_encoder + detach_q5_upstream<br/>V85h_joint_causal (L4): 10/10 Causality, RT 0.937, IM 0.707<br/>V85h_compact_prog (T4): symmetry collapse -> DROPPED"]
    N1["Next Disciplined Step (Architecture Freeze)<br/>1. Finish V85h_joint_causal to 3k on L4<br/>2. Relax detector mod_bound (+1.22 Cheng-Prusoff shift)<br/>3. Test ONE pre-training Q0 init prior (H(k) + 9x64 PDB + BLOSUM62)<br/>4. Run winner to 6k steps before any further arch edits"]

    E1 --> E2 --> E3 --> E4 --> E5 --> N1
```

---

## 2. Normalized `% of Best External Specialist SoTA` Master Table

Every `%` below uses the **exact same canonical external specialist denominators** ([`training/sota_scoreboard.py`](https://github.com/pirl-unc/presto/blob/main/training/sota_scoreboard.py)):

| Metric | `1:99 I` | `1:999 I` | `1:99 II` | `IC50 I` | `IC50 II` | `Clean HL74` | `CD8+ T-cell` | `CD4+ T-cell` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best External Specialist (`100%`)** | `0.5550` (`BigMHC_EL`) | `0.2321` (`MHCf 2.3`) | `0.4333` (`NMPII 4.3 EL`) | `0.7794` (`MHCf 2.5 BA`) | `0.7779` (`NMPII 4.3 BA`) | `0.2903` (`NMPstab 1.0`) | `0.7013` (`BigMHC_IM`) | `0.6524` (`NMPII 4.3 EL`) |

| Era / Representative Run | Sidecars / Priors | Step (GPU) | `1:99 I` | `1:999 I` | `1:99 II` | `IC50 I` | `IC50 II` | `HL74` | `CD8+` | `CD4+` | Causality & Key Signals |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1. `v4.10 C2/C4`** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/README.md)) | Warm-start, IMGT, thymic index, hardcoded KO anchors | 13k (`H100!`) | **95.4%** (`0.529`) | 93.3% (`0.217`) | 94.2% (`0.408`) | **104.1%** (`0.811`) | **79.5%** (`0.618`) | *(unquar.)* | **94.2%** (`0.661`) | 91.3% (`0.596`) | 8/9 anchored priors; exposed blind PU-HNM tail risk |
| **2. `v5.0 W5B/W5C`** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/README.md)) | IMGT `union58`, 9-mer core, anchored priors | 3k (`H100!`) | 92.6% (`0.514`) | **100.8%** (`0.234`) | 86.5% (`0.375`) | **100.4%** (`0.782`) | 71.9% (`0.560`) | **129.8%** (`0.377`) | 92.9% (`0.652`) | 92.7% (`0.605`) | 8–9/9 priors; InfoNCE + decoy curriculum breakthrough |
| **3a. `V6_v3` / `V6.5 L`** ([V6](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic/README.md), [V6.5](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-13_1120_antigravity_presto-v65-dual-geom-latent-and-scale/README.md)) | **From scratch** (5.3–16M), IMGT 58-slot + 9-mer core | 4–6k (`A100`) | 89.4% (`0.496`) | **103.7%** (`0.241`) | **96.2%** *(MS)* | 95.9% (`0.748`) | 60.9% (`0.474`) | 81.8% (`0.238`) | 92.5% (`0.649`) | **94.9%** (`0.620`) | Seq-only PASS; Q1 **102–134%** SoTA; Chk II `0.876` |
| **3b. `V6_v4` @ 1k** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic/README.md)) | Same `V6` @ 1k *(convergence speed ref)* | 1k (`L4`) | 67.0% | — | **55.8%** *(MS)* | **87.1%** (`0.679`) | **52.8%** (`0.407`) | 63.2% | 86.5% | 92.7% | Chk II `0.893`; shows IMGT 9-mer 2–3× convergence speed |
| **4. `V8.5c` @ 500** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-15_2230_antigravity_presto-v85c-protected-core-h100/README.md)) | **ZERO sidecars / ZERO IMGT / ZERO 9-mer**, Wave 10 | 500 (`T4`) | *(early)* | — | *(early)* | *(bias bug)* | *(early)* | **143.8%** (`0.417`) | *(early)* | *(early)* | Native seq-only CRISPR KO/TEIPP/Cys PASS; `I_radio HL = +0.529` |
| **5a. `V8.5h joint_causal`** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab/README.md)) | **ZERO sidecars**, Wave 10+11 DIA/DDA, `dedicated_ms_encoder` + `detach_q5_upstream` | **1k** (`L4 bf16`, LIVE) | **40.0%** (`0.222`) | — | 17.3% *(MS 34.6%)* | 38.3% *(I_rad `0.451`)* | 32.1% (`0.249`) | **73.3%** *(103% @ 500)* | 73.6% (`0.516`) | 76.8% (`0.501`) | **FIRST-EVER `10/10` Causality** (Steps 500 & 1k!) + `RT=0.937`, `IM=0.707`, `DIA-DDA=0.353` |
| **5b. `V8.5h compact_prog`** ([dir](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab/README.md)) | Same 13.55M + 5-stage progressive | 1.5k (`T4 fp16`, STOPPED) | 12.3% | — | 7.7% | 15.0% | -21.9% | 21.7% | 59.5% | 76.7% | **Symmetry-collapsed** (`A*02:01 == B*07:02`, `asI=1.50` flat) |

![Normalized Predictive Trajectory and Causality Progression Across Presto Eras](figures/lineage/01_presto_era_sota_trajectory.png)

---

## 3. Era-by-Era Trail: What Worked, What Failed, and Why

| Era & Dates | Key Experiments | What Genuinely Worked (Lock In) | What Failed / Was Falsified (Drop) |
|---|---|---|---|
| **Era 1: Presto-Omni `v2.6–v4.10`** *(Nov 25 – Dec 7)* | `v4.2` corpus, `v4.3` monotone BA/EL, `v4.4–v4.10` H100 ensembles | Proved one model can match/beat `NetMHCpan 4.2` & `MHCflurry 2.3` on `IC50 I` (`104.1%`) and `1:99 I` (`95.4%`); lab-assay censorship inference (`v4.8`); `grooves_on_same_chain` topology (`v4.9`). | Blind top-k PU hard-negative mining (`v4.10 C2/C3`) suppressed true unseen binders on `1:999`; heavy reliance on IMGT tables, warm-start chains, and hardcoded KO anchors. |
| **Era 2: Unified Biophysics `v5.0`** *(Dec 8 – Dec 10)* | Waves 1–5 (`W5A`, `W5B`, `W5C`) on H100 | Metric-aligned in-bag InfoNCE + within-allele pairwise ranking + real-data decoy curriculum (`k_uniform 10→4, k_hard 0→2`) broke `>100%` on **both** `1:999 I` (`100.8%`) and `Clean HL74` (`129.8%`) on a single seed! | Cross-detector ranking caused mild `IC50 II` drift; still depended on IMGT `union58` + hardcoded 9-mer registers. |
| **Era 3: Scratch Causal DAG `V6` / `V6.5`** *(Dec 12 – Dec 13)* | `V6_v3`, `V6_v4` Codex Gates, 5-version spectrum (`v1–v5`), `V6.5 L_15M` | **From scratch** (5.3M–16M), beat specialists on `1:999 I` (`103.7%`), `Q1` cleavage (`102–134%` across c20S/i20S/CatS/CatL), reached `96.2%` on `1:99 II`, `0.876–0.893` zero-overlap `Chicken II`, and passed Codex Gate 4 sequence-only invariance (`max_diff = 0.0`). | Still used IMGT 58-slot alignment + 9-mer register slicing; `v7` naive zero-sidecar removal lost allele sensitivity. |
| **Era 4: Zero-Sidecar `V8.0–V8.5c`** *(Dec 14 – Dec 15)* | 18-predictor SoTA Matrix, `InteractionNode` bench, `V8.4 poly_grid`, 9-arm `V8.5` H100 ablation, `V8.5c` Protected-Core | Sequence-grounded 49-gene human biology encoder (`data/biology_sequences.json`); `poly_grid_geom_attn` (64-slot localized groove grid + 7 learned geometry params → zero-overlap Class I vs II openness); 151 PDB crystal boundaries; 2-tier Protected-Core FAMO (`HL74 = 143.8%` at Step 500 + native seq-only CRISPR KO/TEIPP/Cys PASS!). | Symmetric `nested_consistency` caused Siamese collapse (`D/F/H`, fixed via stop-grad); `4×` scalar LR on `type_prior_bias`/`w0` caused `V8.5c` bias overshoot (fixed in `V8.5d`); **removing IMGT/9-mer slowed Q0 convergence 2–3×**. |
| **Era 5: Wave 11 & Causal Guards `V8.5d–h`** *(Dec 16 – Dec 17)* | `V8.5d` Q5 reorg, `V8.5e/f` Wave 11 DIA/DDA + 10-axis MS + `fp16`, **`V8.5g` 4-arm ablation**, **`V8.5h` 3k Colab comparison** | 4-way `Q5(z_bind, z_mhc, z_coreceptor, z_tcr)` + localized CDR-aware TCR + `predict_panel()`; 10-axis low-rank MS covariates; streaming `_load_pool()`; **`dedicated_ms_encoder` + `detach_q5_upstream`** won `V8.5g` (`40.5%` vs `35.4%` joint / `32.7%` soft-prog) and delivered **`10/10` Causality** + `RT=0.937` / `IM=0.707` on `V85h_joint_causal`! | Early Stage-2 EWC froze noisy `HL74` (`7.3%`, dropped); **multi-stage `SequenceEncoder` progressive training collapsed symmetry at `M_5.3M` scale (`V85h_compact_prog`, `A*02:01 == B*07:02`, `IC50 II = -21.9%`, stopped)**; rapid churn prevented any V8 run from finishing 3k–6k steps. |

---

## 4. Controlled Causal Non-Interference Evidence (`V8.5g`)

In [`2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`](https://github.com/pirl-unc/presto/blob/main/experiments/2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation/README.md) (`S_2.6M`, 300 steps, exact same seed & streaming pools), adding **`dedicated_ms_encoder=True`** eliminated Stage-1 MS→MHC poisoning (`IC50 I` at Step 45: `+1.7%` vs `-33.9%` on shared-encoder `progressive_soft`), and **`detach_q5_upstream=True`** rescued Stage 4–5 `HL74` (`17.1% → 55.7%`), `IC50 II` (`-0.5% → 18.0%`), and `CD8+` (`66.8% → 74.8%`). Early Stage-2 Fisher EWC (`progressive_causal_ewc`) hurt by anchoring an under-converged stability state (`7.3%`).

![Presto V8.5g 4-Arm Causal Non-Interference Ablation](figures/lineage/02_v85g_causal_noninterference_ablation.png)

---

## 5. Dec 17 Forensic Diagnostics: Cheng–Prusoff Assay Shift & `V8.5h` Full-Scale Verdict

Two critical findings from Dec 17 shape our next (architecture-frozen!) step:

1. **Real Class/Protocol-Specific Assay Shifts (`I_fluor` vs `I_radio`) + Massive VAL Peptide-Selection Skew:**
   Auditing **exact matched `(peptide, groove1, groove2)` pairs** and the underlying source papers across both MHC-I and MHC-II revealed that `detector="fluorescence"` is **not** one uniform offset:
   - **MHC-I competitive fluorescence** shows a consistent **`+1.54 log10(nM)`** shift (`n=27`, med `+1.50`, `96.3% > 0`) for `purified` and **`+1.47 log10(nM)`** (`n=31`, med `+1.44`, `96.8% > 0`, incl. `13/13` within `PMID:19734234`) for `cellular` relative to `radioactivity (purified)` — consistent with Cheng–Prusoff high-tracer competitive FITC/FP assays ($\mathrm{IC}_{50} = K_d(1 + [L^*]/K_d^*)$). By contrast, direct-binding Class I fluorescence (`kd` `mean=1.88`, `kd_via_ec50` `mean=2.15`) has no `+1.5` shift, and `ic50 radio == kd_via_ic50 radio` (`+0.000` across `n=8,213` pairs).
   - **MHC-II purified competitive fluorescence** shows **zero systematic shift** vs radioactivity (`n=24`, mean `+0.12`, med `+0.06`, `54.2% > 0`, reflecting high-sensitivity DELFIA/Eu assays; VAL medians `3.00` vs `2.97`), while MHC-II **cellular** fluorescence is still shifted (`mean=3.85`, `+2.22` matched).
   - **VAL Class I cohort skew is paper-driven:** VAL `I_radio` (`n=141`, `mean=0.94`, `100% <=500 nM`) is 100% `PMID:16172378` (Oseroff/Sette 2005, pre-screened viral strong binders), whereas VAL `I_fluor` (`n=28`, `mean=3.91`, `7.1% <=500 nM`) is 100% `PMID:22943201` (Abreu/Roep 2012, *"very low HLA class I binding affinity"* preproinsulin self-peptides).
   - **Action:** Give qualitatively distinct binding & stability assays distinct `z_bind`-coupled output heads (`ic50_radio_purified`, `ic50_fluor_purified`, `ic50_fluor_cellular`, `kd_direct`, `ec50_cellular`, `half_life_radio`, `half_life_fluor`, `tm`, `td50`) rather than forcing a single class-agnostic `detector` scalar, and always report disaggregated within-assay metrics alongside pooled SoTA benchmarks.
2. **Keep Architectural Causal Guards, Drop Multi-Stage Progressive Training:**
   At full `M_5.3M` scale (`V8.5h`), **`V85h_joint_causal` (`L4 bf16`, LIVE)** achieved **`10/10` Biological Causality** at both Step 500 and Step 1,000, `HL74 = 103.0%` at Step 500, `1:99 I = 40.0%`, `RT = 0.937`, `IM = 0.707`, and `DIA-DDA = 0.353`. Conversely, **`V85h_compact_prog` (`T4 fp16`, TERMINATED)** trapped `poly_grid_geom_attn` in a symmetry-collapsed saddle (`A*02:01 == B*07:02`, `asI = 1.50` flat from Step 200 to 1,500, `IC50 II = -21.9%`).

![Forensic Cheng-Prusoff Audit and V8.5h Full-Scale Comparison](figures/lineage/03_ic50_cheng_prusoff_and_v85h_comparison.png)

---

## 6. Blueprint to Close the `V6` vs. `V8` Convergence Gap (Zero Inference Sidecars!)

Once `V85h_joint_causal` finishes 3,000 steps on L4, our **single** planned upgrade before freezing the architecture for a full 6,000-step run is a **pure pre-training weight initialization prior** (computed in <2 seconds before Step 0 from the training MHC sequence catalog + 151 training PDB structures — **zero IMGT sidecars, zero hardcoded 9-mer slicers, zero runtime dependencies, 100% free to move with gradients**):

1. **MHC Polymorphism Entropy Prior $H(k)$ on 64-Slot `g_grid` (`_PolyGridBlock.slot_proj` init):** Evolution's own 3D contact map — polymorphic groove-pocket coordinates have the highest Shannon entropy across training MHC `(groove1, groove2)` sequences. Scaling initial `slot_proj` columns by $0.25 + 1.5\,\tilde{H}(k)$ focuses Layer 1 on pocket residues from Step 0 instead of conserved scaffold loops.
2. **Empirical `9 × 64` Core-Slot × Groove-Slot Contact Prior (from 151 training PDB crystals):** Soft-initializes a learnable `(n_core_slots, n_grid)` contact gate so N-terminal core slots (`P1/P2`) start focused on A/B-pocket coordinates and C-terminal `P9` starts focused on F-pocket coordinates — eliminating the 1,000+ step wait to disentangle registers while preserving full gradient freedom for 8-mers, 10–14-mer bulges, and unseen non-human grooves.
3. **1-Second Ridge Warm-Init for `groove_geom_mlp` (`kappa_n, kappa_c, w0`):** Gently breaks Class I (closed, `w0 ≈ 8.0`) vs. Class II (open, `w0 ≈ 8.0`) symmetry at Step 0 using only `(g_ctx_u, g_grid)` — zero `mhc_class` input labels, exact `0.0` sequence-only invariance.
4. **BLOSUM62 / Physicochemical Embedding Init on `SequenceEncoder.aa_emb`:** Places biochemically similar anchor residues (`L/I/V/M`, `F/Y/W`, `K/R`, `D/E`) close together at Step 0.
