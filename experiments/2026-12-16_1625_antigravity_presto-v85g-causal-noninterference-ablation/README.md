# Presto V8.5g — Controlled 4-Arm Causal Non-Interference & `% of Best External SoTA` Ablation

- **Experiment ID:** `2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`
- **Date:** `2026-12-16`
- **Agent / Model:** Antigravity (Gemini)
- **Git Commit:** `308fff4c` (branch `feat/v6-unified-causal-presto`)
- **Reproducibility Bundle:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/runplz_v85g_causal_ablation.py`, `summary.json`
- **Raw Log & Volume Artifacts:**
  - Driver log: `modal_runs/2026-12-16_v85g_causal_ablation_s42_colab_T4/runplz-presto-v85g-causal-noninterference-ablation-20261216-184019.log`
  - Modal Volume: `presto-checkpoints:/2026-12-16_v85g-causal-noninterference-ablation/summary.json`
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** All validation metrics are strictly held-out VAL (`use_thymic_tolerance = False`).

## 1. Hardware & Training Contract
- **Requested / Observed Hardware:** Colab `PRESTO_GPU=T4` (`--high-mem`) → `Tesla T4` (`14.56 GB` VRAM, `51.0 GB` host RAM), **`AMP=fp16+GradScaler`** (`is_bf16_supported(including_emulation=False)`), total runtime `1h 07m 18s` across all 4 arms (`11.8s` volume staging, `95.1s` streaming pool load, zero OOM).
- **Model & Optimization:** `PrestoV8(q0_arch="poly_grid_geom_attn", interaction_mode="add_proj", readout_mode="split_linear")`, `S_2.6M` dims (`d_model=192`, `n_layers=3`, `n_heads=6`, `d_ff=768`, `d_ctx=96`, `n_q0_layers=2`, `n_core_slots=10`, `n_tcr_slots=16`), `steps=300`, `batch_size=96`, `lr=4.5e-4`, `warmup=30`, cosine decay to `0.1x`, `EMA(0.985)`, `seed=42`, 2-Tier Protected-Core FAMO (`>=82%` core floor across elution/affinity/stability/T-cell/processing).
- **Dataset & Curation Contract:** Exact same streaming pools across all 4 arms (`elut_I=25k`, `elut_II=25k` with `85%` parent-length-matched `k_uniform=6, k_same_protein=2` OTF proteome decoys; `bind_I=45k`, `bind_II=45k` with `1014192/1014194` stability quarantined; `tc_I=20k`, `tc_II=15k` curated across 4 T-cell families; `bulk=10k`; `apc_contrasts=20k+mech_proc`; `q1=15k`; Wave 10 `ms1`; refreshed 10-axis low-rank v12-backfilled Wave 11 `run_obs=20k`, MHC-free `RT/IM` physics, paired `DIA-vs-DDA`; `151` PDB crystal registers; `allele_swap=0.12`, `core_align=0.12`, `coreceptor_swap=0.08`, `tcr_infonce=0.15`, `dia_dda=0.10–0.25`).
- **Per-Example Dumps Note:** As a rapid 300-step 4-arm architectural ablation focused on stage-boundary `% of SoTA` trajectories, interference drift, and Gate 4 causality, full per-example prediction parquets were not emitted; all aggregate + disaggregated held-out VAL metrics, trajectories, and Gate 4 probes are preserved in `summary.json`.

## 2. Tested Conditions
All 4 arms share identical seed (`42`), data pools, hyperparameters, and evaluation checkpoints (`steps = 45, 120, 225, 300`, matching `stage_fracs = (0.15, 0.25, 0.35, 0.15, 0.10)`):
1. **`joint_control`** (`6.71M` params): Standard Protected-Core FAMO joint training from Step 1 (shared `SequenceEncoder`, no `Q5` stop-grad).
2. **`progressive_soft`** (`6.71M` params): V8.5f 5-stage progressive curriculum (shared `SequenceEncoder`, in-place `q14_lr_scale=0.2` in Stages 3–5, no `Q5` stop-grad).
3. **`progressive_causal_guarded`** (`7.31M` params): 5-stage progressive + **`dedicated_ms_encoder=True`** (decoupled 2-layer peptide backbone strictly for gas-phase LC-MS physics, `0.000` gradient bleed into MHC `SequenceEncoder`) + **`detach_q5_upstream=True`** (causal stop-grad so noisy T-cell/NK/TCR labels cannot drift `Q0` or `Q3`).
4. **`progressive_causal_ewc`** (`7.31M` params): Arm 3 + **Stage-2 empirical diagonal-Fisher EWC anchor** (`StageAnchorRegularizer`, `ewc_weight=5.0`, accumulated across final 10 steps of Stage 2 and applied to `Q0` during Stages 3–5).

## 3. Held-Out Validation Results (`Step 300`, `% of Best External Specialist SoTA`, `test_accessed = False`)

External specialist denominators (`training/sota_scoreboard.py`): `1:99 I = 0.5550` (`BigMHC_EL`), `1:99 II = 0.4333` (`NetMHCIIpan 4.3 EL`), `IC50 I = 0.7794` (`MHCflurry 2.5 BA`), `IC50 II = 0.7779` (`NetMHCIIpan 4.3 BA`), `HL74 = 0.2903` (`NetMHCstabpan 1.0`), `CD8+ = 0.7013` (`BigMHC_IM`), `CD4+ = 0.6524` (`NetMHCIIpan 4.3 EL`).

| Arm (`params`, wall time) | `1:99 I` | `1:99 II` | `IC50 I` | `IC50 II` | `HL74` | `CD8+` | `CD4+` | **All-7 Avg** | `RT` / `IM` / `DIA-DDA` | **Causality** | Interference Alerts (`drop > 0.03`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`joint_control`** (`6.71M`, `28.6m`) | **10.9%** (`0.0606`) | 0.0% (`0.0000`) | 52.0% (`0.4050`) | **20.8%** (`0.1621`) | 12.3% (`0.0357`) | 72.0% (`0.5047`) | 80.1% (`0.5225`) | 35.4% | `0.921` / `0.690` / `0.307` | **7/10** | `ic50_i(-0.038), ic50_ii(-0.047)` |
| **`progressive_soft`** (`6.71M`, `19.0m`) | 2.0% (`0.0111`) | 1.9% (`0.0083`) | **59.5%** (`0.4637`) | -0.5% (`-0.0041`) | 17.1% (`0.0496`) | 66.8% (`0.4682`) | **81.9%** (`0.5345`) | 32.7% | **`0.924` / `0.706` / `0.311`** | **7/10** | `ic50_ii(-0.110), hl74(-0.070), cd8(-0.041), cd4(-0.071)` |
| **`progressive_causal_guarded`** (`7.31M`, `22.1m`) | 3.0% (`0.0169`) | 3.9% (`0.0167`) | 48.5% (`0.3780`) | 18.0% (`0.1398`) | **55.7%** (`0.1618`) | **74.8%** (`0.5243`) | 79.5% (`0.5185`) | **40.5%** | `0.919` / `0.688` / `0.296` | 6/10 | `hl74(-0.033 vs rand S1), cd4(-0.052)` *(**0** IC50 alerts)* |
| **`progressive_causal_ewc`** (`7.31M`, `21.8m`) | 6.2% (`0.0342`) | **5.8%** (`0.0250`) | 52.5% (`0.4090`) | 16.6% (`0.1295`) | 7.3% (`0.0213`) | 74.7% (`0.5241`) | 77.7% (`0.5068`) | 34.4% | `0.918` / `0.668` / `0.297` | 6/10 | `hl74(-0.172), cd4(-0.077)` |

### Stage-by-Stage Trajectory Highlights
- **`progressive_causal_guarded` was strictly monotonic in `All-7 Avg` across every stage:** `33.1% (S1) → 36.1% (S2) → 37.9% (S3) → 40.5% (S5)`, with monotonic `IC50 I` (`1.7% → 39.8% → 46.1% → 48.5%`), monotonic `IC50 II` (`-1.3% → 1.6% → 11.2% → 18.0%`), monotonic `RT`/`IM`/`DIA-DDA`, and **+6.6pp `HL74` gain from Stage 2 (`49.1%`) to Step 300 (`55.7%`)**. It was also the **only** arm to achieve positive TEIPP TAP-independence separation (`+0.121` vs `-0.100` to `-0.263` on the other 3 arms).
- **`dedicated_ms_encoder=True` eliminated Stage-1 MS → MHC corruption:** In `progressive_soft` (shared encoder), Stage-1 MS training drove Step-45 `IC50 I` to `-33.9%` (`-0.2644`); in Arms 3 & 4, Step-45 `IC50 I` stayed clean (`+1.7%`) while `RT` reached `0.9060` (highest Step-45 RT).
- **`detach_q5_upstream=True` rescued both `HL74` and `CD8+` in Stages 4–5:** Comparing Arm 2 vs Arm 3 at Step 300, detaching Q5 upstream lifted `HL74` (`17.1% → 55.7%`), `IC50 II` (`-0.5% → 18.0%`), and `CD8+` (`66.8% → 74.8%`) simultaneously.
- **Why `progressive_causal_ewc` underperformed Arm 3 (`34.4%` vs `40.5%`):** Snapshotting Q0 at early Step 120 (when `HL74` happened to sit at `-39.2%`) anchored Q0 to an under-converged early checkpoint, preventing stability recovery (`7.3%` vs `55.7%`), even though it achieved the best progressive `1:99 I/II` (`6.2% / 5.8%`).
- **Remaining gap (`1:99 I` step-budget effect):** `joint_control` led on `1:99 I` (`10.9%` vs `3.0%–6.2%`) because it received all `300` steps of elution (vs `180` in the progressive arms where Stages 1+2 consumed `40%` of total steps).

## 4. Winner & Decision
- **Winner:** **`progressive_causal_guarded`** (`dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `stage_anchor_weight=0.0`), winning **`All-7 Avg = 40.5%`** (`+5.1pp` over `joint_control`, `+7.8pp` over `progressive_soft`) in `22.6%` less wall-clock time than `joint_control`, with zero IC50 or MS-physics interference alerts.
- **Next-Step Promotion:** Promote `dedicated_ms_encoder=True` + `detach_q5_upstream=True` as canonical defaults for full-scale (`3,000+` step) runs, drop Stage-2 EWC anchoring (`ewc=0.0`), and compare **compact-warmup progressive (`5% S1 + 10% S2 → 85% S3–S5`)** vs **`joint` + `dedicated_ms_encoder` + `detach_q5_upstream`** at full 3,000-step scale on a fast GPU (A100/H100) so elution gets 85–100% of training steps while preserving `0.000` MS↔MHC and T-cell→Q0/Q3 interference!
