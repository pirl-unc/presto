# Spec: Presto V9 Plain-English Naming Hygiene & Pure-Track Register/Encoder Screen (`P1`–`P4`)

- **Date:** 2026-12-23
- **Branch:** `feat/v9-generalizing-v13`
- **Hardware:** Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, `NVIDIA H100 80GB HBM3`)
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (`test_accessed = False`), **100% Pure wet-lab track (zero external teachers)**.

## 1. Plain-English Naming Hygiene (Zero Math Change, 100% Checkpoint Compatible)

Eliminate obscure internal acronyms (`q0`/`q1`/`q3`/`q4`/`q5`, `c_delta_wt`, `HL74`, `M6`, `pan193`) from public/readable surfaces while preserving 100% backward compatibility with existing checkpoints and callers:
1. **`models/imgt_groove.py`:** Promote `mhc_groove_grid_specs()` and `align_mhc_groove_seqonly()` as primary names (keeping `pan193_grid_specs` / `align_groove_pan193_seqonly` as thin aliases).
2. **`inference/v9_unified.py`:** Add plain-English aliases on `Sample` (`n_flank`/`c_flank`, `tcr_alpha`/`tcr_beta`), `Answer` (`log_variance` property), and `V9_OUTPUT_UNITS` / `Question` (`cleavage`, `transport`, `ms_elution`, `tcr_response`, keeping legacy aliases).
3. **`training/sota_scoreboard.py`:** Plain-English label `Half-Life (I)` + summary keys `mean_6_pct_sota` and `min_6_pct_sota` (alongside `matched_6metric_avg_pct`).
4. **`models/presto_v8.py`:** Expose readable stage properties (`binding_head`, `tcr_kir_rim_encoder`, `ms_encoder`) and plain-English output dict keys (`binding`, `processing_score`, `presentation_score`, `wildtype_loading_residual`, `ms_elution_score`, `mhc_latent`, `mhc_recognition_latent`, `processing_latent`, `ms_latent`) alongside existing keys.

## 2. Forensics-Backed Pure-Track Upgrades (`P1`–`P4`)

CPU forensics on our `94.8%` Pure champion `R5_synth_R1_R2` vs `R2`/`R6`/`R4` exposed two exact bugs:
1. **Smoking Gun A — `coupled_boltzmann_kd` hijacked `open_p` on Class I (`0.000 → 0.547` in `R5`, `0.610` in `R4`):**
   - Backprop lowered Class I overhang steric barriers (`kappa_n`/`kappa_c`) to reduce `boltzmann_fe`, breaking Class I's full-span register sharpness (`L10 p1: 0.97 → 0.58`), taxing `IC50 I` (`96.3%` vs `R6 101.2%`), and leaking 55–61% Class II assay offset onto Class I.
   - Additionally, `open_n = sigmoid(1.5 - softplus(kappa_n_raw))` hard-capped Class II openness at `0.818`, permanently mixing 18% closed-groove weights onto Class II.
2. **Smoking Gun B — Class II `Kd` bias (`+0.433 log10(nM)`, `RMSE 1.073`, `1:999 II = 48.3%`) & soft Class II register posterior (`p1 = 0.597` vs `R4 0.844`):**
   - Raw `-(1/β) logsumexp(-β e_r) = E_w[e] - (1/β) H(w)` gives flat multi-register Class II decoys a free `-(1/β) log(7)` binding bonus, forcing `Kd` up `+0.43 log10(nM)`.
   - **Exact Fix (`boltzmann_em_energy=True`):** Replace raw `-lse/beta` with exact EM expected pocket energy **`E_em = Σ_r stop_grad(w_r) * e_pocket_r`** (zero `e_geom` in `E_em` -> `0.0` gradient leak into `open_p`, exact `w_r` EM gradient on every candidate's pocket chemistry, zero `-(1/β) H(w)` decoy entropy bias!) + crisp `open_n = sigmoid(-kappa_n_raw)` (`~0.03` Class I vs `~0.95` Class II).
   - **Pinned Entropy Sharpening (`P2`):** Anneal `binder_reg_entropy_weight=0.025` starting at `35%` of training (Step `525`, *after* `R2` locks the `0`-shift frame to `99.3%` PDB!).
3. **Lean Aligned Encoder (`use_lean_aligned_encoder=True`, `P4`):**
   - Replace the `3.16M` (`25.7%`) 4-layer raw `SequenceEncoder` on MHC grooves + 512-aa auxiliary proteins with:
     - Direct aligned IMGT groove embeddings + `groove_cross_sa` (zero raw unaligned MHC groove Transformer),
     - Lightweight $O(L)$ `ProteinPoolCNN` (`~160k` params) for MHC stalks, proteases, APM perturbations, cytokines, and NK/CD8/CD4 chains,
     - Compact 2-layer `SequenceEncoder` (`~1.06M`) strictly for short peptides (`8–30 aa`) and TCR α/β chains (`10–120 aa`).

## 3. Strict Single-Factor Modal `H100!` Pure Screen (`1,500` steps, `M_5.3M`, `seed=42`)

| Arm | Single Factor Varied | Hypothesis Tested |
|---|---|---|
| `P1_em_boltz_core72` | `R5` + `boltzmann_em_energy=True` | Fixes Smoking Guns A & B: locks Class I `open_p ≈ 0.0`, restores `101%+` `IC50 I` & `80%+` `1:999 II`, cuts Class II `RMSE` |
| `P2_em_boltz_pinned_ent` | `P1` + late-annealed `binder_reg_entropy_weight=0.025` (`start_frac=0.35`) | Sharpens pinned `0`-shift Class II registers (`p1: 0.60 → 0.80+`) purely from wet-lab data |
| `P3_em_boltz_bg87_rim13` | `P1` + `binding_groove` (87 aa) + `Q5` 13-slot TCR/KIR rim | Combines fixed EM Boltzmann + `R2` with `R6`/`R7`'s `101%` `IC50 I`, `120%` `1:999 I`, and `0.93–0.95` Cross-Species |
| `P4_lean_encoder_bg87` | `P3` + `use_lean_aligned_encoder=True` | Removes `~2M` raw MHC/aux Transformer bloat at faster step speed while matching/beating `P3` |
