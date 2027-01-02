# Presto V9 Wave D Spec — Diversified 4,000-Step Champion Batch on Modal H100!

**Date:** 2026-12-24
**Branch:** `feat/v9-generalizing-v13`
**Parent Issue:** `pirl-unc/presto#223`
**Dataset:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (`test_accessed = False`).
**Hardware:** Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, 100% pure wet-lab, zero inference sidecars, zero external teachers).
**Budget:** `4,000` steps per arm (`eval_every_steps=500`, `1:999` at Steps `2,000` & `4,000`, `seed=42`, `--auto-resume`).

---

## 1. Wave C Final Evidence & Root-Cause Forensics Driving Wave D

All 5 Wave C arms (`C1`–`C5`) completed Step `3,000` cleanly with zero flank-missingness shortcut on `C1`–`C4` (`flank_delta = 0.0008..0.0395`) and rock-solid groove closure stiffness (`HLA-A*02:01 κ_n = 13.0–21.3` on `C1`–`C4`).

### Complete Wave C Champions (All Metrics in `% SoTA`)
- **Top Mean % SoTA (6):** **`C1`** (`93.3%` Final, `92.0%` Med3) — set all-time pure Track 2 records on `1:999 II` (`100.0%`), `1:99 II` (`94.2%`), `1:999 I` (`111.5%`), `CD4+` (`102.7%`), and `90.2%` unseen VAL register match (`99.3%` PDB).
- **Top `IC50 I`:** **`C3`** (`100.7%` Final & Med3, `100.7%` 1:999 I).
- **Top `IC50 II`:** **`C1`** (`71.1%` Final #1, `72.4%` pure canonical `log10_kd`, `79.9%` on `DRB1*04:01`) — tied with `C2` (`71.0%` Final, `71.8%` Med3).
- **Top MHC-I Stability (`Half-Life I`):** **`C2`** (`124.4%` Final #1, `111.6%` Med3; `C1` `120.0%` Final / `111.8%` Med3).
- **Top `CD8+` Immunogenicity:** **`C4`** (`85.6%` Final & Med3 #1; also `#1` on `1:99 I = 94.5%`, Cattle `= 93.5%` / Med3 `94.7%`, RT `= 101.1%`, and unseen VAL register match `= 90.6%`!).

### Four Verified Forensic Discoveries Across All 5 Wave C Checkpoints
1. **Stability vs `IC50` Tug-of-War & Negative `Half-Life (II)`:**
   - `IC50` / `Kd` predicts `log10_kd = readout(z_bind) + occupancy_weighted_pocket_energy`, so `80–100%` of binding signal lives in the pocket-energy term (`C1`: `80.6%` vs `readout(z_bind) = -0.2%`; `C3`: `86.6%` vs `51.6%`).
   - Meanwhile `half_life` reads **only `z_bind`**, disconnected from `log10_kd` and pocket energy!
   - Across **all 5 checkpoints**, the same checkpoint's `-log10_kd` / `-pocket_energy` beats the unanchored `half_life` head by `+9 to +20 pp` on `Half-Life (I)` (`0.5*hl + 0.5*(-kd)` hits `139.1%` in `C2`, `131.0%` in `C3`, `130.5%` in `C1`) AND flips `Half-Life (II, n=28)` from `-22%..-76%` to **`+91%..+104.4%` of `NetMHCIIpan 4.3 BA` (`0.5413`)**!
2. **`CD8+` Self-Sabotage & `g_tc_exog` vs `g_tc_endog` Delivery Cliff:**
   - Stage 5 Recognition only receives `z_bind.detach()`, blind to `log10_kd`, pocket energy, `pres_logit`, and central TCR-facing peptide residues (`P3–P8`). Every model's own pure `-log10_kd` / `pres_logit` already scores **`91.0%–92.6%` of `BigMHC_IM`** (`+6 to +11 pp` above its trained T-cell head!).
   - Worse, routing exogenous rows (`peptide`, `preformed_pmhc`) through `readout(z_rc)` while endogenous rows go through `readout(effector_interact(z_rc, z_pres))` creates a **`+1.2 to +2.5` logit cliff** between `delivery=peptide` and `delivery=unknown`, Simpson's-paradox collapsing `CD8+ cytotoxicity` across **all 5 arms** (e.g. `C4`: `unknown = 0.635`, `peptide = 0.694`, pooled = **`0.467`**; `C1`: `unknown = 0.618`, `peptide = 0.706`, pooled = `0.528`; `C1 activation`: `unknown = 0.641`, `peptide = 0.803`, pooled = `0.559`!).
3. **`BINDING_SYNTH_ARGS` Taxed Class II Elution (`1:99 II -21.2 pp [+7.7, +34.7]`, `1:999 II -21 to -48 pp`):**
   - `C2`–`C5` bundled `--split-affinity-by-class` (splitting FAMO into two affinity families, stealing gradient budget from elution), `--tobit-beta-nll 0.85`, `--quant-allele-diff-weight 0.25`, and `--openness-gated-direct-bilinear`.
   - Meanwhile, per-allele `IC50 II` forensics showed `C2`'s cross-allele `quant_allele_diff` genuinely jumped 5 hard alleles (`DRB3*01:01 +19.2 pp`, `DRB1*13:02 +9.4 pp`, `DRB1*09:01 +7.7 pp`, `DRB1*07:01 +7.6 pp`, `DRB1*01:01 +6.6 pp`), while `aff_fluor_open_bound=0.50` still taxed `HLA-DRB1*04:01` (`n=120`) by `-7 to -9 pp` (`C1`: `79.9% → 70.9%`).
4. **Proven Non-Binding Winner & Streamlined LR Bug:**
   - `--enzyme-contrast-weight 0.15` (`C4` vs `C3`) cleanly lifted Mean6 (`+1.6 pp`), `1:99 I` (`+5.3 pp` to `94.5%`), Cattle (`+4.1 pp` to `93.5%`), `CD8+` (`+2.0 pp` to `85.6%`), `Half-Life (I)` (`+4.3 pp`), and unseen VAL register match (`90.6%`).
   - In `C5`, `groove_surface_encoder.` accidentally matched `q0_prefixes=("groove_",)` and received `1.5×` Muon LR instead of `1.0×` `"core"`, collapsing `HLA-A*02:01 κ_n` to `0.0012`. Fixed as engineering hygiene in `training/train_v8.py`.

---

## 2. Exact Code Changes for Wave D (Minimal, Backward-Compatible, Unit-Tested)

### A. `models/presto_v8.py`
1. **Thermodynamic Dissociation Half-Life Anchor (`thermodynamic_half_life_anchor: bool = False`, `half_life_kinetic_residual_bound: float = 1.5`):**
   - Learnable scalar biophysical parameters (zero weight decay, scalar LR group):
     - `hl_kd_slope_raw` (init `0.0` → `softplus ≈ 0.693`)
     - `hl_kd_center` (init `2.5` log10 nM)
   - Applied identically across all 3 `half_life` paths (`forward_batch` canonical cache, `_predict_binding_or_stability`, `_predict_binding_or_stability_batch`, and downstream `koff`/`kon`):
     ```python
     # Canonical physical log10_kd (with pocket energy, NO affinity assay offset)
     # Residual delta_kin = readout(z_bind, e_hl + stab_head_emb, e_cont, prior_bias=b_hl)
     # Bounded kinetic residual around b_hl: b_hl + B * tanh((delta_kin - b_hl) / B)
     hl_mu = -F.softplus(self.hl_kd_slope_raw) * (kd_canon_mu - self.hl_kd_center) + delta_kin_bounded
     ```
   - Live gradient flows through `kd_canon_mu` so stability data strengthens binding rather than fighting `z_bind`, while `stab_head_emb`/`stab_head_bias` absorb fluorescence vs radioactivity kinetic offsets cleanly.

2. **Unified Biophysical Recognition Supply Anchor (`recog_supply_anchor: bool = False`):**
   - Eliminates the `g_tc_exog` vs `g_tc_endog` latent-space cliff: ALL T-cell rows (exogenous AND endogenous, both `forward_batch` AND `predict_panel`) route through ONE unified recognition readout `readout(z_rc_b, e_t, e_tc_mod, mod_bound=1.5)` plus an additive, strictly detached causal supply term:
     - `recog_kd_slope_raw` (init `0.0` → `softplus ≈ 0.693`), `recog_kd_center` (init `2.5`), `recog_proc_lift_scale_raw` (init `-0.7` → `softplus ≈ 0.40`).
     - **Exogenous** (`delivery in ("peptide", "preformed_pmhc")`, `pmhc_multimer`):
       `supply = -s_kd * (kd_det - recog_kd_center)` (exact zero processing/APC leak!).
     - **Endogenous** (`delivery` protein/unknown):
       `proc_load_delta = (pres_mu - (-pres_kd_slope * (kd_mu - pres_kd_center))).detach()`
       `supply = -s_kd * (kd_det - recog_kd_center) + s_proc * 3.0 * tanh(proc_load_delta / 3.0)`
   - Zero artificial offset between `delivery=peptide` and `delivery=unknown`, exact `0.0` gradient leak upstream into binding/presentation (`detach_q5_upstream=True`), and an immediate `91–93%` biophysical floor on `CD8+` (`pmhc_multimer` & `cytotoxicity`).

3. **Register-Aligned Peptide TCR-Facing Core Readout (`recog_peptide_tcr_surface: bool = False`):**
   - Uses detached binding-register attention (`pos_w.detach()`, shape `[P, L]`) plus peptide AA indices (embedded with a dedicated Stage 5 `recog_pep_aa_emb` so ZERO T-cell gradients touch the Stage 0/1 sequence encoder!) to compute a register-aligned TCR-exposed core feature vector:
     - Computes register center-of-mass `c_i = sum_t(pos_w[i, t] * t)` and relative core offset `u = t - c_i`, forming two clean spatial pools over peptide residues:
       1. **Central TCR-facing bulge (`P3–P8`, Gaussian weight centered at `c_i`, σ=1.8, masked by `pos_w`)**
       2. **Anchor-edge / full core (`pos_w`-weighted AA embedding)**
     - Projected through `recog_pep_proj: Linear(2*d_aa, d)` (zero-init output linear so Step-0 behavior is identical!) and added into `zb_q5` inside Stage 5 Recognition (`forward_batch`, `predict_panel`, and paired-TCR InfoNCE).
   - Gives Stage 5 Recognition direct visibility into central hydrophobic/aromatic/charged TCR-contact sidechains (`P4–P8`) just like `BigMHC_IM`, while keeping binding 100% isolated.

### B. `training/sota_scoreboard.py`
- Add `EXTENDED_EXTERNAL_SOTA` with all 15 pinned external SoTA references (including verified `NetMHCpan 4.2` & `NetMHCIIpan 4.3` denominators for Cattle `0.9455`, Zero-Shot Chicken Class II `0.6029`, Pig `0.8922`, `Half-Life (II, n=28)` `0.5413`, plus `CD4+` `0.6454`, `RT unseen` `0.9211`, `IM within-run` `0.9529`) and expose `% SoTA` entries for every single one inside `compute_sota_scoreboard`.

### C. `training/train_v8.py` & `scripts/runplz_presto_v6.py`
- Fix `groove_surface_encoder.` parameter bucket → `"core"` (`1.0×` LR) instead of `"q0"` (`1.5×` LR).
- Add `hl_kd_slope`, `hl_kd_center`, `recog_kd_slope`, `recog_kd_center`, `recog_proc_lift_scale` to `scalar_keys`.
- Add `recog_pep_` to `stage_prefixes["recognition"]` for gradient telemetry.
- Wire CLI flags: `--thermodynamic-half-life-anchor`, `--half-life-kinetic-residual-bound`, `--recog-supply-anchor`, `--recog-peptide-tcr-surface`.

---

## 3. Diversified 5-Arm Wave D Matrix (`4,000` Steps Each on Modal `H100!`)

Every arm starts from the exact Wave C champion for one of the 5 user-specified criteria and applies **exactly one distinct forensic tweak**:

| Arm | Criterion & Wave C Champion | Parent Config (`4,000` steps) | Single-Factor Tweak |
|---|---|---|---|
| **`D1`** | **Top Mean % SoTA (6)** → `C1` (`93.3%`) | `C1` (`clean_anchor`) | `+ --enzyme-contrast-weight 0.15` |
| **`D2`** | **Top `IC50 I`** → `C3` (`100.7%`) | `C3` (`gentle_lr_tcell`) | `drop --split-affinity-by-class` (restore unified FAMO affinity) |
| **`D3`** | **Top `IC50 II`** → `C1` (`71.1%` Final / `72.4%` pure `Kd`) | `C1` (`clean_anchor`) | `+ --quant-allele-diff-weight 0.20` (`pairs_i=12, pairs_ii=24, hard_frac=0.65`) + `--aff-fluor-open-bound 0.15` |
| **`D4`** | **Top MHC-I Stability** → `C2` (`124.4%`) | `C2` (`ic50ii_open_bilinear`) | `+ --thermodynamic-half-life-anchor` |
| **`D5`** | **Top `CD8+` Immunogenicity** → `C4` (`85.6%`) | `C4` (`enzyme_contrast`) | `+ --recog-supply-anchor --recog-peptide-tcr-surface` |

---

## 4. Verification Plan
1. Unit tests (`tests/test_wave_d_biophysical_anchors.py`):
   - Thermodynamic `half_life` anchor: monotonic coupling with `-log10_kd`, exact parity between `forward_batch` and `predict_panel`, bounded kinetic residual, live gradient flow to pocket energy, backward-compatible legacy checkpoint load (`thermodynamic_half_life_anchor=False`).
   - Unified Recognition supply anchor + TCR-facing peptide core: exact zero delivery cliff when `pres_delta == 0`, exact zero processing/flank leak on exogenous delivery, exact zero upstream gradient leak into binding/encoder when `detach_q5_upstream=True`, sensitivity to central `P4–P7` mutations, `forward_batch` / `predict_panel` / paired-TCR parity.
   - `groove_surface_encoder.` optimizer bucket == `"core"` (not `"q0"`).
   - `compute_sota_scoreboard` emits `% SoTA` for all 15 pinned metrics.
2. Run `ruff check`, `ruff format --check`, `ty check --python-version 3.11 --error-on-warning`, and `pytest` across new + existing V9 suites.
3. Commit cleanly, freeze launcher in `experiments/2026-12-24_1500_antigravity_v9-wave-d-diversified-4k/`, launch all 5 arms (`4,000` steps, `PRESTO_MODAL_GPU=H100!`), and schedule automated monitor cron.
