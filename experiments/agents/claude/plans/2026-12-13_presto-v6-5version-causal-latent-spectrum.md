# PrestoV6 5-Version Causal Latent Architecture Spectrum Spec

- **Date:** 2026-12-13
- **Branch:** `feat/v6-unified-causal-presto`
- **Owner:** Antigravity
- **Goal:** Systematically test 5 levels of internal module structure / biological prior encoding inside one clean, unified, zero-sidecar causal DAG — moving away from brittle hand-coded scalar "flux" and kinetic equations toward rich latent vectors arranged along strict causal boundaries, while keeping a small set of informative inputs and all assay outputs (each transforming latents/scalars with learned bias or assay-description terms).

---

## 1. Root Causes Addressed (from `V6_v5_smartneg_L15M` Step 1k–3k Diagnostics)

1. **Class II `1:99` & `IC50 II` bottleneck:**
   - `GroovePhysicsCore` collapsed sliding register tokens via `0.5 * h_mean + 0.25 * h_first + 0.25 * h_last`, erasing `P2..P8` (`P4/P6/P7`) positional identity on 15-mer Class II peptides for 95% of parameters.
   - Passing un-detached `open_n`/`open_c` into Q2/Q3 trafficking and Q5 T-cell heads + aggressive `allele_swap(T=0.25)` inverted `open_c` (`HLA-A*02:01 = 0.79`, `HLA-DRB1*01:01 = 0.34`) and pinned `reg_beta_scale = 0.50`.
2. **Stability (`Clean HL74`) degradation (`0.185 -> 0.141`):**
   - Forcing `log10_kd = log10_koff - log10_kon + 9.0` with hardcoded `+ 0.5 * dg_geom` inside `log10_koff_r` allowed 2M elution rows and 220k IC50 rows to swamp `koff_head` with 9-mer elution length bias, leaving `I__fluorescence__clean` high (`0.49–0.59`) while inverting `I__radioactivity__clean` (`-0.14`, 89% non-9-mers).
3. **`allele_swap` side effects:**
   - Unbounded InfoNCE on `-log10_kd / 0.25` pushed `grad_norm_groove_physics` to `3.28` (`12×` encoder), distorting `IC50` scale; unmatched negative lengths created a Class II length shortcut; and closely related `HLA-DRB1` alleles created false negatives.

---

## 2. Lighter, Equal Class I & II `allele_swap` Upgrade

In `training/allele_swap.py` and `training/train_v6.py`:
- **Length-matched negative sampling:** Prefer negatives within `|len(neg) - len(pos)| <= 1` (exact length first) so length cannot act as a shortcut for either Class I or Class II.
- **Groove-dissimilar MHC filtering:** Compute fast character-overlap identity on `(groove1, groove2)` and prefer negatives from alleles with sequence identity `< 0.85` to the anchor allele so closely related `HLA-DRB1` supertypes are not penalized as false negatives.
- **Bounded softplus margin loss:**
  $$\mathcal{L}_{\text{swap}} = \frac{1}{|G|} \sum_{g \in G} \mathbb{E}_{j \in \text{neg}(g)} \left[ T \cdot \text{softplus}\!\left(\frac{m - (\widehat{\log_{10} K_d}_{j} - \widehat{\log_{10} K_d}_{\text{pos}})}{T}\right) \right]$$
  with `margin = 1.5` (`~30×` binding affinity separation), `temperature = 0.50`, light weight `0.06`, averaged equally across Class I and Class II groups. Because the loss saturates smoothly once `kd_neg - kd_pos > 1.5`, it sharpens pocket motifs for both Class I and Class II without ever blowing up `log10_kd` scale or dominating gradients.

---

## 3. The 5-Version Internal Structure Spectrum (`arch_variant`)

All 5 versions share identical minimal inputs, identical assay output interfaces (with learned assay-method / MS-assay / T-cell-track bias & description terms), identical 4-domain MHC inputs, and **identical hard causal isolation invariants**:
- `Q0` (`z_bind`, binding & stability) is strictly invariant to flanks, cell context, KOs, cytokines, delivery, and MS instrument (`max_diff == 0.0`).
- `Q4` (`ms_detectability`) is strictly invariant to MHC groove sequence.
- `Q5` (`pmhc_multimer` & exogenous delivery) is strictly invariant to cellular processing/KOs/flanks (`max_diff == 0.0`).
- Sequence-only invariance across `mhc_class ∈ {"I", "II", None}` (`max_diff == 0.0`).
- Smooth continuity at wild-type (`z_ctx == 0` when unperturbed).

| `arch_variant` | Prior Level | Binding & Register Core (`z_bind`) | Stability Head (`t½ / Tm`) | Processing & Cell Context (`z_proc`, `z_ctx`) | Surface Presentation (`z_pres`) |
|---|---|---|---|---|---|
| **`v1_minimal_latent`** | Minimal (purest neural DAG) | Cross-attn (no IMGT slot emb, no pocket table, no geometry eq) + explicit 9-slot `[R,9,d]` projection + learned register-attn gate on `[reg, g1, g2, n_ext, c_ext, core_len]` | Pure MLP on `z_bind` + gentle `log10_kd.detach()` skip | Single shared flank Conv1d → `z_proc [d_p]` (0 on exog) + zero-at-WT `z_ctx` | Single general FiLM/residual MLP over `[z_bind, log10_kd, log10_hl, z_proc, mhc_4d]` smoothly modulated by `z_ctx` |
| **`v2_imgt_latent`** | Light (IMGT alignment only) | Sequence-only IMGT groove slot emb + cross-attn + explicit 9-slot `[R,9,d]` projection + learned register-attn gate (no pocket table, no geometry eq) | Same as `v1` | Same as `v1` | Same as `v1` |
| **`v3_pocket_latent`** | Balanced (9-slot + 58-pocket, general latent elsewhere) | IMGT slot cross-attn + explicit 9-slot `[R,9,d]` + unblurred 9×58 IMGT pocket basis fused into `reg_hidden` + learned register-attn gate (no fragile `open_n/open_c` eq!) | Separate kinetic head on `[z_bind, pocket_koff]` + `log10_kd.detach()` skip | Same as `v1` (single general `z_proc` + zero-at-WT `z_ctx`) | Same as `v1` (single general FiLM/residual `z_pres`) |
| **`v4_dual_proc_latent`** | Moderate (2-compartment latent processing) | Same as `v3_pocket_latent` | Same as `v3_pocket_latent` | Dual-compartment latent processing (`z_cyto`, `z_endo`) from shared Conv1d + zero-at-WT `z_ctx` | Learned 2-way MHC+ctx soft compartment gate over `(z_cyto, z_endo)` feeding the general FiLM/residual `z_pres` block |
| **`v5_biophys_fixed`** | Strongest (fixed physical DAG) | IMGT slot cross-attn + explicit 9-slot `[R,9,d]` + 9×58 pocket + fixed `GrooveGeometry` (`β >= 1.0`, `open_n/c` strictly detached from Q2/Q3/Q5) | Decoupled kinetic residual (`α * log10_kd.detach() + hl_head(z_bind, pocket_koff)`, no `+0.5*dg_geom`!) | Full 5-route processing + structural B2M/TAP/CIITA pathway gates | Full 5-route `MHCTraffickingModule` (detached `open_n/c`) + chaperone editing + `pres_bias + supply + aff + tau*hl + res` |

---

## 4. Controlled Experimental Protocol

- **Parity:** All 5 variants trained at identical `M_5.3M` width (`d_model=256, n_layers=4, n_heads=8, d_ff=1024`), `steps=3000`, `batch_size=256`, `lr=3.5e-4`, `warmup_steps=300`, `eval_every_steps=1000`, `seed=42`, `use_thymic_tolerance=False`, `allele_swap_weight=0.06`, `allele_swap_margin=1.5`, `allele_swap_temperature=0.50`, 100% 4-domain stalks, `wave9b_cross_species_val_v2.parquet`, and evidence-backed Codex Gates 1–4.
- **Evaluation:** Compare all 5 variants on `% of Best External SoTA` across Class I/II `1:99` & `1:999` (`Pres` & `MS_Obs`), `IC50 I`, `IC50 II`, `Clean HL74` (`flu` & `rad` breakdown), `CD8+` / `CD4+` T-cell (4 families), Q1 out-of-protein cleavage/TAP, zero-shot unseen avian Class II (`chicken_clsII_BLB_02_01`), and Gate 4 KO/Cys/invariance audits.
- **Decision rule:** Promote the simplest architecture that dominates (or ties within noise) across joint predictive quality, unseen-species generalization, and KO counterfactual accuracy — then scale that winning architecture to `L_15M` / `XL_32M` for 10,000+ steps.
