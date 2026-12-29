# Unified Register-Finding & Quantitative Affinity Architecture + Large-N `v16` Validation Upgrade (Wave L Spec)

**Date:** 2026-12-29
**Author:** Antigravity
**Status:** Design Spec — awaiting user approval before implementing any Wave L model code (do NOT launch Wave L until Wave K `K0`–`K4` finishes Step 1,500 and is closed out and summarized).
**Design Principle:** **Zero Class-I / Class-II split logic.** One single, sequence-only statistical-mechanics register + binding-energy equation must govern closed-groove MHC-I 8–14-mers, N/C-extended MHC-I peptides, and open-groove MHC-II 12–30+mers identically.

---

## 1. Forensic Diagnosis: Why MHC-II `IC50` Trails MHC-I (`66–72%` vs. `94–99%` SoTA)

Our frozen `J7@500` EMA decomposition (`n=1,170` canonical Class II `ic50` vs. `n=169` Class I `ic50`), `K0@500 → K0@1000` trajectory, and `models/presto_v8.py` / `models/binding_interfaces.py` code audit establish **two distinct causes** — an evaluation artifact AND four unified-architecture bottlenecks that penalize *any* multi-register peptide (nearly 100% of MHC-II, plus bulged/extended MHC-I):

### 1.1 Evaluation Artifact (Why the Headline Percentage Looks Artificially Bleak)
1. **96.5% single-study 2005 benchmark with 99.3% reference memorization:** `1,129 / 1,170` rows in canonical `ic50_ii` come from a single paper (`pmid:15749848`, only `159` unique peptides across `14` `HLA-DR` alleles). In Hitlist `v16`, `2,537 / 2,555` (`99.3%`) of those peptide rows carry `training_set_overlap = netmhciipan_4_3`. Thus `NetMHCIIpan_4.3_BA = 0.7779` is an **in-sample memorized ceiling**, whereas Presto strictly embargoes them. Even teacher-distilled `R4_distill_netmhc` only reached `73.5%` (`75.0%` pure `Kd`).
2. **Two hard alleles pull down every model:** `HLA-DRB4*01:03` (`n=87`, `ρ = 0.16–0.20` even at 3k steps) and `HLA-DRB1*09:01` (`n=65`, weak-skewed median `3,729 nM`, `ρ = 0.05–0.24`) drag the pooled Spearman down across `J7`, `I0`, `K0`–`K4`, and Codex `G1`/`G3@3k`, while top `HLA-DR` alleles already reach `0.65–0.73`.
3. **Training duration matters:** `K0` jumped `66.0% → 72.0%` (`+6.0 pp`) from Step 500 → Step 1,000 *at peak LR* (before WSD decay even starts at Step 1,050), and `E1@3k` already reached `76.3%` (`0.594`).

### 1.2 Four Real Unified-Architecture Bottlenecks (No Class Split Needed to Fix!)

On frozen `J7@500` EMA (`ic50_ii`, `n=1,170`):
- `boltzmann_fe` alone (`cand_energy_head` + `direct_bilinear`): **Spearman `0.4486`** (`std = 0.543`)
- `readout_mu(z_bind)` alone (single linear dot product after pooling): **Spearman `0.4532`** (`std = 0.406`)
- Their sum `canonical_kd = readout_mu + boltzmann_fe`: **Spearman `0.5139`**
- **5-fold peptide-CV Ridge probe on the EXACT same frozen `z_bind`: Spearman `0.5993` (`+0.0854` / `+11.0 pp` SoTA!!)** *(On Class I `ic50`, Ridge on `z_bind` is `0.6045` vs. `canonical_kd = 0.6513` — Class I already extracts MORE than linear `z_bind`!)*

Inspection of `models/presto_v8.py` and `models/binding_interfaces.py` reveals the four unified causes:

1. **Split-brain affinity + single-hyperplane `readout_mode="split_linear"` bottleneck (`models/presto_v8.py:4909-4926, 10012-10023`):**
   - `canonical_kd_from_q0` adds an unbounded post-pooling **single linear dot product** `(LayerNorm(z_bind) · w_kd) + b_kd` (`self.ffn is None` in `split_linear` mode) onto `boltzmann_fe`.
   - Two consequences hurt multi-register binding asymmetrically:
     - **Single-hyperplane collision:** One 256-d vector `w_kd` gets pulled toward the dominant Class I B/F-pocket manifold and cannot simultaneously decode Class II P1/P4/P6/P7/P9+PFR manifolds — stranding `+11 pp` inside `z_bind`.
     - **Post-pooling affinity cannot guide register selection:** Any binding chemistry learned by `readout_mu(z_bind)` *after* pooling never enters candidate energies `e_cand` and never helps select the right register `reg_w`. On a 9-mer MHC-I (`|R_eff| = 1`), pooling is a no-op; on a 15-mer MHC-II (`|R| = 7–10`), pooling before nonlinear energy scoring blurs competing registers!
2. **`reg_w.detach()` in `occupancy_weighted_pocket_energy` kills register-competition gradients from quantitative `IC50` (`models/presto_v8.py:2722-2726`):**
   - Today `boltzmann_fe = sum_r reg_w.detach() * e_pocket_c` computes an **arithmetic expectation** with detached weights instead of the **exact equilibrium partition function** (`log10 Kd = -(1/ln 10) logsumexp(-ln(10) * g_r)`).
   - For a 9-mer MHC-I (`w_0 ≈ 1.0`), expectation and partition function are identical.
   - For a 15-mer MHC-II (or any multi-register peptide), `sum_r w_r.detach() * E_r`:
     - Smears a single tight 10 nM register across 6 bad 50,000 nM registers whenever `w_r` is uncertain;
     - Sends **zero** responsibility-sharpening gradient into `w_r` from binders;
     - Fails to focus 100% of non-binder (`>50,000 nM`) push-up gradients onto whichever decoy register falsely predicts binding.
   - *(Why `occupancy_weighted_pocket_energy` was adopted in `#223` (`T1`–`T4`): earlier `full_register_free_energy` / `frozen_steric_free_energy` had (a) a free learnable temperature `beta_p` that shrank to cheat via `-(1/beta) log |R|` decoy bias, and (b) unbounded `e_geom = -kn*oh_n - kc*oh_c` where `kappa_n` exploded to `278–460`! Both defects have exact biophysical fixes below.)*
3. **Linear `cand_energy_head` (`Linear(d, 1)`) + additive 9-slot `direct_bilinear.energy_head` (`Linear(9, 1)`) miss cooperative pocket coupling (`models/presto_v8.py:725-765, 1791`):**
   - Class I binding is largely dominated by additive P2 + P9 anchor energy. Class II binding depends strongly on **cooperative tradeoffs across 5 shallow pockets (`P1, P4, P6, P7, P9`) plus flanking-rim PFR interactions** (and non-canonical Class I alleles like HLA-B\*08 / H-2K^b also rely on P3/P5 cooperativity).
   - Both per-register energy heads are currently single linear layers with zero nonlinearity before pooling!
4. **Identical defect inside `G3` (`PairformerMonotoneDPBindingHead`, `models/binding_interfaces.py:1365-1385`):**
   - `G3` ALSO detaches `gamma_13` in `boltzmann_fe`, discards its exact DP partition function `log_z`, and (when `boltzmann_em_energy=False`) mistakenly divides `-log_z` by total peptide length `L` (diluting a 20-mer's 9-residue core binding energy by `20/9`!).

---

## 2. Clean Unified Architecture: Exact Equilibrium Partition-Function Binding (ZERO Class-Split Logic!)

### 2.1 One Universal Biophysical Equation (`G1` Sliding Register & `G3` Pairformer Monotone DP)

For **any** MHC groove `(g1, g2)` and **any** peptide `P` (length `5..40+`), every candidate binding register $r \in \mathcal{R}(P)$ has a single physical binding free energy $g_r = \log_{10} K_{d,r}$ (in `log10(nM)` units):

$$g_r \;=\; b_{\text{prior}} \;+\; \underbrace{E_{\text{cand\_mlp}}\!\bigl(z_{\text{cand}, r}\bigr)}_{\text{unified 2-layer nonlinear core+pocket+PFR energy}} \;+\; \underbrace{E_{\text{pocket\_coop}}\!\bigl(e_{\text{direct}, r}\bigr)}_{\text{unified cooperative } 9\times G \text{ raw-AA energy}} \;+\; \underbrace{\Delta G_{\text{steric}}(r)}_{\ge 0,\text{ bounded groove steric wall \& bulge cost}}$$

And **both** register occupancy $w_r$ and macroscopic binding affinity $\log_{10} K_{d,\text{macro}}$ emerge from **one exact equilibrium statistical-mechanics partition function** pinned to the **universal physical inverse temperature** $\beta_{\text{phys}} = \ln(10) \approx 2.302585$ (zero learnable temperature cheating!):

$$w_r \;=\; \operatorname{softmax}_r\!\bigl(-\beta_{\text{phys}}\, g_r\bigr), \qquad \log_{10} K_{d,\text{macro}} \;=\; -\frac{1}{\beta_{\text{phys}}} \operatorname{logsumexp}_r\!\bigl(-\beta_{\text{phys}}\, g_r\bigr)$$

$$K_{d,\text{macro}}^{-1} \;=\; \sum_{r \in \mathcal{R}(P)} K_{d,r}^{-1}$$

**No competing unbounded linear `readout_mu(z_bind)` is added to `canonical_kd`!** (`HeteroscedasticAssayReadout` supplies only heteroscedastic `log_var` and bounded assay-detector offsets.)

### 2.2 Component-by-Component Details (Every Piece 100% Unified)

1. **Unified Nonlinear Per-Register Energy MLP (`E_cand_mlp`, replaces linear `cand_energy_head`):**
   - `LayerNorm(d) -> Linear(d, d) -> GELU -> Dropout(p) -> Linear(d, 1)` (initialized small so Step-0 matches `b_prior`).
   - Operates on `z_cand_r`, which already fuses `z_core` (ordered 9-slot core-groove interaction), `pocket_out` (4-channel softpocket energy), `z_n_pfr` & `z_c_pfr` (already identically `0.0` when `oh_n == 0` / `oh_c == 0` and continuously gated by sequence-derived `open_n, open_c`), `z_dir`, and `geom_feats`.
   - One single nonlinear function naturally captures closed-groove B/F anchor synergy AND open-groove P1/P4/P6/P7/P9 + PFR synergy without any class-split weights.

2. **Unified Cooperative Raw-AA Pocket Energy (`E_pocket_coop`, replaces linear `direct_bilinear.energy_head`):**
   - Keep **one** unified `_DirectPocketBilinearModule` (`rank=32`, **zero** `openness_gated` duplicate heads!).
   - Replace `nn.Linear(9, 1)` with a linear skip + tiny cooperative MLP:
     `e_dir = lin_skip(e_m) + mlp_coop(e_m)` where `mlp_coop: LayerNorm(9) -> Linear(9, 32) -> GELU -> Linear(32, 1)` (zero-init output layer).
   - Captures `P1×P4×P6×P9` (Class II) AND `P2×P3×P5×P9` (Class I) pocket-pocket cooperativity identically.

3. **Bounded, Exact-Zero-Floor Physical Steric Wall & Bulge Deformation Cost $\Delta G_{\text{steric}}(r)$ (Mathematically Immune to `#223` Runaway!):**
   - Predict raw groove geometry $(\kappa_{n,\text{raw}}, \kappa_{c,\text{raw}}, w_0, \gamma_{\text{short},\text{raw}}, \gamma_{\text{long},\text{raw}})$ from MHC groove sequence only (`groove_geometry`).
   - Apply an **exact-zero-floor open-end deadzone** + smooth physical ceiling $\Delta G_{\text{max}} = 5.0\,\log_{10}\text{nM}$ ($10^5\times$ maximal steric penalty):
     $$\kappa_n = \mathrm{relu}(\kappa_{n,\text{raw}}), \quad \kappa_c = \mathrm{relu}(\kappa_{c,\text{raw}})$$
     $$\Delta G_{\text{steric}}(r) = \Delta G_{\text{max}} \cdot \tanh\!\left(\frac{\kappa_n\,\mathrm{oh}_n + \kappa_c\,\mathrm{oh}_c + \gamma_{\text{short}}\,\mathrm{relu}(w_0 - w_c)^2 + \gamma_{\text{long}}\,\mathrm{relu}(w_c - w_0)^2}{\Delta G_{\text{max}}}\right)$$
   - Plus tiny L2 regularization (`1e-3`) on raw $(\kappa_{\text{raw}}, \gamma_{\text{raw}})$ so closed walls stay physically calibrated (`~2–4 log10/res`, never `460`!).
   - **Check every derivative (why `#223` runaway is now mathematically impossible):**
     - **Open groove + sliding 9-mer ($\kappa_{\text{raw}} < 0, w_c = w_0$):** $\Delta G_{\text{steric}} = 0.0$ AND $\nabla_\kappa \Delta G_{\text{steric}} = 0.0$, $\nabla_\gamma \Delta G_{\text{steric}} = 0.0$ **identically** — non-binding 15–30-mers send **zero** wall-closing gradient!
     - **Closed groove + canonical 9-mer ($\kappa_{\text{raw}} > 0, \mathrm{oh} = 0, w_c = w_0$):** $\Delta G_{\text{steric}} = 0.0$!
     - **Closed groove + illegal overhang ($\kappa_{\text{raw}} > 0, \mathrm{oh} > 0$):** $\Delta G_{\text{steric}} \to +3.5\text{ to }+5.0\,\log_{10}\text{nM}$ ($10^{-3.5}\text{ to }10^{-5}$ occupancy suppression), unless an allele genuinely opens its C/N rim (HLA-A\*02 C-ext, HLA-F N-ext).
     - **Closed groove + bulged 10–14-mer ($\mathrm{oh} = 0, w_c > w_0$):** pays exact physical bulge deformation cost $\Delta G_{\text{steric}} \in (0, 5.0)$!

4. **Exact Equilibrium Gradient Flow (Why Register-Finding & Affinity Reinforce Each Other Automatically):**
   $$\frac{\partial \log_{10} K_{d,\text{macro}}}{\partial g_r} = w_r$$
   - **On binders (`IC50 = 10 nM`):** The best-matching register gets the highest $w_r$ and pulls down fastest — **end-to-end differentiable register discovery** from quantitative `IC50` alone (like NNAlign, inside a unified neural partition function!).
   - **On non-binders (`IC50 > 50,000 nM`):** Any register that falsely predicts tight binding gets $w_r \approx 1.0$ and receives **100% of the push-up gradient** until all candidate registers agree the peptide is a non-binder.
   - **On 9-mer MHC-I:** $w_{\text{full}} \approx 1.000 \implies \log_{10} K_{d,\text{macro}} = g_{\text{full}}$ identically.
   - **On 15-mer MHC-II with 1 good 10 nM core (`g=1.0`) + 6 non-binding registers (`g=5.5`):**
     $-\log_{10}(10^{-1.0} + 6 \times 10^{-5.5}) = 0.9999\,\log_{10}\text{nM}$ (zero decoy bias; fixed $\beta_{\text{phys}} = \ln(10)$ bounds even degenerate non-binders by $\log_{10}(|R|) \le 0.84$!).
   - **No more `--binder-reg-entropy-open-only` hack needed:** exact partition-function competition naturally sharpens registers on binders across all open and multi-mode grooves!

5. **Same Exact Unified Partition Function Inside `G3` (`PairformerMonotoneDPBindingHead`, `models/binding_interfaces.py`):**
   - Fix `G3`'s exact same two defects cleanly (zero class split):
     1. Replace detached `boltzmann_em_energy` AND the broken `/ pep_lens_c` division with exact $\log_{10} K_{d,\text{macro}} = b_{\text{prior}} - \frac{1}{\ln(10)} \log Z_{\text{DP}}$ using pinned $\beta_{\text{phys}} = \ln(10)$ and bounded transition steric penalties.
     2. Keep far-tail `N_PFR` / `C_PFR` emissions zero-centered (only core `P1..P9` + bulge + proximal rim entry/exit transitions carry chemical energy) so $\log Z_{\text{DP}}$ is strictly length-invariant from 8-mers to 40-mers!
     3. Retain our verified `(P1, P9)` joint span decoder fix (`69/70` Class I spans + `12/12` novel Class II cores).

---

## 3. Large-N Hitlist `v16` Validation Benchmark Upgrade Plan (Next Run & Wave K Closeout)

Every headline validation panel moves to **`n >= 200+`** (targeting `n = 1,000–17,000+`), zero single-paper reference-memorization distortion, and strictly sealed canonical `TEST` (`test_accessed = False`) + sealed unpublished UNC NUT carcinoma. Legacy panels stay strictly as **historical continuity footnotes** (never primary selection headlines).

| Modality / Metric | Legacy Panel (`n`) & Limitation | Upgraded Large-N `v16` Headline Panel | Status / Action |
|---|---|---|---|
| **MHC-I Quantitative BA** | Canonical `ic50_i` (`n = 169` exact; 100% external overlap) | **Hitlist `v16` Native Val Class I Exact BA (`n = 2,068` exact**, `1,449` peps, `42` alleles + `<=500 nM` AUROC/AUPRC) | Wire into online eval + score local `NetMHCpan 4.2` / `MHCflurry` for matched denominator |
| **MHC-II Quantitative BA** | Canonical `ic50_ii` (`n = 1,170`, 96.5% ONE 2005 paper, `99.3%` `NetMHCIIpan 4.3` in-sample) | **Dual Headline:** (1) **`v16` Zero-Overlap Class II BA (`n = 940–993` exact**, `238–259` peps, `37–38` DR/DQ/H2-IA alleles, **`0%` `NetMHCIIpan 4.3` overlap**, `1,217` `<=500 nM` rows) + (2) **`v16` Full Native Val Class II Exact BA (`n = 2,114`**, `563` peps, `41` alleles) | Zero-overlap evaluator **already committed (`10813860`)**; add full native `2,114` + compute `NetMHCIIpan 4.3` & `MixMHC2pred` reference denominator on the exact `n=993` zero-overlap slice! |
| **MHC-I Stability** | Legacy `clean74` (`n = 74`, `±20 pp` noise) | **Expanded MHC-I Half-Life (`n = 1,214`; non-Rasmussen OOS `n = 354`)** + **Jappe `Td50` (`n = 400`, OOS)** + **`v16` Native Val Stability (`136` `t_half` + `77` `tm` = `213`)** | **Already committed (`10813860`)**! |
| **MHC-II Stability** | Legacy `clean17` / `all28` (`n = 17–28`) | **Footnote-only** (`v16` native val has `14` `t_half` + `4` `tm`) until upstream `pirl-unc/hitlist#1783` lands | Keep footnote-only (no `n<100` headline!) |
| **MHC-I Elution (`1:99` & `1:999`)** | Part B (`173` pos / `10` alleles — noisy at `1:999`) | **New `v16` Large-N Monoallelic Class I Elution Suite:** deterministic stratified sample of **`2,000` positives across `22` monoallelic unseen-study val samples** (from `80,826` native `v16` val rows) × `1:99` & `1:999` + paired bootstrap CIs *(keep Part B as continuity)* | Build deterministic frozen JSON/Parquet suite from `v16` `split="validation"` (`test_accessed = False`), run `NetMHCpan 4.2` / `BigMHC_EL` / `MHCflurry` for pinned `% SoTA` |
| **MHC-II Elution (`1:99` & `1:999`)** | Part B (`120` pos / `8` alleles — 1 flip = `±3.5 pp` at `1:999`!) | **New `v16` Large-N Resolved Class II Elution Suite:** **`1,500–2,000` positives** drawn from `17,989` single-allele resolved + `10,941` polyallelic resolved `v16` val rows (`22` unseen studies) × `1:99` & `1:999` + paired bootstrap CIs *(keep Part B as continuity)* | Cuts `1:999 II` bootstrap CI width `~3.8×`! Run `NetMHCIIpan 4.3` & `MixMHC2pred` for pinned `% SoTA` |
| **CD8+ & CD4+ T-Cell Recognition** | Legacy `tcell-val` (small per-family slices) | **Hitlist `v16` Native Val `receptor_assays`:** **`17,331` Class I rows (`6,181` peps)** + **`17,257` Class II rows (`8,096` peps)**, scored via **within-family macro AUROC** (`th1_cytokine`, `tcr_binding`, `cytotoxicity`, `proliferation`, `activation_aim`, `degranulation`, `th2`/`th17`/`treg`) to prevent Simpson's Paradox | Wire into online eval & closeout |
| **Binding Registers** | `PDB-151` (`151/151` train — diagnostic only) | **`v16` Experimental PDB Validation Registers (`102`: `70` Class I incl. `19` bulged `>=10`-mers, `32` Class II incl. `12` strictly novel cores)** + `+5N/+5C` flank invariance + `VAL-244` teacher agreement | Already live in Wave K (`100%` PDB-102 on `K3@500`!) |
| **MS Physics & Protocol Contrasts** | `v15` had `0` val RT/IM & `0` val DIA-vs-DDA | **`v16` Unseen-Study RT (`806k` pool → `24k` eval) & TIMS `1/K0` (`558k` pool → `24k` eval)** + **`8,866` unseen-study DIA-vs-DDA (`pmid:39827205`)** + **`19,281` `chen_2020_b51` ERAP1-KD** + **`#282` Cysteine Protocol Gate** | Already live in Wave K (`deac8ac0`)! |

---

## 4. Strict Single-Factor Wave L Experimental Ladder (After Wave K Closes Out)

Do **not** bundle untested changes! Once Wave K (`K0`–`K4`) completes Step 1,500 and is closed out and summarized, freeze the Wave K winner as **`L0`** and run a crisp **4-arm Tier-1 screen** (`1,500` steps × `bs=4096` on Modal `H100!`, using the upgraded Large-N `v16` validation suite):

| Arm | Single Factor vs. `L0` | Exact Scientific Question Answered |
|---|---|---|
| **`L0`** | Frozen Wave K winner (`G1` + `occupancy_weighted_pocket_energy` + `split_linear` readout) | Exact anchor on upgraded Large-N `v16` validation benchmarks |
| **`L1`** | **Unified Exact Equilibrium Partition-Function Binding (`G1`):** `E_cand_mlp` + cooperative `E_pocket_coop` (`rank=32`, zero openness split) + pinned $\beta_{\text{phys}} = \ln(10)$ `logsumexp` `log10_kd` with zero-floor bounded $\Delta G_{\text{steric}} \in [0, 5]$ (zero competing linear `readout_mu`, zero `--binder-reg-entropy-open-only`) | Does unifying register selection + nonlinear per-register binding energy under exact statistical mechanics close the MHC-II `IC50` gap while matching or beating MHC-I `IC50`, PDB-102, and `1:999` elution? |
| **`L2`** | **Diagnostic Readout-Only Control (`G1`):** Keep `occupancy_weighted_pocket_energy` unchanged; swap ONLY `split_linear` binding/stability readout to a unified 2-layer residual MLP (`binding_mlp`) | Cleanly separates how much of the `+11 pp` frozen-`z_bind` Ridge gap comes from readout linearity (`L2 - L0`) vs. true per-register partition-function coupling (`L1 - L2`)! |
| **`L3`** | **Unified Exact Partition-Function `G3` (`PairformerMonotoneDPBindingHead`):** Pinned $\beta_{\text{phys}} = \ln(10)$, length-invariant $-\frac{1}{\ln 10} \log Z_{\text{DP}}$ (zero `gamma_13.detach()`, zero `/L` bug, zero-centered far-tail PFR emissions) + fixed `(P1, P9)` span decoder | Does exact DP partition-function binding without candidate enumeration beat `L1` on Class II `IC50`, bulged Class I registers, and 15–30+mers at matched cost? |

*(Optional `L4` only if Wave K Step-1,500 gradient-norm forensics confirm quantitative BA gradient norm is starved relative to `50:1` elution: test one unified `affinity` batch/loss share across both classes, with zero class-specific weighting.)*

### Verification Gate Before Any GPU Launch
1. **Unit & gradient-flow tests:**
   - Verify exact `0.0` wall-gradient on open grooves (`kappa_raw < 0`) and exact `0.0` bulge-gradient on 9-mer cores (`w_c == w_0`).
   - Verify `log10_kd` equals exact `-log10(sum_r 10^{-g_r})` to `1e-5` on synthetic single-register and multi-register inputs.
   - Verify non-binder push-up gradient focuses `>99%` onto a single injected false-positive decoy register, and binder pull-down gradient focuses `>99%` onto the single true strong register.
   - Verify zero class-ID / `mhc_class` branching anywhere in the binding/register/affinity forward path.
   - Verify `G3` exact `log_z` invariance when adding `0..15` neutral solvent-exposed PFR residues.
2. **Code quality:** `pytest`, `ruff check`, `ruff format --check`, and `ty check --extra-search-path .. --error-on-warning` clean.
3. **Timing & memory parity check:** Confirm `L1` / `L3` stay within `<5%` step-time overhead of `L0` under `torch.compile` on `H100!`.
