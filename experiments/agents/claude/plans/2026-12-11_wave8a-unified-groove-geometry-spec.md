# Wave 8A Spec: Unified Groove Geometry & Openness-Gated PFR Registers

**Date:** 2026-12-11  
**Branch:** `feat/v51-wave8a-unified-groove-geometry`  
**Motivation:** Replace the brittle binary Class I / Class II register split (`len <= 14` singleton bulge vs `len >= 15` cliff vs Class II 9-mer sliding) with one continuous, allele-sequence-conditioned biophysical geometry model that supports N-terminal slide-through, C-terminal slide-through, central core bulging, preferred core length, learned register sharpness, and **openness-gated PFR sequence conditioning** (where N-PFR and C-PFR features contribute only when the allele's N- or C-end of the groove is open enough to admit a PFR on that side).

---

## 1. Biological Grounding

| Structural Regime | Prototypical Alleles | Groove Opening | Dominant Binding Mode |
|---|---|---|---|
| **Closed-both Class I** | `HLA-A*02:01`, `HLA-B*07:02`, `HLA-B*08:01` | `open_n ≈ 0`, `open_c ≈ 0` | Anchored 8–14mer with central bulge (`c = L`, `n_ext = c_ext = 0`); PFRs blocked |
| **Open-C / Tyr84-swing Class I** | `HLA-A*11:01`, `HLA-B*57:01`, `HLA-A*68:01`, `H2-Db`, `HLA-A*24:02` | `open_n ≈ 0`, `open_c ∈ (0.2, 0.7)` | 9–10mer core + **C-terminal overhang / C-PFR** (explains 10–25mer Class I ligands & Morozov `HLA-A*11:01` long binders!) |
| **Open-N Class I** | `HLA-F*01:01` (R62W/W167G A-pocket opening), rare N-ext `H2-Kd` | `open_n ∈ (0.3, 0.8)`, `open_c ≈ 0` | **N-terminal slide-through / N-PFR** |
| **Open-both Class II** | `HLA-DR`, `HLA-DP`, `HLA-DQ` | `open_n ≈ 1`, `open_c ≈ 1` | Open sliding 9-mer core (`s = 0..L-9`) + **both N-PFR and C-PFR**; high bulge stiffness |

---

## 2. Unified Candidate Register Set $\mathcal{R}(p)$

Controlled by `PrestoConfig.unified_groove_geometry: bool = False` (default `False` for 100% backward compatibility):

For ANY peptide of length $L \ge 8$ (identical enumeration regardless of Class I or Class II!):
1. If $8 \le L \le 15$: include the full-span anchored/bulged register `(0, peptide)` ($n_{\text{ext}}=0, c_{\text{ext}}=0, \text{bulge}=L-9$).
2. If $L \ge 9$: include all sliding 9-mer cores `(s, peptide[s:s+9])` for $s \in [0, L-9]$ (deduplicated against `(0, peptide)` when $L=9$).
3. If $11 \le L \le 15$: also include terminal-anchored 10-mer overhang registers `(0, peptide[0:10])` (10-mer core + C-ext) and `(L-10, peptide[L-10:L])` (N-ext + 10-mer core).

**Register count profile (compact & fast):**
- $L=8, 9$: `1` register (zero overhead on 9-mers!).
- $L=10$: `3` registers (`(0,10)`, `(0,9)`, `(1,9)` — pure bulge vs C-ext vs N-ext!).
- $L=11$: `6` registers (`(0,11)`, `(0..2,9)`, `(0,10)`, `(1,10)`).
- $L=15$: `10` registers (`(0,15)`, `(0..6,9)`, `(0,10)`, `(5,10)` — only +3 over legacy Class II `7`).
- $L \ge 16$: `L - 8` sliding 9-mer registers (identical to legacy `class1_overhang=True` and Class II).

---

## 3. `GrooveGeometryModule` (`models/groove_geometry.py`)

Given an allele's encoded groove representations `(enc_g1, enc_g2)` (each `[d_model]`), optional pocket allele vector, and optional `grooves_on_same_chain` topology flag (`use_topology_hint: bool = True` in `W8A1`, `False` in `W8A2` pure sequence-only ablation!):

Computes **5 physical per-allele parameters**:
1. `open_n` $\in (0, 1)$: N-terminal groove openness.
2. `open_c` $\in (0, 1)$: C-terminal groove openness.
3. `pref_core_len` $\mu_L(a) \in [8.0, 12.0]$: preferred core length (`8.0 + 4.0 * sigmoid(...)`, initialized near `9.0`).
4. `bulge_stiffness` $\kappa(a) > 0$: quadratic/softplus core-length deviation stiffness (`softplus(...)`).
5. `reg_beta_scale` $\in [0.5, 4.0]$: learned positive multiplier on base thermodynamic $\beta = \ln(10)$ (generalizes `class2_register_temp` per allele!).

### Physical Energy & Openness-Gated PFR Conditioning
For each candidate register $r = (s, c)$ with $n_{\text{ext}} = s$, $c_{\text{ext}} = L - s - c$:
1. **Closed-end steric clash energy** (added in $\Delta G$ / `log10(nM)` units, where **higher = worse affinity**, multiplied by `spec.register_direction * (-1)` cleanly via `direct_dg`!):
   $$\Delta G_{\text{geom}}(a, r) = \alpha_N (1 - \text{open}_n(a)) \cdot \phi(n_{\text{ext}}) + \alpha_C (1 - \text{open}_c(a)) \cdot \phi(c_{\text{ext}}) + \kappa(a) \cdot \psi(c - \mu_L(a))$$
   where $\phi(e) = \mathbb{I}[e > 0] \cdot w_{\text{step}} + \log(1 + e)$ (strictly `0` at $e=0$!) and $\psi(\delta) = \text{softplus}(|\delta| - 0.5) - \text{softplus}(-0.5) \ge 0$ (strictly `0` at $\delta=0$!).
   - **Zero-shock warm-start:** At step 0, $\alpha_N, \alpha_C$ start at small physical values (`0.35`) when `use_topology_hint=True` (so closed Class I alleles start near-identical to legacy bulge behavior while allowing C-ext/N-ext registers to win when affinity justifies it!), and $\kappa_{\text{scale}}$ starts small (`0.15`) so warm-starting from `v49_parent.pt` has minimal step-0 shock.
2. **Openness-gated PFR sequence conditioning:**
   Inside `pmhc_pfr_mlp`:
   - `pfr_n_gated = open_n(a) * pfr_n` and N-overhang geometry features (`log1p(n_ext)`, `has_n_ext`) multiplied by `open_n(a)`.
   - `pfr_c_gated = open_c(a) * pfr_c` and C-overhang geometry features (`log1p(c_ext)`, `has_c_ext`) multiplied by `open_c(a)`.
   - Thus N-PFR sequence features **only enter pMHC representation when the allele's N-groove is open**, and C-PFR features **only enter when the C-groove is open**.

---

## 4. Controlled Experiment (`W8A1` & `W8A2` on Google Colab L4)

Base anchor: **`W7A_w6c_hitlist2109_v2_mech`** (which just hit **`0.5306` Cls I 1:99 / `0.2546` Cls I 1:999 [109.7% MHCf / 111.3% NMP4.2]**) + newly **99.3%-flanked `quant_apc_v2`**.

| Arm | `unified_groove_geometry` | `groove_geometry_use_topology` | What It Tests |
|---|---|---|---|
| **`W8A1_unified_groove_topo`** | `True` | `True` | Unified registers + openness-gated PFRs + allele-learned `(open_n, open_c, pref_len, bulge_k, beta)` with gentle topology init |
| **`W8A2_unified_groove_seqonly`** | `True` | `False` | **Zero topology / class hint** — tests whether `(open_n, open_c, pref_len, bulge_k)` emerge purely from MHC groove sequence + data! |

### Interpretability & Evaluation Audit (`compute_groove_geometry_audit`)
Logged at every eval checkpoint:
1. Per-allele `(open_n, open_c, pref_core_len, bulge_stiffness, reg_beta)` on canonical closed Class I (`A*02:01`, `B*07:02`), C-extending Class I (`A*11:01`, `B*57:01`, `A*68:01`), and open Class II (`DRB1*01:01`, `DRB1*15:01`, `DPA1/DPB1`, `DQA1/DQB1`).
2. Register mode fractions (`% bulge`, `% C-ext`, `% N-ext`, `% both-ext`) on held-out Class I `10–14mers`, Class I `15–25mers`, and Class II `12–25mers`.
3. Standard held-out Part B `1:99` & `1:999`, Exact `IC50` I/II (especially Class II & long Class I), Clean `HL74`, T-cell, and 9/9 bio-priors.
