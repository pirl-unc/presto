# 2026-12-22 Spec — Exogenous-Only Primary Diversity Sampling Screen (`D1`, `D2`, `D3`)

## Problem Statement (Verified by `F0`–`F6` Forensics + Hitlist v13 Bucket Audit)
Our `2×2` screen (`F0`/`F4`/`F5`/`F6`) proved two headline findings:
1. **`CompositeMuonAdamW + WSD` (`F5_muon_opt`)** is a massive optimization step-change (`M6 = 85.4%`, `1:99 I = 96.4%`, **`1:999 I = 114.7%`**, `1:999 II = 75.8%`, `IC50 II = 68.0%` / pure `q0_kd = 69.9%`, `RTu = 100.8%`, `IM = 100.9%`).
2. **Diversity × Muon synergy (`F6_diverse_muon`)** added `+4.2 pp` super-additive `M6` (`89.0%`, `HL74 = 117.6%`, `CD8+ = 91.0%`, `1:99 II = 73.1%`), **but paid an avoidable tax on `IC50 II` (`63.1%` vs `F5 68.0%`) and `1:99 / 1:999 I` (`89.8% / 106.7%` vs `F5 96.4% / 114.7%`)**.

Per-example `.npz` forensics + exact Hitlist v13 bucket audits pinpointed the **exact mathematical cause** in `data/arrow_pool.py`:
- `build_binding_diversity_samplers` bucketed `aff_quant` by `(mhc_key, endpoint, detector, is_exact)` and `aff_qual` by `(mhc_key, detector, is_pos)` at `power=0.50` — stratifying **inside** conditional target/censoring/detector distributions:
  - On `aff_quant_ii`, exact fraction dropped `87.1% -> 71.9%` (`-15.2 pp`, `2.2×` censored `>50,000 nM` non-binders) and fluorescence jumped `19.8% -> 32.4%` (`+12.5 pp`), injecting `+0.71` (`F6`) to `+0.95` (`F4`) `log10(nM)` bias and crashing `fluor_rho` (`0.840 -> 0.403`).
  - On `aff_qual_ii`, positive prevalence inflated `4.8×` (`6.6% -> 31.5%`).
- `build_elut_i_diversity_samplers` bucketed `elut_i` by `(mhc_key, len_bin)` at `power=0.50`, crushing 9-mer prevalence `-15.6 to -17.9 pp` (`56.6% -> 38.5–40.9%`), directly costing `-6.6 to -8.0 pp` on `1:99 / 1:999 I`.

## Fix (`exogenous_only=True`, New Principled Default)
Stratify **strictly on exogenous conditioning groups** (`(mhc_key, endpoint)` for `aff_quant`, `mhc_key` for `aff_qual` and `elut_i` mono/multi, `mhc_key` inside existing `elut_ii` mono/short curriculum), preserving exact conditional `P(value, qualifier, detector | mhc, endpoint)`, `P(binder | mhc)`, and `P(len | mhc)`:
- At `EXO p=0.70` on Hitlist v13: `aff_quant_ii` `Δexact = -1.1 pp` (`14×` cleaner), `Δfluor = +3.2 pp` (`4×` cleaner); `elut_i` multi 9-mer `56.7%` (`Δ = +0.1 pp` vs `-15.6 pp`); top-5 mega-allele concentration still reduced (`26.1% -> 19.6%` quant II, `24.5% -> 17.2%` elut I multi).
- Keep `primary_stratify_mode="legacy"` (`exogenous_only=False`) for exact reproducibility of `F4`/`F6`.

## 3-Arm Strict Single-Factor Tier-1 Fast Screen (`M11M`, `1,500` steps × `bs=512`, `seed=42`, `~$6`/arm)
All arms use `CompositeMuonAdamW + WSD`, `imgt_surface100`, `mhcseqs==2.63.0`, Hitlist `v13`, `test_accessed=False`, zero sidecars, GCP Spot `a2-highgpu-1g` (`us-central1-c`):

| Arm | Anchor | Single Factor Tested | Scientific Question |
|---|---|---|---|
| `D1_exo_div_p070` | `F5_muon_opt` | `+ exogenous diversity (p=0.70)` | Does exogenous `p=0.70` combine `F6`'s `HL74/CD8+` with `F5`'s `114.7% 1:999 I` & `68–70% IC50 II` (`>=90% M6`)? |
| `D2_exo_div_p050` | `D1` / `F6` | `power=0.50` (exogenous vs `F6` legacy!) | Exact matched-`p=0.50` test of exogenous vs legacy (`D2 vs F6`) + full `p ∈ {0.50, 0.70, 1.00}` Pareto curve (`D2 / D1 / F5`)! |
| `D3_exo_p070_cleanfluor` | `D1_exo_div_p070` | `+ topology_gated_aff_offset=True` (`F3`) | Eliminates the remaining `-1.9 pp` Class II fluorescence offset tax (`F5` pure `q0=69.9%` vs `prim=68.0%`) on top of `D1`? |

## Promotion Gate (Path Forward to Tier-2 `Detailed`)
Pick the winning `(mode, power, cleanfluor)` configuration by paired-bootstrap 95% CIs across `M6`, `1:99/1:999 I & II`, `IC50 I & II` (including fluorescence bias & cross-allele `Δ-ρ`), `HL74`, `CD8+`, `CD4+†`, `XSp`, and `RT/IM`, then lock it in alongside proven winners from `F1_core72` and `F7/F7m_boltzmann_kd` for Tier-2 `Detailed` (`L18M`, `3,500` steps).
