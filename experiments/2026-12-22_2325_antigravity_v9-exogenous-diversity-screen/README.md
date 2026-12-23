# 2026-12-22_2325 — Presto V9 Tier-1 Fast Screen: Calibration-Safe Exogenous-Only Diversity Sampling (`D1`–`D3`)

## Forensics Motivation
Per-example `.npz` forensics on `F0`–`F6` + exact Hitlist `v13` shard audits proved why `F6_diverse_muon` (`89.0%` M6, `117.6%` `HL74`, `91.0%` `CD8+`) lost `-4.9 pp` on `IC50 II` (`63.1%` vs `F5 68.0%`) and `-6.6 / -8.0 pp` on `1:99 / 1:999 I` (`89.8% / 106.7%` vs `F5 96.4% / 114.7%`):
1. Legacy `build_binding_diversity_samplers` stratified `aff_quant` by `(mhc_key, endpoint, detector, is_exact)` and `aff_qual` by `(mhc_key, detector, is_pos)`, breaking per-allele conditional prevalence (`aff_quant_ii` exact rate `87.1% -> 71.9%`, `2.2×` censored `>50,000 nM` non-binders; fluorescence `19.8% -> 32.4%`, injecting `+0.71` to `+0.95 log10(nM)` bias and collapsing `fluor_rho` `0.840 -> 0.403`; `aff_qual_ii` pos rate `4.8×` inflated `6.6% -> 31.5%`).
2. Legacy `build_elut_i_diversity_samplers` stratified `elut_i` by `(mhc_key, len_bin)`, crushing 9-mer prevalence `-15.6` to `-17.9 pp` (`56.6% -> 38.5–40.9%`).

Switching to `primary_stratify_mode="exogenous"` (`exogenous_only=True`) buckets strictly on `(mhc_key, endpoint)` for `aff_quant` and `mhc_key` for `aff_qual` and `elut_i`, cutting `aff_quant_ii` `Δexact` `14×` (`-15.2pp -> -1.1pp`), `Δfluor` `4×` (`+12.5pp -> +3.2pp`), and eliminating `elut_i` 9-mer distortion (`56.7%`, `Δ=+0.1pp`) at `power=0.70`.

## Tested Arms (Strict Single-Factor Matrix)
| Arm | Frozen Anchor | Single Factor Changed | Hardware |
|---|---|---|---|
| `D1_exo_div_p070` | `F5_muon_opt` | `+ exogenous diversity (power=0.70)` | GCP Spot `a2-highgpu-1g` (`us-central1-c`) |
| `D2_exo_div_p050` | `D1` / `F6` | `power=0.50` (exogenous vs `F6` legacy!) | GCP Spot `a2-highgpu-1g` (`us-central1-c`) |
| `D3_exo_p070_cleanfluor` | `D1_exo_div_p070` | `+ topology_gated_aff_offset=True` (`F3`) | GCP Spot `a2-highgpu-1g` (`us-central1-c`) |

## Dataset & Embargo Contract
- **Corpus:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`)
- **MHC Alignment:** `mhcseqs==2.63.0` (`imgt_surface100`)
- **Test Embargo:** `test_accessed = False` (sealed canonical `TEST`)
- **Generalization:** Standalone generalizing model; zero `run_id` tables, zero inference sidecars, zero runtime provenance enrichment.
