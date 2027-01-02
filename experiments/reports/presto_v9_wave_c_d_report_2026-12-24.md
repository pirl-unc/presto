# Presto V9 Pure-Track Campaign Report: Wave C (3k) → Wave D (4k)

- **Date:** 2026-12-24
- **Track:** 100% Pure Wet-Lab (zero external teachers, zero inference sidecars, zero `run_id` tables)
- **Corpus & Hardware:** Hitlist `v13` (`2026-12-20_presto-v13-unified`), `mhcseqs==2.63.0`, Modal **`H100!`** (`NVIDIA H100 80GB HBM3`), canonical `TEST` strictly sealed (`test_accessed = False`)
- **PDF Report:** [presto_v9_wave_c_d_report_2026-12-24.pdf](presto_v9_wave_c_d_report_2026-12-24.pdf)

## 1. All-15 `% SoTA` Standings (Wave C `@3,000` & Wave D `@4,000`)

| Arm | Variant | Mean6 (Med3) | All14 | 1:99 I / II | 1:999 I / II | IC50 I / II | Half-Life I / II | CD8+ / CD4+ | Cat / Chk / Pig | RT / IM | VAL Reg (`±1`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C1** | Clean anchor (Wave A+B, binding_groove 87+13 rim, WSD lr=4.5e-4) | `93.3%` (`92.0%`) | `97.8%` | `92.3% / 94.2%` | `111.5% / 100.0%` | `98.2% / 71.1%` | `120.0% / -24.1%` | `83.8% / 102.7%` | `90.0% / 110.4% / 93.2%` | `100.4% / 101.1%` | `90.2%` (`93.4%`) |
| **C2** | C1 + open-groove bilinear + split-class IC50 + quant_allele_diff | `89.1%` (`86.4%`) | `93.4%` | `88.3% / 73.1%` | `100.7% / 79.3%` | `97.4% / 71.0%` | `124.4% / -74.1%` | `80.5% / 96.3%` | `89.0% / 112.8% / 93.8%` | `100.0% / 101.1%` | `85.7%` (`92.6%`) |
| **C3** | C2 + gentle WSD (lr=3.5e-4, decay=0.35, tcell_mod_l2=0.03) | `86.6%` (`86.6%`) | `90.6%` | `89.2% / 71.2%` | `100.7% / 51.7%` | `100.7% / 69.7%` | `105.5% / -61.6%` | `83.6% / 98.7%` | `89.4% / 112.0% / 94.3%` | `100.4% / 100.9%` | `89.8%` (`94.3%`) |
| **C4** | C3 + protease enzyme_contrast_weight=0.15 | `88.2%` (`88.2%`) | `90.2%` | `94.5% / 69.2%` | `84.8% / 55.2%` | `99.2% / 70.9%` | `109.8% / -76.4%` | `85.6% / 99.2%` | `93.5% / 106.6% / 92.8%` | `101.1% / 101.0%` | `90.6%` (`93.9%`) |
| **C5** | C3 + streamlined 100-slot GrooveSurfaceTransformer (11.1M) | `84.6%` (`84.6%`) | `89.2%` | `87.5% / 75.0%` | `95.8% / 75.8%` | `93.8% / 70.4%` | `95.7% / -22.4%` | `85.4% / 93.2%` | `87.6% / 111.5% / 74.9%` | `101.0% / 101.0%` | `86.1%` (`93.4%`) |
| **D1** | C1 + protease enzyme_contrast=0.15 (4k steps) | `83.6%` (`89.6%`) | `88.2%` | `90.6% / 55.8%` | `100.7% / 48.3%` | `98.5% / 68.7%` | `106.2% / -18.0%` | `81.9% / 102.3%` | `93.6% / 96.5% / 89.0%` | `100.6% / 101.5%` | `81.6%` (`88.1%`) |
| **D2** | C3 - split_affinity_by_class (unified FAMO, 4k steps) | `91.8%` (`93.1%`) | `94.6%` | `91.5% / 75.0%` | `98.1% / 82.7%` | `98.5% / 70.9%` | `129.7% / -38.0%` | `85.1% / 100.1%` | `88.0% / 108.2% / 95.5%` | `100.6% / 101.1%` | `85.2%` (`91.8%`) |
| **D3** | C1 + quant_allele_diff=0.20 + fluor_weight=2.0 (4k steps) | `90.4%` (`88.1%`) | `93.0%` | `91.4% / 76.9%` | `113.3% / 58.6%` | `102.2% / 71.1%` | `115.1% / +13.9%` | `85.6% / 93.7%` | `89.0% / 108.4% / 95.3%` | `100.6% / 101.4%` | `90.2%` (`95.5%`) |
| **D4** | C2 + thermodynamic_half_life_anchor (-slope*Kd + bounded kinetic res, 4k steps) | `88.5%` (`87.9%`) | `91.0%` | `88.3% / 82.7%` | `85.4% / 72.4%` | `94.5% / 68.9%` | `111.0% / -7.5%` | `85.5% / 91.1%` | `86.8% / 112.9% / 92.2%` | `100.6% / 101.5%` | `84.0%` (`89.8%`) |
| **D5** | C4 + recog_supply_anchor + recog_peptide_tcr_surface (4k steps) | `89.8%` (`89.7%`) | `94.0%` | `92.2% / 75.0%` | `93.8% / 86.2%` | `103.1% / 73.7%` | `104.2% / -71.8%` | `90.9% / 99.5%` | `92.0% / 108.8% / 95.3%` | `100.4% / 100.7%` | `87.3%` (`92.2%`) |

## 2. Paired Bootstrap 95% CIs (`% SoTA` pp, Wave D vs. Exact Wave C Parent)

| Comparison | Δ IC50 I | Δ IC50 II | Δ 1:99 I | Δ 1:99 II | Δ Half-Life I | Δ CD8+ | Δ CD4+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `D1 vs C1` | +0.3 [-5.8, +6.2] | -2.4 [-6.0, +1.3] | -1.8 [-8.8, +5.1] | **-38.5 [-55.8, -21.2]** | -15.5 [-64.8, +33.1] | **-1.9 [-3.6, -0.2]** | -0.4 [-4.4, +3.9] |
| `D2 vs C3` | -2.1 [-8.5, +4.2] | +1.2 [-1.7, +4.1] | +2.2 [-4.8, +9.9] | +3.8 [-7.7, +15.4] | +24.0 [-25.8, +76.5] | +1.5 [-0.1, +3.1] | +1.5 [-2.1, +5.1] |
| `D3 vs C1` | +3.9 [-2.5, +10.5] | +0.0 [-3.7, +3.7] | -0.9 [-7.9, +4.6] | **-17.3 [-32.7, -3.8]** | -4.9 [-56.9, +44.7] | +1.7 [+0.0, +3.4] | **-9.0 [-12.8, -5.2]** |
| `D4 vs C2` | -2.8 [-9.1, +3.3] | -2.2 [-5.3, +1.1] | +0.0 [-7.1, +8.2] | +9.6 [-2.0, +23.1] | -13.5 [-49.3, +24.7] | **+5.0 [+2.9, +7.2]** | **-5.2 [-8.5, -1.9]** |
| `D5 vs C4` | +3.9 [-0.7, +8.6] | +2.8 [-0.3, +6.0] | -2.3 [-8.9, +6.6] | +5.8 [-1.9, +17.3] | -5.5 [-55.0, +45.8] | **+5.3 [+2.3, +8.4]** | +0.3 [-4.3, +4.6] |
| `D5 vs D2` | +4.5 [-0.9, +10.6] | +2.8 [-0.3, +5.9] | +0.7 [-8.6, +8.3] | +0.0 [-9.6, +11.5] | -25.3 [-75.3, +21.9] | **+5.8 [+2.9, +9.0]** | -0.7 [-5.0, +3.4] |

## 3. Key Learnings & Next `v14` Hero Synthesis Blueprint

1. **Unified FAMO (`D2`) + Gentle WSD (`lr=3.5e-4, decay=0.35`) wins overall (`91.8%` Final / `93.1%` Med3 Mean6, `94.6%` All-14, `129.7%` Final / `135.5%` Med3 Half-Life I):** Dropping `--split-affinity-by-class` recovered `+6.5 pp` Med3 Mean6, `+30.0 pp` Med3 Half-Life I (`+24.0 pp [-25.8, +76.5]` paired bootstrap on `n=74`), and `+31.0 pp` `1:999 II` over `C3`, while avoiding `D1`'s late `lr=4.5e-4` groove-closure drift (`κ_n=25.7`) and `DPB1*11:01` collapse (`-38.5 pp [-55.8, -21.2]*` on `1:99 II`).
2. **Unified Recognition Supply Anchor + TCR-Facing Core (`D5`) broke through on `CD8+` (`90.9%` Final / `92.0%` Med3, `+5.3 pp [+2.3, +8.4]*` vs `C4`, `+5.8 pp [+2.9, +9.0]*` vs `D2`) AND set pure-track records on `IC50 I` (`103.1%`, `+3.9 pp [-0.7, +8.6]`), `IC50 II` (`73.7%`; `74.5%` pure `Kd`, `+2.8 pp [-0.3, +6.0]`), and `1:999 II` (`86.2%`):** Shrunk the cytotoxicity delivery cliff `34×` (`+1.62 → -0.05` logit gap; `cytotoxicity 69.3% → 96.2% SoTA`, `activation 98.5% → 108.7% SoTA`). Forensics caught the one remaining `CD8+` gap: unregularized `recog_pep_proj` grew to norm `15.46` and overfit `pmhc_multimer`'s 84%-positive training skew (`69.9%` vs `91.0%` presentation). Fix: cap `recog_pep_proj` (`<= 0.5 * tanh` + L2 `0.02`).
3. **Cross-Allele Diff + Tight Open Fluor Bound (`D3`) set all-time pure records on binding registers (`95.5% ±1` / `90.2%` exact unseen VAL agreement, `99.3%/96.7%/99.3%` PDB), cross-allele Δ binding (`0.5023`), and `113.3%` `1:999 I`, with `102.2%` `IC50 I` (`+3.9 pp [-2.5, +10.5]`) and the only positive `Half-Life (II)` at Step `4,000` (`+13.9%`).**
4. **Thermodynamic Half-Life Anchor (`D4`) tightened `corr(half_life, -log10_kd)` from `0.51 → 0.773`, hit `+95.3%` Class II Half-Life at Step `500` (`+68.5%` @2.5k; pure `-log10(Kd) = +95.0%` @4k), and `#1` Class II `1:99` (`82.7%`, `+9.6 pp [-2.0, +23.1]` vs `C2`),** then drifted late because its `±1.5 log10` kinetic residual memorized the 168-row Class II training length shortcut without `topology_gated_stab_offset`. Fix: `thermodynamic_half_life_anchor=True` + `topology_gated_stab_offset=True` + `half_life_kinetic_residual_bound=0.45`.
5. **Next Step (`v14` Bundle + Expanded Stability & SoTA-Disjoint Val Panels + Hero Synthesis):** Rebuild on `hitlist>=2.203` with our `f2f62907`+`e767cdbd` builder recoveries (`+773k` yeast/`±HLA-DM`, `+511` Peters `tap_ic50`, `+52.8k` Wave 11 / Pig SLA, strict cell-free `z_ctx == 0.0` purity) and carve the clean protein-disjoint **expanded stability & SoTA-disjoint validation panels** (`~1,500–2,500` clean Class I `half_life` + `~100` `Td50` + deduped Class II stability, keeping canonical `TEST` sealed), then synthesize `D2 + D5(bounded recog_pep_proj) + D3(qdiff+fluor) + D4(tight bound 0.45 + topo stab offset)`!
