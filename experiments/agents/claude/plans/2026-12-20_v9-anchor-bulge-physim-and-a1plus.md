# Follow-Up Experiment Spec: Anchor-Pinned Bulge + Physical `m/z` IM (V9) & `A1+` (`100%+` Push)

**Date:** 2026-12-20  
**Branch:** `feat/v9-generalizing-v13`  
**Experiment Directory:** `experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/`  
**Hardware:** Dedicated GCP `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, `150 GB pd-ssd`, `us-central1`, zero Modal GPU compute).  
**Corpus:** `2026-12-20_presto-v13-unified` (`hitlist==2.172.0`, canonical `TEST` strictly sealed, `test_accessed = False`).

---

## 1. Empirical Evidence Driving This Follow-Up (from Wave-1 & Wave-2 Bakeoff)

1. **Track 1 (`A1_v4_adapted_v13`) already reached `97.4%` Matched-6 at Step 2,500** (`96.6%` at Step 3,000, `+3.6 pp` over `V4.9 B2`'s `93.8%`, zero thymic sidecar, zero runtime provenance enrichment, `9/9` bio-priors):
   - Already exceeds 4 published single-task tools simultaneously: `NetMHCpan_4.2_EL` (`100.9%`), `NetMHCpan_4.2_BA` (`106.7%`), `MHCflurry_2.5_BA` (`103.8%`), `NetMHCstabpan_1.0` (`118.4%`).
   - **Root-caused remaining gaps in `A1`:**
     - **T-cell track-bias bleed (`-4.2 pp` on CD8+):** Per-family breakdown shows `A1`'s biological `recog_auroc` is already `0.6807` (`I__act`), `0.6217` (`I__multimer`), `0.6296` (`I__soluble`), while `track_auroc` drops by `-1.8` to `-7.0` AUROC points (`0.6103 / 0.5952 / 0.6116`) because `tcell_track_bias_l2_weight = 0.02` is too weak once runtime provenance enrichment is stripped. `II__activation_or_proliferation` also inverts (`0.400`).
     - **`IC50 Cls II` (`80.5%`, `0.626` vs `NetMHCIIpan_4.3_BA` `0.7779`) & `1:99 I/II` (`93.8% / 94.2%`):** `A1` ran with `k_hard = 0` (no hard-decoy mining), uniform 24-stratum weights that under-sample the `63k` quantitative Class II binding rows relative to `5M` MS rows, and no `allele_swap_training`.

2. **Track 2 (`A4` `sliding_softpocket` vs `A2` `dense_scan` from scratch, zero IMGT, zero sidecars):**
   - At exact Step 1,000, `A4` (`11.34M`) **beat `A2` (`14.20M`) by `+2.7 pp`** (`77.7%` vs `75.0%`), winning `HL74` (`111.1%` vs `80.0%`), `IC50 II` (`54.1%` vs `51.1%`), Class II AlleleSwap (`asII = 0.644` vs `1.047`), causality (`8/10` vs `7/10`), and unseen-study RT (`99.6–99.9%` of AlphaPeptDeep with zero `run_id`).
   - Meanwhile `A2` surged at Step 1,250 to `95.0%` `1:99 Cls I` and `96.4%` `IC50 Cls I` (`79.5%` Matched-6), exposing **two concrete architectural/sampling root causes** holding `A4` back:
     - **Root Cause A (Blurred Non-9-mer Class I Anchors in `_SlidingRegisterBindingHead`):** `models/presto_v8.py` linearly resampled any core length `clen != 9` (`8, 10..14`-mer Class I peptides) using `sigma = clamp((clen-1)/8, 0.45, 1.25)`, smearing the primary `P1/P2` and `PΩ` anchors across 3–4 residues! Class II (`clen == 9`) used `sigma = 0.25` (crisp 1-to-1).
     - **Root Cause B (Starved & Under-Conditioned Physical `1/K0` Ion Mobility Head):** `scripts/runplz_presto_v6.py` sampled only `2 runs × 12 rows = 24 rows` total across 42 RT+IM runs (~`0.3%` IM rows per batch!), and `models/presto_v8.py` passed `precursor_charge` only through an additive `±1.5 tanh` residual without physical Mason–Schamp `M, m/z, M^(2/3)/z` scaling or charge-conditioned FiLM on `z_ms`.

---

## 2. Clean Engineering Fixes (Backward-Compatible, Zero Generalization Killers)

1. **Anchor-Pinned Bulge Register Mapping (`PrestoV8Config.anchor_pinned_bulge: bool = False`):**
   - Purely sequence-length/geometry-driven inside `_SlidingRegisterBindingHead` (**zero `mhc_class` branch**, exact `<1e-6` sequence-only class invariance preserved!):
     - `clen == 9`: exact identity `[0..8]`, `sigma = 0.25`.
     - `clen >= 10` (bulged Class I `10–15`mers): exact `sigma = 0.25` pinning of N-terminal `P1–P4` (`[0, 1, 2, 3]`) and C-terminal `P7–P9/PΩ` (`[L-3, L-2, L-1]`); only middle bulge apex slots `P5–P6` smoothly pool `[4 .. L-4]` with restricted support so bulge residues never bleed into anchors.
     - `clen == 8` (short Class I `8`-mers): exact `sigma = 0.25` pinning of `P1–P4` (`[0, 1, 2, 3]`) and `P6–P9` (`[4, 5, 6, 7]`), with slot `P5` smoothly bridging `(3, 4)`.
     - Adds a 2-dim bulge-length feature `[relu(clen-9)/6, relu(9-clen)/4]` to `cand_fuse`.
2. **Physical Mason–Schamp `m/z` + Charge-FiLM Ion Mobility Head (`PrestoV8Config.physical_mz_im: bool = False`) + Guaranteed Balanced Wave-11 RT/IM Sampling (`balanced_wave11_phys: bool = False`):**
   - Computes exact analytical monoisotopic neutral peptide mass `M` from the amino acid sequence (`H2O + sum(AA_MONO_MASS)`), plus Mason–Schamp scaling features `phi_im = [M/1500, log(M/1000), (M/1000)^(2/3), L/15, has_z, z/3, 1/z, (M/1000)^(2/3)/z]` (charge slots exact `0.0` when `z` is unknown, trained with `charge_dropout_p=0.25`).
   - Dedicated lightweight `im_phys_head` operating strictly on `(z_ms, phi_im, e_ms_mod)` (zero `run_id`, zero MHC leak!): linear Mason–Schamp physical baseline + charge-FiLM-modulated residual MLP on `z_ms` + bounded `e_ms_mod` (`±0.25`).
   - Guaranteed `32 RT` rows (2 runs × 16) + `32 IM` rows (2 runs × 16) sampled every step (`<1.7%` of batch), plus sharper `beta=0.02` Smooth-L1 weight `15.0` on `1/K0`.

---

## 3. Controlled 4-Arm Follow-Up Matrix (Full-Model Trains, GCP A100-40GB)

| Arm | Track | Parent / Init | Exact Controlled Delta | Params / Steps / Batch | Primary Hypothesis / Success Criteria |
|---|---|---|---|---|---|
| **`A5_v9_anchor_bulge_softpocket_physIM`** | Track 2 (V9 clean) | From scratch (zero IMGT, zero sidecars) | Exact `A4` (`sliding_softpocket` + dual-proc) + `anchor_pinned_bulge=True` + `physical_mz_im=True` + `balanced_wave11_phys=True` | `~11.4M`, `3,000 × 512`, `lr=4.5e-4` | Closes `A4` vs `A2` Class I gap (`1:99 I` & `IC50 I`) at Step 1,000–3,000 while keeping `A4`'s `HL74 >100%`, `asII`, and `8/10` causality; lifts zero-`run_id` IM from `75–84%` → **`96–101%+`** of AlphaPeptDeep (`RMSE < 0.03`). |
| **`A6_v9_anchor_bulge_L18M_physIM`** | Track 2 (V9 scaled) | From scratch (zero IMGT, zero sidecars) | Exact `A5` scaled up to `d_model=320, n_layers=5, n_heads=8, d_ff=1280` (`~18M` params) + `3,500` steps | `~18.0M`, `3,500 × 512`, `lr=3.5e-4` | Tests whether capacity + compute on the clean zero-IMGT causal V9 architecture pushes from-scratch performance into the **`90–95%+`** Matched-6 regime alongside `100%` RT/IM. |
| **`B1_a1plus_trackreg_cls2_khard`** | Track 1 (`A1+`) | Warm-start from `A1` converged Step 3,500 `last.pt` | `tcell_track_bias_l2_weight: 0.02 → 0.50`, `2.5×` Class II quant binding stratum boost (`ic50/kd/ec50:II`), gentle hard decoys (`k_hard=2, hard_pool_size=64, k_uniform=8, k_same=2`), `lr=5e-5` cosine | `12.18M`, `2,000 × 192` | Recovers `CD8+` (`90.5% → 93–95%`), boosts `IC50 Cls II` (`80.5% → 83–86%+`) and `1:99 I/II` (`94% → 96%+`), pushing **`Matched-6 ≥ 99–100%+`** with `9/9` bio-priors and zero sidecars. |
| **`B2_a1plus_trackreg_cls2_khard_alleleswap`** | Track 1 (`A1+`) | Warm-start from `A1` converged Step 3,500 `last.pt` | Exact 1-factor ablation on top of `B1`: adds native `allele_swap_training` (`weight=0.12, anchors_per_class=12, negatives_per_anchor=16, temperature=0.5`) | `12.18M`, `2,000 × 192` | Tests whether cross-allele contrastive pocket supervision further breaks `A1`'s Class II binding ceiling (`IC50 Cls II` + `1:99 Cls II`). |

---

## 4. Verification & Closeout Criteria

- Focused unit tests in `tests/test_presto_v8.py` verifying:
  - `anchor_pinned_bulge=True` pins P1–P4 and PΩ-2..PΩ with crisp weights on 8/10/11-mers, runs cleanly under `bf16` autocast, and maintains `<1e-6` pure sequence-only class invariance.
  - `physical_mz_im=True` computes analytical mass + Mason–Schamp scaling, responds smoothly to `precursor_charge`, degrades cleanly when `charge=None`, and runs cleanly under `bf16` autocast.
- Clean `./lint.sh` / scoped `ruff check`, `ruff format --check`, and `ty check --error-on-warning`.
- Full held-out validation (`test_accessed = False`) + per-example validation prediction dumps (`.npz`) + canonical `experiments/experiment_log.md` closeout + zero leftover GCP VMs.
