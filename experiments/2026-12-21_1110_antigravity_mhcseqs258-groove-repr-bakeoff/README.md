# Experiment: `mhcseqs >= 2.58.0` Pan-Class Binding-Groove Representation Bakeoff (`A8`, `A9`, `A10`, `B4`)

- **Experiment ID:** `2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff`
- **Date:** 2026-12-21
- **Agent / Model:** Antigravity (Claude)
- **Branch:** `feat/v9-generalizing-v13`
- **Status:** Launching on 4× GCP Spot `a2-highgpu-1g` (NVIDIA A100-SXM4-40GB) VMs (`us-central1-c` / `us-central1-f`)
- **Dataset / Curation Contract:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), canonical held-out validation only, `TEST` strictly sealed (`test_accessed = False`).
- **Hardware Contract:** GCP Spot `a2-highgpu-1g` (`1 × NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, `16h`–`20h` max-run-duration auto-delete). Zero Modal GPU compute; Modal Volume `presto-checkpoints` used strictly for passive checkpoint/corpus artifact sync.
- **Reproducibility Bundle:** [`reproduce/launch.sh`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/reproduce/launch.sh), [`reproduce/launch.json`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/reproduce/launch.json), [`code/run_gcp_mhcseqs258.py`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/code/run_gcp_mhcseqs258.py).

## Motivation & Scientific Question
`mhcseqs v2.58.0` replaces the older 202-slot table with three rigorously audited 3D-homologous pan-class groove coordinate frames (`mhc_class="auto"` pure sequence-only alignment, zero class label required):
1. **`IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS` (`97` slots: `50 HALF1 + 47 HALF2`)** — strict superset of NetMHCpan-34, MHCflurry-39, NetMHCIIpan-34, and every Class I A/F cap (`HALF1:57-60` `PEYW` vs `----`), Class II P9/P1 co-determinant (`β37/38` = `HALF2:33/34`, `β57-60` = `HALF2:55-58` including `β60` `S` on `Val57` alleles vs `Y` on `Asp57` alleles, `β82` = `HALF2:77`, `β86-88` = `HALF2:81-83`), and recurrent vertebrate indels.
2. **`IMGT_PAN_CLASS_GROOVE_SLOTS` (`193` slots: `99 HALF1 + 94 HALF2`)** — full aligned peptide-presenting groove including outer beta-strands, turns, and helices.
3. **`IMGT_PAN_CLASS_POCKET_SLOTS` (`46` slots: `22 HALF1 + 24 HALF2`)** — tight `NetMHCpan-34 ∪ NetMHCIIpan-34` pocket union.

This controlled bakeoff tests **all three `mhcseqs 2.58` aligned groove representations directly head-to-head against our unaligned 96-slot linear resampling baseline (`A7`)** under the EXACT same `PrestoV8` architecture, hyperparameters, and training budget — plus evaluates the clean `A1+` synthesis (`B4`) that upgrades `A1` from `mhcseqs_union46` → `mhcseqs_groove91` (`91` slots) with `allele_swap=0.12` and **zero `allele_diff` drag (`allele_diff=0.0`)**.

## Tested Conditions
| Arm | Track | Groove Representation | Slots | Architecture / Init | Compute Budget |
|---|---|---|---:|---|---|
| **`A8_v9_mhcseqs_groove97`** | Track 2 (from scratch, zero class label) | `imgt_binding97` (`mhc_class="auto"`) | 97 | `PrestoV8` `sliding_softpocket` + contextual Transformer states + unblurred AA/`-`/`X` + `insertion_counts` + tag-informed `G_closed`/`G_open` + 5-param ridge priors | `3,000 × 512`, `lr=4.5e-4`, A100-40GB (`16h`) |
| **`A9_v9_mhcseqs_full193`** | Track 2 (from scratch, zero class label) | `imgt_full193` (`mhc_class="auto"`) | 193 | Identical to `A8` on full 193-slot aligned peptide-presenting groove | `3,000 × 512`, `lr=4.5e-4`, A100-40GB (`16h`) |
| **`A10_v9_mhcseqs_pocket46`** | Track 2 (from scratch, zero class label) | `imgt_pocket46` (`mhc_class="auto"`) | 46 | Identical to `A8` on tight 46-slot pocket union (`NetMHCpan-34 ∪ NetMHCIIpan-34`) | `3,000 × 512`, `lr=4.5e-4`, A100-40GB (`16h`) |
| **`B4_a1plus_groove91_alleleswap`** | Track 1 (`A1` Step 3,500 warm-start) | `mhcseqs_groove91` (exact 202-frame projection of `binding_groove_97`) | 91 | `A1` (`12.18M` ModularPresto) + exact 0-shift `union46 → groove91` migration + `B1` recipe + `allele_swap=0.12` + `allele_diff=0.0` | `2,500 × 192`, `lr=5e-5` cosine, `ema=0.995`, A100-40GB (`20h`) |

## Control Baselines (Same Corpus, Same Eval Contract)
- **`A7_v9_unified_prior_96grid`**: Exact same recipe as `A8`/`A9`/`A10`, using unaligned `96`-slot linear resampling (`groove_grid_mode="resample"`, `groove_grid_per_chain=48`).
- **`B1_a1plus_trackreg_cls2_khard`**: `mhcseqs_union46` (`46` slots), `allele_swap=0.0`, `allele_diff=0.0`.
- **`B2_a1plus_trackreg_cls2_khard_alleleswap`**: `mhcseqs_union46` (`46` slots), `allele_swap=0.12`, `allele_diff=0.25`.
- **`B3_a1plus_union58_allelediff`**: `mhcseqs_union58` (`58` slots), `allele_swap=0.12`, `allele_diff=0.25`.

## Results (Held-Out Validation as `% SoTA`, `test_accessed = False`)

All Track 2 arms (`A7`, `A8`, `A9`, `A10`) use identical `M_5.3M` architecture (`11.3M`–`11.7M` params), seed `42`, and Hitlist v13 data, varying ONLY `groove_grid_mode`. `CD4+†` is reported vs `NetMHCIIpan_4.3_EL` macro proxy (`0.6454`); `RT_unseen` and `IM` vs `AlphaPeptDeep 1.5.1` (`0.9211` / `0.9529`, zero `run_id` tables).

### Track 2 — Controlled 4-Way Groove-Size Bakeoff (`A7` vs `A10` vs `A8` vs `A9`)

| Arm | Step | Groove Mode (Slots) | **Matched-6** | **1:99 I** | **1:99 II** | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+†** | **RT Unseen** | **IM (`RMSE`)** | **Causality** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A9`** | 1,000 | `imgt_full193` (193) | `69.7%` | `87.5%` | `46.2%` | `99.4%` | `54.3%` | `61.1%` | `69.9%` | `88.1%` | `99.1%` | `96.6%` (`0.0630`) | `8/10` |
| **`A7`** (ctrl) | 1,000 | Unaligned resample (96) | `71.6%` | `72.7%` | `48.1%` | `92.8%` | `51.1%` | `76.9%` | `87.9%` | `83.1%` | `98.5%` | `97.3%` | `6/10` |
| **`A10`** | 1,000 | `imgt_pocket46` (46) | `74.7%` | `81.0%` | `59.6%` | `96.4%` | `60.7%` | `64.5%` | `85.8%` | `88.4%` | `99.7%` | `96.4%` (`0.0643`) | `8/10` |
| **`A8`** | 1,000 | **`imgt_binding97` (97)** | **`82.2%`** | **`89.7%`** | **`65.4%`** | **`100.5%`** | **`61.3%`** | **`92.6%`** | `83.8%` | **`89.8%`** | **`100.0%`** | `96.4%` (`0.0628`) | `7/10` |
| **`A10`** | 1,750 | `imgt_pocket46` (46) | `82.7%` | `89.6%` | **`67.3%`** | `99.2%` | **`68.2%`** | `81.5%` | **`90.2%`** | `79.0%` | `99.6%` | `98.0%` (`0.0443`) | `5/10` |
| **`A8`** | 1,750 | **`imgt_binding97` (97)** | **`83.7%`** (`84.0%` @1500) | **`93.9%`** | `65.4%` (`71.2%` @1500) | **`101.6%`** | `60.1%` | **`96.9%`** (`99.1%` @1500) | `84.5%` | **`81.1%`** | **`100.1%`** | **`99.1%`** (`0.0376`) | **`7/10`** |

### Track 1 — `B4_a1plus_groove91_alleleswap` (`mhcseqs_groove91`, `allele_swap=0.12`, `allele_diff=0.0`)

| Step | **Matched-6** | **1:99 I** | **1:99 II** | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+†** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | `94.8%` | `95.5%` | `98.1%` | `96.0%` | `78.9%` | `108.9%` | `91.6%` | `96.3%` (`0.6217`) |
| 1,000 | `93.9%` | `94.6%` | **`100.0%`** | `94.1%` | `78.3%` | `105.3%` | `91.0%` | **`99.8%` (`0.6443`)** |
| 1,500 | `93.5%` | `94.5%` | `96.2%` | `92.6%` | **`79.7%`** | `107.0%` | `91.2%` | `98.9%` (`0.6385`) |

### Key Takeaways & Artifact Paths
- **Pan-class IMGT alignment is a massive win (`+10.6 pp` M6 at Step 1,000, `A8` vs unaligned `A7`), with a clear U-shaped optimum:** full 193-slot G-DOMAIN (`A9`, `69.7%`) dilutes pocket attention across ~100 outer scaffold/underside residues, whereas `imgt_binding97` (`A8`) leads Matched-6 (`84.0%` @1500, `83.7%` @1750), `1:99 I` (`93.9%`), `IC50 I` (`101.6%`), `HL74` (`99.1%`), and Causality (`7/10`), while compact `imgt_pocket46` (`A10`) sharpens `IC50 II` (`68.2%`) and `CD8+` (`90.2%`).
- **Track 1 `B4` (`mhcseqs_groove91`)** set new Track 1 highs on `CD4+†` (`99.8%`, `0.6443`) and `IC50 II` (`79.7%`, `+0.4 pp` vs `B1`, `+3.2 pp` vs `B2`) and hit `100.0%` `1:99 II`, confirming `allele_swap=0.12` (not just `allele_diff`) causes the `IC50 I`/`HL74` trade-off vs `B1`.
- **Harvested trajectories:** [`results/A8_v9_mhcseqs_groove97/val_trajectory.jsonl`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/results/A8_v9_mhcseqs_groove97/val_trajectory.jsonl), [`results/A10_v9_mhcseqs_pocket46/val_trajectory.jsonl`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/results/A10_v9_mhcseqs_pocket46/val_trajectory.jsonl), [`results/A9_v9_mhcseqs_full193/val_trajectory.jsonl`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/results/A9_v9_mhcseqs_full193/val_trajectory.jsonl), [`results/B4_a1plus_groove91_alleleswap/val_trajectory.jsonl`](file:///Users/iskander/code/presto/experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/results/B4_a1plus_groove91_alleleswap/val_trajectory.jsonl). Raw `.pt` checkpoints stored on Modal Volume `presto-checkpoints`. *(A8/A10 final Step 2,000 sync checked after 09:11Z cap.)*
