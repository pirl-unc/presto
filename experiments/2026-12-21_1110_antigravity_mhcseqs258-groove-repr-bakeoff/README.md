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

## Results
*(Pending completion; trajectories and per-example validation predictions will be harvested here upon completion.)*
