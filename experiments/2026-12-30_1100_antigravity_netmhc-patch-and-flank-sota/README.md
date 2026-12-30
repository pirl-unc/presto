# NetMHCpan 4.2 (`4.2c` / `4.2e` / `4.2f`) & NetMHCIIpan 4.3 (`4.3b` / `4.3h` / `4.3k`) Patch-Release & Flanking-Context SoTA Benchmark

- **Experiment ID:** `2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota`
- **Date:** 2026-12-30
- **Agent:** Antigravity
- **Hardware Contract:** `3× c2-standard-60` (60 vCPUs, 240 GB RAM each, GCP Spot Linux x86_64, `us-central1-c`/`us-central1-a`, `--max-run-duration=3600s`, `DELETE` on termination; all 3 exited 0 and deleted cleanly — `0` stray VMs). Total compute cost `~$0.30`; zero local Mac compute.
- **Dataset Contract:** Hitlist `v17` (`schema_version = 10`, `test_accessed = False`) + `#289` disjoint peptide-family panel + Codex `676`-row mutually-filtered Class II panel.
- **Artifacts:**
  - [netmhc_patch_flank_sota_results.json](results/netmhc_patch_flank_sota_results.json) (all 12 `no_flanks` + default `X`-pad `-context` runs + pairwise diffs)
  - [netmhc_apad_followup.json](results/netmhc_apad_followup.json) (`A`-pad `-termAcon` equivalent + strictly internal `≥3 aa` zero-padding controls for `4.2f`, `4.3h`, `4.3k`)
  - GCS archive: `gs://pirl-presto/runs/2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota/`

## Key Findings

1. **Without flanks (`no_flanks`), minor patch releases are bit-identical:**
   - `NetMHCpan 4.2c == 4.2e == 4.2f` (`159,914` pairs: `max_abs_diff = 0.0`, `Spearman = 1.0000`).
   - `NetMHCIIpan 4.3b == 4.3h == 4.3k` (`109,798` EL pairs: `max_abs_diff = 1e-6`, `Spearman = 1.0000`; `5,539` BA pairs `4.3h` vs `4.3k`: `max_abs_diff = 1.4e-4`, `Spearman = 1.0000`). Only allele threshold catalog coverage expanded from `4.3b` → `4.3h`/`4.3k` (+15 non-human/rare alleles).
   - **Zero change to zero-flank External SoTA.**
2. **Major `X`-padding terminus shortcut bug uncovered in DTU's `-context` models (`4.3k` & `4.2f`):**
   - Pure DTU FASTA test on poly-alanine non-binder `AAAAAAAAAAAAA` (`DRB1_0101`, `NetMHCIIpan 4.3k -context`): default `X`-padding shoots N-term to `Score_EL = 0.8750` (`0.88% Rank`) and C-term to **`0.9995` (`0.04% Rank`)** (`XXX...XXX = 1.000000`), while **`-termAcon` (`A`-padding)** restores `0.0093 / 0.0094` (`23.1% Rank`). Same artifact in `NetMHCpan 4.2f` (`AAAAAAAAA` C-term `0.0036 → 0.4024` under `X`-pad vs `0.0061` under `-termAcon`).
   - Under `X`-padding (`mhctools.netmhc_pan_base.netmhc_context` default), `MA-I all` (21.7% unmapped positives vs 3.8% terminal decoys) falsely inflated `+11.3 pp` (`0.2208 → 0.3333`), while `MA-II` (631 terminal decoys vs 4 terminal positives) catastrophically crashed `4.3k` (`0.1200 → 0.0600`, `top-0.1% 0.1333 → 0.0000`).
3. **True unconfounded flank effects (`A`-pad `-termAcon` & strictly internal `≥3 aa` zero-padding) — New Flank-Aware Elution SoTA:**
   - **Class I (`NetMHCpan 4.2f`, identical to `4.2e`, differs from `4.2c` on 23.8% of `-context` pairs):**
     - `SA-I 1:99`: `0.3204 → 0.3322` (`A`-pad; internal `0.3255 → 0.3276`). **NOT** new SoTA (still behind zero-flank `BigMHC_EL = 0.3818`, `MHCflurry 2.5 = 0.3649`, Presto `M1a = 0.3610`).
     - `MA-I 1:99`: `0.2208 → 0.2667` (`A`-pad, `AUPRC 0.1290 → 0.1677`; internal `0.2245 → 0.2518`) — **modest new flank-aware SoTA** vs zero-flank `BigMHC_EL` (`0.2458` 1:99 / `0.1567` AUPRC), though `BigMHC_EL` still leads `MA-I top-0.1%` (`0.4583` vs `0.3750`).
   - **Class II (`NetMHCIIpan 4.3k` beats `4.3h` with real `A`-padded / internal flanks!):**
     - `SA-II`: `0.1500 → 0.1833` (`A`-pad, `+3.3 pp` vs no-flank, `+1.25 pp` over `4.3h`; `top-0.1% 0.3750 → 0.5000`; strictly internal `0.1683 → 0.1924`, `AUPRC 0.1109 → 0.1519` beating `4.3h` `0.1464`) — **NEW flank-aware External SoTA!**
     - `MA-II`: `0.1200 → 0.1267` (`A`-pad, `+0.67 pp` over no-flank & `4.3h`; `top-0.1% 0.1333 → 0.3333` [`2.5×`!]; strictly internal `0.1233 → 0.1301`, `top-0.1% 0.1429 → 0.3571`, `AUPRC 0.0428 → 0.0578`) — **NEW flank-aware External SoTA!**
   - **Class II BA & CD4+/CD8+ T-Cell:** `-context` severely **hurts** BA (`Radio 0.6936 → 0.4543` `A`-pad / `0.5714` `X`-pad; `Codex 676 WA 0.3817 → 0.2681`) and `CD4+` T-cell (`Multimer 0.7691 → 0.5231`, `Act 0.6263 → 0.5700`). Keep **no-flank** `4.3k` / `4.2f` for all BA & T-cell panels.

## Summary Tables

### Class I (`NetMHCpan 4.2c / 4.2e / 4.2f`)

| Condition | SA-I 1:99 | SA-I top-0.1% | SA-I AUPRC | MA-I 1:99 (`Score_EL` / `%Rank`) | MA-I top-0.1% | MA-I AUPRC | TC1 SF | TC1 Hu 8–15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.2c/e/f` no-flanks (all) | 0.3204 | 0.3750 | 0.3069 | 0.2208 / 0.2208 | 0.3333 | 0.1290 | 0.6324 | 0.6542 |
| `4.2c` +flanks (`X`-pad, confounded) | 0.3291 | 0.4062 | 0.2971 | 0.3167 / 0.3083 | 0.6250 | 0.2110 | 0.6274 | 0.6363 |
| `4.2e/f` +flanks (`X`-pad, confounded) | 0.3160 | 0.5625 | 0.2930 | 0.3333 / 0.3292 | 0.7083 | 0.2546 | 0.6219 | 0.6182 |
| **`4.2f` +flanks (`A`-pad `-termAcon`, all)** | **0.3322** | **0.4375** | 0.3025 | **0.2667** / 0.2625 | 0.3750 | **0.1677** | 0.6456 | 0.6400 |
| `4.2f` no-flanks (internal `≥3aa` only) | 0.3255 | 0.3750 | 0.3081 | 0.2245 / 0.1928 | 0.3333 | 0.1236 | — | — |
| `4.2f` +flanks (internal `≥3aa` only) | 0.3276 | 0.4375 | 0.2979 | 0.2518 / 0.2452 | 0.3333 | 0.1405 | — | — |
| `BigMHC_EL` (0-flank SoTA) | **0.3818** | 0.4062 | **0.3288** | 0.2458 | **0.4583** | 0.1567 | — | — |
| `MHCflurry 2.5 Pres` (0-flank) | 0.3649 | **0.5625** | 0.3176 | 0.1625 | 0.2917 | 0.1091 | — | — |
| Presto `M1a@1000` (0-flank) | 0.3610 | — | — | 0.1875 | — | — | **0.6898** | 0.4409 |

### Class II (`NetMHCIIpan 4.3b / 4.3h / 4.3k`)

| Condition | SA-II 1:99 | SA-II top-0.1% | SA-II AUPRC | MA-II 1:99 (`Score_EL` / `%Rank`) | MA-II top-0.1% | MA-II AUPRC | BA Radio | BA Fluor | Codex 676 WA | TC2 SF (BA) | TC2 Act | TC2 Mult |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.3b` no-flanks (all; −15 alleles) | 0.1500 | 0.3750 | 0.0964 | 0.1200 / 0.1105 | 0.1333 | 0.0409 | 0.7191† | 0.2677 | 0.3817 | 0.6977 | 0.6405 | 0.7752 |
| `4.3h` no-flanks (all) | 0.1500 | 0.3750 | 0.0964 | 0.1200 / 0.1105 | 0.1333 | 0.0409 | **0.6936** | 0.2677 | **0.3817** | **0.6945** | **0.6263** | **0.7691** |
| `4.3k` no-flanks (all) | 0.1500 | 0.3750 | 0.0964 | 0.1200 / 0.1105 | 0.1333 | 0.0409 | **0.6936** | 0.2678 | **0.3817** | **0.6945** | **0.6263** | **0.7691** |
| `4.3h` +flanks (`X`-pad, all) | 0.1708 | 0.5417 | 0.1271 | 0.1200 / 0.1133 | 0.3333 | 0.0545 | 0.6506 | 0.2523 | 0.3684 | 0.6938 | 0.6340 | 0.7034 |
| `4.3k` +flanks (`X`-pad, **BUG!**) | 0.1542 | 0.2083 | 0.0869 | 0.0600 / 0.0467 | 0.0000 | 0.0218 | 0.5714 | 0.2079 | 0.2681 | 0.6613 | 0.6061 | 0.5275 |
| `4.3h` +flanks (`A`-pad `-termAcon`) | 0.1708 | **0.5417** | **0.1354** | 0.1200 / 0.1133 | **0.3333** | 0.0551 | 0.4340 | 0.3510 | — | 0.6656 | 0.5926 | 0.5419 |
| **`4.3k` +flanks (`A`-pad `-termAcon`)** | **0.1833** | 0.5000 | 0.1321 | **0.1267** / 0.1200 | **0.3333** | **0.0562** | 0.4543 | 0.4125 | — | 0.6714 | 0.5700 | 0.5231 |
| `4.3h/k` no-flanks (internal `≥3aa`) | 0.1683 | 0.3750 | 0.1109 | 0.1233 / 0.1145 | 0.1429 | 0.0428 | — | — | — | — | — | — |
| `4.3h` +flanks (internal `≥3aa`) | **0.1924** | **0.5417** | 0.1464 | 0.1233 / 0.1164 | **0.3571** | 0.0563 | — | — | — | — | — | — |
| **`4.3k` +flanks (internal `≥3aa`)** | **0.1924** | **0.5417** | **0.1519** | **0.1301** / 0.1233 | **0.3571** | **0.0578** | — | — | — | — | — | — |
| Presto `M1a@1000` (0-flank) | 0.1167 | — | — | 0.0800 | — | — | **0.7343** | **0.4290** | **0.4800** | 0.6845 | 0.6594 | 0.7204 |

†`4.3b` failed on 15 rare/non-human alleles lacking threshold files, so its `0.7191` is computed on a smaller subset (`n` lower) than `4.3h`/`4.3k`/`4.3e` (`0.6936`).
