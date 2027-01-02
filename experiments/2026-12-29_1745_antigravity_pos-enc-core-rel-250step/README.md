# Positional Encoding & Core-Relative Coordinates — 250-Step Single-Factor Ablations & 12-Checkpoint Mutually-Disjoint Head-to-Head (2026-12-29)

- **Experiment ID:** `2026-12-29_1745_antigravity_pos-enc-core-rel-250step`
- **Date:** 2026-12-29
- **Agent / Model:** Antigravity
- **Code Commit:** `39eea4dc01d6c0b1468fc893d7a60d0302aa9177` (dirty workspace; frozen package SHA-256 `05eab906adfd8361a9b729cf7562705b8465a267094f58f0157d5e630b9829e6`)
- **Consolidated GCS Artifacts:** `gs://pirl-presto/runs/2026-12-29_1745_antigravity_pos-enc-core-rel-250step/` *(migrated from temporary bucket; `gs://pirl-presto` is now the sole Presto bucket; all 5 VMs terminated & deleted)*
- **Requested / Observed Hardware:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1`, `79.18 GiB` observed, `2h` hard auto-delete cap, BF16, `torch.compile`, `--disable-cudnn-sdpa`).
- **Dataset & Curation Contract:** Rebuilt native Hitlist `v16` (`SCHEMA_VERSION = 8`, `inputs_tar_sha256 = 856b7239...`, `infer_panel_censoring=True` on training `pmhc_assays`, `expanded_stability_val.parquet` `1,614` rows, `#289` peptide-family disjoint Class II panel `1,359` rows / `207` families, Large-N SA/MA elution filtered to canonical `8–14` aa Class I & `9–30` aa Class II). Canonical `TEST` and blind UNC NUT remained strictly sealed (`test_accessed = False`, intentionally withheld during architecture selection).
- **Training Contract:** No pretrained checkpoint (`init_structural_priors=True`). `250` steps × `bs=4096` (`~502k` typed primary elution positives), `warmup=50`, `eval_every=250`, `lr=8.0e-4` (WSD decay `0.30`), `CompositeMuonAdamW` (`bilinear_lr_mult=2.5`), `G1` (`v8_sliding_softpocket_fixed__add_proj`, `M_5.3M` preset, `14.2M–15.7M` params), `50:1` async Shared-Bank (`42` fresh + `8` zero-pass hard replay, `500` disjoint proteome sets) + `6` uniform/`2` same-protein/`2` mined OTF controls, `presentation_binding_model=langmuir_occupancy`, `--separate-nk-head`, `MSAssayLayer`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `separate_lab_digestion=True`, `seed=42`.
- **Losses & Output Mapping:** FAMO-balanced multi-task losses (`core_align=0.10`, `nested_consistency=0.15`, `quant_allele_diff=0.20`, `allele_swap=0.08`, `enzyme_contrast=0.10`, `tcr_infonce=0.15`, `fast_peptide_ms=0.35`, `ms_physics_direct=0.25`, `binder_reg_entropy=0.02`, `aff_offset_l2=0.02`, `pres_residual_l2=0.02`, `tcell_mod_l2=0.03`). Assay-conditioned affinity/stability readouts supervise exact + censored (`<`/`<=`/`>`/`>=` + inferred panel limits) measurements; `MS_Obs` supervises MS elution detection; biological `Pres` is evaluated on all elution panels; `nk_pep_attn` supervises NKG2A/NKG2C recognition.
- **Reports & Artifacts:**
  - 5-Page Visual PDF Report: [`experiments/reports/presto_v16_disjoint_head2head_2026-12-29.pdf`](../reports/presto_v16_disjoint_head2head_2026-12-29.pdf)
  - Pinned External SoTA Registry (`0%` overlap, `n > 100`): [`experiments/reports/verified_external_sota_v16_disjoint_2026-12-29.json`](../reports/verified_external_sota_v16_disjoint_2026-12-29.json)
  - 12-Checkpoint Disjoint Evaluation JSON: [`results/v16_disjoint_11ckpt_eval.json`](results/v16_disjoint_11ckpt_eval.json) *(strict EMA, `missing=0, unexpected=0` across all 12 checkpoints; per-example prediction arrays archived locally in `artifacts/cache/v16_disjoint_external_sota_preds/` for external SoTA and recomputable deterministically from the EMA checkpoints archived in `gs://pirl-presto/runs/`)*

## Tested Single-Factor Conditions (`250` Steps, `~1.02M` Primary Draws)

| Arm | Params | Single Factor Changed vs. `P0` | Steady `s/step` | Peak VRAM | Wall Time |
|---|---:|---|---:|---:|---:|
| `P0` | `14.22M` | Anchor (`L0` exact recipe at 250 steps) | `12.10 s` | `70.2 GB` | `64.8 min` |
| `P1` | `15.67M` | `--sequence-pos-encoding rope` (shift-equivariant 1D RoPE in `SequenceEncoder`; `DualTerminusEncoder` ONLY on closed Class I & `ms_backbone`, exact `0.0` on open Class II) | `13.11 s` | `68.5 GB` | `64.9 min` |
| `P2` | `14.75M` | `--core-relative-pfr-pos` (explicit `P-1, P-2, P-3+, P10, P11, P12+` flank slots in `PFRGrooveRimAttention`) | `12.70 s` | `46.8 GB` | `66.1 min` |
| `P3` | `14.31M` | `--register-preserving-presentation` (top-4 per-register core-relative vectors + per-register affinity into Stage 3 grand-canonical Langmuir/Hill & HLA-DM before pooling) | `12.79 s` | `67.5 GB` | `63.6 min` |
| `P4` | `14.62M` | `--core-relative-recognition` (posterior-expected 20-slot + 5-continuous core-relative coordinates on detached peptide states feeding `nk_pep_attn` and `tcr_pep_attn`) | `11.86 s` | `72.8 GB` | `62.7 min` |

## 14-Panel Strictly Mutually-Disjoint Head-to-Head (`% of External SoTA`, `n > 100`, `0%` Overlap)

Every headline panel enforces **both** `n > 100` (positives or rows) and verified `0%` overlap with external SoTA training archives, evaluated separately by assay/detector/family (`test_accessed = False`).

### Group A — Early Screen (`~1.02M` Primary Draws, `0.17` Elution Epoch)

| Strictly Disjoint Panel (`n > 100`) | External SoTA (`100%`) | `G1@500` (10:1) | `L0@200` | `L0@300` | **`P0@250`** | **`P1@250` (RoPE)** | **`P2@250` (CR-PFR)** | **`P3@250` (RegPres)** | **`P4@250` (CR-Rec)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SA-I 1:99` (`197` pos, 4 al) | BigMHC_EL (`0.3818`) | `78.4%` | `74.9%` | `86.1%` | **`92.6%`** | `67.4%` | `83.3%` | `74.1%` | `81.8%` |
| `MA-I 1:99` (`240` pos, 6 bags) | BigMHC_EL (`0.2458`) | `64.4%` | `59.3%` | **`67.8%`** | `59.3%` | `44.1%` | `55.9%` | **`67.8%`** | `59.3%` |
| `SA-II 1:99` (`198` pos, 4 al) | NetMHCIIpan 4.3 EL (`0.1500`) | **`69.5%`** | `63.9%` | `63.9%` | `36.1%` | `47.2%` | `59.3%` | `58.3%` | `47.2%` |
| `MA-II 1:99` (`150` pos, 6-al) | NetMHCIIpan 4.3 EL (`0.1200`) | `50.0%` | `50.0%` | `44.4%` | `22.2%` | **`72.2%`** | `55.6%` | `50.0%` | `61.1%` |
| `II-BA Radio IC50` (`n=374`) | NetMHCIIpan 4.3 BA (`0.6936`) | `76.9%` | `74.7%` | `83.2%` | `85.3%` | `88.9%` | **`90.7%`** | `89.3%` | `89.4%` |
| `II-BA Fluor IC50` (`n=568`) | NetMHCIIpan 4.3 BA (`0.2677`) | `111.7%` | `104.2%` | `117.7%` | `126.1%` | **`149.5%`** | `116.9%` | `134.4%` | `123.1%` |
| `#289 Fam-Bal Radio` (`n=526`) | NetMHCIIpan 4.3 BA (`0.5647`) | `67.2%` | `67.9%` | `79.5%` | `81.4%` | `81.2%` | `80.7%` | **`85.1%`** | `81.4%` |
| `#289 Fam-Bal Fluor` (`n=676`) | NetMHCIIpan 4.3 BA (`0.3001`) | `93.0%` | `94.8%` | `104.5%` | `101.1%` | **`112.0%`** | `82.9%` | `98.0%` | `102.2%` |
| `Jappe 2020 Td50` (`n=394`) | NetMHCstabpan 1.0 (`0.3519`) | `107.9%` | `113.9%` | **`138.1%`** | `128.0%` | `124.2%` | `105.6%` | `127.5%` | `129.6%` |
| `CD8 SolFac` (`n=1,266`) | NetMHCpan 4.2 EL (`0.6324`) | `86.5%` | `89.2%` | **`96.1%`** | `84.7%` | `95.2%` | `87.7%` | `86.4%` | `95.8%` |
| `CD8 Human 8–15` (`n=287`) | NetMHCpan 4.2 EL (`0.6542`) | `57.5%` | `68.4%` | `72.6%` | `57.6%` | `70.6%` | `67.5%` | **`78.6%`** | `73.5%` |
| `CD4 SolFac` (`n=3,331`) | NetMHCIIpan 4.3 BA (`0.6945`) | `105.9%` | `103.3%` | `105.7%` | `106.4%` | `104.3%` | **`107.1%`** | `106.9%` | `106.7%` |
| `CD4 Activation` (`n=2,794`) | NetMHCIIpan 4.3 EL (`0.6263`) | `69.9%` | `89.0%` | `68.8%` | `80.9%` | `84.1%` | `76.6%` | **`90.0%`** | `75.6%` |
| `CD4 Multimer` (`n=479`) | NetMHCIIpan 4.3 EL (`0.7691`) | `80.6%` | `90.0%` | **`95.5%`** | `89.0%` | `91.5%` | `86.3%` | `90.1%` | `90.0%` |
| **14-Panel Mean `% of SoTA`** | **`100.0%`** | `80.0%` | `81.7%` | `87.4%` | `82.2%` | **`88.0%`** | `82.6%` | **`88.3%`** | **`86.9%`** |

### Group B — Longer Training Progression (`2.05M` Draws → Full `1.0` Epoch)

| Strictly Disjoint Panel (`n > 100`) | External SoTA (`100%`) | `G1@1000` (10:1) | `L0@500` (50:1) | `L0@1000` (50:1) | `G1@2972` (1 Ep) |
|---|---|---:|---:|---:|---:|
| `SA-I 1:99` (`197` pos) | BigMHC_EL (`0.3818`) | `91.8%` (`0.350`) | `85.5%` (`0.327`) | **`92.1%`** (`0.352`) | `89.0%` (`0.340`) |
| `MA-I 1:99` (`240` pos) | BigMHC_EL (`0.2458`) | `72.9%` (`0.179`) | `74.6%` (`0.183`) | **`84.7%`** (`0.208`) | `81.4%` (`0.200`) |
| `SA-II 1:99` (`198` pos) | NetMHCIIpan 4.3 EL (`0.1500`) | `94.5%` (`0.142`) | `72.2%` (`0.108`) | `80.5%` (`0.121`) | **`108.3%`** (`0.163`) |
| `MA-II 1:99` (`150` pos) | NetMHCIIpan 4.3 EL (`0.1200`) | **`72.2%`** (`0.087`) | `55.6%` (`0.067`) | `50.0%` (`0.060`) | `61.1%` (`0.073`) |
| `II-BA Radio IC50` (`n=374`) | NetMHCIIpan 4.3 BA (`0.6936`) | `81.9%` (`0.568`) | `90.7%` (`0.629`) | `92.2%` (`0.639`) | **`95.8%`** (`0.664`) |
| `II-BA Fluor IC50` (`n=568`) | NetMHCIIpan 4.3 BA (`0.2677`) | `127.3%` (`0.341`) | `128.7%` (`0.345`) | `145.8%` (`0.390`) | **`147.3%`** (`0.394`) |
| `#289 Fam-Bal Radio` (`n=526`) | NetMHCIIpan 4.3 BA (`0.5647`) | `62.4%` (`0.352`) | `94.1%` (`0.532`) | **`94.4%`** (`0.533`) | `85.7%` (`0.484`) |
| `#289 Fam-Bal Fluor` (`n=676`) | NetMHCIIpan 4.3 BA (`0.3001`) | `108.1%` (`0.324`) | `110.0%` (`0.330`) | `125.0%` (`0.375`) | **`127.4%`** (`0.382`) |
| `Jappe 2020 Td50` (`n=394`) | NetMHCstabpan 1.0 (`0.3519`) | **`151.1%`** (`0.532`) | `140.6%` (`0.495`) | `143.6%` (`0.505`) | `146.7%` (`0.516`) |
| `CD8 SolFac` (`n=1,266`) | NetMHCpan 4.2 EL (`0.6324`) | `102.1%` (`0.646`) | `99.6%` (`0.630`) | `104.7%` (`0.662`) | **`113.4%`** (`0.717`) |
| `CD8 Human 8–15` (`n=287`) | NetMHCpan 4.2 EL (`0.6542`) | `62.9%` (`0.412`) | **`72.2%`** (`0.472`) | `68.3%` (`0.447`) | `63.6%` (`0.416`) |
| `CD4 SolFac` (`n=3,331`) | NetMHCIIpan 4.3 BA (`0.6945`) | `108.7%` (`0.755`) | `109.1%` (`0.757`) | **`113.0%`** (`0.785`) | `110.9%` (`0.770`) |
| `CD4 Activation` (`n=2,794`) | NetMHCIIpan 4.3 EL (`0.6263`) | `67.0%` (`0.420`) | `68.1%` (`0.427`) | `70.4%` (`0.441`) | **`71.8%`** (`0.450`) |
| `CD4 Multimer` (`n=479`) | NetMHCIIpan 4.3 EL (`0.7691`) | `89.1%` (`0.686`) | `96.4%` (`0.742`) | **`98.1%`** (`0.754`) | `91.8%` (`0.706`) |
| **14-Panel Mean `% of SoTA`** | **`100.0%`** | `92.3%` | `92.7%` | **`97.3%`** | **`99.6%`** |

### Assay-Separated Class II Quantitative Regression & `<=500 nM` Classification + Online Probes

| Checkpoint | Radio `ρ` / `r` / `RMSE` / `bias` / `≤500 AUC` / `AUPRC` | Fluor `ρ` / `RMSE` / `bias` / `≤500 AUC` | `#289` All `fam-ρ` (`95% CI`) | PDB-102 | Causality | `v16` RT / IM | NK `DD ρ` / Sign |
|---|---|---|---|---:|---:|---|---|
| `P0@250` | `.592` / `.617` / `1.057` / `+.556` / `.801` / `.742` | `.338` / `1.087` / `-.030` / `.773` | `.307` `[.219, .408]` | `99.0%` | `10/11` | `.918` / `.907` | `+.137` / `56.2%` |
| `P1@250` | `.617` / `.659` / `1.037` / `+.635` / `.826` / `.762` | **`.400`** / **`1.012`** / **`-.015`** / `.796` | `.367` `[.268, .471]` | **`100.0%`** | **`11/11`** | **`.926`** / `.910` | `+.027` / `49.5%` |
| `P2@250` | `.629` / `.652` / `1.006` / `+.550` / `.827` / `.767` | `.313` / `1.065` / `-.082` / `.748` | `.316` `[.209, .418]` | `99.0%` | `10/11` | `.923` / `.902` | `-.019` / `47.1%` |
| `P3@250` | `.620` / `.644` / **`.958`** / **`+.450`** / `.816` / `.745` | `.360` / `1.074` / `-.154` / `.789` | **`.385`** `[.298, .477]` | `99.0%` | `10/11` | `.911` / `.906` | `+.063` / `54.3%` |
| `P4@250` | `.620` / `.650` / `1.020` / `+.548` / `.820` / `.761` | `.329` / `1.118` / `-.087` / `.770` | `.320` `[.214, .425]` | **`100.0%`** | `10/11` | `.907` / `.898` | **`+.242` / `64.9%`** |
| `L0@500` | `.629` / `.646` / `1.070` / `+.598` / `.822` / `.754` | `.345` / `1.187` / `+.243` / `.745` | `.432` `[.344, .510]` | `98.0%` | `9/11` | `.926` / `.936` | `+.100` / `57.2%` |
| `L0@1000` | `.639` / `.657` / `.964` / `+.382` / `.829` / **`.791`** | `.390` / `1.258` / `+.218` / `.776` | `.494` `[.412, .570]` | `98.0%` | `7/11` | **`.934`** / **`.985`** | `+.071` / `55.8%` |
| `G1@2972` | **`.664`** / **`.679`** / **`.887`** / **`+.201`** / **`.836`** / `.772` | `.394` / `1.200` / `+.095` / **`.805`** | **`.502`** `[.415, .572]` | **`100.0%`** | **`11/11`** | `.930` / `.991` | `-.022` / `49.0%` |

## Winner & Next-Stage Consolidation Decision

1. **Lock `P3` (Register-Preserving Presentation, `+6.1 pp` Mean-14, `#1` at 250 steps) and `P4` (Core-Relative Recognition, `+4.7 pp` Mean-14, `3.4×` NK double-diff selectivity `ρ=+0.242` / `64.9%`, fastest `11.86 s/step`, `100%` PDB-102) directly into the base architecture.**
2. **Test `P1` (1D RoPE + closed-only terminus, `+5.8 pp` Mean-14, ONLY 250-step arm at `11/11` Causality & `100%` PDB-102, `149.5%` Fluor IC50) at `1,000` steps** to verify whether its early Class I elution dip (`SA-I 67.4%`, `MA-I 44.1%`) closes once RoPE converges.
3. **Add `L4` (`logsumexp` multi-allele) and `L1` (`exact_equilibrium_partition`) + lower `lr=5.5e-4` & `2×` APC contrasts** (fixing `L0@1000`'s `7/11` causality drift) in a focused **4-arm 1,000-step GCP consolidation campaign** (`Arm A: Base-Syn`, `Arm B: RoPE-Syn`, `Arm C: Full-CR-Syn`, `Arm D: EqPart-Syn`) before scaling to a 1.5–2.0 epoch Hero run.

## Reproducibility
- Launcher: `reproduce/launch_gcp.py` / `reproduce/launch.sh`
- Frozen config: `reproduce/launch.json`
- Multi-checkpoint eval script: `scripts/eval_v16_disjoint_checkpoints.py`
- External SoTA pinning script: `scripts/pin_v16_disjoint_external_sota.py`
- PDF report builder: `scripts/build_v16_disjoint_head2head_pdf.py`

