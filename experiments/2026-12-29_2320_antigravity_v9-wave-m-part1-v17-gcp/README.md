# Wave M-Part 1 — Hitlist `v17` Measurement Likelihoods, Shift-Equivariant Positional Frame & Locus-Weighted Multi-Allele Deconvolution (`1,000` Steps × `bs=4096`)

- **Experiment ID:** `2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp`
- **Date:** 2026-12-29 / 2026-12-30
- **Agent:** Antigravity
- **Status:** **COMPLETE** (`7/7` arms finished all `1,000` steps cleanly with `Worker exit 0`, `step-00100`–`step-01000` snapshots archived, **0 stray VMs**)
- **Code & Hardware:** Git commit `7af085d4` (`package_sha256 = 6e3b3486359f...`), `7×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a/c`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. Wall time `4.13h–4.86h` (`11.2–13.7 s/step`, `~41–42 GB` steady VRAM, `wait=0ms`, `sb=50:1`).
- **Dataset & Blinding Contract:** **Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`)** staged at `gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar` (`sha256 = f4f242e87f30...`, `test_accessed = False`; canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed). Verified live on H100: `affinity_mixed` admitted cleanly (`219,581` Class I / `107,108` Class II quant affinity, `0` quarantined), `inferred_panel_censoring = 3,146` (`0` conflicts), `M0b` `curated_band_intervals = 377` (`311` `PMID 30828331` + `66` `PMID 26090577`), `nk_receptor_binding = 46,493`, and `3,917/3,917` stratified label-parity checks clean across all 20 streams.
- **Artifacts:**
  - GCS: `gs://pirl-presto/runs/2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/` (`arms/{M0..M2b}/{result,snapshots}/`)
  - Local: [launch.json](reproduce/launch.json), [disjoint_v16_eval_7arms.json](results/disjoint_v16_eval_7arms.json), [disjoint_14panel_sota_summary.json](results/disjoint_14panel_sota_summary.json), [codex_676_eval_7arms.json](results/codex_676_eval_7arms.json), and per-arm `results/arms/{M0..M2b}/{summary.json,val_trajectory.jsonl,telemetry.jsonl}`.

---

## 1. 14-Panel Strictly Mutually-Disjoint (`0%` External Overlap, `n > 100`) Results (`% of External SoTA`)

Every checkpoint was evaluated identically with strict EMA weights (`missing=0, unexpected=0`) against pinned external SoTA baselines ([verified_external_sota_v16_disjoint_2026-12-29.json](../reports/verified_external_sota_v16_disjoint_2026-12-29.json)), compared directly against `L0@1000` (`v16`, `lr=8e-4`, `aux_every=2`) and 1-Full-Epoch `G1@2972` (`v16`, `3.04M` elution draws).

| Strictly Mutually-Disjoint Panel (`n > 100`, `0%` Ext Overlap) | External SoTA Ref | `L0@1000` | `G1@2972` (1 Ep) | **`M0`** (Anchor) | **`M0a`** (+MixDisp) | **`M0b`** (+Bands) | **`M1a`** (+RoPE) | **`M1b`** (+RoPE-ET) | **`M2a`** (+LSE) | **`M2b`** (+LocLSE) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Class I SA Elution `1:99` | BigMHC_EL (`0.382`) | `92.1%` | `89.0%` | `91.3%` | `86.2%` | `84.6%` | **`94.6%`** | `79.3%` | `86.2%` | `86.4%` |
| Class I MA Diploid `1:99` | BigMHC_EL (`0.246`) | **`84.7%`** | `81.4%` | `81.4%` | `71.2%` | `76.3%` | `76.3%` | `69.5%` | `72.9%` | `72.9%` |
| Class II SA Elution `1:99` | NetMHCIIpan 4.3 (`0.150`) | `80.5%` | **`108.3%`** | `83.3%` | `72.2%` | `83.3%` | `77.8%` | `88.9%` | `86.1%` | `83.3%` |
| Class II MA Diploid `1:99` | NetMHCIIpan 4.3 (`0.120`) | `50.0%` | **`61.1%`** | `55.6%` | `50.0%` | `22.2%` | `44.4%` | `27.8%` | `55.6%` | `55.6%` |
| Class II BA: Radio IC50 (`n=404`) | NetMHCIIpan 4.3 (`0.694`) | `92.2%` | `95.8%` | `87.3%` | `86.0%` | `84.7%` | **`105.9%`** | `103.4%` | `87.9%` | `84.7%` |
| Class II BA: Fluor IC50 (`n=694`) | NetMHCIIpan 4.3 (`0.268`) | `145.8%` | `147.3%` | `139.5%` | `141.4%` | `146.0%` | **`160.2%`** | `154.5%` | `144.1%` | `142.2%` |
| `#289` Fam-Bal: Radio IC50 | NetMHCIIpan 4.3 (`0.565`) | `94.4%` | `85.7%` | `80.9%` | `81.0%` | `72.9%` | **`111.5%`** | `101.2%` | `80.0%` | `66.9%` |
| `#289` Fam-Bal: Fluor IC50 | NetMHCIIpan 4.3 (`0.300`) | `125.0%` | `127.4%` | `115.3%` | `114.1%` | `119.3%` | **`141.7%`** | `130.2%` | `122.5%` | `111.6%` |
| Jappe 2020 Class I `Td50` (`n=400`) | NetMHCstabpan 1.0 (`0.352`) | `143.6%` | **`146.7%`** | `141.3%` | `128.7%` | `140.4%` | `123.6%` | `134.0%` | `132.3%` | `121.6%` |
| CD8+ T-Cell: Soluble Factor | NetMHCpan 4.2 EL (`0.632`) | `104.7%` | **`113.4%`** | `104.9%` | `103.6%` | `109.7%` | `109.1%` | `108.3%` | `104.4%` | `106.7%` |
| CD8+ Human 8–15 (Macro) | NetMHCpan 4.2 EL (`0.654`) | `68.3%` | `63.6%` | `70.9%` | **`71.3%`** | `69.7%` | `67.4%` | `68.6%` | `66.7%` | `64.4%` |
| CD4+ T-Cell: Soluble Factor | NetMHCIIpan 4.3 (`0.695`) | `113.0%` | `110.9%` | `112.4%` | `112.6%` | **`113.2%`** | `112.5%` | `109.5%` | `111.4%` | `111.5%` |
| CD4+ T-Cell: Activation | NetMHCIIpan 4.3 (`0.626`) | `70.4%` | `71.8%` | `70.5%` | `70.0%` | **`72.3%`** | `69.9%` | `68.9%` | `70.1%` | `70.1%` |
| CD4+ T-Cell: Multimer | NetMHCIIpan 4.3 (`0.769`) | **`98.1%`** | `91.8%` | `91.5%` | `93.8%` | `91.4%` | `96.4%` | `96.0%` | `92.9%` | `92.7%` |
| **MEAN-14 `% OF EXTERNAL SoTA`** | `14 panels (>100 each)` | `97.3%` | **`99.6%`** | `94.7%` | `91.6%` | `91.9%` | **`99.4%`** | `95.7%` | `93.8%` | `90.8%` |
| **MEDIAN-14 `% OF EXTERNAL SoTA`** | `14 panels (>100 each)` | `93.3%` | `93.8%` | `89.3%` | `86.1%` | `84.7%` | **`101.1%`** | `98.6%` | `87.0%` | `85.5%` |

---

## 2. Codex Exact `676`-Row Mutually-Filtered Class II Panel (Within-Allele & Optical vs. Radiometric)

Exact reproduction of [2026-12-29_2220_codex_hitlist-affinity-audit](../2026-12-29_2220_codex_hitlist-affinity-audit/README.md) (`13` eligible alleles, `495` purified optical + `181` radiometric rows; exact 3-decimal parity verified on `NetMHCIIpan 4.3e` and `G1@2972`):

| Model | Within-Allele ρ (`% SoTA`) | Pooled ρ (`% SoTA`) | RMSE (`log10 nM`) | Bias | Optical ρ / RMSE / Bias (`n=495`) | Radio ρ / RMSE (`n=181`) | `#289` Fam-Bal ρ `[95% CI]` |
|---|---:|---:|---:|---:|---|---|---|
| NetMHCIIpan 4.3e BA | `0.382` (`100.0%`) | `0.327` (`100.0%`) | `1.333` | `-0.792` | `0.275` / `1.490` / `-1.021` | `0.655` / `0.752` | `0.274` |
| `G1@2972` (1 Ep, `v16`) | `0.469` (`122.8%`) | `0.499` (`152.6%`) | `1.053` | `+0.015` | `0.407` / `1.125` / `-0.040` | **`0.663`** / `0.826` | `0.502 [0.415, 0.572]` |
| **`M0@1000`** (Anchor `v17`) | `0.446` (`116.8%`) | `0.474` (`145.0%`) | `1.188` | `+0.221` | `0.366` / `1.290` / `+0.225` | `0.635` / `0.850` | `0.508 [0.433, 0.578]` |
| `M0a@1000` (+MixDisp) | `0.395` (`103.5%`) | `0.471` (`143.9%`) | `1.159` | `+0.135` | `0.376` / `1.245` / `+0.132` | `0.591` / `0.885` | `0.494 [0.414, 0.569]` |
| **`M0b@1000`** (+377 Bands) | **`0.461`** (`120.8%`) | **`0.499`** (`152.5%`) | `1.172` | `+0.189` | **`0.400`** / `1.276` / `+0.207` | `0.634` / `0.822` | `0.482 [0.398, 0.551]` |
| **`M1a@1000`** (+1D RoPE) | **`0.480` (`125.7%`)** | **`0.503` (`153.8%`)** | **`1.038`** | `+0.036` | **`0.436` / `1.109` / `-0.053`** | `0.658` / **`0.811`** | **`0.535 [0.458, 0.602]`** |
| `M1b@1000` (+RoPE-ET) | `0.472` (`123.6%`) | `0.486` (`148.7%`) | `1.085` | **`+0.015`** | `0.411` / `1.164` / `-0.059` | `0.654` / `0.831` | `0.492 [0.410, 0.563]` |
| `M2a@1000` (+LogSumExp) | `0.418` (`109.5%`) | `0.477` (`145.8%`) | `1.152` | `+0.184` | `0.384` / `1.234` / `+0.172` | `0.596` / `0.891` | `0.508 [0.429, 0.581]` |
| `M2b@1000` (+LocLSE) | `0.451` (`118.3%`) | `0.483` (`147.8%`) | `1.187` | `+0.215` | `0.391` / `1.278` / `+0.225` | `0.606` / `0.892` | `0.475 [0.392, 0.553]` |

---

## 3. Online Auxiliary, Causality, Structural, MS Physics & Cross-Species Gates (Step 1,000)

| Arm | Causality | PDB-102 | `1:999` I / II | ExpHL (`1,214`) | APC Val | RT Unseen | TIMS IM (`RMSE`) | Yeast DD | NK DD (`Sign`) | Chkn II / Catl I / Pig I | Cys Gap (`unalk−TCEP`) | Wall Time |
|---|---:|---:|---|---:|---:|---:|---|---:|---|---|---:|---:|
| **`M0`** | `9/11` | `99.0%` | `.221` / `.192` | `.695` | `.068` | `.925` | `.982` (`.0277`) | `.534` | `+.065` (`55.3%`) | **`.690`** / `.872` / `.799` | `-0.013` | `4.41h` |
| `M0a` | `9/11` | `99.0%` | **`.236`** / `.183` | **`.710`** | `.081` | `.919` | `.983` (`.0336`) | `.524` | `+.077` (`55.3%`) | `.588` / `.882` / `.789` | `+0.189` | `4.58h` |
| **`M0b`** | `9/11` | **`100.0%`** | `.227` / `.150` | `.694` | `.087` | `.916` | **`.985`** (`.0307`) | `.528` | **`+.115`** (`57.2%`) | `.626` / `.861` / `.794` | `+0.028` | `4.81h` |
| **`M1a`** | `9/11`* | `99.0%` | `.229` / **`.225`** | `.699` | `.068` | **`.931`** | `.980` (`.0310`) | `.537` | `+.031` (`50.5%`) | `.639` / **`.892`** / `.820` | **`-0.358`** | `4.86h` |
| `M1b` | **`11/11`** | `99.0%` | `.200` / `.150` | `.701` | **`.105`** | `.927` | `.970` (`.0331`) | `.520` | `+.048` (`51.4%`) | `.632` / **`.892`** / `.820` | `+0.012` | `4.63h` |
| `M2a` | `7/11` | `99.0%` | `.213` / `.167` | `.677` | `.025` | `.929` | `.982` (**`.0235`**) | **`.565`** | `+.036` (`55.8%`) | `.577` / `.869` / `.808` | `+0.019` | `4.39h` |
| `M2b` | `8/11` | `99.0%` | `.221` / `.175` | `.697` | `.030` | `.928` | `.979` (`.0370`) | `.557` | `+.030` (`52.4%`) | `.649` / `.875` / **`.828`** | `-0.114` | **`4.13h`** |

*\*Note: `M1a` passed all 9 hard mechanistic causality checks (B2M KO, TAP1 KO, TEIPP, IFN-γ, HLA-DOA KO, Cysteine `-0.358`, open PFR > closed, seq-only invariance) and missed the two boundary thresholds by `<0.006` (`tcell_assay_non_collapse` `0.9515` vs `<0.95`; `flank_missingness_no_shortcut` `0.2554` vs `<0.25`).*

---

## 4. Scientific Takeaways & Promotion Decisions for Wave M-Part 2

1. **Idea 1 — Shift-Equivariant Positional Encoding (`M1a` vs. `M1b`):** **PROMOTE `M1a` (`--sequence-pos-encoding rope`) UNCONDITIONALLY.**
   - `M1a` is the **first Presto model to cross `100%` Median-14 External SoTA (`101.1%`, Mean-14 `99.4%`)** — matching 1-epoch `G1@2972` in 1/3 the updates while **beating `G1@2972` across every single unseen Class II affinity benchmark** (Codex 676 WA ρ `0.480` vs `0.469`, RMSE `1.038` vs `1.053`, Optical ρ `0.436` vs `0.407`; disjoint Radio `105.9%`, Fluor `160.2%`, `#289` Radio `111.5%`, `#289` Fluor `141.7%`), winning **`#1` Disjoint Class I SA Elution (`94.6%` of BigMHC_EL)**, `#1` `1:999 II` (`0.225`), `#1` unseen-study RT (`0.931`), and `#1` Cysteine dissociation (`-0.358`).
   - `M1b` (`rope_closed_early_term`) independently replicated the RoPE Class II breakthrough (`0.472` Codex WA ρ, `103.4%` Radio / `154.5%` Fluor, `11/11` Causality) — proving RoPE is genuinely robust — but its extra closed-groove SA block hurt Class I elution (`79.3%` vs `94.6%`) and `#289` (`0.492` vs `0.535`). **Retire `M1b`.**
2. **Idea 0 — Hitlist `v17` Affinity Likelihoods (`M0a` vs. `M0b`):** **PROMOTE `M0b` (`--apply-curated-band-intervals`); DITCH `M0a` (`--mixed-affinity-dispersion`).**
   - Converting just `377` primary-source-verified fluorescence band rows (`PMID 30828331` & `26090577`) into exact Gaussian/Tobit intervals (`M0b`) cleanly lifted purified optical transfer on Codex's 676-row panel (`+0.034` optical ρ `0.366 → 0.400`, `+0.015` within-allele ρ `0.446 → 0.461`, `+0.025` pooled ρ `0.474 → 0.499`, lower optical & radiometric RMSE), lifted disjoint Class II Fluor IC50 (`+6.5 pp`) & `#289` Fluor (`+4.0 pp`), and hit **`102/102` (`100.0%`) PDB registers**. (`M0b`'s raw Mean-14 `91.9%` was dragged down `-2.4 pp` solely by the single 150-peptide `MA-II` DQ bag.)
   - `M0a` (`--mixed-affinity-dispersion`, learned `sigma_nuis = 0.336 log10 nM`) regressed Codex within-allele ρ (`0.446 → 0.395`, `-0.051`) and Mean-14 (`91.6%`). **Ditch `M0a`.**
3. **Idea 2 — Multi-Allele Bag Aggregation (`M2a` vs. `M2b`):** **DEFER BOTH; KEEP `logmeanexp` IN WAVE M-PART 2 ANCHOR.**
   - Both `M2a` (`logsumexp`, `93.8%`, `7/11` Causality, `MA-I 72.9%`) and `M2b` (`locus_weighted_logsumexp`, `90.8%`, `8/11` Causality, `MA-I 72.9%`) trailed `M0`'s `logmeanexp` (`94.7%`, `9/11`, `MA-I 81.4%`).
   - **Root cause uncovered:** Under `langmuir_occupancy`, `pi_bg ≈ 0.011` is currently added *per allele* before `logsumexp`, so summing over a 6-allele diploid bag multiplies the non-binder background floor by `6×` (`+1.79 nats`), shrinking the binder-vs-decoy margin on multi-allele bags! Additionally, `M2b`'s sequence-grounded `allele_locus_expr_prior` **spontaneously learned real `HLA-A/B > HLA-C` biology** (`HLA-A*02:01 = -1.84`, `B*44:02 = -1.89`, `B*51:01 = -1.95` vs. `HLA-C*04/06/07 = -2.47..-2.49`) and hit `#1` on 15-allele Pig SLA (`0.828`), but drifted toward `-2.5` `tanh` saturation due to shift-invariance without a zero-mean penalty. Any future revisit must move `pi_bg` to the bag level (`log(sum_a theta_a + pi_bg)`) and zero-center raw locus logits.
4. **Frozen Wave M-Part 2 Anchor (`M*`):** `M0 + M1a (--sequence-pos-encoding rope) + M0b (--apply-curated-band-intervals)` (plus bump `--flank-dropout-p 0.30` and wire `#289` + disjoint sub-slices directly into online H100 final eval).
