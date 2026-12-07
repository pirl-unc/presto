# Presto v4.9 Prospective Experiment Plan — Max-Data Hitlist v2.81 + NetMHCstabpan, Deep `1:12` Class-II-Core OTF Decoys, Biological-Prior Connectivity & `grooves_on_same_chain` Topology Ablation

- **Date:** `2026-12-06`
- **Status:** **PROSPECTIVE SPEC (Awaiting User Approval Before Data Refresh & Launch)**
- **Parent Checkpoints (Modal Volume `presto-checkpoints`):**
  - `v4.8 A2_k8_f150_proc065/last.pt` (`0.5300` Cls I `1:99`, `0.3833` Cls II `1:99`, `0.8044` Exact `IC50 I`)
  - `v4.8 A3_k8_f150_proc065_untyped2/last.pt` (`0.5264` Cls I `1:99`, **`0.2116`** Cls I `1:999`, `0.6684` `RM II Proc`)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `bf16=True`, `~3.5–4.2h` per arm for `3,500` steps × `bs=256`).
- **Canonical TEST Contract:** **`test_accessed = False`** (strictly sealed until all external SoTA targets are cleared on held-out VAL).

---

## 1. Remaining Gaps from `Presto v4.8` Targeted by `v4.9`

1. **Macro Class I `1:999` (`0.2116` `A3` / `0.1946` `Ens3` vs NetMHCpan `0.2288` / MHCflurry `0.2321`):** `-0.017` to `-0.037` gap; now unlocked for `1:12` OTF decoys via `<=8,192`-row chunked `interaction_self_attn` SDPA (permanently fixing `A3_k10`'s CUDA `gridDim.y > 65535` crash).
2. **Macro Class II `1:99` (`0.3833` `A2` / `0.3750` `Ens3` vs NetMHCIIpan 4.3 `0.4333`):** `-0.050` gap; `v4.8` uniform `11..30` Class II OTF decoys spent ~65% of negative budget outside the biologically dominant `13–19`-mer window.
3. **Stability `half_life` regression & small corpus (`7,723` rows):** Unscaled `74:1` Elution-I gradient into `stab_hd` + missing NetMHCstabpan 1.0 (`28,166` pMHC-I half-life rows across `75` HLA-A/B alleles).
4. **Biological-prior connectivity gaps (`v4.7` audit):** Inverted discrete APM KO/`IFNG` signs, zero `HLA-DM` transduction rows, disjoint `CD4+`/`CD8+` TCR trunks, dead thymic tolerance on Modal, unshrunk `track_biases`, and `79` unseen-track rows in `tcell-val.jsonl`.
5. **Groove topology blind spot:** `_groove_states`, `groove_self_attn`, `groove_pocket_pool`, and `pmhc_fusion` previously lacked an explicit boolean `grooves_on_same_chain` (`1` = α1–α2 single chain vs `0` = α1/β1 heterodimer) conditioning signal.

---

## 2. Max-Data Corpus Refresh (`hitlist 2.81.0` + `mhcseqs 2.49.0` + `mhcgnomes 3.103.4`)

Already installed in `/Users/iskander/code/shared-virtual-env`:
- `hitlist 2.81.0` (newer than `2026-12-06T04-13-19Z` bundle):
  - `v2.79.0`: **`+37.8K` human MS rows** (primary-source HLA typing recovery)
  - `v2.80.0`: Specimen lineage Wave 3 (`59.6% → 81.5%` coverage across 24 human MS cohorts)
  - `v2.81.0`: `mhcseqs>=2.49.0` `AlleleCatalog` lookup + PMID-scoped MHC rewrites + accession QC (`H2-Eb1*u`, `RT1-A*a`, `DLA-DRA`, `Caja-DRA`, `H2-Ea*j/r`, `HLA-B*43:01`)
- **High-ROI Missing Datasets to Fetch & Fold Before Corpus Rebuild:**
  1. **`netmhcstabpan`** (`hitlist data fetch netmhcstabpan`): **`28,166` pMHC-I kinetic half-life measurements across `75` HLA-A/B constructs** (deduplicated against IEDB; ~3.5× expansion of `half_life`!).
  2. **`tcell-assays`** (`hitlist data fetch tcell-assays`): `2026-10-20` IEDB + CEDAR T-cell v3 exports (9 months newer than our `Jan 26 2026` local CSVs), plus wiring `resolve_bag(...)` into T-cell ingestion for mouse haplotypes (`H2-b/d/k`) and clean HLA serotypes where multi-allele MIL applies.
  3. **`bulk_proteomics.parquet`** (`2,047,003` Bekker-Jensen HeLa peptides, already in bundle): optional `bulk_observation` (`digest + ms_response`) shard to ground `ms_response` independently of MHC elution (can be enabled in corpus and sampled at low weight `0.02` or held for `B5` ablation).
  4. **Rebuild bundle (`hitlist build mhc-bundle`) + rebuild Presto Parquet corpus (`data/corpus_builder.py`)** under `CensorScreenPolicy.lab_assay_default()` + exact within-class embargo (`test_accessed = False`) → upload to `presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`.

---

## 3. Code Upgrades Implemented & Unit-Tested (`ruff` clean, `40/40` `pytest` green)

| Component | Flag / Control | Status | Purpose |
|---|---|---|---|
| Chunked `interaction_self_attn` (`<=8,192`) | automatic (`models/presto.py`) | Implemented & tested | Unlocks `1:12–1:16` OTF decoys on `H100!` |
| Class II core-focused OTF decoys | `class2_core_fraction=0.50`, `class2_core_lengths=13..19` | Implemented & tested | 2.4× denser negatives in `13–19`-mer core while keeping `11..30` Bayes length prior |
| `grooves_on_same_chain` topology | `groove_topology_embedding=True` (`MHCInput.grooves_on_same_chain`) | Implemented & tested | Zero-init `groove_topology_emb` + `pmhc_topology_emb` conditioning groove attention, pocket pool, affinity, stability, MS, T-cell |
| Shared CD4+/CD8+ TCR trunk | `tcell_shared_tcr_trunk=True` | Implemented & tested | `tcr_mlp` shared + `tcr_mlp_ii` Class II residual |
| Unknown T-cell track fallback + L2 | `tcell_unknown_track_fallback=True`, `tcell_track_bias_l2_weight=0.02` | Implemented & tested | Smoothly evaluates unseen tracks (`79` rows in `tcell-val.jsonl`) & prevents track-bias inflation |
| Monotonic discrete APM gate + contrasts | `monotonic_discrete_apm_gate=True`, `apc_contrast_training` | Implemented & tested | Enforces exact KO/KD & `IFNG` signs + `HLA-DM` transduction (`261k` rows) |
| Stability protection | `elution_stability_positive=True`, `elution_stability_grad_scale=0.10` | Implemented & tested | Stops `74:1` Elution-I gradient from overwriting `half_life` |
| MS gate cap & thymic tolerance | `elution_ms_gate_max_scale=1.5`, `PRESTO_THYMIC_INDEX_PATH` | Implemented & tested | Bounds MS-gate dominance & activates `HumanThymicIndex` (`36 MB`) on Modal |

---

## 4. Controlled 4-Arm `H100!` Ablation Matrix (`3,500` steps × `bs=256`)

All arms share: `k_uniform=10, k_same_protein=2` (`1:12` OTF), `class2_core_fraction=0.50`, `elution_neg_focal_gamma=1.50`, `elution_proc_gate_max_scale=0.65`, `elution_ms_gate_max_scale=1.50`, `ms_response_elution_l2_weight=0.05`, `tcr_raw_l2_weight=0.025`, `tcell_track_bias_l2_weight=0.02`, `elution_stability_positive=True`, `elution_stability_grad_scale=0.10`, `tcell_shared_tcr_trunk=True`, `tcell_unknown_track_fallback=True`, `monotonic_discrete_apm_gate=True`, `apc_contrast_training` enabled, `PRESTO_THYMIC_INDEX_PATH` set, `lr=1.5e-4`, cosine decay to `5%`.

| Arm | Warm-Start | Seed | `groove_topology_embedding` | `assay_head_mode` | `untyped_mhc_budget` | Hypothesis Tested |
|---|---|---:|---|---|---:|---|
| **`B1_base_k12_c2core`** | `v4.8 A2` | 42 | `False` | `nonlinear` | `0.00` | Control: `v2.81` + `netmhcstabpan` + `1:12` OTF + `c2_core=0.5` + bio-prior fixes |
| **`B2_topo_k12_c2core`** | `v4.8 A2` | 43 | **`True`** | `nonlinear` | `0.00` | Clean 1-var ablation: does `grooves_on_same_chain` improve affinity, stability, MS, T-cell? |
| **`B3_topo_monotone186`** | `v4.8 A2` | 44 | **`True`** | **`monotone_calibrated`** (`#186`) | `0.00` | Clean 1-var ablation: monotone calibrated thermodynamic binding head vs nonlinear |
| **`B4_topo_fromA3_u2`** | `v4.8 A3` | 45 | **`True`** | `nonlinear` | `0.02` | Best `1:999` parent (`0.2116`) + untyped MS + topology; enables 3-seed `v4.9-Ens3` |

---

## 5. Success Criteria (Held-Out Validation Only, `test_accessed = False`)

1. **Macro Class I `1:99` (`Pres == MS_Obs`):** Stay `>= 0.535` (further above NetMHCpan `0.5162` & MHCflurry `0.5051`).
2. **Macro Class I `1:999` (`Pres == MS_Obs`):** Clear **`>= 0.230`** (matching/beating NetMHCpan `0.2288` & MHCflurry `0.2321`).
3. **Macro Class II `1:99` (`Pres == MS_Obs`):** Jump from `0.3833` toward **`>= 0.420–0.435`** (closing gap to NetMHCIIpan 4.3 `0.4333`).
4. **Macro Class II `1:999` (`Pres == MS_Obs`):** Clear **`>= 0.242`** (matching/beating NetMHCIIpan 4.3 `0.2417`).
5. **Binding & Stability:** Exact `IC50 I` `>= 0.805`, Exact `IC50 II` `>= 0.64+`, **`half_life` Spearman `>= 0.70`** (recovering from `0.53` via `netmhcstabpan` + `elution_stability_grad_scale=0.10`).
6. **Biological Priors:** 100% correct signs on `B2M`/`TAP1`/`TAP2`/`CIITA`/`HLA-DOA` KO, `IFNG`, and `Meurer HLA-DP ± HLA-DM`; T-cell `Recog` & `Track` evaluated on **100%** of `tcell-val.jsonl` (`0` skipped tracks) with `Track AUROC >= Recog AUROC`.
