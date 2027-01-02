# Presto V8.6 — Comprehensive General I/O Mapping Audit & V8.7 Fix Spec

- **Date:** 2026-12-17
- **Audited Corpus:** `artifacts/2026-12-17_presto-v12-unified/` (`8,388,319` total rows across 17 training shards; `387,499` rows sampled evenly across row groups; `test_accessed = False`)
- **Audited Live Checkpoint:** `V86_unified_v12_s42__M_5.3M__s42__9ef05c9b` **Step 1,000** (`last.pt`, EMA weights, `NVIDIA L4 bf16`, `13.70M` params, zero sidecars)
- **Raw Audit JSONs:** `v12_io_audit.json` & `v86_live_io_audit.json`

---

## 1. Executive Scorecard: Are We Achieving the General Input/Output Mapping?

Every axis is graded across **4 levels**: (1) Wired in model, (2) Populated in v12 corpus, (3) Evaluated on held-out VAL, and (4) Verified working live on Step-1,000 `V8.6`.

### 1.1 Essential Sequence Inputs

| Input | Wired? | v12 Corpus Coverage | Held-Out VAL Eval? | Live Step-1k Behavior | Verdict |
|---|---|---|---|---|---|
| **`source_n`, `source_c`** *(flanks)* | Yes (Q1 only) | **6.10M / 5.97M** (`73% / 71%`) | Indirect (`Q1` cleavage) | Moves `Q1 transport` (`0.64 → 1.41`) & `Q3 pres`; **exact `0.0` leak** into Q0/Q4 | **WORKING** *(but enzyme specificity needs fixing — see §1.3)* |
| **`peptide`** | Yes (Q0/Q1/Q4) | **8.36M** (`100%`) | Full SoTA panel | Strong Class I (`IC50 I = 75.1%`, `RT = 0.934`, `IM = 0.702`) | **WORKING** |
| **`mhc.groove1`, `groove2`** | Yes (64-slot `g_grid`) | **7.49M** (`100%` of MHC rows; `4.00M` MIL bags) | `1:99`, `IC50`, cross-species | **Class I strong** (`A*02:01 = 7 nM` vs `B*07:02 = 3.6 mM`); **Class II elution broken** (`1:99 II = 5.8%`, `Phys = 0.000`, `span = 7.52`) | **MIXED — Class II fix needed** |
| **`grooves_on_same_chain`** *(binary flag)* | Yes (`groove_topology_emb`) | **`0 / 7.49M` (`100% None`!)** | Not checked | Flipping `True → False` changes `Kd` by `0.0003` (zero training signal!) | **SILENT BUG #1** (`ensure_4domain_mhc` drops `resolved.grooves_on_same_chain`) |
| **`stalk1`, `stalk2`** *("groove3": α3+β2m / α2+β2)* | Yes (4D `z_mhc` → Q3/Q5) | `1.05M` on disk; **100% hydrated on load** via `ensure_4domain_mhc` | Indirect (`dock`) | Zero Q0 leak (`0.0`); affects Q3 (`+0.97` if dropped) & Q5 (`-0.27`); **`predict_panel()` returns `dock=None`!** | **PARTIAL — `predict_panel()` docking bug** |
| **`coreceptor`** *(CD8/CD4/NK/KIR)* | Yes (4-way Q5) | `CD8: 73.4k`, `CD4: 32.8k`; **`43k` NK rows have `coreceptor="unknown"`!** | `CD8+` (`86.3%`), `CD4+` (`73.7%`), `NK` probes | **CD8↔CD4 huge & clean:** `I_CD8→CD4` crashes `mm` **`-9.76`**, `II_CD4→CD8` crashes `mm` **`-7.39`**; `0.0` Q0/Q3 leak; **NK probes flat (`0.07/0.14`)** | **WORKING for CD8/CD4; wire NK/KIR coreceptor seqs** |
| **`tcr_a`, `tcr_b`** *(localized 16+16 CDR slots)* | Yes (`_LocalizedTCRAttention`) | `19,841` paired rows (`0.8%` of batch; all labeled `tcell_response`, `0` `tcr_binding`) | **NONE** (no held-out TCR eval!) | **NEARLY BLIND TO TCR SEQUENCE:** mutating entire CDR3β (`IRSSYEQY→GGGGGGGG`) changes `tcr_bind` by **`-0.0021`** & `tcr_resp` by **`+0.0039`**; unrelated TCR2 changes `tcr_resp` by **`-0.0001`**! | **BROKEN / STARVED** (needs held-out TCR VAL + higher batch share + CDR3/InfoNCE alignment) |

---

### 1.2 Upstream Biological / APC / Processing Modulators (`z_ctx` — Exact `0.0` at WT)

| Modulator | Wired? | v12 Corpus Coverage | Live Step-1k Behavior | Verdict |
|---|---|---|---|---|
| **APM Gene KOs (`components`)** | Yes (49 Ensembl seqs) | `~100k+` perturbed (`5.4M` WT `intact`) | **Class I strong & causal (`0.0` Q0 leak):** `B2M -3.90`, `TAP1 -3.63`, `TAPBP -3.76`, `ERAP1 -2.99`. **Class II collapsed:** `B2M -0.74`, `CIITA -0.64`, **`HLA-DOA -0.59` (wrong sign on HA!)**, `HLA-DMA -0.56` | **Class I PASS; Class II KO separation broken** |
| **Cytokines (`cytokines`)** | Yes (`IFNG/TNF/IL4/GMCSF`) | `174.5k` (`IFNG 155k`, `IL2 14k`, `TNF 7.3k`, `IL4 5.1k`, `GMCSF 4.4k`; `0` dose/duration) | `I_IFNG = +1.62` (`cleav +0.29`, `0.0` Q0 leak) | **WORKING** *(add `IL2` to `biology_sequences.json`)* |
| **Interventions (`interventions`)** | **BROKEN prefix parsing!** | **`848,257` rows** (`transfection:HLA-DM 255k`, `transduction:CIITA 51k`, `knockout:TAP1 42k`, `inhibitor:proteasome 27.5k`, `transfection:ERAP2 24k`) | `palbociclib = -1.04` (bare name works); **`transfection:HLA-DM = 0.0000` (silently dropped!)** — AND `presto_v8.py:1823` hardcodes `-1.0` even for overexpression! | **SILENT BUG #2** (`848k` APC contrast/OE/inhibitor rows silently dropped or wrong sign!) |
| **In-vitro Protease (`enzyme`)** | Yes (Q1 sequence-grounded) | `220,001` rows (`c20S 46.5k`, `chymo 40.3k`, `lysc 40.2k`, `gluc 39.9k`, `trypsin 39.6k`, `CatL 9.6k`, `CatS 3.2k`, `i20S 709`) | **`trypsin_K (0.68) < trypsin_L (1.14)` (WRONG direction!)** — `bulk_observation` lets Q4 absorb enzyme specificity | **BROKEN — needs direct Q1 enzyme cleavage contrast + VAL probe** |
| **`delivery`** (`endogenous` vs `peptide`/`preformed_pmhc`) | Yes (`c_endog` + `exogenous_emb`) | `preformed_pmhc: 843k`, `endogenous: 271k`, `unknown: 7.25M` | **`I_exog_pep` drops `pres` by `-4.37` logits** (wrong sign!) & changes `cleav` (`1.25 → 0.63`) | **BUG** (`preformed_pmhc` on non-presentation rows biased `c_endog`/`exogenous_emb`) |
| **`source_expression` (TPM) & `source_localization`** | Yes (`expr_proj`, `loc_emb`) | **`TPM: 0 rows`**, `loc: 16 rows` | `I_tpm_1000` → **`dPres = 0.0000`** | **DEAD (no v12 data)** — upstream Hitlist gap |
| **`cell_type`** | Yes (`cell_emb`) | `5.15M` rows (`healthy_tissue`, `monoallelic_host`, `ebv_lcl`, `moDC`, `HAP1`, etc.) | Populated | **WORKING** |

---

### 1.3 Terminal Measurement / Assay Condition Modulators (`OutputTypeEmbedder`, Readout Only)

| Modulator | Wired? | v12 Corpus Coverage | Live Step-1k Behavior | Verdict |
|---|---|---|---|---|
| **Binding `AssayMethod`** *(prep/mech/detector + distinct heads)* | Yes (`distinct_binding_assay_heads`) | `purified 241k / cell 7.6k`, `comp 147k / dir 57k`, `radio 134k / fluor 70k`, `conflict 22k` | **`A02_flu`: `radio 0.85` → `fluor 2.12 (+1.27)` → `cell 3.00`**; `IC50 I = 75.1%`; `I__kd_via_ic50` `ρ=0.49`, `AUROC=0.875` | **WORKING GREAT** *(check Class II `fluor-radio` `+1.51` on `DR01_ha` — slightly too large vs empirical `+0.12` DELFIA)* |
| **10-Axis `MS_ASSAY_VOCAB`** *(Q4 only)* | Yes (low-rank `d=32→256`) | **ALL 10 AXES HEAVILY POPULATED** (`unalk 2.86M / alk 1.51M`, `dda 3.74M / dda_pasef 623k / dia 475k`, `orbi 4.84M / timstof 623k / qtof 329k`, `hcd/cid/ethcd`, `percolator/dl`, `msms/mbr`) | **Exact `0.0` MHC leak!** `alk > unalk` on Cys; `dda_pasef (-3.07)` vs `dia (-4.71)` vs `targeted (+0.16)`; **`RT = 0.934`, `IM = 0.702`, `DIA-DDA = 0.362`** | **WORKING GREAT** |
| **5 Continuous Physical Axes** (`pH`, `T`, `time`, `salt`, `conc`) | Yes (`ContinuousAssayModulator`) | **`pH: 42`, `T != 37C: 34`, `time: 0`, `salt: 0`, `conc: 0`** | `pH=5.5` moved `+0.36` (same on `ic50` & `hl`), others random init `±0.03`, `d_cleav = 0.0` | **NEAR-DEAD (data sparse)** — upstream Hitlist gap |
| **3 T-Cell Protocol Axes** (`culture_protocol`, `in_vivo_exposure`, `apc_context`) | Yes (`_TCELL_PROTOCOL_VOCAB`) | **`0 / 189,853` rows (`0.0%`!)** | Exact **`Δ = 0.0000`** across all 3 axes | **DEAD (0% populated in shards)** — wire `tcell_context_mapping.py` in v12 builder / Hitlist! |

---

### 1.4 Full Output Panel (`model.predict_panel(rows)`)

| Output Group | Individual Outputs | Real v12 Supervision | Live Step-1k Verdict |
|---|---|---|---|
| **Equilibrium Binding** | `canonical_kd`, `ic50_radio_purified`, `ic50_fluor_purified`, `ic50_cellular`, `kd_direct_purified`, `ec50_cellular`, `qualitative_binding` | `760k+` rows (`225k` quant + `535k` qual) | **Class I STRONG (`75.1%`)**; Class II moderate (`36.8%`) |
| **Stability** | `half_life` (`_radio`, `_fluor`), `td50`, `tm`, `koff`, `kon` | `half_life: 22.9k`, `td50: 606`, **`koff: 45`, `kon: 34`, `tm: 0`** | `half_life` (`47–93%`, volatile) & `td50` (`64°C vs 46°C`) **WORKING**; **`tm` (0 rows → `92.7°C` on poly-D!), `koff`, `kon` UNTRAINED/INVERTED** |
| **Processing (Q1)** | `cleavage`, `transport` | `221k` cleavage/bulk (`60k` digest + `160k` bulk + `887` proteasome), TAP in `wave10_q1` | Flank-sensitive & zero-leak, **but trypsin specificity inverted** |
| **MHC-Free MS (Q4)** | `peptide_detectability` (`_dda`/`_dia`/`_targeted`), `intensity_bias_{dda,dia,targeted}`, `retention_time`, `ion_mobility`, `bulk_observation` | `189k` Wave 11 DIA/DDA + `21.8k` RT/IM + `21.2k` MS1 + `160k` bulk | **STRONG** (`RT=0.934`, `IM=0.702`, `DIA-DDA=0.362`, `MS1=0.400`, `0.0` MHC leak) |
| **APC Presentation (Q3)** | `surface_presentation_physics`, `surface_presentation`, `apc_ms_observation`, `elution_intensity_{dda,dia,targeted}` | `5.46M` elution + `400k` APC contrasts + `190k` DIA/DDA | **Class I solid (`39.8%`, `Phys=0.152`)**; **Class II INVERTED by `delta_load`!** (`DR01_ha`: `phys=-0.70`, `pres=-4.43` < `DR01_rnd`: `phys=-6.03`, `pres=-3.27` — **`delta_load` added `+2.76` to `DDDDDDDDDDDDD` and `-3.73` to Flu HA!**) |
| **Receptors & T-Cell (Q5)** | `coreceptor_docking`, `innate_immunogenicity` (`multimer`/`soluble`/`activation`/`cytotoxicity`), `pmhc_tcr_binding`, `pmhc_tcr_response` | `190k` T-cell (`19.8k` paired TCR), `43k` NK | **Innate `CD8+` (`86.3%`) & `CD4+` (`73.7%`) STRONG**; **`coreceptor_docking` missing in `predict_panel()`**; **`pmhc_tcr_*` blind to CDR3 (`Δ=0.002`)**; **NK flat** |

---

## 2. Root-Cause Diagnosis of the Class II Inversion (`1:99 II = 5.8%`, `Phys = 0.000`)

The live Step-1,000 audit added **one huge new smoking gun** on top of our Dec 15 diff (`G_geom_attn_base = 25.0% @ 500 steps`):

1. **Unconstrained `delta_load` actively INVERTS `c_pres_phys` on Class II!**
   - Live Step-1,000 proof: on `HLA-DRB1*01:01`, Flu HA `PKYVKQNTLKLAT` beats poly-Asp `DDDDDDDDDDDDD` on `c_pres_phys` by **`+5.33` logits** (`-0.70` vs `-6.03`), yet `delta_load = pres - phys` adds **`-3.73`** to Flu HA and **`+2.76`** to `DDDDDDDDDDDDD`, flipping `surface_presentation` to `-4.43 < -3.27`!
   - Why `V6_v4` (`1:99 II = 96.2%`) didn't suffer this: `V6_v4` enforced `pres_residual_l2_weight = 0.02` + bounded `delta_load`, forcing presentation to stay anchored to `c_pres_phys`!
2. **`K = 4` soft-NMS center proposal + Class II `span = 7.52` clipping `P9`:**
   - Class I gets exact termini pinning (`kappa_n=2.81, kappa_c=2.46`) from Step 1, whereas open-groove Class II (`15–22mers`) loses exact 1-residue register resolution to `K=4` soft-NMS center-averaging and shrank `span` to `7.52` (clipping P9).
3. **Aggressive `k_hard_final = 8` from `hard_pool = 64`:**
   - Our own `v4.10` HNM ablation proved blind top-k PU mining degrades Class II monotonically (`k_hard=0 > 4 > 6`).
4. **Class II starvation inside 11 simultaneous families (`1,848` rows/step):**
   - `aff_qII` dropped to `~2%` of batch rows and `elut_II` positives to `~3.5%` (vs `G_geom_attn_base`'s focused 3-family batch where `aff_qII > aff_qI` and `elut_II > elut_I`), plus `elution_I` and `elution_II` share one FAMO bucket.

---

## 3. Clean, Prioritized V8.7 Fix Spec (Preserving `IC50 I = 75.1%`, `CD8+ = 86.3%`, `10/10` Causality!)

### Tier 1 — High-Impact Silent Bugfixes (Zero Architectural Risk)
1. **Hydrate `grooves_on_same_chain` in `ensure_4domain_mhc()`** ([data/ectodomain.py](file:///Users/iskander/code/presto/data/ectodomain.py)): fill `resolved.grooves_on_same_chain` when `None` (fixes `100% None` across all `7.49M` MHC rows!).
2. **Fix prefixed `ctx.interventions` parsing & sign** ([data/biology_sequences.py](file:///Users/iskander/code/presto/data/biology_sequences.py) + [models/presto_v8.py:1810-1824](file:///Users/iskander/code/presto/models/presto_v8.py#L1810-L1824)): parse `transfection:` / `transduction:` (`+1.0` overexpression!), `knockout:` / `knockdown:` / `inhibitor:` (`-1.0` loss/inhibition!), and `inhibitor:proteasome` → `PSMB5/8/9/10` + add `IL2` to `biology_sequences.json`. Unlocks all **`848,257`** silently dropped intervention rows (esp. `255k` `HLA-DM` & `51k` `CIITA` Class II contrasts!).
3. **Bound & L2-regularize `delta_load` (`pres_residual_l2_weight = 0.02`) + fix `delivery="peptide"` bias** ([models/presto_v8.py](file:///Users/iskander/code/presto/models/presto_v8.py), [training/train_v8.py](file:///Users/iskander/code/presto/training/train_v8.py)): prevent `delta_load` from inverting `c_pres_phys` on Class II (`PKYVKQNTLKLAT` vs `DDDDDDDDDDDDD`) and prevent non-presentation `preformed_pmhc` rows from biasing `delivery="peptide"` presentation negative.
4. **Populate `coreceptor_docking` in `predict_panel()`** ([models/presto_v8.py](file:///Users/iskander/code/presto/models/presto_v8.py)): compute standard `CD8`/`CD4`/`NKG2A`/`NKG2C`/`KIR*` docking scores inside `predict_panel()` (currently always `{}`).
5. **Fix `tcr_a/b` sensitivity + add held-out paired-TCR VAL probe:** Increase paired TCR batch sampling (`16 → 48`), ensure `tcr_infonce` supervises the live `tcr_response` / `tcr_binding` path with strong gradient into `_LocalizedTCRAttention` (not drowned by `z_bind + z_coreceptor`), and add a held-out paired-TCR & CDR3-shuffle probe to `val_trajectory.jsonl`.
6. **Wire `tcell_context_mapping.py` provenance hydration on load** (already exists in `data/tcell_context_mapping.py`!) so `culture_protocol`, `in_vivo_exposure`, `apc_context` stop being `0%` populated.

### Tier 2 — Class II Q0 Core & Training Fixes (Closing `1:99 II` & `asII`)
1. **Dense Shift-Equivariant Contiguous Window Scan in `_GrooveParameterizedCoreAttention`** ([models/presto_v8.py](file:///Users/iskander/code/presto/models/presto_v8.py)): replace `K = 4` soft-NMS center averaging with parallel evaluation of **all 1-residue shifts** `s = 0..S-1` (zero IMGT, zero hardcoded 9-mer slicer; closed Class I grooves still pin `[0, L-1]` identically, open Class II grooves score every frame via exact Boltzmann `logsumexp`!).
2. **Groove-conditioned localized pocket routing:** condition `core_groove_gate` on `g_ctx_u`, read `slot_mod` from localized `g_grid` (no 1/90 `DRB1` dilution), and gently center Class II `w0` near `8.0` (9-residue core `P1..P9`, preventing `span=7.52` P9 clipping).
3. **Class-aware decoy & batch hygiene (restoring what worked in `v4.10` & `G_geom_attn_base`):**
   - Cap Class II `k_hard_final = 2` (or `0` during first 50% of steps; keep `k_hard` gentle on Class I too) and set `parent_length_fraction = 1.0` on Class II elution bags.
   - Split `elution_I` and `elution_II` in Protected-Core FAMO + boost `n_aff_qii` & mono-allelic Class II warmup + same-locus Class II `allele_swap` negatives (`DRB1` vs `DRB1` with identical `HLA-DRA`!).
   - Add direct Q1 enzyme cleavage contrast (e.g. trypsin `K/R` vs chymotrypsin/proteasome) + Q1 protease VAL check.

### Tier 3 — Upstream Hitlist Data Gaps (Cannot Learn Without New Curated Metadata)
1. **Continuous physical assay metadata (`pH`, `T`, `time`, `salt`, `conc`):** Currently `42 / 34 / 0 / 0 / 0` rows in v12.
2. **Source protein expression (`TPM`) & subcellular localization:** Currently `0` TPM rows and `16` localization rows.
3. **Thermal `tm` (`0` rows) & kinetic `koff` (`45`) / `kon` (`34`)**: Either ingest more `tm`/`koff`/`kon` datasets from Hitlist/literature, or mark `tm` as aliased/coupled to `td50` and `koff` anchored to `ln(2)/half_life` until enough direct measurements exist!
4. **Explicit `coreceptor` field on `wave10_q5_nk_receptors.parquet`** (`NKG2A`, `NKG2C`, `KIR2DL1/2/3`, `KIR2DS1/2`, `KIR3DL1/S1` instead of `"unknown"`).
