# Presto V9: Visible Binding Registers, Pure Register-Gradient Levers, and Calibrated Teacher Assay + Register Heads

**Date:** 2026-12-23
**Branch:** `feat/v9-generalizing-v13`
**Data & Embargo Contract (LOCKED):** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (`imgt_core72` / `imgt_surface100` zero-overflow frames), canonical `TEST` strictly sealed (`test_accessed = False`), zero `run_id` tables, zero inference sidecars, zero runtime provenance enrichment.
**Compute Target:** Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, PyTorch `>=2.9` for native `torch.optim.Muon`).

---

## 1. CPU Forensics Motivation (Pre-Design Audit)

Before editing a single line of code, we audited `F1_core72_adamw`, `F5_surf100_muon`, and `F7m_boltz_muon` on (a) 151 X-ray PDB Class II complexes (original + `+5 random AA` N/C decoy flanks) and (b) 244 unseen held-out Class II validation binders (`affinity-validation.parquet`, `IC50 <= 500 nM`, `len >= 11`) scored with `NetMHCIIpan-4.3` (`Core_Rel >= 0.80`), plus a full Hitlist `v13` monoallelic Class II nested-set census:

| Checkpoint | PDB Orig Top-1 | PDB `+5rand_N` / `+5rand_C` | Unseen VAL Agree (`±1`) | Unseen VAL `H/Hmax` (`top1_p`) | `DRB1` (n=204) | `DRB3/4/5` (n=40) |
|---|---:|---:|---:|---:|---:|---:|
| Untrained init | `12.6%` | `27.8%` / `21.9%` *(+4A)* | — | — | — | — |
| `F1_core72_adamw` | `99.3%` | `94.7%` / `95.4%` | `83.6%` (`91.8%`) | `0.557` (`0.567`) | `86.3%` | `70.0%` *(DRB5 `47.8%`)* |
| `F5_surf100_muon` | `99.3%` | `96.7%` / `99.3%` | `87.3%` (`92.2%`) | `0.485` (`0.627`) | `89.2%` | `77.5%` *(DRB1*13:02 `58.3%`)* |
| `F7m_boltz_muon` *(cap=0.75 + legacy div)* | `99.3%` | `92.1%` / `98.7%` | `83.6%` (`92.6%`) | **`0.364` (`0.715`)** | `82.8%` | **`87.5%` (+10.0 pp!)** |

**Four actionable findings:**
1. **Visibility blind spot:** `_SlidingRegisterBindingHead.forward` computes exact `reg_w`, `e_cand`, `starts`, `lens`, and `boltzmann_fe`, then discards them — `V8Prediction`, `predict_panel()`, and `PrestoV9Unified` never expose the predicted binding core, offset, or posterior distribution. (Also caught an `ema_state_dict["shadow"]` unwrapping bug in `PrestoV9Unified.from_checkpoint`.)
2. **Blurry register posteriors & weak secondary-locus gradients without Boltzmann coupling:** On unseen VAL Class II binders, `F5` leaves `~37%` softmax weight smeared onto non-winning registers (`H/Hmax = 0.485`) and drops to `77.5%` on `DRB3/4/5`. `F7m`'s first-order Boltzmann coupling cut `H/Hmax` (`0.485 -> 0.364`) and lifted `DRB3/4/5` `+10.0 pp` (`77.5% -> 87.5%`) and `HL74` to `128.7%`, but `boltzmann_kd_residual_bound=0.75` choked Class I `IC50` (`82.3%` pure `q0`). Setting `boltzmann_kd_residual_bound=0.0` (unbounded additive `readout_mu + boltzmann_fe`) keeps full first-order EM gradients with zero Class I cap.
3. **Massive unused wet-lab register data inside Hitlist v13:** `elution_ms_positives_cls2.parquet` contains **`74,162` monoallelic Class II nested-set clusters (`386,320` peptides, `68,714` exact-substring sister pairs across `100` alleles!)** — 100% pure wet-lab proteolysis-protected register supervision completely unused so far (`nested_consistency_weight` was `Kd`-only and never wired into `runplz_presto_v6.py`, and `core_align` only used blurry `pos_w` instead of exact candidate-register log-likelihood).
4. **IM/RT flatline cause:** Protected-Core FAMO capped `ms_detect` to `<= 2.5%` weight even though `ms_backbone` (`dedicated_ms_encoder=True`) shares zero parameters with `Q0`/`Q1`/`Q3`/`Q5`. An explicit `ms_physics_direct_weight` removes the throttle with zero interference to binding/presentation/T-cell heads.

---

## 2. Design Specification

### 2.1 First-Class Visible Binding Register Output (`models/presto_v8.py`, `inference/v9_unified.py`)
1. **`_SlidingRegisterBindingHead.forward` & `_GrooveParameterizedCoreAttention.forward`:**
   - Return `reg_info` in `q0`:
     - `cand_pair_ids` (`LongTensor[C]`), `cand_starts` (`LongTensor[C]`), `cand_lens` (`LongTensor[C]`)
     - `cand_energies` (`FloatTensor[C]`), `cand_log_probs` (`FloatTensor[C]`, exact differentiable `log_softmax(-beta * e_cand)`), `cand_probs` (`FloatTensor[C]`)
     - Per-pair summary tensors `(n_pairs,)`: `reg_entropy`, `reg_norm_entropy`, `cand_counts`, `top1_start`, `top1_len`, `top1_prob`, `top1_energy`
2. **Decoder helper `decode_binding_register(peptide, q0_out, pair_idx, *, top_k=5)`:**
   - Returns JSON-serializable dict: `core`, `core_start`, `core_end`, `core_len`, `core_prob`, `core_energy`, `boltzmann_fe`, `register_entropy`, `register_norm_entropy`, `n_flank`, `c_flank`, `pos_occupancy`, `candidates` (top-k sorted list of `{core, start, end, len, prob, energy}`).
3. **API exposure across all 3 interfaces:**
   - `V8Prediction.binding_register: dict[str, Any] | None = None`
   - `PrestoV8.predict_panel()` -> `panel["binding_register"]`
   - `PrestoV9Unified` (`inference/v9_unified.py`):
     - Fix `from_checkpoint()` to load `model_state_dict` first and overlay `ema_state_dict["shadow"]` (`strict=False` for fixed sinusoidal `pos_enc.pe` buffers).
     - Register `"binding_register": "offset_0based"` in `V9_OUTPUT_UNITS` & `_REQUIRES_MHC`.
     - Add `metadata: dict[str, Any] = field(default_factory=dict)` to `Answer`; `"binding_register"` returns `value = float(core_start)` and full `metadata = binding_register` dict.
     - Add convenience `PrestoV9Unified.predict_register(sample, *, top_k=5) -> Answer`.

### 2.2 Pure Binding-Register Gradient Levers (`models/presto_v8.py`, `training/train_v8.py`, `data/arrow_pool.py`, `scripts/runplz_presto_v6.py`)
1. **Unbounded Coupled Boltzmann Free Energy:** `coupled_boltzmann_kd=True`, `boltzmann_kd_residual_bound=0.0`.
2. **Exact Candidate-Register Log-Likelihood (`core_align`):**
   - When `q0["reg_info"]` is present:
     - Exact core `(s0, s1)` (`is_crystal=True` or exact `core_len` match): exact negative log-likelihood `-cand_log_probs[match]` (fallback to span log-marginal if no exact candidate length exists) plus `0.2 * (-log pos_w[s0:s1].sum())`.
     - Wider nested-set span `[s0, s1]`: exact log-marginal likelihood `-logsumexp(cand_log_probs[contained_in_span])` over all candidates `(start >= s0) & (start + len <= s1)`.
3. **Zero-RAM Wet-Lab Nested-Set Sister-Pair Sampler + Shifted-Register KL (`data/arrow_pool.py`, `training/train_v8.py`):**
   - `ArrowNestedSetSampler` indexes monoallelic Class II `elut_ii` in one pass, storing compact `np.int32` arrays `(short_row_idx, long_row_idx, shift_offset)` (`~68,714` exact-substring pairs across `100` alleles, `< 3 MB RAM`), with allele-balanced (`sqrt` power `0.5`) sampling so mega-alleles don't crowd out DQ/DP/DRB3/4/5!
   - `compute_v8_nested_consistency_loss(model, sister_pairs, *, register_kl_weight=1.0, kd_weight=1.0)`:
     - Asymmetric stop-grad `Kd` consistency: `smooth_l1(kd_long, kd_short.detach(), beta=0.25)`
     - Asymmetric stop-grad shifted-register KL: for every candidate `(s, l)` of `short_pep` matched to `(s + delta, l)` of `long_pep`, minimize `-sum_{(s,l)} p_short.detach()(s,l) * log_p_long(s + delta, l)` (normalized over matched mass `>= 0.5` so short/long boundary edge cases stay exact).
4. **Annealed Binder-Only Register Entropy Regularization (`binder_reg_entropy_weight`):**
   - Applied ONLY on confirmed strong binders (`IC50/Kd/EC50 <= 500 nM`, `qualitative_binding >= 0.5`, positive MS elutions `value >= 0.5`) with `K_pair >= 2`, linearly ramped from `0 -> binder_reg_entropy_weight` over steps `[0.25*T, 0.60*T]` so early motif discovery stays uncollapsed while late training sharpens bimodal posteriors.
5. **Unthrottled MS Physics Loss (`ms_physics_direct_weight`):**
   - Adds `ms_physics_direct_weight * loss_ms_detect` directly onto `total` when `dedicated_ms_encoder=True`, unblocking `ms_backbone` RT/IM convergence with zero gradient leakage into `Q0`/`Q1`/`Q3`/`Q5`.

### 2.3 Calibrated External Teacher Assay + Register Heads (`training/teacher_distill.py`, `models/presto_v8.py`, `training/train_v8.py`, `scripts/build_teacher_distill_shard.py`)
1. **Strict Two-Track Hygiene:**
   - `Presto-V9-Pure` (`enable_teacher_heads=False`, `teacher_distill_weight=0.0`): default, zero teacher params, zero external data.
   - `Presto-V9-Distilled` (`enable_teacher_heads=True`, `teacher_distill_weight > 0.0`): opt-in auxiliary heads ONLY during training (standalone inference uses canonical `Q0`–`Q5` heads with zero external predictors).
   - Every shard & experiment entry explicitly records `teachers` and `license_tier` (`permissive_apache_mit` for `mhcflurry_2`/`pepsickle`, `academic_dtu` for `netmhcpan_4_2`/`netmhciipan_4_3`, plus IEDB overlap disclosure).
2. **Causal Latent Attachment (`TeacherAssayHeads` in `models/presto_v8.py`, instantiated only when `enable_teacher_heads=True`):**
   - **`Q0` Binding Affinity (`ba_log10_nm`):** `pred = canonical_kd + bound * tanh(teacher_kd_offset[t](z_mhc))` (`bound = 1.0 log10(nM)`, zero-init!) supervised with Smooth-L1 (`beta=0.25`) + within-allele pairwise ranking.
   - **`Q0` Binding Register (`core_start`, `core_len`, `core_rel`):** Direct exact candidate-register CE `-cand_log_probs[match]` weighted by `core_rel` (only on predicted binders `el_rank <= 5.0` or `ba_log10_nm <= 3.7`, skipping `inverted == True`).
   - **`Q1` Processing (`proc_prob`):** Strictly MHC-free `readout(z_proc_cyto, teacher_proc_emb[t])` with soft-target BCE (for `mhcflurry_2` processing and `pepsickle` cleavage).
   - **`Q4` Eluted Presentation (`el_prob`):** Strictly attached at `Q4` `row_obs_mu` (NEVER `Q3` surface presentation!) via positive-monotonic affine calibration `softplus(a_t) * row_obs_mu + b_t` with soft-target BCE, isolating external EL MS-bias from `Q3`.
3. **Embargoed Train-Only Shard Builder (`scripts/build_teacher_distill_shard.py`):**
   - Samples stratified train-split `(peptide, allele)` pairs across Class I & II binding/elution (targeting rare/underperforming DRB3/4/5, DQ, DP, HLA-C, and non-human alleles too), **strictly screens every peptide through `ClassSeparatedProtectedIndex` (`test_accessed = False`, zero VAL/TEST overlap)**, runs local `netMHCpan-4.2`, `netMHCIIpan-4.3`, `mhcflurry-2.5`, and/or `pepsickle`, and saves a compact Parquet shard + JSON receipt with full provenance & embargo audit.

---

## 3. Experimental Plan — Modal `H100!` Tier-1 Fast Screen (`M11M`, `1,500` steps)

**Image Upgrade:** Update `scripts/runplz_presto_v6.py` Modal image to PyTorch `>=2.9` (`pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime` or `debian_slim`+`torch>=2.9`) so native `CompositeMuonAdamW` runs on Modal `H100!`.

Strict single-factor arms against frozen pure anchor **`R0_anchor`** (`imgt_core72`, `M_5.3M` `11.7M`, `CompositeMuonAdamW + WSD`, `F3_cleanfluor` `topology_gated_aff_offset=True`, `ms_physics_direct_weight=0.25`, `1,500` steps on Modal `H100!`, `~45 min / ~$3/arm`):

| Arm | Track | Single Factor Varied vs `R0` | Hypothesis Tested |
|---|---|---|---|
| **`R0_anchor`** | Pure | Frozen baseline (`imgt_core72` + `Muon+WSD` + `F3_cleanfluor` + `ms_phys_direct=0.25`) | Combines proven Wave 5 winners (`F1`+`F5`+`F3`) + fixes IM/RT flatline |
| **`R1_boltz_unbounded`** | Pure | `+ coupled_boltzmann_kd=True, boltzmann_kd_residual_bound=0.0` | Tests first-order EM Boltzmann `Kd` gradients WITHOUT `F7m`'s `0.75` Class I choke |
| **`R2_nested_reg_kl`** | Pure | `+ nested_consistency_weight=0.15, nested_register_kl_weight=1.0` (68.7k real Class II sister pairs) + `use_crystal_registers=True, core_align_weight=0.10` | Tests pure wet-lab shift-invariant register + `Kd` transfer across 100 Class II alleles |
| **`R3_binder_ent`** | Pure | `R1` + annealed `binder_reg_entropy_weight=0.03` | Tests whether binder-only entropy sharpening reduces `H/Hmax` and lifts `1:99/1:999 II` + `IC50 II` |
| **`R4_distill_netmhc`** | Distilled *(Academic DTU)* | `R1` + calibrated `NetMHCpan 4.2` + `NetMHCIIpan 4.3` (`BA` + `Core`/`Of`/`Core_Rel` + `EL`) train-only teacher heads (`weight=0.25`, `cosine_decay`) | Quantifies end-to-end gain of teacher assay + register distillation vs pure `R1` across all 6 tasks + register accuracy |

Every arm evaluates: canonical 6-task `% SoTA` + `1:999 I/II` + `RT unseen` / `IM` + `XSp` + **zero-shot PDB & unseen-VAL Class II register accuracy**, with permanent per-example `val_predictions.npz` dumps for paired bootstrap 95% CIs.
