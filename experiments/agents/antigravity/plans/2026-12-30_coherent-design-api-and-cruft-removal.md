# Spec: Coherent Presto Design-Parameter API & Legacy Cruft Removal

**Date:** 2026-12-30  
**Branch:** `feat/tensor-collation-and-lab-digestion`  
**Goal:** Replace the sprawling 79-flag flat `PrestoV8Config` and 194-parameter `run_presto_v6` runner with a coherent, stage-organized, minimal design API (`PrestoConfig` + `TrainConfig`) where modern Presto V9 physics are always-on defaults, dead Wave A–L cruft is deleted, and **100% of Wave L2 / P / M1 / M2 / D / F checkpoints remain `strict=True` loadable**.

---

## 1. Diagnosis of Current Sprawl

Auditing all 16 Wave L2 / P / M1 / M2 / D / F experiment configs (`experiments/2026-12-29*`, `2026-12-30*`) against `models/v8_config.py` (79 fields) and `scripts/runplz_presto_v6.py` (194 params):

1. **16 dead / defeated / superseded cruft knobs** (0 modern runs use them, yet they carry ~180 branches + dead submodules across `models/`, `training/`, `scripts/`):
   - `interaction_mode` (`concat_ffn`, `hadamard_proj`, `gated_add_hadamard` → always `add_proj`)
   - `q0_arch` (`sliding_softpocket` + dead `groove_beta_mlp` → always `sliding_softpocket_fixed`, physical $\beta = \ln 10$)
   - `readout_mode` (`shared_film`, `binding_mlp` + dead `binding_readout_mlp` → always `split_linear`)
   - `n_core_slots` (hardcoded to `9` in `PrestoV8.__init__`, config value ignored)
   - `enable_identity_heads` + `species_vocab` (`identity_heads` has 0 callers after progressive curriculum removal)
   - `topology_split_presentation` + `pres_wt_delta_bound_open` (superseded by `openness_gated_pres_ctx`)
   - `openness_gated_direct_bilinear` (never used)
   - `topology_gated_stab_offset` (`stab_head_emb_open` / `stab_head_bias_open`, never used)
   - `wide_flank_conv` (`_WideFlankConv`, never used)
   - `recog_peptide_tcr_surface` + `recog_pep_surface_bound` (`recog_pep_aa_emb` / `recog_pep_proj`, superseded by `core_relative_recognition` + `tcr_pep_surface_mode`)
   - `nonspecific_binding_kd_nm` + `pres_kd_nonbinder_cap` (superseded by `langmuir_occupancy`)
   - `noisy_or` bag aggregation mode (never used)
   - `mixed_affinity_dispersion` (`mixed_affinity_log_var_delta`, defeated in Wave M1 `M0a`)
   - `enable_teacher_heads` / `teacher_names` / `teacher_kd_offset_bound` + `TeacherAssayHeads` + `training/teacher_distill.py` (0 runs across all 16 campaigns; pure zero-sidecar Presto does not distill external teachers)
   - `coupled_boltzmann_kd` + `boltzmann_em_energy` + `register_free_energy_mode != "occupancy_weighted_pocket_energy"` (always `occupancy_weighted_pocket_energy`; `boltzmann_kd_residual_bound` controls exact vs bounded residual)
   - `groove_grid_mode="resample"` + `groove_grid_per_chain` (every Wave L–F run uses IMGT `binding_groove` / `imgt_*`)

2. **18 always-on V9 architectural invariants still defaulting to `False`** (forcing `WAVE_L_BASE_ARGS` to pass 150 lines of boilerplate flags on every launch):
   - `use_groove_cross_chain_sa=True`, `use_topology_embedding=True`
   - `detach_q5_upstream=True`, `distinct_binding_assay_heads=True`, `topology_gated_aff_offset=True`
   - `use_dual_processing=True`, `anchor_pinned_bulge=True`, `unified_register_priors=True`
   - `q5_tcr_kir_rim=True`, `direct_pocket_bilinear=True`, `physical_mz_im=True`
   - `thermodynamic_half_life_anchor=True`, `recog_supply_anchor=True`, `openness_gated_pres_ctx=True`
   - `separate_lab_digestion=True`, `use_ms_biophys_protocol=True`, `separate_nk_head=True`
   - `presentation_binding_model="langmuir_occupancy"`
   - Verified: **6/6 campaigns** (`Wave L2`, `Pos-Enc 250`, `Wave M1`, `Wave M2`, `Wave D`, `Wave F`) have **100% of all 18 invariants enabled**.

---

## 2. Target Coherent Simple API

### A. Model Design API (`models/v8_config.py`, exported from `presto.models`)

One clean frozen `PrestoConfig` (with `PrestoV8Config = PrestoConfig` alias) structured into **6 biological/architectural stage configs** (**24 real active design parameters**, all defaulting to modern Presto V9 = Wave F `F0` / `M1a`):

```python
@dataclass(frozen=True)
class BackboneConfig:
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1024
    d_ctx: int = 128
    dropout: float = 0.1
    pos_encoding: str = "rope"          # "rope" | "sinusoidal"
    conformer_kernel_size: int = 0      # 0 | 3 | 5
    use_qk_norm: bool = False
    use_rmsnorm: bool = False

@dataclass(frozen=True)
class BindingConfig:
    groove_grid_mode: str = "binding_groove"  # "binding_groove" | "imgt_groove87" | "imgt_surface98" | "imgt_core72"
    pfr_pos_mode: str = "default"             # "default" | "exp_decay_hbond"
    groove_3d_contact_bias: bool = False
    direct_bilinear_rank: int = 16
    kd_residual_bound: float = 0.0
    half_life_residual_bound: float = 0.45
    thermal_anchor: bool = False
    thermal_residual_bound: float = 15.0
    groove_topology_dropout_p: float = 0.15

@dataclass(frozen=True)
class ProcessingConfig:
    mechanistic_erap: bool = False
    erap_max_precursor_ext: int = 8
    flank_window: int = 12

@dataclass(frozen=True)
class PresentationConfig:
    bag_agg_mode: str = "logmeanexp"          # "logmeanexp" | "logsumexp" | "bag_locus_logsumexp"
    register_preserving: bool = True
    wt_delta_bound: float = 1.5
    loading_half_max_kd_nm: float = 500.0

@dataclass(frozen=True)
class MassSpecConfig:
    encoder_mode: str = "dedicated"           # "dedicated" | "shared_rope_adapter" | "shared_rope_adapter_detach_fly"
    charge_dropout_p: float = 0.25

@dataclass(frozen=True)
class RecognitionConfig:
    core_relative: bool = True
    tcr_surface_mode: str = "default"         # "default" | "core_rel_surface" | "core_rel_surface_physchem"
```

Top-level `PrestoConfig`:
- Fields: `backbone`, `binding`, `processing`, `presentation`, `mass_spec`, `recognition` (+ optional `groove_grid_slots`, `q5_rim_slots` internal canonical slot tuples for exact serialized provenance).
- Convenience constructors:
  - `PrestoConfig()` → modern V9 `M` anchor (`M1a` / `F0`)!
  - `PrestoConfig.preset("S" | "M" | "L" | "XL", **overrides)` → clean scale preset + flat or nested overrides!
  - `PrestoConfig.from_dict(d)` → transparently accepts **both** new nested dicts **and** every historical flat Wave L2/P/M1/M2/D/F checkpoint `model_config` dict (mapping legacy keys like `sequence_pos_encoding`, `dedicated_ms_encoder` + `ms_encoder_mode`, `thermodynamic_thermal_anchor`, `register_preserving_presentation`, `core_relative_recognition`, `tcr_pep_surface_mode`, `boltzmann_kd_residual_bound`, `half_life_kinetic_residual_bound`, `pres_wt_delta_bound`, `loading_half_max_kd_nm_init`, `use_mechanistic_erap_module`, and ignoring retired cruft keys!).
  - `PrestoConfig.to_dict()` → serializes clean nested dict (plus `from_dict(cfg.to_dict()) == cfg` round-trip invariant).
- **Zero-churn compatibility properties** on `PrestoConfig`: read-only `@property` delegates for core attributes (`d_model`, `n_layers`, `n_heads`, `d_ff`, `d_ctx`, `dropout`, `groove_grid_mode`, `bag_agg_mode`, `ms_encoder_mode`, `pfr_pos_mode`, `tcr_pep_surface_mode`, `sequence_pos_encoding`, `register_preserving_presentation`, `core_relative_recognition`, `thermodynamic_thermal_anchor`, `use_mechanistic_erap_module`, etc.) AND flat-kwarg construction helper `PrestoConfig.from_flat(...)` / backward-compatible `__init__` or `PrestoV8Config` so existing callers migrate cleanly without silent bugs.
- **Checkpoint `strict=True` Compatibility Guarantee:**
  - `clean_v8_state_dict()` in `models/v8_priors.py` strips retired vestigial parameter prefixes (`"groove_beta_mlp."`, `"identity_heads."`, `"_orig_mod."`) cleanly, so **every Wave L2 / P / M1 / M2 / D / F checkpoint** loads with `strict=True` and matches exact numerical outputs (`<1e-6`)!

### B. Training Recipe API (`training/train_config.py` + `scripts/runplz_presto_v6.py`)

Group the remaining active training hyperparameters into 4 clean frozen dataclasses (all defaulting to modern V9 `muon_adamw` + `wsd` + `50:1 shared-bank` + `uncapped` + `multipass` + `tensor_collation`):
1. `RunConfig` (run name, Hitlist dir, steps, batch size, eval cadence, seed, resume/warm-start, compile/SDPA)
2. `OptimizerConfig` (`muon_adamw`, lr, warmup, `wsd`, decay frac, beta2, bilinear lr mult/wd, muon momentum/lr mult)
3. `SamplingConfig` (shared bank `50:1`/`8` hard/`56` size/`500` disjoint sets, fast peptide MS batch size, aux cadence, flank dropout, source expression toggle, predicted restriction toggle, exact ligand epoch, max reference year)
4. `LossWeightsConfig` (active loss & regularizer weights + optional indirect MS/assay weights)

And delete all retired CLI flags (~60 dead/always-on flags removed from `runplz_presto_v6.py` + collapse `training/wave_base_args.py` from 150 lines to concise V9 overrides)!

---

## 3. Execution Steps & Verification Gates

1. **Step 1 — Close Out Phase 4.4a:** Inspect & fix any failing tests from `task-6488` (`./test.sh -q`), re-verify `./lint.sh` + `./test.sh -q`, and commit Phase 4.4a as a clean green checkpoint.
2. **Step 2 — Delete the 16 Dead Cruft Knobs & Freeze the 18 Always-On V9 Invariants in `models/` & `training/`:**
   - Remove dead `groove_beta_mlp`, `identity_heads`, `TeacherAssayHeads` + `training/teacher_distill.py`, `binding_readout_mlp`, `shared_film` readout, non-`add_proj` `InteractionNode` modes, `_WideFlankConv`, `topology_split_presentation`, `openness_gated_direct_bilinear`, `topology_gated_stab_offset`, `recog_peptide_tcr_surface`/`recog_pep_proj`, `nonspecific_binding_kd_nm`/`pres_kd_nonbinder_cap`, `noisy_or`, `mixed_affinity_dispersion`, `effector_interact`, `resample` groove grid, and all 18 dead `False` V8.0 branches.
   - Add `"groove_beta_mlp."` and `"identity_heads."` stripping in `clean_v8_state_dict()`.
3. **Step 3 — Implement Structured `PrestoConfig` (`6` Stage Sub-Configs) & `PrestoConfig.preset()` / `from_dict()` / `to_dict()`:**
   - Replace flat 79-field `PrestoV8Config` with coherent 6-stage `PrestoConfig` (`PrestoV8Config` alias) and update `models/`, `data/`, `training/`, `inference/`, and `scripts/`.
   - Add comprehensive unit tests proving: nested construction, presets (`S`/`M`/`L`/`XL`), `.with_updates()`, exact `to_dict()`/`from_dict()` round-trip, legacy flat Wave L2/M/D/F checkpoint `from_dict()` + `strict=True` loading, and live Wave F config compatibility.
4. **Step 4 — Organize Runner / Training Config (`training/train_config.py`, `scripts/runplz_presto_v6.py`, `training/wave_base_args.py`):**
   - Introduce `TrainConfig` (`RunConfig`, `OptimizerConfig`, `SamplingConfig`, `LossWeightsConfig`, `model: PrestoConfig`), slim `scripts/runplz_presto_v6.py` CLI by removing ~60 retired/always-on boilerplate flags, update defaults to modern V9, and slim `training/wave_base_args.py`.
5. **Step 5 — Full Verification & Wave F Check:**
   - Run `PYTHON=/Users/iskander/code/shared-virtual-env/bin/python ./lint.sh` (0 errors/warnings) + full `PATH="/Users/iskander/code/shared-virtual-env/bin:$PATH" ./test.sh -q` (100% green).
   - Check live Wave F GCP runs (`F0`–`F7`) and report exact LOC shrinkage, new clean API cheatsheet, and Wave F status.
