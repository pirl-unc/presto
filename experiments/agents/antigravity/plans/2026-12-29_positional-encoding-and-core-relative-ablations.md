# Spec: Shift-Equivariant RoPE, Core-Relative Coordinates & 250-Step Ablations (2026-12-29)

## 1. Objective & Scientific Motivation

Evaluate four clean, opt-in architectural upgrades targeting positional encoding bias and downstream core-relative geometry on our G1 (`sliding_softpocket_fixed`) backbone, strictly as single-factor ~250-step ablations (`bs=4096`, `50:1` shared bank, `Langmuir/Hill` presentation loading, `--separate-nk-head`, `MSAssayLayer`) on GCP Flex-Start H100s, while consolidating all Presto GCP experiment storage into one structured bucket (`gs://presto-experiments-357760984037`).

Every option is **off / legacy-default by default** so existing checkpoints, tests, and Wave L Attempt 2 (`L0`–`L5`) remain bit-for-bit invariant.

## 2. Four Opt-In Architectural Options

### Option A: Shift-Equivariant `SequenceEncoder` (`--sequence-pos-encoding rope`, default `sinusoidal`)
- **Problem:** `SequenceEncoder` adds absolute N-terminal `SinusoidalPE(pos=0..L-1)` to every amino acid token before attention. For open-groove MHC-II peptides (12–25 mers where the 9-mer binding core starts anywhere from index 0 to index 12), baking N-terminal absolute position into residue states breaks translation equivariance across nested sets and forces the binding head to unlearn N-terminal index shifts.
- **Implementation (`models/encoders.py`, `models/presto_v8.py`):**
  - Add `pos_encoding: str = "sinusoidal"` (`"sinusoidal" | "rope"`) to `SequenceEncoder`.
  - When `pos_encoding == "rope"`: omit `SinusoidalPE` (apply dropout directly to token embeddings) and run `RoPETransformerEncoderLayer` blocks using our cached, `inference_mode(False)`-safe `apply_rope_1d` on `Q`/`K` inside `F.scaled_dot_product_attention`, preserving `ConformerConvModule`, `gradient_checkpointing`, and `torch.compile`.
  - Inject terminus awareness ONLY at terminus-anchored heads:
    - **Closed-groove Class I binding:** `_SlidingRegisterBindingHead` already injects openness-gated `DualTerminusEncoder` (`d_N, d_C, is_N, is_C, frac_N, frac_C, log L` gated to ~0 on open grooves and ~1 on closed grooves).
    - **MS physics (`ms_backbone`):** When `sequence_pos_encoding == "rope"`, `ms_backbone` uses RoPE attention PLUS a dedicated terminus-aware `DualTerminusEncoder` (at `openness = 0.0`, full N/C-terminus features for b/y-ions, basic N-term, and C-term tryptic K/R cleavage).
    - **Antigen processing:** Already operates on explicit cleavage junctions (`flank_conv`, `proc_proj`, `lab_digestion_head`, `erap_kinetics`).
    - **Open-groove Class II representations:** Receive ZERO baked N-terminal absolute coordinates!

### Option B: Core-Relative Flanking Coordinates in `PFRGrooveRimAttention` (`--core-relative-pfr-pos`, default `False`)
- **Problem:** `PFRGrooveRimAttention` currently collapses all N-flank residues into one exponential mean and all C-flank residues into one exponential mean, blurring the direct groove-rim H-bonding residues (**P-1**, **P-2**, **P10**, **P11**) with distal floppy overhangs (**P-3..P-5+**, **P12..P14+**).
- **Implementation (`models/binding_interfaces.py`, `models/presto_v8.py`):**
  - Add shared `CoreRelativePositionEncoder` (`20` discrete core-relative slots `{P-5+..P-1, P1..P4, Bulge, P5..P9, P10..P14+}` + `5` continuous coordinates `(log1p(d_left), log1p(d_right), log1p(bulge_excess), is_N_term, is_C_term)`).
  - Inside `PFRGrooveRimAttention` when `core_relative_pfr_pos=True`: extract **6 explicit core-relative flank templates** in one fused `layout.project` call (`P-1`, `P-2`, `P-3+` on the N-flank; `P10`, `P11`, `P12+` on the C-flank — zero `[C, L, d]` blowup!), add per-slot embeddings + presence/terminus/overhang features, and fuse via zero-initialized residual projections (`n_core_rel_fuse`, `c_core_rel_fuse`) into `(z_n_pfr, z_c_pfr)`.
  - Zero-initialized at Step 0 for smooth optimization parity.

### Option C: Register-Preserving Presentation & HLA-DM Editing (`--register-preserving-presentation`, default `False`)
- **Problem:** Collapsing all candidate registers into one pooled `z_bind` before Stage 3 hides per-register P1 stability and P-1/P10 flanking contacts from HLA-DM/HLA-DOA editing.
- **Implementation (`models/presto_v8.py`):**
  - In `_SlidingRegisterBindingHead.forward` (when `register_preserving_presentation=True`), extract compact top-$K_{\text{reg}} = 4$ registers per `(peptide, MHC)` pair (ranked by posterior weight `reg_w`, padded with `valid=False` when $<4$ registers exist):
    - `reg_cand_log_kd [N_pairs, K]` (exact per-register free energy in `log10(nM)`),
    - `reg_cand_valid [N_pairs, K]`,
    - `reg_cand_feat [N_pairs, K, d_reg]` (`d_reg = 64` linear projection of `[z_core_r, z_n_pfr_r, z_c_pfr_r, log1p(oh_n), log1p(oh_c), log1p(bulge_excess)]`).
  - In Stage 3 (`forward_batch` AND `forward_shared_bank_decoys`), compute per-register competitive occupancy + context-dependent editing delta (`delta_reg_wt` bounded + `delta_reg_ctx` exact 0 at WT via `ZeroAtWTContextModulator`, zero-initialized!), and combine with the single per-pair background floor $\pi_{\text{bg}}$ in log-space:
    $$\text{loading\_logit}(p, m, \text{ctx}) = \log\!\left(\sum_{k=1}^{K_{\text{reg}}} \mathbf{1}_{\text{valid},k} \, \theta_k \exp(\Delta_{\text{edit},k}) + \pi_{\text{bg}}\right) + b_{\text{basal}}$$
  - Preserves exact identity on 1-register peptides AND exact $\log(\pi_{\text{bg}}) + b_{\text{basal}}$ on non-binding decoys (zero decoy length inflation!).

### Option D: Core-Relative TCR & NK Recognition (`--core-relative-recognition`, default `False`)
- **Problem:** `nk_pep_attn` currently sees raw detached peptide residues without knowing which residues are P5/P6/P8 solvent-exposed contacts, and TCR recognition only queries localized TCR slots with pooled `z_bind` without attending directly to core-relative peptide residues (`P-1`, `P4–P8`, central bulge, `P10`).
- **Implementation (`models/binding_interfaces.py`, `models/presto_v8.py`):**
  - Compute exact posterior-expected per-residue core-relative features `[N_pairs, max_p, 25]` (`20` discrete slots `{P-5+..P-1, P1..P4, Bulge, P5..P9, P10..P14+}` + `5` continuous coordinates) inside `_SlidingRegisterBindingHead.forward` (vectorized via `index_add_` over candidate registers; strictly detached under `detach_q5_upstream=True` so Stage 5 recognition NEVER leaks gradients into Stage 1 binding/register geometry!).
  - Map `[N_pairs, max_p, 25] -> [N_pairs, max_p, d]` via `CoreRelativePositionEncoder`.
  - Add core-relative embeddings to detached peptide residue states for:
    1. **NK recognition (`nk_pep_attn`):** NKG2A/NKG2C/KIR directly see P5/P6/P8 contacts.
    2. **TCR & T-cell recognition (`tcr_pep_attn`, zero-init residual `tcr_pep_proj`):** Queried by `(z_tcr_b + z_cr_b)` over detached core-relative peptide residues in both `exogenous_tcell_rows` and `endogenous_tcell_rows`.

## 3. Fast ~250-Step Single-Factor Ablation Matrix (GCP Flex-Start H100, `bs=4096`, `50:1` SB)

Anchor = Wave L Attempt 2 `L0` recipe (`G1`, `bs=4096`, `50:1` shared bank, `Langmuir/Hill` presentation loading, `--separate-nk-head`, `MSAssayLayer`, Hitlist `v16` + inferred censoring), trained for **250 steps** (`eval_every=250`, ~30–40 min wall time, ~`$2–$3/arm`):

| Arm | Single Factor Varied | Key Targets to Watch |
|---|---|---|
| `P0` | Anchor (exact `L0` recipe at 250 steps) | Reference baseline |
| `P1` | `--sequence-pos-encoding rope` | MHC-II 0%-overlap BA, MHC-II 1:99 elution, PDB-102 registers, unseen-study RT/IM |
| `P2` | `--core-relative-pfr-pos` | MHC-II 0%-overlap BA, MHC-II 1:99 elution, PDB-102 Class II registers |
| `P3` | `--register-preserving-presentation` | MHC-II 1:99 elution, HLA-DM/HLA-DOA causality, APC perturbations |
| `P4` | `--core-relative-recognition` | NK NKG2A/NKG2C Spearman, CD8+ & CD4+ T-cell AUROC, paired TCR recognition |

All 5 arms will also be evaluated on our new `#289` MHC-II peptide-family validation panel (`artifacts/2026-12-29_peptide-family-validation-v16/`)!

## 4. Consolidated GCP Storage Architecture

Create ONE canonical regional bucket **`gs://presto-experiments-357760984037`** (`us-central1`, uniform bucket-level access, public-access-prevention):
- `shared/toolchain/` (`deps.tar`, `python-headers.deb`, `cpp-tools.tar`, `openmp.deb`)
- `shared/inputs/2026-12-29_v16-rebuilt/` (`inputs.tar`, manifests)
- `runs/2026-12-28_1800_codex_g1-v16-exact-1epoch/` (migrated from `gs://presto-g1-357760984037-20261228-ce8f`, then old bucket deleted)
- `runs/2026-12-29_1700_antigravity_wave-l-attempt2/` (migrated from `gs://presto-wave-l-357760984037-20261229` after `L0`–`L5` finish, then old bucket deleted)
- `runs/2026-12-29_1800_antigravity_pos-enc-core-rel-250step/` (new 250-step ablations launched directly here!)

## 5. Verification Plan
1. Unit tests in `tests/test_positional_encoding_and_core_relative.py`:
   - Shift-equivariance of RoPE `SequenceEncoder` (embedding a motif shifted inside a longer sequence preserves local attention geometry without N-terminal index drift).
   - Exact zero-at-Step-0 / backwards-compatibility when all 4 flags are off.
   - Core-relative 20-slot + 5-continuous coordinate math (exact P-1/P-2/P1..P4/Bulge/P5..P9/P10/P11 mapping on 9-mer, bulged 11-mer, and flanked 15-mer).
   - Register-preserving presentation: exact single-register identity, zero decoy length inflation across $K=1$ vs $K=4$ non-binders, finite gradients, parity between `forward_batch` and `forward_shared_bank_decoys`, and exact `0.0` perturbation delta at WT.
   - Core-relative recognition: strict `detach_q5_upstream` gradient isolation (zero gradient into Stage 1 binding / register heads from NK and TCR losses!).
2. `./lint.sh` + full `./test.sh`.
