# Presto V8 Architecture Spec: Latent Chains, Interaction Nodes & Compositional Assay Readouts

- **Date:** 2026-12-14
- **Branch:** `feat/v6-unified-causal-presto`
- **Status:** Proposed Spec (Pre-Implementation & Interaction-Node Ablation)
- **Trigger:** User directive — audit ALL remaining hardcoded things, restore every way legacy `models/presto.py` was more general, and organize the entire model around **chains of latent vectors → interaction nodes → `z + e_assay → (μ, log σ²)` readouts**, with controlled experiments comparing interaction primitives for best gradient flow.

---

## 1. Exhaustive Audit of Remaining Hardcoded Structures (Even After V7)

| Remaining Hardcoded Item | Location in `models/presto_v6.py` | Why It Violates Generality | V8 Replacement |
|---|---|---|---|
| Closed-world gene/cytokine/cell/intervention/enzyme tuples (`DEFAULT_APM_COMPONENTS` 27, `DEFAULT_CELL_TYPES` 8, `DEFAULT_INTERVENTIONS` 5, `DEFAULT_ENZYMES` 9) + `c_val = -0.5/-1.0` | `:90-196`, `:1516`, `:1590` | Any new Hitlist CRISPR gene, protease (`legumain`, `erap2`), inhibitor, or cell line is **silently dropped** (`return ()`). | **Sequence-Grounded Physiological State Encoder (ZERO hashing!):** Every perturbed gene, protease, cytokine, and pharmacological inhibitor target is represented by its **canonical protein sequence** (UniProt/Ensembl, encoded via the shared `SequenceEncoder`!) × continuous perturbation/dose/expression modulation → `z_ctx` (exact `0.0` at WT). Transfers across paralogs (`ERAP1↔ERAP2`, `CTSS↔CTSL`, `TAP1↔TAP2`) and species orthologs! |
| Hardcoded dataset lists (`DEFAULT_YEAST_DATASETS`, `DEFAULT_QUANT_ABUNDANCE_DATASETS`) | `:247-258`, `:688`, `:2421` | Adding any new Hitlist dataset requires editing model code. | **Physically Factored Assay Output Type Spec (`e_output_type`):** Composed strictly from explicit physical measurement axes (observable quantity, assay preparation/mechanism/detector, buffer pH/temp/time, MS chemistry/fragmentation/analyzer, T-cell family/culture/APC readout) — zero hardcoded dataset lists and zero opaque hashes! |
| Hardcoded dataset-name `if` branches inside `forward_batch` (`ds == "wu_2019_lc_mrm"`, `row.source in ("deeptap...", "peters...")`) | `:3355`, `:3371` | Hardcodes 3 dataset IDs in model forward pass. | Route strictly from `Observation.endpoint` (`digest_observation` = pure Q1, `cellular_quantity:*` = calibrated surface Q3, `elution_quantity:*` = MS-observed Q3+Q4). |
| 15 ad-hoc scalar readout formulas & magic midpoints (`2.6`, `2.7`, `2.0`, `48.0`, `-2.0`, `-3.0`, `tm = a + b*hl`, `qual = temp*(cutoff - kd)`, `0.3 if fam == "cytotoxicity" else 0.1`) | `:684`, `:853-880`, `:1616`, `:2300`, `:2635-2670` | Forces rigid 1D affine/threshold relationships (e.g. `Tm` vs `t_1/2`), ignores per-assay measurement noise/variance, scatters calibration logic across 6 classes. | **One `HeteroscedasticAssayReadout(z_latent, e_assay) -> (μ, log σ²)`** across EVERY measurement! Learns both mean and aleatoric uncertainty per assay! |
| Hand-picked gradient-scale magic numbers (`0.08`, `0.05`, `0.25`) | `:1612`, `:2452`, `:2608`, `:2750` | Manual scalars instead of principled latent-chain + uncertainty-weighted multi-task flow. | Full latent-chain flow (`z_bind → z_pres → z_obs / z_recog`) + heteroscedastic `(μ, log σ²)` + unified FAMO (with optional ablation of soft gradient damping only if needed for stability). |
| Hardcoded architectural literals (`n_pockets=32`, `num_proc_latents=4`, conv kernels `(3,5,7,9,11)`, pos divisors `20.0`/`5.0`) | `:605-680`, `:1538` | Magic literals instead of clean `PrestoV8Config` parameters + normalized `[0, 1]` / Fourier positional encodings. | Move all structural dimensions to config; use continuous normalized + sinusoidal/Fourier positional encodings. |

---

## 2. Seven General Capabilities Restored From Legacy `models/presto.py`

| Legacy Capability (`models/presto.py`) | Dropped in `presto_v6.py`? | How V8 Restores It Cleanly |
|---|---|---|
| **1. Paired TCRα / TCRβ (`row.tcr_a`, `row.tcr_b`) for `tcr_binding` & `tcr_response`** (`:1325, :1475`) | Yes — never encoded! | Unified **Immune Receptor Interaction Node**: encodes ANY `(r1, r2)` pair — `TCRα/β`, `CD8αβ`, `CD4`, `NKG2A/C-CD94`, `KIR`, `LILRB1`, or `None` — into `z_receptor`, then `z_recog = Interact(z_bind, z_mhc, z_receptor)`! |
| **2. Groove cross-chain self-attention (`groove1 ↔ groove2`)** (`:1386-1392`) | Yes — encoded independently! | 1-layer cross-chain self-attention over `[groove1_tok, groove2_tok]` BEFORE `SoftStructuralPocketExtractor` so α1 and β1/α2 jointly form 3D pockets (critical for Class II HLA-DQ/DP αβ pairing!). |
| **3. Multi-junction source-protein MIL (`context.candidate_junctions`)** (`:4734-4768`) | Yes — ignored! | Encode all candidate `(source_n, source_c, n_term, c_term)` junctions in one batched Conv/Attn pass and logsumexp/attention-pool into `z_proc`! |
| **4. Biological cellular state vs. distinct assay output types** (`component_activity`, `cytokine_dose/duration` vs. `preparation pH/temp/time`, `acquisition`, `observation`, `ordinal_values`, `in_vivo_exposure`, `culture_protocol`, `apc_context`) (`:1478-1490, :4398-4509`) | Yes — all dropped (and in legacy `presto.py`, assay protocols were wrongly concatenated as inputs!) | **Strict causal split:** ONLY true cellular biology (`components`/`activity`, `cytokines`/`dose`/`duration`, `cell_type`, `source_expression`) enters `z_ctx` (Q1–Q3 biological input). ALL assay/protocol covariates (`preparation pH/temp/time`, `acquisition`, `observation`, `assay_method`, `ms_assay`, `culture_protocol`, `apc_context`, `tcell_track`, `in_vivo_exposure`) are **NEVER inputs to biological latents** — they solely define **distinct terminal output types `e_output_type`** in `HeteroscedasticAssayReadout(z_latent, e_output_type) -> (μ, log σ²)`. `ordinal_values` is strictly an output head, never an input! |
| **5. Open-ended `quantity_domains`** (`:1655-1665`) | Yes — replaced by hardcoded dataset tuples! | Any `pmhc_quantity:<domain>`, `cellular_quantity:<domain>`, `elution_quantity:<domain>`, `ms_quantity:<domain>`, `digest_quantity:<domain>` routes to its causal latent node + `e_assay(domain)`! |
| **6. Physical `grooves_on_same_chain` topology embedding** (`:1368-1374`) | Yes — omitted! | Optional zero-init embedding on physical chain topology (`single_chain` vs `heterodimer`, NOT a class label). |
| **7. Auxiliary self-supervised identity heads** (`mhc_pairing`, `tcr_pairing`, `mhc_species`, `tcr_species`, `peptide_source`) (`:1345-1356`) | Yes — omitted! | Optional lightweight output-only heads on shared `SequenceEncoder` states (strictly outputs, never inputs). |

---

## 3. Core Architectural Grammar: Latent Chains + Interaction Nodes + `z + e_assay → (μ, log σ²)`

### A. Causal Latent Chain (Strict Causal Isolation Preserved!)
1. **Shared `SequenceEncoder`** → token states & pooled embeddings for `peptide`, `MHC(groove1, groove2, stalk1, stalk2)`, `receptor(r1, r2)` (TCRα/β, CD8, CD4, NKG2A/C-CD94, KIR, LILRB1).
2. **`z_mhc`** (groove cross-chain SA → `SoftStructuralPocketExtractor` → `M_pockets [S, d]` + 4D stalk summary `z_mhc [d]`).
3. **`z_bind = BindNode(peptide_tokens, M_pockets)`** *(strictly isolated: ZERO flanks, cell context, KOs, or MS metadata!)*:
   - Reads out ALL intrinsic pMHC measurements via `AssayReadout(z_bind, e_assay) -> (μ, log σ²)`: `ic50`, `kd`, `ec50`, `kd_via_ic50`, `kd_via_ec50`, `qualitative_binding`, `pmhc_quantity:*` (continuous yeast display!), `half_life`, `koff`, `kon`, `tm`, `td50`!
4. **`z_proc`** (flank + peptide multi-scale encoder + `candidate_junctions` MIL, zeroed for `peptide`/`preformed_pmhc` delivery) & **`z_ctx`** (**Sequence-Grounded Physiological State Encoder** — ZERO hashing! Encodes perturbed APM genes, cytokines, and pharmacological inhibitor targets via their **real protein sequences** through `SequenceEncoder` × learned state/activity/dose/duration modulation, plus physiological cell-type state in the exact same latent space; ZERO assay/protocol/ordinal/T-cell-culture covariates; **exact `0.0` at WT**!):
   - `z_proc_ctx = Modulate_WT0(z_proc, z_ctx)` → reads out ALL Q1 processing/trimming/TAP/MAPP assays via `AssayReadout(z_proc_ctx, e_output_type) -> (μ, log σ²)` (with protease/transporter sequence embedding for `20S/i20S/CatS/CatL/TAP/ERAP1`!)!
5. **`z_pres = Modulate_WT0(Interact3(z_bind, z_proc_ctx, z_mhc), z_ctx)`** (Surface Presentation Interaction Node):
   - Reads out calibrated biological surface abundance (`cellular_quantity:*`, KO/chaperone log2FC contrasts, biological presentation score `Pres`) via `AssayReadout(z_pres, e_output_type) -> (μ, log σ²)`!
6. **`z_ms = MSNode(peptide_tokens)`** *(strictly MHC-free!)* & **`z_obs = Interact2(z_pres, z_ms)`** (MS Observation Interaction Node):
   - Pure MS detectability (`ms_response`, `ms_quantity:*`, `proteometools_ms1`): `AssayReadout(z_ms, e_output_type) -> (μ, log σ²)`!
   - Combined MS elution (`elution_observation`, `elution_quantity:*`): `AssayReadout(z_obs, e_output_type) -> (μ, log σ²)`!
   - Every MS protocol (`ms_assay` + `acquisition`/`observation` covariates) is a **distinct terminal output type `e_output_type`**, NEVER a biological input!
7. **`z_recog = Interact3(z_bind, z_mhc, z_receptor)`** *(strictly APC/processing-free!)* & **`z_effector = Interact2(z_recog, z_pres)`**:
   - Receptor binding / multimer / exogenous assays (`tcr_binding`, `pmhc_multimer`, `pmhc_quantity:nk_*`, exogenous T-cell, MHC×coreceptor docking): `AssayReadout(z_recog, e_output_type) -> (μ, log σ²)`!
   - Endogenous functional cellular assays (`tcell_response`, `tcr_response`, NK degranulation): `AssayReadout(z_effector, e_output_type) -> (μ, log σ²)`!
   - `tcell_track`, `culture_protocol`, `apc_context`, `in_vivo_exposure`, and `preparation pH/temp/time` are strictly **distinct terminal output types `e_output_type`** (simultaneously queryable from minimal biological inputs at inference time!), NEVER inputs into `z_bind`, `z_proc`, or `z_pres`! `ordinal_values` is strictly an ordinal output head, never an input!

### B. Interaction-Node Experiment Matrix (4 Deep-Learning Primitives Compared Head-to-Head!)
We will implement ONE clean `InteractionNode(d_in_list, d_out, mode=...)` supporting all 4 primitives and benchmark **gradient flow (per-module grad norms & Jacobian conditioning across all 6 stages), convergence speed, and held-out `% of Best External SoTA`**:

| Mode | Formula for `(u, v) → z_out` | Expected Gradient-Flow Behavior |
|---|---|---|
| `concat_ffn` | `LN(FFN(cat([u, v])))` | Stable linear gradients, weak multiplicative coupling (needs depth to model `u × v`). |
| `add_proj` | `s = W_u(u) + W_v(v); LN(s + FFN(LN(s)))` | Strongest additive gradient highway, zero explicit bilinear gating before FFN. |
| `hadamard_proj` | `p = W_u(u) ⊙ W_v(v); LN(p + FFN(LN(p)))` | Exact bilinear coupling, **risk of gradient starvation** when one input is near 0 (e.g., `z_proc = 0` in exogenous assays!). |
| `gated_add_hadamard` *(SwiGLU/DCN-v2 hybrid)* | `u'=W_u(u), v'=W_v(v); h = LN(u' + v' + W_m(SiLU(u') ⊙ v')); LN(h + FFN(h))` | **Best of both worlds:** unimpeded additive gradient highway (`u' + v'`) + exact 2nd-order multiplicative interaction (`SiLU(u') ⊙ v'`). |

---

## 4. Verification & Experimental Rollout Plan

1. **Phase 1 — Build `models/presto_v8.py` (clean standalone zero-sidecar module!)** implementing `CompositionalDescriptorEmbedder`, `InteractionNode` (all 4 modes), `HeteroscedasticAssayReadout` (`μ, log σ²`), groove cross-chain SA + `SoftStructuralPocketExtractor`, multi-junction MIL, unified `TCRα/β + NK + CD8/CD4` receptor node, and auxiliary identity heads.
2. **Phase 2 — Fast Controlled Interaction-Node Gradient-Flow Benchmark:**
   - Measure per-node gradient norms, gradient variance, and 1,000-step multi-modality validation accuracy across all 4 `InteractionNode` modes (`concat_ffn`, `add_proj`, `hadamard_proj`, `gated_add_hadamard`) on identical Wave 10 batches.
3. **Phase 3 — Full Wave 10 Scale-Up on Winner:**
   - Promote winning `InteractionNode` mode to controlled `M` (3k) and full-corpus `L` (6k–10k) runs, tracking `% of Best External SoTA` across all metrics + all 4 Codex Release Gates.
