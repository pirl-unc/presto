# Plan: All-Atom Monomer Peptidoform Representation, Cross-Modality Sharing & Matched ±PTM Supervision

- **Date:** 2026-12-27
- **Tracking Issue:** [pirl-unc/presto#281](https://github.com/pirl-unc/presto/issues/281)
- **Scope / Scheduling:** Non-blocking for standalone `v15` (`Wave I`); Phase 1 (`Axis A` canonical sharing & `AllAtomResidueEncoder` canonical parity) can be tested immediately alongside or right after `Wave I`, while Phase 2 (`Axis B` & matched ±PTM supervision) activates as soon as Hitlist exposes ProteomeTools PTM / PROSPECT PTMs and endogenous ±PTM LC-MS/TIMS pairs.
- **Core Scientific Principles:**
  1. Treat canonical amino acids, post-translational modifications (PTMs), and non-canonical residues as **true first-class equals** (no closed-world 20-AA lookup table or hand-maintained PTM ID table).
  2. Enforce a strict **causal immunology boundary** between **pre-elution biological PTMs** (present in the MHC groove & TCR interface) and **post-elution proteomics sample-prep chemistry** (`Carbamidomethyl`/IAA, `TMT`, `iTRAQ`, `SILAC` — present ONLY in Stage-4 MS).
  3. **Test every architectural assumption under strict single-factor ablations** on both **matched-step** and **matched-dollar** `H100!` budgets — specifically **Axis A** (cross-modality representation sharing vs. MS gradient interference) and **Axis B** (unique-monomer pooling vs. cross-residue local/peptide all-atom attention).

---

## 1. Exact Code Seams in `PrestoV8` Today

Peptide amino-acid tokens currently enter [models/presto_v8.py](../../../models/presto_v8.py) at four independent `nn.Embedding(21, ...)` sites (plus physical mass calculation):

| Site in `PrestoV8` | Current Module | Role | Exact Upgrade Seam |
|---|---|---|---|
| **Peptide & TCR trunk** | `self.encoder` (`SequenceEncoder`, `vocab_size=21`) | Stage 1 Binding (`G1`/`G3`), Stage 3 Presentation, Stage 5 TCR/NK | Replace token embedding with `AllAtomResidueEncoder` (or `LocalAllAtomPeptideEncoder`) using **pre-elution biological monomer sequence** |
| **Stage 4 MS trunk** | `self.ms_backbone` (`SequenceEncoder`, when `dedicated_ms_encoder=True`) + `self.ms_seq_encoder` MLP | RT, TIMS `1/K0` (CCS), MS flyability, MS intensity | Feed **full MS monomer sequence** (biological PTMs + post-elution tags like `Carbamidomethyl`/`TMT`); test Axis A sharing (`P0`–`P3`) |
| **Physical `m/z` IM head** | `self.im_phys_head` (`_PhysicalIonMobilityHead`) | Exact gas-phase `m/z` & charge `z` physics for TIMS `1/K0` | Compute exact monoisotopic peptide mass directly from monomer catalog (`sum(monomer_mass) + H2O`) — exact `m/z` for every PTM (`+79.966 Da` phospho, `+304.207 Da` TMT16, `+57.021 Da` CAM) |
| **MHC groove / flanks / ERAP** | `q0_imgt_aa_emb`, `groove_surface_encoder.aa_emb`, `flank_aa_emb`, `erap_kinetics.aa_emb` | MHC pocket slots, processing cleavage, ERAP trimming | Keep separate in `P0`–`P2`; test unifying MHC/TCR/flank residue chemistry under the same `AllAtomResidueEncoder` in `P3` |

Meanwhile, `data/hitlist_v2_loader.py` and `data/arrow_pool.py` **already carry `peptide_proforma`** in `provenance` across `v15` tables, and `data/modular.py:766` currently guards `if self.provenance.get("modifications"): raise ValueError(...)` — giving us a clean single gate to lift when PTM mode is enabled.

---

## 2. Architecture & Data Components

### Component 1 — Deterministic Monomer Graph Catalog & ProForma Parser (`data/monomer_graphs.py`)
1. **Input syntax:** Standard HUPO-PSI **ProForma** strings (`[Acetyl]-M[Oxidation]S[Phospho]K[TMT6plex]C[Carbamidomethyl]R`), falling back cleanly to unmodified canonical 20-AA strings when `peptide_proforma` is absent.
2. **Offline monomer graph construction (zero runtime RDKit dependency during GPU training):**
   - Build and version a compact JSON/NPZ monomer graph catalog (`data/monomer_graphs_v1.npz` + builder script) from **wwPDB CCD + UniMod + RDKit**:
     - Covers all 20 canonical AAs, all 21 ProteomeTools/PROSPECT PTMs (`Phospho S/T/Y`, 12 Lys acylations/methylations/`GlyGly`, Arg mono/di-methylation & `Citrullination`, `Hydroxyproline`, `Tyr-nitration`), common endogenous/prep modifications (`Met-Ox`, `Deamidation`, `Cysteinylation`, `Carbamidomethyl`, `N-term Acetyl`, `Pyro-Glu`, `TMT6/10/11/16/18`, `iTRAQ`, `SILAC`), and N/C-terminal capped monomers.
     - Also supports **on-the-fly RDKit fallback** at inference for truly novel unseen SMILES/UniMod PTMs.
   - **Per-atom node features (`F_node ≈ 28`):**
     - Element one-hot (`C, N, O, S, P, F, Cl, Br, I, Se, other`),
     - Hybridization (`sp, sp2, sp3`), aromaticity, ring membership, formal charge at pH 7.4 (explicitly separating `Arg-Cit` `0` from `Asn-Deam` `-1` and `Arg` `+1`), implicit H-count (H-bond donors), Gasteiger partial charge, chiral tag (`unassigned / R / S`),
     - **Backbone geometry flags:** `is_N`, `is_CA`, `is_C`, `is_O`, `is_nterm_cap`, `is_cterm_cap`, and **`bond_hops_from_CA`** (`0..12`, normalized + sinusoidal/bucketed) encoding exact side-chain reach from the peptide backbone into MHC pockets and TCR CDR3 loops.
   - **Per-bond / pair edge features (`F_edge ≈ 16`):**
     - Covalent bond order (`single, double, triple, aromatic, non-bonded`), conjugation, in-ring flag,
     - **3D ETKDG canonical conformer pairwise distance `d_ij` RBF** (AF3/Boltz `ref_pos` trick: 1 deterministic conformer per monomer gives exact `Cα → distal tip` reach and side-chain volume in Å).
   - **Exact monoisotopic mass** stored per monomer for `_PhysicalIonMobilityHead`.
3. **Pre-elution vs. post-elution causal sanitizer:**
   - Explicit deterministic classifier `MOD_TIMING_CLASS`:
     - **`pre_elution_biological`:** `Phospho`, `Citrullination`, `Deamidation`, `Cysteinylation`, `Acetyl`, `Methyl/Dimethyl/Trimethyl`, `Ub-GlyGly`, `Succinyl/Malonyl/Crotonyl/Propionyl/Butyryl/Formyl/Lactoyl`, `Hydroxyproline`, `Nitrotyrosine`, `Pyro-Glu`, `Glycan`, biological `Oxidation`.
     - **`post_elution_prep`:** `Carbamidomethyl` (IAA), `TMT*`, `iTRAQ*`, `SILAC` heavy labels (`Label:13C/15N`).
   - Every `Observation` produces **two aligned length-$L$ monomer-ID views** (identical pointer whenever no post-elution tag is present):
     - `bio_monomer_ids` (post-elution tags stripped back to unmodified parent residue) → **Stages 1, 2, 3, 5 (Binding, Processing, Presentation, TCR/NK)**.
     - `ms_monomer_ids` (all biological + post-elution tags retained) → **Stage 4 (MS RT, TIMS `1/K0`, Flyability, MS2)**.

---

### Component 2 — `AllAtomResidueEncoder` (`G_mono`) vs. `LocalAllAtomPeptideEncoder` (`G_local_atom`) (`models/all_atom_residue.py`)

#### Variant `G_mono` — Unique-Monomer Graph Encoder (~100k params, target `<0.3 ms/step`)
- Runs a 3-layer **Atom Graph Transformer** (attention biased by covalent edge + 3D `d_ij` RBF) over ONLY the **`U` unique monomer graphs present in the current batch** (`U ≈ 20–60` even at `bs=1024` / `~12,000` residue tokens).
- **4-Zone Pooled Residue Readout → `E_monomer [U, d_model]`:**
  1. Backbone zone (`N, CA, C, O` + N/C-term caps),
  2. Proximal side-chain zone (`1–3` hops from `Cα`),
  3. Distal tip zone (`≥4` hops from `Cα`),
  4. Global attention + sum pool (total volume, net charge, polarity).
- Embeds all `B × L` peptide tokens via a single `E_monomer[monomer_ids]` gather.
- **Warm-start option from `v15`:** Fit `AllAtomResidueEncoder` via MSE to `v15`'s trained 20 canonical AA vectors in ~5 seconds at initialization (or train from scratch in `v16`).

#### Variant `G_local_atom` — Local Cross-Residue / Peptide-Level All-Atom Context
- Directly tests whether unique-monomer pooling misses **cross-residue atom-level chemistry** (e.g., adjacent `pS–R/K` intramolecular salt-bridge compaction in TIMS `1/K0`, N-term `[Acetyl]` + P1 interaction, `X–Pro` cis/trans sterics, or multi-PTM crowding within `|i - j| <= 2`):
  - **Design `G_local_atom`:** Build per-peptide atom sequences (capped at `max_atoms_per_pep ≈ 220` for peptides `L <= 20`, with covalent peptide-bond edges `C_i — N_{i+1}` connecting consecutive monomers!).
  - Run **2 layers of local windowed atom attention** (attending across each residue's own atoms + immediate `±1` or `±2` neighboring residues' atoms, `O(N_atoms · W_atom)` rather than `O(N_atoms^2)`!), then pool each residue's updated atoms via the same 4-zone readout into `H_pep [B, L, d_model]`.
  - Feed `H_pep` into the exact same downstream `SequenceEncoder` / `Pairformer` / `ms_seq_encoder` so **`G_mono` vs. `G_local_atom` is a clean 1-factor architectural comparison**!

---

### Component 3 — Matched ±PTM Peptide-Only Supervision (`data/ptm_delta_pairs.py`, `training/ptm_delta_objectives.py`)

Once Hitlist exposes ProteomeTools PTM (`PXD009449`) / PROSPECT PTMs (`~838k` unmodified + `~307k` Multi-PTM + `~714k` TMT) and endogenous ±PTM LC-MS/TIMS cohorts:
1. **Matched `(base_seq, base_seq + PTM)` Pair Index:**
   - Group within-run / within-study / calibrated-iRT observations sharing the exact same canonical base sequence (and same charge `z` for TIMS `1/K0`) with differing `peptide_proforma`.
   - Enforce **strict peptide-level AND PTM-family holdouts**:
     - Standard peptide-disjoint `val` split (I/L-collapsed) across all seen PTMs, PLUS
     - **Leave-One-PTM-Out (LOPO) zero-shot validation split** holding out entire modification classes from training (specifically: `pThr` while keeping `pSer`/`pTyr`; `Arg-Citrullination` while keeping `Asn-Deamidation` & `Arg-Methyl`; `Tyr-Nitration`; and `Lys-Crotonylation` while keeping `Lys-Acetyl`/`Lys-Propionyl`).
2. **Nuisance-Cancelling Delta Objectives (outside FAMO, fixed regularizer weight, async CPU prefetcher):**
   - **Matched `ΔiRT` Huber + deadbanded sign/rank loss:** supervises `(pred_rt(pep_ptm) - pred_rt(pep_base))` against `(rt_ptm - rt_base)` — analytically cancelling base-peptide hydrophobicity and chromatographic gradient offset!
   - **Matched `Δ(1/K0)` / `ΔCCS` Huber loss (matched charge `z`):** isolates exact steric volume expansion vs. intramolecular compaction (`pS–R` salt-bridge folding).
   - **Optional `ΔMS2` neutral-loss / proton-affinity head** if PROSPECT MS2 spectra are exposed in Hitlist.
   - **Matched biological-PTM pMHC binding/elution pairs** (when unmodified vs. phospho/citrullinated binding or elution pairs exist for the same allele): directly tests transfer from MS `ΔiRT`/`ΔCCS` into MHC pocket energy.

---

## 3. Experimental Plan: Two-Stage Strict Single-Factor Ablations

Every comparison follows `AGENTS.md` three-tier rigor (`H100!`, sealed canonical `TEST`, `test_accessed = False`, `val_predictions.npz` paired bootstraps, matched-step AND matched-dollar learning curves).

### Stage 1 — Immediate Canonical Pre-Screen on `v15` (Zero Hitlist Blocker, `1,000` steps × `bs=1024`, `H100!`)

We do **not** need to wait for PROSPECT PTMs in Hitlist to test **Axis A** (cross-modality sharing) and **`AllAtomResidueEncoder` canonical parity + throughput**:

| Arm | Single Factor Changed | Question Answered | Cost (`H100!`) |
|---|---|---|---|
| **`P0_anchor`** | Frozen `v15` winner (`G1` or `G3`, `dedicated_ms_encoder=True`, separate `nn.Embedding(21, d)`) | Baseline speed, VRAM, and All-14 `% SoTA` | `~$6` (`~1.5h`) |
| **`P1_shared_allatom`** | Replace both peptide `nn.Embedding(21, d)` tables with **1 shared `AllAtomResidueEncoder`** (`G_mono`, independent `encoder` vs. `ms_backbone`) | (1) Canonical parity vs. `nn.Embedding(21, d)`, (2) `<2%` H100 latency verification, (3) chemistry-only cross-modality transfer | `~$6` (`~1.5h`) |
| **`P2_shared_trunk`** | `P1` + **shared higher-capacity peptide `SequenceEncoder`** (`dedicated_ms_encoder=False`, bump shared peptide encoder `2 → 4` layers + lightweight MS/Binding adapters) | Does sharing a higher-capacity peptide trunk across Binding/TCR + RT/IM/Flyability boost rare alleles, stability, and TCR — or cause Stage-4 MS interference? | `~$7` (`~1.7h`) |
| **`P2b_shared_trunk_msdetach`** | `P2` + detach `bulk_observation` / flyability gradients before shared trunk (keep **only** physical `RT` + `TIMS 1/K0` gradients flowing into shared trunk!) | Separates clean physical chemistry supervision (`RT`/`CCS`) from noisy MS flyability / sample-bias gradients! | `~$7` (`~1.7h`) |
| **`P3_universal_allatom`** | `P1` + extend shared `AllAtomResidueEncoder` to **MHC groove slots, TCR chains, and processing flanks** | Does placing peptide + MHC pockets + TCR CDR3 in one unified atomic-chemistry space improve cross-species (`Cattle`/`Chicken`/`Pig`) & unseen-allele transfer? | `~$6.50` (`~1.6h`) |

*(Note: `Wave I`'s `I4_shared_enc` already tests bare `dedicated_ms_encoder=False` on `v15` even before implementing `AllAtomResidueEncoder`, giving an immediate preview of `P2` vs. `P0`!)*

### Stage 2 — Post-Hitlist ±PTM Benchmark (`PROSPECT PTMs` + Endogenous ±PTM + Biological PTM pMHC)

Once Hitlist exposes ProteomeTools/PROSPECT PTMs + endogenous ±PTM pairs, take the **Stage-1 Axis-A winner** and run the full **Axis-A × Axis-B** ±PTM screen (`1,500` steps × `bs=1024`, `H100!`, with Tier-2 `3,000`-step validation for winners):

| Arm | Single Factor | What It Tests |
|---|---|---|
| **`PTM0_discrete_ctrl`** | Discrete expanded PTM token table (seen PTMs only) | Reference upper bound on *seen* PTMs & lower bound (`0` generalization) on held-out LOPO PTMs |
| **`PTM1_chem_delta`** | `e_AA + Δe_PTM(formula + pH74 RDKit descriptors)` | Tests compositional `AA + delta` baseline vs. unified all-atom graph |
| **`PTM2_G_mono`** | Unified **`AllAtomResidueEncoder` (`G_mono`)** + Stage-1 winning sharing tier | Primary unified all-atom monomer hypothesis (`<0.3 ms/step`) |
| **`PTM3_G_local_atom`** | **`LocalAllAtomPeptideEncoder` (`G_local_atom`)** (same sharing tier, `±2` residue atom window + peptide-bond edges) | Tests whether cross-residue atom attention beats `G_mono` on adjacent/multi-PTM `ΔCCS`/`ΔiRT` (`pS–R` compaction, `N-term`, `X–Pro`) on **matched-step AND matched-dollar** curves |
| **`PTM4_no_delta_loss`** | `PTM2_G_mono` **without** matched `(base, base + PTM)` delta losses (single-row RT/IM only) | Proves how much nuisance-cancelling matched ±PTM pairs contribute to zero-shot & biological PTM pMHC transfer |

---

## 4. Quantitative Decision Gates & Kill Criteria

1. **Throughput & Memory Gate (Axis B):**
   - `G_mono` must stay within **`<= 2%` step-time overhead** and **`<= 1 GB` VRAM delta** vs. `P0_anchor` on `H100!`.
   - `G_local_atom` is only promoted over `G_mono` if it delivers a **statistically significant (paired bootstrap 95% CI > 0) gain on matched-dollar** (not just matched-step!) multi-PTM / adjacent-PTM `ΔCCS` or biological PTM pMHC binding.
2. **Zero Canonical Regression Gate (Stage 1 & Stage 2):**
   - Must match or beat `P0_anchor` on unmodified `v15` `IC50 I/II`, `1:99`/`1:999`, `Exp HL I`, `Jappe Tm`, `CD8+`/`CD4+`, `XSp`, `RT`, and `IM` (no paired-bootstrap regression > `1.0 pp` on any primary benchmark).
3. **Post-Elution Causal Invariance Gate (Hard Unit + Eval Assert):**
   - Adding `C[Carbamidomethyl]` or `TMT16` to any peptide must produce **exact `0.0` delta** on MHC binding (`log10_kd`), stability (`t_half`, `Tm`), processing, presentation, and TCR/NK outputs, while accurately shifting Stage-4 `iRT` and `1/K0`.
4. **Leave-One-PTM-Out (LOPO) Zero-Shot Gate (Stage 2):**
   - Must achieve strong positive `ΔiRT` and `ΔCCS` Spearman on completely held-out PTM families (`pThr`, `Arg-Citrullination`, `Tyr-Nitration`, `Lys-Crotonylation`), strictly outperforming `PTM0_discrete_ctrl` and demonstrating electrostatic separation between `Arg-Citrullination` and `Asn-Deamidation`.
5. **Cross-Modality Transfer Gate (Axis A):**
   - `P1` / `P2` / `P2b` / `P3` only wins if matched-dollar held-out metrics improve on **both** ±PTM pMHC transfer AND low-data canonical slices (rare MHC alleles, stability, cross-species) without destabilizing Stage-1 `IC50` calibration (`P2b` explicitly guards against MS flyability gradient contamination if `P2` shows interference).

---

## 5. Risks & Mitigations

- **Risk 1: MS flyability gradients corrupting a shared peptide trunk (`P2`).**
  - *Mitigation:* `P2b_shared_trunk_msdetach` explicitly separates clean physical chemistry supervision (`RT` + `TIMS 1/K0`) from noisy bulk/elution flyability gradients via `.detach()` on flyability-only losses before the shared trunk.
- **Risk 2: Overfitting canonical 20 AAs in `AllAtomResidueEncoder` (`G_mono` memorizing 20 points instead of smooth chemistry).**
  - *Mitigation:* Keep `AllAtomResidueEncoder` compact (`~100k` params, LayerNorm + dropout `0.1` + weight decay `0.05` on atom weights), verify smooth chemical geometry via LOPO zero-shot `pThr` / `Cit` / `NitroTyr` holdouts, and test canonical-20 AA leave-one-out similarity probes (`ASP↔GLU`, `PHE↔TYR↔TRP`, `ILE↔LEU↔VAL`).
- **Risk 3: Dynamic graph collation overhead on CPU prefetcher (`G_local_atom`).**
  - *Mitigation:* Pre-compile all monomer atom/edge tensors in `data/monomer_graphs.py` as fixed contiguous NumPy/PyTorch buffers indexed by integer `monomer_id`; CPU collation stays pure NumPy integer array indexing (zero RDKit or Python graph loops per batch).
- **Risk 4: Post-elution vs. biological ambiguity on `Met[Oxidation]` / `Asn[Deamidation]`.**
  - *Mitigation:* Treat `Carbamidomethyl`/`TMT`/`iTRAQ`/`SILAC` as strictly `post_elution_prep` (`0` in biology), `Phospho`/`Cit`/`K-Ac`/`K-Me`/`K-GG`/`Glycan`/`N-term Acetyl` as `pre_elution_biological`, and expose an explicit sample-level handling flag (or dropout) for ambiguous `Met-Ox`/`Deamidation` so biological deamidation (e.g., celiac gliadin `Q→E` / `N→D` deglycosylation!) is preserved when annotated as biological while artifactual oxidation is cleanly handled.
