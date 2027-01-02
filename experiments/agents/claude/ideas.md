# Claude Ideas

Use this file for rough experimental hypotheses and brainstorms.

- Keep items short.
- Promote actionable items into `todo.md`.
- Promote non-trivial items into `plans/`.

## Dual-head architecture: independent quant + qual heads with shared encoder

**Date**: 2026-03-13
**Context**: Emerged from distributional BA heads v1/v2 experiments (EXP-11). Fine-grained distributional bins (HL-Gauss, Two-Hot) don't beat MHCflurry regression. The insight: instead of distributing over continuous IC50 bins, separate quantitative and qualitative measurements into independent heads.

**Architecture**:
```
encoder(pep, mhc) → h (shared latent)
h → quant_head (+ quant_assay_emb) → IC50       [trained on quantitative data]
h → qual_head  (+ qual_assay_emb)  → pos/neg    [trained on qualitative data]
```

**Key points**:
- Qualitative assays (ELISPOT, multimer staining) aren't "imprecise IC50" — they're fundamentally different measurements needing their own assay embeddings and decoder
- Both losses backprop through shared encoder; qualitative task acts as auxiliary regularizer enriching `h` with abundant qualitative data
- No explicit dependency between predictions — coupling is through shared encoder
- Quant → qual is thermodynamically correct (IC50 determines binding status), but independent-given-h is cleanest and avoids DAG complexity
- Qualitative data is abundant — this could significantly increase effective training data
- Follow-up variant to test: qual logits passed as features to quant decoder (qual → quant coupling), useful if encoder is small

**Relation to v1/v2 findings**:
- D1-affine collapsed because target depended on parameters (self-referential optimization)
- D2-logit works but doesn't beat regression (~0.015 Spearman gap)
- K=16 bins is the sweet spot for distributional heads — very coarse bins work as well as fine ones
- MHCflurry additive regression remains best point predictor (Spearman ~0.81)
- Gaussian and Quantile heads are competitive (~0.795 and ~0.792) and provide uncertainty for free

## Unified All-Atom Monomer Graph Peptidoform Representation (Post-`v15`, [pirl-unc/presto#281](https://github.com/pirl-unc/presto/issues/281))

**Date**: 2026-12-27
**Goal**: Make canonical amino acids, PTMs, and non-canonical residues **true first-class equals** (inspired by AF3 / Boltz / PepLand) without any closed-world 20-AA lookup table or atom-level $O(N_{\text{atoms}}^2)$ slowdown, trained on matched ±PTM LC-RT / TIMS-CCS / MS2 pairs (ProteomeTools PTM / PROSPECT PTMs + Hitlist LC-MS/TIMS) and transferring directly to MHC binding, processing, and TCR recognition.

**Core representation (`AllAtomResidueEncoder` — zero AA ID lookup table)**:
- Every residue monomer — canonical (`ALA`, `SER`, `ARG`, ...) AND modified (`SEP` phospho-Ser, `TPO` phospho-Thr, `PTR` phospho-Tyr, `CIR` citrulline, `ALY` acetyl-Lys, `M3L` trimethyl-Lys, `MSO` Met-sulfoxide, `HYP` hydroxy-Pro, N-term capped monomers, glycans, D-AAs, drug haptens) — is represented uniformly as its **all-atom heavy-atom molecular graph** (wwPDB CCD / UniMod + RDKit canonical monomer SMILES + optional 1-conformer 3D ETKDG pairwise atom distances `d_ij`).
- **Per-atom node features**: element (`C,N,O,S,P,halogens,Se`), hybridization, aromaticity, ring membership, formal charge at pH 7.4, implicit H-count (H-bond donors), chiral tag (`R/S`), backbone anchor flags (`is_N`, `is_CA`, `is_C`, `is_O`, `is_nterm_cap`, `is_cterm_cap`), and **`bond_hops_from_CA`** (encoding exact side-chain reach from the peptide backbone into MHC pockets / TCR CDR3).
- **Per-bond edge features**: bond order / aromatic / conjugated / ring + 3D `d_ij` RBF (AF3/Boltz `ref_pos` geometry).
- **Multi-zone pooled residue readout (`~100k` params, 3-layer Graph Transformer / MPNN)**: pools backbone (`N,CA,C,O` + caps), proximal (`1–3` hops from `Cα`), distal tip (`≥4` hops from `Cα`), and global sum/attn into `e_monomer ∈ R^d`.
- **H100 runtime trick (<0.3 ms/step, zero throughput hit):** A batch of 1,024 peptides (`~12k` tokens) only contains `U ≈ 20–60` **unique monomer graphs**. Run `AllAtomResidueEncoder` once per unique monomer graph in the batch to synthesize `E_monomer [U, d]`, then gather `E_monomer[monomer_ids]` — exact same step cost as `nn.Embedding(21, d)`, with zero expressivity loss on canonical 20 AAs and true zero-shot chemical placement of any PTM (`SEP` born near `ASP`/`GLU`, `CIR` born near `GLN`, isomers & chirality natively separated).
- **Critical immunology boundary (Pre-elution vs. Post-elution chemistry):**
  - **Biological / in-vivo PTMs** (`Phospho`, `Citrullination`, `Deamidation`, `Cysteinylation`, `K-Ac/Me/Ub`, `N-term Acetyl`, `Pyro-Glu`, `Glycan`, biological `Met-Ox`) enter **both** Stage 1–3/5 (Binding/Processing/TCR) and Stage 4 (MS RT/CCS/Flyability).
  - **Post-elution sample-prep tags** (`Carbamidomethyl`/IAA, `TMT6/10/11/16/18`, `iTRAQ`, `SILAC`) use the modified monomer graph in **Stage 4 (MS RT/CCS/Flyability) ONLY** and the unmodified monomer graph in Stage 1–3/5 (preventing post-elution derivatization from leaking into the MHC groove or TCR).
- **Shared transfer seam & `v15` upgrade path:** Share `AllAtomResidueEncoder` across `self.encoder` (Binding/TCR) and `self.ms_seq_encoder` (RT/CCS/MS2), supervised by matched `(base, base + PTM)` contrast pairs (`ΔiRT`, `Δ(1/K0)`). To warm-start from a `v15` checkpoint later, distill/fit `AllAtomResidueEncoder` to `v15`'s 20 canonical AA vectors in ~5 seconds at init (or train from scratch in `v16`).
- **Explicit single-factor ablations to run (never assume without measuring!):**
  - *Cross-modality sharing (`P0`–`P3`):* `P0` separate AA tables & trunks vs. `P1` shared `AllAtomResidueEncoder` only vs. `P2` higher-capacity shared peptide backbone across Binding/TCR + MS RT/CCS/Flyability (checking cross-source transfer gains vs. MS-gradient interference) vs. `P3` universal `AllAtomResidueEncoder` across peptide + MHC groove + TCR + flanks.
  - *Atom granularity vs. H100 speed (`G_mono` vs. `G_local_atom`):* Benchmark unique-monomer graph pooling (`U ≈ 20–60` unique graphs/batch) against local cross-residue / peptide-level all-atom attention (e.g., adjacent `pS–R` salt bridges, multi-PTM compaction) on both **matched-step** and **matched-dollar** PROSPECT `ΔiRT`/`ΔCCS`, biological PTM pMHC, and H100 latency/VRAM.
