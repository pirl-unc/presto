# Presto

**Presto** (*Presto-Omni*) is a unified, pan-allele, pan-species mechanistic neural model of the cellular antigen-presentation and T-cell recognition cascade.

## Purpose

Instead of training disconnected black-box predictors for Class I vs. Class II binding, antigen cleavage, mass-spectrometry elution, and T-cell immunogenicity, Presto models the entire causal pathway inside **one shared sequence model** with explicit **Binding $\perp$ Processing $\perp$ MS Detectability** factorization. Assay chemistry and LC-MS/MS flyability artifacts (such as un-alkylated cysteine loss or protocol-specific detection bias) are absorbed into dedicated measurement heads so clean, protocol-invariant biological scores can be queried at inference.

## Data

Presto trains on a harmonized multi-assay corpus curated through `hitlist`, `mhcseqs` (`>=2.26.0`), and `mhcgnomes` spanning **11 immunological assay families**:

- **Purified pMHC Binding & Stability:** quantitative `IC50`, `EC50`, `Kd` (including Class II HT binding and 5-species non-human assays), `qualitative_binding`, Rasmussen SPA kinetic half-life (`t1/2`), thermal stability (`Td50`), and 151 3D Class II crystal registers.
- **Cellular MS Presentation & Perturbations:** mono- and multi-allelic human and non-human MHC-I/II immunopeptidomics (IEDB, HLA Ligand Atlas, Bergseng HLA-DQ, Meurer HLA-DP $\pm$ DM, Stopfer IFN-$\gamma$/palbociclib, and 42-PMID genetic/cytokine APM perturbations) plus Goldberg MAPP proteasomal degradomics.
- **LC-MS/MS Detectability & T-Cell Immunogenicity:** 4-protease Bekker-Jensen bulk proteomics (anchoring universal peptide MS flyability) and 15-track CD8+/CD4+ human T-cell immunogenicity.
- **Leak-Free Embargo:** exact + 8-mer + Hamming-1 `ProtectedIdentityIndex` across all validation splits; canonical `TEST` remains strictly sealed (`test_accessed = False`).

## Architecture (High Level)

See the [register-aware presentation diagram and parallel assay panel](register_presentation.md) for the opt-in architecture and its measurement contracts.

1. **Shared Sequence Encoder & 3D IMGT Groove Geometry:** encodes peptides (Class I whole peptide + overhangs; Class II 9-mer core + flanking regions) and 202-slot IMGT-aligned MHC grooves, paired with 46-slot 3D-verified (`NetMHCpan-34 ∪ NetMHCIIpan-34`) pocket cross-attention and an unblurred `9×46` `DirectPocketBilinearHead` over thermodynamic register pooling.
2. **Intrinsic Binding & Stability:** shared thermodynamic free energy $\Delta G(p, m)$ and stability barrier $\Delta G^\ddagger(p, m)$ (strictly invariant to cellular/APC context: `max |Δ| = 0.0`) mapped through factorized assay heads.
3. **Antigen Processing & Cellular Context:** multi-scale 12+6 AA `JunctionCleavageCNN` over source-protein flanks plus `SharedProcessingModule` conditioned on cell type, cytokines, knockouts/drugs, and continuous monotonic RNA `log(1+TPM)` expression (exact `0.0` cross-class bleed), aggregated over multi-allele bags via `power_norm (p=0.5)` MIL pooling.
4. **Decoupled MS Response & Staged T-Cell Recognition:** bulk-anchored `ms_response` separates LC-MS/MS detectability bias from biological presentation (`pres_no_ms`); `TCellStagedHead` combines no-flank pMHC supply, TCR-facing bulge propensity, and thymic self-tolerance across 15 CD8+/CD4+ tracks.

## Documentation & Reports

- [Experiment lineage & normalized SoTA trajectory](experiment_lineage.md) *(visual Dec 2026 retrospective across Eras 1–5 + canonical `experiment_log.md` guide)*
- [Current architecture, checkpoint decision and workflow](current_workflow.md)
- [Shared model and observation contract](modular_model.md)
- [Pinned corpus and protected presentation preparation](presentation_data.md)
- [Synthetic negative controls and biological counterfactuals](synthetic_negative_controls.md)
- [One training interface, migration and capability limits](unified_training.md)
- [CLI](cli.md) · [Study curation](study_curation_contract.md) · [Frozen Hitlist inputs](frozen_hitlist.md) · [Scoped proteomics inputs](scoped_proteomics.md) · [Repository inventory](repo_inventory.md)
