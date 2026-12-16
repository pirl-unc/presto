# Presto V8.5c — 2-Tier Protected-Core Multi-Epoch Convergence (`bs=512`, `full_corpus`, `H100!`)

- **Experiment ID:** `2026-12-15_2230_antigravity_presto-v85c-protected-core-h100`
- **Date:** 2026-12-15
- **Agent:** `antigravity`
- **Requested Modal GPU:** `H100!` (`NVIDIA H100 80GB HBM3`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Test Split Policy:** Canonical `TEST` strictly sealed (`test_accessed = False`). `use_thymic_tolerance = False`. Zero IMGT tables, zero hardcoded 9-mers, zero `mhc_class` labels in Q0.
- **Committed Architecture (`V8.5b` frozen):** `PrestoV8(q0_arch="poly_grid_geom_attn", interaction_mode="add_proj", readout_mode="split_linear")` — localized 64-slot `g_grid` predicts 7 smooth physical groove geometry parameters (`kappa_n`, `kappa_c`, `w0`, `gamma_short`, `gamma_long`, `bulge_center`, `bulge_flex`), driving `K=4` shift-equivariant contiguous core + bulge-warped `M=10` ordered slots (with contiguous `h_span_mean` skip) + exact-zero-at-pinned N/C-PFR windows.
- **Key Step-2 Convergence Upgrades:**
  1. **2-Tier Protected-Core FAMO (`--protected-core-famo`):** Exact capped-simplex projection in `training/famo.py` guarantees `>=80%` gradient budget on the 5 primary benchmark pillars (`elution [0.30..0.48]`, `affinity [0.22..0.36]`, `stability [0.08..0.18]`, `tcell [0.06..0.15]`, `processing [0.03..0.09]`) and caps the 6 auxiliary Wave 10 mechanistic families (`yeast_continuous`, `apc_contrast`, `ms_detect`, `quant_abundance`, `nk_receptor`, `docking`) at `<=20%` combined — directly eliminating the `2-3x` core-task starvation observed in V8.4.
  2. **Core-Heavy `bs=512` `full_corpus` Batch Mix (`H100!` full occupancy):** Every optimizer step trains on `128` Cls I MS + `128` Cls II MS (85% length-matched decoys + `k_hard=4` HNM) + `72` Cls I quant IC50 + `82` Cls II quant IC50 + `41` clean stability + `36` T-cell + `16` PDB crystal boundaries + lean high-signal Wave 10 shards + `24x20` pure-Q0 `allele_swap` groups per class.
  3. **500-step Eval + Preemption-Proof Checkpointing:** Evaluates full Part B 1:99/1:999, isolated IC50/HL74/T-cell, Q1 direct cleavage, cross-species, Groove Geometry Interpretability Audit, and native Codex Gate 4 mechanistic audit every `500` steps with immediate `last.pt` Modal volume sync for seamless multi-epoch continuation (`6k -> 12k -> 20k`).
- **Runs:** Launching `V85c_protected_core_M` (`M_5.3M`) and `V85c_protected_core_L` (`L_15M`) detached on Modal `H100!`.
