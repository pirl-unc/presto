# Presto V8.5c — 2-Tier Protected-Core Multi-Epoch Convergence (`bs=512`, `full_corpus`, `H100!`)

- **Experiment ID:** `2026-12-15_2230_antigravity_presto-v85c-protected-core-h100`
- **Date:** 2026-12-15
- **Agent:** `antigravity`
- **Requested Modal GPU:** `H100!` (`NVIDIA H100 80GB HBM3`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Test Split Policy:** Canonical `TEST` strictly sealed (`test_accessed = False`). `use_thymic_tolerance = False`. Zero IMGT tables, zero hardcoded 9-mers, zero `mhc_class` labels in Q0.
- **Committed Architecture (`V8.5b` frozen):** `PrestoV8(q0_arch="poly_grid_geom_attn", interaction_mode="add_proj", readout_mode="split_linear")` — localized 64-slot `g_grid` predicts 7 smooth physical groove geometry parameters (`kappa_n`, `kappa_c`, `w0`, `gamma_short`, `gamma_long`, `bulge_center`, `bulge_flex`), driving `K=4` shift-equivariant contiguous core + bulge-warped `M=10` ordered slots (with contiguous `h_span_mean` skip) + exact-zero-at-pinned N/C-PFR windows.
- **Key Step-2 Convergence Upgrades:**
  1. **2-Tier Protected-Core FAMO (`--protected-core-famo`):** Exact capped-simplex projection in `training/famo.py` locks `>=80%` floor (`87%` prior) on the 5 primary benchmark pillars (`elution [0.34..0.46]`, `affinity [0.24..0.34]`, `stability [0.10..0.16]`, `tcell [0.08..0.14]`, `processing [0.04..0.08]`) and caps the 6 auxiliary Wave 10 mechanistic families at `<=15%` combined (`yeast <=0.045`, `apc <=0.035`, `ms_detect <=0.025`, `qabund/nk/dock <=0.015`).
  2. **Core-Heavy `bs=512` `full_corpus` Batch Mix + Trimmed Synthetic Negatives + Late-Stage `k_hard=8` HNM:** Every step trains on `128` Cls I MS + `128` Cls II MS (85% length-matched, `k_uniform: 8 -> 4`, `hard_pool=64 -> k_hard=8`) + `72` Cls I quant IC50 + `82` Cls II quant IC50 + `41` clean stability + `36` T-cell + `16` PDB crystal boundaries + trimmed synthetic negatives (`causal max=24`, `synth avg_fraction=0.05`) + `24x20` pure-Q0 `allele_swap`.
  3. **Multi-Epoch Convergence (`15,000` steps) + 3-5 Seed Strict Ensemble (`models/presto_v8_ensemble.py`, `scripts/eval_v8_ensemble.py`):** 500-step eval & `last.pt` volume sync for seamless `--resume-from` waves across seeds `42/43/44/...`, evaluated with `strict=True` checkpoint loading and exact Law of Total Variance.
- **Status:** Ready to launch (`reproduce/launch.sh M 42`, `reproduce/launch.sh L 42`, etc.); currently awaiting Modal workspace spend-limit raise (`ac-jIp1WeMGmxkiXzdiWB5ltd`) or alternate backend selection.
