# Spec: `mhcseqs 2.58` Pan-Class Groove Representation Bakeoff (`A8`, `A9`, `A10`, `B4`)

**Date:** 2026-12-21  
**Corpus:** `2026-12-20_presto-v13-unified` (`hitlist==2.172.0`, `test_accessed=False`)  
**mhcseqs Version:** `>=2.58.0` (`IMGT_PAN_CLASS_GROOVE_SLOTS` 193-slot full peptide-presenting groove, `IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS` 97-slot compact binding groove, `IMGT_PAN_CLASS_POCKET_SLOTS` 46-slot union, `mhc_class="auto"` pure sequence-only alignment, `pan_class_groove_slot_specs()` functional tags)  
**Compute:** GCP Spot `a2-highgpu-1g` (NVIDIA A100-SXM4-40GB), zero Modal GPU compute  

## Motivation
Across `A1`–`A7` and `B1`–`B3`:
- `A7` (unaligned 96-slot linear resampling grid + strong 5-param Class I/II structural priors) broke **`101.2%` on zero-run-ID Ion Mobility** (`RMSE = 0.0283`) and reached `IC50_II = 66.7%` at Step 1,750, but still must learn cross-locus alignment (indels like `DQA1*05:01`, `DRB`/`DQB`/`DPB` offsets) from only ~250 alleles.
- `B1` (`trackreg + 2× Cls II + 3× T-cell + ranking + k_hard=2`) pushed `CD4+† = 98.2%` and `IC50_II = 81.2%` (`IC50_I = 103.9–106.2%`), while `B2` proved `allele_swap=0.12` rockets elution (`1:99 I = 95.5%`, `1:99 II = 100.0%`) whereas `allele_diff=0.25` was overweighted and hurt quantitative IC50 (`-5.3 pp` Class I, `-2.9 pp` Class II).
- `mhcseqs v2.58.0` introduces exact 3D-homologous `97`-slot (`IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS`, capturing every Class II P9/P1 co-determinant `β37/38/56-60/82/87/88` + Class I A/F caps `HALF1:57-60` `PEYW` vs `----` + recurrent vertebrate indels) and `193`-slot (`IMGT_PAN_CLASS_GROOVE_SLOTS`) peptide-presenting pan-class groove frames with pure sequence-only `mhc_class="auto"`.

## Tested Conditions (Apples-to-Apples Controlled Representation Matrix)

### Track 2 — From-Scratch Unified Zero-Class-Label `PrestoV8` (exact `A7` recipe, varying ONLY `groove_grid_mode`):
1. **`A8_v9_mhcseqs_groove97`** (`groove_grid_mode="imgt_binding97"`, `97` slots, `M_5.3M` ~`11.6M`, `3,000 × 512`, `lr=4.5e-4`): contextual full-sequence Transformer states mapped onto exact 3D `IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS` + unblurred AA / structural-gap `'-'` / missing `'X'` embedding + lossless `insertion_counts` channel + tag-initialized `G_closed`/`G_open` contact priors + class-stratified aligned-column entropy + 5-param geometry ridge init (`mhc_class="auto"`, exact `seqonly_class_invariance == 0.0`).
2. **`A9_v9_mhcseqs_full193`** (`groove_grid_mode="imgt_full193"`, `193` slots, same exact recipe): tests keeping all `193` aligned peptide-presenting groove columns (including outer rims/turns/undersides) vs. compact `97`.
3. **`A10_v9_mhcseqs_pocket46`** (`groove_grid_mode="imgt_pocket46"`, `46` slots, same exact recipe): narrow `NetMHCpan-34 ∪ NetMHCIIpan-34` control testing `46` vs. `97` vs. `193` vs. unaligned `96` (`A7`).

### Track 1 — `A1+` Clean Synthesis With `mhcseqs 2.58` Binding Groove + `allele_swap` (Zero `allele_diff` Drag):
4. **`B4_a1plus_groove91_alleleswap`** (warm-started from `A1` Step 3,500 `last.pt`, `2,500 × 192`, `lr=5e-5` cosine, `ema=0.995`): upgrades `mhcseqs_union46` (`46` slots) → `mhcseqs_groove91` (`91` slots = exact 202-frame projection of `IMGT_PAN_CLASS_BINDING_GROOVE_SLOTS`, restoring `β37/38/56/58/59/60/87/88`, `α7A`, `HALF1:57-60`, `HALF1:84`, MHCflurry-39 via exact zero-shift `allow_interaction_expansion=True` migration!) + `B1` recipe + `allele_swap=0.12` + `allele_diff=0.0`.

## Backward Compatibility & Verification Plan
- `models/imgt_groove.py` preserves exact `202`-slot indexing for legacy `V4` checkpoints (`A1`/`B1`/`B2`/`B3`/`B4`) under `mhcseqs >= 2.58.0` via `_LEGACY_202_PAN_CLASS_SLOTS` (zero silent fallback when `len(pan_class_fixed_seq) == 193`!).
- Upgrade local env to `mhcseqs==2.58.0` and run existing IMGT + modular + V8 test suites (`test_imgt_pocket_slots_165.py`, `test_allele_swap_and_staged_tcell.py`, `test_batched_pmhc_speedup.py`, `test_presto_v8.py`) plus new `test_v9_mhcseqs258_groove_repr_modes` verifying `imgt_binding97`, `imgt_full193`, `imgt_pocket46`, exact `seqonly_class_invariance == 0.0`, structural `'-'` gap distinction, BF16 gradients, and `mhcseqs_groove91` zero-shift migration!
- Verify `ruff check`, `ruff format --check`, and `ty check --error-on-warning` (`TY_RC=0`).
