# Antigravity Experimental Backlog & Roadmap (Presto V9)

Canonical GCS Bucket (Sole Presto Bucket): **`gs://pirl-presto`** (`us-central1`: `shared/`, `runs/YYYY-MM-DD_HHMM_<agent>_<slug>/`)

Master Multi-Variant Experimental Series Spec:
- **[2026-12-29_full-corpus-ptm-and-multivariant-series.md](plans/2026-12-29_full-corpus-ptm-and-multivariant-series.md)** — **18 ideas across 5 staged waves (`Wave M → N → O → P → Q`), strictly ≥2 distinct algorithmic variants per idea** on **Hitlist `v17` (`schema=10`)**, evaluated on our 14 strictly mutually-disjoint (`0%` external overlap, `n > 100`) validation panels + `#289` family-balanced Class II + LOPO PTM holdouts (`test_accessed = False`, UNC NUT sealed).

## Completed (2026-12-29 – 2026-12-30)

- **Hitlist `v17` (`schema=10`) Pre-Migration Fixes (`affinity_mixed`, Interval-Censored Tobit NLL & `#284`–`#288` Loader Guards):**
  - First-class `affinity_mixed` admission (`97,720` Class I + `47,943` Class II train rows, `0` quarantined, `qualifier_provenance` preserved, exact migration-control gradient parity vs. `v16`, opt-in `--mixed-affinity-dispersion`).
  - Exact tail-stable Gaussian/Tobit interval-censored likelihood + opt-in `--apply-curated-band-intervals` (verified live on `v17`: `377` rows = `311` `PMID 30828331` + `66` `PMID 26090577`, `0` conflicts with inferred panel censoring, strict no-op when native bounds exist).
  - Fixed `#284`–`#288` v2 loader hygiene guards (`test_accessed`, duplicate `sample_id`, missing `split`, wrong manifest format, explicit empty `mhc_ids=[]` preservation without breaking `51,444` `nk_receptor_binding` NULL fallback).

- **12-Checkpoint Mutually-Disjoint Head-to-Head + `P0`–`P4` & `L0@1000` Closeout:**
  - Report: [presto_v16_disjoint_head2head_2026-12-29.pdf](../../reports/presto_v16_disjoint_head2head_2026-12-29.pdf)
  - `G1@2972` reached **`99.6%`** Mean-14 `% of SoTA` (`100%` `PDB-102`, `11/11` Causality); `L0@1000` reached **`97.3%`** in 1/3 the updates (exposing `7/11` causality drift at `lr=8e-4` & `6.9%` APC contrast coverage).
  - Locked winners into next wave anchor: **`P3`** (Register-Preserving Presentation, `+6.1 pp`) and **`P4`** (Core-Relative Recognition, `+4.7 pp`, `3.4×` NK `NKG2A−NKG2C` selectivity, `100%` `PDB-102`, fastest `11.86 s/step`).
  - GCP consolidated cleanly into single bucket `gs://pirl-presto`; all Antigravity VMs & temporary buckets deleted.

- **Wave M-Part 1 Complete (`2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp`, `7/7` Arms on Hitlist `v17`):**
  - **Promoted Winner:** **`M1a` (`--sequence-pos-encoding rope`)** — **`99.4%` Mean-14 / `101.1%` Median-14 External SoTA** (first Presto model >100% Median-14; `#1` SA-I `94.6%`, `#1` Radio `105.9%`, `#1` Fluor `160.2%`, `#1` `#289` `0.535`, `#1` Codex 676 WA ρ `0.480` / RMSE `1.038` / Opt ρ `0.436`, beating 1-epoch `G1@2972` in 1/3 steps) + **`M0b` (`--apply-curated-band-intervals`)** (`+0.034` optical ρ on Codex 676, `+6.5 pp` Fluor IC50, `100%` PDB-102).
  - **Ditched / Deferred:** Ditched `M0a` (`--mixed-affinity-dispersion`) & `M1b` (`rope_closed_early_term`); deferred `logsumexp`/`M2b` until bag-level `pi_bg` (`log(sum_a theta_a + pi_bg)`) + zero-mean locus centering are fixed.

## Active Series Backlog (`≥2` Variants per Idea)

1. **Wave M-Part 2 — Core-Relative PFR, Register Free Energy & Bag-Level Multi-Allele Langmuir (`7` arms × `1,000` steps × `bs=4096` on `v17`, 100% remote H100 14-panel + Codex 676 auto-eval) — LIVE ON 7 GCP FLEX-START H100s:**
   - Frozen anchor **`M_star = M0 + M1a (rope) + M0b (377 curated band intervals)`**, **Idea 3** (`M3a` `discrete_slots` vs. `M3b` `exp_decay_hbond`), **Idea 4** (`M4a` `exact_equilibrium_partition` `res=0.0` vs. `M4b` `res=0.5`), **Idea 2-Revised** (`M2a_bag` `bag_langmuir_logsumexp` vs. `M2b_bag` `bag_locus_logsumexp` with `0.05` zero-mean centering reg). All 7 arms run `eval_v16_disjoint_checkpoints.py --device cuda` directly on the remote H100 before VM poweroff (plus follow-up flanked Presto eval head-to-head vs. `NetMHCpan 4.2f A-pad` & `NetMHCIIpan 4.3k A-pad`).
2. **Audit-Driven Architecture & Interaction Directions (`Ideas 18–21`, `≥2` variants each + explicit `2×2` interaction checks — detailed in [master plan](plans/2026-12-29_full-corpus-ptm-and-multivariant-series.md)):**
   - **Direction A (Idea 18 — Head-Scoped Discrete `d_N`/`d_C`/`len` Embeddings, NEVER in shared `SequenceEncoder`):** Isolate `D_A1` (Class I binding discrete `d_N`/`d_C`/`len` WITHOUT `M1b`'s extra SA block) vs. `D_A2` (Class I + `ms_backbone` discrete `b/y`-offset tables + optional TAP/ERAP); verify interaction with `Conformer k=3` and strict downstream placement under Direction B.
   - **Direction B (Idea 19 — Width-Scaled Shared Pure-RoPE Stem → Branched `DualTerminus` MS Adapter):** Re-test Wave I `I4` *without* `d=256` capacity starvation: `D_B1` (`d=384` dedicated control) vs. `D_B2` (`d=384` shared pure-RoPE stem → `DualTerminus` MS adapter) vs. `D_B3` (`D_B2` with flyability gradients detached); verify `2×2` interaction with Wave O `#281` PTMs (`1.54M` PROSPECT `iRT` transfer) and `QK-Norm`.
   - **Direction C (Idea 20 — 3D PDB Pocket Contact Bias + Transformer Hygiene):** `D_C1a`/`D_C1b` (static 3D Cβ–pocket distance RBF bias in `softpocket`/PFR ± 2-layer α–β cross-chain groove SA) and `D_C2a`/`D_C2b` (`QK-Norm + RMSNorm + backbone dropout=0.02` ± `Conformer k=3`); verify additivity with Wave M-2 (`M3b`/`M4`) and Wave P (`P3a/P3b` 40k MHC MLM / ESM).
   - **Direction D (Idea 21 — Unpaired T-Cell Surface Exposure):** Fix `tcr_pep_proj` exact zero-init (`models/presto_v8.py:6532`) + test `D_D1` (core-relative `P4–P8`/bulge surface readout into unpaired CD8+/CD4+ heads, `detach_q5_upstream`-isolated) vs. `D_D2` (+ explicit physicochemical surface descriptors at `P4–P8`/bulge); verify synergy with Wave N-2 (`N4a/N4b` `+378k` T-cell/TCR recovery).
3. **Wave N — Hitlist `v18` (`SCHEMA_VERSION = 11`) Ingestion, Full Corpus Recovery & Balanced Sampling (`1,000` steps):**
   - **Pre-Wave N `v18` Loader Wiring:** Wire native `v18` (`hitlist 2.241.0`, `schema=11`) columns (`measurement_relation`, `value_lower`/`value_upper`, `operator_review_status`, null-value interval/ordinal/conflict handling, `provider_only` exclusion/censoring) replacing our temporary client-side `377`-row band patch; wire **Østerbye 2020 Class II peptide microarray (`382,781` exact + `3` `zero_reported` `peptide_microarray_fluorescence` spots, dropping `28` `failed_qc`)** with slide/spot normalization; ingest `+44,775` SysteMHC MS & `+26,281` `other_assays` + `rappazzo_2020` / `huisman_2023` assay-context separation; stage `v18` to `gs://pirl-presto/shared/inputs/2026-12-30_v18-schema11/inputs.tar`.
   - **N-Part 1 (`5` arms):** `N0`, **Idea 5** (`N1a` row-level `is_predicted_restriction` `+558k` vs. `N1b` + `0.5×` mixed weight), **Idea 6** (`N2a` `4k` pep-only + `512` APC + ERAP/Endo vs. `N2b` `1024` APC + repeat caps).
   - **N-Part 2 (`5` arms):** `N*`, **Idea 7** (`N3a` multi-charge TIMS `+1.18M` vs. `N3b` + non-DDA bulk negatives), **Idea 8** (`N4a` untyped T-cell `+278k` vs. `N4b` + task-scoped paired-TCR embargo `+~100k`).
4. **Wave O — All-Atom PTM Representation (`#281`) & Matched `±PTM` Supervision (`1,000` steps):**
   - Unlocks `monomer_chemistry.parquet` (`52` monomers) + `peptide_properties.parquet` (`1.04M` train, `84.9k` matched `ΔiRT` pairs, `299k` val) + `139k` endogenous `±PTM` elution pairs (`33.7k` RT, `5.9k` IM, `693` BA).
   - **O-Part 1 (`4` arms, Idea 9):** `O0` discrete vs. `O1a` AA+RDKit delta vs. `O1b` `G_mono` vs. `O1c` `G_local_atom`.
   - **O-Part 2 (`3` arms, Idea 10):** `O2a` shared monomer vs. `O2b` shared trunk (flyability detached) vs. `O2c` universal macromolecule.
   - **O-Part 3 (`3` arms, Idea 11):** `O3a` single-row vs. `O3b` matched `ΔiRT`+`ΔIM` pairs vs. `O3c` full bio+MS `±PTM` pairs.
5. **Wave P — Frontier Sliding-Binding Laws & Capacity (`1,000` steps):**
   - **P-Part 1 (`5` arms):** **Idea 12** (`P1a` ordered-probit vs. `P1b` soft intervals + study $\sigma$), **Idea 13** (`P2a` semi-hard `0.5%` cap vs. `P2b` RNA expression-matched negatives).
   - **P-Part 2 (`7` arms):** **Idea 14** (`P3a` 40k-allele MHC MLM vs. `P3b` frozen ESM-C/ESM-2 adapter), **Idea 15** (`P4a` exact `k_on`/`k_off` vs. `P4b` partition `Kd` + bounded `k_on` res), **Idea 16** (`P5a` `L_15M` wide + Conf `k=3` vs. `P5b` `Deep-256` 6L + Conf `k=3`).
6. **Wave Q — Tier-3 Multi-Epoch Full-Corpus Hero Confirmation (`3,000` steps, `3` seeds):**
   - **Idea 17:** `Q1a` single-phase WSD vs. `Q1b` two-phase explore → sharpen (`≥1.0×` across all major `v16` streams), 3-seed confirmation, V9 consolidation + PR `#283` `predict_panel()`, one-shot sealed `TEST` + `zero_shot_ptm_holdout` + UNC NUT evaluation.
