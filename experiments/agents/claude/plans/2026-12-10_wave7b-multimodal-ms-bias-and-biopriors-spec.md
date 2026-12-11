# Wave 7B Spec — Deconfounded `MS_Obs = Pres + MS_Bias` & Biological Priors Across All Hitlist Modalities

- **Date:** 2026-12-10
- **Branch / PR:** `feat/v51-wave7b-multimodal-ms-bias-priors` (stacked on PR #198)
- **Hardware Contract:** **100% Google Colab GPUs (ZERO Modal GPU spend)**; Modal Volume `presto-checkpoints` used strictly as Parquet/checkpoint storage.
- **Test Split Policy:** Sealed TEST strictly untouched (`test_accessed = False`); every newly ingested `bulk_proteomics` peptide screened against split-v2 VAL + sealed TEST exact & I/L-isobaric (`il_key`) embargo.

---

## 1. Scientific Motivation

Empirical checkpoint audits on Waves 5–6 uncovered two critical identifiability findings:
1. **MS Bias Collapse (`W6C` `std(MS_Obs - Pres) = 0.0185` vs `std(Pres) = 2.4936`):**
   - Presto already has the right biophysical multiplicative/transmission-gate combination (`MS_Obs = Pres + s * log_sigmoid(ms_base + ms_elution_alkylation + ms_assay + b_g) + b_0`), and `MSAssayLayer` already learned real LC-MS protocol physics (`+C` alkylated / `-C` unalkylated, `-P` EThcD, `-K` TMT, `+R/+net_pos` HCD).
   - However, `ms_base(p)` collapsed to `std = 0.018` because: (a) `bulk_proteomics.parquet` (`2.05M` 4-protease Bekker-Jensen HeLa peptides) and `elution_ms_untyped_mhc.parquet` were excluded, leaving `ms_base` unanchored; (b) `ms_response_elution_l2_weight = 0.05` squashed the gate toward `0`; and (c) `elution_listwise_loss` (InfoNCE) was applied to `Pres` instead of `MS_Obs`, forcing `Pres` to absorb the `-2.70`-logit Cysteine MS dropout penalty (even though `14.7%` of non-MS T-cell epitopes contain Cys vs `1.0%` of MS elution positives!).
2. **Class II Open-Groove Register Entropy (`reg_entropy = 1.12` on 15-mers → `Sp = 0.551` vs `0.780` on `<=13`-mers):**
   - Soft `tau = 1.0` thermodynamic register pooling smears 15-mer Class II peptides across 3–4 competing 9-mer registers. Adding an explicit `class2_register_temp` (`0.40–0.55`) sharpens Class II core alignment.
3. **Expressing Biological Priors Across All 7 Hitlist Data Modalities:**
   - With `6.13M` typed elution/binding/stability/T-cell rows + `302k` quantitative perturbation MS contrasts (20 datasets incl. MAPP, ERAP, TAPBPR, DM/DO, Shapiro CRISPR KO) + Morozov/TEIPP mechanistic processing + `160k` 4-protease bulk proteomics + `untyped_mhc_ms`, we should directly test **how best to express biological priors**: purely through structural DAG + real data (`W7B1`), hybrid structural + calibrated soft anchors (`W7B2`), or strong orthogonal decorrelation + sharp Class II core + elevated quant contrast weight (`W7B3`).

---

## 2. Implementation Plan

1. **4-Enzyme Bulk Proteomics Ingestion ([data/bulk_proteomics_ingestion.py](../../../data/bulk_proteomics_ingestion.py)):**
   - Read Hitlist 2.109.0 `bulk_proteomics.parquet` (`2,047,003` peptide-level Bekker-Jensen 2017 rows across `Trypsin/P`, `LysC`, `Chymotrypsin`, `GluC`) + `host_protein_sequences.parquet`.
   - Build balanced, same-protein matched positives + undetected in-silico digest negatives (`20k` pos + `20k` neg per enzyme = `~160k` rows, length `7..30`), strictly embargoed against split-v2 VAL + sealed TEST (`test_accessed = False`).
   - Populate `enzyme` (`trypsin` / `lysc` / `chymotrypsin` / `gluc`), real 15-aa `source_n` / `source_c` flanks, `n_terminus`/`c_terminus`, and `ms_assay={"alkylation_state": "alkylated", "fragmentation_mode": "hcd", "acquisition_mode": "dda_orbitrap", "labeling_chemistry": "label_free"}`.
   - Stage `bulk_proteomics_4enzyme_v1.parquet` + receipt to Modal Volume `presto-checkpoints:/2026-12-10_hitlist2109-quant-and-mech/` and wire into `discover_corpus_sources(include_bulk_proteomics=True)` and `compute_joint_class_stratum_weights(bulk_budget=0.05)`.
2. **Deconfounded `MS_Obs` InfoNCE + Class II Register Temperature + Warm-Start Support:**
   - `training/modular_controls.py` & `training/modular.py`: Add `elution_listwise_target: "presentation" | "ms_observation"` (default `"presentation"`). When `"ms_observation"`, InfoNCE scores `output.value` (`MS_Obs`).
   - `models/presto.py`: Add opt-in `class2_register_temp: float = 1.0` on `PrestoConfig` scaling Class II register pooling logits `scores / tau_ii` (`1.0` = exact legacy behavior).
   - `training/modular.py`: Ensure adding `bulk_observation` + `bulk_digest_boundary_only=True` + `enzymes` cleanly warm-starts from `v49_parent.pt` (`allow_task_expansion` / `allow_interaction_expansion`).
3. **4-Point MS-Bias Validation Probe (`compute_ms_bias_audit` in `training/isolated_assay_eval.py`):**
   - Evaluates automatically on every final checkpoint:
     1. `MS_Obs` vs `Pres` AUROC on MS elution (`apc`) vs non-MS `tcell-val` (overall & Cys-containing subset),
     2. `delta_cys_ms_response` and `delta_cys_pres`,
     3. Alkylation double-dissociation delta (`alkylated` vs `unalkylated` on Cys vs non-Cys),
     4. Non-MS negative control: `ms_response` AUROC & Spearman on purified `IC50 <= 500 nM` (must stay near `0.50` / `0.0`).
4. **Controlled 3-Arm Google Colab Experiment (`W7B1`, `W7B2`, `W7B3`):**
   - `W7B1_datadriven_structural_priors`: Full 7-modality Hitlist corpus (`bulk_proteomics` + `untyped_mhc_ms` + `302k` quant MS v2 + Morozov/TEIPP + delivery-gated T-cell), `elution_listwise_target="ms_observation"`, `ms_response_elution_l2_weight=0.002`, `processing_bulk_decorr_weight=0.05`, `class2_register_temp=0.55`, **ZERO hand-coded anchors** (`bio_prior_anchor_weight=0.0`, `monotonic_discrete_apm_gate=False`).
   - `W7B2_hybrid_ms_bulk_priors`: Same + calibrated soft bio-prior anchors (`bio_prior_anchor_weight=0.08`, `monotonic_discrete_apm_gate=True` with ERAP1/2/TAPBPR exempted).
   - `W7B3_strong_decorr_sharpreg_priors`: Same as `W7B2` + stronger MS/processing decorrelation (`processing_bulk_decorr_weight=0.12`, `ms_response_elution_l2_weight=0.0`), sharper Class II register temperature (`class2_register_temp=0.40`), and stronger quantitative perturbation supervision (`quant_weight=0.50`, `quant_per_step=24`).

---

## 3. Verification Criteria
- Unit tests (`tests/test_v51_wave7b_ms_bias_and_priors.py`) verifying:
  - 4-enzyme bulk proteomics ingestion, same-protein matched negative digestion rules, and embargo exclusion,
  - `elution_listwise_target="ms_observation"` sends gradient into BOTH `Pres` and `ms_response` (exact microbatch parity!),
  - `class2_register_temp < 1.0` strictly reduces Class II register attention entropy while leaving Class I untouched,
  - Warm-start migration adding `bulk_observation` + `bulk_digest_boundary_only=True` + `enzymes`,
  - `compute_ms_bias_audit` returns all 4 checks cleanly.
- `ruff format --check` & `ruff check` 100% clean.
- Live Colab L4 training of `W7B1`, `W7B2`, `W7B3` tracked on `http://127.0.0.1:8765/`.
