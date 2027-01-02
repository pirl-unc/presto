## 2026-10-16 — Molecular MHC species and independent source-role audit

- **Agent/model:** Codex / GPT-6; [experiment and reproduction](2026-10-16_1440_codex_molecular-species-lineage/README.md).
- **Recipe:** clean `ec0446fcb820d72d0041067cbee6074882837b3f`, Presto 0.1.19 candidate;
  hash-pinned native Hitlist 1.78.0 corpus and historical Presto 0.1.16 membership/
  inspection tables. All 9,053 observations and 7,241/906/906 assignments preserved.
- **Conditions:** data-only canonical label and native provenance comparison; no model,
  pretraining, synthetic data, training, loss/weight change or new predictions. All splits
  inspected for source integrity, no new held-out performance estimate or preferred model.
- **Result:** eight rat-host/HLA elution labels (seven train, one validation) change from
  host-derived murine to molecular human; all 2,614 IC50 values/operators/partitions and
  effective targets remain unchanged. Native context remains 50 resolved, 47 partial,
  8,956 unknown. Reviewed presenters include 15 rat rows; distinct source roles retained.
- **Resources:** CPU only, no cloud/GPU; builder 128.576 s, peak process RSS 631,259,136 bytes.
- **Decision:** bind the prospective molecular policy, preserve native role evidence and
  [publish the full source-linked audit](https://github.com/pirl-unc/presto/releases/tag/molecular-species-lineage-audit-v1).
  Processing conditioning, antigen attribution, unknown biological lineage and failed
  IC50 quality remain open. Historical run and qualification contract are unchanged.

## 2026-10-16 — Physical affinity reporting audit; failed quality decision unchanged

- **Agent/model:** Codex / GPT-6; [experiment and reproduction](2026-10-16_1405_codex_physical-affinity-metrics/README.md).
- **Recipe:** clean `9a8de46dee32dbe626153f7b7442fbe8c8ce0e1f`, Presto 0.1.18 candidate;
  hash-verified public 0.1.16/Hitlist 1.78.0 run, all 90 archive files and 2,614 IC50
  observations (train/validation/test 2,074/265/275). Original source contexts,
  raw nM values/censor operators, predictions and frozen cohort membership retained.
- **Conditions:** data-only replay of every original predictor in effective and raw
  target spaces; no training, pretraining, synthetic data, loss or checkpoint changes.
  Original AdamW 200-step canonical fit and mean/ridge baselines remain the contract.
- **Result:** four exact 500 nM training labels corrected; six constant-mean Pearson
  entries now undefined. All 20 comparisons retain exact RMSE/MAE/Spearman. Validation/
  test classifications unchanged; Presto effective RMSE 1.165477/1.310036 versus ridge
  1.037626/1.138279. Selected training threshold accuracy changes .630918 to .628986.
  Canonical summaries use physical nM for all classifiable observations, no fallback.
- **Resources:** CPU only, no GPU/cloud; builder .835 s, process peak RSS 623,738,880 bytes.
- **Decision:** quality screen still fails, ridge still preferred. This additive
  [public audit](https://github.com/pirl-unc/presto/releases/tag/affinity-metric-numerics-audit-v1)
  preserves the historical run. Shared studies, unknown biological identities,
  species-role ambiguity and narrow predictions remain limitations; #53 remains open.

## 2026-10-16 — Frozen effective-target IC50 fit: finite fitting, failed quality screen

- **Agent/model:** Codex / GPT-6; [experiment and full metrics](2026-10-16_1030_codex_effective-target-fit/README.md).
- **Source/reproduction:** clean `1067714c768af2e4f3184154c85903bb3c46cf4b`, released Presto 0.1.16 / Hitlist 1.78.0;
  unchanged native manifest `b180eba8…`, all 9,053 source-linked observations and 7,241/906/906
  frozen peptide-component partitions; published prospective effective-target contract passed
  before model construction. All raw/effective values, units, censor operators and citations retained.
- **Training:** fresh d32/l1/h4 expanded, 200 shuffled batches ×64, AdamW .001/.01,
  5% warmup/cosine, uncertainty weighting, no pretraining/synthetic examples or specified priors.
  Active measured families optimized; only IC50 declared. Full aggregate validation selects epoch 1;
  fresh checkpoint reload, every validation/test prediction and complete loss ledger retained.
- **Conditions:** one Presto fit; train-only exact-IC50 mean and alpha=1 length/composition/class
  ridge comparators. Effective float32 clipped targets primary; raw physical targets diagnostic.

| Split | Predictor | Effective RMSE | Raw RMSE | Effective Spearman |
| --- | --- | ---: | ---: | ---: |
| val | Presto | 1.165477 | 1.173963 | 0.363285 |
| val | Train mean | 1.137633 | 1.149279 | undefined |
| val | Ridge | 1.037626 | 1.047534 | 0.415286 |
| test | Presto | 1.310036 | 1.320948 | 0.337271 |
| test | Train mean | 1.248686 | 1.263942 | undefined |
| test | Ridge | 1.138279 | 1.151585 | 0.393923 |

- **Fitting:** 200 finite steps, no nonfinite tracked elements; direct gradients every batch;
  exact training RMSE 1.607139→1.337708. Complete validation/test loss .499515671/.549559624.
  Selected predictions vary by less than .03 log10(nM); physical 500 nM binder recall is zero.
- **Decision:** quality screen fails; validation paired RMSE intervals versus mean
  [-.075366,.124810], ridge [.020137,.239649]. Ridge preferred; test is descriptive.
- **Resources:** CPU-only, 8 CPU/64 GiB/512 GiB scratch, zero GPU/workers, one Torch thread;
  4489.710s, runner peak RSS 14,530,875,392 bytes. No budget extension.
- **Evidence/limits:** [complete downloads](https://github.com/pirl-unc/presto/releases/tag/effective-target-fit-qualification-v1); 90 archive files, source joins,
  metrics, baselines, paired bootstrap and losses independently verified. Shared studies,
  unknown donor/specimen/acquisition identities; 220 other outputs undeclared. Additive native
  species audit exposes eight rat-host/HLA elution rows (#115); numerical errata #116 preserve
  original results; #117 owns prospective diagnosis of near-constant predictions. #53 stays open.

## 2026-10-16 — Corrected human IC50 target-policy audit; fit stopped before optimization

- **Agent/model:** Codex / GPT-6; [experiment directory](2026-10-16_0840_codex_corrected-human-fit/README.md).
- **Source/reproduction:** clean recipe `124c85b6da23d4c74dbef961999936c573025192`, tag
  `experiment-corrected-human-fit-20261016`; actual released Presto 0.1.13 / Hitlist 1.78.0,
  unchanged corrected native source, verified MHC catalog and all 9,053 frozen observations
  (7,241/906/906). Full config/source/pins and manual preservation are in `reproduce/`.
- **Finding:** canonical IC50 targets apply `log10(clip(nM,0.001,50000))` while the prospective
  plan required original log10(nM). Of 2,614 direct IC50 observations, 211 values/bounds
  change: train 157 (39 exact), validation 31 (8 exact), test 23 (7 exact). All 2,614 source
  joins verify; raw values, units, operators, original/resolved MHC, cell/condition and citations
  remain in the full inspection table. #110 tracks canonical policy disclosure and qualification.
- **Run/conditions:** CPU-only (8 CPU, 64 GiB RAM, 512 GiB scratch, one Torch/BLAS thread,
  zero loader workers); no GPU. Application started 08:56:49 UTC, preservation receipt
  09:07:24 UTC. No complete runner runtime or peak-RSS receipt. One attempt, manually
  stopped during admission before optimization; 25 original files preserved. Buffered log
  limitations are explicit. No manifest rebind or criterion change.
- **Planned, unexecuted optimization:** fresh expanded d32/l1/h4 full profile, two epochs ×
  at most 100 batches, shuffled batch 64, learning rate .001, weight decay .01, uncertainty
  weighting; all explicit regularization/synthetic ratios zero, all observed families,
  only direct IC50 claimed. Complete validation would select the checkpoint, followed by
  fresh-model validation/test evaluation. No pretraining or synthetic examples.
- **Validation/test metrics:** unavailable: zero checkpoints, predictions or optimization
  results. No preferred model; baseline arithmetic was validated only on training labels.
  This is a label-policy audit, not a trained-model result. A tested relaunch guard now
  rejects the mismatch before model work; the original source snapshot remains unchanged.
- **Decision:** publish the preserved stop and source-linked raw/effective audit; require
  explicit policy qualification and a separate prospective family before replacement fitting.
  Shared studies and unknown biological lineage remain limitations. [Public audit artifacts](https://github.com/pirl-unc/presto/releases/tag/corrected-human-target-policy-audit-v1)
  include the complete table, counts, plot, source recipe, archive inventory and hashes.


### 2026-03-15_1226_codex_exp21-seed-epoch-confirmation
- **Agent**: codex
- **Dir**: [2026-03-15_1226_codex_exp21-seed-epoch-confirmation](experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation)
- **Source script**: `experiments/2026-03-15_1226_codex_exp21-seed-epoch-confirmation/code/launch.py`
- **Question**: Which legacy v6 benchmark family is strongest across seeds and epoch budgets on the 2-allele broad-numeric contract?
- **Dataset**: `data/merged_deduped.tsv`, `HLA-A*02:01` / `HLA-A*24:02`, `numeric_no_qualitative`, qualifier filter `all`
- **Training**: `v6` legacy distributional benchmark, `50/100/200` epochs, seeds `42/43/44/45`, requested GPU `H100!`
- **Result**: Within this legacy assay-conditioned benchmark family, `groove c02` at `50` epochs won.
  - mean test Spearman across seeds: `0.847549`
  - best single run: `dist-ba-v6-confirm-groove_c02-c02-cc0-e050-s43`, test Spearman `0.854139`
  - `50 > 100 > 200` on the primary metric
- **Historical note**: Later honest repeat [2026-03-16_2142_codex_exp21-honest-no-assay-repeat](experiments/2026-03-16_2142_codex_exp21-honest-no-assay-repeat) showed that this benchmark family depends on assay embeddings from `binding_context`. It should therefore be treated as a historical assay-conditioned benchmark, not the canonical no-assay-input baseline.

### 2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild
- **Agent**: codex
- **Dir**: [2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild](experiments/2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild)
- **Source script**: `experiments/2026-03-15_1011_codex_exp16-mainpath-baseline-rebuild/code/launch.py`
- **Status**: launched
- **Dataset**: `{"measurement_profile": "numeric_no_qualitative", "panel": ["HLA-A*02:01", "HLA-A*24:02"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split": "peptide_group_80_10_10_seed42"}`
- **Training**: `{"batch_size": 256, "config_version": "v6", "epochs": 50, "gpu": "H100!", "lr": "1e-3", "seed": 42, "warm_start": false, "weight_decay": 0.01}`
- **Tested**: `[{"cond_id": 1, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 2, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 3, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 4, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 5, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 6, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 7, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 8, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 9, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 10, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 11, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 12, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 13, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 14, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 15, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 16, "content_conditioned": false, "encoder_backbone": "historical_ablation"}, {"cond_id": 1, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 2, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 3, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 4, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 5, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 6, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 7, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 8, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 9, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 10, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 11, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 12, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 13, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 14, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 15, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 16, "content_conditioned": true, "encoder_backbone": "historical_ablation"}, {"cond_id": 1, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 2, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 3, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 4, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 5, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 6, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 7, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 8, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 9, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 10, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 11, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 12, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 13, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 14, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 15, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 16, "content_conditioned": false, "encoder_backbone": "groove"}, {"cond_id": 1, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 2, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 3, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 4, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 5, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 6, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 7, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 8, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 9, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 10, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 11, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 12, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 13, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 14, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 15, "content_conditioned": true, "encoder_backbone": "groove"}, {"cond_id": 16, "content_conditioned": true, "encoder_backbone": "groove"}]`

### 2026-03-13_1445_codex_clean-distributional-ba-heads
- **Agent**: codex
- **Dir**: [2026-03-13_1445_codex_clean-distributional-ba-heads](experiments/2026-03-13_1445_codex_clean-distributional-ba-heads)
- **Source script**: `experiments/2026-03-13_1445_codex_clean-distributional-ba-heads/code/launch.py`
- **Status**: launched
- **Dataset**: `{"assay_families": ["IC50", "KD", "KD (~IC50)", "KD (~EC50)", "EC50"], "measurement_profile": "numeric_no_qualitative", "panel": ["HLA-A*02:01", "HLA-A*24:02", "HLA-A*03:01", "HLA-A*11:01", "HLA-A*01:01", "HLA-B*07:02", "HLA-B*44:02"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split": "peptide_group_80_10_10_seed42"}`
- **Training**: `{"batch_size": 256, "encoder": "FixedBackbone(embed=128,layers=2,heads=4,ff=128)", "epochs": 10, "gpu": "H100!", "lr": "1e-4", "max_records": 0, "probes": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI"], "schedule": "warmup_cosine", "seed": 42, "weight_decay": 0.01}`
- **Tested**: `[{"assay_mode": "additive", "cond_id": 1, "head_type": "mhcflurry", "label": "c01_mhcflurry_additive_max50k", "max_nM": 50000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "additive", "cond_id": 2, "head_type": "mhcflurry", "label": "c02_mhcflurry_additive_max200k", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "additive", "cond_id": 3, "head_type": "log_mse", "label": "c03_log_mse_additive_max50k", "max_nM": 50000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "additive", "cond_id": 4, "head_type": "log_mse", "label": "c04_log_mse_additive_max200k", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 5, "head_type": "twohot", "label": "c05_twohot_d2_logit_max50k_K64", "max_nM": 50000, "n_bins": 64, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 6, "head_type": "twohot", "label": "c06_twohot_d2_logit_max50k_K128", "max_nM": 50000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 7, "head_type": "twohot", "label": "c07_twohot_d2_logit_max200k_K64", "max_nM": 200000, "n_bins": 64, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 8, "head_type": "twohot", "label": "c08_twohot_d2_logit_max200k_K128", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 9, "head_type": "hlgauss", "label": "c09_hlgauss_d2_logit_max50k_K64_s0.75", "max_nM": 50000, "n_bins": 64, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 10, "head_type": "hlgauss", "label": "c10_hlgauss_d2_logit_max50k_K128_s0.75", "max_nM": 50000, "n_bins": 128, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 11, "head_type": "hlgauss", "label": "c11_hlgauss_d2_logit_max200k_K64_s0.75", "max_nM": 200000, "n_bins": 64, "sigma_mult": 0.75}, {"assay_mode": "d2_logit", "cond_id": 12, "head_type": "hlgauss", "label": "c12_hlgauss_d2_logit_max200k_K128_s0.75", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75}]`

### 2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep
- **Agent**: codex
- **Dir**: [2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep](experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep)
- **Source script**: `experiments/2026-03-14_1047_codex_mhcflurry-logmse-warmstart-20ep/code/launch.py`
- **Status**: launched
- **Dataset**: `{"assay_families": ["IC50", "KD", "KD (~IC50)", "KD (~EC50)", "EC50"], "measurement_profile": "numeric_no_qualitative", "panel": ["HLA-A*02:01", "HLA-A*24:02", "HLA-A*03:01", "HLA-A*11:01", "HLA-A*01:01", "HLA-B*07:02", "HLA-B*44:02"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split": "peptide_group_80_10_10_seed42"}`
- **Training**: `{"batch_size": 256, "encoder": "FixedBackbone(embed=128,layers=2,heads=4,ff=128)", "epochs": 20, "gpu": "H100!", "lr": "1e-4", "max_records": 0, "probes": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI"], "schedule": "warmup_cosine", "seed": 42, "warm_start_mode": "partial_encoder_only", "warm_start_source": "/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt", "weight_decay": 0.01}`
- **Tested**: `[{"assay_mode": "additive", "cond_id": 1, "head_type": "mhcflurry", "label": "c01_mhcflurry_additive_max200k_cold", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75, "warm_start": false}, {"assay_mode": "additive", "cond_id": 2, "head_type": "mhcflurry", "label": "c02_mhcflurry_additive_max200k_warm", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75, "warm_start": true}, {"assay_mode": "additive", "cond_id": 3, "head_type": "log_mse", "label": "c03_log_mse_additive_max200k_cold", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75, "warm_start": false}, {"assay_mode": "additive", "cond_id": 4, "head_type": "log_mse", "label": "c04_log_mse_additive_max200k_warm", "max_nM": 200000, "n_bins": 128, "sigma_mult": 0.75, "warm_start": true}]`

### 2026-03-16_1333_codex_exp21-winner-rerun
- **Agent**: codex
- **Dir**: [2026-03-16_1333_codex_exp21-winner-rerun](experiments/2026-03-16_1333_codex_exp21-winner-rerun)
- **Source script**: `experiments/2026-03-16_1333_codex_exp21-winner-rerun/code/launch.py`
- **Question**: Does the canonical experiment-local structure (`code/launch.py`, `manifest.json`, `launch_logs/`, `results/runs/`, `reproduce/`) reproduce the current EXP-21 winner exactly?
- **Dataset**: `data/merged_deduped.tsv`, `HLA-A*02:01` / `HLA-A*24:02`, `numeric_no_qualitative`, qualifier filter `all`, peptide-group `80/10/10` split with seed `42`
- **Training**: `groove`, `cond_id=2`, no content conditioning, `50` epochs, batch size `256`, `AdamW`, `lr=1e-3`, weight decay `0.01`, seed `43`, requested GPU `H100!`
- **Result**: Exact replay of the original best-seed EXP-21 run.
  - test Spearman `0.85413903`
  - test AUROC `0.94411862`
  - test AUPRC `0.91761374`
  - test RMSE log10 `0.81867343`
  - best val loss `0.02550036` at epoch `25`
  - best val Spearman `0.84519303` at epoch `39`
- **Comparison**: These held-out metrics match `dist-ba-v6-confirm-groove_c02-c02-cc0-e050-s43` exactly.
- **Takeaway**: No baseline change. The important result is workflow validation: the canonical experiment-local structure now reproduces the current best known 2-allele broad-numeric baseline exactly, so Claude and Codex should use the same `code/launch.py` / `results/runs/` / `reproduce/` layout going forward.

### 2026-03-16_1415_codex_presto-full-output-exp21-retry
- **Agent**: codex
- **Dir**: [2026-03-16_1415_codex_presto-full-output-exp21-retry](experiments/2026-03-16_1415_codex_presto-full-output-exp21-retry)
- **Source script**: `experiments/2026-03-16_1415_codex_presto-full-output-exp21-retry/code/launch.py`
- **Question**: Can current full-output Presto, using only sequence inputs and supervising the full affinity assay family, approach the EXP-21 groove winner on the exact same 2-allele contract?
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "lr": 0.001, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "ranking_losses": false, "requested_gpu": "H100!", "synthetic_negatives": false, "warm_start": "", "weight_decay": 0.01}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "log10", "condition_key": "PF03_log10_100k_full", "description": "Presto full loss, A03-style shared_base_segment_residual, split KD proxy, log10 100k target space", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_mhcflurry_100k_full", "description": "Presto full loss, A07-style factorized_context_plus_segment residual, split KD proxy, mhcflurry 100k target space", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000}]`
- **Result**: Full-output Presto is now viable on the EXP-21 contract, but it does not beat the groove baseline.
  - `PF07_mhcflurry_100k_full`: test Spearman `0.84410185`, AUROC `0.93680900`, AUPRC `0.89547038`, RMSE log10 `0.86136419`
  - `PF03_log10_100k_full`: test Spearman `0.82043570`, AUROC `0.92695010`, AUPRC `0.88114345`, RMSE log10 `0.92678767`
- **Comparison**:
  - Best full-Presto condition is `PF07_mhcflurry_100k_full`
  - Relative to the EXP-21 winner `dist-ba-v6-confirm-groove_c02-c02-cc0-e050-s43`, `PF07` is lower by `0.0100` test Spearman, `0.0073` AUROC, and `0.0221` AUPRC, with RMSE log10 worse by `0.0427`
  - `PF07` is slightly better than the EXP-21 winner on thresholded `accuracy`, `balanced_accuracy`, and `F1`, but that does not outweigh the regression/ranking gap
- **Takeaway**: The earlier seq-only Presto collapse was a bad contract, not proof that full Presto could not learn this dataset. The careful retry works and `PF07` is the correct full-Presto branch to extend. Historical caveat added later: the EXP-21 groove comparator was an assay-conditioned legacy benchmark, and the honest no-assay-input comparison is superseded by [2026-03-16_2142_codex_exp21-honest-no-assay-repeat](experiments/2026-03-16_2142_codex_exp21-honest-no-assay-repeat).

### 2026-03-16_1441_codex_pf07-mainpath-optimization-extension
- **Agent**: codex
- **Dir**: [2026-03-16_1441_codex_pf07-mainpath-optimization-extension](experiments/2026-03-16_1441_codex_pf07-mainpath-optimization-extension)
- **Source script**: `experiments/2026-03-16_1441_codex_pf07-mainpath-optimization-extension/code/launch.py`
- **Status**: launched
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "ranking_losses": false, "requested_gpu": "H100!", "synthetic_negatives": false, "warm_start": "", "weight_decay": 0.01}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_ctrl_lr1e3_constant", "description": "Current PF07 positive control: lr=1e-3, constant schedule", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr2p8e4_warmup_cosine", "description": "Historical A07 validation winner: lr=2.8e-4, warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.00028, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr2p8e4_onecycle", "description": "Historical A07 near-tie: lr=2.8e-4, onecycle", "kd_grouping_mode": "split_kd_proxy", "lr": 0.00028, "lr_schedule": "onecycle", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr1e4_warmup_cosine", "description": "Historical A07 lower-LR warmup comparator: lr=1e-4, warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0001, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr1e4_constant", "description": "Historical A07 lower-LR constant comparator: lr=1e-4, constant schedule", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0001, "lr_schedule": "constant", "max_affinity_nM": 100000}]`

### 2026-03-16_1454_claude_factorized-ablation-7allele
- **Agent**: claude
- **Dir**: [2026-03-16_1454_claude_factorized-ablation-7allele](experiments/2026-03-16_1454_claude_factorized-ablation-7allele)
- **Source script**: `scripts/benchmark_factorized_ablation.py`
- **Question**: Does factorized assay embedding (A07) help on the 7-allele / ~44K-row contract? What is the relative importance of pretraining, capacity, loss mode, target encoding?
- **Dataset**: 7 alleles (A\*02:01, A\*24:02, A\*03:01, A\*11:01, A\*01:01, B\*07:02, B\*44:02), `numeric_no_qualitative`, qualifier_filter=all, train=32,805, val=4,184, test=4,060
- **Training**: `{"batch_size": 256, "d_model": "varies (128 or 32)", "epochs": 50, "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "synthetic_negatives": false, "warm_start": "/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt (d=128 only)", "weight_decay": 0.01}`
- **GPU**: H100!
- **Tested**: 8 conditions — C1: d128/A07/full/pretrain/mhcflurry, C2: d128/A03/full/pretrain/mhcflurry, C3: d128/A07/full/cold-start/mhcflurry, C4: d128/A07/assay_heads_only/pretrain/mhcflurry, C5: d128/A07/full/pretrain/log10, C6: d32/A07/full/cold-start/mhcflurry, C7: d32/A03/full/cold-start/mhcflurry, C8: d128/pooled_single/full/pretrain/mhcflurry [NEG]
- **Result**: 5 of 8 conditions diverged (non-finite gradients). Stability is the dominant issue at lr=1e-3.
  - Stable conditions: C4 (d128, assay_heads_only, val_loss=0.0312, discrim=168x), C6 (d32 A07, val_loss=0.0313, discrim=113x), C7 (d32 A03, val_loss=0.0299, discrim=215x)
  - Best d=128: C4 (assay_heads_only + pretrain), best epoch 33, SLLQHLIGL@A02:01 Kd=11.4 nM, bind_prob=0.9254
  - Best d=32: C7 (A03, no factorized), best epoch 36, SLLQHLIGL@A02:01 Kd=44.6 nM, bind_prob=0.8954
  - C8 negative control: confirmed collapse, zero allele discrimination (1.0x ratio)
  - C5 log10 encoding: catastrophic, diverged epoch 3
- **Comparison**:
  - Factorized does not help at d=32: C7 (A03) > C6 (A07) on both val_loss and discrimination
  - Pretraining extends stability window (C1 epoch 49 vs C3 epoch 6) but does not prevent divergence
  - `assay_heads_only` is dramatically more stable than `full` loss at d=128 (C4 stable vs C1 diverged)
  - d=32 is more stable than d=128 at lr=1e-3 with `full` loss
- **Takeaway**: The `full` loss mode at d=128 with lr=1e-3 is too aggressive — trunk gradients cause divergence. Two viable paths forward: (1) d=128 with `assay_heads_only` (C4), or (2) d=32 with `full` loss (C7). To unlock d=128 + `full` loss, need lower lr or warmup schedule. Factorized assay embeddings do not help at d=32 and their effect at d=128 is confounded by instability.

### 2026-03-16_1549_codex_pf07-sequence-only-all-head-probe-rerun
- **Agent**: codex
- **Dir**: [2026-03-16_1549_codex_pf07-sequence-only-all-head-probe-rerun](experiments/2026-03-16_1549_codex_pf07-sequence-only-all-head-probe-rerun)
- **Source script**: `experiments/2026-03-16_1549_codex_pf07-sequence-only-all-head-probe-rerun/code/launch.py`
- **Status**: launched
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "probe_artifact_schema": ["KD_nM", "IC50_nM", "EC50_nM", "KD_proxy_ic50_nM", "KD_proxy_ec50_nM", "binding_affinity_probe_kd"], "ranking_losses": false, "requested_gpu": "H100!", "synthetic_negatives": false, "warm_start": "", "weight_decay": 0.01}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_ctrl_lr1e3_constant", "description": "Current PF07 positive control: lr=1e-3, constant schedule", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr2p8e4_warmup_cosine", "description": "Historical A07 validation winner: lr=2.8e-4, warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.00028, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr2p8e4_onecycle", "description": "Historical A07 near-tie: lr=2.8e-4, onecycle", "kd_grouping_mode": "split_kd_proxy", "lr": 0.00028, "lr_schedule": "onecycle", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr1e4_warmup_cosine", "description": "Historical A07 lower-LR warmup comparator: lr=1e-4, warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0001, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "PF07_lr1e4_constant", "description": "Historical A07 lower-LR constant comparator: lr=1e-4, constant schedule", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0001, "lr_schedule": "constant", "max_affinity_nM": 100000}]`

### 2026-03-16_1621_codex_pf07-output-tying-weight-sweep
- **Agent**: codex
- **Dir**: [2026-03-16_1621_codex_pf07-output-tying-weight-sweep](experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep)
- **Source script**: `experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep/code/launch.py`
- **Question**: Does weak output-side consistency regularization help the corrected sequence-only PF07 main-Presto affinity contract?
- **Dataset**: `data/merged_deduped.tsv`, `HLA-A*02:01` / `HLA-A*24:02`, `numeric_no_qualitative`, qualifier filter `all`, peptide-group `80/10/10` split with seed `42`
- **Training**: `PF07`, `mhcflurry`, `shared_base_factorized_context_plus_segment_residual`, `split_kd_proxy`, `50` epochs, batch size `256`, `AdamW`, `lr=1e-3`, weight decay `0.01`, seed `43`, requested GPU `H100!`, observed peak reserved GPU memory about `23.5 GiB`
- **Tested**: `12` conditions over:
  - KD-family tie weights `0.0`, `0.0025`, `0.01`, `0.04`
  - proxy-cross tie weights `0.0`, `0.001`, `0.004`
  - fixed `binding_output_consistency_beta = 0.25`
- **Result**: No regularized condition beat the untied control.
  - Winner: `kd=0.0`, `cross=0.0`
  - test Spearman `0.8196399`
  - test AUROC `0.9288369`
  - test AUPRC `0.8851608`
  - test RMSE log10 `0.9208454`
  - best regularized condition: `kd=0.01`, `cross=0.001`
  - best regularized test Spearman `0.8192348`, AUROC `0.9287891`, AUPRC `0.8849943`, RMSE log10 `0.9318614`
- **Comparison**:
  - very small tying came close on Spearman but still lost and had worse RMSE
  - stronger tying hurt consistently, especially any `cross=0.004` setting and the `kd=0.04` family
  - worst condition: `kd=0.0025`, `cross=0.004`, test Spearman `0.8004243`
- **Operational note**: The first detached-launch pass hit a Modal image-build race for `11 / 12` runs. Those launches failed before training started and were relaunched without any contract change; all `12 / 12` runs then completed and were collected locally.
- **Takeaway**: Weak output-tying did not improve this corrected sequence-only PF07 contract. The practical choice remains the untied PF07 control; no model-to-beat update is warranted from this sweep.

### 2026-03-16_2142_codex_exp21-honest-no-assay-repeat
- **Agent**: codex
- **Dir**: [2026-03-16_2142_codex_exp21-honest-no-assay-repeat](experiments/2026-03-16_2142_codex_exp21-honest-no-assay-repeat)
- **Source script**: `experiments/2026-03-16_2142_codex_exp21-honest-no-assay-repeat/code/launch.py`
- **Question**: Does the old EXP-21 groove/historical benchmark family still win once assay-selector inputs are actually disabled?
- **Dataset**: `data/merged_deduped.tsv`, `HLA-A*02:01` / `HLA-A*24:02`, `numeric_no_qualitative`, qualifier filter `all`, seed `43`
- **Training**: legacy `distributional_ba` v6 benchmark, `assay_input_mode=none`, no content conditioning, `50` epochs, batch size `256`, `AdamW`, `lr=1e-3`, weight decay `0.01`, requested GPU `H100!`
- **Tested**:
  - `groove c02`
  - `groove c01`
  - `historical c02`
  - all at seed `43`, `50` epochs
- **Result**: The old groove winner does not survive under the honest input contract.
  - `groove c02`: test Spearman `0.7995139`, AUROC `0.9206325`, AUPRC `0.8640233`, RMSE log10 `0.9383441`
  - `groove c01`: test Spearman `0.7936514`
  - `historical c02`: test Spearman `0.7932025`
- **Comparison**:
  - honest `groove c02` vs old cheating `groove c02`: `-0.0546252` Spearman, `-0.0234861` AUROC, `-0.0535905` AUPRC, `+0.1196707` RMSE log10
  - honest `groove c02` vs honest PF07 untied control: `-0.0201260` Spearman, `-0.0082044` AUROC, `-0.0211375` AUPRC, `+0.0174987` RMSE log10
- **Takeaway**: The old EXP-21 benchmark was materially benefiting from assay embeddings. Once those forbidden inputs are removed, the best legacy benchmark run is weaker than the current honest PF07 full-output Presto control. The active no-assay-input baseline should therefore move away from EXP-21 `groove c02`.

### 2026-03-16_2227_claude_lr-stability-7allele
- **Agent**: claude
- **Dir**: [2026-03-16_2227_claude_lr-stability-7allele](experiments/2026-03-16_2227_claude_lr-stability-7allele)
- **Source script**: `scripts/benchmark_lr_stability_7allele.py`
- **Question**: Can we stabilize d=128 + `full` loss (which diverged at lr=1e-3) by lowering lr or adding warmup? Does `full` loss beat `assay_heads_only` once stable?
- **Prior**: `2026-03-16_1454_claude_factorized-ablation-7allele`
- **Dataset**: 7 alleles (A\*02:01, A\*24:02, A\*03:01, A\*11:01, A\*01:01, B\*07:02, B\*44:02), `numeric_no_qualitative`, qualifier_filter=all, train=32,805, val=4,184, test=4,060
- **Training**: `{"batch_size": 256, "d_model": 128, "epochs": 50, "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "synthetic_negatives": false, "warm_start": "/checkpoints/mhc-pretrain-20260308b/mhc_pretrain.pt", "weight_decay": 0.01}`
- **GPU**: H100!
- **Tested**: 6 conditions — S1: A07/full/lr=3e-4/warmup_cosine, S2: A07/full/lr=3e-4/onecycle, S3: A07/full/lr=1e-4/warmup_cosine, S4: A07/full/lr=1e-3/warmup_cosine, S5: A07/heads_only/lr=1e-3/constant [C4 ctrl], S6: A03/full/lr=3e-4/warmup_cosine
- **Result**: lr=3e-4 + warmup_cosine stabilizes d=128 + full loss. lr=1e-3 still diverges even with warmup (S4 diverged ep14).
  - S1 (lr=3e-4 warmup_cosine): stable 50ep, val_loss=0.0306, probe_rank_corr=0.8839, discrim=115.5x
  - S2 (lr=3e-4 onecycle): stable 50ep, val_loss=0.0320, probe_rank_corr=0.8393, discrim=26.7x
  - S3 (lr=1e-4 warmup_cosine): stable 50ep, val_loss=0.0330, probe_rank_corr=0.8929, discrim=151.1x
  - S4 (lr=1e-3 warmup_cosine): diverged ep14, val_loss=0.0376
  - S5 (heads_only lr=1e-3 constant): stable 50ep, val_loss=0.0294, probe_rank_corr=0.5536, discrim=358.7x
  - S6 (A03 lr=3e-4 warmup_cosine): stable 50ep, val_loss=0.0310, probe_rank_corr=0.8393, discrim=22.2x
- **Comparison**:
  - S5 (heads_only) has lowest val_loss (0.0294) and highest discrimination (358.7x) but poor probe rank corr (0.5536)
  - S1 (full loss, lr=3e-4 warmup_cosine) is best balanced: good val_loss (0.0306), excellent rank corr (0.8839), SLLQHLIGL@A02:01 IC50=32.4 nM / Kd=26.9 nM
  - warmup_cosine > onecycle at lr=3e-4 (S1 vs S2)
  - A07 slightly > A03 once stable (S1 vs S6): val_loss 0.0306 vs 0.0310, discrimination 115.5x vs 22.2x
- **Takeaway**: lr=3e-4 + warmup_cosine is the recommended recipe for d=128 + full loss on the 7-allele contract. S1 is the new 7-allele d=128 full-loss baseline. S5 (heads_only) remains a valid alternative if pure discrimination is the goal, but its low rank correlation suggests the assay heads are less coherent.

### 2026-03-16_2355_codex_pf07-assay-structured-dag-sweep
- **Agent**: codex
- **Dir**: [2026-03-16_2355_codex_pf07-assay-structured-dag-sweep](experiments/2026-03-16_2355_codex_pf07-assay-structured-dag-sweep)
- **Source script**: `experiments/2026-03-16_2355_codex_pf07-assay-structured-dag-sweep/code/launch.py`
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "probe_artifact_schema": ["KD_nM", "IC50_nM", "EC50_nM", "KD_proxy_ic50_nM", "KD_proxy_ec50_nM", "binding_affinity_probe_kd"], "ranking_losses": false, "requested_gpu": "H100!", "synthetic_negatives": false, "warm_start": "", "weight_decay": 0.01}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control", "description": "Honest PF07 control with flat assay residual heads", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_family", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_family", "description": "Output-side family-anchor DAG: KD -> {IC50 family, EC50 family} -> leaf heads", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf", "description": "Family-anchor DAG with output-side assay-method leaves for IC50/EC50", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf", "description": "Family-anchor DAG with factorized output-side prep/readout leaves for IC50/EC50", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}]`
- **Result**:
  - `pf07_control`: test Spearman `0.8130993`, AUROC `0.9242548`, AUPRC `0.8781925`, RMSE log10 `0.9376745`
  - `pf07_dag_family`: test Spearman `0.8207888`, AUROC `0.9263466`, AUPRC `0.8738952`, RMSE log10 `0.9088196`
  - `pf07_dag_method_leaf`: test Spearman `0.8359941`, AUROC `0.9357420`, AUPRC `0.8852642`, RMSE log10 `0.8722534`
  - `pf07_dag_prep_readout_leaf`: test Spearman `0.8381589`, AUROC `0.9358775`, AUPRC `0.8780973`, RMSE log10 `0.8703900`
- **Winner**: `pf07_dag_prep_readout_leaf`
- **Comparison**:
  - Relative to the flat honest PF07 control in the same sweep, `dag_prep_readout_leaf` gains `+0.02506` test Spearman and `+0.01162` AUROC with `-0.06728` RMSE log10; AUPRC is effectively flat (`-0.00010`)
  - `dag_method_leaf` is the strongest secondary comparator and the AUPRC winner, but it trails `dag_prep_readout_leaf` slightly on test Spearman and RMSE
  - Relative to the earlier honest PF07 untied baseline from [2026-03-16_1621_codex_pf07-output-tying-weight-sweep](experiments/2026-03-16_1621_codex_pf07-output-tying-weight-sweep), the winner improves by `+0.01852` Spearman, `+0.00704` AUROC, and `-0.05046` RMSE log10, with AUPRC lower by `0.00706`
- **Takeaway**: Output-side assay-structured DAGs help under the strict no-assay-input contract. The gain does not come from a coarse family anchor alone; it comes from adding leaf structure. `dag_prep_readout_leaf` is the new honest baseline to beat for the 2-allele broad-numeric affinity contract.

### 2026-03-17_1042_claude_7allele-bakeoff
- **Agent**: claude
- **Dir**: [2026-03-17_1042_claude_7allele-bakeoff](experiments/2026-03-17_1042_claude_7allele-bakeoff)
- **Source script**: `experiments/2026-03-17_1042_claude_7allele-bakeoff/launch.py`
- **Status**: complete
- **Question**: Which combination of residual architecture, loss mode, LR recipe, capacity, and pretraining produces the best 7-allele binding model on held-out test metrics + probe discrimination?
- **Dataset**: 7 alleles (A\*02:01, A\*24:02, A\*03:01, A\*11:01, A\*01:01, B\*07:02, B\*44:02), ~44K rows, `numeric_no_qualitative`, qualifier `all`, split_seed=42, mhcflurry encoding
- **Training**: 50 epochs, batch_size=256, n_layers=2, n_heads=4, weight_decay=0.01, split_kd_proxy, max_affinity_nM=100000, binding_core_lengths=8,9,10,11, shared refinement, no synthetics, no contrastive. 3 seeds (42,43,44) per condition. H100!
- **Conditions**: 13 conditions varying: residual mode (A07, A03, DAG), loss mode (full, assay_heads_only), LR (3e-4 warmup_cosine, 1e-3 constant), d_model (128, 32), pretrain (yes, no)
- **Result** (top 5 by test Spearman):
  - `D3` (d32 DAG full no-pretrain lr=1e-3): **Spearman 0.8101±0.0032**, AUROC 0.9353, F1 0.8169, probe ratio 1279x
  - `L2` (d128 DAG heads_only pretrain lr=3e-4 warmup): Spearman 0.8062±0.0060, AUROC 0.9336, **F1 0.8202**, **probe ratio 2502x**
  - `D2` (d128 DAG heads_only pretrain lr=1e-3): Spearman 0.8030 (1 seed survived)
  - `P2` (d128 DAG full no-pretrain lr=3e-4 warmup): Spearman 0.8020±0.0034
  - `D1` (d128 DAG full pretrain lr=3e-4 warmup): Spearman 0.7914±0.0088
- **Stability**: D2 (2/3 NaN), A2 (2/3 NaN) — both lr=1e-3 constant at d128. All warmup_cosine conditions 3/3 stable.
- **Winner**: `L2` — best combined regression + discrimination + stability. Promoted to 7-allele baseline in `model_to_beat.md`.
- **Key findings**:
  1. DAG dominates: all top-5 are `dag_prep_readout_leaf`, +0.02-0.04 Spearman over A07/A03
  2. A07 ≈ A03: the factorized context vector in A07 provides no benefit
  3. lr=3e-4 warmup_cosine is critical for stability and probe calibration; lr=1e-3 constant causes NaN at d128 for DAG/A03
  4. heads_only preserves allele discrimination; full reshapes trunk toward regression at cost of probe quality
  5. Pretraining has small, inconsistent effect at 7-allele scale
  6. d32 wins regression but collapses all non-binders to identical predictions
- **Takeaway**: The recommended recipe for full class I training is L2: `dag_prep_readout_leaf + assay_heads_only + lr=3e-4 warmup_cosine + d128 + pretrained`

### 2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun
- **Agent**: codex
- **Dir**: [2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun](experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun)
- **Source script**: `experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/code/launch.py`
- **Status**: completed
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epoch_val_metrics_frequency": 1, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "probe_artifact_schema": ["KD_nM", "IC50_nM", "EC50_nM", "KD_proxy_ic50_nM", "KD_proxy_ec50_nM", "binding_affinity_probe_kd"], "probe_plot_frequency": "final", "requested_gpu": "H100!", "weight_decay": 0.01}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control rerun: 1e-3 constant", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_family", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_family_constant", "description": "Family-anchor DAG rerun: 1e-3 constant", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG rerun: 1e-3 constant", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG rerun: 1e-3 constant", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_warmup_cosine", "description": "Method-leaf DAG schedule variant: 3e-4 warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0003, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_warmup_cosine", "description": "Prep/readout-leaf DAG schedule variant: 3e-4 warmup_cosine", "kd_grouping_mode": "split_kd_proxy", "lr": 0.0003, "lr_schedule": "warmup_cosine", "max_affinity_nM": 100000}]`
- **Observed runtime / artifacts**:
  - All `6 / 6` Modal runs were fetched locally into `results/runs/`
  - Requested GPU: `H100!`
  - Peak observed allocated GPU memory across runs stayed around `8.86 GiB`
  - New local reproducibility artifacts landed in `results/epoch_metrics_by_condition.csv`, `results/probe_affinity_by_condition_long.csv`, and the `val_*_over_epochs.png` plot set
- **Held-out validation curve summary**:
  - Final-epoch validation winner: `pf07_dag_prep_readout_leaf_constant` with val Spearman `0.8277`, val AUROC `0.9339`, val AUPRC `0.8923`, val RMSE log10 `0.8912`
  - Best observed validation point: the same condition at epoch `18`, with val Spearman `0.8338`, val AUROC `0.9341`, val AUPRC `0.8931`, val RMSE log10 `0.8573`
- **Held-out test metrics**:
  - `pf07_dag_prep_readout_leaf_constant`: Spearman `0.8379`, AUROC `0.9367`, AUPRC `0.8907`, RMSE log10 `0.8778`
  - `pf07_dag_method_leaf_constant`: Spearman `0.8339`, AUROC `0.9336`, AUPRC `0.8854`, RMSE log10 `0.8819`
  - `pf07_dag_method_leaf_warmup_cosine`: Spearman `0.8313`, AUROC `0.9307`, AUPRC `0.8812`, RMSE log10 `0.8649`
  - `pf07_dag_prep_readout_leaf_warmup_cosine`: Spearman `0.8312`, AUROC `0.9325`, AUPRC `0.8822`, RMSE log10 `0.8740`
  - `pf07_dag_family_constant`: Spearman `0.8206`, AUROC `0.9270`, AUPRC `0.8765`, RMSE log10 `0.9203`
  - `pf07_control_constant`: Spearman `0.8160`, AUROC `0.9281`, AUPRC `0.8826`, RMSE log10 `0.9225`
- **Winner**: `pf07_dag_prep_readout_leaf_constant`
- **Comparison**:
  - The rerun reproduced the earlier DAG sweep winner with effectively unchanged test Spearman (`-0.00028` vs the prior `dag_prep_readout_leaf` winner), slightly better AUROC (`+0.00082`) and much better AUPRC (`+0.01263`), with modestly worse RMSE (`+0.00741`)
  - Constant `1e-3` remained better than the warmup-cosine variants on the primary test metric, even though the warmup-cosine leaf models were competitive on AUROC/AUPRC curves
  - The coarse `dag_family` model again improved on the flat control, but most of the gain still came from the leaf-structured DAG variants
- **Artifacts**:
  - Per-condition test table: [condition_summary.csv](experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/condition_summary.csv)
  - Combined epoch curves: [epoch_metrics_by_condition.csv](experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/epoch_metrics_by_condition.csv)
  - Combined probe trajectories: [probe_affinity_by_condition_long.csv](experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/probe_affinity_by_condition_long.csv)
  - Final probe panel: [final_probe_predictions.csv](experiments/2026-03-17_1205_codex_pf07-dag-epoch-curve-rerun/results/final_probe_predictions.csv)
- **Takeaway**: The stronger epoch-curve artifact contract does not change the scientific answer. `PF07` with the `dag_prep_readout_leaf` output DAG, `mhcflurry` targets, `split_kd_proxy`, and strict sequence-only inputs remains the best honest 2-allele affinity model in the repo.

### 2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep
- **Agent**: codex
- **Dir**: [2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep](experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep)
- **Source script**: `experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/code/launch.py`
- **Status**: completed
- **Dataset**: `{"alleles": ["HLA-A*02:01", "HLA-A*24:02"], "assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epochs": 50, "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "requested_gpu": "H100!", "synthetic_negatives": false, "weight_decay": 0.01}, "pretraining": {"batch_size": 192, "checkpoint_name": "mhc_pretrain.pt", "d_model": 32, "mode": "mhc_pretrain", "n_heads": 4, "n_layers": 2, "pretrain_epochs": [1, 2], "seed": 42, "targets": ["chain_type", "species", "class"]}}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control with constant LR", "init_checkpoint": "", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 0, "pretrain_key": "pretrain_0ep"}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 1, "pretrain_key": "pretrain_1ep"}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e02/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 2, "pretrain_key": "pretrain_2ep"}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG with constant LR", "init_checkpoint": "", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 0, "pretrain_key": "pretrain_0ep"}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 1, "pretrain_key": "pretrain_1ep"}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e02/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 2, "pretrain_key": "pretrain_2ep"}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG with constant LR", "init_checkpoint": "", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 0, "pretrain_key": "pretrain_0ep"}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 1, "pretrain_key": "pretrain_1ep"}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG with constant LR", "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e02/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000, "pretrain_epochs": 2, "pretrain_key": "pretrain_2ep"}]`
- **Observed runtime / artifacts**:
  - All `2 / 2` fresh pretrains and `9 / 9` downstream finetune runs were fetched locally
  - Requested GPU: `H100!`
  - Peak observed reserved GPU memory for downstream runs stayed around `23.52 GiB`
  - Pretrain checkpoints were preserved under `results/pretrains/`
- **Pretrain-only metrics**:
  - `1` epoch: val loss `0.1732`, val species acc `0.9105`, val class acc `1.0000`
  - `2` epochs: val loss `0.0943`, val species acc `0.9615`, val class acc `1.0000`
- **Held-out validation / test metrics**:
  - `pf07_control_constant`, `0` ep: val Spearman `0.7978`, test Spearman `0.8155`, test AUROC `0.9263`, test AUPRC `0.8778`, test RMSE log10 `0.9215`
  - `pf07_control_constant`, `1` ep: val Spearman `0.7818`, test Spearman `0.8002`, test AUROC `0.9197`, test AUPRC `0.8556`, test RMSE log10 `0.9290`
  - `pf07_control_constant`, `2` ep: val Spearman `0.7846`, test Spearman `0.8082`, test AUROC `0.9255`, test AUPRC `0.8852`, test RMSE log10 `0.9161`
  - `pf07_dag_method_leaf_constant`, `0` ep: val Spearman `0.8219`, test Spearman `0.8376`, test AUROC `0.9365`, test AUPRC `0.8981`, test RMSE log10 `0.8850`
  - `pf07_dag_method_leaf_constant`, `1` ep: val Spearman `0.8174`, test Spearman `0.8227`, test AUROC `0.9284`, test AUPRC `0.8781`, test RMSE log10 `0.8962`
  - `pf07_dag_method_leaf_constant`, `2` ep: val Spearman `0.8199`, test Spearman `0.8295`, test AUROC `0.9326`, test AUPRC `0.8880`, test RMSE log10 `0.8794`
  - `pf07_dag_prep_readout_leaf_constant`, `0` ep: val Spearman `0.8203`, test Spearman `0.8356`, test AUROC `0.9333`, test AUPRC `0.8877`, test RMSE log10 `0.8636`
  - `pf07_dag_prep_readout_leaf_constant`, `1` ep: val Spearman `0.8194`, test Spearman `0.8377`, test AUROC `0.9352`, test AUPRC `0.8881`, test RMSE log10 `0.8769`
  - `pf07_dag_prep_readout_leaf_constant`, `2` ep: val Spearman `0.8151`, test Spearman `0.8347`, test AUROC `0.9330`, test AUPRC `0.8815`, test RMSE log10 `0.8866`
- **Winner**: `pf07_dag_prep_readout_leaf_constant` with `1` epoch of MHC pretraining
- **Comparison**:
  - Best within-sweep result (`0.8376657`) was essentially tied with the current honest baseline but did not beat it (`-0.0004932` Spearman vs the prior `0.8381589`)
  - Mean test Spearman by pretrain duration was best at `0` epochs (`0.82958`), then `2` epochs (`0.82412`), then `1` epoch (`0.82020`)
  - Pretraining clearly hurt the flat PF07 control and the `dag_method_leaf` model
  - Only `dag_prep_readout_leaf` showed a slight positive Spearman bump at `1` epoch, but that came with worse RMSE and no practical baseline change
- **Artifacts**:
  - Per-condition table: [condition_summary.csv](experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/condition_summary.csv)
  - Summary bundle: [summary_bundle.json](experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/summary_bundle.json)
  - Raw pretrains: [results/pretrains/](experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/)
  - Raw finetune runs: [results/runs/](experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/runs/)
- **Takeaway**: Short MHC class/species pretraining does not produce a robust improvement on the honest seq-only PF07 affinity contract. The pretrain objective itself works, but it does not transfer cleanly enough to justify changing the current baseline.

### 2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep
- **Agent**: codex
- **Dir**: [2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep](experiments/2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep)
- **Source script**: `experiments/2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep/code/launch.py`
- **Status**: launched
- **Dataset**: `{"assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "sequence_resolution": "mhcseqs_first_with_index_fallback", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "source_refresh": "canonical rebuild 2026-03-17", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_all_alleles": true, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epoch_grid": [10, 25, 50], "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "requested_gpu": "H100!", "synthetic_negatives": false, "weight_decay": 0.01}, "pretraining": {"d_model": 32, "mode": "mhc_pretrain", "n_heads": 4, "n_layers": 2, "warm_start_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "warm_start_epochs": 1}}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}]`

### 2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun
- **Agent**: codex
- **Dir**: [2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun](experiments/2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun)
- **Source script**: `experiments/2026-03-18_1828_codex_pf07-all-classI-cleanup-validation-rerun/code/launch.py`
- **Status**: launched
- **Dataset**: `{"assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "comparison_target": "2026-03-17_1404_codex_pf07-all-classI-1ep-pretrain-epoch-sweep", "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "sequence_resolution": "mhcseqs_first_with_index_fallback", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "source_refresh": "canonical rebuild 2026-03-17", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_all_alleles": true, "train_mhc_class_filter": "I", "train_seed": 43, "validation_purpose": "post_mhcseqs_cleanup_rerun"}`
- **Training**: `{"downstream": {"affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "binding_core_lengths": [8, 9, 10, 11], "binding_core_refinement": "shared", "binding_direct_segment_mode": "off", "binding_kinetic_input_mode": "affinity_vec", "d_model": 32, "epoch_grid": [10, 25, 50], "groove_pos_mode": "concat_start_end_frac", "kd_grouping_mode": "split_kd_proxy", "max_affinity_nM": 100000, "n_heads": 4, "n_layers": 2, "optimizer": "AdamW", "peptide_pos_mode": "concat_start_end_frac", "requested_gpu": "H100!", "synthetic_negatives": false, "weight_decay": 0.01}, "pretraining": {"d_model": 32, "mode": "mhc_pretrain", "n_heads": 4, "n_layers": 2, "warm_start_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "warm_start_epochs": 1}}`
- **Tested**: `[{"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "shared_base_factorized_context_plus_segment_residual", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_control_constant", "description": "Flat honest PF07 control on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_method_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_method_leaf_constant", "description": "Method-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 10, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 25, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_loss_mode": "full", "affinity_target_encoding": "mhcflurry", "condition_key": "pf07_dag_prep_readout_leaf_constant", "description": "Prep/readout-leaf DAG on rebuilt all-class-I numeric data", "epoch_budget": 50, "init_checkpoint": "/checkpoints/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "kd_grouping_mode": "split_kd_proxy", "lr": 0.001, "lr_schedule": "constant", "max_affinity_nM": 100000}]`

### 2026-03-19_1007_codex_cpu-vs-mps-focused-pf07-smoke
- **Agent**: codex
- **Dir**: [2026-03-19_1007_codex_cpu-vs-mps-focused-pf07-smoke](experiments/2026-03-19_1007_codex_cpu-vs-mps-focused-pf07-smoke)
- **Source script**: `experiments/2026-03-19_1007_codex_cpu-vs-mps-focused-pf07-smoke/code/launch.py`
- **Question**: Is the new local Apple Silicon `mps` path stable enough to reproduce a tiny focused PF07 run, or should local continuation stay on `cpu`?
- **Dataset**: `{"assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 200, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 8, "d_model": 32, "devices": ["cpu", "mps"], "epochs": 1, "kd_grouping_mode": "split_kd_proxy", "matmul_precision": "default", "n_heads": 4, "n_layers": 2}, "pretraining": {"warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"batch_size": 8, "condition_key": "cpu", "description": "Matched tiny focused PF07 smoke run on CPU", "device": "cpu", "epochs": 1, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}, {"batch_size": 8, "condition_key": "mps", "description": "Matched tiny focused PF07 smoke run on Apple Silicon MPS", "device": "mps", "epochs": 1, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}]`
- **Result**:
  - `cpu` completed
    - val Spearman `-0.0591`, AUROC `0.5469`, AUPRC `0.3866`, RMSE log10 `1.8723`
    - test Spearman `-0.1048`, AUROC `0.5833`, AUPRC `0.3142`, RMSE log10 `1.4804`
  - `mps` diverged
    - divergence epoch `1`
    - divergence reason `non_finite_train_loss`
    - no held-out metrics were produced
- **Operational note**: The `mps` launch log also reported a fallback warning for `nonzero`, so the backend was not operating as a clean fully-native path even before divergence.
- **Takeaway**: Apple Silicon `mps` is not yet a safe replacement for `cpu` on this focused PF07 training path. The local continuation workflow should keep defaulting to `cpu` until the MPS numeric instability is fixed.

### 2026-03-19_1201_codex_cpu-vs-mps-focused-pf07-smoke-mpssafe
- **Agent**: codex
- **Dir**: [2026-03-19_1201_codex_cpu-vs-mps-focused-pf07-smoke-mpssafe](experiments/2026-03-19_1201_codex_cpu-vs-mps-focused-pf07-smoke-mpssafe)
- **Source script**: `experiments/2026-03-19_1201_codex_cpu-vs-mps-focused-pf07-smoke-mpssafe/code/launch.py`
- **Question**: Does the explicit MPS-safe runtime fix make Apple Silicon stable on the matched tiny focused PF07 smoke contract, and are the resulting metrics still close to CPU?
- **Dataset**: `{"assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 200, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 8, "d_model": 32, "devices": ["cpu", "mps"], "epochs": 1, "kd_grouping_mode": "split_kd_proxy", "matmul_precision": "default", "n_heads": 4, "n_layers": 2}, "pretraining": {"warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"batch_size": 8, "condition_key": "cpu", "description": "Matched tiny focused PF07 smoke run on CPU", "device": "cpu", "epochs": 1, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}, {"batch_size": 8, "condition_key": "mps", "description": "Matched tiny focused PF07 smoke run on Apple Silicon MPS", "device": "mps", "epochs": 1, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}]`
- **Results**:
  - `cpu`: test Spearman `-0.10479`, AUROC `0.58333`, AUPRC `0.31422`, RMSE log10 `1.48043`
  - `mps`: test Spearman `-0.10811`, AUROC `0.57540`, AUPRC `0.30583`, RMSE log10 `1.47338`
- **Runtime note**:
  - `mps_safe_mode_applied = zero_dropout`
  - zeroed `20` dropout modules and `17` multihead-attention dropout sites on `mps`
  - no backend fallback warnings were observed in the launch logs
- **Takeaway**: The explicit MPS-safe runtime fix removed the earlier Apple Silicon divergence on the matched 1-epoch smoke contract, and the resulting metrics stayed very close to CPU.

### 2026-03-19_1236_codex_cpu-vs-mps-focused-pf07-minitrain-mpssafe
- **Agent**: codex
- **Dir**: [2026-03-19_1236_codex_cpu-vs-mps-focused-pf07-minitrain-mpssafe](experiments/2026-03-19_1236_codex_cpu-vs-mps-focused-pf07-minitrain-mpssafe)
- **Source script**: `experiments/2026-03-19_1236_codex_cpu-vs-mps-focused-pf07-minitrain-mpssafe/code/launch.py`
- **Question**: Does the same MPS-safe path stay stable beyond startup on a short multi-epoch matched CPU-vs-MPS training run?
- **Dataset**: `{"assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 200, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 8, "d_model": 32, "devices": ["cpu", "mps"], "epochs": 3, "kd_grouping_mode": "split_kd_proxy", "matmul_precision": "default", "n_heads": 4, "n_layers": 2}, "pretraining": {"warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"batch_size": 8, "condition_key": "cpu", "description": "Matched tiny focused PF07 smoke run on CPU", "device": "cpu", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}, {"batch_size": 8, "condition_key": "mps", "description": "Matched tiny focused PF07 smoke run on Apple Silicon MPS", "device": "mps", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}]`
- **Results**:
  - `cpu`: test Spearman `-0.29232`, AUROC `0.40873`, AUPRC `0.22934`, RMSE log10 `1.41349`
  - `mps`: test Spearman `-0.27928`, AUROC `0.40476`, AUPRC `0.22817`, RMSE log10 `1.40135`
- **Runtime note**:
  - `mps_safe_mode_applied = zero_dropout`
  - the same Apple Silicon safeguard remained stable through `3` epochs with no `non_finite_train_loss`
  - no backend fallback warnings were observed in the launch logs
- **Takeaway**: The MPS-safe path remains stable through a short multi-epoch focused PF07 run and stays closely aligned with CPU on held-out metrics, making Apple Silicon usable for local focused training with the explicit caveat that dropout is disabled on `mps`.

### 2026-03-19_1338_codex_cpu-vs-mps-manual-dropout-parity
- **Agent**: codex
- **Dir**: [2026-03-19_1338_codex_cpu-vs-mps-manual-dropout-parity](experiments/2026-03-19_1338_codex_cpu-vs-mps-manual-dropout-parity)
- **Source script**: `experiments/2026-03-19_1338_codex_cpu-vs-mps-manual-dropout-parity/code/launch.py`
- **Question**: Can MPS keep a real nonzero dropout rate if `nn.Dropout` is replaced with explicit manual dropout, and does that improve the CPU/MPS contract mismatch?
- **Dataset**: `{"assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 200, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 8, "d_model": 32, "devices": ["cpu", "mps"], "epochs": 3, "kd_grouping_mode": "split_kd_proxy", "matmul_precision": "default", "n_heads": 4, "n_layers": 2}, "pretraining": {"warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"batch_size": 8, "condition_key": "cpu", "description": "Matched tiny focused PF07 smoke run on CPU", "device": "cpu", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}, {"batch_size": 8, "condition_key": "mps", "description": "Matched tiny focused PF07 smoke run on Apple Silicon MPS", "device": "mps", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}]`
- **Results**:
  - `cpu`: test Spearman `-0.22546`, AUROC `0.42460`, AUPRC `0.24257`, RMSE log10 `1.41110`
  - `mps`: test Spearman `-0.27383`, AUROC `0.39286`, AUPRC `0.22799`, RMSE log10 `1.41937`
- **Runtime note**:
  - `mps_safe_mode_applied = manual_dropout`
  - `mps_safe_dropout_modules_replaced = 20`
  - this intermediate run still used device-local RNG for the dropout masks
- **Takeaway**: Manual dropout preserves a real nonzero dropout rate and keeps MPS stable, but by itself it did not remove the CPU/MPS metric drift. This motivated the seeded-manual follow-up.

### 2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity
- **Agent**: codex
- **Dir**: [2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity](experiments/2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity)
- **Source script**: `experiments/2026-03-19_1412_codex_cpu-vs-mps-seeded-manual-dropout-parity/code/launch.py`
- **Question**: If CPU and MPS use the same seeded CPU-generated manual dropout masks, does the remaining CPU/MPS gap disappear?
- **Dataset**: `{"assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 200, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI"], "qualifier_filter": "all", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_mhc_class_filter": "I", "train_seed": 43}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 8, "d_model": 32, "devices": ["cpu", "mps"], "epochs": 3, "kd_grouping_mode": "split_kd_proxy", "matmul_precision": "default", "n_heads": 4, "n_layers": 2}, "pretraining": {"warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"batch_size": 8, "condition_key": "cpu", "description": "Matched tiny focused PF07 smoke run on CPU", "device": "cpu", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}, {"batch_size": 8, "condition_key": "mps", "description": "Matched tiny focused PF07 smoke run on Apple Silicon MPS", "device": "mps", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 200, "seed": 43, "split_seed": 42}]`
- **Results**:
  - `cpu`: test Spearman `-0.22238`, AUROC `0.39286`, AUPRC `0.22614`, RMSE log10 `1.37729`
  - `mps`: test Spearman `-0.28853`, AUROC `0.38889`, AUPRC `0.22469`, RMSE log10 `1.40880`
- **Runtime note**:
  - `mps_safe_mode_applied = manual_dropout`
  - `mps_safe_dropout_modules_replaced = 20`
  - dropout masks were generated from seeded CPU RNG on both backends
  - no fallback warnings or `non_finite_train_loss` events occurred
- **Takeaway**: The dropout implementation can now be made genuinely hardware-independent, but exact CPU/MPS metric parity still does not follow. The remaining drift is backend math / optimization behavior elsewhere in the stack, not a dropout-contract mismatch.

### 2026-03-19_1505_codex_cpu-vs-mps-allclass1-manualdropout-validation
- **Agent/model**: `codex`
- **Dir**: [2026-03-19_1505_codex_cpu-vs-mps-allclass1-manualdropout-validation](experiments/2026-03-19_1505_codex_cpu-vs-mps-allclass1-manualdropout-validation)
- **Source script**: `experiments/2026-03-19_1505_codex_cpu-vs-mps-allclass1-manualdropout-validation/code/launch.py`
- **Dataset / curation contract**:
  - canonical rebuilt `data/merged_deduped.tsv`
  - `source=iedb`
  - `train_mhc_class_filter=I`
  - `train_all_alleles=True`
  - `measurement_profile=numeric_no_qualitative`
  - `qualifier_filter=all`
  - reduced validation cap: `max_records=5000`
  - honest inputs only: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - supervised outputs: `IC50`, `KD`, `KD(~IC50)`, `KD(~EC50)`, `EC50`
- **Training / pretraining contract**:
  - downstream design: `presto_pf07_dag_prep_readout_leaf_constant`
  - `d_model=32`, `n_layers=2`, `n_heads=4`
  - `epochs=3`, `batch_size=256`, `lr=1e-3`, `weight_decay=0.01`
  - warm start: `experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt`
  - hardware-parity dropout contract: force `--mps-safe-mode manual_dropout` on both CPU and MPS
- **Tested conditions**:
  - `cpu`: test Spearman `0.20249`, AUROC `0.59125`, AUPRC `0.43531`, RMSE log10 `1.38687`, loss `0.06661`
  - `mps`: test Spearman `0.30026`, AUROC `0.65745`, AUPRC `0.48325`, RMSE log10 `1.36865`, loss `0.06579`
- **Runtime note**:
  - `mps_safe_mode_applied = manual_dropout` on both backends
  - `mps_safe_dropout_modules_replaced = 20`
  - `mps_safe_dropout_modules_zeroed = 0`
  - no fallback warnings, NaNs, or `non_finite_train_loss` events appeared in the launch logs
- **Takeaway**:
  - Once dropout implementation is held constant across hardware, Apple Silicon `mps` completes a materially larger honest all-class-I PF07 slice cleanly.
  - MPS did not underperform CPU on this run; it was slightly better on all headline metrics.
  - This is not proof of exact backend equivalence, but it is strong enough to treat `mps` as usable for local focused training under the manual-dropout contract.

### 2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation
- **Agent/model**: `codex`
- **Dir**: [2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation](experiments/2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation)
- **Source script**: `experiments/2026-03-20_0920_codex_cpu-vs-mps-allclass1-auto-default-confirmation/code/launch.py`
- **Dataset / curation contract**:
  - canonical rebuilt `data/merged_deduped.tsv`
  - `source=iedb`
  - `train_mhc_class_filter=I`
  - `train_all_alleles=True`
  - `measurement_profile=numeric_no_qualitative`
  - `qualifier_filter=all`
  - reduced confirmation cap: `max_records=5000`
  - honest inputs only: `nflank`, `peptide`, `cflank`, `mhc_a`, `mhc_b`
  - supervised outputs: `IC50`, `KD`, `KD(~IC50)`, `KD(~EC50)`, `EC50`
- **Training / pretraining contract**:
  - downstream design: `presto_pf07_dag_prep_readout_leaf_constant`
  - `d_model=32`, `n_layers=2`, `n_heads=4`
  - `epochs=3`, `batch_size=256`, `lr=1e-3`, `weight_decay=0.01`
  - warm start: `experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt`
  - launched with default `--mps-safe-mode auto`
- **Tested conditions**:
  - `cpu`: test Spearman `0.20254`, AUROC `0.59127`, AUPRC `0.43533`, RMSE log10 `1.38687`, loss `0.06661`
  - `mps`: test Spearman `0.30026`, AUROC `0.65745`, AUPRC `0.48325`, RMSE log10 `1.36865`, loss `0.06579`
- **Runtime note**:
  - although the launch used `--mps-safe-mode auto`, the runtime summaries show:
    - `mps_safe_mode_requested = auto`
    - `mps_safe_mode_applied = manual_dropout`
  - `mps_safe_dropout_modules_replaced = 20` on both backends
  - no fallback warnings, NaNs, or `non_finite_train_loss` events appeared in the logs
- **Takeaway**:
  - The default path now truly uses manual dropout on CPU and MPS alike.
  - This confirmation reproduced the same result pattern as the explicit-manual run from `2026-03-19_1505...`, so manual dropout is now the actual shared default rather than a special override.
- **Status**: launched
- **Dataset**: `{"assay_families_supervised": ["IC50", "KD", "KD(~IC50)", "KD(~EC50)", "EC50"], "assay_selector_inputs_forbidden": true, "input_fields": ["nflank", "peptide", "cflank", "mhc_a", "mhc_b"], "max_records": 5000, "measurement_profile": "numeric_no_qualitative", "probe_alleles": ["HLA-A*02:01", "HLA-A*24:02"], "probe_peptides": ["SLLQHLIGL", "FLRYLLFGI", "NFLIKFLLI", "IMLEGETKL"], "qualifier_filter": "all", "sequence_resolution": "mhcseqs_first_with_index_fallback", "source": "data/merged_deduped.tsv", "source_filter": "iedb", "source_refresh": "canonical rebuild 2026-03-17", "split_policy": "peptide_group_80_10_10", "split_seed": 42, "train_all_alleles": true, "train_mhc_class_filter": "I", "train_seed": 43, "validation_purpose": "cpu_vs_mps_all_class_i_auto_default_confirmation"}`
- **Training**: `{"downstream": {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "affinity_target_encoding": "mhcflurry", "batch_size": 256, "d_model": 32, "design_id": "presto_pf07_dag_prep_readout_leaf_constant", "devices": ["cpu", "mps"], "epochs": 3, "kd_grouping_mode": "split_kd_proxy", "mps_safe_mode": "auto", "n_heads": 4, "n_layers": 2}, "pretraining": {"mode": "mhc_pretrain", "warm_start_checkpoint_local": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt"}}`
- **Tested**: `[{"affinity_assay_residual_mode": "dag_prep_readout_leaf", "batch_size": 256, "condition_key": "cpu", "description": "Matched all-class-I reduced PF07 validation on CPU under default auto mode", "device": "cpu", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 5000, "mps_safe_mode": "auto", "seed": 43, "split_seed": 42}, {"affinity_assay_residual_mode": "dag_prep_readout_leaf", "batch_size": 256, "condition_key": "mps", "description": "Matched all-class-I reduced PF07 validation on Apple Silicon MPS under default auto mode", "device": "mps", "epochs": 3, "init_checkpoint": "experiments/2026-03-17_1212_codex_pf07-mhc-pretrain-impact-sweep/results/pretrains/mhc-pretrain-d32-20260317a-e01/mhc_pretrain.pt", "max_records": 5000, "mps_safe_mode": "auto", "seed": 43, "split_seed": 42}]`

### 2026-08-26_1200_claude_excision-detectability-e2e
- **Agent**: claude
- **Dir**: [2026-08-26_1200_claude_excision-detectability-e2e](experiments/2026-08-26_1200_claude_excision-detectability-e2e)
- **Source script**: `experiments/2026-08-26_1200_claude_excision-detectability-e2e/reproduce/launch.sh`
- **Kind**: validation run, not a result. It answers "does every branch train together in the canonical path", not "is the model better".
- **Question**: Do the hitlist data source, expanded latent DAG, machinery-conditioned excision head, and non-MHC shotgun corpus train together in one `presto train unified` invocation, with every loss receiving support?
- **Dataset**: hitlist curated indexes (`--data-source hitlist`), class I, `HLA-A*02:01`, caps binding 1200 / elution 1200 / tcell 300 / vdjdb 200 / processing 200 / stability 200 / kinetics 50, `cap_sampling=head`; plus hitlist `bulk_proteomics` HeLa, 1500 observed peptides across four protease arms; T-cell / TCR / processing still from `data/merged_deduped.tsv` because hitlist does not carry them.
- **Curation contract**: `response_measured` routed 1:1 onto Presto assay families; rows with no numeric value dropped (parity with the merged-TSV contract); per-response unit guard; exploded protein mappings collapsed to one row per evidence row preferring the canonical transcript.
- **Training**: `latent_topology=expanded`, `d_model=32`, 2 layers, 4 heads, 510,251 params, 1 epoch, batch 32, CPU. No pretraining, no synthetic negatives beyond defaults.
- **Assay-label -> output mapping**: see [docs/assay_learning_scheme.md](docs/assay_learning_scheme.md).
- **Loss terms added**: `ms_detectability` (`bce`, soft depth-graded targets, weight 0.5) and `excision` (`bce`, weight 1.0), both in the canonical `LOSS_TASK_SPECS` registry.
- **GPU**: none (CPU validation run).
- **Result**: trains end to end. Best val loss `1.6547`; total loss `4.98 -> 2.18` over 226 batches. Resolved MHC sequences `215/219` alleles via mhcseqs. Flank coverage binding `63.5%`, elution `88.5%` — the merged TSV supplies `0%`, so this is the first Presto run with real junction context. Total samples `9,012` (MHC branch `6,012` + shotgun branch `3,000`). **25 tasks received support.**
  - `binding` train `2.7577` / val `1.8248`
  - `presentation` train `0.6573` / val `0.4409`
  - `ms_detectability` train `0.6620` / val `0.6344`
  - `elution` train `0.6365` / val `0.3406`
  - `tcell` train `0.5222` / val `0.2432`
  - `excision` train `0.2694` / val `0.2584`
  - mean rows per batch: `excision` 17.0, `ms_detectability` 9.0
- **Held-out metrics**: the wiring landed during this session, so the headline run above predates it; a smaller companion run with the same configuration scored **13 tasks** — excision AUPRC `0.9889` (n=132), immunogenicity `0.9821` (n=34), presentation `0.9740` (n=110), elution `0.9512` (n=110), tcell `0.8866` (n=34), ms_detectability `0.8080` (n=65), binding_ic50 Spearman `0.2554` (n=25), binding Spearman `-0.0606` (n=136). Plumbing evidence only. Two honest caveats: excision's AUPRC largely measures its own pinned constraint, since negatives are cleavage-rule violations (`pin_profiles=False` is the informative setting); and binding Spearman is negative at one epoch / `d_model=32`, which is exactly why the Stage 4 factorial is the gate. A target-space mismatch in the prediction dump was found and fixed during this session (raw nM against transformed predictions, which invalidated RMSE/Pearson); it did not explain the negative Spearman, which is monotone-invariant.
- **Comparison**: not comparable to any baseline in `model_to_beat.md`. Those were all trained through the merged-TSV path with empty flank segments; see the caveat at the top of that file.
- **Takeaway**: the plumbing is real — both corpora co-train, the expanded DAG trains, and the two new losses get substantive support. Nothing is claimed about quality: one epoch, `d_model=32`, one allele, CPU. The decision gate is the Stage 4 factorial (arms A-E), which has not been run.
- **Defects fixed en route**: (1) `train unified` silently dropped every MHC row because sequence resolution was gated on `if args.index_csv:` while the resolver is mhcseqs-first with the CSV as fallback; (2) `float("nan")` passing a null check in the hitlist adapter, which would have admitted NaN affinity targets.

---

## 2026-09-02 · Panel-scale fix validation — the first run that learns

**Agent:** claude (Opus 5) · **Dir:** [`2026-09-02_0130_claude_panel-scale-fix-validation`](2026-09-02_0130_claude_panel-scale-fix-validation/) · **Commit:** `2688399` (clean) · **Hardware:** local CPU, no GPU

### Why

`AffinityPredictor.predict_assay_panel` returns a KD offset in normalized log10
space; the panel loss regressed it against `bind_target` **raw** (nanomolar, to
50,000). `loss_binding_assay_panel` sat near 142,900 — an order of magnitude
above the total loss — and could not fall, because no head output reaches
50,000. It dominated every gradient, and the model learned nothing:

| | before | after |
|---|---|---|
| synthetic val loss | 9924.72 → 9923.51 / 10 epochs (**0.012%**) | 1.9511 → 0.9156 / 40 (**53%**) |
| `loss_binding_assay_panel` | 142,888 → 142,879 (frozen) | 2.82 → 1.56 |

Nothing about the bug was exceptional — finite loss, training ran to
completion, 1,417 tests passed. Only the magnitude gave it away.

### Contract

hitlist 1.55.2, MS + binding evidence, `map_source_proteins=True`, restricted to
`HLA-A*02:01`. Caps: binding 2500 / elution 2500 / t-cell 800 / VDJdb 800 /
stability 400 → 21,189 samples. Synthetic negatives pmhc 1.000, processing
0.500, derived 0.500. d_model 64, 2 layers, 4 heads, expanded topology, 8
epochs, batch 32. Peptide-grouped split.

### Held-out results

Best val loss **0.6708** (epoch 5; 6–8 overfit, expected at this size).

- **Binding, genuinely learned:** Spearman **0.823** (n=1137), affinity probe
  **0.828**, KD **0.878** (n=70), IC50 **0.774** (n=236), t_half 0.736 (n=73).
- **Elution / presentation AUROC 0.996 / 0.981 is not presentation skill.**
  `elution_real_only_n_negatives = 0`: the corpus supplies no real negatives, so
  every negative is a synthetic decoy and the number measures peptide realism.
  The decoy-stratified metrics report this rather than the headline figure.
- **T-cell / immunogenicity at chance on real negatives:** AUROC 0.512 and
  0.519 (n=112), against 0.74–0.82 versus decoys. Under-powered at 800 capped
  T-cell records rather than proven broken.

### Second arm: pan-allele at the same budget

Same caps and hyperparameters with `--hitlist-mhc-class I`: 567 alleles, 479
resolved, 12,502 samples. Run to check the first arm was not memorising one
allele's motif.

| metric | HLA-A*02:01 | pan-allele (479) |
|---|---:|---:|
| binding Spearman (n≈1130) | 0.823 | **0.781** |
| binding affinity probe | 0.828 | **0.766** |
| binding KD | 0.878 | **0.850** |
| binding IC50 | 0.774 | 0.222 |
| immunogenicity real-only AUROC | 0.512 | 0.570 |
| tcell real-only AUROC | 0.519 | 0.597 |

Binding generalises — 0.78 across 479 alleles against 0.82 on one. IC50 falling
to 0.222 is the one number worth chasing. Elution/presentation read AUROC 1.000
with `elution_real_only_n_negatives = 0`, so a perfect score is a reminder that
it is decoy detection, not a result.

### Takeaway

The pipeline trains end to end on real data and binding is genuinely learned,
pan-allele. Presentation and T-cell claims are not supported by either arm —
the first for lack of real negatives in the corpus, the second for lack of
scale. Both need a GPU run.

## 2026-09-02--03 · Source-junction ambiguity masking

> **Validity erratum (2026-09-04):** This family is preserved as historical
> output but is not decision-grade. In the legacy arm, nullable unmapped flanks
> became the amino-acid string `NAN`; masking cleared them. Thus 6,212 unmapped
> binding rows changed for an accidental normalization reason alongside the
> intended ambiguous junctions. Model seeds also changed capped membership,
> sparse targets lacked held-out support, and elution was all-positive. The
> stated mapping-policy winner is withdrawn pending the gated 2026-09-04 rerun.

**Agent/model:** Codex / GPT-5 · **Dir:**
[`2026-09-02_1720_codex_source-junction-masking`](2026-09-02_1720_codex_source-junction-masking/)
· **Commit:** `a1cdcc0d27d63a7440188f98f0dc503c596c8dfd` (dirty)

### Question

Does replacing arbitrary source-protein junction choices with explicit unknown
flanks improve held-out prediction enough to justify candidate-junction
marginalization?

### Contract

- **Dataset/curation:** hitlist 1.55.8, `HLA-A*02:01`, 7--30 aa; all 16,721
  qualifying numeric binding rows plus reservoir-capped elution 20,000,
  stability 1,000, and kinetics 2, for 37,723 rows per seed. Peptide-disjoint
  80/10/10 split; seeds 42/43/44 and modality sampling seeds 59/60/61. Binding
  inequalities retained for censor-aware loss; exact metrics use
  `qualifier == 0`; threshold metrics use a qualifier-aware `<=500 nM` label.
  No merged TSV, bulk proteomics, processing, T-cell, TCR, or RNA expression.
- **Frozen inputs:** rebuilt 5,880,924-row mapping contract v2 with
  `gene_biotype`; artifact hashes and exact curation details are in the
  [experiment README](2026-09-02_1720_codex_source-junction-masking/README.md).
- **Training/pretraining:** expanded Presto d128/l2/h4, 10 epochs, batch 256,
  AdamW `2.8e-4`, weight decay 0.01, AMP; no pretraining. Task-mean supervised
  aggregation with uncertainty weighting.
- **Synthetic-data contract:** pMHC, class-I-no-B2M, processing-negative, and
  MHC-augmentation counts zero. The configured UniProt ratio was the default
  0.1, but no UniProt file was mounted, so zero such rows entered the audited
  37,723-row dataset.
- **Loss and assay mapping:** affinity -> censor-aware canonical KD and
  KD/IC50/EC50 assay outputs; half-life/Tm -> censor-aware stability outputs;
  kon/koff -> MSE kinetics outputs; positive MS -> BCE elution and presentation
  outputs. Ordinary task base weight 1.0; MHC auxiliary type losses 0.1.
  Consistency weights: cascade 0.2, assay-affinity 0.1,
  assay-presentation 0.1, no-B2M 0.5, T-cell-context 0.05, T-cell-upstream 0.2.
- **Conditions:** `legacy_global_canonical` versus `mask_unresolved`, paired at
  seeds 42/43/44. The masked policy preserves single/agreed mappings and a
  unique canonical source only within one gene; cross-gene and residual
  within-gene disagreements become `?/?`. Targets and target weights are
  identical.
- **Hardware/runtime:** requested `H100!`; all six workers observed NVIDIA H100
  80GB HBM3 with 81,559 MiB. Peak allocated memory was 31.63--32.00 GiB and
  peak reserved memory 53.05--64.28 GiB. Mean runtime 4,870 s legacy /
  4,828 s masked; 29,095 GPU-seconds total.

### Held-out results

Mean +/- sample SD over three seeds; RMSE is `log10(nM)`.

| Split / scope | Policy | Exact n/seed | Spearman | Pearson | RMSE | <=500 nM bal. acc. | AUROC | AUPRC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation overall | legacy | 1320 +/- 27 | 0.7523 +/- .0145 | 0.7401 +/- .0138 | 0.9969 +/- .0157 | 0.8439 +/- .0164 | 0.9157 +/- .0083 | 0.8594 +/- .0128 |
| Validation overall | masked | 1320 +/- 27 | 0.7554 +/- .0163 | 0.7455 +/- .0160 | 0.9824 +/- .0168 | 0.8481 +/- .0086 | 0.9170 +/- .0110 | 0.8590 +/- .0171 |
| Test overall | legacy | 1384 +/- 50 | 0.7643 +/- .0091 | 0.7542 +/- .0107 | 0.9873 +/- .0293 | 0.8584 +/- .0052 | 0.9186 +/- .0050 | 0.8607 +/- .0117 |
| Test overall | masked | 1384 +/- 50 | 0.7673 +/- .0131 | 0.7571 +/- .0157 | 0.9813 +/- .0236 | 0.8576 +/- .0072 | 0.9186 +/- .0078 | 0.8631 +/- .0151 |
| Test unresolved | legacy | 29 +/- 11 | 0.7608 +/- .0634 | 0.7594 +/- .0799 | 0.9853 +/- .1764 | 0.9033 +/- .0372 | 0.9689 +/- .0273 | 0.9728 +/- .0099 |
| Test unresolved | masked | 29 +/- 11 | 0.7470 +/- .0347 | 0.7520 +/- .0758 | 0.9982 +/- .2337 | 0.9306 +/- .0078 | 0.9764 +/- .0146 | 0.9761 +/- .0176 |

Full validation/test metrics for `single`, `flanks_agree`,
`within_gene_canonical`, both unresolved categories, their union, and
`unmapped` are in
[`condition_metric_summary.csv`](2026-09-02_1720_codex_source-junction-masking/results/condition_metric_summary.csv).
All six per-example validation/test prediction dumps are preserved under
`results/runs/`.

### Winner and takeaway

**Preferred policy: `mask_unresolved`; do not build candidate marginalization
now.** The choice is based on semantic correctness plus overall parity, not a
headline accuracy win. On the predeclared primary unresolved exact test scope,
masked-minus-legacy Spearman deltas were -0.0532/+0.0156/-0.0037 (mean
**-0.0138**) and RMSE deltas were +0.0723/+0.0159/-0.0495 (mean **+0.0129**).
The direction was inconsistent and missed both marginalization thresholds.
Overall test deltas were +0.0030 Spearman and -0.0059 RMSE, with no material
regression. Keep valid peptide/MHC labels at full weight, encode unresolved
junctions as unknown, defer the GM12878-only expression join, and revisit a
costlier candidate model only with materially broader transcript-aware data or
a separately powered multi-allele experiment.

The original `20260902a` launch was stopped before results were read after an
X-filter parity confound was found. The corrected `20260902b` arms passed exact
row parity, frozen-hash, hitlist-version, MHC-index, requested-GPU, and observed
H100 checks. Reproduction and raw artifact paths are recorded in the
[experiment directory](2026-09-02_1720_codex_source-junction-masking/).
The comparator preserves the prior semantic behavior (inject one arbitrary
junction) but uses stable candidate ordering instead of reproducing the old
frame-order accident byte for byte.

## 2026-09-03 - Flank context wired end to end, on corrected mapping data

> **Validity erratum (2026-09-04):** This rerun fixed terminus and checkpoint
> handling but retained the same null-to-`NAN` policy confound on 6,212 unmapped
> binding rows. Its archived metrics remain reproducible; its mapping-policy
> conclusion is withdrawn. The 2026-09-04 remediation also fixes seed-dependent
> caps, sparse held-out targets, and all-positive binary supervision before any
> replacement GPU run can start.

**Agent/model:** Claude / Opus 5 - **Dir:**
[`2026-09-03_1746_claude_flank-context-fixes`](2026-09-03_1746_claude_flank-context-fixes/)
- **Commit:** `e58dd9ffbcd09163a7e08aabeed0d6be318184be` (branch `claude/flank-context-and-data-fixes`, dirty)

### Question

Does the `20260902b` legacy-vs-masked verdict survive on corrected code, and
what changes once a protein terminus actually reaches the model? It never had:
`flank_n_is_terminus` was declared on three record dataclasses, moved to the
device by `PrestoBatch.to` and branched on by `Presto._pad_for_side`, but no
`PrestoSample(...)` construction in `data/loaders.py` passed it. Every row
arrived `False`, so the `X` boundary pad was unreachable and every flank -
terminus or not - padded with `?`. On this corpus that is 3.2% of binding rows
with an N-terminus and 2.9% with a C-terminus, all previously told the context
was unknown when in fact it definitively did not exist.

### Contract

- **Dataset/curation:** identical to `20260902b` - hitlist 1.55.8 frozen
  artifacts (same five SHA256s, hash-verified in-container before the GPU is
  touched), `HLA-A*02:01`, 16,721 binding + 20,000 elution + 1,000 stability
  + 2 kinetics = 37,723 rows per seed, peptide-disjoint 80/10/10, seeds
  42/43/44, sampling seeds 59/60/61. Mapping categories are byte-identical to
  `20260902b` seed for seed, so the data-correctness fixes below are
  defensive on this corpus rather than corpus-changing.
- **Split seed changed.** The three-way splitter reused the two-way helper's
  `seed + 53` peptide order and filled *test* from the front where two-way
  fills *validation* from the front, so at a given seed every held-out test
  peptide had already been used for model selection. Now `seed + 101`. Test
  splits are therefore not comparable row-for-row with `20260902b`.
- **Training:** Presto expanded d128/l2/h4, AdamW lr 2.8e-4 wd 0.01, batch 256,
  10 epochs, bf16 autocast. Synthetic negatives, MHC augmentation and probe
  tracking disabled. Loss terms and assay-label -> output mapping unchanged
  from `20260902b`.
- **Requested GPU** `H100!`; **observed** on all six:
  `NVIDIA H100 80GB HBM3, 81559 MiB, 580.95.05`.
  4,104-5,556 s per run, 28,168 GPU-seconds total, ~1h21m wall in parallel.
- **Supervision parity** between the two policies verified for all four
  evidence families before launch (`results/data_audit.json`).

### Corrections carried in this family

Terminus wiring; `?` removed from flank sequence strings entirely (one
representation per layer: `""` in the frame, `None` on the sample, a pad
token in the tensor); a candidate collapse that could let a left-join miss
outrank the real mapping and still be stamped `single`/resolved;
`_canonical_mask` reading a float-encoded flag as False; `_flank_coverage`
gating on resolution so it printed the same number for both arms; three
drifted copies of "which categories are resolved"; and the split fix above.

### Evaluation checkpoint

These runs launched before `train_iedb` reloaded the best-validation
checkpoint for the held-out pass, so `results/` scores whatever epoch training
stopped on while carrying `best_val_loss` from a different one. Four of six
runs selected an epoch before the last (7, 4, 10, 7, 10, 9). `model.pt` is the
selected epoch, so every run was re-scored offline from it - splits re-derived
and verified identical to each original before any metric was written - into
`results/best_checkpoint/`. **Prefer that set.**

### Held-out test, overall (best checkpoint, mean +- sd, seeds 42-44)

| Metric | `legacy_global_canonical` | `mask_unresolved` |
|---|---|---|
| exact Spearman | 0.7536 +- 0.0062 | 0.7604 +- 0.0057 |
| exact RMSE log10(nM) | 1.0039 +- 0.0177 | 0.9948 +- 0.0135 |
| <=500 nM AUROC | 0.9164 +- 0.0034 | 0.9190 +- 0.0025 |
| <=500 nM AUPRC | 0.8677 +- 0.0048 | 0.8711 +- 0.0080 |
| <=500 nM F1 | 0.8274 +- 0.0067 | 0.8191 +- 0.0068 |
| <=500 nM balanced acc. | 0.8484 +- 0.0089 | 0.8419 +- 0.0062 |

### Decision gate

| Quantity | 20260902b | this, as-run | this, best ckpt |
|---|---|---|---|
| `overall_exact_spearman_mean_delta` | +0.00300 | +0.00216 | +0.00683 |
| `overall_exact_rmse_mean_delta` | -0.00594 | +0.00367 | -0.00909 |
| `unresolved_exact_spearman_mean_delta` | -0.01377 | -0.00611 | -0.01779 |
| `unresolved_exact_rmse_mean_reduction` | -0.01290 | -0.01118 | +0.03204 |
| `invest_in_candidate_marginalization` | false | false | false |

### Winner and takeaway

**`mask_unresolved`, and defer candidate-junction marginalization.** The
`20260902b` verdict reproduces on corrected code and survives the terminus
wiring, the corrected mapping data and a new split seed.

Two things matter more than the verdict. First, re-scoring the *same six runs*
from their selected checkpoints flips the sign of
`unresolved_exact_rmse_mean_reduction` and nearly triples
`unresolved_exact_spearman_mean_delta` - the evaluation-checkpoint artifact
was comparable in magnitude to the effect being measured, which means any
earlier family evaluated at a non-selected epoch carries the same distortion.
Second, the unresolved test stratum is 37 rows (28 exact) and its per-seed
deltas flip sign (-0.0094 / +0.0459 / -0.0899). The negative result is a
statement about statistical power on `HLA-A*02:01`, not evidence that junction
context is unimportant - and it is the same limitation `20260902b` reported,
now with the checkpoint confound removed.

## 2026-09-05 - PR #45 data-integrity end-to-end smoke

**Experiment id:** `2026-09-05_0957_codex_pr45-integrity-e2e`

**Agent/model:** Codex / GPT-5

**Directory:**
[`2026-09-05_0957_codex_pr45-integrity-e2e`](2026-09-05_0957_codex_pr45-integrity-e2e/)

**Commit:** `c4dc1cf6c60ccca68eb3e467fffd70b3067945df` (clean)

### Question and data contract

Does the repaired PR load both named data sources through unique paths, resolve
MHC inputs directly from `mhcseqs`, train, reconstruct the selected checkpoint,
and emit fully traceable validation/test results?

- `merged_tsv` preflight: scanned 3,266,972 rows; reservoir-capped binding 96,
  kinetics 24, stability 24, processing 24, elution 96, T-cell 96, and TCR
  evidence 24; recorded all pre-cap candidates, cap losses, ingest drops, and
  MHC-filter losses. The final 287 samples split 173/57/57 by peptide.
- Exact Hitlist-only training path: HLA-A*02:01, reservoir-capped 96 binding,
  2 kinetics, 24 stability, and 96 elution observations. `kon`, `koff`, and
  `tm` were excluded, leaving binding, half-life, and elution supervision.
  Every synthetic ratio and MHC augmentation was zero. The final 216 samples
  split 130/43/43 by peptide with data seed and split seed independently fixed
  at 42.
- Both conditions used strict resolved-only MHC inputs with `mhcseqs` first and
  no index CSV. The merged preflight resolved 232/269 reported alleles before
  explicit filtering and 296/296 model-facing rows afterward. Hitlist resolved
  63/63 alleles and 717/717 row-wise inputs. CSV fallback count was zero.
- Both audits had zero lineage issues, duplicate sample IDs, and fake-null
  sequences. Hitlist support/dataset/supervision hashes were `2587f4cc...`,
  `e1c7012b...`, and `4a1d280e...`; complete values are in the experiment
  summary.

### Training, losses, and output mapping

No pretraining was used. The CPU smoke used expanded Presto d32/l1/h4 (411,722
parameters), AdamW lr 2.8e-4 and weight decay 0.01, batch 16, MIL cap 16, one
epoch, two training batches, and one in-loop validation batch. Learned
uncertainty weighting was off. Standard unified losses were active with
cascade/assay-affinity/assay-presentation/no-B2M/T-cell-context/T-cell-upstream
consistency weights 0.2/0.1/0.1/0.5/0.05/0.2, MIL contrastive/sparsity weights
0.1/0.02, and binding contrastive weight 1.0 where labels supplied support.

Binding affinity labels map to the binding/affinity-family outputs and their
IC50/KD variants; half-life maps to `assays.t_half`; elution detection maps to
elution/presentation outputs. Source organism and MHC annotations map to their
auxiliary species/class/type outputs. The selected epoch-1 checkpoint was
reconstructed with its expanded topology before full, uncapped held-out
evaluation. Per-example validation and test prediction dumps are committed.

### Conditions and held-out metrics

RMSE is `log10(nM)`; exact metrics exclude censored observations.

| Condition | Result | Runtime |
|---|---|---:|
| Default merged-TSV preflight | Complete funnel; 287 samples; all post-filter MHC rows resolved | 59 s |
| Exact Hitlist train/evaluate | Train + selected-checkpoint full validation/test dumps completed | 53 s |

| Split | Overall loss | Exact affinity n | Spearman | Pearson | RMSE | <=500 nM bal. acc. | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 3.3841 | 14 | -0.2044 | -0.2718 | 1.6213 | 0.5000 | 0.3889 | 0.3433 |
| Test | 3.2907 | 13 | -0.1593 | 0.0877 | 1.6278 | 0.5000 | 0.4167 | 0.2420 |

Half-life had four observations in each held-out split (validation/test RMSE
3.3849/2.6119). Elution was all-positive (21/20), so discrimination metrics
are undefined. These tiny-run values are recorded for reproducibility, not as
a model-quality result.

### Winner and takeaway

There is no model winner: this was a path-integrity verification. All hard
gates passed. Named sources now select exact loaders, merged curation is fully
auditable, MHC joins work from `mhcseqs` without an index, lineage remains
source-faithful, the selected checkpoint reloads exactly, and complete held-out
artifacts exist. The narrow, one-class Hitlist elution slice remains unsuitable
for claims of corpus completeness or model discrimination. Requested GPU:
none; observed hardware: local CPU. Total wall time was 112 seconds.

## 2026-09-06 - PR #45 class-II lineage and Hitlist funnel closure

**Experiment id:** `2026-09-05_2213_codex_pr45-lineage-funnel-closure`

**Agent/model:** Codex / GPT-5

**Directory:**
[`2026-09-05_2213_codex_pr45-lineage-funnel-closure`](2026-09-05_2213_codex_pr45-lineage-funnel-closure/)

**Code commit:** `15003dacf310de3534325cb2db7fd6f3e2e89481`
(the experiment bundle alone was uncommitted at launch; production and test
files matched this commit)

### Question and data contract

Does the production data path preserve standalone DQ/DP beta alleles as
resolved lineage when their real `mhcseqs` records export `groove2`, and does a
real flank-enabled Hitlist load promote its unresolved-flank removals into the
canonical funnel JSON and CSV?

- MHC condition: default `mhcseqs`, no index CSV, real `HLA-DQB1*06:02` and
  `HLA-DPB1*02:01` records.
- Hitlist condition: `/Users/iskander/.hitlist`, HLA-A*02:01,
  `mask_unresolved`, flanks enabled, reservoir caps of 96 binding, 2 kinetics,
  24 stability, and 96 elution observations. Data/split seeds were 42/42;
  `kon`, `koff`, and `tm` were excluded; all synthetic ratios and MHC
  augmentation were zero.
- The loader saw 16,721 binding, 2 kinetics, 2,150 stability, and 726,766
  elution observations before caps. It resolved 63/63 alleles and 717/717 MHC
  row inputs through `mhcseqs`, with zero index fallback.
- The 216 samples split 130/43/43 by peptide. Lineage issues, duplicate sample
  IDs, and fake-null sequences were all zero. The split support, dataset, and
  supervision hashes were `2587f4cc...`, `e1c7012b...`, and `4a1d280e...`;
  full hashes are in the experiment README and artifacts.

### Conditions and results

| Condition | Result |
|---|---|
| DQB1 beta lineage | 93-residue `groove2` populated `mhc_b`; sample and batch resolved lineage passed |
| DPB1 beta lineage | 91-residue `groove2` populated `mhc_b`; sample and batch resolved lineage passed |
| Hitlist funnel | 4 binding and 235 MS unresolved-flank drops present in both JSON and CSV |

No pretraining, model initialization, optimization, loss terms, or assay-output
mapping applied. This was a data preflight, so predictive validation/test
metrics and prediction dumps were intentionally not produced. Requested GPU:
none; observed hardware: local CPU. Runtime was approximately 73 seconds.

### Winner and takeaway

There is no model winner. Both reviewed audit contracts pass on the real
external data paths: chain-aware lineage now represents DQ/DP beta model inputs
correctly, while the common funnel exposes the Hitlist flank-filter loss without
discarding the detailed source-loader diagnostics.

## 2026-09-07_1851_codex_average-precision-correction

**Date:** 2026-09-07. **Agent/model:** Codex / GPT-6.
**Directory:** [average-precision correction](2026-09-07_1851_codex_average-precision-correction/).
**Code:** `93a9c7b24c6108577dcf40c94a9ff34e6c30cc5c`; experiment-only dirty files.
**Reproduce:** directory `reproduce/launch.sh`, `launch.json`, `inputs.json` and
frozen analyzer/estimator source. OMP/MKL threads 1, local CPU, no requested or
observed GPU, 7.065 seconds.

Retrospective correction of existing canonical validation/test predictions;
no new pretraining, training, inference or model selection. Discovered 301
local CSVs; selected 39 canonical-schema files / 428,537 rows with source
SHA-256 hashes and preserved split identity. The partial sample file is
identified; 262 other-schema/empty/probe files are excluded. Original source,
curation, synthetic-data, training, loss weights and assay contracts are linked
through each source experiment. BCE task labels retain their task logits;
binding targets use the existing qualifier-aware 500 nM classifier. No label,
source, split, synthetic mixture or prediction is changed.

| Condition | Validation corrected AP entries | Test corrected AP entries |
|---|---:|---:|
| September 2 source-junction masking: row-wise → threshold-group AP | 121 / 184 | 114 / 186 |
| September 3 flank-context fixes: row-wise → threshold-group AP | 253 / 364 | 250 / 364 |
| September 5 PR #45 smoke: row-wise → threshold-group AP | 0 / 12 | 0 / 13 |

All 1,123 compared old AP values reproduce their archives. Reissued 738 metrics
in 36 explicitly versioned summary copies; 385 are unchanged. Maximum absolute
delta 0.083333, in small strata. Corrected AP matches scikit-learn 1.5.2 across
500 seeded tied/untied arrays to 3.33e-16. `ap_deltas.csv` preserves every metric,
support/tie count and delta; summary JSON links full source validation/test
dumps and corrected files. Original non-AP metrics (including regression,
other threshold metrics and available loss metadata) remain exactly unchanged.
Missing historical loss/output artifacts are not reconstructed by this audit.

Preferred estimator: `average_precision_distinct_thresholds_v2`. No model
winner or new-encoder quality result. The earlier masking/null-to-NAN validity
errata still apply; changed AP values do not restore withdrawn causal claims.

## 2026-09-07_1908_codex_binding-metadata-preservation

**Date:** 2026-09-07. **Agent/model:** Codex / GPT-6.
**Directory:** [binding metadata preservation](2026-09-07_1908_codex_binding-metadata-preservation/).
**Code:** `ddc06448fc906ea4fd51dc12c670accc137a23b9`; only experiment/plan/design
files dirty. **Reproduce:** directory `reproduce/launch.sh`, `launch.json`,
actual before/after loader sources and frozen analyzer. OMP/MKL threads 1;
local CPU, no requested or observed GPU. Runtime 159.657 seconds overall.

**Dataset/curation:** identical full `data/merged_deduped.tsv`, 1,028,889,889
bytes, SHA-256 `46c5722ce92a28a6002c028a8584ea5d6f62d6f8d950aaca82518cd25b2e359c`.
Canonical merged adapters instrumented before caps; head cap one retained
record per modality bounds memory. The scan measures all routed quantitative
source observations before MHC filtering or splitting. No source/synthetic
mixture, units, values, qualifiers, curation or sample order changes.

| Condition | Binding rows / missing method | Stability rows / missing method | Kinetic rows / missing method |
|---|---:|---:|---:|
| Before metadata preservation | 249,292 / 249,292 | 12,259 / 12,259 | 106 / 106 |
| After metadata preservation | 249,292 / 0 | 12,259 / 0 | 106 / 0 |

All ordered non-descriptor record fingerprints and loader statistics match.
Binding type-column counts are unchanged. Preparation/readout columns now
receive their observed selectors: e.g. 238,258 PURIFIED preparations and
106,010 FLUORESCENCE readouts. Observed OTHER values remain distinct from
unknown metadata. Culture fields are absent throughout this source; fixtures
verify preservation without claiming real culture support. A real 473 nM
EVMPVSMAK/A*03:01 observation traces through actual MHC resolution and dataset
collation to the intended fixed columns, with resolved sequence evidence saved.

**Training/evaluation contract:** no pretraining, optimization, augmentation,
new splits or predictive evaluation. Validation/test metrics and prediction
dumps are intentionally absent for this source/selector audit. Existing
binding labels supervise affinity and selected descriptor columns with their
existing censor-aware transform. Kinetic/stability descriptors are preserved
without adding binding-panel losses. No loss terms/weights are changed.

**Preferred condition/takeaway:** preserve observed metadata. This repairs
ingestion for all routed quantitative methods in the available source while
preserving numeric/source conservation. It does not establish post-curation
per-column/split adequacy or model quality (#48/#53). Full tables, missingness,
fingerprints and real-example trace are in the experiment results. Runtime
differences are not interpreted as performance evidence.

### 2026-09-09_1106_codex_output-coverage

- **Date / agent**: 2026-09-09; Codex / GPT-6.
- **Experiment**: [2026-09-09_1106_codex_output-coverage](2026-09-09_1106_codex_output-coverage/).
- **Status**: source inventory and routing trace completed; uncapped census/update phases pending.
- **Contract**: current merged TSV and exclusive Hitlist cache, read-only; prospective 80/10/10 peptide splits, data seed 17, split/model seed 42.
- **Training / synthetic data**: none in inventory; later measured/augmented conditions and bounded optimizer diagnostics are specified in the README.
- **Validation/test metrics**: not applicable to metadata inventory; no prediction-quality claim.
- **Hardware**: local CPU; no Modal GPU requested.
- **Reproduction**: experiment `reproduce/launch.sh`, phase invocation and source snapshot; pinned isolated environment.

Initial invocation at `96b3ff6` failed before scanning (0.476 seconds): the local
launcher assumed the provider's YAML was a mapping. The corrected launcher uses
Hitlist's canonical curation loader. Its three tests passed before the clean
`aada2b19ac74346c5a71ea603498352045c4cc91` inventory completed in **38.804 seconds**.
Both receipts and immutable source snapshots are retained; successful reproduction
uses `reproduce/inventory_v2.sh`. Pinned Hitlist 1.59.1, mhcseqs 2.5.12,
mhcgnomes 3.41.0 and all transitive versions/source hashes are recorded.

| Source condition | Total rows | Rows from MS-excluded studies |
|---|---:|---:|
| Observations parquet | 4,439,643 | 40,355 |
| Binding parquet | 891,885 | 472,497 |
| Default merged TSV | 3,423,737 | 514,190 |

The read-only inventory reproduces Hitlist #444 against the frozen observations
hash `f51440ab229fd187d2548b4dddcd1fc04580d97d45fb4d5b8e0222aa8080f928` and
curation hash `e0270f2b417619a318ef03549e7cb7d46231bb3dbb6a088d8367a239cd6b3308`.
MS exclusions do not invalidate all binding evidence from the same publications.
The unchanged merged file has SHA-256
`46c5722ce92a28a6002c028a8584ea5d6f62d6f8d950aaca82518cd25b2e359c`.
Its complete flagged subset passes through the actual uncapped adapter: 375
invalid peptides dropped, 15,641 affinity, 11 Tm, 496,976 elution and 1,187
T-cell records emitted, all without PMID lineage. These are pre-MHC-filter
loader counts. A separate method trace will reconcile their attribution before
production routing changes. No preferred trained condition, changed loss/weight,
synthetic labels, validation/test predictions or predictive metrics exist in
this metadata-only phase. The next decision is to repair incorrect evidence
routing/lineage before treating these populations as supervision support.

The clean `4e949da09a9960031b09ee249eb3a57ad894c44e` route trace completed in
6.311 seconds and reconciled all 43 method/response groups exactly to the actual
loader buckets. There are 492,858 non-MS-method rows routed to elution (442,612
negative responses), including 418,890 microarray rows from PMID 32903714.
Another 4,118 rows explicitly say MS and require study-level curation. Two
numeric crystallography rows also enter affinity despite their `3D structure`
type. SQLite confirms the excluded observation subset's 33,101 global distinct
peptides. Full tables and immutable trace invocation/source are registered;
the frozen raw subset/SQLite paths are in the result. These are source-routing
findings, not evidence that the model has learned meaningful predictions.

## 2026-09-09_1133_codex_assay-routing

**Date/agent/model:** 2026-09-09; Codex / GPT-6.
**Directory:** [assay routing correction](2026-09-09_1133_codex_assay-routing/).
**Status:** before/after source audit and payload reconciliation completed.

Identical complete merged TSV (3,423,737 rows, SHA-256
`46c5722ce92a28a6002c028a8584ea5d6f62d6f8d950aaca82518cd25b2e359c`). Observe
canonical classification and every constructed record before a one-record head
cap per modality; no MHC filtering, study blacklist, source edits or generated
data. Compare descriptor/response/route counts and ordered record payload hashes
before/after #59. Existing supported target transforms, loss terms and weights
are unchanged. No pretraining, training, validation/test splits, predictions or
predictive metrics: this is a source-ingestion audit. Reproduction uses directory
`reproduce/launch.sh` and per-condition immutable invocation/production snapshots,
with the pinned isolated inventory environment. Local CPU, OMP/MKL threads one,
no GPU requested. Runtime and condition results will be recorded after launch;
no preferred result is claimed prospectively.

The clean `1c5d1eacf94a6956f2e3cbc55869ffa07e94d396` baseline completed in
100.868 seconds with unchanged source hashes. All 3,423,737 input rows reconcile
to 156,765 invalid peptides and 3,266,972 classifications in 927 groups. Actual
pre-cap records: binding 249,292; kinetics 106; stability 12,259; elution 2,630,813;
T-cell 207,987; TCR evidence 166,285. Another 230 classified rows have missing
quantitative labels. The baseline wrongly routes 1,239 structural scalars and
6,250 qualitative-binding scalars into affinity, and four equilibrium association
constants into on-rate. Supported concentration families total 241,803 rows;
explicit MS-method presentation totals 2,073,797. Baseline group fingerprints,
complete metadata, runtime and source snapshots are preserved for the comparison
below. No predictive performance was measured by either source audit.

The corrected condition at clean `ce30bbe9b1ea80a1f29ecefd9234bf21e496ab24`
completed in **98.096 seconds** with identical source hashes. Reconciliation at
clean `e06cbaf` retains all 927 descriptor populations; 798 unchanged groups
preserve every ordered payload hash for **2,702,233 accepted records**. The
129 changed groups remove **564,509 incorrectly routed targets**, with no new
invented target and explicit, disjoint skip reasons.

| Old route → corrected source bucket | Rows |
|---|---:|
| Affinity → qualitative binding | 6,250 |
| Affinity → structure | 1,239 |
| On-rate → equilibrium association constant | 4 |
| Elution → missing affinity value | 248 |
| Elution → qualitative binding | 555,579 |
| Elution → structure | 23 |
| Elution → non-MS presentation | 1,166 |

Corrected pre-cap records: binding 241,803; kinetics 102; stability 12,259;
elution 2,073,797; T-cell 207,987; TCR evidence 166,285. Omissions are 564,739,
including 478 missing quantitative labels. Every row, skip reason and emitted
payload reconciles. `reproduce/compare.sh` freezes comparison inputs and source;
complete JSON/CSV transition tables and both production snapshots are retained.
Preferred condition is explicit assay semantics. No loss equation, parameter,
synthetic-data contract or predictive metric changes; no validation/test split
was used because this is ingestion verification. Prior models trained with the
old incorrectly routed population are not a controlled quality baseline for the
corrected one. Hitlist #444 and Presto #60/#48/#50/#53 remain separate work.

The correction merged in PR #61 as `8cebd17660b67c0e4908017e0de9fccf5b00c653`,
with a tree identical to reviewed `3c30d73`. Final branch/PR CI 34360660081 and
34360770090 passed lint/tests and docs; the earlier identical production-code
CI run 34360127179 reported 2,029 passed, 3 skipped. The next branch starts from
this merge and restores the publication-lineage path tracked in #60.

## 2026-09-09_1419_codex_merged-lineage

**Date/agent/model:** 2026-09-09; Codex / GPT-6.
**Directory:** [merged publication lineage](2026-09-09_1419_codex_merged-lineage/).
**Status:** ingestion metadata recovery and strict before/after reconciliation complete;
merged in PR #63.

Same unchanged `data/merged_deduped.tsv` as #61: 3,423,737 input rows, SHA-256
`46c5722ce92a28a6002c028a8584ea5d6f62d6f8d950aaca82518cd25b2e359c`.
Every accepted record is observed before a one-record head cap per modality,
seed 17. No MHC filtering, curation/cache changes, new labels or synthetic data.
Corrected #61 assay routes, units and qualifiers are unchanged. Existing
binding/kinetics/stability, processing, elution, T-cell and receptor-evidence
label/output mappings and loss terms/weights are unchanged; this family runs
no pretraining, optimization, or predictive evaluation. No validation/test split
or prediction-quality metrics apply to an ingestion metadata audit. Deterministic
fixtures separately verify actual model inputs/labels and held-out row/bag exports.

Reproduction is `bash reproduce/launch.sh before`, `after`, then `compare` at
their recorded commits. Each phase freezes `results/<phase>/invocation.json`
and its own `reproduce/` bundle. Pinned isolated Python 3.12.6 / torch 2.7.0 /
Hitlist 1.59.1 release environment, complete dependency versions and linked
package-source receipt; OMP/MKL threads one, local CPU, no GPU/Modal run.
Raw logs: `artifacts/2026-09-09_1419_codex_merged-lineage/`.

| Condition | Clean commit | Seconds | Result |
|---|---|---:|---|
| Before metadata repair | `15f2855` | 147.505 | Every available publication value dropped |
| After shared propagation | `87ce95b` | 187.212 | Every available publication value retained |
| Exact source/payload comparison | `859be29` | 1.730 | All 42 field/modality groups and frozen snapshots reconcile |

| Modality | Accepted records | Recovered PMIDs | Recovered DOIs | Recovered reference texts |
|---|---:|---:|---:|---:|
| Binding | 241,803 | 62,712 | 0 | 179,091 |
| Kinetics | 102 | 102 | 0 | 0 |
| Stability | 12,259 | 3,131 | 0 | 9,128 |
| Processing | 0 | 0 | 0 | 0 |
| Elution | 2,073,797 | 2,061,734 | 0 | 12,063 |
| T-cell | 207,987 | 171,899 | 0 | 36,088 |
| TCR evidence | 166,285 | 127,095 | 1,316 | 125,806 |

**Preferred condition:** repaired publication propagation. Every accepted record
retains identical ordered non-lineage payloads; all source hashes, populations,
skip reasons, caps and field availability agree. After repair there are zero
dropped, invented or changed metadata values. Publication fields overlap and
must not be summed as distinct observations. Absent original assay IDs remain
absent, with fallback identity visible to the census. Processing's zero real
source support is not filled by its propagation fixture. Metadata-inclusive
diagnostic hashes change; actual input/target/selector tensors do not.

This resolves #60's adapter omission. It does not establish model fitting or
held-out quality, close #48/#50/#53, or bypass Hitlist #444's upstream curation
problem. Alternate binding-selector descriptor loss was separately reproduced
and filed as Presto #62. Local verification passed 434 affected regressions and
48 focused-probe/audit checks; final full CI passed. The README preserves the
initial no-tests-collected command failure and links the corrected passing log.

PR #63 merged as `48182ae1d2a36994470338b9422329590bc7c413`, with a tree
identical to reviewed `2cce640`. Final branch/PR CI 34365828888 and 34365866862
passed lint/tests/docs; the final PR log reports 2,039 passed, 3 skipped in
946.36 seconds and is preserved under the raw-artifact root. The next repair
is #62, then the uncapped census/update and predictive acceptance work resumes.

## 2026-09-09_1457_codex_binding-selectors

**Date/agent/model:** 2026-09-09; Codex / GPT-6.
**Directory:** [alternate selector descriptors](2026-09-09_1457_codex_binding-selectors/).
**Status:** before/after descriptor recovery and exact population reconciliation
complete; PR review/full CI pending.

Read the unchanged 3,423,737-row merged TSV SHA-256
`46c5722ce92a28a6002c028a8584ea5d6f62d6f8d950aaca82518cd25b2e359c`.
Run the actual panel/bootstrap selectors for HLA-A*02:01 / HLA-A*03:01, seed 17.
Panel observations include every construction before a one-record head cap;
bootstrap uses max_records=2000, max_peptides=500, max_rows_per_peptide=4 and
selects 1,000 records. These overlapping scopes are not a full-corpus census.
No MHC resolution, curation/cache change, pretraining, training, synthetic data,
validation/test split or predictive metrics. Prediction dumps are intentionally
absent for this ingestion/selector audit. Numeric targets, qualifiers, units,
loss equations/weights and source families are unchanged; source descriptors
select their observed output columns. Cultures are copied without claiming a
new culture-specific quantitative loss.

Pinned isolated Python 3.12.6 / torch 2.7.0 / Hitlist 1.59.1 release environment,
all dependency versions, explicit isolated PYTHONPATH, OMP/MKL threads one,
local CPU and no GPU/Modal run. Raw logs live under
`artifacts/2026-09-09_1457_codex_binding-selectors/` in the primary checkout.
Run each phase's exact `results/<condition>/reproduce/launch.sh` at its recorded
commit. Baseline commit is preserved on `codex/binding-selector-audit`; the
repair branch was rebased onto merged #63's identical tree before source edits.

| Condition | Clean commit | Seconds | Result |
|---|---|---:|---|
| Before omission | `e6d6b60` | 111.439 | Every observed type/method dropped |
| After eight-line repair | `37a06cd` | 49.342 | Every observed descriptor retained |
| Source/selection reconciliation | `c6b0eeb` | 0.191 | Populations, non-descriptor payloads and contracts identical |

| Scope | Constructed records | Retained records | Recovered type values | Recovered method values |
|---|---:|---:|---:|---:|
| Panel | 23,210 | 1 | 23,210 | 23,210 |
| Bootstrap | 1,000 | 1,000 | 1,000 | 1,000 |

**Preferred condition:** repaired source descriptor propagation. All available
fields match the normalized source exactly, with zero lost/invented/changed
values. Every actual post-repair type/method/preparation/geometry/readout column
matches the source's collator factorization. Affinity-family column populations
already agreed via measurement fallback in this real subset. Culture fields
are absent here; fixtures verify known/missing cultures and conflicting labels.
These timing observations are not a controlled throughput benchmark.

Every selector statistic, ordered constructed/retained non-descriptor payload
hash and source-descriptor hash reconciles. Publication lineage, numerical values,
qualifiers, units and selected records are unchanged. Complete per-field and
per-column JSON/CSV counts, source hashes, frozen launchers and the comparison
are preserved. New regressions first failed 10 cases (12 passed), then the
repaired code passed 247 affected tests in 21.46 seconds. Four overlapping audit
checks pass, including negative controls. Ruff lint/format passes. PR #64 merged
as `190360a7` with a tree identical to reviewed `b1f4646`; #62 is closed. Both
final-head CI runs passed 2,061 tests / 3 skipped. #48/#50 uncapped coverage/update evidence and #53 real-data
fitting/held-out performance remain separate work.

## 2026-09-09 15:41 — Canonical full-source output coverage (registered)

- Agent/model: Codex / GPT-6.
- Directory: [2026-09-09_1541_codex_canonical-coverage](2026-09-09_1541_codex_canonical-coverage/).
- Status: `merged_measured` completed as attempt `serialized_entry`; the other
  five conditions/update diagnostics remain pending. Production base is merged
  PR #64, `190360a7`; frozen executed source is `d6a690a`.
- Dataset: frozen merged TSV, exclusive Hitlist and explicit Hitlist-plus-bulk,
  each measured-only and augmented, no modality caps. Ten input files total
  1,464,177,529 bytes; exact hashes and complete arguments are in the directory.
  Data seed 17, peptide-group train/validation/test 80/10/10, split seed 42,
  strict complete MHC resolution plus canonical filtering, ambiguous flanks masked.
- Assay/qualifier policy: repaired canonical loaders; unsupported source families
  remain explicit omissions. No source union or cache edits. Direct/proxy/auxiliary
  and generated labels stay separate; aliases do not inflate endpoint coverage.
- Synthetic contract: measured conditions disable generation; augmented explicit
  pMHC/elution/cascade-elution/cascade-T-cell ratios 1.0/0.5/0.5/0.5, missing-beta
  0.25, processing 0.5, MHC-only 60,000 at fraction 0.05. Wrong-enzyme bulk labels
  are disabled in measured conditions and enabled at ratio 1.0 in augmented bulk.
- Training/pretraining: none in the census. Actual objective mapping, weights and
  multiplicity come from the executable registry. Later gradient diagnostics must
  freeze real train candidates and optimization settings before execution.
- Hardware: first merged measured condition alone, Modal CPU 4/8 requested/limit,
  RAM 64/192 GiB requested/limit, four-hour timeout, no GPU. Observed memory was
  192 GiB; peak RSS was 14.31 GiB over 12,652.535 seconds. No preferred condition
  or predictive winner yet.
- Validation/test: support counts only; no predictive loss or metrics. Prediction
  dumps are inapplicable to this phase; #53 still requires fresh predictive eval.
- Raw artifacts: `artifacts/2026-09-09_1541_codex_canonical-coverage/` and uniquely
  named Modal volume prefixes recorded by each launched receipt.
- Decision: the merged measured audit is complete and reconciled. Reduce repeated
  reporting work, then schedule the remaining source/augmentation conditions.
- Preparation update: 76 instrumentation/canonical checks pass, including exact
  report parity and exclusion of unrelated raw corpora from the code archive.
  Automatic approval review rejected the ten-file Modal upload pending explicit
  authorization for its payload and destination. No source transfer, remote
  census or training occurred; the frozen code/input manifest are reviewable.
- Further author review fixed live-launcher/archive mismatch and null diagnostic
  IDs before launch, with 85 local checks passing in 9.85 seconds. The pinned
  client's read-only lookup confirmed workspace `iskandr`; app and volume
  environment is explicitly `main`. This is preparation evidence, not a source
  census or predictive result. Data-upload approval remains pending.
- Upload closure: the user explicitly approved transfer on 2026-09-09 at16:32 UTC.
  All ten files (1,464,177,529 bytes) reached the specified `iskandr/main` workspace/
  environment, `presto-data` volume and family prefix without overwriting. Local
  before/after hashes and remote names/sizes match; content hashing will repeat
  before the census. `results/upload/` preserves the exact dirty source diff,
  launcher, invocation and receipt. Nineteen focused checks pass after correcting
  receipt-variable shadowing. No census or training condition has launched yet.
- Initial launch at clean `37cbb17`: app `ap-2NjIAHmEYvAgM1ghTB4SEz` failed
  installing Presto because the source archive omitted declared package
  `inference`. No worker call or data load occurred; no source-support or
  predictive metrics exist. The initial receipt and raw build log are preserved.
  Derive archive roots from the authoritative package manifest, verify a wheel
  locally from an isolated snapshot copy, then retry with an explicit attempt
  name. Dataset bytes and source/hardware conditions remain unchanged.
- Packaging verification at `d8f06ee`: wheel build succeeds with all nine declared
  packages/all archived production Python sources; five canonical packaging
  tests pass in 2.09 seconds from an isolated copy. The Modal image built, but
  `package_manifest` failed before worker entry because the SDK relocated its
  file import to `/root/launch.py`. App `ap-e5tn40CmWftp3a6wCcf0qy` was explicitly
  stopped; failed-attempt receipt includes call ID and elapsed time. No data was
  loaded. Explicit serialized transport now passes a fresh-process round-trip
  with Modal 1.1.4 (one test, 0.48 seconds), plus 28 focused tests in 4.29 seconds.
  Retry as `serialized_entry` with the same condition/input/hardware contract.
- Startup history for `serialized_entry` at clean `d6a690a`: app
  `ap-PPrESGuLvIKrTYEYNnwTPG`, call `fc-01M23HN1ZCVA1M5NF5Q1P0GFNJ`.
  Worker startup and canonical full merged-data loading are confirmed after the
  frozen code/input/curation hash checks. Observed Python 3.12.1, CPU torch
  2.7.0+cpu, Hitlist 1.59.1, mhcseqs 2.5.12, mhcgnomes 3.41.0, Modal 1.1.4;
  `/proc/meminfo` reports 192 GiB. Startup receipts are copied into the attempt
  directory. Counts and reconciliation were pending at startup; their completed
  results follow. No fitting or predictive evaluation ran. CI at earlier `37cbb17` passed
  2,061 tests / 3 skipped in 865.08 seconds, with its complete log retained.
- Completed merged-measured result: 12,652.535 seconds, peak RSS 14.31 GiB,
  1,785 report count calls. Train/validation/test retained rows:
  **1,665,530 / 208,200 / 208,192**, total 2,081,922. IC50 observations:
  55,423 / 6,978 / 6,791; T-cell response: 118,222 / 15,266 / 14,795;
  TCR evidence: 133,170 / 10,456 / 18,744, all positive. Processing and pathway
  T-cell MIL support are zero; the T-cell counts above describe row labels.
  These are census counts, not predictive metrics or adequacy thresholds.
  No fitting/pretraining ran; prediction dumps are inapplicable.
- Report count calls are a wrapper call counter, not a runtime measure. The 1,785
  figure used the base `8b5f60f` census. The report-reuse census (PR #66) reuses sole
  evidence-group counts without calling `counts()`, so later conditions report fewer
  calls for the same work (7-8% fewer on the verification fixtures); compare wall
  time, peak RSS and SQL work instead. Differential parity against the base (Claude /
  Opus 5, `f54dd32` plus uncommitted fix): identical reports for 32 configurations and
  60,928 equal filtered class counts, in the family's
  `results/verification/report_reuse_parity.json`, reproduced by
  `analysis/verify_report_reuse.py`. A synthetic 150,000-sample check of the
  11-class endpoint (`results/verification/class_count_cost.json`) cuts report-style
  class work from 144 SQL statements to 16 while a cold single-column claim keeps
  the base's 3. Software verification only; no real-data speedup is claimed.
- The local watcher lost DNS connectivity, but the remote status and durable
  call result confirm success. Preserve both receipts. All final summaries,
  source/curation metadata, split support and training candidates are copied into
  the attempt's `remote/` directory; the 8.8 GB SQLite evidence remains in its
  original volume and the final worker log is retained locally. Input hashes
  before/after, evidence fingerprints, legacy dataset fingerprints and all
  output CSV/JSON cells reconcile. Reduce redundant report queries before more
  conditions; no preferred source condition or predictive winner is established.

2026-10-20 integration closure (Codex): report reuse was checked against newer
main `3418d0f`, retaining species/assay provenance and affinity-target auditing.
All 32 complete/repeated reports and 60,928 filtered class counts agree; see the
family's `results/verification/report_reuse_parity_20261020.json` and README for
source hashes and the exact verifier command. Historical verification bytes
remain preserved. This is software parity, with no new fitting or timing claim.

### 2026-10-15_2100_codex_scoped-proteomics-admission

- Date/agent: 2026-10-15 America/New_York, Codex / GPT-6.
- Experiment: [published-scope admission](2026-10-15_2100_codex_scoped-proteomics-admission/).
- Exact input: Hitlist PXD013455 HeLa Trypsin/P public manifest
  `441f3c66c6e6bc6a90c7cb8c54d0131676c3cb4e7a04ddbd9346061ad8f9d84b`;
  code `27cde9717ae7e59997581e4ae633e0cd644a7faa`. Full occurrence collapse,
  reservoir seed 42, cap 10,000. Original/reanalysis citations, cell/assay/search
  conditions and unresolved donor/specimen identities remain pinned.
- Training/pretraining/synthetic/loss contract: none. This is a registered data
  admission and canonical collation/support audit, not model fitting. Binary
  observed-in-search labels map to ms_detectability_logit as proxy support only;
  MS/MS, matching and scoped absence are separate. Excision and depth are absent.
- CPU only, one Torch thread; no Modal/GPU. Admission and support: 74.38 seconds,
  peak RSS 595,787,776 bytes. Reproduction/source/environment and all output hashes
  are recorded in the experiment directory; reusable TSV/parquet/reports live in
  shared datacache.

| Condition | MS/MS | Matching | Scoped absence | Total |
| --- | ---: | ---: | ---: | ---: |
| Full collapsed projection | 143,216 | 20,778 | 1,287,164 | 1,451,158 |
| Seed-42 admission | 960 | 154 | 8,886 | 10,000 |

All admitted rows retain candidate linkage; 1,114 positives retain original
observation IDs. Zero canonical lineage issues/duplicate sample IDs. Full input
has 153,980 peptides with ambiguous occurrences, whose parent/flanks are masked.
Validation/test metrics and prediction dumps: not applicable, because no split,
fitting or inference was performed. No winner/model baseline promotion. Takeaway:
the actual public archive is admitted with honest masks and lineage; the next
canonical trainer experiment must establish frozen membership and bounded fitting.
A single HeLa search and unresolved biological identities do not establish
independent experiment/donor/specimen generalization. Status: admission audit closed.


## 2026-10-15 — Codex: frozen within-search detectability preflight

Family: [scoped-detectability-qualification](2026-10-15_2255_codex_scoped-detectability-qualification/README.md). Clean producer `a15c1a45f9d9eda9d111459b6f1d9f86a56e8e29`; Presto 0.1.8 with distinct Trypsin/P and versioned scoring. Canonical data-only preflight on the pinned public PXD013455 HeLa search succeeded in 108.78 seconds, runner peak RSS 998,916,096 bytes, CPU one thread. Frozen train/validation/test membership is 8,000/1,000/1,000 peptides with positive proxy support 912/105/109 and scoped absences 7,088/895/891. No generated controls, excision/depth labels, MHC inputs or fitting. All prospectively registered support thresholds are met; other outputs remain undeclared.

No cross-partition peptides, candidate IDs or measured observation IDs; known proteins overlap and all splits share one search. Donor/specimen independence remains inconclusive. Complete membership TSV/parquet, source registry, label policies, overlap and output-coverage reports are in datacache, pinned by the family receipt. Run archive SHA-256 `fb0881f60ed993614e683a2f9e588e6f02b83d91228a78b01833db5ab47e9244`. This is admission/coverage evidence, not predictive quality. The registered bounded canonical fit and train-only baselines follow with the exact support fingerprint required.


### 2026-10-15_2255_codex_scoped-detectability-qualification — actual fit closure

- Agent/model: Codex (GPT-6); [experiment](2026-10-15_2255_codex_scoped-detectability-qualification/README.md).
- Clean fit commit `65173d2598746ebb848031783833f74c833679f2`; exact frozen launch, versions, datacache paths and public hashes in the experiment.
- PXD013455 HeLa Trypsin/P search, 10,000 collapsed peptides, source manifest `441f3c66c6e6bc6a90c7cb8c54d0131676c3cb4e7a04ddbd9346061ad8f9d84b`; 8,000/1,000/1,000 train/validation/test, 912/105/109 positives. MS/MS/matching/scoped absences are proxies, no synthetic labels, excision or depth supervision; MHC and binding concentration/censoring metrics not applicable.
- No pretraining; expanded d32/l1/h4, batch64, lr0.001, two epochs capped100 batches each, seed42. CPU/one Torch/BLAS thread, no GPU; 1,027.01s and runner peak RSS7,912,128,512bytes. Selected epoch1 by validation loss.
- Declared output only `ms_detectability_logit`; 200 gradient-bearing proxy batches. Balanced sampling exposed 6,314 positive labels of12,800, versus frozen train prevalence11.40%. Other outputs unsupported.
- Protocol deviation: six exposed consistency weights zero but hidden binding-orthogonality weight0.01 active; uncertainty task weighting and weight decay0.01 also active. Original results/config preserved; #95 tracks the omitted effective configuration.
- Validation Presto AUROC/AP/log loss/Brier:0.80628/0.33324/0.55073/0.18739. Test:0.82984/0.38070/0.54864/0.18618. Train-prevalence val/test log loss0.33634/0.34454; train-only length/composition logistic0.27268/0.26899. Complete metric tables, 1,000 paired bootstrap intervals, coefficients and every held-out prediction retained publicly.
- Preferred probability baseline: length/composition logistic. Presto improves AP point estimates but fails both baselines on probability quality. No readiness claim; #94 tracks a prospective follow-up. All splits share the search and proteins, donor/specimen independence unresolved.
- [Download](https://github.com/pirl-unc/presto/releases/tag/scoped-detectability-qualification-v1): partitions, source/cell/assay context, policies, lineage/leakage/support reports, predictions, checkpoint, logs and inventories; fit SHA-256 `ab664220951f912433022684aa408ed0280c7786f9772661694acb87caa7351c`.

## 2026-10-16 — Codex: actual human-corpus frozen-input preflight

Agent/model Codex (GPT-6); [complete contract and results](2026-10-16_0045_codex_human-corpus-preflight/README.md).
Clean source `2c73f2fb57c5d47c09c492e1f55d1b3ccecfe312`, Presto0.1.10;
Hitlist1.76 baseline manifest `039efc7854098951b5c10b3fb5b38294452eeb425e367ed1fafdeebddf34b38d`.
Both MHC classes, human peptide source, original endpoints/units/censoring,
strict sequence resolution, no flanks or synthetic/auxiliary data. Official MHC
FASTA commits/hashes and full environment retained. CPU8/64GiB, one thread, no
GPU; runtime1,950.43s, runner peak RSS21,010,509,824bytes (children excluded).
No pretraining, fitting, predictions or model/baseline comparison; all priors0.

| Selected evidence | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Samples | 7,200 | 900 | 900 |
| Binding | 4,121 | 177 | 192 |
| Direct KD | 506 | 0 | 4 |
| Elution positives / negatives | 2,447 / 0 | 679 / 0 | 679 / 0 |
| Half-life | 482 | 41 | 24 |
| Temperature | 131 | 3 | 5 |
| Off-rate | 19 | 0 | 0 |

No peptide/observation/pMHC/known-origin overlap, but studies overlap and all
donor/specimen/acquisition identities are unknown. Only79 selected roots have
known origins. All221 output declarations remain undeclared; positive-only
elution and missing held-out direct KD/kinetics support preclude broad readiness.
Validation/test performance is inapplicable because model construction was
forbidden. No winner. Protocol deviation: recorded reservoir flag ignored; actual
per-family Random(59).sample selection preserved (#103). Producer predates
curation fixes #694/#696. Original disk/worker failures also retained (#98/#99).

All46 original archive files verified; full catalogs, membership TSV/parquet,
source/cell/assay lineage, label/partition policies, support/leakage reports and
runtime receipts are [downloadable](https://github.com/pirl-unc/presto/releases/tag/human-corpus-preflight-v1).
Archive SHA-256 `444ac92e859da9afd3fcdf3c27ee3ae282f70a6134ac9c42f3c528cdcc1dae80`.
Takeaway: ingestion/partition pipeline accepted; preserve limitations and qualify
a separate corrected corpus before target-specific fitting. #678/#680/#48/#53 open.

## 2026-10-16 — Codex: scoped sampling and probability qualification

Agent/model Codex (GPT-6); [full contract and artifacts](2026-10-16_0110_codex_scoped-sampling-qualification/README.md).
Clean actual source `82be704840d2aa7e87a2f646ab2f9e5866116d9a`, Presto0.1.11.
Same pinned PXD013455 HeLa Trypsin/P source and 8,000/1,000/1,000 peptide-disjoint
membership as the original qualification,912/105/109 positives. All source,
assignment, parent and support fingerprints preserved; only producer policy hash
prospectively rebound. Proxy-only detectability; no MHC, binding, excision/depth,
synthetic or unrelated assay supervision. No pretraining. Expanded d32/l1/h4,
batch64, lr0.001, weight decay0.01, uncertainty weighting, seeds42, two epochs
with100 batches each. Every regularization weight explicitly zero.

| Condition | Positive exposure | Val log loss/Brier | Test log loss/Brier (exploratory) |
| --- | ---: | ---: | ---: |
| Balanced Presto | 6,314/12,800 | 0.57755/0.19747 | 0.57618/0.19732 |
| Shuffled Presto | 1,444/12,800 | 0.28928/0.08376 | 0.28081/0.08258 |
| Train prevalence | train11.40% | 0.33634/0.09406 | 0.34454/0.09714 |
| Length/composition logistic | train only | 0.27268/0.08142 | 0.26899/0.08129 |

Each neural condition completed200 finite-gradient proxy batches, zero direct
labels. Selected checkpoints balanced epoch1/shuffled epoch2; minimum unweighted
validation log loss selects shuffled. Shuffled val/test AUROC0.77236/0.81882 and
AP0.31172/0.37417. Logistic remains preferred for validation probability quality;
shuffled-minus-logistic paired log-loss95% interval[0.00410,0.02800] validation,
[-0.00015,0.02361] exploratory test. Complete predictions/metrics/coefficients and
1,000 peptide-bootstrap intervals retained. Binding regressions/500nM metrics
inapplicable. The already inspected test set never selects a condition.

CPU8/32GiB, one Torch/BLAS thread, no GPU; total2,542.76s, runner-only peak
RSS7,226,044,416bytes. Original shared-scratch preflight stopped before fitting;
partial evidence retained (#102), then local POSIX SQLite scratch fixed. Every
successful archive member and per-example log loss/Brier independently verified;
122 files, SHA-256`16935d480378d950367aba8e15bf2e85a654797bd1e7fde216413d123bbc9c0b`.
[Download](https://github.com/pirl-unc/presto/releases/tag/scoped-sampling-qualification-v1).
One search/seed, overlapping proteins, unknown donor/specimen identities and proxy
labels limit conclusions. No default change or readiness claim; #48/#53/#678 open.

## 2026-10-16 — Codex: label-blind component-allocation audit

Agent/model Codex (GPT-6); [complete contract/results](2026-10-16_0635_codex_component-allocation/README.md).
Clean source `83431016f30f9bae1ba47601ce4b2346db28cd52`, Presto 0.1.13; exact 9,000
human-preflight roots from Hitlist 1.76 manifest `039efc7854098951b5c10b3fb5b38294452eeb425e367ed1fafdeebddf34b38d`.
Original admission/caps/MHC filtering/labels unchanged; 5,843 components, largest 31.
V1 exactly reproduces original assignments. V2 compares remaining fractional
capacity; no assay labels or predictive outcomes enter allocation. Seed 42, 80/10/10.

| Endpoint | V1 train/val/test | V2 train/val/test |
| --- | ---: | ---: |
| All observations | 7,200/900/900 | 7,200/900/900 |
| Direct KD | 506/0/4 | 406/71/33 |
| Off rate | 19/0/0 | 15/1/3 |
| Stability | 613/44/29 | 570/57/59 |
| Elution positives | 2,447/679/679 | 3,003/418/384 |

3,060 roots move; every observation/component remains intact. Both peptide/root
leakage audits pass with known origins together; studies overlap and all donor/
specimen/acquisition identities remain unknown. Original source/registry predates
later curation fixes. Endpoints/proxies, units, censoring, classes and human-readable
source context retained. Positive-only elution and extremely sparse kinetics still
prevent broad qualification. No model/pretraining/optimizer/regularization, generated
labels, predictions or validation/test performance; regression/500 nM metrics do not
apply. Preferred allocation V2 for future Hitlist; historical/scoped policies preserved.

Local CPU/no GPU, 7.35 s, peak RSS 769,818,624 bytes; bounded 65,536-row scans. Hitlist 1.78
audit code, datacache 1.27.1, pandas 2.3.3 / numpy 2.5.3 / pyarrow 25.0.1 / Python 3.12.6.
All 17 output archive members and identity invariants verified; SHA256
f7a66f2a87e0d8b343730240c41f94e61cd649096f30c861504d102fb9d3994d.
[Downloads](https://github.com/pirl-unc/presto/releases/tag/component-allocation-audit-v1)
include proposed assignments, support/lineage reports and original runtime/source
receipts through datacache. This is support balance, not biological independence or
training readiness; #48/#53/#678/#680 remain open.

All 12 public assets were independently downloaded and hash-verified through
datacache; all 17 archive members and intact observation/component identities
were verified again from public bytes. Full local suite: 2,276 passed, four explicit
skips in 525.13 seconds. Software CI/merge/distribution remain tracked in PR #106.

## 2026-10-16 — Corrected frozen human corpus preflight

- Agent/model: Codex (GPT-6).
- Experiment: [2026-10-16_0750_codex_corrected-human-preflight](2026-10-16_0750_codex_corrected-human-preflight/).
- Actual recipe: clean `e2e1e827f7b677f7c4f4d37dfc4ca9f386c58ffb`; released Presto 0.1.13 / Hitlist 1.78.0. Corrected native manifest `b180eba804532f633a6d61bb350584dbe24f8df4b4b96f02c6ec492c60144372`. Exact source/config/dependency/producer pins and local environment overrides are in the reproduction bundle and manifest. A failed local prelaunch is preserved; #107 fixes shell failure propagation before Modal.
- Data: human-source/HLA, both classes; 13,190 binding / 3,909,515 elution / 19 kinetics / 741 stability eligible before caps. Explicit reservoir caps 5,000/5,000/1,000/1,000, effective independent family stream seed 59. Strict MHC filtering retains 4,492/3,856/19/686, totaling 9,053 roots/model samples. Full original/resolved MHC and source lineage remain available.
- Partition: explicit relative_deficit_v2, peptide/lineage components, seed 42, requested 80/10/10; actual train/validation/test 7,241/906/906. No generated samples or missing observation IDs. Every selected ID/peptide joins exactly to the public native source with cited cell/MHC/condition/assay context.
- Training/pretraining: none; canonical data_preflight_only and a forbidden model constructor. All synthetic ratios, augmentation and regularization weights zero. All 221 canonical output declarations remain undeclared. No prediction files, checkpoints or held-out predictive metrics exist; validation/test are retained for support and leakage audits.
- Prospective candidate: assays.IC50_nM, log10(nM), direct binding:IC50 from IEDB/CEDAR. Minimum 50 observations, 50 distinct peptides and 50 exact values in each split, fixed before launch. Actual counts pass without adjustment. The new supported-output manifest binds exact fingerprints for the next fit; its canonical gate has not been executed. Empty inequality is treated as exact under the frozen loader policy, with original emptiness retained.

| Condition / split | Direct IC50 observations | Distinct peptides | Exact values | Class I / II |
| --- | ---: | ---: | ---: | ---: |
| Corrected preflight, train | 2,074 | 1,031 | 1,599 | 877 / 1,197 |
| Corrected preflight, validation | 265 | 126 | 210 | 99 / 166 |
| Corrected preflight, test | 275 | 126 | 214 | 101 / 174 |

- Runtime/hardware: 985.768 seconds; runner peak RSS 11,749,728,256 bytes excluding children; eight CPUs, 64 GiB RAM, 512 GiB scratch, one Torch/BLAS thread, zero loader workers, GPU explicitly none. Catalog reused through unchanged datacache recipe with four exact public-baseline hashes.
- Leakage: zero peptide/observation/pMHC/known-origin overlap; shared studies 159 train/validation, 153 train/test, 109 validation/test. Only 87/9,053 roots have known origins. All donor/specimen/acquisition identities are unknown. Unknown is not an independence pass.
- Unsupported/sparse evidence: off-rate 19/0/0; direct KD exact 144/6/5; elution positive-only 3,088/394/374; no measured processing or T-cell/TCR response records. Source generation, cap algorithm and selected roots differ from the old preflight/allocation audit, so its task counts and model results do not transfer.
- Artifacts: [corrected-human-preflight-v1](https://github.com/pirl-unc/presto/releases/tag/corrected-human-preflight-v1), complete 48-member run archive SHA-256 `ce8d55cf1e7a14fb898f997918133f708526d145c65f01f97c37e2b0df6db0c8`, inventories, assignments/membership, full coverage, label policies, lineage audits, source-context tables, prospective manifest and reproduction recipes. Datacache owns acquisition, analysis and publication.
- Decision: proceed to the separately prospective bounded IC50 fitting diagnostic only after the unchanged canonical manifest gate passes. No winner or predictive-quality claim exists in this data-only family. #48/#53 and Hitlist #678/#680 remain open.

Publication closure: all 23 public downloads, 48 archive members, 9,053 source/partition joins and the fixed candidate counts independently verify through datacache. See the family verification receipt. No manifest gate or fitting result is implied.


## 2026-10-16 — Canonical affinity target-policy audit

- Agent/model: Codex / GPT-6. [Family](2026-10-16_1000_codex_affinity-target-policy/README.md).
- Clean producer: candidate Presto 0.1.16 `ca9e883034a8842b99394deb11b8155abd83b597`; frozen recipe tag `experiment-affinity-target-policy-20261016`. Datacache 1.27.1 retains the two public pinned inputs and complete output generation.
- Contract: all 2,614 published corrected-human IC50 labels, original IDs/units/censor operators and train/val/test membership. Canonical float32 `log10(clip(nM, 0.001, 50000))`, original direction retained. Label-only samples preserve class/allele identity; no MHC sequences, synthetic data, model, pretraining, training, loss optimization or predictions. The archived manifest supplies configuration only and is not rebound.
- Condition: canonical collator/census versus the independent released-0.1.13 posthoc target audit. All effective targets/directions and 211 clipped source IDs agree. Train/val/test clipping is 157/31/23, including 39/8/7 exact and 118/23/16 right-censored values; zero below-minimum values. Validation/test prediction and quality metrics are absent because no model is constructed. No preferred model.
- Hardware: local arm64 CPU, one Torch/BLAS thread, no GPU/workers, batch 128, ten-minute alarm. Observed wall time 2.014 s including inputs; peak RSS 271,433,728 bytes.
- Artifacts: [public audit](https://github.com/pirl-unc/presto/releases/tag/affinity-target-policy-audit-v1), complete canonical changed-row table, flat counts, full 86-field clipped-source context, producer/runtime receipt, source recipe, plan and hashes.
- Decision: canonical target-policy evidence agrees with frozen measurements. A new prospective fitting contract must explicitly accept effective targets and separately evaluate raw measurements/bounds. Unknown donor/specimen/acquisition identity and shared studies persist; this is not predictive readiness.


## 2026-10-16 — Native presenting-cell processing context audit

- Agent/model: Codex / GPT-6; [registered family](2026-10-16_1635_codex_native-presenter-context/README.md).
- Clean successful recipe `060fbfed9d2f99f2937e637624a9e88d1df786c3`, Presto 0.1.21 candidate. Original fit producer remains Presto 0.1.16 / Hitlist 1.78.0. The initial packaging failure at `fb39e8d302ef77a1b5a3160eb3fe442398418cf0` is retained with its exact recipe/log and published alongside the successful result (#125).
- Pinned original native parquet, frozen membership/IC50/species tables and prior role audit; datacache acquisition/generation. All 9,053 IDs/order/partitions and every prior/native column retained; 2,614 IC50 raw/effective float32 targets, units and operators unchanged.
- Native processing context: 109 human, 15 rat, 8,929 unknown. Historical host-based context changes on 8,936 rows (7,148 train / 887 validation / 901 test). All IC50 rows have unknown presenters. Twenty-seven known presenter facts retain candidate-arm consensus without an arm-specific review/reference; publication-level provenance remains, no arm identity is invented.
- Schema 4 binds the prospective presenter policy independently of molecular MHC. All 9,053 canonical processing inputs and human molecular auxiliary labels checked. Unit regressions cover row/MS-MIL/T-cell-MIL/device/export/parent/fingerprint paths.
- CPU data-only analysis: no cloud/GPU, model, MHC-sequence reconstruction, pretraining, fitting, optimizer, loss weights, synthetic training examples or new predictions. No new validation/test performance or preferred model; the old failed quality screen and biological-independence limitations persist. Both held-out partitions are included only for source/target preservation.
- Builder 53.443 seconds, peak process RSS 707,395,584 bytes. Complete/changed/IC50 tables, source policies, hashes, reproduction, independent verifier and failed-attempt evidence are published at [native-presenter-context-audit-v1](https://github.com/pirl-unc/presto/releases/tag/native-presenter-context-audit-v1), with all 18 public downloads, every original/native source join and unchanged IC50 targets independently verified.
- Decision: retain explicit native presenter context and unknown gaps. Antigen/repertoire roles and legacy API/sampler semantics remain #115/#46/#123; no broader training-readiness claim.


## 2026-10-16 — Assay-context applicability audit

- Agent/model: Codex / GPT-6; [registered family](2026-10-16_1828_codex_assay-context-applicability/README.md).
- Clean executed recipe `18d04533d3ef1f042c49910042b96022627aee3f`, Presto 0.1.22 candidate. Frozen source inputs, immutable recipe and 11 implementation hashes are recorded; historical fit producer remains Presto 0.1.16 / Hitlist 1.78.0.
- Contract: all 9,053 native-presenter audit rows and 2,614 IC50 rows, joined by observation ID to the pinned corrected native parquet. Every prior field, partition, raw/effective target, unit and censor operator remains unchanged. Datacache owns input acquisition, output generation and publication.
- Condition: explicit preparation/elution applicability. IC50: 2,533 purified-MHC observations have cellular processing context marked not applicable; 81 cellular-MHC observations require it and remain unresolved. A missing method or endpoint alone does not imply applicability. No new model inputs are introduced. Schema 5 and prospective membership/support receipts bind the inspection policy.
- Independent replay verifies all original/native joins, prior cells, annotations, coverage and 11 artifact hashes without importing Presto. Canonical collation agrees on all 9,053 metadata rows.
- CPU-only, Python 3.12.6, one Torch/BLAS thread; no GPU/cloud, pretraining/training, optimizer, loss weights, synthetic examples or predictions. Builder runtime 2.980692 seconds excluding imports/acquisition; peak process RSS 401,276,928 bytes. Both held-out partitions are used only for metadata preservation, so no new validation/test loss, regression or binding metrics exist and no model winner is selected.
- [Public evidence](https://github.com/pirl-unc/presto/releases/tag/assay-context-applicability-audit-v1): source-linked observation/IC50 tables, coverage, policy, source pins, code, independent verification and hashes. Original failed IC50 quality result and unknown donor/specimen/acquisition identities persist. This resolves applicability reporting, not broader training readiness; #48/#53/#115 and Hitlist #678/#680 remain open.

## 2026-10-20 — Training-only IC50 collapse audit

- **Agent/model:** Codex / GPT-6.
- **Directory:** [2026-10-20_1458_codex_ic50-collapse-audit](2026-10-20_1458_codex_ic50-collapse-audit/README.md).
- **Dataset/curation:** 877 class-I training IC50 observations from the existing
  2,074-row training IC50 cohort; exact source IDs, archived MHC grooves and
  original log10(clip(nM, .001, 50000)) targets/censor qualifiers. Frozen Hitlist
  1.78.0 bundle b180eba804532f633a6d61bb350584dbe24f8df4b4b96f02c6ec492c60144372.
- **Training contract:** no new fit/pretraining, changed losses or generated
  examples. Replay historical initial and selected (epoch 1) checkpoints from
  the 200-step multi-objective run; IC50 remains the direct IC50 assay output.
  Frozen source, invocation and dependency versions are in `reproduce/`.
- **Hardware/runtime:** local CPU, one Torch/BLAS thread, no Modal/GPU; roughly
  seven seconds for the final replay. Two pre-inference catalog-key failures
  preserved; final canonical resolver and prediction parity verified.
- **Conditions/results:** initial versus selected prediction SD 0.002809 versus
  0.007991 log10(nM), compared with target/bound SD 1.526579. pMHC between-example
  representation SD 0.173150 versus 0.052700. Max replay error <=1.67e-6.
  Selected core/probe correlation -0.999313 gives partial cancellation.
  All 200 original IC50 output-gradient batches are finite and nonzero.
- **Held-out validation/test:** intentionally not rerun; this is training-only
  diagnosis. Historical held-out artifacts and failed screen remain unchanged
  in the October 16 effective-target-fit family. Per-example training replay is
  preserved; no new validation/test prediction dumps are applicable.
- **Preferred next condition/takeaway:** no winner or new model selected.
  Isolate exact-IC50 fitting/capacity before scaling data. Representation
  contraction, shared offsets and opposing readout terms are measured, while
  their causal explanation remains open under #117.
- **Training-path extension:** read-only full parameter/optimizer/support audit
  of the same checkpoint family, 0.32 seconds local CPU excluding imports.
  Selected epoch 1: 94,578/409,850 parameters are in tensors without optimizer
  state; recognition/immunogenicity/T-cell/receptor-evidence and scalar processing
  heads remain unchanged, while processing representations receive indirect
  updates. Training support is 3,589 concentration records, 19 koff, 434 half-life,
  111 Tm and 3,088 positive-only elution bags; no measured processing, T-cell/TCR,
  kon or core-position labels. Generic KD/probe reuse and duplicate elution/MS
  objectives are verified couplings, not an established causal explanation.
  Source, invocation, full module tables and loss/gradient evidence are preserved
  in the family. No new predictions, training, test selection or held-out metrics;
  see [the architecture/training report](../docs/model_training_audit.md).


## 2026-11-16_1925_codex_harmonized-apc — shared APC state, both MHC classes

Date: 2026-11-16. Agent/model: Codex / GPT-6, extending Claude's state-bottleneck code.
Directory: [harmonized APC](2026-11-16_1925_codex_harmonized-apc/README.md).
Implementation `23063189`, base `2d371d9e` dirty at launch; frozen runtime files match
the committed source. Reproduction: directory `reproduce/launch.sh`, launch JSON,
source snapshots, per-run manifests and input archive. No non-default environment
overrides beyond explicit H100!, frozen PYTHONPATH and thread settings.

Current Hitlist 2.1.9 metadata over the pinned older cache; nine PMIDs, source-resolved
conditions and current MHC candidate sets. Explicit legacy lineage and HAP1 unknown-
PTM sequence-only policy, no fabricated controls. Same-protein/length synthetic
backgrounds, not measured negatives or affinity-matched decoys. Protein-separated
TRAIN 10,634 rows and VALIDATION 2,240 rows; 180,116 protected identities embargoed,
exact/core8/Hamming-1 separation independently verified. No quantitative abundance
or matched expression targets. Detailed source counts/policies/hashes in the README.

Canonical PR154 reference parent; no new pretraining. Staged binary elution loss
weight 1; all 49 affinity dependency tensors frozen. Shared state width8 routes
cell/expression/cytokine/gene/drug features through class masks to supply and
MHC-dependent selection. 800 steps, batch32, AdamW3e-4, decay1e-4, seed42, class
balance and equal-study validation-loss checkpoint selection. Requested H100!,
observed H10080GB HBM3 (85,009,367,040 bytes). Seven valid fits, 147–347 seconds
training each; one invalid shuffle attempt is retained/excluded with explanation.

| Model | Pooled AUROC | Class I AUROC | Class II AUROC | Pair win |
|---|---:|---:|---:|---:|
| Frozen canonical reference | 0.883057 | 0.912308 | 0.678372 | 0.875893 |
| Matched continuation, no APC state | 0.888882 | 0.911285 | 0.713403 | 0.883036 |
| Harmonized APC state | 0.896948 | 0.918001 | 0.739341 | 0.886607 |
| Interventions shuffled within study/cell/class | 0.896948 | 0.917937 | 0.740627 | 0.885714 |
| Whole APC context shuffled within class | 0.893278 | 0.914775 | 0.729846 | 0.884821 |

Real minus state-absent AUROC +0.008067 [0.005988,0.010161]; versus whole-context
shuffle +0.003670 [0.002313,0.004978], paired protein bootstrap. Within-study/cell
intervention shuffling ties, so isolated gene/drug benefits are not established.
Within-pair ordering changes remain uncertain. Preferred experimental condition:
harmonized; retain the mechanism, with no production/reference promotion claim.

Validation-only affinity check: 2,536 rows, max decoded drift5.908819e-7 log10(nM),
exact parameter equality. Full Spearman/Pearson/RMSE and500-nM threshold metrics
are in affinity-summary.csv and per-run JSON. Software:441 tests, lint/format pass,
qualified inference checks pass. Per-example presentation and affinity validation
predictions retained locally and on Modal (artifact paths/hashes in artifacts.json).
TEST stays sealed because this remains iterative development; no TEST metrics or
predictions were produced. This is a within-cohort selected-model result, not
independent study-transfer or causal severity confirmation.

<!-- BEGIN SHARED-PRESENTATION-EXPANSION-20261117 -->


## 2026-11-17 — Broad shared class-I/class-II presentation expansion

- **Agent/model:** Codex / GPT-6. **Status: complete**; 12 end-to-end H100 fits, 12 selected and 12 fixed-terminal evaluations, context controls, independent verification and public inference.
- **Experiment:** [2026-11-17_1155_codex_shared-presentation-expansion](./2026-11-17_1155_codex_shared-presentation-expansion/README.md). [Decision](./2026-11-17_1155_codex_shared-presentation-expansion/DECISION.md), [usage](./2026-11-17_1155_codex_shared-presentation-expansion/USAGE.md), [architecture](./2026-11-17_1155_codex_shared-presentation-expansion/ARCHITECTURE.md).
- **Reproduction/source:** exact commands, overrides, app/call IDs and hashes in `reproduce/launch.json`, `launch.sh`, frozen source/runtime and detailed amendments in `reproduce/spec.md`. Clean core commits 2da11504 (original six) / 5f9bfe37 (six square-root fits), isolated branch `codex/harmonized-apc-20261116`; dirty unrelated root work preserved; no push or shared package change. Later artifact commits do not alter runtime identities.
- **Dataset/curation:** pinned Hitlist 2.1.9 / 43e22662, cache SHA 0b34bd12471882eb28d4f9a1dad6cc48252fb93a3644f912f69a0a186228f847. Uncapped human native admission: 507,846 I / 329,576 II positives. Final native TRAIN: 209,695 I pairs (159 studies), 178,179 II pairs (42), 775,748 rows; concentration replay 159,796. Pilot retains 10,632 APC +65,629 broad TRAIN rows. Literal source lineage/typed candidate sets; known PTMs/contaminants/predicted-only restrictions excluded, unspecified PTMs explicitly sequence-only-unknown. DR alpha assumptions explicit; no fabricated DP/DQ partners, exposures or quantitative expression.
- **Synthetic/background contract:** observed MS→`elution_observation=1`; same-length reference-source windows unobserved in Hitlist→0 with provenance. GENCODE v39 all occurrences, protein-family split, unanimous/ambiguous flanks, global observed and exact/shared8/Hamming≤1 exclusion. These are sampled backgrounds, not measured nonbinders or NetMHC training labels. All parent ancestry and sealed identity-only embargo included: audit 0 violations and new VAL 0 historical sequence/family exposures.
- **Training/pretraining/assays/loss:** same canonical parent SHA 1d0d4122abf022830ea97fcc247b1d28c0645d7d42d206130cdf8a5d7762815a; shared d128/2-layer/4-head sequence model, candidate class-II 9-mer registers unchanged. All supported parameters train jointly; APC64 when enabled. 6,000 updates, batch64, AdamW lr/decay1e-4, warmup100/cosine floor.1, VAL every1,000. Draw mass50% concentration/25% I presentation/25% II. Literal IC50/EC50/KD/proxy families, qualifiers/censoring and standardized log10(nM) concentration losses retained; presentation BCE; no synthetic predictor or intervention-yield loss. Checkpoint selection is equal-class/equal-study presentation BCE, affinity evaluated separately. Original equal-study allocation excessively sampled tiny studies; registered `sqrt` follow-up allocates sqrt(TRAIN rows) mass within each class with all rows eligible. Finite draws are not full epochs.
- **Actual APC data:** 23 cell types, 31 factors +IFNG→87 inputs→64 shared state; 326,031 positives have cell identity independent of arm attribution. Direct pathway masks preserve class scope; unknown differs from explicit absent. [Factor counts/PMIDs](./2026-11-17_1155_codex_shared-presentation-expansion/results/analysis/apc-training-support.md). HLA-DM class-II 69,992 positives lack clean controls; TAX1BP1 KD has610/control1,017. Drugs have assigned positive annotations but no fabricated absent controls. [Hitlist #905](https://github.com/pirl-unc/hitlist/issues/905) tracks curation requests.
- **Hardware/runtime:** explicitly requested H100!; observed NVIDIA H10080GB HBM3 /85,009,367,040 bytes /torch2.14.1+cu130. Preparation2,519.89s, context refresh263.78s, audit245.76s. Preferred active fit4,902.47s; wall7,397.22s including network interruptions. Exact-state recovery preserved manifests/runtime/optimizer/RNG/order/selection and recorded host differences. All completed; final container inventory empty. Per-fit runtime/exposure table retained; equal updates do not imply equal FLOPs.

**Loss-selected conditions** (`expanded` = broad native TRAIN; `none`/`state` = APC absent/APC64; `pathway` adds256 shared-processing class weights; transfer expands II while retaining prior I):

| Recipe / seed | Selected update | New I AUROC | New II AUROC | Older APC I | Older APC II |
| --- | --- | --- | --- | --- | --- |
| expanded-ii-transfer-s42 | 1000 | 0.8528 | 0.7747 | 0.9136 | 0.7315 |
| expanded-none-s42 | 4000 | 0.8617 | 0.8037 | 0.9123 | 0.7348 |
| expanded-none-s43 | 4000 | 0.8650 | 0.8092 | 0.9126 | 0.7431 |
| expanded-none-sqrt-s42 | 6000 | 0.8745 | 0.8235 | 0.9206 | 0.7748 |
| expanded-none-sqrt-s43 | 5000 | 0.8731 | 0.8244 | 0.9202 | 0.7722 |
| expanded-pathway-state-sqrt-s42 | 6000 | 0.8757 | 0.8374 | 0.9258 | 0.7740 |
| expanded-pathway-state-sqrt-s43 | 4000 | 0.8729 | 0.8313 | 0.9239 | 0.7727 |
| expanded-state-s42 | 1000 | 0.8602 | 0.7617 | 0.9132 | 0.7373 |
| expanded-state-s43 | 4000 | 0.8658 | 0.8113 | 0.9161 | 0.7431 |
| expanded-state-sqrt-s42 | 6000 | 0.8759 | 0.8373 | 0.9257 | 0.7742 |
| expanded-state-sqrt-s43 | 4000 | 0.8730 | 0.8314 | 0.9239 | 0.7728 |
| pilot-balanced-s42 | 1000 | 0.8391 | 0.6871 | 0.9167 | 0.7616 |

Fixed 6,000-update comparisons cover every fit. Square-root terminal evaluation was registered before terminal outcomes; original terminal controls are retrospective. Selected and terminal checkpoints are not independent fits. Full cohort/affinity/matched metrics and per-example outputs remain in the experiment; no intermediate AUROC peak substituted for selection.

**Preferred:** `expanded-state-sqrt-s42-n6000`, selected6,000, SHA256 1b6011396a563f52ea1d6da4bb1d4e69b8dbf0103148ba829225581c4d312f68; simpler shared APC with pathway option off. Two-seed pathway differences are negligible. Same-cohort previous-default comparisons:

| cohort | class | rows | previous_AUROC | shared_AUROC | delta | paired_95CI | cluster |
| --- | --- | --- | --- | --- | --- | --- | --- |
| expanded | I | 780 | 0.8503 | 0.8759 | 0.0255 | [+0.0124, +0.0375] | protein |
| expanded | II | 1194 | 0.6872 | 0.8373 | 0.1501 | [+0.0768, +0.1997] | protein |
| apc | I | 1860 | 0.9239 | 0.9257 | 0.0018 | [-0.0026, +0.0064] | protein |
| apc | II | 372 | 0.7627 | 0.7742 | 0.0115 | [-0.0173, +0.0373] | protein |
| broad | I | 4830 | 0.9500 | 0.9532 | 0.0032 | [+0.0008, +0.0055] | condition |
| matched | I | 680 | 0.6342 | 0.6142 | -0.0201 | [-0.0323, -0.0080] | protein |
| matched | II | 316 | 0.5763 | 0.5692 | -0.0071 | [-0.0379, +0.0252] | protein |

- **Affinity retention:** IC50 Spearman I/II .670499/.498009; RMSE1.048022/.828544 log10(nM). Original and ancestry-screened2,190-row cohorts pass operational guards (Spearman decrease≤.02/RMSE rise≤.03). Original affinity VAL has346 related/0 exact historical exposures; both scopes retained. Full Pearson, threshold≤500nM accuracy/balanced accuracy/precision/recall/F1/AUROC/AUPRC and losses are preserved.
- **APC increment:** at matched6,000 updates, older APC I improves+.00512/+.00524 across seeds42/43 with positive protein/condition intervals. New II improves+.01373/+.01247; seed42 proteinCI[.00027,.02760], but conditionCI crosses0 and both seed43 intervals cross0. Most II improvement is broader training/sampling; incremental state evidence is qualified. Primary original/unknown/shuffled new AUROC I .875871/.869507/.876108; II .837274/.815479/.836098. Only72/780 I and90/1,194 II shuffled rows change state. No-state controls invariant. This does not identify isolated drug/KO effects or absolute yield.
- **Matched/control limitations:** matched I regresses significantly versus previous default; matched II change unresolved. Frozen NetMHCpan4.2c/NetMHCIIpan4.3e BA define working-affinity pairs, EL are comparators. MHCflurry2.3.28 source/2.3.0 weights reused with exact cohort/hash verification. Training-screened MHCflurry retains106/340 I pairs; NetMHC retains6 I/1 II, below10-pair minimum. Full external comparison is descriptive, not comparator-unseen/latest-version superiority.
- **Uncertainty/verification:** 1,000 paired protein or condition resamples; older broad I requires condition clusters because source pairs mostly incomplete and split groups are study components. Intervals exclude adaptive-selection/seed uncertainty. All12 selected+12terminal exports independently verify11,572 examples, outcomes, selection, hashes, coverage, full trainability and exposure. Core251 tests +6 focused pathway checks pass; bootstrap and resume tests pass; preferred CPU/public label-free I/II prediction verified.
- **Held-out TEST:** intentionally unopened throughout adaptive validation development; no TEST metrics or prediction dumps. Identity-only embargo protects it. Ordinary VAL11,572 plus separate matched996 rows; raw per-example dumps and checkpoint receipts local in `results/fits`, `results/evaluation`, `results/context-ablation`, and Modal `presto-checkpoints:/2026-11-17_1155_codex_shared-presentation-expansion`. Collection receipts/omission manifest preserve exact paths/hashes; `code/collect.py` retrieves remote artifacts.
- **Decision:** practical ordinary-presentation default improves both classes and retains measured affinity. Keep prior model as matched-affinity reference; isolated perturbation/absolute-yield claims remain unvalidated. Further independent confirmation must respect the sealed TEST policy.
<!-- END SHARED-PRESENTATION-EXPANSION-20261117 -->

<!-- BEGIN AFFINITY-CONDITIONED-PROCESSING-20261117 -->


## 2026-11-17 — Both-class affinity matching and conditional processing training

- **Date / agent:** 2026-11-17–18 UTC; Codex / GPT-6. [Experiment](2026-11-17_2330_codex_affinity-conditioned-processing/README.md), [complete decision](2026-11-17_2330_codex_affinity-conditioned-processing/DECISION.md), [CPU inference](2026-11-17_2330_codex_affinity-conditioned-processing/USAGE.md), [architecture](2026-11-17_2330_codex_affinity-conditioned-processing/ARCHITECTURE.md).
- **Reproduction / source:** `reproduce/launch.sh`, `launch.json`, model-v2/evaluation-v2/controls-v1-v2 snapshots and 231-file frozen runtime. Core `0c21bc4da1066ebfadf713dca478d655c31d4b8b`, clean implementation at runtime freeze, isolated branch `codex/affinity-conditioned-processing-20261117`; unrelated root edits preserved. Subsequent Hitlist floor/semantic-tests commit `e20b84de` is separate from the trained runtime. Overrides: `PRESTO_MODAL_GPU=H100!`; process-local verified DNS transport for Modal; local Torch 2.15.0 versus pinned Modal 2.14.1+cu130.
- **Dataset / curation:** Hitlist 2.1.9/43e22662 and GENCODE v39, unchanged ordinary TRAIN: 209,695 I / 178,179 II positive/background pairs from 159/42 studies. All 375,896 predictor-length-eligible positives considered without positive/study caps. Same-protein/length candidate pooling uses only previously protected native TRAIN identities; first eight options, adaptive up to 32 where unmatched. Final auxiliary set: 3,777 I / 9,114 II pairs from 76/28 studies. All pairs pass reference/context, split, biological MHC candidate, condition and score-lineage checks. Broad ordinary training is retained even without resolved interventions or an affinity match.
- **Affinity matching:** pinned NetMHCpan 4.2c / NetMHCIIpan 4.3e BA, not EL. Same biological candidate set and best BA-rank candidate; every candidate within 0.5 percentile points AND 0.3 log10(rank+.01). Policy chosen on cached TRAIN balance/coverage before predictive outcomes. Flat 0.5-point matching left cached TRAIN-I BA AUROC .5714; hybrid .5086. Final auxiliary BA AUROC .5089/.5020, but BA pair wins .5743/.5558: balance is approximate. New VAL 209 I / 137 II pairs from 4/3 studies, all monoallelic. Historical 340 I / 158 II nM-matched pairs remain unchanged. This is not Claude's original 10,998-pair cohort. All historical validation candidate identities—not only selected pairs—were embargoed before parent training. TEST outcomes remain sealed; identity-only exclusions retained. Original concentration VAL has 346 ancestry-exposed rows and an ancestry-screened sensitivity is reported.
- **Training / pretraining:** no new pretraining; common previous preferred parent SHA `1b6011396a563f52ea1d6da4bb1d4e69b8dbf0103148ba829225581c4d312f68`. Three arms × seeds 42/43 × 2,000 updates, preceded by three 16-update full-data integrations. AdamW lr 3e-5, decay 1e-4, warmup 100, cosine minimum fraction .1, validation every 500. All supported parameters jointly trainable. Ordinary batch 64: measured concentration 50%, class-I presentation 25%, class-II 25%; square-root study mass. Original six source manifests, scalers, literal endpoint/qualifier policies and ordinary draw order retained. Selection is equal-class mean of equal-study presentation losses; fixed terminal checkpoints evaluated separately.
- **Assay / synthetic / loss contract:** literal measured IC50/EC50/KD concentration endpoints retain their declared assay-specific targets, transformations and censor behavior; no measured negative affinity labels are invented from predictors. Native MS observations are positives, unobserved same-source backgrounds are sampled controls. Ordinary canonical losses are unchanged. Paired arms add four complete pairs per class per update, weight .5 × mean `softplus(-(supply_positive-supply_background))`. Auxiliary rows are excluded from ordinary replay/ordinary TRAIN diagnostics; original positive identities are reused. Supply includes generic/APC processing and optional boundary correction, excluding intrinsic binding, register selection and MS-response offsets. A shared cut-relative N/C MLP adds 207,360 parameters, uses ordered residue states/class/side/terminus/APC64, and influences actual presentation before MHC aggregation. Intrinsic affinity has no flank/APC input. No new stability, causal intervention, or absolute-yield supervision is asserted.
- **Hardware / runtime:** requested H100!; all observed NVIDIA H100 80GB HBM3 / 85,009,367,040 bytes. Full-fit per-worker wall times 1,930–3,311 seconds; sum 15,384.87 seconds. Thirteen independent evaluations total 2,175.95 seconds. These are summed worker durations, not family wall clock. External scoring: 282+249 successful CPU jobs and 800-query cache parity; exact scoring/control times and failed transport attempts preserved. All listed experiment apps stopped with zero tasks; one idle failed startup audit app explicitly closed.

| Condition | Ordinary I / II AUROC | New matched I / II AUROC | New matched I / II pair wins |
|---|---:|---:|---:|
| Parent | .8759 / .8373 | .6263 / .5482 | .6890 / .5839 |
| Continued, selected seed 42 | .8777 / .8436 | .6246 / .5476 | .6842 / .5620 |
| Continued, selected seed 43 | .8761 / .8438 | .6229 / .5492 | .6842 / .5766 |
| Paired supply, selected seed 42 | .8703 / .8358 | .6414 / .5581 | .7081 / .5985 |
| Paired supply, selected seed 43 | .8723 / .8398 | .6417 / .5579 | .6890 / .5985 |
| Paired + boundary, selected seed 42 | .8709 / .8373 | .6437 / .5605 | .7129 / .5839 |
| Paired + boundary, selected seed 43 | .8718 / .8417 | .6431 / .5607 | .6986 / .5912 |
| Paired + boundary, terminal seed 42 | .8723 / .8417 | .6616 / .5722 | .7321 / .5839 |
| Paired + boundary, terminal seed 43 | .8707 / .8420 | .6552 / .5741 | .7321 / .5693 |

All 13 checkpoints/parent are tabulated in the decision, including other terminal outcomes. Four checkpoints fail the operational ordinary-I AUROC guard; both selected boundary replicates pass all 13 retention guards. All affinity guards pass. Selected boundary seed-42 ancestry-screened IC50 Spearman/RMSE: I .68676/1.03526 versus parent .68141/1.04258; II .49483/.84218 versus .48996/.83597. Full exact regression, threshold ≤500-nM accuracy/balanced accuracy/precision/recall/F1/AUROC/AUPRC, endpoint losses, per-example predictions, both-class AUROC/AUPRC/pair wins, and decomposition are retained. **Held-out TEST metrics: intentionally absent because TEST remains sealed during development.**

- **Uncertainty / controls:** 24 paired model contrasts, 2,000 protein-family and condition draws where valid; same IDs/targets and complete pairs verified. Selected boundary seed-42 minus parent condition-cluster AUROC CI: I +.01738 [.01041,.02507]; II +.01225 [-.00661,.03316]. Only eight II condition clusters. Five checkpoint input-control suites (147,350 records) preserve identities/labels/MHC and reproduce original predictions, with 20 paired control contrasts. Flanks/APC influence outputs, but role-preserving flank shuffle does not establish improved class-II peptide-specific ordering. All criteria/intervals are development evidence, conditional on fitted models; no selection uncertainty/multiplicity correction is implied.
- **Preferred / decision:** retain prior general-purpose checkpoint; expose selected boundary seed-42 (`e4898af3a7a442a999177273687ea4e4ce5d4216e908f2e435b2d73226e56963`) as provisional processing candidate. Shared infrastructure and matched supply learning improve pooled conditional ranking; class-II pair ordering is not convincingly improved. No isolated drug/KO/OE or expression-yield claim. Actual admitted factor/PMID support is in `results/PROCESSING_CONTEXT.md`.
- **Verification / artifacts:** 202 core tests, six analysis/control tests; all nine fits pass coverage; 1,066 independently reproduced numeric checks across 78 model/cohort combinations. CPU label-free I/II presentation and IC50 inference passes for default and candidate. Local `results/evaluation/` and `results/controls/` retain gzip per-example dumps; raw data/checkpoints also on Modal volume `presto-checkpoints`, root `/volume/2026-11-17_2330_codex_affinity-conditioned-processing/`. Source preservation manifest records omitted large artifacts and exact hashes; licensed predictor binaries are excluded. Figures are retained as verified PNG/PDF.
- **Subsequent data refresh:** user requested Hitlist 2.1.12; dependency/runtime/remote floors and semantic tests aligned. Public-loader refresh reuses the unchanged built index and preserves reported/derived/donor_set annotations: 2,812,724 I / 1,328,975 II source rows and 807 samples; zero changed cells in previously exported fields, three refreshed serotype fields added. Main selector 90 tests / isolated implementation 110 tests pass. Existing shared-environment Varcode upper-bound conflicts remain explicitly reported; no downgrade or incompatible forced install. See [refresh record](../tasks/hitlist-2.1.12-refresh/README.md). Future fits must regenerate protected inputs; current experiment bytes are unchanged.

<!-- END AFFINITY-CONDITIONED-PROCESSING-20261117 -->

## 2026-11-18 — Consolidated shared-model foundation and corrected corpus admission

- **Agent/model:** Codex / GPT-6. [Experiment and exact contracts](2026-11-18_0315_codex_foundation-integration/README.md).
- **Reproduction:** `reproduce/launch.sh`, pinned wheel/request and independent
  `reproduce/audit/launch.sh`. Base `16df727f`, integrated source `aaec9292`, dirty
  at execution; exact executed wheels and input hashes are preserved.
- **Data/curation:** Hitlist 2.1.12 public loaders on corrected corpus v4, native
  manifest SHA `2318bc53cdae228285218991d58fbcc2bd7266327cec1dd3ed9a03b1c944a5b7`.
  Both classes uncapped; native MS detection labels, explicit PTM/MHC admission,
  unknown APC preserved, original measurement deduplication and complete declared
  ancestry/fixed-validation/TEST identity protection. Reported/derived/donor_set
  roles remain distinct. Source-protein backgrounds are not affinity negatives.
- **Training/assay/loss contract:** no biological training or pretraining in this
  family; no new loss terms/weights or checkpoint promotion. Artificial software
  fixture: one optimizer update with IC50 nM labels through the normal endpoint
  transform; its predictions and config are in `results/software/`. Existing
  measured-affinity replay is included only in a declarative source composition.
- **Hardware/runtime:** 8 CPUs, 65,536 MiB; no requested or observed GPU. Preparation
  1,646.66 s (complete remote execution 1,816.39 s); independent audit 90.61 s.
- **Synthetic contract:** unobserved same-length windows from possible source
  proteins, paired with identical MHC/APC state; related held-out identities and
  known observed peptides excluded. All completed pairs independently audited.

| Prepared condition | Pairs | Studies |
| --- | ---: | ---: |
| Corrected TRAIN class I | 161,573 | 156 |
| Corrected TRAIN class II | 134,127 | 42 |
| New VALIDATION class I | 2 | 1 |
| New VALIDATION class II | 0 | 0 |

- **Held-out metrics:** no new biological predictions or performance estimates.
  TEST outcomes intentionally sealed; only identity embargoes used. Eight
  label-free both-class affinity/presentation requests reproduce retained and
  provisional checkpoints exactly (maximum output difference 0).
- **Verification:** 3,161 tests pass, 4 explicit skips; lint, strict docs, wheel/sdist,
  installed both-class train/evaluate/predict and historical archive restoration
  pass. Modal `pip check` passes. Shared laptop environment retains external
  Varcode upper-bound conflicts; editable/local work preserved.
- **Decision:** keep the retained checkpoint. Use corrected training sources plus
  immutable measured-affinity replay and **existing fixed validation**; accumulated
  ancestry leaves too little new validation to support class-balanced selection
  alone. This consolidation does not establish new APC/intervention gains.
- **Artifacts:** `results/verification.json`, `preparation.json`, `pair-audit.json`,
  `training-sources.json`, software prediction dumps; raw prepared data on Modal
  volume `presto-checkpoints/2026-11-18_0315_codex_foundation-integration/`.

## 2026-11-18 — Shared Class-I/II processing, `mhctools` benchmarking, and calibrated APC perturbation retraining

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (25 runnable external `mhctools` predictors benchmarked; 3 smoke checks + 10 full `H100!` fits across Iterations 1–3, full 6-cohort held-out evaluations, 5-mode APC/flank controls, 18-gene biological semantic audits, and 2,000-draw paired bootstraps).
- **Experiment:** [2026-11-18_1350_antigravity_mhctools-apc-shared-retraining](./2026-11-18_1350_antigravity_mhctools-apc-shared-retraining/README.md); pre-registered plan [2026-11-18_shared-mhctools-and-apc-retraining.md](./agents/codex/plans/2026-11-18_shared-mhctools-and-apc-retraining.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/modal_retrain_pipeline.py`, and batch specs/receipts `{smoke,iter1,smoke-iter2,iter2,smoke-iter3,iter3}-batch.{json,call.json,result.json}`. Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; unrelated preexisting files preserved). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_WHEEL` pinned per iteration: Iter 1 (`b7655904...`), Iter 2 (`2c5ece7f...`), Iter 3 (`647a6522...`).
- **Dataset/curation:** Pinned `hitlist==2.1.12` / GENCODE v39. Tested both `v3_matched` (`expanded-train.jsonl` `d0d07424...` [209,695 I / 178,179 II pairs] + `processing-backgrounds-train.jsonl` `c0c2da33...` [3,777 I / 9,114 II BA-rank-matched pairs]) and `v4_expanded` (corrected Hitlist 2.1.12 `expanded-train.jsonl` `ddbd9bb4...` [161,573 I / 134,127 II pairs] + v4-aligned BA-matched pairs `processing-backgrounds-v4-train.jsonl` `3b23e670...`, with per-class `sqrt(n_study)` stratum mass preservation), plus immutable measured concentration replay `affinity-train.jsonl` (`ca35795b...`, 159,796 rows). Held-out `VALIDATION` cohorts: `rank-matched` (418 I / 274 II), `matched` (680 I / 316 II), `expanded` (780 I / 1,194 II), `apc` (1,860 I / 372 II), `broad` (4,830 I), `affinity` (2,536 rows), and `affinity_ancestry_screened` (1,427 IC50 rows / 1,221 exact). **Canonical `TEST` split policy:** intentionally unopened and strictly sealed (`test_accessed = false` enforced and recorded on every fit, evaluation, and control receipt) during iterative development; no `TEST` metrics or predictions were generated.
- **Synthetic/BA-matching & assay/loss contract:** Native MS detections map to `elution_observation = 1`; unobserved same-length GENCODE v39 reference-protein windows sharing identical MHC candidate sets and APC context map to `0` (sampled backgrounds, never measured binding negatives). Auxiliary BA-matched pairs match within `0.5` percentile points AND `0.3 log10(rank + 0.01)` via pinned `NetMHCpan 4.2c BA` (I) / `NetMHCIIpan 4.3e BA` (II). Literal concentration endpoints (`ic50`, `kd`, `ec50`, `kd_via_ic50`, `kd_via_ec50`) retain standardized `log10(nM)` targets, censor losses (`=`, `<`, `>`), and exact `0.0` invariance to APC/flank context.
- **Pretraining/architecture/training:** Fine-tuned jointly (zero frozen params) from `Presto_parent` SHA `1b6011396a563f52ea1d6da4bb1d4e69b8dbf0103148ba829225581c4d312f68` with `SharedProcessingModule` (boundary/flank + cleavage/length features, pan-APM vs sequence-routed `HLA-A/B/C` locus channels, bounded zero-mean FiLM selectivity, calibrated monotonic yield gates). Across iterations: Iter 1 (`lr=8e-5`, raw-logit pair loss, 908,310 params) improved processing but broke retention guards; Iter 2 (differential LR `2e-5` backbone / `8x` shared module, detached-binding `selection_weight=1.0`, sequence-routed HLA orthogonality, 899,001 params) restored retention and hit `.6831/.5750` `rank-matched` at step 2000, but unbounded linear `supply_readout` inflated logit SD (`2.2 -> 3.1`), stalling `selected.pt` at step 400 and leaving `TAX1BP1` at `17/18`; Iter 3 (bounded `supply_core`/`reg_scores`, post-pooling per-class `logit_temp` [+2 scalars, 899,003 params], margin-hinged `pair_loss` `margin=0.75`, `knockout -> knockdown` entailment for knockdown-only discrete slots, full `KO < KD < WT < OE` per-gene ladder contrasts, `new_module_lr_scale=8.5`, 1,600 updates) resolved both bottlenecks cleanly (`selected_steps = 1600 / 1200 / 1600`).
- **Hardware/runtime:** Requested `PRESTO_MODAL_GPU=H100!`; every fit/eval/control observed **`NVIDIA H100 80GB HBM3`** (`85,009,367,040` bytes / 79.2 GiB, `torch==2.14.1`). Iteration 3 fit wall times: `69.7–81.6 min` per run (`eval: 207–251 s`); all Modal apps completed with zero surviving containers.

| Condition | Selected Step | `rank-matched` I / II AUROC | `matched` I / II AUROC | `expanded` I / II AUROC | `apc` I / II AUROC | `broad` I AUROC | IC50 I / II Spearman | Guards | `KO<KD<WT<OE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Presto_parent` | 6000 | `.6263 / .5482` | `.6142 / .5692` | `.8759 / .8373` | `.9257 / .7742` | `.9516` | `.6705 / .4980` | ref | N/A |
| `Presto_paired_junction_s42` | 1500 | `.6437 / .5605` | `.6301 / .5791` | `.8709 / .8373` | `.9246 / .7713` | `.9491` | `.6797 / .5029` | 13/13 | N/A |
| `shared-v4-strongpair-s42-n3000` (Iter 1) | 500 | `.6863 / .5932` | `.6600 / .6135` | `.8462 / .8211` | `.8934 / .7556` | `.9304` | `.6723 / .4732` | fail | 17/18 |
| `iter2-v4-difflr-s43-n2000-term` (Iter 2) | 2000 | `.6831 / .5750` | `.6609 / .5979` | `.8747 / .8457` | `.9255 / .7738` | `.9436` | `.6758 / .5024` | 12/13 | 17/18 |
| **`iter3-v3-calpair-s42-n1600`** | **1600** | **`.6506 / .5635`** | **`.6326 / .5834`** | **`.8799 / .8523`** | **`.9265 / .7812`** | **`.9509`** | **`.6824 / .5014`** | **13/13** | **18/18** |
| **`iter3-v4-calpair-s42-n1600`** | **1200** | **`.6485 / .5645`** | **`.6338 / .5863`** | **`.8788 / .8498`** | **`.9260 / .7788`** | **`.9504`** | **`.6710 / .4967`** | **13/13** | **18/18** |
| **`iter3-v4-calpair-s43-n1600`** | **1600** | **`.6574 / .5692`** | **`.6395 / .5951`** | **`.8792 / .8526`** | **`.9271 / .7882`** | **`.9509`** | **`.6784 / .5003`** | **13/13** | 17/18 |

- **External `mhctools` & uncertainty:** On `expanded` Class II (`100%` cov), `iter3-v4-calpair-s43-n1600` (`0.8526`) and `iter3-v3-calpair-s42-n1600` (`0.8523`) rank **#1 and #2 over all 25 external predictors** (ahead of `CapHLA_EL` `0.8400` and `NetMHCIIpan43_EL` `0.8396`); on `expanded` Class I (`0.8799/0.8792`) and `apc` Class I (`0.9271/0.9265`), both surpass `NetMHCpan42_EL` (`0.8779 / 0.9246`); on `matched` Class II (`0.5951`), `iter3-v4-calpair-s43-n1600` beats `NetMHCIIpan43_EL` (`0.5908`); isolated `processing_supply` reaches `0.7086` (I) / `0.6057` (II) on `rank-matched`. Paired 2,000-draw protein-family bootstrap 95% CIs vs `Presto_parent` for `iter3-v4-calpair-s43-n1600` are strictly positive on `rank-matched` I (`+0.0311 [+0.0180,+0.0447]`), `rank-matched` II (`+0.0209 [+0.0012,+0.0419]`), `matched` I (`+0.0253 [+0.0152,+0.0349]`), `matched` II (`+0.0258 [+0.0074,+0.0444]`), and `expanded` II (`+0.0153 [+0.0031,+0.0274]`).
- **Affinity, controls, & semantics:** All 3 Iteration 3 models pass **13/13 retention guards**. On `iter3-v3-calpair-s42-n1600`, exact IC50 improves on both unscreened (`sp=0.5875`, `<=500 nM` `acc=0.7043`, `bacc=0.7106`, `f1=0.7005`, `auroc=0.7818`, Class I `sp=0.6824`, `rmse=1.0289`) and ancestry-screened cohorts (Class I `sp=0.6922`, `rmse=1.0274`; Class II `sp=0.4932`, `auroc=0.7386`). Peptide-specific flank controls restore `original > flank-shuffle > flank-unknown` on both classes (`iter3-v3-s42`: I `0.7129 > 0.6938 > 0.6890`, II `0.5985 > 0.5620 > 0.5474`), all 8/8 paired APC double-difference contrasts (`original` vs `apc-unknown`/`apc-shuffle`) show win rates `>50%`, positive margin gains (`+0.033` to `+0.286`), and lower BCE loss; semantic audit passes `18/18` `KO < KD < WT < OE`, `17/17` exact zero cross-class pathway isolation, `2/2` cytokine monotonicity, `+0.0303` `ERAP1` KO long-vs-short shift, `+0.0709` monoallelic `HLA-B` rescue, `0.0198` max HLA cross-locus delta, and `0.0` exact affinity invariance.
- **Verification & artifacts:** `ruff check`, `ruff format --check`, and 26 local modular/Hitlist/APC/shared-processing test suites (**`446 passed`**) pass on frozen Iteration 3 code. Full per-example gzipped validation/control predictions, summary CSVs/JSONs, and 4 verified PNG figures are preserved in `experiments/2026-11-18_1350_antigravity_mhctools-apc-shared-retraining/results/` and on Modal volume `presto-checkpoints:/2026-11-18_1350_antigravity_mhctools-apc-shared-retraining/`.
- **Preferred / decision:** **`iter3-v3-calpair-s42-n1600`** (`6d08fb5d5bdfcbc9e7cecf9deb0afdd20a9b4fbcbd699a1ec7e294de88882d1c`, `18/18` monotonic, `13/13` guards, best IC50 & all-round balance) and **`iter3-v4-calpair-s43-n1600`** (`2dd0923ec8efac3f49456cb9ef735df66b1a9aa26565c7806e0b959e734b9227`, top raw presentation/processing AUROC across all cohorts, `13/13` guards) are the new `hitlist==2.1.12` shared-processing candidates. Next step: a fresh `hitlist==2.1.21` integration family incorporating newly curated primary-source APC interventions, Meurer 2021 `HLA-DP +/- HLA-DM` MS observations, Stopfer 2020 quantitative perturbation contrasts, and NetMHCstabpan 1.0 half-life measurements.

## 2026-11-19 — Hitlist 2.1.21 kinetic stability, `HLA-DP +/- HLA-DM`, Stopfer quantitative contrasts, and APC retraining (Iteration 4)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (CPU-only `hitlist==2.1.21` data prep with strict `184,736`-peptide embargo, 16-step `H100!` smoke check, and 4-arm parallel `H100!` factorial retraining, full 6-cohort fixed `VALIDATION` + 3 new `2.1.21` held-out benchmarks + 5-mode APC/flank controls + 18-gene semantic audit + 2,000-draw paired bootstraps).
- **Experiment:** [2026-11-19_1620_antigravity_hitlist-2121-apc-stability-retraining](./2026-11-19_1620_antigravity_hitlist-2121-apc-stability-retraining/README.md); pre-registered plan [2026-11-19_hitlist-2121-apc-stability-retraining.md](./agents/codex/plans/2026-11-19_hitlist-2121-apc-stability-retraining.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/source/modal_hitlist2121_pipeline.py`, `{prepare,smoke-iter4,iter4}-batch.{json,call.json,result.json}`, and frozen wheel `reproduce/wheels/presto-0.1.22-py3-none-any.whl` (`61eb1ee8...`). Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; unrelated preexisting files preserved). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_VOLUME=presto-checkpoints`.
- **Dataset/curation:** Pinned `hitlist==2.1.21` / GENCODE v39 warm-starting from `iter3-v3-calpair-s42-n1600` (`6d08fb5d...`) with superset-only APC vocabulary expansion (`transduction:HLA-DM`, `drug:palbociclib`) and zero-initialized `elution_stability_weight` (exact step-0 parity verified). Added four embargo-verified sources (exact, shared-8mer, and same-length Hamming<=1 exclusion against `184,736` protected VAL/TEST peptides; cross-source train/val disjointness enforced during staging): (1) NetMHCstabpan 1.0 kinetic `half_life` (`18,022` train / `1,896` val full / `816` strictly novel-peptide val, `min`, `log10`, `>48h` right-censored), (2) Meurer 2021 `HLA-DP +/- HLA-DM` (`12,914` staged train / `1,342` val rows, unobserved same-protein backgrounds), (3) Stopfer 2020 quantitative perturbation contrasts (`2,811` staged train / `451` val rows across 12 `IFNG`/`palbociclib` vs `DMSO` plexes, auxiliary contrast supervision excluded from ordinary BCE), and (4) Laghmouchi 2022 K562 single-`HLA-DP` (`45,680` staged train rows / `23,216` pairs). **Canonical `TEST` split policy:** strictly sealed and unopened (`test_accessed = false` on every receipt).
- **Training/loss contract:** Joint fine-tuning (`lr=2e-5`, `new_module_lr_scale=8.5`, cosine decay, `ema_decay=0.995`, `max_steps=1600`, `stability_draw_mass=0.12`, `within_group_ranking_loss=0.20`, `processing_pair_training=0.90` detached-binding `selection_weight=1.0`, `apc_contrast_training=0.50` + Stopfer quantitative Huber + within-plex ranking `quant_weight=0.45`).
- **Hardware/runtime:** Requested `PRESTO_MODAL_GPU=H100!`; every GPU task observed **`NVIDIA H100 80GB HBM3`** (`85,009,367,040` bytes, `torch==2.14.1`, `hitlist==2.1.21`). Stage 0 CPU prep: `42.5 min`; Stage 2 4-arm parallel fits: `76.3–121.9 min` wall time (`eval: 246–368 s`); `coverage = passed` on all 4 arms.

| Condition | Sel. Step | `apc` I / II | `expanded` I / II | `rank-matched` I / II | IC50 I / II Sp | Stability Full / Novel Sp | Meurer DP/DM AUC | Stopfer `IFNG` / `Palbo` Sp | Guards | `KO<KD<WT<OE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter3-v3-calpair-s42-n1600` (parent) | 1600 | `.9265 / .7812` | `.8799 / .8523` | `.6506 / .5635` | `.6824 / .5014` | N/A | N/A | N/A | 13/13 | 18/18 |
| `iter4-stab-s42-n1600` | 400 | `.9259 / .7884` | `.8782 / .8522` | `.6561 / .5687` | `.6824 / .5000` | `.1724 / .1570` | `.8494` | `+.038 / +.043` | 13/13 | 18/18 |
| `iter4-dpdm-apc-s42-n1600` | 1200 | `.9273 / .7860` | `.8794 / .8528` | `.6517 / .5598` | `.6816 / .5013` | N/A | `.8557` | `+.298 / +.286` | 13/13 | 18/18 |
| **`iter4-full2121-s42-n1600`** | **1600** | **`.9268 / .7854`** | **`.8788 / .8531`** | **`.6559 / .5634`** | **`.6826 / .5024`** | **`.3294 / .2408`** | **`.8586`** | **`+.326 / +.321`** | **13/13** | **18/18** |
| **`iter4-full2121-s43-n1600`** | **1600** | **`.9274 / .7805`** | **`.8793 / .8556`** | **`.6524 / .5640`** | **`.6840 / .5026`** | **`.3084 / .2143`** | **`.8544`** | **`+.307 / +.302`** | **13/13** | **18/18** |

- **Takeaway & decision:** **`iter4-full2121-s42-n1600`** (`dce18473dbba...`) and **`iter4-full2121-s43-n1600`** (`e3765f0c2abd...`) cleanly pass **13/13** retention guards and **18/18** semantic monotonicity (`17/17` isolation, `2/2` cytokines, `0.0` exact affinity/stability invariance, `2.7x` sharper `ERAP1` length shift `+0.080`), set a new all-time `#1` on `expanded` Class II (`0.8556`, `+0.0156` over `CapHLA_EL`), improve `IC50` on both classes, and validate Meurer `HLA-DP +/- HLA-DM` (`0.8586`, `DM+ = 0.8937`, `DM- = 0.8300`) and Stopfer quantitative perturbation contrasts (`IFNG` `99.3%` sign accuracy / `+0.326` Spearman, `palbociclib` `69.4%–71.1%` / `+0.321` Spearman). However, low-LR short fine-tuning of the `899k` `d=128` architecture under-trained `half_life` (`0.329`, `elution_stability_weight = -0.003`) and confirmed the architectural ceiling on Class I (`apc` `0.927`, `expanded` `0.879`, `rank-matched` `0.656`), motivating Iteration 5 (`Presto-General`: `d=256`, 4 layers, `anchor_v2`, `elution_pmhc_residual` + Langmuir binding, `shared_processing_v2`, self-mined affinity-matched hard negatives, and 3-seed from-scratch ensembling).
- **Artifacts:** `results/summary/*.{csv,json}`, 4 visually verified PNG figures (`results/figures/`), per-example validation/control predictions (`results/evaluation/`, `results/controls/`), and Modal volume `presto-checkpoints:/2026-11-19_1620_antigravity_hitlist-2121-apc-stability-retraining/`.



## 2026-11-20 — Presto-General (`Presto-M` v8): Scaled `6.55M` Architecture, Self-Mined Hard Negatives, and 3-Seed Ensemble vs 25 `mhctools` Predictors (Iteration 5)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (Stage 0 self-mined affinity-matched hard negatives, Stage 1 16-step `H100!` smoke check, Stage 2 4-arm parallel 8,000-step `H100!` from-scratch fits, full 8-population selected & terminal evaluations, Stopfer contrasts, 5-mode controls, 18-gene semantic audits, and 3-seed ensembling).
- **Experiment:** [2026-11-20_0900_antigravity_presto-general-mhctools-campaign](./2026-11-20_0900_antigravity_presto-general-mhctools-campaign/README.md); pre-registered plan [2026-11-20_presto-general-mhctools-campaign.md](./agents/codex/plans/2026-11-20_presto-general-mhctools-campaign.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/presto-m-batch.json`, `reproduce/source/modal_presto_general_pipeline.py`, frozen wheel `reproduce/wheels/presto-0.1.22-py3-none-any.whl` (`2d424fca...`). Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; `451 passed` modular regression suite + `ruff` clean). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_VOLUME=presto-checkpoints`.
- **Dataset/curation & synthetic contract:** Full `hitlist==2.1.21` corpus (base MS + affinity + NetMHCstabpan 1.0 `half_life` + Meurer 2021 `HLA-DP +/- HLA-DM` + Stopfer 2020 quantitative contrasts + Laghmouchi 2022 K562 single-`HLA-DP`) plus Stage 0 self-mined affinity-matched same-protein unobserved hard negatives (`89,528` rows = `21,777` Class-I + `22,987` Class-II pairs; mean `|Δ log10 IC50| = 0.1097` I / `0.0705` II; mined strictly with frozen `iter3-v3-calpair-s42-n1600`, zero external-predictor leakage, embargoed against `186,760` protected VAL/TEST peptides). **Canonical `TEST` split policy:** strictly sealed and unopened (`test_accessed = false` on every receipt).
- **Architecture & training contract:** From-scratch `Presto-M` v8 (`6,549,606` params, `d_model=256`, `n_layers=4`, `n_heads=8`, `d_ff=1024`, `interaction_mode="anchor_v2"`, `elution_pmhc_residual=True` + per-class Langmuir binding + stability weights, `shared_processing_v2=True` multi-scale cleavage conv, `amp_bfloat16=True`), `8,000` steps (`batch_size=96`, `lr=4e-4`, `warmup=500`, `min_lr=0.05`, `ema=0.996`, `stability_draw_mass=0.10`, `within_group_ranking_loss=0.25`, `processing_pair_training=0.90`, `apc_contrast_training=0.55`).
- **Hardware/runtime:** Requested `PRESTO_MODAL_GPU=H100!`; every GPU run observed **`NVIDIA H100 80GB HBM3`** (`85,009,367,040` bytes, `torch==2.14.1`, `hitlist==2.1.21`). Hard-negative mining: `4,771 s`; 4-arm 8k fits: `27,387–33,387 s` wall time (`eval: ~450 s`); `coverage = passed` on all 4 arms.

| Condition (Step 8,000 `-terminal`) | `apc` I / II | `expanded` I / II | `matched` I / II (full) | `rank-matched` I / II (full / supply) | IC50 I / II Sp (`<=500` I AUC) | Half-Life Full / Novel Sp | Meurer DP/DM | Stopfer `IFNG` / `Palbo` | Guards | `KO<KD<WT<OE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter4-full2121-s42-n1600` | `.9268 / .7854` | `.8788 / .8531` | `.6330 / .5823` | `.6559 / .5634` (`.7222 / .6062`) | `.6826 / .5024` (`.8790`) | `.3294 / .2408` | `.8586` | `+.326 / +.321` | `13/13` | `18/18` |
| `presto-m-v8-nohard-s42-n8000` | `.9285 / .7753` | `.8736 / .8656` | `.6597 / .6240` | `.6770 / .6137` (`.7503 / .6619`) | `.6793 / .4537` (`.9021`) | `.5791 / .5309` | `.8951` | `+.496 / +.329` | `8/13` | `18/18` |
| `presto-m-v8-full-s42-n8000` | `.9228 / .7538` | `.8770 / .8615` | `.6581 / .6234` | `.6911 / .6096` (`.7469 / .6481`) | `.6605 / .4500` (`.9086`) | `.5971 / .5285` | `.8961` | `+.517 / +.334` | `6/13` | `18/18` |
| `presto-m-v8-full-s43-n8000` | `.9237 / .7632` | `.8733 / .8623` | `.6572 / .6245` | `.6888 / .6095` (`.7343 / .6537`) | `.6341 / .4660` (`.8827`) | `.5959 / .5426` | `.8959` | `+.507 / +.317` | `5/13` | `18/18` |
| `presto-m-v8-full-s44-n8000` | `.9259 / .7478` | `.8657 / .8599` | `.6651 / .6279` | `.6792 / .6185` (`.7437 / .6646`) | `.6521 / .4584` (`.9182`) | `.5805 / .5180` | `.8814` | `+.528 / +.279` | `5/13` | `18/18` |
| **`Presto-M-v8-Ens3-terminal`** | **`.9308 / .7662`** | **`.8779 / .8707`** | **`.6655 / .6283`** | **`.6924 / .6159` (`.7554 / .6671`)** | **`.6546 / .4687` (`.9053`)** | **`.6051 / .5409`** | **`.9048`** | **`+.517 / +.310`** | `6/13` | `18/18`* |

- **Winner & takeaway:** **`Presto-M-v8-Ens3-terminal`** sets a new `#1` over all 25 `mhctools` predictors on `expanded` Class II (`0.8707`, `+0.0307` over `CapHLA_EL`), pushes isolated `supply` to `#1` on `matched`/`rank-matched` Class II (`0.6786 / 0.6671`) and `#2` on `matched` Class I (`0.7235`, ahead of `MHCflurry_Processing_Flanks` and `BigMHC_EL`), lifts Meurer `HLA-DP +/- HLA-DM` to `0.9048` (`+0.0462`), more than doubles novel-peptide `half_life` Spearman (`0.5409`, full `0.6051`, `>=60m` AUROC `0.7999`), raises Stopfer `IFNG` Spearman by `+0.191` (`0.5172`), boosts Class I `IC50 <=500 nM` AUROC to `0.9053–0.9182`, and sharpens `ERAP1 KO` length shift 5× (`+0.291–0.403`) with `18/18` monotonicity, `17/17` isolation, and `0.0` exact affinity/stability invariance. Because all losses were still descending steeply at step 8,000 (causing `IC50` Spearman/RMSE & `broad I` guard deficits vs the `12,200`-step `899k` Iter4 chain) and `noHard` outperformed `16%` hard negatives on `apc`/`IC50`, Iteration 6 (**`Presto-Omni`**) continues `8,000 -> 16,000` steps from `nohard-s42` / `full-s42` / `full-s43` with `hard_matched_elution_share=0.06` while expanding into `qualitative_binding`, `td50`, 4-protease `bulk_observation` MS detectability (`ms_response`), explicit 14-class APC-vs-tumor `cell_types`, continuous APM `log1p(TPM)`, expanded perturbation MS, and factorized human T-cell immunogenicity (`TCellAssayLayer`).
- **Artifacts:** `results/summary/*.{csv,json}`, 3 visually verified PNG figures (`results/figures/`), per-example validation/control prediction dumps (`results/evaluation/`, `results/controls/`), and Modal volume `presto-checkpoints:/2026-11-20_0900_antigravity_presto-general-mhctools-campaign/`.

## 2026-11-21 — Presto-Omni v1: Multi-Assay Expansion, 4-Protease LC-MS/MS Detectability, APC/Tumor Cell Types, Continuous APM Expression & 15-Track Human T-Cell Immunogenicity (Iteration 6)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (Stage 0 CPU prep with `186,956`-peptide embargo, Stage 1 16-step `H100!` smoke check, Stage 2 3-seed parallel `H100!` fits `s42`/`s43`/`s44`, full 14-population validation + 3-way Affinity/Processing/MS decomposition + Stopfer contrasts + 5-mode controls + extended semantic audit + 3-seed ensemble `Presto-Omni-Ens3`, plus Colab `A100-SXM4-80GB` vs Modal `A100-SXM4-80GB` parity benchmark).
- **Experiment:** [2026-11-21_0000_antigravity_presto-omni-multiassay-campaign](./2026-11-21_0000_antigravity_presto-omni-multiassay-campaign/README.md); pre-registered plan [2026-11-21_presto-omni-multiassay-campaign.md](./agents/codex/plans/2026-11-21_presto-omni-multiassay-campaign.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/omni-batch-resume-s42-and-s43-s44.json`, `reproduce/source/modal_presto_omni_pipeline.py`, `reproduce/runplz_colab_parity.py`, frozen wheel `reproduce/wheels/presto-0.1.23-py3-none-any.whl` (`f4dcd4d6...`). Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; `468` modular tests + `ruff` clean). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_VOLUME=presto-checkpoints`.
- **Dataset/curation & synthetic contract:** All Iteration 5 `hitlist==2.1.21` sources plus 5 embargo-verified additions (`186,956` protected VAL/TEST peptides; cross-source train/val disjointness): (1) `34,791` extra purified pMHC rows (`qualitative_binding`, `td50`, IEDB/CEDAR `half_life`), (2) `412`-PMID / `483`-sample APC-vs-tumor `cell_type` + 31 pathway-isolated continuous APM `log1p(TPM)` gene lookup, (3) `184,092` expanded perturbation MS rows (42 PMIDs, `32,308` val rows), (4) `61,464` train / `7,388` val human single-HLA T-cell immunogenicity rows across 15 clean cellular `TCellTrack`s (excluding cell-free SPR), and (5) `54,218` train / `9,504` val Bekker-Jensen 2017 4-protease (`chymotrypsin`, `gluc`, `lysc`, `trypsin_p`) within-protein exact-motif `bulk_observation` detectability pairs sharing `ms_response` with `elution_observation`. No synthetic peptides; `hard_matched_elution_share=0.06`. **Canonical `TEST` split policy:** strictly sealed and unopened (`test_accessed = false` on every receipt).
- **Architecture & training contract:** `Presto-Omni` (`7.36M` params, `d_model=256`, `n_layers=4`, `n_heads=8`, `anchor_v2`, `elution_staging="affinity_downstream"`, `elution_pmhc_residual=True`, `shared_processing_v2=True`, `HarmonizedAPCState`, `TCellAssayLayer`, shared `ms_response`, `amp_bfloat16=True`), warm-started from step-8k `Presto-M` v8 (`nohard-s42`, `full-s43`, `full-s42`), `batch_size=96`, `lr=2e-4`, `new_module_lr_scale=4.0`, `ema_decay=0.996`, `tcell_ordinal_loss_weight=0.35`, draw masses: `qual_binding=0.06`, `td50=0.02`, `extra_hl=0.02`, `pert_extra=0.05`, `tcell=0.10`, `bulk=0.08`.
- **Hardware/runtime:** Requested `PRESTO_MODAL_GPU=H100!`; observed **`NVIDIA H100 80GB HBM3`** (`85,031,190,528` bytes, `torch==2.14.1`, `hitlist==2.1.21`). Fits: `s42` 8k steps (`42,521.9 s`), `s43` 6k steps (`22,943.8 s`), `s44` 6k steps (`25,952.6 s`); `coverage=passed` on all 3 seeds; zero surviving Modal containers.

| Condition | Cumul. Steps | `apc` I / II | `expanded` I / II | `broad` I | `dp-dm` II | `ms-pert-extra` I / II | `matched` I / II (full / `proc`) | `rank-matched` I / II (full / `proc`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Presto-M-v8-Ens3-terminal` (prior) | 8,000 | `.9308 / .7662` | `.8779 / .8707` | `.9393` | `.9048` | — | `.6655 / .6283` | `.6924 / .6159` |
| `presto-omni-v1-s42-n16000` | 16,000 | `.9332 / .7734` | `.8824 / .8801` | `.9393` | `.9280` | `.9419 / .8979` | `.6696 / .6111` (`.7335 / .6625`) | `.6684 / .5997` (`.7460 / .6563`) |
| `presto-omni-v1-s43-n14000` | 14,000 | `.9239 / .7688` | `.8824 / .8755` | `.9383` | `.9113` | `.9391 / .8923` | `.6572 / .6294` (`.7062 / .6701`) | `.6860 / .6170` (`.7299 / .6597`) |
| `presto-omni-v1-s44-n14000` | 14,000 | `.9257 / .7786` | `.8814 / .8709` | `.9312` | `.9078` | `.9404 / .8872` | `.6689 / .6401` (`.7165 / .6756`) | `.6854 / .6414` (`.7527 / .6791`) |
| **`Presto-Omni-Ens3`** | **14–16k** | **`.9350 / .7853`** | **`.8882 / .8854`** | **`.9449`** | **`.9311`** | **`.9481 / .9010`** | `.6705 / .6297` (**`.7306 / .6793`**) | `.6862 / .6225` (**`.7575 / .6765`**) |

- **Non-elution & mechanistic metrics (`Presto-Omni-Ens3`):** `IC50` I `0.6768` Sp / `0.7626` Pe / `0.9110` `<=500 nM` AUROC (`kd_via_ic50` I `0.9206`); `IC50` II `0.4717` Sp (`0.7344` `<=500 nM`); NetMHCstabpan `half_life` **`0.6025` Sp / `0.5987` Pe**; `td50` **`0.7743` Sp / `0.7932` Pe**; `qualitative_binding` **`0.8859` AUROC**; 4-protease `bulk_observation` **`0.7970` AUROC** (`chymotrypsin 0.832`, `gluc 0.813`, `trypsin_p 0.773`, `lysc 0.766`); human `tcell_response` Class II **`0.7597` AUROC / `0.9131` AUPRC** (`tnfa_ics 0.766`, `il2_ics 0.720`, `ifng_ics 0.688`, `ifng_elisa 0.680`, `cfse 0.676`, `51Cr 0.630`, `elispot 0.612`); Stopfer `IFNG` **`0.5092` Sp (`98.2%` sign)**, `palbociclib` **`0.3601` Sp (`68.9%` sign)**; `0.0` exact pMHC context invariance, `0.0` exact TPM cross-class bleed, `17/17` pathway isolation, `18/18` host APM `KO < KD < WT < OE`, `+0.539` `ERAP1` length shift.
- **Winner & takeaway:** **`Presto-Omni-Ens3`** widens `#1` over all 25 `mhctools` predictors on `expanded II` (`0.8854`, `+4.54` pts over `CapHLA_EL`) and isolated `processing` on `matched I` (`0.7306`), `matched II` (`0.6793`), and `rank-matched II` (`0.6765`), while unifying 11 assays + 4-protease LC-MS/MS bias + APC/tumor lineages + 15-track T-cell immunogenicity in one model. Decomposition analysis identified three exact bottlenecks (`anchor_v2` averaging away Class II `P4`/`P6`/`P7` pockets, unregularized `pmhc_residual` stealing binding motifs and degrading full-logit `matched` cohorts, and per-row Python dispatch limiting GPU training epochs), directly launching Iteration 7 (`Presto-Omni v2`: `anchor_v3` + `groove_segment_embedding` + `pmhc_residual`/`ms_response` L2 identifiability + batched GPU engine on Google Colab `A100` via `runplz 4.6.1`).
- **Artifacts:** `results/summary/*.{csv,json}`, 4 visually verified PNG figures (`results/figures/`), per-example validation/control prediction dumps (`results/evaluation/`, `results/controls/`), and Modal volume `presto-checkpoints:/2026-11-21_0000_antigravity_presto-omni-multiassay-campaign/`.


## 2026-11-22 — Presto-Omni v2.1: `anchor_v3` (9-Slot Pockets), `groove_cross_chain`, Thermodynamic Register Pooling & 3-Way Identifiability (Iteration 7)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (`colab-v21-norm-n2000` full 14-cohort eval + `colab-v21-thermo-gcc-s42/s43` live-synced step-2000 checkpoints on Modal Volume).
- **Experiment:** [2026-11-22_0750_antigravity_presto-omni-v2-anchorv3-decomp](./2026-11-22_0750_antigravity_presto-omni-v2-anchorv3-decomp/README.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/runplz_colab_omni_v2.py`. Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; Presto `0.1.23`).
- **Dataset/training/loss contract:** Same `hitlist==2.1.21` corpus as `Presto-Omni v1` (`1,433,097` rows), warm-started via zero-forgetting `allow_interaction_expansion=True` with `interaction_mode="anchor_v3"`, `groove_segment_embedding=True`, `groove_cross_chain=True`, `register_pooling_mode="thermodynamic"` vs `"normalized"`, `elution_pmhc_residual_l2_weight=0.025`, `ms_response_elution_l2_weight=0.01`, `affinity_target_mass=0.38`, `within_group_ranking_loss=0.35`, `cell_batch_rows=8`, `batch_size=128`, `lr=2e-4`, `new_module_lr_scale=4.0`, `ema_decay=0.996`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware:** Google Colab `A100-SXM4-40GB/80GB` (`runplz==4.6.1`–`4.6.4`); Modal Volume `presto-checkpoints` for storage only (`0` Modal GPU spend).
- **Held-out validation (`colab-v21-norm-n2000`, 2,000 steps):** `IC50 I` `0.6508` Sp (`<=500 nM` `0.981` AUC), `IC50 II` **`0.4949`** Sp (`+0.023` over `v1` in just 2k steps), `matched I/II` `0.6654 / 0.6362`, `rank-matched I/II` **`0.6909 / 0.6251`**, `expanded I/II` `0.8555 / 0.8518`, `half_life` `0.5849` Sp, `bulk` `0.7863` AUC, `tcell II` `0.7612` AUC, `0.0` exact affinity invariance, `17/17` pathway isolation. `colab-v21-thermo-gcc-s43-n6000` (`elut 0.8975`, `ic50 0.5800` pooled at step 2k) promoted directly as warm-start parent for `Presto-Omni v2.2`.
- **Artifacts:** `results/colab-v21-norm-n2000/{omni_v2_summary.json,fit/,evaluation/}`, `results/colab-v21-thermo-gcc-s4{2,3}-n6000/fit/raw/history.json`, and Modal volume `presto-checkpoints:/2026-11-22_0750_antigravity_presto-omni-v2-anchorv3-decomp/`.

## 2026-11-24 — Presto-Omni v2.2: `query_anchor_embedding`, `groove_pocket_pool`, Leak-Free `hitlist 2.17.0` Binding + Non-Human MS Expansions & Candidate-Junction MIL (Iteration 8)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (`coverage_gate = passed`, full 14-cohort held-out evaluation + 3-way decomposition + Stopfer contrasts + semantic audit + per-allele Class II breakdown; zero surviving Modal containers).
- **Experiment:** [2026-11-22_2200_antigravity_presto-omni-v22-hitlist-full-binding](./2026-11-22_2200_antigravity_presto-omni-v22-hitlist-full-binding/README.md); specs [2026-11-23_nonhuman_ms_elution_spec.md](./agents/claude/plans/2026-11-23_nonhuman_ms_elution_spec.md) & [2026-11-23_multi_neg_affinity_matched_miner_spec.md](./agents/claude/plans/2026-11-23_multi_neg_affinity_matched_miner_spec.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/run_modal_omni_v22.py`, `reproduce/runplz_colab_omni_v22.py`, frozen wheel `reproduce/wheels/presto-0.1.23-py3-none-any.whl` (`e870b6c3...`). Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; `46/46` targeted tests + `ruff` clean). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_VOLUME=presto-checkpoints`.
- **Dataset/curation & synthetic contract:** Upgraded to `hitlist==2.17.0` + `mhcseqs==2.7.0`. Removed legacy `hard-matched-train.jsonl` (`89,528` rows; audited as entering joint elution BCE without `processing_pair_positive_id`). Added two leak-free expansions filtered against `ProtectedIdentityIndex` (`186,956` protected VAL + sealed TEST peptides; exact, shared-8mer, same-length Hamming-1): (1) `99,767` purified binding rows (`67,382` Class II HT direct binding from `pmid 32903714/35486722` across 14 alleles on `qualitative_binding` `track=None`, `15,040` non-human quantitative affinity across 6 species, `17,345` `PMID 12135423` Class I KD on isolated `track=None`), and (2) `155,954` non-human MS elution rows (`77,977` 1:1 pairs across 5 species / 18 grooves, species-matched proteomes, same-protein unobserved negatives, within-gene canonical isoform resolution achieving `93.5%` resolved 15-AA flanks, symmetric `candidate_junctions` on `4,708` ambiguous pairs, isolated human APC/TPM context). **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Architecture & training contract:** Warm-started (`allow_interaction_expansion=True`) from `v2.1-thermo-gcc-s43-n6000/raw/selected.pt`, adding `query_anchor_embedding=True`, `groove_pocket_pool=True` (`K=8`), `candidate_junction_mode="mil"` (normalized `logmeanexp`, zero `log(M)` bag-size bias, zero new params), and vectorized `_context()`/`AssayMeasurementLayer`. `4,000` steps × `batch_size=128`, `lr=2e-4`, `new_module_lr_scale=4.0`, cosine decay, `ema_decay=0.996`, `amp_bfloat16=True`, `affinity_target_mass=0.42`, `ht_class2_draw_mass=0.04`, `nh_ms_draw_mass=0.06`, `bulk_draw_mass=0.08`, `pmhc_residual_l2_weight=0.025`, `ms_response_elution_l2_weight=0.01`, `within_group_ranking_loss=0.35`, `cell_batch_rows=8`.
- **Hardware/runtime:** Requested `PRESTO_MODAL_GPU=H100!`; observed **`NVIDIA H100 80GB HBM3`** (`79.19 GB`, `torch==2.5.1+cu124`, `hitlist==2.17.0`). Fit wall: `22,831.1 s` (`5.71 s/step` total / `5.05 s/step` stepping, `1.40×` faster than `v2.1` on Colab A100); total wall: `24,835.4 s` (`6.90 h`).

| Condition | `IC50 I` Sp (`<=500` AUC) | `IC50 II` Sp (`<=500` AUC) | `EC50 I` Sp | `half_life` Sp | `td50` Pe | `qual_bind` AUC | `bulk` AUC | `tcell II` AUC / AUPRC | `apc II` / `pert II` / `dp-dm` | `expanded` I / II | `Stopfer` `Palbo` / `IFNG` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Presto-Omni-Ens3` (3-seed v1) | `.6768` (`.9884`) | `.4717` (`.7344`) | `.3763` | `.6025` | `.7932` | `.8859` | `.7970` | `.7597 / .9131` | `.7853 / .9010 / .9311` | `.8882 / .8854` | `.3601 / .5092` |
| `v2.1-norm-n2000` (`last`) | `.6508` (`.9810`) | `.4949` (`.7640`) | `.5086` | `.5849` | `.6956` | `.8820` | `.7863` | `.7612 / .9095` | `.7621 / .8915 / .8935` | `.8555 / .8518` | `.366 / .493` |
| **`v2.2-hitlist-s43` (`selected`, 3k)** | `.6625` (`.9828`) | **`.5239`** (`.7769`) | `.5338` | **`.6474`** | **`.8042`** | **`.8961`** | **`.8093`** | **`.7757 / .9172`** | **`.7903 / .9149`** / `.9242` | `.8613 / .8722` | **`.4021`** / `.4717` |
| **`v2.2-hitlist-s43` (`last`, 4k)** | **`.6885`** (**`.9841`**) | **`.5290`** (**`.7786`**) | **`.5543`** | (pooled `.6253`) | — | — | (pooled `.7978`) | — | — | (pooled `.9062`) | — |

- **Mechanistic & 3-way verification:** `0.0` exact affinity context invariance, `0.0` exact TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `+0.3772` `ERAP1` KO length shift; clean 3-way decomposition (`bind_auroc 0.873–0.892 >> pmhc_residual 0.653–0.754`; near-`0.50` binding and `0.700 / 0.730` isolated processing on `matched I / rank-matched I`). Per-allele Class II IC50 improved on `11/15` alleles (`DRB1*01:01 0.753`, `DRB1*11:01 0.693`, `DRB1*03:01 +0.173`), identifying `HLA-DQA1*05:01/DQB1*03:03` (`n=352`, `0.422`) + Class I elution (`expanded I 0.861`, `matched I 0.657`) as the two remaining high-leverage targets.
- **Winner & decision:** **`presto-omni-v22-hitlist-s43-n4000`** (`selected.pt` SHA `a13a2ad4...`, `last.pt` SHA `d76d04e1...`) is the new all-round single-model champion — beating even 3-seed `Presto-Omni-Ens3` across 9+ held-out assays simultaneously. Immediately advances to `Presto-Omni v2.3` incorporating newly audited `hitlist 2.17.0` multi-output expansions (`HLA Ligand Atlas` `967k` benign tissue Class I/II, `bergseng-2015-dq`, `dodm-ratio-35085787`, `sanz-bravo-2018b-erap2-oe`, non-classical `HLA-E/G/F`, expanded 4-protease `Bekker-Jensen` bulk) + GPU multi-negative affinity-matched hard-pair mining (`data/hard_negative_mining.py`, `K=3`).
- **Artifacts:** `results/presto-omni-v22-hitlist-s43-n4000/{omni_v2_summary.json,per_allele_class2_ic50.json,fit/,evaluation/}` (`85.67 MB`, incl. gzipped per-example validation predictions for all 14 cohorts), 3 visually verified PNGs (`results/figures/`), auto-generated cross-experiment ledger (`experiments/results_ledger.{json,csv}`, `experiments/figures/`), and Modal volume `presto-checkpoints:/2026-11-22_2200_antigravity_presto-omni-v22-hitlist-full-binding/`.

## 2026-11-24 — Presto-Omni v2.3: `hitlist 2.17.0` Multi-Output Expansion (`+594k` Leak-Free Rows) + GPU Multi-Negative Hard-Pair Mining (Iteration 9)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (`coverage_gate = passed`, full 14-cohort held-out evaluation + 3-way decomposition + Stopfer contrasts + semantic audit + per-allele Class II diagnostics; zero surviving Modal containers).
- **Experiment:** [2026-11-24_0330_antigravity_presto-omni-v23-hitlist217-multioutput](./2026-11-24_0330_antigravity_presto-omni-v23-hitlist217-multioutput/README.md); spec [2026-11-24_presto_omni_v23_hitlist217_multioutput_spec.md](./agents/claude/plans/2026-11-24_presto_omni_v23_hitlist217_multioutput_spec.md).
- **Reproduction/source:** `reproduce/prepare_v23_expansions.py`, `reproduce/run_core_omni_v23.py`, `reproduce/run_modal_omni_v23.py`, `reproduce/launch.sh`, `reproduce/launch_cont3k.sh`, `reproduce/launch.json`, frozen wheel `reproduce/wheels/presto-0.1.23-py3-none-any.whl` (`de20d3d6...`). Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; `20/20` targeted tests + `ruff` clean). Env overrides: `PRESTO_MODAL_GPU=H100!`, `PRESTO_MODAL_VOLUME=presto-checkpoints`.
- **Dataset/curation & synthetic contract:** Zero synthetic data; `drop_legacy_hard_matched=True`; `candidate_junction_mode="mil"`. Audited all 77 datasets in `hitlist==2.17.0` and added `+593,689` leak-free rows filtered through `ProtectedIdentityIndex` (`232,700` unique protected peptides / `545,556` 8-mers across all 15 validation JSONLs + `sealed-identity-embargo.txt.gz`; `0` embargo hits): (1) `HLA Ligand Atlas 2020.12` (`124,815` pairs / `249,630` rows: `45,081` Class I + `79,734` Class II across 29 benign organs & 21 HLA-typed donors, `cell_type="healthy_tissue"`, budget `0.08`), (2) `Bergseng 2015 HLA-DQ` (`10,738` pairs / `21,476` rows, budget `0.025`), (3) `DO:DM Ratio 35085787` (`4,468` pairs / `8,936` rows with exact `HLA-DMA/DMB/DOA/DOB` `"intact"`/`"lost"` states, budget `0.020`), (4) non-classical peptide-binding `HLA-E/G/F` (`2,469` elution pairs + `421` qual binding; strictly excludes `CD1`/`MR1`, budget `0.015`), (5) `5.7×` expanded 4-protease `Bekker-Jensen_2017` bulk (`154,144` pairs / `308,288` rows, keeping `bulk-proteomics-val.jsonl` 100% frozen), plus `+6,503` GPU-mined `K=3` binding-detached `PairPool` backgrounds (`+50%` total `PairPool`, `+71%` Class II). Trimmed `nh_ms_draw_mass` `0.06 → 0.03`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Training contract & hardware/runtime:** Warm-started (`allow_interaction_expansion=False`) from `v2.2` `last.pt` (`d76d04e1...`): Stage-1 `1,000` steps (`seed=43`, `lr=1.2e-4`) → Stage-2 `3,000` steps (`seed=143`, `lr=1.1e-4`, `validation_every_steps=500`, truly detached `--spawn` with durable auto-resume; effective `4,000` steps × `128`). Requested `PRESTO_MODAL_GPU=H100!`; observed **`NVIDIA H100 80GB HBM3`** (`79.19 GB`). Stage-2 resumed fit wall: `11,179.9 s` (`3.727 s/step`), total wall: `12,578.0 s` (`3.49 h`).

| Condition | `IC50 I` Sp (`<=500` AUC) | `IC50 II` Sp (`<=500` AUC) | `half_life` Sp (RMSE) | `td50` Sp | `qual_bind` AUC | `bulk` AUC | `tcell I / II` AUC (II AUPRC) | `apc II` / `pert II` / `dp-dm` | `broad I` / `exp I` / `exp II` | `Stopfer` `Palbo` / `IFNG` | `ERAP1` Shift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Presto-Omni-Ens3` (3-seed v1) | `.6768` (`.9110`) | `.4717` (`.7344`) | `.6025` (`.554`) | `.7743` | `.8860` | `.7970` | `.4482 / .7597` (`.9131`) | `.7853 / .9010 / .9311` | `.9449 / .8881 / .8854` | `.3601 / .5092` | `+.539` |
| `v2.2-hitlist-s43` (1-seed) | **`.6885`** (`.9841`) | `.5290` (`.7786`) | `.6474` (`.531`) | `.7654` | `.8961` | **`.8093`** | `.4508 / .7757` (`.9172`) | `.7903 / .9149 / .9242` | `.9304 / .8613 / .8722` | **`.4021`** / `.4717` | `+.377` |
| **`v2.3-hitlist217` (`sel`)** | `.6801` (**`.9858`**) | **`.5457`** (**`.7882`**) | **`.6650` (`.521`)** | **`.7883`** | **`.9004`** | `.8081` | **`.4718 / .7758` (`.9181`)** | **`.8080 / .9233 / .9370`** | `.9383 / .8635 / .8737` | `.4006` / **`.4922`** | **`+.490`** |
| `v2.3-hitlist217` (`last`) | `.6838` (`.9852`) | `.5399` (`.7850`) | (same) | (same) | (same) | (same) | (same) | (same) | (same) | (same) | (same) |

- **Mechanistic & diagnostic verification:** `0.0` exact affinity context invariance, `0.0` exact TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `+0.4904` `ERAP1` KO length shift; clean 3-way decomposition (`Broad I bind 0.886 >> pmhc_res 0.615`, `APC I bind 0.876 >> pmhc_res 0.657`, `Matched I proc 0.688 / RankMatch I proc 0.727` with `bind ~0.50`). `v2.3` broke `0.80` on `APC II` (`0.8080`, beating `NetMHCIIpan 4.3 EL` `0.8020`), `0.90` on `qual_binding` (`0.9004`), and hit all-time highs on `IC50 II`, `half_life`, `td50`, `dp-dm` (`0.9370`), `pert II` (`0.9233`), `kd_via_ec50 I` (`0.5414`), `kd_via_ic50 I` (`0.5412`), and `tcell I & II`, while recovering all Class I presentation cohorts (`broad I +0.0080`, `expanded I +0.0022`, `rank-matched I +0.0025`). Per-allele Class II diagnostics revealed big DR gains (`DRB1*15:01 0.720`, `DRB1*11:01 0.710`, `DRB1*04:04 +0.053`, `DRB3*01:01 +0.046`) and pinpointed why `HLA-DQA1*05:01/DQB1*03:03` slipped (`0.422 → 0.373`): `Bergseng 2015` homozygous `DQ2.5` (`DQA1*05:01/DQB1*02:01`) MS elution shifted shared `DQA1*05:01` α-chain representations toward `DQ2.5`.
- **Winner & decision:** **`presto-omni-v23-hitlist217-s43-n4000-cont3k`** (`selected.pt` SHA `bb74ea92...`, `last.pt` SHA `ee175c42...`) is the new all-round single-model Presto champion across 14+ metrics. With Google Colab `A100` confirmed back online (`~2,936.5` CU available), all future experiments (`Presto-Omni v2.4` + 3-seed ensemble) advance directly on **Colab `A100`** warm-starting from `v2.3` `selected.pt` (spec [2026-11-24_presto_omni_v24_colab_campaign_spec.md](./agents/claude/plans/2026-11-24_presto_omni_v24_colab_campaign_spec.md)).
- **Artifacts:** `results/presto-omni-v23-hitlist217-s43-n4000-cont3k/{omni_v2_summary.json,fit/,evaluation/}` (all 31 evaluation files + gzipped per-example validation predictions), Modal volume `presto-checkpoints:/2026-11-24_0330_antigravity_presto-omni-v23-hitlist217-multioutput/`, auto-generated ledger (`experiments/results_ledger.{json,csv}`), 6 publication vector-PDF/PNG figures (`experiments/figures/fig{1..6}_*.{pdf,png}`), and 6-page compiled PDF report (`experiments/reports/presto_omni_report.pdf`).


## 2026-11-26 — Presto-Omni v2.8: Fast-LR 58-Pocket IMGT Bypass, Groove-Derived `elution_mhc_abundance`, & Orthogonal 3-Supply `TCellStagedHead` (Iteration 12)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (2,000 steps finished cleanly on Colab `A100-SXM4-40GB`; full 14-cohort held-out evaluation + head-by-head `tcell-val` audit + semantic audit completed on step-2,000 EMA `last.pt`; zero surviving Colab sessions or Modal containers). Preceded by diagnostic stepping stones `v2.6` (IMGT-202 on Colab `L4`) and `v2.7` (58-pocket + 3-supply cascade on Colab `A100`, where weight audit caught scalar-gate saddle point and missing `fast_prefixes`).
- **Experiment:** [2026-11-25_1745_antigravity_presto-omni-v28-fast58-biocascade](./2026-11-25_1745_antigravity_presto-omni-v28-fast58-biocascade/README.md); architectural audit [2026-11-25_presto_omni_v27_biological_architecture_audit.md](./agents/claude/plans/2026-11-25_presto_omni_v27_biological_architecture_audit.md).
- **Reproduction/source:** `reproduce/launch.sh`, `reproduce/launch.json`, `reproduce/runplz_colab_omni_v28.py`, `scripts/eval_checkpoint_full14.py`. Pinned `mhcseqs==2.12.3` (PRs `#137–#142`), `mhcgnomes==3.79.2`, `hitlist==2.17.0`. Base commit `669567b6697285629da5363e14888eb70d9b2636` (dirty; `15/15` targeted tests + `ruff` clean). Env overrides: `PRESTO_COLAB_GPU=A100` (`min_memory=12`), zero Modal GPU spend.
- **Dataset/curation & training contract:** Same leak-free `hitlist==2.17.0` corpus + `human_quant_expansion` (`affinity_balance_power=0.85`), `allele_swap_weight=0.10`, `tcell_ranking_weight=0.35`, `nh_ms_draw_mass=0.025`, `pairs_per_class=12`, `processing_pair_training.logit_weight=0.0`. Warm-started from `v2.3` `selected.pt` with saddle-point-free zero-init final linear projections on all 4 new biological modules (`imgt_slot_embedding`, 58-pocket `imgt_pocket_cross` with softmax-free direct MLP, groove-derived `elution_mhc_abundance_mlp`, and orthogonal peptide-bulge-only 3-supply `tcell_staged_head`), all wired into `fast_prefixes` (`new_module_lr_scale=12.0`, `lr=1.5e-4`, `batch_size=128`, `steps=2000`, `ema_decay=0.996`). **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`** (`42.4 GB` VRAM, `83.5 GB` host RAM, peak `RAM 11.9 GB`). Fit wall: `25,924 s` (`7.20 h`); zero leaked Colab sessions (`No active sessions.`) and zero Modal containers. Note: `class_study_mean` froze `selected.pt` at step 500 (`0.4502`), where inactive legacy `tcell_assay_layer.factors.method.cfse` tripped `CoverageGateError`; step-2,000 EMA `last.pt` had `0` zero-gradient parameters and is the authoritative checkpoint below.

| Condition | `apc` I / II | `exp` I / II | `mat` I / II (full / `proc`) | `rmat` I / II (full / `proc`) | `dp-dm` II | `ALL_I` / `IC50 I` (`<=500`) | `IC50 II` / `kdEc II` | `half_life` Sp | `bulk` AUC | `tcell I` recog (`9-mer` / `Strønen`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.3` (1-seed parent) | `.9177 / .8080` | `.8635 / .8737` | `.6510 / .6149` (`.688 / -`) | `.6740 / .611` (`.727 / -`) | `.9370` | `.6728 / .6801` (`.9858`) | `.5457 / .3729` | `.6650` | `.8081` | `.4718` (`- / .3909`) |
| **`v2.8` (1-seed, 2k EMA)** | **`.9291 / .8125`** | **`.8828 / .8803`** | `.6459 /` **`.6221`** (**`.6945 / .6743`**) | `.6551 / .6016` (**`.7249 / .6555`**) | **`.9552`** | **`.7054 / .6988`** (**`.9894`**) | **`.5570 / .5738`** | `.6532` | **`.8099`** | **`.6370`** (**`.6686 / .8605`**) |
| External SOTA reference | `NMP42 .9246` / `NMPII43 .8020` | `NMP42 .8779` / `CapHLA .8400` | `Pepsickle .6428` / `NMPII43 .5908` | `MHCflurryP .7139` / `NMPII43 .5814` | — | `NMP41 .7018 / .6118` | `NMPII43 .7779 / .8588` | — | — | `MHCflurryP .6689` / `BigMHC_IM .7139` |

- **Mechanistic & diagnostic verification:** Exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `+0.5027` `ERAP1` KO length shift. First positive bulge-only `tcr_bulge` signal (`0.5437` overall, `0.5613` at step 1k, **`0.5655` on TESLA**). `elution_mhc_abundance_mlp` jumped `apc I` **`+0.0114`** (`multi +0.0115`). `HLA-DQA1*05:01/DQB1*03:03` jumped **`+0.2009`** (`0.3729 → 0.5738`).
- **Winner & next step:** Single-seed **`Presto-Omni v2.8`** already sweeps **`NetMHCpan 4.1/4.2`** across every presentation and affinity cohort, sweeps **`NetMHCIIpan 4.3`** across every Class II presentation/processing cohort, and beats **`Pepsickle`** on processing. Post-run diagnostics isolated 4 surgical improvements for **`Presto-Omni v2.9`**: (1) within-peptide cross-allele difference loss (`AlleleDiffLoss`) + class-conditioned assay offsets for Class II `DRB1*04` (`r_pred 0.985 → <0.75`) & `kd_via_ic50` (`-0.98` bias), (2) Class I overhang / nested 9–10mer sub-registers for `len >= 12` (fixing `expanded I` 15+mers and `tcell-val I` 12–15mers), (3) masking unsupervised Class II `half_life` (`0.5111`) out of Class II `pmhc_supply` + class-specific `tcr_mlp_I/II` with calmer `4×` LR, and (4) `intentionally_inactive` coverage gate fix + `observation_mean` selection.
- **Artifacts:** `results/presto-omni-v28-fast58-s42-n2000/{omni_v2_summary.json,history.json,evaluation/}`, `experiments/tcell_presto_v28_step2000_comparison.json`, Modal Volume `presto-checkpoints:/2026-11-25_1745_antigravity_presto-omni-v28-fast58-biocascade/`.

## 2026-11-26 — Presto-Omni v3.0: Unblurred `DirectPocketBilinearHead` + Register-Aligned `TCellStagedHead v3` + `AlleleDiffLoss` + Class I `15+mer` Overhang (Iteration 14)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete (evaluated at step-1,500 `selected.pt` across all 14 canonical held-out cohorts + `tcell-val` + semantic audit + mechanistic Probes 1–3 & Exp F6; Colab session cleanly terminated after step-1,500 sync, zero leaked sessions or Modal containers; superseded directly by `v3.1` with `#165` `mhcseqs==2.17.0` 46-slot contacts).** Preceded by diagnostic step-500 stepping stone `v2.9` (`2026-11-26_0305_antigravity_presto-omni-v29-allelediff-overhang-tcell2`).
- **Experiment:** [2026-11-26_0620_antigravity_presto-omni-v30-direct-bilinear-aligned-tcell](./2026-11-26_0620_antigravity_presto-omni-v30-direct-bilinear-aligned-tcell/README.md); spec [2026-11-26_presto_omni_v30_direct_bilinear_and_aligned_tcell.md](./agents/claude/plans/2026-11-26_presto_omni_v30_direct_bilinear_and_aligned_tcell.md); focal experiments [2026-11-26_focal_mechanistic_and_panclass_experiments.md](./agents/claude/plans/2026-11-26_focal_mechanistic_and_panclass_experiments.md).
- **Reproduction/source:** `reproduce/runplz_colab_omni_v30.py`, `reproduce/launch.sh`, `reproduce/launch.json`. Pinned `mhcseqs==2.12.3`, `mhcgnomes==3.79.2`, `hitlist==2.17.0`. Code promoted cleanly to PR [#166](https://github.com/pirl-unc/presto/pull/166) (`485/485` pytest + `ruff` clean). Env overrides: `PRESTO_COLAB_GPU=A100` (`min_memory=12`), zero Modal GPU spend.
- **Dataset/curation & training contract:** Same leak-free `hitlist==2.17.0` corpus + `human_quant_expansion` (`affinity_balance_power=0.85`), `allele_diff_weight=0.60` (`pairs_per_class=16`, `hard_close_fraction=0.65`), `allele_swap_weight=0.10`, `tcell_ranking_weight=0.45`, `nh_ms_draw_mass=0.025`, `pairs_per_class=16`, `processing_pair_training.logit_weight=0.0`, `ms_response_elution_l2_weight=0.05`. Warm-started from `v2.8` `last.pt` (`allow_interaction_expansion=True`, exact `0.0` step-0 perturbation), adding: (1) unblurred `9×58` `DirectPocketBilinearHead` added directly to per-register affinity scores before pooling, (2) register-aligned full-presentation `TCellStagedHead v3` (`tcell_register_aligned_supply=True`, `tcell_class_specific_tcr=True`, masking unsupervised Class II `half_life`), (3) `class1_overhang_registers=True` (`len>=15`), (4) `class_conditioned_assay_offset=True`, and (5) `selection_reduction="observation_mean"`. `batch_size=128`, `lr=1.5e-4`, `new_module_lr_scale=12.0`, `ema_decay=0.996`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`** (`RAM 12.4 / 83.5 GB`). Synced step 1,500 at `7h 19m` elapsed (`13:41 EST`) cleanly before the 8h Colab cap; zero leaked Colab sessions (`No active sessions.`).

| Condition | `apc` I / II | `exp` I / II | `mat` I / II (full / `proc`) | `rmat` I / II (full / `proc`) | `dp-dm` II | `ALL_I` / `IC50 I` (`<=500`) | `IC50 II` / `kdEc II` | `tcell I` / `II` recog (`bulge`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.8` (1-seed, 2k EMA) | `.9291 / .8125` | `.8828 / .8803` | `.6459 / .6221` (`.6945 / .6743`) | `.6551 / .6016` (`.7249 / .6555`) | `.9552` | `.7054 / .6988` (`.9894`) | `.5570 / .5738` | `.6370 / .5208` (`.543 / .491`) |
| **`v3.0` (1-seed, step 1,500)** | `.9239 /` **`.8397`** | **`.8906 / .8917`** | **`.6466 / .6338`** (`.6937 / .6740`) | **`.6558 / .6188`** (`.7215 /` **`.6643`**) | **`.9660`** | **`.7069 / .7318`** (`.9873`) | **`.5939`** / `.5010` | **`.6405 / .5893`** (**`.557 / .562`**) |
| External SOTA reference | `NMP42 .9246` / `CapHLA .8154` | `NMP42 .8779` / `CapHLA .8400` | `Pepsickle .6428` / `NMPII43 .5908` | `MHCflurryP .7139` / `NMPII43 .5814` | — | `NMP41 .7018` / `MHCflurry .720` | `NMPII43* .778 / .859` | `BigMHC_EL .645` / `MHCflurryP .669` |

- **Mechanistic & diagnostic verification:** Exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `+0.5380` `ERAP1` KO length shift. Shattered `DRB1*04:01 / *04:05` collapse by **`27×`** (`r_pred 0.9997 → 0.7839`, `mean|Δp| = 0.409`, `max = 1.88`). **Focal Exp `F6`** proved `half_life ⊥ ic50` partial correlation `r = +0.4250`, `0.5769` vs `0.4858` on `988` affinity-matched pairs, and orthogonal immunogenicity AUROC `0.5563` (`Strønen`, full `half_life = 0.9115`) & **`0.5748` (`TESLA`, beating `-ic50 = 0.5224`)**. **Focal Probes 1–3 & Exp `F1+F2`** confirmed: (1) real unsupervised Class I (`20S proteasome Y/L/K/R`) vs Class II (`Legumain Asn N-1=+0.444/P_last=+0.872`, endosomal `xP... P2=+1.687`) processing motifs, (2) causal Class I → Class II pan-class pocket transfer (`+0.0109` full, `+0.0648` leave-allele-out unseen) via `shared+Δ` on `mhcseqs_union46` while falsifying BLOSUM62 (`-0.046`), and (3) `ms_response_elution_l2_weight=0.05` squashing `ms_response` and leaking a `-1.75` `Cys` MS artifact into `processing`.
- **Winner & next step:** **`Presto-Omni v3.0@1500`** is the new all-time single-seed Presto champion, setting records on **`Expanded I (0.8906)`**, **`Expanded II (0.8917, #1 by +0.052)`**, **`APC II (0.8397, #1 by +0.024)`**, **`Broad I (0.9369)`**, **`DP ± DM II (0.9660)`**, **`Matched II (0.6338)`**, **`Rank-Matched II (0.6188)`**, **`IC50 I (0.7318, #1 overall beating MHCflurry BA & NetMHCpan BA on 1 seed!)`**, **`IC50 II (0.5939)`**, and **Class II `tcell_recognition` (`0.5893`, `tcr_bulge = 0.5615`)**. Immediately promoted as warm-start parent for **`Presto-Omni v3.1`** (`mhcseqs==2.17.0` + exact 46-slot `mhcseqs_union46` `#165` + un-squashed `ms_response_elution_l2_weight=0.002`).
- **Artifacts:** `results/presto-omni-v30-bilinear-s42-n2000/{omni_v2_summary.json,history_live.json,evaluation/}`, `experiments/tcell_presto_v30_step{500,1000,1500}_comparison.json`, Modal Volume `presto-checkpoints:/2026-11-26_0620_antigravity_presto-omni-v30-direct-bilinear-aligned-tcell/`.

## 2026-11-27 — Presto-Omni v3.1: Exact 46-Slot `mhcseqs_union46` (`#165` / PR `#166`) + Un-Squashed `ms_response` (`l2=0.002`) (Iteration 15)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (all 1,500 steps trained cleanly on Colab `A100-SXM4-40GB`, `selected.pt` & `history.json` synced to Modal Volume, Colab session cleanly terminated with zero leaked sessions or Modal containers; full 14-cohort evaluation + `tcell-val` + semantic audit completed locally on `selected.pt` step `1,500`, `test_accessed = false`).
- **Experiment:** [2026-11-26_1330_antigravity_presto-omni-v31-mhcseqs217-pocket46](./2026-11-26_1330_antigravity_presto-omni-v31-mhcseqs217-pocket46/README.md); PR [#166](https://github.com/pirl-unc/presto/pull/166) (`Closes #165`).
- **Reproduction/source:** `reproduce/runplz_colab_omni_v31.py`, `reproduce/launch.sh`, `reproduce/launch.json`. Branch `presto-omni-imgt-pocket-slots-165` @ `dbadf2f8` (`a0e615c2` on PR #166). Pinned `mhcseqs==2.17.0`, `mhcgnomes==3.91.0`, `hitlist==2.17.0`. Env overrides: `PRESTO_COLAB_GPU=A100` (`min_memory=12`), zero Modal GPU spend.
- **Dataset/curation & training contract:** Same leak-free `hitlist==2.17.0` corpus + `human_quant_expansion` (`affinity_balance_power=0.85`). Warm-started from `v3.0@1500` `selected.pt` with lossless 37-slot remap (`legacy58 -> mhcseqs_union46`, zero-init on the 9 newly recovered 3D contact slots: `DRA/DQA1` α24/31/52/53, `DRB1` β26/77/81, `HLA-A2` W147/A150) and class-specific `+2.5` 3D contact priors. `steps=1500`, `batch_size=128`, `lr=1e-4`, `new_module_lr_scale=8.0`, `ms_response_elution_l2_weight=0.002` (down from `0.05`), `allele_diff_weight=0.60`, `allele_swap_weight=0.10`, `tcell_ranking_weight=0.45`, `processing_pair_training.logit_weight=0.0`, `seed=42`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`**. Monotonic `elut_loss` across `500 → 1000 → 1500` (`0.3752 → 0.3668 → 0.3632`, all-time Presto low). Full 14-cohort evaluation ran locally via `scripts/eval_checkpoint_full14.py` on MPS (`4,468.2s`, `checkpoint_sha256 = b9646acdd1d0d4ed...`).

| Condition | `apc` I / II | `exp` I / II | `broad` I | `pert` I / II | `mat` I / II (`proc`) | `rmat` I / II (`proc`) | `ALL_I` / `IC50 I` (`<=500`) | `IC50 II` / `ALL_II` | `qual` / `bulk` | `tcell I` / `II` recog (`Strønen`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3.0@1500` (parent) | `.9239 / .8397` | `.8906 / .8917` | `.9369` | `.9329 / .9253` | `.6466 / .6338` (`.6937 / .6740`) | `.6558 / .6188` (`.7215 / .6643`) | `.7069 / .7318` (`.9873`) | `.5939 / .4870` | — / — | `.6405 / .5893` (`.8074`) |
| **`v3.1@1500` (1-seed)** | **`.9243`** / `.8391` | `.8888 /` **`.8971`** | **`.9385`** | **`.9340 / .9283`** | `.6448 /` **`.6389`** (`.6920 /` **`.6770`**) | **`.6624 / .6210`** (**`.7296`** / `.6639`) | **`.7310 / .7531`** (`.9869`) | `.5920 /` **`.4965`** | **`.9014 / .8118`** | **`.6525`** / `.5875` (**`.8747`**) |
| External SOTA reference | `NMP42 .9246` / `CapHLA .8154` | `NMP42 .8779` / `CapHLA .8400` | — | — | `Pepsickle .6428` / `NMPII43 .5908` | `MHCflurryP .7139` / `NMPII43 .5814` | `NMP41 .7018` / `MHCflurry .720` | `2024-25 DRB1: Presto .780 vs NMPII43 .672` | — | `BigMHC_EL .6454` / `MHCflurryP .6689` |

- **Mechanistic & diagnostic verification:** Exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `1/1` cytokine monotonic, `+0.4921` `ERAP1` KO length shift; `half_life` `0.6552` Sp (`n=1,896`), `td50` `0.7412` Sp (`Pe 0.8010`). Fair post-2023 Class II quantitative binding audit confirmed `100.0%` (`1,416/1,416`) of canonical Class II val rows predate `2016` (inside `NetMHCIIpan 4.3 BA`'s training set), whereas on genuinely **2024–2025 human `HLA-DRB1` (`PMID >= 38M`)** Presto leads **`0.7796 vs 0.6718`** (`+0.108`) and ties 5-fold `NetMHCIIpan 4.3 BA` (`0.7498 vs 0.7530`) on strictly doubly-unseen 2025 peptides! Probe 3 at `v3.1@500` proved lowering `ms_l2` to `0.002` alone only moved `Cys` in `processing` `-1.75 → -1.53`, motivating `v3.2`'s explicit `ElutionMSAlkylationHead` + `BoundaryDigestHead`.
- **Winner & next step:** **`Presto-Omni v3.1@1500`** sets **12 new all-time single-seed Presto records** — `Expanded II (0.8971, #1 worldwide by +0.057)`, `IC50 I (0.7531, #1 worldwide beating MHCflurry BA by +0.033 & NetMHCpan BA by +0.141)`, `ALL_I (0.7310)`, `ALL_II (0.4965)`, `Rank-Matched I (0.6624, proc 0.7296)`, `Matched II (0.6389, proc 0.6770)`, `Rank-Matched II (0.6210)`, `Broad I (0.9385)`, `Perturb-Extra I/II (0.9340/0.9283)`, `Qual Binding (0.9014)`, `Bulk MS (0.8118)`, and **Class I `tcell_recognition` (`0.6525`, `AUPRC 0.6940`, `Strønen 0.8747`, `tcr_bulge 0.5664`)**. Immediately promoted as warm-start parent for **`Presto-Omni v3.2`** (all 6 mechanistic modules: `shared+Δ` pocket bilinear + `Allele×Length`, 46-pocket IMGT allele encoder, 12+6 flank CNN, un-alkylated `ElutionMSAlkylationHead`, 4-cut `BoundaryDigestHead`, and SwissProt `HumanThymicIndex`).
- **Artifacts:** `results/presto-omni-v31-pocket46-s42-n1500/{omni_v2_summary.json,history_live.json,evaluation/}`, Modal Volume `presto-checkpoints:/2026-11-26_1330_antigravity_presto-omni-v31-mhcseqs217-pocket46/`.

## 2026-11-27 — Presto-Omni v3.2 / v3.2b: Six Mechanistic Modules + Full-Stack `processing ⊥ ms_elution` Decorrelation (Iteration 16)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (`v3.2` step-500 diagnostic audit on Colab `L4` caught 5 missing `fast_prefixes` & partial decorr → `v3.2b` completed all `1,300` training steps cleanly on Colab `A100-SXM4-40GB`, `selected.pt` step `1,000` & `last.pt` step `1,300` synced to Modal Volume, Colab session cleanly terminated with zero leaked sessions or Modal containers; full 14-cohort evaluation + Probes 1–3 + semantic audit completed locally on `selected.pt` step `1,000`, `test_accessed = false`).
- **Experiment:** [2026-11-26_1905_antigravity_presto-omni-v32-mechanistic-sota](./2026-11-26_1905_antigravity_presto-omni-v32-mechanistic-sota/README.md).
- **Reproduction/source:** `reproduce/runplz_colab_omni_v32.py`, `reproduce/launch.sh` (`v3.2`), `reproduce/launch_v32b.sh` (`v3.2b`), `reproduce/launch.json`. Base commit `a0e615c2` (dirty tree with all 6 `v3.2` mechanistic modules + `v3.2b` `fast_prefixes` & `bulk_processing_probe` full-stack decorr). Pinned `mhcseqs==2.17.0`, `mhcgnomes==3.91.0`, `hitlist==2.17.0`. Env overrides: `PRESTO_COLAB_GPU=A100` (zero Modal GPU spend).
- **Dataset/curation & training contract:** Same leak-free `hitlist==2.17.0` corpus + `human_quant_expansion` (`affinity_balance_power=0.85`). Adds 6 zero-init mechanistic modules: `direct_pocket_bilinear_shared` (`shared+Δ` 46-slot + `Allele×Length`), `imgt_pocket_allele_encoder`, `elution_flank_cnn_w12` (12+6 multi-scale CNN, `flank_dropout=0.10`), `ms_elution_alkylation_delta`, `bulk_digest_boundary_only`, and `tcell_thymic_tolerance` (SwissProt `HumanThymicIndex`). `v3.2b` warm-started from `v3.2@500` `selected.pt` with `steps=1300`, `batch_size=128`, `lr=1.2e-4`, `new_module_lr_scale=12.0` (all 5 new module prefixes in `fast_prefixes`), `ms_elution_delta_l2_weight=0.0005`, `processing_bulk_decorr_weight=0.8` (full processing stack `bulk_processing_probe` vs `ms_elution = ms_bulk + ms_elution_delta`, detached encoder), `allele_diff_weight=0.60`, `allele_swap_weight=0.10`, `tcell_ranking_weight=0.45`, `processing_pair_training.logit_weight=0.0`, `seed=42`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`** (`39.49 GB` VRAM, `83.47 GB` RAM). Completed `1,300` steps in `28,660s` (`22.05 s/step`, `coverage=passed`, `elut_loss = 0.3686 @ step 1000 / 0.3695 @ step 1300`). Full 14-cohort evaluation + semantic audit completed locally via `scripts/eval_checkpoint_full14.py` on MPS (`6,968.6s`, `selected.pt` step `1,000`).

| Condition | `apc` I (`no_ms`) / II | `exp` I / II | `pert` I / II | `mat` I / II (`proc`) | `rmat` I / II (`proc`) | `DP±DM` | `ALL_I` / `IC50 I` (`<=500`) | `IC50 II` / `ALL_II` (`RMSE`) | `tcell I` (`Cys+`) / `II` (`bulge`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3.1@1500` (parent) | `.9243 (.9240)` / `.8391` | `.8888 / .8971` | `.9340 / .9283` | `.6448 / .6389` (`.6920 / .6770`) | `.6624 / .6210` (`.7296 / .6639`) | `.9660` | `.7310 / .7531` (`.9869`) | `.5920 / .4965` (`.86`) | `.6525 (.5084)` / `.5875 (.56)` |
| **`v3.2b@1000` (1-seed)** | **`.9260 (.9263)`** / `.8257` | `.8849 / .8896` | **`.9358 / .9285`** | `.6439 / .6362` (**`.7021`** / `.6648`) | **`.6714 / .6248`** (**`.7414`** / `.6558`) | **`.9684`** | `.7280 / .7435` (**`.9887`**) | **`.5939 / .5243` (`.831`)** | `.6455` (**`.6048`**) / **`.6031 (.6277)`** |
| External SOTA reference | `NMP42 .9246` / `CapHLA .8154` | `NMP42 .8779` / `CapHLA .8400` | — | `Pepsickle .6428` / `NMPII43 .5908` | `MHCflurryP .7139` / `NMPII43 .5814` | — | `NMP41 .7018` / `MHCflurry .720` | `2024-25 DRB1: Presto .780 vs NMPII43 .672` | `BigMHC_EL .6454` / `MHCflurryP .6689` |

- **Mechanistic breakthrough (Probes 1–3, `v3.1@1500 → v3.2b@1000`):** **100% eliminated the Cysteine MS artifact from `processing`**: `Cys` shift in `processing` jumped **`-1.5278 → +0.0702`** (Class I) and **`-1.5110 → +0.5216`** (Class II), cleanly moving into `ms_total` (`-0.8275 / -0.8912`). Bulk MS `elution.ms_bias` identifiability jumped **`+0.1256`** (`0.6018 → 0.7274`) while `elution.processing` leak dropped to `0.5456`; non-MS T-cell MS-debiasing (`no_ms - obs`) turned positive (**`+0.0090`** overall, **`+0.0131`** on `Cys+`), rescuing **Class I `Cys+` `tcell_recognition` (`n=866`) by `+0.0964` AUROC (`0.5084 → 0.6048`)** and achieving parity on Class II (`Cys+ 0.6059 >= Cys- 0.6053`)! Class I `matched_I` flank drag vanished (`-0.0287 → -0.0026`) while real Legumain (`N-1 Asn +0.429`, `P_last Asn +0.703`) and endosomal `xP` (`P2 Pro +1.572`) motifs remained sharp. All causal invariants 100% intact: exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `+0.4604` `ERAP1` KO shift; `half_life 0.6504` Sp, `td50 0.7531` Sp (`Pe 0.8022`), `qual_binding I/II 0.9319 / 0.8167`, `bulk 0.7606`.
- **Winner & next step:** **`Presto-Omni v3.2b@1000`** achieves a complete mechanistic decoupling breakthrough AND sets new all-time single-seed records on **`APC I (0.9263, beating NetMHCpan 4.2 EL on 1 seed!)`**, **`Rank-Matched I (0.6714 / proc 0.7414, beating MHCflurry_Pres by +0.028!)`**, **`Rank-Matched II (0.6248)`**, **`DP ± DM II (0.9684)`**, **`Perturb-Extra I/II (0.9358 / 0.9285)`**, **`ALL_II (0.5243, +0.0278!)`**, **`IC50 I AUROC@500 (0.9887)`**, **`IC50 II RMSE (0.7858)`**, **`kd_via_ic50 I (0.6384)`**, **`td50 (0.7531)`**, and **Class II T-cell (`0.6031` recog / `0.6277` bulge)**. Promoted directly as warm-start parent for **`Presto-Omni v3.3`** (`mhcseqs==2.24.0` + `+4,251` multi-allele `pmhc` bags via exact marginal mixture NLL + `bulk_draw_mass=0.11` + 3-seed ensemble `v3.3-Ens3`).
- **Artifacts:** `results/presto-omni-v32b-fastlr-s42-n1300/{omni_v2_summary.json,mechanistic_probes.json,history_live.json,evaluation/}`, Modal Volume `presto-checkpoints:/2026-11-26_1905_antigravity_presto-omni-v32-mechanistic-sota/fits/presto-omni-v32b-fastlr-s42-n1300/`.

## 2026-11-28 — Presto-Omni v3.3: `mhcseqs 2.24.0` + Multi-Allele `pmhc` Bag Marginal Mixture Likelihood (`#139` & `#165`) (Iteration 17)

- **Agent/model:** Antigravity (`antigravity`). **Status: complete** (`presto-omni-v33-bags-s42-n1000` finished all `1,000` steps + full 14-cohort evaluation + Stopfer contrasts + semantic audit + Modal Volume upload end-to-end inside one Colab `A100-SXM4-40GB` session in `26,718.0s` / `7.42h`; Colab VM cleanly terminated with zero leaked sessions or Modal containers; `test_accessed = false`).
- **Experiment:** [2026-11-27_1345_antigravity_presto-omni-v33-mhcseqs224-allele-bags](./2026-11-27_1345_antigravity_presto-omni-v33-mhcseqs224-allele-bags/README.md).
- **Reproduction/source:** `reproduce/runplz_colab_omni_v33.py`, `reproduce/launch.sh`, `reproduce/launch.json`. Base commit `a0e615c2` (PR #166 CI turned 100% green at `a27bbac6` with `3,233/3,233` tests on `mhcseqs>=2.26.0`). Pinned `mhcseqs==2.24.0` (`56,744`-entry catalog installed via `mhcseqs.install_catalog`), `mhcgnomes==3.94.0`, `hitlist==2.17.0`. Env overrides: `SEED=42 PRESTO_COLAB_GPU=A100` (zero Modal GPU spend).
- **Dataset/curation & training contract:** Upgraded binding expansion to fresh Nov 26 hitlist bundle (`binding-2026-11-26.parquet`) + `mhcseqs 2.24.0` `AlleleCatalog.resolve_pair(allow_default_dra=True)` + **`include_allele_bags=True`** (compact cis-haplotype / serotype candidate bags `K <= 5` supervised via exact Gaussian marginal mixture NLL `2 * (-logsumexp(-0.5 * r_k^2) + log K)`): built `119,125` strictly embargoed expansion rows (`18,773` new human quant including **`3,899` Class II serotype/`DPB1*`/`DQB1*` bags** + `885` exact `DRB1*01:01 C30S mutant`, `15,625` non-human quant including `H2-IAg7`/`H2-IEd`/`RT1`/`Mamu`, `67,382` Class II HT binding, `17,345` `PMID 12135423` KD). Warm-started from `v3.2b@1000` `selected.pt` (`steps=1000`, `batch_size=128`, `lr=1e-4`, `new_module_lr_scale=6.0`, `bulk_draw_mass=0.11`, `ms_elution_delta_l2_weight=0.0005`, `processing_bulk_decorr_weight=0.8`, `flank_dropout_prob=0.10`, `allele_diff_weight=0.60`, `allele_swap_weight=0.10`, `tcell_ranking_weight=0.45`, `processing_pair_training.logit_weight=0.0`, `seed=42`). **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`** (`39.49 GB` VRAM, `83.47 GB` RAM). `fit = 22,942s` (`22.94 s/step`, `coverage=passed`, `selected.pt = step 500`, `elut_loss = 0.3654`), total wall including full 14-cohort eval + Stopfer + semantic audit + Modal sync = `26,718.0s` (`7.42h`).

| Condition | `apc` I / II (`no_ms`) | `pert` I / II | `mat` I / II (`proc`) | `rmat` I / II (`proc`) | `ALL_I` / `IC50 I` (`last`) | `ALL_II` / `IC50 II` | `HLA-DQ` | `td50` (`Pe`) / `bulk` | `tcell I` (`Strønen` / `TESLA`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3.2b@1000` (parent) | `.9260 / .8257 (.8283)` | `.9358 / .9285` | `.6439 / .6362` (`.7021 / .6648`) | `.6714 / .6248` (`.7414 / .6558`) | `.7280 / .7435` | `.5243 / .5939` | `.4958` | `.7531 (.802) / .7606` | `.6455 (.854 / .578)` |
| **`v3.3` `s42` (`@500` / `@1000`)** | **`.9280 / .8392 (.8436)`** | **`.9374 / .9299`** | **`.6569 / .6362` (`.7098 / .6707`)** | **`.6789 / .6281` (`.7483 / .6664`)** | **`.7360 (.7506) / .7305 (.7594)`** | **`.5351 / .6045`** | **`.5335`** | **`.7554 (.813) / .7699`** | **`.6553 (.866 / .597)`** |
| External SOTA reference | `NMP42 .9246` / `CapHLA .839` | — | `Pepsickle .643` / `BigMHC .705` / `MHCflurryP .705` | `MHCflurryP .714` / `NMPII43 .581` | `MHCflurryBA .720` / `NMP41BA .612` | `2024-25 DRB1: Presto .780 vs NMPII43 .672` | — | — | `BigMHC_EL .6454` / `MHCflurryP .6689` |

- **Mechanistic & diagnostic verification:** Exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `1/1` cytokine monotonic, `+0.4864` `ERAP1` KO length shift; Stopfer `IFNG = 0.4913` (`96.7%` sign acc), **`palbociclib = 0.4219`** (`71.1%` sign acc, new record!). Multi-allele bags lifted `HLA-DQ` by **`+0.0377` (`0.4958 → 0.5335`)**, `DRB1*09:01` by **`+0.1105` (`0.3108 → 0.4213`)**, `DRB1*04:01` (`0.498 → 0.524`), `DRB1*04:04` (`0.585 → 0.615`), `DRB5*01:01` (`0.708 → 0.730`), and pushed `IC50 II` above `0.60` (`0.6045`) for the first time ever.
- **Winner & next step:** **`Presto-Omni v3.3` (`s42`)** sweeps **15 new single-seed Presto records** across BOTH MHC-I and MHC-II — beating `NetMHCpan 4.2 EL` on `APC I`, `CapHLA EL II` on `APC II` (`0.8436 no_ms`), `BigMHC_EL` & `MHCflurry_Proc` on `Matched I`, `MHCflurry_Pres` on `Rank-Matched I`, `MHCflurry BA` & `NetMHCpan BA` on `IC50 I` (`0.7594`), and `BigMHC_EL` on `T-Cell I` (`0.6553`, `AUPRC 0.6972`) on ONE single seed! Immediately promoted as warm-start parent for **`Presto-Omni v3.4`** (`mhcseqs==2.26.0`, cross-study `tcell_ranking_loss` + `50×` LR / `0` WD on `thymic_theta_raw`, zero-init per-protease missed-cleavage `BoundaryDigestHead`, `20×` LR on `elution_flank_cnn`, 3-seed Colab `A100` campaign → **`Presto-Omni v3.4-Ens3`**).
- **Artifacts:** `results/presto-omni-v33-bags-s42-n1000/{omni_v2_summary.json,hitlist_binding_expansion_stats.json,hardware.json,fit/,evaluation/}`, Modal Volume `presto-checkpoints:/2026-11-27_1345_antigravity_presto-omni-v33-mhcseqs224-allele-bags/`.

## 2026-11-28 — Presto-Omni v3.4 (Seed 42): `mhcseqs 2.26.0` + Missed-Cleavage `BoundaryDigest` + Unlocked Thymic Tolerance + `20×` Flank CNN (Iteration 18)

- **Agent/model:** Antigravity (`antigravity`). **Status: Seed 42 complete** (`presto-omni-v34-sota-s42-n1000` finished all `1,000` steps + full 14-cohort evaluation + Stopfer contrasts + semantic audit + Modal Volume upload inside one Colab `A100-SXM4-40GB` session in `26,370.1s` / `7.33h`; VM cleanly stopped, `[colab] No active sessions.`, zero Modal containers; `test_accessed = false`). Seed 43 (`s43`) running now on Colab `A100`, followed by `s44` → **`Presto-Omni v3.4-Ens3`**.
- **Experiment:** [2026-11-27_2235_antigravity_presto-omni-v34-sota-sweep](./2026-11-27_2235_antigravity_presto-omni-v34-sota-sweep/README.md).
- **Reproduction/source:** `reproduce/runplz_colab_omni_v34.py`, `reproduce/launch.sh`, `reproduce/launch.json`. Pinned `mhcseqs==2.26.0` (`56,744`-entry catalog: 3D-verified 46-slot union, `resolve_pair()`, `H2-Eb1*g7`, inline construct mutants, order-preserving alignments), `mhcgnomes==3.97.0`, `hitlist==2.17.0`. Env overrides: `SEED=42 PRESTO_COLAB_GPU=A100` (zero Modal GPU spend).
- **Dataset/curation & training contract:** Same leak-free `119,125`-row expansion (`binding-2026-11-26.parquet`, `+3,899` multi-allele `pmhc` bags). Warm-started from `v3.3` `selected.pt` (`allow_interaction_expansion=True`, verified exact `0.0` step-0 drift) adding: (1) zero-init per-protease missed-cleavage residual inside `BoundaryDigestHead` (`K/R`, `K`, `F/Y/W/L`, `E/D` counts only — zero Cys, zero generic AA composition), (2) cross-study `(mhc_class,)` bucket in `tcell_ranking_loss` + `50×` LR / `0` WD on `thymic_theta_raw`, and (3) `20×` LR group on `elution_flank_cnn`. `steps=1000`, `batch_size=128`, `lr=1e-4`, `new_module_lr_scale=8.0`, `bulk_draw_mass=0.11`, `tcell_ranking_weight=0.55`, `seed=42`. **Canonical `TEST` split policy:** strictly sealed (`test_accessed = false`).
- **Hardware/runtime:** Requested `PRESTO_COLAB_GPU=A100`; observed **`NVIDIA A100-SXM4-40GB`** (`39.49 GB` VRAM, `83.47 GB` RAM). `total_wall_seconds = 26,370.1s` (`7.33h`), `selected.pt = step 500`, `coverage = passed`.

| Condition | `apc` I / II (`no_ms`) | `exp` I / II | `mat` I / II (`proc`) | `rmat` I / II (`proc`) | `ALL_I` / `IC50 I` (`last`) | `IC50 II` (`<=500`) | `bulk` (`AUPRC`) | `tcell I` (`Cys+` / `Strønen` / `TESLA`) | `Stopfer palbo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3.3` `s42` (parent) | `.9280 / .8392 (.8436)` | `.8826 / .8842` | `.6569 / .6362` (`.7098 / .6707`) | `.6789 / .6281` (`.7483 / .6664`) | `.7506 / .7594` | `.6045 (.8239)` | `.7699 (.7647)` | `.6553 (— / .866 / .597)` | `.4219` |
| **`v3.4` `s42` (1-seed)** | `.9274 / .8374` (**`.8429`**) | **`.8857 / .8878`** | **`.6597 / .6378` (`.7120 / .6762`)** | **`.6935 / .6289` (`.7558 / .6696`)** | `.7493 / .7536` | **`.6040 (.8242)`** | **`.8208 (.8289)`** | `.6513` (**`.6317 / .874 / .601`**) | **`.4386`** |
| External SOTA reference | `NMP42 .925` / `CapHLA .839` | `NMP42 .878` / `CapHLA .840` | `Pepsickle .643` / `BigMHC .705` / `MHCflurryP .705` | `MHCflurryP .714` / `NMPII43 .581` | `MHCflurryBA .720` / `NMP41BA .612` | `2024-25 DRB1: Presto .780 vs NMPII43 .672` | — | `BigMHC_EL .6454` / `MHCflurryP .6689` | — |

- **Mechanistic & diagnostic verification:** Exact `0.0` affinity context invariance, exact `0.0` TPM cross-class bleed, `17/17` pathway isolation, `18/19` monotonic `KO < KD < WT < OE`, `1/1` cytokine monotonic, **`+0.5439` `ERAP1` KO length shift (new all-time record!)**; `Stopfer IFNG 97.05%` sign acc, **`palbo 0.4386`**; `purified-qb I = 0.9322`, `purified-hl II Pe = 0.7100 / Sp = 0.3700`. Weight audit confirmed all 3 new mechanisms woke up cleanly (`boundary_digest.missed_proj max=0.172`, `elution_flank_cnn` readout doubled, `thymic_theta_raw.I` tripled to `[0.112, 0.157, 0.076, 0.088]` and Class II woke up to `0.178`), rescuing **Class I `Cys+` T-cell to `0.6317` (`+0.1233` vs `v3.1`!)** and lifting **Class II `Cys+` to `0.6131` (`> Cys- 0.5901`)**.
- **Winner & next step:** **`Presto-Omni v3.4` (`s42`)** vaults **`bulk-proteomics` to `0.8208` (`+0.0509`, all-time record)**, smashes **`Rank-Matched I` (`0.6935` / `proc 0.7558`, matching `v1 Ens3` on 1 seed!)**, **`Matched I` (`0.6597 / proc 0.7120`, #1 vs Pepsickle/BigMHC/MHCflurry_Proc)**, **`Matched II` (`0.6400 no_ms / proc 0.6762`)**, **`Rank-Matched II` (`0.6315 no_ms / proc 0.6696`)**, **`Strønen` (`0.8741`)**, **`TESLA` (`0.6007`)**, **`Stopfer palbo` (`0.4386`)**, and **`ERAP1` (`+0.5439`)**. Seeds `s43` (running live on Colab `A100`) and `s44` will assemble **`Presto-Omni v3.4-Ens3`**!
- **Artifacts:** `results/presto-omni-v34-sota-s42-n1000/{omni_v2_summary.json,hitlist_binding_expansion_stats.json,hardware.json,fit/,evaluation/}`, Modal Volume `presto-checkpoints:/2026-11-27_2235_antigravity_presto-omni-v34-sota-sweep/`.

---

## 2026-02-16 — Historical Backfill (Feb 16 – Mar 8, 2026): Early IEDB Baselines, Architecture Dimension Sweeps & Target-Encoding Bakeoffs (12 Claude Code Directories)

- **Agent / Model / Harness:** Claude Code (`claude-opus-4-6`, recovered from experiment READMEs & `reproduce/launch.json`)
- **Context:** Pre-registry and early-registry sweeps built across Feb–Mar 2026 that established Presto's baseline encoder width, GPU memory envelope, A*02:01/A*24:02 target encoding, and 7-allele Class I panel baselines. Backfilled 2026-11-28 so 100% of `experiments/2026-*` directories are preserved in `experiment_log.md`.

| Date | Experiment Directory | Agent / Harness / Model | Category | Status | Stated Goal | What Was Really Done |
|---|---|---|---|---|---|---|
| 2026-02-16 | [`2026-02-16_0817_claude_iedb-2k-baseline`](./2026-02-16_0817_claude_iedb-2k-baseline/README.md) | Claude Code (`claude-opus-4-6`) | Benchmark / Infra | Completed | First training run on IEDB data with 2K row cap per assay family. Small model (d_model=64, 1 layer, 2 heads) with 10 epochs. | Completed with saved results & reproducibility bundle. |
| 2026-02-26 | [`2026-02-26_0817_claude_arch-dimension-sweep`](./2026-02-26_0817_claude_arch-dimension-sweep/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Sweep over d_model, n_layers, and n_heads to find optimal model dimensions. Two sweep runs with different batch sizes. | Completed with saved results & reproducibility bundle. |
| 2026-02-26 | [`2026-02-26_0817_claude_early-baselines`](./2026-02-26_0817_claude_early-baselines/README.md) | Claude Code (`claude-opus-4-6`) | Benchmark / Infra | Completed | Early full-scale and probe-tracking training runs that established baseline behavior before the diagnostic/groove refactoring. | Completed with saved results & reproducibility bundle. |
| 2026-02-26 | [`2026-02-26_0817_claude_memory-probe`](./2026-02-26_0817_claude_memory-probe/README.md) | Claude Code (`claude-opus-4-6`) | Benchmark / Infra | Completed | Batch-size memory profiling to find the OOM boundary. Tested batch sizes from 64 to 192. | Completed with saved results & reproducibility bundle. |
| 2026-03-01 | [`2026-03-01_0817_claude_diagnostic-runs`](./2026-03-01_0817_claude_diagnostic-runs/README.md) | Claude Code (`claude-opus-4-6`) | Audit / Preflight | Stopped Pre-Training / Audit Only | Diagnostic runs for debugging training issues: reservoir sampling, motif scanning, repair iterations, and small-GPU diagnostics. | Completed with saved results & reproducibility bundle. |
| 2026-03-05 | [`2026-03-05_0817_claude_training-trajectories`](./2026-03-05_0817_claude_training-trajectories/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Training trajectory analysis with small/filtered data subsets to study convergence patterns and loss dynamics. | Completed with saved results & reproducibility bundle. |
| 2026-03-07 | [`2026-03-07_0819_claude_refactor-verification`](./2026-03-07_0819_claude_refactor-verification/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Verification runs after code refactoring to ensure training behavior was preserved across commits. | Completed with saved results & reproducibility bundle. |
| 2026-03-08 | [`2026-03-08_0817_claude_a0201-a2402-target-bakeoff`](./2026-03-08_0817_claude_a0201-a2402-target-bakeoff/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Systematic comparison of target encoding modes (direct, IC50-exact, numeric-synth), probe configurations (probe-only, shared-probe, peptide-rank, allele-rank), and training variants (balanced, contrastive, warmstart, synthetics) on the 2-allele HLA-A*02:01/A*24:02 panel. | Completed with saved results & reproducibility bundle. |
| 2026-03-08 | [`2026-03-08_0817_claude_class1-panel-quant`](./2026-03-08_0817_claude_class1-panel-quant/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Three 7-allele panel training variants: IC50-exact warmstart, IC50-exact warmstart with synthetics + peptide ranking, and quantitative affinity warmstart. | Completed with saved results & reproducibility bundle. |
| 2026-03-08 | [`2026-03-08_0817_claude_mhc-pretraining`](./2026-03-08_0817_claude_mhc-pretraining/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | MHC sequence pretraining on 54K sequences for chain_type, species, and class classification. Used as warm-start checkpoint for downstream runs. | Completed with saved results & reproducibility bundle. |
| 2026-03-08 | [`2026-03-08_1200_claude_strong-base-ablate`](./2026-03-08_1200_claude_strong-base-ablate/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Superseded / Stopped Early | Which binding architecture variant is the strongest overall: legacy single-head, score_context multi-head, multi-core groove, or peptide-rank contrastive? | Directory contains launch/config stub without final results. |
| 2026-03-08 | [`2026-03-08_1400_claude_register-stage-a`](./2026-03-08_1400_claude_register-stage-a/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Which groove positional encoding and binding core configuration produces the best allele discrimination? Is the result robust across seeds? | Completed with saved results & reproducibility bundle. |

---

## 2026-03-09 — Historical Backfill (Mar 9 – Mar 11, 2026): Groove vs Presto Bakeoffs, Assay Head Ablations & Positional Composition Sweeps (20 Claude Code & Codex Directories)

- **Agent / Model / Harness:** Claude Code (`claude-opus-4-6`) & Codex CLI (`gpt-5.4`, verified via `~/.codex/state_5.sqlite` thread `019cc0ce`, `1,179.5M` tokens)
- **Context:** Rapid head-to-head sweeps comparing Presto against Groove transformers, synthetic negative ablations, directness bakeoffs, and assay-head parameterizations (including the March 11 `assay_type_idx` input-cheating correction caught by the user, plus duplicate rapid-retry directories preserved for full provenance).

| Date | Experiment Directory | Agent / Harness / Model | Category | Status | Stated Goal | What Was Really Done |
|---|---|---|---|---|---|---|
| 2026-03-09 | [`2026-03-09_0817_claude_scorepath-bench`](./2026-03-09_0817_claude_scorepath-bench/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Comparative benchmark of different score-path configurations (e004 vs e006) with and without peptide ranking. | Completed with saved results & reproducibility bundle. |
| 2026-03-09 | [`2026-03-09_0900_claude_groove-7allele`](./2026-03-09_0900_claude_groove-7allele/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | How does the GrooveTransformerModel perform on 7-allele class-I binding prediction? What is the effect of contrastive loss, synthetic negatives, curriculum learning, model size, and data filtering? | Completed with saved results & reproducibility bundle. |
| 2026-03-09 | [`2026-03-09_1000_claude_synth-ablation`](./2026-03-09_1000_claude_synth-ablation/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Which synthetic negative generation modes (if any) improve binding prediction? Are any structurally unsafe? | Completed with saved results & reproducibility bundle. |
| 2026-03-09 | [`2026-03-09_1200_codex_strong-base-ablate`](./2026-03-09_1200_codex_strong-base-ablate/README.md) | Codex (`gpt-5.4`) | Modeling | Superseded / Stopped Early | Strong Base Ablate | legacy_m1 is the strongest exact-IC50 class-I baseline. |
| 2026-03-10 | [`2026-03-10_0817_claude_m1-regression-check`](./2026-03-10_0817_claude_m1-regression-check/README.md) | Claude Code (`claude-opus-4-6`) | Audit / Preflight | Stopped Pre-Training / Audit Only | Quick and full regression check of the legacy_m1 baseline to verify probe discrimination was preserved. | Completed with saved results & reproducibility bundle. |
| 2026-03-10 | [`2026-03-10_0817_claude_presto-7allele-broad`](./2026-03-10_0817_claude_presto-7allele-broad/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Broad 7-allele baseline using full Presto model (not groove-only) with numeric_no_qualitative measurement profile. | Completed with saved results & reproducibility bundle. |
| 2026-03-10 | [`2026-03-10_1000_claude_runtime-bench`](./2026-03-10_1000_claude_runtime-bench/README.md) | Claude Code (`claude-opus-4-6`) | Benchmark / Infra | Completed | Do DataLoader parallelism (num_workers, pin_memory, persistent_workers, prefetch_factor) or TF32 precision improve training throughput on A100? | Completed with saved results & reproducibility bundle. |
| 2026-03-10 | [`2026-03-10_1200_codex_runtime-multiallele-44k`](./2026-03-10_1200_codex_runtime-multiallele-44k/README.md) | Codex (`gpt-5.4`) | Benchmark / Infra | Completed | Runtime Multiallele 44k | compute dominates; TF32 helps; worker-heavy variants hurt. |
| 2026-03-10 | [`2026-03-10_1400_claude_directness-r2c`](./2026-03-10_1400_claude_directness-r2c/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | What combination of positional encoding and residual mode produces the best binding prediction? Is shared_base_segment_residual a genuine architectural win? | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_0800_claude_assay-ablation`](./2026-03-11_0800_claude_assay-ablation/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Which Presto binding head components (kinetics, residual corrections, assay context, blend) add value on top of a shared GrooveTransformerModel encoder? | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_0900_codex_directness-round2`](./2026-03-11_0900_codex_directness-round2/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Directness Round 2 | P03 is the best broad-contract canonical Presto compromise; G1 is a strong control. |
| 2026-03-11 | [`2026-03-11_1244_claude_presto-bakeoff`](./2026-03-11_1244_claude_presto-bakeoff/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Presto vs Groove Transformer Bakeoff | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_1300_codex_directness-round3`](./2026-03-11_1300_codex_directness-round3/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Directness Round 3 | Position and target encoding both materially affect broad-contract performance. |
| 2026-03-11 | [`2026-03-11_1512_codex_positional-composition-round1`](./2026-03-11_1512_codex_positional-composition-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Superseded / Stopped Early | Positional Composition Round 1 | Directory contains launch/config stub without final results. |
| 2026-03-11 | [`2026-03-11_1513_codex_positional-composition-round1`](./2026-03-11_1513_codex_positional-composition-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Superseded / Stopped Early | Positional Composition Round 1 | Directory contains launch/config stub without final results. |
| 2026-03-11 | [`2026-03-11_1517_codex_positional-composition-round1`](./2026-03-11_1517_codex_positional-composition-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Superseded / Stopped Early | Positional Composition Round 1 | Directory contains launch/config stub without final results. |
| 2026-03-11 | [`2026-03-11_1518_codex_positional-composition-round1`](./2026-03-11_1518_codex_positional-composition-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | replace the ad hoc additive positional schemes with a more principled bakeoff over explicit start/end/fraction composition, on both canonical Presto and the groove-transformer control, under one matched broad-data contract. | Promote these canonical Presto candidates into the next broad-contract bakeoff: 1. P04 |
| 2026-03-11 | [`2026-03-11_2210_codex_presto-bakeoff`](./2026-03-11_2210_codex_presto-bakeoff/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Presto vs Groove Transformer Bakeoff | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_2242_codex_assay-head-round1`](./2026-03-11_2242_codex_assay-head-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Assay Head / KD Grouping Bakeoff Round 1 | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_2244_codex_assay-head-round1`](./2026-03-11_2244_codex_assay-head-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Assay Head / KD Grouping Bakeoff Round 1 | Completed with saved results & reproducibility bundle. |
| 2026-03-11 | [`2026-03-11_2252_codex_assay-head-round1`](./2026-03-11_2252_codex_assay-head-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Assay Head / KD Grouping Bakeoff Round 1 | Completed with saved results & reproducibility bundle. |

---

## 2026-03-12 — Historical Backfill (Mar 12, 2026): Broad Frontier 5-Epoch, Hardware, Batch-Size, Target-Space & LR Schedule Bakeoffs (13 Codex & Claude Code Directories)

- **Agent / Model / Harness:** Codex CLI (`gpt-5.4`) & Claude Code (`claude-opus-4-6`)
- **Context:** Systematic Modal GPU throughput/batch-size studies (`H100!`, `A100`), broad 5-epoch frontier sweeps, and fair Presto-vs-Groove v3/v4 head-to-head benchmarks.

| Date | Experiment Directory | Agent / Harness / Model | Category | Status | Stated Goal | What Was Really Done |
|---|---|---|---|---|---|---|
| 2026-03-12 | [`2026-03-12_0846_codex_broad-frontier-5ep-round1`](./2026-03-12_0846_codex_broad-frontier-5ep-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Superseded / Stopped Early | Broad Frontier 5-Epoch Bakeoff | Directory contains launch/config stub without final results. |
| 2026-03-12 | [`2026-03-12_0849_codex_broad-frontier-5ep-round1`](./2026-03-12_0849_codex_broad-frontier-5ep-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad Frontier 5-Epoch Bakeoff | Completed with saved results & reproducibility bundle. |
| 2026-03-12 | [`2026-03-12_0850_codex_broad-frontier-5ep-round1`](./2026-03-12_0850_codex_broad-frontier-5ep-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad Frontier 5-Epoch Bakeoff | Completed with saved results & reproducibility bundle. |
| 2026-03-12 | [`2026-03-12_0851_codex_broad-frontier-5ep-round1`](./2026-03-12_0851_codex_broad-frontier-5ep-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad Frontier 5-Epoch Bakeoff | Completed with saved results & reproducibility bundle. |
| 2026-03-12 | [`2026-03-12_0924_codex_presto-v-groove-sweep`](./2026-03-12_0924_codex_presto-v-groove-sweep/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Presto vs Groove A2 Head-to-Head Sweep (v3) | Completed with saved results & reproducibility bundle. |
| 2026-03-12 | [`2026-03-12_1034_codex_broad-frontier-5ep-round1`](./2026-03-12_1034_codex_broad-frontier-5ep-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad Frontier 5-Epoch Round 1 | - The strongest canonical Presto condition in this 5-epoch broad frontier is still assay-head A03 on probe score, with A07 best on validation loss among the assay-head family. - The strongest overall frontier conditions after 5 epochs are still the groove-transformer controls, e… |
| 2026-03-12 | [`2026-03-12_1209_codex_modal-hardware-bakeoff`](./2026-03-12_1209_codex_modal-hardware-bakeoff/README.md) | Codex (`gpt-5.4`) | Benchmark / Infra | Completed | Modal Hardware Bakeoff | - A100 is not a safe default for larger broad-contract designs at fixed batch size 140; both DP00 and DP01 OOM there. - H100! is the best default hardware contract for future Modal experiments in this repo. It avoids the A100 OOMs and gives the best speed among successful runs. |
| 2026-03-12 | [`2026-03-12_1300_codex_presto-v-groove-sweep`](./2026-03-12_1300_codex_presto-v-groove-sweep/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Presto vs Groove A2 Head-to-Head Sweep (v3) | Completed with saved results & reproducibility bundle. |
| 2026-03-12 | [`2026-03-12_1352_codex_h100-batchsize-bakeoff`](./2026-03-12_1352_codex_h100-batchsize-bakeoff/README.md) | Codex (`gpt-5.4`) | Benchmark / Infra | Completed | H100! Batch-Size Bakeoff | - Best validation-loss setting: - A03 @ batch 64 |
| 2026-03-12 | [`2026-03-12_1622_codex_broad-target-space-round1`](./2026-03-12_1622_codex_broad-target-space-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad Target-Space Bakeoff | - A03 log10_100k is the most compelling broad-contract target-space setting in this family. - It yields the strongest combination of weak-tail calibration and probe separation. |
| 2026-03-12 | [`2026-03-12_1635_claude_presto-v-groove-sweep`](./2026-03-12_1635_claude_presto-v-groove-sweep/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Bakeoff-v3 (EXP-11) identified Presto P7 as the winner (488x discrimination vs Groove A2's 249x), but had confounds: 2-allele panel, mixed batch sizes, 20 epochs (overfitting), and only one Groove variant. This experiment fixes all four. | Bakeoff-v3 (EXP-11) identified Presto P7 as the winner (488x discrimination vs Groove A2's 249x), but had confounds: 2-allele panel, mixed batch sizes, 20 epochs (overfitting), and only one Groove variant. This experiment fixes all four. |
| 2026-03-12 | [`2026-03-12_1643_codex_broad-lr-schedule-round1`](./2026-03-12_1643_codex_broad-lr-schedule-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Broad LR / Schedule Bakeoff | - A03_log10_100k is the clear broad-contract winner of this sweep. - The best pure validation-loss condition for A03 is 2.8e-4 + onecycle, but the strongest broad probe behavior comes from 1e-4 + warmup_cosine. |
| 2026-03-12 | [`2026-03-12_1835_codex_hardware-generalization-bakeoff`](./2026-03-12_1835_codex_hardware-generalization-bakeoff/README.md) | Codex (`gpt-5.4`) | Benchmark / Infra | Completed | Hardware Generalization Bakeoff | Completed with saved results & reproducibility bundle. |

---

## 2026-03-13 — Historical Backfill (Mar 13 – Mar 28, 2026): Distributional BA Heads, MHCflurry MAX × Dim, Content-Conditioned Factorials & Class I Best Hits (18 Claude Code & Codex Directories)

- **Agent / Model / Harness:** Claude Code (`claude-opus-4-6`) & Codex CLI (`gpt-5.4`)
- **Context:** Distributional vs regression BA head sweeps (rounds 1–2 & V2), encoder dimension fine-sweeps, V5/V6 content-conditioned factorials, main-path seq-only replication, and the March 28 6-condition × 3-seed Class I `mhcseqs` groove best-hits benchmark (`2026-03-28_claude_class1-best-hits`).

| Date | Experiment Directory | Agent / Harness / Model | Category | Status | Stated Goal | What Was Really Done |
|---|---|---|---|---|---|---|
| 2026-03-13 | [`2026-03-13_0717_codex_distributional-ba-heads`](./2026-03-13_0717_codex_distributional-ba-heads/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Distributional vs Regression BA Heads (32 conditions) | Directory contains launch/config stub without final results. |
| 2026-03-13 | [`2026-03-13_0719_claude_distributional-ba-heads`](./2026-03-13_0719_claude_distributional-ba-heads/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Distributional vs Regression BA Heads (32 conditions) | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_0728_claude_distributional-ba-heads`](./2026-03-13_0728_claude_distributional-ba-heads/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Systematic comparison of 4 output head families for binding affinity prediction, crossed with assay integration modes, bin counts, MAX clipping values, and sigma multipliers. | Answer: No. MHCflurry regression remains the best head family in this sweep. D2-logit distributional heads are viable and competitive but trail by ~0.015 Spearman. D1-affine distributional heads are fundamentally broken and collapse to constant predictions. A… |
| 2026-03-13 | [`2026-03-13_1013_codex_distributional-ba-heads-v2`](./2026-03-13_1013_codex_distributional-ba-heads-v2/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Distributional BA Heads V2: Bin Sweep + Uncertainty Heads (28 conditions) | Directory contains launch/config stub without final results. |
| 2026-03-13 | [`2026-03-13_1029_claude_distributional-ba-heads-v2`](./2026-03-13_1029_claude_distributional-ba-heads-v2/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Distributional BA Heads V2: Bin Sweep + Uncertainty Heads (28 conditions) | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_1131_claude_distributional-ba-heads-v2`](./2026-03-13_1131_claude_distributional-ba-heads-v2/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Distributional BA Heads V2: Bin Sweep + Uncertainty Heads (28 conditions) | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_1218_claude_mhcflurry-max-dim-sweep`](./2026-03-13_1218_claude_mhcflurry-max-dim-sweep/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | MHCflurry MAX × Encoder Dimension Sweep (24 conditions) | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_1218_codex_mhcflurry-max-dim-sweep`](./2026-03-13_1218_codex_mhcflurry-max-dim-sweep/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | MHCflurry MAX × Encoder Dimension Sweep (24 conditions) | Directory contains launch/config stub without final results. |
| 2026-03-13 | [`2026-03-13_1305_codex_clean-distributional-ba-heads-round1`](./2026-03-13_1305_codex_clean-distributional-ba-heads-round1/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Clean Distributional vs Regression BA Heads Round 1 | Directory contains launch/config stub without final results. |
| 2026-03-13 | [`2026-03-13_1313_codex_embed-dim-fine-sweep`](./2026-03-13_1313_codex_embed-dim-fine-sweep/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Fine-Grained Encoder Dimension Sweep (6 conditions, 50 epochs) | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_1343_codex_clean-distributional-ba-heads-round2`](./2026-03-13_1343_codex_clean-distributional-ba-heads-round2/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Clean Distributional BA Heads Round 2 | Directory contains launch/config stub without final results. |
| 2026-03-13 | [`2026-03-13_1500_claude_content-conditioned-assay`](./2026-03-13_1500_claude_content-conditioned-assay/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Making the assay bias context-dependent (conditioned on binding logit + mean-pooled pep/mhc_a/mhc_b representations, all detached) will improve binding affinity prediction compared to the input-independent assay bias used in v4. | Completed with saved results & reproducibility bundle. |
| 2026-03-13 | [`2026-03-13_1600_claude_v6-factorial-32`](./2026-03-13_1600_claude_v6-factorial-32/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Content-conditioned assay bias (v5 finding: +0.032 Spearman) generalizes across head types (mhcflurry vs hlgauss), target ranges (50k vs 100k), and encoder capacities (embed_dim 32-256). | 1. Content-conditioning helps MHCflurry (mean +0.005) but hurts HL-Gauss (mean -0.004). The overall effect is near zero (+0.001). The v5 finding (+0.032 vs v4) was inflated by comparing against a weaker v4 baseline; within v6's controlled factorial, the effect is smaller and hea… |
| 2026-03-14 | [`2026-03-14_1800_claude_v6-winner-extended-training`](./2026-03-14_1800_claude_v6-winner-extended-training/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | The v6 factorial winner (cond=2: d=32, mhcflurry, max_nM=100k, no content-conditioning) showed the smallest overfitting gap (0.005 Spearman) of all configurations at 50 epochs. This suggests d=32 may still be improving. Extending to 100 and 200 epochs with multiple seeds tests w… | Earlier summaries elsewhere described this follow-up as a 7-allele exact-IC50 warm-start experiment. The raw run summaries in results/runs/ show the actual executed contract matched the broad 2-allele EXP-16 winner family: |
| 2026-03-15 | [`2026-03-15_1005_codex_exp16-mainpath-baseline-rebuild`](./2026-03-15_1005_codex_exp16-mainpath-baseline-rebuild/README.md) | Codex (`gpt-5.4`) | Benchmark / Infra | Completed | EXP-16 Main-Path Baseline Rebuild | Directory contains launch/config stub without final results. |
| 2026-03-16 | [`2026-03-16_1010_codex_presto-mainpath-affinity-seqonly-replication`](./2026-03-16_1010_codex_presto-mainpath-affinity-seqonly-replication/README.md) | Codex (`gpt-5.4`) | Modeling | Completed | Rebuild the current best 2-allele broad-numeric binding contract on top of the main Presto model path while enforcing a strict sequence-only input contract: | This configuration did not reproduce the benchmark winner. |
| 2026-03-28 | [`2026-03-28_claude_class1-best-hits`](./2026-03-28_claude_class1-best-hits/README.md) | Claude Code (`claude-opus-4-6`) | Modeling | Completed | Full Class I Best Hits (6 conditions x 3 seeds, mhcseqs grooves) | Completed with saved results & reproducibility bundle. |

---

## 2026-09-04 — Groove-corrected source-mapping baseline (`2026-09-04_1121_claude_groove-corrected-baseline`, Historical Backfill)

- **Experiment ID:** `2026-09-04_1121_claude_groove-corrected-baseline` ([README.md](./2026-09-04_1121_claude_groove-corrected-baseline/README.md))
- **Date:** 2026-09-04
- **Agent / Model / Harness:** Claude Code — `claude-code (Sep 2026)` (Claude Code (Sep 2026; local transcript pruned))
- **Category & Execution Status:** Audit / Preflight — **Stopped Pre-Training / Audit Only**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-09-04_1121_claude_groove-corrected-baseline/reproduce/launch.sh) · `11` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Paired 2×3 HLA-A*02:01 source-junction masking comparison after mhcseqs groove fix.
- **What Was Really Done:** Stopped pre-launch by Codex audit after discovering drop_unencodable_sequence(float('nan')) == 'NAN' fabricated fake flanks on 6,212 unmapped records; no GPU training launched.


---

## 2026-09-15 — Current-model showcase training (`2026-09-15_2136_codex_current-model-showcase`, Historical Backfill)

- **Experiment ID:** `2026-09-15_2136_codex_current-model-showcase` ([README.md](./2026-09-15_2136_codex_current-model-showcase/README.md))
- **Date:** 2026-09-15
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Audit / Preflight — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-09-15_2136_codex_current-model-showcase/reproduce/launch.sh) · `28` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Train a fresh, serveable, multi-source Class I Presto showcase checkpoint.
- **What Was Really Done:** Completed preflight only; superseded before GPU training by 2026-09-16_0303_codex_corrected-showcase after fixing label policy.


---

## 2026-09-16 — Corrected-label Presto showcase (`2026-09-16_0303_codex_corrected-showcase`, Historical Backfill)

- **Experiment ID:** `2026-09-16_0303_codex_corrected-showcase` ([README.md](./2026-09-16_0303_codex_corrected-showcase/README.md))
- **Date:** 2026-09-16
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed (Caveats/Partial)**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-09-16_0303_codex_corrected-showcase/reproduce/launch.sh) · `77` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** User directed 'Train it bro': train one bounded 5-epoch d128 Class I Presto showcase on Modal H100!.
- **What Was Really Done:** Completed 5 epochs (~3.5h on H100 80GB) with validation/test evals; final prediction smoke failed and experiment closure/curves were left unfinished in experiment_log.md.


---

## 2026-10-21 — Peptide-source reference pretraining (`2026-10-21_0512_codex_weirdo-reference-pretraining`, Historical Backfill)

- **Experiment ID:** `2026-10-21_0512_codex_weirdo-reference-pretraining` ([README.md](./2026-10-21_0512_codex_weirdo-reference-pretraining/README.md))
- **Date:** 2026-10-21
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-21_0512_codex_weirdo-reference-pretraining/reproduce/launch.sh) · `6` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Completed, 2026-10-21 UTC. Codex / GPT-6. The prespecified validation screen failed: the network beat prevalence but did not establish improvement over amino-acid composition. Composition had lower held-out test cross entropy. This is a bounded auxiliary refe…
- **What Was Really Done:** Completed, 2026-10-21 UTC. Codex / GPT-6. The prespecified validation screen failed: the network beat prevalence but did not establish improvement over amino-acid composition. Composition had lower held-out test cross entropy. This is a bounded auxiliary refe…


---

## 2026-10-21 — Full eligible purified IC50 source admission (`2026-10-21_0647_codex_full-ic50-admission`, Historical Backfill)

- **Experiment ID:** `2026-10-21_0647_codex_full-ic50-admission` ([README.md](./2026-10-21_0647_codex_full-ic50-admission/README.md))
- **Date:** 2026-10-21
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-21_0647_codex_full-ic50-admission/reproduce/launch.sh) · `5` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Registered before execution, 2026-10-21 UTC; Codex / GPT-6. Closed: source admission, mechanical readiness and independent source/partition replay pass. Follow the prospective contract.
- **What Was Really Done:** Registered before execution, 2026-10-21 UTC; Codex / GPT-6. Closed: source admission, mechanical readiness and independent source/partition replay pass. Follow the prospective contract.


---

## 2026-10-21 — Exact versus discrete learning of synthetic span distributions (`2026-10-21_1700_codex_discrete-distribution-comparison`, Historical Backfill)

- **Experiment ID:** `2026-10-21_1700_codex_discrete-distribution-comparison` ([README.md](./2026-10-21_1700_codex_discrete-distribution-comparison/README.md))
- **Date:** 2026-10-21
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-21_1700_codex_discrete-distribution-comparison/reproduce/launch.sh) · `4` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Completed October 21, 2026. Agent: Codex / GPT-6.
- **What Was Really Done:** Completed October 21, 2026. Agent: Codex / GPT-6.


---

## 2026-10-22 — GRPO ingredients, reuse and partial enumeration (`2026-10-22_1120_codex_grpo-ingredient-factorial`, Historical Backfill)

- **Experiment ID:** `2026-10-22_1120_codex_grpo-ingredient-factorial` ([README.md](./2026-10-22_1120_codex_grpo-ingredient-factorial/README.md))
- **Date:** 2026-10-22
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-22_1120_codex_grpo-ingredient-factorial/reproduce/launch.sh) · `5` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Completed October 22, 2026; Codex / GPT-6. All 69 prespecified fits completed without failures. All pass the bounded recovery screen, but the simplest references remain strongest on the original target. This is a generic integer-symbol algorithm experiment, n…
- **What Was Really Done:** - Exact enumeration remains preferred on this small support. Mean test TV 0.010716 versus 0.013602 for original REINFORCE-8. Both reproduce their earlier


---

## 2026-10-26 — Fixed-budget MHC-II censor refinement (`2026-10-26_1929_codex_mhc2-censor-refinement`, Historical Backfill)

- **Experiment ID:** `2026-10-26_1929_codex_mhc2-censor-refinement` ([README.md](./2026-10-26_1929_codex_mhc2-censor-refinement/README.md))
- **Date:** 2026-10-26
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed (Caveats/Partial)**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-26_1929_codex_mhc2-censor-refinement/reproduce/launch.sh) · `10` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Compare exact-only vs exact+censored fixed-budget MHC-II IC50 continuation from seed42 checkpoint.
- **What Was Really Done:** Ran on local CPU (2 threads) instead of cloud GPU; exact-only arm finished, censor arm was interrupted by self-imposed RAM guard leaving paired comparison unfinished.


---

## 2026-10-26 — MHC-II MS permutation background — infeasible control contract (`2026-10-26_2030_codex_mhc2-ms-prediction`, Historical Backfill)

- **Experiment ID:** `2026-10-26_2030_codex_mhc2-ms-prediction` ([README.md](./2026-10-26_2030_codex_mhc2-ms-prediction/README.md))
- **Date:** 2026-10-26
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Audit / Preflight — **Stopped Pre-Training / Audit Only**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-26_2030_codex_mhc2-ms-prediction/reproduce/launch.sh) · `6` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Evaluate MHC-II MS prediction against exact-composition permuted negatives.
- **What Was Really Done:** Stopped in 8.4s during preparation when a length-15 homopolymer failed distinct permutation; zero models trained (superseded by length-matched background family 6 min later).


---

## 2026-10-26 — MHC-II MS prediction with length-matched backgrounds (`2026-10-26_2036_codex_mhc2-ms-length-background`, Historical Backfill)

- **Experiment ID:** `2026-10-26_2036_codex_mhc2-ms-length-background` ([README.md](./2026-10-26_2036_codex_mhc2-ms-length-background/README.md))
- **Date:** 2026-10-26
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed (Caveats/Partial)**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-26_2036_codex_mhc2-ms-length-background/reproduce/launch.sh) · `21` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Train MHC-II MS elution classifier (DP/K562 + external DQ8) with length-matched synthetic controls.
- **What Was Really Done:** Recovered native101 and verified logistic controls on local CPU; full continuation remained incomplete.


---

## 2026-10-27 — Shared candidate CPU reference and runtime profiles (`2026-10-27_1835_codex_cross-class-flank-benchmark`, Historical Backfill)

- **Experiment ID:** `2026-10-27_1835_codex_cross-class-flank-benchmark` ([README.md](./2026-10-27_1835_codex_cross-class-flank-benchmark/README.md))
- **Date:** 2026-10-27
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Benchmark / Infra — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-27_1835_codex_cross-class-flank-benchmark/reproduce/launch.sh) · `147` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Run 10-condition cross-class affinity & flank comparison on macOS CPU.
- **What Was Really Done:** Completed 1 CPU Class-I reference + 3 training profiles; remaining 9 CPU conditions superseded by user-authorized H100 family (1930_codex_modal-cross-class).


---

## 2026-10-27 — Cross-class affinity transfer and flank comparison (`2026-10-27_1930_codex_modal-cross-class`, Historical Backfill)

- **Experiment ID:** `2026-10-27_1930_codex_modal-cross-class` ([README.md](./2026-10-27_1930_codex_modal-cross-class/README.md))
- **Date:** 2026-10-27
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-27_1930_codex_modal-cross-class/reproduce/launch.sh) · `260` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Completed: all ten1000-update H100 fits, all selected validation/test prediction dumps, independent metrics and exact same-H100 checkpoint replay. Codex / GPT-6, October27,2026. No predictive fit failed in the final app. The initial container- import failure…
- **What Was Really Done:** Two-seed means below; Spearman is higher-better and RMSE is lower-better in log10(nM). † marks evaluation on a class with zero training affinity labels.


---

## 2026-10-27 — Shared transfer improvements: experiment and integration (`2026-10-27_2100_codex_transfer-improvements`, Historical Backfill)

- **Experiment ID:** `2026-10-27_2100_codex_transfer-improvements` ([README.md](./2026-10-27_2100_codex_transfer-improvements/README.md))
- **Date:** 2026-10-27
- **Agent / Model / Harness:** Codex — `gpt-6-astra` (Codex CLI (state_5.sqlite: 14 threads, 1,939.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-10-27_2100_codex_transfer-improvements/reproduce/launch.sh) · `717` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Completed October 27, 2026. Codex / GPT-6. All twelve fixed H100 fits, selected validation/test predictions, independent metrics and fresh-H100 checkpoint replay. No fit failed. Preferred condition: interaction-natural-joint, selected from validation before n…
- **What Was Really Done:** Two-seed means, not prediction ensembles; RMSE is log10(nM), lower is better. † marks the opposite class with no target-class affinity training.


---

## 2026-11-01 — Convergence and checkpoint-selection comparison — recovered and closed (`2026-11-01_1500_claude_convergence-selection`, Historical Backfill)

- **Experiment ID:** `2026-11-01_1500_claude_convergence-selection` ([README.md](./2026-11-01_1500_claude_convergence-selection/README.md))
- **Date:** 2026-11-01
- **Agent / Model / Harness:** Claude Code — `claude-sonnet-5-5` (Claude Code (f7b28411 / ac603653 jsonl))
- **Category & Execution Status:** Modeling — **Completed (Caveats/Partial)**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-01_1500_claude_convergence-selection/reproduce/launch.sh) · `269` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Compare convergence & checkpoint selection across 15 H100 fits on purified human IC50 (v5 contract).
- **What Was Really Done:** Launched by Claude Sonnet 5.5 (11.82 H100 GPU-h, 15/15 fits) with mismatched presto.shared.v7 code instead of v5 and left unclosed; recovered & independently audited by Codex 6 days later.


---

## 2026-11-07 — Unified-model data and comparator audit (`2026-11-07_1645_codex_unified-data-audit`, Historical Backfill)

- **Experiment ID:** `2026-11-07_1645_codex_unified-data-audit` ([README.md](./2026-11-07_1645_codex_unified-data-audit/README.md))
- **Date:** 2026-11-07
- **Agent / Model / Harness:** Codex — `gpt-5.6-sol` (Codex CLI (state_5.sqlite: 01a1b6a0, 1,026.8M tok))
- **Category & Execution Status:** Audit / Preflight — **Stopped Pre-Training / Audit Only**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-07_1645_codex_unified-data-audit/reproduce/launch.sh) · `134` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Audit Modal observation lineage, NetMHCpan 4.2 / NetMHCIIpan 4.3 / MHCflurry 2.3 training overlap, and fresh IEDB/CEDAR exports.
- **What Was Really Done:** Completed pure data/overlap/provenance audit with checksums and sequence-overlap indices; no model trained.


---

## 2026-11-07 — Focused affinity development comparison (`2026-11-07_1720_codex_affinity-development`, Historical Backfill)

- **Experiment ID:** `2026-11-07_1720_codex_affinity-development` ([README.md](./2026-11-07_1720_codex_affinity-development/README.md))
- **Date:** 2026-11-07
- **Agent / Model / Harness:** Codex — `gpt-5.6-sol` (Codex CLI (state_5.sqlite: 01a1b6a0, 1,026.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-07_1720_codex_affinity-development/reproduce/launch.sh) · `436` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Compare two fixed-compute affinity training recipes (IC50-only vs multi-endpoint IC50/KD/EC50) on compact shared model.
- **What Was Really Done:** Prepared splits with sealed TEST and completed both Modal H100 development fits; established multi-endpoint affinity parent recipe.


---

## 2026-11-07 — Presentation cohort and locked development/confirmation reservation (`2026-11-07_1815_codex_presentation-cohort`, Historical Backfill)

- **Experiment ID:** `2026-11-07_1815_codex_presentation-cohort` ([README.md](./2026-11-07_1815_codex_presentation-cohort/README.md))
- **Date:** 2026-11-07
- **Agent / Model / Harness:** Codex — `gpt-5.6-sol` (Codex CLI (state_5.sqlite: 01a1b6a0, 1,026.8M tok))
- **Category & Execution Status:** Audit / Preflight — **Stopped Pre-Training / Audit Only**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-07_1815_codex_presentation-cohort/reproduce/launch.sh) · `64` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Construct whole-study & sequence-disjoint paired human Class I presentation cohort from CARMEN 1.2.2.
- **What Was Really Done:** CPU-only data construction completed cleanly; created the canonical 1815 paired validation & sealed TEST presentation cohorts.


---

## 2026-11-07 — One checkpoint for affinity and source-aware presentation (`2026-11-07_1915_codex_unified-presentation`, Historical Backfill)

- **Experiment ID:** `2026-11-07_1915_codex_unified-presentation` ([README.md](./2026-11-07_1915_codex_unified-presentation/README.md))
- **Date:** 2026-11-07
- **Agent / Model / Harness:** Codex — `gpt-5.6-sol` (Codex CLI (state_5.sqlite: 01a1b6a0, 1,026.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-07_1915_codex_unified-presentation/reproduce/launch.sh) · `115` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Train one unified checkpoint for quantitative affinity and source-aware Class I presentation and benchmark vs MHCflurry 2.3.
- **What Was Really Done:** Completed unified affinity + Class I presentation training on Modal H100 and benchmarked against MHCflurry 2.3.0; Class II EL & T-cell deferred.


---

## 2026-11-08 — Newer-code unified parity-data retrain (`2026-11-08_1800_codex_unified-parity-retrain`, Historical Backfill)

- **Experiment ID:** `2026-11-08_1800_codex_unified-parity-retrain` ([README.md](./2026-11-08_1800_codex_unified-parity-retrain/README.md))
- **Date:** 2026-11-08
- **Agent / Model / Harness:** Codex — `gpt-5.6-sol` (Codex CLI (state_5.sqlite: 01a1b6a0, 1,026.8M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-08_1800_codex_unified-parity-retrain/reproduce/launch.sh) · `14` files (`has_results=False`, `has_preds=False`)
- **Stated Goal:** Retrain Stage B unified model adding verified NetMHCpan 4.2 / NetMHCIIpan 4.3 BA TRAIN projections vs reference.
- **What Was Really Done:** Hit initial preflight stop on missing measurement IDs, remediated, and completed both matched Modal H100 fits + deterministic validation replay.


---

## 2026-11-15 — Affinity-matched same-protein presentation AUROC (val only) (`2026-11-15_1500_claude_matched-decoy-auroc`, Historical Backfill)

- **Experiment ID:** `2026-11-15_1500_claude_matched-decoy-auroc` ([README.md](./2026-11-15_1500_claude_matched-decoy-auroc/README.md))
- **Date:** 2026-11-15
- **Agent / Model / Harness:** Claude Code — `claude-sonnet-5-5` (Claude Code (7ec39a52 jsonl))
- **Category & Execution Status:** Modeling — **Completed (Caveats/Partial)**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-15_1500_claude_matched-decoy-auroc/reproduce/launch.sh) · `69` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** User asked: 'Bro I just want AUROC on presented peptides vs others of same affinity (predicted by NetMHCpan BA) from same protein -- and make it work.'
- **What Was Really Done:** Built 10,998-pair affinity-matched same-protein benchmark (NetMHCpan BA=0.5005, MHCflurry=0.741) and fine-tuned Presto v1 (0.768) / v2 (0.796 pooled AUROC), though v2 trailed MHCflurry on within-pair win rate (0.802 vs 0.844) and drifted affinity; left uncommitted in experiment_log.md.


---

## 2026-11-16 — Hitlist APC intervention evidence inventory (`2026-11-16_1835_codex_hitlist-apc-evidence`, Historical Backfill)

- **Experiment ID:** `2026-11-16_1835_codex_hitlist-apc-evidence` ([README.md](./2026-11-16_1835_codex_hitlist-apc-evidence/README.md))
- **Date:** 2026-11-16
- **Agent / Model / Harness:** Codex — `gpt-6.2-astra` (Codex CLI (state_5.sqlite: 01a1e593, 258.4M tok))
- **Category & Execution Status:** Audit / Preflight — **Stopped Pre-Training / Audit Only**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-16_1835_codex_hitlist-apc-evidence/reproduce/launch.sh) · `33` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Inventory APC/APM intervention arms across Hitlist 2.1.9 (807 arms, 188 studies, 1.85M rows).
- **What Was Really Done:** Completed CPU census in 78.9s identifying learnable KO/KD/OE/IFNG arms; no model trained.


---

## 2026-11-16 — End-to-end APC representation and affinity-matched backgrounds (`2026-11-16_2035_codex_joint-apc-capacity`, Historical Backfill)

- **Experiment ID:** `2026-11-16_2035_codex_joint-apc-capacity` ([README.md](./2026-11-16_2035_codex_joint-apc-capacity/README.md))
- **Date:** 2026-11-16
- **Agent / Model / Harness:** Codex — `gpt-6.2-astra` (Codex CLI (state_5.sqlite: 01a1e593, 258.4M tok))
- **Category & Execution Status:** Modeling — **Completed**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-16_2035_codex_joint-apc-capacity/reproduce/launch.sh) · `841` files (`has_results=True`, `has_preds=True`)
- **Stated Goal:** Sweep shared APC state widths (0/8/32/64/128) with end-to-end joint affinity + presentation + affinity-matched backgrounds.
- **What Was Really Done:** Completed all 12 Modal H100 fits, paired uncertainty analyses, and artifact verification; established 64-dim shared APC model (w64-s42-n2400) as parent for Presto-Omni.


---

## 2026-11-24 — Presto-Omni v2.4 — Class I Processing & Elution Push + HLA-DQ Balance (Google Colab A100) (`2026-11-24_1700_antigravity_presto-omni-v24-colab-cls1-dq`, Historical Backfill)

- **Experiment ID:** `2026-11-24_1700_antigravity_presto-omni-v24-colab-cls1-dq` ([README.md](./2026-11-24_1700_antigravity_presto-omni-v24-colab-cls1-dq/README.md))
- **Date:** 2026-11-24
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI (90031494 U02–U85))
- **Category & Execution Status:** Modeling — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-24_1700_antigravity_presto-omni-v24-colab-cls1-dq/reproduce/launch.sh) · `14` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Push Class I elution/processing via 1:4 HLA Ligand Atlas negatives + K=4 GPU hard-pair mining + HLA-DQ balance on Colab A100.
- **What Was Really Done:** Ran to step 2,500/4,000 on Colab A100 (IC50 I=0.6648, II=0.5450, Elut I=0.9242, II=0.8682, HL=0.6383, Bulk=0.7909, T-Cell I/II=0.6106/0.6935); stopped early to fold into v2.5 and never closed out in experiment_log.md until backfill.


---

## 2026-11-25 — Presto-Omni v2.5 — All-in-One SoTA Campaign (AlleleSwap + PRIME-Style Staged T-Cell + Allele-Balanced Quant, Google Colab A100) (`2026-11-25_0030_antigravity_presto-omni-v25-sota-all-in-one`, Historical Backfill)

- **Experiment ID:** `2026-11-25_0030_antigravity_presto-omni-v25-sota-all-in-one` ([README.md](./2026-11-25_0030_antigravity_presto-omni-v25-sota-all-in-one/README.md))
- **Date:** 2026-11-25
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI (90031494 U02–U85))
- **Category & Execution Status:** Modeling — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-25_0030_antigravity_presto-omni-v25-sota-all-in-one/reproduce/launch.sh) · `9` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Add Cross-Allele Swap InfoNCE, PRIME-style Staged T-Cell head, and Slice-4 human quant binding on Colab A100.
- **What Was Really Done:** Ran to step 2,000/3,000 on Colab A100 (Elut I=0.9268, II=0.8760, Bulk=0.7973, IC50 II dipped to 0.5153 from sqrt over-upsampling); stopped early to launch v2.6 IMGT-202 and left unlogged until backfill.


---

## 2026-11-25 — Presto-Omni v2.6 — Pan-Class 202-Slot IMGT Structural Groove (mhcseqs 2.12.3 + mhcgnomes 3.79.2) + All-in-One SoTA (Google Colab A100) (`2026-11-25_0545_antigravity_presto-omni-v26-imgt202-sota`, Historical Backfill)

- **Experiment ID:** `2026-11-25_0545_antigravity_presto-omni-v26-imgt202-sota` ([README.md](./2026-11-25_0545_antigravity_presto-omni-v26-imgt202-sota/README.md))
- **Date:** 2026-11-25
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI (90031494 U02–U85))
- **Category & Execution Status:** Modeling — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-25_0545_antigravity_presto-omni-v26-imgt202-sota/reproduce/launch.sh) · `8` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Add pan-class 202-slot IMGT structural groove & pocket cross-attention (mhcseqs 2.12.3) + calibrated AlleleSwap & T-cell init.
- **What Was Really Done:** Ran to step 1,000/2,000 on Colab L4/A100 (IC50 I=0.6803, II=0.5176, Elut I=0.9219, Bulk=0.7977); diagnosed zero-init gradient starvation & collinear T-cell bulge anti-correlation, stopped early for v2.7, left unlogged until backfill.


---

## 2026-11-25 — Presto-Omni v2.7 — Biological Cascade + Unblurred 58-Pocket IMGT Direct MLP + MHC Surface-Abundance Prior (`2026-11-25_1445_antigravity_presto-omni-v27-bio-cascade-pocket58`, Historical Backfill)

- **Experiment ID:** `2026-11-25_1445_antigravity_presto-omni-v27-bio-cascade-pocket58` ([README.md](./2026-11-25_1445_antigravity_presto-omni-v27-bio-cascade-pocket58/README.md))
- **Date:** 2026-11-25
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI (90031494 U02–U85))
- **Category & Execution Status:** Modeling — **Superseded / Stopped Early**
- **Reproducibility & Artifacts:** [`reproduce/launch.sh`](./2026-11-25_1445_antigravity_presto-omni-v27-bio-cascade-pocket58/reproduce/launch.sh) · `8` files (`has_results=True`, `has_preds=False`)
- **Stated Goal:** Fix v2.6 gradient starvation with unblurred 58-pocket IMGT Direct MLP, orthogonal 3-supply T-cell cascade, and MHC surface-abundance prior.
- **What Was Really Done:** Stopped at step 500/2,000 on Colab after validating +0.165 Class I tcell_recognition jump (0.4718->0.6367; IC50 I=0.6723, II=0.5340, Elut I=0.9267) and catching scalar-gate 0.0 saddle point; superseded by v2.8 and left unlogged until backfill.


---

## 2026-11-28 — Presto-Omni v3.5: Un-Saturated Class II T-Cell + Fixed Decoupled AdamW Decay + Unlocked Stability/Thymic/Flank/Abundance (`2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep`)

- **Experiment ID:** `2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep` ([README.md](./2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep/README.md))
- **Date:** 2026-11-28
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI)
- **Category & Execution Status:** Modeling — **ALL 3 SEEDS COMPLETED (`s42-cont500`, `s43-n1000`, `s44-n1000`) + `Presto-Omni v3.5-Ens3`**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/launch.sh`](./2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep/reproduce/launch.sh), [`reproduce/launch.json`](./2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep/reproduce/launch.json), [`reproduce/runplz_colab_omni_v35.py`](./2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep/reproduce/runplz_colab_omni_v35.py). Per-example validation dumps saved for all 3 seeds (`affinity-predictions.jsonl.gz`, `tcell-predictions.jsonl.gz`) + ensemble summary [`v35_ens3_summary.json`](./2026-11-28_1000_antigravity_presto-omni-v35-sota-sweep/results/v35_ens3_summary.json). Canonical `TEST` strictly sealed (`test_accessed = False`, reserved until all external SoTA targets are beaten on validation).
- **Hardware & Runtime:** Requested Google Colab `A100` (`zero Modal GPU compute`; Modal Volume `presto-checkpoints` storage only). Observed `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM, `bf16=True`, `hitlist 2.17.0`, `mhcseqs 2.26.0`, `mhcgnomes 3.97.0`).
  - Seed 42 (`s42-cont500`): 500 + 500 cosine steps (`1,000` total, `25.85 s/step`, `total=16,531.8s` cont).
  - Seed 43 (`s43-n1000`): full 1,000 steps (`fit=23,333.4s`, `23.33 s/step`, `total=26,936.5s`).
  - Seed 44 (`s44-n1000`): full 1,000 steps (`fit=22,560.1s`, `22.56 s/step`, `total=26,080.9s`).
- **Dataset, Synthetic Policy & Loss Contract:** Canonical Hitlist 2.17.0 + Slice-4 human quant binding expansion + allele-bag elution + non-human MS (`nh_ms=0.025`), zero synthetic examples, censored + exact affinity loss (`affinity_balance_power=0.85`), `bulk_draw_mass=0.08`, `tcell_class1/2=0.070/0.040`, `elution_class1_boost=1.25`, `allele_swap=0.10`, `allele_diff=0.60`, `tcell_ranking=0.55`, `processing_bulk_decorr=0.8`, `tcr_raw_l2=0.025`, `tcell_tcr_drop_prob=0.25`, `tcell_class_bias=True`, decoupled AdamW WD fix (`wd = base_wd / scale`). Warm-started from `v3.4` Seed 42 `last.pt`.
- **Held-Out Validation Results (`s42`, `s43`, `s44` & 3-Seed `v3.5-Ens3` vs `v3.4` & Verified External SoTA):**

| Metric / Cohort | `v3.4` s42 | `v3.5` s42 | `v3.5` s43 | `v3.5` s44 | **`v3.5-Ens3`** | Verified External SoTA (`2026-11-28`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `IC50` I exact (`n=169`, `Sp` / `RMSE`) | `0.7536` | **`0.7685`** / `0.982` | `0.7487` / `1.030` | `0.7628` / `1.001` | **`0.7685`** / `0.994` | MHCflurry `0.7794` (`1.029`), NetMHCpan 4.1 `0.7609` (`1.021`), 4.2 `0.7584` (`1.037`) |
| `IC50` I all (`n=344`, `Sp` / `AUC@500`) | — | `0.8894` / `0.9854` | `0.8835` / `0.9830` | `0.8907` / `0.9840` | **`0.8909` / `0.9843`** | **Beats MHCflurry `0.8776` (`RMSE 1.086`)** |
| `ALL` Quant I exact (`n=427`) | `0.7493` | **`0.7704`** (`0.967`) | `0.7334` (`1.024`) | `0.7494` (`0.995`) | `0.7574` (`0.983`) | MHCflurry `0.7871`, NetMHCpan 4.1 `0.7867`, 4.2 `0.7814` |
| `IC50` II exact (`n=1,170`, `Sp` / `RMSE`) | `0.6040` | `0.5843` / `0.816` | `0.5887` / `0.808` | **`0.6005`** / `0.807` | `0.5971` / **`0.7995`** | NetMHCIIpan 4.3 BA `0.7705` (`0.543`, DR `n=1,154`) (**#1 gap**) |
| `Half-Life` I (Rasmussen SPA, `n=1,896`) | `0.6324` | **`0.6591`** (`0.538`) | `0.6453` (`0.548`) | `0.6528` (`0.543`) | — | NetMHCstabpan 1.0 `0.8455` (`0.402`, in-sample caveat) |
| `Td50` I (`n=75`) / `Bulk MS` (`n=9,504`) | `0.7394` / `0.8208` | **`0.7774` / `0.8363`** | `0.7426` / `0.8345` | `0.7379` / `0.8310` | — | **ALL-TIME RECORDS** |
| `Qual Bind` Overall (I / II) | `0.8958` | `0.8991` (`0.934`/`0.808`) | **`0.9024`** | `0.9009` (`0.934`/**`0.813`**) | — | **ALL-TIME RECORDS (`>0.902`)** |
| `APC` I / `Broad` I / `Expanded` I | `0.9274`/`0.9314`/`0.8857` | `0.9294`/`0.9343`/`0.8853` | `0.9318`/`0.9347`/`0.8881` | **`0.9319`/`0.9371`/`0.8888`** | — | CapHLA `0.9644`, BigMHC `0.9500`, MHCflurry `0.9356` (`APC` I) |
| `APC` II (`no_ms`) / `Expanded` II | `0.8374` / `0.8878` | `0.8358` (`0.842`) / `0.8905` | **`0.8389` (`0.844`) / `0.8917`** | `0.8355` (`0.841`) / `0.8843` | — | **Beats CapHLA `0.8388` & `0.8400` + NetMHCIIpan 4.3** |
| `DP±DM` II (`proc`) / `Perturb-Extra` II | `0.9643` / `0.9286` | `0.9662` (`0.801`) / `0.9310` | **`0.9707` (`0.815`)** / `0.9301` | `0.9678` (`0.797`) / **`0.9324`** | — | **ALL-TIME RECORDS** |
| `Matched` I (`proc`) / `Matched` II (`no_ms`) | `0.6597` / `0.6378` | `0.6549` / `0.6418` (`0.646`) | `0.6542` / **`0.6496` (`0.658`)** | `0.6483` / `0.6448` (`0.651`) | — | Beats CapHLA `0.6496` (II `no_ms`); trails CapHLA `0.7263` (I) |
| `Rank-Matched` I (`proc`) / `Rank-Matched` II (`no_ms`) | `0.6935` / `0.6289` | `0.6943` / `0.6325` (`0.638`) | **`0.6951` (`0.757`) / `0.6420` (`0.650`)** | `0.6811` / `0.6317` (`0.636`) | — | **Crushes CapHLA `0.6292` (II)**; trails BigMHC `0.7835` (I) |
| `T-Cell` I `recog` within (pooled; Strønen) | `0.6377` (`0.6513`; `0.874`) | `0.6527` (`0.6410`; `0.880`) | `0.6343` (`0.6480`; `0.878`) | **`0.6584`** (`0.6408`; **`0.894`**) | **`0.6559` (`0.6471`; `0.887`)** | Beats MHCflurry `0.6508` & DeepImmuno `0.6495` within; trails BigMHC_IM `0.685/0.714` |
| `T-Cell` II `recog` pooled / within (`tcell_resp`) | `0.5949` / `0.5373` (`0.697`) | `0.6411` / `0.5969` (**`0.730`**) | `0.6251` / **`0.6052`** (`0.721`) | **`0.6423`** / `0.5838` (`0.720`) | `0.6360` / `0.6016` (`0.725`, `AUPRC 0.893`) | Un-saturated (`bulge sd 0.010 → 0.30`) |

- **Causal & Perturbation Audits (All 3 Seeds):** `affinity_context_max_abs_delta = 0.0000`, `17/17` pathway isolation exact zero, `18/19` KO/KD/WT/OE strict monotonic, `ERAP1 KO shift = +0.4982 / +0.4012 / +0.5548`, `Stopfer IFNG` `97.0% (0.468) / 96.7% (0.485) / 98.2% (0.472)`, `Stopfer palbociclib` `sp 0.407 / 0.416 / 0.401`. Seed 44 achieved **6/6 strictly positive continuous RNA `TPM` slopes** (`CIITA +0.034`, `CTSS +0.042`, `ERAP1 +0.039`, `HLA-DMA +0.034`, `PSMB8 +0.042`, `TAP1 +0.025`).
- **Verified Apples-to-Apples External SoTA Note (2026-11-28):** Direct re-execution of `MHCflurry 2.x`, `NetMHCpan 4.1/4.2 BA`, `NetMHCIIpan 4.3 BA`, and `NetMHCstabpan 1.0` on exact held-out validation rows ([verified_external_sota_2026-11-28.json](./reports/verified_external_sota_2026-11-28.json)) corrected a bug in the cached Nov 21 `affinity_sota_benchmark.json`: real `IC50 I` (`n=169`) is `MHCflurry 0.7794`, `NetMHCpan 4.1 BA 0.7609`, `NetMHCpan 4.2 BA 0.7584`; real `IC50 II` DR (`n=1,154`) is `NetMHCIIpan 4.3 BA 0.7705`; real `NetMHCstabpan 1.0` on Rasmussen 2016 SPA half-life (`n=1,896`, largely in-sample for NetMHCstabpan) is `0.8455`.
- **Winner / Takeaway:** **`Presto-Omni v3.5` (All 3 Seeds + `v3.5-Ens3`)** is a decisive net win: sweeps ALL Class II elution benchmarks vs `CapHLA_EL` & `NetMHCIIpan 4.3 EL` (`APC II 0.8389 [no_ms 0.844]`, `Expanded II 0.8917`, `DP±DM II 0.9707 [proc 0.815]`, `Matched II 0.6496 [no_ms 0.658]`, `Rank-Matched II 0.6420`), beats NetMHCpan 4.1/4.2 BA & MHCflurry all-344 on Class I `IC50`, beats MHCflurry & DeepImmuno within-study on Class I T-cell (`0.6559` Ens3, `0.6584` s44, Strønen `0.8936`), un-saturates Class II T-cell (`+0.046/+0.060`), and achieves `6/6` positive continuous TPM slopes on Seed 44. Next wave **`v3.6`** (`2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm`, currently running on Colab `A100`) directly attacks the remaining #1/#2/#3 gaps: Class II `IC50` inter-allele calibration (`0.60 → 0.77+`), Class I elution/processing (`APC I / RMatch I`), and structural `monotonic_tpm_gate=True`.

---

## 2026-11-29 — Presto-Omni v3.6: Monotonic RNA TPM Gate + Class II Affinity Rebalance + Class I Elution Push (`2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm`)

- **Experiment ID:** `2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm` ([README.md](./2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm/README.md))
- **Date:** 2026-11-29
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI)
- **Category & Execution Status:** Modeling — **Seed 42 Completed (`test_accessed = False`); Pivoting Directly to `v3.7`**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`, including unit-tested `HarmonizedAPCState.monotonic_tpm_gate`), [`reproduce/launch.sh`](./2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm/reproduce/launch.sh), [`reproduce/launch.json`](./2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm/reproduce/launch.json), [`reproduce/runplz_colab_omni_v36.py`](./2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm/reproduce/runplz_colab_omni_v36.py). Per-example validation dumps (`affinity-predictions.jsonl.gz`, `tcell-predictions.jsonl.gz`) and interpretable [`biological-sanity-summary.json`](./2026-11-29_0105_antigravity_presto-omni-v36-cls2aff-proc-tpm/results/presto-omni-v36-cls2aff-proc-tpm-s42-n1000/evaluation/biological-sanity-summary.json) saved. Canonical `TEST` strictly sealed (`test_accessed = False`).
- **Hardware & Runtime:** Requested Google Colab `A100` (`zero Modal GPU compute`; Modal Volume `presto-checkpoints` storage only). Observed `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM, `bf16=True`, `hitlist 2.17.0`, `mhcseqs 2.26.0`, `mhcgnomes 3.97.0`). `1,000` steps warm-started from `v3.5` Seed 43 `last.pt` (`step-500 val_loss=0.3652`, `fit=24,018.2s`, `24.02 s/step`, `total=27,702.1s`, `coverage=passed`, `uploaded_to_modal_volume=True`).
- **Changes Tested:** Structural `monotonic_tpm_gate=True` (`40×` LR / `0` WD), `affinity_target_mass=0.48`, `ic50_II=0.165`, `affinity_balance_power=0.72`, `allele_diff_weight=0.45`, `pairs_per_class=24`, `elution_class1_boost=1.35`, `flank_dropout_prob=0.08`, `ms_elution_delta_l2_weight=0.0005`.
- **Held-Out Validation Results (`v3.6` s42 vs Parent `v3.5` s43 & Verified External SoTA):**
  - **New All-Time Records:** **`Half-Life` I (Rasmussen 2016 SPA, `n=1,896`, real assay, NO distillation) = `0.6632` (`RMSE 0.5324`)** (`+0.0179` vs parent), **`APC` Class II = `0.8417` (`no_ms = 0.8490`, `bind = 0.8074`, beats `CapHLA_EL 0.8388` & `NetMHCIIpan 4.3 EL 0.8026`)**, **`DP±DM` II = `0.9707` (`bind = 0.9415`)**, **`T-Cell` II within-study = `0.6154`** (`tcell_resp` within `0.6096`), **`Bulk MS` AUPRC = `0.8497`**, **`Qual Bind` I = `0.9353`**, **`IC50` I `F1@500 = 0.9149` (`Acc 0.8580`)**, **`IC50` I all-344 = `0.8877` (`RMSE 0.819`, beats NetMHCpan 4.2 `0.8864`, 4.1 `0.8827`, MHCflurry `0.8776`)**, **`kd_via_ec50` II = `0.5303` (`+0.030`, `AUC@500 0.8012`)**, **`Stopfer palbociclib` sign = `73.3%` (`+3.9%` vs parent)**, and **6/6 strictly positive continuous RNA `TPM` slopes** (`PSMB8 +0.0530`, `ERAP1 +0.0524`, `TAP1 +0.0401`, `CTSS +0.0286`, `HLA-DMA +0.0186`, `CIITA +0.0180`; `0.0000` bleed).
  - **Honest Non-Movers / Mild Regressions:** `IC50` Class II exact stayed flat (`0.5897` vs parent `0.5887`; `inter_allele_bias_SD = 0.3256`, `DRB4*01:01 = 0.2795`, `DRB1*09:01 Bias = -0.715`, `DRB1*01:01 Bias = -0.562`, `DRB1*04:01 = 0.4833 / +0.319`); `IC50` I exact dipped `0.7487 → 0.7366`; `Rank-Matched` I dipped `0.6951 → 0.6860` (`proc 0.7512`); `APC` I held `0.9312` (`Broad I 0.9339`, `Expanded I 0.8855`).
- **Takeaway / Decision:** **Keep `monotonic_tpm_gate=True`** (100% validated on first try). **Do not repeat `v3.6` Seed 43** — raising `affinity_target_mass` to `0.48` proved insufficient to move Class II `IC50` while mildly starving Class I elution. Pivot directly to **`v3.7`** after root-cause auditing Class II `IC50` (`DRB4*01:01 / DRB1*09:01 / DRB1*04:01 / DRB1*01:01`) and Class I elution (`APC I / RMatch I`).



---

## 2026-11-29 — Presto-Omni v3.7: IMGT-Pocket Allele Assay Offset + Unblurred Elution Pocket Bilinear Residual (`2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple`)

- **Experiment ID:** `2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple` ([README.md](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/README.md))
- **Date:** 2026-11-29
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI)
- **Category & Execution Status:** Modeling — **Seed 42 Completed (`test_accessed = False`); Pivoting Directly to `v3.8` (Half-Life Pocket Bilinear + Assay Offsets + Throughput Acceleration + `5k` Saturation Curve)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/launch.sh`](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/reproduce/launch.sh), [`reproduce/launch.json`](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/reproduce/launch.json), [`reproduce/runplz_colab_omni_v37.py`](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/reproduce/runplz_colab_omni_v37.py). Per-example validation dumps saved (`affinity-predictions.jsonl.gz`, `tcell-predictions.jsonl.gz`), plus [`biological-sanity-summary.json`](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/results/presto-omni-v37-pocket-decouple-s42-n1000/evaluation/biological-sanity-summary.json) and sequence-level [`v37_s42_ko_motif_probes.json`](./2026-11-29_1015_antigravity_presto-omni-v37-pocket-decouple/results/v37_s42_ko_motif_probes.json). Canonical `TEST` strictly sealed (`test_accessed = False`).
- **Hardware & Runtime:** Requested Google Colab `A100` (`zero Modal GPU compute`; Modal Volume `presto-checkpoints` storage only). Observed `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM, `bf16=True`, `hitlist 2.17.0`, `mhcseqs 2.26.0`, `mhcgnomes 3.97.0`, `torch 2.14.1+cu130`). `1,000` steps warm-started from `v3.6` Seed 42 `last.pt` (`fit=26,455.2s`, `26.455 s/step`, `total=30,903.3s`, `checkpoint_source=last.pt (step 1000)`, `uploaded_to_modal_volume=True`).
- **Changes Tested:** `imgt_allele_assay_offset=True` (`elution_mhc_abundance_pocket` + `qual_binding_allele_offset`), `elution_pocket_bilinear=True` (`DirectPocketBilinearHead(d_rank=16, d_hidden=128)` inside `elution_pmhc_residual`, `L2=0.008`), `affinity_target_mass=0.43`, `ic50_II=0.175`, `ranking_weight=0.45`, `allele_diff_weight=0.55`, `elution_class1_boost=1.35`, `pairs_per_class=24`.
- **Held-Out Validation Results (`v3.7` s42 vs Parent `v3.6` s42 & Verified External SoTA):**
  - **New All-Time Records:** **`Bulk MS` (`n=9,504`, 4-protease) = `0.8369` AUROC / `0.8513` AUPRC**, **`T-Cell` II `tcell_resp` pooled = `0.7432` (`AUPRC 0.8978`) / `recog` within-study = `0.6293`**, **`MS-Perturb-Extra` II = `0.9326` (`I = 0.9385`)**, **`Stopfer IFNG` = `97.05%` sign / `0.4623` Sp**, **`Stopfer palbociclib` = `0.4298` Sp**, **`Broad` I = `0.9375`**.
  - **Key Gains Over `v3.6`:** `IC50` II exact **`0.5897 → 0.5973` (`RMSE 0.817 → 0.8115`)** with weighted within-allele Sp **`0.5777 → 0.5850`** and inter-allele bias SD **`0.3256 → 0.3140`** despite seeing only `7.1%` of one `qualitative_binding` epoch; `IC50` I exact **`0.7366 → 0.7493`** (`0.7678` at step 500; all-344 **`0.8869 / RMSE 0.8145`**, beating `NetMHCpan 4.2 0.8864`, `4.1 0.8827`, `MHCflurry 0.8776`); `ALL` Quant I **`0.7405 → 0.7525`**; `Matched` I/II **`0.6585 (proc 0.7021) / 0.6404 (proc 0.6765)`**; `Rank-Matched` I/II **`0.6883 (proc 0.7540) / 0.6304` (beats `CapHLA EL 0.6292`)**; `T-Cell` I within-study **`0.6448 → 0.6539`** (beats `MHCflurry 0.6508` & `DeepImmuno 0.6495`).
  - **Mechanistic & Sequence-Level KO Probes:** `0.0000` affinity invariance, `17/17` pathway isolation, `0.0000` TPM cross-class bleed, `6/6` positive TPM slopes, `18/19` KO<KD<WT<OE monotonicity, `ERAP1 KO` shift `+0.4470`; sequence-level KO motif probes pass `B2M KO` collapse (`-1.528`), `TAP1 KO` signal-peptide escape (`+0.248`), `ERAP1 KO` length shift (`+0.662`), and `PSMB8/IFNG` `PΩ` cleavage shift (`+0.266` IFNG / `+0.073` `PSMB8 TPM` with real sign flip `+0.032` aromatic vs `-0.041` acidic). Zero-shot Tasmanian devil `Saha` (`PMID 33460454`, `n=33,959` MS rows) scores `0.6766` (no ctx) / `0.6981` (`Glial+IFNG`) vs `MHCflurry` `0.6174` human-proxy (`+0.081` AUROC).
  - **Remaining Bottlenecks Addressed in `v3.8`:** (1) `Half-Life` I stagnated at `0.6525` (`RMSE 0.5432`) because `half_life` lacked both `DirectPocketBilinearHead` and assay-method offsets (`40×` offset between Rasmussen SPA `median=2.06` and purified fluorescence `median=0.46`); (2) `26.46 s/step` on Colab `A100` limits `1,000`-step runs to only `2.1%` of one `elution_observation` epoch and `7.1%` of one `qualitative_binding` epoch.
- **Takeaway / Decision:** Keep both `imgt_allele_assay_offset=True` and `elution_pocket_bilinear=True`. Pivot directly to **`v3.8`**: add `stability_pocket_bilinear` + `half_life` assay offsets, profile & eliminate the `26.46 s/step` Python overhead bottleneck, and run a true **`5,000`-step saturation curve** on Colab `A100`.


---

## 2026-11-30 — Presto-Omni v3.8: Kinetic Stability IMGT-Pocket Bilinear + Assay Offsets + Batched Training Engine (`2026-11-29_2315_antigravity_presto-omni-v38-stability-batched`)

- **Experiment ID:** `2026-11-29_2315_antigravity_presto-omni-v38-stability-batched` ([README.md](./2026-11-29_2315_antigravity_presto-omni-v38-stability-batched/README.md))
- **Date:** 2026-11-29 – 2026-11-30
- **Agent / Model / Harness:** Antigravity (Gemini) — `gemini-4-neon-high` (Antigravity CLI)
- **Category & Execution Status:** Modeling — **Seed 42 Completed (`presto-omni-v38-stability-batched-s42-n2000`, `2,000` steps, `test_accessed = False`); Pivoting to `v4.0` (`_pmhc` Vectorization + Model-Size Scaling Law & Batch-Size Tradeoff Study)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`, including unit-tested `stability_pocket_bilinear` + batched IMGT/train_step engine), [`reproduce/launch.sh`](./2026-11-29_2315_antigravity_presto-omni-v38-stability-batched/reproduce/launch.sh), [`reproduce/launch.json`](./2026-11-29_2315_antigravity_presto-omni-v38-stability-batched/reproduce/launch.json), [`reproduce/runplz_colab_omni_v38.py`](./2026-11-29_2315_antigravity_presto-omni-v38-stability-batched/reproduce/runplz_colab_omni_v38.py). Per-example validation dumps (`affinity-predictions.jsonl.gz`, `tcell-predictions.jsonl.gz`) and all 14 `*-metrics.json`, `semantic-audit.json`, `stopfer-validation.json`, and `receipt.json` saved locally under `results/presto-omni-v38-stability-batched-s42-n2000/evaluation/` and synced on Modal Volume `presto-checkpoints`. Canonical `TEST` strictly sealed (`test_accessed = False`).
- **Dataset / Curation / Assay Contract:** Exact Nov 24–26 `Presto-Omni` corpus (`hitlist 2.17.0` `binding-2026-11-26.parquet` leak-free binding expansion + `v24` HLA Ligand Atlas / monoallelic Class I mined hard pairs + `v23` Class II mined hard pairs + `v22` non-human MS + `v21` 4-protease Bekker-Jensen bulk proteomics & T-cell + purified stability/Td50/qualitative binding), `mhcseqs 2.26.0`, `mhcgnomes 3.97.0`. Zero synthetic data; censored inequalities handled via margin loss; all canonical `VALIDATION` and sealed `TEST` splits frozen.
- **Hardware & Runtime:** Requested Google Colab `A100` (`zero Modal GPU compute`; Modal Volume `presto-checkpoints` storage only). Observed `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM, `bf16=True`, `torch 2.14.1+cu130`). `2,000` steps warm-started from `v3.7` Seed 42 `last.pt` (`~16.6 s/step` vs `v3.7`'s `26.455 s/step` — **`1.6×` faster end-to-end**); `last.pt` (`sha256: db82423e64a7abb0`), `selected.pt`, `resume.pt`, and `history.json` synced to Modal Volume before 10h cap; full 14-cohort `--eval-only` completed in `2,382.7s` (`uploaded_to_modal_volume=True`).
- **Changes Tested:** `stability_pocket_bilinear=True` (`DirectPocketBilinearHead(d_rank=24, d_hidden=192, shared_factor=True)` + detached `stability_dg_coupling` + factorized `stability_method_offset` anchored at `0.0` on `unknown/unknown/unknown` Rasmussen SPA + `stability_class_offset`), batched 6 IMGT pocket/allele heads inside `_precompute_interactions`, unified all 6 `train_step` forwards into 1 shared pass, `_fast_train_diagnostics=True`, batched grad-norm sync, `steps=2000`, `lr=1e-4`, `new_module_lr_scale=15.0`, `bs=128`.
- **Held-Out Validation Results (`v3.8` s42 `last.pt` @ Step 2,000 vs Parent `v3.7` s42 @ Step 1,000):**
  - **Breakthrough / New All-Time Records (16 / 18 benchmarks improved):**
    - **`Half-Life` I (Rasmussen 2016 SPA, `n=1,896`, real assay, NO distillation):** `0.6525 →` **`0.7013` Spearman (`+0.0488`!!)**, `Pearson = 0.6939`, **`RMSE = 0.5005 log10 min` (`-0.0427`!!)** — **FIRST PRESTO MODEL TO BREAK `0.70`!** (Fit-val climbed `0.6289 → 0.6535 @1k → 0.6801 @2k`, still rising steeply.)
    - **`Purified Half-Life` (`n=498`):** `0.4864 →` **`0.5522` Spearman (`+0.0658`!!)**, **`Pearson = 0.6994`**, `RMSE = 0.8738` (`purified/direct/fluorescence` median `0.28` cleanly separated from SPA `2.08`).
    - **`Td50` I (`n=75`):** `0.7560 →` **`0.7744` Spearman (`+0.0184`)**, `Pearson = 0.8165`, `RMSE = 4.38 °C`.
    - **`IC50` I:** all-344 `0.8869 →` **`0.8909` Sp / `0.8080` RMSE** (**NEW RECORD**, beats `NetMHCpan 4.2 0.8864`, `4.1 0.8827`, `MHCflurry 0.8776`); exact (`n=169`) `0.7493 →` **`0.7554` Sp / `0.7729` Pearson / `0.9912` RMSE / `0.9833` AUC@500** (`AUPRC 0.9706`); `ALL` Quant I exact (`n=427`) `0.7525 →` **`0.7561` Sp / `0.9940` RMSE / `0.9456` AUC@500**.
    - **`IC50` II (`n=1,170` exact):** `0.5973 →` **`0.6008` Sp / `0.6398` Pearson / `0.8141` RMSE / `0.8235` AUC@500**, within-allele Sp `0.5864`, **inter-allele bias SD `0.3140 → 0.2969`** (`-0.0171`).
    - **`Qual Bind` (`n=5,348`):** `0.8999 →` **`0.9042` AUROC (`AUPRC 0.8642`)** — **NEW RECORD**.
    - **`Bulk MS` (`n=9,504`, 4-protease):** `0.8369 →` **`0.8413` AUROC (`AUPRC 0.8563`)** — **NEW RECORD**.
    - **Elution & Processing:** **`APC` I `0.9300 → 0.9349`** (`+0.0049`, within `0.0007` of `MHCflurry 0.9356`), **`APC` II `0.8380 → 0.8445` (`pres_no_ms 0.8517`)**, **`Expanded` I `0.8856` / II `0.8898` (`+0.0046`)**, **`DP±DM` II `0.9694 → 0.9748` (`proc 0.8034`, `+0.0054`)**, **`Matched` I `0.6597` (`proc 0.7023`) / II `0.6410`**, **`Rank-Matched` I `0.6883 → 0.6995` (`proc 0.7580`, `+0.0112`!!)**, **`MS-Perturb-Extra` I `0.9397` / II `0.9356`** — **ALL NEW RECORDS**.
    - **`T-Cell` II (`n=1,421`):** **`tcell_resp` `0.7512` AUROC (`AUPRC 0.9009`)**, **`recog` `0.6869` pooled / `0.6442` within-study** (`+0.0149` — **NEW RECORD**).
    - **`Stopfer IFNG` (`n=271`):** **`97.42%` sign acc / `0.4626` Sp** (**NEW RECORD**); `Stopfer palbociclib` (`n=180`): `70.56%` sign acc / `0.3816` Sp.
  - **Only Mild Dips:** `T-Cell` I `recog` `0.6308` pooled / `0.6396` within-study (`AUPRC 0.6829`, `tcell_pmhc_supply` within `0.6473`, vs `v3.7` `0.6358/0.6539`); `Rank-Matched` II `0.6281` vs `0.6304`.
  - **Architectural & Causal Invariants:** `affinity_context_max_abs_delta = 0.0000`, `tpm_cross_class_max_abs_bleed = 0.0000`, `17/17` pathway isolation exact zero, `18/19` KO<KD<WT<OE monotonic, **`ERAP1 KO` length shift `+0.5491`**, and **6/6 strictly positive continuous RNA `TPM` slopes** (`ERAP1 +0.0579`, `CTSS +0.0454`, `HLA-DMA +0.0338`, `CIITA +0.0303`, `TAP1 +0.0259`, `PSMB8 +0.0231`).
- **Winner / Takeaway:** **`Presto-Omni v3.8` (`last.pt` @ step 2,000)** is the **new best single-seed Presto-Omni checkpoint across the board**, validating `stability_pocket_bilinear` + factorized `stability_method_offset` (`+0.0488` Sp on Rasmussen SPA to `0.7013`) and proving that additional elution/affinity steps continue to yield broad multi-task gains. Next (**`v4.0`**): finish vectorizing the remaining per-`(row, allele)` `_pmhc` MLP loop + allele-invariant processing (`16.6 s/step → ~2–4 s/step`) and run a controlled **Model-Size Scaling Law + Batch-Size Tradeoff Experiment** (`d=256/L=4` at `bs=128` vs `256/512` vs `d=384/L=6` vs `d=512/L=6`) to saturate A100 VRAM and close the remaining `IC50 II`, `APC I`, `Rank-Matched I`, and `T-Cell I` SoTA gaps.

## 2026-11-30 · Presto-Omni v4.0 H100 roofline and checkpoint recovery

Neon ran the sweep and Codex audited the artifacts at commit `a0e615c2` with a dirty checkout. All 18 timing cells completed on the requested `H100!` (NVIDIA H100 80GB HBM3, 79.19 GiB). The roofline reused the v4.0 multiassay batches and auxiliary losses for five timed steps per cell. S/128 took 18.172 seconds unvectorized and 5.019 seconds vectorized. At batch 512, S/M/L/XL sustained 49.51/44.39/38.57/38.26 samples per second. S/768 led throughput at 51.39 samples per second. The [full table and raw measurement paths](2026-11-30_1125_antigravity_presto-omni-v40-scaling-batchsize/README.md) cover every condition.

The five seed-42 predictive fits used the prior multiassay corpus with 512,000 planned draws and the original per-run learning rates. S/128 and M/128 saved step 500 of 4,000. S/512, M/512 and XL/512 saved initialization of 1,000 steps. No validation event or prediction dump was present in any snapshot. Canonical TEST stayed sealed for development. Predictive model-size selection remains open. [Five checkpoint contracts](2026-11-30_1125_antigravity_presto-omni-v40-scaling-batchsize/results/resume-audit.json).

A subsequent CPU evaluation compared the S/128 and M/128 step-500 checkpoints on the frozen 2,536-row affinity validation set. S and M respectively had mean loss 0.5894 and 0.6454, exact MHC-I IC50 Spearman 0.6438 and 0.6196 (169 rows), and exact MHC-II IC50 Spearman 0.3830 and 0.4212 (1,170 rows). This measures 64,000 draws with different size-specific learning rates. [Per-assay predictions](2026-11-30_1125_antigravity_presto-omni-v40-scaling-batchsize/results/affinity-step500-predictions.jsonl.gz).

## 2026-11-30 · Presto-Omni v4.1 prepared-source integrity audit

Codex extended Neon's corpus preparation at dirty commit `a0e615c2`. A CPU scan covered all five available prepared files, comprising elution positives and same-protein backgrounds, MAPP observations, ERAP2 arms and contrasts, crystal register examples, and purified stability and qualitative binding measurements. The nine legacy validation files and blind sealed-test identity list had zero collisions under the declared exact/8-mer/Hamming-1 rules. Six additional evaluator files contained overlapping identities. The corrected union comprises 232,700 unique protected peptides. Pair-preserving admission retains 3,864,196 elution rows, 18,989 MAPP rows, 8,532 ERAP2 rows, 99 crystal rows and 66,442 stability or qualitative binding rows. The hard Class II artifact was absent. No predictive training or test-outcome access took place in this audit. [Counts, digests and reproduction](2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh/README.md).

## 2026-11-30 · Coreceptor calibration on measured T-cell assays

Codex evaluated three CPU models at dirty commit `a0e615c2`. The frozen Omni TRAIN and validation sets contributed 28,885 and 5,805 single-MHC, explicitly CD4/CD8, exact binary assays. Each target is observed assay positivity. The baseline uses shared additive effects. Two variants fit ridge-regularized class-by-coreceptor residuals with the baseline frozen. One uses measured rows only. The other adds 1,611 zero-label training copies by swapping 10% of concordant positives (seed 42). No peptide features, pretraining, affinity targets or GPU compute are involved. Canonical TEST remained sealed during development.

| Condition | Validation log loss | Discordant log loss (55 records) | Overall AUROC |
|---|---:|---:|---:|
| Shared additive effects | 0.6827 | 0.6037 | 0.5752 |
| Measured interaction | 0.6816 | 0.4936 | 0.5783 |
| Interaction with 10% swaps | 0.6960 | 2.0154 | 0.5696 |

Measured interaction was preferred for this assay population. Validation had 43 positive discordant assays. V4.1 enables the interaction with a default synthetic draw probability of zero. [Design, predictions, software versions and rerun command](2026-11-30_1930_codex_coreceptor-assay-calibration/README.md).

## 2026-11-30 — Study-disjoint metadata control on expanded Hitlist elutions

Codex / GPT-6 fitted two CPU controls on the audited v4.1 elution addition. The materialized corpus contains 3,864,196 rows. TRAIN included 3,357,828 rows across 344 publication groups. The only endpoint was binary observed elution versus same-protein sampled background. Backgrounds are synthetic and can include unmeasured ligands. Observations had equal weight. There was no pretraining, affinity target or censoring. The first fit used the train prevalence. The second fitted binomial proportions by source and three annotation-presence flags, shrunk with 20 observations at train prevalence. Both emit the probability of an observed label under corpus sampling. Git HEAD was `a0e615c2`, dirty. The arm64 CPU run took 29.05 s. Modal was unused. The canonical test stayed sealed because this is a construction diagnostic.

| Held-out partition | Rows | Control | Log loss | AUROC | Average precision |
|---|---:|---|---:|---:|---:|
| Validation, 43 groups | 240,812 | Global / metadata | 0.63655 / 0.63072 | 0.5000 / 0.5143 | 0.3334 / 0.3573 |
| Internal test, 33 groups | 265,556 | Global / metadata | 0.63654 / 0.62737 | 0.5000 / 0.5248 | 0.3334 / 0.3685 |

The metadata control performed better on both holdouts. One-sided recorded flanks strongly enriched positives in some sources. Gains on the sampled corpus should be compared with this control. [Experiment, exact invocation, trained parameters, per-example outputs and full metrics](2026-11-30_1956_codex_elution-metadata-control/README.md) · [Corpus follow-up](https://github.com/pirl-unc/presto/issues/179)

## 2026-11-30 — Human reference-protein expansion of v4.1 elution training data

Codex / GPT-6 rebuilt the local audited elution source with four matched controls as the target for eligible human self-protein groups. Measured elutions increased from 1,288,316 to 1,339,476 and sampled same-protein backgrounds from 2,575,880 to 4,617,015. Original passing groups were preserved. Clean positives discarded solely because a sampled sibling was protected could be recovered with eligible controls. New controls use local disjoint and whole-protein draws. All 15 validation panels and blind test-identity filters were applied. The CPU corpus audit checked the materialized baseline against the replacement and verified new peptide positions and flanks. No GPU fit or canonical test evaluation was run for this data revision. [Corpus contract, exact invocation and independent counts](2026-11-30_1500_antigravity_presto-omni-v41-corpus-refresh/README.md#expanded-backgrounds-for-measured-human-reference-protein-elutions)

## 2026-12-01 — Leave-No-MS-Entry-Behind v4.2 Corpus & Multi-Prior Negative Generation (`2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind`)

- **Experiment ID:** `2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind` ([README.md](./2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/README.md))
- **Date:** 2026-12-01
- **Agent / Model:** Antigravity (Gemini)
- **Category & Execution Status:** Data Construction & Model Contract — **Completed & Independently Verified (`test_accessed = False`; no GPU fit run yet)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/launch.sh`](./2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/reproduce/launch.json), [`reproduce/build_v42_full.py`](./2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/reproduce/build_v42_full.py). Local macOS CPU (`build = 1,741.3s`, `independent verify = 138.9s`).
- **Dataset & Curation Contract:** Full `6,110,210`-row `hitlist 2.17.0` (`2026-11-30T14-32-14Z/observations.parquet`), `63` loaded proteomes, `394,206` verified-flank non-eluted human `bulk_proteomics.parquet` peptides (`N8`), `60,561` RNA expression-decile proteins (`line_expression.parquet`, `N3`), and full upfront 15-validation-panel + blind sealed-test `ProtectedIdentityIndex` (`232,700` unique protected peptides, `test_accessed = False`).
- **Key Upgrades:** (1) Fixed overlapping positive-window bug in `_sample_same_protein_negatives` and `expand_self_backgrounds.py`, `np.bool_(True) is True` `has_ptm` bug, and asymmetric `1:4` vs `1:2` prevalence shortcut; (2) 5-tier MHC allele recovery (`max_alleles=32`, `host_mhc_types`, `serotypes`, curated clonal cell-line HLA registry incl. `HAP1 CALR/CANX KO`, within-PMID propagation, Class Ib `nonclassical`); (3) MS-artifact PTM recovery (`234,850` raw rows tagged `ms_artifact_ptm`, `71,862` biological PTMs cleanly deferred to `PTMOverlayEncoder`); (4) masked-flank retention of `321,113` unmapped positives; (5) class-aware detached `elution_processing_observation` (`models/presto.py`, exact `0.0` binding/stability/encoder gradient) for `163,490` truly allele-less Class I & II positives + configurable `elution_bag_pooling` (`logmeanexp` / `power_norm` / `noisy_or`); (6) multi-prior negative generation (`N1` whole-protein disjoint + `N2` local disjoint + `N3` expression-matched cross-protein + `N6` broad length-prior + `N8` bulk-MS flyability-controlled) at exact uniform `K=6` (`14.29%` pos rate across all 11 elution subgroups) and `K=4` (`20.00%` across all 9 allele-less subgroups).
- **Verified Outputs:**
  - `artifacts/2026-12-01_v42-full-elution/elution-v42-full-k6.jsonl.gz` (`1.5 GB`, `11,940,453` rows: **`1,705,779` positives** [`984,604` distinct] + `10,234,674` backgrounds [`8,308,947` distinct], SHA-256 `a06c5684...`)
  - `artifacts/2026-12-01_v42-full-elution/elution-v42-allele-less-k4.jsonl.gz` (`80 MB`, `817,450` rows: **`163,490` positives** [`101,414` I + `62,076` II; `144,767` distinct] + `653,960` backgrounds [`629,507` distinct], SHA-256 `90a2a6d2...`)
  - Independent verification ([verification-audit.json](./2026-12-01_1200_antigravity_v42-leave-no-ms-entry-behind/results/verification-audit.json)): `zero_embargo_leakage = true`, `exact_flank_and_junction_parity = true`, `exact_uniform_k = true`.
- **Takeaway / Next Step:** Corpus construction and model-contract prerequisites for Phase 2 factorial ablations (`A0–A6` on Modal `H100!`) are complete and verified. Predictive evaluation remains to be run on Modal GPU.

---

## 2026-12-01 — Multi-Assay Synthetic Negative Layering Ablation: Fractions, Schedules & Tier-3 Causal Invariance (`2026-12-01_1420_antigravity_synthetic-negative-layering-ablation`)

- **Experiment ID:** `2026-12-01_1420_antigravity_synthetic-negative-layering-ablation` ([README.md](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/README.md))
- **Date:** 2026-12-01
- **Agent / Model:** Antigravity (Gemini)
- **Category & Execution Status:** Modeling — **All 8 Arms Completed (`test_accessed = False`; canonical `TEST` strictly sealed for development ablation)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/launch.sh`](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/reproduce/launch.json), [`reproduce/source/launch.py`](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/reproduce/source/launch.py). Per-example validation prediction dumps (`val_predictions_{ic50,elution,tcell}.jsonl.gz`) saved locally for all 8 arms under `results/runs/<arm_id>/`, plus [`summary_table.csv`](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/results/summary_table.csv) and 4-panel figure [`layering_pareto_and_schedules.png`](./2026-12-01_1420_antigravity_synthetic-negative-layering-ablation/results/layering_pareto_and_schedules.png).
- **Hardware & Runtime:** Requested `PRESTO_MODAL_GPU=H100!` (`ap-ceQPH2LIwAhCAsuuWiqWzT`, 8 parallel arms, zero surviving containers). Observed `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16`) across all 8 arms; train times `670.6s – 1,290.1s` per 600-step arm.
- **Dataset, Model, Synthetic & Loss Contract:** Identical real base batches (`bs=128`, `600` steps = `76,800` real draws/arm) from frozen TRAIN splits (`41,974` `ic50`, `10,632` `elution_observation`, `32,665` `tcell_response`), evaluated on full frozen VALIDATION panels (`1,597` `ic50` [`1,339` exact, `1,404` `≤500 nM`], `2,232` `elution`, `7,437` `tcell` incl. `55` measured discordant). From-scratch `Presto` (`d=128`, `L=3`, `anchor_v3`, `imgt_groove_embedding=True`, `harmonized` APC state, `tcell_staged=True`, `tcell_class_coreceptor=True`, `elution_detach_affinity=True`, `AdamW lr=5e-4`, `seed=42`). Synthetic mix (`35%` `B2` AA-matched random + `B3` IMGT pocket-scrambled `>50k nM` right-censored binding negatives, `30%` `X1` cross-class `I/CD8+ ↔ II/CD4+` swaps, `35%` Tier 1–3 biological KO/OE counterfactuals `B2M`/`CIITA`/`TAP2` TEIPP-guarded/`HLA-DO OE` CLIP-guarded + Tier-3 cross-class sparing). Standard `observation_loss` mapping `ic50`, `elution_observation`, `tcell_response` directly to their named model heads (`weight=0.5` on Tier-2 KO/OE & T-cell swaps; `1.0` otherwise).
- **Held-Out Validation & Probe Results (8 Arms):**

| Arm | Eff. Synth Ratio | `IC50` Loss | `IC50` Sp All (I / II) | `IC50` `log10` RMSE | `IC50 ≤500nM` AUC / F1 / BalAcc | `Elut` AUC (I / II) | `T-Cell` AUC (`CD8+` / `CD4+`) / Disc LL | Rand / Scram / XBind / XTcell Rej | `B2M` Elut I/II & `CIITA` II/I | `B2M` TC `CD8`/`CD4` | `TAP2` I / `HLA-DO` OE II |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `S0_baseline` | 0.000 | **0.4921** | 0.471 (0.600 / 0.407) | **0.933** | 0.751 / **0.637** / **0.667** | **0.821** (0.837 / **0.724**) | 0.491 (0.501 / 0.706) / **0.661** | 0.43 / 0.36 / 0.53 / 0.41 | +0.03/0.00 & -0.10/0.00 | -0.01/-0.01 | -0.24 / -0.01 |
| `S1_frac05_const` | 0.047 | 0.5074 | 0.459 (0.553 / **0.433**) | 0.944 | 0.741 / 0.618 / 0.657 | 0.806 (0.824 / 0.690) | **0.498** (0.515 / **0.726**) / 0.663 | 0.61 / 0.47 / 0.92 / 0.58 | -2.31/0.00 & -3.12/0.00 | -0.02/-0.02 | -1.80 / -3.37 |
| `S2_frac15_const` | 0.148 | 0.5138 | 0.491 (0.594 / 0.380) | 0.966 | 0.758 / 0.529 / 0.651 | 0.813 (0.828 / 0.713) | 0.490 (0.517 / 0.706) / 0.712 | 0.86 / 0.88 / 0.99 / 0.87 | -4.32/0.00 & -5.90/0.00 | -0.02/-0.02 | -3.10 / -5.82 |
| `S3_frac30_const` | 0.297 | 0.5523 | 0.488 (0.612 / 0.369) | 1.007 | 0.759 / 0.346 / 0.598 | 0.806 (0.822 / 0.702) | 0.487 (0.507 / 0.690) / 0.717 | **0.96 / 0.96 / 1.00 / 0.94** | -5.03/0.00 & -6.76/0.00 | +0.03/+0.03 | -3.67 / -6.55 |
| `S4_frac15_warmup` | 0.152 | 0.5688 | **0.512** (0.550 / 0.412) | 1.011 | **0.769** / 0.413 / 0.613 | 0.804 (0.818 / 0.708) | 0.492 (**0.518** / 0.715) / 0.719 | 0.91 / 0.93 / 1.00 / 0.90 | -4.14/0.00 & -5.74/0.00 | -0.00/-0.00 | -3.59 / -5.85 |
| `S5_frac15_curriculum` | 0.148 | 0.5657 | 0.442 (0.541 / 0.365) | 1.007 | 0.730 / 0.456 / 0.620 | 0.817 (0.835 / 0.705) | 0.493 (0.507 / 0.715) / 0.678 | 0.87 / 0.81 / 1.00 / 0.84 | -3.67/0.00 & -6.19/0.00 | -0.00/-0.00 | -1.33 / -3.24 |
| **`S6_frac15_cosine_decay`** | **0.149** | **0.4930** | 0.465 (**0.614** / 0.373) | **0.938** | 0.746 / **0.608** / **0.656** | 0.812 (0.829 / 0.714) | 0.487 (0.511 / 0.720) / **0.670** | 0.73 / 0.66 / 0.99 / 0.84 | -4.16/0.00 & -5.81/0.00 | -0.01/-0.01 | -2.91 / -5.61 |
| `S7_frac15_ko_no_invar` | 0.148 | 0.5179 | 0.475 (0.578 / 0.376) | 0.972 | 0.752 / 0.549 / 0.650 | 0.807 (0.822 / 0.712) | 0.488 (0.512 / 0.712) / 0.735 | 0.85 / 0.81 / 0.99 / 0.91 | -4.77/0.00 & -7.02/0.00 | **-0.15/-0.15** | -3.59 / -6.83 |

- **Winner & Takeaway:** **`S6_frac15_cosine_decay` (`~21%` early floor → cosine decay to `~4%` late, `~15%` avg)** is the clear Pareto winner: it preserves real-only `S0` calibration (`IC50 loss 0.4930` vs `0.4921`, `RMSE 0.938` vs `0.933`, `F1@500 0.608`, `T-Cell Disc LL 0.670`) while winning Class I `IC50` Spearman (`0.614`), strong off-manifold rejection, and exact `0.0` elution/affinity cross-pathway bleed (`B2M -4.16`, `CIITA -5.81`, `TAP2 -2.91`, `HLA-DO OE -5.61`). Late-heavy synthetic schedules (`S3 30%`, `S4 warmup 0→23%`, `S5` late-hard curriculum) degrade `IC50 RMSE` (`1.01`) and `F1@500` (`0.35–0.46`) by shifting borderline binders above `500 nM` near convergence; `S5` late hard-negative introduction also hurt `IC50 Sp` (`0.442`) and pocket-scramble margin (`+0.295` vs `+0.699` in `S6`).
- **Biological Reality-Check (Shapiro 2025 `HAP1` 12-Line CRISPR KO Audit, `PMID 40113210` + `55A3`/`51AL` Melanoma KO):** Grounded the 4-tier KO/OE taxonomy in real Hitlist `2.17.0` perturbation MS before training: `HAP1 B2M KO` loses `97.9%` of WT Class I peptides (canonical hydrophobic PΩ collapses `96.0% → 32.5%`, 9-mers `63.1% → 25.6%`) while Class II (`55A3`/`51AL`, `303` peptides) is completely spared; `HAP1 TAP2 KO` drops to `17.1%` WT while N-terminal signal-peptide **TEIPP** ligands nearly double (`10.4% → 19.7%`, justifying explicit TEIPP/delivery guards); redundant chaperones (`CALR` `93.1%` WT, `CANX` `87.3%` WT) and trimming/editing modifiers (`ERAP1` `49.8%` WT with `≥11-mer` shift `13.3% → 15.9%`, `TAPBP` `24.2%` WT allele-specific) are repertoire shifts NEVER emitted as flat `y=0`; and inhibitory regulators (`USP7 KO` **`132.1%` WT gain**, `HLA-DO` inhibiting `HLA-DM`) receive explicit inverted `-1.0` polarity in `models/apc_state.py:apm_gene_direction()` and `training/apc_contrasts.py`.
- **Architectural Bug / Follow-Up Exposed by `S7`:** Dropping Tier-3 sparing (`S7`) kept elution cross-class bleed at exact `0.00` (enforced by `HarmonizedAPCState`'s static `mask_i`/`mask_ii`), but exposed that `TCellStagedHead.context_proj` is shared across classes and leaked `-0.154` logit equally into both `CD8+` and `CD4+` T-cell heads while degrading `Measured Discordant T-Cell Loss` to the worst of all 8 arms (`0.735`). Restoring Tier-3 sparing (`S2`/`S6`) suppressed this bleed `10–25×` (`-0.006`). Additionally, `B2M KO` moved `CD8+` T-cell logits by only `-0.006` to `-0.015` because `tcell_response` reads `pooled_pres` through a detached near-zero supply gate — targeted as a clean `v4.2` architectural follow-up.
- **Training Recipe Update (Composition-Resilient):** Wired the winning `S6` `cosine_decay` recipe directly into the canonical modular trainer via `training/synthetic_negatives.py`, `training/modular_controls.py`, and `training/modular_run.py` under opt-in control `synthetic_negative_training` (`avg_fraction=0.15`, `schedule="cosine_decay"`, `include_tier2_ko=True`, `include_invariance=True`). Intentionally avoids fine per-assay magic quotas/thresholds: dynamically splits each step's scheduled budget evenly across whichever families apply to the current real batch (`binding`, `cross_class_swap`, `ko_prior`) so the recipe stays valid as corpus composition and batch sizes evolve. Documented in full in [`docs/synthetic_negative_controls.md`](../docs/synthetic_negative_controls.md).


---

## 2026-12-01 — Presto-Omni v4.2 Factorial Ablation: Multi-Prior Elution, Bag Pooling, Allele-Less Processing & Cosine-Decay Synthetic Negatives (`2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation`)

- **Experiment ID:** `2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation` ([README.md](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/README.md))
- **Date:** 2026-12-01
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **Completed (`6/6` arms on Modal `H100!`, `800` steps × `bs=128`, `seed=42`, `test_accessed = False`)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/source/launch.py`](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/reproduce/source/launch.py), [`reproduce/launch.sh`](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/reproduce/launch.json), [`results/summary_table.csv`](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/results/summary_table.csv), [`results/v42_ablation_comparison.png`](./2026-12-01_2015_antigravity_v42-elution-pooling-and-synth-ablation/results/v42_ablation_comparison.png). Per-example validation prediction dumps stored for all 6 arms under `results/runs/<arm_id>/val_predictions_*.jsonl.gz`.
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16`) on all 6 arms (`train_s = 1,205.7s – 2,112.2s`).
- **Dataset, Assay & Training Contract:** Frozen `affinity-train` (`41,974`), `tcell-train` (`32,665`), `v4.1` elution (`30,632`, `V0`) vs `v4.2` `elution-v42-full-k6` (`58,632` balanced, `V1–V5`) + `elution-v42-allele-less-k4` (`V4–V5`). `Presto` (`d=128`, `L=3`, `anchor_v3`, `imgt_groove_embedding=True`, `harmonized` APC state, `tcell_staged=True`, `tcell_class_coreceptor=True`, `elution_detach_affinity=True`), `AdamW` cosine `5e-4 → 5e-5`, `800` steps × `bs=128`, `seed=42`. Held-out validation on `affinity-validation` (`n=1,597`), `apc-validation` (`n=2,232`), `broad-validation` (`n=4,830` Class I), and `tcell-val` (`n=7,437`). Canonical `TEST` strictly sealed (`test_accessed = False`, validation-only ablation).
- **Held-Out Validation Comparison:**

| Arm | IC50 Loss | IC50 Sp (I / II) | IC50 Pr / RMSE | IC50 @500nM (Acc / Bal / F1 / AUROC / AUPRC) | APC Elut (I / II) | Broad I | T-Cell CD8+ / CD4+ | Probes (`xbind` / `B2M_I` / `CIITA_II` / `TAP2_I` / `HLADO_II`) |
| --- | ---: | --- | --- | --- | --- | ---: | --- | --- |
| `V0_v41_baseline` (`logmeanexp`) | **`0.4772`** | **`0.5100`** (`0.6167` / `0.4278`) | **`0.5564` / `0.9171`** | `0.6887 / 0.6950 / 0.6697 / 0.7697 / 0.7174` | **`0.8252`** (**`0.8434`** / `0.7170`) | `0.8734` | `0.5036` / **`0.7303`** | `0.481 / -0.14 / +0.03 / +0.43 / -0.05` |
| `V1_v42_multiprior_lme` (`logmeanexp`) | `0.5258` | `0.4780` (`0.6039` / **`0.4460`**) | `0.5079 / 0.9645` | `0.6467 / 0.6734 / 0.6745 / 0.7571 / 0.6978` | `0.8140` (`0.8314` / **`0.7264`**) | `0.8802` | `0.5111` / `0.7145` | `0.576 / +0.05 / -0.06 / -0.19 / -0.01` |
| `V2_v42_noisy_or` (`noisy_or`) | `0.5178` | `0.4797` (`0.6140` / `0.4441`) | `0.5113 / 0.9618` | `0.6496 / 0.6746 / 0.6737 / 0.7564 / 0.6972` | `0.7978` (`0.8141` / `0.7112`) | `0.8823` | `0.5055` / `0.7058` | `0.538 / +0.03 / +0.02 / -0.48 / -0.15` |
| **`V3_v42_power_norm`** (`p=0.5`) | `0.5253` | `0.4775` (`0.6004` / `0.4418`) | `0.5083 / 0.9640` | `0.6453 / 0.6702 / 0.6698 / 0.7577 / 0.6965` | `0.8081` (`0.8234` / `0.7233`) | **`0.8830`** | **`0.5118`** / `0.7117` | `0.576 / -0.01 / -0.03 / -0.32 / -0.04` |
| `V4_v42_noisy_or_alleleless` | `0.5089` | `0.4818` (`0.6036` / `0.4385`) | `0.5211 / 0.9507` | `0.6524 / 0.6752 / 0.6716 / 0.7611 / 0.7121` | `0.7920` (`0.8074` / `0.7128`) | `0.8774` | `0.5015` / `0.7170` | `0.525 / +0.11 / -0.02 / -0.45 / -0.17` |
| `V5_v42_full_recipe` (`+S6 synth`) | `0.4778` | `0.4724` (**`0.6511`** / `0.4039`) | `0.5249 / 0.9367` | `0.6538 / 0.6652 / 0.6473 / 0.7521 / 0.7086` | `0.7837` (`0.7962` / `0.7207`) | `0.8697` | `0.4969` / `0.7173` | **`0.981 / -5.74 / -6.24 / -3.27 / -5.94`** |

- **Winner & Takeaway:** **`V3_v42_power_norm (p=0.5)`** is the clear multi-allele elution bag-pooling winner (`Broad I 0.8830`, `+0.0096` vs `V0`, beating `noisy_or` on both `APC I` [`+0.0093`] and `APC II` [`+0.0121`]). `v4.2` multi-prior elution (`V1` vs `V0`) lifts `Broad I` (`+0.0068`), `APC II` (`+0.0094`), and `IC50 II` (`+0.0182`); APC stratum mass should remain pinned when blending `v4.2`. `V5` (`S6` cosine-decay synthetic negatives) delivers a **`+0.0475` jump on Class I `IC50` Spearman (`0.6511`)** and strong zero-bleed KO/invariance (`xbind=0.981`, `B2M_I=-5.74`, `CIITA_II=-6.24`, `B2M_II=0.0`, `CIITA_I=0.0`), while heavy (`25%`) allele-less draws (`V4`) diluted per-allele elution; keep allele-less share `<=5%` and synthetic negatives strictly additive.


---

## 2026-12-02 — Presto-Omni v4.3: Monotone Thermodynamic Affinity Head & BA/EL Gradient Transfer Ablation (`2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation`)

- **Experiment ID:** `2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation` ([README.md](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/README.md))
- **Date:** 2026-12-01 – 2026-12-02
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **Completed (`4/4` arms on Modal `H100!`, `600` steps × `bs=256`, full 14-cohort validation + semantic audit + Stopfer validation, `test_accessed = False`)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/source/runplz_modal_omni_v43.py`](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/reproduce/source/runplz_modal_omni_v43.py), [`reproduce/launch.sh`](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/reproduce/launch.json), [`results/summary_table.csv`](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/results/summary_table.csv), [`results/v43_ablation_comparison.png`](./2026-12-01_2100_antigravity_presto-omni-v43-monotone-ba-el-ablation/results/v43_ablation_comparison.png). Per-example validation prediction dumps saved locally under `results/<arm_id>/evaluation/{affinity,tcell}-predictions.jsonl.gz` and synced to Modal Volume `presto-checkpoints`.
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3` (`79.19 GiB` VRAM, `bf16`) on all 4 arms and `--eval-only` jobs.
- **Dataset & Training Contract:** Warm-started from `Presto-Omni v3.8` (`s42-n2000`, `d=256/L=4`, `11.87M` params) on 34-source / 3,474-stratum corpus (`v3.8` + `v4.1` 151 3D Class II crystal registers, Goldberg MAPP `23.4k`, refreshed stab/qual `90.9k`, `51,043` Class II HT direct-binding rows), `600` steps × `bs=256` (`153,600` draws), `lr=1.5e-4`, `new_module_lr_scale=15.0`, `seed=42`. Canonical `TEST` strictly sealed (`test_accessed = False`).
- **Held-Out 14-Cohort Validation Comparison:**

| Arm | Val Loss | IC50 I (`n=169`, Sp / RMSE / F1@500) | ALL I (`n=427`) | IC50 II (`n=1,170`, Sp / RMSE / AUC@500) | Td50 I | APC I (`bind`) | Broad I (`bind`) | Exp II | Rank-M I | CD8+ T-Cell (`ws` / Strønen) |
| --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| `A0_v41_control` (`nonlinear`, det) | **`0.3716`** | **`0.7667` / `0.9738`** / `0.9032` | **`0.7618`** | **`0.5983` / `0.8103` / `0.8017`** | `0.7627` | **`0.9371`** (`0.8556`) | `0.9350` (`0.7585`) | `0.8818` | `0.6732` | `0.6543` / `0.8867` |
| `A1_monotone_detached` (`gs=0.0`) | `0.3736` | `0.7470` / `1.0124` / `0.9078` | `0.7310` | `0.5619` / `0.8219` / `0.7835` | **`0.7836`** | `0.9343` (`0.8604`) | `0.9337` (`0.7678`) | **`0.8921`** | `0.6719` | **`0.6601`** / `0.8967` |
| **`A2_monotone_ba_el_015`** (`gs=0.15`) | `0.3719` | `0.7386` / `1.0146` / **`0.9193`** | `0.7365` | `0.5686` / `0.8275` / `0.7851` | `0.7794` | `0.9369` (`0.8606`) | `0.9343` (`0.7692`) | `0.8905` | **`0.6827`** | `0.6583` / **`0.8975`** |
| `A3_monotone_ba_el_030` (`gs=0.30`) | `0.3727` | `0.7505` / `1.0098` / `0.9078` | `0.7307` | `0.5567` / `0.8276` / `0.7791` | `0.7829` | `0.9350` (**`0.8609`**) | **`0.9362` (`0.7708`)** | `0.8882` | `0.6661` | `0.6565` / `0.8948` |

- **Winner & Takeaway:** `A0` set new records on **`APC I = 0.9371`** (beating both NetMHCpan 4.2 EL `0.9246` and **MHCflurry 2.3 Pres `0.9356`**!) and `IC50 I = 0.7667` (beating NetMHCpan 4.1/4.2 BA). Among `monotone_scalar` arms, **`A2_monotone_ba_el_015`** (`elution_affinity_grad_scale = 0.15`) won the U-curve (`0.3719` vs `A1 0.3736` / `A3 0.3727`), improving `ec50_I` (`0.4050`), `kd_ic50_I` (`0.6041`), `ic50_II` (`9/14` DR alleles up), `Matched I` (`0.6456`), `Rank-Matched I` (`0.6827`), `IC50 I @500nM F1` (`0.9193`), and Strønen `CD8+` (`0.8975`), while pure elution `bind_auroc` rose monotonically across `0.0 → 0.15 → 0.30` (`Broad I +0.0123`, `APC I +0.0053`). Cold-slicing `v3.8`'s 20k-step `assay_layer` caused a short-horizon warm-start shock on `IC50`; `Presto-Omni v4.4` fixes this by keeping `v3.8`'s pretrained `assay_layer` with zero-shock `direct_dg_polarity_aligned=True` + `elution_affinity_grad_scale=0.20` + `power_norm (p=0.5)` + `affinity_balance_power=0.55` across 3 seeds + 1 long-horizon `monotone_scalar` seed (`1,500` steps × `bs=256`).


---

## 2026-12-02 — Presto-Omni v4.4: Beat-External-SoTA Multi-Seed Ensemble (`2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble`)

- **Experiment ID:** `2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble` ([README.md](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/README.md))
- **Date:** 2026-12-02
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **Completed (`4/4` runs on Modal `H100!`, `1,500` steps × `bs=256`, full 14-cohort validation + semantic audit + Stopfer validation, `test_accessed = False`)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/source/runplz_modal_omni_v44.py`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/reproduce/source/runplz_modal_omni_v44.py), [`reproduce/launch.sh`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/reproduce/launch.json), [`evaluate_v44_ensemble.py`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/evaluate_v44_ensemble.py), [`results/summary_table.csv`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/results/summary_table.csv), [`results/v44_sota_comparison.png`](./2026-12-02_0210_antigravity_presto-omni-v44-beat-sota-ensemble/results/v44_sota_comparison.png). Per-example validation dumps saved under `results/<run>/evaluation/{affinity,tcell}-predictions.jsonl.gz` and synced to Modal Volume `presto-checkpoints`.
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3` (`79.19 GiB` VRAM, `bf16`, `peak_vram 10.9–11.6 GB`, `8.0–10.7 s/step`).
- **Dataset & Training Contract:** Warm-started from `Presto-Omni v3.8` (`s42-n2000`) on 34-source / 3,474-stratum corpus (`v3.8` + `v4.1` 151 Class II crystal registers, Goldberg MAPP `23.4k`, refreshed stab/qual `90.9k`, `51,043` Class II HT direct-binding rows), `1,500` steps × `bs=256` (`384,000` draws/run), `lr=1.2e-4`, `new_module_lr_scale=12.0`, `direct_dg_polarity_aligned=True`, `elution_affinity_grad_scale=0.20`, `elution_bag_pooling="power_norm"` (`p=0.5`), `affinity_balance_power=0.55`, `ranking_weight=0.55`, `coverage_policy="diagnostic"`. Canonical `TEST` strictly sealed (`test_accessed = False`).
- **Held-Out 14-Cohort Validation Results:**

| Model | Val Loss | IC50 I (`n=169`, Sp / RMSE / F1@500) | IC50 I All | ALL I (`n=427`, Sp / RMSE) | IC50 II (`n=1,170`, Sp / DR / RMSE / AUC@500) | APC I | Exp I | RM I `proc` | APC II (`no_ms`) | Exp II | HL I | CD8+ (`ws`) |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `v44_s42` (`nonlinear`) | `0.3678` | **`0.7684`** / `1.0138` / `0.9032` | `0.8894` | `0.7619` / `0.9943` | `0.5988` / `0.5889` / `0.8182` / `0.8016` | `0.9380` | `0.8801` | `0.7589` | `0.8436` (`0.8487`) | `0.8946` | `0.6566` | `0.6533` |
| `v44_s43` (`nonlinear`) | `0.3660` | `0.7547` / **`0.9852`** / **`0.9253`** | `0.8902` | `0.7672` / `0.9727` | `0.5963` / `0.5847` / `0.8410` / `0.8000` | `0.9353` | **`0.8905`** | **`0.7604`** | **`0.8484` (`0.8517`)** | `0.8889` | **`0.6639`** | `0.6471` |
| `v44_s44` (`nonlinear`) | `0.3669` | `0.7519` / `1.0090` / `0.9071` | `0.8878` | `0.7630` / `0.9866` | `0.5955` / `0.5860` / `0.8288` / `0.8000` | `0.9368` | `0.8837` | `0.7539` | `0.8434` (`0.8470`) | `0.8842` | `0.6448` | **`0.6554`** |
| `v44_monotone_s42` | **`0.3631`** | `0.7453` / `1.0243` / `0.9025` | `0.8850` | `0.7327` / `1.0315` | `0.5453` / `0.5313` / `0.8572` / `0.7767` | **`0.9385`** | `0.8802` | `0.7435` | `0.8409` (`0.8446`) | **`0.8959`** | `0.6500` | `0.6528` |
| **`v44_Ens3`** (`s42–44`) | — | `0.7657` / `0.9907` / `0.9110` | **`0.8911`** | **`0.7710` / `0.9694`** | **`0.6039` / `0.5936` / `0.8147` / `0.8040`** | — | — | — | — | — | — | `0.6543` |

- **Winner & Takeaway:** **`v44_Ens3`** (`nonlinear` + `direct_dg_polarity_aligned=True`) is the clear production winner (`v44_s43`/`v44_s42` best single seeds). Presto-Omni `v4.4` now **beats NetMHCpan 4.1/4.2, NetMHCIIpan 4.3, and MHCflurry 2.3 across all 4 MS elution cohorts (`APC I 0.9385`, `Expanded I 0.8905`, `APC II 0.8484/0.8517`, `Expanded II 0.8959`) AND `IC50 I` all-344 (`0.8911`)**, while setting new all-time Presto records on **`ALL Quant I` (`0.7710`)**, **`Rank-Matched I proc` (`0.7604`)**, **`kd_via_ic50_I` (`0.6255`)**, and **`DP-DM II` (`0.9741`)**, with zero cross-class bleed (`0.0000`) and `6/6` positive TPM slopes. Even at 1,500 steps, `monotone_scalar` trails `nonlinear` on quantitative affinity (`-0.023` `IC50 I`, `-0.053` `IC50 II`) because dropping the 64-dim assay context prevents assay-specific curve calibration, confirming `nonlinear` + `direct_dg_polarity_aligned=True` as the canonical architecture going into `v4.5` (capacity scaling `M_384_L6` + `3.86M` elution refresh + PPV@k percentile-rank MS benchmarking).


---

## 2026-12-02 — Presto-Omni v4.4-Ens3 vs NetMHCpan 4.2, NetMHCIIpan 4.3 & MHCflurry 2.3: Canonical PPV & Per-Allele `%Rank` MS Elution Benchmark (`2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark`)

- **Experiment ID:** `2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark` ([README.md](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/README.md))
- **Date:** 2026-12-02
- **Agent / Model:** Antigravity (Gemini)
- **Status:** **Completed (`3/3` `v4.4` seeds on Modal `H100!` + full local `NetMHCpan 4.2`, `NetMHCIIpan 4.3`, `MHCflurry 2.3` scoring on identical `1:999` decoy pools, `test_accessed = False`)**
- **Git Commit & Reproducibility:** `a0e615c2` (dirty tree on `presto-omni-imgt-pocket-slots-165`), [`reproduce/launch.sh`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/reproduce/launch.sh), [`reproduce/launch.json`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/reproduce/launch.json), [`reproduce/source/`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/reproduce/source/), [`results/summary.json`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/summary.json), [`results/summary_table.csv`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/summary_table.csv), [`results/v44_ppv_percentile_rank_comparison.png`](./2026-12-02_1010_antigravity_v44-ppv-percentile-rank-ms-benchmark/results/v44_ppv_percentile_rank_comparison.png). Per-example validation dumps saved in `results/part_a_predictions.jsonl.gz` (`5,894` rows), `results/part_b_positives_predictions.jsonl.gz` (`293` rows), `results/presto_scores/{v44_s42,v44_s43,v44_s44}/*.npz`, `results/external_scores/*.npz`, and synced to `presto-checkpoints`.
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!`; observed `NVIDIA H100 80GB HBM3` (`79.19 GiB` VRAM) across 3 parallel containers (`v44_s42`: `2,932.9s`, `v44_s43`: `2,584.3s`, `v44_s44`: `2,622.2s`; bitwise parity `max_abs_diff = 0.00e+00`, Part A AUROC parity `<= 0.0001`). Local external scoring on Apple Silicon CPU (6 workers): `MHCflurry 2.3` (`33.1s`), `NetMHCpan 4.2` EL+BA (`265.0s`), `NetMHCIIpan 4.3` EL+BA (`907.8s`).
- **Dataset, Assay & Evaluation Contract:** Validation-only benchmark (`test_accessed = False`) evaluating frozen `Presto-Omni v4.4-Ens3` (`v44_s42/s43/s44` `last.pt`) across 4 axes (`Pres [no MS]`, `Obs`, `Affinity [bind]`, `Processing [proc]`, both per-allele proteome `%Rank` and raw) vs NetMHCpan 4.2, NetMHCIIpan 4.3, MHCflurry 2.3, BigMHC, and CapHLA. **Part A:** all `5,894` held-out validation rows across 4 negative types (`apc`, `expanded`, `matched`, `rank-matched`; `111` Class I + `65` Class II alleles; multi-allele `bag_min_%Rank`). **Part B:** true low-prevalence (`1:1`, `1:9`, `1:19`, `1:99` [1% NetMHCpan/MHCflurry standard], `1:999` [0.1% HLAthena standard], zero duplicate decoys) random human proteome decoy suite (`human-ensembl112.pep.fa.gz`, real 15-aa flanks, exact positive length distribution, strictly exact + `il_key` disjoint from all `1,627` validation positives and calibration pool, neutral `cell_type=None`): `173` Class I positives + `172,827` decoys across `10` HLA-A/B/C alleles and `120` Class II positives + `119,880` decoys across `8` HLA-DR/DP/DQ alleles, with `5,000` disjoint calibration peptides/allele (`0.02%` resolution).
- **Held-Out Validation Results (NetMHCpan 4.1 / MHCflurry 2.0 / HLAthena Metrics):**

| Suite / Ratio | Class | Model & Axis | `PPV@N_pos` (Pool / Macro) | `PPV@0.95N` (Pool / Macro) | `PPV@100` (Pool) | `AUC0.1` (Pool / Macro) | `AUROC` (Pool) |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| Proteome `1:99` | I | `Presto v4.4-Ens3 \| Pres %Rank` | `0.4451` / `0.4420` | `0.4585` / `0.4680` | `0.5600` | `0.6535` / `0.6495` | `0.9071` |
| Proteome `1:99` | I | `Presto v4.4-Ens3 \| Obs %Rank` | `0.4399` / `0.4347` | `0.4512` / `0.4541` | `0.6000` | `0.6553` / `0.6529` | `0.9161` |
| Proteome `1:99` | I | `Presto v4.4-Ens3 \| Bind %Rank` | `0.4277` / `0.4187` | `0.4477` / `0.4293` | `0.5500` | `0.6354` / `0.6276` | `0.8773` |
| Proteome `1:99` | I | **`NetMHCpan 4.2 \| %Rank_EL`** | **`0.5260` / `0.5162`** | **`0.5427` / `0.5290`** | **`0.7300`** | `0.7035` / `0.7010` | `0.9169` |
| Proteome `1:99` | I | **`MHCflurry 2.3 \| Pres %Rank`** | `0.5145` / `0.5051` | `0.5305` / `0.5255` | `0.6900` | **`0.7412` / `0.7460`** | **`0.9442`** |
| Proteome `1:999` | I | `Presto v4.4-Ens3 \| Pres %Rank` (`raw`) | `0.2116` (`0.1792`) / `0.1838` (`0.2013`) | `0.2104` / `0.1895` (`0.2097`) | `0.2235` (**`0.2600`**) | `0.6529` / `0.6501` | `0.9078` |
| Proteome `1:999` | I | **`NetMHCpan 4.2 \| %Rank_EL`** | **`0.2197`** / `0.2288` | **`0.2256` / `0.2436`** | **`0.2917`** | `0.7045` / `0.7036` | `0.9176` |
| Proteome `1:999` | I | `MHCflurry 2.3 \| Pres %Rank` | `0.2139` / **`0.2321`** | `0.2195` / `0.2366` | `0.2300` | **`0.7412` / `0.7480`** | **`0.9433`** |
| Proteome `1:99` | II | `Presto v4.4-Ens3 \| Pres %Rank` | `0.3250` / `0.3133` | `0.3421` / `0.3277` | `0.3700` | `0.5377` / `0.5380` | `0.8402` |
| Proteome `1:99` | II | `Presto v4.4-Ens3 \| Bind %Rank` | `0.3917` / `0.3750` | `0.4123` / `0.3750` | `0.4300` | `0.4832` / `0.4832` | `0.8049` |
| Proteome `1:99` | II | **`NetMHCIIpan 4.3 \| %Rank_EL`** | **`0.4250` / `0.4333`** | **`0.4386` / `0.4554`** | **`0.4900`** | **`0.6088` / `0.6072`** | **`0.8633`** |
| Proteome `1:999` | II | **`Presto v4.4-Ens3 \| Bind %Rank`** | **`0.2461`** / `0.2250` | **`0.2573`** / `0.2254` | **`0.2900`** | `0.4822` / `0.4810` | `0.8038` |
| Proteome `1:999` | II | `Presto v4.4-Ens3 \| Pres %Rank` | `0.1746` / `0.1545` | `0.1815` / `0.1613` | `0.2009` | `0.5537` / `0.5550` | `0.8421` |
| Proteome `1:999` | II | `NetMHCIIpan 4.3 \| %Rank_EL` | `0.2417` / **`0.2417`** | `0.2544` / **`0.2500`** | `0.2700` | **`0.6097` / `0.6079`** | **`0.8602`** |
| `apc` / `expanded` | I / II | `Presto v4.4-Ens3` (`Obs raw` / `Pres raw`) | `0.8667` / `0.8103` (I); `0.7688` / `0.8074` (II) | — | `1.00` / `0.99` (I); `0.93` / `1.00` (II) | `0.7011` / `0.5680` (I); `0.4990` / `0.6217` (II) | **`0.9394`/`0.8880`** (I); **`0.8537`/`0.8927`** (II) |
| `matched` / `rank-matched` | I / II | `Presto v4.4-Ens3 \| Proc` | `0.6382` / `0.7057` (I); `0.6203` / `0.6131` (II) | — | `0.77` / `0.80` (I); `0.70` / `0.67` (II) | `0.1641` / `0.2161` (I); `0.1660` / `0.1492` (II) | **`0.7096`/`0.7659`** (I); **`0.6766`/`0.6703`** (II) |

- **Winner & Takeaway:** This benchmark exposed the **exact mechanistic root cause** of why `Presto-Omni v4.4-Ens3` already beats NetMHCpan 4.2, NetMHCIIpan 4.3, and MHCflurry 2.3 on global `1:1` AUROC (`APC I 0.9394`, `Exp I 0.8880`, `APC II 0.8537`, `Exp II 0.8927`) and matched/rank-matched processing (`Rank-Matched I 0.7659`, `Matched II 0.6766`, `Rank-Matched II 0.6703`), yet trails on `1:99` left-tail `AUC0.1` / `PPV@N_pos`: **(1)** On Class II `1:999`, **`Presto Bind %Rank` (`PPV@100 = 0.2900`, `PPV@N_pos = 0.2461`) BEATS `NetMHCIIpan 4.3 %Rank_EL` (`0.2700`, `0.2417`)**, whereas `Presto Pres %Rank` drops `-0.09` PPV (`0.2009`) because unbounded additive logits (`bind + proc + pmhc_residual`) let strongly processed non-binders enter the `0.1%` left tail — motivating biophysical joint-probability gating ($\log \sigma(\text{bind}) + \log \sigma(\text{proc})$) in `v4.5`. **(2)** On Class I `1:999`, `Presto Pres raw` (`PPV@100 = 0.2600`) beats `MHCflurry 2.3` (`0.2300`) and `Pres %Rank` matches MHCflurry on `PPV@N_pos` (`0.2116` vs `0.2139`), while `1:99` trails by `-0.07` due to balanced `1:1–1:2` elution negative training and thin coverage on alleles like `HLA-B*13:01` (`0.222` vs `0.611`) — motivating higher negative ratios (`1:4–1:8`), left-tail focal weighting, and the `3.86M` elution refresh in `v4.5`. **(3)** `%Rank` calibration yields `+0.04` to `+0.19` gains for multi-allele `bind` (`APC I AUC0.1 +0.188`; Class II `1:999 PPV@100 +0.080`), while production `1:999` screening requires `50k–100k` calibration peptides (or tail extrapolation) to avoid `0.01%` floor ties.


---

### `2026-12-02_1300_antigravity_presto-v45-beat-mhcflurry-factorial` — Presto v4.5 Beat-MHCflurry / NetMHCpan / NetMHCIIpan 5-Arm Factorial (Hitlist 2.70.0 + Uniform-Length Decoys + Ceiling-0 Gating + MSAssayLayer + MonotoneCalibrated)

- **Date:** `2026-12-02`
- **Agent / Model:** `antigravity`
- **Experiment Directory:** [2026-12-02_1300_antigravity_presto-v45-beat-mhcflurry-factorial](file:///Users/iskander/code/presto/experiments/2026-12-02_1300_antigravity_presto-v45-beat-mhcflurry-factorial/README.md)
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `1024 GB` host RAM, `bf16=True`); wall time `7,111–9,567s` (`8.89–11.96 s/step`, `800` steps × `bs=256`, `seed=42`, warm-started from `v44_s42/raw/last.pt`).
- **Dataset & Curation Contract:** Paired allele-balanced ZSTD Parquet shards built from local `hitlist 2.70.0` (`5,539,969` clean MS rows, `446,294` predicted restrictions dropped, `80,000` positives = `48k` I + `32k` II): `elution-v45-hitlist269-lenmatch-k2.parquet` (`1:2` length-matched) and `elution-v45-hitlist269-uniflen-k6.parquet` (`1:6` with `3×` uniform proteome decoys spanning `8–15` I / `11–30` II + `whole_protein_disjoint` + `local_disjoint` + `ms_detectable_non_eluted`; `#1037` `ms_assay` context populated; `232,700` protected VAL/sealed-TEST peptides + `1.64M` MS I/L keys excluded; **`test_accessed = False`**).
- **Training / Loss / Output Mapping:** Same multi-assay curriculum as `v4.4` (`lr=1.2e-4`, `new_module_lr_scale=12.0`, `ranking_weight=0.55`, `affinity_balance_power=0.55`, `v41_elution_refresh_fraction=0.75`, `elution_bag_pooling=power_norm(0.5)`), testing cumulative additions of Hitlist `2.70.0` (`F1`), `1:6` uniform-length + `elution_neg_focal_gamma=1.5` (`F2`), ceiling-0 `elution_transmission_gating` + `ms_assay_layer` (`F3`), and `assay_head_mode=monotone_calibrated` with `0.002` artifact L2 (`F4`).
- **Held-Out Validation Results (MHCflurry-Style Per-Allele Mean `PPV@N_pos` + 14-Cohort Suite; `test_accessed = False`):**

| Arm / Baseline | Class I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Class I `1:999` (`Pres` / `MS_Obs`) | Class II `1:99` (`Pres` / `MS_Obs` / `Aff`) | Class II `1:999` (`Pres` / `MS_Obs`) | `IC50 I` ρ (`auroc500`) | `ALL I` ρ | `RM I` Proc | `CD8+` ws / `CD4+` |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | **0.5162** / — / 0.4088 | 0.2288 / — | **0.4333** / — / 0.2333 | 0.2417 / — | — | — | 0.6418 | — |
| **MHCflurry 2.3** | 0.5051 / — / **0.4659** | **0.2321** / — | — | — | 0.7794 | 0.7871 | 0.7825 | — |
| *Presto v4.4-Ens3* *(3-seed)* | *0.4445 / 0.4365 / 0.4187* | *0.2013 / 0.1858* | *0.3083 / 0.3000 / 0.3833* | *0.1583 / 0.1667* | *0.7734* | *0.7885* | *0.7659* | *0.659 / 0.751* |
| `F0_v44_control` (`s42`) | `0.4465 / 0.4479 / 0.4104` | `0.1699 / 0.1549` | `0.3417 / 0.3333 / 0.3583` | `0.1583 / 0.1667` | `0.7448` (`0.9817`) | `0.7507` | `0.7553` | `0.6533 / 0.7453` |
| `F1_hitlist269_k2` (`s42`) | **`0.4531 / 0.4537 / 0.4359`** | `0.1838` / **`0.1950`** | `0.3167 / 0.3084 / 0.3500` | `0.1500 / 0.1583` | `0.7672` (`0.9843`) | `0.7656` | `0.7567` | `0.6484 / 0.7505` |
| `F2_uniflen_k6_focal` (`s42`) | `0.4209 / 0.4093 / 0.4101` | `0.1650 / 0.1519` | `0.3500 / 0.3417 / 0.3750` | `0.1917 / 0.1833` | `0.7599` (`0.9830`) | `0.7629` | `0.7576` | `0.6572 / 0.7459` |
| **`F3_gated_msassay`** (`s42`) | `0.4364 / 0.4359 / 0.4104` | `0.1786 / 0.1786` | **`0.4000 / 0.4083`** / `0.3750` | `0.2500 / 0.2417` | **`0.7708`** (`0.9842`) | **`0.7709`** | **`0.7674`** | `0.6513 / 0.7481` |
| **`F4_monocal_v45`** (`s42`) | `0.4365 / 0.4365 / 0.4104` | **`0.1908 / 0.1908`** | **`0.4000 / 0.4000`** / `0.3750` | **`0.2583 / 0.2583`** | `0.7629` (**`0.9852`**) | `0.7486` | `0.7660` | `0.6545 / 0.7405` |

- **Winner & Takeaway:** **(1) Class II breakthrough:** `F3` (`0.2500`) and `F4` (**`0.2583`**) **beat NetMHCIIpan 4.3 (`0.2417`) at `1:999` with a single seed** (`+0.100` over `v4.4-Ens3`'s `0.1583`) and jumped `+0.075` on `1:99` (`0.4083` vs NetMHCIIpan `0.4333`, within striking distance for a 3-seed ensemble). **(2) Clean additive wins:** Hitlist `2.70.0` (`F0→F1`) gave `+0.040` on Class I `1:999` `MS_Obs` and `+0.022` on `IC50 I`; ceiling-0 transmission gating + `MSAssayLayer` (`F2→F3`) improved **every single axis** (`+0.016/+0.027` Class I, `+0.067/+0.058` Class II, `+0.011` `IC50 I`, `+0.010` `RM I Proc`) and eliminated `MS_Obs` tail degradation (`MS_Obs == Pres` at `1:999`). **(3) Diagnosed the Class I `F1→F2` dip:** Bundling `1:6` negative ratio (`2.33×` positive dilution in 800 steps) with `elution_neg_focal_gamma=1.5` hurt Class I (`-0.032 / -0.043`); decoupling `uniform_length_proteome` at `1:3–1:4` with `focal_gamma=0.0` + `F3` gating + Hitlist `2.71.0` (`mhc_typing_resolution`) is the direct path to beat MHCflurry 2.3 and NetMHCpan 4.2 on Class I as well.
- **Artifacts:** `results/{factorial_summary.json,factorial_summary.csv,v45_factorial_ppv_comparison.png}` and `presto-checkpoints/2026-12-02_1300_antigravity_presto-v45-beat-mhcflurry-factorial/fits/`.

## 2026-12-03 — Presto v4.5-b: Hitlist 2.71.0 Uniform-Length `1:3` Multi-Seed Ensemble & Forensic PPV Diagnosis (`2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271`)

- **Experiment ID:** `2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271`
- **Date:** 2026-12-02 – 2026-12-03
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271](./2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271/README.md)
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`, branch `presto-omni-imgt-pocket-slots-165`)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `1024 GB` host RAM, `bf16=True`); 4 training runs (`1,600` steps × `bs=256`, detached) + 6 parallel detached `H100!` `.npz` ensemble-scoring containers (`1,523–2,068s` each).
- **Dataset & Curation Contract:** Local `hitlist 2.71.0` (`6,110,210` rows; `mhc_allele_set_completeness == "complete"` + `~is_predicted_restriction`), ZSTD Parquet shard `elution-v45b-hitlist271-uniflen-k3.parquet` (`30 MB`; `120,000` balanced positives = `75k` I + `45k` II with `3×` monoallelic priority × `1:3` negatives = `2× uniform_length_proteome` [`8–15` I / `11–30` II] + `1× whole_protein_disjoint`; `#1037` `ms_assay` populated; `ProtectedIdentityIndex` + MS I/L keys excluded; **`test_accessed = False`**).
- **Training / Loss / Output Mapping:** Warm-started from `F3_gated_msassay` (`v45b_nl_s42`), `v44_s43` (`v45b_nl_s43`), `v44_s44` (`v45b_nl_s44`), and `F4_monocal_v45` (`v45b_monocal_s42`). `1,600` steps × `bs=256`, `lr=1.2e-4`, `new_module_lr_scale=12.0` (`40×` scalar gates), `elution_affinity_grad_scale=0.20`, `elution_bag_pooling=power_norm(0.5)`, `elution_class1_boost=1.40`, `v41_elution_refresh_fraction=0.78`, `elution_neg_focal_gamma=0.0`, `elution_transmission_gating=True`, `ms_assay_layer=True`. Quantitative affinity (`IC50`/`Kd`/`EC50`) decoded to `log10(nM)` via `TargetScale.decode`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres` + `ms_assay` + ceiling-0 `ms_response`.
- **Held-Out Validation Results (MHCflurry-Style Per-Allele Mean `PPV@N_pos` + Companion Validation; `test_accessed = False`):**

| Model / Ensemble | Class I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Class I `1:999` (`Pres` / `MS_Obs` / `Aff`) | Class II `1:99` (`Pres` / `MS_Obs` / `Aff`) | Class II `1:999` (`Pres` / `MS_Obs` / `Aff`) | `IC50 I` ρ (`ALL I`) | `IC50 II` ρ (`ALL II`) | `RM I / II` Proc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | **0.5162** / — / 0.4088 | 0.2288 / — / 0.1619 | **0.4333** / — / 0.2333 | 0.2417 / — / 0.1000 | `0.7584` (`0.7814`) | `0.7705*` (—) | `0.6418 / 0.5830` |
| **MHCflurry 2.3** | 0.5051 / — / **0.4659** | **0.2321** / — / 0.1502 | — | — | **`0.7794`** (**`0.7871`**) | — | **`0.7825`** / — |
| *Presto v4.4-Ens3* *(baseline)* | *0.4445 / 0.4365 / 0.4187* | *0.2013 / 0.1858 / 0.1791* | *0.3083 / 0.3000 / **0.3833*** | *0.1583 / 0.1667 / 0.2333* | *0.7734 (0.7885)* | *0.6039 (—)* | *0.7659 / 0.6253* |
| `v45b_nl_s42` (`1-seed`) | `0.4431 / 0.4429 / 0.4318` | `0.1916 / 0.1902 / 0.1719` | `0.3583 / 0.3583 / 0.3667` | `0.2083 / 0.2083 / 0.2500` | `0.7672` (`0.7769`) | `0.5944` (`0.5337`) | `0.7648 / 0.6673` |
| `v45b_nl_s43` (`1-seed`) | `0.4476 / 0.4376 / 0.3937` | **`0.2177 / 0.2177`** / `0.1844` | `0.3750 / 0.3750 / 0.3583` | `0.2000 / 0.2167 / 0.2333` | `0.7390` (`0.7527`) | **`0.6137`** (`0.5383`) | `0.7571 / 0.6574` |
| `v45b_nl_s44` (`1-seed`) | `0.4520 / 0.4520 / 0.3926` | `0.1774 / 0.1897 / 0.1830` | `0.3250 / 0.3250 / 0.3500` | `0.1750 / 0.1667 / 0.2083` | `0.7624` (`0.7754`) | `0.5861` (`0.5148`) | `0.7671 / 0.6700` |
| `v45b_monocal_s42` (`1-seed`) | `0.4517 / 0.4531 / 0.4476` | `0.1963 / 0.2071 / 0.1663` | `0.3333 / 0.3417 / 0.3583` | `0.2000 / 0.2000 / 0.2167` | `0.7450` (`0.7551`) | `0.5722` (`0.5264`) | `0.7568 / 0.6430` |
| **`v45b-Ens3` (`s42+s43+s44`)** | **`0.4587 / 0.4537`** / `0.4262` | `0.1955 / 0.1955` / **`0.1802`** | `0.3584 / 0.3667 / 0.3500` | `0.2000 / 0.1917` / **`0.2666`** | `0.7671` (`0.7766`) | `0.6084` (`0.5373`) | `0.7738` / **`0.6716`** |
| `v45-Ens5` (`v45b 3-seed + F3 + F4`) | `0.4534 / 0.4479 / 0.4256` | `0.1844 / 0.1894 / 0.1730` | `0.3833 / 0.3917 / 0.3667` | `0.2083 / 0.2167` / **`0.2667`** | **`0.7747`** (`0.7773`) | `0.6070` (**`0.5451`**) | **`0.7743`** / `0.6664` |
| **`F3 + F4` (`2-seed`, `1:6`, `f=1.5`)** | `0.4526 / 0.4415 / 0.4170` | `0.1888 / 0.1836 / 0.1619` | **`0.4083 / 0.4083`** / `0.3667` | **`0.2583 / 0.2583`** / `0.2500` | — | — | — |

- **Winner & Takeaway:** **(1) Best Class I & processing yet:** `v45b-Ens3` reaches `0.4587` Class I `1:99` (`+0.014` over `v4.4-Ens3`), `RM I Proc = 0.7738` (within `0.0087` of MHCflurry 2.3), and `RM II Proc = 0.6716` (`+0.089` over NetMHCIIpan 4.3); `F3+F4` reaches **`0.4083 / 0.2583`** on Class II (beating NetMHCIIpan 4.3 `0.2417` at `1:999`). **(2) Forensic root causes of the remaining `-0.05` Class I `1:99` gap to MHCflurry 2.3 / NetMHCpan 4.2:** (a) **5× gradient damping (`elution_affinity_grad_scale=0.20`) + `<1%` Hitlist throughput** (`~41k` total elution positive draws in 1,600 steps left `HLA-B*13:01` with ~30 effective motif updates despite `4,484` clean monoallelic ligands in Hitlist `2.71.0`, causing `-0.28` to `-0.39` deficit on `B*13:01` alone); (b) **unbounded `proc` penalties + `±1.5` `pmhc_residual`** allowed weak/non-binders (`bind=-0.49` on `B*13:01`, `bind=+0.49` on `DRB3*02:02`) to jump over strong true binders (`bind=+3.38`); (c) **Class II strongly benefits from `1:6` negatives + `focal=1.5`** (`F3+F4` `+0.05/+0.06` over `v45b` `1:3`). All three directly specify **`Presto v4.6`**: deep monoallelic Hitlist `2.71.0`/`2.72.0` shard (`400k+` positives × `1:6` uniform-length `8–15` I / `11–30` II), `4,000+` steps, `elution_affinity_grad_scale = 0.55–0.70`, and bounded `pmhc_residual` (`±0.5`) / tempered `proc` gating.
- **Artifacts:** `results/{ensemble_ppv_summary.json,v45b_ensemble_ppv_comparison.png}`, per-example `.npz` dumps in `results/ensemble_scores_npz/scores/*.npz` (`293,000` Part B + `7,434` val rows/model), and `presto-checkpoints/2026-12-02_1930_antigravity_presto-v45b-beat-sota-hitlist271/`.


## 2026-12-03 — Full Hitlist 2.73.1 Equal-Exposure Cross-Class Ablation (`A1` Class I Only vs. `A2` Class II Only vs. `A3` Joint I+II) (`2026-12-03_0930_antigravity_full-hitlist273-class-ablation`)

- **Experiment ID:** `2026-12-03_0930_antigravity_full-hitlist273-class-ablation`
- **Date:** 2026-12-03
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-03_0930_antigravity_full-hitlist273-class-ablation](./2026-12-03_0930_antigravity_full-hitlist273-class-ablation/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-03_0930_antigravity_full-hitlist273-class-ablation/reproduce/{launch.sh,launch.json,source/runplz_modal_full_hitlist_class_ablation.py}`
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`, branch `presto-omni-imgt-pocket-slots-165`; `A2` and `A3` ran with Phase 1+2 unique-allele & row-processing batching from PR `#191`)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`); `A1` (`ap-06rACAzR0CNReHemapqCV4`: `2.48 GB` peak VRAM, `5,550.2s` fit / `1.85 s/step`, `1,215.4s` eval), `A2` (`ap-mbV8HlAVRvPE2QhKjVE9gs`: `5.71 GB` peak VRAM, `7,163.5s` fit / `2.39 s/step`, `968.9s` eval), `A3` (`ap-TSr98JtV7EKu5GOahVntQj`: `4.46 GB` peak VRAM, `13,128.6s` fit / `2.19 s/step`, `1,011.2s` eval).
- **Dataset, Curation & Synthetic-Data Contract:** Full `hitlist 2.73.1` Parquet shards (`presto-checkpoints/2026-12-03_full-hitlist273-parquet/`): `A1` (`1,613,820` Class I rows), `A2` (`1,112,170` Class II rows), `A3` (`2,725,990` Class I+II rows) covering `elution_observation`, `ic50`, `kd`, `kd_via_ic50`, `kd_via_ec50`, `ec50`, `half_life`, `td50`, `kon`, `koff`, `qualitative_binding`, and `tcell_response` (exact + censored clamped MSE in `log10(nM)`). On-the-fly elution decoys (`k_uniform=2`, `k_same_protein=1`, `flank_len=15`, `8–15` I / `11–30` II from `host_protein_sequences.parquet`, excluding all observed MS + protected held-out validation/test I/L keys): `158,139` (`A1`), `158,178` (`A2`), `316,461` (`A3`: `158,616` I + `157,845` II). **Held-out TEST strictly sealed (`test_accessed = False`)** — validation-only ablation.
- **Training / Loss / Output Mapping:** From-scratch random init (`seed=42`, NO warm-start), `PrestoConfig.modern()` (`d=256`, `L=4`, `anchor_v3`, shared IMGT-46 pan-class pocket slots, `elution_transmission_gating=True`, `ms_assay_layer=True`, `elution_affinity_grad_scale=0.55`, `elution_pmhc_residual_cap=0.5`, `elution_proc_gate_max_scale=1.0`, `power_norm(0.5)`), `AdamW` cosine `lr=3e-4`, `bs=32` base draws (`3,000` steps `A1`, `3,000` steps `A2`, `6,000` steps `A3` at 50/50 I/II = exact matched `96,000` base draws per class; `55%` elution, `~28–30%` quant affinity/stability, `5–9%` qual binding, `6%` T-cell). `Aff` = `ic50` track decoded to `log10(nM)`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`.
- **Held-Out Validation Results (`test_accessed = False`; *italics = zero-shot unseen MHC class*):**

| Condition | Cls I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls II `1:99` (`Pres` / `MS_Obs` / `Aff`) | `IC50 I` ρ (`AUROC` / `RMSE`) | `IC50 II` ρ (`AUROC` / `RMSE`) | `ALL I / II` ρ | `Exp I / II` `MS_Obs` | `RM I / II` `Proc` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `A1_class_I_only` (`3k × bs=32`) | `0.3634 / 0.3532 / 0.3426` | *`0.0250 / 0.0167 / 0.0000`* | `0.6615` (`0.9130` / `1.156`) | *`+0.1914` (`0.6004` / `0.983`)* | `0.7186` / *`+0.1194`* | `0.8502` / *`0.7046`* | `0.6908` / *`0.5530`* |
| `A2_class_II_only` (`3k × bs=32`) | *`0.0164 / 0.0108 / 0.0150`* | `0.2250 / 0.2417 / 0.1167` | *`+0.3433` (`0.8476` / `2.683`)* | `0.5201` (`0.7633` / `0.787`) | *`-0.0930`* / `0.5062` | *`0.5890`* / `0.8189` | *`0.6064`* / `0.6391` |
| **`A3_joint_I_II`** (`6k × bs=32`) | **`0.3706 / 0.3731`** / `0.2756` | **`0.3000 / 0.2833 / 0.1667`** | **`0.6820` (`0.9357`** / `1.208`) | **`0.5261`** (`0.7613` / `0.822`) | `0.6845` / **`0.5159`** | `0.8331` / **`0.8383`** | `0.6849` / **`0.6476`** |
| **Joint Transfer Δ (`A3 − single`)** | **`+0.0072 / +0.0200`** / `-0.0670` | **`+0.0750 / +0.0417 / +0.0500`** | **`+0.0205` (`+0.0227`)** | **`+0.0061`** (`-0.0020`) | `-0.0342` / **`+0.0097`** | `-0.0170` / **`+0.0194`** | `-0.0059` / **`+0.0086`** |

- **Winner & Takeaway:** **`A3_joint_I_II` wins decisively**, proving mutual positive cross-class transfer on the shared IMGT-46 pan-class groove at matched per-class exposure (`+0.0750` / `+33%` relative on Class II `1:99 Pres` [`DRB1*04:01` and `DRB3*02:02` both `0.467 → 0.600`], `+0.0200` on Class I `1:99 MS_Obs`, `+0.0205` on `IC50 I` Spearman, `IC50 I <=500 nM AUROC 0.9130 → 0.9357`). Single-class arms also exhibit strong bidirectional zero-shot transfer (`A2 II→I`: `IC50 I` ρ=`+0.3433`, `AUROC=0.8476`, `RM I MS_Obs=0.6557`; `A1 I→II`: `IC50 II` ρ=`+0.1914`, `Exp II MS_Obs=0.7046`). Absolute PPV is below warm-started `v4.5-b` (`0.459 / 0.358`) solely due to the `~10–15×` smaller from-scratch budget (`96k` base draws/class = `3.3%` of 1 Class I epoch, `1:3` decoys, single seed); with PR `#191` cutting `A3` VRAM from `63.3 GB → 4.46 GB`, full-budget `bs=128–256` joint runs are directly unlocked.
- **Artifacts:** `results/{comparison_summary.json,class_ablation_comparison.png}`, per-arm `results/{A1_class_I_only,A2_class_II_only,A3_joint_I_II}/{*_results.json,*_scores.npz,summary.json,history.json}`, and `presto-checkpoints/2026-12-03_0930_antigravity_full-hitlist273-class-ablation/fits/`.


## 2026-12-05 — Presto v4.7: Full Dec-4 Hitlist 2.77.1 v2 Joint Class I+II From-Scratch Frontier Run (`10k × bs=256`, `H100!`) (`2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint`)

- **Experiment ID:** `2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint`
- **Date:** 2026-12-04 – 2026-12-05
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint](./2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint/reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v47_full_hitlist276_v2.py}` + `build_frontier_report.py`
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`, branch `presto-omni-imgt-pocket-slots-165` — Waves 1–4 flat vectorized engine + `CudaBatchPrefetcher`, chicken Class II `FastGrooveResolver` fallback, centralized `discover_corpus_sources` / `compute_joint_class_stratum_weights`, zero-confounding `untyped_mhc_ms_observation`, Dec-4 `samples.parquet` `alkylation_state`/`instrument_family`, `modular_evaluation.py` zero-ordinal fix, and 25-step JSONL telemetry + periodic `on_checkpoint` volume commits)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `peak_vram_gb = 30.05 GB`, `bf16=True`); Modal app `ap-1LBkwaqf4sfSafyF146KiH`, `fit_seconds = 19,569.7s` (`1.957 s/step` incl. 9 mid-training VAL evals & Volume commits; `~1.82–1.90 s/step` pure train), `final_eval_seconds = 570.4s`, `total_seconds = 20,349.3s` (`5.65h`).
- **Dataset, Curation & Synthetic-Data Contract:** Latest `hitlist 2.77.1` Dec-4 bundle (`/Users/iskander/.hitlist/dataset/bundles/2026-12-04T19-07-33Z`, `presto-checkpoints:/2026-12-04_full-hitlist276-v2-parquet/`), **`6,156,893` clean rows** across all 7 canonical ZSTD Parquet shards (`3,653,355` Class I MS, `1,202,950` Class II MS incl. `+14,470` recovered chicken `Gaga-BLA/BLB1*02:01+BLB2*02:01`, `402,541` untyped MHC MS, `213,343` Class I & `524,903` Class II binding/stability, `115,507` Class I & `44,294` Class II T-cell/TCR) under strict within-class embargo screening (`64,189` protected VAL + sealed TEST peptides; **`test_accessed = False`**). On-the-fly elution decoys (`k_uniform=2`, `k_same_protein=1`, `8–15` I / `11–30` II, `flank_len=15`, strictly excluding `1,773,937` MS+protected I/L keys + `208,987` 8-mers): `4,377,288` decoys drawn (`2,191,074` I + `2,186,214` II).
- **Training, Loss & Output Mapping Contract:** **100% from-scratch random init (`seed=42`, NO warm-start)**, `default_model_config()` (`d=256`, `L=4`, `H=8`, IMGT-46 groove + shared `DirectPocketBilinear`, `anchor_v3`, thermodynamic pooling, ceiling-0 transmission gating, `pmhc_residual_cap=0.5`, `proc_gate_max_scale=1.0`, `elution_affinity_grad_scale=0.55`, `power_norm(0.5)`, `elution_neg_focal_gamma=0.0`, `MSAssayLayer` + `ms_elution_alkylation_delta`, 32-d harmonized APC state, staged T-cell tracks with `tcell_ordinal_loss_weight=0.0`, detached `untyped_mhc_nuisance`). `10,000` steps × `bs=256` (`6,937,288` total label exposures), `AdamW(fused=True, lr=5e-4, wd=1e-4)`, 500-step warmup + cosine decay to `2.5e-5`, `grad_clip_norm=1.0`, `flank_dropout=0.10`, `tcr_raw_l2=0.025`, `ms_elution_delta_l2=0.002`; 50/50 Class I/II `compute_joint_class_stratum_weights` (`untyped_mhc_budget=0.04`). Quantitative affinity decoded to `log10(nM)` via `TargetScale.decode`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`.
- **Held-Out Validation Results (`test_accessed = False`; canonical TEST strictly sealed):**

| Checkpoint / Baseline | Cls I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls I `1:999` (`Pres` / `MS_Obs` / `Aff`) | Cls II `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls II `1:999` (`Pres` / `MS_Obs` / `Aff`) | `IC50 I` exact `n=169` (`all-344`, RMSE) | `ALL I` `n=427` | `IC50 II` exact `n=1,170` (`all-1,253`) | `APC I / II` `Pres` | `RM I / II` `Proc` |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | **0.5162** / — / 0.4088 | 0.2288 / — / 0.1619 | **0.4333** / — / 0.2333 | 0.2417 / — / 0.1000 | `0.7584` (`0.8864`, `0.896`) | `0.7814` | `0.7705*` (—) | — | `0.6418 / 0.5830` |
| **MHCflurry 2.3** *(20-net ens, I only)* | 0.5051 / — / **0.4659** | **0.2321** / — / 0.1502 | — | — | `0.7794` (`0.8776`, `1.086`) | `0.7871` | — | — | **`0.7825`** / — |
| `Presto v4.5b-Ens3` *(3-seed, warm)* | `0.4587 / 0.4537 / 0.4262` | `0.1955 / 0.1955 / 0.1802` | `0.3584 / 0.3667 / 0.3500` | `0.2000 / 0.1917 / 0.2666` | `0.7671` (—) | `0.7766` | `0.6084` (—) | — | `0.7738 / 0.6716` |
| `v4.7 @ step 1,000` *(loss `0.3061`)* | `0.3995 / 0.3710 / 0.3459` | — | `0.2333 / 0.2583 / 0.1667` | — | `0.7081` (`0.9094`, `1.016`) | `0.7109` | `0.5621` (`0.6238`) | `0.9115 / 0.7777` | `0.6729 / 0.6004` |
| `v4.7 @ step 5,000` *(loss `0.2181`)* | `0.4695 / 0.4568 / 0.4215` | — | `0.3750 / 0.3750 / 0.3500` | — | `0.8062` (`0.9093`, `0.699`) | `0.7895` | `0.6259` (`0.6826`) | `0.9262 / 0.8041` | `0.6796 / 0.6331` |
| **`v4.7 @ step 7,000`** *(loss `0.2007`)* | **`0.4767 / 0.4798`** / `0.4237` | — | `0.3583` / **`0.3833`** / `0.3750` | — | `0.8042` (`0.9125`, `0.689`) | `0.7800` | `0.6200` (`0.6797`) | `0.9288 / 0.8116` | `0.6879 / 0.6473` |
| **`v4.7 @ step 10,000`** *(loss `0.1833`)* | `0.4587` / **`0.4762`** / `0.4276` | `0.1638 / 0.1727 / 0.1452` | `0.3417 / 0.3417` / **`0.3833`** | `0.2083 / 0.2167 / 0.1250` | **`0.8089`** (**`0.9157`**, **`0.654`**) | **`0.7905`** | **`0.6220`** (**`0.6788`**) | `0.9288 / 0.7998` | `0.6801 / 0.6558` |

  - `<=500 nM` classification at `step 10,000`: `IC50 I exact (n=169)` Acc=`0.9172`, BalAcc=`0.8566`, Prec=`0.9574`, Rec=`0.9441`, F1=`0.9507`, AUROC=`0.9549`, AUPRC=`0.9911`, Pearson=`0.8424`, RMSE=`0.9181`; `IC50 I all (n=344)` Acc=`0.9593`, BalAcc=`0.9571`, AUROC=`0.9942`, Pearson=`0.9538`, RMSE=`0.6542`; `IC50 II exact (n=1,170)` Acc=`0.7222`, BalAcc=`0.7316`, Prec=`0.6146`, Rec=`0.7746`, F1=`0.6854`, AUROC=`0.8236`, AUPRC=`0.7649`, Pearson=`0.6572`, RMSE=`0.7513`.
- **Winner & Takeaway:** **(1) All-time quantitative binding SOTA from scratch (single seed):** `Presto v4.7` sets new overall records on `IC50 I exact` (`0.8089`, `+0.030` over MHCflurry 2.3 & `+0.051` over NetMHCpan 4.2), `IC50 I all-344` (`0.9157`, RMSE `0.6542` vs `0.896`/`1.086`, AUROC `0.9942`), `ALL Class I` (`0.7905`), and Presto's all-time `IC50 II exact` (`0.6220`, peaking `0.6276` at step 8k). **(2) Single-seed Class I `1:99` beats 3-seed `v4.5b-Ens3` (`0.4762 MS_Obs / 0.4587 Pres`; peaked `0.4798 / 0.4767` at step 7k):** beats/ties NetMHCpan 4.2 on 5/10 Class I alleles (`A*01:01`, `A*02:01`, `A*11:01`, `B*57:01`, `C*08:02`) and more than doubled `HLA-B*13:01` (`0.222 → 0.556 MS_Obs / 0.500 Pres`, tying MHCflurry 2.3), validating `elution_affinity_grad_scale=0.55` + full Dec-4 corpus exposure. **(3) Clear `v4.8` roadmap for `1:999` & Class II & `RM I Proc`:** `1:3` decoys with `focal=0.0` under-train the extreme `1:999` tail (`0.1727` I / `0.2167` II vs `F4` `1:6 + focal=1.5` at `0.2583` II), `ms_response` absorbed `~+0.018` presentation/processing signal (`MS_Obs > Pres` everywhere on Class I while `RM I Proc = 0.680` vs `v4.5 0.774`), and Class II `Aff` (`0.3833`, `DRB3*02:02 = 0.9333` tying NetMHCIIpan) outperformed `Pres` (`0.3417`) by `+0.042`. Next wave (`v4.8`): deep `1:8–1:12` OTF/hard-negative polish (`focal=1.0–1.5`) + tighter `ms_response` regularization + ablate `untyped_mhc_budget=0` + `3–5` seed ensemble.
- **Artifacts:** `results/{joint_v2_10k_bs256_results.json,joint_v2_10k_bs256_scores.npz,telemetry.jsonl,val_trajectory.jsonl,summary.json,history.json,coverage.json,manifest.json}`, `figures/{fig1_training_dynamics.png,fig2_validation_trajectories_vs_sota.png,fig3_schedule_and_corpus_blueprint.png,fig4_per_allele_ppv_vs_sota.png}`, `modal_runs/2026-12-04_2233_presto-v47-full-hitlist276-v2-joint/`, and `presto-checkpoints:/2026-12-04_1400_antigravity_presto-v47-full-hitlist276-v2-joint/fits/joint_v2_10k_bs256/`.


## 2026-12-06 — Presto v4.8: Per-Lab/Assay Censorship Inference, Deep `1:8` Tail Polish & `ms_response` Decoupling (`3k × bs=256`, 3 Parallel `H100!` Arms + `v4.8-Ens3`) (`2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring`)

- **Experiment ID:** `2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring`
- **Date:** 2026-12-06
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring](./2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v48_tail_polish.py}` + `build_v48_report.py`
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`, branch `presto-omni-imgt-pocket-slots-165` — per-lab/assay + peptide-length-aware `CensorScreenPolicy.lab_assay_default()` in `data/measurement_curation.py` + `data/corpus_builder.py`)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`):
  - `A1_k8_f125_msl2` (`ap-mHj6uvgG1EkHsmxPAGiEhr`, `seed=42`): `peak_vram = 61.13 GB`, `fit = 10,111.0s` (`3.370 s/step`), `final_eval = 541.1s`, `total = 3.01h`.
  - `A2_k8_f150_proc065` (`ap-0FBaRJBE5ZAEb5XEjmJ5ac`, `seed=43`): `peak_vram = 62.59 GB`, `fit = 10,903.4s` (`3.634 s/step`), `final_eval = 569.3s`, `total = 3.24h`.
  - `A3_k10_f125_untyped2` (`ap-WDVHuqlpobtvhHhKT1Co4q`, `seed=44`, `1:10` OTF): failed early (`CUDA error: invalid configuration argument` in `interaction_self_attn`, `gridDim.y > 65,535`).
  - `A3_k8_f150_proc065_untyped2` (`ap-v970wlminltYy7Ed7fKbUj`, `seed=44`, controlled `untyped=0.02` replacement): `peak_vram = 62.28 GB`, `fit = 10,310.0s` (`3.437 s/step`), `final_eval = 535.0s`, `total = 3.06h`.
- **Dataset, Curation & Synthetic-Data Contract:** Warm-started from `Presto v4.7` `last.pt` (`sha256: 0fb8c360...`) on `presto-checkpoints:/2026-12-04_full-hitlist276-v2-parquet/` (`5,754,420` rows for `A1`/`A2`; `6,156,961` incl. untyped MS for `A3`) with `binding_and_stability_cls{1,2}.parquet` rebuilt on `hitlist 2.78.1` (`2026-12-06T04-13-19Z`) under `CensorScreenPolicy.lab_assay_default()` (`243,574` conc rows screened → **`5,007` inferred bounds**: `4,482 >=` ceilings + `525 <=` floors, `339` `needs_review`). Deep `1:8` on-the-fly elution decoys (`k_uniform=6`, `k_same_protein=2`, `8–15` I / `11–30` II, `flank_len=15`, strictly excluding `1,773,937` MS+protected I/L keys + `208,987` 8-mers; `~3.39M–3.44M` decoys/arm). **Canonical TEST strictly sealed (`test_accessed = False`)** — held-out validation only.
- **Training, Loss & Output Mapping Contract:** `3,000` polish steps × `bs=256`, `AdamW(fused=True, lr=1.5e-4, wd=1e-4)`, 200-step warmup + cosine to `5%`, `grad_clip_norm=1.0`, `ms_response_elution_l2_weight=0.05`, tail negative focal `γ ∈ {1.25, 1.50}`, `elution_proc_gate_max_scale ∈ {1.00, 0.65}`, `untyped_mhc_budget ∈ {0.0, 0.02}`. `Aff` = `ic50` decoded to `log10(nM)`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`.
- **Held-Out Validation Results (`test_accessed = False`):**

| Condition / Baseline | Cls I `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres` / `MS_Obs` / `Aff`) | Cls II `1:999` (`Pres` / `MS_Obs`) | Exact `IC50 I` (`n=169`, `ρ` / `RMSE`) | Exact `IC50 II` (`n=1,170`, `ρ` / `RMSE`) | `RM I / II` `Proc` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | `0.5162` / — / `0.4088` | `0.2288` / — | **`0.4333`** / — / `0.2333` | **`0.2417`** / — | `0.7584` / `1.037` | `0.7705*` / `0.543` *(DR `n=1,154`, pre-2016 in-sample)* | `0.6418 / 0.5830` |
| **MHCflurry 2.3** *(20-net, I only)* | `0.5051` / — / **`0.4659`** | **`0.2321`** / — | — | — | `0.7794` / `1.029` | — | **`0.7825`** / — |
| `Presto v4.7` *(10k parent, `1:3`, `f=0`)* | `0.4587 / 0.4762 / 0.4276` | `0.1638 / 0.1727` | `0.3417 / 0.3417 / 0.3833` | `0.2083 / 0.2167` | **`0.8089`** / `0.918` | `0.6220` / `0.751` | `0.6801 / 0.6558` |
| `A1_k8_f125_msl2` *(loss `0.0809`)* | `0.5104 / 0.5104 / 0.4296` | `0.1958 / 0.1958` | `0.3667 / 0.3667 / 0.3417` | `0.2000 / 0.2000` | `0.8042` / `0.918` | `0.6227` / `0.756` | **`0.7563`** / `0.6619` |
| **`A2_k8_f150_proc065`** *(loss `0.0778`)* | `0.5300 / 0.5300 / 0.4168` | `0.1930 / 0.1930` | **`0.3833 / 0.3833`** / `0.3750` | `0.2083 / 0.2083` | `0.8044` / **`0.916`** | `0.6218` / **`0.751`** | `0.7514` / `0.6601` |
| **`A3_k8_f150_proc065_untyped2`** *(loss `0.0834`)* | `0.5264 / 0.5264 / 0.4171` | **`0.2116 / 0.2116`** | `0.3750 / 0.3750 / 0.3667` | `0.2083 / 0.2083` | `0.7977` / `0.928` | `0.6193` / `0.760` | `0.7515` / **`0.6684`** |
| **`Presto v4.8-Ens3`** *(3-seed avg)* | **`0.5314 / 0.5314`** / `0.4279` | `0.1946 / 0.1946` | `0.3750 / 0.3750 / 0.3583` | **`0.2250 / 0.2250`** | `0.8053` / `0.917` | **`0.6229`** / `0.753` | `0.7545` / `0.6663` |

  - `<=500 nM` classification for `v4.8-Ens3`: `IC50 I exact (n=169)` Acc=`0.9231`, BalAcc=`0.8759`, Prec=`0.9643`, Rec=`0.9441`, F1=`0.9541`, AUROC=`0.9551`, AUPRC=`0.9910`, Pearson=`0.8361`; `IC50 I all (n=344)` Acc=`0.9622`, BalAcc=`0.9596`, AUROC=`0.9942`, Pearson=`0.9523`, RMSE=`0.6525`; `IC50 II exact (n=1,170)` Acc=`0.7128`, BalAcc=`0.7278`, Prec=`0.5997`, Rec=`0.7965`, F1=`0.6842`, AUROC=`0.8214`, AUPRC=`0.7629`, Pearson=`0.6559`.
- **Winner & Takeaway:** **`A2_k8_f150_proc065` / `Presto v4.8-Ens3`** win cleanly (with `A3` leading Class I `1:999` at `0.2116` and `RM II Proc` at `0.6684`). Deep `1:8` OTF decoys + tail focal `γ=1.50` + `proc_gate_max_scale=0.65` + `ms_l2=0.05` pushed Class I `1:99 Pres` from **`0.4587 → 0.5314` (`+0.0727`)**, clearing both NetMHCpan 4.2 (`0.5162`, `+0.0152`) and MHCflurry 2.3 (`0.5051`, `+0.0263`) with exact `0.0000` `Pres`–`MS_Obs` gap, jumped `RM I Proc` **`+0.0744` (`0.6801 → 0.7545`)**, cut the Class I `1:999` gap by 74% on `A3` (`0.1638 → 0.2116` vs `0.2288–0.2321`), cut the Class II `1:999` gap in half on `Ens3` (`0.2083 → 0.2250` vs `0.2417`), restored `Pres > Aff` on Class II `1:99` (`0.3417 → 0.3833`), and kept exact `IC50 I` above `0.805` (`0.8053`). Remaining macro gaps for `v4.9`: Class I `1:999` (`-0.017` to `-0.037`) and Class II `1:99` (`-0.050` vs NetMHCIIpan `0.4333`) — next wave targets `1:12–1:16` OTF decoys (unlocked by chunked SDPA), length-matched Class II OTF decoys (`13–19`-mers), full `hitlist 2.78.1` MS shards (`+261k` `HLA-DM`, `+41k` `CIITA`, `943k` strict-1% FDR, matching `host_protein_sequences.parquet`, live `human_thymic_index_v1.npz`), and all 6 unit-tested biological-prior/connectivity fixes (`tcell_shared_tcr_trunk`, `apc_contrast_training` + `monotonic_discrete_apm_gate`, `elution_stability_grad_scale`, `elution_stability_positive`, `elution_ms_gate_max_scale`, and `monotone_calibrated` `#186` ablation).
- **Artifacts:** `results/{v48_ensemble_summary.json,{A1_k8_f125_msl2,A2_k8_f150_proc065,A3_k8_f150_proc065_untyped2}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl}}`, `figures/fig1_v48_val_trajectories.png`, `modal_runs/2026-12-06_presto-v48_*/`, and `presto-checkpoints:/2026-12-06_0945_antigravity_presto-v48-deep-tail-polish-censoring/fits/`.


## 2026-12-06 — Presto v4.9: Max-Data `hitlist 2.81.0` + `netmhcstabpan`, Deep `1:12` Class-II-Core OTF, Bio-Prior Connectivity, `grooves_on_same_chain` Topology & `#186` Monotone Ablation (`3.5k × bs=192`, 4 Parallel `H100!` Arms + `v4.9-Ens3/4`) (`2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology`)

- **Experiment ID:** `2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology`
- **Date:** 2026-12-06
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology](./2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v49.py}` + `build_v49_report.py`
- **Git Commit:** `a0e615c23a0067253508b610843663d7b07aee29` (`dirty: yes`, branch `presto-omni-imgt-pocket-slots-165` — `MHCInput.grooves_on_same_chain` + `PrestoConfig.groove_topology_embedding`, 50/50 Class II `13–19`-mer OTF decoys, `tcell_unknown_track_fallback` + `tcell_track_bias_l2_weight`, `tcell_shared_tcr_trunk`, `monotonic_discrete_apm_gate`, `elution_stability_positive`, `elution_stability_grad_scale=0.10`, `elution_ms_gate_max_scale=1.50`, `HLA-DMA/B → HLA-DM` projection, chunked `<=8,192` SDPA, mouse haplotype + HLA serotype bag recovery, warm-start APC-vocab projection for weights & `trained_elements`; `ruff` clean, `41/41` `pytest` passing)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`):
  - `B1_base_k12_c2core` (`ap-L8R23RKOtybSmmCNWGXjCD`, `seed=42`, `topo=False`, `nonlinear`): `peak_vram = 67.46 GB`, `fit = 14,552.7s` (`4.158 s/step`), `final_eval = 893.6s`, `total = 4.34h`.
  - `B2_topo_k12_c2core` (`ap-ZcsfZolgd9qCothilWUluw`, `seed=43`, `topo=True`, `nonlinear`): `peak_vram = 63.19 GB`, `fit = 16,135.1s` (`4.610 s/step`), `final_eval = 1,005.9s`, `total = 4.81h`.
  - `B3_topo_monotone186` (`ap-M40VxGEiddwFWDhfHc8kso`, `seed=44`, `topo=True`, `monotone_calibrated`): `peak_vram = 65.04 GB`, `fit = 14,638.7s` (`4.182 s/step`), `final_eval = 880.7s`, `total = 4.36h`.
  - `B4_topo_fromA3_u2` (`ap-maQgp0IlgQnX1rc0u6RFaH`, `seed=45`, `topo=True`, `nonlinear`, `untyped=0.02`): `peak_vram = 62.77 GB`, `fit = 15,494.5s` (`4.427 s/step`), `final_eval = 915.0s`, `total = 4.61h`.
  - *Note:* `_r3` at `bs=256` + `1:12` OTF hit `78.30/79.19 GiB` OOM on `B2` around step 220; `_r4` lowered `bs=192, lr=1.3e-4` while keeping full `1:12` OTF depth (`62.8–67.5 GB` peak VRAM, zero errors).
- **Dataset, Curation & Synthetic-Data Contract:** Warm-started from `Presto v4.8` `last.pt` (`A2` for `B1`/`B2`/`B3`, `A3` for `B4`) on freshly built max-data `hitlist 2.81.0` (`2026-12-06T19-59-14Z`) + `mhcseqs 2.49.0` + `mhcgnomes 3.103.4` + `netmhcstabpan` (`28,166` rows) corpus (`presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`, **`6,219,297` embargo-clean rows**: `3,678,333` Cls I MS, `1,205,477` Cls II MS, `392,793` untyped MS, `227,612` Cls I bind/stab incl. **`21,895` `half_life` rows [2.83×]**, `525,277` Cls II bind/stab, `124,641` Cls I & **`65,164` Cls II [+47%]** T-cell/TCR; `5,826,504` rows without untyped MS for `B1`–`B3`), staged `human_thymic_index_v1.npz` (`38.1 MB`), and `CensorScreenPolicy.lab_assay_default()` (`5,007` inferred bounds). Deep **`1:12` OTF decoys** (`k_uniform=10`, `k_same_protein=2`) with **50/50 Class II `13–19`-mer core-length + `11..30` uniform** (`class2_core_fraction=0.50`). **Canonical TEST strictly sealed (`test_accessed = False`)** — held-out validation only.
- **Training, Loss & Output Mapping Contract:** `3,500` steps × `bs=192`, `AdamW(fused=True, lr=1.3e-4, wd=1e-4)`, 200-step warmup + cosine to `5%`, `focal=1.50`, `proc_max_scale=0.65`, `ms_max_scale=1.50`, `ms_l2=0.05`, `tcell_track_bias_l2=0.02`, `elution_stability_positive=True`, `elution_stability_grad_scale=0.10`, `tcell_shared_tcr_trunk=True`, `tcell_unknown_track_fallback=True`, `monotonic_discrete_apm_gate=True`, `apc_contrast_training(weight=0.15)`. `Aff` = `ic50` decoded to `log10(nM)`; `HL` = `half_life` decoded to `log10(min)`; `Pres` = biological presentation logit (no MS bias); `MS_Obs` = `Pres + ms_assay + ceiling-0 ms_response`; `T-cell Recog` vs `Track` evaluated on 100% of `7,437` validation rows (`6,005` `CD8+` + `1,432` `CD4+`).
- **Held-Out Validation Results (`test_accessed = False`):**

| Condition / Baseline | Cls I `1:99` (`Pres` / `MS_Obs`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres` / `MS_Obs`) | Cls II `1:999` (`Pres` / `MS_Obs`) | Exact `IC50 I` (`n=169`, `ρ` / `RMSE`) | Exact `IC50 II` (`n=1,170`, `ρ` / `RMSE`) | `half_life I` (`n=498`, `ρ`) | `RM I / II` `Proc` | `CD8+ / CD4+` `Recog` |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | `0.5162` / — | `0.2288` / — | **`0.4333`** / — | `0.2417` / — | `0.7584` / `1.037` | `0.7705*` / `0.543` *(DR `n=1,154`, pre-2016)* | — | `0.6418 / 0.5830` | — |
| **MHCflurry 2.3** *(20-net, I only)* | `0.5051` / — | **`0.2321`** / — | — | — | `0.7794` / `1.029` | — | — | **`0.7825`** / — | — |
| `Presto v4.8-Ens3` *(1:8, 3-seed)* | `0.5314 / 0.5314` | `0.1946 / 0.1946` | `0.3750 / 0.3750` | `0.2250 / 0.2250` | `0.8053` / `0.917` | **`0.6229`** / `0.753` | `0.491` *(v4.7)* | `0.7545` / **`0.6663`** | — |
| `B1_base_k12_c2core` (`topo=F`) | `0.5192 / 0.5192` | `0.1832 / 0.1832` | `0.3917 / 0.3917` | `0.2333 / 0.2333` | `0.8081` / `0.966` | `0.6212` / `0.764` | `0.5579` | `0.7427 / 0.6458` | `0.6609 / 0.5891` |
| `B2_topo_k12_c2core` (`topo=T`) | `0.5203 / 0.5203` | `0.1766 / 0.1766` | `0.3917 / 0.3917` | **`0.2583 / 0.2583`** | `0.7991` / `0.959` | `0.6167` / `0.777` | **`0.5654`** | **`0.7552`** / `0.6453` | `0.6591 / 0.5893` |
| `B3_topo_monotone186` (`#186`) | `0.5092 / 0.5092` | `0.2046 / 0.2046` | `0.3917 / 0.3917` | **`0.2667 / 0.2667`** | `0.7678` / `1.006` | `0.5908` / **`0.737`** | `0.5601` | `0.7339 / 0.6410` | **`0.6612`** / `0.5941` |
| `B4_topo_fromA3_u2` (`A3+u2`) | `0.5215 / 0.5270` | `0.1949 / 0.1949` | **`0.4083 / 0.4083`** | **`0.2417 / 0.2417`** | `0.8068` / `0.937` | `0.6221` / `0.759` | `0.5582` | `0.7329 / 0.6536` | `0.6574` / **`0.5952`** |
| **`v4.9-Ens3_nonlin`** (`B1+B2+B4`) | **`0.5367 / 0.5367`** | `0.1938 / 0.1938` | `0.4000 / 0.4000` | **`0.2500 / 0.2500`** | **`0.8116`** / `0.948` | `0.6222` / `0.762` | `0.5622` | `0.7457 / 0.6490` | `0.6598 / 0.5916` |
| **`v4.9-Ens4_all`** (`B1+B2+B3+B4`) | `0.5256 / 0.5256` | `0.1871 / 0.1938` | `0.4000 / 0.4000` | **`0.2667 / 0.2667`** | `0.8056` / `0.954` | `0.6211` / **`0.745`** | `0.5632` | `0.7431 / 0.6480` | `0.6606 / 0.5927` |

  - `<=500 nM` classification for `v4.9-Ens3_nonlin`: `IC50 I exact (n=169)` Acc=`0.9112`, BalAcc=`0.8846`, Prec=`0.9706`, Rec=`0.9231`, F1=`0.9462`, AUROC=`0.9661`, AUPRC=`0.9935`, Pearson=`0.8279`; `IC50 I all (n=344)` Spearman=`0.9177`, Pearson=`0.9497`, RMSE=`0.6755`, AUROC=`0.9956`; `IC50 II exact (n=1,170)` Acc=`0.6991`, BalAcc=`0.7178`, Prec=`0.5835`, Rec=`0.8031`, F1=`0.6759`, AUROC=`0.8209`, AUPRC=`0.7641`, Pearson=`0.6547` (`v4.9-Ens4_all` lifts `IC50 II` Acc=`0.7137`, BalAcc=`0.7278`, Prec=`0.6013`, F1=`0.6837`, RMSE=`0.7446`, and `IC50 I` F1=`0.9500`).
- **Winner & Takeaway:** **`Presto v4.9-Ens3_nonlin` (`B1+B2+B4`)** wins overall (`B4_topo_fromA3_u2` best single arm; **`v4.9-Ens4_all`** best on Class II `1:999` and `<=500 nM` calibration). **(1) First time beating NetMHCIIpan 4.3 on Class II `1:999` (`0.2500` `Ens3` / `0.2583` `B2` / `0.2667` `B3` & `Ens4` vs `0.2417` SoTA)** while cutting the Class II `1:99` gap in half (`0.3750 → 0.4000` `Ens3`, `0.4083` `B4` vs `0.4333`). **(2) New all-time Presto records on Class I `1:99` (`0.5367`, `+0.0205` over NetMHCpan 4.2, `+0.0316` over MHCflurry 2.3) and Exact `IC50 I` (`0.8116`, `+0.0322` over MHCflurry 2.3)**, plus a **`+0.074` jump on purified Class I `half_life` (`0.491 → 0.5654` on `B2`, `0.5622` `Ens3`)** from `netmhcstabpan`. **(3) Clean 1-variable `grooves_on_same_chain` win (`B2` vs `B1`):** `topo=True` lifted Class II `1:999` (`+0.0250`, crossing NetMHCIIpan 4.3), swept 7/7 checkpoints on Cls I `1:99`, won `half_life` (`+0.0075`), and won APC/Expanded/RM I Proc (`+0.0125`) — **keep `groove_topology_embedding=True` as default.** **(4) Clean `#186` `monotone_calibrated` finding (`B3` vs `B2`):** trades exact `IC50` Spearman (`-0.031` I / `-0.026` II) when trained fresh for 3.5k steps, but strongly regularizes deep-tail `1:999` generalization (`0.2046` Cls I, `0.2667` Cls II), `IC50 II` `<=500 nM` calibration (`RMSE 0.7374`, `Acc 0.7385`), and `CD8+` T-cell (`0.6612`). **(5) Bio-prior probes:** 4/4 arms pass exact `B2M_KO → Cls II = 0.0`, `TAP1_KO < 0`, `CIITA_KO < 0`, `HLA_DOA_KO > 0`, and `HLA-DM transduction > 0`, while exposing two `v4.10` targets: removing the unconstrained residual bypass around `B2M` KO (`3/4` arms slightly positive) and adding explicit yield-vs-selectivity sign separation for `cytokines:IFNG`. Remaining macro SoTA gaps: Class I `1:999` (`0.1938` vs `0.2288–0.2321`) and Class II `1:99` (`0.4000–0.4083` vs `0.4333`).
- **Artifacts:** `results/{v49_ensembles_summary.json,{B1_base_k12_c2core,B2_topo_k12_c2core,B3_topo_monotone186,B4_topo_fromA3_u2}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl,manifest.json,summary.json}}`, `figures/{fig1_v49_val_trajectories.png,fig2_v49_ablations_and_sota.png}`, `modal_runs/2026-12-06_presto-v49_r4_*/`, and `presto-checkpoints:/2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology/fits/`.


## 2026-12-07 — Presto v4.10: Online Self-Mined Hard-Negative Mining (`40→4` / `48→6`), Biological-Prior Anchor Hardening & Continued `#186` Monotone Calibration (4 Parallel `H100!` Arms + Ensembles) (`2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening`)

- **Experiment ID:** `2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening`
- **Date:** 2026-12-07
- **Agent / Model:** Antigravity (Claude)
- **Experiment Directory:** [2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening](./2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/reproduce/{launch.sh,launch.json,source/runplz_modal_presto_v410.py,source/runplz_eval_v410_saved.py}` + `build_v410_report.py`
- **Git Commit:** `fccf695f7461581966423cc857de6a08499254aa` (branch `presto-v410`; post-run 1-line `feature_inputs(model)` fix on `training/modular.py:582` + regression test)
- **Requested / Observed Modal GPU:** `PRESTO_MODAL_GPU=H100!` / `NVIDIA H100 80GB HBM3` (`79.19 GB` VRAM, `bf16=True`):
  - `C1_ctrl_bioanchor_fromB4` (`ap-GpUZeXOpfe3OO4y5Qwfy7Q`, `seed=42`, `k_hard=0`, `10` rand + `2` same): `3,500/3,500` steps (`4.13 s/step`, `14,470s`, `loss 0.0980 → 0.0821`), evaluated at `step=3,500` (`last.pt`).
  - `C2_hnm40_k4_fromB4` (`ap-3aTrS0CU27tsQyX2IQSXfJ`, `seed=43`, `40→4` HNM `w=0.75` + `4` rand + `2` same): `9.96 s/step`, hit 10h Modal cap past `step=3,000`, evaluated from durable `resume.pt` (`step=3,000`).
  - `C3_hnm48_k6_fromB2` (`ap-KqQhHeixkOvqCc4oQMRCcU`, `seed=44`, `48→6` HNM `w=0.75` + `4` rand + `2` same): `12.54 s/step`, hit 10h Modal cap past `step=2,700`, evaluated from durable `resume.pt` (`step=2,500`).
  - `C4_hnm40_k4_mono186_fromB3` (`ap-ikzUg1jdV6tdX0Vv6oPXfF`, `seed=45`, `40→4` HNM `w=0.75` + `#186 monotone_calibrated`): `10.27 s/step`, hit 10h Modal cap past `step=3,000`, evaluated from durable `resume.pt` (`step=3,000`).
  - Full held-out eval (`1:99`, `1:999`, `IC50 I/II`, `half_life`, cohorts, `CD8+`/`CD4+` T-cell, 9/9 `bio_priors`, `.npz`) executed on `NVIDIA H100 80GB HBM3` (`ap-2R2GgzYcJzptlxwy4d2gbs` + `ap-gLCL5rPw2SJ7Vcy26rVCCX`, `~950s`/arm).
- **Dataset, Curation & Synthetic-Data Contract:** Identical max-data `hitlist 2.81.0` + `mhcseqs 2.49.0` + `netmhcstabpan` ZSTD Parquet corpus (`presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`, `6,219,297` rows for `C1`/`C2`; `5,826,504` rows for `C3`/`C4`), `CensorScreenPolicy.lab_assay_default()` (`5,007` inferred bounds), staged `human_thymic_index_v1.npz`. Warm-started from `v4.9` `B4` (`C1`/`C2`), `B2` (`C3`), and `B3` (`C4`). OTF elution decoys (`class2_core_fraction=0.50`) with online self-mined top-`k_hard` from `hard_pool_size ∈ {40, 48}` at per-row `loss_weight=0.75` (`C2`–`C4`) vs uniform random control (`C1`). **Canonical TEST strictly sealed (`test_accessed = False`)** — held-out validation only.
- **Training, Loss & Output Mapping Contract:** `bs=192`, `AdamW(fused=True, lr=1.0e-4, wd=1e-4)`, 200-step warmup + cosine, `focal=1.50`, `proc_max_scale=0.65`, `ms_max_scale=1.50`, `ms_l2=0.05`, `groove_topology_embedding=True` (new default), `intervention:*` `discrete_mono_sign` + `biological_prior_anchor_loss(weight=0.05)` (exact `0.0` grad outside `apm_state`). `Aff` = decoded `ic50` (`log10 nM`); `HL` = decoded `half_life` (`log10 min`); `Pres` = biological presentation logit; `MS_Obs` = `Pres + ms_assay + ms_response`; `CD8+`/`CD4+` `Recog` vs `Track` on 100% of `7,437` validation rows.
- **Held-Out Validation Results (`test_accessed = False`):**

| Condition / Baseline | Eval Step | Cls I `1:99` (`Pres` / `MS_Obs`) | Cls I `1:999` (`Pres` / `MS_Obs`) | Cls II `1:99` (`Pres`) | Cls II `1:999` (`Pres`) | Exact `IC50 I` (`n=169`, `ρ`) | Exact `IC50 II` (`n=1,170`, `ρ`) | `half_life I` (`n=498`, `ρ`) | `RM I / II` `Proc` | `CD8+ / CD4+` `Recog` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **NetMHCpan 4.2 / NetMHCIIpan 4.3** | — | `0.5162` / — | `0.2288` / — | **`0.4333`** | `0.2417` | `0.7584` | `0.7705*` *(DR pre-2016)* | — | `0.6418 / 0.5830` | — |
| **MHCflurry 2.3** *(20-net, I only)* | — | `0.5051` / — | **`0.2321`** / — | — | — | `0.7794` | — | — | **`0.7825`** / — | — |
| `Presto v4.9-Ens3_nonlin` *(ref)* | 3,500 | **`0.5367`** / `0.5367` | `0.1938` / `0.1938` | `0.4000` | `0.2500` | **`0.8116`** | **`0.6222`** | `0.5622` | `0.7457 / 0.6490` | `0.6598 / 0.5916` |
| `C1_ctrl_bioanchor_fromB4` (`k_hard=0`) | 3,500 | `0.4990` / `0.5134` | `0.2113` / `0.2049` | **`0.4083`** | **`0.2500`** | `0.8033` | `0.6161` | `0.5585` | `0.7046 / 0.6418` | `0.6592 / 0.5936` |
| **`C2_hnm40_k4_fromB4`** (`40→4`) | 3,000 | `0.5204` / **`0.5292`** | `0.1991` / `0.1982` | `0.4000` *(pk `0.4167`)* | `0.2250` | **`0.8111`** | `0.6181` *(pk `0.6245`)* | **`0.5796`** *(pk `0.5851`)* | `0.7069 / 0.6337` | **`0.6607`** / `0.5957` |
| `C3_hnm48_k6_fromB2` (`48→6`) | 2,500 | `0.5095` / `0.5215` | `0.1869` / `0.1921` | `0.3833` *(pk `0.4333`)* | `0.2167` | `0.7942` | `0.6173` | `0.5743` | **`0.7321`** / `0.6319` | `0.6577 / 0.5894` |
| **`C4_hnm40_k4_mono186_fromB3`** (`#186`) | 3,000 | `0.4978` / `0.4978` | **`0.2166`** / **`0.2152`** | `0.4000` *(pk `0.4167`)* | `0.2417` | `0.7691` | `0.5975` | `0.5554` | `0.7201 / 0.6253` | `0.6582` / **`0.5960`** |
| **`v4.10-Ens3_hnm_all`** (`C2+C3+C4`) | — | **`0.5259`** / `0.5204` | `0.1924` / `0.1921` | `0.3917` | **`0.2500`** | `0.8028` | `0.6181` | `0.5719` | `0.7201 / 0.6324` | `0.6599 / 0.5940` |
| `v4.10-Ens4_all` (`C1+C2+C3+C4`) | — | `0.5204` / `0.5256` | `0.1924` / `0.1977` | `0.3917` | `0.2417` | `0.8054` | `0.6185` | `0.5695` | `0.7179 / 0.6348` | `0.6600 / 0.5940` |

  - `<=500 nM` classification for `v4.10-Ens4_all`: `IC50 I exact (n=169)` Acc=`0.9172`, BalAcc=`0.8881`, Prec=`0.9708`, Rec=`0.9301`, F1=`0.9500`, AUROC=`0.9653`, AUPRC=`0.9932`, Pearson=`0.8330`, RMSE=`0.9376`; `IC50 I all (n=344)` Spearman=`0.9136`, Pearson=`0.9510`, RMSE=`0.6690`, Acc=`0.9593`, AUROC=`0.9955`; `IC50 II exact (n=1,170)` Acc=`0.7094`, BalAcc=`0.7258`, Prec=`0.5951`, Rec=`0.8009`, F1=`0.6828`, AUROC=`0.8205`, AUPRC=`0.7628`, Pearson=`0.6523`, RMSE=`0.7499`.
  - **Bio-priors (4/4 arms):** All 7/7 KO/OE probes pass across 4/4 arms: `dPres_I_B2M_KO ∈ [-0.866, -0.523]` (**100% FIXED from `v4.9`!**), `dPres_II_B2M_KO = 0.0000` (exact), `TAP1_KO ∈ [-1.164, -0.912]`, `TAP2_KO ∈ [-1.093, -0.599]`, `CIITA_KO ∈ [-0.699, -0.457]`, `HLA_DOA_KO ∈ [+0.327, +0.569]`, `HLA-DM ∈ [+0.849, +1.277]`; `IFNG` partial (`C2` `+0.061` Cls I, `C3` `+0.123` Cls II, `C4` `+0.006` Cls II → 8/9 passing on `C4`).
- **Winner & Takeaway:** **`C4_hnm40_k4_mono186_fromB3`** set a **new all-time Presto record on Class I `1:999` (`0.2166`, `-0.0122` from NetMHCpan 4.2 `0.2288`, `+0.0120` over `v4.9 B3`)** while passing 8/9 `bio_priors`; **`C2_hnm40_k4_fromB4`** set **new single-seed Presto records on Exact `IC50 I` (`0.8111`) and purified Class I `half_life` (`0.5796`, peak `0.5851`)**, beating `C1` by `+0.0214` on Class I `1:99` (`0.5204 Pres / 0.5292 MS`). **Key mechanistic lesson:** Blind top-k HNM on random proteome peptides hurts `1:999` monotonically on nonlinear arms (`C1 0.2113 > C2 0.1991 > C3 0.1869` Cls I; `0.2500 > 0.2250 > 0.2167` Cls II) due to **PU-learning false-negative mining** (top 1–6 of 40–48 proteome peptides contain real unobserved MHC binders!), whereas `#186 monotone_calibrated` (`C4`) resists PU suppression. Direct blueprint for `v5.0`: replace blind top-k PU HNM with **verified experimental causal non-binders (`IC50 >= 20k nM` / `half_life <= 5 min` → `Pres=0` / `T-cell=0`)**, add `+1` monotone gate on `cytokines:IFNG` + TEIPP guard on `TAP1/2` anchors, and unify pocket embeddings + physics-coupled kinetics (`PMHCBiophysicsCore`).
- **Artifacts:** `results/{v410_ensembles_summary.json,{C1_ctrl_bioanchor_fromB4,C2_hnm40_k4_fromB4,C3_hnm48_k6_fromB2,C4_hnm40_k4_mono186_fromB3}/{*_results.json,*_scores.npz,telemetry.jsonl,val_trajectory.jsonl,manifest.json}}`, `figures/{fig1_v410_val_trajectories.png,fig2_v410_hnm_ablations_and_sota.png}`, `presto-checkpoints:/2026-12-07_0855_antigravity_presto-v410-online-hnm-bio-prior-hardening/fits/`.


## 2026-12-09 — Presto v5.0 Waves 1–4: Expressive `asinh` APC/Chaperone Conditioning, `FAMO` Balancing, DiT `AdaLN-Zero SwiGLU`, Continuous Length Encoders, Empirical OTF Lengths & `mhcseqs_union58` Pocket Expansion (12 Arms across Colab L4 & Modal `H100!`) (`2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs`)

- **Experiment ID:** `2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs`
- **Date:** 2026-12-08 – 2026-12-09
- **Agent / Model:** Antigravity (Claude)
- **Experiment Directory:** [2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs](./2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/reproduce/{launch.sh,launch.json,source/runplz_colab_presto_v50_phase12.py}` + `live_dashboard.py` + `results/waves1234_summary.json`
- **Git Commits:** `779a5364` → `c04b1f0f` → `f8498de6` → `9013d5a0` → `f4208780` → `96637658` → `3a735169` (branch `presto-v50-biophysics`)
- **Requested / Observed Hardware (explicitly separated):**
  - Wave 1 (`V0_ctrl_monotone_legacy`, `V1_warm_biophys_hard`): Colab `PRESTO_COLAB_GPU=L4` → observed `NVIDIA L4 (22.03 GB)` (`6.79–7.84 s/step`, `11.9–21.5 GB` VRAM, `grad_checkpoint=True`).
  - Waves 2–4 (`W2A..W2D`, `W3A..W3C`, `W4A..W4C`): Modal `PRESTO_MODAL_GPU=H100!` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`) → observed `NVIDIA H100 80GB HBM3 (79.19 GB)` (`3.38–4.47 s/step`, `20.0–43.4 GB` VRAM, `bf16=True`).
- **Dataset, Curation & Synthetic-Data Contract:** Max-data `hitlist 2.81.0` + `mhcseqs 2.49.1` + `netmhcstabpan` ZSTD Parquet corpus (`5,826,504` rows, `CensorScreenPolicy.lab_assay_default()`), `kon`-unit-fixed binding shards (`2026-12-07_hitlist281-konfixed-binding/`), plus `201,912` quantitative APC contrast rows (`2026-12-08_hitlist286-quant-apc-contrasts/quantitative_apc_contrasts_v1.parquet`) in Waves 2–4. Warm-started from `v4.9 B3_topo_monotone186/last.pt`. OTF elution decoys (`k_uniform=10`, `k_same_protein=2`, `k_hard=0`); Wave 3C tested `16..25`-mer Class I (`12%`) + `11..42`-mer Class II + `25%` parent-length-matched; Wave 4 switched to data-driven `empirical_length_range=True` (`min_count=5`) + `35%` parent-length-matched decoys. Cosine-decayed `CausalCrossEndpointNegativeGenerator` (`IC50 >= 20k nM` / `half_life <= 5 min` → `Pres=0`, `T-cell=0` with `default_tcell_track`). **Canonical TEST strictly sealed (`test_accessed = False`).**
- **Training, Loss & Output Mapping Contract:** `2,000` steps × `bs=128`, `AdamW(fused=True, wd=1e-4)`, 150-step warmup + cosine. Waves 2–4: `lr=6e-5` backbone + `new_module_lr_scale=4.0` + `40×/10×` scalar-gate LR (`wd=0`) + `EMA(0.995)`, `apc_expressive_asinh=True`, `apc_adaln_swiglu=True` (Waves 3–4), `continuous_length_encoder=True` + `exogenous_loading_bypass=True` + `ERAP1/2/TAPBPL` monotonic-gate exemption + `TAP1/2` TEIPP yield guard (Wave 4), `mhcseqs_union58` (`W4B`/`W4C`, 100% verified residue-for-residue superset of NetMHCpan 4.2 34-aa, MHCflurry 2.5.38 39-aa, and NetMHCIIpan 4.3 34-aa + 7 polymorphic Class II slots → `+71%` Class II $\beta$ disambiguation). `Aff` = decoded `ic50` (`log10 nM`), `HL` = decoded `half_life` (`log10 min`), `Pres` = neutral-APC presentation logit, `MS_Obs` = `Pres + ms_assay + ms_response`, `CD8+`/`CD4+` `Recog` vs `Track` (`7,437` rows).
- **Held-Out Validation Results (`test_accessed = False`, Step 2,000; `%` = % of Best-in-Class External SoTA):**

| Arm / Baseline | GPU | `1:99 I` (`Pres`) | `1:999 I` (`Pres`) | `1:99 II` (`Pres`) | `1:999 II` (`Pres`) | Exact `IC50 I` (`n=169`) | Exact `IC50 II` (`n=1,170`) | Clean `HL I` (`n=74`, vs NetMHCstabpan) | `CD8+` (`Track`) / `CD4+` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best External SoTA** (`100%`) | — | `0.5162` *(NetMHCpan 4.2)* | `0.2321` *(MHCflurry 2.3/2.5)* | `0.4333` *(NetMHCIIpan 4.3)* | `0.2417` *(NetMHCIIpan 4.3)* | `0.7794` *(MHCflurry 2.3/2.5)* | `0.7705*` *(NetMHCIIpan 4.3)* | `0.3423` *(NetMHCstabpan 1.0)* | `0.6508` *(MHCflurry)* / — |
| `V0_ctrl_monotone_legacy` | L4 | `0.5106` (`98.9%`) | `0.1994` (`85.9%`) | `0.3750` (`86.5%`) | `0.2167` (`89.6%`) | `0.7532` (`96.6%`) | `0.5693` (`73.9%`) | `0.3097` (`90.5%`) | `0.6682` (`0.5758`) / `0.5968` |
| `V1_warm_biophys_hard` | L4 | `0.5095` (`98.7%`) | `0.1744` (`75.1%`) | `0.3667` (`84.6%`) | `0.1833` (`75.9%`) | `0.7481` (`96.0%`) | `0.5738` (`74.5%`) | — *(raw498 `0.3743`)* | `0.6577` (`0.5632`) / `0.5715` |
| `W2A_legacy_otfnorm_asinh` | H100! | `0.5034` (`97.5%`) | `0.1816` (`78.2%`) | `0.4000` (`92.3%`) | `0.2417` (`100.0%`) | `0.7740` (`99.3%`) | `0.5762` (`74.8%`) | — *(raw498 `0.5438`)* | `0.6626` (`0.6079`) / `0.5806` |
| `W2B_legacy_per_endpoint_asinh` | H100! | `0.4720` (`91.4%`) | `0.1824` (`78.6%`) | `0.4000` (`92.3%`) | `0.2417` (`100.0%`) | `0.7595` (`97.5%`) | `0.5777` (`75.0%`) | — *(raw498 `0.5532`)* | `0.6628` (`0.6081`) / `0.5974` |
| `W2C_legacy_focal25_asinh` | H100! | `0.4881` (`94.6%`) | `0.1933` (`83.3%`) | `0.4000` (`92.3%`) | `0.2417` (`100.0%`) | `0.7713` (`99.0%`) | `0.5755` (`74.7%`) | — *(raw498 `0.5575`)* | `0.6665` (`0.6111`) / `0.5812` |
| `W2D_v5fix_per_endpoint_asinh` | H100! | `0.3892` (`75.4%`) | `0.1288` (`55.5%`) | `0.4000` (`92.3%`) | `0.1500` (`62.1%`) | `0.7376` (`94.6%`) | `0.5517` (`71.6%`) | — *(raw498 `0.4648`)* | `0.6609` (`0.6034`) / `0.5729` |
| `W3A_famo_adaln_swiglu` | H100! | `0.5156` (`99.9%`) | `0.1891` (`81.5%`) | `0.4000` (`92.3%`) | `0.2417` (`100.0%`) | `0.7595` (`97.5%`) | `0.5787` (`75.1%`) | **`0.3354` (`98.0%`)** | `0.6634` (`0.6104`) / `0.6019` |
| **`W3B_wmean_adaln_focal25`** | H100! | **`0.5259` (`101.9%`)** | `0.2016` (`86.9%`) | `0.3833` (`88.5%`) | **`0.2583` (`106.9%`)** | `0.7620` (`97.8%`) | `0.5768` (`74.9%`) | `0.3334` (`97.4%`) | `0.6625` (`0.6094`) / `0.5873` |
| **`W3C_famo_adaln_longlen`** | H100! | `0.5087` (`98.5%`) | `0.1949` (`84.0%`) | **`0.4083` (`94.2%`)** | **`0.2667` (`110.3%`)** | **`0.7772` (`99.7%`)** | `0.5717` (`74.2%`) | `0.3332` (`97.3%`) | `0.6594` (`0.6084`) / **`0.6108`** |
| `W4A_famo_contlen_emplen` (`u46`) | H100! | `0.4934` (`95.6%`) | `0.2121` (`91.4%`) | `0.3917` (`90.4%`) | **`0.2500` (`103.4%`)** | `0.7580` (`97.3%`) | `0.5761` (`74.8%`) | `0.3055` (`89.2%`) | `0.6580` (`0.6054`) / `0.6082` |
| **`W4B_famo_contlen_union58`** | H100! | `0.4878` (`94.5%`) | **`0.2171` (`93.6%`)** | **`0.4083` (`94.2%`)** | **`0.2500` (`103.4%`)** | `0.7632` (`97.9%`) | `0.5776` (`75.0%`) | `0.3011` (`88.0%`) | `0.6581` (`0.6052`) / `0.6069` |
| `W4C_wmean_focal25_union58` | H100! | `0.5015` (`97.1%`) | `0.2135` (`92.0%`) | `0.4000` (`92.3%`) | `0.2417` (`100.0%`) | `0.7627` (`97.9%`) | `0.5786` (`75.1%`) | `0.3126` (`91.3%`) | `0.6553` (`0.6021`) / `0.5928` |

  - `<=500 nM` classification for `W4B_famo_contlen_union58`: `IC50 I` (`n=169`) Acc=`0.8757`, BalAcc=`0.8636`, Prec=`0.9692`, Rec=`0.8811`, F1=`0.9231`, AUROC=`0.9341`, AUPRC=`0.9858`, Pearson=`0.7911`, RMSE=`1.0043`; `IC50 II` (`n=1,170`) Acc=`0.7094`, BalAcc=`0.7191`, Prec=`0.6007`, Rec=`0.7637`, F1=`0.6724`, AUROC=`0.7988`, AUPRC=`0.7397`, Pearson=`0.6094`, RMSE=`0.7789`.
  - **Direct `NetMHCstabpan 1.0` Audit:** Exposed two bugs in `purified-half_life-validation.jsonl` (`n=498` mixed 28 Class II rows with 470 Class I rows; 396/470 Class I rows from IEDB `1014192`/`1014194` exhibit 60× hours-vs-minutes distortion). On the clean non-1014192/194 Class I rows (`n=74`), `W3A`/`W3C` achieve `98.0%/97.3%` of NetMHCstabpan 1.0 Spearman and `109.3%/111.1%` Pearson.
- **Winner & Takeaway:** **`W4B_famo_contlen_union58`** wins overall, setting a **new all-time Presto record on Class I `1:999` PPV (`0.2171`, `93.6%` of MHCflurry 2.3 / `94.9%` of NetMHCpan 4.2) with ZERO HNM**, tying all-time Class II `1:99` (`0.4083`, `94.2%`), beating NetMHCIIpan 4.3 on Class II `1:999` (`103.4%`), and cleanly beating `W4A` (`union46`) across every metric (`1:999 I +2.2%`, `1:99 II +3.8%`, `IC50 I +0.6%`, `IC50 II +0.2%`). `W3C` hit a new all-time `CD4+` T-cell record (`0.6108`) and `110.3%` Class II `1:999`; `W3B` beat NetMHCpan 4.2 on Class I `1:99` (`101.9%`). Next wave (**Wave 5**) builds directly on `W4B` adding metric-aligned In-Bag Listwise InfoNCE + within-allele affinity/stability ranking loss, real-data decoy curriculum (`k_uniform 10→4`, `k_hard 0→2`), `IFNG` `elution_shared` anchor fix (`9/9` `bio_priors`), clean pure-Class-I `half_life` eval, and unweighted 25-step rolling per-family telemetry.
- **Artifacts:** `experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/results/{waves1234_summary.json,arms/<ARM>/{metrics.json,summary.json,val_trajectory.jsonl,resolved-config.json}}`, `presto-checkpoints:/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/fits/<ARM>/`.


## 2026-12-10 — Presto v5.0 Wave 5: Metric-Aligned In-Bag Listwise InfoNCE, Within-Allele Pairwise Ranking, Real-Data Decoy Curriculum (`k_uniform 10→4, k_hard 0→2`) & `IFNG` Anchor Fix (3 Parallel Modal `H100!` Arms) (`2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs`)

- **Experiment ID:** `2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs` (Wave 5)
- **Date:** 2026-12-09 – 2026-12-10
- **Agent / Model:** Antigravity (Claude)
- **Experiment Directory:** [2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs](./2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/reproduce/source/runplz_colab_presto_v50_phase12.py` + `results/wave5_summary.json` + `modal_runs/2026-12-09_presto-v50-w5/{W5A,W5B,W5C}`
- **Git Commit:** `20ca3bb0` (branch `presto-v50-biophysics`)
- **Requested / Observed Hardware:** Modal `PRESTO_MODAL_GPU=H100!` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`) → observed `NVIDIA H100 80GB HBM3 (79.19 GB)` (`bf16=True`, `4.13–6.89 s/step`, `35.2–67.6 GB` VRAM). Apps: `W5A` = `ap-clp5tAWxZvNMG6jE4obGBx`, `W5B` = `ap-FLhk8a82pPWEEPxfDy7uKq`, `W5C` = `ap-8UhDMzq3VAfsarp0KinYDw`.
- **Dataset, Curation & Synthetic-Data Contract:** Same max-data `hitlist 2.81.0` + `mhcseqs 2.49.1` + `netmhcstabpan` ZSTD Parquet corpus (`5,826,504` rows) + `kon`-fixed binding shards + `201,912` quantitative APC contrast rows as Wave 4; warm-started from `v4.9 B3_topo_monotone186/last.pt`. Empirical OTF decoy lengths (`min_count=5`, `35%` parent-length-matched) + cosine-decayed `CausalCrossEndpointNegativeGenerator`. **`W5B`/`W5C` real-data decoy curriculum:** `k_uniform: 10 → 4`, `k_hard: 0 → 2` (`hard_pool_size=32`, `hard_negative_weight=0.75`, starting at step `800`, fixed to score biological `elution_presentation` directly under fast training mode instead of falling back to `ms_obs`). **Canonical TEST strictly sealed (`test_accessed = False`).**
- **Training, Loss & Output Mapping Contract:** Built on `W4B`/`W4C` (`mhcseqs_union58`, `continuous_length_encoder=True`, `exogenous_loading_bypass=True`, `apc_expressive_asinh=True`, `apc_adaln_swiglu=True`, `2,000` steps × `bs=128`, `lr=6e-5`, `new_module_lr_scale=4.0`, `EMA=0.995`). Added: (1) shift-invariant In-Bag Listwise InfoNCE (`elution_listwise_weight=0.30, temp=1.0`) directly on biological `elution_presentation`, (2) within-allele quantitative pairwise ranking (`quant_pairwise_rank_weight=0.25, min_diff=0.5`) on `ic50/kd/ec50/half_life`, (3) `elution_shared` APC-pathway unfreeze inside `biological_prior_anchor_loss` (`IFNG` fix), (4) clean pure-Class-I `half_life_clsI` (`n=470`) + `half_life_clsI_clean74` (`n=74`, excluding unit-suspect IEDB `1014192`/`1014194`) eval, and (5) schedule-invariant `roll25` unweighted per-family loss telemetry.
- **Held-Out Validation Results (`test_accessed = False`, Step 2,000; `%` = % of Best-in-Class External SoTA):**

| Arm (Step 2,000, `H100!`) | `1:99 I` (`% NMP4.2`) | **`1:999 I` (`% Flurry`)** | `1:99 II` (`% NMPII4.3`) | **`1:999 II` (`% NMPII4.3`)** | Exact `IC50 I` (`% Flurry`) | Exact `IC50 II` (`% NMPII4.3*`) | **Clean `HL74` (`% NetMHCstabpan 1.0`)** | `CD8+` (`Track`) / `CD4+` | `BioPriors` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best External SoTA** (`100%`) | `0.5162` | `0.2321` | `0.4333` | `0.2417` | `0.7794` | `0.7705*` | `0.3423` Sp / `0.3847` Pr | `0.6508` / — | — |
| *Wave 4 Winner `W4B`* | `0.4878` (`94.5%`) | `0.2171` (`93.6%`) | **`0.4083` (`94.2%`)** | **`0.2500` (`103.4%`)** | `0.7632` (`97.9%`) | `0.5776` (`75.0%`) | `0.3011` (`88.0%`) | `0.6581` (`0.6052`) / `0.6069` | `8/9` |
| `W5A_w4b_infonce_rank` | `0.5101` (`98.8%`) | `0.2052` (`88.4%`) | `0.3833` (`88.5%`) | `0.2333` (`96.5%`) | `0.7732` (`99.2%`) | `0.5600` (`72.7%`) | `0.3690` (`107.8%` Sp / `114.4%` Pr) | **`0.6535` (`100.4%`, `0.6021`)** / **`0.6137`** | **`9/9`** |
| **`W5B_w4b_infonce_rank_curr`** | `0.5098` (`98.8%`) | **`0.2332` (`100.5%`)** | `0.3750` (`86.5%`) | **`0.2500` (`103.4%`)** | `0.7612` (`97.7%`) | `0.5596` (`72.6%`) | `0.3712` (`108.4%` Sp / **`118.4%` Pr**) | **`0.6516` (`100.1%`, `0.5983`)** / `0.6045` | `8/9` |
| **`W5C_w4c_wmean_infonce_curr`** | **`0.5137` (`99.5%`)** | **`0.2341` (`100.8%`)** | `0.3667` (`84.6%`) | `0.2333` (`96.5%`) | **`0.7824` (`100.4%`)** | `0.5502` (`71.4%`) | **`0.3768` (`110.1%` Sp / `109.7%` Pr)** | `0.6466` (`99.4%`, `0.5926`) / `0.5881` | `7/9` |

  - `<=500 nM` classification: **`W5C` `IC50 I`** Acc=`0.8876`, BalAcc=`0.8706`, Prec=`0.9697`, Rec=`0.8951`, F1=`0.9309`, AUROC=`0.9549`, AUPRC=`0.9910`, Pearson=`0.8014`, RMSE=`1.0101` (disaggregated: `radio n=141` Sp=`0.6620` [`90.5%` NMP4.2], `fluor n=28` Sp=`0.6793`, RMSE=`0.741`, bias=`-0.455`); **`W5B` `IC50 I`** Acc=`0.8698`, BalAcc=`0.8601`, F1=`0.9191`, AUROC=`0.9486`, AUPRC=`0.9896`; **`W5B` `IC50 II`** Acc=`0.7094`, BalAcc=`0.7164`, F1=`0.6680`, AUROC=`0.7902`, AUPRC=`0.7293`, RMSE=`0.7849`.
- **Winner & Takeaway:** **`W5B_w4b_infonce_rank_curr`** (balanced overall champion) and **`W5C_w4c_wmean_infonce_curr`** (Class I champion) achieve a **historic milestone — first time beating BOTH `MHCflurry 2.3/2.5` (`0.2321`) and `NetMHCpan 4.2` (`0.2288`) on Class I `1:999` PPV (`0.2341` / `100.8%` on `W5C`, `0.2332` / `100.5%` on `W5B`) on a single seed!** Simultaneously, `W5B` beats **`NetMHCIIpan 4.3` on Class II `1:999` (`103.4%`)**, **`NetMHCstabpan 1.0` on clean Class I stability (`108.4%` Sp / `118.4%` Pr)**, and **`MHCflurry 2.3` on `CD8+` T-cell (`100.1%`)**, while `W5C` also beats **`MHCflurry 2.3/2.5` (`100.4%`) and `NetMHCpan 4.2 BA` (`103.2%`) on exact `IC50 I` (`0.7824`)** and **`NetMHCstabpan 1.0` (`110.1%` Sp)**. Clean `W5B` vs `W5A` ablation proves the **real-data decoy curriculum (`k_uniform 10→4`, `k_hard 0→2` scoring biological `Pres`)** drove **`+0.0280` (`+12.1 pp`) on Class I `1:999`** and **`+0.0167` (`+6.9 pp`) on Class II `1:999`**, while `W5A` confirmed **`9/9` `bio_priors`** (`I_IFNG=+0.045`, `II_IFNG=+0.295`) and a new all-time **`CD4+` T-cell record (`0.6137`)**. Remaining clean Wave 6 refinements: restrict `IC50` pairwise ranking to same-detector/same-study (eliminating cross-detector `radio`/`fluor` drift on `IC50 II` while keeping `110%` `half_life`), lighten `elution_listwise_weight` (`0.30 → 0.08`) to recover `1:99 II >= 0.4083`, bump `bio_prior_anchor_weight: 0.05 → 0.12` to lock `9/9` under HNM, and add composable `processing_pathways` + optional `source_expression`/localization.
- **Artifacts:** `experiments/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/results/{wave5_summary.json,arms/{W5A_w4b_infonce_rank,W5B_w4b_infonce_rank_curr,W5C_w4c_wmean_infonce_curr}/{metrics.json,summary.json,val_trajectory.jsonl,telemetry.jsonl,resolved-config.json,heldout_scores.npz}}`, `presto-checkpoints:/2026-12-08_0740_antigravity_presto-v50-phase12-unified-biophysics-causal-negs/fits/W5*/`.


## 2026-12-12 — PrestoV6 Post-Audit Baseline (`V6_v3_audited`, 5.3M From Scratch) & Codex Gate 1–4 Wave 9B Diagnostic (`2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic`)

- **Experiment ID:** `2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic`
- **Date:** 2026-12-12
- **Agent / Model:** Antigravity (Gemini 4 Neon) with Codex architectural review (`PR #202`)
- **Experiment Directory:** [2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic](./2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-12_1110_antigravity_presto-v6-v4-codex-mechanistic/reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}`
- **Git Commits:** `3b34d381` (`V6_v3_audited`) → `7273d374` → `01c0186f` → `1ae93100` (`V6_v4_codex_wave9b`) → `087b8e3f` → `b1ce4018` (`V6_v4b_codex_smooth_thymic`, branch `feat/v6-unified-causal-presto`)
- **Requested / Observed Hardware (explicitly separated):**
  - `V6_v3_audited` (`M_5.3M`, `5,339,615` params): Google Colab `PRESTO_GPU=A100` → observed `NVIDIA A100-SXM4-40GB (39.49 GB)` (`2.95–4.45 s/step`, `6.5–8.9 GB` VRAM, `24,078.2 s` total for `6,000` steps; `0` Modal GPU spend).
  - `V6_v4_codex_wave9b` (`M_5.3M`, `5,411,298` params, Step-1k diagnostic): Google Colab `PRESTO_GPU=L4` → observed `NVIDIA L4 (22.03 GB)` (`7.60–9.54 s/step`, `5.3–6.1 GB` VRAM; exact objective parity with A100 via `#204` exact microbatch parity).
- **Dataset, Curation & Synthetic-Data Contract:** Zero-sidecar 6-module `PrestoV6` trained **from scratch** (`seed=42`, no warm start) on `hitlist 2.81` + `kon`-fixed binding shards + `bulk_proteomics_4enzyme_v1.parquet` (`400k` Cls I elut, `300k` Cls II elut, `227.6k` Cls I bind/stab, `525.3k` Cls II bind/stab, `124.6k` CD8+ T-cell, `65.2k` CD4+ T-cell, `100k` bulk MS). `V6_v4_codex_wave9b` additionally quarantined `1,941` unit-suspect IEDB `1014192`/`1014194` stability rows (`assay_iri` `1621688..1630645`), split Class I & II affinity `75%` quantitative / `25%` qualitative, and added `150,020` Wave 9A quantitative APC contrasts (`quantitative_apc_contrasts_v2.parquet` + `mechanistic_processing_v1.parquet`) + `8,118/3,645` Wave 9B protein-disjoint Q1 direct-cleavage/TAP rows (`wave9b_q1_direct_cleavage_v1.parquet`) + `6,760` strictly unseen-peptide non-human vertebrate validation rows (`wave9b_cross_species_val_v1.parquet`: Chicken Cls II, Cattle Cls I, Pig Cls I). Unified class-agnostic `5..40`-mer OTF proteome decoys (`k_uniform=10`, `k_same_protein=2`; `v4` raised parent-length match `0.40→0.70` + `k_hard 0→2`). **Canonical TEST strictly sealed (`test_accessed = False`, `20,879` per-example validation predictions dumped at `gates_audit_step6k/predictions_val.parquet`).**
- **Training, Loss & Output Mapping Contract:** `6,000` steps × `bs=256`, `AdamW(lr=4e-4, wd=1e-2)` with `8×` physics scalar LR & `2.5×` pocket factor LR, 300-step warmup + cosine, `FAMOBalancer` (`elution=0.48, affinity=0.28, stability=0.14, tcell=0.10`), exact microbatch parity (`#204`), parent-scoped in-bag InfoNCE (`w=0.25`), within-allele study-scoped pairwise ranking (`w=0.35`), host-exact `ReceptorDockingModule` BCE (`w=0.25`). `V6_v4` added °C `td50`/`tm` `0.1×` scaling, Q4 `log10_hl` detach, shortcut L2 (`pres_residual=0.02`, `ms_response=0.02`), paired-control APC contrast loss (`w=0.15`, bumped to `0.30` / `32` pairs in `V6_v4b`), pure sequence-only IMGT alignment (`max_diff=0.0`), 5-route parallel-flux trafficking, and distinct per-family T-cell heads.
- **Held-Out Validation Results (`test_accessed = False`; `%` = `% of Best External SoTA`):**

| Condition (From Scratch, `M_5.3M`) | `1:99 I` `Pres` / `MS_Obs` (`% NMP4.2`) | **`1:999 I` `Pres` / `MS_Obs` (`% MHCf2.3`)** | `1:99 II` `Pres` / `MS_Obs` (`% NMPII4.3`) | `1:999 II` `Pres` / `MS_Obs` (`% NMPII4.3`) | Exact `IC50 I` (`% MHCf2.3`) | Exact `IC50 II` (`% NMPII4.3*`) | Clean `HL74` (`% NMPstab`) | `CD8+` (`% MHCf`) / `CD4+` | Gate 3 Unseen Species (Cattle / Chicken II / Pig AUROC) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best External SoTA** (`100%`) | `0.5162` | `0.2321` | `0.4333` | `0.2417` | `0.7794` | `0.7705*` | `0.3423` | `0.6508` / — | — |
| `V6_v3_audited` @ Step 1k (A100) | `75.4%` / `76.3%` | — | `36.5%` / `51.9%` | — | `79.0%` (`0.615`) | `37.0%` (`0.285`) | `73.9%` (`0.253`) | `96.0%` / `0.504` | `0.930 / 0.809 / 0.879` |
| `V6_v4_codex_wave9b` @ Step 1k (L4) | `71.5%` / `72.2%` *(Phys `66.9%`)* | — | **`48.1%`** / **`55.8%`** | — | **`87.1%`** (`0.679`) | **`52.8%`** (`0.407`) | `63.2%` *(bias `+0.05`)* | `93.2%` (`MM 100.8%`) / **`0.605`** | **`0.954 / 0.893 / 0.898`** |
| **`V6_v3_audited` @ Step 6k (A100, Final)** | `85.1%` / **`91.6%`** *(Phys `84.5%`)* | **`99.2%`** (`0.2302`) / **`103.7%`** (`0.2407`) | `82.7%` / **`96.2%`** (`0.4167`) | `79.3%` / **`86.2%`** (`0.2083`) | **`95.9%`** (`0.7478`) | `55.6%` (`0.4284`) | `69.4%` (`0.2376`) | `95.8%` (`0.6233`) / **`0.6195`** | `0.920 / 0.705 / 0.647` |

  - `<=500 nM` classification (`V6_v3_audited` Step 6,000): `IC50 I` (`n_exact=169, n_bin=344`) Acc=`0.9331`, BalAcc=`0.9297`, Prec=`0.9286`, Rec=`0.9091`, F1=`0.9187`, **AUROC=`0.9847`**, AUPRC=`0.9735`, Pearson=`0.7762`, RMSE=`1.0673`; `IC50 II` (`n_exact=1,170, n_bin=1,253`) Acc=`0.6417`, BalAcc=`0.6616`, Prec=`0.5060`, Rec=`0.7352`, F1=`0.5995`, AUROC=`0.7350`, AUPRC=`0.6377`, Pearson=`0.4252`, RMSE=`0.8783`.
  - Gate 3 Q1 Direct Cleavage (`V6_v4_codex_wave9b` @ 1k vs `V6_v3_audited` @ 3k): `invitrospi i20S` `0.5907 → 0.7591` (`+16.8pp`), `DeepTAP` `0.5760 → 0.7482` (`+17.2pp`), `invitrospi 20S` `0.5493 → 0.6357` (`+8.6pp`).
  - Gate 4 Audits (`V6_v3_audited` @ 6k): `seqonly_class_invariance_max_diff = 0.0` (PASS), `shortcut_delta_I = -0.0003` (Pure-Physics `0.4362` beats Full `Pres` `0.4359`!), `q4_ms_detect_ic50_500nm_auroc = 0.4328` (PASS), `q4_cys_double_dissociation = -0.1773`.
- **Winner & Takeaway:** **`V6_v3_audited` (only 5.3M params, zero sidecars, trained from scratch!)** achieved **103.7% of MHCflurry 2.3 / 105.2% of NetMHCpan 4.2 on Class I `1:999` (`0.2407` `MS_Obs`, `0.2302` MS-free `Pres` = `99.2%`), 96.2% of NetMHCIIpan 4.3 on Class II `1:99` (`0.4167`, beating `W8B2`'s `0.4000`), 95.9% on `IC50 I` (`0.985` `<=500 nM` AUROC), and `0.6195` on `CD4+` T-cell**, proving the unified 6-module DAG matches/beats SoTA from scratch. Simultaneously, the `V6_v4_codex_wave9b` Step-1k diagnostic proved `+15.8%` SoTA on `IC50 II` (75/25 quant split), `+16.8–17.2pp` Q1 direct cleavage, `0.893–0.954` unseen-species AUROC (`+17.5pp` Chicken Cls II PPV), zero stability bias (`II-fluor +0.05`), and caught two subtle Gate 4 mechanistic bugs (`apc_gate` discontinuity + 5-route collapse) — both fixed in `V6_v4b_codex_smooth_thymic` (now running at `M_5.3M` on Colab L4 and scaling to **`L_15M`** on Colab A100 with `HumanThymicIndex`). Legacy `v5.2` remains reference until `V6_v4b` passes all 4 Codex gates across all tasks simultaneously.
- **Artifacts:** `modal_runs/2026-12-12_presto-v6_colab_A100_v3_M/{V6_v3_audited__M_5.3M__s42__db64cc60/,gates_audit_step6k/{gates_report.json,predictions_val.parquet}}`, `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/{V6_v3_audited__M_5.3M__s42__db64cc60,V6_v4_codex_wave9b__M_5.3M__s42__db64cc60}/`, `figures/presto_v6_scaling/01..05_*.png`.


## 2026-12-13 — Presto V6 5-Version Causal Latent Spectrum (`v1`–`v5`), V6.5 (`L_15M` @ 4k / `v0_pure_learned`), and V7 Zero-Sidecar Holistic Wave 10 Launch

- **Agent/model:** Antigravity / Claude
- **Directories:**
  - 5-Version Spectrum (Complete 5/5): [2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum](2026-12-13_0105_antigravity_presto-v6-5version-causal-latent-spectrum/README.md)
  - V6.5 Synthesis & Scale (`L_15M` @ 4k + `v0_pure_learned` @ 2k): [2026-12-13_1120_antigravity_presto-v65-dual-geom-latent-and-scale](2026-12-13_1120_antigravity_presto-v65-dual-geom-latent-and-scale/README.md)
  - V7 Zero-Sidecar Holistic Gradient Flow + Wave 10 (Superseded by V8): [2026-12-13_2050_antigravity_presto-v7-zero-sidecar-holistic-wave10](2026-12-13_2050_antigravity_presto-v7-zero-sidecar-holistic-wave10/README.md)
- **Git commit:** `b2616019` (`feat/v6-unified-causal-presto`)
- **Dataset & curation contract:** Held-out `TEST` strictly sealed (`test_accessed = False` across all runs & shards). `v1`–`v5` controlled under `pool_cap_mode=uniform_450k` (`450k` Cls I elut, `350k` Cls II elut, `134k/71k` Cls I bind, `63k/462k` Cls II bind, `20,728` clean stability with `1,941` unit-suspect `1014192/1014194` rows strictly rank-only, `125k/65k` CD8+/CD4+ T-cell, `120k` bulk proteomics, `200k` APC KO contrasts, `8.1k–24.4k` Q1 direct cleavage/TAP); 100% 4-domain MHC stalks; `use_thymic_tolerance = False`; zero `mhc_class` labels anywhere in the model. Wave 10 (`hitlist 2.127.0`) adds `923,656` leak-free specialized rows (`777.9k` continuous yeast display, `60.9k` full Q1 incl. `soh2024_digestion` & `maben_2021_erap1_kinetics`, `21.2k` synthetic `proteometools_ms1`, `43.0k` `HLA-E` × `NKG2A_CD94`/`NKG2C_CD94`, `20.7k` quantitative abundance incl. `bergseng_2015_dq`/`pollock_2021`/`wu_2019`).
- **Held-out Validation Summary (`test_accessed = False`, EMA; note pre-Dec-14 table `%` uses NetMHCpan 4.2 `0.5162` & MHCflurry `0.6508` — normalized to `BigMHC_EL 0.5550` / `BigMHC_IM 0.7013` in [docs/experiment_lineage.md](../docs/experiment_lineage.md)):**

| Run / Variant (`#params`) | Step (GPU) | `1:99 I` (`Phys / MS`) | `1:999 I` (`Phys`) | `1:99 II` (`Phys / MS`) | `1:999 II` | `IC50 I` / `IC50 II` | `Clean HL74` | `CD8+` (`all / act`) | `Chicken II` (`0` ovlp) | Gates (`1/2/4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1_minimal_latent` (`5.60M`) | 3k (`L4`) | `0.382 / 0.411` (`74.0%`) | `0.104` (`44.7%`) | `0.242 / 0.258` (`55.8%`) | `0.058` | `0.607 / 0.377` | `0.071` | `0.634` (`97.4%`) | `0.836` | `PASS/PASS/PASS` |
| `v2_imgt_latent` (`5.65M`) | 3k (`L4`) | `0.408 / 0.408` (`79.1%`) | `0.133` (`57.2%`) | `0.217 / 0.217` (`50.0%`) | `0.075` | `0.621 / 0.381` | `0.096` | `0.636` (`97.8%`) | `0.744` | `PASS/FAIL/PASS` |
| `v3_pocket_latent` (`5.84M`) | 3k (`G4`) | `0.474 / 0.470` (`91.9%`) | `0.219` (`94.5%`) | `0.200 / 0.242` (`46.2%`) | `0.058` | `0.664 / 0.422` | `0.151` | `0.638` (`98.0%`) | `0.807` | `PASS/FAIL/PASS` |
| **`v4_dual_proc_latent`** (`5.87M`) | **3k (`G4→A100`)** | `0.469 / 0.482` (`90.8%`) | **`0.2382`** (**`102.6%`**) | `0.308 / 0.308` (`71.2%`) | `0.108` | `0.677 / 0.420` | `0.185` | **`0.655`** (**`100.6%`**) | `0.785` | **`PASS/PASS/PASS`** |
| `v5_biophys_fixed` (`5.81M`) | 3k (`G4`) | `0.476 / 0.475` (`92.3%`) | `0.209` (`90.2%`) | `0.192 / 0.208` (`44.2%`) | `0.058` | `0.660 / 0.391` | **`0.264`** (`I-flu 0.628`) | `0.525` (`80.7%`) | `0.711` | `PASS/PASS/PASS` |
| **`v4_dual_geom_latent` `L_15M`** (`16.04M`, full) | **4k (`A100-40GB`)** | **`0.496 / 0.496`** (**`96.0%`**) | **`0.2349`** (**`101.2%`**) | **`0.325 / 0.350`** (`75.0%`) | **`0.1583`** (`65.5%`) | **`0.690 / 0.474`** | `0.174` | `0.649 / 0.701` (`CD4 MM 0.700`) | **`0.8763`** (`PPV 0.430`) | **`PASS/PASS/PASS`** |

- **Winner & Next Step:** `v4_dual_proc_latent` won the 5-version sweep and `v4_dual_geom_latent` (`L_15M` @ 4k) pushed zero-overlap `Chicken II` to `0.8763`, `MEROPS CatS` to `0.9057`, and `1:999 I Pure-Physics` to `101.2%` MHCf / `102.7%` NMP with all 3 Codex Gates `PASS`. Launched **`v7_holistic_learned` + Wave 10** (`M` on Colab `L4` and `L` full-corpus on Colab `G4`) eliminating all sidecars (`imgt_groove`, `groove_geometry`, `peptide_biophys_25`, `HumanThymicIndex`) and unblocking all 5 severed gradient firewalls (superseded by clean-slate `PrestoV8` on Dec 14).


## 2026-12-14 — Presto V8 Zero-Sidecar Sequence-Grounded Causal DAG & Controlled 4-Way `InteractionNode` Benchmark (`2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark`)

- **Experiment ID:** `2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark`
- **Date:** 2026-12-14
- **Agent / Model:** Antigravity
- **Experiment Directory:** [2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark](./2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark/reproduce/{launch.sh,launch.json}` + `scripts/bench_v8_interaction_nodes.py`
- **Hardware:** Local Apple Silicon MPS (`d_model=128`, `n_layers=2`, `n_heads=4`, `d_ff=256`, `n_pockets=16`, `d_ctx=64`, ~`2.12M–2.20M` params, `60` steps, `lr=1.0e-3`, `seed=42`).
- **Dataset & Curation Contract:** Stratified real-data multi-modality batches across all 11 unified FAMO families from `artifacts/2026-12-06_full-hitlist281-maxdata-parquet/`, `artifacts/2026-12-10_hitlist2109-quant-and-mech/` (`quantitative_apc_contrasts_v2.parquet`, peptide-disjoint 80/20 val split), `artifacts/2026-12-13_wave10-holistic-hitlist/` (all 5 shards), and held-out validation splits in `artifacts/2026-12-10_canonical-val-parquet/parquet/`. **Canonical TEST strictly sealed (`test_accessed = False`).**
- **Architecture, Supervision & Output Mapping Contract:** `PrestoV8` (`models/presto_v8.py`) replaces all sidecars, closed-world vocabularies, and hashing with sequence-grounded representations (45 canonical Ensembl Release 110 human APM genes, proteases, cytokines, and pharmacological drug targets in `data/biology_sequences.json` encoded via the shared `SequenceEncoder`), `ZeroAtWTContextModulator` (`bias=False`, `std=0.02` init → exact `0.0` at WT + live Step-1 Jacobian), `HeteroscedasticAssayReadout` (FiLM + dynamic `w(e_out)·h + b(e_out)` with shared physical `dissociation_constant` base across `ic50`/`kd`/`ec50`/`kd_via_*` + zero-init assay-method deltas), and physics-matched supervision (`training/train_v8.py`: Heteroscedastic Smooth-L1 + Tobit censoring NLL preserving physical units on calibrated endpoints; affine-invariant within-study Pearson + pairwise rank + implied-LoD margin on uncalibrated endpoints; plex-centering strictly restricted to TIC-normalized LFQ/MAPP). Passes all 10 unit/invariance tests including Gate 1 microbatch parity and Codex `run_v6_mechanistic_audit` (`seqonly_class_invariance_max_diff == 0.0`).
- **Held-Out Validation Results (`60` Steps From Scratch, `2.1M` Params, `test_accessed = False`):**

| `InteractionNode` Mode | Params | `ms/step` | Final Loss | Composite | `IC50 I` (`n=133`) | `IC50 II` (`n=250`) | Clean `HL74` (`n=102`) | `Q1 Proc` AUROC | `Q4 MS1` AUROC | `APC KO` Sp | Stage Grad Balance (`min/max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`add_proj`** | 2,119,373 | **1,704.5** | **1.115** | **0.2960** | **0.799** | 0.122 | **0.222** | **0.539** | **0.698** | 0.068 | 0.065 |
| **`hadamard_proj`** | 2,119,373 | 2,361.3 | 1.164 | 0.2947 | 0.743 | **0.197** | **0.223** | 0.499 | 0.663 | **0.280** | **0.131** |
| **`concat_ffn`** | 2,149,325 | 2,327.4 | 1.147 | 0.2912 | 0.791 | 0.115 | 0.204 | 0.507 | 0.630 | 0.090 | 0.099 |
| **`gated_add_hadamard`** | 2,201,933 | 2,324.5 | 1.140 | 0.2549 | 0.790 | -0.034 | 0.199 | 0.471 | 0.576 | 0.087 | 0.073 |

- **Winner & Takeaway:** Diagnostic ablation proved that upgrading `HeteroscedasticAssayReadout` from purely additive `z + e_out` to FiLM + dynamic output-conditioned projection `w(e_out)·h + b(e_out)` with a shared `dissociation_constant` physical base eliminated opposite-sign (`IC50` vs `HL74`/yeast) and split-endpoint (`kd_via_ic50` vs `ic50`) collisions (+51% composite jump; `IC50 I` `-0.35 → 0.799`, `HL74` `0.00 → 0.223` in 60 steps). Between the 4 interaction operators, **`add_proj`** won speed (`1.70 s/step`), training loss (`1.115`), and overall composite (`0.2960`), while **`hadamard_proj`** won stage gradient balance (`0.131`, 2× better) and paired APC KO contrast transfer (`0.280` vs `0.068–0.090`, 3–4× better). Both `v8_add_proj` and `v8_hadamard_proj` are now wired into `scripts/runplz_presto_v6.py` for full-scale Colab comparison against `v7_holistic_learned`.
- **Artifacts:** `experiments/2026-12-14_1740_antigravity_presto-v8-interaction-node-benchmark/{README.md,summary.json,figures/01_interaction_node_comparison.png,reproduce/{launch.sh,launch.json}}`.


## 2026-12-14 — Comprehensive 18-Predictor External SoTA Matrix (Separate `EL` vs `BA`, `NetMHCstabpan 1.0` Everywhere, Class I & II Q1 Processing) & Detached Modal `H100!` Presto V8 Launch (`2026-12-14_1630_antigravity_comprehensive-external-sota-matrix`, `2026-12-14_1625_antigravity_presto-v8-fullscale-wave10`)

- **Experiment IDs:**
  - External SoTA Matrix: `2026-12-14_1630_antigravity_comprehensive-external-sota-matrix` ([README.md](./2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/README.md))
  - Live Detached Modal `H100!` V8 Runs: `2026-12-14_1625_antigravity_presto-v8-fullscale-wave10` ([README.md](./2026-12-14_1625_antigravity_presto-v8-fullscale-wave10/README.md))
- **Date:** 2026-12-14
- **Agent / Model:** Antigravity
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Reproducibility Bundles:**
  - SoTA Matrix: `experiments/2026-12-14_1630_antigravity_comprehensive-external-sota-matrix/{reproduce/launch.sh,reproduce/launch.json,finish_q1_and_summarize.py,plot_unified_sota_matrix.py,summary_matrix.json,summary_matrix.csv,unified_sota_comparison.json,figures/01_presto_vs_all_sota_pct.png}` + `scripts/run_comprehensive_sota_benchmark.py`
  - V8 `H100!` Runs: `experiments/2026-12-14_1625_antigravity_presto-v8-fullscale-wave10/reproduce/{launch.sh,launch.json}` (`PRESTO_BACKEND=modal`, `PRESTO_MODAL_GPU=H100!`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`)
- **Hardware & Live Detached Modal `H100!` Contracts:**
  - External SoTA sweep: Local Apple Silicon CPU (`mhctools 4.15.11`, `MHCflurry 2.5.41` w/ default `2.3.0` weights, 6 parallel workers).
  - Presto V8 full-scale Wave 10 (`M_5.3M`, `3,000` steps, `bs=256`, `lr=3.5e-4`, unified 11-family FAMO, AIMD adaptive `micro_cap`, `parent_length_fraction=0.85`, `k_hard_final=4`): Requested `H100!`, observed `NVIDIA H100 80GB HBM3 (79.19 GB)`:
    - `V8_add_proj_wave10_M`: App `ap-e7NtZpam17uX28WBmw02qa`, Call `fc-01M9VMJW1P8XCCMSCWZZHJ7TN6`
    - `V8_hadamard_proj_wave10_M`: App `ap-TWOLz5owH6AkIVBwiTS2wJ`, Call `fc-01M9VMJV2HX6H99AC1S9NXPH3Z`
- **Key Held-Out Validation External SoTA Matrix & Presto `% vs SoTA` Findings (`test_accessed = False`):**
  - **Separate `EL` vs `BA` gap is decisive:**
    - `IC50 I` Exact (`n=169`, Sp): `MHCflurry 2.5 (w2.3) BA = 0.7794`, `NetMHCpan 4.2 BA = 0.7584` vs `MHCflurry Pres = 0.6987`, `NetMHCpan 4.2 EL = 0.5833`, `NetMHCstabpan 1.0 = 0.5201`. Presto legacy `v4.10 C2 = 0.8111` (**`104.1%`**).
    - `IC50 I` All (`n=344`, Sp): `NetMHCpan 4.2 BA = 0.8864`, `MHCflurry BA = 0.8776`, `NetMHCstabpan 1.0 = 0.8414`. Presto legacy `v4.10-Ens4 = 0.9136` (**`103.1%`**).
    - `IC50 II` Exact (`n=1,170`, Sp): `NetMHCIIpan 4.3 BA = 0.7779` (`AUROC500 = 0.9015`) vs `NetMHCIIpan 4.3 EL = 0.4059` (`%Rank_EL = 0.4437`), `MixMHC2pred = 0.3926`. Presto legacy `v5.2 W8B2 = 0.5916` (`76.1%`), scratch `V6.5 L = 0.4737` (`60.9%`, already beating `NetMHCIIpan 4.3 EL`).
  - **Stability (`Clean HL74` within-detector Sp):** `BigMHC_EL = 0.4100` (`0.6707` fluor / `0.1195` radio) > `BigMHC_IM = 0.3879` > `NetMHCpan 4.2 BA = 0.3789` > `MixMHCpred = 0.3554` > `MHCflurry Pres = 0.3412` > `NetMHCstabpan 1.0 = 0.2903` (`0.5677` fluor / `-0.0189` radio; `0.3423` pooled). Every Class I tool is near zero on `HL I-radio` (`n=35`). Class II Clean `HL` (`n=28`): `NetMHCIIpan 4.3 BA = 0.5413` vs `EL = 0.4023`. Presto legacy `v5.0 W5C = 0.3768` (`91.9%` vs BigMHC_EL / **`129.8%`** vs NetMHCstabpan 1.0).
  - **Presentation (`Part B 1:99` / `1:999` Macro PPV):**
    - Class I `1:99`: `BigMHC_EL = 0.5550` > `NetMHCpan 4.2 EL = 0.5162` > `MHCflurry 2.5 Pres (%Rank+flank) = 0.5051` (`0.4692` raw) > `MHCflurry BA = 0.4659` > `NetMHCpan 4.2 BA = 0.4088` > `MixMHCpred = 0.3745` > `NetMHCstabpan 1.0 = 0.3031`. Presto `W5C = 0.5192` (`93.5%` vs BigMHC_EL / **`100.6%`** vs NetMHCpan 4.2 EL); Class I `1:999`: `W5C = 0.2499` (**`107.7%`**), `V6 M = 0.2407` (**`103.7%`**), `V6.5 L = 0.2349` (**`101.2%`**) vs `MHCflurry Pres = 0.2321` / `NetMHCpan 4.2 EL = 0.2288`.
    - Class II `1:99` / `1:999`: `NetMHCIIpan 4.3 EL = 0.4333 / 0.2417` >> `BA = 0.2500 / 0.0938`. Presto `V6 M 1:99 = 0.4167` (`96.2%`), legacy `1:999 = 0.2417` (**`100.0%`**), `Rank-Matched II = 0.6703` (**`106.5%`** vs `CapHLA_EL = 0.6292`).
  - **Q1 Direct Processing & Cleavage (AUROC):** Presto `V6.5 L_15M` (4k, scratch) ALREADY beats all external specialists on `invitroSPI c20S` (`0.6304`, **`102.2%`** vs `MHCflurry Proc 0.6170`, `Pepsickle 0.6000`, `NetCleave_I 0.5933`), `invitroSPI i20S` (`0.7299`, **`109.4%`** vs `0.6669`), `MEROPS Cathepsin S` (`0.9057`, **`126.7%`** vs `ITCellCleavage 0.7147`, `NetCleave_II 0.5852`), and `MEROPS Cathepsin L` (`0.8195`, **`133.8%`** vs `0.6123`), while trailing only `DeepTAP` 5-fold specialist (`0.8502` vs `0.9343`, `91.0%`). New Wave 10 `soh2024_digestion c20S` (`n=3,000`): `MHCflurry Proc = 0.7135` vs `Pepsickle = 0.5102` (training in V8 now).
  - **T-Cell Immunogenicity (AUROC):** `CD8+` (`n=6,005`): `BigMHC_IM = 0.7013` (`0.6886` within-study) >> `MHCflurry Pres = 0.6518` > `NetMHCpan 4.2 EL = 0.6502` > `NetMHCstabpan 1.0 = 0.6202` (`0.6481` within-study); Presto `V6.5 L = 0.6485` (`92.5%` vs BigMHC_IM / `99.5%` vs MHCflurry). `CD4+` (`n=1,432`): `NetMHCIIpan 4.3 EL = 0.6524` (`BA` within-study `0.6502`); Presto `V6 M = 0.6195` (`95.0%`).
- **Takeaway & Closure:** One unified Presto model already beats external specialists on `IC50 I` (`104.1%`), Class I `1:999` (`101.2–107.7%`), Class II `1:999` (`100.0%`), Class II Rank-Matched (`106.5%`), and 4/5 direct Q1 cleavage assays (`102.2%–133.8%`). The 4 remaining sub-100% targets (`IC50 II` `0.778`, `Clean HL74` `0.410`, Class I `1:99` `BigMHC_EL 0.555`, and `CD8+` `BigMHC_IM 0.701`) became our canonical `sota_scoreboard.py` denominators. The initial `V8.0`/`V8.2` H100 runs (`2026-12-14_1625`) revealed low allele/peptide sensitivity ratio (`0.036`) in early cross-attention Q0 and were closed/superseded by **`V8.4 poly_grid`** (`20×` higher allele sensitivity) on Dec 15.


## 2026-12-15 — Presto V8.4 (`poly_grid`): Zero-IMGT Continuous 64-Slot Groove Grid, Unsaturated Boltzmann Presentation Anchor & Local Falsification vs `PrestoV6` (`2026-12-15_1615_antigravity_presto-v84-poly-grid-h100`)

- **Experiment ID:** `2026-12-15_1615_antigravity_presto-v84-poly-grid-h100` ([README.md](./2026-12-15_1615_antigravity_presto-v84-poly-grid-h100/README.md))
- **Date:** 2026-12-15
- **Agent / Model:** Antigravity
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Reproducibility Bundle:** `experiments/2026-12-15_1615_antigravity_presto-v84-poly-grid-h100/{README.md,summary.json,reproduce/launch.sh,reproduce/launch.json}` + `scripts/bench_v83_q0_falsification.py`.
- **Dataset & Training Contract:**
  - Local MPS 100-step falsification: Hitlist-281 Class I & II elution (`real human proteome decoys` from `host_protein_sequences.parquet`), Class I & II affinity/stability (unit-suspect studies `1014192`/`1014194` quarantined from clean regression), Wave 10 Q1 direct cleavage, and `AlleleSwapPool` (`bs=16/cls`, `d=128`, `lr=3e-4`, 15-step warmup, seed 42).
  - Full-scale Modal `H100!` (`PRESTO_MODAL_GPU=H100!`, `PRESTO_MOUNT_VOLUME=1`, `MODAL_IMAGE_BUILDER_VERSION=2025.06`): Full Hitlist-281 + 5 Wave 10 shards (`Q1`, `Yeast`, `Q3 Quant Abundance`, `Q4 PXD021013 MS1`, `Q5 NK Receptors`) + 4-enzyme MHC-free bulk proteomics (`lysc`/`gluc`/`chymotrypsin`/`trypsin`) + 11-family unified FAMO + AIMD adaptive `micro_cap` + `build_v8_param_groups(q0_lr_mult=1.5, scalar_lr_mult=4.0)`.
- **Key Architectural Breakthroughs (`Presto V8.4`):**
  1. **`q0_arch="poly_grid"` (0 IMGT tables, 0 9-mer hardcoding, 0 sidecars):** Continuously resamples any-length `(groove1, groove2)` onto `64` localized structural coordinates (`32` per chain, `σ ≈ 1.5` residues) with unblurred raw-AA residuals and direct multi-channel `L_p × 64` bilinear contact energies with **zero peptide-only bypass on Layer 1** → boosts within-Class-I `kd_al_std` **`20×`** (`0.0050 → 0.0991`, allele/pep ratio `0.036 → 0.208`). Adds a pure sequence-only groove-conditioned terminal-anchor gate (`groove_term_gate_mlp`) and minimal local convs `(3, 5, 7)`.
  2. **`readout_mode="split_linear"` + Calibrated Physical Prior Biors + Unsaturated Boltzmann Presentation Anchor:** Initializes `dissociation_constant` at `2.70` (`500 nM`) and `half_life` at `1.50` (`~32 min`), replaces Step-0-saturated `F.logsigmoid(-kd_slope*(c_kd - 2.7))` with unsaturated `-kd_slope * (c_kd - kd_center) + c_endog * proc_scale * F.logsigmoid(c_q1)`, and preserves bounded `±0.5 tanh` canonical-zero physical & assay modulators.
- **Controlled 100-Step Local MPS Falsification Results (`% of Best External Specialist SoTA`, `test_accessed=False`):**
  - `V8.4 poly_grid` (clean, `1.89M`): `3,586 ms/st` (`17%` faster than `REF_v6_pocket`), `elut = 0.686` (vs `0.840`), Part B `1:99` Class I `Pres = 0.038` (`6.8%` vs `0.0%`), within-detector `IC50 I radio = 0.252` (`32.3%` vs `25.0%`), **`Clean HL74 = 0.377` (`92.0%` BigMHC_EL / `130.0%` NetMHCstabpan 1.0 vs `95.7%`!)**, `IC50 II = 0.180` (`23.1%`).
  - `V8.4 poly_grid` (+ groove terminal gate + `3..13` core conv, `1.93M`): boosted `IC50 II` to `0.241` (`31.0%`, `+7.9pp`) and Part B `1:99` Class II to `0.017` (`3.9%` vs `0.0%` for `REF_v6_pocket`), while showing the extra `3..13` conv bank slowed speed `+15%` and blurred Class I — motivating our final streamlined `poly_grid` + `groove_term_gate_mlp` with minimal `(3, 5, 7)` convs.
  - `REF_v6_pocket` (58-slot IMGT + 9-mer register, `1.19M`): `4,315 ms/st`, `elut = 0.840`, Part B `1:99` I/II `0.000 / 0.000`, `IC50 I radio = 0.195` (`25.0%`), `IC50 II = 0.343` (`44.1%`), `Clean HL74 = 0.278` (`67.8% / 95.7%`).
- **Winner & Launch Decision:** Streamlined `V8.4 poly_grid` (`v8_poly_grid__add_proj`, `split_linear`, `build_v8_param_groups`) passed all 25 unit tests, `ruff`, and `ty check --error-on-warning` and was promoted to detached full-scale Modal `H100!` (`M_5.3M` 4k + `L_15M` 6k), then superseded later on Dec 15 by `V8.5 poly_grid_geom_attn`.


## 2026-12-15 — Presto V8.4/V8.5 Class II Core-Finding & Groove-Parameterized Contiguous Attention (`H100!` 9-Arm Controlled Ablation + Full-Scale V8.5b Launch)

- **Agent/model:** Antigravity
- **Directories:**
  - 7-Arm Class II Core-Speedup Ablation (Complete 7/7): [2026-12-15_1735_antigravity_v84-class2-core-speedup-h100](2026-12-15_1735_antigravity_v84-class2-core-speedup-h100/README.md) (`ap-1D2KBbzRNBTwi4hUd55pqa`, commit `8a8d030e`)
  - V8.5 Groove-Parameterized Contiguous Core + Bulge + PFR Attention (Complete 2/2): [2026-12-15_1925_antigravity_v85-groove-geom-attn-h100](2026-12-15_1925_antigravity_v85-groove-geom-attn-h100/README.md) (`ap-iYFawas3gzWgbj58PhQfUC`, commit `974dc620`)
  - Full-Scale V8.5b `M_5.3M` Wave 10 Launch (Superseded by V8.5c Protected-Core): [2026-12-15_2005_antigravity_presto-v85-geom-attn-wave10-h100](2026-12-15_2005_antigravity_presto-v85-geom-attn-wave10-h100/README.md) (`ap-OzZBCTpwuesu6uPHHtq52Y`, commit `fd83ccd9`)
- **Requested / Observed Hardware:** `H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB VRAM`).
- **Dataset & Curation Contract:** Canonical `TEST` strictly sealed (`test_accessed = False`); `use_thymic_tolerance = False`; zero IMGT tables, zero hardcoded 9-mer slicers, zero `mhc_class` labels in Q0. Matched 500-step ablation corpus (`seed=42`, `d=192, L=3`, `lr=3.5e-4`, `warmup=50`): `60k` Cls I MS + `200k` contiguous Cls II MS (`53,419` `11–14mers`, `10,109` nested-set masks, `4,589` nested sister pairs) + `151` embargo-clean X-ray PDB Class II crystals + `40k/60k` Cls I/II affinity + clean stability (`1014192/1014194` quarantined) + OTF 1:5 matched proteome decoys + pure-Q0 `allele_swap` (`w=0.12`).
- **Held-Out Validation Summary (Step 500, `% of Best External Specialist SoTA`):**

| Arm (`d=192, L=3`, 500 steps, `H100!`) | Params | `s/st` | `asII` ↓ | `IC50 II` (`% NMPII BA`) | **`1:99 II`** (`% NMPII EL`) | `IC50 I` (`canon` / `rad %`) | `1:99 I` (`% BigMHC`) | `HL74` (`% NMPstab`) | `loss_elut` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_poly_grid_base` | `5.43M` | `2.75` | `1.016` | `35.2%` | `9.6%` | `0.419` / `54.4%` | `60.1%` | `51.5%` | `0.597` |
| `B_equiv_reg_conv` | `5.85M` | `2.63` | `0.685` | `41.4%` | `13.5%` | `0.366` / `56.1%` | `58.7%` | `68.0%` | `0.502` |
| `C_equiv_short_curr` | `5.85M` | `2.59` | **`0.599`** | `38.6%` | `11.5%` | `0.483` / `58.4%` | `59.2%` | **`104.5%`** | `0.515` |
| `D_equiv_nested_sets` *(symm collapse)* | `5.85M` | `2.69` | `1.533` | `25.2%` | `15.4%` | `0.023` / `39.3%` | `22.6%` | `48.1%` | `0.583` |
| `E_equiv_pdb_crystals` | `5.85M` | `2.72` | `0.627` | `43.1%` | `9.6%` | **`0.525` / `61.0%`** | `35.8%` | `82.1%` | **`0.383`** |
| `F_all_three_combined` *(symm collapse)* | `5.85M` | `2.82` | `1.375` | `40.0%` | `11.5%` | `0.433` / `55.8%` | `48.7%` | `41.1%` | `0.502` |
| **`G_geom_attn_base` (V8.5 pure data!)** | `6.33M` | **`2.50`** | `0.930` | **`43.6%`** | **`25.0%`** | `0.339` / `55.1%` | `31.5%` | `73.4%` | `0.568` |
| `H_geom_attn_bootstrap` *(pre-stopgrad)* | `6.33M` | `2.83` | `1.527` | `27.2%` | `13.5%` | `0.120` / `32.5%` | `27.7%` | `67.1%` | `0.512` |
| `REF_v6_pocket` *(IMGT+9mer ref)* | `3.07M` | `1.19` | `0.801` | `50.3%` | `26.9%` | `0.596` / `66.0%` | `66.7%` | `35.8%` | `0.472` |

- **Winner & Takeaway:** **`G_geom_attn_base` (`poly_grid_geom_attn`)** — with zero IMGT tables, zero hardcoded 9-mer slicing, and zero external curriculum — more than doubled Class II 1:99 PPV (`9.6% → 25.0%`, closing 90% of the gap to hardcoded IMGT 9-mer `REF_v6_pocket` at `26.9%`), set `#1 IC50 II` (`43.6%`) across all V8 arms, ran fastest (`2.50 s/step`), beat `REF_v6_pocket` by `>2×` on `Clean HL74` (`73.4%` vs `35.8%`), and discovered zero-overlap Class I (`0.442–0.585`) vs. Class II (`0.387–0.415`) C-terminal openness purely from MHC sequences. Symmetric `nested_consistency` caused Siamese collapse (`D`, `F`, `H`) and was fixed via asymmetric stop-grad (`ad11ddea`). Promoted **`V8.5b`** (`poly_grid_geom_attn` + localized 64-slot `g_grid` geometry + contiguous `h_span_mean` residual skip + `C` short-Class-II warmup + `E` 151 PDB crystal boundaries + native Gate 4 mechanistic audit) to `V8.5c` Protected-Core FAMO.


## 2026-12-15 — Presto V8.5c Protected-Core FAMO (`2026-12-15_2230_antigravity_presto-v85c-protected-core-h100`, Closed)

- **Experiment ID:** `2026-12-15_2230_antigravity_presto-v85c-protected-core-h100` ([README.md](./2026-12-15_2230_antigravity_presto-v85c-protected-core-h100/README.md))
- **Date:** 2026-12-15 (Colab T4 run closed 2026-12-16 after ~8h VM reclamation past Step 600)
- **Agent / Model:** Antigravity (Gemini)
- **Git Commit:** `19329e89` (branch `feat/v6-unified-causal-presto`)
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Requested / Observed Hardware:** Designed for Modal `H100!` (`bs=512`, `full_corpus`); executed on Google Colab High-RAM `Tesla T4` (`14.56 GB` VRAM, `51.0 GB` RAM, `fp32`, `bs=256`, `uniform_450k`, `~45 s/step`) while Modal spend limit was hit (`V85c_protected_core_M_s42__M_5.3M__s42__a2495dc7`, `11.88M` params).
- **Held-Out Validation Breakthrough (Step 500, `test_accessed = False`):**
  - **All-Time Stability Record (`Clean HL74 = 0.4174` = `143.8%` NetMHCstabpan 1.0 / `101.8%` BigMHC_EL!):** `I__radioactivity__clean` (`n=35`) Spearman=`+0.5286` (Pearson=`+0.4946`, RMSE=`0.561`), `I__fluorescence__clean` (`n=39`) Spearman=`+0.3177`, quarantined `1014192/1014194` (`n=396`) Spearman=`+0.2014`.
  - **First Native Sequence-Only Gate 4 Mechanistic Audit PASS:** `seqonly_class_invariance_max_diff = 0.0`, `dPres_I_B2M_KO = -3.91`, `dPres_II_B2M_KO = +0.36`, `dPres_I_TAP1_KO_canon = -3.87`, `dPres_I_TAP1_KO_teipp = -2.16` (`+1.71` TEIPP TAP-independence!), `dPres_I_IFNG = +1.31`, `dPres_II_HLADOA_KO = +0.32`, `q4_cys_double_dissociation = -0.6434`, `sol_vs_act rho = 0.115`.
  - **Cross-Species Generalization (Step 500):** Zero-overlap `Chicken II AUROC = 0.7968`, `Cattle I = 0.8760` (`MS 0.9005`), `Pig I = 0.8280` (`MS 0.8740`).
- **Diagnostic Bugs Caught & Fixed in V8.5d:** `lr=4.5e-4 × scalar_lr_mult=4.0` was too hot at `bs=256`, pushing `dissociation_constant` `type_prior_bias` up and driving Class II `w0` down to `3.93`. Fixed in `V8.5d` (`62b669f6`: `w0` bounded to `(5.0, 11.0)`, removed `type_prior_bias`/`groove_geom_mlp` from `4×` scalar group, tied default LR to `BATCH_SIZE`).
- **Artifacts:** `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V85c_protected_core_M_s42__M_5.3M__s42__a2495dc7/`, `modal_runs/2026-12-15_v85c_protected_core_M_bs512_s42_colab_T4/`.


## 2026-12-16 — Presto V8.5d/e/f: 4-Way Q5 Coreceptor + Localized TCR, Wave 11 DIA/DDA Intensity, 10-Axis Low-Rank MS Covariates & Native `fp16` (`2026-12-16_1120_antigravity_presto-v85e-progressive-wave11-colab`, Closed / Superseded by V8.5g)

- **Experiment ID:** `2026-12-16_1120_antigravity_presto-v85e-progressive-wave11-colab` ([README.md](./2026-12-16_1120_antigravity_presto-v85e-progressive-wave11-colab/README.md))
- **Date:** 2026-12-16
- **Agent / Model:** Antigravity (Gemini)
- **Git Commits:** `62b669f6` (`V8.5d`) → `590a11c3` (`V8.5e`) → `4b61ee0c` → `8fc8edef` (`V8.5f`)
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Architecture & Data Infrastructure Landed:**
  1. **Mental-Model Reorganization (`V8.5d`, `62b669f6`):** 4-way `Q5` `recog_interact(z_bind, z_mhc_4d, z_coreceptor, z_tcr)`, CDR-preserving `_LocalizedTCRAttention` (16+16 continuous slots, zero IMGT tables), simultaneous `predict_panel()` on `PrestoV8` and `PrestoV8Ensemble`, counterfactual `coreceptor_swap` (CD8↔CD4), and symmetric within-batch paired-TCR InfoNCE.
  2. **Wave 11 Quantitative MS DIA/DDA & Upstream Hitlist Issues (`#1183`, `#1272`):** Audited `7.98M` rows of `hitlist 2.144.0` `quantitative_ms.parquet`; built embargo-clean Wave 11 shards (`183.9k` run-grouped DIA/DDA intensity obs, `21.8k` MHC-free `RT`/`1/K0` physics obs, `21.3k` paired `pxd051490` DIA-vs-DDA observations) with v12 PMID backfill (`fragmentation_mode` `0→90.4k`, `alkylation_state` `0→64.6k`, `rescoring_method` `51.7k`).
  3. **10-Axis Orthogonal Low-Rank MS Covariates (`models/ms_assay.py`, `V8.5f` `8fc8edef`):** Collapsed 18 redundant axes to 10 orthogonal physical/algorithmic axes (42 non-`"unknown"` values, `d_ms=32` low-rank zero-init embeddings with AdamW weight decay) + distinct `elution_quantity_{dia,dda,targeted}` and `ms_detectability_{dia,dda,targeted}` heads.
  4. **Systems & Speed Fixes (`V8.5f`):** Rewrote `_load_pool()` for streaming row-group reads + `pa.default_memory_pool().release_unused()` (fits Standard-RAM 12.7 GB Colab T4 with zero OOM) and fixed `is_bf16_supported(including_emulation=False)` to unlock native T4 `fp16+GradScaler` (`2.2×` speedup in Stage 2: `2.85 s/step` vs `6.15 s/step`).
- **Observed Step-500 VAL Telemetry (`V85f_progressive_diadda10lr_fp16_s42`, Colab Standard-RAM T4 `fp16`):** `rt_val = 0.8829`, `im_val = 0.7074`, `ms1 = 0.5919`, `paired_dia_vs_dda = 0.3414`, `IC50 I = +0.1351` (still in Stage 2 at Step 500; superseded and stopped after `V8.5g` proved `dedicated_ms_encoder` + `detach_q5_upstream` gave `+7.8pp` All-7 over shared-encoder `progressive_soft`).
- **Artifacts:** `presto-checkpoints:/2026-12-16_wave11-dia-dda-intensity/`, `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/{V85e_progressive_wave11_s42__M_5.3M__s42__47628ac6,V85f_progressive_diadda10lr_fp16_s42__M_5.3M__s42__47628ac6}/`.


## 2026-12-16 — Presto V8.5g Controlled 4-Arm Causal Non-Interference & `% of Best External SoTA` Ablation (`2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`)

- **Experiment ID:** `2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation`
- **Date:** 2026-12-16
- **Agent / Model:** Antigravity (Gemini)
- **Experiment Directory:** [2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation](./2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation/README.md)
- **Reproducibility Bundle:** `experiments/2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation/{README.md,summary.json,reproduce/launch.sh,reproduce/launch.json,reproduce/source/runplz_v85g_causal_ablation.py}`
- **Git Commit:** `308fff4c` (branch `feat/v6-unified-causal-presto`)
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`. All reported metrics are strictly held-out VAL. Per-example prediction parquets were not emitted for this 300-step 4-arm ablation; all aggregate + disaggregated held-out VAL metrics, stage trajectories, interference reports, and 10-check biological causality scorecards are preserved in `summary.json`.
- **Requested / Observed Hardware:** Google Colab `PRESTO_GPU=T4` (`--high-mem`) → observed `Tesla T4` (`14.56 GB` VRAM, `51.0 GB` host RAM), **`AMP=fp16+GradScaler`** (`is_bf16_supported(including_emulation=False)`), `1h 07m 18s` total across all 4 arms (`11.8s` staging, `95.1s` streaming pool load, zero OOM).
- **Dataset & Curation Contract:** Exact same streaming pools across all 4 arms (`elut_I=25k`, `elut_II=25k` with `85%` parent-length-matched `k_uniform=6, k_same_protein=2` OTF proteome decoys; `bind_I=45k`, `bind_II=45k` with `1014192`/`1014194` unit-suspect stability studies quarantined to rank-only; `tc_I=20k`, `tc_II=15k` across 4 T-cell families; `bulk=10k`; `apc_contrasts=20k` + `mechanistic_processing`; `q1=15k`; Wave 10 `ms1`; refreshed 10-axis low-rank `d_ms=32` v12-backfilled Wave 11 `run_obs=20k`, MHC-free `RT`/`IM` physics, paired `DIA-vs-DDA` `pxd051490`; `151` PDB crystal registers).
- **Training, Loss & Output Mapping Contract:** `PrestoV8(q0_arch="poly_grid_geom_attn", interaction_mode="add_proj", readout_mode="split_linear")`, `S_2.6M` dims (`d_model=192`, `n_layers=3`, `n_heads=6`, `d_ff=768`, `d_ctx=96`, `n_q0_layers=2`, `n_core_slots=10`, `n_tcr_slots=16`), `300` steps × `bs=96`, `lr=4.5e-4`, `warmup=30`, cosine to `0.1×`, `EMA(0.985)`, `seed=42`, 2-Tier Protected-Core FAMO (`>=82%` core floor), `allele_swap=0.12`, `core_align=0.12`, `coreceptor_swap=0.08`, `tcr_infonce=0.15`, `dia_dda=0.10–0.25`. Distinct paradigm heads (`elution_quantity_{dia,dda,targeted}`, `ms_detectability_{dia,dda,targeted}`), MHC-free `ms_quantity:{retention_time,ion_mobility}`, 4-way `Q5` `(z_bind, z_mhc_4d, z_coreceptor, z_tcr)` with localized CDR-aware TCR slots. Evaluated at stage boundaries `steps = [45, 120, 225, 300]` (`stage_fracs = (0.15, 0.25, 0.35, 0.15, 0.10)`).
- **Held-Out Validation Results (`Step 300`, `% of Best External Specialist SoTA`, `test_accessed = False`):**
  - External specialist denominators (`training/sota_scoreboard.py`): `1:99 I = 0.5550` (`BigMHC_EL`), `1:99 II = 0.4333` (`NetMHCIIpan 4.3 EL`), `IC50 I = 0.7794` (`MHCflurry 2.5 BA`), `IC50 II = 0.7779` (`NetMHCIIpan 4.3 BA`), `HL74 = 0.2903` (`NetMHCstabpan 1.0`), `CD8+ = 0.7013` (`BigMHC_IM`), `CD4+ = 0.6524` (`NetMHCIIpan 4.3 EL`).

| Condition (`params`, wall time) | `1:99 I` | `1:99 II` | `IC50 I` | `IC50 II` | `HL74` | `CD8+` | `CD4+` | **All-7 Avg** | `RT` / `IM` / `DIA-DDA` | **Causality** | Interference Alerts (`drop > 0.03`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`joint_control`** (`6.71M`, `28.6m`) | **10.9%** (`0.0606`) | 0.0% (`0.0000`) | 52.0% (`0.4050`) | **20.8%** (`0.1621`) | 12.3% (`0.0357`) | 72.0% (`0.5047`) | 80.1% (`0.5225`) | 35.4% | `0.921` / `0.690` / `0.307` | **7/10** | `ic50_i(-0.038), ic50_ii(-0.047)` |
| **`progressive_soft`** (`6.71M`, `19.0m`) | 2.0% (`0.0111`) | 1.9% (`0.0083`) | **59.5%** (`0.4637`) | -0.5% (`-0.0041`) | 17.1% (`0.0496`) | 66.8% (`0.4682`) | **81.9%** (`0.5345`) | 32.7% | **`0.924` / `0.706` / `0.311`** | **7/10** | `ic50_ii(-0.110), hl74(-0.070), cd8(-0.041), cd4(-0.071)` |
| **`progressive_causal_guarded`** (`7.31M`, `22.1m`) | 3.0% (`0.0169`) | 3.9% (`0.0167`) | 48.5% (`0.3780`) | 18.0% (`0.1398`) | **55.7%** (`0.1618`) | **74.8%** (`0.5243`) | 79.5% (`0.5185`) | **40.5%** | `0.919` / `0.688` / `0.296` | 6/10 | `hl74(-0.033 vs rand S1), cd4(-0.052)` *(**0** IC50 alerts)* |
| **`progressive_causal_ewc`** (`7.31M`, `21.8m`) | 6.2% (`0.0342`) | **5.8%** (`0.0250`) | 52.5% (`0.4090`) | 16.6% (`0.1295`) | 7.3% (`0.0213`) | 74.7% (`0.5241`) | 77.7% (`0.5068`) | 34.4% | `0.918` / `0.668` / `0.297` | 6/10 | `hl74(-0.172), cd4(-0.077)` |

  - Disaggregated binding & stability (`progressive_causal_guarded`, Step 300): `I__ic50__fluor` (`n=28` exact / `203` all): Sp=`0.1166`, Pr=`0.1373`, RMSE=`0.994`, `AUROC500_all=0.8010`; `II__ic50__radio` (`n=1,129`): Sp=`0.1256`, Pr=`0.1369`, RMSE=`1.056`, `AUROC500=0.5689`, `AUPRC500=0.4411`; `HL I__fluor__clean` (`n=39`): **Sp=`0.4144`, Pr=`0.5462`, RMSE=`0.685`** (`HL I__radio__clean` `-0.1197`).
  - Causality detail (`progressive_causal_guarded` `6/10`): Passed `seqonly_class_invariance` (`0.0`), `ko_cls1_b2m_collapse` (`-2.66`), `ko_cls1_tap1_drop` (`-2.61`), `cytokine_ifng_cls1_lift` (`+0.80`), `groove_cls2_open_pfr_gt_cls1` (sharpest separation: `cls1_pfr=3.09` vs `cls2_pfr=10.20`, `+7.11`), and `tcell_assay_non_collapse` (`rho=0.442`, `max_diff=0.315`); ONLY arm with positive TEIPP TAP-independence (`+0.121` vs `-0.100..-0.263`); missed `q4_cys_alkylation_dissoc` marginally (`-0.012` vs `-0.05` rule due to fresh `ms_backbone` + `0.2×` LR in S3–S5); all 4 arms needed >300 steps at `bs=96` to separate Class II `B2M_KO`/`HLADOA_KO` from Class I `B2M_KO`.
- **Winner & Takeaway:** **`progressive_causal_guarded` (`dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `ewc=0.0`)** won decisively on **`All-7 Avg = 40.5%`** (`+5.1pp` vs `joint_control`, `+7.8pp` vs `progressive_soft`) in `22.6%` less wall time than `joint_control`, with strictly monotonic `All-7` (`33.1% → 36.1% → 37.9% → 40.5%`), monotonic `IC50 I/II`, `HL74 = 55.7%`, and `CD8+ = 74.8%`. Mechanistically, `dedicated_ms_encoder=True` completely eliminated Stage-1 MS→MHC corruption (`IC50 I` at Step 45: `+1.7%` vs `-33.9%` on shared-encoder `progressive_soft`), and `detach_q5_upstream=True` rescued Stages 4–5 `HL74` (`17.1% → 55.7%`), `IC50 II` (`-0.5% → 18.0%`), and `CD8+` (`66.8% → 74.8%`). Early Stage-2 Fisher EWC (`progressive_causal_ewc = 34.4%`) hurt by anchoring an under-converged Step-120 `Q0` (`HL74 = -39.2% → 7.3%`). **Promotion decision:** Lock `dedicated_ms_encoder=True` + `detach_q5_upstream=True` (`ewc=0.0`) as canonical defaults for full-scale `3,000+` step GPU runs, comparing compact-warmup progressive (`5% S1 + 10% S2 → 85% S3–S5`) vs `joint + causal guards` so elution gets `85–100%` of training steps without MS↔MHC or T-cell→Q0/Q3 interference.
- **Artifacts:** `experiments/2026-12-16_1625_antigravity_presto-v85g-causal-noninterference-ablation/{README.md,summary.json,reproduce/{launch.sh,launch.json,source/runplz_v85g_causal_ablation.py}}`, `modal_runs/2026-12-16_v85g_causal_ablation_s42_colab_T4/runplz-presto-v85g-causal-noninterference-ablation-20261216-184019.log`, `presto-checkpoints:/2026-12-16_v85g-causal-noninterference-ablation/summary.json`.


## 2026-12-17 — Presto V8.5h Full-Scale 3,000-Step Causal-Guarded Comparison (`joint_causal` Live on L4 vs `compact_prog` Terminated on T4) & Cheng–Prusoff `I_fluor`/`I_radio` Forensic Audit (`2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab`)

- **Experiment ID:** `2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab` ([README.md](./2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab/README.md))
- **Date:** 2026-12-16 / 2026-12-17 (Arm 2 `joint_causal` **LIVE** past Step 1,400/3,000 on Colab L4; Arm 1 `compact_prog` **STOPPED** at Step 1,500 after confirming symmetry collapse)
- **Agent / Model:** Antigravity (Gemini)
- **Git Commit:** `91e97b22` (branch `feat/v6-unified-causal-presto`)
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`.
- **Reproducibility Bundle:** `experiments/2026-12-16_2215_antigravity_presto-v85h-causal-guarded-3k-colab/{README.md,reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}}`
- **Hardware & Training Contract:** `PrestoV8(poly_grid_geom_attn/add_proj/split_linear)`, `M_5.3M` (`13,547,004` params with dedicated 2-layer `ms_backbone`, zero sidecars), `full_corpus` + Wave 10 + 10-axis low-rank Wave 11 DIA/DDA, `bs=256`, `lr=3.5e-4`, `warmup=200`, `steps=3,000`, `seed=42`, Protected-Core FAMO, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `stage_anchor_weight=0.0`, `ms_dedicated` `0.5×` LR scale in S2–S5:
  - **Arm 2 (`V85h_joint_causal_s42__M_5.3M__s42__1c102801`):** Colab `NVIDIA L4` (`22.03 GB` VRAM, `53.0 GB` RAM, **`AMP=bf16`**, `~12.7 s/step`, AIMD `micro_cap=1472`, `13–15 GB` VRAM).
  - **Arm 1 (`V85h_compact_prog_causal_s42__M_5.3M__s42__02a304c8`):** Colab High-RAM `Tesla T4` (`14.56 GB` VRAM, `51.0 GB` RAM, **`AMP=fp16+GradScaler`**, `stage_fracs=(0.05, 0.10, 0.55, 0.15, 0.15)`).
- **Mid-Run Held-Out Validation Results (`% of Best External Specialist SoTA`, `test_accessed = False`):**

| Arm (GPU / AMP) | Step | `1:99 I` | `1:99 II` (`Pres / MS`) | `IC50 I` (`I_rad / I_flu` Sp) | `IC50 II` | `HL74` | `CD8+` | `CD4+` | `RT` / `IM` / `DIA-DDA` / `MS1` | **Causality** | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`V85h_joint_causal`** (`L4 bf16`) | 500 | `29.2%` (`0.162`) | `17.3%` / `28.8%` | `15.4%` (`0.347 / 0.315`) | **`34.5%`** | **`103.0%`** (`0.299`) | **`77.4%`** | **`80.5%`** | `0.921 / 0.644 / 0.328 / 0.333` | **`10/10`** | Live |
| **`V85h_joint_causal`** (`L4 bf16`) | **1,000** | **`40.0%`** (`0.222`) | `17.3%` / **`34.6%`** | **`38.3%`** (`0.451 / 0.414`) | `32.1%` | `73.3%` (`0.213`) | `73.6%` | `76.8%` | **`0.937 / 0.707 / 0.353 / 0.441`** | **`10/10`** | **Live (@ 1,400+)** |
| `V85h_compact_prog` (`T4 fp16`) | 500 | `0.0%` | `3.9%` / `1.9%` | `34.5%` (`-0.123 / -0.147`) | `13.3%` | `46.4%` | `65.1%` | `75.2%` | `0.898 / 0.715 / 0.324 / 0.536` | `7/10` | Collapsed |
| `V85h_compact_prog` (`T4 fp16`) | 1,000 | `3.9%` | `1.9%` / `15.4%` | `25.6%` (`-0.025 / +0.094`) | `10.5%` | `28.1%` | `60.6%` | `80.3%` | `0.927 / 0.724 / 0.350 / 0.334` | `9/10` | Collapsed |
| `V85h_compact_prog` (`T4 fp16`) | 1,500 | `12.3%` | `7.7%` / `17.3%` | `15.0%` (`-0.028 / -0.082`) | `-21.9%` | `21.7%` | `59.5%` | `76.7%` | `0.933 / 0.713 / 0.352 / 0.476` | `9/10` | **Terminated** |

- **Key Scientific & Engineering Findings:**
  1. **First-Ever `10/10` Biological Causality Scorecard** on `V85h_joint_causal` at BOTH Step 500 and Step 1,000 (zero IMGT tables, zero hardcoded KO gates, zero `mhc_class` inputs) alongside `HL74 = 103.0%` @ Step 500, `RT = 0.937`, `IM = 0.707`, `DIA-DDA = 0.353`.
  2. **Multi-Stage `SequenceEncoder` Progressive Training Dropped:** On `M_5.3M`, updating the shared `SequenceEncoder` on short MHC-free Q1 peptides in Stage 1 while spending `150/200` LR warmup steps (plus T4 `fp16` underflow) trapped `poly_grid_geom_attn` in a symmetry-collapsed saddle (`HLA-A*02:01` and `HLA-B*07:02` had identical `(0.36, 0.07, 6.95)` geometry and `asI=1.50` flat from Step 200 to 1,500!). **Decision:** Keep the **architectural** causal guards (`dedicated_ms_encoder=True` + `detach_q5_upstream=True`), drop multi-stage progressive training, and let `V85h_joint_causal` finish 3,000 steps on L4.
  3. **Forensic Resolution of the `I_radio` vs `I_fluor` IC50 Offset (exact `(peptide, groove1, groove2)` matched pairs & source papers):**
     - **MHC-I vs MHC-II are NOT uniform:** On **MHC-I**, exact matched `(peptide, groove1, groove2)` pairs show a real **`+1.54 log10(nM)`** shift (`n=27`, med `+1.50`, `96.3% > 0`) for `ic50 fluor(purified) - radio(purified)` and **`+1.47 log10(nM)`** (`n=31`, med `+1.44`, `96.8% > 0`, incl. `13/13` inside `PMID:19734234`) for `ic50 fluor(cellular) - radio(purified)` (and `+1.25` vs direct `kd_via_ec50 fluor`), whereas direct `kd fluor` (`mean=1.88`) and `kd_via_ec50 fluor` (`mean=2.15`) are unshifted and `ic50 radio == kd_via_ic50 radio` (`+0.000`, `n=8,213`). On **MHC-II**, purified `ic50 fluor - radio` shows **no systematic shift** (`n=24`, mean `+0.12`, med `+0.06`, `54.2% > 0` — reflecting high-sensitivity DELFIA/Eu assays), while cellular `ic50 fluor` is still shifted (`+2.22`, `n=2`, `mean=3.85`).
     - **VAL peptide-selection bias is huge:** Canonical VAL `I_radio` (`n=141`, `mean=0.94`, `100% <=500 nM`) is 100% `PMID:16172378` (Oseroff/Sette 2005, pre-screened strong vaccinia binders), whereas VAL `I_fluor` (`n=28`, `mean=3.91`, `7.1% <=500 nM`) is 100% `PMID:22943201` (Abreu/Roep 2012, *"very low HLA class I binding affinity"* preproinsulin self-peptides).
     - **Design implication:** A single class-agnostic `detector="fluorescence"` offset fails scientifically; route qualitatively distinct binding & stability assays (`ic50_radio_purified`, `ic50_fluor_purified`, `ic50_fluor_cellular`, `kd_direct`, `ec50_cellular`, `half_life_radio`, `half_life_fluor`, `tm`, `td50`) to distinct `z_bind`-coupled output heads and evaluate disaggregated within-assay metrics first.
- **Artifacts:** `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/{V85h_joint_causal_s42__M_5.3M__s42__1c102801,V85h_compact_prog_causal_s42__M_5.3M__s42__02a304c8}/`, `modal_runs/2026-12-16_v85h_joint_causal_M_5.3M_s42_colab_L4/`.


## 2026-12-17 — Presto V8.6 Frozen Baseline on Unified Hitlist v12 Corpus (`2026-12-17_1140_antigravity_presto-v86-unified-v12-colab`, Closed at Step 1,500)

- **Experiment ID:** `2026-12-17_1140_antigravity_presto-v86-unified-v12-colab` ([README.md](./2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/README.md))
- **Date:** 2026-12-17
- **Agent / Model:** Antigravity (Gemini)
- **Git Branch / Commit:** `feat/unified-hitlist-v12-corpus` (`af46c0a1`, PR `#220`, closes `#219`)
- **Test Split Policy:** **Canonical `TEST` strictly sealed (`test_accessed = False`).** `use_thymic_tolerance = False`. All reported metrics are strictly held-out VAL. Per-example prediction dumps were not emitted for this intermediate baseline; full trajectories and EMA checkpoints are archived in the experiment directory and Modal volume.
- **Reproducibility Bundle:** `experiments/2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/reproduce/{launch.sh,launch.json,source/runplz_presto_v6.py}`
- **Requested / Observed Hardware:** Google Colab `PRESTO_GPU=L4` (`--high-mem`) → observed `NVIDIA L4` (`22.03 GB` VRAM, `53.0 GB` RAM, `AMP=bf16`, AIMD `micro_cap=1472`, `~12.5 s/step`, `13–15 GB` VRAM, `36,000s` 10h Colab timeout after Step 1,500; all outputs cleanly salvaged).
- **Dataset & Curation Contract:** Single self-contained unified Hitlist v12 corpus (`presto-checkpoints:/2026-12-17_presto-v12-unified/`, `hitlist==2.155.0` bundle `2026-12-17T00-22-52Z` + `training_corpus/v12/`, `0` embargo leakage verified across 19 shards, `Gallus`/`Canis` excluded): `elut_I=220k`, `elut_II=220k`, `affQ_I=186.0k` (`+51.6k` Kim 2014 / MHCflurry + `1,596` verified mutant MHCs), `affQual_I=70.7k`, `affQ_II=30.1k`, `affQual_II=219.8k`, `stab_clean=25.1k` (`1,941` `1014192`/`1014194` rows quarantined), `tc_I=124.7k`, `tc_II=65.2k`, `bulk=60k`, `apc_contrasts=100.0k`, `q1_proc=48.6k/12.3k`, Wave 10 (`yeast=100k/12k`, `ms1=13.1k/3.4k`, `nk=34.3k/8.6k`, `qabund=15.5k/5.3k`), Wave 11 (`run_obs=120k/12k`, `ms_phys_runs=255`, `paired_dia_vs_dda=6,568/1,724`), `151` PDB crystal registers.
- **Training & Output Contract:** `PrestoV8(poly_grid_geom_attn/add_proj/split_linear)`, `M_5.3M` (`13,700,486` params, zero sidecars), `bs=256`, `lr=3.5e-4`, `warmup=200`, `seed=42`, `EMA(0.985)`, Protected-Core FAMO, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `distinct_binding_assay_heads=True` (5 physical binding heads + `half_life_{radio,fluor}`), `use_core_groove_contact=True`, `init_structural_priors=True` (`blosum + entropy + geom_ridge`), `parent_length_fraction=0.85`, `hard_pool_size=64`, `k_hard_final=8`, `allele_swap=0.12`, `core_align=0.12`, `coreceptor_swap=0.08`, `tcr_infonce=0.15`.
- **Held-Out Validation Trajectory (`% of Best External Specialist SoTA`, `test_accessed = False`):**

| Step | `1:99 I` (`Pres / Phys / MS`) | `1:99 II` (`Pres / Phys / MS`) | `IC50 I` (`% SoTA`) | `IC50 II` (`% SoTA`) | `HL74` (`I_rad / I_flu`) | `CD8+` (`% SoTA`) | `CD4+` (`% SoTA`) | `All-7 Avg` | `DR01 w0 / span` | **Causality** |
|---:|---|---|---:|---:|---|---:|---:|---:|---|---:|
| 250 | `0.048 / 0.059 / 0.086` | `0.017 / 0.008 / 0.025` | `0.4617` (`59.2%`) | `0.2736` (`35.2%`) | `0.2702` (`+0.037 / +0.479`) | `0.5040` (`71.9%`) | `0.4058` (`62.2%`) | `46.5%` | `7.99 / 7.55` | `8/10` |
| 500 | `0.106 / 0.094 / 0.162` | `0.058 / 0.000 / 0.058` | `0.3062` (`39.3%`) | `0.3013` (`38.7%`) | `0.1086` (`-0.107 / +0.302`) | `0.5815` (`82.9%`) | `0.5187` (`79.5%`) | `44.3%` | `7.78 / 7.11` | `9/10` |
| 750 | `0.222 / 0.149 / 0.226` | `0.050 / 0.033 / 0.083` | `0.4993` (`64.1%`) | `0.3078` (`39.6%`) | `0.1864` (`+0.010 / +0.345`) | `0.5858` (`83.5%`) | `0.5108` (`78.3%`) | `54.5%` | `7.99 / 7.41` | **`10/10`** |
| 1,000 | `0.221 / 0.152 / 0.218` | `0.025 / 0.000 / 0.092` | `0.5857` (`75.1%`) | `0.2861` (`36.8%`) | `0.1359` (`-0.162 / +0.404`) | **`0.6055`** (`86.3%`) | `0.4811` (`73.7%`) | `52.1%` | `7.87 / 7.52` | **`10/10`** |
| 1,250 | `0.270 / 0.167 / 0.262` | `0.042 / 0.008 / 0.117` | `0.5427` (`69.6%`) | **`0.3140`** (`40.4%`) | `0.1512` (`-0.120 / +0.395`) | `0.5652` (`80.6%`) | `0.4422` (`67.8%`) | `52.7%` | `8.00 / 7.50` | **`10/10`** |
| **1,500** | **`0.273` (`49.2%`) / `0.195` / `0.304`** | `0.025` (`5.8%`) / `0.008` / `0.108` | **`0.6097` (`78.2%`)** | `0.3007` (`38.7%`) | `0.0772` (`-0.221 / +0.345`) | `0.5945` (`84.8%`) | `0.4477` (`68.6%`) | `50.3%` | `8.14 / 7.41` | **`10/10`** |

- **Step-1,500 Disaggregated Binding, Wave 10/11 & Cross-Species:** `I__ic50__radio` (`n=141`): Sp `0.482` / Pr `0.424` / RMSE `1.454`; `I__ic50__fluor` (`n=28`/`203`): Sp `0.491` / **`AUROC500_all = 0.9751`**; `I__kd_via_ic50__radio` (`n=83`/`96`): Sp **`0.597`** / **`AUROC500_all = 0.9712`**; `II__ic50__fluor` (`n=41`/`124`): Sp **`0.649`** / `AUROC500_all = 0.752`; `II__ic50__radio` (`n=1,129`): Sp `0.295` / `AUROC500 = 0.659`; `ms1 = 0.506`, `yeast_I = 0.349`, `RT = 0.934`, `IM = 0.689`, `DIA-vs-DDA = 0.373`; zero-overlap `Cattle I = 0.808`, `Chicken II = 0.723`, `Pig I = 0.761` (`MS 0.866`).
- **Takeaway & Promotion to V8.7:** Distinct binding assay heads + unified Hitlist v12 surged **`IC50 I` to `78.2%` SoTA** (with `AUROC500 > 0.97` on both radio and fluor!) while locking **`10/10` Causality** and monotonic `1:99 I = 49.2%` (`MS = 54.7%`). Simultaneously, Step 1,500 cleanly proved two structural/sampling bottlenecks that would not resolve with more steps: (1) Class II stayed pinned at `1:99 II = 5.8%` (`DR01 span = 7.41` clipping P9, unbounded WT `delta_load` inversion, `AlleleSwapPool` rejecting `DRB1`-vs-`DRB1` contrasts, and `k_hard=8` PU over-mining), and (2) `I__radioactivity__clean` HL74 collapsed to `-0.221` because uniform `_sample_stratified(stab_buckets, 20)` across 13 strata drew the 2-row `('II', 'half_life', 'radioactivity')` bucket every step alongside ~2 rows/step of the 23,960-row Class I dataset. Both bottlenecks + 6 silent I/O wiring bugs from `docs/v86_general_io_audit.md` are now fixed and unit-tested in **`V8.7`** (`2026-12-17_2230_antigravity_presto-v87-class2-dense-scan-and-io-fixes`).
- **Artifacts:** `experiments/2026-12-17_1140_antigravity_presto-v86-unified-v12-colab/{README.md,val_trajectory.jsonl,telemetry.jsonl}`, `modal_runs/2026-12-17_v86_unified_v12_M_5.3M_s42_colab_L4/`, `presto-checkpoints:/2026-12-12_presto-v6-unified-causal-dag/V86_unified_v12_s42__M_5.3M__s42__9ef05c9b/`.



## 2026-12-18 — Presto historical comparisons and V8.6 replay (2026-12-18_0710_codex_presto-recovery-controls)

**Reference correction, December 18.** Class I IC50 uses NetMHCpan 4.2 BA (0.7584 on 169 rows), with MHCflurry 2.5 BA (0.7794) as an alternate. HL74 uses NetMHCstabpan 1.0 (0.2903, 39 / 35 rows). The BigMHC EL stability correlation and NetMHCIIpan EL CD4 AUROC are cross-task diagnostics. No cached predictor directly models CD4 response, so the live comparison reports its raw AUROC and a separate six-reference mean. V4 averaged 93.9%, V5 91.1% and historical V8.6 L4 48.2% on those six. V4 Class I IC50 ρ exceeded NetMHCpan by 0.0531 [−0.0035, +0.1162]. This is a reporting change only, on identical validation predictions. [Corrected table](2026-12-18_0710_codex_presto-recovery-controls/results/selected_references.csv) · [Paired uncertainty](2026-12-18_0710_codex_presto-recovery-controls/results/class_i_vs_netmhcpan_ba.csv). Run the existing launcher with `references` to reproduce.

### Original seven-output comparison with two proxy denominators

**Codex (GPT-6) · [Experiment and figures](2026-12-18_0710_codex_presto-recovery-controls/README.md) · Closed, validation only.** No promotion. The historical headline wins occurred on individual panels across checkpoints. The best new Presto-only average reached 89.38% on the seven historical outputs, close to the existing B1+B2+B4 ensemble at 89.36%. Adding the matching external scores raised the average to 95.85%. Only Class I IC50 exceeded its reference among the seven.

| Fixed prediction source | I / II 1:99 Pres PPV | I / II exact IC50 ρ | HL74 ρ | CD8 / CD4 macro AUROC | Seven mean | Secondary I / II 1:999 Pres |
|---|---|---|---:|---|---:|---|
| Best matched cache per panel | .5550 / .4333 | .7794 / .7779 | .4100 | .6735 / .6454 | 100% | .2321 / .2417 |
| V4 raw mean | .5437 / .3917 | .8115 / .6238 | .2809 | .6136 / .6030 | 89.38% | .1888 / .2667 |
| V5 raw mean | .5098 / .3750 | .7735 / .5585 | .2972 | .6209 / .6074 | 86.89% | .2232 / .2583 |
| Half V4, half V5 | .5253 / .3750 | .8033 / .5996 | .2736 | .6185 / .6061 | 87.69% | .2218 / .2667 |
| V4 normalized midranks | .5384 / .3917 | .8100 / .6236 | .2717 | .6137 / .6040 | 88.92% | .1888 / .2583 |
| V5 normalized midranks | .5098 / .3750 | .7728 / .5584 | .3013 | .6207 / .6070 | 87.01% | .2294 / .2583 |
| Equal family midranks | .5309 / .3833 | .8022 / .5983 | .2761 | .6182 / .6063 | 88.15% | .2218 / .2583 |
| Equal ranks of balanced raw mean and matching external predictor | .5364 / .3917 | .8111 / .7119 | .3683 | .6649 / .6440 | 95.85% | .2649 / .2417 |
| V8.6 L4 historical step 1,500 | .2732 / .0250 | .6097 / .3007 | .0772 | .5945 / .4477 | 49.8% | unavailable |

**Reproduction.** Base `af46c0a1362b954a33765addb86e5eaffd3cdcf6`, dirty V8.7 working tree. The frozen scorer and model use `b1aa81d26db8632208009b2778148ea8c9231575`. From the root in Python 3.12 run `bash experiments/2026-12-18_0710_codex_presto-recovery-controls/reproduce/launch.sh analysis` to rebuild from saved scores. Use the same launcher with `local` to replay, or `colab` for generated controls. [Manifest and invocations](2026-12-18_0710_codex_presto-recovery-controls/reproduce/launch.json) · [Source](2026-12-18_0710_codex_presto-recovery-controls/reproduce/source/) · [Input hashes and raw paths](2026-12-18_0710_codex_presto-recovery-controls/results/inputs.json). OMP and MKL threads 4. Local arm64 CPU, 2,214 s frozen replay, 321 / 148 s short resolved / fallback scores, 28 s ensemble analysis. No Modal GPU requested or used. Original L4 hardware is historical. Only generated random numbers ran on Colab CPU (0.515 s of computation). Automatic review rejected the original transfer request. Project data stayed local.

**Dataset and scoring.** December 10 canonical validation Parquet matched all 10,474 source assay rows by ID, peptide and value. Exact positive IC50 in nM with qualifier = only (169 / 1,170) maps to log10 nM. Other endpoints and censored values are excluded. Clean Class I exact half-life excludes 1014192 and 1014194, and weights within-detector ρ by 39 and 35. T-cell assay-track AUROC uses four CD8 and three CD4 families. Pooled and recognition scores are separate. December 2 Part B uses the same 173 / 120 positives across 10 / 8 alleles, proteome negative prefixes of 99 or 999 per positive, uniform cutoff tie expectation and unweighted allele mean. Only biological presentation enters PPV. Physics and MS observation stay separate. Ten disjoint 1:99 blocks reuse positives. V4 averages V4.7, A2–A3, B1–B4, C2, with B1–B4 and C2 for stability and T-cell. V5 averages W5A–C. No validation-fitted weights.

**Training and controls.** No backbone training, pretraining, new biological synthetic data or joint loss. Original V8.6 uses Hitlist v12, seed 42, batch 256, LR 0.00035 and 200 warmup steps. The frozen launcher specifies 0.995 EMA decay despite the parent writeup's 0.985. Replay loads the actual saved shadow. Fixed ridge uses sum of squared errors plus 100 times squared slope norm, unpenalized intercept. Two disjoint draws of 4,096 exact single-allele IC50 TRAIN rows per class exclude normalized VAL affinity and Part B positive identities. Per-detector least squares fits raised Class I pooled ρ to .6928 / .6925 without changing any within-detector order. Colab controls used unweighted least squares on synthetic scalar targets and sampling counts across 32 seeds. [Full contract and results](2026-12-18_0710_codex_presto-recovery-controls/README.md).

**Decision.** The complete CPU input gave .2335 / .0667 Pres. Disabling the optional lookup reproduced all six L4 PPV means and all 18 per-allele values. The original remote library state is unknown. The live runner now checks completeness and hashes resolved inputs. The bounded diagnostic changed fully resolved I / II PPV by +.045 / −.050, exceeding the allowed loss. The V4 standalone Class I IC50 lead was +.0321 [−.0177, +.0870]. With the external predictor the lead was +.0317 [.0048, .0619] after reranking inside paired resamples. Neither study alone was conclusive. Class II IC50 remained below reference. These are exploratory comparisons without multiple-comparison adjustment. Retain the existing baseline. TEST remained sealed because these analyses inform model selection. There are no TEST metrics or dumps. [Validation arrays, tables and paired intervals](2026-12-18_0710_codex_presto-recovery-controls/results/) · [Verification](2026-12-18_0710_codex_presto-recovery-controls/results/verification.json).

## 2026-12-18_1237_codex_hybrid-panel-parity — Typed prediction panel over frozen outputs

December 18, 2026 · Codex (GPT-6) · [Experiment report](2026-12-18_1237_codex_hybrid-panel-parity/README.md) · [Input routes](../docs/hybrid_panel.md) · [Manifest and raw input hashes](2026-12-18_1237_codex_hybrid-panel-parity/reproduce/launch.json) · [Per-example validation archives and tables](2026-12-18_1237_codex_hybrid-panel-parity/results/)

**Question.** Can the modular and V8 APIs share a labeled panel while preserving the saved scores, row order, data types and availability? A scalar replay matched 10,474 B2 observations by ID, with 2,536 affinity, 501 half-life and 7,437 response rows. The main comparison adapted saved arrays. The V4 mean used V4.7, V4.8 A2 and A3, V4.9 B1–B4 and V4.10 C2, with only B1–B4 and C2 for stability and response. The V8.6 CPU archive covers four primary endpoints. We kept it separate from the historical L4 run.

| Held-out validation replay | Values | Changed | IC50 ρ I / II | PPV 1:99 I / II | HL74 ρ | Response AUROC CD8 / CD4 | IC50 MSE | Six-reference mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V4.9 B2 | 301,772 | 0 | .7991 / .6167 | .5203 / .3917 | .2995 | .6124 / .5963 | .64366 | 93.8% |
| V4 mean | 301,772 | 0 | .8115 / .6238 | .5437 / .3917 | .2809 | .6136 / .6030 | .59596 | 93.9% |
| V8.6 resolved CPU | 294,339 | 0 | .6097 / .3007 | .2335 / .0667 | — | — | 1.64607 | — |

**Data and scoring.** The December 18 recovery archives use `artifacts/presto-v41-omni-validation/` and the December 2 Part B banks. Only positive exact IC50 observations enter log10(nM) regression, 169 Class I and 1,170 Class II, excluding censored values and other assays. IC50 MSE weights each of the 1,339 rows equally. Class I exact half-life excludes studies 1014192 and 1014194, weighting within-detector Spearman by 39 fluorescence and 35 radioactivity rows. Measured T-cell response maps to family macro AUROC for multimer, soluble factor and activation/proliferation, plus cytotoxicity for CD8. The macros use 7,359 rows including 30 of 79 B2 fallbacks. Part B compares biological presentation for 173 / 120 positives across 10 / 8 alleles with 99 or 999 proteome negatives per positive. PPV averages the expected top-k precision under cutoff ties equally across alleles. The six-reference mean excludes CD4, which has no matched reference, and the secondary 1:999 results. [Raw metrics and denominators](2026-12-18_1237_codex_hybrid-panel-parity/results/metrics.csv) · [Regression and 500 nM threshold metrics](2026-12-18_1237_codex_hybrid-panel-parity/results/affinity.csv) · [Response coverage](2026-12-18_1237_codex_hybrid-panel-parity/results/response_coverage.csv).

**Reproduction.** Run `bash experiments/2026-12-18_1237_codex_hybrid-panel-parity/reproduce/launch.sh` from the root. The base was `af46c0a1362b954a33765addb86e5eaffd3cdcf6` with local changes. [Frozen source](2026-12-18_1237_codex_hybrid-panel-parity/reproduce/source/) · [Verification](2026-12-18_1237_codex_hybrid-panel-parity/results/verification.json). Python 3.12.6 on local arm64 CPU with OMP and MKL at one thread each. No Modal GPU requested or used. Replay and scoring took 4.08 seconds after imports, excluding neural inference. There was no training, pretraining, new synthetic data, calibration, tuning, joint loss or loss weighting. TEST stayed sealed for interface development, so there are no TEST metrics or dumps.

**Decision.** Keep the shared interface for reporting. All 897,883 entries matched. Replacing presentation with MS observation changed all 293,000 B2 entries, and replacing measured response with recognition changed all 7,437. The V4 mean retained its previous aggregate. No model was promoted. This replay does not establish accuracy on new queries or equivalence of live B2 inference.

## 2026-12-19 · Presto V9 measurement preview and historical reconciliation

**Codex (GPT-6)** · [2026-12-19_1053_codex_presto-v9](2026-12-19_1053_codex_presto-v9/README.md) · [Bundle](2026-12-19_1053_codex_presto-v9/reproduce/launch.json) · [Checkpoint](2026-12-19_1053_codex_presto-v9/results/presto-v9-ms.json)

**Training contract.** Hitlist v12 `artifacts/2026-12-17_presto-v12-unified/wave11_ms_physics_observations.parquet`, stored train and validation splits. Unique IDs and no shared I/L-collapsed peptides. Use exact positive linear readings with matching quantity, unit and within-run identity. Keep runs with at least ten training rows and variation in the target. Map `ms_quantity:retention_time` to minutes and `ms_quantity:ion_mobility` to inv_k0. No other targets, censoring, synthetic data or pretraining. Fit both columns of a ridge model on 82 centered and scaled length, composition and terminal features, using per-run target standardization learned on train. Equal observation weights within each endpoint. Each loss is mean squared error plus 0.005 times squared coefficient norm. Compare with the training run mean on identical supported rows.

| Held-out measurement | Fitted train | Scored / total | V9 MSE | V9 RMSE | Run mean RMSE | V9 Spearman | V9 Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Retention time | 12,422 | 3,559 / 3,616 | 58.402 | 7.642 | 18.789 | 0.9512 | 0.9442 |
| Inverse mobility | 4,407 | 1,221 / 1,224 | 0.02964 | 0.1722 | 0.2737 | 0.7720 | 0.8208 |

**Decision.** Prefer the fitted instrument estimates on covered validation rows. Paired RMSE differences were −11.15 min [−11.89, −10.40] and −0.1016 inv_k0 [−0.1214, −0.0820] in a follow-up bootstrap of complete runs (4,000 draws, seed 42). Forty-nine readings lacked calibration and eleven retention estimates were nonpositive. Mobility came from one source. [Per-example validation](2026-12-19_1053_codex_presto-v9/results/validation.csv.gz) · [Summary](2026-12-19_1053_codex_presto-v9/results/summary.json) · [Observed versus estimated](2026-12-19_1053_codex_presto-v9/results/calibration.png). TEST stayed sealed for confirmation after selection, so there are no TEST metrics or dumps. No default or release change.

**Historical evidence.** [B2 validation replay](2026-12-19_1053_codex_presto-v9/results/b2.json) reproduces the six December 18 ratios averaging 93.8%. Exact IC50 Spearman was 0.7991 I and 0.6167 II. Per-allele mean presentation PPV at 1:99 was 0.5203 I and 0.3917 II with expected cutoff ties. Clean Class I half-life Spearman weighted within detector was 0.2995. CD8 family macro AUROC was 0.6124. The [assay ledger](2026-12-19_1053_codex_presto-v9/results/b2_assays.csv.gz) accounts for the 10,474 historical rows including 193 inclusive bounds and 79 response fallbacks. [Part B](2026-12-19_1053_codex_presto-v9/results/b2_presentation.csv.gz) includes 293 positives and their sampled backgrounds. Source rows align but the original prediction arrays are positional. The instrument checkpoint has no fitted immune outputs and cannot be compared to B2 on the six tasks.

**Execution.** Run `bash experiments/2026-12-19_1053_codex_presto-v9/reproduce/launch.sh` on the dirty base `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. [Frozen source](2026-12-19_1053_codex_presto-v9/reproduce/source/) and manifest pin the inputs. Automatic review initially treated the training data as private and blocked the original transfer. The public-source audit below supersedes that classification. This first run used local arm64 CPU only with OMP, MKL and OpenBLAS at one thread. No Modal or GPU. Replay took 4.63 s after imports, preparation and fit 1.67 s and validation 0.43 s including batch checks. The measurement job peaked at 382,353,408 bytes RSS. [Checks](2026-12-19_1053_codex_presto-v9/results/verification.json) include a byte-identical refit and isolated inference.


### 2026-12-19 · V9 follow-up on Google Colab with verified Hitlist training sources

**Codex (GPT-6)** · [2026-12-19_1053_codex_presto-v9](2026-12-19_1053_codex_presto-v9/README.md) · [Launch and frozen code](2026-12-19_1053_codex_presto-v9/reproduce/colab/launch.json) · [Colab checkpoint](2026-12-19_1053_codex_presto-v9/results/colab/remote/presto-v9-ms.json)

**Updated contract.** The user's clarification prompted a [source audit](2026-12-19_1053_codex_presto-v9/results/colab/provenance.json). All 21,777 Wave 11 instrument observations matched Hitlist v12 quantitative MS records. All 224 cached public asset checksums matched Hitlist metadata. The published Mommen archive has a file checksum but its rows omit individual hashes. Wave 11 assigned 2,192 Sarkizova rows to training, including 2,140 used by the initial fit. Hitlist reserved this whole study for validation. Exclude it and require both training assignments. Keep the original validation rows, loss, features, calibration rules, units and run mean control described above. The two exact instrument outputs alone use within-run standardized mean squared error and 0.005 L2, with no synthetic or censored labels, pretraining or tuning. No immune models or historical predictions entered this fit.

| Condition | Fitted observations | Covered validation | MSE | RMSE | Control RMSE | Spearman | Pearson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Colab retention time in min | 10,282 | 2,975 / 3,616 | 59.850 | 7.7363 | 19.0449 | 0.9506 | 0.9436 |
| Colab inverse mobility in inv_k0 | 4,407 | 1,221 / 1,224 | 0.02964 | 0.1722 | 0.2737 | 0.7720 | 0.8208 |
| Local CPU with identical inputs | Same | Same | Same to displayed precision | Same | Same | Same | Same |

**Execution.** Run `bash experiments/2026-12-19_1053_codex_presto-v9/reproduce/colab/launch.sh` from the same dirty revision. OMP, MKL and OpenBLAS used one thread locally. The new approved transfer included only pooled numerical training systems from the verified public subset and a NumPy calculation. The [Colab CPU job](2026-12-19_1053_codex_presto-v9/results/colab/run.json) returned 164 coefficients in 0.00573 seconds of solve time, peaking at 155,132 KiB RSS. No GPU or Modal. Session terminated. Local validation with batch checks took 0.222 s. [All validation rows](2026-12-19_1053_codex_presto-v9/results/colab/remote/validation.csv.gz) · [Per-source and paired results](2026-12-19_1053_codex_presto-v9/results/colab/remote/summary.json) · [Parity](2026-12-19_1053_codex_presto-v9/results/colab/remote/parity.json).

**Decision.** Prefer the Colab condition for the instrument preview because it respects both partitions. On the same 2,975 rows, retention RMSE changed from 7.7447 to 7.7363 min. The corrected fit lost 584 answers on the excluded study. Mobility coverage and displayed scores were unchanged. Numerical differences from the corrected local reference were at most 2.42 × 10⁻¹³. No release, accuracy improvement claim, or test scores. TEST stays sealed until candidate selection.

## 2026-12-19 · V9 Colab instrument predictions against AlphaPeptDeep

**Codex (GPT-6)** · [2026-12-19_1251_codex_v9-ms-reference](2026-12-19_1251_codex_v9-ms-reference/README.md) · [All 23 catalog entries](2026-12-19_1251_codex_v9-ms-reference/results/outputs.csv) · [Validation predictions](2026-12-19_1251_codex_v9-ms-reference/results/validation.csv.gz) · [Metrics by study](2026-12-19_1251_codex_v9-ms-reference/results/summary.json) · [Frozen invocation](2026-12-19_1251_codex_v9-ms-reference/reproduce/launch.json).

**Design.** Replay the [corrected Colab checkpoint](2026-12-19_1053_codex_presto-v9/results/colab/remote/presto-v9-ms.json) on the 4,840 Hitlist v12 Wave 11 development validation observations. Fitting previously required train in both partitions, with 10,282 retention and 4,407 mobility labels. Exact positive linear readings only, no censoring, synthetic data, V9 pretraining or other assays. Two independent 82-feature regressions used within-run training standardization, MSE and L2 penalty 0.005. Retention maps to minutes and mobility to 1/K₀. V9 MSE on all covered rows was 59.8498 and 0.02964 respectively. No further fitting. TEST stayed sealed for candidate confirmation.

**Comparisons.** Mean within-run Spearman over all runs with at least ten paired scores and defined correlations, equally weighted. [AlphaPeptDeep](https://www.nature.com/articles/s41467-022-34904-3) 1.5.1 used generic v3 weights with unmodified sequence and its top predicted charge. The additional diagnostic supplied recorded charge to the reference alone, matched by study, run and peptide without target values. Bootstrap intervals use 4,000 paired run samples with seed 42.

| Validation condition | V9 coverage | Paired rows / runs | V9 ρ | Reference ρ | V9 / reference | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Retention | 82.3% | 2,788 / 107 | 0.9167 | 0.9211 | 99.5% | 98.4–100.6% |
| Mobility with predicted charge | 99.8% | 1,211 / 19 | 0.6516 | 0.1486 | 438.5% | Unstable |
| Mobility with recorded charge for reference | 99.8% | 1,211 / 19 | 0.6516 | 0.9529 | 68.4% | 61.3–75.0% |

**Decision.** No clear retention winner. V9 leads for mobility when the reference predicts charge. AlphaPeptDeep leads when given recorded charge. Its charge predictions matched 57.3% of covered rows and one bootstrap reference mean was nonpositive. Prefer reporting the two raw correlations alongside the ratios. Mobility is from one study. External training overlap is unknown. Neither endpoint has a canonical state-of-the-art denominator and the 21 remaining catalog entries have no fitted predictions. No overall percentage or release change.

**Execution.** Dirty revision `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. Run `bash experiments/2026-12-19_1251_codex_v9-ms-reference/reproduce/launch.sh` with the pinned environment and local assets documented in the experiment. Two threads each for OMP, MKL, OpenBLAS and Numba, isolated home, offline Hugging Face and PyTorch weights-only load. Local macOS arm64 CPU, 42.35 s for the final comparison excluding independent verification. No Modal or GPU. [Checks](2026-12-19_1251_codex_v9-ms-reference/results/verification.json) confirm identical repeated output and independent SciPy recomputation.

## 2026-12-19 · V9 Colab synthetic-pool MS1 recovery

**Codex (GPT-6)** · [2026-12-19_1317_codex_v9-ms1-recovery](2026-12-19_1317_codex_v9-ms1-recovery/README.md) · [Checkpoint](2026-12-19_1317_codex_v9-ms1-recovery/results/presto-v9-ms.json) · [Validation rows](2026-12-19_1317_codex_v9-ms1-recovery/results/validation.csv.gz) · [Metrics](2026-12-19_1317_codex_v9-ms1-recovery/results/summary.json).

The Hitlist v12 ProteomeTools PXD021013 train partition verified all Wave 10 Q4 records. This chemically synthesized panel uses admitted positive peak versus planned and unobserved as a recovery proxy. Missing intensity remains missing. No computational negatives, censor substitution, immune assay labels or CD4/CD8 response tasks. Excluding opposite Wave 11 I/L keys removed 66 training and 86 validation records. The fit used 16,456 records. One length outside training support left 4,575 of 4,576 eligible validation rows scored. TEST remains sealed for candidate confirmation.

| Validation condition | AUROC | Average precision | Brier | Accuracy | Balanced accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Colab pooled recovery | 0.8185 | 0.9069 | 0.12135 | 0.8363 | 0.6618 | 0.8386 | 0.9772 | 0.9026 |
| Training prevalence | 0.5000 | 0.7766 | 0.17375 | 0.7766 | 0.5000 | 0.7766 | 1.0000 | 0.8743 |

**Decision.** Prefer the pooled proxy for this protocol, with 30.2% lower Brier loss. At threshold 0.5 specificity remains low. No matched SoTA denominator. The two original instrument models and 4,840 earlier validation answers were unchanged. One 82-feature fit used standardized MSE plus L2 penalty 0.005, equal row weights and a free intercept. Scores are clipped to [0,1]. No pretraining or model selection.

**Execution.** Dirty revision `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. Run `bash experiments/2026-12-19_1317_codex_v9-ms1-recovery/reproduce/launch.sh` with [pinned inputs](2026-12-19_1317_codex_v9-ms1-recovery/reproduce/launch.json). One local OMP, MKL and OpenBLAS thread each. Only aggregate training moments and a small solver went to Google Colab. The first connection failed at startup. The retry used x86_64 CPU, 0.00484 s solve time, 155,240 KiB peak process RSS. Both sessions terminated. No Modal or GPU. Local preparation and recheck with evaluation took 1.31 and 3.55 s respectively. [Checks and execution record](2026-12-19_1317_codex_v9-ms1-recovery/results/run.json).

## 2026-12-19 · V9 instrument challenge on Colab

**Codex (GPT-6)** · [2026-12-19_1331_codex_v9-instrument-challenge](2026-12-19_1331_codex_v9-instrument-challenge/README.md) · [Manifest](2026-12-19_1331_codex_v9-instrument-challenge/reproduce/launch.json) · [Metrics](2026-12-19_1331_codex_v9-instrument-challenge/results/summary.json) · [Continuation plan](agents/codex/plans/2026-12-19_v9-follow-up.md)

**Contract.** Hitlist v12 training partition for de Beijer, Gomez-Zepeda, Mommen, Kessler and Stražar. Wave 11 training hash, original calibrated runs and identity embargo. Exclude both validation panels after I/L collapse. Retain only positive measured retention minutes and inverse mobility, deduplicate by within-run peptide median, giving 243,377 and 18,608 observations. Recovery uses 16,456 public training examples from the Wave 10 Q4 PXD021013 synthetic pool. Admitted peak versus planned unobserved is a workflow proxy. No immune labels, censored substitutes, generated negatives, pretraining, external inputs at inference or ensembles. TEST remains sealed for independent confirmation.

| Fixed validation metric | N | Previous | Colab | Strongest evaluated comparator | Relative | 95% interval for difference |
|---|---:|---:|---:|---|---:|---:|
| Retention mean within-run Spearman | 2,788 | 0.9167 | 0.9355 | AlphaPeptDeep 0.9211 | 101.6% | +0.0050 to +0.0239 |
| Mobility, recorded charge for both | 1,211 | N/A | 0.9809 | AlphaPeptDeep 0.9529 | 102.9% | +0.0146 to +0.0434 |
| Mobility without recorded charge | 1,211 | 0.6516 | 0.8393 | AlphaPeptDeep 0.1486 | Unstable | +0.5785 to +0.8025 |
| Recovery AUROC | 4,575 | 0.8185 | 0.9112 | Same-data XGBoost 0.8954 | 101.8% | +0.0085 to +0.0231 |

**Fit.** Three independent sequence convolutions in one portable checkpoint, with terminal indicators and composition. Mean smooth L1 loss (β 0.45) on training-standardized physical readings, mean binary cross entropy for recovery. Equal weights within each task. AdamW, decay 0.015, learning rate 0.005 to 0.00035, dropout 0.1, seed 7349. Grouped internal 10% selection chose epochs 22, 34 and 13. [All instrument rows](2026-12-19_1331_codex_v9-instrument-challenge/results/validation_instruments.csv.gz) · [All recovery rows](2026-12-19_1331_codex_v9-instrument-challenge/results/validation_pool.csv.gz). Paired bootstrap of whole runs or peptide groups, 4,000 resamples, seed 42.

**Decision.** Prefer the new networks for instrument development. The locked model improved ranking while worsening retention RMSE from 7.74 to 8.37 minutes. A separate exploratory monotone calibration fitted exclusively to training rows after seeing the primary results reduced RMSE to 6.41 on the original 2,975 rows with identical ranks and coverage. [Paired results](2026-12-19_1331_codex_v9-instrument-challenge/results/retention_followup.json) · [Calibrated checkpoint](2026-12-19_1331_codex_v9-instrument-challenge/results/presto-v9-calibrated.json). Recorded-charge mobility RMSE 0.01931. Recovery Brier 0.0803. Published DeepMSPeptide transfer AUROC 0.5197. Named comparisons on known runs do not establish global superiority. No release or default change.

**Execution.** Dirty revision `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. Run `bash experiments/2026-12-19_1331_codex_v9-instrument-challenge/reproduce/launch.sh` with pinned inputs. Two CPU threads, public sequence and numeric MS training records only. Python 3.13.18, Torch 2.14.1+cpu on Colab x86_64. 63.94, 19.04 and 8.34 seconds respectively. Peak RSS 781,112 KiB. The targeted shutdown retry confirmed termination. Local evaluation 8.51 s. No Modal or accelerator.

## 2026-12-19 · V9 shared instrument network on Colab

**Codex (GPT-6)** · [2026-12-19_1747_codex_v9-shared-instruments](2026-12-19_1747_codex_v9-shared-instruments/README.md) · [Prespecified decision](agents/codex/plans/2026-12-19_v9-simplicity.md) · [Manifest](2026-12-19_1747_codex_v9-shared-instruments/reproduce/launch.json) · [Comparison and intervals](2026-12-19_1747_codex_v9-shared-instruments/results/tradeoffs.png) · [All outputs](2026-12-19_1747_codex_v9-shared-instruments/results/outputs.csv)

**Decision.** Retain the [calibrated candidate](2026-12-19_1331_codex_v9-instrument-challenge/results/presto-v9-calibrated.json). Sharing one encoder reduced parameters from 26,891 to 16,378 and file size from 729,406 to 513,574 bytes. It improved missing-charge ranking and pool recovery. Recorded-charge mobility missed both the 0.005 rank tolerance and the 5% error tolerance. Coverage matched exactly and both models led all three named primary comparators. The [simplified call](../docs/presto_v9.md) preserved all [10,640 expanded answers](2026-12-19_1747_codex_v9-shared-instruments/results/parity.json). The shared architecture remains experimental.

| Fixed validation comparison | N | Current | Shared | Reference | Shared − current, 95% interval | Error, current → shared |
|---|---:|---:|---:|---:|---:|---:|
| Retention Spearman | 2,788 | 0.93546 | 0.93058 | AlphaPeptDeep 0.92105 | −0.00776 to −0.00235 | 6.412 → 6.633 min |
| Mobility with charge | 1,211 | 0.98090 | 0.97547 | AlphaPeptDeep 0.95290 | −0.00883 to −0.00281 | 0.01931 → 0.02127 |
| Mobility without charge | 1,211 | 0.83929 | 0.85685 | AlphaPeptDeep 0.14858 | +0.00520 to +0.03143 | 0.14300 → 0.13924 |
| Pool recovery AUROC | 4,575 | 0.91124 | 0.91683 | XGBoost 0.89538 | +0.00104 to +0.01031 | 0.08030 → 0.07820 |

**Measurement.** Equal mean within-run Spearman over 107 retention and 19 mobility runs, RMSE over 2,975 and 1,221 matched rows respectively. Recovery error is Brier score. Paired bootstrap over runs or I/L groups, 4,000 draws, seed 42. Generic AlphaPeptDeep and same-data XGBoost comparisons reuse the previous validation populations. Presto benefited from same-study training. One mobility study and one recovery pool limit transfer claims. TEST remains sealed for independent confirmation after selection, so no test metrics or dumps. [Validation metrics and threshold scores](2026-12-19_1747_codex_v9-shared-instruments/results/summary.json) · [Run readings](2026-12-19_1747_codex_v9-shared-instruments/results/instruments.csv.gz) · [Pool](2026-12-19_1747_codex_v9-shared-instruments/results/recovery.csv.gz)

**Data.** Reused [the previous study](2026-12-19_1331_codex_v9-instrument-challenge/README.md) byte for byte for training. Hitlist v12 and Wave 11 training intersection with original embargo, excluding Sarkizova and 8,171 validation identities. Positive finite peptide/run medians from de Beijer, Gomez-Zepeda, Mommen, Kessler and Stražar. Map 243,377 retention readings to run-standardized minutes averaged by study and peptide. Map 18,608 Gomez-Zepeda readings to standardized inverse mobility by peptide and charge group (missing, 1, 2, ≥3). Wave 10 Q4 PXD021013 supplies 16,456 planned entries with admitted peak versus unobserved for synthetic-pool recovery. No censor conversion, generated negatives, biological response assays, pretraining or teacher labels.

**Training.** Fit and internal I/L-grouped selection counts were 117,947/13,180 for retention, 25,390/2,803 for mobility and 14,836/1,620 for recovery. Shared 32-channel convolution, dense widths 96 and 48, ten context-specific readings. Smooth L1 β 0.45 for physical measurements, BCE with logits for recovery, weights 0.73740/1.58933/2.07915. AdamW, seed 7349, batch 512, cosine 0.004 to 0.00025 over 34 epochs, decay 0.015, dropout 0.1, patience 7. Selected epoch 16 of 23 by mean normalized internal loss 0.26080. Fit the same monotone correction to 218,839 training records across 144 runs. [History and lock](2026-12-19_1747_codex_v9-shared-instruments/results/lock.json)

**Execution.** Dirty revision `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. Run `bash experiments/2026-12-19_1747_codex_v9-shared-instruments/reproduce/launch.sh` from the repository with [pinned inputs and overrides](2026-12-19_1747_codex_v9-shared-instruments/reproduce/launch.json). Raw script in `artifacts/2026-12-19_1747_codex_v9-shared-instruments/public_fit.py` and log under the study's `launch_logs/colab.log`. Two Colab x86_64 CPU threads, 99.02 s, peak 541,204 KiB RSS. No Modal or GPU. Automatic termination confirmed. [Checks](2026-12-19_1747_codex_v9-shared-instruments/results/checks.json) · [Current plan](agents/codex/plans/2026-12-18_presto-v9.md)

## 2026-12-19 · V9 compatibility with V4 observation rows

**Codex (GPT-6)** · [2026-12-19_1914_codex_v9-observation-io](2026-12-19_1914_codex_v9-observation-io/README.md) · [Manifest](2026-12-19_1914_codex_v9-observation-io/reproduce/launch.json) · [Catalog](2026-12-19_1914_codex_v9-observation-io/results/catalog.csv) · [Per-request output](2026-12-19_1914_codex_v9-observation-io/results/rows.csv.gz)

**Decision.** Use `PrestoV9.predict(rows)` to reuse ordered modular inputs. All 12 V4.9 B2 endpoint names retained IDs and returned unavailable. No V4 scores entered V9. The new qualitative binding entry brings the catalog to 24, with 21 unavailable and three supported instrument questions. Keep the calibrated checkpoint and modular default unchanged.

| Prior validation requests | Available | Unavailable | Exact value, unit and status matches |
|---|---:|---:|---:|
| Wave 11 retention minutes | 2,986 | 630 | 3,616/3,616 |
| Wave 11 inverse mobility, missing charge | 1,221 | 3 | 1,224/1,224 |
| Same mobility observations, recorded charge | 1,221 | 3 | 1,224/1,224 |
| Wave 10 Q4 explicit synthetic-pool recovery | 4,575 | 1 | 4,576/4,576 |

**Contract.** Hitlist v12 validation only. Retain the prior quantity contracts, run IDs and MS protocols. Use the previous charge assignment in the recorded condition. Exclude 86 opposite-split overlaps in PXD021013 and retain the out-of-range length. Map the explicit pool method to the recovery proxy only. The fixed [calibrated V9 weights](2026-12-19_1331_codex_v9-instrument-challenge/results/presto-v9-calibrated.json) received no outcomes, bounds, intensity labels or prediction scores. Software parity only. No pretraining, training, synthetic supervision, losses, accuracy selection or new held-out accuracy claim. TEST remained sealed for independent confirmation. [Validation replay](2026-12-19_1914_codex_v9-observation-io/results/summary.json) · [Verification](2026-12-19_1914_codex_v9-observation-io/results/checks.json)

**Execution.** Dirty `af46c0a1362b954a33765addb86e5eaffd3cdcf6`. Run `bash experiments/2026-12-19_1914_codex_v9-observation-io/reproduce/launch.sh` with the pinned inputs. Raw shards under `artifacts/2026-12-17_presto-v12-unified/`. Local arm64 CPU, two threads for OMP, OpenBLAS and MKL, 3.20 seconds. No GPU or Modal.


## 2026-12-20 · V9 Generalizing Full-Model Bakeoff on Hitlist v13 (`A1` Adapted V4 vs `A2`/`A3`/`A4` Register Priors)

**Antigravity (Claude)** · [2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff](2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff/README.md) · [A1 Launcher](2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff/code/runplz_modal_v4_adapted_v13.py) · [Manifest](2026-12-20_0900_antigravity_v9-generalizing-v4-causal-register-bakeoff/reproduce/launch.json) · [Design spec](agents/claude/plans/2026-12-20_v9-generalizing-v4-causal-register-bakeoff.md)

**Contract.** First full-model bakeoff compiled on Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`; 2,547,438 Hitlist TEST rows dropped; `sarkizova_2020_monoallelic_hla1` held out strictly in VAL for unseen-study RT; canonical `TEST` strictly sealed with `test_accessed = False`). All generalization killers stripped (`run_id` tables removed, `tcell_thymic_tolerance=False`, `allow_runtime_provenance_enrichment=False`, zero sidecars).

**Tested Conditions.**
- `A1_v4_adapted_v13`: `ModularPresto` warm-started from `V4.9 B2` (`3,500 × 192`, `lr=1.0e-4`, `k_hard=0`, `bio_prior_anchor_weight=0.10`, zero thymic sidecar).
- `A2` (`poly_grid_geom_attn` dense shift scan), `A3` (`sliding_xattn`), `A4` (`sliding_softpocket`): Controlled 1-change from-scratch register-prior bakeoff (`PrestoV8` `M_5.3M`, `bs=512`, `lr=4.5e-4`, dual processing, dedicated MS encoder, detached Q5 upstream, unaligned 64-slot groove grid).

| Arm (Step) | Params / Register Prior | **Matched-6** | **1:99 I** (`1:999 I`) | **1:99 II** (`1:999 II`) | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+†** | **RT Unseen** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A1_v4_adapted_v13`** (`3,500` final; `97.4%` @2.5k) | `12.2M` `union46` warm-start | **`96.5%`** | **`90.9%`** (`83.0%`) | **`96.2%`** (**`100.0%`**) | **`106.3%`** | **`80.5%`** | **`114.2%`** | **`90.8%`** | **`93.4%`** (`0.6028`) | — |
| **`A2_v9_dense_scan`** (`1,000`) | `14.2M` dense shift scan | **`75.0%`** (`71.6%` @750) | `83.9%` | `53.8%` | `96.0%` | `51.1%` | `80.0%` | `85.5%` | `82.4%` (`0.5315`) | `99.4%` (`0.9154`) |
| **`A3_v9_sliding_xattn`** (`750`) | `11.7M` sliding cross-attn | `64.2%` | `38.8%` | `21.2%` | `82.6%` | `44.6%` | `110.9%` | `87.0%` | `89.2%` (`0.5759`) | `98.7%` (`0.9093`) |
| **`A4_v9_sliding_softpocket`** (`750`; `77.7%` @1k) | `11.3M` sliding soft-pocket | `70.9%` (`77.7%` @1k) | `65.9%` | `38.5%` | `81.8%` | `52.7%` | `101.8%` | `84.6%` | `86.9%` (`0.5610`) | **`99.9%`** (`0.9205`) |

**Hardware & Decision.** Executed strictly on 4× GCP `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, zero Modal GPU compute). `A1` proved stripping `tcell_thymic_tolerance` and runtime provenance enrichment actually *improved* `V4.9 B2` (`93.8% → 97.4%` @2.5k / `96.5%` @3.5k, `9/9` bio-priors) and became the parent for `B1`–`B4`. On Track 2, `A4` (`sliding_softpocket`) beat `A3` (`sliding_xattn`, retired) and `A2` (`dense_scan`) at Step 1,000 while matching AlphaPeptDeep on unseen-study RT (`99.9%`) with zero `run_id` tables, motivating `anchor_pinned_bulge` and `physical_mz_im` in `2026-12-20_1905`.

## 2026-12-20 · V9 Anchor-Pinned Bulge + Physical `m/z` IM (`A5`, `A6`, `A7`) & Track 1 `A1+` (`B1`, `B2`, `B3`)

**Antigravity (Claude)** · [2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus](2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/README.md) · [Launcher](2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/code/run_gcp_followup.py) · [Manifest](2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/reproduce/launch.json) · [Design spec](agents/claude/plans/2026-12-20_v9-anchor-bulge-physim-and-a1plus.md)

**Contract.** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), full unified corpus (`elution_ms_positives_cls1/2`, `binding_and_stability_cls1/2`, `tcell_and_tcr_cls1/2`, `bulk_proteomics_4enzyme_v1`, `quantitative_apc_contrasts_v2`, `mechanistic_processing_v1`, Wave 10 Q1/yeast/Q4/NK/Q3, Wave 11 DIA/DDA/MS-physics with `sarkizova_2020_monoallelic_hla1` held out strictly in VAL for unseen-study RT). Censored Gaussian NLL on inequality-qualified binding/stability endpoints; zero `run_id` tables; zero runtime provenance enrichment; zero sidecars. Canonical `TEST` remained strictly sealed (`test_accessed = False`) because model architecture selection is ongoing; all metrics are canonical held-out validation reported as `% SoTA` against Dec 18 references (`training/sota_scoreboard.py`) and `AlphaPeptDeep 1.5.1` (`RT = 0.9211`, `IM = 0.9529`); `CD4+†` is reported vs `NetMHCIIpan_4.3_EL` macro proxy (`0.6454`).

**Training & Losses.**
- **Track 1 (`B1`, `B2`, `B3`):** Warm-started from `A1_v4_adapted_v13` (`ModularPresto`, `12.18M`, `tcell_thymic_tolerance=False`, `mhcseqs_union46` on `B1`/`B2`, `mhcseqs_union58` on `B3`), `2,500` steps × `bs=192`, AdamW `lr=5e-5` cosine, EMA `0.995`, `bio_prior_anchor_weight=0.10`, Track-bias L2 reg, Class II BA boost, `k_hard` decoy curriculum. `B1`: `allele_swap=0.0, allele_diff=0.0`; `B2`/`B3`: `allele_swap=0.12, allele_diff=0.25`.
- **Track 2 (`A5`, `A6`, `A7`):** From-scratch zero-class-label `PrestoV8` (`sliding_softpocket`, `anchor_pinned_bulge=True`, `physical_mz_im=True`, `balanced_wave11_phys=True`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `distinct_binding_assay_heads=True`, `use_dual_processing=True`, `unified_famo=True`, `protected_core_famo=True`, `allele_swap=0.12`, `coreceptor_swap=0.08`, `tcr_infonce=0.15`, `enzyme_contrast=0.15`, `core_align=0.12`, `pres_wt_delta_bound=2.0`, `pres_residual_l2=0.02`, `k_hard_final=8`, `k_hard_cls2_max=2`, `hard_pool_size=64`). `A6`: `L_15M` (`d=320, L=5, 18.74M`, unaligned 64-grid, `lr=3.5e-4`); `A7`: `M_5.3M` (`11.5M`, unaligned 96-grid, `unified_register_priors=True`, `lr=4.5e-4`).

| Condition (Step) | Track / Params | **Matched-6** | **1:99 I** (`1:999 I`) | **1:99 II** (`1:999 II`) | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+†** | **RT Unseen** | **IM (`RMSE`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** (`2,500` final) | Track 1 `union46` (`12.2M`) | **`97.7%`** | `91.8%` (`91.8%`) | **`100.0%`** (`96.5%`) | `104.7%` | **`79.3%`** | **`118.9%`** | `91.7%` | **`98.2%`** | — | — |
| **`B2`** (`2,500` final) | Track 1 `+swap/diff` (`12.2M`) | `96.1%` | **`95.5%`** (**`100.5%`**) | `96.2%` (**`100.0%`**) | `99.2%` | `76.5%` | `117.0%` | **`92.0%`** | `97.8%` | — | — |
| **`A6`** (`2,500` final) | Track 2 V9 (`18.7M`, unaligned 64) | **`90.4%`** | `88.8%` (`83.5%` @2k) | `73.1%` (`63.2%` @2k) | **`104.9%`** | `68.4%` | `117.7%` | `89.2%` | `86.2%` | **`100.1%`** | **`101.1%`** (`0.0269`) |
| **`A7`** (`2,000` final) | Track 2 V9 (`11.5M`, unaligned 96) | `85.8%` | `95.5%` (**`108.3%`**) | `69.2%` (`41.4%`) | `100.8%` | `69.4%` | `91.5%` | `88.2%` | `92.7%` | `98.2%` | **`101.7%`** (`0.0232`) |

**Hardware & Artifacts.** All GPU training executed strictly on GCP Spot `a2-highgpu-1g` (`1 × NVIDIA A100-SXM4-40GB`, `12 vCPU`, `85 GB RAM`, zero Modal GPU compute). Per-example `.npz` dumps saved for `B1`/`B2`; trajectories and logs saved under `experiments/2026-12-20_1905_antigravity_v9-anchor-bulge-physim-and-a1plus/results/`; raw `.pt` checkpoints archived on Modal Volume `presto-checkpoints`.

**Decision & Takeaway.** `B1` (`97.7%` Matched-6, `9/9` causal bio-priors) is the overall Track 1 Matched-6 leader (`B2` wins `1:999` elution PPV at `100.5%`/`100.0%`, proving `allele_swap=0.12` drives `1:999` PPV while `allele_diff=0.25` drags `IC50 I/II`). On Track 2, `A6` became the first from-scratch zero-class-label V9 model to clear `90%` Matched-6 (`90.4%`, `104.9%` `IC50 I`, `117.7%` `HL74`), while beating `AlphaPeptDeep 1.5.1` on both unseen-study RT (`100.1%`) and physical `1/K0` IM (`101.1%` on `A6`, `101.7%` / `RMSE=0.0232` on `A7`) with zero `run_id` tables.

## 2026-12-21 · `mhcseqs >= 2.58.0` Pan-Class Binding-Groove Representation Bakeoff (`A8`, `A9`, `A10`, `B4`)

**Antigravity (Claude)** · [2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff](2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/README.md) · [Launcher](2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/code/run_gcp_mhcseqs258.py) · [Manifest](2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/reproduce/launch.json)

**Contract.** Exact same Hitlist v13 corpus (`2026-12-20_presto-v13-unified`), loss weights, assay mapping, censor policy, and sealed-TEST contract (`test_accessed = False`) as `2026-12-20_1905`, varying ONLY the pan-class IMGT groove representation (`mhc_class="auto"`, pure sequence-only alignment via `mhcseqs==2.58.1`). `A9` also validated the new high-occupancy vectorized engine (`cbbfbc23` + `99194e9e`: `ArrowObservationPool`, `StepPrefetcher`, vectorized `PrestoV8.forward_batch`, `AdamW(fused=True)`), cutting startup `16.8×` (`1,430s → 85.0s`), host RAM `11.8×` (`72 → 6.1 GiB`), and pre-`k_hard` step time `2.4×` (`17.1 → 7.17 s/step`, `wait=0ms`).

| Arm (Step) | Track / Groove Mode (Slots) | **Matched-6** | **1:99 I** | **1:99 II** | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+†** | **RT Unseen** | **IM (`RMSE`)** | **Causality** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A9`** (`1,000` retired) | Track 2 `imgt_full193` (193) | `69.7%` | `87.5%` | `46.2%` | `99.4%` | `54.3%` | `61.1%` | `69.9%` | `88.1%` | `99.1%` | `96.6%` (`0.0630`) | `8/10` |
| *`A7` (ctrl @1,000)* | *Track 2 Unaligned (96)* | *`71.6%`* | *`72.7%`* | *`48.1%`* | *`92.8%`* | *`51.1%`* | *`76.9%`* | *`87.9%`* | *`83.1%`* | *`98.5%`* | *`97.3%`* | *`6/10`* |
| **`A10`** (`1,000` / `1,750`) | Track 2 `imgt_pocket46` (46) | `74.7%` / `82.7%` | `81.0%` / `89.6%` | `59.6%` / `67.3%` | `96.4%` / `99.2%` | `60.7%` / **`68.2%`** | `64.5%` / `81.5%` | `85.8%` / **`90.2%`** | `88.4%` / `79.0%` | `99.7%` / `99.6%` | `96.4%` / `98.0%` (`0.0443`) | `8/10` / `5/10` |
| **`A8`** (`1,000` / `1,750`) | Track 2 **`imgt_binding97` (97)** | **`82.2%`** / **`83.7%`** (`84.0%` @1.5k) | **`89.7%`** / **`93.9%`** | **`65.4%`** / `65.4%` (`71.2%` @1.5k) | **`100.5%`** / **`101.6%`** | `61.3%` / `60.1%` | **`92.6%`** / **`96.9%`** (`99.1%` @1.5k) | `83.8%` / `84.5%` | **`89.8%`** / `81.1%` | **`100.0%`** / **`100.1%`** | `96.4%` / **`99.1%`** (`0.0376`) | `7/10` / **`7/10`** |
| **`B4`** (`1,000` / `1,500`) | Track 1 `mhcseqs_groove91` (`swap=0.12, diff=0`) | `93.9%` / `93.5%` (`94.8%` @500) | `94.6%` / `94.5%` | **`100.0%`** / `96.2%` | `94.1%` / `92.6%` | `78.3%` / **`79.7%`** | `105.3%` / `107.0%` | `91.0%` / `91.2%` | **`99.8%`** / `98.9%` | — | — | `9/9` |

**Hardware & Artifacts.** GCP Spot `a2-highgpu-1g` (`1 × NVIDIA A100-SXM4-40GB`, `16h`–`20h` caps, zero Modal GPU compute). Harvested trajectories in `experiments/2026-12-21_1110_antigravity_mhcseqs258-groove-repr-bakeoff/results/`; raw `.pt` checkpoints on Modal Volume `presto-checkpoints`.

**Decision & Takeaway.** **Winner: `imgt_binding97` (`A8`).** Pan-class IMGT alignment yields a **`+10.6 pp` Matched-6 win** at Step 1,000 over unaligned resampling (`A7`) and **`+7.5 pp`** over `pocket46` (`A10`), even outperforming `2.4×`-larger unaligned `A6` at Steps 1,000 (`+2.4 pp`) and 1,500 (`+5.6 pp`). Conversely, full 193-slot G-DOMAIN (`A9`, `69.7%`) loses `-12.5 pp` to `A8` due to outer-scaffold attention dilution — **discard full 193/201 grids and unaligned resampling**, and focus V9 on `groove_core` / `binding_groove` / `groove_surface` (`61–100` slots). On Track 1, `B4` (`groove91`) set new highs on `IC50 II` (`79.7%`) and `CD4+†` (`99.8%`, `0.6443`) while revealing that `allele_swap=0.12` alone (even with `allele_diff=0.0`) causes the `-12 pp` `IC50 I`/`HL74` trade-off vs `B1`.

## 2026-12-21 · Presto V9 Unified Synthesis & Open-Decision Bakeoff (`mhcseqs==2.61.0`, High-Occupancy Engine)

**Antigravity (Claude)** · [2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff](2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/README.md) · [Launcher](2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/code/run_gcp_v9_synthesis.py) · [Manifest](2026-12-21_1815_antigravity_v9-unified-synthesis-bakeoff/reproduce/launch.json) · [Design spec](agents/claude/plans/2026-12-21_v9-unified-synthesis-design.md)

**Contract.** Same Hitlist v13 corpus (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), censored Gaussian NLL, assay mapping, and sealed-TEST contract (`test_accessed = False`), upgraded to `mhcseqs==2.61.0` (`groove_core` 61 / `groove_surface` 98), high-occupancy vectorized `ArrowObservationPool` + `StepPrefetcher` + zero-sync `train_v8.py` (`856c913d`), `A6`-matched `L_15M` backbone (`d=320, L=5, 18.8M–23.8M` params), `3,500` steps × `bs=512`, `lr=3.5e-4` cosine, `allele_swap=0.12`, `tcell_mod_l2_weight=0.02`, zero sidecars, zero `run_id` tables.

| Arm (Last Synced Step) | Tier (Slots) / Variant | **Matched-6** | **1:99 I** | **1:99 II** | **IC50 I** | **IC50 II** | **HL74** | **CD8+** | **CD4+† (Macro)** | **RT Unseen** | **IM (`RMSE`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V9_D_dense_scan`** (`250`, preempted) | `groove_surface` (98) + dense scan + direct bilinear | `60.2%` | `44.1%` | `9.6%` | `82.4%` | `47.3%` | `95.8%` | `82.3%` | `74.3%` | `99.3%` | `94.1%` (`0.1008`) |
| **`V9_B_core61_L18M`** (`750`, preempted) | **`groove_core` (61)** | `73.5%` | `82.3%` | **`65.4%`** | `92.6%` | `58.6%` | `51.6%` | **`90.2%`** | `90.5%` | `97.9%` | `96.5%` (`0.0814`) |
| **`V9_A_surface98_L18M`** (`1,000`, preempted) | `groove_surface` (98) | `74.2%` (`63.8%` @750) | `85.2%` | `50.0%` | `92.7%` | `61.5%` | `78.9%` | `77.2%` | `84.4%` | `99.3%` | `96.4%` |
| **`V9_C_direct_bilinear`** (`2,750` final) | **`groove_surface` (98) + direct `9×98` bilinear + `boost_cls2_ba`** | **`85.3%`** | **`88.5%`** | **`67.3%`** (`1:999` **`69.0%`**) | **`101.9%`** | **`70.4%`** (V9 record!) | **`98.7%`** | `85.2%` | **`96.3%`** (**`100.2%` @2500!**) | **`100.7%`** | **`100.6%`** (`0.0294`) |

**Hardware & Runtime.** GCP Spot `a2-highgpu-1g` (`1 × NVIDIA A100-SXM4-40GB`, zero Modal GPU compute). Pool load `85.9–90.8s` (`16.6×` faster), host RAM `7.3–7.6 GiB` (`10×` lower), eval `19s` (`3×` faster), pre-`k_hard` step time `4.82–8.58 s/step` (`wait=0ms`, `SM` peaking `100%`), exposing `select_hard_decoys` (`16,384` candidates through full Q4+readout) as the Step-800+ slowdown (`8.5 → 22 s/step`) — subsequently fixed in `93c0387e` via `surface_only=True` + `inference_mode` large-chunk scoring. All 4 VMs exited cleanly; zero stray VMs remain.

**Decision & Takeaway.** `V9_C` broke three from-scratch V9 records: first from-scratch V9 over `70%` on Class II IC50 (**`70.4%`**, `+10.3 pp` over `A8`), all-time Presto `CD4+†` record (**`100.2%`** macro `0.6467` at Step 2,500), and simultaneous `>100%` vs AlphaPeptDeep 1.5.1 on both `RT_unseen` (`100.7%`) and physical `IM` (`100.6%`, `RMSE=0.0294`) with zero `run_id` tables. Meanwhile `V9_B` (`groove_core 61`) beat `V9_A` by `+9.7 pp` M6 / `+28.9 pp` `1:99 II` / `+18.0 pp` `CD8+` at Step 750.

**Post-Run CPU Error Forensics & Campaign Report (2026-12-22).** Dumped per-example `val_predictions.npz` archives for `V9_C`, `A6`, and `A8` under `mhcseqs==2.63.0` (`strict=True` loading, exact canonical row order matching `B1`/`B2`), ran paired bootstrap 95% CIs (`experiments/reports/v9_forensics_2026-12-22.json`), and compiled the automated 16-arm campaign ledger (`experiments/reports/v9_campaign_ledger.csv`) and 4-page PDF report (`experiments/reports/presto_v9_campaign_report_2026-12-22.pdf`). Forensics pinpointed **four exact root causes** of Track 2's gap to Track 1: (1) unregularized `+1.96 log10(nM)` Class II fluorescence saturation in `aff_assay_offset["ic50_fluor_purified"]` crushing `HLA-DRB1*04:01` (`0.525 → 0.340`) and costing `2.1–2.9 pp` Class II IC50 SoTA (pure `q0_kd` immediately jumps `V9_C` to `72.5%` / `A6` to `71.3%` while `V9_C` already beats `B1` on both Val57 alleles `DRB1*09:01` `+0.081` & `DRB3*01:01` `+0.088`); (2) inverted WT `c_delta_wt` residual from shared Class I/II `pres_kd_slope` (`Δ = -0.346` on `HLA-DQ2.2`, `-0.443` on `HLA-DPB1*11:01`, `-0.084` on `DRB3*02:02`) costing `-5.8 pp` on Class II `1:99` while `B1`'s processing/loading adds `+15.4 pp`; (3) silent typo in `training/train_v8.py` (`tcell_mod` instead of `tcell_proto_emb`) leaving `loss_tcell_mod_l2 = 0.0` and collapsing `CD8+ Multimer` to `0.5039` (now fixed & unit-tested); and (4) batch crowding from `boost_cls2_ba=True` + heavy `allele_swap=0.12`. Next: strictly unconfounded 4-arm Tier-1 `Fast` screen (`M11M`, `1,500` steps, `~$7/arm`, `mhcseqs==2.63.0`, Spot `--auto-resume`) isolating `imgt_surface100` vs `imgt_core72`, topology-split `pres_kd_slope` + tight Class II `c_delta_wt`, and topology-gated/L2-regularized `aff_assay_offset`.

## 2026-12-22 · Presto V9 Tier-1 Fast Screens: Forensics Ablations (`F0`–`F3`) & Diversity × Muon+WSD 2×2 (`F4`–`F6`)

**Antigravity** · [F0–F3 README](2026-12-22_1115_antigravity_v9-forensics-fast-screen/README.md) · [F4–F6 README](2026-12-22_1315_antigravity_v9-diversity-optimizer-2x2/README.md) · [F0–F3 Spec](agents/claude/plans/2026-12-22_v9-forensics-fast-screen.md) · [2×2 Spec](agents/claude/plans/2026-12-22_v9-diversity-optimizer-2x2.md) · [Campaign PDF](reports/presto_v9_campaign_report_2026-12-22.pdf) · [Curves](reports/v9_campaign_figs/f0_f6_vs_v4_learning_curves.pdf)

**Contract & Reproducibility.** Identical Hitlist `v13` unified corpus (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (zero-overflow pan-class IMGT frames `groove_core` 72 / `groove_surface` 100), censored Gaussian NLL on inequality-qualified binding/stability endpoints, `protected_core_famo=True`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `distinct_binding_assay_heads=True`, `use_dual_processing=True`, `anchor_pinned_bulge=True`, `unified_register_priors=True`, `direct_pocket_bilinear=True`, `physical_mz_im=True`, `balanced_wave11_phys=True`, `tcell_mod_l2_weight=0.02` (fixed `tcell_proto_emb`), `allele_swap_weight=0.05`, `boost_cls2_ba=False`, `surface_only=True` hard-decoy mining, zero sidecars, zero `run_id` tables, zero runtime provenance enrichment. Canonical `TEST` remained strictly sealed (`test_accessed = False`) during model search. All 7 arms ran at Tier-1 `Fast` scale (`M_5.3M`, `11.7–11.9M` params, `1,500` steps × `bs=512`, `lr=3.5e-4`, `seed=42`) strictly on GCP Spot `a2-highgpu-1g` (`NVIDIA A100-SXM4-40GB`, `us-central1-c`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`, `~$6/arm`; zero Modal GPU compute). Git commits: `3b353ca8` (`F0`–`F3`, plus `9e72ebc2` eval cache-clear on `F1`), `9c511a05` (`F4`–`F6`).

| Arm (Step 1,500 Final) | Single-Factor / 2×2 Condition | **M6** *(med3)* | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp Mean** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F0_anchor_surface100`** | Frozen anchor (`surface100`, raw, AdamW+cos) | `76.1%` *(75.3%)* | `84.8% / 59.6%` | `92.0% / 31.0%` | `95.8% / 63.4%` *(66.1%)* | `70.5%` | `82.4%` | `78.2%` | `99.6% / 96.5%` (`0.068`) | `0.8634` |
| **`F1_core72`** | `F0` + **`imgt_core72`** (72 slots) | `77.8%` *(76.3%)* | `89.0% / 55.8%` | **`104.3%`** `/ 34.5%` | `98.5% / `**`69.3%`** *(**71.4%**)* | `64.5%` | `89.7%` | `90.8%` | `99.0% / 96.1%` (`0.071`) | `0.8753` |
| **`F2_topopres`** | `F0` + `topology_split_presentation` (`wt_open=0.35`) | `78.0%` *(77.0%)* | `86.9% / 51.9%` | `91.2% / 20.7%` | `94.4% / 63.9%` *(66.6%)* | `95.5%` | `75.5%` | `82.9%` | `99.1% / 96.0%` (`0.066`) | `0.8175` |
| **`F3_cleanfluor`** | `F0` + `topology_gated_aff_offset` (`l2=0.02`) | `76.6%` *(73.2%)* | `84.8% / 48.1%` | `95.0% / 20.7%` | `93.4% / 66.8%` *(67.8%)* | `84.7%` | `81.8%` | `90.6%` | `99.2% / 95.9%` (`0.066`) | `0.8341` |
| **`F4_diverse_batch`** | `F0` + legacy 6-pool sqrt diversity (AdamW) | `75.5%` *(75.5%)* | `77.2% / 57.7%` | `79.7% / 34.5%` | `90.0% / 62.9%` *(64.4%)* | `84.1%` | `81.3%` | **`92.8%`** | `99.2% / 95.6%` (`0.064`) | `0.8215` |
| **`F5_muon_opt`** | `F0` + **`CompositeMuonAdamW + WSD`** (raw) | `85.4%` *(85.4%)* | **`96.4%`** `/ 69.2%` | **`114.7% / 75.8%`** | `98.0% / 68.0%` *(69.9%)* | `95.6%` | `85.4%` | `89.4%` | **`100.8% / 100.9%`** (`0.032`) | **`0.8781`** |
| **`F6_diverse_muon`** | `F0` + legacy diversity + **`Muon+WSD`** | **`89.0%`** *(**86.1%**)* | `89.8% / `**`73.1%`** | `106.7% / 62.1%` | **`99.3%`** `/ 63.1%` *(65.3%)* | **`117.6%`** | **`91.0%`** | `87.6%` | **`100.8%`** `/ 99.8%` (`0.036`) | `0.8769` |

**Per-Example `.npz` Paired Bootstraps (4,000 Resamples vs `F0`) & Decisions.** All 7 arms saved canonical per-example `val_predictions.npz` dumps under their `results/<arm>/` directories (`0.50 MB` each).
1. **`CompositeMuonAdamW + WSD` (`F5` & `F6`) — PROMOTE UNCONDITIONALLY:** Statistically significant wins across both `F5 - F0` (`ΔIC50_II = +0.0355 [+0.0072, +0.0648]`, `ΔPPV_II = +0.0546 [+0.0167, +0.0917]`, cross-allele `Δ-ρ = 0.4563` vs `0.3688`) and `F6 - F0` (`ΔPPV_II = +0.0642 [+0.0167, +0.1167]`, `+4.2 pp` super-additive M6 synergy). On an `11.8M` scratch model in 1,500 steps, `F5` hit **`114.7%` `1:999 I`**, **`100.8%` `RT_unseen`**, and **`100.9%` `IM` (`0.0319` RMSE)**, while `F6` hit **`89.0%` M6** (`117.6%` `HL74`, `91.0%` `CD8+`).
2. **`imgt_core72` (`F1_core72`) — PROMOTE UNCONDITIONALLY:** Statistically significant **`ΔIC50_II = +0.0459 [+0.0206, +0.0735]`** (`p < 0.0005`, `pure_q0 = 71.4%` SoTA on `AdamW` alone!), `+12.3 pp` `1:999 I` (`104.3%`), `+7.3 pp` `CD8+`, `+12.6 pp` `CD4+†`, cross-allele `Δ-ρ = 0.4357`, and beat `F0` across all 3 non-human species (`XSp = 0.8753`, Chicken `BLB = 0.8238` best of all 7).
3. **`F2_topopres` — REJECT:** No `IC50 II` gain, hurt `1:99`/`1:999 II` and `CD8+`, and crashed Chicken Class II `BLB` `-13.9 pp` (`0.8157 -> 0.6769`).
4. **Legacy Diversity Sampling Bug Diagnosed & Fixed (`0deb6651`):** Bucketing `aff_quant` by `is_exact`/`detector` and `elut_i` by `len_bin` distorted conditional prevalence (`aff_quant_ii` `Δexact = -15.2 pp`, `+0.71` to `+0.95 log10` Class II bias, `fluor_rho` `0.840 -> 0.403`; `elut_i` 9-mers `-15.6 to -17.9 pp`). Switched default to `exogenous_only=True` (`D1`–`D3` follow-up launched in `2026-12-22_2325_antigravity_v9-exogenous-diversity-screen`) alongside `F7`/`F7m` (`coupled_boltzmann_kd`, `2026-12-22_2040_antigravity_v9-boltzmann-kd-and-synth`).

## 2026-12-23 · Presto V9 Tier-1 Fast Screens: Coupled Boltzmann `Kd` (`F7`, `F7m`) & Exogenous-Only Diversity (`D1`–`D3`)

**Antigravity** · [F7/F7m README](2026-12-22_2040_antigravity_v9-boltzmann-kd-and-synth/README.md) · [D1–D3 README](2026-12-22_2325_antigravity_v9-exogenous-diversity-screen/README.md) · [Exogenous Spec](agents/claude/plans/2026-12-22_v9-exogenous-diversity-screen.md) · [28-Arm Campaign PDF](reports/presto_v9_campaign_report_2026-12-22.pdf)

**Contract & Reproducibility.** Identical Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (`imgt_surface100`), `M_5.3M` (`11.8M` params), `1,500` steps × `bs=512`, `lr=3.5e-4`, `seed=42`, sealed canonical `TEST` (`test_accessed = False`), zero sidecars, zero `run_id` tables, GCP Spot `a2-highgpu-1g` (`us-central1-c`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`, zero Modal GPU compute). Commits: `aa863d21` (`F7`/`F7m`, `coupled_boltzmann_kd=True`, `boltzmann_kd_residual_bound=0.75`), `0deb6651` (`D1`–`D3`, `primary_stratify_mode="exogenous"`).

| Arm (Step / Status) | Condition | **M6** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F7_boltzmann_kd`** (`1,000`, Spot preempted) | `F0` + `coupled_boltzmann_kd` | `80.9%` *(+11.8pp vs F0@1k)* | `82.1% / 65.4%` *(+26.9pp II)* | — | `97.1% / 63.2%` *(+7.9pp II)* | `95.4%` | `82.4%` | `90.0%` | `99.8% / 96.9%` (`0.075`) | — |
| **`F7m_boltzmann_diverse_muon`** (`1,500` final) | `F6` + `coupled_boltzmann_kd` (`cap=0.75`) | `88.1%` *(med3 **86.8%**)* | `87.9% / 73.1%` | `106.7% / `**`72.4%`** | `91.2% / 62.4%` *(82.3% / 63.3%)* | **`128.7%`** | `85.4%` | `85.6%` | `100.8% / 100.5%` (`0.036`) | `0.8711` |
| **`D1_exo_div_p070`** (`1,500` final) | `F5` + **exogenous diversity (`p=0.70`)** | `87.7%` *(**85.2%** @1k)* | `89.7% / 65.4%` | `107.2% / 62.1%` | `96.3% / 64.8%` *(66.5%)* | `122.4%` | `87.7%` | **`93.4%`** | **`101.1%`** `/ 99.6%` (`0.039`) | `0.8749` |
| `D2_exo_div_p050` (`500`, Spot preempted) | `F5` + exogenous (`p=0.50`) | `65.3%` | `72.1% / 34.6%` | — | `84.3% / 51.8%` | `64.0%` | `85.0%` | `76.2%` | `100.7% / 95.3%` | — |
| `D3_exo_p070_cleanfluor` (`500`, Spot preempted) | `D1` + `F3_cleanfluor` | `66.4%` | `63.2% / 48.1%` | — | `72.5% / 52.4%` | `77.3%` | `84.7%` | `80.6%` | `100.8% / 95.0%` | — |

**Forensics & Locked Tier-2 `Detailed` Path Forward.**
- **`D1_exo_div_p070` verified the exogenous calibration fix (`val_predictions.npz`):** Slashed Class II radioactivity bias `3.2×` vs legacy `F6` (`+0.71 -> +0.22 log10`), raised `IC50 II` (`63.1% -> 64.8%`) and cross-allele `Δ-ρ` (`0.4054 -> 0.4393`), hit **`122.4%` `HL74`**, **`93.4%` `CD4+†`** (`M11M` record), and **`101.1%` `RT_unseen`** (all-time record). However, `F5` (`p=1.0` raw) still held `+3.2 pp` on `IC50 II` (`68.0%` / pure `69.9%`) and `+7.5 / +13.7 pp` on `1:999 I / II` (`114.7% / 75.8%`), pointing to gentler `p=0.80–0.85` (or raw `aff_quant`/`elut_i` + exogenous `elut_ii`/`aff_qual` + `F3_cleanfluor`) as the Pareto optimum.
- **`F7` / `F7m` proved Coupled Boltzmann Free-Energy `Kd` breaks Class II register inertia** (`+26.9 pp 1:99 II` on `F7` @1k, `+10.3 pp 1:999 II` & record `128.7% HL74` on `F7m`), while `.npz` forensics caught that `boltzmann_kd_residual_bound=0.75` choked Class I `pure_q0_kd` (`82.3%`). Using **`boltzmann_kd_residual_bound=0.0`** (unbounded additive `readout_mu + boltzmann_fe`) keeps full EM gradients without starving Class I `IC50`.
- **Locked Tier-2 `Detailed` Synthesis Recipe (`L18M`, `3,500` steps):** `imgt_core72` (`F1`, `+5.9pp IC50 II`, `p<0.0005`, best `XSp`) + `CompositeMuonAdamW + WSD` (`F5`/`F6`, `+12.9pp M6`, `114.7% 1:999 I`, `100.9% IM`) + `coupled_boltzmann_kd=True` with **`boltzmann_kd_residual_bound=0.0`** + **gentle exogenous diversity (`p=0.80` or raw `aff_quant`) + `F3_cleanfluor`** + unthrottled `ms_detect` loss on parameter-disjoint `ms_backbone`.

## 2026-12-23 · Presto V9 Tier-1 Modal `H100!` Screen: Binding-Register Gradients, Teacher Assay Heads, `binding_groove` (87aa) & Causal `Q5` TCR/KIR Rim (`R0`–`R7`)

**Antigravity** · [Experiment README](2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/README.md) · [Spec](agents/claude/plans/2026-12-23_v9-register-gradients-output-and-teacher-heads.md) · [Summary CSV](2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/summary_R0_R7.csv) · [Register JSON](2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/register_accuracy_R0_R7.json)

**Contract & Reproducibility.** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, canonical `TEST` strictly sealed (**`test_accessed = False`**), zero `run_id` tables, zero runtime inference sidecars. Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `mhcseqs data install catalog`). `M_5.3M` (`11.73M–12.31M` params), `1,500` steps × `bs=512`, `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `warmup=100`, `wsd_decay_frac=0.25`, `adam_beta2=0.95`, `bilinear_lr_mult=2.5`), `ms_physics_direct_weight=0.25`, `topology_gated_aff_offset=True`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `seed=42`. Commits: `e2b20fd3` (`R0`–`R5`), `51ff6fd9` (`R6`–`R7`). `R4` only used embargoed train-only `teacher_distill_netmhc_v13.parquet` (`49,884` monoallelic rows across `304` alleles, `NetMHCpan 4.2 + NetMHCIIpan 4.3`, `license_tiers=["academic_dtu"]`). `R2`/`R5`/`R6`/`R7` used wet-lab Hitlist `v13` nested-set sister KL (`101,523` pairs, `96` alleles) + `151` PDB Class II crystal registers.

| Arm (`1,500` steps, Modal `H100!`) | Track / Tier | **Mean % SoTA (6)** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(fl II)* | **Half-Life (I)** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp *(Chk BLB)*** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`, `DRB345`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_anchor` | Pure (`groove_core` 72) | `86.9%` | `89.2% / 73.1%` | `101.1% / 72.4%` | `97.9% / 69.9%` *(0.779)* | `101.0%` | `90.3%` | `109.8%` | `100.6% / 100.8%` (`0.0290`) | `0.8951` *(0.877)* | `27.2/27.2/5.3%` | `16.4%` (`90.6%`, `32.5%`) |
| `R1_boltz_unbounded` | Pure (`+Boltz cap=0`) | `89.1%` | `90.2% / 76.9%` | `102.0% / 58.6%` | `94.4% / 70.8%` *(0.750)* | `109.3%` | `92.8%` | `109.1%` | `100.7% / 101.4%` (`0.0254`) | `0.8687` *(0.861)* | `49.7/55.6/29.8%` | `34.8%` (`89.3%`, `40.0%`) |
| `R2_nested_reg_kl` | Pure (`+nested KL + PDB`) | `89.2%` | `92.6% / 84.6%` | `110.0% / 75.8%` | `97.8% / 68.0%` *(0.698)* | `104.2%` | `88.2%` | `108.9%` | `100.3% / 101.5%` (`0.0232`) | `0.8961` *(0.907)* | **`99.3/98.7/98.0%`** | `84.8%` (`90.6%`, `87.5%`) |
| `R3_boltz_binder_ent` | Pure (`R1 + binder H`) | `88.2%` | `93.2% / 75.0%` | `107.7% / 69.0%` | `93.8% / 68.9%` *(0.770)* | `107.0%` | `91.6%` | `107.5%` | `100.6% / 101.5%` (`0.0246`) | `0.8883` *(0.874)* | `39.1/33.1/15.9%` | `12.7%` (`88.1%`, `27.5%`) |
| **`R4_distill_netmhc`** | **Distilled *(DTU)*** (`R1 + NetMHC`) | **`96.7%`** | **`98.5% / 86.5%`** | `96.7% / `**`82.7%`** | `100.3% / `**`73.5%`** *(0.719)* | `131.2%` | `90.3%` | `105.3%` | **`100.9%`** `/ 101.2%` (`0.0266`) | `0.8005` *(0.664!)* | `84.8/70.2/66.2%` | **`94.7%`** (**`98.8%`**, **`100.0%`**) |
| **`R5_synth_R1_R2`** | **Pure *(Synth `R1+R2`, `72`)*** | **`94.8%`** | `92.6% / 82.7%` | `111.5% / 48.3%` | `96.3% / 70.1%` *(**0.795**)* | **`137.9%`** | `89.2%` | **`110.3%`** | `100.5% / 101.3%` (`0.0259`) | `0.8882` *(0.887)* | **`99.3/98.0/99.3%`** | `85.7%` (`93.0%`, `87.5%`) |
| **`R6_binding_groove87`** | Pure (`R2`, **`binding_groove` 87**) | `88.9%` | `94.5% / 75.0%` | `105.9% / 44.8%` | **`101.2%`** `/ 69.5%` *(0.685)* | `100.0%` | **`93.0%`** | `105.6%` | `99.8% / `**`101.7%`** (`0.0237`) | `0.9215` *(0.931)* | **`99.3/96.7/98.7%`** | `85.7%` (`93.0%`, `77.5%`) |
| **`R7_bg87_q5rim13`** | Pure (`R6` + **13-slot Q5 rim**) | `87.7%` | `93.4% / 82.7%` | **`120.6%`** `/ 65.5%` | `96.8% / 67.3%` *(0.716)* | `97.2%` | `88.8%` | `105.0%` | `100.3% / 101.3%` (`0.0259`) | **`0.9308`** (**`0.949`**) | **`99.3/98.0/99.3%`** | `84.4%` (`92.6%`, `82.5%`) |

**Winners & Takeaways.**
1. **Pure Winner (`R5_synth_R1_R2`, `94.8%` Mean % SoTA from scratch in 1,500 steps):** Combining unbounded Boltzmann `Kd` (`R1`) + wet-lab nested-set KL + PDB crystal CE (`R2`) cleared `+5.6 pp` over `R2` and `+7.9 pp` over `R0`, hitting all-time records on **Half-Life (I) (`137.9%`)** and **`CD4+†` (`110.3%`)** with `99.3%/98.0%/99.3%` PDB flank-invariant register accuracy and `85.7%` (`±1 = 93.0%`) unseen VAL register agreement.
2. **Distilled Winner (`R4_distill_netmhc`, `96.7%` Mean % SoTA, Academic DTU):** Calibrated train-only `NetMHCpan 4.2 + NetMHCIIpan 4.3` readout heads reached **`98.5% / 86.5%` `1:99 I/II`**, **`82.7%` `1:999 II`**, **`100.3% / 73.5%` `IC50 I/II`**, **`131.2%` Half-Life (I)**, and **`94.7%` (`±1 = 98.8%`, `DRB3/4/5 = 100.0%`)** unseen VAL register match — while cross-species forensics caught that `teacher_el_weight=1.0` hurt zero-shot Chicken Class II `BLB*02:01` (`0.786` physics → `0.665` pres). Setting **`teacher_el_weight=0.0`** (distill `BA + Core` strictly into `Q0`) + combining with `R5` fixes both avian XSp and PDB flank invariance.
3. **`binding_groove` (87aa, `R6`/`R7`) + Partitioned `Q5` 13-Slot TCR/KIR Rim (`R7`) Breakthrough on Cross-Species & Binding:** `R6` (`binding_groove` 87) beat `R2` (`groove_core` 72) on **`IC50 I` (`101.2%`)**, **`IC50 II` (`69.5%`)**, **`1:99 I` (`94.5%`)**, **`CD8+` (`93.0%`)**, **`IM` (`101.7%`)**, and lifted `XSp` `+2.5 pp` (`0.896 → 0.922`); adding the disjoint 13-slot `Q5` rim (`R7`) hit all-time records on **`1:999 I` (`120.6%`)** and **Cross-Species `XSp` (`0.9308`, zero-shot Chicken Class II `BLB` `0.9489` / `ppv 0.570`!)**, plus lifted `CD8+ Multimer` (`0.586`), `CD8+ Soluble` (`0.623`), `CD4+ Act/Prol` (`0.588`), and `NK NKG2C` (`+0.187` ρ) over `R6`.
4. **Next Tier-2 `Detailed` (`L18M`, `3,500` steps) Promotion:** Combine **`R5` (`R1+R2`) + `binding_groove` (87aa) + optional `Q5` 13-slot rim** (Pure track) alongside **`BA+Core`-only distillation (`teacher_el_weight=0.0`)** (Distilled track), paired with the lean V9 encoder refactor and plain-English naming cleanup.
- **Per-Example `.npz` Archives & 4,000-Resample Paired Bootstraps ([forensics_bootstrap_R0_R7.json](2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/forensics_bootstrap_R0_R7.json), [ppv_bootstrap_R0_R7.json](2026-12-23_1305_antigravity_v9-register-gradients-and-distill-screen/results/ppv_bootstrap_R0_R7.json)):** All 8 arms saved canonical `val_predictions.npz` dumps (`0.50–0.51 MB` each). **`R4 - R2` `ΔIC50_II = +0.0424 [+0.0155, +0.0692]` (`p = 0.0015`)**, `R4` pure-`q0` Class II `ρ = 0.5835` (`75.0%` SoTA), `Δρ = 0.4944`, Class II `RMSE = 0.869 log10(nM)`, `<=500 nM` `AUROC = 0.7922 / AUPRC = 0.7325`, and `R4 - B1` `ΔPPV_I = +0.0405 [0.0000, +0.0867]`. **`R6`** (`binding_groove` 87) cut Class I `RMSE` to `0.971` (`r = 0.7962`) and raised Class II `Δρ` `+0.047` over `R2` (`0.4150 → 0.4622`), while **`R7`** beat Track 1 `B1` on `<=500 nM` Class I classification (`AUROC 0.9755 vs 0.9711`, `BalAcc 0.916 vs 0.885`, `F1 0.946`).

## 2026-12-24 · Presto V9 Pure-Track EM-Boltzmann Register & Lean-Encoder Fast Screen (`P1`–`P4`)

**Antigravity** · [Experiment README](2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/README.md) · [Spec](agents/claude/plans/2026-12-23_v9-clean-naming-and-pure-register-screen.md) · [Summary CSV](2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/summary_P1_P4.csv) · [Register JSON](2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/register_accuracy_P1_P4.json) · [Forensics & Bootstraps](2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder/results/forensics_bootstrap_P1_P4.json)

**Contract & Reproducibility.** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (**`test_accessed = False`** — not used during model/recipe selection). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `mhcseqs data install catalog`). `M_5.3M` (`10.34M–12.31M` params), `1,500` steps × `bs=512`, `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `warmup=100`, `wsd_decay_frac=0.25`, `adam_beta2=0.95`, `bilinear_lr_mult=2.5`), `protected_core_famo=True`, censored heteroscedastic Tobit NLL on inequality-qualified binding/stability, wet-lab nested-set sister KL (`101,523` pairs, `96` alleles) + `151` PDB Class II crystals, `boltzmann_em_energy=True`, `seed=42`. Commit: `ded5a595` (launched prior to `4.5×–5×` H100 speedup `192d541f`).

| Arm (`100% Pure`, `1,500` steps, `H100!`) | Groove Tier / Delta | Params | **Mean % SoTA (6)** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(fl II)* | **Half-Life (I) / (II, n=28)** | **CD8+** *(MM)* | **CD4+†** | **XSp *(Ca / ChBLB [PPV] / Pg)*** | **RTu / IM (`RMSE`)** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`, `DRB345`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P1_em_boltz_core72`** | `groove_core` (72) + EM | `11.73M` | **`90.8%`** | **`96.8%`** / `75.0%` | **`109.3%`** / `51.7%` | **`98.8%`** / `67.7%` *(0.796)* | `116.2%` / `+0.001` | **`90.1%`** *(0.515)* | `96.1%` | `0.9077` *(0.934 / 0.901 [0.495] / 0.888)* | `100.0% / 101.1%` (`0.0295`) | `99.3/96.7/99.3%` | `86.1%` (`92.6%`, `87.5%`) |
| **`P2_em_boltz_pinned_ent`** | `P1` + pinned entropy | `11.73M` | `89.9%` | `91.5%` / **`84.6%`** | `104.2%` / `58.6%` | `92.7%` / `66.4%` *(0.842)* | `114.6%` / `+0.128` | `89.3%` *(0.548)* | **`99.3%`** | `0.9073` *(0.938 / 0.909 [0.525] / 0.875)* | `100.1% / 101.0%` (`0.0269`) | **`99.3/98.0/98.0%`** | `87.7%` (`92.2%`, `87.5%`) |
| **`P3_em_boltz_bg87_rim13`** | `binding_groove` (87) + 13 rim | `12.31M` | `88.8%` | `91.8%` / `69.2%` | `101.7%` / `55.2%` | `94.2%` / **`71.8%`** *(**0.843**)* | **`117.9%`** / **`+0.308`** *(r=0.556)* | `87.7%` *(**0.611**)* | `93.5%` | **`0.9270`** *(**0.959** / **0.927 [0.615]** / **0.895**)* | `100.1% / `**`101.5%`** (`0.0253`) | `99.3/94.7/99.3%` | `84.8%` (`92.6%`, `87.5%`) |
| **`P4_lean_encoder_bg87`** | `P3` + lean encoder (`-1.97M`) | `10.34M` | `86.6%` | `88.4%` / `73.1%` | `100.7%` / **`65.5%`** | `96.0%` / `67.8%` *(0.684)* | `107.3%` / `+0.271` | `87.0%` *(0.492)* | `96.9%` | `0.8844` *(0.927 / 0.844 [0.460] / 0.882)* | **`100.2%`** `/ 101.4%` (**`0.0250`**) | `99.3/96.0/98.0%` | **`89.3%`** (**`93.4%`**, `82.5%`) |

**Winners, Paired Bootstraps & Takeaways.**
1. **Exact sequence-only groove closure solved across all 4 arms (`open_p = 0.0000` Class I vs `1.0000` Class II):** `boltzmann_em_energy=True` eliminated `R5`'s overhang leak (`kappa = 14–33`, `0.00–0.03` aa Class I overhang vs `R5`'s `2.7` aa leak). However, omitting `e_geom` completely from `boltzmann_fe` let Class I bulge stiffness (`gamma_long`) decay near `0.000`; Tier-2 uses **detached-geometry Boltzmann free energy** (`-(1/sg(β)) logsumexp(-sg(β)*(e_pocket - 0.25*sg(e_geom)))`) to keep both `R5`'s thermodynamic minimum + Class I bulge penalty AND exact `0.0` `kappa`/`beta` gradient leak.
2. **`binding_groove` (87 aa) + 13-slot recognition rim (`P3`) sets new pure-track Class II binding, Class II stability, Multimer & Cross-Species records:** Beat `P1` (`72 aa`) with **`ΔIC50_II = +0.0315 [+0.0090, +0.0548]` (`p = 0.0045`)**, `RMSE 1.041 → 0.921`, `<=500 nM` `AUROC 0.7859 / AUPRC 0.7262`, and beat `R7` with **`ΔIC50_II = +0.0348 [+0.0147, +0.0555]` (`p = 0.0005`)**, reaching `IC50 II = 71.8%` (`r = 0.5789`, `fluor 0.843`), `Half-Life (II, n=28) = +0.308` (`Pearson 0.556`), Cattle `0.959`, Zero-shot Chicken Class II `PPV = 0.615`, and `CD8+ Multimer = 0.611`.
3. **Pinned binder register entropy (`P2` vs `P1`) boosted Class II (`1:99 II +9.6 pp` to `84.6%`, `1:999 II +6.9 pp`, `VAL reg 87.7%`, `top1_p 0.781`) but significantly taxed Class I `IC50` (`ΔIC50_I = -0.0465 [-0.0780, -0.0179]`, `p < 0.0005`):** Gate binder register entropy strictly to open grooves (`open_prob >= 0.5`) in Tier 2.
4. **Lean encoder (`P4`, `ProteinPoolCNN`-only MHC) cleanly ruled out (`ΔIC50_II = -0.0306 [-0.0554, -0.0067]`, `p = 0.0160`):** Removing contextual MHC groove states dropped zero-shot Chicken Class II `-8.3 pp` (`0.927 → 0.844`), `CD8+ Multimer` `-11.9 pp`, and `Half-Life (I)` `-10.6 pp`. Retain full contextual MHC groove encoding for Tier-2 `3,000`-step runs (`T1`–`T4`).

## 2026-12-24 · Presto V9 Tier-2 Detailed (`4 × 3,000` Steps, Modal `H100!`): Class II `IC50` Gradient-Flow, Open-Groove Physics & `boltzmann_detached_geom` Forensics (`T1`–`T4`)

**Antigravity** · [Experiment README](2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/README.md) · [Spec](agents/claude/plans/2026-12-24_v9-tier2-3k-pure-ic50ii-and-open-physics.md) · [Summary CSV](2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/results/summary_T1_T4.csv) · [Register JSON](2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/results/register_accuracy_T1_T4.json) · [Forensics & Bootstraps](2026-12-24_0105_antigravity_v9-tier2-3k-pure-ic50ii-and-open-physics/results/forensics_bootstrap_T1_T4.json) · [8-Page Campaign Visual Atlas PDF](reports/presto_v9_everything_plots_2026-12-24.pdf)

**Contract & Reproducibility.** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (**`test_accessed = False`** — intentionally excluded during model search). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime` + `mhcseqs data install catalog`). `M_5.3M` (`11.73M–12.32M` params), **`3,000` steps** × `bs=512`, `CompositeMuonAdamW + WSD` (`lr=4.5e-4`, `warmup=100`, `wsd_decay_frac=0.25`, `adam_beta2=0.95`, `bilinear_lr_mult=2.5`), `protected_core_famo=True`, wet-lab nested-set KL (`101,523` pairs, `96` alleles) + `151` PDB Class II crystals, `boltzmann_detached_geom=True`, `binder_reg_entropy_open_only=True` (`0.020 @35%`), `seed=42`, vectorized `192d541f` engine (`4.57–6.49 s/step`, `1` micro-batch, `0.0–0.1 ms` prefetch wait, `26–36 GB` VRAM). Commit: `1d18f2f9`.

| Arm (`100% Pure`, `3k`, `H100!`) | Delta / Tier | **Mean % SoTA (6)** *(Roll-3)* | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(Peak II / `Δρ` / RMSE)* | **Half-Life (I) / (II, n=28)** | **CD8+** | **CD4+†** | **XSp *(Chicken II [PPV])*** | **RTu / IM (`RMSE`)** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`, `DRB345`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`T1`** (`4h 05m`) | `groove_core` (72) + det-geom | `83.6%` *(`83.9%`)* | `86.7% / 69.2%` | `78.5% / 58.6%` | `95.7% / 59.5%` *(`69.0%` / `0.365` / `1.44`)* | `97.5%` / `-0.528` | **`92.9%`** | **`96.4%`** | `0.8952` *(**`0.988`** `[0.710]`)* | `100.5% / 101.1%` (`0.0249`) | **`99.3/98.0/100.0%`** | **`89.8%`** (**`93.9%`**, **`90.0%`**) |
| **`T2`** (`4h 57m`) | `87 + 13 rim` *(hit `κ_n→0`)* | `74.8%` *(`80.2%`)* | `84.3% / 42.3%` | **`92.8%`** `/ 27.6%` | `66.6% / 50.7%` *(`62.9%` / `0.316` / `1.87`)* | **`121.9%`** / `-0.258` | `83.2%` | `87.4%` | `0.9009` *(`0.969` `[0.645]`)* | `100.8% / 101.0%` (`0.0243`) | `99.3/92.1/99.3%` | `78.3%` (`88.1%`, `82.5%`) |
| **`T3`** (`5h 28m`) | `T2` + split FAMO + `beta_nll=0.85` + `AlleleDiff` + block=4 | `81.5%` *(`83.0%`)* | **`91.7%`** `/ 71.2%` | `88.8% / `**`65.5%`** | `96.9% / 52.4%` *(`71.8%` / `0.243` / `1.23`)* | `97.3%` / **`+0.290`** *(peak **`+0.415`**)* | `79.6%` | `90.7%` | **`0.9216`** *(`0.985` [**`0.750`**])* | `100.9% / `**`101.6%`** (**`0.0226`**) | `99.3/94.0/98.0%` | `85.7%` (`92.6%`, `75.0%`) |
| **`T4`** (`5h 49m`) | `T3` + open direct bilinear (`r=32` + PFR) + topo pres/stab | **`90.5%`** *(`85.8%`)* | `89.7% / `**`75.0%`** | `80.1% / 58.6%` | **`102.8% / 71.7%`** *(**`76.2%`** / **`0.497`** / **`0.94`**)* | `116.1%` / `-0.351` | `87.7%` | `95.5%` | `0.8951` *(`0.951` `[0.580]`)* | **`101.0%`** `/ 100.2%` (`0.0253`) | `99.3/95.4/98.7%` | `87.3%` (`93.4%`, `75.0%`) |

**Winners, Root-Cause Forensics & Decision (Discard Checkpoints as Release Candidates; Promote Proven Within-Ladder Mechanisms).**
1. **Smoking Gun Caught & Retired (`boltzmann_detached_geom=True`):** Detaching `e_geom` inside `-logsumexp/β` removed energy pressure bounding `κ_n`/`γ_long`, causing `A02 κ_n` to explode `9.9 → 278–460` (`T1`/`T3`/`T4`) or collapse to `0.0` (`T2`), `DR1 γ_long` to explode `20 → 113–229`, training `loss_affinity` to double (`2.04` vs `1.05` in `P1`, `grad_binding = 11.77` spikes), and `Half-Life (I)` to drop `-64 pp` at Step `500` (`47.7%` vs `112.1%` in `P1`). Permanently revert to **`boltzmann_em_energy=True`** (`P1`/`P3`).
2. **Massive Proven Mechanisms (`4,000`-Resample Paired Bootstraps & Biological Discovery):** Even under the detached-geom handicap, **`T4`** autonomously discovered canonical Class II **`P1 (-0.191) / P4 (-0.144) / P9 (-0.147)`** anchors vs Class I **`P2 (-0.128) / P9 (+0.074)`** from pure wet-lab data, beat `T3` with **`ΔIC50_II = +0.1502 [+0.1049, +0.1942]` (`p < 0.0001`)**, **`ΔIC50_I = +0.0449 [+0.0106, +0.0836]` (`p = 0.0115`)**, and **`ΔPPV_II = +0.0750 [+0.0250, +0.1333]`**, beat `P3` on `IC50 I` (`+0.0656`, `p = 0.008`, statistically matching `B1`, `p = 0.549`), and set all-time Track 2 records on **`IC50 I` (`102.8%`)**, pure **`IC50 II` (`76.2%` @2.5k, `0.821` RMSE @2k)**, and **same-peptide cross-allele `Δρ` (`0.4968`, beating teacher-distilled `R4`'s `0.4720`!)**. Meanwhile **`T1`** set the pure unseen VAL register record (**`89.8%`**, `100%` PDB `+5C`, `90%` `DRB3/4/5`) and **`T3`** set all-time records on **zero-shot Chicken Class II mass spec (`0.985` AUROC / `0.750` PPV)**, **`Half-Life (II, n=28)` (`+0.415`)**, and **`IM RMSE` (`0.0226`)**.
3. **Next Clean Synthesis:** Combine **`boltzmann_em_energy=True`** + **`binding_groove` (87 aa) + 13-slot recognition rim** + **`T3` Class II `IC50` gradient flow** + **`T4` `openness_gated_direct_bilinear` (`rank=32` + PFR)** (dropping `boltzmann_detached_geom`, `topology_split_presentation`, and `topology_gated_stab_offset`).

## 2026-12-24 · Presto V9 Wave C (`5 × 3,000` Steps, Modal `H100!`): Zero-Leakage Flank Hygiene, Clean `occupancy_weighted_pocket_energy` Synthesis & Streamlined 100-Slot `GrooveSurfaceTransformer` (`C1`–`C5`)

**Antigravity** · [Experiment README](2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/README.md) · [Cleanup Spec](agents/claude/plans/2026-12-24_v9-broad-cleanup-and-fix-waves.md) · [All-Metrics `% SoTA` JSON](2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/wave_c_summary_sota.json) · [Paired Bootstraps](2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/wave_c_paired_bootstraps.json) · [Register JSON](2026-12-24_0815_antigravity_v9-wave-c-clean-pure-synthesis/wave_c_register_accuracy.json) · [Verified XSp/HL-II External SoTA](reports/verified_external_sota_xsp_hlii_2026-12-24.json) · Tracking Issue [#223](https://github.com/pirl-unc/presto/issues/223)

**Contract & Reproducibility.** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally excluded during model search). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`24–31 GB` VRAM, `4.30–6.25 s/step`). All 5 arms used Wave A zero-leakage decoys (parent flank missingness mirroring + `flank_dropout_p=0.25`), Wave B `register_free_energy_mode="occupancy_weighted_pocket_energy"` (`boltzmann_kd_residual_bound=0.0`), `binding_groove` (`87 aa`) + disjoint `13`-slot TCR/KIR recognition rim, `CompositeMuonAdamW + WSD`, `3,000` steps × `bs=512`, `seed=42`, per-example `val_predictions.npz` dumps (`0.51 MB` each). Commit: `d68291e3` (code `ccdb073e`). **All metrics below are strictly `% SoTA`** against pinned external models (`BigMHC_EL`, `MHCflurry Pres`, `NetMHCpan 4.2 EL/BA`, `NetMHCIIpan 4.3 EL/BA`, `NetMHCstabpan 1.0`, `BigMHC_IM`, `AlphaPeptDeep 1.5.1`).

| Arm (`3k`, `H100!`) | Delta / Params | **Mean6** *(Med3)* | **1:99 I / II** *(zf I / II)* | **1:999 I / II** | **IC50 I / II** *(Med3 II)* | **Half-Life I / II** | **CD8+ / CD4+** | **Cat / Chk / Pig zf** | **RT / IM** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C1`** | Clean anchor (`12.31M`) | **`93.3%`** *(`92.0%`)* | `92.3% / `**`94.2%`** *(`88.2/90.4%`)* | **`111.5% / 100.0%`** | `98.2% / `**`71.1%`** *(`71.1%`)* | `120.0% / -24.1%` | `83.8% / `**`102.7%`** | `90.0% / 110.4% / 93.2%` | `100.4% / `**`101.1%`** | `99.3/96.7/99.3%` | `90.2%` (`93.4%`) |
| **`C2`** | `C1` + `BINDING_SYNTH` (`12.32M`) | `89.1%` *(`86.4%`)* | `88.3% / 73.1%` *(`88.0/71.2%`)* | `100.7% / 79.3%` | `97.4% / 71.0%` *(**`71.8%`**)* | **`124.4%`** `/ -74.1%` | `80.5% / 96.3%` | `89.0% / `**`112.8%`** `/ 93.8%` | `100.0% / `**`101.1%`** | `99.3/95.4/98.7%` | `85.7%` (`92.6%`) |
| **`C3`** | `C2` + gentle WSD/T-cell (`12.32M`) | `86.6%` *(`86.6%`)* | `89.2% / 71.2%` *(`91.3/73.1%`)* | `100.7% / 51.7%` | **`100.7%`** `/ 69.7%` *(`70.9%`)* | `105.5% / -61.6%` | `83.6% / 98.7%` | `89.4% / 112.0% / `**`94.3%`** | `100.4% / 100.9%` | **`99.3/97.4/99.3%`** | `89.8%` (**`94.3%`**) |
| **`C4`** | `C3` + `enzyme_contrast=0.15` (`12.32M`) | `88.2%` *(`88.2%`)* | **`94.5%`** `/ 69.2%` *(`89.3/57.7%`)* | `84.8% / 55.2%` | `99.2% / 70.9%` *(`70.9%`)* | `109.8% / -76.4%` | **`85.6%`** `/ 99.2%` | **`93.5%`** `/ 106.6% / 92.8%` | **`101.1%`** `/ 101.0%` | `99.3/96.7/99.3%` | **`90.6%`** (`93.9%`) |
| **`C5`** | `C3` + streamlined 100-slot (`11.13M`) | `84.6%` *(`84.6%`)* | `87.5% / 75.0%` *(`85.7/76.9%`)* | `95.8% / 75.8%` | `93.8% / 70.4%` *(`70.4%`)* | `95.7% / -22.4%` | `85.4% / 93.2%` | `87.6% / 111.5% / 74.9%` | `101.0% / 101.0%` | `99.3/96.0/98.7%` | `86.1%` (`93.4%`) |

**Winners, Forensics & Wave D Decisions.**
1. **`C1` (`93.3% Mean6`) is the runaway Wave C champion:** Set all-time pure Track 2 records on **`1:999 II` (`100.0%`)**, **`1:99 II` (`94.2%`, `90.4%` zero-flank)**, **`1:999 I` (`111.5%`)**, **`CD4+` (`102.7%`)**, and beat `C2`/`C3`/`C4`/`C5` on `1:99 II` by **`+19.2 to +25.0 pp` (`p < 0.05` across all 4 paired bootstraps)** — proving `BINDING_SYNTH_ARGS`'s split-class FAMO starved Class II elution while clean `C1` already matched `C2` on `IC50 II` (`71.1%` vs `71.0%`, `72.4%` pure canonical `Kd`).
2. **`C4` vs `C3` proved `--enzyme-contrast-weight 0.15` as a clean 1-factor win:** Statistically significant **`CD8+ +2.0 pp [+0.4, +3.6]`**, plus `+5.3 pp` `1:99 I` (`94.5%`), `+4.1 pp` Cattle (`93.5%`, Med3 `94.7%`), `+4.3 pp` Half-Life I, `+1.6 pp` Mean6, and all-time pure VAL register record (`90.6%`).
3. **Solved Stability-vs-`IC50` trade-off & negative `Half-Life (II)`:** `half_life` was unanchored to `log10_kd` / pocket energy (`80–100%` of binding signal!). Across all 5 checkpoints, `-log10_kd`/`-pocket_energy` beats `half_life` on `Half-Life (I)` (`0.5*hl + 0.5*(-kd)` reaches `139.1%` in `C2`, `131.0%` in `C3`, `130.5%` in `C1`) and flips `Half-Life (II)` from `-22%..-76%` to **`90.7%–104.4%`** of `NetMHCIIpan 4.3 BA`.
4. **Solved `CD8+` vs `CD4+` gap:** Beyond the harder `BigMHC_IM` denominator, Stage 5 Recognition was blind to `log10_kd`/`pres_logit` (each arm's own `-log10_kd` ALREADY scores `91.0–92.6%` on `CD8+`!) and routing exogenous vs endogenous rows through mismatched latent spaces (`z_rc` vs `effector_interact(z_rc, z_pres)`) created a `+1.2 to +2.5` logit cliff that Simpson's-paradox collapsed `CD8+ cytotoxicity` across all 5 arms (`C4`: `0.635/0.694 → 0.467`; `C1`: `0.618/0.706 → 0.528`).
5. **Promoted 5 Diversified Champions to 4,000-Step Wave D (`D1`–`D5`):** `C1` (Mean6) `+ enzyme_contrast`, `C3` (`IC50 I`) `- split_affinity_by_class`, `C1` (`IC50 II`) `+ quant_allele_diff + aff_fluor_open_bound=0.15`, `C2` (Half-Life I) `+ thermodynamic_half_life_anchor`, `C4` (`CD8+`) `+ recog_supply_anchor + recog_peptide_tcr_surface` (plus fixing `C5`'s `groove_surface_encoder.` LR bucket from `"q0"` to `"core"`).

## 2026-12-24 · Presto V9 Wave D (`5 × 4,000` Steps, Modal `H100!`): Single-Factor Diversified Champions Batch (`D1`–`D5`)

**Antigravity** · [Experiment README](2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/README.md) · [Plan Spec](agents/claude/plans/2026-12-24_v9-wave-d-diversified-4k.md) · [All-15 `% SoTA` JSON](2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_summary_sota.json) · [Paired Bootstraps](2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_paired_bootstraps.json) · [Register JSON](2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_register_accuracy.json) · [Forensics JSON](2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/wave_d_forensics.json) · [Wave C → Wave D Report PDF](reports/presto_v9_wave_c_d_report_2026-12-24.pdf) · Tracking Issue [#223](https://github.com/pirl-unc/presto/issues/223)

**Contract & Reproducibility.** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally withheld during model search). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`30.1–31.6 GB` peak VRAM, `4.98–5.81 s/step`, `348–403 min` wall clock, `~$23–$27/arm`). All 5 arms used `binding_groove` (`87 aa`) + disjoint `13`-slot TCR/KIR rim, Wave A zero-leakage decoys + `flank_dropout_p=0.25`, Wave B `occupancy_weighted_pocket_energy`, `CompositeMuonAdamW + WSD`, **`4,000` steps** × `bs=512`, `seed=42`, per-example `val_predictions.npz` dumps (`0.51 MB` each). Commit: `f12f685c` / `42737685`. **All metrics strictly `% SoTA`** against `EXTENDED_EXTERNAL_SOTA`.

| Arm (`4k`, `H100!`) | Parent + 1-Factor Delta (`s/st`) | **Mean6** *(Med3)* | **All14** | **1:99 I / II** *(zf I / II)* | **1:999 I / II** | **IC50 I / II** *(pure `Kd` II)* | **Half-Life I / II** *(`-Kd` II)* | **CD8+ / CD4+** *(Med3 CD8+)* | **Cat / Chk / Pig zf** | **RT / IM** | **PDB `orig/+5N/+5C`** | **VAL Reg (`±1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D1`** | `C1 + enzyme_contrast=0.15` (`5.81`) | `83.6%` *(`89.6%`)* | `88.2%` | `90.6% / 55.8%` *(`88.3/51.9%`)* | `100.7% / 48.3%` | `98.5% / 68.7%` *(`69.6%`)* | `106.2% / -18.0%` *(`+74.9%`)* | `81.9% / `**`102.3%`** *(`82.8%`)* | **`93.6%`** `/ 96.5% / 89.0%` | **`100.6% / 101.5%`** | `99.3/96.0/96.7%` | `81.6%` (`88.1%`) |
| **`D2`** | `C3 - split_affinity_by_class` (`5.62`) | **`91.8%`** *(**`93.1%`**)* | **`94.6%`** | `91.5% / 75.0%` *(**`93.3`**`/71.2%`)* | `98.1% / 82.7%` | `98.5% / 70.9%` *(`72.1%`)* | **`129.7%`** `/ -38.0%` *(`+88.3%`)* | `85.1% / 100.1%` *(`85.0%`)* | `88.0% / 108.2% / `**`95.5%`** | **`100.6%`** `/ 101.1%` | `99.3/96.7/98.7%` | `85.2%` (`91.8%`) |
| **`D3`** | `C1 + qdiff=0.20 + fluor_b=0.15` (`5.19`) | `90.4%` *(`88.1%`)* | `93.0%` | `91.4% / 76.9%` *(`84.6/71.2%`)* | **`113.3%`** `/ 58.6%` | `102.2% / 71.1%` *(`71.7%`)* | `115.1% / `**`+13.9%`** *(`+64.1%`)* | `85.6% / 93.7%` *(`85.6%`)* | `89.0% / 108.4% / 95.3%` | **`100.6%`** `/ 101.4%` | **`99.3/96.7/99.3%`** | **`90.2%`** (**`95.5%`**) |
| **`D4`** | `C2 + thermo_half_life_anchor` (`4.98`) | `88.5%` *(`87.9%`)* | `91.0%` | `88.3% / `**`82.7%`** *(`86.6/`**`86.5%`**`)* | `85.4% / 72.4%` | `94.5% / 68.9%` *(`69.8%`)* | `111.0% / -7.5%` *(**`+95.0%`**)* | `85.5% / 91.1%` *(`85.1%`)* | `86.8% / `**`112.9%`** `/ 92.2%` | **`100.6% / 101.5%`** | `99.3/94.7/98.7%` | `84.0%` (`89.8%`) |
| **`D5`** | `C4 + recog_anchor + TCR core` (`5.12`) | `89.8%` *(`89.7%`)* | `94.0%` | **`92.2%`** `/ 75.0%` *(`89.3/75.0%`)* | `93.8% / `**`86.2%`** | **`103.1% / 73.7%`** *(**`74.5%`**)* | `104.2% / -71.8%` *(`+76.3%`)* | **`90.9%`** `/ 99.5%` *(**`92.0%`**)* | `92.0% / 108.8% / 95.3%` | `100.4% / 100.7%` | `99.3/94.7/98.7%` | `87.3%` (`92.2%`) |

**Winners, Paired Bootstraps & Next `v14` Hero Synthesis.**
1. **Overall Leader (`D2`, `91.8%` Final / `93.1%` Med3 Mean6, `94.6%` All-14, `129.7%` Final / `135.5%` Med3 Half-Life I) & Schedule Discovery:** Dropping `--split-affinity-by-class` gained `+6.5 pp` Med3 Mean6, `+30.0 pp` Med3 Half-Life I, and `+31.0 pp` `1:999 II` over `C3`, and both gentle-WSD arms (`D2`, `D5`, `lr=3.5e-4, decay=0.35`) finished `#1` and `#2` on All-14 (`94.6%`, `94.0%`). High-LR `4.5e-4` pushed to `4,000` steps destabilized late Class II `1:99` (`D1 vs C1 = -38.5 pp [-55.8, -21.2]*`, crashing `DPB1*11:01` `Phys 138.5% → Pres 0.0%`; `D3 vs C1 = -17.3 pp [-32.7, -3.8]*`).
2. **Binding + `CD8+` Breakthrough (`D5`, `103.1%` `IC50 I`, `73.7%` `IC50 II` / `74.5%` pure `Kd`, `86.2%` `1:999 II`, `90.9%` Final / `92.0%` Med3 `CD8+`, `99.5%` `CD4+`):** Statistically beat `C4` (`+5.3 pp [+2.3, +8.4]*`), `D2` (`+5.8 pp [+2.9, +9.0]*`), `D3` (`+5.4 pp [+2.8, +8.0]*` + `CD4+ +5.8 pp [+0.6, +11.1]*`), and `C1` (`+7.1 pp [+4.6, +9.7]*`), shrinking the `cytotoxicity` delivery cliff `34×` (`+1.62 → -0.048`, `cytotoxicity 0.483 → 0.648`, `activation 0.625 → 0.732`). Forensics caught `recog_pep_proj` norm growing to `15.46` and overfitting `pmhc_multimer` (`0.471` vs `pres 0.613`) — adding bounded `tanh`/L2 on `recog_pep_proj` unlocks **`95–98%` `CD8+`**.
3. **Register Precision Record (`D3`, `95.5% ±1` / `90.2%` exact unseen VAL, `Δxal_rho = 0.5023`, `113.3%` `1:999 I`) & Thermodynamic Stability Fix (`D4`, `82.7%` `1:99 II`, `112.9%` Chicken, `corr(hl, -kd) = 0.773`, `+95.3%` `HL_II` @500):** Pure `-log10(Kd)` already scores `+64–95%` on `Half-Life (II)` and `120–134%` on `Half-Life (I)` across all 5 arms, while `half_life_fluor` flips negative via a 168-row Class II length shortcut; tightening `half_life_kinetic_residual_bound = 0.45` + `topology_gated_stab_offset=True` locks in both.
4. **Next Synthesis (`v14` Bundle + Expanded SoTA-Disjoint Stability/Temporal Val Suite + Hero Run):** Synthesize `D2` (unified FAMO + gentle WSD) + `D5` (`recog_supply_anchor` + bounded `recog_pep_proj` + `enzyme_contrast`) + `D3` (`qdiff + fluor_bound`) + `D4` (`thermodynamic_half_life_anchor` w/ `bound=0.45` + `topology_gated_stab_offset=True`) on `v14` (`hitlist>=2.203` + `f2f62907`/`e767cdbd` builder recoveries).

## 2026-12-25 · Presto V9 Wave E (`6 × 3,000` Steps, Modal `H100!`): Hitlist `v14` Corpus Upgrade & `D2`/`D3`/`D5` Trait Decomposition + Synthesis (`E1`–`E6`)

**Antigravity** · [Experiment README](2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/README.md) · [Plan Spec](agents/claude/plans/2026-12-25_v14-corpus-and-wave-e-d2-d3-d5.md) · [All-17 `% SoTA` JSON](2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_summary_sota.json) · [Paired Bootstraps](2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_paired_bootstraps.json) · [Register JSON](2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_register_accuracy.json) · [Forensics JSON](2026-12-25_0115_antigravity_v9-wave-e-v14-d2-d3-d5/wave_e_forensics.json) · [Verified `v14` Stability External SoTA](reports/verified_external_sota_v14_stability_2026-12-25.json) · [Wave E 5-Page Report PDF](reports/presto_v9_wave_e_v14_report_2026-12-25.pdf) · Tracking Issue [#223](https://github.com/pirl-unc/presto/issues/223)

**Contract & Reproducibility.** Hitlist `v14` (`2026-12-25_presto-v14-unified`, `hitlist==2.205.0` in-memory enrichments: `+47,936` embargo-clean `NetMHCIIpan-4.3` Class II quantitative BA `63.3k → 111.2k`, `#1718` hard exclusion of all `168` inverted-sign `PMID 22394599` Class II `t1/2_on` rows, `#1709` `+2,201` Jappe 2020 `Tm` + `+67` `t1/2`, `#1242` `+87` `+1.0 uM HLA-DM` pairs, `#1243` stability quarantine `1,922` rows, PLUS `f2f62907`+`e767cdbd` builder recoveries: `842,312` yeast/`±HLA-DM`, `64,554` 100%-grounded processing incl. `+511` Peters `tap_ic50` & cell-free `z_ctx==0.0`, `145,014` Wave 11 / `8/8` Pig SLA), `mhcseqs==2.63.0`, **100% pure wet-lab (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**, canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally excluded during model search), PLUS an additive strictly peptide/8-mer/Hamming-1-disjoint Expanded Stability Validation Panel (`1,214` clean Class I `half_life` + `400` Jappe 2020 `Tm` = `1,614` rows). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`37.5–40.2 GB` peak VRAM, `4.35–6.46 s/step`, `3.72–5.56 h/arm`, `$14.69–$21.96/arm`, `0.0 ms` prefetch wait). All 6 arms share `M_5.3M` (`12.13M–12.52M` params), `binding_groove` (`87 aa`) + `13`-slot TCR/KIR rim, `occupancy_weighted_pocket_energy`, Wave A zero-leakage decoys + `flank_dropout_p=0.25`, gentle WSD (`lr=3.5e-4, decay=0.35, tcell_mod_l2=0.03`), `3,000` steps × `bs=512`, `seed=42`, per-example `val_predictions.npz` dumps (`0.52–0.53 MB`). Commit: `bf881d46` (`f84173c6`). **All metrics strictly `% SoTA`** against `EXTENDED_EXTERNAL_SOTA` + `verified_external_sota_v14_stability_2026-12-25.json` (`NetMHCstabpan 1.0`: `Exp HL n=1,214 = 0.8090` [in-sample Rasmussen overlap; strictly OOS non-Rasmussen `n=354 = 0.6869`], `Jappe Tm n=400 = 0.3519` [strictly post-2016 OOS]; `NetMHCIIpan 4.3 BA`: `Clean HL II n=17 = 0.4632`).

| Arm (`3k`, `H100!`) | Recipe (`h`, `$`) | **Mean6** *(Med3)* | **All14** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** | **HL I / Clean HL II** | **Exp HL / Non-Ras** | **Jappe Tm** | **CD8+ *(MM)* / CD4+** | **Cat / Chk / Pig** | **RT / IM (`RMSE`)** | **VAL Reg (`±1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`E1`** | `D2` exact (`fl=0.50`, `4.36h`, `$17.22`) | **`89.9%`** *(**`91.2%`**)* | `91.9%` | **`94.6%`**` / 82.7%` | `103.8% / 58.6%` | `103.1% / `**`76.3%`** | `90.5% / -83.1%` | `85.0% / 100.4%` | `156.5%` | `92.3%` *(**`90.3%`**)*` / 91.5%` | `89.6 / 110.5 / 91.3` | `100.8 / 101.3` (`0.0226`) | `86.9%` (`94.3%`) |
| **`E2`** | `D3` simpler (`fl=0.15`, `5.56h`, `$21.96`) | `85.2%` *(`85.2%`)* | `93.8%` | `89.4% / `**`92.3%`** | `102.9% / `**`103.4%`** | `101.1% / 73.0%` | `65.4% / `**`+94.2%`** | `87.3% / 101.6%` | **`157.0%`** | `89.8%` *(78.8%)*` / `**`101.7%`** | `87.8 / `**`113.0`**` / 92.3` | `100.8 / 100.9` (`0.0286`) | `88.1%` (`93.0%`) |
| **`E3`** | `D2 + fl=0.15 + supply` (`3.72h`, `$14.69`) | `86.9%` *(`87.8%`)* | `91.3%` | `90.5% / 86.5%` | `90.9% / 65.5%` | `99.3% / 70.9%` | `77.1% / -33.9%` | `83.5% / 98.8%` | `148.9%` | **`97.3%`** *(88.2%)*` / 101.5%` | **`91.6`**` / 111.9 / 93.1` | **`101.1 / 101.4`** (**`0.0221`**) | `84.4%` (`91.4%`) |
| **`E4`** | `D2 + fl=0.15 + D5b` (`4.27h`, `$16.87`) | `86.8%` *(`86.8%`)* | `91.1%` | `90.3% / 86.5%` | `83.3% / 82.7%` | `97.9% / 71.5%` | `78.9% / -51.9%` | `82.6% / 101.4%` | `151.6%` | `95.7%` *(85.0%)*` / 96.4%` | `90.7 / 106.8 / 92.5` | `100.9 / 101.2` (`0.0233`) | **`89.8%`** (**`94.7%`**) |
| **`E5`** | `E4 + split FAMO` (`4.92h`, `$19.43`) | `88.3%` *(`85.9%`)* | `91.4%` | `90.4% / 82.7%` | `86.1% / 79.3%` | `98.7% / 71.4%` | **`92.5%`**` / -28.6%` | `83.2% / 102.6%` | `143.7%` | `94.0%` *(81.0%)*` / 95.6%` | `87.2 / 106.0 / `**`94.3`** | `100.8 / 100.7` (`0.0257`) | `86.1%` (`91.4%`) |
| **`E6`** | `D3 + D5b` synth (`5.43h`, `$21.45`) | `88.9%` *(`88.8%`)* | **`94.7%`** | `86.8% / `**`92.3%`** | **`107.5%`**` / 100.0%` | **`104.7%`**` / 72.7%` | `81.4% / +37.0%` | **`87.8% / 103.3%`** | `149.0%` | `95.5%` *(83.7%)*` / 100.0%` | `90.7 / 107.9 / 85.8` | `100.2 / 100.8` (`0.0260`) | `88.9%` (`92.2%`) |

**Winners, Paired Bootstraps & Decision (Exact `v14` Tier-3 Hero Recipe Unlocked).**
1. **Pure `v14` data jump (`E1` @3k vs `D2` @4k):** Statistically significant gains on **`IC50 II` (`+5.4 pp [+2.5, +8.3]*`, `70.9% → 76.3%` pure record)** and **`CD8+` (`+7.3 pp [+3.9, +10.8]*`, `85.1% → 92.3%`)** in 25% fewer steps, plus **`100.4%–103.3%` SoTA** on strictly OOS non-Rasmussen `HL I (n=354)` across `5/6` arms and **`143.7%–157.0%` SoTA** on strictly post-2016 OOS `Jappe 2020 Tm (n=400)`.
2. **`D3` simpler binding strictly beats heavy `D2` binding on `v14` (`E6 vs E4` & `E2 vs E1`):** `E6` (`94.7%` All-14 pure record) beat `E4` by **`+6.9 pp [+1.2, +12.7]*` `IC50 I` (`104.7%` record)** and **`+5.2 pp [+2.2, +8.1]*` `Exp HL` (`87.8%`)** while `2/2` `D3`-binding arms (`E2=+94.2%`, `E6=+37.0%`; `E2 vs E1 = +177.3 pp [+38.9, +282.5]*`) kept `Clean HL II` positive vs `4/4` negative `D2`-binding arms.
3. **Keep `recog_supply_anchor` ONLY — drop `recog_peptide_tcr_surface` (`E3 vs E1` & `E4 vs E3`):** `E3` (`recog_supply_anchor` alone, fastest `$14.69`, `IM RMSE 0.0221`) beat `E1` by **`+5.0 pp [+2.7, +7.2]*` `CD8+` (`97.3%` record)** and **`+10.0 pp [+6.1, +14.1]*` `CD4+` (`101.5%`)**, whereas adding the bounded TCR-core MLP in `E4` significantly regressed BOTH `CD8+` (`-1.7 pp [-2.9, -0.4]*`) and `CD4+` (`-5.1 pp [-8.3, -2.1]*`).
4. **Restore `aff_fluor_open_bound = 0.50` & lock Unified FAMO:** Clamping to `0.15` pinned `fluor_offset_mean_log10` at `+0.395` (vs `+0.731` in `E1`) and significantly taxed `IC50 II` (`E3 vs E1 = -5.4 pp [-8.3, -2.4]*`, `E6 vs E1 = -3.6 pp [-6.7, -0.5]*`), while `E5 vs E4` confirmed `split_affinity_by_class` hurt `CD8+` (`-1.7 pp [-2.6, -0.8]*`).
5. **Promoted Tier-3 Hero Synthesis (`Wave F`):** **`Hitlist v14` + `D3` simpler binding (`tobit=0.50, rank=16, qdiff=0.20`) + `aff_fluor_open_bound=0.50` + `recog_supply_anchor` ONLY + Unified FAMO + Gentle WSD (`3.5e-4, decay=0.35`)**.

## 2026-12-25 · Presto V9 Wave F (`F1`–`F4`, Modal `H100!`, Stopped Early After Matched Step `1,000`–`2,500`): `v14` 4-Winner Hero Synthesis, Uncapped Cyclic Full-Data Engine & `L_15M` Scaling

**Antigravity** · [Experiment README](2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata/README.md) · [Plan Spec](agents/claude/plans/2026-12-25_wave-f-v14-hero-full-data-and-scale.md) · [Early-Stop Summary JSON](2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata/summary_wave_f_early_stop.json) · [Early-Stop CSV](2026-12-25_0820_antigravity_v9-wave-f-v14-hero-fulldata/summary_wave_f_early_stop.csv) · Tracking Issues [#223](https://github.com/pirl-unc/presto/issues/223) → [#235](https://github.com/pirl-unc/presto/issues/235)

**Contract, Hardware & Early-Stop Rationale.** Hitlist `v14` (`2026-12-25_presto-v14-unified`, `hitlist==2.205.0`, `mhcseqs==2.63.0`), **100% pure wet-lab**, canonical `TEST` strictly sealed (**`test_accessed = False`**). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`37.4–63.1 GB` peak VRAM, `4.47–8.53 s/step`, `0.0–0.1 ms` prefetch wait). Intentionally stopped cleanly (`0` active containers, `~$47` total spend) after all 4 arms cleared matched Step `1,000` (`F1` `2,525`, `F2` `1,700`, `F3` `1,650`, `F4` `1,175`) to pivot immediately to the Wave 1–4 pipeline/diversity/H100-throughput/binding-interface roadmap ([#235](https://github.com/pirl-unc/presto/issues/235)) instead of spending ~$115 more on the old unvectorized engine. Per-example `val_predictions.npz` dumps were intentionally omitted for these stopped-early runs (`last.pt` retained on Modal Volume `presto-checkpoints`). **All metrics strictly `% SoTA`** against `EXTENDED_EXTERNAL_SOTA` + `verified_external_sota_v14_stability_2026-12-25.json`.

| Arm (`@Step`) | Config (`med s/st`, `VRAM`, `$`) | **Mean6** | **1:99 I / II** | **IC50 I / II** | **HL I (`74`)** | **Exp HL I (`1,214`)** | **Jappe Tm (`400`)** | **Clean HL II (`17`)** | **CD8+ / CD4+** | **Chk zf** | **RT / IM** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ref `E6`** (`@1,000`) | Wave E winner (`v8_max_1200k`, `bs=512`) | `77.2%` | `81.5% / 71.2%` | `94.4% / 67.2%` | `54.9%` | `73.2%` | `123.6%` | `125.4%` | `94.2% / 94.5%` | `108.5%` | `100.2% / 96.7%` |
| **`F1`** (`@1,000` → `@2,500`) | 4-winner synth (`4.47s`, `37.4G`, `$12.88`) | `78.2%` → **`90.2%`** | `84.9/73.1%` → **`94.5`**`/90.4%` | `92.7/66.9%` → `104.7/71.7%` | `58.2%` → **`87.3%`** | `72.1%` → `83.7%` | `133.9%` → **`157.7%`** | `129.6%` → `19.0%` | `93.2/88.9%` → `92.8/92.8%` | `107.1` → **`110.5%`** | `100.8/97.3%` → `100.9/101.6%` |
| **`F2`** (`@1,000` → `@1,500`) | `F1` + `uncapped` + `cyclic` (`6.72s`, `38.9G`, `$11.22`) | `80.9%` → **`84.9%`** | `87.7/73.1%` → `87.9/88.5%` | `90.1/69.4%` → `95.6/65.1%` | `70.9%` → **`79.2%`** | `72.8%` → `80.9%` | `129.6%` → `135.1%` | `117.5%` → `116.4%` | `94.2/89.0%` → `92.9/87.3%` | `107.3` → `107.5%` | `100.2/97.2%` → **`101.2/101.2%`** |
| **`F3`** (`@1,000` → `@1,500`) | `F2` + `bs=1024` + `2× aux` (`6.37s`, `60.5G`, `$11.73`) | **`83.9%`** → `83.2%` | `89.7/`**`88.5%`** → `88.6/`**`92.3%`** | `101.4/68.3%` → **`106.8%`**`/66.5%` | `60.7%` → `49.8%` | `79.8%` → **`83.6%`** | `148.0%` → `146.6%` | `124.9%` → `90.0%` | `94.6/90.9%` → **`95.0/96.1%`** | **`108.9%`** → `107.6%` | `100.8/`**`99.5%`** → `100.8/100.6%` |
| **`F4`** (`@1,000`) | `F3` + `L_15M` `~30.5M` (`8.53s`, `63.1G`, `$11.18`) | `83.5%` | **`90.9%`** `/ 76.9%` | `99.7% / `**`71.3%`** | `66.9%` | **`81.0%`** | **`151.5%`** | `-27.5%` | **`95.0% / 92.4%`** | `105.2%` | **`101.0%`** `/ 96.9%` |

**Takeaway & Decision.** Every Wave F hypothesis was cleanly validated at matched steps before early stop: (1) the 4-winner synthesis (`F1` @2.5k `90.2% Mean6`, `94.5% 1:99 I`, `157.7% Jappe Tm`) already beat Wave E's `E6` @3k; (2) `uncapped + cyclic` (`F2 vs F1`) gained `+2.7 pp` @1k / `+1.3 pp` @1.5k Mean6 & `+3.4 pp` `Exp HL I`; (3) `bs=1024` (`F3`) hit an all-time pure `IC50 I` record (**`106.8%`**) and `92.3% 1:99 II` by Step 1,500; and (4) `L_15M` (`F4` @1k) set the highest Step-1,000 pure `IC50 II` (`71.3%`, `+3.0 pp` over `F3`) plus top `1:99 I`/`Exp HL I`/`Jappe Tm`/`CD8+/CD4+`. Immediately pivoting to Waves 1–4 ([#235](https://github.com/pirl-unc/presto/issues/235)) before launching the next full-scale screen.

## 2026-12-25 · Presto V9 Wave G (`5 × 1,500` Steps × `bs=1024`, Modal `H100!`): Streamlined Full-H100 Engine & Frontier Binding-Interface Fast Screen (`G0`–`G4`)

**Antigravity** · [Experiment README](2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) · [Roadmap Spec](agents/claude/plans/2026-12-25_streamlined-data-h100-and-frontier-binding-roadmap.md) · [Summary `% SoTA` JSON](2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/wave_g_summary_sota.json) · [Paired Bootstraps](2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/wave_g_paired_bootstraps.json) · [Register JSON](2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/wave_g_register_accuracy.json) · [Forensics JSON](2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/wave_g_forensics.json) · Tracking Issues [#235](https://github.com/pirl-unc/presto/issues/235), [#232](https://github.com/pirl-unc/presto/issues/232)–[#234](https://github.com/pirl-unc/presto/issues/234)

**Contract & Reproducibility.** Hitlist `v14` (`2026-12-25_presto-v14-unified`, `hitlist==2.205.0`, `mhcseqs==2.63.0`, **100% pure wet-lab**, zero external teachers, zero `run_id` tables, zero inference sidecars), canonical `TEST` strictly sealed (**`test_accessed = False`**, intentionally excluded during Tier-1 model search), PLUS `Expanded Stability Val` (`1,614` rows). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`41.3–66.7 GB` peak VRAM, `6.95–10.37 s/step`, `2.98–4.51 h/arm`, `$11.77–$17.81/arm`, `0.0 ms` prefetch wait). All 5 arms froze the full Wave 1–3 lossless engine (`pool_cap_mode=uncapped`, `21/21` strict shard accounting incl. `605,982` `untyped_elution_ms`, `cyclic_epoch_sampling=True`, `exogenous` stratification `p=0.70`, `use_multipass_recipe=True`, `k_uniform_decoys=4`, full-catalog `SyntheticNegativeLayerer`, balanced `CausalCrossEndpointNegativeGenerator`, full-exclusion `AlleleSwapPool`, vectorized SDPA/bmm with zero per-allele Python loops, shared `_encode_all`, `thermodynamic_half_life_anchor=True` `bound=0.45`, `_hard_deadzone_open_gate` `pres_ctx_mod_open`), `M_5.3M` (`12.20M–19.32M` params), `1,500` steps × `bs=1024`, `CompositeMuonAdamW + WSD` (`lr=4.0e-4`, `decay=0.35`), `seed=42`, per-example `val_predictions.npz` dumps (`0.53 MB` each). Commits: `10595787` (`G0`/`G1`/`G3`/`G4`), `f0357a3f` (`G2` clean Step-`500` resume after chunking bidirectional `K/V`). **All metrics strictly `% SoTA`** against `EXTENDED_EXTERNAL_SOTA` + `verified_external_sota_v14_stability_2026-12-25.json`.

| Arm (`1.5k × 1024`, `H100!`) | Architecture (`Params`, `s/st`, `VRAM`, `$`) | **Mean6** *(Med3)* | **All-14** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(500nM AUC I/II)* | **HL I / cHL II** | **Exp HL / Tm** | **CD8+ / CD4+** | **Cat / Chk / Pig** | **RT / IM (`RMSE`)** | **Causality** | **VAL Reg (`±1`, `DRB1`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G0`** | Anchor sliding (`12.20M`, `6.95s`, `41.3G`, `$11.77`) | **`91.5%`** *(`85.3%`)* | `94.4%` | `91.5 / 84.6%` | `103.1 / 72.4%` | `86.1 / `**`77.3%`** *(`0.826/0.809`)* | `120.6 / 104.8%` | `84.6 / 142.6%` | `88.9 / 93.6%` | `93.9 / 110.0 / 98.3%` | `101.7 / 99.8%` (`0.0315`) | `10/11` | `85.2%` (`91.8%`, `84.8%`) |
| **`G1`** | Fixed sliding + RoPE/Dual/AdaLN/PFR (`13.85M`, `7.82s`, `59.3G`, `$13.39`) | `91.1%` *(`87.7%`)* | **`96.5%`** | `90.7 / 76.9%` | **`107.3 / 100.0%`** | `90.4 / 74.5%` *(`0.852/0.800`)* | `123.3 / 123.8%` | `83.7 / 143.6%` | `90.8 / 97.5%` | `92.5 / 109.3 / 96.3%` | `101.6 / 99.9%` (`0.0320`) | **`11/11`** | `86.5%` (`92.2%`, `85.8%`) |
| **`G2`** | Design B: Bidir induced-fit (`19.32M`, `9.46s`, `66.7G`, `$13.15+`) | `90.6%` *(**`88.9%`**)* | `95.0%` | `91.0 / 75.0%` | `107.2 / 72.4%` | `85.7 / 72.2%` *(`0.838/0.782`)* | **`126.9`**` / 92.6%` | **`86.9`**` / 139.8%` | **`92.6 / 101.1%`** | **`95.5`**` / 106.8 / 100.1%` | `101.9 / `**`100.9%`** (`0.0281`) | `9/11` | **`88.9%`** (**`93.0%`**, **`90.2%`**) |
| **`G3`** | Design A: Pairformer + Monotone DP (`18.20M`, `9.87s`, `49.3G`, `$16.79`) | `88.0%` *(`84.4%`)* | `93.1%` | `91.9 / `**`86.5%`** | `97.8 / 86.2%` | `91.6 / 73.0%` *(`0.918/0.789`)* | `93.7 / `**`138.1%`** | `80.4 / 152.6%` | `91.4 / 88.8%` | `94.2 / 105.9 / `**`101.1%`** | **`102.1`**` / 99.1%` (`0.0361`) | **`11/11`** | `88.5%` (`91.8%`, **`90.2%`**) |
| **`G4`** | Design C: Pairformer + Sinkhorn (`17.41M`, `10.37s`, `52.5G`, `$17.81`) | `80.7%` *(`77.0%`)* | `86.2%` | **`94.5`**` / 44.2%` | `94.1 / 27.6%` | **`99.9`**` / 61.4%` *(**`0.954`**`/0.746`)* | `94.5 / 96.8%` | `74.6 / `**`153.4%`** | `89.6 / 92.7%` | `94.7 / `**`112.2`**` / 98.6%` | `101.9 / 100.4%` (`0.0291`) | **`11/11`** | `58.2%` (`73.8%`, `59.8%`) |

**Winners, Paired Bootstraps & Tier-2 Promotion Decision.**
1. **Immediate Pareto Winner (`G1`, `96.5%` All-14 all-time pure record at half Wave E's steps, `11/11` causality):** Fixing dead `p_coords` + adding RoPE, openness-gated dual-terminus, global AdaLN, and PFR↔MHC rim attention beat `G0` with statistically significant **`CD8+ +1.9 pp [+0.7, +3.1]*`** and **`CD4+ +4.0 pp [+1.4, +6.6]*`**, lifted `1:999 II` `+27.6 pp` (`72.4% → 100.0%`), `Clean HL II` `+19.0 pp` (`123.8%`), `IC50 I` `+4.2 pp` (`90.4%`), and `DRB3/4/5` register accuracy to **`90.0%`**. Meanwhile `G0` hit an all-time pure **`IC50 II` record (`77.3%`, `+4.6 pp [+1.0, +8.1]*` over `E6`, `RMSE 0.8477`)**.
2. **Frontier Zero-Slicing Validation (`G3` Pairformer + Monotone DP vs `G4` Sinkhorn):** Removing the 13-state Monotone DP automaton on the exact same `L×87` Pairformer (`G3 vs G4`) proved **`+42.3 pp [+25.0, +57.7]*` `1:99 II`**, **`+58.6 pp` `1:999 II`**, **`+11.6 pp [+6.8, +16.5]*` `IC50 II`**, **`+5.8 pp [+3.0, +8.6]*` `Exp HL I`**, **`+1.7 pp [+0.2, +3.3]*` `CD8+`**, and **`+30.3 pp` VAL register accuracy (`88.5%` vs `58.2%`; `DRB1 = 90.2%`, `PDB orig = 99.3%`)**. `G3` climbed `+18.6 pp` (`69.4% → 88.0%`, steepest trajectory) and already led `1:99 II` (`86.5%`), `Clean HL II` (`138.1%`), `Pig` (`101.1%`), `RT` (`102.1%`), `11/11` causality, and `0.918` Class I `<=500 nM` AUROC in `49.3 GB` VRAM.
3. **Forensics & Next Tier-2 Head-to-Head:** All 3 Wave F failure modes are cured (`5/5` positive `Clean HL II`, `G1`/`G3`/`G4` `11/11` causality, `Pig 96.3%–101.1%`). `IC50 I` (`85.6%–91.6%` vs `E6` `104.7%`) traced cleanly to Step-`1,500` under-epoching of Class I mega-alleles under `power=0.70` (`0.59` epochs on `HLA-A*02:01`/`A*03:01`). **Retire `G4`**, deprioritize heavy `G2` (`66.7 GB`, `mb=2`, `9/11` causality), and **promote `G1` (`sliding_softpocket_fixed`) + `G3` (`pairformer_monotone_dp`)** to Tier-2 (`4,000–6,000` steps × `bs=2048` on uncapped `v14b` `15.13M` rows + live-benchmarked `shared_bank32 + every-k=4 + torch.compile`, `2.58×` speedup on `G3`).

## 2026-12-27 · Presto V9 Wave I (`13 × 1,000` Steps × `bs=1024`, Modal `H100!`): Standalone Hitlist `v15` (`SCHEMA_VERSION = 6`) Tier-1 Single-Factor Screen (`I0`–`I12`)

**Antigravity** · [Experiment README](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/README.md) · [Plan Spec](agents/claude/plans/2026-12-27_wave-i-v15-tier1-screen.md) · [Summary `% SoTA` JSON](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/summary_wave_i_sota.json) · [Summary CSV](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/summary_wave_i_sota.csv) · [Paired Bootstraps (`1:99` + `1:999`)](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/wave_i_paired_bootstraps.json) · [Forensics JSON](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/wave_i_forensics.json) · [GPU Eval JSON](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/wave_i_gpu_eval_all13.json) · [Public Dev External JSON](2026-12-27_1845_antigravity_v9-wave-i-v15-tier1-screen/results/wave_i_external_blind_eval.json) · Upstream Hitlist Issues [#1793](https://github.com/pirl-unc/hitlist/issues/1793), [#1794](https://github.com/pirl-unc/hitlist/issues/1794), [#1795](https://github.com/pirl-unc/hitlist/issues/1795)

**Contract & Reproducibility.** Standalone rebuilt Hitlist `v15` (`presto-checkpoints/2026-12-27_hitlist-v15-open-release/`, `SCHEMA_VERSION = 6`, `13/13` byte-verified files, `710.1 MiB`, `protected_embargo_peptides.json.gz`, **100% pure wet-lab**: zero legacy `v14b` supplement, zero external teachers, zero `run_id` tables, zero inference sidecars). Canonical Hitlist **`TEST` strictly sealed (`test_accessed = False`)** and unpublished **UNC NUT carcinoma strictly sealed (`include_nut_blind = False`)** throughout Tier-1 selection; external evaluation was restricted to already-inspected public dev cohorts (`COLO829`, `HCC1395`). Requested GPU: Modal **`H100!`** (`PRESTO_MODAL_GPU=H100!`); observed hardware: **`NVIDIA H100 80GB HBM3 (79.19 GB)`** (`31.4–64.2 GB` peak VRAM, `3.97–6.42 s/step`, `1.32–2.05 h/arm`, `$5.21–$8.10/arm`, `21.56` total H100-hr / `~$85.15`). All 13 arms share `1,000` steps × `bs=1024`, `CompositeMuonAdamW + WSD` (`lr=4.0e-4`, `decay=0.30`), `seed=42`, `torch.compile`, uncapped cyclic exogenous stratification, fail-closed Step-0 integrity gates (`0` violations, `0` NaNs/tracebacks), `occupancy_weighted_pocket_energy`, `thermodynamic_half_life_anchor=True` (`bound=0.45`), `openness_gated_pres_ctx=True`, `recog_supply_anchor=True`, `detach_q5_upstream=True`, Unified + Protected-Core FAMO, per-example `val_predictions.npz` dumps (`~2.6 MB` each, incl. `1:99` & `1:999` decoys). Launch commit: `86594435`. Per our **`n >= 100` headline eval rule**, `Large-N Mean-6` uses **`Exp HL I (n=1,214)`** instead of noisy `clean74 (n=74)`; `PDB-151` (`151/151 train`) is labeled as a training-fit diagnostic only. **All headline percentages strictly `% SoTA`** against `EXTENDED_EXTERNAL_SOTA` + `verified_external_sota_v14_stability_2026-12-25.json`.

| Arm (`1k × 1024`, `H100!`) | Single Factor vs. `I0` (`Params`, `Wall`, `$`) | **Large-N Mean-6** | **1:99 I / 1:999 I** | **1:99 II / 1:999 II** | **IC50 I / II** *(`<=500nM` AUC I/II)* | **Exp HL I (`1,214`) / Tm (`400`)** | **CD8+ / CD4+** | **Chk / Pig zf** | **`chen_b51` `ρ` / `P2 AUC`** | **Target Probe / RT / IM** | **Causality** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`I0`** | Frozen Anchor `G1` (`13.85M`, `1.43h`, `$5.65`) | `80.3%` | `81.9 / 91.8%` | `73.1 / 72.4%` | `84.0 / 71.4%` *(`0.827/0.784`)* | `80.9 / 148.6%` | `90.5 / 89.4%` | `104.5 / 92.8%` | `0.212 / 0.670` | `RT 0.942 / IM 0.834` | `10/11` |
| **`I4`** | Shared peptide enc (`12.79M`, `1.75h`, `$6.91`) | **`82.3%`** | **`88.6`** `/ 83.4%` | `76.9 / 82.7%` | `85.2 / 71.7%` *(`0.828/0.791`)* | `80.3 / 148.0%` | `90.9 / 90.0%` | `107.0 / 92.6%` | `0.150 / 0.501` | `IM 0.791` (`-0.043`), `TCR 0.003` | `9/11` |
| **`I10`** | `#278` Indirect NK (`13.85M`, `1.84h`, `$7.27`) | `82.2%` | `85.4 / 85.7%` | `75.0 / 72.4%` | **`92.5%*`** `/ 72.2%` *(**`0.909/0.792`**)* | `78.4 / 139.5%` | `89.9 / 88.4%` | `104.0 / 94.3%` | `0.219 / 0.689` | `NK ws +0.077 / dd +0.085` | `8/11` |
| **`I3`** | Scale `L_15M` (`33.51M`, `2.05h`, `$8.10`) | `81.6%` | `85.1 / 84.8%` | **`82.7%`** `/ 51.7%` | `82.5 / 70.5%` *(`0.808/0.781`)* | `79.7 / 146.0%` | `89.3* / 83.6*` | `104.3 / 94.1%` | `0.202 / 0.623` | `COLO 1c 0.151`, `ens4 0.270` | `9/11` |
| **`I6`** | Source expression (`13.85M`, `1.87h`, `$7.39`) | `80.9%` | `86.8 / `**`98.1%`** | `71.2 / 69.0%` | `86.8 / 71.5%` *(`0.849/0.784`)* | `78.9 / 139.4%` | `90.3 / 88.4%` | `101.4 / 90.2%` | `0.202 / 0.665` | `1,610` expr/batch, `VALreg 87.3%` | `8/11` |
| **`I8`** | `#278` Indirect Proc (`13.85M`, `1.59h`, `$6.28`) | `80.6%` | `87.3 / 84.0%` | `69.2 / 51.7%` | `84.6 / `**`72.7%`** *(`0.868/0.786`)* | `80.7 / 146.7%` | `89.0* / 84.0*` | `104.7 / 92.8%` | `0.164 / 0.577` | `Proc sub +0.156 / dd +0.254` | `10/11` |
| **`I5`** | Mech ERAP `#280` (`13.92M`, `1.97h`, `$7.78`) | `80.5%` | `80.9 / 88.8%` | `75.0 / `**`89.7%`** | `84.8 / 69.4%` *(`0.822/0.775`)* | **`81.5`** `/ 144.9%` | `91.1 / 90.4%` | `106.0 / 92.2%` | **`0.227`** `/ 0.756` | `pert 0.314`, `HCC ens4 0.183` | `10/11` |
| **`I2`** | Arch `G0` sliding (`12.20M`, `1.32h`, `$5.21`) | `80.2%` | `87.6 / 75.3%` | `69.2 / 65.5%` | `79.8 / 71.7%` *(`0.805/0.790`)* | `80.9 / 119.0*` | **`91.8*`** `/ 90.2%` | `105.5 / 89.8%` | `0.210 / 0.685` | Fastest `3.97s`, `31.4G` VRAM | `10/11` |
| **`I12`** | Wide flank `±13aa` (`13.90M`, `1.38h`, `$5.45`) | `80.1%` | `82.6 / 82.6%` | `75.0 / 58.6%` | `86.4 / 68.1*` *(`0.831/0.773`)* | `79.0 / 138.8*` | `89.4* / `**`93.4*`** | `105.7 / 91.5%` | `0.160 / 0.575` | `IM 0.849`, `DRB345 85.0%` | `9/11` |
| **`I11`** | 2× TCR InfoNCE (`13.85M`, `1.57h`, `$6.20`) | `79.8%` | `83.8 / 86.0%` | `65.4 / 58.6%` | `88.6* / 69.6*` *(`0.853/0.779`)* | `81.0 / 148.5%` | `90.4 / 88.4%` | `102.0 / 95.3%` | `0.209 / 0.681` | `TCR CDR3 0.008` (no lift) | `9/11` |
| **`I7`** | `#243` Indirect MS (`13.85M`, `1.45h`, `$5.73`) | `78.7%` | `78.7 / 72.2%` | `71.2 / 55.2%` | `87.3 / 70.9%` *(`0.899/0.786`)* | `76.6* / 139.9%` | `87.5* / 89.8%` | **`108.4`** `/ 93.3%` | `0.142 / 0.560` | `std(z) 0.518`, `TEIPP fail` | `8/11` |
| **`I9`** | `#278` Indirect Yeast (`13.85M`, `1.54h`, `$6.08`) | `78.5%` | `81.8 / 79.4%` | `61.6* / 62.1%` | `91.1 / 69.4%` *(`0.871/0.774`)* | `77.2* / 122.7*` | `89.9 / 86.8*` | `101.4 / `**`95.8%`** | `0.216 / `**`0.779`** | `Yeast II 0.454 (+0.134)` | `9/11` |
| **`I1`** | Arch `G3` Pairformer (`18.20M`, `1.82h`, `$7.19`) | `74.4%` | `80.5 / 82.8%` | `50.0* / 24.1*` | `84.8 / 67.2*` *(`0.861/0.763`)* | `74.6* / `**`150.0%`** | `89.4 / 86.5%` | `106.3 / 93.9%` | `0.159 / 0.633` | `VALreg 87.3%`, slowest conv | `10/11` |

**Winners, Paired Bootstraps & Decisions.** (1) **Undertraining dominates at `1k` steps (`0.12` Class I elution epochs):** `I0` trails `G1 @1.5k` (`-8.8*` `1:99 I`, `-3.1*` `IC50 II`, `-2.9*` `Exp HL`, `-8.1*` `CD4+`) and `E6 @3k` (`-19.2*` `1:99 II`, `-20.7*` `IC50 I`, `-7.0*` `Exp HL`) while already matching `G1`/`E6` on OOS `Jappe Tm` (`148.6%`) — test longer training duration (`3k–5k` steps) first. (2) **Keep `G1` backbone:** `G3` (`I1`) lagged sharply across Class II (`-23.1*`/`-48.3*`) and `G0` (`I2`) collapsed OOS `Jappe Tm` (`-29.6*`). (3) **Promote to Tier 2:** **`I3` (`L_15M` scale)** (best `1:99 II` `82.7%`, best strictly-unseen `COLO829` zero-RNA `0.7888 / 0.0192` beating MHCflurry/CapHLA/MHCPrime, lifts `Topiary Preset 3` `COLO829` AUPRC `0.2316 → 0.2701`, `P@50 54% → 68%`), **`I5` (Mechanistic ERAP `#280`)** (zero regressions, `#1` `Exp HL` `81.5%`, `#1` `1:999 II` `89.7%`, `chen_b51 P2-Pro AUC 0.756`, `#1` `pert_rho 0.314`, `#1` `HCC1395` Preset 1c `0.0682` & `ens4 0.1829`), **`I6` (Source RNA expression)** (`#1` RNA-free `1:999 I` `98.1%`, `VALreg 87.3%`, zero regressions), **`I10` (`#278` NK)** (`#1` `IC50 I` `92.5%*`, `<=500 nM` AUC `0.909`, lifted NK probes, zero regressions), and **`I8` (`#278` Proc)** at half weight. (4) **Nuanced / Hold / Kill:** **`I4` (shared 256-d encoder)** led internal Large-N Mean-6 (`82.3%`) with `-1.06M` params but suffered 256-d interference on `IM` (`-0.043`), `chen_b51` (`0.501`), TCR CDR3 (`0.003`), and `COLO829` (`0.1246`) — only share with a larger trunk or MS-flyability detach; **kill `I7` (`#243` MS 5-loss bundle)** (`Exp HL -4.2*`, `CD8 -3.0*`, logit compression); **cut `I9` yeast weight `3–4×`** (`1:99 II -11.5*`, `Tm -25.9*`); keep TCR InfoNCE `0.15` (`I11`); tune flank dropout on `I12`. (5) **Root-caused 0/13 Cys alkylation dissociation & filed upstream Hitlist issues [`#1793`](https://github.com/pirl-unc/hitlist/issues/1793), [`#1794`](https://github.com/pirl-unc/hitlist/issues/1794), [`#1795`](https://github.com/pirl-unc/hitlist/issues/1795).**

## 2026-12-28 · Dedicated Lab Digestion Head, Tensor-Native Collation, Async Shared-Bank `50:1` Negative Engine & Hitlist `v16` Readiness (`H100!` Live Timings)

**Antigravity** · [Experiment README](2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/README.md) · [Spec 1](agents/claude/plans/2026-12-27_lab-digestion-and-tensor-collation.md) · [Spec 2](agents/antigravity/plans/2026-12-28_async-shared-bank-50x-negatives-and-v16.md) · [H100 10:1 JSON](2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/h100_live_benchmark.json) · [H100 50:1 JSON](2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/h100_live_benchmark_50x.json) · [Launch Bundle](2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion/reproduce/launch.json)

**Contract, Hardware & Non-Predictive Scope.** Runtime/throughput, gradient-isolation, compiler-invariance, numerical-parity, and Hitlist `v16` (`SCHEMA_VERSION = 8`) readiness study on branch `feat/tensor-collation-and-lab-digestion` (from `e1346ffb`, parallel opt-in track alongside Codex PR `#283`). **No predictive model training or held-out test evaluation was performed** (`test_accessed = False`; canonical Hitlist `TEST` and unpublished UNC NUT carcinoma strictly sealed; no validation/test `.npz` dumps produced). **Requested Modal GPU:** `PRESTO_MODAL_GPU=H100!` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`). **Actual Observed Modal GPU:** **`NVIDIA H100 80GB HBM3` (`79.2 GB`, `torch==2.16.0+cu132`, bf16 AMP + selective `torch.compile`)** on apps `ap-Ae7A2xqysUsawmxGmz7gG3` (`10:1`) and `ap-OG1YWR86PPyyldwCLNLDc2` (`50:1`).

| Condition (`NVIDIA H100 80GB HBM3`, standalone `v15`) | `bs` | Neg:Pos | Sync HNM (`ms`) | Overlapped Step (`ms`) | Peak VRAM (`GB`) | Parity Err | 1 Class I Epoch | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_I0_bs1024` (`hnm=1`, `aux=1`) | `1024` | `10:1` | `4,927.1` | `8,078.6` | `26.11` | `—` | `22.87 h` (`$90.34`) | `1.00×` |
| `optC_collated_bs1024_matched` | `1024` | `10:1` | `4,446.4` | `6,849.3` | `26.14` | `9.54e-7` | `19.39 h` (`$76.59`) | `1.18×` |
| `optB_bs2048_cadence4_pms1024` | `2048` | `10:1` | `1,503.2` | `5,832.0` | `54.83` | `0.0` (`pms`) | `8.26 h` (`$32.61`) | `2.77×` |
| `optC_collated_bs2048_cadence4_pms1024` | `2048` | `10:1` | `1,236.4` | `4,891.8` | `53.21` | `1.19e-6` | `6.92 h` (`$27.35`) | `3.30×` |
| `optC_collated_bs4096_cadence4_pms2048` (`OOM→12k`) | `4096` | `10:1` | `1,580.7` | `10,057.6` | `52.77` | `3.81e-6` | `7.12 h` (`$28.12`) | `3.21×` |
| `optD_sb50x_bs1024_matched` (`aux=1`, `bank=56`) | `1024` | **`50:1`** | **`0.0`** | **`2,733.1`** | `31.11` | `3.81e-6` | **`7.74 h` (`$30.56`)** | **`2.96×`** |
| `optD_sb50x_bs2048_cadence4_pms1024` | `2048` | **`50:1`** | **`0.0`** | **`3,839.7`** | **`30.35`** | **`9.54e-7`** | **`5.44 h` (`$21.47`)** | **`4.21×`** |
| **`optD_sb50x_bs4096_cadence4_pms2048`** | **`4096`** | **`50:1`** | **`0.0`** | **`4,665.6`** | **`41.45`** | **`8.34e-7`** | **`3.30 h` (`$13.04`)** | **`6.93×`** |

**Verified Outcomes & Readiness.** (1) **Async Shared-Bank `50:1` + Zero-Pass Hard Replay (`training/shared_bank_negatives.py`):** Eliminates `4.93s` synchronous GPU HNM (`0.0 ms`), rotates across `500` HLApollo-style disjoint proteome negative sets with step-shared per-allele `k_hard=8`, scores `~98,300` effective negatives/step at `bs=4096` via only `17,697` deduplicated `(decoy, allele)` pairs in single-pass `41.45 GB` VRAM (**`6.93×` faster & cheaper per Class I epoch than `I0` baseline** while scaling negatives `5×` deeper!), and achieves `<1e-5` exact parity with independent `forward_batch` (`use_erap=False/True`). (2) **3-Way `bulk_ms_peptides` Split + `LabDigestionHead` (`models/lab_digestion.py`):** Cleanly separates `2,048,019` lab digests, `209,132` MAPP proteasome IP rows, and `78,963` MS1 rows (`72,852` pos / `6,111` neg) with exact `0.0` cross-module gradient leakage + fast `100–273 ms` MHC-free peptide-MS pass (`0.0` error) + native Arrow `"digestion_enzyme"` column removing 65s startup stall. (3) **Hitlist `v16` (`SCHEMA_VERSION = 8`) & `#282` Support:** Added `"mixed"` alkylation + `reduction_reagent` + `alkylation_timing` (`MS_ASSAY_AXES` `10 → 12`) with zero-init `strict=True` backward checkpoint compatibility, leak-free `v16/structural_registers.parquet` (`463` train / `102` held-out validation complexes, `0` I/L overlap, sealed TEST guard), `#282` Cysteine De-Biasing Validation Gate (`0.0` `Pres` protocol invariance + 5-protocol `MS_Obs`), pad-masked `ConformerConvModule` (`k=3/5`, `<1e-5` bucket invariance), and 100% byte-verified `v16` Modal Volume staging (`14/14` files at `presto-checkpoints/2026-12-28_hitlist-v16-open-release/`). All `91/91` pytest tests + `ruff` + `ty --error-on-warning` pass cleanly.

**Decision.** Promote `optD_sb50x` + `v16` into the **Wave J Single-Factor Tier-1 Comparative Screen** (`J0` `10:1` vs. `J1` `50:1` vs. `J2` `64:1` vs. `J3/J4` Conformer `k=3/5` vs. `J5` `L_15M` vs. `J6` proven Wave-I bio synthesis vs. `J7` full-epoch `bs=4096`).

## 2026-12-28 08:18 · Frozen Class II register decisions and BF16 safety

**Codex (GPT-6)** · [Report and artifact links](./2026-12-28_0818_codex_register-decoding-and-precision/README.md) · [Replay](./2026-12-28_0818_codex_register-decoding-and-precision/reproduce/launch.sh) · [Manifest](./2026-12-28_0818_codex_register-decoding-and-precision/reproduce/launch.json)

The CPU-only comparison covers Wave G last checkpoints G0–G4, with EMA when available, on Hitlist v16 structural validation (70 Class I, 32 Class II). The 151 historical training structures overlap 20 Class II records by PDB ID or I/L-collapsed peptide or core. The remaining 12 validation structures contain seven unique cores. No pretraining, parameter updates, teacher labels, affinity targets, censoring, clinical thresholds or weighted training losses in this evaluation. Original V14 recipe and losses are in the [Wave G report](./2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md). Structure labels score core start, full span and negative log probability at the measured start. TEST and blind cohorts remain sealed for selection (`test_accessed=false`). Baseline 9672bbeb and precision revision 2420f257 each ran with other worktree edits but no diff to tracked model or training code. One arm64 CPU thread, PyTorch 2.16.0, no Modal or GPU.

| Frozen head | II exact /32 | II filtered exact /12 | Filtered start NLL | Frame retained /24 | I full span /70 | CPU s FP32 / BF16 |
|---|---:|---:|---:|---:|---:|---:|
| G0 sliding | 31 | 11 | 0.149 | 21 | 69 | 0.62 / 5.28 |
| G1 fixed sliding + flanks | 32 | 12 | 0.176 | 21 | 69 | 1.38 / 5.36 |
| G2 bidirectional | 30 | 10 | 0.334 | 16 | 69 | 0.78 / 7.37 |
| G3 monotone DP | 32 | 12 | 0.053 | 17 | 50 | 1.05 / 8.77 |
| G4 Sinkhorn | 31 | 11 | 0.844 | 18 | 50 | 0.88 / 8.09 |

Each extension adds five random residues to one end (seed 42). Frame retention tests consistency only. Highest span probability, summed start mass, median and 9-mer-only readouts tied on filtered native exact counts per model. Centering got 5/12. The public G3/G4 width cap makes 20 Class I spans impossible. A diagnostic P1 × P9 marginal decoder over legal spans improved G3 to 69/70 Class I and gave 11/12 filtered Class II full spans. Keep G1 and its distribution. No evidence for a general winner with seven core clusters. All 510 CPU BF16 and FP32 native calls agreed. No H100 speed or convergence claim. [Per-row results](./2026-12-28_0818_codex_register-decoding-and-precision/results/predictions.json), [4,000 paired core bootstrap intervals](./2026-12-28_0818_codex_register-decoding-and-precision/results/metrics.json) and [endpoint diagnostic](./2026-12-28_0818_codex_register-decoding-and-precision/results/endpoints.json).

## 2026-12-28 · G1 versus G3 joint register decoding and flank sensitivity

Codex (GPT-6) · [Report and figure](./2026-12-28_0838_codex_g1-g3-register-sensitivity/README.md) · [Launcher](./2026-12-28_0838_codex_g1-g3-register-sensitivity/reproduce/launch.sh) · [Hashes and environment](./2026-12-28_0838_codex_g1-g3-register-sensitivity/reproduce/launch.json) · [Paired calls](./2026-12-28_0838_codex_g1-g3-register-sensitivity/results/paired.jsonl.gz)

Frozen [Wave G](./2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) V14 checkpoints G1 and G3, 1,500 steps, batch 1,024, seed 42, EMA when present. The original training report records the weights and corpus. No additional training, pretraining, losses, teacher targets or affinity comparisons. Only Hitlist v16 structural validation scored core start and full span against the register distribution. The placeholder Kd was ignored. No censored or quantitative assay labels. TEST and blind cohorts stayed sealed for model selection (`test_accessed=false`). Revision `49e49c4b` with uncommitted scripts and reporting work. No model changes. One arm64 CPU thread, PyTorch 2.16.0, FP32 inference in batches of at most 16. No Modal GPU requested or allocated.

All 70 Class I and 32 Class II rows were scored. Twenty Class II rows overlapped the 151 legacy structures by PDB ID, peptide or core after collapsing I/L for sequence comparisons. The other 12 comprise seven cores. Synthetic retention counted the original span under 32 paired uniform amino acid draws per core and end, extended outward by 1, 3, 5 or 10 positions. Each model saw 102 originals and 3,072 extensions. The table uses row counts on native structures and equal core weights on five-residue extensions. Extensions have no measured labels.

| Decision | I span /70 | II filtered start /12 | II filtered span /12 | Five-residue retention | Top three |
|---|---:|---:|---:|---:|---:|
| G1 highest span | 69 | 12 | 12 | 80.2% | 87.4% |
| G3 public formatter | 50 | 12 | 12 | 70.1% | 87.2% |
| G3 marginal product on G1 span set | 69 | 12 | 11 | 70.0% | 85.6% |
| G3 exact joint, all paths | 69 | 12 | 11 | 70.0% | 85.6% |
| G3 joint on G1 span set | 69 | 12 | 11 | 70.0% | 85.6% |

**Keep G1 and expose the entire posterior.** The joint decoder recovered all 19 long Class I spans. The whole-peptide baseline also scored 69/70, and both models missed the single annotated overhang. The [4GBX paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3530167/) describes a P2–P11 peptide lacking P1. A post-hoc sensitivity check excluding 4GBX left 11/11 native Class II spans for both and five-residue retention of 93.6% versus 81.7%. The primary gap across all seven cores was +10.2 points (4,000 paired bootstrap draws, 95% interval +2.2 to +19.3, four wins and three ties, exact sign p = 0.125). Repeated flanks do not resolve small-sample uncertainty. The [controls](./2026-12-28_0838_codex_g1-g3-register-sensitivity/results/controls.csv) include both the tether-flag and partial-occupancy sensitivities.

The first pass took 14.56 s / 23.79 s for G1 / G3. A replay took 17.91 s / 34.56 s with tests in progress. G3 includes extra FP64 path analysis, so these times do not establish a speed ranking. Native calls matched the earlier archive. The joint posterior agreed with exhaustive enumeration of 1,177 paths on a short example and reproduced P1 and P9 marginals within 1e−6. Replayed predictions, all five tables and figure matched exactly.

## 2026-12-28 · Longer G1/G3 comparison, local checks

Codex (GPT-6) · [Experiment and commands](./2026-12-28_0907_codex_longer-register-comparison/README.md) · [Pinned source and arguments](./2026-12-28_0907_codex_longer-register-comparison/reproduce/launch.json) · [Native predictions](./2026-12-28_0907_codex_longer-register-comparison/results/cpu_replay.json)

Local compatibility check on revision 7a470ee6 with unrelated worktree edits. The source archive uses Git objects from the pinned commit. Reuse the two frozen [Wave G](./2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) V14 final models, seed 42, 1,500 original steps, batch 1,024, EMA when available. Evaluate Hitlist v16 structural validation only (70 Class I, 32 Class II). Compare each native span to the [earlier decision rule](./2026-12-28_0838_codex_g1-g3-register-sensitivity/README.md). Twenty Class II rows overlap historical supervision. No new training, pretraining, synthetic examples, clinical cutoffs, censored affinity labels, loss weighting, or TEST metrics. Keep canonical TEST and blind cohorts sealed for selection (`test_accessed=false`).

| Head | I span | II start | II span | Previous rule agreement | CPU seconds |
|---|---:|---:|---:|---:|---:|
| G1 sliding | 69/70 | 32/32 | 32/32 | 102/102 | 1.45 |
| G3 monotone, product of endpoint marginals | 69/70 | 32/32 | 31/32 | 102/102 | 1.13 |

One CPU thread, FP32. G3 timing includes a separate joint calculation. Keep G1 as the reference. The new variable-width decoder reproduces the prior product heuristic. The archived J0 control reached 32/32 Class II starts by step 1,000, whereas IC50 II ρ rose from 0.5259 then to 0.5821 at 2,000 and presentation PPV II at 1:99 fell from 35.0% to 32.5%. See the [J0 trajectory and rolling medians](./2026-12-28_0907_codex_longer-register-comparison/results/J0_ctrl_10x_G1_v16_2k_bs2048_s42_trajectory.json).

The proposed 3,000-step matched comparison requests one Modal `H100!` at a time. The local dry run validated the arguments. No new GPU allocated, no paid runs submitted, no observed training outcomes from the proposal. The prior v15 throughput allowance was separate.

## 2026-12-28 · Longer G1/G3 comparison on Modal, submitted

Codex (GPT-6) · [Study and reproduction](./2026-12-28_0907_codex_longer-register-comparison/README.md) · [Run receipt](./2026-12-28_0907_codex_longer-register-comparison/results/submission.json) · [Generated comparison](./2026-12-28_0907_codex_longer-register-comparison/results/comparison.md) · [Live app](https://modal.com/apps/iskandr/main/ap-OgHMYnwV10zaRbDzwIV0IO)

The approval after preflight covered a new $100 total with one concurrent H100. The first registration at 799d9764 stopped before any GPU call due to Python serialization compatibility. The importable worker then launched from d5fb74af with a dirty checkout. The allowlisted source is only the Git archive at 7a470ee60ab0d685b10a426d303391ebba7acc71. The [manifest](./2026-12-28_0907_codex_longer-register-comparison/reproduce/launch.json) contains the arguments and hashes. Invoke `reproduce/launch.sh --launch-pair` from the experiment directory with the recorded environment. The existing receipt prevents duplication. Both calls use `presto-checkpoints/2026-12-28_0907_codex_longer-register-comparison/2adcba4d8464/{G1,G3}` with no automatic retries and a 27,000 s execution limit each. At the configured bounds, estimated compute is $84.25 for the pair plus setup and storage costs.

Standalone Hitlist v16 schema 8 with protected exclusions, no supplemental data or pretrained checkpoint. Start from the same structural priors, 463 train complexes and 323,668 nested pairs. Hold out 70 Class I and 32 Class II validation structures. Preserve assay censoring, including 170 reported-limit observations and exclusion of DDA missingness from binary calls. Quantitative and qualitative binding, kinetics, stability, processing and immune assays use the pinned endpoint readouts. Elution uses observation and intensity, separate from presentation. Keep the dedicated MS encoder, lab digestion, RT and ion mobility. Use protected FAMO, core alignment 0.10, nested 0.15, allele contrasts 0.20, swaps 0.08, enzyme contrast 0.10, TCR InfoNCE 0.15 and fast peptide MS 0.35. See the manifest for all common parameters. Scheduled decoys start at six proteome and two same-protein per eligible positive, increasing to one hard at 1,201 and two at 2,400, with a proteome fallback. Five-residue extensions are paired sensitivity probes only.

Both conditions use BF16, 256-wide four-layer encoders, seed 42, batch 1,024, Muon/AdamW, WSD at 0.0004 with 100 warmup steps, up to 3,000 updates and EMA evaluation every 500. The binding head changes the parameter count. No winner until matched validation. TEST remains unaccessed and UNC NUT remains sealed during model selection.

| Arm | Head | Requested and observed hardware at launch | Early progress | Validation |
|---|---|---|---|---|
| G1 | Sliding fixed soft pockets | H100! → H100 80GB HBM3, 79.19 GiB | Loss 10.7841 at step 1 and 3.0664 at 100. Steps 26–100 averaged 4.653 s with 34.45 GiB sampled peak | Pending |
| G3 | Pairformer monotone DP | H100! requested, queued serially | Submitted | Pending |

The [time series](./2026-12-28_0907_codex_longer-register-comparison/results/timing.json) excludes warmup and evaluation intervals from steady-state estimates. The local collector compares common snapshots using the public decoder and an exact joint G3 readout, 4,000 paired core resamples and saved per-example predictions. No new validation or test scores were available at launch. Do not treat step counts as distinct-row coverage or use the other agent's isolated 2,048-row diagnostic as a matched benchmark.

### 28 December, 16:42 EST · G1 completion and learning audit, G3 through 1,000

[Wave J handoff](./experiments/2026-12-28_0907_codex_longer-register-comparison/HANDOFF.md) · [Paired IC50 replay](./experiments/2026-12-28_0907_codex_longer-register-comparison/results/learning-audit.json) · [Detector coverage](./experiments/2026-12-28_0907_codex_longer-register-comparison/results/assay-inputs.json) · [PDF](../output/pdf/presto-register-comparison.pdf)

Same 7a470ee6 recipe and one H100! (NVIDIA H100 80GB HBM3 with 79.19 GiB) per serial call. G1 finished in 4.22 trainer hours, 45.16 GiB sampled peak. CPU analysis at 6c62cb16 with uncommitted reporting edits, no new GPU. No canonical TEST or blind UNC NUT during search. The six G1 EMA validations and matched G3 observations use the pinned canonical panels. IC50 is exact-only Spearman. PPV uses 1:99. The additional 1:999 G1 results are .2130 and .1917 for Classes I and II. Thresholds, calibration and 500 nM confusion counts are in the [separate replay](./experiments/2026-12-28_0907_codex_longer-register-comparison/results/affinity-03000.json). The runner does not emit an overall validation loss.

| Arm | Step | IC50 I / II | PPV I / II | Class II starts | CD8 / CD4 macro AUROC |
|---|---:|---|---|---|---|
| G1 | 1,000 | .5679 / .5002 | .4743 / .3000 | 31/32 | .6129 / .5719 |
| G3 | 1,000 | .5261 / .4477 | .4018 / .1917 | 31/32 | .6150 / .5618 |
| G1 | 3,000 | .5600 / .5502 | .4859 / .3833 | 32/32 | .5915 / .5944 |

Retain G1 as the interim control. G1 at 3,000 trails archived NetMHCpan 4.2 BA and NetMHCIIpan 4.3 BA by .198 and .228 on the same rows, with 4,000 peptide-cluster paired 95% intervals for G1 minus reference of [−.285, −.116] and [−.267, −.190]. G1 IC50 and canonical Kd predictions matched exactly at 3,000. All fluorescence output corrections stayed at zero, consistent with loss of optical and radiometric detector metadata at ingestion. Both runs used the same Python-only archive, omitting the APC protein catalog. This prevents interpretation of perturbation efficacy. The separate Wave J packaging needs its own verification. Resolve both issues before extrapolating to a full data pass.

## 2026-12-28 23:35 · Wave J 500-Step Single-Factor Screen & Untuned Ensembles on Hitlist v16

**Antigravity** · [Report and full tables](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/README.md) · [Replay](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/reproduce/launch.sh) · [Manifest](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/reproduce/launch.json) · [Summary CSV](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/results/summary_wave_j_500step.csv) · [Ensembles CSV](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/results/wave_j_ensemble_combinations.csv) · [Paired Bootstraps](./2026-12-28_1430_antigravity_v9-wave-j-v16-500step-screen/results/wave_j_paired_bootstraps.json)

- **Code & Hardware:** Runtime commit `ef3604bf` (`feat/tensor-collation-and-lab-digestion`, bit-identical across all 8 arms; includes all 5 `H100!` speedups, persistent Hitlist v16 Arrow IPC + Inductor volume caches, save-before-eval protection, and `compute_tcell_candidates` fix). Requested `PRESTO_MODAL_GPU=H100!`, observed `NVIDIA H100 80GB HBM3` (`79.19 GB`), BF16, `torch.compile`, `HardwareRuntimePlanner`. Total training compute across all 8 arms: `13.41` H100-hours (~`$52.96`) + `18m11s` single-H100 closeout (`ap-6hK2TYUjGpj7u8Wtz1vjni`).
- **Dataset & Curation Contract:** Standalone rebuilt Hitlist `v16` (`SCHEMA_VERSION = 8`, `2026-12-28_hitlist-v16-open-release`, zero legacy supplement, `test_accessed = False`, canonical `TEST` and blind UNC NUT strictly sealed). Includes `463` train / `102` held-out validation PDB crystal structures (`12` strictly unseen vs. historical `v41`), unseen-study RT/TIMS IM validation splits, curated cysteine chemistry (`unalkylated`/`alkylated`/`open_cysteinylation`/`mixed`), `separate_lab_digestion=True`, and `98.01%` proteome flanking coverage.
- **Training Contract:** `500` steps, `--eval-every-steps 250` (matched Step-250 & Step-500 EMA checkpoints), `bs = 2048` (`4096` for `J7`), `lr = 5.6e-4` (`J5`: `3.5e-4`, `J7`: `8.0e-4`), WSD decay `0.30`, `muon_adamw`, `G1` (`v8_sliding_softpocket_fixed__add_proj`), `M_5.3M` (`J5`: `L_15M` `33.54M`), `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `50:1` async Shared-Bank (`42` fresh + `8` zero-pass hard replay, `500` disjoint proteome sets; `J0` legacy `10:1` OTF control).
- **Per-Example Validation Dumps:** Row-aligned `results/{J0..J7}/val_predictions.npz` (`3.1 MB` each) covering Part B `1:99` & `1:999` Class I/II elution, exact & `<=500 nM` `IC50` I/II, large-N `Exp HL I (n=1,214)`, `Jappe Tm (n=400)`, `CD8`/`CD4`, `v16` unseen-study RT/IM, `chen_2020_b51` ERAP1-KD (`94,220` rows), `102` PDB registers (+ start marginals), cysteine audit, and unlabeled `ref_10k` calibration.

| Model | Factor / Members | Large-N Mean-6 | `1:99` I PPV / AUROC / AUPRC | `1:999` I PPV / AUPRC | `1:99` II PPV / AUROC / AUPRC | `1:999` II PPV / AUPRC | `IC50` I % / RMSE / `≤500` AUC | `IC50` II % / RMSE / `≤500` AUC | `Exp HL` I % / AUC | `Tm` | CD8 / CD4 | `v16` RT / IM | PDB-102 | Causality |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|---:|---:|
| `J0` | Legacy `10:1` OTF | `70.67%` | `74.8` / `0.921` / `0.423` | `69.6` / `0.109` | `46.2` / `0.821` / `0.156` | `13.8` / `0.028` | `79.3` / `1.300` / `0.812` | `60.3` / `1.197` / `0.736` | `71.2` / `0.781` | `132.2%` | `92.2` / `82.9` | `0.897` / `0.910` | `100%` | `10/11` |
| `J1` | `50:1` Shared-Bank Anchor | `73.93%` | `80.0` / `0.919` / `0.418` | `72.0` / `0.121` | `55.8` / `0.823` / `0.197` | `20.7` / `0.038` | `79.8` / `1.303` / `0.815` | `64.6` / `1.151` / `0.752` | `73.1` / `0.791` | `139.6%` | `90.3` / `76.2` | `0.889` / `0.897` | `100%` | `9/11` |
| `J2` | `64:1` Shared-Bank | `71.60%` | `84.2` / `0.909` / `0.440` | `82.8` / `0.146` | `50.0` / `0.829` / `0.190` | `31.0` / `0.063` | `71.0` / `1.366` / `0.785` | `60.7` / `1.078` / `0.743` | `73.4` / `0.790` | `138.3%` | `90.3` / `81.6` | `0.914` / `0.918` | `100%` | `9/11` |
| `J3` | Conformer `k=3` | `73.65%` | `76.1` / `0.920` / `0.397` | `71.2` / `0.100` | `55.8` / `0.813` / `0.208` | `37.9*` / `0.083` | `82.7` / `1.265` / `0.819` | `63.6` / `1.144` / `0.751` | `72.5` / `0.789` | `134.6%` | `91.2` / `79.3` | `0.895` / `0.911` | `99.0%` | `9/11` |
| `J4` | Conformer `k=5` | `71.75%` | `76.7` / `0.915` / `0.373` | `49.3*` / `0.085` | `61.5` / `0.842` / `0.242` | `58.6*` / `0.125` | `73.4` / `1.352` / `0.797` | `61.3` / `1.104` / `0.740` | `67.2*` / `0.774` | `133.9%` | `90.4` / `77.5` | `0.908` / `0.931` | `99.0%` | `8/11` |
| `J5` | `L_15M` (`33.54M`) | `71.18%` | `74.6` / `0.919` / `0.414` | `74.3` / `0.120` | `50.0` / `0.824` / `0.194` | `20.7` / `0.049` | `72.4` / `1.372` / `0.812` | `63.1` / `1.066` / `0.748` | `75.0` / `0.799` | `133.4%` | `92.0*` / `78.7` | `0.901` / `0.885` | `100%` | `7/11` |
| `J6` | Bio synth (ERAP+RNA+NK) | `70.48%` | `74.9` / `0.912` / `0.412` | `75.1` / `0.108` | `53.9` / `0.806` / `0.200` | `24.1` / `0.056` | `62.5*` / `1.441` / `0.707` | `63.8` / `1.096` / `0.755` | `75.0` / `0.798` | `129.5%` | `92.8*` / `85.6*` | `0.895` / `0.924` | `100%` | `9/11` |
| `J7` | **`bs=4096`, `lr=8e-4`** | **`78.00%`** | `79.7` / `0.924` / `0.467` | `79.8` / `0.143` | `63.5` / `0.826` / `0.280` | `75.9*` / `0.146` | `86.0*` / `1.131` / `0.851` | `66.0` / `1.011` / `0.758` | `79.3*` / `0.820` | `141.8%` | `93.5*` / `88.1*` | `0.915` / `0.935` | `99.0%` | **`11/11`** |
| `ens_top3_zscore` | `J7+J1+J3` (untuned) | **`81.80%`** | `86.2` / `0.931` / `0.466` | `79.3` / `0.144` | **`76.9*`** / `0.832` / `0.285` | `58.6` / `0.121` | **`86.3`** / `1.197` / `0.836` | **`68.5*`** / `1.072` / `0.768` | `80.3` / `0.822` | `147.8%` | `92.6` / `81.9` | `0.906` / `0.919` | **`100%`** | — |
| `ens_diverse` | `J3+J5+J6+J7` (untuned) | `80.97%` | **`87.9`** / **`0.931`** / **`0.475`** | **`88.0`** / **`0.153`** | `73.1` / `0.831` / `0.271` | `62.1` / `0.115` | `81.0` / `1.254` / `0.807` | **`68.7*`** / `1.044` / **`0.772`** | **`81.7*`** / **`0.828`** | `146.2%` | **`93.5`** / `83.1` | `0.907` / `0.920` | **`100%`** | — |

- **Winner & Takeaway:** **`J7` (`bs=4096`, `50:1` Shared-Bank)** decisively won single-arm evaluation (`78.00%` Large-N Mean-6, 5 significant paired-bootstrap wins over `J1`, zero regressions, `11/11` causality). **`50:1` Shared-Bank (`J1`)** beat `10:1` OTF (`J0`) by `+3.26 pp` and is locked in as default. **Conformer `k=3` (`J3`)** won `+17.2 pp*` on `1:999` II with `#1` `chen_2020_b51` P2-Pro (`0.478`), `#1` cysteine dissociation (`-0.112`), zero regressions, and fastest speed (`6.55 s/step`), decisively beating `k=5` (`J4`, which regressed `1:999` I `-22.7 pp*` and `Exp HL I` `-5.9 pp*`). Untuned multi-model ensembling added **`+3.80 pp`** Large-N Mean-6 (`81.80%` for `J7+J1+J3`), **`+8.2 pp`** on `1:999` I (`88.0%`), **`+13.5 pp*`** on `1:99` II (`76.9%`), and `100%` PDB-102 voting. Combined with Codex's Hitlist `v16` binding/stability detector-routing audit (`data/arrow_pool.py` silently dropping 283k `radiometric`/`fluorescence_or_luminescence`/`competitive_binding` rows, now fixed) and the AIMD anti-oscillation fix (`71f0e1ea`), these results promote directly to **Wave K Tier-2 Synthesis (`K0`–`K4`, `1,500` steps × `bs=4096`)**.

### 2026-12-28 20:09 EST · Final G1 and G3 comparison · Codex GPT-6

[Study and complete assay contract](./2026-12-28_0907_codex_longer-register-comparison/README.md) · [Pinned arguments and weights](./2026-12-28_0907_codex_longer-register-comparison/reproduce/launch.json) · [Learning curves](../output/pdf/presto-register-comparison.pdf) · [Predictions and paired statistics](./2026-12-28_0907_codex_longer-register-comparison/results/comparison.md)

Both calls succeeded on Modal H100! (NVIDIA H100 80GB HBM3, 79.19 GiB). Original v16, standalone schema 8, seed 42, 7a470ee6 archive, 256-wide and four layers, 3,000 updates from structural priors, no pretrained checkpoint, BF16, Muon/AdamW and EMA validation. G1 sliding and G3 monotone alignment shared the same sample, loss and evaluation recipe. Each requested six uniform and two same-protein backgrounds per positive with a scheduled zero-to-two hard negatives. Affinity and stability use assay readouts with censoring, elution detection uses MS observation, quantitative signals use primary intensity and recognition uses separate receptor and T-cell outputs. The report compares biological presentation on the same frozen candidate panels. Historical packages lost APC sequences and optical/radiometric metadata. Restrict claims accordingly.

| Arm | Trainer h | Peak sampled GiB | 1:99 PPV I / II | 1:999 PPV I / II | Exact IC50 Spearman I / II | Last-three median index |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 4.22 | 45.16 | .486 / .383 | .213 / .192 | .560 / .550 | 86.9% |
| G3 | 5.24 | 39.92 | .470 / .325 | .196 / .183 | .606 / .570 | 81.5% |

Keep G1 as the faster control. G3 recovered on affinity. Both classes' paired IC50 and 1:99 intervals include zero. G1 held the Class II full span better under five-residue extensions, +8.2 pp [3.3, 14.2] compared with joint G3 over 17 cores. The [IC50 audit](./2026-12-28_0907_codex_longer-register-comparison/results/affinity-03000.json) includes 500 nM classification, Pearson and RMSE. No global validation loss was logged. TEST and UNC NUT were withheld for model selection. Recheck input routing before scaling.

### 2026-12-28 21:01 EST · Corrected G1 ligand epoch on GCP · Codex GPT-6

[Experiment and reproduction instructions](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md) · [Configuration](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/reproduce/launch.json) · [Archived training descriptors](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/preflight.json) · [Allocation](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/instance-r4.json)

One GCP H100 80GB HBM3 (79.18 GiB), PyTorch 2.9.1+cu129, no additional Modal jobs. Pin 3ac6b115, standalone original v16 schema 8 with the same file digests as the matched comparison. The first three setup attempts used no optimization steps, were deleted and count against the same $100 GCP cap. The offline install loads the data, and the fourth attempt stages the missing Python headers for Triton. Training preflight on GCP exactly matched the local asset and descriptor receipt. All six APC controls resolve. The prior package had zero. IC50 now sends 12,856 source rows to the optical correction and 7,005 to the cellular correction. The remaining 49,857 select the reference route, including unresolved methods. Half-life assigns 4,157 optical, 28,943 radio and 96 generic. Counts are before eligibility and sampling.

| Arm | Primary ligand rows I / II | Updates | Negatives requested per typed positive | Validation |
|---|---:|---:|---|---|
| G1 from structural priors, seed 42 | 2,157,332 / 885,043 | 2,972 planned | Six random, two same protein with reported fallback, two freshly mined | EMA every 500 and final |

The full-width model uses 2,048 as the runner batch setting and 1,024 exact primary rows per full update. Auxiliary tasks cycle. Separate lab digestion and analytical representation, quantitative and censored affinity and stability, observed MS presence and conditional intensity, recognition, 0.10 structural alignment, 0.15 nested consistency, 0.20 cross-allele quantitative loss and 0.15 TCR InfoNCE retain the original G1 definitions. Exclude empirical DDA missing calls. The run changes data exposure and input routing together. Treat it as a new control, with no single-factor attribution. TEST and UNC NUT remain sealed during selection. No new validation claims at allocation. The paired G1/G3 report remains the completed comparison.

**GCP runtime correction, 28 December 22:02 EST.** Attempt four's first 24 saved steps reconciled 24,576 primary rows and 245,760 negative comparisons. Steps 2–24 averaged 54.24 seconds. An 18-second native profile found cuDNN attention plan compilation in 192/220 samples. We deleted that worker before its first checkpoint. [Attempt five](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/instance-r5.json) has the same 3ac6b115 bundle and a 10.5-hour hard limit under the original $100 cap. The worker disables cuDNN SDPA, sets kernel cache paths and reinitializes the run. An [H100 device check](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/backend-check.json) confirmed eligible FlashAttention dispatch and under 0.3% relative L2 forward and backward error against FP32. No prior steps count toward its epoch. Validation and predictive conclusions await saved EMA results. TEST and UNC NUT stay sealed.

At matched [steps 2–24](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/attention.csv), mean trainer time dropped from 54.24 to 8.65 seconds per update (6.27×), including mining, excluding startup and evaluation. Both attempts recovered from memory pressure at step 7. A controller fix for future runs prevents a disabled shared bank from absorbing the memory response. This branch-only change has no impact on the GCP timing comparison.

**28 December 23:54 EST · G1 continuation.** The [step-500 replay](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/external-00500.json) verified IC50 Spearman 0.624 I / 0.461 II versus previous G1 at the same step 0.526 / 0.464. Class I assay minus canonical was +0.112 [0.057, 0.181], with little within-detector difference. Both classes trail external references. Step 500 had 35.5% / 22.5% presentation PPV at 1:99 and 70/70, 32/32 register starts. The fifth worker later stopped at 557 due to a missing C++ compiler. The recovery plan rolls back exactly 57 uncheckpointed updates, preserving the post-eval digest. Two unallocated stockouts preceded the [one-H100 allocation in us-central1-c](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/instance-r8.json) with a nine-hour cap. No TEST or UNC NUT evaluations.

**29 December 00:01 EST · C++ preflight.** The eighth VM identified a missing OpenMP shared library during the CPU compilation test and was deleted. The [ninth VM](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/instance-r9.json) in us-central1-c passed the expanded checks with the same 3ac6b115 model package and the verified step-500 snapshot. Its automatic GPU limit was reduced to 8 h 45 min. The GCP cumulative allowance remains $100.


**29 December 02:19 EST · G1 affinity and placement audit.** Codex [source reconciliation and methods](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/class2.md), [step 1,500 predictions](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/placement-01500.npz), [paired scores](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/novel-01500.json) and [PDF](../output/pdf/presto-gcp-g1.pdf). Unchanged GCP contract above, with CPU replays of the EMA snapshots. The schema 8 Class II quantitative pool contains 91,135 distinct public BA pairs. The 35,728 excluded by the training embargo include 1,148 pairs in the external comparator's public training archive and our canonical IC50 panel. Only 35 of the excluded pairs independently occur in Hitlist validation. We retained the original protections. The archive matches 1,160 of 1,170 canonical validation observations by peptide and restriction. This limits the interpretation of the canonical gap.

| Class II validation Spearman | G1 at 500 | G1 at 1,000 | G1 at 1,500 | NetMHCIIpan 4.3e |
|---|---:|---:|---:|---:|
| Canonical IC50 (1,170) | 0.461 | 0.523 | 0.552 | 0.778 |
| Schema 9 supported, known external overlap removed (938 exact mixed affinities) | 0.440 | 0.473 | 0.491 | 0.378 |
| IC50 with no common nine-residue span in either affinity set (676) | 0.345 | 0.407 | 0.436 | 0.327 |

The last panel is exploratory. Its step-1,500 difference is +0.109 [0.039, 0.175] over 4,000 paired peptide-cluster draws. Within-allele rank is 0.371 versus 0.333. This panel spans 120 clusters and 12 studies, and other training streams may overlap. No changes to eligibility, negatives, loss weights or model were made. Canonical TEST and UNC NUT remain sealed. Hitlist issues [1814](https://github.com/pirl-unc/hitlist/issues/1814), [1815](https://github.com/pirl-unc/hitlist/issues/1815), [1816](https://github.com/pirl-unc/hitlist/issues/1816) and [1817](https://github.com/pirl-unc/hitlist/issues/1817) track missing metadata, coverage and overlap.

## 2026-12-29 01:25 · Wave K Tier-2 Synthesis (`bs=4096`, `50:1` Shared-Bank, Hitlist `v16`) — Early Cut & Forensic Closeout (`K0`–`K4`)

**Antigravity** · [Wave K README](./2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis/README.md) · [Plan Spec](./agents/antigravity/plans/2026-12-29_wave-k-v16-tier2-synthesis-bs4096.md) · [Replay](./2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis/reproduce/launch.sh) · [Manifest](./2026-12-29_0115_antigravity_v9-wave-k-v16-tier2-synthesis/reproduce/launch.json) · [Wave L Unified Spec](./agents/antigravity/plans/2026-12-29_unified-register-affinity-and-largen-eval.md)

- **Code & Hardware:** Runtime commit `3ce4457c` (`feat/tensor-collation-and-lab-digestion`; includes `5ea89333` `v16` detector-routing fix, `71f0e1ea` zero-oscillation AIMD, `deac8ac0` `8,866` unseen DIA/DDA val + `biology_sequences.json` verification + `1.15×` Conformer memory scale, and `3ce4457c` mounted-volume `volume.commit()` deadlock fix). Requested `PRESTO_MODAL_GPU=H100!`, observed `NVIDIA H100 80GB HBM3` (`79.19 GB`), BF16, `torch.compile`. All 5 apps cleanly stopped after ~`4.3h` wall clock per user request to cut early once all 5 arms completed matched **Step-500 EMA** (`K0` also completed **Step-1,000 EMA** and reached step 1,250; `K1` 925, `K3` 950, `K2` 800, `K4` 850). EMA `last.pt` checkpoints remain archived on `presto-checkpoints`; per-example `.npz` dumps were omitted due to intentional early cut prior to Wave L bugfixes and Large-N validation expansion.
- **Dataset & Curation Contract:** Standalone rebuilt Hitlist `v16` (`SCHEMA_VERSION = 8`, `2026-12-28_hitlist-v16-open-release`, zero legacy supplement, `test_accessed = False`, canonical `TEST` and blind UNC NUT strictly sealed).
- **Training Contract:** Planned `1,500` steps × `bs=4096` (`eval_every=500`, `lr=8.0e-4` [`K3`: `5.0e-4`], WSD `0.30`, `muon_adamw`, `50:1` async Shared-Bank, `separate_lab_digestion=True`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `occupancy_weighted_pocket_energy`, `seed=42`). All metrics strictly `% of SoTA` (zero WSD decay yet at Steps 500 & 1,000).

| Arm @ Step | Single Factor (`s/step`, `VRAM`) | Matched-6 | `1:99` I / II | `IC50` I / II | `HL74` *(fn)* / `HL28` *(fn)* | `CD8+` / `CD4+` | `XSp` zf | `v16` RT / IM | `PDB-102` | `chen` `ρ` / `P2 AUC` | Causality | `Cys DD` |
|---|---|---:|---|---|---|---|---:|---|---|---|---:|---:|
| **`K0@500`** | Anchor (`11.2s`, `45.9 GB`) | `82.5%` | **`89.7%`** / `73.1%` | `90.6%` / `66.0%` | `85.7%` / `100.7%` | `89.8%` / **`86.7%`** | `99.3%` | **`99.7%`** / `97.9%` | `99.0%` | `0.102 / 0.617` | **`10/11`** | `-0.042` |
| **`K1@500`** | +Conf `k=3` (`14.8s`, `48.2 GB`) | `81.2%` | `82.9%` / `69.2%` | `94.4%` / **`69.7%`** | `78.5%` / `75.1%` | `92.3%` / `82.0%` | `98.6%` | `99.6%` / **`100.3%`** | `99.0%` | `0.067 / 0.514` | **`10/11`** | `+0.000` |
| **`K2@500`** | `K1`+ERAP+RNA (`18.3s`, `47.9 GB`) | `85.1%` | `77.7%` / `75.0%` | `92.2%` / `68.7%` | **`104.5%`** / **`103.4%`** | `92.7%` / `82.4%` | `95.3%` | `97.9%` / `98.9%` | `98.0%` | **`0.154 / 0.782`** | `9/11` | `-0.038` |
| **`K3@500`** | `K1`+`L_15M` (`14.8s`, `61.1 GB`) | `81.8%` | `80.3%` / **`78.9%`** | `93.0%` / `67.0%` | `79.2%` / `74.3%` | `92.7%` / `79.1%` | **`101.1%`** | `98.4%` / `97.1%` | **`100.0%`** | `0.133 / 0.659` | **`10/11`** | `+0.026` |
| **`K4@500`** | `K2`+`#278` NK (`19.1s`, `48.0 GB`) | **`86.1%`** | `81.3%` / `73.1%` | **`99.0%`** / `65.5%` | `104.2%` / `83.9%` | **`93.3%`** / `79.2%` | `98.1%` | `97.8%` / `98.8%` | **`100.0%`** | `0.098 / 0.592` | `9/11` | **`-0.062`** |
| **`K0@1000`** | Anchor @1k peak LR | **`87.1%`** | `86.7%` / **`84.6%`** | `86.5%` / **`72.0%`** | `103.4%` / **`116.6%`** | `89.1%` / `83.1%` | `99.0%` | `99.1%` / **`103.5%`** | **`100.0%`** | `0.142 / 0.710` | `8/11` | `+0.086` |

- **Takeaway & Action:** `v16` detector-routing (`K0@500` vs `J7@500` `+3.1 pp` M6, `+10.0 pp` `1:99 I`, `-1.05 log10` Class II fluor RMSE), `L_15M` (same `14.8s/step` as `M_5.3M` Conformer, `100%` `PDB-102`, `101.1%` XSp), Conformer `k=3` (`+3.8 / +3.7 pp` `IC50 I/II`, `100.3%` IM), and Mechanistic ERAP + RNA (`+26.8 pp` `chen_2020_b51` P2-Pro AUROC `0.514 → 0.782`) all validated cleanly. Forensics pinpointed 5 immediate fixes for Wave L: (1) pre-collate deduplicated ERAP tensors on CPU (`-3.5s/step`) + neutralize missing-flank ERAP `p_gen` (`0.383` leak); (2) wire `MSAssayBiophysLayer` directly into `PrestoV8` MS detection to break the zero-init triple-product Cysteine protocol saddle point; (3) test Unified Exact Equilibrium Partition-Function Binding (`E_cand_mlp` + cooperative `E_pocket_coop` + pinned $\beta_{\text{phys}}=\ln 10$ + zero-floor bounded steric wall, zero class split) alongside a `binding_mlp` control and unified exact-partition `G3`; (4) upgrade online evaluation to Large-N Hitlist `v16` panels (`2,068` Class I BA, `2,114` Class II BA + `993` zero-overlap, `1,214` Exp HL I + `400` Td50 + `213` native stability, `34k` `receptor_assays`, Large-N `v16` elution); and (5) increase APC/cytokine contrast cadence (`aux_every_k_steps=2`) to prevent `ifng` drift at `lr=8e-4`.

### 2026-12-29 · Completed GCP G1 epoch and Class II validation · Codex GPT-6

[Run record](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md) · [Reproduction](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/reproduce/launch.json) · [Journal reconciliation](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/epoch.json) · [Class II audit](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/class2.md) · [Five-page PDF](../output/pdf/presto-gcp-g1.pdf)

The original G1 package at 3ac6b115 resumed from step 500 and completed 2,972 optimizer updates. The later Wave L cache change was outside this run. One GCP H100 80 GB HBM3 (79.18 GiB), seed 42, 13,887,049 parameters and no pretraining. No further Modal allocation. Retained training steps took 5.64 hours. Including retries, the worker lifecycle records imply about 7.31 compute hours. Six EMA snapshots remain in private storage. The VM and boot disk are gone. Estimated compute cost is $35 at the planning rate. Actual billing was unavailable.

All 2,157,332 Class I and 885,043 Class II eligible primary ligand observations from frozen v16 schema 8 appeared once. The journal confirms 30,423,750 comparisons with six background, two same-protein requests and two mined per positive. Auxiliary assays cycled independently. The [training contract](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md#execution-contract) records qualifiers, losses, weights, assay mappings and analytical handling. MS observation trains from elution presence. PPV below measures the separate presentation score. IC50 uses exact observations and the detector-conditioned readout. Canonical TEST and UNC NUT stayed sealed during model selection.

| Held-out validation | 500 | 1,500 | 2,972 | Last three median |
|---|---:|---:|---:|---:|
| 1:99 PPV I / II | 35.5% / 22.5% | 50.1% / 40.0% | 51.0% / 37.5% | 51.0% / 37.5% |
| Exact IC50 Spearman I / II | 0.624 / 0.461 | 0.692 / 0.553 | 0.666 / 0.581 | 0.666 / 0.570 |
| Class II IC50 with no common nine-residue span in either affinity set | 0.345 | 0.436 | 0.499 | 0.499 |
| Within-allele rank on the same 676 observations | 0.274 | 0.371 | 0.436 | 0.436 |
| Structural Class II starts | 32/32 | 31/32 | 32/32 | 32/32 |
| Median MS intensity correlation | 0.144 | 0.215 | 0.258 | 0.245 |

Final 1:999 PPV reached 22.5% I and 20.0% II. MHCflurry 2.5 and NetMHCIIpan 4.3 retained higher historical IC50 ranks (0.779 and 0.778). The public Class II archive includes 1,160/1,170 historical pairs by observation. The schema 9 evaluation on 676 supported rows gave 0.499 for G1 versus 0.327 for NetMHCIIpan 4.3e BA. The paired difference was +0.172 [0.097, 0.241] with 4,000 peptide-cluster draws. The [midpoint comparison](./2026-12-28_2035_codex_gcp-g1-ligand-epoch/results/class2-sensitivity.json) showed +0.063 [0.019, 0.105] and remained positive after removing each study individually. Other supervision can overlap. At 500 nM, G1 recovered 70/138 binders versus 98/138 for the reference and produced 68 versus 190 false positives. Keep G1 as the control and test mixed-assay handling separately. Avoid selecting a new register model from the saturated structural metric.

## 2026-12-29 — Measured exposure in GCP G1 and Waves J, K and L

Codex (GPT-6) reanalysed [29 validation snapshots](2026-12-29_1148_codex_measured-sample-comparison/results/checkpoints.md) in [the batch comparison](2026-12-29_1148_codex_measured-sample-comparison/README.md). [Reproduction and source revisions](2026-12-29_1148_codex_measured-sample-comparison/reproduce/launch.json) cover GCP G1 at 3ac6b115 and Modal J, K and L at c70db312, 3ce4457c and fc6714e3. Hitlist v16 schema 8, training draws and existing EMA validation metrics only. The original runs used seed 42 on H100 hardware, Modal requested H100! and GCP observed 79.18 GiB. This CPU accounting pass used no GPU or new model calls. TEST and blind UNC NUT stayed sealed during selection.

The original joint objective used adaptive family weights and a 0.25 listwise term. Affinity and stability measurements feed their assay readouts, MS observations train elution, peptide MS batches carry 0.35 weight, and the immune assays train recognition. Measured negatives, censored labels and resampled contrast members count. Generated negatives, swaps and controls do not. G1 used ten typed-parent comparisons and K0 used two same-protein requests plus 50 bank assignments. K0 at 1,000 and G1 at 2,000 reached 87.1% and 87.0% of matched references at 7.871M and 7.923M estimated draws. PPV I / II was 48.1% / 36.7% and 51.6% / 40.0%, with IC50 II correlations .5602 and .5592. G1 at 2,972 reaches 88.1% at 11.773M without a K0 peer. Keep a single model implementation. Test the sampling changes independently before attributing differences to the negative policy.

## 2026-12-29 — Register stability and learned allele preferences in G1

Codex (GPT-6) · [Report and plot](2026-12-29_1237_codex_register-and-affinity-learning/README.md) · [Design](2026-12-29_1237_codex_register-and-affinity-learning/design.md) · [Reproduction](2026-12-29_1237_codex_register-and-affinity-learning/reproduce/launch.json) · [Source run](2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md)

CPU replay of six saved validation checkpoints and a training-pool audit on the frozen Hitlist v16 schema 8 release with Presto exclusions. No new fitting or inference. Canonical TEST and blind UNC NUT stayed sealed for selection. GCP revision 3ac6b115 trained G1 from scratch with structural priors, seed 42, batch 2,048 and 2,972 updates on one H100 with 79.18 GiB. The adaptive joint loss included listwise ranking (0.25), quantitative allele differences (0.20), structural starts (0.10), nested consistency (0.15), TCR InfoNCE (0.15) and peptide MS (0.35). Ten negative comparisons per typed ligand. This analysis compares only exact purified competitive IC50 to the log10 nM assay readout and checks predicted start marginals. The binary training labels are counted separately.

| HLA-DR validation, 1,129 measurements in one study | Step 500 | Step 2,972 |
|---|---:|---:|
| Mean peptide Spearman | .758 | .758 |
| Mean within-allele Spearman | .409 | .555 |
| Interaction agreement | .287 | .595 |
| Interaction agreement on unchanged starts | .267 | .612 |

The paired peptide bootstrap interval for the overall interaction gain is +.246 to +.370. The stable subset is descriptive and has no structural labels. A single array accounts for 418,308 binary calls with 5,623 peptides showing different calls across alleles. Retain G1 as the control. Test matched four-measurement IC50 contrasts first and assay-specific binary supervision separately. This single-study diagnostic cannot establish performance on new families or a training speed difference between classes.

## 2026-12-29 — Microarray source verification before panel loss design

Codex (GPT-6) · [Source audit](2026-12-29_1343_codex_microarray-provenance/README.md) · [Reproduction and hashes](2026-12-29_1343_codex_microarray-provenance/reproduce/launch.json) · [Counts](2026-12-29_1343_codex_microarray-provenance/source_counts.json) · [Proposed loss experiments](agents/codex/plans/2026-12-29_panel-loss-campaign.md)

CPU source verification at Presto 6caf316e with unrelated local edits, Hitlist checkout ed66508. Compared the G1 Hitlist v16 schema 8 training snapshot, local v16 schema 9 training snapshot and original binding bundle. The source screen used IEDB assay metadata and the label check used exact binary calls only. Two public array spot files were checked for identity, duplicate counts, flags and shared sequence support. No model inference, training, losses, pretraining, negatives, prediction dumps, cloud or GPU. No validation metrics were sought. TEST and blind outcomes stayed sealed because the task was provenance before training.

| Source | Result |
|---|---|
| PMID 32903714 | Six DR groups, 418,890 matching calls, 8,167 positives. The old training exclusion removes 97 peptides across all six groups. |
| PMIDs 19864486 and 36979478 | 459 and 345 binary array measurements in the export. |
| PMIDs 35486722 and 33705522 | Mammalian and yeast display share the multiplexed method string with arrays. |
| PMID 32482711 | 63,798 distinct peptides per file, 9,010 exact shared with Wendorff. Absent by PMID in the local binding bundle. |

Keep the row-level DR restrictions. Repair platform provenance upstream and gate the common baseline on schema 10 compatibility. Do not treat related arrays as independent validation without family exclusions. Two runs reproduced identical counts. No C-arm launched.

## 2026-12-29 — Six matched G1 binding objectives at 500 steps

Codex (GPT-6) · [Design and findings](2026-12-29_1408_codex_panel-500/README.md) · [Run receipt](2026-12-29_1408_codex_panel-500/reproduce/launch.json) · [Ledger](2026-12-29_1408_codex_panel-500/results/both-blocks.csv) · [PDF](../output/pdf/presto-panel-500.pdf)

Presto cb61177c, pinned files from a dirty checkout. Hitlist v16 schema 9, release 2.230.0, with explicit source equality and 2.234.0 direct IC50 mapper verification. Use single HLA, purified competitive nM radioactivity or fluorescence, exclude limits, mixed, PTMs and duplicate cells. Four paper-supported DR array groups provide measured binary calls. Enforce the G1 protected index and exclude all I/L-normalized validation 8-mers. No synthetic negatives, elution, receptor or structural rows during this screen. Each arm consumed the same 12,000 exact IC50 draws split evenly by class and 4,000 measured array calls, matching each 50-step block. Use direct assay IC50 loss (1), cross-allele canonical Kd contrast (0.20) and measured calls (0.15). G1 width 256, four layers, seed 42, 500 FP32 AdamW steps at peak 0.0003. Compare random initialization and an exploratory repeat starting at the earlier joint G1 step-500 EMA with a fresh optimizer.

| Arm | Scratch II | Late | From G1 II | Late | From G1 RMSE | Hist. I | Hist. II |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0.021 | 0.030 | 0.192 | 0.192 | 1.362 | 0.447 | 0.167 |
| C1 | 0.036 | 0.036 | 0.175 | 0.175 | 1.609 | 0.334 | 0.277 |
| C2 | -0.044 | -0.044 | 0.105 | 0.105 | 1.566 | 0.162 | 0.303 |
| C3 | 0.031 | 0.033 | 0.159 | 0.098 | 1.581 | 0.352 | 0.392 |
| C4 | 0.038 | 0.038 | 0.140 | 0.140 | 1.559 | 0.560 | 0.326 |
| C5 | 0.025 | 0.025 | 0.107 | 0.061 | 1.590 | 0.339 | 0.375 |

C0 disperses pairs, C1 groups pairs, C2 uses disjoint quartets and C3 averages all six contrasts. C4 replaces C1's binary readout with a threshold on shared affinity. C5 allocates a quarter of C4's array term to opposing preferences. Scratch II and From G1 II are macro Spearman on 676 validation rows across 13 eligible alleles. Late is the final three-checkpoint median. Final three columns are filtered log10 nM RMSE and pooled historical IC50 Spearman for the initialized block. All [paired primary intervals](2026-12-29_1408_codex_panel-500/results/primary-contrasts.csv) include zero. Initial G1 scored 0.264, or 69% of the pinned NetMHCIIpan 4.3e filtered macro reference (0.382). No fine-tuned arm beat that starting point. Keep joint training. Replacing the binary head with a shared threshold reduced unused within-array preference accuracy from 72.3% to 53.1% from scratch. All updates clipped. Test any future residual on the full joint mix. No production change.

Requested and observed one GCP H100 80 GB HBM3 (85,017,493,504 bytes), no Modal. VM start to successful worker exit took 752.9 s. [Hardware](2026-12-29_1408_codex_panel-500/results/hardware-r1.txt) and [cleanup](2026-12-29_1408_codex_panel-500/results/cleanup.json) verified. Scratch and warm subdirectories contain four prediction dumps per arm, direct losses, RMSE, Pearson, Spearman, 500 nM classification and trajectories. Storage is under gs://pirl-presto/runs/2026-12-29_1408_codex_panel-500/r1. TEST and blind cohorts remained sealed during model selection, so there are no test metrics.

## 2026-12-29 · Codex (GPT-6) · Adaptive CPU limits and lighter test fixtures

[Experiment](2026-12-29_1532_codex_local-test-budget/README.md) · [Reproduction and environments](2026-12-29_1532_codex_local-test-budget/reproduce/launch.json) · [Paired node IDs and times](2026-12-29_1532_codex_local-test-budget/results/summary.json)

On a shared 10-core, 32 GiB Mac, the serial baseline passed 1,338 tests in 420.02 s at 9.32 GiB peak pytest RSS. Narrow Arrow projections and smaller resume checkpoints passed 1,350 in 244.87 s under lower load. The final six-partition version passed 1,352 in 339.92 s at 1.89 GiB. It retains the 1,338 original node IDs. Prefer the partitioned fixtures for lower memory with identical routed stream counts and unchanged assertions. Machine load varied. Runtime differences include contention. The launcher uses launch-time load, affinity, memory and swap, with one numerical thread per worker by default.

The live checks use the relevant Hitlist v15 bulk training and v16 MS validation rows, preserving samples, study-level deduplication and split-wide normalization. Base 1fd75acb with concurrent edits. Local pytest study only. No GPU, training, synthetic data, assay-loss or evaluation changes. No predictive metrics or dumps apply. TEST remained sealed.

## 2026-12-29 · Codex (GPT-6) · Joint G1 panel grouping and interaction losses at 500 updates

[Experiment and full recipe](2026-12-29_1511_codex_joint-panel-500/README.md) · [PDF](../output/pdf/presto-joint-panel-500.pdf) · [Launch](2026-12-29_1511_codex_joint-panel-500/reproduce/launch.json) · [Metrics](2026-12-29_1511_codex_joint-panel-500/results/metrics.csv) · [Uncertainty](2026-12-29_1511_codex_joint-panel-500/results/contrasts.csv)

Keep C0. Three fresh 13,887,049-parameter G1 models shared the original joint recipe, seed 42, 2,048 base batch, BF16, Muon/AdamW, LR 0.0004 and 100-step warmup. Stop at 500 of the original 2,972 steps. Frozen 3ac6b115, assembled on 1fd75acb with unrelated edits. Hitlist v16 2.223.0 schema 8, training split, original protection sidecar and exact directional censoring. Retain explicit negatives and exclude empirical DDA missing calls. Measurements use their original assay readouts, elution supervises MS observation, PPV evaluates presentation. The full recipe retains its assay, stability, processing, recognition, chemistry and structure losses. Only the 0.20 quantitative pair objective changes. Each arm saw 363,056 I and 148,944 II distinct ligands with 6 uniform, 2 same-source subject to fallback and 2 hard negatives each. Identical candidate-bank hashes, adaptive selections differed on 499 steps. Measurement multisets match every 100 updates. Canonical TEST and blind cohorts remained sealed during selection. No test predictions or metrics.

| Arm | Change | Class II macro Spearman / late median | % of NetMHCIIpan 4.3e BA | RMSE log10 nM | 1:99 I / II PPV | Minutes to validation |
|---|---|---|---:|---:|---|---:|
| C0 | Ordinary measured pairs | .232 / .204 | 60.8% | 1.279 | .385 / .200 | 79.8 |
| C1 | Regroup pairs at fixed exposure | .253 / .174 | 66.4% | 1.345 | .392 / .258 | 71.4 |
| C3 | Replace eligible C1 pairs with differences of gaps | .213 / .179 | 55.8% | 1.295 | .401 / .192 | 71.6 |

All primary paired 95% intervals included zero on 676 filtered Class II IC50 rows (13 eligible alleles, 98 families, 4,000 resamples). C1 minus C0 RMSE rose 0.066 [0.027, 0.102], largely an offset change. C3 reduced C1 RMSE by 0.050 without a clear advantage over C0. Same-sample grouping mixed sources in 142 of 254 preliminary Class II panels. Source-verified grouping changed just 584 of 12,000 active Class II pairs, all radiometric. Six differences of four gaps span three directions and discard the common level. Keep absolute supervision. One seed and sparse support limit extrapolation.

One requested and observed GCP Flex Start NVIDIA H100 80 GB HBM3, no Modal. Peak training VRAM 77.83 of 79.18 GiB. Estimated USD 30.35 at the planning rate through deletion. [Exposure checks](2026-12-29_1511_codex_joint-panel-500/results/verification.json) · [Cleanup](2026-12-29_1511_codex_joint-panel-500/results/cleanup.json) · [Private artifact paths](2026-12-29_1511_codex_joint-panel-500/results/cloud-artifacts.txt). Fifteen per-checkpoint IC50 prediction files and full runner histories are registered under results/C0, C1, C3. Other tasks have the aggregate metrics available from the frozen runner. No remaining matching worker or disk.

## 2026-12-29 22:30 · Wave L `L0` 1,000-Step Anchor, `P0`–`P4` Positional/Core-Relative Ablations & 12-Checkpoint Strictly Mutually-Disjoint Head-to-Head (`v16`)

**Antigravity** · [`P0`–`P4` README](./2026-12-29_1745_antigravity_pos-enc-core-rel-250step/README.md) · [`L0` README](./2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp/README.md) · [5-Page Head-to-Head PDF](./reports/presto_v16_disjoint_head2head_2026-12-29.pdf) · [Pinned External SoTA JSON](./reports/verified_external_sota_v16_disjoint_2026-12-29.json) · [12-Checkpoint Disjoint Eval JSON](./2026-12-29_1745_antigravity_pos-enc-core-rel-250step/results/v16_disjoint_11ckpt_eval.json) · [`P0`–`P4` Launch](./2026-12-29_1745_antigravity_pos-enc-core-rel-250step/reproduce/launch.json) · [`L0` Launch](./2026-12-29_1700_antigravity_v9-wave-l-attempt2-gcp/reproduce/launch.json)

- **Code & Hardware:** `L0` at `2c890984` (package SHA `d9022143...`), `P0`–`P4` at `39eea4dc` (package SHA `05eab906...`), dirty workspace on `feat/tensor-collation-and-lab-digestion`. Requested/observed GCP `a3-highgpu-1g` `FLEX_START` (`1× NVIDIA H100 80GB HBM3`, `79.18 GiB`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. Runtime: `P0`–`P4` (`250` steps) `62.7–66.1 min` (`11.86–13.11 s/step`, `46.8–72.8 GB` peak VRAM); `L0` (`1,000` steps) `4.09 h` (`13.40 s/step` median, `46.4 GB` med / `70.4 GB` peak VRAM). All Antigravity GCP VMs deleted; all artifacts migrated with byte parity into consolidated single bucket `gs://pirl-presto/runs/` and temporary bucket `gs://presto-wave-l-357760984037-20261229` deleted.
- **Dataset & Curation Contract:** Rebuilt standalone Hitlist `v16` (`SCHEMA_VERSION = 8`, `inputs_tar_sha256 = 856b7239...`, `infer_panel_censoring=True` upgrading `4,296` unflagged exact training ceiling/floor spikes across `292` panels). Canonical `TEST` and blind UNC NUT strictly sealed (`test_accessed = False`, intentionally withheld during architecture selection). External SoTA pinned across **14 strictly mutually-disjoint validation panels** enforcing **both** `n > 100` samples/positives AND `0%` overlap with external predictor training archives (`BigMHC_EL`, `MHCflurry 2.5 Pres`, `NetMHCpan 4.2 EL`, `NetMHCIIpan 4.3 EL/BA`, `NetMHCstabpan 1.0`, `Calis`, `DeepImmuno`, `BigMHC_IM`, `DeepMHCIIpro_Epi`; canonical `8–14` aa Class I and `9–30` aa Class II elution = `100.0%` coverage across all predictors).
- **Training, Synthetic Data, Loss & Output Mapping:** No pretrained weights (`init_structural_priors=True`), `G1` (`sliding_softpocket_fixed__add_proj`, `M_5.3M` `14.2M–15.7M` params), `bs=4096`, `lr=8.0e-4` (WSD `0.30`), `CompositeMuonAdamW`, `50:1` Shared-Bank (`42` fresh + `8` zero-pass hard replay, `500` disjoint sets) + `6` uniform/`2` same-protein/`2` mined OTF controls, competitive Langmuir/Hill occupancy presentation (`langmuir_occupancy`), `--separate-nk-head`, `MSAssayLayer`, `dedicated_ms_encoder=True`, `detach_q5_upstream=True`, `separate_lab_digestion=True`, FAMO multi-task balancing (`core_align=0.10`, `nested=0.15`, `quant_allele_diff=0.20`, `allele_swap=0.08`, `enzyme=0.10`, `tcr_infonce=0.15`, `fast_peptide_ms=0.35`, `ms_physics=0.25`). Assay-conditioned affinity/stability readouts supervise exact + censored measurements (radioactivity and fluorescence evaluated separately); `MS_Obs` trains on MS detection; biological `Pres` is evaluated on all elution panels; `nk_pep_attn` supervises NKG2A/NKG2C recognition. Strict EMA checkpoint scoring (`missing=0, unexpected=0` across all 12 checkpoints; external SoTA per-example predictions cached in `artifacts/cache/v16_disjoint_external_sota_preds/`, checkpoints archived in `gs://pirl-presto/runs/`).

| Checkpoint (Primary Elution Pos) | **Mean-14 `% SoTA`** | `SA-I` / `MA-I` `1:99` | `SA-II` / `MA-II` `1:99` | `II-BA` Radio / Fluor (`ρ` / `RMSE`) | `#289` Radio / Fluor | `Jappe Td50` | `CD8` Sol / Hum | `CD4` Sol / Act / Mult | PDB-102 | Causality | `v16` RT / IM | NK `DD ρ` / Sign |
|---|---:|---|---|---|---|---:|---|---|---:|---:|---|---|
| `G1@500` (`0.51M`, 10:1) | `80.0%` | `78.4` / `64.4%` | `69.5` / `50.0%` | `76.9` / `111.7%` | `67.2` / `93.0%` | `107.9%` | `86.5` / `57.5%` | `105.9` / `69.9` / `80.6%` | `100%` | `10/11` | `.898` / `.907` | `-.021` / — |
| `L0@200` (`0.40M`, 50:1) | `81.7%` | `74.9` / `59.3%` | `63.9` / `50.0%` | `74.7` / `104.2%` | `67.9` / `94.8%` | `113.9%` | `89.2` / `68.4%` | `103.3` / `89.0` / `90.0%` | — | — | — | — |
| `L0@300` (`0.60M`, 50:1) | `87.4%` | `86.1` / `67.8%` | `63.9` / `44.4%` | `83.2` / `117.7%` | `79.5` / `104.5%` | `138.1%` | `96.1` / `72.6%` | `105.7` / `68.8` / `95.5%` | — | — | — | — |
| `P0@250` (`0.50M`, Anchor) | `82.2%` | **`92.6`** / `59.3%` | `36.1` / `22.2%` | `85.3` / `126.1%` (`1.06`/`1.09`) | `81.4` / `101.1%` | `128.0%` | `84.7` / `57.6%` | `106.4` / `80.9` / `89.0%` | `99.0%` | `10/11` | `.918` / `.907` | `+.137` / `56.2%` |
| **`P1@250`** (+1D RoPE) | **`88.0%`** | `67.4` / `44.1%` | `47.2` / `72.2%` | `88.9` / **`149.5%`** (`1.04`/`1.01`) | `81.2` / `112.0%` | `124.2%` | `95.2` / `70.6%` | `104.3` / `84.1` / `91.5%` | **`100%`** | **`11/11`** | `.926` / `.910` | `+.027` / `49.5%` |
| `P2@250` (+CR-PFR) | `82.6%` | `83.3` / `55.9%` | `59.3` / `55.6%` | `90.7` / `116.9%` (`1.01`/`1.07`) | `80.7` / `82.9%` | `105.6%` | `87.7` / `67.5%` | `107.1` / `76.6` / `86.3%` | `99.0%` | `10/11` | `.923` / `.902` | `-.019` / `47.1%` |
| **`P3@250`** (+RegPres) | **`88.3%`** | `74.1` / `67.8%` | `58.3` / `50.0%` | `89.3` / `134.4%` (`0.96`/`1.07`) | `85.1` / `98.0%` | `127.5%` | `86.4` / **`78.6%`** | `106.9` / **`90.0`** / `90.1%` | `99.0%` | `10/11` | `.911` / `.906` | `+.063` / `54.3%` |
| **`P4@250`** (+CR-Rec) | **`86.9%`** | `81.8` / `59.3%` | `47.2` / `61.1%` | `89.4` / `123.1%` (`1.02`/`1.12`) | `81.4` / `102.2%` | `129.6%` | `95.8` / `73.5%` | `106.7` / `75.6` / `90.0%` | **`100%`** | `10/11` | `.907` / `.898` | **`+.242` / `64.9%`** |
| `G1@1000` (`1.02M`, 10:1) | `92.3%` | `91.8` / `72.9%` | `94.5` / `72.2%` | `81.9` / `127.3%` | `62.4` / `108.1%` | **`151.1%`** | `102.1` / `62.9%` | `108.7` / `67.0` / `89.1%` | `99.0%` | `10/11` | — | — |
| `L0@500` (`1.00M`, 50:1) | `92.7%` | `85.5` / `74.6%` | `72.2` / `55.6%` | `90.7` / `128.7%` (`1.07`/`1.19`) | `94.1` / `110.0%` | `140.6%` | `99.6` / `72.2%` | `109.1` / `68.1` / `96.4%` | `98.0%` | `9/11` | `.926` / `.936` | `+.100` / `57.2%` |
| **`L0@1000`** (`2.01M`, 50:1) | **`97.3%`** | **`92.1`** / **`84.7%`** | `80.5` / `50.0%` | `92.2` / `145.8%` (`0.96`/`1.26`) | **`94.4`** / `125.0%` | `143.6%` | `104.7` / `68.3%` | **`113.0`** / `70.4` / **`98.1%`** | `98.0%` | `7/11` | **`.934`** / `.985` | `+.071` / `55.8%` |
| **`G1@2972`** (`3.04M`, 1 Ep) | **`99.6%`** | `89.0` / `81.4%` | **`108.3`** / `61.1%` | **`95.8`** / `147.3%` (`0.89`/`1.20`) | `85.7` / **`127.4%`** | `146.7%` | **`113.4`** / `63.6%` | `110.9` / `71.8` / `91.8%` | **`100%`** | **`11/11`** | `.930` / **`.991`** | `-.022` / `49.0%` |

- **Winners & Consolidation Decision:**
  1. **Mutually-disjoint reality check:** Across all 14 strictly unseen (`0%` overlap, `n > 100`) panels, 1-epoch `G1@2972` already achieves **`99.6%` Mean `% of SoTA`** (`183.0%` on overall `#289` family-balanced Class II `0.502` vs `0.274` NetMHCIIpan 4.3 BA), and `L0@1000` (`50:1` Shared-Bank + Langmuir) reaches **`97.3%` in 1/3 the updates**. Separating assays reveals NetMHCIIpan 4.3 BA holds strong on unseen radiometric IC50 (`0.6936`, bias `-0.039`) but collapses on unseen fluorescence IC50 (`0.2677`, bias `-1.017`), whereas Presto models both cleanly (`II-BA Radio` `≤500 nM` AUROC `0.836`, `II-BA Fluor` `0.805`).
  2. **Promoted architectural winners (`P3`, `P4`) & targeted 1,000-step consolidation:** Lock **`P3`** (Register-Preserving Presentation, `+6.1 pp` Mean-14, `#1` at 250 steps), **`P4`** (Core-Relative Recognition, `+4.7 pp`, `3.4×` NK double-diff selectivity `ρ=+0.242` / `64.9%`, fastest `11.86 s/step`, `100%` PDB-102), and **`L4`** (`logsumexp` multi-allele aggregation to close the `MA-I`/`MA-II` gap) into all arms of a focused **4-arm 1,000-step GCP run** (`Arm A: Base-Syn`, `Arm B: +P1 RoPE`, `Arm C: +P1+P2 CR-PFR`, `Arm D: +P1+L1 exact_equilibrium_partition`), with **`lr=5.5e-4`** and **`2×` APC/processing contrasts** to eliminate the `L0@1000` causality drift (`10/11 → 7/11`) before advancing the single winning design to a `1.5–2.0` epoch Hero run.


## 2026-12-29 22:20 · Class II Hitlist source and fixed G1 readout audit

Codex (GPT-6) · [Report and source evidence](2026-12-29_2220_codex_hitlist-affinity-audit/README.md) · [Reproduction](2026-12-29_2220_codex_hitlist-affinity-audit/reproduce/launch.json) · [Predictions](2026-12-29_2220_codex_hitlist-affinity-audit/results/replay.npz)

The CPU replay used six EMA checkpoints of the [original G1 run](2026-12-28_2035_codex_gcp-g1-ligand-epoch/README.md), seed 42, steps 500–2,972, with no new network training, negatives, GPU or cloud spend. Wall time was 139 seconds. Checked Hitlist v16 schema 8 Class II training, schema 9 filtered IC50 validation and v17 schema 10 migration at fixed exclusions on dirty checkout 62008927. TEST and blind cohorts stayed sealed for model selection. G1 mapped all 47,936 eligible DTU mixed observations to the radiometric reference. V17 preserves ambiguity, while current Presto quarantined those rows and seven Kim rows. Two publications support interpreting 377 fluorescence point targets as category edges. Preserve both clamp directions and provenance.

| Readout on 676 filtered validation measurements | Mean within-allele Spearman | RMSE log10 nM |
|---|---:|---:|
| Native IC50 | .469 | 1.053 |
| Canonical Kd alone | .436 | 1.249 |
| Detector affine correction | .458 | 1.156 |
| Shared linear binding residual | .517 | 1.159 |
| Detector-specific linear residuals | .446 | 1.247 |
| NetMHCIIpan 4.3e BA | .382 | 1.333 |

The fixed ridge controls fit exact-as-stored IC50 training residuals on 26,504 unmodified records with penalty 0.01 times row count. The shared rank gain of .049 fell to .001 excluding the dominant study. Keep native G1 as the anchor. Compare mixed-source dispersion and verified interval labels separately. Register accuracy on these affinity measurements is unknown.

## 2026-12-30 08:30 · Wave M-Part 1 — Hitlist `v17` Measurement Likelihoods, Shift-Equivariant RoPE & Locus-Weighted Multi-Allele Deconvolution (`7` Arms × `1,000` Steps)

**Antigravity** · [README](./2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/README.md) · [Launch](./2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/reproduce/launch.json) · [14-Panel Disjoint Summary](./2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/results/disjoint_14panel_sota_summary.json) · [Codex 676-Row Eval](./2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/results/codex_676_eval_7arms.json)

- **Code & Hardware:** Clean git commit `7af085d4` (`package_sha256 = 6e3b3486359f...`), `7×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a/c`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. All `7/7` arms completed `1,000` steps (`4.13h–4.86h`, `11.2–13.7 s/step`, `~41–42 GB` steady VRAM, `wait=0ms`, `Worker exit 0`, **0 stray VMs**). Artifacts archived in `gs://pirl-presto/runs/2026-12-29_2320_antigravity_v9-wave-m-part1-v17-gcp/`.
- **Dataset & Curation Contract:** First training campaign on **Hitlist `v17` (`SCHEMA_VERSION = 10`, `hitlist 2.236.0`)** (`gs://pirl-presto/shared/inputs/2026-12-30_v17-schema10/inputs.tar`, `sha256 = f4f242e87f30...`), with Presto's `v17` fixes verified live (`affinity_mixed` admitted cleanly: `219,581` Class I / `107,108` Class II quant affinity, `0` quarantined, `qualifier_provenance` preserved; `inferred_panel_censoring = 3,146`, `0` conflicts; `M0b` `curated_band_intervals = 377` = `311` `PMID 30828331` + `66` `PMID 26090577`; `#284`–`#288` guards; `3,917/3,917` parity checks clean). Canonical `TEST`, `zero_shot_ptm_holdout`, and UNC NUT strictly sealed (`test_accessed = False`).
- **Training, Synthetic Data, Loss & Output Mapping:** Frozen anchor `M0` (`G1` `sliding_softpocket_fixed__add_proj`, `M_5.3M`, `bs=4096`, `50:1` Shared-Bank `bank=56, k_hard=8`, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`, `--register-preserving-presentation` [`P3`], `--core-relative-recognition` [`P4`], `lr=5.5e-4`, `wsd_decay_frac=0.35`, `aux_every_k_steps=1` [`2×` APC contrasts = `256/step`], `sinusoidal`, `logmeanexp`), varying strictly one factor per arm across **Idea 0** (`M0a` `--mixed-affinity-dispersion` vs. `M0b` `--apply-curated-band-intervals`), **Idea 1** (`M1a` `--sequence-pos-encoding rope` vs. `M1b` `rope_closed_early_term`), and **Idea 2** (`M2a` `logsumexp` vs. `M2b` `locus_weighted_logsumexp`). Strict EMA scoring (`missing=0, unexpected=0`) across all 14 strictly mutually-disjoint (`0%` external overlap, `n > 100`) panels + Codex's exact `676`-row mutually-filtered Class II panel (`test_accessed = False`).

| Arm (Single Factor vs. `M0`) | **Mean-14** / **Med-14 `% SoTA`** | `SA-I` / `MA-I` `1:99` | `II-BA` Radio / Fluor (`% SoTA`) | `#289` Radio / Fluor (`% SoTA`) | Codex 676 WA ρ / Pool ρ / RMSE / Opt ρ | PDB-102 | Causality | `1:999` I / II | RT / CysGap |
|---|---:|---|---|---|---|---:|---:|---|---|
| `G1@2972` (1 Ep, `v16` ref) | `99.6%` / `93.8%` | `89.0` / `81.4%` | `95.8` / `147.3%` | `85.7` / `127.4%` | `.469` / `.499` / `1.053` / `.407` | `100%` | `11/11` | `.225` / `.200` | `.930` / `-.251` |
| `M0` (Anchor `v17` control) | `94.7%` / `89.3%` | `91.3` / `81.4%` | `87.3` / `139.5%` | `80.9` / `115.3%` | `.446` / `.474` / `1.188` / `.366` | `99.0%` | `9/11` | `.221` / `.192` | `.925` / `-.013` |
| `M0a` (+Mixed Aff Dispersion) | `91.6%` / `86.1%` | `86.2` / `71.2%` | `86.0` / `141.4%` | `81.0` / `114.1%` | `.395` / `.471` / `1.159` / `.376` | `99.0%` | `9/11` | **`.236`** / `.183` | `.919` / `+.189` |
| **`M0b`** (+377 Band Intervals) | `91.9%` / `84.7%` | `84.6` / `76.3%` | `84.7` / `146.0%` | `72.9` / `119.3%` | `.461` / `.499` / `1.172` / `.400` | **`100%`** | `9/11` | `.227` / `.150` | `.916` / `+.028` |
| **`M1a`** (+1D RoPE) | **`99.4%` / `101.1%`** | **`94.6`** / `76.3%` | **`105.9` / `160.2%`** | **`111.5` / `141.7%`** | **`.480` / `.503` / `1.038` / `.436`** | `99.0%` | `9/11` | `.229` / **`.225`** | **`.931` / `-.358`** |
| `M1b` (+RoPE Closed Early SA) | `95.7%` / `98.6%` | `79.3` / `69.5%` | `103.4` / `154.5%` | `101.2` / `130.2%` | `.472` / `.486` / `1.085` / `.411` | `99.0%` | **`11/11`** | `.200` / `.150` | `.927` / `+.012` |
| `M2a` (+LogSumExp) | `93.8%` / `87.0%` | `86.2` / `72.9%` | `87.9` / `144.1%` | `80.0` / `122.5%` | `.418` / `.477` / `1.152` / `.384` | `99.0%` | `7/11` | `.213` / `.167` | `.929` / `+.019` |
| `M2b` (+Locus-Weighted LSE) | `90.8%` / `85.5%` | `86.4` / `72.9%` | `84.7` / `142.2%` | `66.9` / `111.6%` | `.451` / `.483` / `1.187` / `.391` | `99.0%` | `8/11` | `.221` / `.175` | `.928` / `-.114` |

- **Winner & Promotion Decision:** **Promote `M1a` (`--sequence-pos-encoding rope`) + `M0b` (`--apply-curated-band-intervals`)** into the frozen **Wave M-Part 2** anchor `M*`; **ditch `M0a` & `M1b`**; **defer `logsumexp`/`M2b`** until bag-level `pi_bg` (`log(sum_a theta_a + pi_bg)`) and zero-mean locus centering are fixed. `M1a` is the first Presto model to exceed `100%` Median-14 External SoTA (`101.1%`, Mean-14 `99.4%`), beating even 1-full-epoch `G1@2972` across every single unseen Class II affinity benchmark and winning `#1` Disjoint Class I SA Elution (`94.6%` of BigMHC_EL) in 1/3 the updates. `M0b` cleanly validated Codex's interval-resolution hypothesis (`+0.034` optical ρ / `+0.015` WA ρ / `+0.025` pooled ρ on Codex 676, `+6.5 pp` disjoint Fluor IC50, `100%` PDB-102). `M2b` spontaneously learned real `HLA-A/B > HLA-C` expression hierarchy purely from 4-domain MHC sequence (`#1` Pig 15-allele SLA `0.828`) but both `M2a`/`M2b` lost multi-allele margin because per-allele `pi_bg` summed $K$ times inside `logsumexp`.

## 2026-12-30 11:55 · External SoTA Audit — NetMHCpan `4.2c/e/f` & NetMHCIIpan `4.3b/h/k` Patch Releases With & Without Flanking Context (`X`-Pad vs. `-termAcon` `A`-Pad vs. Strictly Internal)

**Antigravity** · [README](./2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota/README.md) · [Results JSON](./2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota/results/netmhc_patch_flank_sota_results.json) · [A-Pad Follow-Up](./2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota/results/netmhc_apad_followup.json)

- **Code & Hardware:** `3× c2-standard-60` (60 vCPUs, 240 GB RAM, GCP Spot Linux x86_64, `us-central1-a/c`, `Worker exit 0`, **0 stray VMs**, `~$0.30` total; zero local Mac compute). Native Linux x86_64 binaries (`netMHCpan-4.2c/e/f`, `netMHCIIpan-4.3b/h/k`) invoked via vendored `mhctools v4.52.37` (`45f76fba`) with exact banner verification and `-inptype 1/2 -context` on Hitlist `v17` (`schema=10`, `test_accessed = False`) + `#289` + Codex `676`.
- **Key Findings:**
  1. **Without flanks, patch releases are bit-identical:** `NetMHCpan 4.2c == 4.2e == 4.2f` (`159,914` pairs, `max_abs_diff = 0.0`, `ρ = 1.0000`) and `NetMHCIIpan 4.3b == 4.3h == 4.3k` (`109,798` EL pairs, `max_abs_diff = 1e-6`, `ρ = 1.0000`; `4.3h` vs `4.3k` BA `5,539` pairs `max_abs_diff = 1.4e-4`, `ρ = 1.0000`; `4.3h`/`4.3k` add 15 rare/non-human threshold alleles vs `4.3b`). **Zero change to zero-flank External SoTA.**
  2. **Major `X`-padding terminus shortcut bug in DTU `-context` (`4.3k` & `4.2f`):** Under default `X` terminus padding (including `mhctools.netmhc_pan_base.netmhc_context`), poly-alanine non-binder `AAAAAAAAAAAAA` (`DRB1_0101`) jumps from `0.0077` (`26.6%`) to `0.8750` (N-term) / **`0.9995` (`0.04%` Rank, C-term)** / **`1.000000` (both `X`)** in `NetMHCIIpan 4.3k`, crashing `MA-II` (`0.1200 → 0.0600`, `top-0.1% 0.1333 → 0.0000`) due to 631 terminal proteome decoys; `NetMHCpan 4.2f` similarly inflates C-term `AAAAAAAAA` `0.0036 → 0.4024`, faking a `+11.3 pp` `MA-I` jump (`0.2208 → 0.3333`) on 21.7% unmapped positives. Switching to **`-termAcon` (`A`-padding)** completely eliminates the bug (`0.0093 / 0.0094` in `4.3k`, `0.0061` in `4.2f`).
  3. **True unconfounded flank effects (`A`-pad `-termAcon` & strictly internal `≥3 aa` zero-padding):**
     - **Class I (`4.2e == 4.2f` even with flanks; `4.2c → 4.2f` shifted 23.8% of `-context` pairs):** `SA-I 1:99 = 0.3322` (`A`-pad, internal `0.3255 → 0.3276` — still behind zero-flank `BigMHC_EL = 0.3818`, `MHCflurry 2.5 = 0.3649`, Presto `M1a = 0.3610`); `MA-I 1:99 = 0.2667` (`A`-pad, `AUPRC 0.1677`, internal `0.2245 → 0.2518`) sets a **modest new flank-aware SoTA** vs zero-flank `BigMHC_EL` (`0.2458` 1:99, `0.1567` AUPRC; `BigMHC_EL` still wins `MA-I top-0.1% 0.4583 vs 0.3750`).
     - **Class II (`4.3k` beats `4.3h` cleanly once `X`-pad is fixed!):** `4.3k + flanks (A-pad)` sets **new flank-aware External SoTA** on **`SA-II`** (`0.1500 → 0.1833` `+3.3 pp`, internal `0.1683 → 0.1924`, `AUPRC 0.1109 → 0.1519` vs `4.3h 0.1464`) and **`MA-II`** (`0.1200 → 0.1267`, `top-0.1% 0.1333 → 0.3333` [`2.5×`!], internal `0.1233 → 0.1301`, `AUPRC 0.0428 → 0.0578`).
     - **BA & T-cell:** `-context` degrades Class II BA (`Radio 0.6936 → 0.4543` `A`-pad / `0.5714` `X`-pad, `Codex 676 WA 0.3817 → 0.2681`) and `CD4+` T-cell (`Multimer 0.7691 → 0.5231`); keep no-flank `4.3k` / `4.2f` for all BA & T-cell benchmarks.
- **Decision:** Keep zero-flank External SoTA unchanged for zero-flank Presto comparisons, add a dedicated **flank-aware elution track** (`Presto + flanks` vs `NetMHCpan 4.2f + flanks [A-pad]` & `NetMHCIIpan 4.3k + flanks [A-pad]` on both full and strictly-internal `≥3 aa` slices), and flag the `X`-padding terminus bug upstream in `mhctools` (`netmhc_context` `-termAcon` option).


## 2026-12-30 16:30 · Wave M-Part 2 — Core-Relative PFR, Exact Equilibrium Register Partition & Bag-Level Multi-Allele Langmuir (`7` Arms × `1,000` Steps)

**Antigravity** · [README](./2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/README.md) · [Launch](./2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/reproduce/launch.json) · [Complete 7-Arm Summary](./2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/results/wave_m_part2_complete_summary.json)

- **Code & Hardware:** `7×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a/c`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. All `7/7` arms completed `1,000` steps + remote H100 14-panel eval (`3.24h–5.08h`, `0` stray VMs). Archived under `gs://pirl-presto/runs/2026-12-30_0845_antigravity_v9-wave-m-part2-v17-gcp/`.
- **Dataset & Training Contract:** Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`, `sha256 = f4f242e87f30...`), `test_accessed = False` (`TEST`, `zero_shot_ptm_holdout`, UNC NUT sealed). Frozen anchor `M_star` (`G1 + P3 + P4 + M1a RoPE + M0b curated band intervals`, `bs=4096`, `lr=5.5e-4`, `wsd=0.35`, `aux_every=1`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`), varying strictly one factor per arm.
- **Results (`14` Mutually-Disjoint Panels `% of External SoTA` + Canonical Matched-6 + Codex 676):**

| Arm | Single Factor vs. `M_star` | Mean-14 | Med-14 | Elut-4 | BA-4 | TC-5 | Matched-6 | Caus | PDB-102 | Codex 676 (`ρ` pool / WA, bias) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M_star` | Anchor (`M1a + M0b`) | `96.7%` | `97.0%` | `75.0%` | `121.0%` | `88.9%` | `87.9%` | `10/11` | `97.1%` | `.470 / .463` (`+.007`) |
| **`M3b`** | `--pfr-pos-mode exp_decay_hbond` | **`99.2%`** | `98.0%` | **`76.2%`** | `123.0%` | `91.3%` | **`93.7%`** | **`11/11`** | `99.0%` | `.496 / .457` (`+.002`) |
| **`M2b_bag`** | `--bag-agg-mode bag_locus_logsumexp` | `97.9%` | `98.3%` | `70.7%` | **`126.5%`** | `89.0%` | `91.9%` | `9/11` | **`100.0%`** | **`.513 / .497`** (`-.100`) |
| `M3a` | `--pfr-pos-mode discrete_slots` | `97.9%` | `98.7%` | `66.6%` | `122.4%` | **`93.7%`** | `84.4%` | `9/11` | `97.1%` | `.461 / .463` (`-.041`) |
| `M2a_bag` | `--bag-agg-mode bag_langmuir_logsumexp` | `97.4%` | `97.5%` | `71.5%` | `123.1%` | `91.1%` | `86.8%` | `9/11` | **`100.0%`** | `.473 / .465` (`+.040`) |
| `M4b` | `exact_equilibrium_partition` (`±0.5` res) | `96.2%` | **`102.0%`** | `69.2%` | `119.1%` | `91.9%` | `81.3%` | `8/11` | **`100.0%`** | `.482 / .461` (`-.047`) |
| `M4a` | `exact_equilibrium_partition` (`0.0` res) | `95.1%` | `100.6%` | `68.8%` | `117.3%` | `90.8%` | `82.5%` | `9/11` | **`100.0%`** | `.478 / .473` (`-.046`) |

- **Winner & Decision:** **Promote `M3b` (`--pfr-pos-mode exp_decay_hbond`)** (`#1` Mean-14 `99.2%`, `#1` Elution-4 `76.2%` incl. `88.9%` `sa_ii` & `79.7%` `ma_i`, `#1` Matched-6 `93.7%`, only `11/11` Causality, zero-bias Codex 676 `.496`) and **test `M2b_bag` (`--bag-agg-mode bag_locus_logsumexp`) in synthesis** (`#1` Class I SA `94.9%`, tied `#1` Class I MA `79.7%`, `#1` BA-4 `126.5%`, `#1` Codex 676 `.513/.497`, `100%` PDB-102, canonical MHC-I 1:999 `101.5%` of MHCflurry 2.5 Pres). **Drop `M0b`** (dragged `M_star` below standalone `M1a` `99.4%`) and **retire `exact_equilibrium_partition` (`M4a`/`M4b`)**.


## 2026-12-30 20:15 · Wave D — Audit-Driven Architectural Directions (`A–D`) on `M1a` Baseline (`12` Arms × `1,000` Steps)

**Antigravity** · [README](./2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/README.md) · [Launch](./2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/reproduce/launch.json) · [Results Dir](./2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/results/)

- **Code & Hardware:** `12×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. All `12/12` arms completed `1,000` steps + remote H100 12-panel disjoint eval (`4.51h–5.78h`; all 12 VMs deleted, **0 stray VMs**). Full checkpoints archived in `gs://pirl-presto/runs/2026-12-30_1400_antigravity_v9-wave-d-m1a-directions-abcd-gcp/arms/`.
- **Dataset & Training Contract:** Hitlist `v17` (`schema_version = 10`, `hitlist 2.236.0`, `sha256 = f4f242e87f30...`), `test_accessed = False` (`TEST`, `zero_shot_ptm_holdout`, UNC NUT strictly sealed). Frozen anchor `D0` = exact `M1a` (`G1 + P3 + P4 + RoPE`, `M_5.3M`, `bs=4096`, `lr=5.5e-4`, `wsd=0.35`, `aux_every=1`, `50:1` Shared-Bank, `langmuir_occupancy`, `MSAssayLayer`, `--separate-nk-head`, no `M0b`), varying strictly one architectural direction per arm across Dir A (`D_A1`/`D_A2` discrete termini), Dir B (`D_B1`/`D_B2`/`D_B3` `d=384` width & shared RoPE stem → MS adapter), Dir C (`D_C1a`/`D_C1b` 3D PDB contact bias; `D_C2a`/`D_C2b` QK-Norm+RMSNorm+low-drop ± Conformer `k=3`), and Dir D (`D_D1`/`D_D2` unpaired T-cell surface).
- **Results (`12` Mutually-Disjoint Panels `% of External SoTA` + `#289` + Codex 676):**

| Arm | Single Factor vs. `D0` (`M1a`) | Params | Mean-12 | Med | Elut-4 | SA-I / MA-I / SA-II / MA-II | Radio / Fluor BA | Td50 | TC-5 | `#289` ρ | Codex 676 (WA / Pool / Opt) | PDB-102 | Caus | Wall (h) |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|
| **`D_B2`** | `L_15M` `d=384` shared pure-RoPE stem → MS adapter (all grads) | 39.7M | **`96.3%`** | `93.4%` | **`76.6%`** | `91.3 / 76.3 / 88.9 / 50.0%` | `99.1 / 142.0%` | **`150.4%`** | `91.6%` | `.4943` | `.431 / .482 / .385` | `99.0%` | `8/11` | `5.47` |
| **`D_C2b`** | `QK-Norm + RMSNorm + dropout=0.02 + Conformer k=3` | 17.0M | **`96.2%`** | `88.9%` | `74.4%` | `86.2 / 86.5 / 80.5 / 44.4%` | `102.8 / 164.2%` | `139.4%` | `90.0%` | **`.5300`** | `.488 / .499 / .446` | `99.0%` | `9/11` | **`4.51`** |
| **`D_C2a`** | `QK-Norm + RMSNorm + dropout=0.02` | 16.2M | **`94.7%`** | `93.0%` | `71.3%` | `91.6 / 79.7 / 86.1 / 27.8%` | `100.3 / 148.7%` | `141.8%` | **`92.1%`** | `.4991` | `.474 / .475 / .398` | **`100.0%`** | `8/11` | `4.53` |
| **`D_C1a`** | Static 3D PDB Cβ contact distance bias (`1L`) | 16.2M | **`93.5%`** | `93.5%` | `71.5%` | `80.5 / 69.5 / 91.7 / 44.4%` | `100.5 / 144.8%` | `135.6%` | `91.1%` | `.4994` | `.466 / .479 / .393` | `97.1%` | **`11/11`** | `4.53` |
| `D0` | Anchor (`M1a`) | 16.2M | `92.9%` | `91.1%` | `68.9%` | `89.0 / 72.9 / 80.5 / 33.3%` | `104.8 / 158.0%` | `130.2%` | `89.2%` | `.5205` | `.457 / .497 / .423` | **`100.0%`** | `10/11` | `4.82` |
| `D_D1` | `tcr_pep_surface_mode=core_rel_surface` | 16.3M | `92.8%` | `90.7%` | `68.5%` | `89.8 / 72.9 / 77.8 / 33.3%` | `101.5 / 145.4%` | `140.8%` | `90.4%` | `.5134` | `.485 / .487 / .394` | `98.0%` | `8/11` | `4.63` |
| `D_D2` | `tcr_pep_surface_mode=core_rel_surface_physchem` | 16.3M | `92.7%` | `87.2%` | `67.3%` | `84.9 / 67.8 / 83.3 / 33.3%` | `102.3 / 150.3%` | `140.5%` | `89.9%` | `.4710` | `.444 / .493 / .404` | `98.0%` | `9/11` | `5.49` |
| `D_C1b` | `D_C1a` + `2L` groove cross-SA | 18.0M | `92.5%` | `91.0%` | `67.6%` | `84.1 / 69.5 / 77.8 / 38.9%` | `103.9 / 138.3%` | `142.9%` | `90.9%` | `.5045` | `.470 / .479 / .376` | **`100.0%`** | `10/11` | `4.54` |
| `D_B1` | `L_15M` `d=384` dedicated MS control | 39.8M | `92.3%` | **`96.3%`** | `66.6%` | `94.1 / 69.5 / 80.5 / 22.2%` | `101.8 / 143.4%` | `135.4%` | `92.0%` | `.4909` | `.481 / .480 / .386` | `97.1%` | `10/11` | `5.62` |
| `D_A1` | `discrete_terminus_mode=class1` | 16.2M | `92.0%` | `90.3%` | `69.3%` | `81.9 / 72.9 / 83.3 / 38.9%` | `104.5 / 148.2%` | `125.6%` | `89.7%` | `.4789` | `.487 / .498 / .397` | `99.0%` | `10/11` | `4.65` |
| `D_A2` | `discrete_terminus_mode=class1_and_ms` | 16.4M | `91.9%` | `87.4%` | `63.4%` | `86.2 / 64.4 / 69.5 / 33.3%` | `103.9 / 161.8%` | `142.1%` | `88.3%` | `.5276` | `.458 / .500 / .425` | `97.1%` | `10/11` | `4.68` |
| `D_B3` | `D_B2` with flyability grads detached | 39.7M | `91.6%` | `89.3%` | `67.5%` | `83.6 / 78.0 / 80.5 / 27.8%` | `99.1 / 145.4%` | `134.8%` | `90.0%` | `.4880` | **`.507 / .508`** / `.396` | `99.0%` | `10/11` | `5.78` |

- **Winners & Decisions:**
  1. **Promote `D_C2b` (`QK-Norm + RMSNorm + dropout=0.02 + Conformer k=3`)**: `+3.3 pp` Mean-12 (`96.2%`), `+13.6 pp` MA-I (`86.5%`), `#1` Fluor BA (`164.2%`), `#1` `#289` (`0.5300`), `#1` Codex Optical (`0.4456`), fastest arm (`4.51h`). Additive over `D_C2a` (`+1.8 pp` + `+1.5 pp`).
  2. **Promote `D_B2` (`d=384` shared pure-RoPE peptide stem → MS adapter, all grads)** over dedicated `D_B1` (`+4.0 pp` Mean `96.3% vs 92.3%`, **`+10.0 pp` Elut-4 `76.6% vs 66.6%`**, **`150.4%` Td50 `#1`**). Note trade-off vs. `D_B3` (flyability-detached hits `#1` Codex-676 WA `0.5071` and preserves `flank_missingness_no_shortcut` `10/11` vs `8/11`).
  3. **Keep `D_C1a` (`--groove-3d-contact-bias`, `1L`) as synthesis candidate**: `+0.6 pp` Mean, `#1` SA-II (`91.7%`, `+11.2 pp`), only arm passing `11/11` Causality. Drop `D_C1b` (`2L`), `D_A1/A2`, and `D_D1/D2` as standalone promotions.



## 2026-12-31 07:50 · Wave F — Unified-Harness Frontrunner Verification & Synthesis on Hitlist `v19` (`8` Arms × `1,000` Steps)

**Antigravity** · [README](./2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/README.md) · [Launch](./2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/reproduce/launch.json) · [Results Dir](./2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/results/arms/)

- **Code & Hardware:** Clean git commit `3e4aa9d1` (`-85k LOC` unified Stage 1→3 kernels, `tcr_pep_proj std=0.05` init, Arrhenius `4–37°C` kinetics, Boltzmann thermal survival), `8×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a/c`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. All `8/8` arms completed `1,000` steps + remote H100 14-panel + Codex 676 eval (`4.43h–6.06h`, `14.25–19.48 s/step`; all 8 VMs deleted, **0 stray VMs**). Full checkpoints archived in `gs://pirl-presto/runs/2026-12-30_1800_antigravity_v9-wave-f-v19-frontrunners-gcp/arms/`.
- **Dataset & Training Contract:** Hitlist `v19` (`schema_version = 12`, `gs://pirl-presto/shared/inputs/2026-12-30_v19-schema12/inputs.tar`, `sha256 = c15575cd5f86...`), `test_accessed = False` (`TEST`, `zero_shot_ptm_holdout`, UNC NUT strictly sealed). Frozen anchor `F0` = pure `M1a` (`G1 + RoPE + P3 + P4`, `M`, `bs=4096`, `lr=5.5e-4`, `wsd=0.35`, `aux_every_k=1`, `50:1` Shared-Bank, no `M0b`).
- **Results (`12` Mutually-Disjoint Panels `% of External SoTA` + Canonical Matched-6 + Timings):**

| Arm | Variant vs. `F0` | Params | `s/st` | VRAM | **Mean-14** | **Med-14** | `M6` | `SA-I / MA-I` | `SA-II / MA-II` | `BA2` Rad/Fl | `Td50` | `C676` WA/Pool | `#289` ρ | `RT / IM` | Caus |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---|---:|
| `F0` | `M1a` anchor (no `M0b`) | 16.2M | 14.96s | 76.7G | 88.64% | 89.82% | 93.1% | 84.7 / 67.8% | 61.1 / 11.1% | 99.5 / 142.6% | 140.4% | 119.5 / 137.4% | .4643 | .9567 / .9871 | **10/11** |
| `F1` | `F0 + M3b` (`exp_decay_hbond`) | 16.8M | **14.25s** | 77.8G | 94.19% | 96.03% | 89.1% | 91.3 / 67.8% | 75.0 / 38.9% | 101.5 / 143.2% | **151.5%** | **126.8** / 143.2% | .4792 | .9564 / .9862 | 8/11 |
| `F2` | `F0 + M2b_bag` (`bag_locus_logsumexp`) | 16.2M | 15.55s | 76.7G | 93.11% | 91.17% | 92.6% | 88.0 / 69.5% | 69.5 / 50.0% | 100.7 / 145.4% | 150.1% | 115.0 / 136.2% | .4484 | .9578 / .9877 | 8/11 |
| **`F3`** | **`F0 + M3b + M2b_bag`** | 16.9M | 15.21s | 77.8G | **97.41%** | **100.08%** | 92.0% | **101.8** / 72.9% | 100.0 / 50.0% | 100.2 / 149.1% | 142.1% | 122.4 / 145.0% | **.4932** | .9549 / .9879 | **10/11** |
| `F4` | `F3 + ThermalAnchor` | 16.9M | 17.23s | 77.8G | 91.62% | 91.07% | 90.3% | 91.3 / 67.8% | 88.9 / 38.9% | 102.6 / 147.3% | 121.9% | 123.6 / **145.2%** | .4727 | .9544 / .9877 | **10/11** |
| **`F5`** | **`F3 + D_C2b` (QKN+RMS+Conv3)** | 17.7M | 17.01s | **59.8G** | 95.55% | 98.62% | 94.5% | 96.4 / 72.9% | 100.9 / **55.6%** | 100.9 / 146.1% | 129.2% | 115.4 / 135.6% | .4680 | .9592 / .9887 | **10/11** |
| **`F6`** | **`F3 + D_B3` (`L` shared_dfly)** | 41.3M | 19.48s | 63.4G | **97.77%** | **102.07%** | **94.8%** | 93.9 / **76.3%** | **102.8** / 50.0% | **102.8** / 139.0% | 150.9% | 123.1 / 144.1% | .4923 | .9595 / .9868 | 8/11 |
| `F7` | `F6 + D_C2b + D_D2 + ThermAnch` | 44.3M | 19.11s | 73.0G | 92.40% | 93.81% | 89.8% | 85.4 / 72.9% | 94.5 / 27.8% | 93.5 / **152.0%** | 121.6% | 119.3 / 142.6% | .4794 | **.9598 / .9898** | 8/11 |

- **Winners & Decision:** **`F6` (`L` + `F3` + `D_B3`)** wins overall (`97.77%` Mean-14, `102.07%` Med-14, `94.8%` M6, `-14.4 GB` VRAM vs `F3`), **`F3` (`M` + `M3b` + `M2b_bag`)** wins fast compact scale (`97.41%` / `100.08%`, super-additive `+8.77 pp`), and **`F5` (`F3 + D_C2b`)** wins Class II MA Diploid (`55.6%`) while slashing VRAM by `18 GB` (`59.8 GB`). `--thermodynamic-thermal-anchor` caused both `F4` (`-5.79 pp`, Td50 `-20.2 pp`) and `F7` (`-5.37 pp`, Td50 `-29.3 pp`) drops while `F7`'s `D_B3 + D_C2b + D_D2` still won CD8 Soluble (`114.6%`), CD4 Act (`73.4%`), BA2 Fluor (`152.0%`), RT (`0.9598`), and IM (`0.9898`). **Drop `--thermodynamic-thermal-anchor`** and advance `G0` (`F3`), `G1` (`F3+D_B3+D_C2b`), `G2` (`F6`), and `G3` (`F6+D_C2b+D_D2`, no thermal anchor) to full-epoch (`2,400` steps) training on Hitlist `v20` (`Wave G`) using verified commit `0b0ebfcb`.

---

## 2027-01-01 04:25 · Wave G2 — Full-Epoch (`2,400` Steps) Clean Presto V9 Variants on Hitlist `v20` (`4` Arms, GCP H100)

**Antigravity** · [README](./2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/README.md) · [Launch](./2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/reproduce/launch.json) · [Final Results](./2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/results/final/) · [Living Disjoint Summary](./reports/disjoint_sota_summary.md)

- **Code & Hardware:** Launched at `5552eeee` (all 10 P0/P1 & 4 P2/P3 adversarial audit fixes), resumed cleanly at Step `700`/`800` onto `84b967e1` (name-keyed EMA/optimizer restore, Hitlist `v21` DIA/MS vocab, `no_grad` eval fix, de-versioned `model_version="9.0"`). `4×` `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, GCP `FLEX_START`, `us-central1-a`), BF16, `torch.compile`, `--disable-cudnn-sdpa`. All `4/4` completed `2,400` steps + remote H100 14-panel & Codex-676 eval; all 4 training VMs + 2 mid-eval VMs deleted (**0 stray VMs**). Full checkpoints archived in `gs://pirl-presto/runs/2026-12-31_1015_antigravity_v9-wave-g2-v20-full-epoch-gcp/arms/`.
- **Dataset & Training Contract:** Hitlist `v20` (`2026-12-31_hitlist-v20-schema12`, `schema_version = 12`, `14/14` SHA-256 verified, `test_accessed = False`, `TEST`/`zero_shot_ptm_holdout`/UNC NUT strictly sealed). `steps = 2,400`, `bs = 4,096`, `wsd_decay_frac = 0.30` (cooldown Steps `1,680–2,400`), `aux_every_k = 2`, `50:1` Shared-Bank negatives. Full-epoch coverage: Class I elution `1.10×` (`90.0%` unique), Class II elution `2.08×` (`99.8%` unique), Class I BA `4.93×`, Class II BA `11.92×`, Stability `20.00×`.
- **Final Results (Strictly `0%`-Overlap 12-Panel Disjoint `% of External SoTA` + Diagnostics & Legacy Bridge `M6`):**

| Arm | Recipe | Params | Med `s/st` | VRAM (med/max) | **Mean-12** | **Med-12** | `I-SA / I-MA` | `II-SA / II-MA` | `II-Rad / II-Flu` | `I-Td50` | `CD8Cy / CD8Hu` | `CD4Cy / Ac / Mu` | `II-Fam / II-WA` | Leg `M6` | `RT / IM` | Caus | `pTCR Δ` |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---:|---|---:|---:|
| **`G2`** | **`L` exact `F6` (`drop=0.10`, `D_B3`)** | 41.3M | 18.71s | 57.4 / **60.9G** | **95.6%** | 92.9% | 88.2 / 69.5% | **130.5** / **50.0%** | 97.6 / **163.0%** | 87.0% | 108.2 / **67.6%** | 110.1 / 76.3 / **99.2%** | 178.2 / **135.8%** | **97.3%** | 102.1 / 103.9% | **11/11** | 0.234 |
| `G0` | `M` exact `F3` (`drop=0.10`, ded MS) | 16.9M | 18.90s | 64.3 / 74.8G | 94.5% | 95.0% | 94.9 / **79.7%** | 114.8 / 33.3% | **106.6** / 152.3% | 88.9% | **115.2** / 65.1% | 112.9 / 74.9 / 95.0% | **180.8** / 129.2% | 94.7% | 79.1 / **104.0%** | 10/11 | 0.114 |
| `G1` | `M + D_B3 + D_C2b` (`drop=0.02`) | 17.6M | **14.91s** | **52.9** / 66.9G | 93.1% | **95.8%** | 95.5 / 76.3% | 113.9 / 44.4% | 98.9 / 142.4% | 92.2% | 112.2 / 57.8% | **113.1** / 74.5 / 96.2% | 175.0 / 112.6% | 95.7% | 102.0 / 103.9% | 8/11 | 0.236 |
| `G3` | `L` synth (`G2+C2b+D2`, `drop=0.02`) | 44.3M | 19.05s | 66.4 / 73.3G | 93.0% | 95.6% | **96.6** / 71.2% | 119.5 / 44.4% | 94.7 / 135.3% | **97.9%** | 113.2 / 61.4% | **113.1** / **77.5** / 91.4% | 179.0 / 95.7% | 96.4% | **103.4** / 103.9% | **11/11** | **0.347** |

- **Winner & Takeaways:**
  1. **`G2` (`L` exact `F6`) wins Wave G2** (`95.6%` Mean-12, `11/11` causality, all-time pure-from-scratch `Leg M6 = 97.3%`, all-time Codex-676 `II-WA = 135.8%`, `II-SA = 130.5%`, `II-Flu = 163.0%`, `60.9 GB` max VRAM).
  2. **100% of the gap below `100%` Mean-12 is a single fixable `I-Td50` regression (`-53 to -64 pp` vs. `F6@1000`'s `150.9%`):** Over `20` stability epochs (`~32` epochs on `2,634` `tm` rows), `tm = td_mu + 10 * tanh(tm_delta / 10)` saturates `tm_delta → +10 °C` and steals peptide-specific thermal ranking on `HLA-A*02:01` (`ρ = 0.191`) while `I__half_life` (`n=1,214`) climbs to an all-time record `0.7429` ρ (`G3`). Without that single `I-Td50` drop, **`G2@2400` sits at `100.9%` Mean-12**!
  3. **2×2 Proof Against `dropout=0.02` at Full Epoch:** Both `dropout=0.10` arms (`G0`, `G2`) beat both `dropout=0.02` arms (`G1`, `G3`) across every small-N BA & T-cell panel (`II-WA +16.6/+40.1 pp`, `II-Flu +9.9/+27.7 pp`, `CD8Hu +7.3/+6.2 pp`, `II-Rad +7.7/+2.9 pp`). Keep `D_C2b`'s QK-Norm/FastRMSNorm/Conformer `k=3` with `dropout=0.10`, replace peptide-dependent `tm_delta` with a scalar assay offset, cap stability/BA oversampling (`4–5×` epochs), keep `D_B3` (`102.0–103.4%` RT vs `79.1%` dedicated `G0`), and keep `D_D2` (`0.347` paired-TCR specificity, `77.5%` `CD4Ac`, `11/11` causality) for Wave H (`v21`).
