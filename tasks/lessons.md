# Lessons

## 2026-12-31

- **Never compile multiple `nn.Sequential` modules directly onto shared `Sequential.forward` (Dynamo Frame 1), never run eval in FP32 while training in BF16 on compiled models, and cast `RMSNorm.weight` to `x.dtype` under PyTorch 2.9 BF16 autocast:** Compiling 8 `nn.Sequential` leaves onto one Frame-1 code object plus FP32 eval at Step 800 exhausted `recompile_limit=32` and ejected BF16 training to eager mode, while `nn.RMSNorm` kept FP32 weights under BF16 autocast and fell back to unfused kernels. Give each compiled `nn.Sequential` its own isolated `CodeType`, raise Dynamo limits to `128`, run in-loop eval under the same BF16 autocast context, and use `FastRMSNorm` (`weight.to(dtype=x.dtype)` before `F.rms_norm`, identical `*.weight` keys).
- **Reset `torch.cuda.reset_peak_memory_stats` INSIDE the OOM retry loop, and escalate OOMs through `sb_skip_ckpt -> chunk backoff -> micro_cap` rather than immediately latching `mb=2`:** Resetting peak memory outside the retry loop caused successful retry attempt 1 to read attempt 0's stale 78 GB peak and permanently latch `max_safe_cap < batch_rows` (`+2.5–3.5 s/step` penalty from synchronous re-collation and lost Phase-A shared-bank fusion).
- **Conserve total MHC copy number in multi-allele locus priors (`log_softmax_A(raw_b) + log(|A|)`), detach locus prior on decoy bags, and apply `c_delta_ctx` (KOs/cytokines) AFTER the bag Langmuir floor:** Naive `raw_b - mean(raw_b)` + decoy backprop let 50:1 biased hard decoys invert `HLA-C > HLA-A` and shrunk `Var(b)` via Jensen's inequality, while post-LSE `pi_bg` clamped `B2M_KO`/`TAP1_KO` at `log(pi_bg)`. Copy-number conservation yields exact `w_a - pi_a` concave EM gradients (`0.0` on non-binders) with exact `0.0` bias on monoallelic bags.
- **Never exclude Muon parameters using runtime tensor values (`p.abs().max() == 0`) — always use deterministic name-based exclusions:** Runtime value checks change param-group partitioning on checkpoint resume after Step 1 makes zero-init gates non-zero; name-based exclusions keep optimizer `state_dict` 100% resume-invariant while protecting PDB prior lookup tables and zero-init residual/FiLM/log-var gates.
- **Never add gene-independent shortcuts (`+ state_mod(sf_t)`) in `PhysiologicalContextEncoder`, and normalize/detach `pv_t` (`F.layer_norm(prot_proj(pv_t.detach())) * tanh(state_gate(sf_t))`):** Gene-independent additive terms collapse distinct Class II knockouts (`B2M`, `CIITA`, `HLA-DOA`) to one constant vector, while unnormalized `p_h * tanh(...)` shrinks Step-0 KO learning rate by `10×` and un-detached `pv_t` leaks perturbation gradients into the shared peptide/MHC encoder.

## 2026-12-30

- **Run ALL heavy compute remotely on GCP — NEVER run multi-checkpoint MPS/CPU evaluations, large inference sweeps, or heavy benchmarks locally on the user's Mac (even if extra eval assets must be uploaded to `gs://pirl-presto/shared/`):** Upload all required validation panels (`#289` `peptide_family_val_panel.parquet`, Codex `676`-row panel, `stabpan` overlap set, pinned external SoTA JSON) to `gs://pirl-presto/shared/eval_assets/` and execute the full 14-panel mutually-disjoint + `#289` + Codex-676 evaluation directly on the remote GCP H100 VM at the end of training (before VM poweroff) or on a dedicated remote GCP eval worker. Local Mac usage is restricted to lightweight editing, git, lint, fast unit tests, and tiny JSON/CSV aggregation.
- **Never sum per-allele Langmuir background floors `pi_bg` inside multi-allele `logsumexp` — apply `pi_bg` ONCE at the peptide-bag level (`log(sum_a theta_a + pi_bg)`):** In Wave M-Part 1 (`M2a`/`M2b`), summing `log(theta_a + pi_bg)` across 6 diploid alleles multiplied the non-binder background floor by `6×` (`+1.79 nats`), shrinking binder-vs-decoy margin and hurting `MA-I` (`81.4% → 72.9%`) and `APC` contrasts (`0.068 → 0.025`). Also add a gentle zero-mean penalty on raw pre-`tanh` logits of shift-invariant bag-centered priors (`allele_locus_expr_prior` spontaneously discovered `HLA-A/B > HLA-C` purely from MHC sequence, but drifted toward `-2.5` `tanh` saturation without a mean anchor).
- **Use `CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False CLOUDSDK_STORAGE_PROCESS_COUNT=1 CLOUDSDK_STORAGE_THREAD_COUNT=1` for large `gcloud storage cp` uploads from macOS Python 3.13:** Both parallel composite uploads AND multi-process `mp` semaphores in Python 3.13 `gcloud storage cp` can deadlock silently at `0 B` (`0.0%` CPU); forcing single-process, single-thread streaming eliminates the deadlock completely.
- **Wire `#289` and all remaining disjoint sub-slices directly into `runplz_presto_v6.py`'s final H100 evaluation** so completed GCP runs report 100% of our 14 headline `% of External SoTA` panels before VM poweroff with zero local post-eval wait.
- **Never gate T-cell recognition inputs (`z_tcr_pep_surf`) solely on `compute_receptors`:** `compute_receptors=False` only skips NK/CD4/CD8 ectodomain docking; batches containing `tcell_response` / `tcr_binding` rows (like `forward_batch(tcell_rows, compute_receptors=False)`) must still compute `z_tcr_pep_surf` so `forward_batch` and `predict_panel` stay `< 1e-6` identical without adding overhead to pure elution/BA batches.

## 2026-12-29

- **Offload large multi-predictor external SoTA sweeps to the cloud via `topiary predict-proteome` (backed by `runplz` DAG + reusable per-allele ZSTD Parquet archives on `gs://pirl-presto/...`) instead of running heavy `NetMHCpan`/`NetMHCIIpan`/`BigMHC` sweeps locally on the 32 GB Mac:** `topiary predict-proteome` (`v6.54+`, `/Users/iskander/code/topiary/docs/proteome.md`) natively handles cloud execution (`--backend gcp|modal|aws|brev`), `mhcgnomes` species/allele compatibility routing (avoiding manual `HLA-` prefix bugs), `--reuse-archives`, `--pilot`, `--max-cost-usd`, and `--detach`.
- **Always express every validation result table in terms of `% of SoTA` for each validation set — and strictly enforce BOTH `n > 100` samples/positives AND `0%` overlap with external SoTA training archives for every headline validation set** (demoting any `< 100`-sample slice or externally in-sample canonical panel such as Canonical Class I/II IC50 [`98–99%` NetMHCpan/NetMHCIIpan overlap] or `n=74` half-life strictly to clearly labeled footnotes, and evaluating distinct assay endpoints/detectors separately rather than pooling incompatible assays).
- Always upload `package.tar.gz` alongside its computed `sha256` (or build with deterministic `mtime=0` and read the remote digest when skipping upload); rebuilding a fresh local `tar -czf` while passing `--skip-package-upload` changes the gzip mtime header and breaks VM `sha256sum` verification immediately at boot.
- Keep all Presto GCP experiments consolidated in ONE cleanly named regional bucket (`gs://pirl-presto` — NEVER bake numeric GCP project IDs or run dates into bucket names) with shared `shared/toolchain/` + `shared/inputs/` and date/timestamped `runs/YYYY-MM-DD_HHMM_<agent>_<slug>/` prefixes instead of spawning one bucket per campaign.
- Never slap ad-hoc hardcoded `log10` caps (e.g., `5.0`) or uniform jitter (`U(4.30, 5.30)`) onto an unbounded linear presentation-affinity logit; simulation proved a one-sided `100,000 nM` ceiling on unbounded linear logits actually induces `-0.27` to `-0.55 log10` negative bias at convergence by pulling strong binders downward. Instead, model peptide–MHC loading from first-principles competitive Langmuir/Hill occupancy + a data-learned background/FDR floor (`log(1 / (1 + (Kd / Kd_50)^h) + pi_bg) + basal_logit`), always exposing physical parameters and flags in **nanomolar (`nM`)** with plain-English immunological names.
- For cached constant tensors shared by evaluation and training, check both call orders. A tensor created during PyTorch inference mode can fail in a trainable projection that saves it for backward. Disable inference mode only during cache entry creation and verify reuse with a real weight gradient.

## 2026-12-28

- Compare structural spans to the full-peptide and centered baselines before interpreting high accuracy. Count examples that actually require an overhang. Inspect the deposited structure and primary publication for unusual labels, and retain the original comparison alongside any post-hoc exclusions.
- Check references and save originals before refactoring untracked scripts. Separate long markup from Python and compare rendered bytes before and after. An absence of repository callers does not establish that a command-line tool is unused.
- Check the output representation before comparing alignment algorithms. A P1 marginal paired with a fixed nine-residue width can hide accurate end positions. Measure both start and full-span accuracy, and audit legacy supervision by structure and sequence across releases.
- Trace both sides of mixed precision. A small FP32 embedding can widen an entire residual stream, while a BF16 weighted sum can lose small contributions. Validate losses and gradient norms before the optimizer changes its state.

- Keep packed tensors and row locations with the encoder result. Dictionary identity cannot establish ownership after combining batches. Test checkpoint replay after an unrelated encoder call.
- Before copying a sequence per register, check which weights depend only on length and offset. Share those projections and test output order, gradients and allocation shapes against the original equations, including flank and interpolated windows.

- **Keep Antigravity plans, ideas, and backlog under `experiments/agents/antigravity/` — never under `experiments/agents/claude/`:** `AGENTS.md` Rule 11 listed `codex/` and `claude/` as historical examples before Antigravity joined the repo; always create and use `experiments/agents/antigravity/{plans,ideas.md,todo.md}` for Antigravity work so per-agent provenance matches our `*_antigravity_*` experiment directories cleanly.

## 2026-12-27 architecture census & peer-review discipline

- **Inventory the release before claiming a biological flowchart covers every Hitlist observable.** Count raw endpoint names, column-valued MS measurements, canonical training endpoints, and model output-type embeddings separately. Keep detection and intensity, cell-free capture and endogenous elution, direct processing and cellular presentation, and paired contrasts distinct. Mark data fields that are not trained rather than drawing them as implemented outputs.
- **Keep blind external confirmation cohorts strictly sealed during Tier-1/Tier-2 model selection (`blind-once` rule):** Never score unpublished confirmation cohorts (e.g., UNC NUT carcinoma) to choose between Wave I / Tier-1 / Tier-2 arms or calibrate hyperparameters — once an external cohort influences model or calibration selection, it is a development set. Restrict Tier-1/Tier-2 external checks to already-inspected public external dev sets (e.g., `COLO829`/`HCC1395`), and hold both canonical Hitlist `TEST` and untouched clinical confirmation cohorts strictly for final Hero confirmation.
- **Label `PDB-151` (`crystal-registers-v41.jsonl.gz`) as a `train`-fit diagnostic — NEVER held-out register generalization:** Verified `151/151` rows have `split="train"` and are directly supervised when `--use-crystal-registers` is enabled. Label `PDB-151` explicitly as a training-fit diagnostic, label `VAL-244` as NetMHCIIpan teacher agreement, and curate a genuinely held-out structural PDB split before claiming register generalization.
- **Always run paired bootstraps on `1:999` (0.1% tail) alongside `1:99` (1% tail), and never equate smooth `%Rank` interpolation on `10k` decoys with statistical support at `0.01%`:** A `10,000`-peptide reference contains only `~1` peptide in the top `0.01%`; smooth `CompactPercentRankTransform` eliminates ties and separates `Pres`/`MS_Obs` ranks cleanly, while scalar temperature `T` is monotonic within-allele and only affects cross-allele probability/odds calibration.
- **Audit actual batch-level utilization (positives AND decoys) before interpreting metadata-conditioned arms like `I6` (`source_expression`):** Release-level sample profile coverage (`5,419/6,060 = 89.4%` in `v15`, `5,735/6,060 = 94.6%` in `v16`) does not equal minibatch hit rate after peptide/gene joins and dropout (`I6` logged `1,610` matches). Always audit exact positive/decoy utilization rates and add automated gradient-routing unit tests per assay family verifying both which modules receive gradients and which remain isolated.
- **Never bundle related biological or representation changes into one Tier-1 arm, and distinguish unnormalized presentation rates from conditional register weights:** Unbundle `(kinetics → pres)`, `(IP recovery)`, `(lab digestion)`, `(register propagation)`, `(DM editing)`, `(register-aware TCR)`, `(yeast/NK readout splits)`, and `(shared discrete embedding control vs. all-atom monomer representation)` into strict 1-factor arms. For register-dependent DM editing, model unnormalized register presentation log-rates (`log λ_pres(r) = log λ_bind(r) + Δ_edit(r, ctx)`) so `logsumexp_r` shifts total presentation while `softmax_r` shifts `p(r | pres)`.
- **Enforce `n >= 100` (and `n_pos >= 100` for binary suites) for every headline scoreboard metric:** Demote any validation slice below `100` observations (`Half-Life I clean74 n=74`, `Clean HL II n=17`, `Cattle BoLA n_pos=27`, `deeptap n=94`, `#243 within_sample n_samples=4`) out of headline selection metrics until expanded to `>= 100`. Promote `Exp HL I (n=1,214)` + `Jappe Tm (n=400)` to replace `clean74 (n=74)` as the primary Class I stability benchmark, and keep Class II stability as a footnote until `pirl-unc/hitlist#1783` supplies `>= 100` held-out Class II peptides.
- **Use stage-appropriate promotion rules (never demand strict 95% CI > 0 at Tier 1, and never rely on single-seed bootstrap alone at Hero):** Tier 1 promotes meaningful gains with stable trajectory, acceptable cost, and no serious regressions (preserving credible late-convergence hypotheses such as larger trunks / Conformer); Tier 2 requires prespecified primary metrics, paired uncertainty, and matched-dollar validation; Hero requires multi-seed reproducibility and untouched external confirmation. Also defer deleting retired architectures until post-campaign consolidation so checkpoint compatibility stays intact.

## 2026-12-27

- **Use plain-English immunology names in outputs, specs, and explanations — NEVER physics/engineering jargon like "flux" or cryptic stage codes:** Biologists immediately understand `erap1_trimming_rate`, `erap1_epitope_generation` (or `precursor_trimming`), `erap_overtrimming_survival`, `proteasome_cleavage`, `tap_transport`, `cathepsin_cleavage`, `legumain_cleavage`, and `dm_editing_resistance` — NOT `flux`, `Q0`/`Q1`/`Q5`, or `z_proc_endo_ctx`.
- **NEVER silently coerce `NULL` / `NaN` targets to `1.0`, and ALWAYS enforce a fail-closed Source-vs-Hydrated Label & Minibatch Integrity Gate before training:** `data/arrow_pool.py` previously defaulted missing values via `else 1.0` and `elif not val_fin: val_f = 1.0` while checking only `value_status` (absent on Hitlist v2 `pmhc_assays` and `processing_assays`, which use `is_below_lod: bool`), silently flipping **62,480** below-LoD Holec 2025 yeast non-binders into `value=+1.0, qualifier='='` AND **31,736** below-LoD ERAP/proteasome negatives into `value=1.0`! Permanent rules: (1) ban all `else 1.0` / default-positive target coercions — require explicit `detected` / `is_below_lod` / finite `value` contracts and fail closed (quarantine or raise) on unexpected `NULL`; (2) run an automated Source-vs-Hydrated parity check verifying `is_below_lod==True` and `value==0` NEVER hydrate to `(value>0, qualifier='=')` and verifying `Spearman(raw, hydrated) == +1.0` per continuous stratum; (3) fail fast at Step 0 if any BCE-supervised endpoint has `pos_rate > 0.999` or `< 0.001` without OTF decoys (`bulk_observation`, `endolysosomal_cleavage`, `tcr_binding`); (4) enforce within-group purity (single `sample_id`, single `unit`, single perturbation/receptor, `>= 2` unique peptides to catch single-peptide time courses like `mcshan_morozov_2021_tapbpr`); and (5) fail closed on unknown schema enums or WT-labeled mutant receptors/MHCs (`sim_2021_kir2dl2_3_hlac`).
- **Always run a live full-stream `train_step_v8` smoke test on the actual Hitlist release (not just loader row counts or synthetic fixtures) — caught 3 guaranteed Step-1 H100 crashes + 2 silent zero-input bugs on live `v15`:** (1) `5,766` NetMHCstabpan/IEDB `t_half == 0.0 h` subthreshold stability rows crashed `log10(0.0)` until left-censored `< 6.0 min` matching `corpus_builder.py`; (2) `1,130,658` untyped-MHC rows across `receptor_assays` (`331.8k`), `pmhc_assays` (`16.7k`), and `quantitative_ms_abundance` (`782k`) crashed `PrestoV8.forward_batch` (`requires resolved MHC grooves`) because `_classify_mhc_class_array`'s `has_mhc` mask was discarded as `_`; (3) semicolon heterodimer NK gene tokens (`KLRC1;KLRD1`) produced invalid `pmhc_quantity:nk_klrc1;klrd1` domains; (4) `samples.parquet` stores `cell_line_name`/`source_tissue` instead of `cell_type`, leaving `cell_emb` at `0.0` grad until canonicalized in `data/biological_context.py`; and (5) legacy `use_wave10_shards=False` / `use_wave11_shards=False` defaults silently zeroed 5 loaded `v15` streams in `RunnerBatchAllocator` until auto-enabled for native Hitlist releases.
- **Always assert non-zero `(pert − ctrl)` predictions AND strictly positive `ctx_encoder` gradients on every paired-comparison / double-difference objective (two silent `0.0`-delta bugs caught by live `v15` forensics):** (1) `_map_perturbation_to_context` returned `ctrl_i = {}` while `training/train_v6.py:_make_control_observation` initialized `ctrl_interv = dict(ctx.interventions)` and only popped keys explicitly marked `"absent"`, causing `pert_ctx == ctrl_ctx` (`pred_fc == 0.0` identically, `0` context grad, inflating `log_var`) across `1,683,151` KO/KD/inhibitor rows (`66.4%` of kept contrasts); (2) `#243` `WithinSampleMSItem` / `_ms_item_to_observation` omitted `interventions`/`cytokines`/`components`/`cell_type`, making `14,669 / 14,884` (`98.6%`) of contrast-derived 2×2 double-difference arm pairs evaluate identically on both arms! Always enforce an offline `offline_context_signature(arm_a) != offline_context_signature(arm_b)` invariant at load time AND log `frac_nonzero_pred_delta` in held-out contrast evaluation.
- **Join BOTH `sample_id_a` AND `sample_id_b` biological metadata onto `contrasts.parquet` / `paired_comparisons.parquet` instead of inferring perturbation mode from condition-name heuristics:** `samples.parquet` already holds exact `perturbation_mode`, `active_machinery`, `absent_machinery`, `incubation_time_min`, and `mhc_ids` for both arms — diffing both arms prevents sign inversions (`olsson_2022` `HLA-DO` OE, `winter_2017` `i20S vs c20S`, `stamatakis_2020/2021` `+ERAP/IRAP vs no_enzyme`), recovers `hap1_b2m_ko` MHC alleles from `sample_id_b` (`hap1_wildtype`), unlocks cross-MHC allotype (`B*44:02 vs B*44:05`) and digestion timecourse (`soh2024`) contrasts, and avoids coercing `Component.state` outside `STATES` (`("reference", "intact", "reduced", "lost", "unknown")`; `Component.activity` also requires an explicit `unit`).
- **Always read `out["primary_mu"]` (NOT `out["row_obs_mu"]`) for endpoint-specific readouts in `PrestoV8.forward_batch`:** `row_obs_mu` is strictly the binary elution presence logit (`row_pres_mu + ms_det_mu`), whereas Group-3 (`elution_quantity:intensity` combining `row_pres_mu` + paradigm/charge-conditioned `ms_int_mu`), Group-5 yeast (`pmhc_quantity:yeast_display` on Stage-1 `z_bind`), and Group-5 NK (`pmhc_quantity:nk_nkg2a/c` via Stage-5 `recog_interact` + `q5_rim_encoder`) write their actual predictions into `out["primary_mu"]`. Reading `row_obs_mu` in `#278` caused NKG2A and NKG2C to produce identical predictions (`p_ia - p_ib == 0.0`, zero gradient into `recog_interact`) and leaked processing/MS gradients into yeast display! Always assert positive gradient into the target causal submodule AND exact `0.0` gradient into upstream/nuisance submodules (`ms_backbone`, `proc_proj`) in unit tests.
- **Test Hitlist v2 adapters with a valid `"files"` manifest so live `hitlist.open_release` is actually exercised (not silently bypassed into `_PureArrowV2Release`):** Synthetic test fixtures omitting `"files"` in `manifest.json` caused `hitlist.open_release` to fail silently inside `_open_v2_release` and fall back to `_PureArrowV2Release`, hiding that `hitlist 2.216.0` `HitlistRelease` lacks `.contrasts()` and its `.paired_comparisons()` looks for `paired_comparisons.parquet` while `v15` emits `contrasts.parquet` (fix: `_read_v2_contrasts` tries `read_table("contrasts.parquet")` + `read_table("paired_comparisons.parquet")` and filters `sample_id_a`/`sample_id_b` explicitly).

## 2026-12-26

- **PyTorch `2.9.1` + SymPy `1.14` TorchInductor crash under `torch.compile(..., dynamic=True)` (`AssertionError: assert p >= 0` in `tiling_utils.analyze_memory_coalescing`):** In PyTorch 2.9.x, `tiling_utils.extract_normalized_read_writes` calls `sympy.Expr.is_constant()`, which in SymPy 1.14 runs `expr._random(None, -1, 0, 1, 0)` and randomly substitutes negative floats into `torch.utils._sympy.functions.PowByNatural` (`assert p >= 0`), causing an intermittent (~50%/kernel) `InductorError` across dynamic-shape RoPE/Pairformer graphs. Always disable `torch._inductor.config.triton.coalesce_tiling_analysis = False` inside `compile_v8_submodules()` before invoking `torch.compile`.
- **Hitlist `2.211` 78-column Arrow tables store missing strings as `""` (not `NULL`) and duplicate low-cardinality strings across 18.89M rows (`28+ GB` raw RAM → `3.03 GB` RSS):** Pruning 100%-empty-string columns + C++ `pc.dictionary_encode` + vectorized `offsets`/`np.cumsum` holdout-species filtering + zero-dict `iter_mhc_bucket_keys` keeps full 18.89M-row loading inside `3.03 GB` RSS and drops 4.12M-row diversity bucketing from `60s → 4.75s`. Also exclude `.claude/` (`12 GB`) from Modal `_REPO_EXCLUDES` (`COPY . /` dropped to `7.5s`).

## 2026-12-25

- **Wave G binding-interface screen (`G0`–`G4`, `1,500 × 1024`, Modal `H100!`) proves: (1) Monotone Alignment DP is essential on Pairformer for open-groove Class II (`G3 vs G4 = +42.3 pp* 1:99 II`, `+11.6 pp* IC50 II`, `+30.3 pp VAL reg`), (2) `G1` (`sliding_softpocket_fixed`) sets an all-time pure All-14 record (`96.5%`, `11/11` causality) at half Wave E's steps, and (3) `power=0.70` exogenous stratification under-epoched Class I mega-alleles at `1,500` steps (`0.59` epochs on `HLA-A*02:01`/`A*03:01`):** Retire unconstrained Sinkhorn (`G4`), deprioritize heavy `G2` (`66.7 GB`, `mb=2`, `9/11` causality), and promote **`G1` (`sliding_softpocket_fixed`) + `G3` (`pairformer_monotone_dp`)** to Tier-2 (`4k–6k` steps × `bs=2048` on uncapped `v14b`) where `class1_quantitative_affinity` gets `5–8` full epochs (and log all `sample_class2_curriculum_stratified` sub-samplers into `stream_coverage_telemetry` instead of the unused `all_any` wrapper).
- **Live `H100!` benchmark of Tier-2 speedups on real trained `G0`–`G3` checkpoints (`ap-TvDcdFsdzkjo8ZUNfYydHo`) — keep `shared_bank32 + every-k=4` + `torch.compile`, disqualify raw-AA `prefilter_topk`, and never `torch.compile` a module wrapping `torch.utils.checkpoint` over a submodule:** (1) `--hard-decoy-shared-bank-size 32 --hard-decoy-every-k-steps 4` cut hard-mining latency **`10.3–11.9×`** (`3.14s → 0.27s` on `G0`, `4.40s → 0.37s` on `G3`) and VRAM `3–4×` while preserving exact polyallelic `logmeanexp` hardness (`+0.029` harder on `G0`, `100%` cache hit). (2) `--hard-decoy-prefilter-topk` degraded mined decoy hardness by **`-0.71` to `-1.65`** across all 4 heads because raw-AA bilinear scoring misses length/processing/C-term anchors — keep OFF by default. (3) `--use-torch-compile` accelerated `G3` fwd+bwd **`1.414×`** (`4.18s → 2.96s`, combined `2.58×` step speedup `8.58s → 3.33s`), while PyTorch 2.9 Dynamo crashed (`AssertionError: lift_tracked_freevar_to_input`) when compiling `direct_bilinear` directly because its `forward()` calls `torch.utils.checkpoint` on a closure referencing `self.out_proj` — always compile the inner pure-tensor submodule (`direct_bilinear.out_proj`), not the checkpoint wrapper (`95f21890`).
- **Profile data builders for hidden Python serialization & $O(K^2)$ traps (`bcd572d2`, `80167a20`):** (1) `dataclasses.asdict()` calls `copy.deepcopy()` on every field (`11.4×` slower than explicit `.to_dict()`, `496 ms → 43.4 ms` per 20k obs); (2) calling `pd.isna(v)` on every string in `_s()` wasted ~30M calls/build (`if type(v) is str: return v.strip()` is `40×` faster); (3) uncapping `bulk_proteomics_4enzyme_v1` (`160k → 902k`) exposed an $O(K^2)$ per-peptide re-filter over each protein's full digest pool; (4) `pc.dictionary_encode(ChunkedArray)` returns a `ChunkedArray` lacking `.dictionary` — always call `.combine_chunks()`; and (5) when packaging local Modal jobs, selectively mount code files instead of `add_local_dir(REPO_ROOT)` over 67 GB `artifacts/` (`>3 min → 5s`).
- **Two subtle live-training traps caught by real-Hitlist `v14` mini-benchmarks (`groove_geom_mlp` Step-1 ridge explosion + scale-invariant Adam soft-tail sign leak across openness gates):** (1) Solving Ridge regression only on `groove_geom_mlp[-1]` over a random untrained `Linear(824, 64)` hidden layer produced over-amplified output weights (`norm=11.1, max=3.25`), so a tiny `±0.0015` Step-1 Adam update to `Linear(824, 64)` amplified `|dh|=4.9` into a `+24` logit jump (`kappa: 1.88 -> 26.4`, collapsing both Class I & II `open_prob -> 0.0000` in 1 step!). Seeding 2 hidden units of `groove_geom_mlp[1]` with the norm-matched sequence-only Class I/II contrast direction `±u_x` + smoothly bounding `kappa_raw = 8*tanh(raw/8)` dropped output norm `11.1 -> 4.4` and kept `open(I/II) = 0.001 / 0.996` rock-solid. (2) Even with `open(I) = 0.001`, scale-invariant Adam turns a `0.001 * g` softmax-tail gradient into a full `-lr * sign(g)` step on `pres_ctx_mod_open` and `proc_endo_ctx_mod` whenever Class II has zero `B2M` KO rows to push back (`dB2M(I/II) = -7.23 / -6.59`!). Using a deadzone ramp `_hard_deadzone_open_gate(c_open) = clamp((c_open - 0.15) / 0.70, 0, 1)` gives exact `0.0` gradient into open-groove modules on closed grooves (`<=0.15`) and exact `0.0` gradient into closed-groove modules on open grooves (`>=0.85`), turning `-7.23 / -6.59` into **`-7.23 / +0.08` (90× isolation with zero class labels)**! Always validate architectural isolation fixes with *live Adam steps on real data*, not just static weight-zeroing unit tests.
- **Wave F matched-step forensics (`F1`–`F4` stopped cleanly after Step 1k–2.5k): serial `for al_i` latency dominates uncapped `bs=512`, `thermodynamic_half_life_anchor` is mandatory for `L_15M`/multi-pass `Clean HL II`, and `pres_ctx_mod` class-blind `shift(z_ctx)` leaks `B2M` KO onto Class II:** (1) Uncapped `F2` (`bs=512`) ran `1.5×` slower than capped `F1` (`5.4–6.97s` vs `3.6–4.76s`) while `2×`-row `F3` (`bs=1024`) ran *faster* than `F2` (`6.0–6.4s`), proving `for al_i in range(n_al)` serial CUDA launches (`#224`) + aux syncs (`#230`) dominate wall time when uncapped shards increase unique alleles/batch. (2) Without `thermodynamic_half_life_anchor=True` + tight `half_life_kinetic_residual_bound=0.45`, `Clean HL II (17)` decayed monotonically from `178.8% → 19.0%` (`F1`) and collapsed immediately on `L_15M` (`F4`: `-18.0%` @500, `-27.5%` @1k) even while `F4` led `Exp HL I` (`81.0%`) and `Jappe Tm` (`151.5%`). (3) Class-blind `beta = self.shift(z_ctx)` in `pres_ctx_mod` caused Class I `B2M` KO to wipe out Class II presentation (`dPres_II_B2M_KO = -2.0..-2.96`, failing `ko_cls2_b2m_spared` & `ko_cls2_hladoa_lift` on 5/5 arms). (4) Unstratified batches caused `Pig SLA-1*04:01` to decay `-10 to -12 pp` late (`99.6% → 86.1%`) and kept rare Class II DP/DQ alleles starved (`0.00–0.20`), confirming `#228` exogenous cyclic stratification.
- **On Hitlist `v14`, simpler `D3` binding (`tobit_beta_nll=0.50, direct_bilinear_rank=16`, NO `openness_gated_direct_bilinear`) strictly beats heavy `D2` binding (`Wave E` factorial proof):** In exact 1-factor swaps (`E6 vs E4`, `E2 vs E1`), `D3` simpler binding significantly improved `IC50 I` (`+6.9 pp [+1.2, +12.7]*` to `104.7%` pure record), `Exp HL (n=1,214)` (`+5.2 pp [+2.2, +8.1]*` to `87.8%`; `103.3%` on strictly OOS non-Rasmussen `n=354`), `1:999 I/II` (`107.5%/100.0%`), `1:99 II` (`92.3%`), and `Clean HL II (n=17)` (`+177.3 pp [+38.9, +282.5]*` on `E2 vs E1`; `2/2` `D3` arms strongly positive `+94.2%/+37.0%` vs `4/4` negative `D2` arms `-28.6%` to `-83.1%`), reaching `94.7%` All-14 (new pure record in `3k` steps).
- **Keep `recog_supply_anchor` ONLY — DROP `recog_peptide_tcr_surface` (`E3 vs E1` & `E4 vs E3`):** `E3` (supply anchor alone, zero extra TCR-core MLP) beat `E1` by `+5.0 pp [+2.7, +7.2]*` `CD8+` (`97.3%` all-time pure record, `pmhc_multimer=88.2%`, `activation=115.9%`) and `+10.0 pp [+6.1, +14.1]*` `CD4+` (`101.5%`), while running fastest (`3.72 h`, `$14.69`, `IM RMSE=0.0221`). Adding output-bounded `recog_peptide_tcr_surface` (`0.5*tanh` + L2, weight norm still `13.72`) in `E4` significantly regressed BOTH `CD8+` (`-1.7 pp [-2.9, -0.4]*`) and `CD4+` (`-5.1 pp [-8.3, -2.1]*`).
- **Keep `aff_fluor_open_bound = 0.50` on `v14` — NEVER over-clamp to `0.15` (`E3/E6 vs E1`):** With `+47.9k` new `NetMHCIIpan-4.3` BA rows sharpening Class II `Kd`, clamping Class II fluorescence offset to `0.15` pinned `fluor_offset_mean_log10` at `+0.395` (vs `+0.731` in `E1`) and forced residual fluorescence bias back into shared `log10_kd`, significantly taxing `IC50 II` (`E3 vs E1 = -5.4 pp [-8.3, -2.4]*`, `E6 vs E1 = -3.6 pp [-6.7, -0.5]*`, dragging `radioactivity n=1,129` from `75.4% → 69.1%` of SoTA).
- **Never trust tiny `n=74` `Half-Life (I)` alone for stability selection — evaluate on expanded `n=1,214` `Exp HL` (`+` strictly OOS `n=354` non-Rasmussen) & post-2016 OOS `Jappe 2020 Tm (n=400)`:** Tiny `n=74` `HL I` ranked `E2` dead last (`65.4%`) while `16×` larger `Exp HL` (`87.3%`, `101.6%` non-Rasmussen) and OOS `Jappe Tm` (`157.0%` of `NetMHCstabpan 1.0`, `#1` of all 6 arms) proved `E2` and `E6` (`87.8%` / `103.3%` non-Rasmussen) were `#1`/`#2` at Class I stability. Also remember `netMHCstabpan -p` requires single-length peptide files (`-l <L>`); mixing peptide lengths exits non-zero and silently drops predictions if unchecked.
- **Always apply `expand_stability_comparator_arms` BEFORE external `binding.parquet` concats in `enrich_binding_dataframe_v14`, and hard-exclude `PMID 22394599` ProImmune REVEAL association on-rate `t1/2_on` rows (`hitlist#1718`):** `148/178` (`83.1%`) of `v13` Class II `half_life` train and `11/28` (`39.3%`) of `v41` VAL were inverted-sign association on-rates (`t1/2_on`), and calling `expand_stability_comparator_arms` after concats missed `86/87` `+1.0 uM HLA-DM` arms.

## 2026-12-24

- **NEVER emit cell-free `absent_machinery` as `Component(state="lost")` in `Context.components` (`e767cdbd` metadata audit):** `PhysiologicalContextEncoder` maps every `Component(state="lost")` to a non-zero cellular perturbation vector `z_ctx`, creating a training-vs-WT-inference domain shift on purified cleavage/TAP/yeast/NK assays and contaminating real cellular CRISPR KO vectors (`shapiro_2025_hap1`). Keep cell-free pathway absence strictly in `Context.processing_pathways`, keep `active_machinery` as `Component(state="intact")` (exact `0.0`), and emit `Component(state="lost")` ONLY for explicit perturbation arms (`perturbation_mode in ("absent_vs_present", "knockout", "knockdown")`, e.g., Rappazzo `±HLA-DM`).
- **Always use gentle WSD (`lr=3.5e-4, wsd_decay_frac=0.35`) + Unified FAMO (no `split_affinity_by_class`) for `>=4,000`-step runs, and bound `recog_pep_proj` & `half_life_kinetic_residual` (`Wave D` forensics):** Both gentle-WSD arms (`D2`, `D5`) swept `#1`/`#2` on All-14 (`94.6%`, `94.0%`), whereas `lr=4.5e-4, decay=0.25` pushed to `4,000` steps destabilized late Class II `1:99` (`D1 vs C1 = -38.5 pp [-55.8, -21.2]*`, crashing `DPB1*11:01` `Phys 138.5% → Pres 0.0%`). `D5`'s `recog_supply_anchor` shrank the `CD8+ cytotoxicity` delivery cliff `34×` (`+1.62 → -0.048`, `cytotoxicity +16.5 pp`, `activation +10.7 pp`, `CD8+ +5.3 pp [+2.3, +8.4]*`), while unregularized `recog_pep_proj` (norm `15.46`) overfit `pmhc_multimer`'s `84%` positive skew (`0.471` vs `pres 0.613`) — bound/regularize `recog_pep_proj` (`tanh` scale `<=0.5` + L2). Similarly, `half_life_fluor` flipped negative on Class II (`n=28`) via a 168-row training peptide-length shortcut (`9`-mer Class I `167 min` vs `15–18`-mer Class II `603–6,000 min`) even while `-log10(Kd)` scored `+64–95%` SoTA — fix by combining `thermodynamic_half_life_anchor=True` + `topology_gated_stab_offset=True` + tight `half_life_kinetic_residual_bound=0.45`.
- **Never remove contextual MHC groove encoding (`use_lean_aligned_encoder=True`, `P4` vs `P3`):** Replacing the 4-layer contextual MHC groove encoder with `ProteinPoolCNN`-only summaries (`isolated single-residue IMGT AA embeddings`) significantly hurt `IC50 II` (`Δρ = -0.0306 [-0.0554, -0.0067]`, `p = 0.016`), crashed zero-shot avian Chicken Class II (`0.927 → 0.844`, `-8.3 pp`), dropped `CD8+ Multimer` `-11.9 pp` (`0.611 → 0.492`), and dropped `Half-Life (I)` `-10.6 pp`. Retain full contextual MHC groove encoding for zero-shot vertebrate generalization and conformational stability.
- **Gate binder register-entropy sharpening strictly to open grooves (`open_prob >= 0.5`, `P2` vs `P1`):** Applying pinned binder entropy to both classes jumped Class II `1:99` `+9.6 pp` (`75.0% → 84.6%`) and `VAL reg` to `87.7%`, but significantly taxed Class I `IC50` (`Δρ = -0.0465 [-0.0780, -0.0179]`, `p < 0.0005`) by penalizing 10–14-mer Class I bulge registers.
- **Always use plain-English, biologically explicit names for register free-energy aggregation and model options (never cryptic math flags like `boltzmann_detached_geom` or `boltzmann_em_energy`):** Explicitly name which stage of the biological chain an option lives in and which physical energy it aggregates: e.g., inside **Stage 1: Peptide–MHC Binding**, call the three register-to-affinity (`log10 Kd`) pooling modes `full_register_free_energy` (includes both pocket chemistry + groove steric strain), `occupancy_weighted_pocket_energy` (EM-style expected pocket chemistry energy only — steric strain selects the register occupancy `w_r` without leaking into `log10 Kd`), and the retired buggy `frozen_steric_free_energy` (detached steric strain inside `logsumexp`).
- **NEVER use `boltzmann_detached_geom` (`-(1/sg(β)) logsumexp(-sg(β)*(e_pocket - 0.25*sg(e_geom)))`) — stick to `boltzmann_em_energy` (`Σ sg(w_r) * e_pocket_r`) (`T1`–`T4` vs `P1`/`P3`/`R5` forensics):** Detaching `e_geom` inside `boltzmann_fe` removed all energy pressure keeping groove stiffness bounded, causing `HLA-A*02:01` `kappa_n` to diverge (`0.0` collapse in `T2` crashing `IC50 I` to `66.6%`, or `25×` runaway to `278–460` in `T1`/`T3`/`T4`) and `DRB1*01:01` `gamma_long` to explode `10×` (`20 → 162–229`). Feeding `-0.25 * sg(e_geom)` + `-(1/β)H(w)` straight into `log10_kd` doubled training `loss_affinity` (`2.04` vs `1.05` in `P1`), spiked `grad_binding = 11.77` at `lr = 2.3e-5`, and dropped `Half-Life (I)` `-64 pp` at Step `500` (`47.7%` vs `112.1%` in `P1`) and `-10 to -20 pp` overall across `T1`–`T3`. Use `boltzmann_em_energy` (`P1`/`P3`, where `kappa_n = 14–16` stays flat and `Half-Life (I) = 116–138%`) — and if Class I bulge stiffness needs preservation, anchor `gamma_long` weakly on Class I bulged binders or keep `e_geom` strictly inside the register softmax `w_r`, NEVER inside `log10_kd`.
- **Openness-gated direct pocket bilinear (`rank=32` + PFR energy) + Class II `IC50` gradient flow (`split_affinity_by_class` + `tobit_beta_nll=0.85` + `ArrowQuantAlleleDiff` + exogenous allele-block sampling) are huge pure-track breakthroughs (`T3`/`T4` paired bootstraps):** Even under the `boltzmann_detached_geom` handicap, `T4` autonomously discovered canonical Class II `P1/P4/P9` anchors (`db_energy_head_open_w = [-0.191, ..., -0.144, ..., -0.147]`) vs Class I `P2/P9` with zero class labels, hit all-time Track 2 records on `IC50 I` (`102.8%`), pure `IC50 II` (`76.2%` peak @2.5k, `0.821` RMSE @2k), same-peptide cross-allele `Δρ` (`0.4968`, beating teacher-distilled `R4` `0.4720`!), `T4 - T3` `ΔIC50_II = +0.1502 [+0.1049, +0.1942]` (`p < 0.0001`), `ΔPPV_II = +0.0750 [+0.0250, +0.1333]`, and `T3` set all-time records on `Half-Life (II, n=28)` (`+0.415`), `IM RMSE` (`0.0226`), and zero-shot Chicken Class II mass spec (`0.985` AUROC / `0.750` PPV).
- **Avoid `topology_split_presentation` (`pres_wt_delta_bound_open = 0.0`) or `topology_gated_stab_offset` when targeting zero-shot avian Class II & Class II `Half-Life (II)`:** `T3` (without those two flags) achieved `0.985` AUROC / `0.750` PPV on zero-shot Chicken Class II and `+0.415` (`r = 0.49`) on `Half-Life (II, n=28)`, while `T4` (which bundled both flags alongside `openness_gated_direct_bilinear`) dipped to `0.951` / `0.580` on Chicken and `-0.351` on `Half-Life (II)`. Next clean synthesis should keep **`boltzmann_em_energy` + `T3` grad-flow + `openness_gated_direct_bilinear` (`rank=32` + PFR)** WITHOUT `boltzmann_detached_geom` or `topology_gated_stab_offset`.

## 2026-12-23

- **Never write `for i in range(N): out[i] = x_i` on `requires_grad` tensors, and never replicate MHC groove `K`/`V` across sliding peptide candidates (`H100!` `torch.profiler` lesson):** Writing `p_bank[p_i, :L] = enc_states[pep]` across `9,247` polyallelic pairs + chunked slice assignments created **`9,841` chained `CopySlices` autograd nodes (`2.614 s` CUDA `Memcpy DtoD`, `76.5%` of GPU time!)**, while copying `g_grid` `(n_c=95,300, 87, 256)` into `xattn` caused **79.2 GB OOM** on H100! Replacing slice assignments with `torch.cat` / bucket-grouped `index_select` and grouping candidates by unique allele for shared-KV `F.scaled_dot_product_attention` + `bmm` cut `CopySlices` to `0`, dropped peak VRAM `>79.2 GB → 42.0 GB`, and sped up polyallelic forward+backward **`4.5×–5×` (`551 ms` fwd + `724 ms` bwd)**.
- **Never use obscure internal stage codes (`Q0`/`Q1`/`Q3`/`Q4`/`Q5`, `M6`, `HL74`, `c_delta_wt`) in user communication or public APIs:** Always use clear plain-English names — **binding** (instead of `Q0`), **processing** (instead of `Q1`), **presentation** (instead of `Q3`), **mass spec** (instead of `Q4`), **recognition** (instead of `Q5`), **Mean % SoTA (6)** (instead of `M6`), **Half-Life (I)** (instead of `HL74`), and **wild-type loading residual** (instead of `c_delta_wt`).
- **Keep external teacher distillation strictly on `BA + Core` (`teacher_el_weight=0.0`) so mammalian `EL` loading bias never leaks into zero-shot non-mammalian species (`R4_distill` forensics):** `R4_distill` (`NetMHCpan 4.2 + NetMHCIIpan 4.3` `BA + Core + EL` heads) surged to `96.7%` Mean % SoTA (`1:99 I/II = 98.5%/86.5%`, `IC50 II = 73.5%`, `VAL reg = 94.7%`), yet dropped on zero-shot avian Chicken Class II `BLB*02:01` (`0` training overlap rows: `0.786` binding physics → `0.665` presentation, `ppv 0.170` vs `R6`/`R7` `0.931–0.949 / ppv 0.555–0.570`) because distilling mammalian `EL` overfit `c_delta_wt` to human/mammalian elution quirks. Distilling `BA + Core` strictly into `Q0` (`teacher_el_weight=0.0`) alongside wet-lab `R5` (`R1+R2`) + `binding_groove` (87aa) preserves both `96.7%+` binding/register power and `0.93–0.95` zero-shot cross-species generalization.
- **Unsupervised sliding 9-mer register heads suffer a ±1 frame-gauge symmetry ambiguity unless anchored (`R0`–`R3` forensics):** Without frame-pinning, `R0` drifted `92/151` PDB complexes into the `+1` shifted frame (`VAL agree=16.4%`, `±1=90.6%`), `R1` split 75/60 between `0` and `+1`, and unpinned binder-entropy sharpening (`R3`) locked in the wrong `+1` frame (`H/Hmax=0.173`, `VAL agree=12.7%`). Pinning the crystallographic frame with pure wet-lab Hitlist `v13` monoallelic Class II nested-set shifted-register KL (`68,714` sister pairs across `100` alleles) + exact PDB crystal candidate CE (`R2_nested_reg_kl`) locked **`150/151 (99.3%)`** into `0`-shift (`+5rand_N=98.7%`, `+5rand_C=98.0%`, `DRB3/4/5=87.5%`) and immediately jumped `1:99 II` **`+26.9 pp` at Step 500** and **`+11.5 pp` at Step 1,500 (`84.6%` — all-time V9 record)** with zero Class I `IC50` tax (`97.8%`). Always pin the `0`-shift frame BEFORE applying register entropy sharpening.
- **Pre-bake `mhcseqs data install catalog` in fresh Modal container images:** Fresh `pip install mhcseqs>=2.63.0` containers lack the 63 MB `mhc-full-seqs.csv` database until `mhcseqs data install catalog` runs, causing `resolve_part_b_inputs` to fail on missing `HLA-A*02:01` stalk1. Adding `.run_commands("mhcseqs data install catalog")` caches it permanently in `6.9s`.
- **Use primitive CLI types (`float = -1.0`, never `float | None`) on Modal `@local_entrypoint` functions**, and read Hitlist `v13` Parquet `presto.mhc_catalog` from `pf.metadata.metadata` (`{"mhc": [...]}`), not `pf.schema_arrow.metadata`.

## 2026-12-22

- **Never tightly cap `readout(z_bind)` in `coupled_boltzmann_kd` (`boltzmann_kd_residual_bound=0.75` `F7m` lesson):** `F7m_boltzmann_diverse_muon` boosted `1:999 II` `+10.3 pp` (`62.1% -> 72.4%`), `HL74` to an all-time record `128.7%`, and Chicken `BLB` to `0.8215`, but clamping the `readout(z_bind)` residual to `±0.75 log10(nM)` starved Class I quantitative affinity (`pure_q0 = 82.3%`, `prim = 91.2%` vs `F6 99.3%`, with `aff_assay_offset` compensating `+8.9 pp`). Use `boltzmann_kd_residual_bound=0.0` (or `>=2.0`, additive `readout_mu + boltzmann_fe`) to preserve full first-order EM register gradients without capping `readout(z_bind)` dynamic range.
- **Never stratify inside conditional target/feature distributions (`is_exact`, `is_pos`, `lbin`) when doing diversity sampling (`F4`/`F6` forensics):** Stratifying `aff_quant` by `(mhc_key, endpoint, detector, is_exact)` broke each allele's empirical exact-vs-censored (`>50,000 nM`) binder ratio, injecting a **`+0.71` to `+0.95 log10(nM)`** positive bias on Class II IC50 and cratering `fluor_rho` (`0.84 -> 0.40`); stratifying `elut_i` by `(mhc_key, lbin)` at `p=0.5` distorted Class I 9-mer vs 8/10/11+mer length prevalence (`-6.6 to -8.0 pp` on `1:99` / `1:999` Class I vs `F5`). Stratify ONLY over exogenous conditioning groups (`mhc_key` / allele / species, gentle `p=0.70–0.75`) so rare alleles and non-human species get boosted without distorting conditional `P(y | mhc)` or `P(len | mhc)`.
- **PyTorch 2.9 CUDA OOMs raise `torch.AcceleratorError` (a `RuntimeError`, not `torch.OutOfMemoryError`), and `evaluate_v6_suites` must clear CUDA cache first:** Always guard AIMD OOM recovery against `RuntimeError` containing `"out of memory"`, call `opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()` before validation, and run `evaluate_v6_suites` under `@torch.inference_mode()` with `chunk_size=128`.
- **Never bundle multiple untested changes into one ablation arm (`V9_C` lesson):** Combining `direct_pocket_bilinear=True` + `boost_cls2_ba=True` + `quant_pairwise_weight=0.45` in one arm masked attribution (`direct_pocket_bilinear` drove `+10.3 pp` `IC50 II` while `boost_cls2_ba` stole elution rows and dragged `HL74`/`1:99 II`). Strictly vary 1 factor per arm against a frozen anchor, screen cheaply at Tier 1 (`M` scale, `1,250–1,500` steps), and reserve Tier 2 (`L18M+`, `5,000` steps) for proven single-factor winners.
- **Always wire `--auto-resume` on GCP Spot sweeps & profile post-curriculum bottlenecks:** 3 of 4 Spot A100 VMs (`V9_A`, `V9_B`, `V9_D`) were preempted mid-run without automatic restart, fragmenting the comparison; and Step 800+ `select_hard_decoys` doubled step time (`8.5s → 20s/step`) by running 16,384 decoys through the full Q4 MS Transformer + primary readouts in tiny chunks until fixed with `surface_only=True` + `torch.inference_mode()` (`93c0387e`).
- **Serialize exact aligned groove slot tuples (`groove_grid_slots`) into checkpoints:** Never rely solely on mutable upstream `mhcseqs` tier names (`groove_core`/`groove_surface`) at load time — `mhcseqs` expanded tiers cleanly from `2.58` (46/97/193) → `2.61` (46/61/85/98/197) → `2.62/2.63` (46/72/87/100/201). Freezing `groove_grid_slots` inside `PrestoV8Config` preserves permanent shape compatibility while inheriting improved Gotoh alignments.

## 2026-12-20

- **Never conflate IMGT G-DOMAIN slot numbers (`HALF2:57`, `HALF2:82`) with mature Class II `DRB1` residue numbers (`β57`, `β82`):** `mhcseqs` aligns `G-BETA` starting at `DRB1` mature position `5 = IMGT 1` and skips gaps `40–41`, so mature `DRB1 β57` = `IMGT HALF2:55` (already in `NetMHCIIpan-34` and `mhcseqs_union46`) and mature `DRB1 β82` = `IMGT HALF2:77` (already in `mhcseqs_union46`), while `IMGT HALF2:33/34/56/57/82` are actually mature `DRB1 β37/β38/β58/β59/β87`. Always verify mature-to-IMGT mapping directly against `mhcseqs.imgt._domain_reference_spec(...)` before making residue-level structural claims.

## 2026-12-19

- The user clarified that Hitlist training data are curated from public sources. Check the actual fitted source IDs against Hitlist's study and asset registry before describing their origin. Keep the status of the source studies separate from the destination, files, and fields proposed for transfer. A local checkout alone tells us nothing about publication status.

## 2026-12-18

### Repository scope

- This session owns Presto. Check issue numbers against `pirl-unc/presto` before acting. If quoted text belongs to another project, flag the mismatch and stay in Presto unless the user explicitly switches the assignment. Keep branch changes, installs and publishing scoped to the assigned repository.

### Lessons from the experiment archive

[Full retrospective with dated evidence](../experiments/lessons.md) · [Open issues on December 18](presto-open-issues-2026-12-18.md)

- **Keep the reference version with every percentage.** The [December 18 table](../experiments/2026-12-18_0710_codex_presto-recovery-controls/README.md) supersedes the December 12 denominators below for current comparisons. Use NetMHCpan 4.2 BA for Class I binding and NetMHCstabpan for stability. CD4 has no matched comparator in the archive. A change in reference alone can move a reported result above or below 100%.
- **Name the comparison before naming a winner.** EXP-21's March result depended on assay information at prediction time. In November a pooled improvement coincided with a worse equal-study estimate. Record the information available at inference, split unit, aggregation and baseline for each claim.
- **Preserve the measurement.** Endpoint, direct or approximate provenance, units, inequality and method travel with the value. For #205, verify equivalent units in each report as well as in the loss. With a positive cutoff of ≤500, a lower bound of ≥500 is ambiguous. A lower bound of >500 is decisive.
- **Check support per result.** October's two 7,200/900/900 splits had zero versus 71 direct Kd validation observations. A populated output, an available field and a measured result are three different claims. Show the counts behind each score, including unknowns and fallbacks.
- **Keep inference distinct from observation.** Preserve the distinction between surface display, MS identification and signal intensity, and between recognition and measured response. Sampled backgrounds have unknown experimental status. An auxiliary prediction, surrogate or alias does not become an independent measurement.
- **Separate score movement from model changes.** Tie handling alone changed 738 of 1,123 comparable average precision values in September. December's input-resolution check reproduced historical scores with unchanged weights. Check the evaluator, resolved inputs, cohort and code revision before attributing changes to model design.
- **State the limits of the evidence.** Record single checkpoints, ensemble averages and externally assisted analyses separately. Show task-level metrics and paired uncertainty. Keep failed, incomplete and development-only runs visible. A successful software check cannot establish biological accuracy.

### Model and interface scope

- [The next standalone Presto proposal](../experiments/agents/codex/plans/2026-12-18_presto-v9.md) distinguishes a single model's results from historical per-task maxima. Check the provenance of each row. The archived `B124` entry averages three checkpoints even though it appears in the checkpoint section.

- When the user asks for a new Presto model, the deliverable is a standalone trainable model with its own parameters. The user ruled out combining cached predictions. Describe interface work and archive comparisons separately, and state any limits on model work before starting a substitute task.

- Keep the reported endpoint, experimental method and model readout distinct in documentation. An endpoint label such as `kd` does not establish a direct measurement. Check the assay descriptors and fallback rules before assigning a protocol.

- **Start a hybrid design review with the prediction targets and their input dependencies.** Separate biological context, protocol settings, output selection and supervision for each result. Archive parity checks the adapter. It cannot validate the design of a trainable model.

## 2026-12-16

- **Never pretrain the shared `SequenceEncoder` on coarse `mhc_class`/`mhc_species` classification before `Q0` binding/stability:** Controlled Exp 1 (`bench_v85d_progressive_curriculum.py`) proved that even at matched Q0 steps (`60` Q0 steps), `20` steps of coarse `mhc_class`+`mhc_species` pretraining collapsed intra-class Class II polymorphism (`IC50 II`: `0.1199 -> 0.0284`, `HL74`: `0.3067 -> 0.1365`) because coarse class/species heads incentivize clustering all human DR/DQ/DP alleles onto the same vector. Keep `stage1b_mhc_weight = 0.0` by default; any standalone MHC pretraining must be polymorphism-preserving (residue-level MLM).
- **Never recreate `AdamW` mid-run for stage-specific LR dampening, and never drop Colab T4 to fp32:** Tag parameter groups (`"group_tag": "q14_anchor"`) upfront in `build_v8_param_groups()` to scale LRs in-place without resetting Adam moments, and enable `fp16 + GradScaler` (`heteroscedastic_tobit_loss` cast internally to fp32) on non-`bf16` CUDA GPUs like Colab T4 so Turing Tensor Cores (`65` vs `8` TFLOPS) stay active.
- **Never call `read_observations_parquet(huge_parquet)[:N]` in quick diagnostics:** Inflating 1.2M+ rows into Python objects before slicing stalls for minutes and spikes laptop swap — stream `pq.ParquetFile(...).read_row_group(0)` instead.

## 2026-12-14

- **Strictly separate biological inputs from assay/protocol output types — NEVER feed experimental/assay metadata into biological latents as inputs:** Only true biological/cellular state (`components`/`component_activity`, `cytokines`/`dose`/`duration`, `cell_type`, `source_expression`, `source_localization`, plus molecular sequences `peptide`/`flanks`/`MHC`/`receptor`) enters the biological causal DAG (`z_ctx` / `z_proc`). Experimental & protocol covariates (`preparation` pH/temp/time, `acquisition`/`observation` MS metadata, `assay_method`, `ms_assay`, `tcell_track`, `culture_protocol`, `apc_context`, `in_vivo_exposure`) must ONLY define **distinct terminal output types** (`e_output_type`) added at the readout `AssayReadout(z_latent, e_output_type) -> (μ, log σ²)`, so minimal biological inputs simultaneously predict every distinct assay output type at inference time with zero assay-input shortcutting. `ordinal_values` is strictly an output head, never an input.
- **Never replace biological entities with arbitrary string hashing — use biologically/physiologically grounded representations:** Every macromolecule (MHC, peptide, flank, TCR/NK/CD8/CD4 receptor, perturbed APM gene, protease, cytokine) has a real amino-acid sequence that transfers across paralogs (`TAP1/2`, `ERAP1/2`, `CTSS/L/B`, `PSMB8/9/10`) and species orthologs through the shared sequence encoder; pharmacological inhibitors ground in their target protein sequence(s) + dose; cell types live in the same physiological expression/state space; and assay output types factor cleanly along explicit physical measurement axes (never opaque hashes).
- **Never blindly mean-center studies — match supervision strictly to whether the measurement unit is physically calibrated vs. arbitrary:** Physically calibrated measurements (`nM` IC50/Kd, clean `min` half-life, `°C` Tm, `copies/cell`, spike-in calibrated KO `log2_fc` like `B2M` KO) MUST preserve absolute physical units (mean-centering would erase selection bias in all-binder cohorts and global KO collapses). Only use plex-centering when the lab's normalization itself forced total ion current constant (`lfq_relative`/`mapp_proteasome_relative`), and for arbitrary-unit assays (`read_count`, `selection_round`, `peak_area`, unit-suspect `1014192`), combine **observed-vs-background / `below_lod`** (preserves binder enrichment) with **within-study ranking/correlation** (never inventing fake physical units).

## 2026-12-12

- **Ground biological parameterization in real Hitlist experimental data (KOs, species, cell types, assays) — never rely on unverified heuristic priors like `HumanThymicIndex` as default:** Keep `use_thymic_tolerance=False` by default (strictly opt-in ablation only). Focus on real Hitlist datasets (Shapiro 2025 CRISPR KOs, Olsson 2022 DM/DO, ERAP/TAPBPR/MAPP/Stopfer, multi-species elution/binding, diverse cell types), biologically valid one-way causal negatives (`CausalCrossEndpointNegativeGenerator`), pocket-scrambled / cross-allele binding contrasts (`AlleleSwapPool`), and clean gradient flow across all 6 sub-modules.
- **Always report `% of Best External SoTA` alongside raw held-out validation metrics** using the canonical `experiment_log.md` denominators (`1:99 I = 0.5162`, `1:999 I = 0.2321`, `1:99 II = 0.4333`, `1:999 II = 0.2417`, `IC50 I = 0.7794`, `IC50 II = 0.7705*`, `HL74 = 0.3423`, `CD8+ = 0.6508`).
- **Never gate a linear concatenation `Linear([apc_vec, pep_pooled])` with a discontinuous `(apc_vec != 0)` indicator:** That creates a large step-function jump from `W_pep @ pep_pooled` whenever any perturbation or cell type turns non-zero (inverting KO counterfactual signs). Always use smooth zero-at-WT bilinear modulation (`W_direct(apc) + einsum(U(apc), tanh(V(pep)))`).

## 2026-12-08

- **Never stack heavy local Python builds and multi-worker `pytest-xdist` suites on this 32 GB Mac:** `hitlist`'s local bundle rebuild (`35.75 GB` peak footprint) + concurrent `vaxrank` (`-n auto` = 10 workers), `varcode` (`-n 4`, up to `3.9 GB` RSS/worker), `topiary`, `oncoref`, and `presto` drove `29.7 GB` swap and DoS'd the machine. On this laptop, treat `PER_WORKER_GB` as `>= 3.0 GB` (not `1.5 GB`), cap xdist workers conservatively (`-n 2` to `-n 4`, never `-n auto`), never launch a second overlapping `pytest` while one is already running in the background, and check `vm_stat` / `sysctl vm.swapusage` before running heavy local data builds.
- **Never pass `excluded_ms_and_protected_il_keys.txt.gz` as a positive-training filter:** that file contains the union of ALL 1.98M training MS peptides + protected VAL/TEST peptides (meant for negative decoy exclusion only). Positive-observation builders (like `data/quantitative_processing_ingestion.py`) must screen against `ClassSeparatedProtectedIndex` via `corpus_builder._load_protected()` (VAL panels + sealed TEST `split_manifest.json`, `test_accessed=False`).
- **Never hardcode a single GPU batch size across 22 GB L4 / 40 GB A100 / 80 GB H100 without VRAM-aware microbatching + OOM auto-backoff:** `1:12` OTF decoys use `~0.35 GB` peak VRAM per base batch item (`bs=192 -> 65–67.5 GB` on H100, `bs=128 -> ~44.8 GB > 39.49 GB` on Colab A100-40GB, `bs=128 -> OOM` on L4-22GB). The trainer/orchestrator must size microbatches automatically from observed `torch.cuda.get_device_properties(0).total_memory` (preserving effective `batch_size` via gradient accumulation) and catch `torch.OutOfMemoryError` to halve microbatch size and retry cleanly instead of wasting 20 minutes of corpus loading.
- **Verify `resume.pt` payload schema against `save_resume()`, never overwrite remote `resume.pt` at step 0, and always lint `experiments/` scripts explicitly:** `save_resume()` nests state under `payload["metadata"]["resume"]["state"]` (not top-level `payload["state"]`), and `fit_index(..., resume=True)` checks SHA-256 of `initial.pt`, `admission.json`, and `resolved-config.json`. Reading top-level `payload.get("state")` silently returned `steps=0` and allowed step-0 `snapshot()` to overwrite a step-500 `resume.pt` on Modal Volume. Also, `ruff.toml` excludes `experiments/`, so always run `ruff check --isolated --select F,E9 <script>` before any remote launch.
- **Guard microbatch gradient accumulation against PyTorch `AccumulateGrad` view-aliasing on summed 1-element scalar parameters:** When summed `shape=(1,)` parameters (e.g. `tcell_staged_head.global_bias`, `class_biases.I`, `track_biases.*` via `.squeeze(0)`) first receive gradients on chunk 0 (`p.grad is None`), PyTorch's `AddBackward0 -> SqueezeBackward1` assigns views of the *exact same* underlying storage to all of them; subsequent microbatch `.backward()` calls then perform in-place `add_()` onto the shared storage, corrupting untouched peer parameters. Always deduplicate colliding `p.grad.untyped_storage().data_ptr()` after each microbatch `.backward()`, and test mixed Class I + Class II `tcell_response` microbatch gradient + post-`AdamW` parity across every parameter.

## 2026-12-07

- **Prefer Google Colab (`runplz colab`) when possible** for GPU validation ablations and training runs (`ColabConfig(auth="oauth2", on_finish="stop")`, staging parquets/checkpoints from `presto-checkpoints` Modal Volume via `MODAL_TOKEN_*`), reserving Modal `H100!` for runs that specifically require 80GB H100 VRAM/speed or multi-arm parallelism.
- **Wrap every gradient-producing auxiliary forward pass in `with feature_inputs(model):`** (`training/modular.py`) — omitting it on `biological_prior_anchor_loss` caused `trained_features - exposed_features != empty` and broke `load_checkpoint()` right after step 3,500 finished. Always include a `save_checkpoint` → `load_checkpoint` round-trip in unit tests for any new auxiliary loss!
- **Always audit raw `measurement_units` before assuming physical units:** 100% of `on rate` (`kon`) rows in Hitlist `2.81.0` `binding.parquet` are in `nM^-1 s^-1`, not `1/(M*s)` — silently omitting `× 1e9` creates a 9-order-of-magnitude bug when coupling $K_d = k_{\text{off}}/k_{\text{on}}$.

## 2026-12-05

- Do not spin or celebrate cherry-picked per-allele wins ("beat NetMHCpan on X of Y alleles") when macro performance trails SoTA — lead honestly with the overall macro gap and use per-allele breakdowns strictly to diagnose why training underperformed.
- Always distinguish **exact-only** quantitative regression (`qualifier == "="`) from **censored-included** metrics: never headline clipped-tie Spearman ρ over inequalities (`ic50_incl_censored_clsI` mixes 169 exact rows with 175 `>=100,000 nM` rows clipped to `50,000 nM`, inflating ρ via a 51% tie plateau). Lead with exact-only Spearman ρ and evaluate censored rows via `<=500 nM` AUROC/AUPRC or concordance.
- `data/corpus_builder.py` only called `reported_measurement()` and never wired `data/measurement_curation.py`'s `screen_censoring()` / `curated_measurement()` — leaving thousands of per-source exact-`=` ceiling/floor heaps (e.g. `50k`/`70k`/`77.7k–78.1k`/`1.0`/`0.1 nM`) mislabeled as exact values instead of inferred bounds. Always run study-scoped censoring inference when building binding corpora.

## 2026-12-04

- Never keep Modal training checkpoints solely in ephemeral `/tmp` until `fit_index()` returns: pass `on_checkpoint` to `fit_index()` so every `snapshot()` (`checkpoint_every_steps`) AND final `last.pt` / `selected.pt` (right before post-train evaluation) are immediately copied and `vol.commit()`ted to the persistent Modal Volume.
- Always test `evaluate()` (not just `train_step()`) under `default_model_config()` (`tcell_ordinal_loss_weight=0.0`) on rows with `tcell_intensity is not None` — `evaluate()` runs for the first time at the end of `fit_index()` and a mismatch between `include_ordinal` and `parts["conditional_ordinal"]` only fires after training finishes.
- Always default corpus builders to `hitlist.bundle_path()` (`current`) instead of hardcoding a dated bundle path — a newer bundle built the same day can reclassify hundreds of thousands of rows and add new assay metadata columns.

## 2026-12-02

- Keep benchmark reporting minimal and matched to the exact standard requested: for MHCflurry-comparable MS elution evaluation, report **`PPV` (`PPV@N_pos`, mean across alleles)** at **`1:99`** (and **`1:999`** when showing stringent prevalence) rather than dumping 7 overlapping PPV/AUC/recall columns in one table.
- Match decoy types to the biological mechanism being tested: evaluate **presentation / binding** against random human proteome decoys (`1:99`, `1:999`), and evaluate **processing alone** ONLY against affinity-matched (`rank-matched`) or same-protein matched decoys (never raw 1:999 proteome decoys where ~99% of decoys are non-binders).
- Always name the MS-observed elution readout **`MS_Obs`** (never bare `Obs`) and distinguish it clearly from **`Pres`** (`elution_presentation`, biological surface presentation without MS detectability bias; `MS_Obs = Pres + ms_response`).

## 2026-11-30

- Keep MHC class and recorded effector coreceptor distinct in assay records. Test learned class-by-coreceptor effects against measured discordant assays before enabling synthetic labels. Report the number of real assays and their selection context.
- Derive identity embargo inputs from every population the evaluator actually opens. Verify the source digests and keep linked training pairs together when excluding a protected peptide.

- Always refer to Class I T-cell immunogenicity as **`CD8+ T-cell`** (never `T-Cell I`) and Class II T-cell immunogenicity as **`CD4+ T-cell`** (never `T-Cell II`) in all responses, experiment READMEs, logs, plots, and reports.

## 2026-11-16

- User explicitly asks for upstream curation issues followed by completed Presto
  work: file actionable source-backed requests, then implement and validate the
  central mechanism with available data. Do not stop at issue filing or wait
  for upstream source expansion when independent integration can proceed.

- Before designing an expanded processing representation, inventory actual
  Hitlist sample records and their matched controls for every proposed gene,
  chemical and cytokine. A vocabulary entry or generic biological prior is not
  data support. Tie the implementation scope and validation matrix to that
  inventory; user explicitly rejected abstract feature expansion.

- When the user accepts NetMHCpan BA as the working affinity estimate, use that
  assumption for matched-decoy development. Retain its provenance and scope, but
  do not keep making independent affinity truth a prerequisite for the requested
  antigen-processing work.
- Treat APC cell type, expression, exposures, and concurrent gene interventions
  as inputs to one processing-state model with class-appropriate effects. Inspect
  existing branches and experiments before duplicating an already implemented
  state representation, and require held-out prediction gains rather than only
  hard-coded biological sign checks.

## 2026-09-07

- Freeze source and test files during a full regression run. Tests using
  inspect.getsource resolve live file lines against already-imported code
  offsets; edits or formatting mid-run can make them inspect a different
  function. Finish edits first, then run the final suite on an immutable commit.

## 2026-09-06

- Sequence-only encoding is not context-free biological prediction. Keep
  metadata out of residue encodings while allowing explicitly scoped cellular
  and repertoire context into downstream biological components.
- Never conflate APC MHC with the organism/selection-system MHC conditioning
  the T-cell repertoire. Likewise keep APC species, MHC molecular species,
  individual TCR species, repertoire-system species and antigen species
  independent; missing fields do not authorize copying another role's value.
- The user's repertoire-context requirement supersedes the previous proposed
  peptide-plus-foreignness-only recognition restriction. Historical lessons
  using that restriction as an example must not override the clarified design.
- APC processing knockouts/interference and APC cytokines are permitted
  biological inputs. Scope them by affected component/cell, retain concurrent
  interventions, and distinguish unknown status from an explicit control.
  Do not classify a field as forbidden solely because its source column says
  stimulation, culture, or assay context.

## 2026-09-03

- Never catch a broad runtime exception in a test and translate it to
  `pytest.skip`: that turns broken APIs, stale caches, schema drift, and import
  shadowing into apparent environmental absence. Skip only a specifically
  identified missing optional prerequisite; once it imports, let the original
  failure fail loudly, and keep an AST meta-test preventing the broad pattern
  from returning.
- Put pytest options in the configuration file pytest actually loads. This repo
  has `pytest.ini`, so a `[tool.pytest.ini_options]` block in `pyproject.toml` is
  ignored; assert the effective option through `pytestconfig` rather than
  merely checking configuration text.
- When a focused fix needs its own PR while the main worktree is dirty, create a
  clean worktree and branch directly from freshly fetched `origin/main`. Do not
  mix, stash, or otherwise disturb the existing changes.

## 2026-09-02

- Keep three versions separate for editable dependencies: the live source/runtime
  version (`package.__version__`), the install-time `.dist-info` version reported by
  `pip` / `importlib.metadata`, and the version that produced a cached artifact. Do
  not assign the current runtime version to an older artifact unless its provenance
  metadata stamps that version; otherwise label the producer version as inferred and
  state the evidence.

## 2026-08-26

- State an ablation as a factorial, not "with vs without". Adding a corpus usually adds
  data, a loss, and a new supervision channel at once; a single contrast cannot
  attribute the result to any of them. Name the arms and say what each isolates, and
  include a shuffled-label arm so "extra gradient signal" is ruled out separately from
  the mechanism.
- Pair every outcome metric with a mechanism check. "Does elution AUPRC improve" and
  "did the detectability latent actually become identifiable" are different questions,
  and the second one is measurable directly.
- New supervision belongs in the canonical trainer, not a fourth script. If the
  canonical path cannot yet measure the thing being added, that measurement gap is part
  of the work — surface it in the plan rather than quietly adding another trainer.
- When an identification argument rests on comparisons (same protein, different enzyme;
  same enzyme, observed vs not), the batch sampler has to guarantee those comparisons
  co-occur. Random sampling confounds them with whatever varies across groups.
- Check what a library already provides before writing the spec for it. Two upstream
  asks in this session were already implemented; one was filed as an issue before
  checking and had to be publicly corrected. Read the actual output columns first.
- A held-out prediction dump must apply the same target transform the loss applies.
  Dumping raw targets (nM) against transformed predictions compares two different
  spaces, which makes RMSE, MAE and Pearson meaningless and the CSV impossible to read.
  Worth fixing on its own merits — but note the follow-on lesson below.
- When the same failure shape appears a third time, stop patching instances and fix the
  class. Four tests here flaked for one reason — numeric assertions over unseeded
  randomness — and under xdist each run blamed a different test, which read as an
  infrastructure problem. One autouse `torch.manual_seed` fixture in `conftest.py`
  removed all of them. Note what it does not do: seeding makes a weak assertion
  reproducible, not correct.
- Check whether a proposed explanation is even capable of producing the symptom before
  acting on it. I hypothesised that the mismatched target space explained an observed
  negative binding Spearman and fixed it expecting the sign to flip. Spearman is
  invariant to monotone transforms, so it could never have been the cause; the value
  moved -0.0606 -> -0.0765 and stayed negative. The correct reading was the boring one
  all along: one epoch of a 32-dim model over 136 measurements.
- `float("nan")` does not raise, so `try: float(x) except` is not a null check. Test
  `value != value` explicitly, or NaN targets enter training and poison a loss silently.
- Verify a claimed input is actually populated end to end before trusting any result
  that depends on it. Presto declared `nflank`/`cflank` inputs for months while the
  canonical data path supplied neither, and every recorded baseline listed them.
- Never launch Presto with `~/code` on `sys.path` (either as cwd or via `PYTHONPATH`).
  That directory contains a `mhcseqs/` repo folder with no `__init__.py`, which Python
  treats as an empty namespace package and which shadows the real installed `mhcseqs`.
  The failure is silent and looks like a data problem: `mhcseqs.__file__` becomes `None`,
  every allele fails to resolve, and the trainer reports
  `MHC sequence coverage: resolved=0/11622` then drops 100% of MHC rows in
  resolved-only mode. Both packages are installed editable, so run from any neutral
  directory with no `PYTHONPATH` and both import correctly.
- When a test fails, first ask whether the test or the code is wrong. Two failures here
  were incorrect assertions about the design (a sanctioned context channel, and a
  context term that legitimately shifts) — asserting the wrong invariant would have
  masked the real contract.

## 2026-02-24

- When the user resolves design conflicts with explicit canonical decisions, convert those decisions into one single canonical spec before making code edits.
- Do not keep parallel contradictory wording ("implemented" vs "future/TODO") across docs; enforce one status statement across architecture, training, and index docs.
- For missingness, avoid conflating unknown content with missing modality. Keep dedicated tokens/flags for missing values and separate unknown-token handling.
- Never silently tokenize unresolved structured identifiers (like allele names) as sequence content; fail fast with an actionable resolution path.
- For training data, unresolved MHC alleles must be treated as data-quality errors (with explicit reports/allowlists), not silently fed as token strings.
- Even in non-strict/debug inference modes, unresolved identifiers should degrade to empty/missing sequence signals, not raw identifier tokenization.
- If the user asks for strict sequence semantics, tokenizer defaults must fail fast on unfamiliar characters; compatibility `<UNK>` behavior should be opt-in only.
- Avoid hard clipping before smooth calibration layers in probabilistic heads; this can collapse distinct weak-signal cases into identical outputs and hide model behavior.
- When the user asks for internal probabilistic handling, keep the external interface simple unless they explicitly request user-facing probability controls.
- If class uncertainty is already modeled by inferred `pI/pII` downstream, avoid duplicating class as an early token-level embedding path; it adds coupling and can mask where class signal is entering.
- Respect user vocabulary preferences as canonical naming conventions: if the user defines a term (for example `10x`), normalize user-facing args/help/log IDs/tests to that term and avoid legacy synonyms (`tenx`) in outputs.
- For Python-only identifiers where `10x_*` is awkward, prefer explicit prefixes like `sc10x_*` instead of flipped forms like `x10_*`; the latter is ambiguous and easy to misread.
- Prefer positive boolean controls in public APIs (`synthetic_negatives`) and keep any legacy negative-form flags/kwargs hidden or compatibility-only.
- For synthetic-negative modes, encode perturbation target and method directly in names (`peptide_scramble`, `mhc_random`) and document `random` (de novo generation) vs `scramble` (permutation) explicitly.
- When canonical naming is decided, remove legacy aliases and bridges promptly; update all callers/tests/configs in one pass instead of leaving compatibility code behind.
- When a training-control matrix (like synthetic negatives) matters for interpretation, keep a compact table in `README.md` with defaults and mode semantics so users can verify enablement without digging through code.
- When users are confused by many coupled controls, collapse user-facing knobs to a minimal set and derive deterministic downstream behavior internally; keep biologically independent controls (like processing negatives) explicit.
- When discussing `--max-*` training caps, always pair the explanation with concrete corpus-size numbers and explicitly state that GPU memory scales with batch tensors, not total dataset rows.
- Do not disable probe tracking (for example `--no-track-probe-affinity`) unless the user explicitly asks for it; defaults should preserve requested control monitoring like `SLLQHLIGL` checkpoints over epochs.
- When the user asks for fallback biological data sourcing (e.g., allele/gene lists + UniProt scraping), make provenance first-class: include source URL, query string, accession, and derivation rule per sequence so mis-mapped proteins can be audited later.

## 2026-03-02

- When filtering MHC sequences for augmentation/training, check ALL non-canonical characters (not just `X`). The MHC index may contain `?`, `*`, or other non-AA characters in sequences. Always validate against the full `MHC_SEQUENCE_ALLOWED_AA` set, not a hardcoded subset.
- Every code path that produces sequences for the tokenizer must go through the same quality filter. The MHC augmentation path (`_generate_mhc_only_samples`) initially bypassed the training data quality check and allowed `?`-containing sequences to crash the tokenizer at batch 1054.

## 2026-03-04

- If the user specifies an information-flow constraint (for example "recognition depends on foreignness + peptide only"), enforce it end-to-end: latent DAG dependencies, extra-token routing, and any shared-state injections (core-relative encodings, global conditioning) must all obey the same boundary.
- When exposing side-information overrides, treat them as explicit latent-variable fixes (override hooks) rather than silent feature leaks into unrelated pathways.
- When the user asks for explicit architectural semantics (for example whether `cd8/cd4` branches are distinct), answer with concrete code-path evidence and then codify any requested behavior in tests so the contract stays explicit.

## 2026-03-05

- When vocabulary changes remove token classes (for example B/Z/O/U), update every input-validation path in the same patch (predictor heuristics, CLI validators, loader filters), not just tokenizer vocab.
- If design docs describe conceptual boundary tokens but runtime actually uses segment IDs only, align documentation to execution semantics immediately and add tests around the semantic behavior (segment routing/isolation) rather than token names.
- For full-data merge/unification steps, treat performance instrumentation as a first-class requirement: add per-stage timing stats + tqdm progress in the same patch as algorithmic optimizations so bottlenecks are obvious without ad-hoc profiling.
- For heavyweight merge outputs, default to minimal required artifacts and make duplicated convenience exports opt-in; avoid writing multi-GB duplicate files unless explicitly requested.
- When a field is named `*_allele_set`, enforce allele-like token constraints at ingestion (exclude class labels/serotypes/mutants) and codify with tests; never allow semantic drift into mixed free-text labels.
- Do not infer cell-level allele sets from global cell-type unions across papers (e.g., all `B cell` rows). Use experiment-specific keys (at least PMID + cell context) and drop rows lacking verifiable allele evidence when strict semantics are requested.
- For long-running merge debugging, avoid output modes that hide stage progress (`--quiet`) or flood logs (raw tqdm redraws). Prefer visible stage timings and disable tqdm redraw overhead (`TQDM_DISABLE=1`) when capturing logs.

## 2026-03-06

- When training looks flat and the user suspects sampler imbalance, inspect actual per-batch task composition and support weights directly before blaming architecture. Global corpus counts are not enough.
- When adding biologic sequence validation, match the threshold to the project's accepted representation first. If groove-only MHC fragments are allowed, do not hard-code a full-chain length floor.
- Before choosing a biologic length cutoff, inspect the empirical length distribution. Use the lowest threshold that removes obvious garbage without throwing away acceptable partial domains.
- When the user asks to remove a modality's sequences, do not assume they want to remove all supervision derived from that modality. Distinguish "remove as model input" from "keep as pMHC-level output/label" and plan the data/model boundary explicitly.
- Keep three concepts distinct in this codebase: repertoire-level `recognition` latent, downstream `immunogenicity`, and TCR-database evidence / TCR-specific matching. Do not collapse them into one "recognition" concept in plans or APIs.
- When a new upstream architecture plan lands before a downstream refactor is implemented, re-stage the whole change around shared interfaces first. Do not execute two separate rewrites of `loaders` / `collate` / `model.forward()` if one coordinated contract change can cover both.
- For biologic parsing heuristics, do not stop at human and mouse reference alleles. Before declaring the parser sound, audit the actual species/gene distribution in the local corpus and explicitly inspect non-model groups the user flags, such as birds and fish.
- When auditing class-II groove extraction through a generic dispatcher, always pass or derive the chain explicitly. A default-to-alpha convenience path can make valid beta-chain records look like parser failures in ad hoc audits.
- Keep fine-grained biological identity for parsing/indexing separate from coarse model buckets. Do not collapse fish/bird/non-model species too early just because the network currently uses a smaller classification taxonomy.
- When a third-party biologic parser is the canonical source of truth, harden the integration against packaging quirks instead of silently falling back to handwritten heuristics. Normalize import behavior first, then make failures explicit.
- For MHC chain inference, prefer allele-name/gene inference from the canonical parser before weaker sequence-only heuristics. Sequence heuristics are a recovery path, not the primary source of truth.
- When the user wants allele names at protein resolution, enforce a single `mhcgnomes`-based two-field normalization contract across resolver maps, defaults, and index aliases. Do not leave mixed-resolution names in canonical dictionaries just because they happen to exist in source FASTA headers.
- Canonical biologic lookup dictionaries should be keyed by stable allele namespaces (`HLA`, `SLA`, `Mamu`, etc.), with free-text species names treated as aliases rather than the primary key.
- Do not infer nomenclature semantics from a dirty mixed-completeness index audit. If two-field allele collisions appear, first separate full-length-vs-fragment records from true same-length amino-acid disagreements before concluding that the naming scheme itself is inconsistent.
- For MHC two-field representatives in a groove-based model, do not stop at raw sequence equality. Prefer a hierarchy of: nested longest record, conservative overlap assembly, then groove-equivalent exemplar; only leave the alias ambiguous when the candidate groove content actually disagrees or no structurally valid representative can be built.

## 2026-03-07

- When the user says training should run on Modal, do not keep iterating on laptop-bound diagnostics out of convenience. Move focused probes and subset ablations onto Modal as first-class entrypoints.
- Before interpreting a probe peptide as a fitting failure, verify whether it has direct quantitative supervision in the merged corpus. A peptide with only elution or T-cell evidence is a generalization probe, not a supervised binding target.
- Do not trust probe diagnostics from head-capped training slices on the merged corpus. The TSV ordering can wipe out allele-specific supervision for exactly the allele you are trying to compare. Use reservoir sampling for any probe/representation sanity run unless the user explicitly wants first-N behavior.
- Even reservoir row sampling can destroy the multi-allele peptide-family structure needed for allele-discrimination diagnostics. When a short binding canary is supposed to test same-peptide allele ranking, audit the sampled slice for actual shared-peptide families and bootstrap them explicitly if needed.
- Profile presets must never silently override explicit CLI flags. If presets are applied after parsing, track which destinations the user actually set and preserve them.
- Keep `mhcgnomes` strict on canonical class/species inference, but helper paths used only for auxiliary labels (for example coarse gene extraction) must degrade gracefully on coarse shorthands instead of crashing the whole training job.
- When a regularizer is supposed to improve mechanistic focus (for example MHC-attention sparsity), test it on the smallest discriminative toy before trusting it in training. A prior that looks biologically plausible can still destroy the exact signal you need the model to learn.
- When the user asks for diversity-preserving batching, enforce it explicitly at batch construction time across the requested biological axes (at least allele, MHC class, and species). Inverse-frequency weighting alone is not a sufficient guarantee.
- If a gradient-flow audit is requested, trace every saturating nonlinearity on the active prediction path (`tanh`, hard `clamp`, bounded calibrations) before changing losses. Do not assume a mostly-GELU network is free of saturation bottlenecks.
- When a tiny canary disagrees with known biology but a task-focused larger subset recovers the correct sign, prefer `scale-first` and task-focused data before adding another new loss term. Use the smallest new objective set that the larger relevant subset still cannot solve.
- For focused synthetic-augmentation diagnostics, keep validation real-only. Synthetic negatives belong in the training split; putting them in validation contaminates the measurement you are trying to interpret.
- In allele-panel binding diagnostics, same-peptide / different-allele ranking can amplify corpus-level allele priors instead of peptide specificity. Check whether it helps the fit-supported probes before assuming it is universally beneficial.
- Do not over-interpret tiny numeric ordering differences as meaningful biological “sign” errors. When allele predictions differ by only a few nM on a multi-log-scale affinity target, report them as effectively tied unless the gap is materially large.
- When comparing a complex model against a simpler baseline, match the label contract exactly before drawing conclusions. For binding-affinity diagnostics, a baseline trained on exact `IC50` rows is not comparable to a model run that still mixes censored `>` rows.
- When the user asks to judge a specific assay output, make that output the primary supervised target in the focused experiment. Do not use an internal probe head as the headline metric unless the user explicitly wants a latent-only diagnostic.
- Any new MHC-only pretraining or auxiliary data path must reuse the same sequence-character validation contract as the main tokenizer path before batching. Do not assume indexed groove columns are already token-safe; validate extracted halves before sample construction.
- Keep a durable experiment ledger in-repo once architecture/data sweeps start. Do not rely on thread context or scattered `summary.json` files to remember which design/data contract produced which result.
- Any artifact poller that re-fetches Modal outputs must overwrite local copies explicitly (`modal volume get --force`), otherwise the leaderboard can freeze on stale first-epoch snapshots and mis-rank designs.

- When scaling a focused binding diagnostic to a broader assay family, prefer full task-relevant data with batch-time balancing over row caps; caps are only a debugging speed tool, not a training contract.
- When a code path supports both explicit allele panels and `train_all_alleles`, test the empty-panel branch explicitly; otherwise peptide-family splitting can silently collapse validation to a fallback peptide and invalidate broad-run metrics.
- Distinguish three synthetic-negative concepts explicitly: changing anchor positions, making anchors biologically implausible, and changing MHC context. Do not casually describe all three as “anchor-aware”; users will rightly call out that these are different assumptions.
- When a scalar already influences a prediction through one canonical route, do not inject it again through multiple residual/bias heads without benchmarking against known-good runs. Redundant score-to-assay couplings can destabilize synthetic-negative training even when real-data-only runs still look acceptable.
- When synthetic negatives are important to interpretation, treat three things as first-class experimental knobs: regeneration cadence, per-batch real:synth composition, and mode mix. A fixed precomputed synthetic pool can look like “data augmentation” while really acting like a static biasing dataset.
- Audit synthetic MHC perturbation modes separately from peptide-only perturbations. Even if the training path runs, `mhc_scramble` / `mhc_random` may differ sharply in groove-parser fallback behavior and must be benchmarked in isolation before mixing them back together.
- For synthetic-negative ablations, do not trust validation loss alone. Keep a small fixed biologic probe panel and reject any mode that improves val loss while collapsing known orderings.
- Treat groove-parser fallback rate as a gating metric for synthetic MHC corruption modes. If a mode regularly produces `no_cys_pairs`, `no_alpha2_pair`, or variable-length groove halves, it is not a safe default training negative.
- When an experiment family reveals that the current benchmark base has regressed relative to an earlier stronger contract, stop stacking new ablations on the weaker base. Restore the strongest known baseline first, prove parity, and only then layer new factors on top.
- When reproducing a historical baseline, match the dataset-selection flags exactly. Do not combine `--train-all-alleles` with an explicit probe allele panel and then call it parity; verify row counts against the original run before launching follow-on ablations.
# Lessons

- When iteration speed is part of the goal, prioritize data/setup/runtime bottlenecks before widening architecture sweeps. For the focused affinity runner, `num_workers=0`, `pin_memory=false`, repeated row filtering, and collate-time tokenization are more likely wall-clock bottlenecks than small model-parameter deltas.
- When benchmarking runtime variants, keep the semantic training contract fixed and measure setup time, per-epoch wall-clock, and data-wait/compute breakdown explicitly. Otherwise a “faster” run can just be silently changing the task or the amount of work done.
- On the ~44k mixed-assay multi-allele contract, do not assume dataloader tuning is the main lever. The 16-variant runtime sweep showed `train_forward_loss_s` and `train_backward_s` dominate wall-clock, while `train_data_wait_s` stayed much smaller. Optimize model-side compute and Python work in the training step before chasing more worker processes.
- When detached Modal runs fail to publish checkpoint artifacts, fall back to structured app logs if the training loop already emits JSON summaries. Treat `modal app logs` as a first-class collector path, not only the checkpoint volume.
# Runtime benchmark harness lesson (2026-03-10)
- When adding benchmark-only CLI/runtime knobs, smoke-test the full entrypoint that uses them before launching a sweep. Unit tests on helper functions were not enough; the runtime sweep failed because `_build_epoch_train_state(...)` did not accept the new loader args even though lower-level loader tests passed.
- Do not treat a static no-augmentation training loop as the canonical runtime benchmark if the intended production path always includes dynamic augmentation or pair mining. A static-path runtime sweep is only a lower-bound diagnostic and must be labeled as such.

- When a runtime benchmark is meant to inform the eventual production trainer, do not optimize or benchmark a static no-augmentation fast path as canonical. Preserve the intended dynamic regime (pair mining / synthetic refresh), and push performance work into fixed dataset metadata, index-based pairing, and asynchronous epoch-state generation instead.

- When the user wants one canonical model improved by experiments, do not keep recommending specialized fast-path models or separate affinity-only execution as the architectural direction. Optimize the shared training/dataflow path instead, and treat specialized paths only as temporary diagnostics if explicitly requested.
- When the user explicitly asks to continue with a broader, more varied data contract (inequalities, multiple numeric assay families), do not steer the next experiment batch back to a narrower exact-only comparator unless that narrower run is strictly needed to debug a blocker. Keep the sweep aligned with the requested contract.

- When parallel experiment sweeps are happening, keep one canonical `experiments/` registry with per-experiment directories and a unified log. Do not let results live only in `tasks/experiment_log.md` or scattered `modal_runs/` tables.
- Do not maintain two canonical experiment registries in parallel unless there is a proven automation need. If a human-readable markdown log already carries the decision record, prefer generating machine-readable summaries later over hand-maintaining a second JSONL index that can drift.
- A finished experiment is not complete when the runs stop; it is complete only after metrics are extracted, the experiment directory contains the summary tables/plots/artifact links, and `experiments/experiment_log.md` has a contextualized writeup with dataset, training, assay mapping, conditions, and conclusions.
- For experiment reproducibility, freeze the exact launch invocation and relevant environment overrides inside the experiment directory itself (`reproduce/launch.sh`, metadata JSON, launcher snapshot). Do not rely on mutable launcher defaults or chat context to explain how a run was started.

## 2026-03-12 - Experiments need recomputable held-out metrics
- If an experiment only saves aggregate losses and probe metrics, it is impossible to answer later questions like exact-IC50 rank correlation or <=500 nM accuracy.
- Future experiments must save enough per-example validation/test predictions and labels to recompute downstream metrics without rerunning the training job.
- Experiment docs must state the held-out split policy clearly and include both validation and test metrics, or explicitly justify why a test split was not used.
- Treat the per-example prediction dump plus the held-out metric table as required closure artifacts for predictive evaluation sweeps, not optional nice-to-haves.

- 2026-03-13: In output-head/target-encoding experiments, do not freeze the target encoding to the previously winning model-specific setting. Keep backbone/data/schedule fixed and vary the encoding itself so the comparison is interpretable.
- 2026-03-13: Modal CLI bool parameters use flag-style syntax: include `--flag` for True, omit it for False. Do NOT pass `--flag true` or `--flag false` — Modal treats the value as an unexpected positional argument.
- 2026-03-13: When the user says to stop depending on a shared experiment runner and make a benchmark self-contained, do not keep patching the shared path. Freeze a local package/launcher and have Modal execute that exact package.
- 2026-03-13: If a Modal image excludes `experiments/**` or other local paths from the base repo upload, a self-contained experiment package will not exist in-container even if the wrapper path is correct. Explicitly add the experiment-local code directory to the image when the runtime depends on it.

## 2026-03-14 - Experiment closure must pull ALL raw artifacts

- When closing out a Modal experiment, pull ALL raw output files (summary.json, probes.jsonl, metrics.jsonl, step_log.jsonl) into the experiment directory — not just summary.json. The experiment directory must be self-contained: all summaries, tables, and plots must be reproducible from local data alone, without re-fetching from the Modal volume.
- Do not consider an experiment "analyzed" if you only extracted aggregate metrics (Spearman/AUROC) from summary.json. Per-allele probe predictions, per-epoch training curves, correlation metrics, and binary classification metrics (<=500nM) must all be extracted and included.
- For multi-head experiments, extract metrics from ALL output heads, not just the primary prediction path.
- If an experiment run finishes, do the closure work immediately before reporting status upstream. "Runs are done" is not a meaningful completion state on its own; completion requires local artifact harvest, summary tables, README updates, and `experiments/experiment_log.md` updates in the same work cycle.

## 2026-03-16 - Keep stable-model docs separate from experiment writeups

- Do not turn per-experiment `README.md` files into an ever-growing scoreboard for the current best model family. Keep each experiment README focused on that experiment's contract, result, and artifact pointers.
- When the user wants a durable "model to beat" record across datasets/metrics, create or update a separate summary document under `experiments/` rather than stuffing that comparison into every new experiment README.
- When experiment-local launchers are canonicalized, use the shortest stable convention (`code/launch.py`) rather than verbose tool-specific names like `launch_modal.py`. Keep shared machinery unique in `scripts/`, and keep per-experiment entrypoints local and consistently named.

## 2026-03-16 - Architectural input invariants must be enforced, not merely described

- When the user declares that a feature family is forbidden as model input, do not leave it as one option among many mode flags. Remove it from defaults, reject it in public entrypoints, and state the invariant consistently in code, docs, and tests.
- For Presto affinity modeling specifically, assay identity belongs on the output/supervision side only. Assay labels may choose which head is supervised, but assay selector/context tensors must not be available as predictive inputs in the main path.
- When the user broadens an architectural rule from one task family to all assay families, update the canonical contract immediately instead of leaving a narrower document name or scope in place. The repo should describe one assay-input policy, not separate local exceptions by default.
- When claiming that a path is "sequence-only," verify the actual training and evaluation call sites end-to-end. Config flags and docstrings are not enough if the runner still passes `binding_context` into the model.
- When comparing "best honest" models across benchmark families, audit both the input contract and the output contract before promoting a result. A path can avoid the forbidden input leak and still be non-comparable because it collapses multiple assay families into one assay-conditioned output.
- Do not over-interpret probe peptides as supervised affinity anchors without checking the merged dataset first. A probe can exist in the corpus only as presentation / structural metadata and still look like a meaningful affinity sanity check if you skip the support audit.
- When the user says hardware-dependent implementation differences are not acceptable, do not keep a split default with one backend on a workaround and others on native behavior. Promote the shared implementation to the default and require explicit opt-out for backend-specific benchmarking.
- Never pop a stash you did not create. While splitting a branch into PRs I used stash/pop around a `commit --amend` to test whether the committed tree was self-consistent, and popped a pre-existing stash from another branch (`isk/curriculum-and-class2-plans`), dropping three unrelated experiment files into the tree and leaving `experiments/experiment_log.md` conflicted. Nothing was lost -- a conflicted pop keeps the entry, verified before touching anything -- but recovery was awkward because the worktree-discard commands are blocked, correctly, since from the tool's view I was about to throw away uncommitted work. Run `git stash list` *before* any stash operation: a stash that predates the session belongs to someone else. To check a commit's self-consistency, inspect it directly with `git show <sha>:<path>` or use a throwaway clone -- do not stash. To recover, write the intended content back via `git show HEAD:<path> > <path>`, which discards nothing already committed or stashed. When two safety rules fire in a row, re-read the situation instead of looking for a third way around.
- Fetch and check the remote base before branching, and before trusting a local test run. I built PR 2 off a stale local `main` (`e05f062`) while the remote had already merged PR 1 (`4276acf`), so the two test files PR 1 added were invisible locally. Every local run reported a confident 1164/1164 against a tree CI collected as 1178, and the seven failures it found were in exactly the drift-pinning test I had just made stale by renaming a field. A green local suite proves nothing when the working tree is missing files the base branch has. `git fetch && git log main..origin/main` costs nothing; run it at the start of any branch-and-PR sequence and again before claiming a suite passes. Related: when a file the summary says exists turns up missing, suspect a stale base before concluding the file was never written.
- "CI does not lint it" is not "the config is dead". I deleted a `per-file-ignores` stanza for `experiments/` reasoning that `lint.sh` never passed that path, and stripped the only protection reaching every *other* ruff caller: editors, LSP, pre-commit, and a bare `ruff check .`. Verified after the fact — 546 findings appeared and `ruff format .` offered to rewrite 211 files including frozen experiment snapshots, the exact falsification the comment I wrote in the same commit said it prevented. Before deleting config as dead, enumerate who reads it, not just who I happen to be running. And exclusion belongs in the config with `force-exclude = true`, since an explicitly-named path bypasses a plain exclude — which is precisely what format-on-save does.
- A scale mismatch does not raise, so nothing catches it but magnitude. The assay-panel loss regressed a normalized-log10 head against a raw-nanomolar target: finite loss, training ran to completion, all 1,417 tests passed, and the model learned nothing — validation moved 0.012% over ten epochs while one term sat at ~142,900 and swamped every gradient. Normalizing it took the same run to a 36% reduction. When a model trains but does not learn, print the per-task loss magnitudes before touching architecture; a term orders of magnitude off its neighbours is the whole answer.
- Do not "tidy" a fixture whose value looks wrong. A test row declared `seq_len: "89"` against 77 residues; I made it self-consistent while reflowing long lines and deleted the only in-repo example of the `seq_len_mismatch` condition the code validates. Deliberately-wrong data is a fixture, not a typo — check what consumes it before making it agree with itself.
- State the invariant that is true, not the one that is tidy. I wrote a guard asserting benchmark argv tuples alternate flag/value; 27 of 75 failed because `store_true` flags legitimately carry no value. The real invariant — no two consecutive values — is weaker, actually holds, and still catches the shift it was written for. A guard built on a premise the data contradicts gets deleted, not fixed.

## 2026-09-04

- Do not infer production masking behavior from a tiny synthetic frame. Audit the
  actual corpus at both the source-row and expanded training-record levels, with
  stable row identifiers and explicit before/after transition counts. A four-row
  example can exercise code paths without establishing their prevalence or
  semantics.
- A controlled experiment is not ready merely because its flags look aligned.
  Compare invariant preflight fingerprints against the reference family before
  launch, including row counts, coverage, resolution, masking rates, and pinned
  parser versions. Any unexplained mismatch means the supposedly single-variable
  comparison is not yet controlled.
- When frame-level and record-level audits make contradictory claims about the
  same signal, stop the launch and reconcile lineage through filtering, joins,
  grouping, and record expansion. A green test suite or matching aggregate
  coverage cannot establish semantic correctness while that conservation check
  fails.
- Delete constants that encode disproven invariants instead of renaming or
  numerically adjusting them. Preserve the measured counterexample near the
  surviving logic so the false assumption is not independently re-derived.
- Pin biologic sequence parsers as part of the data contract and verify their
  extracted boundaries on the actual allele set. A dependency version that moves
  mature-chain starts changes model inputs even when the training code is
  otherwise identical.
- Never normalize a nullable sequence with `str(value or "")`. Floating NaN is
  truthy and stringifies to `"nan"`; after upper-casing, `"NAN"` is composed
  entirely of valid amino-acid codes and silently becomes fake biological
  sequence. Detect pandas/NumPy nulls before string conversion and test every
  sequence-normalization entrypoint with `None`, `float("nan")`, `pd.NA`, and
  empty strings.
- A required-lineage gate must begin by checking the required identity key. Do
  not put the rest of the validation under `if identity`: that makes missing
  identity bypass the gate it is supposed to enforce.
- Every new CLI destination supported by YAML/JSON configuration must be added
  to the canonical defaults registry in the same change and tested through the
  config merge, including repeatable lists, nullable values, and booleans.
- Keep source provenance immutable across resolution joins. For multi-allele
  observations, store the complete reported allele set separately from the
  resolved model-facing subset; filtering one must never rewrite the other.
- A common funnel schema needs an adapter for every loader. Reading Hitlist-only
  keys from merged-TSV statistics silently produces a pretty but incomplete
  audit on the default path; test required stages and drop reasons per source.
- Keep the curation seed and split/model seed visibly separate in rerun commands.
  When validating split stability across model seeds, pin `data_seed` once and
  vary only `seed`; otherwise reservoir membership changes and a curation drift
  can be mistaken for a split effect. Assert the dataset-level supervision hash
  before accepting any per-split comparison.
- A package catalog may mix named alleles, accessions, partial grooves, and
  invalid sequences even when single-allele lookup is reliable. Default
  augmentation must select canonical named alleles with complete class-correct
  groove inputs and report rejection counts; never sample the raw catalog
  inventory directly.
- Do not guard a canonical-resolver retry with `if fallback_path`. When
  `mhcseqs` is primary and the CSV is optional, the resolver must be called for
  missing training, augmentation, and diagnostic alleles even when the fallback
  path is absent; the resolver itself decides whether a supplement is needed.

## 2026-09-05

- Derive resolved MHC lineage from the chain segment actually exported for the
  allele, not from a locus-family shortcut. Class-II beta loci include DRB,
  DQB, and DPB; exact resolver metadata is the authoritative alpha/beta signal,
  and tests must cover beta-only `groove2` exports plus a partner-only negative
  boundary.
- Normalize every loader-side destructive filter into the common funnel at the
  adapter boundary, including counters nested under diagnostic groupings. A
  source statistic is not auditable merely because it survives somewhere in
  loader JSON: assert the canonical `drop_reasons` category in both persisted
  JSON and flattened CSV.
- Define source-derived mapping observations from the union of their explicit
  mapping signals: a mapping category identifies mapped and unmapped Hitlist
  rows, while a positive candidate count independently proves mapping occurred.
  Test both signals instead of assuming either field always implies the other.
- A named data source must select one exact loader path. Do not let the
  presence of an unrelated file silently turn a source-specific run into a
  hybrid dataset; any hybrid contract must be explicit and separately named.
- Load immutable curated records once when auditing several split seeds. Reuse
  that dataset for deterministic resplitting instead of retaining or rebuilding
  multiple full-corpus copies at the same time.
- A frozen experiment script must add the repository root itself to `sys.path`,
  never its parent. A sibling checkout with the same package name can otherwise
  be imported as an empty namespace package and poison every later test in that
  Python process.
- A self-describing checkpoint must preserve every constructor option that
  changes parameter structure, including latent topology. Held-out evaluation
  must fail if the selected checkpoint cannot be reconstructed; silently
  scoring the final in-memory epoch makes the artifact internally inconsistent.
- A capped in-loop validation pass is an optimization control, not the final
  evaluation contract. Rebuild an uncapped held-out loader for the selected
  checkpoint, compute full loss terms, and emit every validation/test example;
  never fall back to the last in-memory model or the capped iterator.
- End-to-end verification must exercise each named data source while competing
  files are present. Otherwise an opportunistic loader branch can look healthy
  in isolation while silently creating a hybrid corpus in production.
- A lineage test that expects an allele to be resolved must supply the exact
  sequence input itself. Letting an installed process-wide MHC registry satisfy
  the assertion makes local success depend on optional machine state and lets
  clean CI exercise a different semantic case.
- Install optional-package stubs before importing the script under test. A
  monkeypatch applied after module execution cannot isolate a top-level import
  and creates a local-only pass when that optional package happens to exist.

## 2026-09-08

- Trace units from the loader record through dataset construction, collation
  and output heads before declaring a mismatch. A multiplication by 60 can
  convert hours to minutes; it does not establish a minutes-to-seconds contract.
  Existing source-unit declarations and semantic regression tests take priority
  over an inferred unit from one transform.

## 2026-09-09

- A passing isolated build does not resolve a workflow that breaks subsequent
  tests in the user's checkout. Verify discovery before and after the real
  preparation command. Explicitly exclude generated artifact roots while keeping
  undeclared source packages, including similarly named nested packages, visible.

## 2026-09-10

- An `AttributeError` on a sibling package's object is a diagnosis to finish,
  not a "dependency drift" note to hand back. Resolve the symbol: check the
  installed distribution's version and path, look for a local checkout of that
  sibling, and compare against the declared floor of whichever package calls
  the method. Reporting an unrelated test failure without naming its cause is
  the lazy stopping point the root-cause rule exists to prevent.
- In the shared virtual environment every sibling repo is installed editable
  from `/Users/iskander/code/<repo>`. A sibling that is instead a plain PyPI
  build is the anomaly and will silently sit behind the working-tree code that
  imports it. Check install mode before blaming the caller.
- `pip check` does not catch a violated floor when the requirement sits behind
  an optional extra, and an editable install's recorded metadata can lag its
  working tree. Read the caller's `pyproject.toml` rather than trusting a clean
  `pip check`.

## 2026-09-13

- Check a cited path exactly as written before calling it missing. Twice a
  parity script was reported absent after looking one directory too shallow; the
  file existed at the dated path the note gave.
- `ruff` printing "No Python files found under the given path(s)" before "All
  checks passed!" means nothing was checked. Presto excludes `experiments/` from
  lint on purpose, so scripts added there are unlinted by policy; say so rather
  than reporting them as lint-clean.
- Prefer scoping a cache to a read-only operation over detecting every mutation.
  A SQLite connection's `total_changes` looked like a complete invalidation token,
  but DDL table swaps, temp tables shadowing a table, backups or deserialization
  into the connection, and writes from another connection all bypass it. Caching
  only inside `report()` makes staleness impossible elsewhere by construction.
- A rollback inside a library method must undo only that method's work. Use a
  savepoint rather than `connection.rollback()`, which also discards the caller's
  earlier uncommitted writes.
- A mutation that survives the whole suite is a finding even when current code is
  correct. Pair each new reuse or invalidation test with the mutant it must kill,
  and run the new tests against the pre-fix code to prove they fail there.

## 2026-09-14

- A reproducibility artifact is not included merely because it exists in the
  working tree. Before claiming that an experiment bundle is tracked, inspect
  `git status --untracked-files=all` and the staged file list for every linked
  script and generated summary; verify the links from a checkout-visible path.

## 2026-09-16

- When asked to open a promised aggregate artifact that is missing, create it
  from the available completed work and open it. A status response offering to
  create the file leaves the user's immediate objective unfinished. Include
  aggregate exports in the generator so future bundles have them automatically.
- Visual inspection must assess usefulness at ordinary viewing size, not merely
  absence of clipping. Give each figure one question, use short titles and large
  labels, and split dense architecture/data composites into independent pages.
  A retention chart must encode retention in mark length or position; equal-length
  connectors plus percentages are not a quantitative retention visualization.
- Stage names and zeros need explicit denominators and scope. Label pre-MHC
  filtering counts as such, not "Loaded", and distinguish zero direct assay
  labels in one snapshot from a missing model component or no indirect training.
- Preserve input identity when simplifying architecture: distinct flanks and
  class-correct groove segments belong in the overview, even when detailed
  downstream biology is split into another figure. For presentation charts,
  omit no-data rows when requested; retain zeros in auditable data files instead
  of making empty supervision categories compete for visual attention.
- A log-transform epsilon is a numerical safeguard, not an assay measurement.
  Validate raw positive-only labels before transforming; retain documented
  positive censor bounds and mask unsupported zeros/nonfinite values per target.
  Audit the analogous affinity, rate, ranking, census and export paths together.
  Do not infer "below detection" from zero or from a qualitative negative alone.
- Once the user explicitly authorizes the proposed bounded training run, launch
  it after required verification; do not keep offering another approval gate.
  Live training curves require flushed metrics and periodic remote publication,
  not merely files that are written/committed when the process exits.
- Test the exact public command used by a cloud launcher, not just a standalone
  trainer parser. This repository has separate argument registries; new flags
  must be wired and exercised through `presto train unified` (and its alias)
  before freezing source or paying for a remote preflight.
- When a user expects training on the available millions of MS observations,
  explicitly distinguish a capped pipeline-validation run from full-corpus
  training. State source inventory, post-curation population, sampling caps,
  observed versus generated examples, and distinct-peptide versus row counts;
  do not let a total including decoys imply large-scale biological coverage.

## 2026-10-25 — Explicit artifact requests need working defaults

- An artifact-retention flag must not silently become a no-op because a separate
  optional path is unset. Prefer a unique default run directory, retain explicit
  path precedence, and record/announce the resolved destination. Test the actual
  startup path after config merging, not only parser acceptance or mocked dispatch.

## 2026-10-26 — PR completion includes the agreed scientific gates

- When a research PR explicitly retains scientific completion criteria, do not
  replace them with software-only merge readiness. The user confirmed that #131
  must remain draft until its scientific milestones pass. Preserve failed gates,
  external-data blockers and the full accepted scope while making independent
  progress; passing CI does not authorize biological promotion or early merge.

## 2026-10-26 — Follow scientific work through its terminal evidence

- When asked to finish research work, do not stop after queuing experiments and
  reporting progress while independent authorized work remains. Follow terminal
  runs through verification and closure, address failures, and use waiting time
  for the next qualified source or integration requirement. An external blocker
  for one assay does not block the rest of the accepted scope.


## 2026-10-27 — Use authorized compute and avoid arbitrary startup blockers

- The user explicitly reauthorized Modal, overriding the earlier local-only
  preference. Use requested H100! and record hardware, rather than delaying
  prediction runs behind invented laptop RAM caps. Keep active useful work running,
  show actual metrics promptly, and distinguish CPU references from GPU comparisons.

## 2026-11-07 — Verify complete remote execution bundles

- A successful import or optimizer step does not verify a training bundle. Include
  packaged data files and every file in the canonical resume SOURCE_FILES contract.
  Run a complete short fit, checkpoint selection, receipt serialization and final
  evaluation from the exact frozen bundle in a neutral directory before GPU launch.
- Preserve failed launch sources/call IDs and outputs, then reuse verified prepared
  data when only transport changes. Never overwrite failed attempts or label a
  startup failure as completed training.
- Parent projection may move split assignments without renaming source files. Use
  each observation's split, skip TEST before outcome processing, and test mixed
  files plus nested-peptide embargoes before allocating GPUs.

## 2026-11-16 — Ground APC modeling in usable source evidence

- Enumerate current Hitlist peptide-to-arm assignments and matched controls before
  claiming support for genetic, drug or cytokine effects. Curated sample metadata
  alone does not establish training-ready observations.
- Upstream curation requests are one step, not completion of the model task. Continue
  through a centralized admission path, core implementation and empirical validation
  using the evidence available now; do not make every upstream improvement a blocker.
- Reusable sequence/flank proposals can be shared across human studies when their
  reference context is verified. Retain current source-specific conditions, candidate
  MHC sets and lineage; do not inherit the old proposal table's biological labels.
- Distinguish software support, predictive associations and isolated intervention
  effects. Missing exposure, unassigned arms and absent quantitative targets must not
  silently become controls or calibrated gene-effect labels.
- Carry the user's working-affinity matching contract across MHC classes: use
  NetMHCpan BA for class I and NetMHCIIpan BA for class II when evaluating processing
  beyond predicted binding. Source MS detections remain positives; predictor scores
  select matched sampled backgrounds, not biological positive/negative truth. A
  same-protein/length-only evaluation cannot replace this control. Keep EL outputs
  as presentation comparators rather than using them to match away processing.
- A frozen-backbone APC pilot is an ablation, not completion of the requested
  integrated model. Make end-to-end multi-task training the main recipe, retaining
  measured affinity supervision and biologically scoped inputs. Parameter
  invariance is not a substitute for held-out affinity performance.
- Do not present an inherited eight-dimensional latent as an evidence-based
  capacity choice. Report its actual parameter cost and compare wider states under
  a common data/training contract. Distinguish input vocabulary, independent
  condition contrasts and latent dimensionality.


## 2026-11-17

- Do not carry pilot row caps, a proposal whitelist, or resolved-intervention requirements into broad class-I/II presentation training. Admit valid ordinary presentation with unknown APC state; limit causal claims, not unrelated supervision.
- A completed experiment family is not completion of the predictive goal. Verify gains separately for both requested classes and distinguish APC increments from gains due to additional data or training.
- Explicitly balance the presentation classes in checkpoint selection; pooled task metrics can improve while the underrepresented class regresses. Audit the actual selection weights before allocating a capacity sweep.

- Before restarting a mutating remote job, require a successful stop command and confirm its worker is gone. A CLI confirmation prompt is not a completed stop. Inspect exit status before dependent launches; use unique temporary output names and verify written-byte hashes before replacing prepared sources.

- For paired validation analysis, verify every retained pair has exactly one positive and one background; a nonblank pair identifier is insufficient after row filtering. Verify resampling group semantics from the source: study-component split groups are not protein clusters. Report condition/sample uncertainty when appropriate, and do not emit undefined intervals.

- Launch long Modal experiments with `--detach`; an attached local client heartbeat can cancel healthy remote training after a laptop/network interruption. Before recovery, verify the old app is stopped and no worker survives, then use canonical exact-state resume with original manifests/runtime and separately recorded transport/hardware.

- Detached local fan-out is insufficient: Modal retains only the last triggered local-entrypoint function after disconnection. Use one remote coordinator that owns/waits for the entire sweep, or one detached app per run. Confirm lifecycle semantics before describing a sweep as disconnect-resilient.

- After a fit finishes, read the selected checkpoint metadata and final history before quoting its selected step or pooled metrics. The last interim snapshot can be superseded at the final validation; verify checkpoint predictions rather than carrying forward a live-status number.

- Modal detached local entrypoints must invoke persistent coordinators with `.spawn().get()`, not `.remote()`. The installed direct-function CLI applies this rewrite, local entrypoints do not. A detached app can retain asynchronously spawned workers while a synchronous coordinator input is canceled after connection loss; inspect surviving workers before any restart.

- Report affinity-matched benchmarks for class I and class II together. Distinguish BA nM calipers, allele-specific BA percentile-point calipers and EL ranks; do not imply they are equivalent or omit the second class when the user requests a shared mechanism. Verify actual flank population/routing and processing influence, not only config flags.

- A Hitlist version bump does not refresh already frozen exports. Reuse built indexes through the current public loaders, preserve reported/derived/donor_set roles, and issue a new hashed export generation. Pin the next remote environment and align packaging, runtime guards and loader-level regression tests; preserve prior experiment bytes.

- Before reusing a built Hitlist index, compare its manifest, build date and curation provenance with available newer corpus releases. Loader freshness and corpus freshness are separate checks: refreshing annotations on the September index did not adopt the published October corrected corpus. Pin the chosen corpus explicitly and rerun admission/leakage checks before assigning it training membership.
- A unified implementation in an isolated checkout does not establish a unified installed product. Verify the ordinary package import, CLI, checkpoint defaults and documentation against the intended implementation before describing integration as complete; report the remaining checkout/release gap explicitly.

## 2026-11-18 — Keep verification bounded by available storage

- Large model regression suites retain checkpoint directories unless pytest's
  temporary retention is disabled. Check free disk before full-suite runs and
  use `-o tmp_path_retention_policy=none` when only final logs are required.
- A full disk can prevent the approval infrastructure itself from starting.
  Preserve the failed run's log; do not misreport storage errors as model failures
  or try alternate deletion mechanisms to bypass a failed approval review.


## 2026-11-28 — Forensic Audit & Benchmark Verification Lessons

- **Never trust an implausibly low external baseline in a cached JSON without re-running the tool directly:** The Nov 21 `affinity_sota_benchmark.json` reported `MHCflurry_BA = 0.2581` and `NetMHCpan 4.1/4.2 BA = 0.6118 / 0.5833` on `IC50` Class I (`n=169`). Direct apples-to-apples execution on the exact same 169 rows showed real `MHCflurry = 0.7794`, `NetMHCpan 4.1 BA = 0.7609`, and `NetMHCpan 4.2 BA = 0.7584`. Always sanity-check every external baseline number (`log10(nM)` vs `log10(nM)`) directly on the exact evaluation predictions before claiming an external SoTA lead.
- **Name evaluation cohorts by the experimental assay, not by a competing tool's name — and run the competing tool head-to-head:** Labeling Rasmussen et al. 2016 SPA half-life data as `"Half-Life (NetMHCstabpan)"` obscured whether it was real experimental data or distillation and hid the real `NetMHCstabpan` score (`0.8455` in-sample on Rasmussen 2016 vs Presto `0.6591` peptide-disjoint). Always state exact assay provenance, units, in-sample overlap caveats, and head-to-head external tool scores.
- **Check sibling repositories / machine-wide logs for survivorship bias in refusal & agent audits:** Auditing only `-Users-iskander-code-presto/` reported `0` refusals and missed `claude-opus-5-5` and `claude-fable-5-2` entirely because repeated hard safety-classifier refusals across sibling immunology repos (`13/22 = 59.1%` parent sessions on `opus-5-5`, `5/16 = 31.2%` on `fable-5-2`) forced immediate model/harness switching onto `sonnet-5-5`, `opus-5`, Codex, and Gemini.
- **Separate architectural inductive bias from genuinely learned biology in antigen-processing audits:** Explicitly distinguish hard-coded pathway masks (`0.000` cross-class bleed) and structurally monotonic `KO < KD < WT < OE` gates from genuinely learned perturbation effects (`ERAP1 KO` length shift `+0.498`, Stopfer IFNG/palbo, `DP±DM`, affinity-matched processing), and always flag inverted sanity probes (e.g., negative Class II continuous `TPM` sensitivity for `CIITA`, `CTSS`, `HLA-DMA`).

- When reporting corpus size, give the assay, row unit and producer for each count. Report Hitlist ligand observations, Presto-sampled backgrounds and shotgun-MS detections separately. Distinguish a single resolved MHC candidate from an experimentally monoallelic host.


## 2026-12-14 — Presto V8 Latent-Chain, Readout Geometry & Zero-at-WT Jacobian Lessons

- **Never zero-initialize ALL linear weights of a `bias=False` context modulator (`ZeroAtWTContextModulator`):** Because `bias=False` ALREADY guarantees exact `0.0` output delta whenever `z_ctx == 0.0` for ANY weight values, initializing `scale`/`shift`/`ctx_u` weights to exact `0.0` needlessly zeroes the Step-1 Jacobian `d(out)/d(z_ctx) = 0` and stalls `ctx_encoder` + KO→`z_bind` gradients on Step 1. Initializing `bias=False` modulation weights with `std=0.02` preserves exact `0.0` at WT while keeping Step-1 gradients 100% live.
- **Universal multi-endpoint readouts must condition the linear projection `w(e_out)` (not just additive `z + e_out`), and physically equivalent endpoints must share a canonical physical base:** A single fixed `mu_head(LN(z + e_out))` causes sign-inversion collisions between opposite-sign binding endpoints (`log10 K_d` lower=better vs. `log10 half_life`/yeast higher=better), and giving `ic50`, `kd`, `ec50`, `kd_via_ic50`, `kd_via_ec50` five separate random embeddings fragments Class I affinity supervision (`IC50 I = -0.35` at Step 60). Sharing one physical `dissociation_constant` base embedding + zero-init endpoint/assay-method deltas inside a FiLM + dynamic `w(e_out)·h + b(e_out)` readout jumped 60-step `IC50 I` to `0.799` and `HL74` to `+0.223` simultaneously.
- **Keep `index_add_` source dtypes explicit for `bf16` autocast and avoid `torch.special.log_ndtr` directly on Apple Silicon MPS:** Always cast `index_add_` source tensors to the accumulator dtype (`bf16` autocast produces `BFloat16` matmul outputs against `Float32` `torch.zeros`), and provide an MPS-native `erfc` + Mills-ratio asymptotic `_safe_log_ndtr` fallback for portable Tobit censoring NLL across CUDA, MPS, and CPU.

## 2026-12-16 — Colab Standard-RAM Streaming, Native T4 FP16, and Low-Rank Orthogonal MS Covariates

- **Never read a full multi-million-row Parquet column (`pf.read(columns=["row_json"])`) just to subsample `N` rows:** On 12.7 GB Standard-RAM Colab T4s, reading all `row_json` strings of `elution_ms_positives_cls1.parquet` spiked PyArrow RSS >12.7 GB and triggered kernel SIGKILL (`-9`). Always pre-compute uniform indices from `pf.metadata.num_rows`, stream strictly one row-group at a time via `pf.read_row_group(rg_i)`, skip row-groups with zero selected indices, and call `pa.default_memory_pool().release_unused()` + `gc.collect()` after every shard load.
- **Check `torch.cuda.is_bf16_supported(including_emulation=False)` on Turing/Volta GPUs:** PyTorch 2.5's default `is_bf16_supported()` returns `True` on Tesla T4 via software emulation (~44 s/step fp32 speed) instead of routing to native `fp16 + GradScaler` Tensor Cores (65 vs 8 TFLOPS).
- **Avoid coarse `mhc_class` + `mhc_species` pretraining on the shared `SequenceEncoder` before `Q0`:** Controlled Exp 1 micro-ablations proved coarse class/species pretraining collapses intra-class Class II pocket polymorphism (`IC50 II`: `0.1199 -> 0.0284`, `HL74`: `0.3067 -> 0.1365`); keep `stage1b_mhc_weight=0.0`.
- **Keep categorical MS covariates orthogonal and low-rank (`d_ms=32 -> d_model`, zero-init with AdamW WD) and backfill missing `quantitative_ms` fields from `v12/samples.parquet` by `pmid`:** Full `d_model`-dim embeddings on 1-study vendor/antibody strings memorize study IDs, while `quantitative_ms.parquet` currently drops `fragmentation`, `alkylation_state`, and `Percolator`/`MSBooster` rescoring that are already curated in `v12/samples.parquet` (filed upstream in `pirl-unc/hitlist#1272`).

## 2026-12-18 — Match the benchmark to the prediction task

- Select the requested reference tool and output before looking at validation performance. Verify both the measured value and its units or rank direction against the cache. Label a higher-scoring alternative separately.
- For the current panel, use NetMHCpan 4.2 BA for Class I IC50 and NetMHCstabpan 1.0 for stability. Eluted-ligand predictions are presentation scores. Keep their correlations with stability and CD4 responses as explicitly identified proxy checks. If there is no dedicated CD4 comparator, retain raw CD4 AUROC and decline to normalize it or fill a seven-output average.

## 2026-12-20 — GCP Multi-GPU Orchestration & Generalization Hygiene

- **Never `sudo poweroff` a scarce GPU VM when any worker exits non-zero, and never store orchestrator logs only in `/tmp`:** Always gate `--poweroff-when-done` on `all(rc == 0 for rc in rcs.values())`, keep logs on persistent disk (`~/presto_v9_run/logs/`), and rely on GCP `--max-run-duration=... --instance-termination-action=DELETE` as the billing safety net so a fast import/arg bug never releases a rare multi-GPU allocation before logs are inspected.
- **Check `STATES` / shared schema width before extending `data/modular.py`:** V4's APC linear layer width is tied to `len(STATES) == 5`; represent overexpression perturbations via `Context.interventions={"overexpression:<GENE>": ContextAssertion(state="present")}` (`parse_intervention_name_and_sign` -> `+1.0`) rather than mutating `STATES`.
- **On GCE Ubuntu 22.04 Deep Learning VMs inside custom VPCs with Cloud NAT, verify `resolvectl` DNS (`8.8.8.8` fallback) and use Python 3.12 (`uv venv`)** because `/usr/bin/python3` is 3.10 while `mhcgnomes>=3.103.4` requires Python >=3.11.

### 28 Dec · Training bundle completeness

The longer register comparison shipped only Python source. The APC sequence resolver silently accepted an absent data/biology_sequences.json. For any new training bundle, test resolution using the deployed archive in a clean environment with no workstation caches. Pin runtime data files alongside source, verify required inputs resolve before training and record coverage. Check the weights and the actual readout before interpreting a flat probe as a modeling failure.

### 29 Dec · Check structural counts per evaluation

A perfect early structural panel cannot be carried forward to the next checkpoint. Read the structural denominator and start accuracy from each validation record before summarizing checkpoint changes. Compare predicted start stability on unlabeled affinity data separately. Derive the chart and the count table from the same record.

### 29 Dec · Stateful parity and structured ensembles

When a forward pass updates a running statistic, compare equivalent implementations on two copies of the same initial model. Check updated buffers as well as outputs and gradients. When the panel adds per-allele predictions, align the candidate indices and reduce the underlying measurements before deriving winning indices, entropy and binding registers. Include mixed monoallelic, multi-allelic and MHC-free batches in the reversal tests.

### 2026-12-31 · Test scratch storage

A Hitlist integration fixture wrote a retained 8.5 GiB copy during testing.
Budget temporary disk alongside RAM. Keep test writes under 1 GB, target less
than 200 MB, and verify large-fixture paths with isolated scratch directories.
Check ownership and active users before removing leftovers. See
[Hitlist #1868](https://github.com/pirl-unc/hitlist/issues/1868).
