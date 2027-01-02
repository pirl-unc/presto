# Dedicated Lab Digestion Head, 3-Way Bulk MS Split, Tensor-Native Collation & Async Shared-Bank `50:1` Negative Engine (`H100!` Live Timings)

- **Experiment ID:** `2026-12-28_0410_antigravity_v15-tensor-collation-and-lab-digestion`
- **Date:** `2026-12-28`
- **Agent / Model:** Antigravity
- **Branch / Parent Commit:** `feat/tensor-collation-and-lab-digestion` (cut from `e1346ffb`, clean parallel track alongside Codex Draft PR `#283` `codex/register-presentation`)
- **Design Specs:** [`2026-12-27_lab-digestion-and-tensor-collation.md`](../agents/claude/plans/2026-12-27_lab-digestion-and-tensor-collation.md) · [`2026-12-28_async-shared-bank-50x-negatives-and-v16.md`](../agents/antigravity/plans/2026-12-28_async-shared-bank-50x-negatives-and-v16.md)
- **Reproducibility Bundle:** [`reproduce/launch.sh`](reproduce/launch.sh) · [`reproduce/launch.json`](reproduce/launch.json) · [`reproduce/source/`](reproduce/source/)
- **Raw Benchmark Outputs:**
  - Live Modal `H100!` `10:1` (`ap-Ae7A2xqysUsawmxGmz7gG3`): [`h100_live_benchmark.json`](h100_live_benchmark.json)
  - Live Modal `H100!` `50:1` Shared-Bank (`ap-OG1YWR86PPyyldwCLNLDc2`): [`h100_live_benchmark_50x.json`](h100_live_benchmark_50x.json)
  - Local Apple Silicon MPS/CPU: [`local_mps_benchmark.json`](local_mps_benchmark.json)

---

## 1. Scope, Dataset Contract & Test-Split Policy

- **Experiment Type:** Architecture/routing isolation, TorchDynamo zero-recompile compiler fix, numerical/gradient parity verification, live Modal `H100!` step-throughput benchmarking (`10:1` vs. `50:1` rotating shared-bank negatives), and Hitlist `v16` (`SCHEMA_VERSION = 8`) readiness verification. **No predictive model training or held-out test evaluation was performed** — canonical Hitlist `TEST` remained strictly sealed (**`test_accessed = False`**) and unpublished UNC NUT carcinoma remained untouched. Because this study measures exact output/gradient parity (`<1e-5`), strict gradient isolation (`0.0` off-target grad), Dynamo recompile counts, live `v15`/`v16` ingestion splits, and `H100!` step throughput rather than training a new checkpoint, no validation/test prediction `.npz` dumps were produced.
- **Dataset Contract:** Standalone `SCHEMA_VERSION = 6` Hitlist `v15` (`presto-checkpoints/2026-12-27_hitlist-v15-open-release/`, `bulk_ms_peptides.parquet` `3,621,907` rows, 100% `train`, `test_accessed = False`) for live `H100!` step profiling; live `~/.hitlist/releases/v16` (`SCHEMA_VERSION = 8`, `1,261.5 MB`, synced & 100% byte-verified to `presto-checkpoints/2026-12-28_hitlist-v16-open-release/`, `test_accessed = False`) for `#282` MS chemistry, `structural_registers.parquet` (`102` held-out validation complexes, `0` I/L overlap), and unseen-study RT/IM verification.
- **Hardware Contract:**
  - **Requested Modal GPU:** `PRESTO_MODAL_GPU=H100!` (`MODAL_IMAGE_BUILDER_VERSION=2025.06`) via [`scripts/modal_profile_v15_step.py`](../../scripts/modal_profile_v15_step.py).
  - **Actual Observed Modal GPU:** **`NVIDIA H100 80GB HBM3` (`79.2 GB` VRAM, `torch==2.16.0+cu132`, bf16 AMP + selective `torch.compile(..., dynamic=True)` across 10 submodules)** on Modal apps `ap-Ae7A2xqysUsawmxGmz7gG3` (`10:1`) and `ap-OG1YWR86PPyyldwCLNLDc2` (`50:1`).
  - **Observed Local Hardware:** Apple Silicon MPS (`device="mps"`, macOS, `torch==2.16.0`, 8 CPU threads).

---

## 2. Live `NVIDIA H100 80GB HBM3` Throughput & Full-Epoch Cost (`10:1` vs. `50:1` Shared-Bank)

All 9 conditions ran the full `d_model=256`, 4-layer `G1` (`sliding_softpocket` + `GrooveSurfaceTransformer` + dedicated MS encoder) on real standalone `v15` training streams (`2,609,152` Class I elution positives → `1` full Class I epoch = `10,192` steps at `bs=1024`, `5,096` at `bs=2048`, `2,548` at `bs=4096`; H100 rate `$3.95/hr`):

| Condition (`NVIDIA H100 80GB HBM3`, `79.2 GB`) | `bs` | Neg : Pos | Sync HNM (`ms`) | CPU Collate + Bank (`ms`, async) | GPU Train (`ms`) | **Overlapped Step (`ms`)** | Fast Peptide MS (`ms`, err) | Peak VRAM (`GB`) | Micro-Batch Split | Post-Warmup Recompiles | Collation Parity Err | **1 Full Class I Epoch** | **Speedup vs. `I0`** |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|
| `baseline_I0_bs1024` (`hnm=1`, `aux=1`) | `1024` | `10:1` | `4,927.1` | `0.0` | `3,151.6` | **`8,078.6`** | `—` | `26.11` | `None` | `3` | `—` | `22.87 h` (`$90.34`) | `1.00×` |
| `optC_collated_bs1024_matched` (`hnm=1`, `aux=1`) | `1024` | `10:1` | `4,446.4` | `173.8` | **`2,229.0`** | **`6,849.3`** | `—` | `26.14` | `None` | `3` | `9.54e-7` | `19.39 h` (`$76.59`) | `1.18×` |
| `optB_bs2048_cadence4_pms1024` (`hnm=4`, `aux=4`) | `2048` | `10:1` | `1,503.2` | `0.0` | `4,328.8` | **`5,832.0`** | `100.4` (`0.0`) | `54.83` | `None` | **`0`** | `—` | `8.26 h` (`$32.61`) | `2.77×` |
| `optC_collated_bs2048_cadence4_pms1024` (`hnm=4`, `aux=4`) | `2048` | `10:1` | `1,236.4` | `626.8` | `3,570.9` | **`4,891.8`** | `110.2` (`0.0`) | `53.21` | `None` | **`0`** | `1.19e-6` | `6.92 h` (`$27.35`) | `3.30×` |
| `optB_bs4096_cadence4_pms2048` (`hnm=4`, `aux=4`) | `4096` | `10:1` | `1,998.9` | `0.0` | `8,467.4` | **`10,466.4`** | `185.2` (`0.0`) | `54.49` | `OOM → 12,049` | `7` | `—` | `7.41 h` (`$29.26`) | `3.09×` |
| `optC_collated_bs4096_cadence4_pms2048` (`hnm=4`, `aux=4`) | `4096` | `10:1` | `1,580.7` | `684.4` | `8,307.5` | **`10,057.6`** | `177.0` (`0.0`) | `52.77` | `OOM → 12,049` | `3` | `3.81e-6` | `7.12 h` (`$28.12`) | `3.21×` |
| `optD_sb50x_bs1024_matched` (`aux=1`, `bank=56`) | `1024` | **`50:1`** | **`0.0`** | `315.6` | `2,733.1` | **`2,733.1`** | `—` | `31.11` | **`None`** | **`0`** | `3.81e-6` | **`7.74 h` (`$30.56`)** | **`2.96×`** |
| `optD_sb50x_bs2048_cadence4_pms1024` (`aux=4`, `bank=56`) | `2048` | **`50:1`** | **`0.0`** | `476.4` | `3,839.7` | **`3,839.7`** | `187.3` (`0.0`) | **`30.35`** | **`None`** | `3` | **`9.54e-7`** | **`5.44 h` (`$21.47`)** | **`4.21×`** |
| **`optD_sb50x_bs4096_cadence4_pms2048`** (`aux=4`, `bank=56`) | **`4096`** | **`50:1`** | **`0.0`** | `861.7` | **`4,665.6`** | **`4,665.6`** | `272.5` (`0.0`) | **`41.45`** | **`None` (single pass!)** | `2` | **`8.34e-7`** | **`3.30 h` (`$13.04`)** | **`6.93×`** |

**Key Findings from Live `H100!` Telemetry:**
1. **Synchronous GPU HNM was `61%` (`4.93s`) of `baseline_I0_bs1024`:** Replacing synchronous `select_hard_decoys_shared_bank` with Zero-Extra-Forward-Pass `HardDecoyReplayCache` + Async Shared-Bank `50:1` (`500` HLApollo-style rotating disjoint negative sets, shared-prefix `bank_size=56`, step-shared per-allele `k_hard=8`) eliminated `100%` of sync HNM (`0.0 ms`), hid `100%` of CPU collation + bank assembly asynchronously (`316–862 ms` behind `2.7–4.7s` GPU), and delivered **`5×` deeper negatives (`50:1` vs. `10:1`)** at **`6.93×` faster wall-clock and `6.93×` lower dollar cost per Class I epoch (`22.87h / $90.34 → 3.30h / $13.04`)**!
2. **Sublinear unique-pair scaling unlocks single-pass `bs=4096` without OOM:** Naive `10:1` decoys expanded `bs=4096` to `26,154` rows and OOM-split on `79.2 GB` H100. Shared-bank `50:1` deduplication held unique `(decoy, allele)` binding pairs to just `12,463` (`bs=1024`) → `14,986` (`bs=2048`) → **`17,697` (`bs=4096`)** while evaluating **`~98,300` effective negatives/step** (`15,704` replayed hard + `82,596` rotating proteome) in **`41.45 GB` VRAM** with `8.34e-7` exact parity!
3. **Also eliminated 65s startup stall:** Added `"digestion_enzyme"` as a native dictionary-encoded PyArrow summary column in `data/corpus_loader.py` so `2.05M`-row `bulk_proteomics_digests` stratification runs in `0.05s` instead of `65s` of Python `iter_dicts`.

---

## 3. 3-Way `bulk_ms_peptides.parquet` Biological Split, `#282` Chemistry / Conformer & Hitlist `v16` Readiness

| Component | Verified Outcome (`91/91` pytest passing across 9 suites; `ruff` + `ty --error-on-warning` 100% clean) |
|---|---|
| `LabDigestionHead` + 3-Way `bulk_ms_peptides` split (`models/lab_digestion.py`, `--separate-lab-digestion`) | Live `v15` (`verify_integrity=True`, `test_accessed=False`): **`2,048,019`** `bulk_proteomics_digests` (`grad_processing == 0.0`), **`209,132`** `mapp_proteasome_ms` (`grad_lab_digestion == 0.0`), **`78,963`** `ms1_detectability` (`72,852` pos / `6,111` neg, `grad_lab_digestion == grad_processing == 0.0`). |
| Async Shared-Bank `50:1` + Zero-Pass Replay (`training/shared_bank_negatives.py`, `--use-shared-bank-negatives`) | Exact `<1e-5` parity vs. independent `forward_batch` (both `use_erap=False` & `True`), `0` peptide overlap across consecutive rotating disjoint sets, zero-pass `HardDecoyReplayCache` updates verified, live positive grads across binding/processing/presentation/MS. |
| `#282` MS Chemistry Axes (`models/ms_assay.py`, `data/arrow_pool.py`, `models/presto_v8.py`) | Expanded `MS_ASSAY_AXES` `10 → 12`: added `"mixed"` to `alkylation_state` (removed `"mixed" → "unknown"` collapse) + `reduction_reagent` (`none/tcep/dtt/unknown`) + `alkylation_timing` (`none/lysis_only/post_elution/unknown`), with zero-init `strict=True` backward checkpoint compatibility (`0.0` drift on legacy checkpoints). |
| Hitlist `v16` `structural_registers.parquet` & Cysteine De-Biasing Gate (`data/hitlist_v2_loader.py`, `training/train_v8.py`) | Verified live `~/.hitlist/releases/v16` (`test_accessed=False`): `463` train / **`102` held-out validation** PDB complexes (`70` Class I, `32` Class II [`27` non-tethered], `0` I/L overlap, fail-closed `PermissionError` on `test`), `>500k` val RT + `>400k` val TIMS IM, `0` normalizer remapped rows; `evaluate_v8_cysteine_debiasing_gate` verified exact `0.0` `Pres` protocol invariance + 5-protocol `MS_Obs` readouts. |
| Pad-Masked `ConformerConvModule` (`models/encoders.py`, `--conformer-kernel-size 3\|5`) | Verified `<1e-5` exact invariance across `FixedBucketPadder` widths (`16` vs. `32`) and finite positive conv gradients. |
| Modal Volume `v16` Staging | All `13` `~/.hitlist/releases/v16` files (`1,261.5 MB`) + `protected_embargo_peptides.json.gz` (`483,034 B`) uploaded and **100% byte-verified (`14/14`)** at `presto-checkpoints/2026-12-28_hitlist-v16-open-release/`. |

---

## 4. Takeaway & Decision

- **Winner / Recommended Training Engine:** **`optD_sb50x` (`--use-tensor-collation --separate-lab-digestion --use-shared-bank-negatives --shared-bank-k-neg 50 --shared-bank-hard-k 8 --shared-bank-size 56 --shared-bank-disjoint-sets 500 --aux-every-k-steps 4`)** — delivers `5×` deeper rotating negatives (`50:1`) with `0 ms` synchronous GPU HNM at **`4.21×` (`bs=2048`, `5.44h/$21.47` per epoch)** to **`6.93×` (`bs=4096`, `3.30h/$13.04` per epoch)** speedup vs. Wave I baseline.
- **Next Step:** Launch the strict single-factor **Wave J Tier-1 Comparative Screen on Hitlist `v16`** comparing `10:1` (`J0`) vs. `50:1` (`J1`) vs. `64:1` (`J2`) vs. `Conformer k=3/5` (`J3`/`J4`) vs. `L_15M` (`J5`) vs. proven Wave-I biological winners (`J6`) vs. full-epoch `bs=4096` (`J7`).
