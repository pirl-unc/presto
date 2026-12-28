# Register decisions and numerical precision on frozen Wave G models

2026-12-28 · Codex (GPT-6) · [Plan](../agents/codex/plans/2026-12-28_register-decoding-and-precision.md) · [Run manifest](reproduce/launch.json)

**Keep G1 fixed sliding with flanks and retain the full register distribution.** The monotone G3 alignment also recovers all 12 filtered Class II starts. Its native span formatter has a fixed-width limitation. Endpoint decoding deserves a separate study before changing production. The filtered set contains only seven distinct cores, which makes strong architecture claims premature.

## Inputs and controls

- [Wave G](../2026-12-25_1415_antigravity_v9-wave-g-binding-interfaces/README.md) supplied G0–G4 last checkpoints under `/tmp/presto_wave_g_raw/G{0..4}/last.pt`. Load state strictly, apply the EMA shadow when present, then freeze. Original V14 training used 1,500 steps at batch 1,024 and seed 42. See that report for source corpus, optimization, FAMO weights, and prior teacher comparisons. No pretraining, supervised updates, loss reweighting or teacher inputs here. Different checkpoints vary in capacity and architecture. The readout comparisons use the very same posterior within each model.
- Hitlist v16 `~/.hitlist/releases/v16/structural_registers.parquet`, split validation only, 32 Class II and 70 Class I records. No canonical TEST or blind cohort scoring during model selection (`test_accessed=false`). Inputs use the repository's structural validation helper and peptide-delivery context. The placeholder Kd is ignored. Structural core start and reported span are the only measured targets. No censored rows, assay regression, concentration threshold classification or affinity loss here.
- Exclude Class II records sharing PDB ID (17), full peptide (20) or reference core (20) with the 151 training records in `artifacts/2026-12-25_presto-v14-unified/crystal-registers-v41.jsonl.gz`. Collapse I/L in both sequence comparisons. The union excludes 20 and leaves 12 rows, 10 PDB IDs and seven unique I/L-collapsed cores. Seven rows are untethered. Other legacy training overlap remains possible. All results are retrospective.
- FP32 and CPU BF16 autocast use the same rows in the same order with batch 16, one thread and no gradients. FP32 scoring times below are single-pass observations, including data handling and checks. Loading checkpoints is excluded. CPU autocast timings do not predict H100 throughput. No Modal GPU, spend or checkpoint writes.
- The stress test adds five random canonical residues to one end at a time using Python Random(42), preserving order across arms. The target is the original start shifted by the length of the N-terminal addition. Success measures retention of that frame. No experimental labels exist for the extensions.

## Validation and sensitivity

Class II exact start counts use the highest probability span. Start NLL is the mean negative natural logarithm of total mass on the annotated start, floored at 1e-30. Top three ranks distinct starts by mass. The two extension columns show frame retention among the 12 filtered rows. Class I requires both endpoints.

| Wave G model | II all /32 | II filtered /12 | II untethered filtered /7 | II top three /12 | Filtered NLL | +5 N /12 | +5 C /12 | I full span /70 | CPU seconds FP32 / BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G0 sliding | 31 | 11 | 6 | 12 | 0.149 | 10 | 11 | 69 | 0.62 / 5.28 |
| G1 fixed sliding with flanks | 32 | 12 | 7 | 12 | 0.176 | 11 | 10 | 69 | 1.38 / 5.36 |
| G2 bidirectional sliding | 30 | 10 | 7 | 12 | 0.334 | 8 | 8 | 69 | 0.78 / 7.37 |
| G3 Pairformer with monotone DP | 32 | 12 | 7 | 12 | 0.053 | 8 | 9 | 50 | 1.05 / 8.77 |
| G4 Pairformer with Sinkhorn | 31 | 11 | 6 | 11 | 0.844 | 7 | 11 | 50 | 0.88 / 8.09 |

The exact-count differences from G1 all include zero in 4,000 paired bootstrap resamples by reference core. In particular the G3–G1 interval collapses to zero because both got every filtered start right. That cannot establish equal population accuracy. The earlier Wave G 244-row teacher comparison ranks G2 highest on agreement, a separate outcome from measured structure.

### What to do with the register distribution

On filtered Class II, the most probable span, highest summed probability by start, posterior median start and best nine-residue span all gave the same counts per architecture. The centered nine-residue baseline got 5/12. For G1, the native choice retained 21/24 frames across the two extension conditions, compared with 16/24 for the median and 4/24 for centering. There is no evidence here to discard non-nine-residue candidates during training. These are readouts of frozen models. No dynamic convolution model was trained.

G3 and G4 report P1 distributions with width min(9, length). The formatter can represent only 50/70 annotated Class I spans. An exploratory decoder maximized the product of marginal P1 and P9 probabilities over the same admissible spans used by G1. This heuristic disregards dependence between endpoints. For G3 it recovered 69/70 full Class I spans and 11/12 filtered Class II spans, including all 12 starts. G4 recovered only 24/70 and 6/12. An exact joint endpoint posterior is a useful follow-up for G3. The production readout remains unchanged.

### Numerical checks

All 510 native span calls matched between CPU BF16 autocast and FP32, both before and after the precision changes. FP32 register predictions matched the previous revision exactly. The largest absolute change in start probability versus FP32 after the change was 0.00515 or less. For G1 it grew from 0.00207 to 0.00448. The largest raw probability sum error was below 2.1e-7. No nonfinite values appeared in the checked register tensors. The archived J0 and early J1 telemetry contained 2,158 numeric loss and gradient-norm readings across 102 records, all finite. This is sampled historical evidence. The live CUDA kernels and long-run stability after the patch remain unverified.

The G1 core residual entering normalization stayed BF16 after casting the small slot embedding, down from FP32. The posterior-weighted latent now accumulates in FP32 before a single cast back. Scalar losses retain FP32. The unscaled trainer checks total loss and gradient norm before applying an update. The precision regression tests exercise checkpointed backward and inject nonfinite losses and gradients.

## Reproduction and artifacts

Run `experiments/2026-12-28_0818_codex_register-decoding-and-precision/reproduce/launch.sh` at 2420f257 with the bundled analysis files, the shared Python environment (PyTorch 2.16.0), and local checkpoints matching the recorded hashes. The script sets OMP_NUM_THREADS=1 and the local Presto and Hitlist import paths. The worktree held other changes, with no diff in tracked model, data, inference, trainer or runner code. The [original CPU pass](results/baseline/launch.json) at 9672bbeb used [baseline.py](reproduce/source/baseline.py) in place of code/evaluate.py and omitted the later endpoint and extension diagnostics. Keep that checkout separate to avoid overwriting results. The original script is also preserved under reproduce/source. The later launch metadata includes timing and tensor dtype traces by head.

- [Validation rows and per-model posteriors](results/predictions.json), [metrics and paired intervals](results/metrics.json), [original predictions](results/baseline/predictions.json)
- [Extension predictions](results/extension_predictions.json) and [frame retention](results/extension_summary.json)
- [Endpoint results](results/endpoints.json) in validation record order
- [Archived telemetry summary](results/wave_j_telemetry.json) from [Wave J](../2026-12-28_0520_antigravity_v9-wave-j-v16-tier1-screen/results/) J0 and J1_v3_pre_fix_500. Coverage reflects files available at analysis time.
