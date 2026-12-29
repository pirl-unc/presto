# Positional Encoding & Core-Relative Coordinates — 250-Step Single-Factor Ablations (2026-12-29)

- **Experiment ID:** `2026-12-29_1745_antigravity_pos-enc-core-rel-250step`
- **Date:** 2026-12-29
- **Agent / Model:** Antigravity
- **GCP Storage (Consolidated Unified Bucket):** `gs://presto-experiments-357760984037/runs/2026-12-29_1745_antigravity_pos-enc-core-rel-250step/`
- **Requested Hardware:** `1× NVIDIA H100 80GB HBM3` (`a3-highgpu-1g`, `FLEX_START`, `us-central1`, `2h` hard auto-delete cap)
- **Dataset & Curation Contract:** Rebuilt native Hitlist `v16` (20 streams, `inferred_panel_censoring` on train `pmhc_assays`, `expanded_stability_val.parquet` `1,614` rows, `v16` `0%`-overlap Class II BA `1,219` rows, Large-N SA/MA elution, `test_accessed = False`, UNC NUT strictly sealed).
- **Training Contract:** `250` steps × `bs=4096`, `eval_every=250`, `50:1` shared-bank negatives, `CompositeMuonAdamW` (`lr=8e-4`, WSD), `G1` (`sliding_softpocket_fixed`, `M_5.3M` preset), competitive Langmuir/Hill presentation loading (`--presentation-binding-model langmuir_occupancy`), `--separate-nk-head`, `MSAssayLayer`.

## Tested Single-Factor Conditions

| Arm | Single Factor Changed vs. `P0` | Hypothesis / Target Strata |
|---|---|---|
| `P0` | Anchor (`L0` exact recipe at 250 steps) | Reference baseline |
| `P1` | `--sequence-pos-encoding rope` | Shift-equivariant 1D RoPE in `SequenceEncoder`; terminus `DualTerminusEncoder` ONLY on closed Class I binding & `ms_backbone` (exact `0.0` on open Class II) |
| `P2` | `--core-relative-pfr-pos` | Explicit `P-1, P-2, P-3+, P10, P11, P12+` core-relative flank slots in `PFRGrooveRimAttention` |
| `P3` | `--register-preserving-presentation` | Carry top-4 per-register core-relative vectors + per-register affinity into Stage 3 grand-canonical Langmuir/Hill & HLA-DM editing before register pooling |
| `P4` | `--core-relative-recognition` | Exact posterior-expected 20-slot + 5-continuous core-relative coordinates on detached peptide states feeding `nk_pep_attn` and `tcr_pep_attn` (100% upstream-isolated) |

## Reproducibility
- Launcher: `reproduce/launch_gcp.py` / `reproduce/launch.sh`
- Frozen config: `reproduce/launch.json`
- Status: Launching on GCP Flex-Start H100s; results & `#289` peptide-family panel evaluation will be filled on completion.
