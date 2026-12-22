# 2026-12-22 · Presto V9 Forensics-Driven Tier-1 Fast Screen (`mhcseqs==2.63.0`, `F0`–`F3`)

- **Agent / Model:** Antigravity (Claude)
- **Tier:** Tier 1 — Fast Screen (`M11M`, `1,500` steps, `~$6–$7/arm` on GCP Spot `a2-highgpu-1g` A100-40GB, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`)
- **Dataset:** Hitlist v13 (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`, `test_accessed = False`, zero sidecars, zero `run_id` tables, zero Modal GPU compute.
- **Design Spec:** [2026-12-22_v9-forensics-fast-screen.md](../agents/claude/plans/2026-12-22_v9-forensics-fast-screen.md)
- **Runner:** [code/run_gcp_v9_fast_screen.py](code/run_gcp_v9_fast_screen.py)
- **Reproducibility Bundle:** [reproduce/launch.sh](reproduce/launch.sh), [reproduce/launch.json](reproduce/launch.json)

## Arms (Strict 1-Factor Ablations Against Frozen Anchor `F0`)
1. **`F0_anchor_surface100`**: Clean `mhcseqs==2.63.0` `imgt_surface100` anchor (`direct_pocket_bilinear=True`, fixed `tcell_proto_emb` L2 `0.02`, `allele_swap=0.05`, `boost_cls2_ba=False`, `surface_only` fast decoys, `auto_resume=True`).
2. **`F1_core72`**: `F0` with `groove_grid_mode="imgt_core72"` only.
3. **`F2_topopres`**: `F0` with `topology_split_presentation=True`, `pres_wt_delta_bound_open=0.35` only (targets Smoking Gun #2: inverted Class II `c_delta_wt` / shared `pres_kd_slope`).
4. **`F3_cleanfluor`**: `F0` with `topology_gated_aff_offset=True`, `aff_fluor_open_bound=0.5`, `aff_offset_l2_weight=0.02` only (targets Smoking Gun #1: `+1.96 log10(nM)` Class II fluorescence IC50 offset saturation).

## Status
Launched 2026-12-22 on GCP Spot A100-40GB VMs (`presto-v9-f0`..`presto-v9-f3`). Results, per-example `val_predictions.npz` dumps, paired bootstrap 95% CIs, and `experiment_log.md` closeout will be written here upon completion.
