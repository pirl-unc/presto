# NetMHCpan 4.2 (`4.2c` / `4.2e` / `4.2f`) & NetMHCIIpan 4.3 (`4.3b` / `4.3h` / `4.3k`) Patch-Release & Flanking-Context SoTA Benchmark

- **Experiment ID:** `2026-12-30_1100_antigravity_netmhc-patch-and-flank-sota`
- **Date:** 2026-12-30
- **Agent:** Antigravity
- **Hardware Contract:** `1× c2-standard-60` (60 vCPUs, 240 GB RAM, GCP Spot Linux x86_64, `us-central1`, `--max-run-duration=3600s`, `DELETE` on termination) — 100% remote compute (zero local Mac CPU/RAM load, zero Docker/Rosetta emulation).
- **Dataset Contract:** Hitlist `v17` (`schema_version = 10`, `test_accessed = False`) + `#289` disjoint peptide-family panel + Codex `676`-row mutually-filtered Class II panel.

## Goal
Quantify (1) whether DTU's patch releases (`NetMHCpan 4.2c → 4.2e → 4.2f`, `NetMHCIIpan 4.3b → 4.3h → 4.3k`) materially change predictions on strictly mutually-disjoint validation panels, (2) how much source-protein flanking context (`-context`) helps or hurts each patch release (especially before vs. after DTU's context training-data fix in `4.2e` and `4.3k`), and (3) whether any patch/flank combination establishes a new External SoTA vs. `BigMHC_EL`, `MHCflurry 2.5 Pres`, and our prior pinned Dec 29 baselines.

## Reproducibility
- Dry-run preflight: `./reproduce/launch.sh`
- Launch remote 60-vCPU GCP Spot worker: `./reproduce/launch.sh --launch`
- Status: **PREPARING / LAUNCHING**
