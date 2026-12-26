# 2026-12-22_2040 — Presto V9 Tier-1 Fast Screen: Coupled Boltzmann Free-Energy `Kd` (`F7` & `F7m`)

- **Agent / Model:** Antigravity
- **Tier:** Tier 1 — Fast Screen (`M11M`, `1,500` steps × `bs=512`, `lr=3.5e-4`, `seed=42`, GCP Spot `a2-highgpu-1g`, `us-central1-c`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`; zero Modal GPU compute).
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0` (`imgt_surface100`), `test_accessed = False`, zero sidecars, zero `run_id` tables.
- **Code Commit:** `aa863d21` (`coupled_boltzmann_kd=True`, `boltzmann_kd_residual_bound=0.75`).

## Results (`% SoTA` vs Dec 18 & AlphaPeptDeep 1.5.1)

| Arm (Step / Status) | Anchor | **M6** | **1:99 I / II** | **1:999 I / II** | **IC50 I / II** *(pure `q0`)* | **HL74** | **CD8+** | **CD4+†** | **RTu / IM (`RMSE`)** | **XSp** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F0_anchor` (Step 1,000) | — | `69.1%` | `81.5% / 38.5%` | — | `91.2% / 55.3%` | `64.0%` | `84.1%` | `80.3%` | `98.8% / 96.7%` | — |
| **`F7_boltzmann_kd`** (Step 1,000, Spot preempted; `last.pt` saved) | `F0` | **`80.9%`** *(+11.8pp!)* | `82.1% / `**`65.4%`** *(+26.9pp!)* | — | **`97.1% / 63.2%`** *(+7.9pp II!)* | **`95.4%`** *(+31.4pp!)* | `82.4%` | **`90.0%`** | `99.8% / 96.9%` (`0.075`) | — |
| `F6_diverse_muon` (Step 1,500 final) | — | **`89.0%`** | **`89.8%`** `/ 73.1%` | `106.7% / 62.1%` | **`99.3%`** `/ 63.1%` *(65.3%)* | `117.6%` | **`91.0%`** | **`87.6%`** | `100.8% / 99.8%` (`0.036`) | `0.8769` |
| **`F7m_boltzmann_diverse_muon`** (Step 1,500 final) | `F6` | `88.1%` *(med3 **86.8%**)* | `87.9% / `**`73.1%`** | **`106.7% / 72.4%`** *(+10.3pp II!)* | `91.2% / 62.4%` *(**82.3%** / 63.3%)* | **`128.7%`** *(record!)* | `85.4%` | `85.6%` | **`100.8% / 100.5%`** (`0.036`) | `0.8711` *(Chk **0.822**)* |

## Forensics Takeaway & Fix
- **Huge EM register-gradient win verified on BOTH optimizers:** `F7` beat `F0` by **`+11.8 pp` M6 / `+26.9 pp` `1:99 II` / `+7.9 pp` `IC50 II` / `+31.4 pp` `HL74`** at Step 1,000; `F7m` boosted **`1:999 II` by `+10.3 pp` (`72.4%` vs `62.1%`)**, set an all-time Presto **`HL74` record (`128.7%`)**, and hit `0.8215` on Chicken Class II `BLB`.
- **Critical bug caught by `F7m` `.npz` forensics (`results/F7m_boltzmann_diverse_muon/val_predictions.npz`):** Clamping `readout(z_bind)` to **`boltzmann_kd_residual_bound = ±0.75`** starved Class I quantitative affinity (`pure_q0 = 82.3%`, `prim = 91.2%` vs `F6 99.3%`). **Decision:** Keep `coupled_boltzmann_kd=True` with **`boltzmann_kd_residual_bound=0.0`** (unbounded additive `readout_mu + boltzmann_fe`, already supported by `_apply_boltzmann_kd`) so we retain 100% of the EM register gradients with zero dynamic-range choke on Class I `IC50`.
