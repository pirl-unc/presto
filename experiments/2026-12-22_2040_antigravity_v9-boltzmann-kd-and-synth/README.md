# 2026-12-22_2040 — Presto V9 Tier-1 Fast Screen: Coupled Boltzmann Free-Energy `Kd` (`F7` & `F7m`)

## Mechanistic Hypothesis
Track 1 (`PrestoV6` / `B1`–`B2`, `100%` Class II `1:99`) computes binding affinity as the physical Boltzmann partition function over sliding registers:
$$\log_{10} K_d = -\frac{1}{\beta} \operatorname{logsumexp}_r (-\beta \cdot e_r)$$
so every gradient on `log10_kd` (from `IC50`/`Kd`/`EC50`, Class II elution `1:99`, and `AlleleSwap`) delivers exact first-order EM gradients $\frac{\partial \log_{10} K_d}{\partial e_r} = w_r$ directly into each register's pocket energy head.

In Track 2 (`PrestoV8`), `_SlidingRegisterBindingHead.forward` computed `_, reg_w = _segment_logsumexp_and_softmax(-beta * e_cand, ...)` — discarding the partition function and predicting `Kd` solely from the register-averaged vector `z_bind = Σ reg_w * z_cand`. Because softmax is shift-invariant, `cand_energy_head.bias` received literally `0.0` gradient, and on Class II 15–20-mers (7–12 uniform initial registers, `kappa≈0.05`) register discovery suffered severe EM gradient dilution.

Enabling `coupled_boltzmann_kd=True` (`boltzmann_kd_residual_bound=0.75`) adds `boltzmann_fe = -lse_neg / beta` directly into `log10_kd` with a bounded residual (`±0.75 log10(nM)`) from `readout(z_bind)`, with **zero extra parameters, zero extra FLOPs, zero class labels, and `<1e-5` `forward_batch`/`predict_panel` parity**.

## Tested Arms (Two Strict Single-Factor Ablations)
| Arm | Frozen Anchor | Single Factor Changed | Hardware |
|---|---|---|---|
| `F7_boltzmann_kd` | `F0_anchor_surface100` | `+ coupled_boltzmann_kd=True (res_bound=0.75)` | GCP Spot `a2-highgpu-1g` (`us-central1-c`) |
| `F7m_boltzmann_diverse_muon` | `F6_diverse_muon` | `+ coupled_boltzmann_kd=True (res_bound=0.75)` | GCP Spot `a2-highgpu-1g` (`us-central1-c`) |

## Dataset & Embargo Contract
- **Corpus:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`)
- **MHC Alignment:** `mhcseqs==2.63.0` (`imgt_surface100`, 100 zero-overflow pan-class slots)
- **Test Embargo:** `test_accessed = False` (sealed canonical `TEST`)
- **Generalization:** Standalone generalizing model; zero `run_id` tables, zero inference sidecars, zero runtime provenance enrichment.

## Status
- Launched `2026-12-22 20:45 EST` on GCP Spot A100-40GB (`us-central1-c`, `--auto-resume`, `--max-run-duration=7h`, `--instance-termination-action=DELETE`, `--poweroff-when-done`).
- Results, per-example `.npz` forensics, and paired bootstrap 95% CIs vs `F0` and `F6` will be populated upon Step 1,500 completion.
