# Presto V9 Pure-Track EM-Boltzmann Register & Lean-Encoder Fast Screen (`P1`–`P4`)

- **Experiment ID:** `2026-12-23_2000_antigravity_v9-pure-em-register-and-lean-encoder`
- **Date:** 2026-12-23
- **Agent / Model:** Antigravity (`claude`)
- **Branch / Commit:** `feat/v9-generalizing-v13` @ `ded5a595` (after zero-math naming hygiene `2e7d5912`)
- **Tier:** Tier 1 — Fast Screen (`M_5.3M`, `1,500` steps, `bs=512`, `seed=42`, Modal `H100!`)
- **Hardware Contract:** Requested `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB`)
- **Dataset & Embargo Contract:**
  - Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), `mhcseqs==2.63.0`
  - **100% Pure wet-lab track (ZERO external teachers, ZERO inference sidecars, ZERO `run_id` tables)**
  - Canonical `TEST` strictly sealed (`test_accessed = False`); held-out `VAL` + unseen-study RT (`sarkizova_2020_monoallelic_hla1`) + cross-species (Cattle, Chicken BLB, Pig) + PDB crystal register controls (`orig/+5N/+5C`)

## 1. Scientific Motivation (Forensics on `R5_synth_R1_R2` `94.8%`)

CPU forensics on `R5_synth_R1_R2` (`94.8%` Mean % SoTA (6), pure wet-lab record) exposed two exact bugs in raw `coupled_boltzmann_kd`:
1. **Smoking Gun A — `open_p` hijack & `0.818` ceiling:** Raw `boltzmann_fe = -logsumexp(-beta * (e_pocket - 0.25 * e_geom)) / beta` has `∂F/∂kappa_n = +0.25 * E_w[oh_n] >= 0` and `∂F/∂beta = +H(w)/beta^2 >= 0`, incentivizing Class I grooves to open (`open_p: 0.000 -> 0.547`) and flattening `beta_p`, costing `R5` `-4.9 pp` on `IC50 I` (`96.3%` vs `R6 101.2%`) and leaking Class II assay offsets onto Class I. In addition, `open_n = sigmoid(1.5 - softplus(kappa_n_raw))` hard-capped Class II openness at `0.818`.
2. **Smoking Gun B — Multi-register decoy entropy bias (`+0.433 log10(nM)` Class II shift, `1:999 II = 48.3%`):** Raw `F = E_w[e] - (1/beta) H(w)` gives flat multi-register Class II decoys a free `-(1/beta) log(7)` binding bonus.
3. **Exact Fix (`boltzmann_em_energy=True`):** Replace raw `-lse/beta` with exact EM expected pocket energy `E_em = sum_r sg(w_r) * e_pocket_r` (identical EM weight `w_r` on pocket chemistry, exact `0.0` gradient leak into `beta_p` and `e_geom`, exact `0.0` decoy entropy shift) + uncapped `open_n = sigmoid(-kappa_n_raw)` (`~0.03` Class I vs `~0.95` Class II).
4. **Lean Aligned Encoder (`use_lean_aligned_encoder=True`):** Replace the `3.16M` 4-layer raw MHC/auxiliary Transformer with a compact 2-layer Transformer (`~1.06M`) strictly for short peptides & TCR α/β chains + an $O(L)$ `ProteinPoolCNN` (`~135k`) for MHC domain summaries, stalks, immune receptors, proteases, cytokines, and APM perturbations (`~1.97M` fewer params).

## 2. Tested Arms (Strict Single-Factor Ladder, `1,500` steps, `seed=42`)

| Arm | Run Name | Groove Tier | Single Factor Varied | Anchor |
|---|---|---|---|---|
| `P1` | `P1_em_boltz_core72_s42` | `groove_core` (72 aa) | `boltzmann_em_energy=True` | vs `R5_synth_R1_R2` (`94.8%`) |
| `P2` | `P2_em_boltz_pinned_ent_s42` | `groove_core` (72 aa) | `+ binder_reg_entropy_weight=0.025 (start_frac=0.35)` | vs `P1` |
| `P3` | `P3_em_boltz_bg87_rim13_s42` | `binding_groove` (87 aa) + `Q5` 13-slot rim | Synthesis of `P1` + proven `R7` (`87 + 13` rim) | vs `P1` & `R7` |
| `P4` | `P4_lean_encoder_bg87_s42` | `binding_groove` (87 aa) + `Q5` 13-slot rim | `+ use_lean_aligned_encoder=True` (`-1.97M` params) | vs `P3` |

## 3. Reproducibility

- Launch script: `reproduce/launch.sh` -> `reproduce/source/run_modal_v9_pure_screen.py`
- Launch metadata: `reproduce/launch.json`

## 4. Results

*Status: Launching on Modal `H100!`. Metrics, per-example `.npz` prediction dumps, register accuracy, cross-species breakdown, and paired bootstrap 95% CIs will be populated on closeout.*
