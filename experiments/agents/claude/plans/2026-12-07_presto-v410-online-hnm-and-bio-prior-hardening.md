# Presto v4.10 Prospective Spec — Online Self-Mined Hard-Negative OTF, Biological-Prior Yield Hardening & Continued `#186` Monotone Polish

- **Date:** `2026-12-07`
- **Agent:** Antigravity (Gemini)
- **Branch:** `presto-v410` (cut from clean `main` commit `13753215`, post-`v4.9` merge)
- **Canonical TEST Status:** **`test_accessed = False`** (strictly sealed; held-out validation only until all macro external SoTA targets are cleared on held-out VAL).
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, `79.19 GB` VRAM, `bf16=True`).

---

## 1. Scientific Motivation (Exact Gaps Remaining After Presto v4.9)

After `v4.9` (`2026-12-06_1435_antigravity_presto-v49-maxdata-bio-priors-topology`), Presto beats external SoTA on:
- **Class I `1:99` Pres PPV:** `0.5367` (`v4.9-Ens3`) vs NetMHCpan 4.2 (`0.5162`, `+0.0205`) & MHCflurry 2.3 (`0.5051`, `+0.0316`)
- **Class II `1:999` Pres PPV:** `0.2667` (`Ens4`/`B3`) / `0.2583` (`B2`/`Ens2`) / `0.2500` (`Ens3`) vs NetMHCIIpan 4.3 (`0.2417`, `+0.0083` to `+0.0250`)
- **Exact `IC50 I` (`n=169`):** `0.8116` vs MHCflurry 2.3 (`0.7794`, `+0.0322`) & NetMHCpan 4.2 (`0.7584`, `+0.0532`)
- **Rank-Matched Processing II:** `0.6490–0.6663` vs NetMHCIIpan 4.3 (`0.5830`)
- **Purified Class I `half_life` (`n=498`):** jumped `+0.074` (`0.491 → 0.5654` on `B2`, `0.5622` `Ens3`).

Only **two macro presentation gaps** and **two biological-prior probe defects** remain:
1. **Class I `1:999` Pres PPV (`0.1938` `Ens3` / `0.2046` `B3` vs `0.2288–0.2321` SoTA, `-0.027` to `-0.038`):** Random `1:12` OTF proteome decoys draw a top-1% false-positive binder only `~12%` of the time, under-training the extreme `1:999` upper tail that determines top-`N_pos` precision against 999 decoys.
2. **Class II `1:99` Pres PPV (`0.4000` `Ens3` / `0.4083` `B4` vs `0.4333` NetMHCIIpan 4.3, `-0.025` to `-0.033`):** Despite beating NetMHCIIpan at `1:999` (`0.2667`), single-seed `1:99` still needs sharper discrimination against near-miss `13–19`-mer proteome binders.
3. **Biological-prior probes (`B2M_KO`, `IFNG`):** In `v4.9`, `4/4` arms passed exact zero `B2M_KO → Cls II`, negative `TAP1_KO` & `CIITA_KO`, positive `HLA-DOA_KO`, and strong positive `HLA-DM` transduction (`+0.31..+0.55`). However:
   - `dPres_I_B2M_KO` was slightly positive in `B1/B2/B3` (`+0.035..+0.111`, only `-0.013` in `B4`) and `TAP2_KO` was `+0.112` in `B3` because `HarmonizedAPCState.discrete_mono_sign` did not include `intervention:*` columns and `self.encoder` bypassed the zero-initialized monotone gate.
   - `dPres_I_IFNG` (`-0.15..-0.35`) and `dPres_II_IFNG` (`-0.29..-0.81`) were negative because per-row BCE with equal decoy ratios erases total surface-yield elevation in `IFNG`-treated cohorts, letting `cytokine:IFNG:present` absorb a negative baseline intercept.

---

## 2. Three Technical Upgrades in Presto v4.10

### 2.1 Online Self-Mined Hard-Negative OTF (`training/on_the_fly_decoys.py` + `training/modular.py` + `training/modular_controls.py` + `training/modular_run.py`)
- **Zero external teacher, zero leakage (`test_accessed = False`):** Strictly respects `excluded_il_keys` (all observed MS ligands) and `protected_il_keys` (all VAL + sealed TEST peptides & 8-mers).
- **Mechanism:**
  - New opt-in OTF config fields (all default `0` / disabled for 100% legacy parity):
    - `hard_pool_size: int = 0` (e.g., `40` or `48` candidate proteome decoys per elution positive, sampled on CPU using the exact same `class1_lengths` / `class2_core_fraction` / `flank_len` contract).
    - `k_hard: int = 0` (e.g., `4` or `6` highest-scoring decoys kept per positive from the `hard_pool_size` pool).
    - `hard_negative_weight: float = 1.0` (e.g., `0.75`, guarding against the rare `~0.5%` unmeasured true-ligand false negative in a 40-peptide pool).
    - `hard_skip_top: int = 0` (optional skip of the single rank-0 candidate if desired; default `0`, controlled via `hard_negative_weight=0.75`).
  - **Execution inside `train_step` (before gradient-bearing forward):**
    1. For every elution positive in the batch (respecting `target_sources`), sample `hard_pool_size` candidate decoys on CPU.
    2. Score candidates in `torch.no_grad()` + `bf16` autocast in chunks of `512` rows (`eval` dropout-off or fast inference pass using `elution_presentation` logit, `< 3 GB` extra VRAM, `~0.6–0.9 s/step` on `H100!`).
    3. Select the top-`k_hard` highest-scoring `elution_presentation` decoys per positive (tagged `background_method="hard_mined_proteome"` and scaled by `hard_negative_weight` in `observation_loss`).
    4. Append `k_hard` mined decoys alongside `k_uniform` random + `k_same_protein` same-protein decoys (`k_hard=4 + k_unif=4 + k_same=2 = 1:10` backward pass → `~55–62 GB` peak VRAM, safely inside `H100!` `79.2 GB`!).
    5. Log telemetry: mean score of selected hard negatives vs random negatives so we can monitor hard-tail margin sharpening directly.

### 2.2 Biological-Prior Yield Hardening (`models/apc_state.py` + `training/apc_contrasts.py` + `training/modular_controls.py` + `training/modular.py`)
1. **`models/apc_state.py` (`discrete_mono_sign`):** Extend `discrete_mono_sign` to also sign-constrain `family == "intervention"` for canonical positive/inhibitory APM genes (`knockout:<pos> → -1.0`, `knockdown:<pos> → -0.5`, `overexpression/transduction:<pos> → +0.5`, reversed for `INHIBITORY_APM_GENES` `HLA-DO/USP7`). Zero-initialized `discrete_mono_raw` preserves exact step-0 warm-start parity!
2. **Explicit Biological-Prior Yield Anchor Loss (`bio_prior_anchor_weight: float = 0.0`, enabled at `0.05` in `v4.10`):**
   - Lightweight step-level loss (`< 5 ms/step`, 2 sampled Class I + 2 sampled Class II positive elution rows from the current batch, gradients flowing **strictly into `apm_state`**, zero gradient into `binding`/`affinity`/`encoder` by detaching non-APC terms or evaluating `apm_state` supply delta directly):
     - Class I: `B2M` lost `< WT - 0.5`, `TAP1` lost `< WT - 0.5`, `TAP2` lost `< WT - 0.5`, `IFNG` present `> WT + 0.15` (mean surface yield).
     - Class II: `CIITA` lost `< WT - 0.5`, `HLA-DOA` lost `> WT + 0.15`, `transduction:HLA-DM` present `> WT + 0.25`, `IFNG` present `> WT + 0.15`.
   - Uses hinge loss `F.relu(margin - sign * (supply_perturbed - supply_wt))`, directly teaching `apm_state` the biological total-yield direction that equal-ratio per-row BCE cannot observe while preserving full peptide-specific immunoproteasome/ERAP/DM selectivity!

### 2.3 Default `groove_topology_embedding=True` (`models/defaults.py`)
- Flip `groove_topology_embedding: bool = True` as the default in `default_model_config()` (`models/defaults.py`), reflecting `v4.9`'s clean `B2 > B1` ablation win (`+0.0250` Class II `1:999`, 7/7 checkpoints Class I `1:99`, `+0.0075` `half_life`, `+0.0125` RM Proc I). (`PrestoConfig.groove_topology_embedding` stays `False` by default so legacy checkpoints & `test_staged_elution.py` remain 100% unchanged!)

---

## 3. Experimental Design (`4` Parallel Detached `H100!` Arms, `3,500` Steps × `bs=192`, `lr=1.0e-4`)

Corpus: verified embargo-clean max-data `hitlist 2.81.0` + `mhcseqs 2.49.0` + `netmhcstabpan` (`6.22M` rows, `presto-checkpoints:/2026-12-06_full-hitlist281-maxdata-parquet/`, `test_accessed = False`).

| Arm | Seed | Warm-Start Parent (`v4.9`) | `assay_head_mode` | OTF Decoys (`pool → hard`, `rand`, `same`) | `hard_w` | `bio_anchor` | `untyped` | Hypothesis Tested |
|---|---:|---|---|---|---|---:|---:|---|
| `C1_ctrl_bioanchor_fromB4` | 42 | `v4.9 B4` | `nonlinear` | `0 → 0`, `10`, `2` (`1:12` random) | — | `0.05` | `0.02` | Clean no-HNM control + verifies 9/9 bio-prior signs |
| `C2_hnm40_k4_fromB4` | 43 | `v4.9 B4` | `nonlinear` | **`40 → 4`**, `4`, `2` (`1:10` bwd, `1:42` eff.) | `0.75` | `0.05` | `0.02` | Clean 1-variable Online HNM test (`C2` vs `C1`) |
| `C3_hnm48_k6_fromB2` | 44 | `v4.9 B2` | `nonlinear` | **`48 → 6`**, `4`, `2` (`1:12` bwd, `1:50` eff.) | `0.75` | `0.05` | `0.00` | Deeper Online HNM + `B2` lineage diversity (`HL`/`RM I`) |
| `C4_hnm40_k4_mono186_fromB3` | 45 | `v4.9 B3` | **`monotone_calibrated`** | **`40 → 4`**, `4`, `2` (`1:10` bwd, `1:42` eff.) | `0.75` | `0.05` | `0.00` | Continued `#186` head convergence + HNM (`1:999` I & II) |

---

## 4. Verification & Closeout Criteria
- Unit tests (`tests/test_v410_hnm_and_bio_anchors.py`):
  1. Online HNM selects exact top-`k_hard` highest-scoring decoys per positive without mutating gradients during screening, strictly excluding `excluded_il_keys` & `protected_il_keys`, and applies `hard_negative_weight` only to `hard_mined_proteome` rows.
  2. `discrete_mono_sign` covers both `component:*` and `intervention:*` with exact `0.0` step-0 warm-start perturbation.
  3. `bio_prior_anchor_loss` strictly updates `apm_state` parameters with **exact `0.0` gradient** into `binding`/`affinity`/`encoder` and drives all 9 biological-prior probe signs cleanly on a mini training loop.
  4. Full `./lint.sh` (core + tests) and `pytest -q tests/` green before launching Modal runs.
- Held-out VAL targets (`test_accessed = False`):
  - **Class I `1:999`:** push from `0.1938` (`v4.9-Ens3`) / `0.2046` (`B3`) toward/past **`0.2288–0.2321`** (NetMHCpan 4.2 / MHCflurry 2.3)
  - **Class II `1:99`:** push from `0.4000–0.4083` toward/past **`0.4333`** (NetMHCIIpan 4.3) while holding/extending Class II `1:999 > 0.2500–0.2667`
  - **Bio-prior probes:** **9/9 PASS** across all 4 arms (including `dPres_I_B2M_KO < 0`, `dPres_I_TAP1/2_KO < 0`, `dPres_II_CIITA_KO < 0`, `dPres_II_HLA_DOA_KO > 0`, `dPres_II_HLADM > 0`, `dPres_I/II_IFNG > 0`, and exact `0.0` `dPres_II_B2M_KO`).
