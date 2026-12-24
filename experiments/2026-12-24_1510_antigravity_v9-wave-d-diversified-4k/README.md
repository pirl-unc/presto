# Wave D: Diversified 4,000-Step Wave C Champions Batch (`D1`–`D5`, Modal `H100!`)

- **Experiment ID:** `2026-12-24_1510_antigravity_v9-wave-d-diversified-4k`
- **Tracking Issue:** [#223](https://github.com/pirl-unc/presto/issues/223)
- **Plan Spec:** [2026-12-24_v9-wave-d-diversified-4k.md](../agents/claude/plans/2026-12-24_v9-wave-d-diversified-4k.md)
- **Agent / Model:** Antigravity
- **Status:** Launching (`D1`–`D5`, `4,000` steps each on Modal `H100!`)
- **Hardware Contract:** `PRESTO_MODAL_GPU=H100!` (`NVIDIA H100 80GB HBM3`, PyTorch 2.9.1 CUDA 12.8, `mhcseqs==2.63.0`)
- **Dataset & Embargo:** Hitlist `v13` (`2026-12-20_presto-v13-unified`, `hitlist==2.172.0`), canonical `TEST` strictly sealed (**`test_accessed = False`**), **100% pure wet-lab** (zero external teachers, zero inference sidecars, zero `run_id` tables).

## Selection of Wave C Champions & Single-Factor Forensic Diversification

Each Wave D arm takes the exact Wave C champion for one of five target criteria and applies **exactly one distinct, forensic-motivated tweak**, scaled to **`4,000` steps** (`eval_every_steps=500`, `1:999` at Steps `2,000` & `4,000`):

| Arm | Wave C Criterion & Champion | Parent Config | Single-Factor Forensic Tweak | Motivation |
|---|---|---|---|---|
| **`D1`** | **Top Mean % SoTA (6)** → `C1` (`93.3%`, `100.0% 1:999 II`) | `C1` (`clean_anchor`) | `+ --enzyme-contrast-weight 0.15` | Adds Wave C's #1 proven non-binding 1-factor win (`C4` vs `C3`: `+1.6 pp Mean6`, `+5.3 pp 1:99 I`, `+4.1 pp Cattle`, `+2.0 pp CD8+`, `90.6%` VAL reg) onto `C1` without touching Class II binding/elution physics. |
| **`D2`** | **Top `IC50 I`** → `C3` (`100.7%` Final & Med3) | `C3` (`gentle_lr_tcell`) | `drop --split-affinity-by-class` | Tests whether doubling FAMO's affinity families caused `C2`–`C5`'s `-19 to -25 pp` `1:99 II` & `-48 pp` `1:999 II` collapse while preserving `C3`'s `>100% IC50 I`. |
| **`D3`** | **Top `IC50 II`** → `C1` (`71.1%` Final / `72.4%` pure `Kd`) | `C1` (`clean_anchor`) | `+ --quant-allele-diff-weight 0.20` (`pairs_i=12, pairs_ii=24, hard_frac=0.65`) + `--aff-fluor-open-bound 0.15` | Targets the exact 5 hard Class II alleles (`DRB3*01:01`, `DRB1*13:02`, `DRB1*09:01`, `DRB1*07:01`, `DRB4*01:01`) AND stops the `-9.0 pp` fluorescence offset tax on `DRB1*04:01`, while keeping `C1`'s `94.2% / 100.0%` `1:99 / 1:999 II`. |
| **`D4`** | **Top MHC-I Stability** → `C2` (`124.4%` Final) | `C2` (`ic50ii_open_bilinear`) | `+ --thermodynamic-half-life-anchor` | Solves the Stability vs `IC50` tug-of-war & negative `Half-Life (II)` (`-74.1%`) by anchoring `log10(half_life)` directly to `-softplus(α)*(log10_kd - c) + bounded_kinetic_residual(z_bind, assay)`. |
| **`D5`** | **Top `CD8+` Immunogenicity** → `C4` (`85.6%` Final & Med3) | `C4` (`enzyme_contrast`) | `+ --recog-supply-anchor --recog-peptide-tcr-surface` | Eliminates the `+2.13` `g_tc_exog` vs `g_tc_endog` delivery cliff that collapsed `CD8+ cytotoxicity` (`0.635/0.694 → 0.467`), anchors Recognition to detached `-log10_kd` + bounded endogenous processing lift, and exposes register-aligned central TCR-facing peptide residues (`P3–P8`). |

## Reproducibility

```bash
bash experiments/2026-12-24_1510_antigravity_v9-wave-d-diversified-4k/reproduce/launch.sh
```
