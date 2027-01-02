# Presto v5.0+ Multi-Wave Experimental Roadmap Anchored on Multimodal LLM Best Practices

**Date:** 2026-12-09  
**Goal:** Eliminate every gradient-starvation, saturation, and modality-collision bottleneck across Presto's heterogeneous assays (MS elution 1:99 / 1:999, exact IC50/Kd/EC50 Class I & II, purified half-life / $k_{\text{off}}$ / $k_{\text{on}}$ / $T_{d50}$, CD8+/CD4+ T-cell, and gene-KO / chaperone / cytokine perturbations including Morozov non-ER TAPBPR & 8–25mer / 11–42mer repertoires).

---

## Diagnostic Evidence Collected So Far (Anchor Baselines)

1. **`V0_ctrl_monotone_legacy` (2,000 steps, completed):**
   - `1:99 PPV I=0.5106 / II=0.3750` | `1:999 PPV I=0.1994 / II=0.2167`
   - `IC50 I=0.7532 / II=0.5693` | `HL I=0.5565` | `CD8+=0.6682` | `CD4+=0.5968`
   - **Diagnosed pathologies on `/tmp/v0_last.pt`:**
     - `elution_observation` absorbed **94.0%** of `primary` loss under `1:12` OTF + `observation_mean` (`IC50=1.2%`, `T-cell=0.7%`, `HL=0.4%`).
     - Scalar gates (`elution_shared.yield_theta`, `hla_locus_gain`, `interaction_self_gate`, `groove_self_gate`) were in `1×` LR backbone group with weight decay → `interaction_self_attn` (263k params) choked to `|g|/|w|=4.2e-4`, `apc_yield_loss` pinned dead flat at `0.167`.
     - Invalid `IL2 -> +0.65` MHC-presentation yield prior (`d_tot=-0.383`, `loss=0.497`).
     - Saturating internal `tanh` bottlenecks (`pmhc_res_pooled` pinned at `±0.500`, `pmhc_apc=0.25`, `groove_shift=0.15`, `edit_alpha=0.25`, `apc_film=0.15`) + flat global `-1.0` yield penalties on repertoire editors (`ERAP1`, `ERAP2`, `TAPBPR`).

2. **`V1_warm_biophys_hard` @ step 500 (live Colab L4):**
   - `1:99 I=0.4509` (vs `V0` `0.5287`) | `II=0.2917` (vs `0.3667`) | `IC50 I=0.7507` (vs `0.7589`) | `IC50 II=0.5240` (vs `0.5903`) | `HL I=0.3808` (vs `0.5479`).
   - **Exact root causes uncovered:**
     - `UnifiedPocketBilinearBasis` broadcast an AA-blind `topo_pep_u (2, 9, r)` instead of per-class AA residuals `(2, 9, 21, r)` — collapsing Class I (closed A–F groove) and Class II (open P1/P4/P6/P9 groove) pocket chemistry into one averaged factor (`-0.066 IC50 II`, `-0.075 1:99 II`).
     - `PMHCBiophysicsCore` (`soft_coop=False`) initialized `koff_head <- assay_layer.decoder` (`IC50`) while `half_life` was only `0.4%` of batch loss → `kon_head` received almost zero gradient to separate $k_{\text{on}}$ from $k_{\text{off}}$, pinning `HL` at the raw `IC50`–`HL` baseline (`0.38`).

---

## Wave 2 (Launching Now — 4 Parallel Modal `H100!` Arms, 2,000 steps)

All 4 arms include: `apc_expressive_asinh=True`, `40×` LR on `yield_theta`/`hla_locus_gain`, `10×` LR on `interaction_self_gate`/`groove_self_gate`, `lr=6e-5` + `4×` new-module LR, `EMA(0.995)`, cosine-decayed OTF & causal negatives, `201.9k` quant APC contrasts, `ERAP1/2/TAPBPR` flat-yield exemption, and module-level `grad_flow_audit` (`||Δw|| / ||w||`):

| Arm | Architecture | Primary Loss Balancing | Focal $\gamma$ | Question Answered |
|---|---|---|---|---|
| **`W2A_legacy_otfnorm_asinh`** | Legacy 3 pocket bilinears + decoupled kinetics | `observation_mean` + OTF decoy weight `2/13 -> 0.06` | `1.50` | Exact lift of Wave 2 fixes over `V0_ctrl` without architectural risk |
| **`W2B_legacy_per_endpoint_asinh`** | Legacy 3 pocket bilinears + decoupled kinetics | `per_endpoint` multi-modal weights (`elut:4, ic50:1.5, hl:1.5, tc:1.2, ...`) | `1.50` | True multi-modal loss balancing vs OTF-weighted `observation_mean` |
| **`W2C_legacy_focal25_asinh`** | Legacy 3 pocket bilinears + decoupled kinetics | `observation_mean` + OTF decoy weight `2/13 -> 0.06` | `2.50` | Hard-negative focal mining on `1:999` false-positive tail |
| **`W2D_v5fix_per_endpoint_asinh`** | Fixed v5.0 `UnifiedPocketBilinear` (`class_aa_residual=True`, `elut_grad=0.50`) + `PMHCBiophysicsCore` (`soft_coop=True`) | `per_endpoint` (matched to `W2B`) | `1.50` | Does fixed v5.0 beat legacy `W2B` head-to-head once Class-II collision & `HL` starvation are fixed? |

---

## Wave 3 (Anchored on Large Multimodal LLM Best Practices — Prepared Next)

Guided directly by Wave 2's `grad_flow_audit` + held-out metrics, Wave 3 tests the next tier of multimodal LLM principles:

1. **Adaptive Multi-Task Gradient Balancing (FAMO / Homoscedastic Uncertainty Weighting):**
   - Replace static `endpoint_loss_weights` with $O(1)$ **FAMO** (Fast Adaptive Multi-task Optimization) or log-variance **homoscedastic uncertainty weighting** across the 5 modality families (`elution`, `affinity`, `stability/kinetics`, `tcell`, `apc_contrast`) so learning rates across modalities automatically track convergence speed without manual tuning.
2. **AdaLN-Zero + SwiGLU Conditioning for APC/Chaperone/Cytokine States (DiT / LLaMA 3 / Qwen2.5-VL):**
   - Replace hand-tuned scalar-scaled `asinh` FiLM residuals in `SharedProcessingModule` & `APCStateModule` with **RMSNorm + zero-initialized gate $\alpha$ scaling SwiGLU/GEGLU conditioning blocks** (AdaLN-Zero): exact identity at WT ($\alpha=0$), completely unbounded non-saturating expressivity for extreme non-ER TAPBPR / TAP-KO / ERAP-KO shifts, and clean gradient flow through multiplicative SwiGLU gating.
   - Reserve Gemma-2-style soft-capping **strictly** for extreme final logits ($c \ge 15$) rather than internal bottleneck layers.
3. **QK-Norm + RMSNorm in Sequence & pMHC Cross-Attention (Gemma 2/3, ViT-22B, ESM3):**
   - Apply RMSNorm to $Q$ and $K$ before dot-product attention so heterogeneous peptide lengths (8-mer through 25-mer Class I and 11-mer through 42-mer Class II) never suffer attention entropy collapse or softmax saturation.
4. **Full Morozov Non-ER TAPBPR & Broad Length (8–25mer / 11–42mer) Supervision:**
   - Ensure OTF decoy length distributions cover the full empirical Class I (8–25mer) and Class II (11–42mer) distributions (not capped at 15mer!) with allele/TAP/ERAP-conditioned length priors learned directly from data.
5. **Dual-Anchor Physics Warm-Start (`koff_head <- heads.half_life` + `kon_head <- koff - IC50`):**
   - If `W2D` shows `PMHCBiophysicsCore` lifts `half_life` + `IC50` together under `per_endpoint`, upgrade warm-start to preserve **both** pretrained `IC50` (`0.76`) AND pretrained `half_life` (`0.56`) at step 0 via exact biophysical decomposition.
