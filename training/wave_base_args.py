"""Canonical base CLI arguments and flag-override helper shared by Presto V9 GCP/Modal sweeps."""

from __future__ import annotations

WAVE_L_BASE_ARGS: list[str] = [
    "--size-preset",
    "M_5.3M",
    "--arch-variant",
    "v8_sliding_softpocket_fixed__add_proj",
    "--steps",
    "1000",
    "--batch-size",
    "4096",
    "--warmup-steps",
    "100",
    "--lr",
    "8.0e-4",
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
    "--pool-cap-mode",
    "uncapped",
    "--cyclic-epoch-sampling",
    "--stratified-primary-sampling",
    "--primary-stratify-mode",
    "exogenous",
    "--primary-stratify-power",
    "0.70",
    "--class1-quant-stratify-power",
    "0.80",
    "--scale-aux-with-batch-size",
    "--use-untyped-elution-ms",
    "--use-multipass-recipe",
    "--k-uniform-decoys",
    "6",
    "--k-uniform-final-decoys",
    "6",
    "--hard-decoy-shared-bank-size",
    "128",
    "--hard-decoy-prefilter-topk",
    "24",
    "--hard-decoy-every-k-steps",
    "4",
    "--use-tensor-collation",
    "--separate-lab-digestion",
    "--use-ms-biophys-protocol",
    "--presentation-binding-model",
    "langmuir_occupancy",
    "--separate-nk-head",
    "--disable-cudnn-sdpa",
    "--aux-every-k-steps",
    "2",
    "--fast-peptide-ms-batch-size",
    "2048",
    "--fast-peptide-ms-weight",
    "0.35",
    "--use-shared-bank-negatives",
    "--shared-bank-k-neg",
    "50",
    "--shared-bank-hard-k",
    "8",
    "--shared-bank-size",
    "56",
    "--shared-bank-disjoint-sets",
    "500",
    "--groove-grid-mode",
    "binding_groove",
    "--q5-tcr-kir-rim",
    "--direct-pocket-bilinear",
    "--direct-bilinear-rank",
    "16",
    "--anchor-pinned-bulge",
    "--unified-register-priors",
    "--use-dual-processing",
    "--distinct-binding-assay-heads",
    "--topology-gated-aff-offset",
    "--aff-fluor-open-bound",
    "0.5",
    "--aff-offset-l2-weight",
    "0.02",
    "--dedicated-ms-encoder",
    "--detach-q5-upstream",
    "--physical-mz-im",
    "--balanced-wave11-phys",
    "--ms-physics-direct-weight",
    "0.25",
    "--register-free-energy-mode",
    "occupancy_weighted_pocket_energy",
    "--readout-mode",
    "split_linear",
    "--boltzmann-kd-residual-bound",
    "0.0",
    "--flank-dropout-p",
    "0.25",
    "--nested-consistency-weight",
    "0.15",
    "--nested-kd-weight",
    "1.0",
    "--nested-register-kl-weight",
    "1.0",
    "--nested-batch-pairs",
    "24",
    "--use-crystal-registers",
    "--core-align-weight",
    "0.10",
    "--binder-reg-entropy-weight",
    "0.020",
    "--binder-reg-entropy-start-frac",
    "0.35",
    "--binder-reg-entropy-open-only",
    "--quant-allele-diff-weight",
    "0.20",
    "--quant-allele-diff-pairs-i",
    "12",
    "--quant-allele-diff-pairs-ii",
    "24",
    "--quant-allele-diff-hard-frac",
    "0.65",
    "--thermodynamic-half-life-anchor",
    "--half-life-kinetic-residual-bound",
    "0.45",
    "--openness-gated-pres-ctx",
    "--recog-supply-anchor",
    "--enzyme-contrast-weight",
    "0.10",
    "--tcr-infonce-weight",
    "0.15",
    "--optimizer-type",
    "muon_adamw",
    "--adam-beta2",
    "0.95",
    "--bilinear-lr-mult",
    "2.5",
    "--bilinear-weight-decay",
    "0.0",
    "--muon-momentum",
    "0.95",
    "--muon-lr-mult",
    "1.0",
    "--lr-schedule",
    "wsd",
    "--wsd-decay-frac",
    "0.30",
    "--tcell-mod-l2-weight",
    "0.03",
    "--use-wave10-shards",
    "--use-wave11-shards",
    "--unified-famo",
    "--protected-core-famo",
    "--apc-stratify-by-target",
    "--use-class2-short-curriculum",
    "--monoallelic-cls2-warmup-frac",
    "0.30",
    "--class2-parent-length-fraction",
    "0.65",
    "--allele-swap-weight",
    "0.08",
    "--pres-residual-l2-weight",
    "0.02",
    "--pres-wt-delta-bound",
    "1.5",
    "--groove-topology-dropout-p",
    "0.15",
    "--init-structural-priors",
    "--use-torch-compile",
    "--auto-resume",
]


def _apply_overrides(base: list[str], overrides: list[str], remove_flags: list[str]) -> list[str]:
    """Return a copy of ``base`` CLI args with ``remove_flags`` dropped and ``overrides`` merged."""
    out = list(base)
    rem_set = set(remove_flags)
    cleaned: list[str] = []
    i = 0
    while i < len(out):
        tok = out[i]
        if tok in rem_set:
            if i + 1 < len(out) and not out[i + 1].startswith("--"):
                i += 2
            else:
                i += 1
            continue
        cleaned.append(tok)
        i += 1
    out = cleaned
    j = 0
    while j < len(overrides):
        flag = overrides[j]
        has_val = j + 1 < len(overrides) and not overrides[j + 1].startswith("--")
        val = overrides[j + 1] if has_val else None
        j += 2 if has_val else 1
        found = False
        for k in range(len(out)):
            if out[k] == flag:
                if has_val and val is not None:
                    if k + 1 < len(out) and not out[k + 1].startswith("--"):
                        out[k + 1] = val
                    else:
                        out.insert(k + 1, val)
                found = True
                break
        if not found:
            out.append(flag)
            if has_val and val is not None:
                out.append(val)
    return out


apply_flag_overrides = _apply_overrides
