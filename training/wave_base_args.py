"""Canonical base CLI arguments and flag-override helper for Presto V9 GCP/Modal sweeps.

Because modern Presto V9 defaults (1D RoPE, P3 register-preserving presentation, P4
core-relative recognition, IMGT binding groove, direct pocket bilinear, Langmuir loading,
50:1 shared-bank negatives, Muon+AdamW + WSD, uncapped cyclic stratified pools, tensor
collation, protected-core FAMO, structural priors, torch.compile) are now built directly into
``PrestoConfig``, ``TrainConfig``, and ``scripts/runplz_presto_v6.py``, sweeps only need to
pass the concise run identity and explicit experimental diffs.
"""

from __future__ import annotations

WAVE_V9_BASE_ARGS: list[str] = [
    "--size-preset",
    "M",
    "--steps",
    "1000",
    "--batch-size",
    "4096",
    "--lr",
    "8.0e-4",
    "--warmup-steps",
    "100",
    "--eval-every-steps",
    "500",
    "--seed",
    "42",
    "--auto-resume",
]

# Backward-compatible alias for sweep scripts importing WAVE_L_BASE_ARGS
WAVE_L_BASE_ARGS: list[str] = WAVE_V9_BASE_ARGS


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
