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
    """Remove base options by CLI destination, then let argparse apply overrides in order.

    Removing either boolean spelling removes both. Overrides can reintroduce a removed flag.
    """
    if not remove_flags:
        return [*base, *overrides]

    from .train_config import TrainConfig

    parser = TrainConfig.build_arg_parser(add_backend_option=True, add_preflight_option=True)
    options = parser._option_string_actions
    removed = set()
    for flag in remove_flags:
        name = flag.partition("=")[0]
        if name not in options:
            raise ValueError(f"Unknown option to remove: {name!r}")
        removed.add(options[name].dest)

    kept = []
    args = iter(base)
    for token in args:
        name, equals, _ = token.partition("=")
        action = options.get(name)
        if action is None or action.dest not in removed:
            kept.append(token)
        elif not equals and action.nargs != 0:
            next(args, None)
    return [*kept, *overrides]


apply_flag_overrides = _apply_overrides
