"""Presto CLI entry point (#300).

Usage:
    presto train --help
    presto train --hitlist-export-dir /path/to/release --size-preset M --steps 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .. import __version__
from ..training.train_config import RETIRED_TRAIN_FLAGS, TrainConfig


def cmd_train(args: argparse.Namespace) -> int:
    forwarded = list(getattr(args, "runner_args", ()) or ())
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    parser = TrainConfig.build_arg_parser(
        prog="presto train",
        add_backend_option=True,
        add_preflight_option=True,
    )
    # Handle --help / -h locally without importing runplz or dispatching any backend work (#300)
    if any(tok in ("-h", "--help") for tok in forwarded):
        parser.print_help()
        return 0

    for tok in forwarded:
        if tok.startswith("--"):
            raw_name = tok[2:].split("=", 1)[0]
            if raw_name.startswith("no-"):
                raw_name = raw_name[3:]
            key = raw_name.replace("-", "_")
            if key in RETIRED_TRAIN_FLAGS:
                parser.error(f"Retired flag --{raw_name}: {RETIRED_TRAIN_FLAGS[key]}")

    ns = parser.parse_args(forwarded)
    supplied = dict(vars(ns))
    backend = str(supplied.pop("backend", "auto"))
    do_preflight = bool(supplied.pop("preflight", False))
    size = str(supplied.get("size_preset") or "M")
    overrides = {k: v for k, v in supplied.items() if k != "size_preset"}
    try:
        train_cfg = TrainConfig.preset(size, **overrides)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    if not train_cfg.run.hitlist_export_dir and not train_cfg.run.local_data_dir:
        parser.error(
            "Missing training data source: pass --hitlist-export-dir PATH "
            "(or --local-data-dir PATH for a staged run directory)."
        )

    if do_preflight:
        from ..training.preflight import preflight_hitlist_v2_run

        report = preflight_hitlist_v2_run(train_cfg)
        print(json.dumps(report, indent=2, default=str))
        return 0

    kwargs = train_cfg.to_runner_kwargs()
    if kwargs.get("bilinear_lr_mult", 0.0) <= 0.0:
        kwargs["bilinear_lr_mult"] = None

    from ..scripts import train_presto as runner

    canonical_run = getattr(runner, "_CANONICAL_RUN_PRESTO", None)
    legacy_run = getattr(runner, "run_presto_v6", None)
    if canonical_run is not None and legacy_run is not None and legacy_run is not canonical_run:
        target = legacy_run
    else:
        target = runner.run_presto
    remote_fn = getattr(target, "remote", None)
    if backend == "remote":
        if not callable(remote_fn):
            raise RuntimeError(
                "Remote backend requested (--backend remote) but runplz/Modal is not installed "
                "(no `.remote` handle on run_presto). Install runplz (`pip install runplz`) "
                "or pass `--backend local` to train in-process."
            )
        res = remote_fn(**kwargs)
    elif backend == "local":
        local_fn = getattr(target, "local", None)
        res = local_fn(**kwargs) if callable(local_fn) else target(**kwargs)
    else:
        res = remote_fn(**kwargs) if callable(remote_fn) else target(**kwargs)

    if res is not None:
        print(json.dumps(res, indent=2, default=str))
    return 0


class _PrestoArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that forwards flags after ``presto train`` to ``cmd_train``."""

    def parse_args(self, args: Any = None, namespace: Any = None) -> Any:
        supplied = list(sys.argv[1:] if args is None else args)
        if supplied and supplied[0] == "train":
            ns = namespace if namespace is not None else argparse.Namespace()
            ns.command = "train"
            ns.runner_args = list(supplied[1:])
            ns.func = cmd_train
            return ns
        return super().parse_args(supplied, namespace)


def create_parser() -> argparse.ArgumentParser:
    parser = _PrestoArgumentParser(
        prog="presto",
        description="Presto - Peptide-Receptor Embedding for Shared T-cell Ontology",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"presto {__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    train_parser = subparsers.add_parser(
        "train",
        help="Train Presto V9 using the authoritative TrainConfig CLI",
    )
    train_parser.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Arguments validated by TrainConfig.build_arg_parser()",
    )
    train_parser.set_defaults(func=cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = create_parser()
    supplied = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(supplied)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
