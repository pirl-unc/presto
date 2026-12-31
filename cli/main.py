"""Presto CLI entry point.

Usage:
    presto train [runplz_presto_v6 args...]
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from .. import __version__


def cmd_train(args: argparse.Namespace) -> int:
    from ..scripts.runplz_presto_v6 import main as runner_main

    forwarded = list(getattr(args, "runner_args", ()) or ())
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    old_argv = sys.argv
    try:
        sys.argv = ["runplz_presto_v6.py", *forwarded]
        runner_main()
    finally:
        sys.argv = old_argv
    return 0


class _PrestoArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that forwards arbitrary flags after ``presto train`` unchanged."""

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
        help="Train Presto V8/V9 via the canonical runner",
    )
    train_parser.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to presto.scripts.runplz_presto_v6",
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
