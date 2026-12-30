"""Presto CLI entry point.

Usage:
    presto train [runplz_presto_v6 args...]
    presto build-corpus --out-dir artifacts/full-hitlist-parquet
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


def cmd_build_corpus(args: argparse.Namespace) -> int:
    from ..data.corpus_builder import main as build_main

    argv = ["--out-dir", str(args.out_dir)]
    if args.bundle_dir:
        argv.extend(["--bundle-dir", str(args.bundle_dir)])
    if args.embargo_dir:
        argv.extend(["--embargo-dir", str(args.embargo_dir)])
    if args.panels_dir:
        argv.extend(["--panels-dir", str(args.panels_dir)])
    build_main(argv)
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

    corpus_parser = subparsers.add_parser(
        "build-corpus",
        help="Build the zero-cap ZSTD Parquet corpus from Hitlist + local T-cell/TCR sources",
    )
    corpus_parser.add_argument(
        "--out-dir", required=True, help="Output directory for Parquet shards"
    )
    corpus_parser.add_argument("--bundle-dir", default=None, help="Optional Hitlist bundle path")
    corpus_parser.add_argument(
        "--embargo-dir", default="/tmp/presto-v41-embargo", help="Embargo directory"
    )
    corpus_parser.add_argument(
        "--panels-dir",
        default="/tmp/presto-v41-omni-validation",
        help="Validation panels directory",
    )
    corpus_parser.set_defaults(func=cmd_build_corpus)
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
