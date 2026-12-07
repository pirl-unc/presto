"""Presto CLI entry point.

Usage:
    presto train --observations-manifest manifest.json [--preflight]
    presto build-corpus --out-dir artifacts/full-hitlist-parquet
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .. import __version__
from .train import cmd_train
from .training_sources import add_training_source_arguments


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


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="presto",
        description="Presto - Peptide-Receptor Embedding for Shared T-cell Ontology",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"presto {__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    train_parser = subparsers.add_parser(
        "train",
        help="Train Presto from an observation manifest (.parquet / .jsonl)",
    )
    add_training_source_arguments(train_parser)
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
    from ..training.config_io import explicit_cli_destinations

    parser = create_parser()
    supplied = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(supplied)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    if args.command == "train":
        args._explicit_cli_dests = explicit_cli_destinations(parser, supplied, args)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
