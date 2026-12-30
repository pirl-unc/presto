"""CLI training entry point forwarding to the canonical Presto V8/V9 runner."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence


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


cmd_train_unified = cmd_train
cmd_train_synthetic = cmd_train
cmd_train_iedb = cmd_train


def main(argv: Sequence[str] | None = None) -> int:
    supplied = list(sys.argv[1:] if argv is None else argv)
    return cmd_train(argparse.Namespace(runner_args=supplied))


if __name__ == "__main__":
    raise SystemExit(main())
