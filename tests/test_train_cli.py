"""CLI parser contract for Presto V8/V9 train and build-corpus subcommands."""

from presto.cli import train as train_cli
from presto.cli.main import create_parser


def test_training_cli_forwards_runner_args():
    argv = ["train", "--steps", "10", "--batch-size", "64"]
    args = create_parser().parse_args(argv)
    assert args.func is train_cli.cmd_train
    assert args.runner_args == ["--steps", "10", "--batch-size", "64"]
    assert train_cli.cmd_train_unified is train_cli.cmd_train_synthetic is train_cli.cmd_train


def test_build_corpus_cli_parses_paths():
    args = create_parser().parse_args(["build-corpus", "--out-dir", "artifacts/out"])
    assert args.command == "build-corpus"
    assert args.out_dir == "artifacts/out"
