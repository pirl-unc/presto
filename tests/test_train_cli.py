"""CLI parser contract for Presto V8/V9 train and build-corpus subcommands."""

from presto.cli.main import cmd_train, create_parser


def test_training_cli_forwards_runner_args():
    argv = ["train", "--steps", "10", "--batch-size", "64"]
    args = create_parser().parse_args(argv)
    assert args.func is cmd_train
    assert args.runner_args == ["--steps", "10", "--batch-size", "64"]


def test_build_corpus_cli_parses_paths():
    args = create_parser().parse_args(["build-corpus", "--out-dir", "artifacts/out"])
    assert args.command == "build-corpus"
    assert args.out_dir == "artifacts/out"
