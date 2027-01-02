"""CLI parser contract for Presto V8/V9 train subcommand."""

from presto.cli.main import cmd_train, create_parser


def test_training_cli_forwards_runner_args():
    argv = ["train", "--steps", "10", "--batch-size", "64"]
    args = create_parser().parse_args(argv)
    assert args.func is cmd_train
    assert args.runner_args == ["--steps", "10", "--batch-size", "64"]
