# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI argument conversion, aliases and mutually exclusive inputs."""

import logging

import pytest

from deepmd.main import (
    get_ll,
    parse_args,
)
from deepmd.pretrained.registry import (
    available_model_names,
)


def test_command_selection() -> None:
    assert parse_args([]).command is None
    with pytest.raises(SystemExit):
        parse_args(["unknown"])


def test_training_initialization() -> None:
    for option in ("--init-model", "--restart", "--init-frz-model", "--finetune"):
        args = parse_args(["train", "input.json", option, "checkpoint"])
        assert args.INPUT == "input.json"
        assert getattr(args, option[2:].replace("-", "_")) == "checkpoint"
    with pytest.raises(SystemExit):
        parse_args(
            ["train", "input.json", "--init-model", "first", "--restart", "second"]
        )


def test_freeze_lower_kind() -> None:
    assert parse_args(["--pt-expt", "freeze"]).lower_kind == "auto"
    for kind in ("auto", "graph", "nlist"):
        args = ["freeze", "--lower-kind", kind]
        assert parse_args(["--pt-expt", *args]).lower_kind == kind
        with pytest.raises(SystemExit):
            parse_args(["--pt", *args])


def test_log_levels() -> None:
    for number, name in enumerate(("ERROR", "WARNING", "INFO", "DEBUG")):
        assert get_ll(str(number)) == get_ll(name) == getattr(logging, name)
    args = parse_args(
        ["train", "input.json", "--log-level", "1", "--mpi-log", "workers"]
    )
    assert args.log_level == logging.WARNING
    assert args.mpi_log == "workers"


def test_evaluation_data_selection() -> None:
    args = parse_args(["test", "--train-data", "train.json", "-n", "3", "--atomic"])
    assert args.train_json == "train.json"
    assert args.valid_json is None
    assert args.numb_test == 3
    assert args.atomic is True
    args = parse_args(["test", "--valid-data", "valid.json"])
    assert args.train_json is None
    assert args.valid_json == "valid.json"
    assert args.atomic is False
    with pytest.raises(SystemExit):
        parse_args(["test", "--train-data", "train.json", "--valid-data", "valid.json"])


def test_model_deviation_inputs() -> None:
    args = parse_args(["model-devi", "-m", "a.pb", "b.pb", "--frequency", "3"])
    assert args.models == ["a.pb", "b.pb"]
    assert args.frequency == 3


def test_compression_parameters() -> None:
    args = parse_args(["compress", "--step", "0.1", "--extrapolate", "4"])
    assert args.step == 0.1
    assert args.extrapolate == 4


def test_task_aliases() -> None:
    commands = {
        "train": (["input.json"], "model_branch"),
        "freeze": ([], "head"),
        "test": ([], "head"),
        "eval-desc": ([], "head"),
        "embed": ([], "head"),
        "compress": ([], "head"),
        "change-bias": (["model"], "model_branch"),
        "moe-merge": (["model"], "head"),
    }
    for command, (argv, attribute) in commands.items():
        for option in ("--task", "--head", "--model-branch"):
            args = parse_args([command, *argv, option, "water"])
            assert getattr(args, attribute) == "water", (command, option)


def test_pretrained_download() -> None:
    model = available_model_names()[0]
    command = ["pretrained", "download"]
    args = parse_args([*command, model])
    assert args.pretrained_command == "download"
    assert args.MODEL == model
    assert args.cache_dir is None
    assert parse_args([*command, model, "--cache-dir", "models"]).cache_dir == "models"
    with pytest.raises(SystemExit):
        parse_args([*command, "unknown-model"])
