# SPDX-License-Identifier: LGPL-3.0-or-later
"""CLI argument conversion, aliases and mutually exclusive inputs."""

import logging
from pathlib import (
    Path,
)

import pytest

from deepmd.cli.arguments import (
    get_ll,
)
from deepmd.cli.main import (
    main,
    parse_args,
)


def test_command_selection() -> None:
    assert parse_args([]).command is None
    with pytest.raises(SystemExit):
        parse_args(["unknown"])


def test_training_initialization() -> None:
    for option in ("--init-model", "--restart", "--finetune"):
        args = parse_args(["train", "input.json", option, "checkpoint"])
        assert args.INPUT == "input.json"
        assert getattr(args, option[2:].replace("-", "_")) == "checkpoint"
    with pytest.raises(SystemExit):
        parse_args(
            ["train", "input.json", "--init-model", "first", "--restart", "second"]
        )


def test_freeze_options() -> None:
    args = parse_args(["freeze"])
    assert args.periodic == "source"
    assert not args.compress
    args = parse_args(
        [
            "freeze",
            "--compress",
            "--training-script",
            "input.json",
            "--charge-spin",
            "-1",
            "2",
            "--periodic",
            "pme",
        ]
    )
    assert args.charge_spin == [-1, 2]
    assert args.training_script == "input.json"
    assert args.periodic == "pme"


def test_log_levels() -> None:
    for number, name in enumerate(("ERROR", "WARNING", "INFO", "DEBUG")):
        assert get_ll(str(number)) == get_ll(name) == getattr(logging, name)
    args = parse_args(["train", "input.json", "--log-level", "1"])
    assert args.log_level == logging.WARNING
    with pytest.raises(SystemExit):
        parse_args(["train", "input.json", "--log-path", ""])


@pytest.mark.usefixtures("isolated_logging")
def test_log_must_not_modify_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model prefix and the requested log can identify the same inode."""
    monkeypatch.chdir(tmp_path)
    source = Path("weights.pt")
    original = b"checkpoint"
    source.write_bytes(original)
    Path("test.log").hardlink_to(source)
    Path("systems.txt").write_text("water\n")
    with pytest.raises(ValueError, match="conflicts with input"):
        main(["test", "-m", "weights", "-f", "systems.txt", "-l", "test.log"])
    assert source.read_bytes() == original
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "3")
    Path("train.log").symlink_to(source)
    with pytest.raises(ValueError, match="conflicts with input"):
        main(["train", "input.json", "--restart", "weights", "-l", "train.log"])
    assert source.read_bytes() == original


def test_evaluation_data_selection() -> None:
    args = parse_args(
        ["test", "--train-data", "train.json", "--atomic", "--symm-virial"]
    )
    assert args.train_json == "train.json"
    assert args.valid_json is None
    assert args.atomic is True
    assert args.symm_virial is True
    args = parse_args(
        ["test", "--valid-data", "valid.json", "--task", "ener", "--data-task", "water"]
    )
    assert args.task == "ener"
    assert args.data_task == "water"
    assert args.train_json is None
    assert args.valid_json == "valid.json"
    assert args.atomic is False
    assert args.symm_virial is False
    with pytest.raises(SystemExit):
        parse_args(["test", "--train-data", "train.json", "--valid-data", "valid.json"])
    for options in (["-n", "1"], ["--shuffle-test"], ["-r", "2"]):
        with pytest.raises(SystemExit):
            parse_args(["test", *options])


def test_model_deviation_inputs() -> None:
    args = parse_args(["model-devi", "-m", "a.pt2", "b.pt2", "--frequency", "3"])
    assert args.models == ["a.pt2", "b.pt2"]
    assert args.frequency == 3


def test_task_aliases() -> None:
    commands = {
        "train": (["input.json"], "source_task"),
        "freeze": ([], "task"),
        "test": ([], "task"),
        "show": (["model.pt"], "head"),
        "embed": ([], "task"),
        "change-bias": (["model"], "model_branch"),
        "moe-merge": (["model"], "head"),
    }
    for command, (argv, attribute) in commands.items():
        for option in ("--task", "--head", "--model-branch"):
            args = parse_args([command, *argv, option, "water"])
            assert getattr(args, attribute) == "water", (command, option)
