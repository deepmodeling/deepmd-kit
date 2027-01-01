# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for the training log messages."""

import datetime
import logging
from pathlib import (
    Path,
)

import pytest

from deepmd.loggers import (
    command_logging,
    log_destinations,
)
from deepmd.train.reporting.curve import (
    format_training_message,
)
from deepmd.train.reporting.summary import (
    log_parameter_counts,
)

_LOGGER = "deepmd.train.reporting.summary"


@pytest.mark.usefixtures("isolated_logging")
def test_only_global_chief_writes_summaries_and_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Both processes lead a node, but only one owns the shared log."""
    log = tmp_path / "train.log"
    logger = logging.getLogger("deepmd.train")
    monkeypatch.setenv("LOCAL_RANK", "0")
    for rank in (0, 2):
        monkeypatch.setenv("RANK", str(rank))
        with command_logging(logging.INFO, log):
            logger.info("Dataset summary")
            logger.debug("Disabled detail")
            logger.info("Compile finished", extra={"rank_scope": "all"})
            logger.error("Device failure", exc_info=RuntimeError("Worker failed"))

    output = capsys.readouterr().err
    assert output.count("Dataset summary") == 1
    assert "[rank=2] Compile finished" in output
    assert "[rank=2] Device failure" in output
    assert output.count("RuntimeError: Worker failed") == 2
    assert "Disabled detail" not in output
    assert list(tmp_path.iterdir()) == [log]
    text = log.read_text()
    assert text.count("Dataset summary") == text.count("Device failure") == 1
    assert "Disabled detail" not in text


@pytest.mark.usefixtures("isolated_logging")
def test_command_owns_only_its_handlers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = tmp_path / "records"
    (directory / "child").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(directory / "child", target_is_directory=True)
    log_path = link / ".." / "train.log"
    target = directory / "train.log"
    logger = logging.getLogger("deepmd")
    host = logging.FileHandler(tmp_path / "host.log")
    logger.addHandler(host)
    logger.setLevel(logging.ERROR)
    logger.propagate = True

    with command_logging(logging.INFO, log_path):
        logger.info("Single process")
        assert log_destinations() == [target]
        assert not target.exists()
    with (
        pytest.raises(ValueError, match="conflicts"),
        command_logging(logging.INFO, log_path, target),
    ):
        pytest.fail("The log aliases a protected input.")

    assert logger.handlers == [host]
    assert logger.level == logging.ERROR and logger.propagate
    assert log_destinations() == []
    logger.error("Host message")
    assert "Host message" in (tmp_path / "host.log").read_text()
    assert capsys.readouterr().err.count("DEEPMD INFO    Single process") == 1
    assert "Single process" in target.read_text()
    assert "Host message" not in target.read_text()
    assert not (tmp_path / "train.log").exists()


@pytest.mark.usefixtures("isolated_logging")
def test_log_conflict_precedes_statistics(training_config: dict) -> None:
    from deepmd.train.loop import (
        Trainer,
    )

    cache = Path("stats.h5")
    training_config["training"]["stat_file"] = str(cache)
    with (
        pytest.raises(ValueError, match="conflicts"),
        command_logging(logging.INFO, cache),
    ):
        Trainer(training_config)
    assert not cache.exists()


def test_progress_message_reports_wall_time_alone() -> None:
    assert (
        format_training_message(batch=100, wall_time=18.41)
        == "Batch     100: total wall time = 18.41 s"
    )


def test_progress_message_appends_the_estimated_finish() -> None:
    message = format_training_message(
        batch=100,
        wall_time=18.41,
        eta=100,
        current_time=datetime.datetime.fromisoformat("2026-06-07T05:21:29"),
    )

    assert (
        message
        == "Batch     100: total wall time = 18.41 s, eta = 0:01:40 at 2026-06-07 05:23"
    )


def test_single_task_parameter_count_is_reported_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger=_LOGGER):
        log_parameter_counts({"Default": (1_500_000, 2_000_000)}, multi_task=False)

    assert [r.message for r in caplog.records if r.name == _LOGGER] == [
        "Model Params:  2.000 M   (Trainable: 1.500 M)"
    ]


def test_multi_task_parameter_counts_explain_shared_parameters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("INFO", logger=_LOGGER):
        log_parameter_counts(
            {"a": (1_000_000, 1_000_000), "b": (500_000, 500_000)},
            multi_task=True,
        )

    assert [r.message for r in caplog.records if r.name == _LOGGER] == [
        "Counts are per task. Summing them can count shared parameters more than once.",
        "Model Params [a]: 1.000 M   (Trainable: 1.000 M)",
        "Model Params [b]: 0.500 M   (Trainable: 0.500 M)",
    ]


def test_deferred_log_rejects_replaced_destination(tmp_path: Path) -> None:
    """A delayed open must not truncate a different file after preflight."""
    source = tmp_path / "input.json"
    source.write_text("{}")
    log = tmp_path / "train.log"
    log.write_text("previous")
    with (
        pytest.raises(ValueError, match="changed"),
        command_logging(logging.INFO, log, source),
    ):
        logging.getLogger("deepmd").info("Startup")
        log.unlink()
        log.hardlink_to(source)
    assert source.read_text() == "{}"
