# SPDX-License-Identifier: LGPL-3.0-or-later
import datetime
import logging
from pathlib import (
    Path,
)

import pytest

from deepmd.cli.log_setup import (
    command_logging,
)
from deepmd.train.reporting.curve import (
    format_training_message,
)
from deepmd.train.reporting.summary import (
    log_parameter_counts,
)

_LOGGER = "deepmd.train.reporting.summary"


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
