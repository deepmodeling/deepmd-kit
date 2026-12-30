# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training cadence, rejected updates and validation cursor isolation."""

from __future__ import (
    annotations,
)

import math
from typing import (
    TYPE_CHECKING,
    Any,
)
from unittest.mock import (
    Mock,
    patch,
)

import pytest

from deepmd.data.progress import (
    collect_training_data_progress,
)
from deepmd.train.run import (
    TrainStepResult,
)
from deepmd.train.tasks import (
    TrainingTask,
    training_readers,
)
from deepmd.train.workflow import (
    get_trainer,
)

from ...cases.training.restart import (
    _config,
    _write_directory,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )


@pytest.fixture
def training_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    _write_directory(data)
    return _config(data, mode="directory", multitask=False)


@pytest.mark.parametrize("average", [False, True])
def test_skipped_display_step(
    tmp_path: Path, training_config: dict[str, Any], average: bool
) -> None:
    """Only applied steps contribute, while validation keeps its own clock."""
    training_config["training"].update(
        numb_steps=6, disp_freq=3, disp_avg=average, save_freq=2
    )
    trainer = get_trainer(training_config)
    events = []

    def train_step(task: TrainingTask, step: int) -> TrainStepResult:
        return TrainStepResult(
            task.key,
            step,
            train_results={"rmse": 3.0} if step == 1 else None,
            step_applied=step == 1,
        )

    def validate(*, display_step: int, **kwargs: Any) -> None:
        events.append(("validate", display_step))

    with (
        patch.object(trainer, "train_step", side_effect=train_step) as steps,
        patch.object(
            trainer, "evaluate_validation", side_effect=[{"rmse": i} for i in (1, 2, 3)]
        ),
        patch.object(trainer, "run_full_validation", side_effect=validate),
        patch.object(
            trainer, "save_checkpoint", side_effect=lambda i: events.append(("save", i))
        ),
    ):
        trainer.run()

    rows = [
        line.split()
        for line in (tmp_path / "lcurve.out").read_text().splitlines()
        if not line.startswith("#")
    ]
    assert [float(row[1]) for row in rows] == [1.0, 2.0, 3.0]
    assert steps.call_count == 6
    assert events == [
        ("validate", 1),
        ("validate", 2),
        ("save", 2),
        ("validate", 3),
        ("validate", 4),
        ("save", 4),
        ("validate", 5),
        ("validate", 6),
        ("save", 6),
    ]
    first, middle, last = (float(row[2]) for row in rows)
    assert math.isnan(first) and math.isnan(last)
    assert middle == 3.0 if average else math.isnan(middle)


@pytest.mark.parametrize(
    ("average", "validation_failure"), [(False, False), (True, False), (True, True)]
)
def test_display_failure_reaches_peers(
    training_config: dict[str, Any], average: bool, validation_failure: bool
) -> None:
    """A skipped update exempts only its training metrics, even with silent logs."""
    training_config["training"].update(numb_steps=3, disp_freq=1, disp_avg=average)
    notifications: list[bool] = []

    def broadcast(failed: bool) -> bool:
        notifications.append(failed)
        return failed

    failure = "Infinity detected" if validation_failure else "NaN detected"
    for rank, message in enumerate((failure, "Rank 0 failed during training display")):
        trainer = get_trainer(training_config)
        trainer.is_distributed = True
        trainer.rank = rank
        trainer._configure_metrics()
        trainer._broadcast_value_from_rank0 = (
            broadcast if rank == 0 else lambda _: notifications.pop(0)
        )
        skipped = TrainStepResult("Default", 0, step_applied=False)
        if validation_failure:
            second = TrainStepResult("Default", 1, step_applied=False)
            trainer.evaluate_validation = Mock(
                side_effect=[{"rmse": 0.0}, {"rmse": math.inf}]
            )
        else:
            second = TrainStepResult("Default", 1, train_results={"rmse": math.nan})
        trainer.train_step = Mock(side_effect=[skipped, second])
        with (
            patch.object(trainer.lcurve_writer, "log_results"),
            pytest.raises(RuntimeError, match=message),
        ):
            trainer.run()
        assert trainer.train_step.call_count == 2
        if rank:
            assert trainer.metric_accumulator is None
    assert not notifications


def test_progress_after_losses_and_final_checkpoint(
    training_config: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """A nonperiodic final checkpoint still follows all validation reads."""
    training_config["training"].update(numb_steps=3, disp_freq=2, save_freq=2)
    trainer = get_trainer(training_config)
    with (
        caplog.at_level("INFO", logger="deepmd.train"),
        patch.object(trainer, "save_checkpoint", wraps=trainer.save_checkpoint) as save,
    ):
        trainer.run()
    assert [call.args[0] for call in save.call_args_list] == [2, 3]
    messages = [record.message for record in caplog.records]
    display = [message for message in messages if message.startswith("Batch       2:")]
    assert [segment.split(":")[1].strip().split(" ")[0] for segment in display] == [
        "trn",
        "val",
        "total",
    ]
    assert any(message.startswith("average training time:") for message in messages)


def test_teardown_when_learning_curve_open_fails(
    tmp_path: Path, training_config: dict[str, Any]
) -> None:
    training_config["training"]["disp_file"] = str(tmp_path / "missing" / "curve.out")
    trainer = get_trainer(training_config)
    with (
        patch.object(trainer, "on_train_end", wraps=trainer.on_train_end) as close,
        pytest.raises(FileNotFoundError),
    ):
        trainer.run()
    close.assert_called_once_with()


@pytest.mark.parametrize("average", [False, True])
def test_multitask_display_preserves_shared_training_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, average: bool
) -> None:
    """Validation uses a shared reader without moving either training cursor."""
    monkeypatch.chdir(tmp_path)
    _write_directory(tmp_path / "data")
    config = _config(tmp_path / "data", mode="directory")
    config["training"].update(numb_steps=1, disp_avg=average)
    trainer = get_trainer(config)
    active = trainer.tasks["first"]
    active.validation_data = active.training_data
    result = trainer.train_step(active, 0)
    before = collect_training_data_progress(training_readers(trainer.tasks))
    try:
        train, valid = trainer.collect_display_results(result)
        assert before == collect_training_data_progress(training_readers(trainer.tasks))
        assert math.isnan(train["second"]["rmse"])
        assert all(math.isfinite(values["rmse"]) for values in valid.values())
    finally:
        trainer._close_data_systems()
