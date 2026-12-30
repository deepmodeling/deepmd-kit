# SPDX-License-Identifier: LGPL-3.0-or-later
"""Training interval timing and the per-task learning curve."""

from __future__ import (
    annotations,
)

import datetime
import logging
import time
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    TextIO,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )
    from pathlib import (
        Path,
    )

log = logging.getLogger(__name__)

LossResults = dict[str, float]
TaskResults = dict[str, LossResults | None]


@dataclass(frozen=True)
class DisplayInterval:
    """Wall-clock summary of the steps since the previous display.

    Attributes
    ----------
    display_step : int
        One-based index of the step the interval ends at.
    wall_time : float
        Time elapsed since the previous display, in s.
    steps : int
        Number of training steps performed during the interval.
    eta : int or None
        Estimated time left in the run, in s, when available.
    timestamp : datetime.datetime
        Local time at the end of the interval.
    """

    display_step: int
    wall_time: float
    steps: int
    eta: int | None
    timestamp: datetime.datetime


class TrainingTimer:
    """Timer producing per-interval progress and a run-level average.

    ETA uses the latest completed interval and is omitted at the first display.
    For runs longer than two display periods, the average excludes intervals
    ending within the first period after the starting or restart step.

    Parameters
    ----------
    start_step : int
        Step the run starts from, non-zero when restarting.
    num_steps : int
        Step the run ends at.
    disp_freq : int
        Number of steps between two displays.
    """

    def __init__(self, *, start_step: int, num_steps: int, disp_freq: int) -> None:
        self._start_step = int(start_step)
        self._num_steps = int(num_steps)
        self._disp_freq = max(1, int(disp_freq))
        self._interval_start = time.monotonic()
        self._last_display_step = self._start_step
        self._timed_time = 0.0
        self._timed_steps = 0
        self._recorded_any = False

    def record(self, display_step: int) -> DisplayInterval:
        """Close the current interval and open the next one.

        Parameters
        ----------
        display_step : int
            One-based index of the step that just completed.

        Returns
        -------
        DisplayInterval
            Wall-clock summary of the interval that just ended.
        """
        interval_end = time.monotonic()
        wall_time = interval_end - self._interval_start
        steps = max(1, display_step - self._last_display_step)
        self._interval_start = interval_end
        self._last_display_step = display_step
        if self._counts_toward_average(display_step):
            self._timed_time += wall_time
            self._timed_steps += steps
        forecasts = self._recorded_any
        self._recorded_any = True
        return DisplayInterval(
            display_step=display_step,
            wall_time=wall_time,
            steps=steps,
            eta=int((self._num_steps - display_step) * wall_time / steps)
            if forecasts
            else None,
            timestamp=datetime.datetime.now(datetime.UTC).astimezone(),
        )

    def format_average(self) -> str | None:
        """Report the average step time of the run.

        Returns
        -------
        str or None
            The average time per step over the representative intervals, or
            ``None`` when no interval was representative.
        """
        if not self._timed_steps:
            return None
        message = (
            f"average training time: {self._timed_time / self._timed_steps:.4f} s/batch"
        )
        excluded = self._num_steps - self._start_step - self._timed_steps
        if excluded > 0:
            message += f" ({excluded} batches excluded)"
        return message

    def _counts_toward_average(self, display_step: int) -> bool:
        """Whether an interval ending at ``display_step`` is representative."""
        if self._num_steps - self._start_step <= 2 * self._disp_freq:
            return True
        return display_step > self._start_step + self._disp_freq


def format_training_message(
    batch: int,
    wall_time: float,
    eta: int | None = None,
    current_time: datetime.datetime | None = None,
) -> str:
    """Format the interval duration and estimated local finish time."""
    message = f"Batch {batch:7d}: total wall time = {wall_time:.2f} s"
    if eta is None:
        return message
    if current_time is None:
        current_time = datetime.datetime.now(datetime.UTC).astimezone()
    elif current_time.tzinfo is not None:
        current_time = current_time.astimezone()
    remaining = datetime.timedelta(seconds=eta)
    finish = current_time + remaining
    return f"{message}, eta = {remaining!s} at {finish:%Y-%m-%d %H:%M}"


def _metric_sort_key(name: str) -> tuple[str, str, int]:
    """Group force errors in ordinary, real-atom, magnetic order."""
    prefix, _, quantity = name.partition("_")
    force_order = {"f": 0, "fr": 1, "fm": 2}
    if quantity in force_order:
        return prefix, "f", force_order[quantity]
    return prefix, quantity, 0


def format_training_message_per_task(
    batch: int,
    task_name: str,
    rmse: Mapping[str, float],
    learning_rate: float | None,
) -> str:
    """Format one task's training or validation metrics."""
    prefix = f"{task_name}: " if task_name else ""
    names = sorted(rmse, key=_metric_sort_key)
    values = ", ".join(f"{name} = {rmse[name]:8.2e}" for name in names)
    rate = "" if learning_rate is None else f", lr = {learning_rate:8.2e}"
    return f"Batch {batch:7d}: {prefix}{values}{rate}"


@dataclass(frozen=True)
class _CurveColumn:
    """Bind one displayed name to its raw metric and data source."""

    task: str
    key: str
    label: str
    validation: bool
    gap: str


class LearningCurveWriter:
    """Keep metric order and column names consistent in the log and data file."""

    def __init__(self, *, symm_virial_tasks: Sequence[str] = ()) -> None:
        self.symm_virial_tasks = frozenset(symm_virial_tasks)
        self._previous_header: str | None = None
        self._columns: list[_CurveColumn] = []

    def open(self, path: Path, *, append: bool) -> TextIO:
        """Compare the first row with the last header when continuing a run."""
        self._columns.clear()
        self._previous_header = ""
        if append and path.exists():
            with path.open() as previous:
                for line in previous:
                    if line.startswith("# step"):
                        self._previous_header = line.rstrip()
        return path.open("a" if append else "w")

    def _display_name(self, key: str, task: str) -> str:
        if task in self.symm_virial_tasks and key in {"rmse_v", "mae_v"}:
            return key.replace("_v", "_symm_v")
        return key

    def _display_metrics(self, metrics: LossResults, task: str) -> LossResults:
        if task not in self.symm_virial_tasks:
            return metrics
        return {self._display_name(k, task): value for k, value in metrics.items()}

    def log_results(
        self,
        *,
        step: int,
        learning_rate: float,
        train_results: TaskResults,
        valid_results: TaskResults,
    ) -> None:
        """Report successful updates and each task's independent validation."""
        for key, train in train_results.items():
            if train is None:
                continue
            prefix = f"{key}_" if len(train_results) > 1 else ""
            log.info(
                format_training_message_per_task(
                    batch=step,
                    task_name=f"{prefix}trn",
                    rmse=self._display_metrics(train, key),
                    learning_rate=learning_rate,
                )
            )
            valid = valid_results[key]
            if valid:
                log.info(
                    format_training_message_per_task(
                        batch=step,
                        task_name=f"{prefix}val",
                        rmse=self._display_metrics(valid, key),
                        learning_rate=None,
                    )
                )

    def format_header(
        self, train_results: TaskResults, valid_results: TaskResults
    ) -> str:
        """Bind columns to the loss declarations carried by the first display."""
        columns = []
        for task, train in train_results.items():
            suffix = f"_{task}" if len(train_results) > 1 else ""
            for key in train or ():
                name = self._display_name(key, task)
                gap = "   "
                if valid_results.get(task) is not None:
                    label = f"{name}_val{suffix}"
                    columns.append(_CurveColumn(task, key, label, True, gap))
                    gap = " "
                label = f"{name}_trn{suffix}"
                columns.append(_CurveColumn(task, key, label, False, gap))
        self._columns = columns
        header = "# {:5s}".format("step")
        header += "".join(f"{c.gap}{c.label:>11s}" for c in columns)
        header += "   {:8s}\n".format("lr")
        return (
            header + "# Metrics can be nan when labels are missing. Training metrics "
            "can also be nan if a task had no successful update in the reported "
            "batch or averaging interval.\n"
        )

    def write_row(
        self,
        fp: TextIO,
        *,
        step: int,
        learning_rate: float,
        train_results: TaskResults,
        valid_results: TaskResults,
    ) -> None:
        """Write values in header order, filling missing metrics with NaN."""
        if not self._columns or self._previous_header is not None:
            header = self.format_header(train_results, valid_results)
            if (
                self._previous_header is not None
                and header.splitlines()[0].rstrip() != self._previous_header
            ):
                fp.write(header)
            self._previous_header = None
        row = f"{step:7d}"
        for column in self._columns:
            results = valid_results if column.validation else train_results
            metrics = results.get(column.task) or {}
            value = float(metrics.get(column.key, float("nan")))
            row += f"{column.gap}{value:11.2e}"
        fp.write(f"{row}   {learning_rate:8.1e}\n")
        fp.flush()


def log_interval(interval: DisplayInterval, *, timing: bool) -> None:
    """Report elapsed time and optional estimated completion time."""
    log.info(
        format_training_message(
            batch=interval.display_step,
            wall_time=interval.wall_time,
            eta=interval.eta if timing else None,
            current_time=interval.timestamp if timing else None,
        )
    )
