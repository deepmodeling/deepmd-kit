# SPDX-License-Identifier: LGPL-3.0-or-later
"""Detached step results and the per-task learning curve."""

from __future__ import (
    annotations,
)

import logging
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
    TextIO,
)

from deepmd.loggers.training import (
    format_training_message,
    format_training_message_per_task,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )

    from .timing import (
        DisplayInterval,
    )

log = logging.getLogger(__name__)

LossResults = dict[str, float]
TaskResults = dict[str, LossResults | None]


@dataclass
class TrainStepResult:
    """Outcome of one training batch.

    The zero-based step counts consumed batches. A rejected update advances
    this clock but contributes no training metrics. The detached scalar
    ``train_results`` describe the forward pass before the parameter update.
    Interval averaging uses ``labels`` for per-metric availability. Neither
    requires a host read until display.
    """

    task_key: str
    step: int
    train_results: Mapping[str, Any] | None = None
    step_applied: bool = True
    labels: Mapping[str, Any] | None = None

    def display_metrics(self) -> Mapping[str, Any]:
        """Return detached metrics when the current batch needs reporting."""
        if self.train_results is None:
            raise RuntimeError("train_step did not return the metrics for display.")
        return self.train_results


class LearningCurveWriter:
    """Keep metric order and column names consistent in the log and data file."""

    def __init__(self, *, symm_virial_tasks: Sequence[str] = ()) -> None:
        self.symm_virial_tasks = frozenset(symm_virial_tasks)

    def _display_metrics(self, metrics: LossResults, task_key: str) -> LossResults:
        if task_key not in self.symm_virial_tasks:
            return metrics
        return {
            key.replace("_v", "_symm_v") if key in {"rmse_v", "mae_v"} else key: value
            for key, value in metrics.items()
        }

    def log_results(
        self,
        *,
        step: int,
        learning_rate: float,
        train_results: TaskResults,
        valid_results: TaskResults,
        unsampled_tasks: Sequence[str],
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
                    check_total_rmse_nan=key not in unsampled_tasks,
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
        """Name validation and training columns in the objective's metric order."""
        header = "# {:5s}".format("step")
        for task, train in train_results.items():
            if not train:
                continue
            suffix = f"_{task}" if len(train_results) > 1 else ""
            for name in self._display_metrics(train, task):
                header += "   "
                if valid_results[task]:
                    header += f"{name + '_val' + suffix:>11s} "
                header += f"{name + '_trn' + suffix:>11s}"
        header += "   {:8s}\n".format("lr")
        header += "# If there is no available reference data, rmse_*_{val,trn} will print nan\n"
        return header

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
        row = f"{step:7d}"
        for key, train in train_results.items():
            if not train:
                continue
            valid = valid_results[key]
            for name, value in train.items():
                row += "   "
                if valid:
                    row += f"{float(valid.get(name, float('nan'))):11.2e} "
                row += f"{float(value):11.2e}"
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
