# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent accumulation of training display metrics."""

import math
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat


class TrainingMetricAccumulator:
    """Average per-step metrics independently for each training task.

    Metric names are declared before training so an unsampled task has the
    same columns as a sampled task. Each update has equal weight, matching
    the arithmetic mean of the reported per-step metrics rather than a
    pooled error over atoms. Scalar arrays stay on their original device
    until :meth:`average` converts them to Python floats for display.

    Parameters
    ----------
    metric_names : Mapping[str, Sequence[str]]
        Display metric names for each task, excluding internal loss terms.
    reduce_sum : callable, optional
        Backend reduction of packed totals and counts at display time.
    """

    def __init__(
        self,
        metric_names: Mapping[str, Sequence[str]],
        *,
        reduce_sum: Callable[[list[Any]], list[float]] | None = None,
    ) -> None:
        self._totals: dict[str, dict[str, Any]] = {
            task: dict.fromkeys(sorted(names), 0.0)
            for task, names in sorted(metric_names.items())
        }
        self._reduce_sum = reduce_sum
        self._valid = {
            task: dict.fromkeys(names, 0) for task, names in self._totals.items()
        }
        self._counts = dict.fromkeys(self._totals, 0)

    def add(self, task_key: str, metrics: Mapping[str, Any]) -> None:
        """Record one optimizer step's detached scalar metrics.

        Backends detach metrics from their differentiation graph before
        calling this method. Missing observations are skipped independently per metric.
        Out-of-place addition preserves the recorded value
        when a backend reuses an output buffer on its next step.
        """
        totals = self._totals[task_key]
        unknown = metrics.keys() - totals.keys()
        if unknown:
            raise ValueError(
                f"Undeclared display metrics for task {task_key!r}: {sorted(unknown)}"
            )
        for name, value in metrics.items():
            if hasattr(value, "ndim"):
                xp = array_api_compat.array_namespace(value)
                valid = ~xp.isnan(value)
                value = xp.where(valid, value, 0.0)
            elif math.isnan(value):
                continue
            else:
                valid = 1
            totals[name] = totals[name] + value
            self._valid[task_key][name] = self._valid[task_key][name] + valid
        self._counts[task_key] += 1

    def synchronize(self) -> None:
        """Reduce task counts and metric sums and counts once per display window."""
        if self._reduce_sum is None:
            return
        fields = [self._counts, *self._totals.values(), *self._valid.values()]
        slots = [(field, key) for field in fields for key in field]
        reduced = self._reduce_sum([field[key] for field, key in slots])
        for (field, key), value in zip(slots, reduced, strict=True):
            field[key] = value

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def average(self, task_key: str) -> dict[str, float]:
        """Return interval averages, or NaN for every unsampled metric."""
        totals = self._totals[task_key]
        counts = self._valid[task_key]
        return {
            name: float(total / counts[name]) if counts[name] else float("nan")
            for name, total in totals.items()
        }

    def reset(self) -> None:
        """Clear interval values and counts while preserving metric names."""
        for task, totals in self._totals.items():
            self._totals[task] = dict.fromkeys(totals, 0.0)
            self._valid[task] = dict.fromkeys(totals, 0)
            self._counts[task] = 0
