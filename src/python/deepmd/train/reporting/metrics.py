# SPDX-License-Identifier: LGPL-3.0-or-later
"""Accumulation of training and validation metrics."""

import math
from collections.abc import (
    Mapping,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.metrics.reduction import (
    Diagnostic,
    accumulate_weighted,
    finalize_weighted,
)

if TYPE_CHECKING:
    import torch


MetricResults = dict[str, tuple[float, float]]


def step_metrics(
    fields: Mapping[str, Diagnostic],
    metrics: Mapping[str, Any] | None = None,
    *,
    available: Mapping[str, Any] | None = None,
) -> MetricResults:
    """Format one step's detached metrics, or an unobserved placeholder row."""
    if metrics is None:
        return dict.fromkeys(fields, (math.nan, 0.0))
    return {
        name: (
            (float(metrics.get(name, math.nan)), 1.0)
            if (True if available is None else available[name])
            else (math.nan, 0.0)
        )
        for name in fields
    }


def metric_values(metrics: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    """Extract display values from weighted metric results."""
    return {name: value for name, (value, _) in metrics.items()}


def observed_metrics(metrics: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    """Extract values for metrics with at least one effective observation."""
    return {name: value for name, (value, count) in metrics.items() if count > 0}


class TrainingMetricAccumulator:
    """Average per-step metrics independently for each training task.

    Each successful update with a valid sample contributes once per metric,
    regardless of the number of atoms or frames in the update. Missing
    labels are distinct from non-finite errors on available labels.

    Parameters
    ----------
    metrics : Mapping[str, Mapping[str, Diagnostic]]
        Each task's diagnostics in the order declared by its loss.
    disp_freq : int, optional
        Display interval in training steps. Changing the interval starts
        a fresh accumulation window on restart.
    """

    def __init__(
        self,
        metrics: Mapping[str, Mapping[str, Diagnostic]],
        *,
        disp_freq: int | None = None,
    ) -> None:
        self._disp_freq = disp_freq
        self._metrics = metrics
        self._totals: dict[str, dict[str, tuple[Any, Any]]] = {
            task: dict.fromkeys(names, (0.0, 0)) for task, names in metrics.items()
        }
        self._counts = dict.fromkeys(metrics, 0)

    def add(
        self,
        task_key: str,
        metrics: Mapping[str, Any],
        *,
        available: Mapping[str, Any] | None = None,
    ) -> None:
        """Record one optimizer step's detached scalar metrics.

        Out-of-place accumulation preserves the recorded value when the next
        training step reuses an output buffer.
        """
        totals = self._totals[task_key]
        unknown = metrics.keys() - totals.keys()
        if unknown:
            raise ValueError(
                f"Undeclared display metrics for task {task_key!r}: {sorted(unknown)}"
            )
        self._totals[task_key] = {
            name: accumulate_weighted(
                previous,
                metrics.get(name, float("nan")),
                True if available is None else available[name],
            )
            for name, previous in totals.items()
        }
        self._counts[task_key] += 1

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def result(self, task_key: str) -> MetricResults:
        """Return interval averages and observed step counts for one task."""
        return {
            name: finalize_weighted(*pair)
            for name, pair in self._totals[task_key].items()
        }

    def _definitions(self, task: str) -> dict[str, tuple]:
        """Store primitive values readable by the checkpoint tensor loader."""
        return {
            name: (field.sample, field.labels, field.convention, field.reduction)
            for name, field in self._metrics[task].items()
        }

    def _matches_definitions(self, task: str, saved: Mapping[str, Any]) -> bool:
        """Match saved diagnostic fingerprints with or without an explicit reduction."""
        current = self._definitions(task)
        if saved.keys() != current.keys():
            return False
        for name, expected in current.items():
            entry = saved[name]
            if not isinstance(entry, tuple):
                return False
            if entry != (expected[:3] if len(entry) == 3 else expected):
                return False
        return True

    def state_dict(self) -> dict[str, Any]:
        """Snapshot pending sums, label counts and successful updates."""
        tasks = {
            key: (count, self._totals[key].copy())
            for key, count in self._counts.items()
            if count
        }
        if not tasks:
            return {}
        return {
            "disp_freq": self._disp_freq,
            "tasks": tasks,
            "definitions": {task: self._definitions(task) for task in tasks},
        }

    def load_state_dict(
        self, state: Mapping[str, Any], *, device: "torch.device"
    ) -> None:
        """Restore matching task windows on the training device."""
        if not state or state["disp_freq"] != self._disp_freq:
            return
        import torch

        def local(value: Any) -> Any:
            return value.to(device) if torch.is_tensor(value) else value

        for key, (steps, totals) in state["tasks"].items():
            if key not in self._totals or totals.keys() != self._totals[key].keys():
                continue
            if "definitions" in state:
                saved = state["definitions"].get(key)
                if saved is None or not self._matches_definitions(key, saved):
                    continue
            self._counts[key] = steps
            # A saved window may list the same diagnostics in a different order.
            for name in self._totals[key]:
                total, count = totals[name]
                self._totals[key][name] = (local(total), local(count))

    def reset(self) -> None:
        """Clear interval values and counts while preserving metric names."""
        for task, totals in self._totals.items():
            self._totals[task] = dict.fromkeys(totals, (0.0, 0))
            self._counts[task] = 0
