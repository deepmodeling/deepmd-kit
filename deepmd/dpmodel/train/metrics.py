# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent accumulation of training and validation metrics."""

from collections.abc import (
    Mapping,
    Sequence,
)
from typing import (
    Any,
)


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
    """

    def __init__(self, metric_names: Mapping[str, Sequence[str]]) -> None:
        self._totals: dict[str, dict[str, Any]] = {
            task: dict.fromkeys(sorted(names), 0.0)
            for task, names in metric_names.items()
        }
        self._counts = dict.fromkeys(metric_names, 0)

    def add(self, task_key: str, metrics: Mapping[str, Any]) -> None:
        """Record one optimizer step's detached scalar metrics.

        Backends detach metrics from their differentiation graph before
        calling this method. Missing metrics propagate NaN rather than being
        treated as zero. Out-of-place addition preserves the recorded value
        when a backend reuses an output buffer on its next step.
        """
        totals = self._totals[task_key]
        unknown = metrics.keys() - totals.keys()
        if unknown:
            raise ValueError(
                f"Undeclared display metrics for task {task_key!r}: {sorted(unknown)}"
            )
        for name, total in totals.items():
            totals[name] = total + metrics.get(name, float("nan"))
        self._counts[task_key] += 1

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def average(self, task_key: str) -> dict[str, float]:
        """Return interval averages, or NaN for every unsampled metric."""
        totals = self._totals[task_key]
        count = self._counts[task_key]
        if count == 0:
            return dict.fromkeys(totals, float("nan"))
        return {name: float(total / count) for name, total in totals.items()}

    def reset(self) -> None:
        """Clear interval values and counts while preserving metric names."""
        for task, totals in self._totals.items():
            self._totals[task] = dict.fromkeys(totals, 0.0)
            self._counts[task] = 0


class ValidationMetricAccumulator:
    """Combine validation batches on the sampling axis of each metric.

    Ordinary display values carry the weight of their physical atoms. The
    full or projected Hessian error is a mean of per-frame squared errors, so its
    square root is taken once after pooling the valid frames.
    """

    def __init__(self) -> None:
        self._totals: dict[str, Any] = {}
        self._atoms: Any = 0
        self._frame_totals: dict[str, tuple[Any, Any]] = {}

    def add(
        self,
        metrics: Mapping[str, Any],
        inputs: Mapping[str, Any],
        *,
        frame_mask: Any = None,
        atom_mask: Any = None,
    ) -> None:
        """Accumulate detached scalars without reading device counts on the host."""
        physical = inputs["atype"] >= 0
        atoms = physical.sum()
        self._atoms = self._atoms + atoms
        for name, value in metrics.items():
            if name in ("rmse_hvp", "rmse_h", "mae_h"):
                counts = inputs.get("n_node")
                included = physical if atom_mask is None else atom_mask != 0
                valid = included.any(axis=-1) if counts is None else counts > 0
                if frame_mask is not None:
                    valid = valid & (frame_mask.reshape(-1) != 0)
                frames = valid.sum()
                total, count = self._frame_totals.get(name, (0.0, 0))
                error = value**2 if name.startswith("rmse") else value
                self._frame_totals[name] = (total + frames * error, count + frames)
            else:
                self._totals[name] = self._totals.get(name, 0.0) + atoms * value

    def average(self) -> dict[str, float]:
        """Return the weighted validation metrics at the display boundary."""
        atoms = int(self._atoms)
        values = (
            {name: float(total) / atoms for name, total in self._totals.items()}
            if atoms
            else {}
        )
        for name, (total, count) in self._frame_totals.items():
            if frames := int(count):
                mean = float(total) / frames
                values[name] = mean**0.5 if name.startswith("rmse") else mean
        return values
