# SPDX-License-Identifier: LGPL-3.0-or-later
"""Backend-independent accumulation of training and validation metrics."""

from collections.abc import (
    Mapping,
    Sequence,
)
from typing import (
    Any,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.loss.reduction import (
    frame_atom_counts,
    has_labels,
    label_frames,
)

MetricLabels = Mapping[str, tuple[str, ...]]
_MAGNETIC_FORCE_METRICS = frozenset({"rmse_fm", "mae_fm"})
_POOLED_RMSE = frozenset({"rmse_hvp", "rmse_h", "rmse_fm"})
_FRAME_METRICS = frozenset({"rmse_hvp", "rmse_h", "mae_h"})


def metric_available(
    fields: MetricLabels, name: str, labels: Mapping[str, Any] | None
) -> Any:
    """Return the label availability for one diagnostic on the batch device."""
    required = fields.get(name)
    if required and labels is not None:
        return has_labels(label_frames(labels, *required))
    return True


def _accumulate(previous: tuple[Any, Any], value: Any, weight: Any) -> tuple[Any, Any]:
    """Ignore absent labels without discarding NaNs from labeled samples."""
    total, count = previous
    if isinstance(weight, (int, np.generic, np.ndarray)):
        if not weight:
            return previous
        contribution = value if weight == 1 else weight * value
    else:
        xp = array_api_compat.array_namespace(weight)
        contribution = xp.where(weight != 0, weight * value, 0.0)
    return total + contribution, count + weight


def _mean(total: Any, count: Any) -> float:
    """Convert device scalars only at the display boundary."""
    weight = int(count)
    return float(total) / weight if weight else float("nan")


class TrainingMetricAccumulator:
    """Average per-step metrics independently for each training task.

    Each successful update with a label contributes one observation of that
    metric, regardless of the number of atoms or frames in the update. Missing
    labels are distinct from non-finite errors on available labels.

    Parameters
    ----------
    metric_names : Mapping[str, Sequence[str]]
        Display metric names for each task, excluding internal loss terms.
    metric_labels : Mapping[str, MetricLabels], optional
        Optional fields required by each metric of each task.
    """

    def __init__(
        self,
        metric_names: Mapping[str, Sequence[str]],
        metric_labels: Mapping[str, MetricLabels] | None = None,
    ) -> None:
        self._labels = metric_labels or {}
        self._totals: dict[str, dict[str, tuple[Any, Any]]] = {
            task: dict.fromkeys(sorted(names), (0.0, 0))
            for task, names in metric_names.items()
        }
        self._counts = dict.fromkeys(metric_names, 0)

    def add(
        self,
        task_key: str,
        metrics: Mapping[str, Any],
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        """Record one optimizer step's detached scalar metrics.

        Out-of-place accumulation preserves the recorded value when a backend
        reuses an output buffer on its next step.
        """
        totals = self._totals[task_key]
        unknown = metrics.keys() - totals.keys()
        if unknown:
            raise ValueError(
                f"Undeclared display metrics for task {task_key!r}: {sorted(unknown)}"
            )
        fields = self._labels.get(task_key, {})
        for name, previous in totals.items():
            weight = metric_available(fields, name, labels)
            value = metrics.get(name, float("nan"))
            totals[name] = _accumulate(previous, value, weight)
        self._counts[task_key] += 1

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def average(self, task_key: str) -> dict[str, float]:
        """Return interval averages, or NaN for every unsampled metric."""
        return {name: _mean(*pair) for name, pair in self._totals[task_key].items()}

    def reset(self) -> None:
        """Clear interval values and counts while preserving metric names."""
        for task, totals in self._totals.items():
            self._totals[task] = dict.fromkeys(totals, (0.0, 0))
            self._counts[task] = 0


class ValidationMetricAccumulator:
    """Combine validation batches on the sampling axis of each metric.

    Magnetic force errors pool Cartesian components over labeled magnetic
    sites. Full and projected Hessian errors give equal weight to each
    eligible frame. For these metrics, RMSE takes the square root after
    pooling squared errors. Other metrics use physical atom counts.
    """

    def __init__(self, metric_labels: MetricLabels) -> None:
        self._labels = metric_labels
        self._totals: dict[str, tuple[Any, Any]] = {}

    @staticmethod
    def magnetic_mask(
        metrics: Mapping[str, Any],
        prediction: Mapping[str, Any],
    ) -> Any:
        """Select magnetic sites on the dense or ragged validation node axis."""
        if _MAGNETIC_FORCE_METRICS.isdisjoint(metrics):
            return None
        return prediction["mask_mag"][..., 0]

    def add(
        self,
        metrics: Mapping[str, Any],
        inputs: Mapping[str, Any],
        *,
        labels: Mapping[str, Any],
        atom_mask: Any = None,
    ) -> None:
        """Accumulate detached scalars without reading device counts on the host."""
        n_node = inputs.get("n_node")
        atoms = n_node if n_node is not None else (inputs["atype"] >= 0).sum(axis=-1)
        eligible = atoms
        if atom_mask is not None:
            eligible = frame_atom_counts(
                {"mask": atom_mask, "n_node": n_node}, atoms.dtype
            )
        for name, value in metrics.items():
            frames = label_frames(labels, *self._labels.get(name, ()))
            if name in _FRAME_METRICS:
                weight = ((eligible > 0) & frames).sum()
            elif name in _MAGNETIC_FORCE_METRICS:
                # Each selected site contributes three Cartesian components.
                weight = 3 * (eligible * frames).sum()
            else:
                weight = (atoms * frames).sum()
            if name in _POOLED_RMSE:
                value = value**2
            self._totals[name] = _accumulate(
                self._totals.get(name, (0.0, 0)), value, weight
            )

    def average(self) -> dict[str, float]:
        """Return the weighted validation metrics at the display boundary."""
        values = {}
        for name, pair in self._totals.items():
            mean = _mean(*pair)
            if name in _POOLED_RMSE:
                mean = mean**0.5
            values[name] = mean
        return values
