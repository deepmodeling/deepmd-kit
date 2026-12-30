# SPDX-License-Identifier: LGPL-3.0-or-later
"""Accumulation of training and validation metrics."""

from collections.abc import (
    Mapping,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.evaluation.reduction import (
    Diagnostic,
    WeightedMetrics,
    accumulate_weighted,
    has_labels,
    label_frames,
)
from deepmd.train.loss import (
    Loss,
)
from deepmd.train.loss.reduction import (
    frame_atom_counts,
)

if TYPE_CHECKING:
    import torch


MetricResults = dict[str, tuple[float, float]]


def metric_availability(
    fields: Mapping[str, Diagnostic], labels: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Count a training objective only if at least one term has observations."""
    if labels is None:
        return dict.fromkeys(fields, True)
    available = {
        name: has_labels(label_frames(labels, *field.labels))
        for name, field in fields.items()
        if field.sample != "objective"
    }
    if len(available) != len(fields):
        # Device flags stay on the batch stream until the display boundary.
        observed = False
        for valid in available.values():
            observed = observed | valid
        for name, field in fields.items():
            if field.sample == "objective":
                available[name] = observed
    return available


def metric_values(metrics: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    """Extract display values from weighted metric results."""
    return {name: value for name, (value, _) in metrics.items()}


def observed_metrics(metrics: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    """Extract values for metrics with at least one effective observation."""
    return {name: value for name, (value, count) in metrics.items() if count > 0}


def _metric_result(total: Any, count: Any) -> tuple[float, float]:
    """Convert device scalars to a mean and effective count at display."""
    weight = float(count)
    return (float(total) / weight if weight else float("nan")), weight


class TrainingMetricAccumulator:
    """Average per-step metrics independently for each training task.

    Each successful update with a label contributes one observation of that
    metric, regardless of the number of atoms or frames in the update. Missing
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
        labels: Mapping[str, Any] | None = None,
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
        available = metric_availability(self._metrics[task_key], labels)
        for name, previous in totals.items():
            weight = available[name]
            value = metrics.get(name, float("nan"))
            totals[name] = accumulate_weighted(previous, value, weight)
        self._counts[task_key] += 1

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def result(self, task_key: str) -> MetricResults:
        """Return interval averages and observed step counts for one task."""
        return {
            name: _metric_result(*pair) for name, pair in self._totals[task_key].items()
        }

    def _definitions(self, task: str) -> dict[str, tuple]:
        """Store primitive values readable by the checkpoint tensor loader."""
        return {
            name: (field.sample, field.labels, field.convention)
            for name, field in self._metrics[task].items()
        }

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
            if "definitions" in state and state["definitions"][
                key
            ] != self._definitions(key):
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


class ValidationMetricAccumulator:
    """Pool validation diagnostics over the samples specified by the loss.

    An intensive frame error contributes once per populated frame. Atomic
    errors count selected sites, including an independent selection for
    magnetic forces. The component width of a given diagnostic is constant,
    so counting sites gives the same mean as counting components.
    """

    def __init__(self, loss: Loss) -> None:
        self._metrics = loss.training_metrics
        self._samples = {metric.sample for metric in self._metrics.values()}
        self._errors = WeightedMetrics()

    def add(
        self,
        metrics: Mapping[str, Any],
        inputs: Mapping[str, Any],
        *,
        labels: Mapping[str, Any],
        masks: Mapping[str, Any],
    ) -> None:
        """Accumulate detached scalars without reading device counts on the host."""
        n_node = inputs.get("n_node")
        atoms = n_node if n_node is not None else (inputs["atype"] >= 0).sum(axis=-1)
        counts = {}
        if "frame" in self._samples:
            counts["frame"] = atoms > 0
        if self._samples.intersection(("atom", "populated")):
            included = atoms
            if masks.get("mask") is not None:
                included = frame_atom_counts(
                    {"mask": masks["mask"], "n_node": n_node}, atoms.dtype
                )
            counts["atom"] = included
            counts["populated"] = included > 0
        if "magnetic" in self._samples:
            counts["magnetic"] = frame_atom_counts(
                {"mask": masks["mask_mag"][..., 0], "n_node": n_node}, atoms.dtype
            )
        weights = {}
        supervised = False
        for name in metrics:
            metric = self._metrics[name]
            if metric.sample == "objective":
                continue
            frames = label_frames(labels, *metric.labels)
            if metric.sample == "step":
                weights[name] = has_labels(frames)
                continue
            rows = counts[metric.sample] * frames
            weights[name] = rows.sum()
            if "objective" in self._samples:
                supervised = supervised | (rows > 0)

        # A composite objective can mix different units and prefactors.
        # Count each physical atom once if any term observes its frame.
        for name, value in metrics.items():
            weight = weights[name] if name in weights else (atoms * supervised).sum()
            self._errors.add(name, value, weight)

    def result(self) -> MetricResults:
        """Return pooled validation metrics with their effective sample counts."""
        return self._errors.result()
