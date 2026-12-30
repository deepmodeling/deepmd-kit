# SPDX-License-Identifier: LGPL-3.0-or-later
"""Accumulation of training and validation metrics."""

from collections.abc import (
    Mapping,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.evaluation.reduction import (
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

MetricLabels = Mapping[str, tuple[str, ...]]


def metric_available(
    fields: MetricLabels, name: str, labels: Mapping[str, Any] | None
) -> Any:
    """Return the label availability for one diagnostic on the batch device."""
    required = fields.get(name)
    if required and labels is not None:
        return has_labels(label_frames(labels, *required))
    return True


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
    disp_freq : int, optional
        Display interval in training steps. Changing the interval starts
        a fresh accumulation window on restart.
    """

    def __init__(
        self,
        metric_names: Mapping[str, Sequence[str]],
        metric_labels: Mapping[str, MetricLabels] | None = None,
        *,
        disp_freq: int | None = None,
    ) -> None:
        self._disp_freq = disp_freq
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

        Out-of-place accumulation preserves the recorded value when the next
        training step reuses an output buffer.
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
            totals[name] = accumulate_weighted(previous, value, weight)
        self._counts[task_key] += 1

    def count(self, task_key: str) -> int:
        """Return the number of recorded optimizer steps for one task."""
        return self._counts[task_key]

    def average(self, task_key: str) -> dict[str, float]:
        """Return interval averages, or NaN for every unsampled metric."""
        return {name: _mean(*pair) for name, pair in self._totals[task_key].items()}

    def state_dict(self) -> dict[str, Any]:
        """Snapshot pending sums, label counts and successful updates."""
        tasks = {
            key: (count, self._totals[key].copy())
            for key, count in self._counts.items()
            if count
        }
        return {"disp_freq": self._disp_freq, "tasks": tasks} if tasks else {}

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
            self._counts[key] = steps
            self._totals[key] = {
                name: (local(total), local(count))
                for name, (total, count) in totals.items()
            }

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

    def average(self) -> dict[str, float]:
        """Return validation metrics, including NaN for unobserved labels."""
        return {name: pair[0] for name, pair in self._errors.result().items()}
