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

import array_api_compat
import numpy as np

from deepmd.metrics.reduction import (
    _check_weight,
    finalize_weighted,
)
from deepmd.train.loss.supervision.reduction import (
    Diagnostic,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    import torch

    from deepmd.data.reading.batch import (
        FrameSelection,
    )
    from deepmd.metrics.reduction import (
        MetricTotal,
        Reduction,
    )
    from deepmd.train.session.tasks import (
        TrainingTask,
    )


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


def _display_name(name: str, symm_virial: bool) -> str:
    if symm_virial and name in {"rmse_v", "mae_v"}:
        return name.replace("_v", "_symm_v")
    return name


def metric_description(
    tasks: Mapping[str, "TrainingTask"], *, independent: bool, average: bool
) -> str:
    """Describe the observation scope and units in all three reporting outputs."""
    ranks = "rank 0 only" if independent else "all ranks"
    window = "mean over successful steps" if average else "current successful step"
    parts = [f"Training covers {ranks} ({window}). Missing observations give nan."]
    for key, task in tasks.items():
        symm = getattr(task.loss, "symm_virial", False)
        columns = []
        for name, field in task.loss.training_metrics.items():
            unit = field.unit or "unit unspecified"
            if field.sample == "objective":
                unit = "batch-dependent objective"
            columns.append(f"{_display_name(name, symm)} ({unit})")
        parts.append(f"{key} " + ", ".join(columns))
    return " ".join(parts)


def metric_failure(
    name: str,
    value: float,
    *,
    phase: str,
    step: int | None = None,
    location: str = "",
    symm_virial: bool = False,
) -> RuntimeError:
    """Describe a failed observed metric at the finest available granularity."""
    reason = "NaN" if math.isnan(value) else "Infinity"
    batch = "" if step is None else f" at batch {step}"
    metric = _display_name(name, symm_virial).upper()
    source = f" for {location}" if location else ""
    return RuntimeError(
        f"{reason} detected{batch}: {phase} {metric}{source} is {value}."
    )


def check_sampled_metrics(
    task: "TrainingTask",
    results: MetricResults,
    windows: list[
        tuple["FrameSelection", dict[str, tuple["torch.Tensor", "torch.Tensor"]]]
    ],
    *,
    step: int | None,
) -> None:
    """Locate observed errors after pooling the validation window.

    A finite reported sum already establishes finiteness of its terms.
    For an omitted column only its masked residual peaks are available.
    Read those together at the same reporting boundary.
    """
    checks = []
    for selection, peaks in windows:
        for name, (peak, frame) in peaks.items():
            if name in results:
                value, count = results[name]
                if not count or math.isfinite(value):
                    continue
            checks.append((name, selection, peak, frame))
    if not checks:
        return
    import torch

    values = torch.stack([peak for _, _, peak, _ in checks]).tolist()
    for (name, selection, _, frame), value in zip(checks, values, strict=True):
        if math.isfinite(value):
            continue
        location = task.frame_location(selection, int(frame), training=False)
        metric = task.loss.training_metrics.get(name)
        labels = metric.labels if metric is not None else ()
        if not labels and len(task.loss.label_requirement) == 1:
            (column,) = task.loss.label_requirement
            labels = (column.source or column.key,)
        if labels:
            location += f", {', '.join(labels)}"
        raise metric_failure(
            name,
            value,
            phase="validation",
            step=step,
            location=location,
            symm_virial=getattr(task.loss, "symm_virial", False),
        )


def metric_values(
    metrics: Mapping[str, tuple[float, float]],
    *,
    step: int,
    phase: str,
    task: str | None = None,
    symm_virial: bool = False,
) -> dict[str, float]:
    """Check every observed diagnostic before exposing the row to any writer."""
    values = {}
    for name, (value, count) in metrics.items():
        if count == 0:
            value = math.nan
        elif not math.isfinite(value):
            raise metric_failure(
                name,
                value,
                phase=phase,
                step=step,
                location="" if task is None else f"task {task!r}",
                symm_virial=symm_virial,
            )
        values[_display_name(name, symm_virial)] = value
    return values


def accumulate_weighted(
    previous: tuple[Any, Any], value: Any, weight: Any
) -> tuple[Any, Any]:
    """Accumulate a weighted value into ``(total, total_weight)``.

    Ignore absent labels without discarding NaNs from labeled samples.
    """
    total, total_weight = previous
    if isinstance(weight, (int, float, np.generic, np.ndarray)):
        _check_weight(weight)
        if not weight:
            return previous
        contribution = value if weight == 1 else weight * value
        return total + contribution, total_weight + weight
    xp = array_api_compat.array_namespace(weight)
    if xp.isdtype(weight.dtype, "bool"):
        product = weight * value
        return (
            total + xp.where(weight, product, xp.zeros_like(product)),
            total_weight + weight,
        )
    # Keep device accumulation sync-free; invalid weights poison total_weight with NaN.
    numeric = (
        weight
        if xp.isdtype(weight.dtype, "real floating")
        else xp.astype(weight, xp.float64, copy=False)
    )
    safe = xp.where(
        xp.isfinite(numeric) & (numeric >= 0), numeric, xp.full_like(numeric, xp.nan)
    )
    product = safe * value
    return (
        total + xp.where(numeric != 0, product, xp.zeros_like(product)),
        total_weight + safe,
    )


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
    world_size : int, optional
        Rank count for the recorded training interval.
    task_sampling : str, optional
        Whether the interval covers all ranks or only the chief's task draws.
    """

    def __init__(
        self,
        metrics: Mapping[str, Mapping[str, Diagnostic]],
        *,
        disp_freq: int | None = None,
        world_size: int = 1,
        task_sampling: str = "synchronized",
    ) -> None:
        self._disp_freq = disp_freq
        self._world_size = world_size
        self._task_sampling = task_sampling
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
            name: (
                field.sample,
                field.labels,
                field.convention,
                field.reduction,
                field.unit,
            )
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
            "world_size": self._world_size,
            "task_sampling": self._task_sampling,
            "tasks": tasks,
            "definitions": {task: self._definitions(task) for task in tasks},
        }

    def load_state_dict(
        self, state: Mapping[str, Any], *, device: "torch.device"
    ) -> None:
        """Restore matching task windows on the training device."""
        if (
            not state
            or state["disp_freq"] != self._disp_freq
            or state.get("world_size") != self._world_size
            or state.get("task_sampling") != self._task_sampling
        ):
            return
        import torch

        def local(value: Any) -> Any:
            return value.to(device) if torch.is_tensor(value) else value

        for key, (steps, totals) in state["tasks"].items():
            if key not in self._totals or totals.keys() != self._totals[key].keys():
                continue
            if state["definitions"].get(key) != self._definitions(key):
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


class RankMetrics:
    """Retain additive diagnostics on device until a display or checkpoint.

    All ranks choose the same tasks in the same order. A single reduction
    pools unequal local observations within each successful step. Keeping
    steps separate preserves their equal weights in the display average.
    """

    def __init__(self) -> None:
        self._steps: list[str] = []
        self._rows: list[torch.Tensor] = []
        self._columns: dict[str, dict[str, Reduction]] = {}

    def add(self, task: str, totals: Mapping[str, "MetricTotal"]) -> None:
        """Record an independent FP64 row without synchronizing the device."""
        import torch

        if not totals:
            return
        if task not in self._columns:
            self._columns[task] = {
                name: item.reduction for name, item in totals.items()
            }
        data = []
        for name in self._columns[task]:
            item = totals[name]
            value = item.total
            weight = item.weight
            data.append(value)
            data.append(
                weight if torch.is_tensor(weight) else value.new_full((), weight)
            )
        self._rows.append(torch.stack(data))
        self._steps.append(task)

    def collect(
        self,
        tasks: Mapping[str, "TrainingTask"],
        accumulator: TrainingMetricAccumulator | None,
        run_on_chief: "Callable[..., None]",
    ) -> None:
        """Merge global per-step statistics into the chief's restartable window."""
        if not self._rows:
            return
        import torch
        import torch.distributed as dist

        pairs = torch.cat(self._rows).reshape(-1, 2)
        pairs[:, 0].masked_fill_(pairs[:, 1] == 0, 0)
        dist.reduce(pairs, dst=0)

        def record() -> None:
            assert accumulator is not None
            rows = iter(pairs.tolist())
            for task in self._steps:
                results = {
                    name: finalize_weighted(*next(rows), reduction=reduction)
                    for name, reduction in self._columns[task].items()
                }
                tasks[task].loss.finish_validation(results)
                accumulator.add(
                    task,
                    {key: value for key, (value, _) in results.items()},
                    available={key: count > 0 for key, (_, count) in results.items()},
                )

        run_on_chief(record, operation="pooling training observations")
        self._rows.clear()
        self._steps.clear()
