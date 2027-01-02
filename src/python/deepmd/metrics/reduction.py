# SPDX-License-Identifier: LGPL-3.0-or-later
"""Streaming reduction of prediction errors."""

import math
from collections.abc import (
    Iterable,
    Mapping,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
    Literal,
)

import array_api_compat

from deepmd.atomistic.quantities import (
    Array,
)

Reduction = Literal["mean", "rms"]


def _check_reduction(reduction: str) -> Reduction:
    if reduction not in ("mean", "rms"):
        raise ValueError(
            f"Metric reduction must be 'mean' or 'rms', got {reduction!r}."
        )
    return reduction


def _check_weight(weight: Any) -> float:
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(
            f"Metric weight must be finite and nonnegative, got {weight!r}."
        )
    value = float(weight)
    return 0.0 if value == 0.0 else value


@dataclass(frozen=True)
class MetricTotal:
    """One additive error sum, its effective denominator and final reduction.

    For ``"mean"``, ``total`` is a weighted sum of values (which may be
    negative for signed quantities) and finalization computes
    ``total / weight``. For ``"rms"``, ``total`` is a weighted sum of
    squared errors and finalization computes ``sqrt(total / weight)``.
    """

    total: Array | float
    weight: Array | float
    reduction: Reduction = "mean"

    def __post_init__(self) -> None:
        _check_reduction(self.reduction)
        if getattr(self.total, "ndim", 0) or getattr(self.weight, "ndim", 0):
            raise ValueError("Metric total and weight must both be scalars.")
        if array_api_compat.is_torch_array(self.weight):
            return
        _check_weight(self.weight)
        if (
            self.reduction == "rms"
            and self.weight > 0
            and not array_api_compat.is_torch_array(self.total)
            and self.total < 0
        ):
            raise ValueError(
                f"Squared error total must be nonnegative, got {self.total!r}."
            )


def finalize_weighted(
    total: Any, weight: Any, *, reduction: Reduction = "mean"
) -> tuple[float, float]:
    """Read a weighted sum and total weight at the display boundary."""
    _check_reduction(reduction)
    weight = _check_weight(float(weight))
    mean = float(total) / weight if weight else float("nan")
    if reduction == "rms":
        if mean < 0:
            raise ValueError(f"Squared error mean must be nonnegative, got {mean!r}.")
        mean = math.sqrt(0.0 if mean == 0.0 else mean)
    return mean, weight


class WeightedMetrics:
    """Pool weighted statistics and apply each metric's declared reduction at display."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[Any, Any, Reduction]] = {}

    def _entry(self, name: str, reduction: Reduction) -> tuple[Any, Any]:
        checked = _check_reduction(reduction)
        existing = self._entries.get(name)
        if existing is None:
            return 0.0, 0
        total, total_weight, kind = existing
        if kind != checked:
            raise ValueError(
                f"Conflicting reductions for metric {name!r}: {kind!r} vs {checked!r}."
            )
        return total, total_weight

    def merge(self, batch: Mapping[str, MetricTotal]) -> None:
        """Combine additive error totals and their effective weights."""
        updates: dict[str, tuple[Any, Any, Reduction]] = {}
        for name, entry in batch.items():
            if not isinstance(entry, MetricTotal):
                raise TypeError(
                    f"Expected MetricTotal for {name!r}, got {type(entry).__name__}."
                )
            total, total_weight = self._entry(name, entry.reduction)
            value, weight = entry.total, entry.weight
            device_total = array_api_compat.is_torch_array(value)
            device_weight = array_api_compat.is_torch_array(weight)
            if device_total or device_weight:
                # Check each device contribution before summing. A negative
                # weight or square cannot be canceled by a later window.
                xp = array_api_compat.array_namespace(value if device_total else weight)
                if not device_weight:
                    weight = xp.full_like(value, float(weight), dtype=xp.float64)
                if not device_total:
                    value = xp.full_like(weight, float(value), dtype=xp.float64)
                value = xp.where(weight != 0, value.double(), 0.0)
                # Keep observed NaNs distinct from corrupt denominators.
                # The reporting boundary can then identify the failed metric.
                valid = weight >= 0
                if entry.reduction == "rms":
                    valid = valid & ~(value < 0)
                total = total + value
                total_weight = total_weight + xp.where(valid, weight.double(), xp.nan)
            elif weight:
                total, total_weight = total + value, total_weight + weight
            updates[name] = (total, total_weight, entry.reduction)
        self._entries.update(updates)

    def result(self) -> dict[str, tuple[float, float]]:
        """Read the reduced metrics and their total weights at the display boundary."""
        # Read device scalars together, including when some metrics have
        # only seen missing batches and still carry host scalars.
        scalars = [
            value.double()
            for total, total_weight, _ in self._entries.values()
            for value in (total, total_weight)
            if array_api_compat.is_torch_array(value)
        ]
        host = iter(())
        if scalars:
            xp = array_api_compat.array_namespace(scalars[0])
            host = iter(xp.stack(scalars).tolist())

        def read(value: Array | float) -> float:
            return (
                next(host) if array_api_compat.is_torch_array(value) else float(value)
            )

        return {
            name: finalize_weighted(
                read(total), read(total_weight), reduction=reduction
            )
            for name, (total, total_weight, reduction) in self._entries.items()
        }


def merge_weighted_errors(
    errors: Iterable[Mapping[str, MetricTotal]],
) -> dict[str, tuple[float, float]]:
    """Finalize streamed sums and total weights, omitting unobserved errors."""
    metrics = WeightedMetrics()
    for batch in errors:
        metrics.merge(batch)
    return {name: pair for name, pair in metrics.result().items() if pair[1]}
