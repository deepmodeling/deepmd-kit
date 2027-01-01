# SPDX-License-Identifier: LGPL-3.0-or-later
"""Label selection and streaming reduction of prediction errors."""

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
import numpy as np

from deepmd.quantities import (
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
class Diagnostic:
    """Sampling unit, optional labels and pooling rule for one loss diagnostic.

    A frame contributes once to a frame mean. Normalization by the number
    of sites requires a populated frame. Atomic and magnetic means use
    independent site selections. A composite objective counts physical
    atoms in frames with at least one observed term. A step diagnostic
    reports a batch objective with no per-observation decomposition.
    The convention distinguishes quantities sharing a display name, such
    as ordinary and relative force errors. The reduction states whether
    pooled validation averages values linearly (``"mean"``) or pools mean
    squares before taking one square root at display (``"rms"``). A missing
    physical unit means the diagnostic has no specified unit.
    """

    sample: Literal[
        "frame",
        "populated",
        "atom",
        "magnetic",
        "step",
        "objective",
        "token",
        "coordinate",
        "distance",
        "molecule",
    ]
    labels: tuple[str, ...] = ()
    convention: float | bool | tuple | None = None
    reduction: Reduction = "mean"
    unit: str | tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        _check_reduction(self.reduction)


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


def as_mask(value: Array | float) -> Array | bool:
    """Preserve scalar flags and cast array masks on their original device."""
    if isinstance(value, (int, float)) or (
        array_api_compat.is_numpy_array(value) and value.ndim == 0
    ):
        return bool(value)
    xp = array_api_compat.array_namespace(value)
    return xp.astype(value, xp.bool, copy=False)


def label_frames(labels: Mapping[str, Any], *keys: str) -> Array | bool:
    """Intersect available labels and real frames for one loss term.

    Homogeneous batches keep a scalar flag. A mixed field or a frame mask
    produces a boolean array with shape (nf,). The intersection is taken
    before reducing over frames, since dependent labels must occur together.
    """
    mask = labels.get("frame_mask")
    if mask is not None:
        mask = as_mask(mask)
    for key in keys:
        found = as_mask(labels.get("find_" + key, False))
        if mask is False or found is False:
            return False
        mask = found if mask is None else mask & found
    return True if mask is None else mask


def has_labels(frames: Array | bool) -> Array | bool:
    """Return a scalar availability flag on the original device."""
    if getattr(frames, "ndim", 0) == 0:
        return frames
    return array_api_compat.array_namespace(frames).any(frames)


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
            if array_api_compat.is_torch_array(
                value
            ) or array_api_compat.is_torch_array(weight):
                # Check each device contribution before summing. A negative
                # weight or square cannot be canceled by a later window.
                xp = array_api_compat.array_namespace(value, weight)
                if not array_api_compat.is_torch_array(weight):
                    weight = xp.full_like(value, weight, dtype=xp.float64)
                if not array_api_compat.is_torch_array(value):
                    value = xp.full_like(weight, value, dtype=xp.float64)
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


def weighted_average(
    errors: Iterable[Mapping[str, MetricTotal]],
) -> dict[str, float]:
    """Return the final error values across systems, omitting empty selections."""
    return {key: value for key, (value, _) in merge_weighted_errors(errors).items()}
