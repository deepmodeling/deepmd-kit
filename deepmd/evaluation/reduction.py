# SPDX-License-Identifier: LGPL-3.0-or-later
"""Label selection and streaming reduction of prediction errors."""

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

from deepmd.dpmodel.array_api import (
    Array,
)


@dataclass(frozen=True)
class Diagnostic:
    """Sampling unit and optional labels for one loss diagnostic.

    A frame contributes once to a frame mean. Normalization by the number
    of sites requires a populated frame. Atomic and magnetic means use
    independent site selections. A physical count includes all real input
    atoms. A composite objective restricts that count to frames with at
    least one observed term.
    """

    sample: Literal["frame", "populated", "atom", "magnetic", "physical", "objective"]
    labels: tuple[str, ...] = ()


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
    """Ignore absent labels without discarding NaNs from labeled samples."""
    total, count = previous
    if isinstance(weight, (int, float, np.generic, np.ndarray)):
        if not weight:
            return previous
        contribution = value if weight == 1 else weight * value
    else:
        xp = array_api_compat.array_namespace(weight)
        contribution = xp.where(weight != 0, weight * value, 0.0)
    return total + contribution, count + weight


class WeightedMetrics:
    """Accumulate partial means on the batch device, pooling RMSE as MSE."""

    def __init__(self) -> None:
        self._totals: dict[str, tuple[Any, Any]] = {}

    def add(self, name: str, value: Any, weight: Any) -> None:
        """Add a batch statistic with its observation count or total weight."""
        if name.startswith("rmse"):
            value = value * value
        self._totals[name] = accumulate_weighted(
            self._totals.get(name, (0.0, 0)), value, weight
        )

    def result(self) -> dict[str, tuple[float, float]]:
        """Read the weighted means and their denominators at the display boundary."""
        result = {}
        for name, (total, count) in self._totals.items():
            weight = float(count)
            mean = float(total) / weight if weight else float("nan")
            if name.startswith("rmse"):
                mean = mean**0.5
            result[name] = mean, weight
        return result


def merge_weighted_errors(
    errors: Iterable[dict[str, tuple[float, float]]],
) -> dict[str, tuple[float, float]]:
    """Combine prediction errors, keeping the weight they were combined over.

    An MAE is the mean of the absolute errors and an RMSE the root of the mean
    of their squares, so both are recovered exactly from the partial results by
    weighting the mean, respectively the squared mean, by the number of
    elements each was taken over. Combining partial results is therefore
    equivalent to evaluating the whole set at once, which lets a caller
    evaluate in chunks.

    Parameters
    ----------
    errors : Iterable[dict[str, tuple[float, float]]]
        One ``{quantity: (error, weight)}`` mapping per partial result. A
        quantity name starts with ``mae`` or ``rmse``.

    Returns
    -------
    dict[str, tuple[float, float]]
        The combined ``(error, weight)`` of every quantity, itself suitable as
        one partial result of a further combination.

    Raises
    ------
    RuntimeError
        If a quantity name identifies neither an MAE nor an RMSE.
    """
    metrics = WeightedMetrics()
    for batch in errors:
        for name, (value, weight) in batch.items():
            if not name.startswith(("mae", "rmse")):
                raise RuntimeError(f"Unknown error type: {name}")
            metrics.add(name, value, weight)
    return {name: pair for name, pair in metrics.result().items() if pair[1]}


def weighted_average(
    errors: Iterable[dict[str, tuple[float, float]]],
) -> dict[str, float]:
    """Return the final error values across systems, omitting empty selections."""
    return {key: value for key, (value, _) in merge_weighted_errors(errors).items()}
