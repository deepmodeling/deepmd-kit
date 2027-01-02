# SPDX-License-Identifier: LGPL-3.0-or-later
"""Centered input moments for conditioning fitting networks."""

from collections.abc import (
    Callable,
)

import array_api_compat
import numpy as np

from deepmd.dpmodel.stats.moments import (
    valid_moments,
)
from deepmd.dpmodel.stats.samples import (
    StatCache,
)
from deepmd.tensors.array_api import (
    to_numpy_array,
)


def _merge_moments(groups: np.ndarray) -> np.ndarray:
    """Pool counts, means and centered square sums along the group axis.

    For each component, the contribution of a group to the pooled sum of
    squares is its internal variation plus the displacement of its mean
    from the common mean, weighted by the number of observations.
    """
    counts, means, deviations = groups.transpose(2, 0, 1)
    total = counts.sum(axis=0)
    mean = (counts * means).sum(axis=0) / np.where(total > 0, total, 1)
    centered = (deviations + counts * np.square(means - mean)).sum(axis=0)
    return np.stack((total, mean, centered), axis=1)


def merge_parameter_moments(
    base: np.ndarray, local: np.ndarray, model_prob: float | None
) -> np.ndarray:
    """Weight observations relative to the first sampled task.

    A task replacing a zero-probability owner sets the reference weight.
    The observation count and the centered square sum scale together.
    """
    if model_prob is None:
        return local
    weighted = local * np.array([model_prob, 1.0, model_prob])
    return _merge_moments(np.stack((base, weighted)))


def _measure(samples: list[dict], name: str, width: int) -> np.ndarray:
    """Count one row per frame for fparam and one per occupied site for aparam."""
    if not samples:
        raise ValueError(f"{name} statistics require at least one sample.")
    groups = []
    for index, sample in enumerate(samples):
        if f"find_{name}" not in sample:
            raise ValueError(
                f"numb_{name} > 0 but {name} is not acquired for system {index}."
            )
        if not sample[f"find_{name}"]:
            raise ValueError(
                f"numb_{name} > 0 but no {name} data is provided for system {index}."
            )
        xp = array_api_compat.array_namespace(sample[name])
        values = xp.reshape(sample[name], (-1, width))
        values = xp.astype(values, xp.float64, copy=False)
        occupied = None
        if name == "aparam" and "atype" in sample:
            mask = sample.get("aparam_mask")
            if mask is None:
                mask = sample["atype"] >= 0
            # Preserve the site axis to avoid synchronizing a device count.
            occupied = xp.reshape(mask, (values.shape[0], 1))
            values = xp.where(occupied, values, 0.0)
            count = xp.broadcast_to(xp.sum(xp.astype(mask, xp.float64)), (width,))
        else:
            count = xp.full(
                (width,),
                values.shape[0],
                dtype=xp.float64,
                device=array_api_compat.device(values),
            )
        mean = xp.sum(values, axis=0) / xp.where(count > 0, count, 1.0)
        centered = values - mean
        if occupied is not None:
            centered = xp.where(occupied, centered, 0.0)
        groups.append(xp.stack((count, mean, xp.sum(centered**2, axis=0)), axis=1))
    # Only the small per-system summaries cross the device boundary.
    return _merge_moments(to_numpy_array(xp.stack(groups)))


def parameter_moments(
    merged: Callable[[], list[dict]] | list[dict],
    widths: dict[str, int],
    path: StatCache | None,
    *,
    default_fparam: list[float] | None,
) -> dict[str, np.ndarray]:
    """Load each family independently and measure missing entries on one sample."""
    stats = {}
    samples = None
    for name, width in widths.items():
        if not width:
            continue
        group = path
        if group is not None and name == "fparam" and default_fparam is not None:
            group = group.scope({"default_fparam": default_fparam})
        key = f"{name}_centered_moments"
        cached = None if group is None else group.load_required_items([key])
        if cached is not None:
            if valid_moments(cached[key], (width,)):
                stats[name] = cached[key]
                continue
            if group.mode == "r":
                raise ValueError(
                    f"Invalid {name} statistics at {group / key}. Expected "
                    f"{width} finite rows of count, mean and centered square "
                    "sum, with an all-zero row for each unobserved component."
                )
        if samples is None:
            samples = merged() if callable(merged) else merged
        stats[name] = _measure(samples, name, width)
        if group is not None:
            group.save_items({key: stats[name]})
    return stats
