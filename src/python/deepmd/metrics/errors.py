# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

import math
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
)

import array_api_compat
import numpy as np

from deepmd.metrics.reduction import (
    MetricTotal,
    Reduction,
    finalize_weighted,
)

if TYPE_CHECKING:
    from deepmd.atomistic.quantities import (
        Array,
        ModelOutputs,
        ObservedValues,
    )


def comparable(
    result: ModelOutputs,
    name: str,
    reference: ObservedValues | None,
    eligible_frames: Array | bool = True,
) -> Array:
    """Intersect prediction validity, observation and frame eligibility.

    The returned mask has the same shape and device as ``result.valid(name)``.
    A frame flag covers its entire segment of a packed atom or point axis.
    """
    return _observed_rows(result, name, reference, result.valid(name), eligible_frames)


def observed(
    result: ModelOutputs, name: str, reference: ObservedValues | None
) -> Array:
    """Locate recorded values independently of prediction and scoring masks."""
    valid = result.valid(name)
    domain = array_api_compat.array_namespace(valid).ones_like(valid)
    return _observed_rows(result, name, reference, domain, True)


def _observed_rows(
    result: ModelOutputs,
    name: str,
    reference: ObservedValues | None,
    valid: Array,
    eligible_frames: Array | bool,
) -> Array:
    if reference is None or eligible_frames is False:
        return array_api_compat.array_namespace(valid).zeros_like(valid)
    offsets = result.row_offsets(name)
    nframes = len(valid) if offsets is None else len(offsets) - 1
    frames = eligible_frames
    if not isinstance(frames, bool) and frames.shape != (nframes,):
        raise ValueError(f"Expected {nframes} eligible frames for {name!r}.")
    if isinstance(reference.values, tuple):
        if len(reference.values) != nframes:
            raise ValueError(f"Expected {nframes} matrix blocks for {name!r}.")
        xp = array_api_compat.array_namespace(valid)
        present = xp.asarray(
            [block is not None for block in reference.values],
            device=array_api_compat.device(valid),
        )
        frames = frames & present
    elif reference.frame_present is not None:
        if reference.frame_present.shape != (nframes,):
            raise ValueError(f"Expected {nframes} frame observations for {name!r}.")
        frames = frames & reference.frame_present
    elif reference.row_present is not None:
        if (
            result.specs[name].row_axis is None
            or reference.row_present.shape != valid.shape
        ):
            raise ValueError(
                f"Observation rows for {name!r} do not match its domain {valid.shape}."
            )
        valid = valid & reference.row_present
    if frames is True:
        return valid
    if offsets is not None:
        widths = offsets[1:] - offsets[:-1]
        if isinstance(valid, np.ndarray):
            frames = np.repeat(frames, widths)
        else:
            frames = frames.repeat_interleave(widths, output_size=len(valid))
    elif valid.ndim == 2:
        frames = frames[:, None]
    return valid & frames


@dataclass(frozen=True)
class ErrorStat:
    """Detached error sums and component count or weight on the input device."""

    absolute: Array | float
    squared: Array | float
    weight: Array | float

    def _value(self, total: Array | float, reduction: Reduction) -> float:
        value, weight = finalize_weighted(total, self.weight, reduction=reduction)
        if weight and not math.isfinite(value):
            raise ValueError("Non-finite error on a selected observation.")
        return value

    @property
    def mae(self) -> float:
        return self._value(self.absolute, "mean")

    @property
    def rmse(self) -> float:
        return self._value(self.squared, "rms")

    def check_finite(self) -> None:
        """Reject nonfinite host errors before reporting a named quantity.

        Device sums propagate invalid observations to the reporting boundary
        through their additive totals without synchronizing each batch.
        """
        if not array_api_compat.is_torch_array(self.squared) and not math.isfinite(
            self.squared
        ):
            raise ValueError("Non-finite error on a selected observation.")

    def totals(self, mae_key: str, rmse_key: str) -> dict[str, MetricTotal]:
        """Return additive contributions for streaming and distributed reduction."""
        weight = self.weight
        if array_api_compat.is_torch_array(self.squared):
            xp = array_api_compat.array_namespace(self.squared)
            if not array_api_compat.is_torch_array(weight):
                weight = xp.full_like(self.squared, weight, dtype=xp.float64)
            weight = xp.where(xp.isfinite(self.squared), weight.double(), xp.nan)
        return {
            mae_key: MetricTotal(self.absolute, weight, "mean"),
            rmse_key: MetricTotal(self.squared, weight, "rms"),
        }


def compute_error_stat(
    prediction: Array,
    reference: Array,
    weight: Array | None = None,
    *,
    selected: Array | None = None,
    divisor: Array | None = None,
) -> ErrorStat:
    """Sum aligned component errors in double precision.

    Selection and weight axes start at the leading sample axes. A per-site
    weight counts once per component. A divisor normalizes within a frame
    and does not change the relative weights of populated frames.
    """
    if prediction.shape != reference.shape:
        raise ValueError(
            f"Expected reference shape {prediction.shape}, got {reference.shape}."
        )
    arrays = (prediction, reference, weight, selected, divisor)
    xp = array_api_compat.array_namespace(*(x for x in arrays if x is not None))
    shape = prediction.shape

    def expand(value: Array) -> Array:
        """Insert singleton component axes after the sample axes."""
        if value.shape != shape[: value.ndim]:
            raise ValueError(f"Sample axes {value.shape} do not match {shape}.")
        return value.reshape((*value.shape, *((1,) * (len(shape) - value.ndim))))

    def double(value: Array) -> Array:
        if array_api_compat.is_torch_array(value):
            value = value.detach()
        return xp.astype(value, xp.float64, copy=False)

    def nonnegative(value: Array, role: str, active: Array | None) -> Array:
        value = expand(double(value))
        if active is not None:
            value = xp.where(active, value, 0.0)
        valid = xp.isfinite(value) & (value >= 0)
        if isinstance(value, np.ndarray):
            if not valid.all():
                raise ValueError(f"Evaluation {role} must be finite and nonnegative.")
            return value
        # Invalid device data propagates to the final report without a host read.
        return xp.where(valid, value, xp.nan)

    active = None if selected is None else expand(selected)
    if divisor is not None:
        if divisor.shape != shape[:1]:
            raise ValueError(f"Expected one divisor per frame, got {divisor.shape}.")
        divisor = nonnegative(divisor, "divisors", active)
        active = divisor != 0
    if weight is not None:
        weight = nonnegative(weight, "weights", active)
        active = weight != 0

    pred, ref = double(prediction), double(reference)
    if active is not None:
        pred, ref = xp.where(active, pred, 0.0), xp.where(active, ref, 0.0)
    diff = pred - ref
    if divisor is not None:
        diff = diff / xp.where(active, divisor, 1.0)
    absolute, squared = xp.abs(diff), diff * diff
    if weight is not None:
        count = xp.sum(xp.broadcast_to(weight, shape))
        absolute, squared = absolute * weight, squared * weight
    elif active is not None:
        count = xp.sum(xp.broadcast_to(active, shape), dtype=xp.int64)
    else:
        count = math.prod(shape)
    return ErrorStat(xp.sum(absolute), xp.sum(squared), count)


def output_errors(
    result: ModelOutputs,
    name: str,
    reference: ObservedValues | None,
    eligible_frames: Array | bool = True,
    *,
    weights: ObservedValues | None = None,
    divisor: Array | None = None,
) -> ErrorStat:
    """Compare one named quantity in its physical frame, atom or point domain.

    Both matrix axes must follow the same real-atom order as the prediction.
    Ragged matrices contribute all ordered components independently. Scalar
    row weights follow the validity domain, excluding missing observations.
    """
    prediction = result[name]
    if reference is None:
        return ErrorStat(0.0, 0.0, 0)
    selected = comparable(result, name, reference, eligible_frames)
    target = reference.values
    if isinstance(prediction, tuple) or isinstance(target, tuple):
        if weights is not None or divisor is not None:
            raise ValueError("Matrix blocks require unweighted component errors.")
        total = ErrorStat(0.0, 0.0, 0)
        for i, (block, ref) in enumerate(zip(prediction, target, strict=True)):
            if ref is None:
                continue
            stat = compute_error_stat(block, ref, selected=selected[i])
            total = ErrorStat(
                total.absolute + stat.absolute,
                total.squared + stat.squared,
                total.weight + stat.weight,
            )
        total.check_finite()
        return total

    weight = None
    if weights is not None:
        selected = selected & comparable(result, name, weights)
        weight = weights.values
        if isinstance(weight, tuple) or weight.shape != selected.shape:
            raise ValueError(f"Expected one weight per {name!r} row.")
    row = result.specs[name].row_axis
    if row is not None:
        if divisor is not None:
            raise ValueError("Per-frame normalization requires a frame quantity.")
        # A response can have component axes before the atom axis. Move
        # that axis beside the frame axis before broadcasting row masks.
        first = selected.ndim - 1
        if row:
            prediction = prediction.swapaxes(first, first + row)
            target = target.swapaxes(first, first + row)
    stat = compute_error_stat(
        prediction, target, weight, selected=selected, divisor=divisor
    )
    stat.check_finite()
    return stat
