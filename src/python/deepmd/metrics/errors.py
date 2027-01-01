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
    Any,
)

import array_api_compat
import numpy as np

from deepmd.metrics.reduction import (
    MetricTotal,
    Reduction,
    finalize_weighted,
    has_labels,
    label_frames,
)
from deepmd.virial import (
    stress_from_virial,
    symmetric_part,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from deepmd.quantities import (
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
    absolute_sum = xp.sum(absolute)
    squared_sum = xp.sum(squared)
    if (
        selected is not None
        and isinstance(prediction, np.ndarray)
        and not math.isfinite(squared_sum)
    ):
        raise ValueError("Non-finite error on a selected observation.")
    return ErrorStat(absolute_sum, squared_sum, count)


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
    return compute_error_stat(
        prediction, target, weight, selected=selected, divisor=divisor
    )


def observed_frames(data: Mapping[str, Any], *labels: str) -> np.ndarray:
    """Select valid frames carrying all requested optional observations."""
    return np.broadcast_to(label_frames(data, *labels), (len(data["type"]),))


def contributing_sites(
    prediction: Mapping[str, np.ndarray], real: np.ndarray
) -> np.ndarray:
    """Select outputs at real centers included by the model."""
    return real & (prediction["mask"].reshape(real.shape) != 0)


def energy_outputs(
    labels: Mapping[str, Any], *, has_pbc: bool, has_spin: bool
) -> set[str]:
    """Select the energy outputs with observed labels in this batch."""
    fields = {
        key for key in ("energy", "force") if has_labels(label_frames(labels, key))
    }
    if has_spin and has_labels(label_frames(labels, "force_mag")):
        fields.update(("force_mag", "mask_mag"))
    if has_pbc and has_labels(label_frames(labels, "virial")):
        fields.add("virial")
    return fields


def compute_energy_type_metrics(
    prediction: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    has_pbc: bool,
    *,
    metric_keys: Mapping[str, tuple[str, str]],
    symm_virial: bool = False,
    detail: Callable[[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None], None]
    | None = None,
    energy_counts: np.ndarray | None = None,
) -> dict[str, MetricTotal]:
    """Compare named energy outputs for validation and dataset testing.

    Each quantity contributes an absolute sum, a squared sum and its own
    denominator. The detail writer receives the same projected values
    with the frame selection and any magnetic site mask, in input order.
    """
    real = test_data["type"] >= 0
    shape = real.shape
    nframes, natoms = shape
    counts = real.sum(axis=1)
    errors: dict[str, MetricTotal] = {}

    def record(
        name: str,
        pred: np.ndarray,
        ref: np.ndarray,
        selected: np.ndarray,
        *,
        sites: np.ndarray | None = None,
        magnetic: np.ndarray | None = None,
        weight: np.ndarray | None = None,
    ) -> None:
        """Select valid frames and sites before subtracting any placeholders."""
        if name not in metric_keys:
            return
        if detail is not None:
            detail(name, ref, pred, selected, magnetic)
        rows = selected if sites is None else (sites & selected[:, None])
        if magnetic is not None:
            rows &= magnetic
        if not rows.any():
            return
        if not rows.all():
            pred, ref = pred[rows], ref[rows]
            if weight is not None:
                weight = weight[rows]
        stat = compute_error_stat(pred, ref, weight)
        if stat.weight > 0:
            errors.update(stat.totals(*metric_keys[name]))

    def extensive(
        name: str,
        pred: np.ndarray,
        ref: np.ndarray,
        selected: np.ndarray,
        size: np.ndarray,
    ) -> None:
        """Normalize within each frame before pooling populated frames."""
        record(name, pred, ref, selected)
        divisor = np.where(size > 0, size, np.nan)[:, None]
        record(
            name + "_per_atom",
            pred / divisor,
            ref / divisor,
            selected & (size > 0),
        )

    selected = observed_frames(test_data, "energy")
    if selected.any() or detail is not None:
        # Full validation can restrict the energy sum to a subset of
        # atoms. Dataset tests and frame virials use all real atoms.
        extensive(
            "energy",
            prediction["energy"].reshape(nframes, 1),
            test_data["energy"].reshape(nframes, 1),
            selected,
            counts if energy_counts is None else energy_counts,
        )

    selected = observed_frames(test_data, "force")
    if selected.any() or (detail is not None and "force" in prediction):
        pred = prediction["force"].reshape(*shape, 3)
        ref = test_data["force"].reshape(*shape, 3)
        record("force", pred, ref, selected, sites=real)
        if "force_weighted" in metric_keys and "atom_pref" in test_data:
            record(
                "force_weighted",
                pred,
                ref,
                observed_frames(test_data, "force", "atom_pref"),
                sites=real,
                weight=test_data["atom_pref"].reshape(*shape, 3),
            )

    selected = observed_frames(test_data, "force_mag")
    if "force_magnetic" in metric_keys and (selected.any() or detail is not None):
        if (
            prediction.get("force_mag") is None
            or prediction.get("mask_mag") is None
            or test_data.get("force_mag") is None
        ):
            raise RuntimeError(
                "Spin magnetic force metrics require magnetic force arrays and mask."
            )
        magnetic = prediction["mask_mag"].reshape(shape).astype(bool, copy=False)
        record(
            "force_magnetic",
            prediction["force_mag"].reshape(*shape, 3),
            test_data["force_mag"].reshape(*shape, 3),
            selected,
            sites=real,
            magnetic=magnetic,
        )

    selected = observed_frames(test_data, "virial") & has_pbc
    if selected.any() or (detail is not None and "virial" in prediction):
        pred = np.asarray(prediction["virial"], dtype=np.float64).reshape(-1, 3, 3)
        ref = np.asarray(test_data["virial"], dtype=np.float64).reshape(-1, 3, 3)
        if symm_virial:
            pred, ref = symmetric_part(pred), symmetric_part(ref)
        pred, ref = pred.reshape(nframes, 9), ref.reshape(nframes, 9)
        extensive("virial", pred, ref, selected, counts)
        if has_pbc and "box" in test_data:
            cell = np.asarray(test_data["box"], dtype=np.float64).reshape(-1, 3, 3)
            volume = np.abs(np.linalg.det(cell))
            # Undefined stress retains its position in the detail output.
            volume = np.where(volume > 0, volume, np.nan)
            record(
                "stress",
                stress_from_virial(pred, volume),
                stress_from_virial(ref, volume),
                selected & np.isfinite(volume),
            )

    if "atom_energy" in metric_keys and "atom_energy" in prediction:
        selected = (
            observed_frames(test_data, "atom_ener")
            if "find_atom_ener" in test_data
            else observed_frames(test_data)
        )
        record(
            "atom_energy",
            prediction["atom_energy"].reshape(shape),
            test_data["atom_ener"].reshape(shape),
            selected,
            sites=contributing_sites(prediction, real),
        )

    selected = observed_frames(test_data, "hessian")
    if "hessian" in metric_keys and selected.any() and "hessian" in prediction:
        # The same real-site mask applies to both Cartesian axes.
        pairs = None
        if not real.all():
            dof = np.repeat(real, 3, axis=1)
            pairs = (dof[:, :, None] & dof[:, None, :]).reshape(nframes, -1)
        record(
            "hessian",
            prediction["hessian"].reshape(nframes, -1),
            test_data["hessian"].reshape(nframes, -1),
            selected,
            sites=pairs,
        )

    return errors
