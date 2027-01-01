# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import (
    annotations,
)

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
    has_labels,
    label_frames,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )


@dataclass(frozen=True)
class ErrorStat:
    """Absolute and squared error sums with their common denominator."""

    absolute: float
    squared: float
    weight: float

    @property
    def mae(self) -> float:
        return self.absolute / self.weight if self.weight else float("nan")

    @property
    def rmse(self) -> float:
        return (self.squared / self.weight) ** 0.5 if self.weight else float("nan")

    def totals(self, mae_key: str, rmse_key: str) -> dict[str, MetricTotal]:
        """Return additive contributions for streaming and distributed reduction."""
        return {
            mae_key: MetricTotal(self.absolute, self.weight, "mean"),
            rmse_key: MetricTotal(self.squared, self.weight, "rms"),
        }


def compute_error_stat(
    prediction: np.ndarray,
    reference: np.ndarray,
    weight: np.ndarray | None = None,
) -> ErrorStat:
    """Sum absolute and squared errors over aligned components.

    The denominator is the count of components or their total weight.
    Zero-weight components have no observations, including when a storage
    placeholder is nonfinite.
    """
    if weight is None:
        diff = np.subtract(prediction, reference, dtype=np.float64)
        return ErrorStat(
            float(np.abs(diff).sum()), float((diff * diff).sum()), diff.size
        )
    if not np.all(np.isfinite(weight)) or np.any(weight < 0):
        raise ValueError("Evaluation weights must be finite and nonnegative.")
    observed = weight != 0
    if not observed.all():
        prediction, reference = prediction[observed], reference[observed]
        weight = weight[observed]
    diff = np.subtract(prediction, reference, dtype=np.float64)
    return ErrorStat(
        float((np.abs(diff) * weight).sum()),
        float((diff * diff * weight).sum()),
        float(weight.sum(dtype=np.float64)),
    )


def stress_scale(box: np.ndarray) -> np.ndarray:
    """Convert virial in eV to tensile-positive stress in eV/Angstrom^3.

    A singular cell has undefined stress. It retains a NaN row in the
    detail file and contributes no components to the reported errors.
    """
    volume = np.abs(np.linalg.det(np.asarray(box, dtype=np.float64).reshape(-1, 3, 3)))
    return -1.0 / np.where(volume > 0, volume, np.nan)[:, None]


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
        pred = np.asarray(prediction["virial"], dtype=np.float64).reshape(nframes, 9)
        ref = np.asarray(test_data["virial"], dtype=np.float64).reshape(nframes, 9)
        if symm_virial:
            pred, ref = symmetrize_virial(pred), symmetrize_virial(ref)
        extensive("virial", pred, ref, selected, counts)
        if has_pbc and "box" in test_data:
            scale = stress_scale(test_data["box"])
            record(
                "stress", pred * scale, ref * scale, selected & np.isfinite(scale[:, 0])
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


def symmetrize_virial(value: Any) -> Any:
    """Return the symmetric virial, preserving its shape, dtype and device.

    The input has nine Cartesian components per frame. The projection stays
    differentiable and does not modify the model prediction or its labels.
    """
    xp = array_api_compat.array_namespace(value)
    tensor = xp.reshape(value, (-1, 3, 3))
    return xp.reshape(0.5 * (tensor + xp.matrix_transpose(tensor)), value.shape)
