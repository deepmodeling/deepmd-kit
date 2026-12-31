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
    has_labels,
    label_frames,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )


def metric_family_label(family: str, *, symm_virial: bool = False) -> str:
    """Return the display label of an energy-type metric family."""
    label = family.upper()
    return f"SYMM_{label}" if symm_virial and family in {"v", "s"} else label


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

    def totals(self, mae_key: str, rmse_key: str) -> dict[str, tuple[float, float]]:
        """Return additive contributions for streaming and distributed reduction."""
        return {
            mae_key: (self.absolute, self.weight),
            rmse_key: (self.squared, self.weight),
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
) -> dict[str, tuple[float, float]]:
    """Compare named energy outputs for validation and dataset testing.

    Each quantity contributes an absolute sum, a squared sum and its own
    denominator. The detail writer receives the same projected values
    with the frame selection and any magnetic site mask, in input order.
    """
    real = test_data["type"] >= 0
    shape = real.shape
    nframes, natoms = shape
    counts = real.sum(axis=1)
    errors: dict[str, tuple[float, float]] = {}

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


@dataclass(frozen=True)
class MetricFamily:
    """One quantity a full validation profile reports, as MAE and RMSE.

    Families sharing a loss prefactor pair are alternative presentations of the
    same trained quantity, such as the second-rank response reported either as
    stress or as per-atom virial. The log table shows exactly one of them.

    Attributes
    ----------
    observable : str
        Field of the shared energy evaluation result.
    token : str
        Family identifier used in ``validation_metric``, such as ``"e"``.
    mae_key : str
        Internal metric key carrying the mean absolute error.
    rmse_key : str
        Internal metric key carrying the root mean square error.
    unit : tuple[str, float]
        Display unit and the factor converting an internal value into it.
    prefactors : tuple[str, str]
        Both weights must be nonzero to select this family for checkpoint ranking.
    """

    observable: str
    token: str
    mae_key: str
    rmse_key: str
    unit: tuple[str, float]
    prefactors: tuple[str, str]

    def metrics(self) -> tuple[tuple[str, str], ...]:
        """Return the ``(kind, metric_key)`` pairs this family contributes."""
        return (("mae", self.mae_key), ("rmse", self.rmse_key))


@dataclass(frozen=True)
class ValidationColumn:
    """One validation metric and the conversion to its display unit."""

    key: str
    label: str
    kind: str
    unit: str
    scale: float


@dataclass(frozen=True)
class FullValidationMetricProfile:
    """Quantities reported for energy or spin-energy validation.

    Families appear in table order. When several families share the same
    loss prefactors, the selected metric determines which one is shown.
    Otherwise the first family is displayed.
    """

    name: str
    families: tuple[MetricFamily, ...]
    needs_spin: bool

    def compute_system_metrics(
        self,
        prediction: dict[str, np.ndarray],
        test_data: dict[str, np.ndarray],
        has_pbc: bool,
        *,
        symm_virial: bool = False,
        energy_counts: np.ndarray | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Return the validation sums for a batch with its observed counts."""
        metric_keys = {
            family.observable: (family.mae_key, family.rmse_key)
            for family in self.families
        }
        return compute_energy_type_metrics(
            prediction,
            test_data,
            has_pbc,
            metric_keys=metric_keys,
            symm_virial=symm_virial,
            energy_counts=energy_counts,
        )

    @property
    def metric_key_map(self) -> dict[str, str]:
        """Map a normalized metric token to its internal metric key."""
        return {
            f"{family.token}:{kind}": key
            for family in self.families
            for kind, key in family.metrics()
        }

    def resolve_metric(self, metric: str) -> str:
        """Validate a ranking metric and return its normalized token."""
        token = normalize_full_validation_metric(metric)
        available = self.metric_key_map
        if token not in available:
            choices = ", ".join(item.upper() for item in available)
            raise ValueError(
                "validating.validation_metric must be one of "
                f"{choices} for {self.name} training, got {metric!r}."
            )
        return token

    @property
    def prefactor_by_metric(self) -> dict[str, tuple[str, str]]:
        """Map a normalized metric token to its loss prefactor keys."""
        return {
            f"{family.token}:{kind}": family.prefactors
            for family in self.families
            for kind, _ in family.metrics()
        }

    def columns(
        self, metric: str, *, symm_virial: bool = False
    ) -> tuple[ValidationColumn, ...]:
        """Return the ordered columns for a normalized validation metric."""
        selected = metric.split(":")[0]
        shown: dict[tuple[str, str], MetricFamily] = {}
        for family in self.families:
            if family.prefactors not in shown or family.token == selected:
                shown[family.prefactors] = family
        return tuple(
            ValidationColumn(
                key=key,
                label=metric_family_label(family.token, symm_virial=symm_virial),
                kind=kind.upper(),
                unit=family.unit[0],
                scale=family.unit[1],
            )
            for family in shown.values()
            for kind, key in family.metrics()
        )

    @staticmethod
    def log_header_note(columns: tuple[ValidationColumn, ...]) -> str:
        """Explain each quantity in the table once, in column order."""
        labels = dict.fromkeys(column.label for column in columns)
        return "# " + " ".join(_LEGEND[label] for label in labels) + "\n"


_LEGEND = {
    "E": "E is the energy per included atom.",
    "F": "F uses force components on real atoms.",
    "FR": "FR uses real-space force components on real atoms.",
    "FM": "FM uses magnetic force components on magnetic atoms.",
    "S": "S is the negative virial divided by cell volume.",
    "V": "V is the virial per real atom.",
    "SYMM_S": "SYMM_S is the negative symmetric part of the virial divided by cell volume.",
    "SYMM_V": "SYMM_V is the symmetric part of the virial per real atom.",
}

#: Per-atom energy, reported by every profile.
_ENERGY_FAMILY = MetricFamily(
    observable="energy_per_atom",
    token="e",
    mae_key="mae_e_per_atom",
    rmse_key="rmse_e_per_atom",
    unit=("meV/atom", 1000.0),
    prefactors=("start_pref_e", "limit_pref_e"),
)
#: The second-rank response as stress, the default presentation. Declared
#: ahead of the per-atom virial so the table shows stress unless
#: ``validation_metric`` selects the virial instead.
_STRESS_FAMILY = MetricFamily(
    observable="stress",
    token="s",
    mae_key="mae_s",
    rmse_key="rmse_s",
    unit=("meV/Å³", 1000.0),
    prefactors=("start_pref_v", "limit_pref_v"),
)
#: The second-rank response as virial normalized by the atom count.
_VIRIAL_FAMILY = MetricFamily(
    observable="virial_per_atom",
    token="v",
    mae_key="mae_v_per_atom",
    rmse_key="rmse_v_per_atom",
    unit=("meV/atom", 1000.0),
    prefactors=("start_pref_v", "limit_pref_v"),
)

ENERGY_FULL_VALIDATION_PROFILE = FullValidationMetricProfile(
    name="energy",
    families=(
        _ENERGY_FAMILY,
        MetricFamily(
            observable="force",
            token="f",
            mae_key="mae_f",
            rmse_key="rmse_f",
            unit=("meV/Å", 1000.0),
            prefactors=("start_pref_f", "limit_pref_f"),
        ),
        _STRESS_FAMILY,
        _VIRIAL_FAMILY,
    ),
    needs_spin=False,
)

SPIN_FULL_VALIDATION_PROFILE = FullValidationMetricProfile(
    name="spin",
    families=(
        _ENERGY_FAMILY,
        MetricFamily(
            observable="force",
            token="fr",
            mae_key="mae_fr",
            rmse_key="rmse_fr",
            unit=("meV/Å", 1000.0),
            prefactors=("start_pref_fr", "limit_pref_fr"),
        ),
        MetricFamily(
            observable="force_magnetic",
            token="fm",
            mae_key="mae_fm",
            rmse_key="rmse_fm",
            unit=("meV/μB", 1000.0),
            prefactors=("start_pref_fm", "limit_pref_fm"),
        ),
        _STRESS_FAMILY,
        _VIRIAL_FAMILY,
    ),
    needs_spin=True,
)

FULL_VALIDATION_PROFILES: dict[str, FullValidationMetricProfile] = {
    ENERGY_FULL_VALIDATION_PROFILE.name: ENERGY_FULL_VALIDATION_PROFILE,
    SPIN_FULL_VALIDATION_PROFILE.name: SPIN_FULL_VALIDATION_PROFILE,
}


def symmetrize_virial(value: Any) -> Any:
    """Return the symmetric virial, preserving its shape, dtype and device.

    The input has nine Cartesian components per frame. The projection stays
    differentiable and does not modify the model prediction or its labels.
    """
    xp = array_api_compat.array_namespace(value)
    tensor = xp.reshape(value, (-1, 3, 3))
    return xp.reshape(0.5 * (tensor + xp.matrix_transpose(tensor)), value.shape)


def normalize_full_validation_metric(metric: str) -> str:
    """Normalize the full validation metric string."""
    return metric.strip().lower()
