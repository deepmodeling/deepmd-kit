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

from deepmd.evaluation.reduction import (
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
    volume = np.abs(np.linalg.det(np.asarray(box).reshape(-1, 3, 3)))
    return -1.0 / np.where(volume > 0, volume, np.nan)[:, None]


def real_atom_mask(atype: np.ndarray, nframes: int, natoms: int) -> np.ndarray:
    """Select non-padding atoms, broadcasting fixed types across frames."""
    rows = 1 if atype.size == natoms else nframes
    return np.broadcast_to(atype.reshape(rows, natoms) >= 0, (nframes, natoms))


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
    natoms: int,
    has_pbc: bool,
    *,
    metric_keys: Mapping[str, tuple[str, str]],
    symm_virial: bool = False,
    detail: Callable[[str, np.ndarray, np.ndarray], None] | None = None,
    energy_mask: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Compare named energy outputs for validation and dataset testing.

    Each quantity contributes an absolute sum, a squared sum and its own
    denominator. The optional detail writer receives the same projections,
    normalizations and units, in input order. Missing references are NaN,
    so an unlabeled prediction remains distinguishable from a zero label.
    """
    nframes = len(next(iter(prediction.values())))
    shape = (nframes, natoms)
    real = (
        real_atom_mask(test_data["type"], nframes, natoms)
        if "type" in test_data
        else np.ones(shape, dtype=bool)
    )
    counts = real.sum(axis=1)
    errors: dict[str, tuple[float, float]] = {}

    def frames(*keys: str) -> np.ndarray:
        return np.broadcast_to(label_frames(test_data, *keys), (nframes,))

    def record(
        name: str,
        pred: np.ndarray,
        ref: np.ndarray,
        selected: np.ndarray,
        *,
        sites: np.ndarray | None = None,
        weight: np.ndarray | None = None,
    ) -> None:
        """Select valid frames and sites before subtracting any placeholders."""
        if name not in metric_keys:
            return
        if detail is not None and weight is None:
            if not selected.all():
                valid = selected.reshape((nframes,) + (1,) * (ref.ndim - 1))
                ref = np.where(valid, ref, np.nan)
            detail(name, ref, pred)
        rows = selected if sites is None else (sites & selected[:, None])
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

    selected = frames("energy")
    if selected.any() or detail is not None:
        # Weighted energies use the sites included by the head. The virial
        # remains extensive over the entire physical system.
        energy_counts = counts
        if energy_mask is not None:
            included = energy_mask.reshape(shape).astype(bool, copy=False)
            energy_counts = (real & included).sum(axis=1)
        extensive(
            "energy",
            prediction["energy"].reshape(nframes, 1),
            test_data["energy"].reshape(nframes, 1),
            selected,
            energy_counts,
        )

    selected = frames("force")
    if selected.any() or detail is not None:
        pred = prediction["force"].reshape(*shape, 3)
        ref = test_data["force"].reshape(*shape, 3)
        record("force", pred, ref, selected, sites=real)
        if "force_weighted" in metric_keys and "atom_pref" in test_data:
            record(
                "force_weighted",
                pred,
                ref,
                frames("force", "atom_pref"),
                sites=real,
                weight=test_data["atom_pref"].reshape(*shape, 3),
            )

    selected = frames("force_mag")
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
            sites=real & magnetic,
        )

    selected = frames("virial") & has_pbc
    if selected.any() or detail is not None:
        pred = prediction["virial"].reshape(nframes, 9)
        ref = test_data["virial"].reshape(nframes, 9)
        if symm_virial:
            pred, ref = symmetrize_virial(pred), symmetrize_virial(ref)
        extensive("virial", pred, ref, selected, counts)
        if has_pbc and "box" in test_data:
            scale = stress_scale(test_data["box"])
            record(
                "stress", pred * scale, ref * scale, selected & np.isfinite(scale[:, 0])
            )

    if "atom_energy" in metric_keys and "atom_energy" in prediction:
        selected = frames("atom_ener") if "find_atom_ener" in test_data else frames()
        record(
            "atom_energy",
            prediction["atom_energy"].reshape(shape),
            test_data["atom_ener"].reshape(shape),
            selected,
            sites=real,
        )

    selected = frames("hessian")
    if "hessian" in metric_keys and selected.any() and "hessian" in prediction:
        # The same real-site mask applies to both Cartesian axes.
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
        Loss prefactor keys that must both be active for the family to be
        trainable.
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
class FullValidationMetricProfile:
    """Metric family definition for one full validation model class.

    Bundles every aspect that differs between energy-type and spin-energy full
    validation so the validator stays data-driven instead of branching on the
    model class. Every selectable metric, display unit and loss prefactor pair
    derives from ``families``, so each quantity is declared exactly once.

    Attributes
    ----------
    name : str
        Profile identifier, either ``"energy"`` or ``"spin"``.
    families : tuple[MetricFamily, ...]
        Reported quantities in table order. Where several families share a
        loss prefactor pair, the first one is the default presentation.
    needs_spin : bool
        Whether the profile requires spin input and magnetic-force outputs.
    log_header_note : str
        One-line legend describing the metric columns.
    """

    name: str
    families: tuple[MetricFamily, ...]
    needs_spin: bool
    log_header_note: str

    def compute_system_metrics(
        self,
        prediction: dict[str, np.ndarray],
        test_data: dict[str, np.ndarray],
        natoms: int,
        has_pbc: bool,
        *,
        symm_virial: bool = False,
    ) -> dict[str, tuple[float, float]]:
        """Return the validation sums for a batch with its observed counts."""
        metric_keys = {
            family.observable: (family.mae_key, family.rmse_key)
            for family in self.families
        }
        return compute_energy_type_metrics(
            prediction,
            test_data,
            natoms,
            has_pbc,
            metric_keys=metric_keys,
            symm_virial=symm_virial,
            energy_mask=prediction.get("mask"),
        )

    @property
    def metric_key_map(self) -> dict[str, str]:
        """Map a normalized metric token to its internal metric key."""
        return {
            f"{family.token}:{kind}": key
            for family in self.families
            for kind, key in family.metrics()
        }

    @property
    def metric_family_by_key(self) -> dict[str, str]:
        """Map an internal metric key back to its family identifier."""
        return {
            key: family.token for family in self.families for _, key in family.metrics()
        }

    @property
    def unit_by_family(self) -> dict[str, tuple[str, float]]:
        """Map a family identifier to its ``(display_unit, scale)``."""
        return {family.token: family.unit for family in self.families}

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
    ) -> tuple[tuple[str, str], ...]:
        """Return the ``val.log`` table layout for a selected metric.

        The table carries one column pair per trained quantity. Where several
        families present the same quantity, the selected family wins and the
        first declared family is the fallback, so no quantity is reported
        twice and the selected metric is always available to the
        best-checkpoint selector.

        Parameters
        ----------
        metric : str
            Normalized ``validation_metric`` token, such as ``"v:rmse"``.

        Returns
        -------
        tuple[tuple[str, str], ...]
            Ordered ``(header_label, metric_key)`` pairs.
        """
        selected = metric.split(":")[0]
        shown: dict[tuple[str, str], MetricFamily] = {}
        for family in self.families:
            if family.prefactors not in shown or family.token == selected:
                shown[family.prefactors] = family
        return tuple(
            (
                f"{metric_family_label(family.token, symm_virial=symm_virial)}_{kind.upper()}",
                key,
            )
            for family in shown.values()
            for kind, key in family.metrics()
        )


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
#: Legend fragment shared by every profile that reports the second-rank term.
_SECOND_RANK_NOTE = (
    "the second-rank column is S, stress as the negated virial divided by the "
    "cell volume, or V, virial normalized by natoms, following "
    "`validation_metric`.\n"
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
    log_header_note=(
        "# E and per-atom V use real atom counts. F uses component-wise force errors, and "
        + _SECOND_RANK_NOTE
    ),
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
    log_header_note=(
        "# E and per-atom V use real atom counts. FR uses component-wise real-atom force "
        "errors, FM uses magnetic-atom force errors, and " + _SECOND_RANK_NOTE
    ),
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


def resolve_full_validation_start_step(
    full_val_start: float, num_steps: int
) -> int | None:
    """Resolve the first step at which full validation becomes active."""
    start_value = float(full_val_start)
    if start_value == 1.0:
        return None
    if 0.0 <= start_value < 1.0:
        return int(num_steps * start_value)
    return int(start_value)
