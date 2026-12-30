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
    label_frames,
)

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
    )


def metric_family_label(family: str, *, symm_virial: bool = False) -> str:
    """Return the display label of an energy-type metric family."""
    label = family.upper()
    return f"SYMM_{label}" if symm_virial and family in {"v", "s"} else label


def mae(diff: np.ndarray) -> float:
    """Calculate mean absolute error."""
    return float(np.mean(np.abs(diff)))


def rmse(diff: np.ndarray) -> float:
    """Calculate root mean square error."""
    return float(np.sqrt(np.mean(diff * diff)))


@dataclass(frozen=True)
class ErrorStat:
    """One weighted MAE/RMSE pair."""

    mae: float
    rmse: float
    weight: float

    def as_weighted_average_errors(
        self,
        mae_key: str,
        rmse_key: str,
    ) -> dict[str, tuple[float, float]]:
        """Convert one metric pair into `weighted_average` inputs."""
        return {
            mae_key: (self.mae, self.weight),
            rmse_key: (self.rmse, self.weight),
        }


@dataclass(frozen=True)
class EnergyTypeEvalMetrics:
    """Shared energy-type metrics for one evaluation batch or system."""

    energy: ErrorStat | None = None
    energy_per_atom: ErrorStat | None = None
    force: ErrorStat | None = None
    force_magnetic: ErrorStat | None = None
    force_weighted: ErrorStat | None = None
    atom_energy: ErrorStat | None = None
    hessian: ErrorStat | None = None
    virial: ErrorStat | None = None
    virial_per_atom: ErrorStat | None = None
    stress: ErrorStat | None = None

    def as_weighted_average_errors(
        self,
        metric_keys: dict[str, tuple[str, str]],
    ) -> dict[str, tuple[float, float]]:
        """Project shared metrics into caller-specific error dict keys."""
        errors: dict[str, tuple[float, float]] = {}
        for metric_name, (mae_key, rmse_key) in metric_keys.items():
            metric = getattr(self, metric_name)
            if metric is not None:
                errors.update(metric.as_weighted_average_errors(mae_key, rmse_key))
        return errors


def compute_error_stat(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    scale: float = 1.0,
) -> ErrorStat:
    """Compute one MAE/RMSE pair from aligned prediction and reference arrays."""
    diff = prediction - reference
    return ErrorStat(
        mae=mae(diff) * scale,
        rmse=rmse(diff) * scale,
        weight=float(diff.size),
    )


def compute_weighted_error_stat(
    prediction: np.ndarray,
    reference: np.ndarray,
    weight: np.ndarray,
) -> ErrorStat:
    """Compute weighted MAE/RMSE from aligned prediction and reference arrays."""
    diff = prediction - reference
    weight_sum = float(np.sum(weight))
    if weight_sum <= 0.0:
        return ErrorStat(mae=0.0, rmse=0.0, weight=weight_sum)
    return ErrorStat(
        mae=float(np.sum(np.abs(diff) * weight) / weight_sum),
        rmse=float(np.sqrt(np.sum(diff * diff * weight) / weight_sum)),
        weight=weight_sum,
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
    return np.broadcast_to(np.reshape(atype, [-1, natoms]) >= 0, (nframes, natoms))


def compute_per_atom_error_stat(
    prediction: np.ndarray, reference: np.ndarray, counts: int | np.ndarray
) -> ErrorStat | None:
    """Normalize each frame before reducing over populated frames."""
    if np.ndim(counts) == 0:
        return compute_error_stat(prediction, reference, scale=1.0 / counts)
    counts = np.asarray(counts).reshape(-1)
    valid = counts > 0
    if not np.any(valid):
        return None
    scale = counts[valid, None]
    return compute_error_stat(prediction[valid] / scale, reference[valid] / scale)


def compute_energy_type_metrics(
    prediction: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    natoms: int,
    has_pbc: bool,
    *,
    extra_metrics: Collection[str] = (),
    symm_virial: bool = False,
) -> EnergyTypeEvalMetrics:
    """Evaluate aligned frame and site outputs for validation and ``dp test``.

    Absolute and squared errors use the same independent selection per
    observable. Energy and virial are normalized within each populated
    frame. Atomic vector errors pool selected Cartesian components.

    Beyond energy, force, virial and stress, the caller's metric keys
    select the observables. A shared dataset may contain other labels in
    their original storage layout, without the requested field transforms.
    """
    nframes = len(next(iter(prediction.values())))
    real = (
        real_atom_mask(test_data["type"], nframes, natoms)
        if "type" in test_data
        else np.ones((nframes, natoms), dtype=bool)
    )
    counts = real.sum(axis=1)

    def frames(*keys: str) -> np.ndarray:
        return np.broadcast_to(label_frames(test_data, *keys), (nframes,))

    energy = energy_per_atom = None
    selected = frames("energy")
    if selected.any():
        pred = prediction["energy"].reshape(-1, 1)[selected]
        ref = test_data["energy"].reshape(-1, 1)[selected]
        energy = compute_error_stat(pred, ref)
        # A weighted energy includes only the sites selected by its head.
        # Forces and virials retain their physical atom counts.
        energy_counts = counts
        if "mask" in prediction:
            mask = prediction["mask"].reshape(real.shape).astype(bool, copy=False)
            energy_counts = (real & mask).sum(axis=1)
        energy_per_atom = compute_per_atom_error_stat(
            pred, ref, energy_counts[selected]
        )

    force = _force_error_stat(
        prediction, test_data, "force", real & frames("force")[:, None]
    )
    magnetic = None
    if "force_magnetic" in extra_metrics and (selected := frames("force_mag")).any():
        if (
            prediction.get("force_mag") is None
            or prediction.get("mask_mag") is None
            or test_data.get("force_mag") is None
        ):
            raise RuntimeError(
                "Spin magnetic force metrics require magnetic force arrays and mask."
            )
        sites = prediction["mask_mag"].reshape(real.shape).astype(bool, copy=False)
        magnetic = _force_error_stat(
            prediction, test_data, "force_mag", real & sites & selected[:, None]
        )

    virial = virial_per_atom = stress = None
    selected = frames("virial")
    if has_pbc and selected.any():
        pred = prediction["virial"].reshape(-1, 9)[selected]
        ref = test_data["virial"].reshape(-1, 9)[selected]
        if symm_virial:
            pred = symmetrize_virial(pred)
            ref = symmetrize_virial(ref)
        virial = compute_error_stat(pred, ref)
        virial_per_atom = compute_per_atom_error_stat(pred, ref, counts[selected])
        box = test_data.get("box")
        if box is not None:
            scale = stress_scale(box[selected])
            valid = np.isfinite(scale[:, 0])
            if valid.any():
                stress = compute_error_stat(
                    pred[valid] * scale[valid], ref[valid] * scale[valid]
                )

    force_weighted = None
    if "force_weighted" in extra_metrics and "atom_pref" in test_data:
        sites = real & frames("force", "atom_pref")[:, None]
        force_weighted = _force_error_stat(
            prediction, test_data, "force", sites, weight=test_data["atom_pref"]
        )

    atom_energy = None
    if (
        "atom_energy" in extra_metrics
        and "atom_energy" in prediction
        and "atom_ener" in test_data
    ):
        # Atomic energies are mandatory for an atomic test. Training data
        # can also provide them as an optional label.
        selected = frames("atom_ener") if "find_atom_ener" in test_data else frames()
        sites = real & selected[:, None]
        if sites.any():
            atom_energy = compute_error_stat(
                prediction["atom_energy"].reshape(real.shape)[sites],
                test_data["atom_ener"].reshape(real.shape)[sites],
            )

    hessian = None
    if "hessian" in extra_metrics and "hessian" in prediction:
        # Each Cartesian entry counts once when both sites are real.
        # The Hessian loss instead normalizes its matrix within each frame.
        sites = real & frames("hessian")[:, None]
        if sites.any():
            dof = np.repeat(sites, 3, axis=1)
            pairs = (dof[:, :, None] & dof[:, None, :]).reshape(nframes, -1)
            hessian = compute_error_stat(
                prediction["hessian"].reshape(nframes, -1)[pairs],
                test_data["hessian"].reshape(nframes, -1)[pairs],
            )

    return EnergyTypeEvalMetrics(
        energy=energy,
        energy_per_atom=energy_per_atom,
        force=force,
        force_magnetic=magnetic,
        force_weighted=force_weighted,
        atom_energy=atom_energy,
        hessian=hessian,
        virial=virial,
        virial_per_atom=virial_per_atom,
        stress=stress,
    )


def _force_error_stat(
    prediction: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    key: str,
    sites: np.ndarray,
    weight: np.ndarray | None = None,
) -> ErrorStat | None:
    """Select real labeled vectors before subtraction, excluding NaN padding."""
    if not sites.any():
        return None
    shape = (*sites.shape, 3)
    pred = prediction[key].reshape(shape)
    ref = reference[key].reshape(shape)
    if weight is not None:
        weight = weight.reshape(shape)
    if not sites.all():
        pred, ref = pred[sites], ref[sites]
        if weight is not None:
            weight = weight[sites]
    if weight is None:
        return compute_error_stat(pred, ref)
    error = compute_weighted_error_stat(pred, ref, weight)
    return error if error.weight > 0.0 else None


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
        """Return the validation columns for a batch with its observed counts."""
        metric_keys = {
            family.observable: (family.mae_key, family.rmse_key)
            for family in self.families
        }
        metrics = compute_energy_type_metrics(
            prediction,
            test_data,
            natoms,
            has_pbc,
            extra_metrics=metric_keys,
            symm_virial=symm_virial,
        )
        return metrics.as_weighted_average_errors(metric_keys)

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
