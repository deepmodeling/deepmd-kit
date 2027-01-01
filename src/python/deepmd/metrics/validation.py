# SPDX-License-Identifier: LGPL-3.0-or-later
"""Metric selection, ranking and display units for full validation."""

from __future__ import (
    annotations,
)

import hashlib
import json
import math
import sys
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
)

from deepmd.metrics.errors import (
    compute_energy_type_metrics,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    import numpy as np

    from deepmd.metrics.reduction import (
        MetricTotal,
    )


VAL_LOG_SIGNIFICANT_DIGITS = 5
VAL_LOG_HEADER_PREFIX = "# "
VAL_LOG_DATA_PREFIX = "  "


def format_metric_number_for_log(metric_value: float) -> str:
    """Format one metric value for `val.log` and best-save messages."""
    if math.isnan(metric_value):
        return "nan"
    if math.isinf(metric_value):
        return "inf" if metric_value > 0 else "-inf"
    if metric_value == 0.0:
        return "0"
    abs_value = abs(metric_value)
    if abs_value < sys.float_info.min:
        return "0"
    decimals = VAL_LOG_SIGNIFICANT_DIGITS - math.floor(math.log10(abs_value)) - 1
    if decimals > 16:
        return f"{metric_value:.{VAL_LOG_SIGNIFICANT_DIGITS - 1}e}"
    rounded_value = round(metric_value, decimals)
    if rounded_value == 0.0:
        rounded_value = 0.0
    if decimals > 0:
        return f"{rounded_value:.{decimals}f}"
    return f"{rounded_value:.0f}"


def metric_family_label(family: str, *, symm_virial: bool = False) -> str:
    """Return the display label of an energy-type metric family."""
    label = family.upper()
    return f"SYMM_{label}" if symm_virial and family in {"v", "s"} else label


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
class ValidationReport:
    """Resolved ranking metric, comparability key and log layout for full validation."""

    metric_name: str
    metric_key: str
    selected: ValidationColumn
    columns: tuple[ValidationColumn, ...]
    header_note: str
    symm_virial: bool = False

    column_width: ClassVar[int] = 10
    column_gap: ClassVar[str] = " "

    def _layout(self) -> tuple[tuple[ValidationColumn, str, int], ...]:
        entries = []
        for column in self.columns:
            label = f"{column.label}_{column.kind}({column.unit})"
            entries.append((column, label, max(len(label), self.column_width)))
        return tuple(entries)

    def ranking_id(
        self,
        sources: tuple[str, ...] = (),
        *,
        snapshot: str | None = None,
        energy_coefficients: bool = False,
        included_types: set[int] | None = None,
        amp_infer: bool = False,
        matmul_precision: str = "highest",
    ) -> str:
        """Identify comparable scores without storing local dataset paths.

        The selected systems and their multiplicities define a full pass.
        Reader batch sizes, sampling weights and display intervals do not.
        """
        identity: dict[str, Any] = {
            "sources": sorted(str(Path(name).resolve()) for name in sources),
            "snapshot": snapshot,
            "metric": self.metric_name,
            "quantity": self.metric_key,
            "unit": (self.selected.unit, self.selected.scale),
            "symm_virial": self.symm_virial,
            "amp_infer": amp_infer,
            "matmul_precision": matmul_precision,
            "energy_coefficients": energy_coefficients,
            "included_types": sorted(included_types)
            if included_types is not None
            else None,
        }
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()

    def format_header(self, step_width: int) -> str:
        """Format the column header and legend lines for ``val.log``."""
        header = VAL_LOG_HEADER_PREFIX + f"{'step':^{step_width}s}"
        for _, label, width in self._layout():
            header += self.column_gap + f"{label:^{width}s}"
        return header + "\n" + self.header_note

    def format_row(
        self,
        step: int,
        metrics: Mapping[str, float],
        *,
        step_width: int,
    ) -> str:
        """Format one validation pass in table column order."""
        line = VAL_LOG_DATA_PREFIX + f"{step:^{step_width}d}"
        for column, _, width in self._layout():
            value = metrics.get(column.key, float("nan")) * column.scale
            text = format_metric_number_for_log(value)
            line += self.column_gap + f"{text:^{width}s}"
        return line + "\n"

    def format_score(self, value: float) -> str:
        """Format the selected ranking metric in its display unit."""
        scaled = value * self.selected.scale
        return (
            f"{self.selected.label}:{self.selected.kind} = "
            f"{format_metric_number_for_log(scaled)} {self.selected.unit}"
        )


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
    ) -> dict[str, MetricTotal]:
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

    def report(self, metric: str, *, symm_virial: bool = False) -> ValidationReport:
        """Resolve one ranking metric and its table layout from this profile."""
        token = self.resolve_metric(metric)
        key = self.metric_key_map[token]
        columns = self.columns(token, symm_virial=symm_virial)
        selected = next(column for column in columns if column.key == key)
        return ValidationReport(
            metric_name=token,
            metric_key=key,
            selected=selected,
            columns=columns,
            header_note=self.log_header_note(columns),
            symm_virial=symm_virial,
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


def normalize_full_validation_metric(metric: str) -> str:
    """Normalize the full validation metric string."""
    return metric.strip().lower()
