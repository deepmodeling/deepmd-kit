# SPDX-License-Identifier: LGPL-3.0-or-later
"""Column selection and display units for full validation."""

import math
import sys
from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
)
from typing import (
    ClassVar,
)

from deepmd.config.arguments.validation import (
    FullValidationMetricProfile,
    MetricFamily,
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


def _columns(
    profile: FullValidationMetricProfile, metric: str, *, symm_virial: bool = False
) -> tuple[ValidationColumn, ...]:
    """Return the ordered columns for a normalized validation metric."""
    selected = metric.split(":")[0]
    shown: dict[tuple[str, str], MetricFamily] = {}
    for family in profile.families:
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


def validation_report(
    profile: FullValidationMetricProfile, metric: str, *, symm_virial: bool = False
) -> ValidationReport:
    """Resolve one ranking metric and its table layout from this profile."""
    token = profile.resolve_metric(metric)
    key = profile.metric_key_map[token]
    columns = _columns(profile, token, symm_virial=symm_virial)
    selected = next(column for column in columns if column.key == key)
    labels = dict.fromkeys(column.label for column in columns)
    return ValidationReport(
        metric_name=token,
        metric_key=key,
        selected=selected,
        columns=columns,
        header_note="# " + " ".join(_LEGEND[label] for label in labels) + "\n",
        symm_virial=symm_virial,
    )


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
