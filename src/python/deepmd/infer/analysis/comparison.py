# SPDX-License-Identifier: LGPL-3.0-or-later
"""Comparison conventions for independently evaluated atomistic observables."""

from __future__ import (
    annotations,
)

import logging
from collections import (
    Counter,
)
from dataclasses import (
    dataclass,
    replace,
)
from operator import (
    itemgetter,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.quantities import (
    ModelOutputs,
    ObservedValues,
    component_size,
)
from deepmd.atomistic.virial import (
    stress_from_virial,
    symmetric_part,
)
from deepmd.metrics.errors import (
    output_errors,
)
from deepmd.metrics.reduction import (
    WeightedMetrics,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

    from deepmd.atomistic.quantities import (
        QuantitySpec,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.infer.analysis.details import (
        Details,
    )
    from deepmd.infer.analysis.predictions import (
        PredictionBatch,
    )
    from deepmd.infer.analysis.references import (
        References,
    )
    from deepmd.infer.prediction.session import (
        Session,
    )

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EvaluationMetric:
    """One error and its effective component count or weight."""

    value: float
    weight: float
    unit: str | tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class SourceEvaluation:
    """Measurements for one occurrence in the ordered source list."""

    occurrence: int
    source: str
    frames: int
    forward_calls: int
    outputs: tuple[str, ...]
    compared: tuple[str, ...]
    reference_columns: dict[str, str]
    detail_files: tuple[str, ...]
    metrics: dict[str, EvaluationMetric]


@dataclass(frozen=True, slots=True)
class DatasetEvaluation:
    """Task identities, observed source metrics and their pooled comparison."""

    model: str | None
    task: str | None
    data_task: str | None
    output_kind: str
    readout: str | tuple[str, ...]
    metrics: dict[str, EvaluationMetric]
    sources: tuple[SourceEvaluation, ...]


@dataclass(frozen=True, slots=True)
class Measure:
    """Metric and file names independent of user-supplied column names."""

    token: str
    label: str
    suffix: str
    field: str
    pooled: bool = True
    quantity: str | None = None


_ENERGY = {
    "energy": Measure("e", "Energy {}", "e", "e"),
    "force": Measure("f", "Force {}", "f", "f"),
    "force_mag": Measure("fm", "Magnetic force {}", "fm", "fm"),
    "virial": Measure("v", "Virial {}", "v", "v"),
    "atom_energy": Measure("ae", "Atomic energy {}", "ae", "ae", False),
    "hessian": Measure("h", "Hessian {}", "h", "h"),
}
_REAL_FORCE = Measure("fr", "Real-space force {}", "fr", "f")
_WEIGHTED = Measure("fw", "Weighted force {}", "fw", "f")
_STRESS = Measure("s", "Stress {}", "s", "s")
_TENSOR_KINDS = ("dipole", "polar")


def test_outputs(
    session: Session, *, atomic: bool, symm_virial: bool
) -> tuple[str, ...]:
    """Determine comparison candidates from the fitted quantity and its axes."""
    kind = session.output_kind
    columns = session.reference_columns
    if symm_virial and (kind != "ener" or "virial" not in columns):
        raise ValueError("--symm-virial requires a model with virial output.")
    if kind == "ener":
        if atomic and "atom_energy" not in columns:
            raise ValueError("--atomic requires an atomic energy output.")
        names = tuple(
            k for k in _ENERGY if k in columns and (atomic or k != "atom_energy")
        )
    elif kind in _TENSOR_KINDS:
        names = tuple(
            k
            for k in columns
            if (session.output_specs[k].row_axis is not None) == atomic
        )
    elif kind in ("property", "dos"):
        if atomic and not any(
            session.output_specs[k].row_axis is not None for k in columns
        ):
            raise ValueError(f"--atomic requires an atomic {kind} output.")
        names = tuple(
            k for k in columns if atomic or session.output_specs[k].row_axis is None
        )
    else:
        names = tuple(columns)
    if not names:
        raise ValueError(f"No comparable outputs for task {session.task!r} ({kind}).")
    return names


def _measure(kind: str, name: str, spec: QuantitySpec, spin: bool) -> Measure:
    if kind == "ener":
        return _REAL_FORCE if name == "force" and spin else _ENERGY[name]
    if kind in _TENSOR_KINDS:
        label = "Dipole" if kind == "dipole" else "Polarizability"
        return Measure("", f"{label} {{}}", kind, kind)
    if kind in ("property", "dos"):
        atomic = spec.row_axis is not None
        token = "a" + kind if atomic else kind
        label = ("Atomic " if atomic else "") + kind.upper()
        return Measure(token, f"{label} {{}}", token, token, not atomic)
    token = kind if kind.isidentifier() and kind.isascii() else "quantity"
    return Measure(token, f"{token.capitalize()} {{}}", token, token)


def _counts(mask: np.ndarray, offsets: np.ndarray | None) -> np.ndarray:
    if offsets is None:
        return mask.sum(axis=1)
    return np.diff(np.r_[0, np.cumsum(mask)][offsets])


def _project(
    result: ModelOutputs,
    name: str,
    reference: ObservedValues | None,
    transform: Callable[[np.ndarray], np.ndarray],
    *,
    spec: QuantitySpec | None = None,
) -> tuple[ModelOutputs, ObservedValues | None]:
    """Apply one projection to both arrays, retaining independent presence flags."""
    transformed = ModelOutputs(
        {name: transform(result[name])},
        {name: result.specs[name] if spec is None else spec},
        {name: result.valid(name)},
        slot_offsets=result.slot_offsets,
        point_offsets=result.point_offsets,
    )
    if reference is not None:
        reference = replace(reference, values=transform(reference.values))
    return transformed, reference


def _measurement_columns(
    result: ModelOutputs, name: str, reference: ObservedValues
) -> Iterator[tuple[str, ModelOutputs, ObservedValues]]:
    """Separate channels with individually declared units before reduction."""
    spec = result.specs[name]
    if not isinstance(spec.unit, tuple):
        yield "", result, reference
        return
    # Channel units describe the last component axis, excluding atom and
    # point rows. Keep the row axis intact in both the values and masks.
    axis = len(spec.axes) - 1
    if axis == spec.row_axis:
        axis -= 1
    if axis < 0:
        raise ValueError(f"Missing channel axis for units of {name!r}")
    channels = spec.axes[axis]
    size = component_size(channels)
    labels = channels if isinstance(channels, tuple) else range(size)
    if size != len(spec.unit) or len(set(labels)) != size:
        raise ValueError(f"Expected one distinct channel per unit of {name!r}")
    position = axis + int(result.row_offsets(name) is None)
    axes = spec.axes[:axis] + spec.axes[axis + 1 :]
    for i, (label, unit) in enumerate(zip(labels, spec.unit, strict=True)):
        column = (slice(None),) * position + (i,)
        values, target = _project(
            result,
            name,
            reference,
            itemgetter(column),
            spec=replace(spec, axes=axes, unit=unit),
        )
        yield f"[{label}]", values, target


class Report:
    """Accumulate per-source and global errors without averaging chunk means."""

    def __init__(
        self,
        session: Session,
        data_task: str | None,
        symmetric: bool,
        references: References,
    ) -> None:
        self.session = session
        self.references = references
        self.data_task = data_task
        self.symmetric = symmetric
        self.sources = []
        self.source = WeightedMetrics()
        self.pooled = WeightedMetrics()
        self.frames = 0
        self.forward_calls = 0
        self.outputs: set[str] = set()
        self.compared: set[str] = set()
        self.labels = {}
        self.kind = session.output_kind
        self.spin = "spin" in session.input_specs
        self.fields = {
            name: _measure(self.kind, name, session.output_specs[name], self.spin)
            for name in session.reference_columns
        }
        # Allocate names against the full declaration before selecting any
        # labeled frames. Local and global tensor tests are mutually exclusive.
        groups = {
            name: (
                field.token,
                self.kind in _TENSOR_KINDS
                and session.output_specs[name].row_axis is not None,
            )
            for name, field in self.fields.items()
        }
        counts = Counter(groups.values())
        for index, (name, field) in enumerate(self.fields.items(), 1):
            if counts[groups[name]] > 1:
                self.fields[name] = replace(
                    field, quantity=name, suffix=f"{field.suffix}_{index}"
                )

    def _record(
        self,
        measure: Measure,
        result: ModelOutputs,
        name: str,
        reference: ObservedValues | None,
        eligible: bool | np.ndarray,
        *,
        divisor: np.ndarray | None = None,
        weights: ObservedValues | None = None,
        rms_only: bool = False,
    ) -> None:
        if reference is None:
            return
        suffix = "_" + measure.token if measure.token else ""
        if measure.quantity is not None:
            suffix += f".{measure.quantity}"
        for channel, values, target in _measurement_columns(result, name, reference):
            stat = output_errors(
                values, name, target, eligible, weights=weights, divisor=divisor
            )
            if not stat.weight:
                continue
            self.compared.add(name)
            key = suffix + channel
            totals = stat.totals(f"mae{key}", f"rmse{key}")
            if rms_only:
                del totals[f"mae{key}"]
            for metric in totals:
                title = measure.label.format(metric.split("_")[0].upper())
                if measure.quantity is not None or channel:
                    title += f" ({name}{channel})"
                self.labels[metric] = title, values.specs[name].unit
            self.source.merge(totals)
            if measure.pooled:
                self.pooled.merge(totals)

    def record(
        self,
        part: PredictionBatch,
        batch: SampleBatch,
        details: Details | None,
    ) -> None:
        """Account for one successful prediction interval and its actual domains."""
        frames = batch.frames
        assert frames is not None
        self.forward_calls += part.forward_calls
        self.outputs.update(part.result)
        offsets = frames.slot_offsets
        counts = _counts(frames.atom_types >= 0, offsets)
        for name in part.result:
            result = part.result
            reference = part.references[name]
            spec = result.specs[name]
            measure = self.fields[name]
            eligible = part.eligible(name)
            weights = None
            virial = self.kind == "ener" and name == "virial"
            if virial and self.symmetric:
                result, reference = _project(result, name, reference, symmetric_part)
            if name == "force" and self.references.weight is not None:
                weights = batch.columns.get(self.references.weight)
                if weights is not None:
                    self._record(
                        _WEIGHTED, result, name, reference, eligible, weights=weights
                    )
            self._record(measure, result, name, reference, eligible)
            contributors = result.contributions(name)
            count = (
                None
                if contributors is None
                else _counts(contributors, result.slot_offsets)
            )
            if details is not None:
                details.write(
                    part.selection,
                    measure,
                    result,
                    name,
                    reference,
                    eligible,
                    counts=counts,
                    contributors=count,
                    weights=weights,
                    symmetric=virial and self.symmetric,
                    frames=frames,
                )
            normalize = (self.kind == "ener" and name in ("energy", "virial")) or (
                self.kind == "dos" and spec.row_axis is None
            )
            if normalize:
                form = replace(
                    measure,
                    token=measure.token + "a",
                    label=measure.label + "/Natoms",
                    suffix=measure.suffix + "_peratom",
                )
                self._record(form, result, name, reference, eligible, divisor=counts)
                if details is not None:
                    details.write(
                        part.selection,
                        form,
                        result,
                        name,
                        reference,
                        eligible,
                        counts=counts,
                        divisor=counts,
                        symmetric=virial and self.symmetric,
                    )
            if virial and frames.cell is not None:
                volume = np.abs(
                    np.linalg.det(frames.cell.astype(np.float64, copy=False))
                )
                stress, ref = _project(
                    result,
                    name,
                    reference,
                    lambda x: stress_from_virial(x, volume),
                    spec=replace(spec, unit="eV/Å³"),
                )
                self._record(_STRESS, stress, name, ref, eligible)
                if details is not None:
                    details.write(
                        part.selection,
                        _STRESS,
                        stress,
                        name,
                        ref,
                        eligible,
                        counts=counts,
                        symmetric=self.symmetric,
                    )
            if self.kind in _TENSOR_KINDS and count is not None:
                for code, label, size in (
                    ("sqrtn", "/sqrtN", np.sqrt(count)),
                    ("n", "/N", count),
                ):
                    form = replace(
                        measure, token=code, label=measure.label + label, pooled=False
                    )
                    self._record(
                        form,
                        result,
                        name,
                        reference,
                        eligible,
                        divisor=size,
                        rms_only=True,
                    )

    def _results(self, totals: WeightedMetrics) -> dict[str, EvaluationMetric]:
        metrics = {}
        for key, (value, weight) in totals.result().items():
            title, unit = self.labels[key]
            log.info("%-22s: %e %s", title, value, unit or "(reference units)")
            metrics[key] = EvaluationMetric(value, weight, unit)
        if not metrics:
            log.info("No comparable observations.")
        return metrics

    def finish_source(self, index: int, path: Path, details: Details | None) -> None:
        log.info("Evaluated %d frames in %s (source %d).", self.frames, path, index)
        self.sources.append(
            SourceEvaluation(
                occurrence=index,
                source=str(path),
                frames=self.frames,
                forward_calls=self.forward_calls,
                outputs=tuple(k for k in self.fields if k in self.outputs),
                compared=tuple(k for k in self.fields if k in self.compared),
                reference_columns={
                    k: self.references.names[k]
                    for k in self.fields
                    if k in self.outputs
                },
                detail_files=details.filenames if details else (),
                metrics=self._results(self.source),
            )
        )
        self.frames = 0
        self.forward_calls = 0
        self.outputs.clear()
        self.compared.clear()
        self.source = WeightedMetrics()

    def result(self) -> DatasetEvaluation:
        if not self.sources:
            raise ValueError("At least one system is required for evaluation.")
        log.info(
            "Weighted errors across %d system%s",
            len(self.sources),
            "" if len(self.sources) == 1 else "s",
        )
        source = self.session.source_file
        readout = next(
            (
                key
                for key in self.fields
                if self.session.output_specs[key].row_axis is None
            ),
            next(iter(self.fields)),
        )
        if self.kind in _TENSOR_KINDS:
            readout = self.references.names[readout]
        elif any(field.quantity is not None for field in self.fields.values()):
            readout = tuple(self.fields)
        return DatasetEvaluation(
            str(source.path) if source is not None else None,
            self.session.task,
            self.data_task,
            self.kind,
            readout,
            self._results(self.pooled),
            tuple(self.sources),
        )
