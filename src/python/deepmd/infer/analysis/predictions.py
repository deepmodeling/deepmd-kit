# SPDX-License-Identifier: LGPL-3.0-or-later
"""Predict named quantities and align optional references to the original rows."""

from __future__ import (
    annotations,
)

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.quantities import (
    VIRIAL,
    ObservedValues,
)
from deepmd.data.reading.batch import (
    SampleBatch,
)
from deepmd.data.reading.windows import (
    windows,
)
from deepmd.infer.analysis.references import (
    References,
    bind_references,
)
from deepmd.metrics.errors import (
    comparable,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Mapping,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.atomistic.frames import (
        FrameRequirements,
    )
    from deepmd.atomistic.quantities import (
        ModelOutputs,
    )
    from deepmd.data.reading.batch import (
        FrameSelection,
    )
    from deepmd.data.reading.dataset import (
        Dataset,
    )
    from deepmd.infer.prediction.session import (
        Session,
    )


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    """Predictions and optional observations aligned in original frame order."""

    selection: FrameSelection
    result: ModelOutputs
    references: Mapping[str, ObservedValues | None]
    eligible_frames: bool | np.ndarray
    periodic: bool
    forward_calls: int

    def eligible(self, name: str) -> bool | np.ndarray:
        """Virial comparisons require a periodic cell."""
        if not self.periodic and name == "virial" and self.result.specs[name] == VIRIAL:
            return False
        return self.eligible_frames

    def comparable(self, name: str) -> np.ndarray:
        """Select observed positions on eligible frames where the output is valid."""
        return comparable(
            self.result, name, self.references.get(name), self.eligible(name)
        )


def prediction_batches(
    session: Session,
    dataset: Dataset,
    requirements: FrameRequirements,
    outputs: Sequence[str],
    *,
    references: References | None,
    by_observation: bool = False,
) -> Iterator[SampleBatch]:
    """Resolve aliases against the full declaration before selecting columns."""
    selected = []
    if references is not None:
        selected = [references.names[k] for k in outputs if k in references.names]
        if references.weight is not None:
            selected.append(references.weight)
    # Retain source slots and point counts when widths change in a window.
    if (
        any("point" in field.axes for field in requirements.conditions.values())
        or any("point" in session.output_specs[name].axes for name in outputs)
        or any(np.ndim(source.slot_counts) for source in dataset.index)
    ):
        requirements = replace(requirements, layout="packed")
    read = dataset.reader(
        type_map=session.type_map,
        frames=requirements,
        columns=references.columns if references else None,
        source_type_map=references.type_map if references else None,
        selected_types=references.selected_types if references else None,
    )
    if len(selected) != len(read.references):
        read = read.subset(selected)
    matrix = next(
        (
            name
            for name in outputs
            if session.output_specs[name].axes.count("atom") == 2
        ),
        None,
    )
    requested = set(outputs)
    sizes = {
        entry.frame_count
        for entry in session._frame_entries()
        if entry.output_specs.keys() & requested
    }
    fixed = sizes.pop() if len(sizes) == 1 else None
    for batch in windows(
        dataset.index,
        read,
        hessian=matrix is not None and not by_observation,
        hessian_column=references.names[matrix]
        if by_observation and matrix is not None and references is not None
        else None,
        fixed_frames=fixed or None,
    ):
        if fixed and len(batch.selection) % fixed:
            remainder = len(batch.selection) % fixed
            frame = batch.selection.frame_indices[-remainder]
            path = dataset.paths[batch.selection.source_index]
            raise ValueError(
                f"Deployment requires {fixed} frames in {path}, "
                f"got {remainder} starting at frame {frame}"
            )
        if references is not None:
            for key, error in references.unknown.items():
                if batch.columns[key] is not None:
                    raise ValueError(error)
        yield batch


def _source_slice(
    values: ObservedValues | None,
    rows: slice,
    offsets: np.ndarray | None,
    row_axis: int | None = None,
) -> ObservedValues | None:
    if values is None:
        return None
    region = rows if offsets is None else slice(offsets[rows.start], offsets[rows.stop])
    return ObservedValues(
        values.values[(slice(None),) * row_axis + (region,)]
        if offsets is not None and row_axis
        else values.values[region],
        frame_present=None
        if values.frame_present is None
        else values.frame_present[rows],
        row_present=None if values.row_present is None else values.row_present[region],
    )


def _check_values(
    values: np.ndarray | tuple[np.ndarray | None, ...],
    valid: np.ndarray,
    part: PredictionBatch,
    name: str,
    source: Path,
    role: str,
) -> None:
    """Locate a nonfinite value only on the applicable physical rows."""
    offsets = part.result.row_offsets(name)
    if isinstance(values, tuple):
        for i, block in enumerate(values):
            if valid[i] and block is not None and not np.isfinite(block).all():
                break
        else:
            return
    else:
        finite = np.isfinite(values)
        if finite.all():
            return
        row = part.result.specs[name].row_axis
        if row:
            finite = np.moveaxis(finite, row + valid.ndim - 1, valid.ndim - 1)
        present = np.all(finite.reshape((*valid.shape, -1)), axis=-1)
        bad = np.flatnonzero((valid & ~present).reshape(valid.shape[0], -1).any(axis=1))
        if not len(bad):
            return
        i = int(bad[0])
        if offsets is not None:
            i = int(np.searchsorted(offsets, i, side="right") - 1)
    frame = part.selection.frame_indices[i]
    raise ValueError(f"Non-finite {role} for {name} in {source}, frame {frame}.")


def interval_batch(
    session: Session,
    batch: SampleBatch,
    outputs: Sequence[str],
    rows: slice,
    references: References,
) -> SampleBatch:
    """Slice geometry and observed columns along the same physical frame interval."""
    if rows.start == 0 and rows.stop == len(batch.selection):
        return batch
    frames = batch.frames
    assert frames is not None
    columns = {}
    offsets = {"atom": frames.slot_offsets, "point": frames.point_offsets}
    for name in outputs:
        key = references.names[name]
        spec = session.output_specs[name]
        axis = spec.axes[spec.row_axis] if spec.row_axis is not None else None
        columns[key] = _source_slice(
            batch.columns[key], rows, offsets.get(axis), spec.row_axis
        )
    if references.weight is not None:
        columns[references.weight] = _source_slice(
            batch.columns[references.weight], rows, frames.slot_offsets
        )
    eligible = batch.eligible_frames
    return SampleBatch(
        batch.selection.take(rows),
        frames.take(rows, conditions=session.input_specs),
        columns,
        eligible if isinstance(eligible, bool) else eligible[rows],
    )


def predict_batch(
    session: Session,
    batch: SampleBatch,
    outputs: Sequence[str],
    source: Path,
    *,
    references: References | None,
) -> PredictionBatch:
    """Predict one interval and match observations by their declared source names."""
    assert batch.frames is not None
    evaluate = session.prepare(outputs=outputs)
    before = evaluate.forward_calls
    result = session.predict(batch.frames, outputs=outputs)
    observations = (
        {name: batch.columns.get(references.names.get(name)) for name in result}
        if references
        else {}
    )
    part = PredictionBatch(
        batch.selection,
        result,
        observations,
        batch.eligible_frames,
        periodic=batch.frames.cell is not None,
        forward_calls=evaluate.forward_calls - before,
    )
    for name, values in result.items():
        _check_values(values, result.valid(name), part, name, source, "prediction")
        reference = observations.get(name)
        if reference is not None:
            _check_values(
                reference.values, part.comparable(name), part, name, source, "reference"
            )
    return part


def iter_predictions(
    session: Session,
    dataset: Dataset,
    *,
    outputs: Sequence[str],
    references: bool = False,
) -> Iterator[PredictionBatch]:
    """Predict a sequence of named quantities over the original source frames.

    Parameters
    ----------
    session : Session
        Open session supplying the selected task and element order.
    dataset : Dataset
        Open dataset in source order. Both resources remain caller-owned.
    outputs : sequence of str
        Physical quantities requested jointly for every frame.
    references : bool, default: False
        Read matching observations in the same pass. Entirely missing labels
        have value ``None`` in the returned reference mapping.

    Yields
    ------
    PredictionBatch
        Frame selection, named NumPy predictions and optional references.
        The arrays remain valid after advancing the iterator.
    """
    evaluate = session.prepare(outputs=outputs)
    binding = bind_references(session, outputs, dataset.paths) if references else None
    for batch in prediction_batches(
        session, dataset, evaluate.frame_requirements, outputs, references=binding
    ):
        path = dataset.paths[batch.selection.source_index]
        yield predict_batch(session, batch, outputs, path, references=binding)
