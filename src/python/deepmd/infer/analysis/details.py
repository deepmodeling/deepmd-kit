# SPDX-License-Identifier: LGPL-3.0-or-later
"""Write reference and prediction rows with their physical identities."""

from __future__ import (
    annotations,
)

import logging
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.metrics.errors import (
    comparable,
    observed,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )
    from pathlib import (
        Path,
    )

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )
    from deepmd.atomistic.quantities import (
        ModelOutputs,
        ObservedValues,
    )
    from deepmd.data.reading.batch import (
        FrameSelection,
    )
    from deepmd.infer.analysis.comparison import (
        Measure,
    )


log = logging.getLogger(__name__)


def _components(axes: tuple) -> list[str]:
    names = [""]
    for axis in axes:
        if axis == "xyz":
            suffixes = list("xyz")
        elif isinstance(axis, tuple):
            suffixes = ["_" + key for key in axis]
        else:
            suffixes = [f"_{index}" for index in range(axis)]
        names = [key + suffix for key in names for suffix in suffixes]
    return names


def _matrix_rows(
    reference: ObservedValues | None,
    prediction: np.ndarray | tuple[np.ndarray, ...],
    valid: np.ndarray,
    compared: np.ndarray,
    selection: FrameSelection,
    frames: AtomicFrames,
) -> Iterator[np.ndarray]:
    """Write both Cartesian indices as 3 * original slot + Cartesian axis."""
    for i, frame in enumerate(selection.frame_indices):
        if frames.slot_offsets is None:
            types = frames.atom_types[i]
        else:
            start, stop = frames.slot_offsets[i : i + 2]
            types = frames.atom_types[start:stop]
        axes = np.flatnonzero(np.repeat(types >= 0, 3))
        block = prediction[i].ravel()
        ref = reference.values[i] if reference is not None else None
        # Limit temporary columns even when one matrix fills the entire window.
        for start in range(0, len(block), 65536):
            index = np.arange(start, min(start + 65536, len(block)), dtype=np.int64)
            yield np.column_stack(
                np.broadcast_arrays(
                    selection.source_index,
                    frame,
                    axes[index // len(axes)],
                    axes[index % len(axes)],
                    ref is not None,
                    valid[i],
                    compared[i],
                    np.nan if ref is None else ref.ravel()[index],
                    block[index],
                )
            )


@dataclass(slots=True)
class Details:
    """Append ordered rows and write each source header once per quantity."""

    prefix: Path
    occurrence: int
    source: Path
    _written: set[str] = field(default_factory=set)

    @property
    def filenames(self) -> tuple[str, ...]:
        """Names of files containing records for this occurrence."""
        return tuple(
            f"{self.prefix.name}.{suffix}.out" for suffix in sorted(self._written)
        )

    def _append(
        self,
        measure: Measure,
        description: str,
        names: list[str],
        integer_columns: int,
        blocks: Iterable[np.ndarray],
    ) -> None:
        path = self.prefix.parent / f"{self.prefix.name}.{measure.suffix}.out"
        header = ""
        if measure.suffix not in self._written:
            if measure.quantity is not None:
                log.info("Details for %s in %s", measure.quantity, path.name)
            header = (
                f"source {self.occurrence} {self.source}\n"
                f"quantity {description}\n{' '.join(names)}"
            )
        fmt = ["%d"] * integer_columns + ["%.18e"] * (len(names) - integer_columns)
        with path.open("a", encoding="utf-8") as stream:
            for block in blocks:
                np.savetxt(stream, block, header=header, fmt=fmt)
                self._written.add(measure.suffix)
                header = ""

    def write(
        self,
        selection: FrameSelection,
        measure: Measure,
        result: ModelOutputs,
        name: str,
        reference: ObservedValues | None,
        eligible: bool | np.ndarray,
        *,
        counts: np.ndarray,
        contributors: np.ndarray | None = None,
        divisor: np.ndarray | None = None,
        weights: ObservedValues | None = None,
        symmetric: bool = False,
        frames: AtomicFrames | None = None,
    ) -> None:
        """Retain missing, invalid and ineligible positions separately."""
        spec = result.specs[name]
        title = "stress" if measure.field == "s" else name
        if divisor is not None:
            title += "_per_atom"
        description = f"{title} [{spec.unit or 'unknown'}]"
        if symmetric:
            description += " symm_v=1"
        valid = result.valid(name)
        compared = comparable(result, name, reference, eligible)
        if spec.axes.count("atom") == 2:
            assert frames is not None
            self._append(
                measure,
                description + " axes=3*slot+xyz",
                "source frame row column observed valid compared data_h pred_h".split(),
                7,
                _matrix_rows(
                    reference, result[name], valid, compared, selection, frames
                ),
            )
            return

        present = observed(result, name, reference)
        frame = np.asarray(selection.frame_indices)
        axes = spec.axes
        indices = {}
        row = spec.row_axis
        if row is not None:
            offsets = result.row_offsets(name)
            sizes = (
                np.full(len(frame), valid.shape[1], dtype=np.int64)
                if offsets is None
                else np.diff(offsets)
            )
            frame = np.repeat(frame, sizes)
            offsets = np.cumsum(sizes) - sizes
            kind = "point" if axes[row] == "point" else "slot"
            indices[kind] = np.arange(len(frame), dtype=np.int64) - np.repeat(
                offsets, sizes
            )
            axes = axes[:row] + axes[row + 1 :]
        if divisor is not None:
            valid = valid & (divisor > 0)
            compared = compared & valid
        indices.update(
            observed=present.ravel(), valid=valid.ravel(), compared=compared.ravel()
        )
        if spec.row_axis is None:
            indices["natoms"] = counts
            if contributors is not None:
                indices["contributors"] = contributors
        names = ["source", "frame", *indices]
        integer_columns = len(names)
        columns = [
            np.full(len(frame), self.occurrence, dtype=np.int64),
            frame,
            *indices.values(),
        ]
        if measure.token == "f":
            names.append("weight")
            if weights is None:
                columns.append(np.full(len(frame), np.nan, dtype=np.float64))
            else:
                active = comparable(result, name, weights)
                columns.append(np.where(active, weights.values, np.nan).ravel())
        components = _components(axes)
        for kind in ("data", "pred"):
            names.extend(f"{kind}_{measure.field}{axis}" for axis in components)

        def row_values(values: np.ndarray) -> np.ndarray:
            if row:
                axis = valid.ndim - 1
                values = np.moveaxis(values, axis + row, axis)
            return values.reshape(-1, len(components))

        prediction = row_values(result[name])
        if reference is None:
            target = np.full_like(prediction, np.nan)
        else:
            target = row_values(reference.values)
            if not present.all():
                target = np.where(present.reshape(-1, 1), target, np.nan)
        if divisor is not None:
            scale = np.where(divisor > 0, divisor, np.nan)[:, None]
            prediction = prediction / scale
            target = target / scale
        self._append(
            measure,
            description,
            names,
            integer_columns,
            (np.column_stack([*columns, target, prediction]),),
        )
