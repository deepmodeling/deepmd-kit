# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded host reads in source occurrence and requested frame order."""

from __future__ import (
    annotations,
)

import os
from dataclasses import (
    dataclass,
)
from itertools import (
    batched,
    repeat,
)
from math import (
    prod,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.quantities import (
    component_size,
)
from deepmd.data.npy.source import (
    NpySource,
)
from deepmd.data.reading.batch import (
    FrameSelection,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    from deepmd.data.lmdb import (
        LmdbSource,
    )
    from deepmd.data.reading.batch import (
        SampleBatch,
    )
    from deepmd.data.reading.dataset import (
        BatchReader,
    )

type _Record = dict[str, np.ndarray | float | int]


def _row_costs(
    source: NpySource | LmdbSource,
    read: BatchReader,
    point_columns: dict[str, int],
    hessian: bool,
    hessian_column: str | None,
) -> Iterator[tuple[int, int, _Record | None]]:
    """Yield slots, additional work and any record decoded to obtain them."""
    if isinstance(source, NpySource):
        offsets = source.frame_offsets
        width = source.slot_counts
        for index, count in enumerate(np.diff(offsets)):
            if not count:
                continue
            matrix = hessian or (
                hessian_column is not None
                and source.column_path(index, read.names[hessian_column]) is not None
            )
            extent = (3 * width) ** 2 if matrix else 0
            for name, components in point_columns.items():
                path = source.column_path(index, read.names[name])
                if path is not None:
                    size = read.dataset._load(path).size
                    extent = max(extent, size // (int(count) * components))
            yield from repeat((width, extent, None), int(count))
        return

    if source.slot_counts is not None and not point_columns and hessian_column is None:
        for slots in source.slot_counts:
            width = int(slots)
            yield width, (3 * width) ** 2 if hessian else 0, None
        return

    for record in source.read_records(range(source.nframes), read.names):
        width = len(record["atype"])
        matrix = hessian or hessian_column in record
        extent = (3 * width) ** 2 if matrix else 0
        for name, components in point_columns.items():
            if name in record:
                extent = max(extent, np.size(record[name]) // components)
        yield width, extent, record


def windows(
    index: Sequence[NpySource | LmdbSource],
    read_batch: BatchReader,
    *,
    hessian: bool = False,
    hessian_column: str | None = None,
    fixed_frames: int | None = None,
) -> Iterator[SampleBatch]:
    """Read bounded consecutive windows without changing source order.

    A requested Hessian costs (3S)² entries for S slots. A reference costs
    the same only where present. Packed frames keep their own slot count.
    Rectangular frames pay for padding to the maximum width of the window.
    A fixed-size executable consumes whole groups, except for a final short
    group that the caller can diagnose by its original frame numbers.
    """
    if not index:
        raise ValueError("At least one data source is required.")
    budget = test_chunk_atoms()
    group = 1 if fixed_frames is None else fixed_frames
    if group < 1:
        raise ValueError(f"Expected a positive fixed frame count, got {group}")
    points = {
        name: prod(component_size(a) for a in spec.axes if a != "point")
        for name, spec in read_batch.specs.items()
        if "point" in spec.axes
    }
    packed = read_batch.frames is not None and read_batch.frames.layout == "packed"
    for occurrence, source in enumerate(index):
        if not source.nframes:
            raise ValueError(f"No frames in source {occurrence} ({source.path}).")
        if isinstance(source, NpySource) and not points and hessian_column is None:
            limit = frames_per_test_chunk(
                budget, source.slot_counts, has_hessian=hessian
            )
            step = max(1, limit // group) * group
            complete = source.nframes - source.nframes % group
            for start in range(0, complete, step):
                rows = range(start, min(start + step, complete))
                yield read_batch(FrameSelection(occurrence, rows))
            if complete < source.nframes:
                tail = range(complete, source.nframes)
                yield read_batch(FrameSelection(occurrence, tail))
            continue

        costs = _row_costs(source, read_batch, points, hessian, hessian_column)
        groups = batched(costs, group)
        pending = None
        start = 0
        while start < source.nframes:
            stop = start
            width = work = 0
            extents = []
            records = {}
            while stop < source.nframes and work < budget:
                if pending is None:
                    pending = next(groups)
                # A fixed-frame entry cannot consume a partial group. Preserve
                # a short final selection for reporting its original indices.
                if stop > start and len(pending) < group:
                    break
                candidate = 0 if packed else max(width, max(row[0] for row in pending))
                used = work
                if candidate > width:
                    used = sum(max(candidate, extra) for extra in extents)
                used += sum(max(candidate, slots, extra) for slots, extra, _ in pending)
                if stop > start and used > budget:
                    break
                for _, extra, record in pending:
                    if record is not None:
                        records[stop] = record
                    if not packed:
                        extents.append(extra)
                    stop += 1
                pending = None
                width, work = candidate, used
            selection = FrameSelection(occurrence, range(start, stop))
            yield read_batch.assemble(selection, records or None)
            start = stop


DEFAULT_TEST_CHUNK_ATOMS = 1_000_000


def test_chunk_atoms() -> int:
    """Return the work budget for one test chunk.

    A frame costs its atom count, the number of frame-major points or the
    number of Cartesian Hessian entries, whichever is largest. A chunk
    always accommodates one frame.
    """
    return max(1, int(os.environ.get("DP_TEST_CHUNK_ATOMS", DEFAULT_TEST_CHUNK_ATOMS)))


def frames_per_test_chunk(
    chunk_atoms: int, natoms: int, *, has_hessian: bool, frame_extent: int = 0
) -> int:
    """Bound a homogeneous test batch by its largest per-frame work dimension."""
    extent = max(1, natoms, frame_extent)
    if has_hessian:
        extent = max(extent, (3 * natoms) ** 2)
    return max(1, int(chunk_atoms) // extent)


@dataclass(frozen=True)
class SetSelection:
    """Map each sampled occurrence to its set and local row.

    Sequential selections store only the cumulative set boundaries. A shuffle
    records the set and local row of every sampled occurrence, including copies.
    Availability, grid extents and Hessian presence are indexed by set.
    """

    boundaries: np.ndarray
    shuffled: tuple[np.ndarray, np.ndarray] | None
    flags: tuple[np.ndarray, ...]
    extents: np.ndarray
    hessian: np.ndarray

    def __len__(self) -> int:
        return (
            int(self.boundaries[-1]) if self.shuffled is None else len(self.shuffled[0])
        )

    def rows(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """Resolve just the requested interval into set indices and local rows."""
        if self.shuffled is not None:
            sets, rows = self.shuffled
            return sets[start:stop], rows[start:stop]
        order = np.arange(start, stop, dtype=np.int64)
        sets = np.searchsorted(self.boundaries[1:], order, side="right")
        return sets, order - self.boundaries[sets]

    def batches(
        self, natoms: int, chunk_atoms: int, hessian_output: bool
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Split the selection into bounded runs of uniform availability."""
        count = len(self)
        if count <= 0:
            return
        if self.shuffled is None:
            # Availability can change only between nonempty sets.
            sets = np.flatnonzero(np.diff(self.boundaries))
        else:
            sets = self.shuffled[0]
        changes = np.zeros(len(sets) - 1, dtype=bool)
        for flags in self.flags:
            if np.any(flags != flags[0]):
                present = flags[sets]
                changes |= present[1:] != present[:-1]
        start = first = 0
        for end in np.append(np.flatnonzero(changes) + 1, len(sets)):
            source = sets[first]
            stop = (
                end if self.shuffled is not None else self.boundaries[sets[end - 1] + 1]
            )
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=hessian_output or bool(self.hessian[source]),
                frame_extent=int(self.extents[source]),
            )
            for begin in range(start, stop, step):
                yield self.rows(begin, min(begin + step, stop))
            start, first = stop, end
