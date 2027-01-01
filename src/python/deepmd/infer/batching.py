# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read analysis windows in source occurrence and original frame order."""

from __future__ import (
    annotations,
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

from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.data.npy import (
    NpySource,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
    test_chunk_atoms,
)
from deepmd.quantities import (
    component_size,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
        Sequence,
    )

    from deepmd.data.batch import (
        SampleBatch,
    )
    from deepmd.data.dataset import (
        BatchReader,
    )
    from deepmd.data.lmdb import (
        LmdbSource,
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
