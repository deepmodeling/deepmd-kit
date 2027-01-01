# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read analysis windows in source occurrence and original frame order."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
    Protocol,
)

import numpy as np

from deepmd.data.batch import (
    FrameSelection,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
    test_chunk_atoms,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )
    from pathlib import (
        Path,
    )

    from deepmd.data.batch import (
        SampleBatch,
    )


class _Source(Protocol):
    path: Path | str
    nframes: int
    slot_counts: int | np.ndarray | None


def windows(
    index: Sequence[_Source],
    read_batch: Callable[[FrameSelection], SampleBatch],
    *,
    hessian: bool = False,
) -> Iterator[SampleBatch]:
    """Yield consecutive, bounded reads without probing records for their width.

    The work budget counts padded slots or Cartesian matrix entries. A source
    with no slot index is decoded one record at a time. Even when a single
    frame exceeds the budget, its inputs and references stay together.
    """
    if not index:
        raise ValueError("At least one data source is required.")
    budget = test_chunk_atoms()
    for occurrence, source in enumerate(index):
        if not source.nframes:
            raise ValueError(f"No frames in source {occurrence} ({source.path}).")
        widths = source.slot_counts
        if widths is None or np.isscalar(widths):
            step = (
                1
                if widths is None
                else frames_per_test_chunk(budget, int(widths), has_hessian=hessian)
            )
            for start in range(0, source.nframes, step):
                rows = range(start, min(start + step, source.nframes))
                yield read_batch(FrameSelection(occurrence, rows))
            continue

        # Padding costs the widest row for every frame in the current window.
        start = 0
        capacity = budget
        for frame, width in enumerate(widths):
            limit = frames_per_test_chunk(budget, int(width), has_hessian=hessian)
            if frame - start >= min(capacity, limit):
                yield read_batch(FrameSelection(occurrence, range(start, frame)))
                start = frame
                capacity = limit
            else:
                capacity = min(capacity, limit)
        yield read_batch(FrameSelection(occurrence, range(start, source.nframes)))
