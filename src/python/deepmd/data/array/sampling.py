# SPDX-License-Identifier: LGPL-3.0-or-later
"""Copy-weighted training draws and bounded test selections across array sets."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)

import numpy as np

from deepmd import (
    sampling_rng,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
)


def shuffled_rows(
    size: int, copies: np.ndarray | None, shuffle_state: tuple | None = None
) -> np.ndarray:
    """Apply copy weights once and reproduce an active shuffle without advancing RNG."""
    rows = np.arange(size, dtype=np.int64)
    if copies is not None:
        rows = np.repeat(rows, copies.ravel())
    if shuffle_state is None:
        sampling_rng.shuffle(rows)
    else:
        rng = np.random.RandomState(0)
        rng.set_state(sampling_rng.numpy_state(shuffle_state))
        rng.shuffle(rows)
    return rows


@dataclass(frozen=True)
class FrameSelection:
    """Map each sampled occurrence to its set and local row.

    Availability, grid extents and Cartesian matrix presence are indexed
    by set. The row indices preserve shuffled and repeated frames.
    """

    sets: np.ndarray
    rows: np.ndarray
    flags: tuple[np.ndarray, ...]
    extents: np.ndarray
    hessian: np.ndarray

    def batches(
        self, natoms: int, chunk_atoms: int, numb_test: float, hessian_output: bool
    ) -> Iterator[np.ndarray]:
        """Split the selected prefix into bounded runs of uniform availability."""
        sets = self.sets[: int(numb_test)] if np.isfinite(numb_test) else self.sets
        if not len(sets):
            return
        changes = np.zeros(len(sets) - 1, dtype=bool)
        for flags in self.flags:
            if np.any(flags != flags[0]):
                present = flags[sets]
                changes |= present[1:] != present[:-1]
        start = 0
        for stop in np.append(np.flatnonzero(changes) + 1, len(sets)):
            source = sets[start]
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=hessian_output or bool(self.hessian[source]),
                frame_extent=int(self.extents[source]),
            )
            for begin in range(start, stop, step):
                yield np.arange(begin, min(begin + step, stop), dtype=np.int64)
            start = stop
