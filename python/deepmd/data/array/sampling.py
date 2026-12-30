# SPDX-License-Identifier: LGPL-3.0-or-later
"""Copy-weighted training draws and bounded test selections across array sets."""

from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)

import numpy as np

from deepmd.data.sampling import (
    frames_per_test_chunk,
)
from deepmd.utils import random as dp_random


def shuffled_rows(copies: np.ndarray, shuffle_state: tuple | None = None) -> np.ndarray:
    """Apply copy weights once and reproduce an active shuffle without advancing RNG."""
    rows = np.repeat(np.arange(copies.size, dtype=np.int64), copies.ravel())
    if shuffle_state is None:
        dp_random.shuffle(rows)
    else:
        rng = np.random.RandomState(0)
        rng.set_state(shuffle_state)
        rng.shuffle(rows)
    return rows


@dataclass(frozen=True)
class FrameSelection:
    """Map each sampled occurrence to its set and local row.

    Availability and grid extents are indexed by set. The two
    index arrays preserve the order of shuffled or repeated frames.
    """

    sets: np.ndarray
    rows: np.ndarray
    flags: dict[str, np.ndarray]
    extents: np.ndarray

    def batches(
        self, natoms: int, chunk_atoms: int, numb_test: float, hessian_output: bool
    ) -> Iterator[np.ndarray]:
        """Split the selected prefix into bounded runs of uniform availability."""
        sets = self.sets[: int(numb_test)] if np.isfinite(numb_test) else self.sets
        if not len(sets):
            return
        changes = np.zeros(len(sets) - 1, dtype=bool)
        for flags in self.flags.values():
            if np.any(flags != flags[0]):
                present = flags[sets]
                changes |= present[1:] != present[:-1]
        hessian = self.flags.get("find_hessian")
        start = 0
        for stop in np.append(np.flatnonzero(changes) + 1, len(sets)):
            source = sets[start]
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=hessian_output
                or (hessian is not None and bool(hessian[source])),
                frame_extent=int(self.extents[source]),
            )
            for begin in range(start, stop, step):
                yield np.arange(begin, min(begin + step, stop), dtype=np.int64)
            start = stop
