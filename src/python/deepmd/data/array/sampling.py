# SPDX-License-Identifier: LGPL-3.0-or-later
"""Copy-weighted training draws and bounded test selections across array sets."""

import hashlib
from collections.abc import (
    Iterator,
)
from dataclasses import (
    dataclass,
)
from functools import (
    cached_property,
)

import numpy as np

from deepmd import (
    sampling_rng,
)
from deepmd.data.sampling import (
    frames_per_test_chunk,
)


@dataclass(frozen=True)
class FramePopulation:
    """Original frames and their multiplicities for one sampling source.

    Counts used for source probabilities and training budgets refer to
    stored frames. Training passes and statistics refer to occurrences.
    A zero-copy source has neither a sampling probability nor a pass.
    """

    nframes: int
    copies: np.ndarray | None

    @cached_property
    def occurrences(self) -> int:
        if self.copies is None:
            return self.nframes
        return int(self.copies.sum())

    @cached_property
    def copy_digest(self) -> str:
        digest = hashlib.sha256()
        if self.copies is not None:
            digest.update(np.ascontiguousarray(self.copies, dtype="<i8"))
        return digest.hexdigest()

    def nominal_batches(self, batch_size: int) -> int:
        return max(1, self.nframes // batch_size) if self.occurrences else 0

    def training_batches(self, batch_size: int) -> int:
        return max(1, self.occurrences // batch_size) if self.occurrences else 0

    def shuffled_rows(self, shuffle_state: tuple | None = None) -> np.ndarray:
        """Permute the entire source or replay a saved pass without advancing RNG."""
        rows = np.arange(self.nframes, dtype=np.int64)
        if self.copies is not None:
            rows = np.repeat(rows, self.copies)
        if shuffle_state is None:
            sampling_rng.shuffle(rows)
        else:
            rng = np.random.RandomState(0)
            rng.set_state(sampling_rng.numpy_state(shuffle_state))
            rng.shuffle(rows)
        return rows

    def ordered_batches(self, batch_size: int) -> Iterator[np.ndarray]:
        """Visit each occurrence once, retaining the tail without expanding copies."""
        ends = None if self.copies is None else np.cumsum(self.copies, dtype=np.int64)
        for start in range(0, self.occurrences, batch_size):
            stop = min(start + batch_size, self.occurrences)
            rows = np.arange(start, stop, dtype=np.int64)
            yield rows if ends is None else np.searchsorted(ends, rows, side="right")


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
        self, natoms: int, chunk_atoms: int, numb_test: float, hessian_output: bool
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Split the selected prefix into bounded runs of uniform availability."""
        count = min(len(self), int(numb_test)) if np.isfinite(numb_test) else len(self)
        if count <= 0:
            return
        if self.shuffled is None:
            # Availability can change only between nonempty sets.
            sets = np.flatnonzero(np.diff(self.boundaries))
        else:
            sets = self.shuffled[0][:count]
        changes = np.zeros(len(sets) - 1, dtype=bool)
        for flags in self.flags:
            if np.any(flags != flags[0]):
                present = flags[sets]
                changes |= present[1:] != present[:-1]
        start = first = 0
        for end in np.append(np.flatnonzero(changes) + 1, len(sets)):
            source = sets[first]
            stop = (
                end
                if self.shuffled is not None
                else min(count, self.boundaries[sets[end - 1] + 1])
            )
            step = frames_per_test_chunk(
                chunk_atoms,
                natoms,
                has_hessian=hessian_output or bool(self.hessian[source]),
                frame_extent=int(self.extents[source]),
            )
            for begin in range(start, stop, step):
                yield self.rows(begin, min(begin + step, stop))
            if stop == count:
                break
            start, first = stop, end
