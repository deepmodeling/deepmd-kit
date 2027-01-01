# SPDX-License-Identifier: LGPL-3.0-or-later
"""Copy-weighted occurrences and nominal batch counts for NPY systems."""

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

from deepmd.train.sampling.plan import rng as sampling_rng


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
