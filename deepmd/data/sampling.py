# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampling probabilities shared by data formats and training backends."""

import os
from collections.abc import (
    Iterable,
    Iterator,
    Sequence,
    Sized,
)
from dataclasses import (
    dataclass,
)

import numpy as np

from deepmd.utils import random as dp_random


def process_sys_probs(
    sys_probs: Sequence[float], nbatch: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Fill unspecified probabilities in proportion to the batch counts.

    Non-negative entries specify absolute probabilities. Negative entries
    share the remaining probability in proportion to their batch counts.
    A fully assigned probability vector does not depend on batch counts.
    """
    probabilities = np.asarray(sys_probs)
    if not np.issubdtype(probabilities.dtype, np.floating):
        probabilities = probabilities.astype(np.float64)
    if probabilities.ndim != 1:
        raise ValueError("Sampling probabilities must be one-dimensional.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Sampling probabilities must be finite.")
    assigned = probabilities >= 0
    assigned_sum = float(probabilities[assigned].sum())
    tolerance = max(1e-8, float(np.finfo(probabilities.dtype).eps))
    if assigned_sum > 1.0 + tolerance:
        raise ValueError("The sum of assigned probabilities must not exceed 1.")
    result = np.where(assigned, probabilities, 0.0)
    remaining = max(0.0, 1.0 - assigned_sum)
    if remaining > tolerance:
        sizes = np.asarray(nbatch, dtype=np.float64)
        if probabilities.shape != sizes.shape:
            raise ValueError(
                "Sampling probabilities and batch counts must have the same length."
            )
        if not np.all(np.isfinite(sizes)) or np.any(sizes < 0):
            raise ValueError("Batch counts must be finite and non-negative.")
        remaining_size = float(sizes[~assigned].sum())
        if remaining_size <= 0:
            raise ValueError(
                "The remaining probability requires at least one unassigned, "
                "nonempty dataset."
            )
        result[~assigned] = remaining * sizes[~assigned] / remaining_size
    if result.size == 0 or result.sum() <= 0:
        raise ValueError("Sampling probabilities must contain a positive entry.")
    return result / result.sum()


def prob_sys_size_ext(
    keywords: str, nsystems: int, nbatch: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Distribute each configured block's weight by its system sizes."""
    blocks = [part.split(":") for part in keywords.split(";")[1:]]
    weights = np.asarray([float(block[2]) for block in blocks])
    if np.any(weights < 0):
        raise ValueError("The weight of a block must be non-negative.")
    block_probs = weights / weights.sum()
    sys_probs = np.zeros(nsystems, dtype=np.float64)
    sizes = np.asarray(nbatch, dtype=np.float64)
    for block, probability in zip(blocks, block_probs, strict=True):
        start, end = int(block[0]), int(block[1])
        block_sizes = sizes[start:end]
        sys_probs[start:end] = block_sizes / block_sizes.sum() * probability
    return sys_probs


def uniform_sampling_weights(batch_nframes: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return inverse batch sizes, excluding streams that supply no frames."""
    sizes = np.asarray(batch_nframes, dtype=np.float64)
    return np.divide(1.0, sizes, out=np.zeros_like(sizes), where=sizes > 0)


def system_probabilities(
    nbatches: Sequence[int] | np.ndarray,
    *,
    sys_probs: Sequence[float] | None = None,
    auto_prob: str = "prob_sys_size",
    batch_nframes: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Resolve batch probabilities, correcting uniform sampling for frame counts.

    ``batch_nframes`` gives the mean frames per batch of each native stream.
    Its reciprocal makes ``prob_uniform`` allocate equal sampled frame shares
    rather than equal batch counts. Without batching metadata, every draw is
    treated as one frame. Explicit ``sys_probs`` remain batch probabilities.
    """
    nsystems = len(nbatches)
    if nsystems == 0:
        raise ValueError("No systems provided.")
    if sys_probs is not None:
        return process_sys_probs(sys_probs, nbatches)
    if auto_prob == "prob_uniform":
        sizes = (
            np.ones(nsystems, dtype=np.float64)
            if batch_nframes is None
            else batch_nframes
        )
        weights = uniform_sampling_weights(sizes)
        return group_probabilities(weights, [None] * nsystems)
    if auto_prob == "prob_sys_size":
        auto_prob = f"prob_sys_size;0:{nsystems}:1.0"
    if not auto_prob.startswith("prob_sys_size;"):
        raise RuntimeError(f"Unknown auto prob style: {auto_prob}")
    return prob_sys_size_ext(auto_prob, nsystems, nbatches)


def group_probabilities(
    sizes: Sequence[float] | np.ndarray, probabilities: Sequence[float | None]
) -> np.ndarray:
    """Assign group probabilities, sharing any remainder by group size."""
    if len(sizes) != len(probabilities):
        raise ValueError("Group sizes and probabilities must have the same length.")
    if any(
        probability is not None and probability < 0 for probability in probabilities
    ):
        raise ValueError("A group's prob must be non-negative or omitted.")
    resolved = process_sys_probs(
        np.asarray(
            [
                -1.0 if probability is None else probability
                for probability in probabilities
            ],
            dtype=np.float64,
        ),
        sizes,
    )
    if np.any((np.asarray(sizes) == 0) & (resolved > 0)):
        raise ValueError("A data group with positive probability must contain batches.")
    return resolved


def data_child_seeds(seed: int | None, count: int) -> list[int]:
    """Derive independent selection streams for nodes in a dataset hierarchy."""
    if seed is None:
        seed = int(dp_random.choice(2**32))
    return [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(seed).spawn(count)
    ]


def global_batch_counts(
    frame_counts: Sequence[int], batch_sizes: Sequence[int]
) -> list[int]:
    """Count source batches before distributed sampling and rank-local padding."""
    return [
        (frames + batch_size - 1) // batch_size
        for frames, batch_size in zip(frame_counts, batch_sizes, strict=True)
    ]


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


def compute_total_numb_batch(
    numb_batches: Iterable[int],
    sampler_weights: np.ndarray,
) -> int:
    """Compute total number of batches considering sampler weights.

    Parameters
    ----------
    numb_batches : Iterable[int]
        Number of batches for each data system.
    sampler_weights : np.ndarray
        Sampling weights for each data system.

    Returns
    -------
    int
        Total number of batches.

    Raises
    ------
    ValueError
        If input validation fails.
    """
    weights = np.asarray(sampler_weights, dtype=np.float64)
    if weights.ndim != 1:
        raise ValueError("Sampler weights must be 1D.")
    if weights.size == 0:
        raise ValueError("Sampler weights are empty.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("Sampler weights must be finite.")
    if np.any(weights < 0.0):
        raise ValueError("Sampler weights must be non-negative.")
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0:
        raise ValueError("Sampler weights must sum to a positive value.")
    probs = weights / weight_sum
    nbatches = np.asarray(numb_batches, dtype=np.float64)
    if nbatches.ndim != 1:
        raise ValueError("Number of batches must be 1D.")
    if nbatches.size == 0:
        raise ValueError("Number of batches is empty.")
    if not np.all(np.isfinite(nbatches)):
        raise ValueError("Number of batches must be finite.")
    if np.any(nbatches < 0.0):
        raise ValueError("Number of batches must be non-negative.")
    if nbatches.shape[0] != probs.shape[0]:
        raise ValueError("Number of batches and sampler weights must match.")
    valid = probs > 0.0
    if not np.any(valid):
        raise ValueError(
            "Sampler probabilities must contain at least one positive entry."
        )
    return int(np.ceil(np.max(nbatches[valid] / probs[valid])))


def get_training_data_size(training_data: object) -> int:
    """Return native data size for default multi-task weights.

    A data adapter may expose a size distinct from its batch/statistics system
    count. This preserves the PyTorch convention of counting NumPy/HDF5
    systems and retained LMDB frames, including within composed datasets.
    """
    get_size = getattr(training_data, "get_model_sampling_size", None)
    if get_size is not None:
        return int(get_size())
    if hasattr(training_data, "get_nsystems"):
        return int(training_data.get_nsystems())
    if not isinstance(training_data, Sized):
        return 1
    return len(training_data)
