# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampling probabilities and frame selection across data formats."""

import logging
import math
import os
from collections.abc import (
    Sequence,
)
from fractions import (
    Fraction,
)

import numpy as np

from deepmd import (
    sampling_rng,
)
from deepmd.numeric import (
    is_finite_number,
)

log = logging.getLogger(__name__)


def _shares(weights: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """Normalize a positive total without rounding any component."""
    total = sum(weights)
    if total <= 0:
        raise ValueError("Sampler weights must sum to a positive value.")
    return tuple(weight / total for weight in weights)


def _assign_shares(
    sizes: Sequence[int | Fraction],
    probabilities: Sequence[float | None],
) -> tuple[Fraction, ...]:
    """Apportion unassigned mass according to nominal source sizes.

    Budgets depend on decimal shares, including their remainder. Rounding
    to a binary threshold before subtracting or multiplying can add a whole
    batch when the requested coverage is an integer.
    """
    if len(sizes) != len(probabilities):
        raise ValueError("Group sizes and probabilities must have the same length.")
    assigned = [Fraction(0) if p is None else Fraction(str(p)) for p in probabilities]
    unassigned = [i for i, value in enumerate(probabilities) if value is None]
    remaining = 1 - sum(assigned)
    known = np.asarray([p for p in probabilities if p is not None])
    tolerance = float(np.finfo(known.dtype).eps) if known.dtype.kind == "f" else 0.0
    if remaining < -tolerance or any(value > 1 for value in assigned):
        raise ValueError("The sum of assigned probabilities must not exceed 1.")
    # The shortest decimal strings for rounded thirds may sum just below
    # one despite filling the draw interval. A genuine remainder still
    # exists when the input sum is the predecessor of one.
    if remaining and math.fsum(known) >= 1:
        return _shares(
            [
                Fraction(float(p)) if p is not None else Fraction(0)
                for p in probabilities
            ]
        )
    if remaining > 0:
        total_size = sum(sizes[i] for i in unassigned)
        if total_size:
            for i in unassigned:
                assigned[i] = remaining * sizes[i] / total_size
        elif remaining > tolerance:
            raise ValueError(
                "The remaining probability requires at least one unassigned, "
                "nonempty dataset."
            )
    return _shares(assigned)


def process_sys_probs(
    sys_probs: Sequence[float], nbatch: Sequence[int]
) -> tuple[Fraction, ...]:
    """Fill negative system shares in proportion to their batch counts."""
    if not all(is_finite_number(value) for value in sys_probs):
        raise ValueError("Sampling probabilities must be finite real numbers.")
    return _assign_shares(nbatch, [None if value < 0 else value for value in sys_probs])


def sampling_blocks(auto_prob: str) -> list[tuple[int, int, Fraction]]:
    """Parse disjoint weighted ranges before dataset discovery or filtering."""
    style, *specs = auto_prob.split(";")
    if style != "prob_sys_size":
        raise ValueError(f"Unknown auto_prob setting {auto_prob!r}.")
    blocks = []
    for spec in specs:
        try:
            first, last, value = spec.split(":")
            start, end, weight = int(first), int(last), float(value)
        except ValueError as error:
            raise ValueError(
                f"Expected an auto_prob block start:end:weight, got {spec!r}."
            ) from error
        if not 0 <= start < end:
            raise ValueError(f"Expected a nonempty system range, got {spec!r}.")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                f"Expected a finite non-negative block weight, got {spec!r}."
            )
        blocks.append((start, end, Fraction(value)))
    previous = 0
    for start, end, _ in sorted(blocks):
        if start < previous:
            raise ValueError(
                f"Overlapping sampling block [{start}, {end}) in {auto_prob!r}."
            )
        previous = end
    return blocks


def block_probabilities(
    auto_prob: str,
    sizes: Sequence[int] | np.ndarray,
    *,
    system_ids: np.ndarray | None = None,
    nsystems: int | None = None,
) -> list[tuple[int, int, Fraction]]:
    """Distribute block weights over systems in their original index order.

    Array readers count batches. LMDB readers count retained frames in
    a compact table indexed by the sorted original system IDs. Empty blocks receive
    no weight. The remaining half-open ranges share unit probability.
    """
    specs = sampling_blocks(auto_prob)
    counts = np.asarray(sizes, dtype=np.int64)
    if not specs:
        return [(0, len(counts), Fraction(1))] if counts.any() else []

    blocks = []
    weights = []
    empty = []
    extent = len(counts) if nsystems is None else nsystems
    for start, end, weight in specs:
        if end > extent:
            raise ValueError(
                f"Expected a system range within [0, {extent}), got [{start}, {end})."
            )
        original = (start, end)
        if system_ids is not None:
            start, end = np.searchsorted(system_ids, [start, end]).tolist()
        if not counts[start:end].any():
            empty.append(original)
            continue
        blocks.append((start, end))
        weights.append(weight)
    if empty:
        log.info("Ignoring empty blocks %s when normalizing sampling weights.", empty)
    total = sum(weights)
    if blocks and not total:
        raise ValueError("At least one nonempty sampling block needs positive weight.")
    return [
        (start, end, weight / total)
        for (start, end), weight in zip(blocks, weights, strict=True)
    ]


def uniform_sampling_weights(
    batch_nframes: Sequence[int] | np.ndarray,
) -> tuple[Fraction, ...]:
    """Return inverse batch sizes, excluding streams that supply no frames."""
    return tuple(
        Fraction(1, int(size)) if size else Fraction(0) for size in batch_nframes
    )


def system_probabilities(
    nbatches: Sequence[int] | np.ndarray,
    *,
    sys_probs: Sequence[float] | None = None,
    auto_prob: str = "prob_sys_size",
    batch_nframes: Sequence[int] | np.ndarray | None = None,
) -> tuple[Fraction, ...]:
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
        if len(sys_probs) != nsystems:
            raise ValueError(
                f"Expected one sys_probs entry per retained system ({nsystems}), "
                f"got {len(sys_probs)}."
            )
        return process_sys_probs(sys_probs, nbatches)
    if auto_prob == "prob_uniform":
        sizes = (
            np.ones(nsystems, dtype=np.float64)
            if batch_nframes is None
            else np.asarray(batch_nframes)
        )
        if sizes.shape != (nsystems,):
            raise ValueError("Expected one mean batch size per system.")
        weights = uniform_sampling_weights(np.where(np.asarray(nbatches) > 0, sizes, 0))
        return _shares(weights) if any(weights) else weights
    probabilities = [Fraction(0)] * nsystems
    for start, end, share in block_probabilities(auto_prob, nbatches):
        counts = nbatches[start:end]
        total = int(sum(counts))
        probabilities[start:end] = [share * int(count) / total for count in counts]
    return tuple(probabilities)


def group_probabilities(
    sizes: Sequence[int | Fraction], probabilities: Sequence[float | None]
) -> tuple[Fraction, ...]:
    """Assign group probabilities, sharing any remainder by group size."""
    for index, probability in enumerate(probabilities):
        if probability is None:
            continue
        if not is_finite_number(probability) or probability < 0:
            raise ValueError(
                f"Data group {index} prob must be finite and non-negative "
                f"or omitted, got {probability!r}."
            )
    resolved = _assign_shares(sizes, probabilities)
    if any(not size and share for size, share in zip(sizes, resolved, strict=True)):
        raise ValueError("A data group with positive probability must contain batches.")
    return resolved


def data_child_seeds(seed: int | None, count: int) -> list[int]:
    """Derive independent selection streams for nodes in a dataset hierarchy."""
    if not count:
        return []
    if seed is None:
        seed = int(sampling_rng.choice(2**32))
    return [
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in np.random.SeedSequence(seed).spawn(count)
    ]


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


def compute_total_numb_batch(
    numb_batches: Sequence[int | Fraction],
    sampler_weights: Sequence[Fraction],
) -> int:
    """Round the maximum per-source coverage up once, ignoring zero shares."""
    return math.ceil(
        max(
            Fraction(count) / share
            for count, share in zip(numb_batches, sampler_weights, strict=True)
            if share
        )
    )
