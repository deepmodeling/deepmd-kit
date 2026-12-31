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
    assigned_sum = math.fsum(probabilities[assigned])
    precision = float(np.finfo(probabilities.dtype).eps)
    tolerance = max(1e-8, precision)
    if assigned_sum > 1.0 + tolerance:
        raise ValueError("The sum of assigned probabilities must not exceed 1.")
    result = np.where(assigned, probabilities, 0.0)
    remaining = max(0.0, 1.0 - assigned_sum)
    # A rounded sum just below one can create a spurious sampled source
    # whose reciprocal probability dominates the entire epoch. Check the
    # round-trip decimals only at this boundary, preserving explicit weights.
    if 0 < remaining <= precision and not assigned.all():
        if sum(Fraction(str(p)) for p in probabilities[assigned]) >= 1:
            remaining = 0.0
    if remaining > 0 and (remaining > tolerance or not assigned.all()):
        sizes = np.asarray(nbatch, dtype=np.float64)
        if probabilities.shape != sizes.shape:
            raise ValueError(
                "Sampling probabilities and batch counts must have the same length."
            )
        if not np.all(np.isfinite(sizes)) or np.any(sizes < 0):
            raise ValueError("Batch counts must be finite and non-negative.")
        remaining_size = float(sizes[~assigned].sum())
        if remaining_size > 0:
            result[~assigned] = remaining * sizes[~assigned] / remaining_size
        elif remaining > tolerance:
            raise ValueError(
                "The remaining probability requires at least one unassigned, "
                "nonempty dataset."
            )
    total = math.fsum(result)
    if total <= 0:
        raise ValueError("Sampling probabilities must contain a positive entry.")
    # Preserve absolute probabilities that already sum to one at input
    # precision. Renormalizing them can move an exact draw boundary.
    return result if abs(total - 1.0) <= precision else result / total


def block_probabilities(
    auto_prob: str,
    sizes: Sequence[int] | np.ndarray,
    *,
    system_ids: np.ndarray | None = None,
    nsystems: int | None = None,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Distribute block weights over systems in their original index order.

    Array readers count batches. LMDB readers count retained frames in
    a compact table indexed by the sorted original system IDs. Empty blocks receive
    no weight. The remaining half-open ranges share unit probability.
    """
    style, *specs = auto_prob.split(";")
    if style != "prob_sys_size":
        raise RuntimeError(f"Unknown auto prob style: {auto_prob}")
    counts = np.asarray(sizes, dtype=np.float64)
    if not specs:
        total = counts.sum()
        if not total:
            return [], np.zeros_like(counts)
        return [(0, len(counts))], counts / total

    blocks = []
    weights = []
    empty = []
    extent = len(counts) if nsystems is None else nsystems
    ranges = []
    for spec in specs:
        first, last, value = spec.split(":")
        start, end, weight = int(first), int(last), float(value)
        if not 0 <= start < end <= extent:
            raise ValueError(
                f"Expected a nonempty system range within [0, {extent}), got {spec!r}."
            )
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(
                f"Expected a finite non-negative block weight, got {spec!r}."
            )
        ranges.append((start, end))
        if system_ids is not None:
            start, end = np.searchsorted(system_ids, [start, end]).tolist()
        if not counts[start:end].any():
            empty.append(spec)
            continue
        blocks.append((start, end))
        weights.append(weight)
    # Empty and filtered ranges still participate in overlap checks.
    previous = 0
    for start, end in sorted(ranges):
        if start < previous:
            raise ValueError(
                f"Overlapping sampling block [{start}, {end}) in {auto_prob!r}."
            )
        previous = end
    if empty:
        log.info("Ignoring empty blocks %s when normalizing sampling weights.", empty)
    probabilities = np.zeros(len(counts), dtype=np.float64)
    if not blocks:
        return [], probabilities
    mass = np.asarray(weights, dtype=np.float64)
    if not mass.any():
        raise ValueError("At least one nonempty sampling block needs positive weight.")
    for (start, end), probability in zip(blocks, mass / mass.sum(), strict=True):
        sizes_in_block = counts[start:end]
        probabilities[start:end] = sizes_in_block / sizes_in_block.sum() * probability
    return blocks, probabilities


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
            else batch_nframes
        )
        weights = uniform_sampling_weights(sizes)
        return group_probabilities(weights, [None] * nsystems)
    _, probabilities = block_probabilities(auto_prob, nbatches)
    return probabilities


def group_probabilities(
    sizes: Sequence[float] | np.ndarray, probabilities: Sequence[float | None]
) -> np.ndarray:
    """Assign group probabilities, sharing any remainder by group size."""
    if len(sizes) != len(probabilities):
        raise ValueError("Group sizes and probabilities must have the same length.")
    weights = []
    for index, probability in enumerate(probabilities):
        if probability is None:
            weights.append(-1.0)
            continue
        if not is_finite_number(probability) or probability < 0:
            raise ValueError(
                f"Data group {index} prob must be finite and non-negative "
                f"or omitted, got {probability!r}."
            )
        # Group probabilities are stored as doubles. Preserve the round-trip
        # decimal of lower-precision inputs before combining them with -1.0.
        if isinstance(probability, np.floating):
            probability = float(str(probability))
        weights.append(probability)
    resolved = process_sys_probs(weights, sizes)
    if np.any((np.asarray(sizes) == 0) & (resolved > 0)):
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
    numb_batches: Sequence[float] | np.ndarray,
    sampler_weights: np.ndarray,
) -> int:
    """Compute the draw count needed to cover every sampled system in expectation.

    Normalize the weights to probabilities p and return
    ``ceil(max(numb_batches[i] / p[i]))`` over positive probabilities.
    Training epochs use the possibly fractional workload per rank. A reader
    pass counts actual local draws, including copies and short batches.
    """
    supplied = np.asarray(sampler_weights)
    weights = supplied.astype(np.float64, copy=False)
    if weights.ndim != 1:
        raise ValueError("Sampler weights must be 1D.")
    if weights.size == 0:
        raise ValueError("Sampler weights are empty.")
    if not np.all(np.isfinite(weights)):
        raise ValueError("Sampler weights must be finite.")
    if np.any(weights < 0.0):
        raise ValueError("Sampler weights must be non-negative.")
    weight_sum = math.fsum(weights)
    if weight_sum <= 0.0:
        raise ValueError("Sampler weights must sum to a positive value.")
    # A short decimal probability such as 0.57 can straddle an integer draw
    # boundary after conversion to float32. Recover the round-trip decimals
    # only when they form a complete distribution. For rounded fractions
    # such as float32 thirds, normalization must retain the original ratio.
    if supplied.dtype.kind == "f" and supplied.dtype.itemsize < weights.dtype.itemsize:
        decimal = supplied.astype(str).astype(np.float64)
        decimal_sum = math.fsum(decimal)
        if abs(decimal_sum - 1.0) <= np.finfo(np.float64).eps:
            weights, weight_sum = decimal, decimal_sum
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
    work = nbatches[valid]
    if len(work) == 1:
        return math.ceil(work[0])
    total = math.fsum(work)
    # For size-proportional sampling every stream takes the same number
    # of draws in expectation. Dividing back by a rounded probability can
    # put that integer just above the boundary for the next draw.
    if total and np.allclose(
        probs[valid], work / total, rtol=4 * np.finfo(np.float64).eps, atol=0
    ):
        # Per-rank workloads can each carry a division rounding error.
        nearest = round(total)
        if nearest and abs(total - nearest) <= math.ulp(total):
            return nearest
        return math.ceil(total)
    # Division can round in either direction at an integer boundary.
    # For example, 57 / 0.57 rounds above 100.
    shares = probs[valid]
    draws = np.max(work / shares)
    candidate = math.floor(draws)
    if not candidate:
        return math.ceil(draws)
    covered = np.all(work / candidate <= shares)
    return candidate if covered else candidate + 1
