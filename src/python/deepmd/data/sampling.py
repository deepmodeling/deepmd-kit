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


def _decimal_distribution(values: np.ndarray) -> np.ndarray | None:
    """Recover decimal shares only if they form a complete distribution.

    Narrow floats can put 57 / 0.57 just above 100. When decimal shares
    do not sum to one, keep the supplied ratios, including the binary
    ratio of rounded thirds.
    """
    shares = [Fraction(str(value)) for value in values]
    if sum(shares) != 1:
        return None
    return np.array(shares, dtype=np.float64)


def normalized_weights(values: np.ndarray) -> np.ndarray:
    """Normalize ratios for double-precision calculations and group draws."""
    if values.dtype.kind == "f" and values.dtype.itemsize < 8:
        decimal = _decimal_distribution(values)
        if decimal is not None:
            return decimal
    weights = values.astype(np.float64, copy=False)
    peak = weights.max(initial=0.0)
    if peak > 1 and peak > np.finfo(np.float64).max / weights.size:
        weights = weights / peak
    total = math.fsum(weights)
    if total <= 0:
        raise ValueError("Sampler weights must sum to a positive value.")
    return weights / total


def _probability_vector(values: Sequence[float | None]) -> np.ndarray:
    """Keep the precision of explicit shares when adding unassigned slots."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iuf" or values.ndim != 1:
            raise ValueError(
                "Sampling probabilities must be one-dimensional real numbers."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Sampling probabilities must be finite.")
        return values if values.dtype.kind == "f" else values.astype(np.float64)
    known = [value for value in values if value is not None and value >= 0]
    dtype = np.asarray(known).dtype
    return np.array(
        [-1.0 if value is None or value < 0 else value for value in values],
        dtype=dtype if dtype.kind == "f" else np.float64,
    )


def process_sys_probs(
    sys_probs: Sequence[float], nbatch: Sequence[int] | np.ndarray
) -> np.ndarray:
    """Fill unspecified probabilities in proportion to the batch counts.

    Non-negative entries specify absolute probabilities. Negative entries
    share the remaining probability in proportion to their batch counts.
    A fully assigned probability vector does not depend on batch counts.
    """
    if not isinstance(sys_probs, np.ndarray) and not all(
        is_finite_number(value) for value in sys_probs
    ):
        raise ValueError("Sampling probabilities must be finite real numbers.")
    return _fill_probabilities(_probability_vector(sys_probs), nbatch)


def _fill_probabilities(
    probabilities: np.ndarray, nbatch: Sequence[float] | np.ndarray
) -> np.ndarray:
    if np.any(probabilities > 1):
        raise ValueError("The sum of assigned probabilities must not exceed 1.")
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
        if _decimal_distribution(probabilities[assigned]) is not None:
            remaining = 0.0
    if remaining > 0 and (remaining > tolerance or not assigned.all()):
        sizes = np.asarray(nbatch, dtype=np.float64)
        if probabilities.shape != sizes.shape:
            raise ValueError(
                "Sampling probabilities and batch counts must have the same length."
            )
        if not np.all(np.isfinite(sizes)) or np.any(sizes < 0):
            raise ValueError("Batch counts must be finite and non-negative.")
        if sizes[~assigned].any():
            result[~assigned] = remaining * normalized_weights(sizes[~assigned])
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


def sampling_blocks(auto_prob: str) -> list[tuple[int, int, float]]:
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
        blocks.append((start, end, weight))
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
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Distribute block weights over systems in their original index order.

    Array readers count batches. LMDB readers count retained frames in
    a compact table indexed by the sorted original system IDs. Empty blocks receive
    no weight. The remaining half-open ranges share unit probability.
    """
    specs = sampling_blocks(auto_prob)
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
    probabilities = np.zeros(len(counts), dtype=np.float64)
    if not blocks:
        return [], probabilities
    mass = np.asarray(weights, dtype=np.float64)
    if not mass.any():
        raise ValueError("At least one nonempty sampling block needs positive weight.")
    for (start, end), probability in zip(blocks, normalized_weights(mass), strict=True):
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
            else np.asarray(batch_nframes)
        )
        if sizes.shape != (nsystems,):
            raise ValueError("Expected one mean batch size per system.")
        weights = uniform_sampling_weights(np.where(np.asarray(nbatches) > 0, sizes, 0))
        return normalized_weights(weights) if weights.any() else weights
    _, probabilities = block_probabilities(auto_prob, nbatches)
    return probabilities


def group_probabilities(
    sizes: Sequence[float] | np.ndarray, probabilities: Sequence[float | None]
) -> np.ndarray:
    """Assign group probabilities, sharing any remainder by group size."""
    if len(sizes) != len(probabilities):
        raise ValueError("Group sizes and probabilities must have the same length.")
    for index, probability in enumerate(probabilities):
        if probability is None:
            continue
        if not is_finite_number(probability) or probability < 0:
            raise ValueError(
                f"Data group {index} prob must be finite and non-negative "
                f"or omitted, got {probability!r}."
            )
    resolved = normalized_weights(
        _fill_probabilities(_probability_vector(probabilities), sizes)
    )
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
    if supplied.ndim != 1:
        raise ValueError("Sampler weights must be 1D.")
    if supplied.size == 0:
        raise ValueError("Sampler weights are empty.")
    if not np.all(np.isfinite(supplied)):
        raise ValueError("Sampler weights must be finite.")
    if np.any(supplied < 0.0):
        raise ValueError("Sampler weights must be non-negative.")
    probs = normalized_weights(supplied)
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
