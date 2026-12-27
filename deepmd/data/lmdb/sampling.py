# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampling probabilities, batch budgets and deterministic rank partitions."""

import logging
import math
from collections.abc import (
    Iterator,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    overload,
)

import numpy as np

if TYPE_CHECKING:
    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )

log = logging.getLogger(__name__)


def compute_block_targets(
    auto_prob_style: str,
    nsystems: int,
    system_nframes: list[int],
) -> list[tuple[list[int], int]]:
    """Compute target frame count per block from auto_prob config.

    Uniform sampling assigns each retained system the rounded-up mean frame
    count. With ``N`` retained frames and ``M`` nonempty systems, the sampled
    pass contains ``M * ceil(N / M)`` frames, fewer than ``N + M``.
    Custom block rules use ``prob_sys_size_ext`` and the non-shrinking
    ``max(frames / probability)`` strategy.

    Parameters
    ----------
    auto_prob_style : str
        e.g. ``"prob_sys_size;0:3:0.5;3:10:0.5"``
    nsystems : int
        Total number of systems in the LMDB.
    system_nframes : list[int]
        Number of frames per system.

    Returns
    -------
    list[tuple[list[int], int]]
        Each element is ``(system_indices_in_block, target_frame_count)``.
        Returns an empty list if no resampling is needed (all targets == actual).
    """
    from deepmd.data.sampling import (
        prob_sys_size_ext,
    )

    if auto_prob_style == "prob_uniform":
        retained = [index for index, count in enumerate(system_nframes) if count > 0]
        if not retained:
            return []
        target = (sum(system_nframes) + len(retained) - 1) // len(retained)
        if all(system_nframes[index] == target for index in retained):
            return []
        return [([index], target) for index in retained]

    # Parse block definitions from the auto_prob string
    # Format: "prob_sys_size;stt:end:weight;stt:end:weight;..."
    block_str = auto_prob_style.split(";")[1:]
    blocks: list[tuple[int, int, float]] = []
    for part in block_str:
        stt, end, weight = part.split(":")
        blocks.append((int(stt), int(end), float(weight)))

    # A bare ``prob_sys_size`` names no blocks: it asks for a probability
    # proportional to system size, which is what sampling the merged frames
    # uniformly already gives. There is nothing to reweight.
    if not blocks:
        return []

    # Drop blocks that retain zero frames (can happen when ``filter:N``
    # eliminates every system in a block). prob_sys_size_ext's per-block
    # ``nbatch_block / sum(nbatch_block)`` would otherwise propagate NaN
    # when the whole block sums to zero. An all-zero dataset yields no
    # targets at all.
    nonempty = [
        (stt, end, weight)
        for stt, end, weight in blocks
        if sum(system_nframes[stt:end]) > 0
    ]
    if not nonempty:
        log.info(
            "compute_block_targets: every block of "
            f"{auto_prob_style!r} is empty; the dataset retains no frames in "
            "any of them, so no reweighting is applied."
        )
        return []
    if len(nonempty) < len(blocks):
        # Rewriting auto_prob_style silently re-normalises the remaining
        # weights so they sum to 1.0 — e.g. ``0:3:0.8;3:10:0.2`` with block
        # ``0:3`` empty becomes effectively weight 1.0 on block ``3:10``.
        # Surface this reweighting so operators can correlate it with the
        # preceding ``filter:N`` log line.
        dropped = [
            f"{stt}:{end}:{weight}"
            for (stt, end, weight) in blocks
            if (stt, end, weight) not in nonempty
        ]
        log.info(
            "compute_block_targets: dropping empty blocks (all systems have "
            f"0 frames, likely after filter:N): {dropped}. Remaining block "
            "weights will be renormalised to sum to 1.0."
        )
        auto_prob_style = "prob_sys_size;" + ";".join(
            f"{stt}:{end}:{weight}" for stt, end, weight in nonempty
        )
        blocks = nonempty

    # Compute per-system probabilities using the standard function
    sys_probs = prob_sys_size_ext(auto_prob_style, nsystems, system_nframes)

    # Group systems by block, compute block-level frames and prob
    block_info: list[tuple[list[int], int, float]] = []  # (sys_ids, frames, prob)
    for stt, end, _weight in blocks:
        sys_ids = list(range(stt, end))
        block_frames = sum(system_nframes[i] for i in sys_ids)
        block_prob = sum(sys_probs[i] for i in sys_ids)
        block_info.append((sys_ids, block_frames, block_prob))

    # Step 1-2: total_target = ceil(max(block_frames / block_prob))
    ratios = []
    for sys_ids, block_frames, block_prob in block_info:
        if block_prob > 0:
            ratios.append(block_frames / block_prob)
        else:
            ratios.append(0.0)
    total_target = math.ceil(max(ratios)) if ratios else 0

    # Step 3: per-block target = round(total_target * block_prob)
    result: list[tuple[list[int], int]] = []
    needs_expansion = False
    for sys_ids, block_frames, block_prob in block_info:
        target = round(total_target * block_prob)
        target = max(target, block_frames)  # never shrink
        if target > block_frames:
            needs_expansion = True
        result.append((sys_ids, target))

    if not needs_expansion:
        return []

    return result


def _resample_indices_by_blocks(
    indices: np.ndarray | list[int],
    frame_system_ids: np.ndarray,
    lookup: np.ndarray,
    group_targets: list[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample a homogeneous group's frames to its exact block targets.

    Targets are allocated globally by :func:`_allocate_group_block_targets`.
    A smaller target selects frames without replacement; a larger target
    uses full-copy + remainder sampling.

    Parameters
    ----------
    indices : numpy.ndarray or list[int]
        Frame indices in the current homogeneous group.
    frame_system_ids : np.ndarray
        Per-frame system id for the entire dataset.
    lookup : numpy.ndarray
        System-id to block-index table from :func:`system_block_lookup`.
    group_targets : list[int]
        Exact target for each block in this group.
    rng : np.random.Generator
        RNG for subset and remainder sampling.

    Returns
    -------
    np.ndarray
        Resampled indices with dtype int64.
    """
    idx_arr = np.asarray(indices, dtype=np.int64)
    idx_blks = resolve_frame_blocks(idx_arr, frame_system_ids, lookup)
    sampled_parts: list[np.ndarray] = []

    # Unassigned indices
    unassigned_mask = idx_blks == -1
    if np.any(unassigned_mask):
        sampled_parts.append(idx_arr[unassigned_mask])

    for blk_idx, target in enumerate(group_targets):
        blk_mask = idx_blks == blk_idx
        blk_idxs = idx_arr[blk_mask]
        n_actual = len(blk_idxs)
        if n_actual == 0:
            continue

        if target < n_actual:
            sampled_parts.append(rng.choice(blk_idxs, size=target, replace=False))
            continue

        # Full copies + remainder
        deficit = target - n_actual
        if deficit <= 0:
            sampled_parts.append(blk_idxs)
        else:
            full_copies = deficit // n_actual
            remainder = deficit % n_actual
            # Original + full copies
            if full_copies > 0:
                sampled_parts.append(np.tile(blk_idxs, 1 + full_copies))
            else:
                sampled_parts.append(blk_idxs)
            # Remainder: sample without replacement
            if remainder > 0:
                sampled = rng.choice(blk_idxs, size=remainder, replace=False)
                sampled_parts.append(sampled)

    if sampled_parts:
        return np.concatenate(sampled_parts)
    return np.empty(0, dtype=np.int64)


def collect_lmdb_sampling_groups(
    reader: "LmdbDataReader",
) -> list[tuple[int, np.ndarray]]:
    """Collect atom-count and indexed-label groups for training and statistics.

    Parameters
    ----------
    reader : LmdbDataReader
        Reader whose frame table determines batch compatibility.

    Returns
    -------
    list[tuple[int, numpy.ndarray]]
        Stable ``(nloc, frame indices)`` groups compatible with collation.
    """
    return [
        (nloc, group)
        for nloc in sorted(reader.nloc_groups)
        for group in reader.availability_groups(reader.nloc_groups[nloc])
    ]


def _collect_batch_groups(reader: "LmdbDataReader") -> list[np.ndarray]:
    """Collect the groups a training batch may be drawn from.

    A group is the largest set of frames one batch may span. Atom count
    partitions the frames in every mode but ``mix:N``, whose decoded batch
    accommodates unequal counts and so is bounded only by label availability.

    Parameters
    ----------
    reader : LmdbDataReader
        Reader providing the frame grouping and the batching rule.

    Returns
    -------
    list[numpy.ndarray]
        Frame indices per group, in the stable order shared by iteration and
        length.
    """
    if reader.mixed_nloc:
        return reader.availability_groups(np.arange(len(reader), dtype=np.int64))
    return [indices for _nloc, indices in collect_lmdb_sampling_groups(reader)]


def system_block_lookup(
    block_targets: list[tuple[list[int], int]],
) -> np.ndarray:
    """Build the system-id to block-index lookup a whole group indexes at once.

    The table carries one row beyond the highest system id named by a block,
    holding the "no block" marker. Clamping a system id into the table then
    maps everything a block does not name onto that row, which keeps the
    lookup total without a per-frame membership test.

    Parameters
    ----------
    block_targets : list[tuple[list[int], int]]
        Per-block ``(system_ids, target_frame_count)``.

    Returns
    -------
    numpy.ndarray
        Block index of each system id, ``-1`` where no block names it, with
        shape ``(max_system_id + 2,)``.
    """
    max_sid = max(
        (sid for system_ids, _target in block_targets for sid in system_ids),
        default=-1,
    )
    lookup = np.full(max_sid + 2, -1, dtype=np.int64)
    for block_index, (system_ids, _target) in enumerate(block_targets):
        if system_ids:
            lookup[np.asarray(system_ids, dtype=np.int64)] = block_index
    return lookup


def resolve_frame_blocks(
    indices: np.ndarray | list[int],
    frame_system_ids: np.ndarray,
    lookup: np.ndarray,
) -> np.ndarray:
    """Map each frame of one group to the block it belongs to.

    Parameters
    ----------
    indices : numpy.ndarray or list[int]
        Dataset indices of one group.
    frame_system_ids : numpy.ndarray
        Per-frame system id of the whole dataset. Gathered from, never
        widened: it holds one entry per frame, so converting its dtype would
        copy the entire dataset for the sake of a single group.
    lookup : numpy.ndarray
        System-id to block-index table from :func:`system_block_lookup`.

    Returns
    -------
    numpy.ndarray
        Block index of each frame, ``-1`` where no block claims it.
    """
    sids = np.asarray(frame_system_ids)[np.asarray(indices, dtype=np.int64)]
    return lookup[np.minimum(sids, lookup.size - 1)]


def count_group_blocks(
    indices: np.ndarray | list[int],
    frame_system_ids: np.ndarray,
    lookup: np.ndarray,
    n_blocks: int,
) -> np.ndarray:
    """Count how many of one group's frames fall in each block.

    Parameters
    ----------
    indices : numpy.ndarray or list[int]
        Dataset indices of one group.
    frame_system_ids : numpy.ndarray
        Per-frame system id of the whole dataset.
    lookup : numpy.ndarray
        System-id to block-index table from :func:`system_block_lookup`.
    n_blocks : int
        Number of blocks.

    Returns
    -------
    numpy.ndarray
        Frame count per block, with shape ``(n_blocks,)``. Frames belonging
        to no block are excluded, so the counts need not sum to the group
        size.
    """
    blocks = resolve_frame_blocks(indices, frame_system_ids, lookup)
    # Shift by one so that the "no block" marker lands in bin zero.
    return np.bincount(blocks + 1, minlength=n_blocks + 1)[1:]


def _allocate_group_block_targets(
    groups: list[np.ndarray],
    frame_system_ids: np.ndarray,
    block_targets: list[tuple[list[int], int]],
    rng: np.random.Generator,
) -> list[list[int]]:
    """Allocate every block target exactly across homogeneous groups.

    For expansion, original frames form the non-shrinking baseline. Each block's
    deficit is apportioned by actual group size using the integer largest-
    remainder method. Stable group order breaks equal-remainder ties, which
    keeps distributed ranks deterministic without floating-point rounding.
    A smaller target instead samples group counts from a uniform subset of
    the block's frames, so no small group is permanently excluded by rounding.
    """
    lookup = system_block_lookup(block_targets)
    group_actual = [
        count_group_blocks(
            indices, frame_system_ids, lookup, len(block_targets)
        ).tolist()
        for indices in groups
    ]

    group_targets = [counts.copy() for counts in group_actual]
    for block_index, (_system_ids, block_target) in enumerate(block_targets):
        block_actual = sum(counts[block_index] for counts in group_actual)
        if block_actual == 0:
            if block_target != 0:
                raise ValueError(
                    "Cannot allocate a nonzero auto-probability target to an "
                    f"empty block: target={block_target}, block={block_index}"
                )
            continue

        if block_target < block_actual:
            # Uniform positions in the concatenated groups give the group
            # counts of a global sample without replacement. Sampling within
            # each group then gives every block frame the same inclusion chance.
            stops = np.cumsum(
                [counts[block_index] for counts in group_actual], dtype=np.int64
            )
            positions = rng.choice(block_actual, size=block_target, replace=False)
            sampled_groups = np.searchsorted(stops, positions, side="right")
            counts = np.bincount(sampled_groups, minlength=len(groups))
            for group_index, target in enumerate(counts):
                group_targets[group_index][block_index] = int(target)
            continue

        deficit = block_target - block_actual
        remainders: list[tuple[int, int]] = []
        allocated = 0
        for group_index, counts in enumerate(group_actual):
            actual = counts[block_index]
            quotient, remainder = divmod(deficit * actual, block_actual)
            group_targets[group_index][block_index] += quotient
            allocated += quotient
            if actual > 0:
                remainders.append((remainder, group_index))

        # The largest-remainder method leaves fewer units than nonempty
        # groups, so each selected group receives at most one final unit.
        remainder_units = deficit - allocated
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _remainder, group_index in remainders[:remainder_units]:
            group_targets[group_index][block_index] += 1

    return group_targets


def _chop_same_nloc(
    reader: "LmdbDataReader", indices: Sequence[int]
) -> list[np.ndarray]:
    """Split one homogeneous group into fixed-size batches."""
    batch_size = reader.get_batch_size_for_nloc(int(reader.frame_nlocs[indices[0]]))
    index_array = np.asarray(indices, dtype=np.int64)
    return [
        index_array[start : start + batch_size]
        for start in range(0, len(index_array), batch_size)
    ]


def _chop_mixed_nloc(
    reader: "LmdbDataReader", indices: Sequence[int]
) -> list[np.ndarray]:
    """Split one group into batches under an atom-axis budget.

    ``mix:N`` budgets the length of a batch's atom axis, and the layout the
    batch will be decoded in decides both how that length is measured and the
    order the frames are visited in.

    **Ragged.** The frames are concatenated, so the axis is simply their total
    atom count and nothing is padded. No frame's cost depends on its
    neighbours, so the group is taken in the caller's order, which training has
    already shuffled. Sorting would only make each batch homogeneous in system
    size, correlating the frames of an optimizer step for no gain.

    **Rectangular.** Every frame is padded to the widest one, so the axis is
    ``nframes * max_nloc`` and a batch pays for atoms it does not hold. Sorting
    by atom count is what keeps that overhead small: a batch is then a run of
    frames adjacent in the sorted order, so its padding is bounded by the
    atom-count spread across that run alone. Ties fall back to the caller's
    order, so frames of equal atom count still mix freely across epochs.

    Either way the group is cut only where the next frame would push the axis
    past the budget, which is the fewest batches obtainable **without
    reordering**: a batch's cost does not fall when frames are dropped from its
    front, so a batch that starts later can always extend at least as far as
    one that starts earlier, and by induction on the batch count, cutting as
    late as possible covers the longest prefix for every count.

    Under the rectangular layout the sort is part of the algorithm and the
    result is optimal outright, since an exchange argument turns any packing
    into contiguous runs of the sorted order. Under the ragged layout the order
    is the caller's, so the count is optimal only for that order; reordering
    could pack tighter -- the general problem is bin packing -- and is declined
    to keep the frames of an optimizer step decorrelated in system size.
    Padding, where it exists, is not separately minimized either.

    That the batches are full is what keeps the gradient weighting faithful. A
    batch is one optimizer step; its per-atom loss terms pool over the real
    labels, so a frame's weight there follows its atom count whatever the
    packing, while its frame-level terms (energy, virial) weigh frames equally,
    giving a frame the weight ``1 / k_b``. An atom budget makes ``k_b`` follow
    the atom count, exactly so under the ragged layout and up to the padding
    under the rectangular one, and an under-filled batch raises the weight of
    every frame it holds.

    A frame larger than the budget forms a batch of its own, matching how
    ``max:N`` treats an oversized nloc group.

    Parameters
    ----------
    reader : LmdbDataReader
        Provides the per-frame atom counts, the atom budget and the layout.
    indices : Sequence[int]
        Dataset indices of one group.

    Returns
    -------
    list[np.ndarray]
        Batch slices sharing one contiguous index array.
    """
    budget = reader.atom_budget
    if budget is None:
        raise ValueError("mixed-nloc batching requires a batch_size of 'mix:N'")

    index_array = np.asarray(indices, dtype=np.int64)
    # Gathered, not widened: the atom counts are one entry per frame, so a
    # dtype conversion here would copy the whole dataset for one group.
    nloc_array = reader.frame_nlocs[index_array]
    batches: list[np.ndarray] = []
    if reader.ragged_batches:
        # Prefix sums make each greedy boundary a binary search instead of a
        # Python operation for every frame. An oversized frame advances the
        # boundary by one and remains a batch of its own.
        prefix = np.empty(len(nloc_array) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(nloc_array, dtype=np.int64, out=prefix[1:])
        start = 0
        while start < len(index_array):
            stop = max(
                start + 1,
                int(np.searchsorted(prefix, prefix[start] + budget, side="right")) - 1,
            )
            batches.append(index_array[start:stop])
            start = stop
        return batches

    order = np.argsort(nloc_array, kind="stable")
    index_array, nloc_array = index_array[order], nloc_array[order]
    batch_start = 0
    for position, nloc in enumerate(nloc_array.tolist()):
        count = position - batch_start + 1
        # Length of the atom axis this run would occupy once decoded. Under the
        # rectangular layout the ascending sort makes the current frame the
        # widest, so it alone sets the padded width.
        if count > 1 and count * nloc > budget:
            batches.append(index_array[batch_start:position])
            batch_start = position
    batches.append(index_array[batch_start:])
    return batches


class _LmdbBatchPlan(Sequence[list[int]]):
    """Indexed batch views without retaining Python objects for every frame.

    The integer payload is held by NumPy arrays. A batch becomes a Python list
    only when accessed or yielded, keeping the decoder and PyTorch sampler
    contracts while avoiding an epoch-sized cyclic-GC traversal. Slices and
    distributed selections share the same arrays and only select batch IDs.
    """

    def __init__(
        self,
        batches: Sequence[np.ndarray],
        order: np.ndarray | None = None,
    ) -> None:
        self._batches = tuple(batches)
        self._order = (
            np.arange(len(self._batches), dtype=np.int64) if order is None else order
        )

    def __len__(self) -> int:
        return len(self._order)

    @overload
    def __getitem__(self, index: int) -> list[int]: ...

    @overload
    def __getitem__(self, index: slice) -> "_LmdbBatchPlan": ...

    def __getitem__(self, index: int | slice) -> "list[int] | _LmdbBatchPlan":
        if isinstance(index, slice):
            return self.take(index)
        return self._batches[int(self._order[index])].tolist()

    def __iter__(self) -> Iterator[list[int]]:
        for index in self._order:
            yield self._batches[int(index)].tolist()

    def frame_counts(self) -> np.ndarray:
        """Return ordered frame counts without materializing frame-index lists."""
        counts = np.fromiter((len(batch) for batch in self._batches), dtype=np.float64)
        return counts[self._order]

    def take(self, index: np.ndarray | slice) -> "_LmdbBatchPlan":
        """Select batch IDs without materializing their frame indices."""
        return _LmdbBatchPlan(self._batches, self._order[index])


def _build_all_batches(
    reader: "LmdbDataReader",
    shuffle: bool,
    rng: np.random.Generator,
    block_targets: list[tuple[list[int], int]] | None = None,
) -> _LmdbBatchPlan:
    """Build the batches of one pass over the dataset.

    Groups are chopped into batches, then interleaved round-robin so that
    consecutive batches come from different groups. Under ``mix:N`` a batch
    also spans several atom counts; every other mode keeps it uniform.

    Parameters
    ----------
    reader : LmdbDataReader
        Provides the frame grouping and the batching rule.
    shuffle : bool
        Whether to shuffle indices within each group and shuffle the final
        batch order.
    rng : np.random.Generator
        Random number generator (deterministic for reproducibility).
    block_targets : list[tuple[list[int], int]] or None
        Per-block (system_ids, target_frame_count) from compute_block_targets.
        When provided, each block is resampled to its target frame count.

    Returns
    -------
    _LmdbBatchPlan
        An indexed pass yielding one list of dataset indices per batch.
    """
    groups = _collect_batch_groups(reader)
    chop = _chop_mixed_nloc if reader.mixed_nloc else _chop_same_nloc

    # Build per-group batches
    group_batches: list[list[np.ndarray]] = []

    # Pre-compute expensive objects once (avoids O(N) work per nloc group)
    sid_arr: np.ndarray | None = None
    sid_to_blk_arr: np.ndarray | None = None
    group_block_targets: list[list[int]] | None = None
    if block_targets and reader.frame_system_ids is not None:
        sid_arr = reader.frame_system_ids
        group_block_targets = _allocate_group_block_targets(
            groups, sid_arr, block_targets, rng
        )
        sid_to_blk_arr = system_block_lookup(block_targets)

    for group_index, original_indices in enumerate(groups):
        indices = original_indices
        # Resample each group independently using targets that were allocated
        # globally, so that a block's total size is preserved exactly.
        if block_targets and sid_arr is not None and group_block_targets is not None:
            indices = _resample_indices_by_blocks(
                indices,
                sid_arr,
                sid_to_blk_arr,
                group_block_targets[group_index],
                rng,
            )
        if shuffle:
            # ``permutation`` returns a copy, which matters because a group
            # may alias one of the reader's own index tables.
            indices = rng.permutation(indices)
        group_batches.append(chop(reader, indices) if len(indices) else [])

    # Interleave groups round-robin
    all_batches: list[np.ndarray] = []
    max_len = max(len(gb) for gb in group_batches) if group_batches else 0
    for i in range(max_len):
        for gb in group_batches:
            if i < len(gb):
                all_batches.append(gb[i])

    # Optionally shuffle the interleaved order
    if shuffle:
        rng.shuffle(all_batches)

    return _LmdbBatchPlan(all_batches)


class LmdbBatchSampler:
    """Batch sampler over an LMDB, grouped by atom count.

    Atom count is handled by the reader's batching rule: all rules but
    ``mix:N`` keep a batch uniform in atom count, while ``mix:N`` fills
    batches to the atom budget its decoded layout is measured against.
    Groups are interleaved round-robin and the batch order is then shuffled,
    so training sees a varied mix.

    Optional tracked labels subdivide these groups when a bounded probe
    detects mixed presence. Default-backed and derived fields may mix freely;
    mandatory fields fail when an unavailable frame is decoded.

    The sampler serves one pass at a time, drawn from ``seed + epoch``. The
    pending pass is materialized before it is served, which is what lets
    ``__len__`` report exactly what ``__iter__`` will yield: under ``mix:N``
    the batch count follows the shuffle, because batches are filled to an atom
    budget rather than to a fixed frame count. Serving a pass advances the
    epoch, so a caller that just re-iterates sees a different shuffle every
    time, and :meth:`set_epoch` repositions that progression for a caller --
    a distributed run, a resumed one -- that needs to name the pass instead.

    Parameters
    ----------
    reader : LmdbDataReader
        The dataset reader providing the frame grouping and batching rule.
    shuffle : bool
        Whether to shuffle within each group and shuffle the batch order.
    seed : int or None
        Random seed for reproducibility.
    block_targets : list[tuple[list[int], int]] or None
        Per-block resampling targets from compute_block_targets.
    pad_to_multiple : int, default=1
        Repeat the first batches after shuffling until the pass length is a
        multiple of this value. Consecutive groups then stay within one epoch.
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        shuffle: bool = True,
        seed: int | None = None,
        block_targets: list[tuple[list[int], int]] | None = None,
        pad_to_multiple: int = 1,
    ) -> None:
        if pad_to_multiple < 1:
            raise ValueError("pad_to_multiple must be a positive integer")
        self._reader = reader
        self._shuffle = shuffle
        self._configured_seed = seed
        # Draw entropy once, not once per epoch, so even an unseeded run can
        # reconstruct its next pass from a compact checkpoint.
        self._seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        self._epoch = 0
        self._block_targets = block_targets
        self._pad_to_multiple = pad_to_multiple
        self._world_size = 1
        self._rank = 0
        self._global: _LmdbBatchPlan | None = None
        self._batches: _LmdbBatchPlan | None = None
        self._batch_frame_counts: np.ndarray | None = None
        self._data_requirements_revision = -1
        self._ragged_batches: bool | None = None

    def batches(self) -> _LmdbBatchPlan:
        """Return the indexed batches of the pending pass, building it if needed.

        Returns
        -------
        Sequence[list[int]]
            Dataset indices grouped into batches. Each batch is materialized
            on access; changing that list does not alter the cached pass.
        """
        revision = self._reader.data_requirements_revision
        ragged = self._reader.mixed_nloc and self._reader.ragged_batches
        if (
            self._batches is None
            or self._data_requirements_revision != revision
            or self._ragged_batches != ragged
        ):
            self._global = _build_all_batches(
                self._reader,
                self._shuffle,
                np.random.default_rng(self._seed + self._epoch),
                self._block_targets,
            )
            self._batches = self._partition_batches(self._global)
            self._data_requirements_revision = revision
            self._ragged_batches = ragged
            self._batch_frame_counts = None
        return self._batches

    def _partition_batches(self, all_batches: _LmdbBatchPlan) -> _LmdbBatchPlan:
        """Pad with the first batches, then take this rank's strided share."""
        count = len(all_batches)
        multiple = self._world_size * self._pad_to_multiple
        if not count or multiple == 1:
            return all_batches
        padded = ((count + multiple - 1) // multiple) * multiple
        if padded == count:
            return all_batches[self._rank :: self._world_size]
        selected = np.arange(self._rank, padded, self._world_size, dtype=np.int64)
        return all_batches.take(selected % count)

    def set_seed(self, seed: int) -> None:
        """Restore the effective seed, invalidating any cached pass."""
        if seed != self._seed:
            self._seed = seed
            self._batches = None
            self._global = None

    def set_epoch(self, epoch: int) -> None:
        """Select the pass to serve, discarding any pass still pending.

        Parameters
        ----------
        epoch : int
            Zero-based training epoch.
        """
        if epoch != self._epoch:
            self._epoch = epoch
            self._batches = None
            self._global = None

    def __iter__(self) -> Iterator[list[int]]:
        """Yield the pending pass, and move the epoch on to its successor."""
        batches = self.batches()
        self.set_epoch(self._epoch + 1)
        yield from batches

    def __len__(self) -> int:
        """Number of batches the pending pass holds."""
        return len(self.batches())

    def batch_frame_counts(self) -> np.ndarray:
        """Return the number of frames in each pending optimizer batch."""
        batches = self.batches()
        if self._batch_frame_counts is None:
            self._batch_frame_counts = batches.frame_counts()
        return self._batch_frame_counts

    @property
    def total_batches(self) -> int:
        """Number of batches the pending pass holds over the whole dataset.

        The same count as ``len(self)`` here, and the two part company only in
        the distributed sampler, so a caller after a global figure need not
        know which of the two it holds.
        """
        return len(self)


class DistributedLmdbBatchSampler(LmdbBatchSampler):
    """Distributed wrapper for LMDB batch sampling.

    All ranks build the same deterministic global batch list (using
    ``seed + epoch``). The list is padded deterministically when its length is
    not divisible by the number of ranks, then each rank takes a strided
    subset via :meth:`_partition_batches`. This keeps every rank on the same
    sampler epoch while duplicating at most ``world_size - 1`` batches when
    ``pad_to_multiple=1``. Larger multiples pad complete groups on every rank.

    Override :meth:`_partition_batches` for custom load-balancing strategies.
    The default uses strided partitioning which gives good nloc diversity per
    rank.

    Parameters
    ----------
    reader : LmdbDataReader
        The dataset reader providing the frame grouping and batching rule.
    rank : int
        Rank of the current process.
    world_size : int
        Total number of processes.
    shuffle : bool
        Whether to shuffle batches.
    seed : int or None
        Base seed for deterministic RNG. All ranks must use the same seed.
    block_targets : list[tuple[list[int], int]] or None
        Per-block resampling targets from compute_block_targets.
    pad_to_multiple : int, default=1
        Ensure each rank has this multiple of batches per pass by repeating
        batches from the beginning of the shared shuffled order.
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        rank: int,
        world_size: int,
        shuffle: bool = True,
        seed: int | None = None,
        block_targets: list[tuple[list[int], int]] | None = None,
        pad_to_multiple: int = 1,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError(f"LMDB rank {rank} is outside [0, {world_size})")
        # Unseeded distributed ranks must still build the same global plan.
        super().__init__(reader, shuffle, seed or 0, block_targets, pad_to_multiple)
        self._configured_seed = seed
        self._rank = rank
        self._world_size = world_size

    def __iter__(self) -> Iterator[list[int]]:
        """Distributed callers select the epoch explicitly on every rank."""
        yield from self.batches()

    def batch_frame_counts(self) -> np.ndarray:
        """Return rank-averaged frame counts for each pending optimizer step.

        Padding matches the strided partition, so every rank obtains identical
        source-selection weights even when their local batch sizes differ.
        Custom partitioning strategies must provide their corresponding
        rank-averaged counts when used with uniform source sampling.
        """
        self.batches()
        if self._batch_frame_counts is None:
            assert self._global is not None
            counts = self._global.frame_counts()
            self._batch_frame_counts = (
                np.resize(counts, len(self) * self._world_size)
                .reshape(-1, self._world_size)
                .mean(axis=1)
                if counts.size
                else counts
            )
        return self._batch_frame_counts

    @property
    def total_batches(self) -> int:
        """Number of batches one full pass holds, before the per-rank split."""
        self.batches()
        assert self._global is not None
        return len(self._global)

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size
