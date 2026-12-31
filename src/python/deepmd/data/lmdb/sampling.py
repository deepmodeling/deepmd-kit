# SPDX-License-Identifier: LGPL-3.0-or-later
"""Sampling probabilities, batch budgets and deterministic rank partitions."""

import hashlib
import math
from collections.abc import (
    Iterator,
    Sequence,
)
from typing import (
    TYPE_CHECKING,
    Any,
    overload,
)

import msgpack
import numpy as np

from deepmd.data.lmdb.storage import (
    _group_positions_by_value,
)
from deepmd.data.sampling import (
    block_probabilities,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )


def compute_block_targets(
    auto_prob_style: str,
    nsystems: int,
    system_nframes: list[int],
    *,
    system_ids: np.ndarray | None = None,
) -> list[tuple[list[int], int]]:
    """Compute target frame count per block from auto_prob config.

    Uniform sampling assigns each retained system the rounded-up mean frame
    count. With ``N`` retained frames and ``M`` nonempty systems, the sampled
    pass contains ``M * ceil(N / M)`` frames, fewer than ``N + M``.
    For weighted blocks, the largest ratio of frame count to positive
    probability sets the target pass length. Rounding each block's share
    never removes original frames.

    Parameters
    ----------
    auto_prob_style : str
        e.g. ``"prob_sys_size;0:3:0.5;3:10:0.5"``
    nsystems : int
        Total number of systems in the LMDB.
    system_nframes : list[int]
        Number of frames per indexed system.
    system_ids : np.ndarray, optional
        Sorted original IDs for the compact counts. Omit for dense counts.

    Returns
    -------
    list[tuple[list[int], int]]
        Each element is ``(system_indices_in_block, target_frame_count)``.
        Returns an empty list if no resampling is needed (all targets == actual).
    """
    ids = range(nsystems) if system_ids is None else system_ids.tolist()
    if len(system_nframes) != len(ids):
        raise ValueError("Expected one frame count per indexed LMDB system")
    if auto_prob_style == "prob_sys_size":
        return []
    if auto_prob_style == "prob_uniform":
        retained = [index for index, count in enumerate(system_nframes) if count > 0]
        if not retained:
            return []
        target = (sum(system_nframes) + len(retained) - 1) // len(retained)
        if all(system_nframes[index] == target for index in retained):
            return []
        return [([ids[index]], target) for index in retained]

    blocks, probabilities = block_probabilities(
        auto_prob_style, system_nframes, system_ids=system_ids, nsystems=nsystems
    )
    # Sum the per-system probabilities in source order. Taking the normalized
    # block weight directly can round differently at ceil and round boundaries
    # and change the integer quotas of a resumed pass.
    quotas = [
        (start, end, sum(system_nframes[start:end]), sum(probabilities[start:end]))
        for start, end in blocks
    ]
    total = math.ceil(
        max((size / prob for _, _, size, prob in quotas if prob > 0), default=0.0)
    )
    targets = []
    expanded = False
    for start, end, size, probability in quotas:
        if not probability:
            raise ValueError(
                f"LMDB block containing system {ids[start]} needs positive weight "
                "to retain all frames."
            )
        target = max(size, round(total * probability))
        expanded |= target > size
        targets.append((list(ids[start:end]), target))
    return targets if expanded else []


def collect_lmdb_sampling_groups(
    reader: "LmdbDataReader",
) -> list[tuple[int, np.ndarray]]:
    """Collect atom-count and indexed-label groups for training.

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


def _allocate_block(
    counts: list[int], target: int, rng: np.random.Generator
) -> list[int]:
    """Allocate a block quota to its nonempty groups in sampling order."""
    if len(counts) < 2:
        return [target] if counts else []
    total = sum(counts)
    copies, remainder = divmod(target, total)
    quotas = np.asarray(counts, dtype=np.int64) * copies
    if remainder:
        # Sampling positions gives every frame the same inclusion probability
        # across atom counts and label signatures, even when expanding a block.
        positions = rng.choice(total, size=remainder, replace=False)
        selected = np.searchsorted(np.cumsum(counts), positions, side="right")
        quotas += np.bincount(selected, minlength=len(counts))
    return quotas.tolist()


def _resample_groups(
    groups: list[np.ndarray],
    system_ids: np.ndarray,
    retained: np.ndarray,
    targets: list[tuple[list[int], int]],
    rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    """Partition each group once and allocate quotas only where frames exist.

    Quotas are sampled in block order before drawing any frames. The caller
    shuffles one group before requesting the next, fixing the order of RNG
    draws for continuation from a saved epoch seed.
    """
    owners = {
        system: block
        for block, (systems, _) in enumerate(targets)
        for system in systems
    }
    lookup = np.fromiter(
        (owners.get(system, -1) for system in retained),
        dtype=np.int64,
        count=len(retained),
    )

    # A block may span several atom counts and label signatures. Keep each
    # partition in source order, including the unweighted block (-1).
    partitions = []
    members: list[list[int]] = [[] for _ in targets]
    for index, group in enumerate(groups):
        rows = np.searchsorted(retained, system_ids[group])
        positions = _group_positions_by_value(lookup[rows])
        partitions.append(positions)
        for block in positions:
            if block >= 0:
                members[block].append(index)

    quotas: list[dict[int, int]] = [{} for _ in groups]
    for block, (_, target) in enumerate(targets):
        matching = members[block]
        counts = [len(partitions[i][block]) for i in matching]
        if not counts and target:
            raise ValueError(
                f"Cannot assign {target} frames to empty LMDB block {block}"
            )
        for i, count in zip(
            matching, _allocate_block(counts, target, rng), strict=True
        ):
            quotas[i][block] = count

    for group, partition, quota in zip(groups, partitions, quotas, strict=True):
        parts = []
        for block, rows in partition.items():
            indices = group[rows]
            copies, remainder = divmod(quota.get(block, len(rows)), len(rows))
            if copies:
                parts.append(np.tile(indices, copies) if copies > 1 else indices)
            if remainder:
                parts.append(rng.choice(indices, size=remainder, replace=False))
        yield np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _chop_same_nloc(
    reader: "LmdbDataReader", indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Keep frame order and record the end of each homogeneous batch."""
    size = min(
        len(indices),
        reader.get_batch_size_for_nloc(int(reader.frame_nlocs[indices[0]])),
    )
    ends = np.arange(1, 1 + (len(indices) + size - 1) // size, dtype=np.int64) * size
    ends[-1] = len(indices)
    return indices, ends


def _chop_mixed_nloc(
    reader: "LmdbDataReader", indices: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Split one group into batches under an atom-axis budget.

    A ragged batch costs the sum of its atom counts and preserves draw
    order. A rectangular batch costs its length times its largest atom
    count. Stable sorting by atom count limits padding and retains the
    sampled order within ties. A single oversized frame always fits alone.

    For either order the longest feasible prefix minimizes the batch count.
    Removing frames from the front cannot increase the cost of a batch, so
    each greedy boundary reaches at least as far as the corresponding
    boundary of any other partition of the same order.

    Parameters
    ----------
    reader : LmdbDataReader
        Provides the per-frame atom counts, the atom budget and the layout.
    indices : Sequence[int]
        Dataset indices of one group.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Frame indices in batch order and exclusive stops along that axis.
    """
    budget = reader.atom_budget
    if budget is None:
        raise ValueError("mixed-nloc batching requires a batch_size of 'mix:N'")

    index_array = np.asarray(indices, dtype=np.int64)
    # Gathered, not widened: the atom counts are one entry per frame, so a
    # dtype conversion here would copy the whole dataset for one group.
    nloc_array = reader.frame_nlocs[index_array]
    ends = []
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
            ends.append(stop)
            start = stop
        return index_array, np.asarray(ends, dtype=np.int64)

    order = np.argsort(nloc_array, kind="stable")
    index_array, nloc_array = index_array[order], nloc_array[order]
    batch_start = 0
    for position, nloc in enumerate(nloc_array.tolist()):
        count = position - batch_start + 1
        # Length of the atom axis this run would occupy once decoded. Under the
        # rectangular layout the ascending sort makes the current frame the
        # widest, so it alone sets the padded width.
        if count > 1 and count * nloc > budget:
            ends.append(position)
            batch_start = position
    ends.append(len(index_array))
    return index_array, np.asarray(ends, dtype=np.int64)


class _LmdbBatchPlan(Sequence[list[int]]):
    """Indexed batch views without retaining Python objects for every frame.

    The integer payload is held by NumPy arrays. A batch becomes a Python list
    only when accessed or yielded, avoiding an epoch-sized cyclic-GC traversal.
    Slices and distributed selections share the arrays and select batch IDs.
    """

    def __init__(
        self,
        rows: np.ndarray,
        offsets: np.ndarray,
        order: np.ndarray,
    ) -> None:
        self._rows = rows
        self._offsets = offsets
        self._order = order

    def __len__(self) -> int:
        return len(self._order)

    @overload
    def __getitem__(self, index: int) -> list[int]: ...

    @overload
    def __getitem__(self, index: slice) -> "_LmdbBatchPlan": ...

    def __getitem__(self, index: int | slice) -> "list[int] | _LmdbBatchPlan":
        if isinstance(index, slice):
            return _LmdbBatchPlan(self._rows, self._offsets, self._order[index])
        return self._batch(int(self._order[index]))

    def _batch(self, index: int) -> list[int]:
        return self._rows[self._offsets[index] : self._offsets[index + 1]].tolist()

    def __iter__(self) -> Iterator[list[int]]:
        for index in self._order:
            yield self._batch(int(index))

    def frame_counts(self) -> np.ndarray:
        """Return ordered frame counts without materializing frame-index lists."""
        return np.diff(self._offsets)[self._order].astype(np.float64)

    def repeat_to(self, count: int) -> "_LmdbBatchPlan":
        """Repeat batch IDs in pass order while sharing all frame indices."""
        if count == len(self):
            return self
        return _LmdbBatchPlan(self._rows, self._offsets, np.resize(self._order, count))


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

    # Allocate quotas globally and draw each group immediately before its
    # permutation. Both operations consume the same deterministic RNG stream.
    system_ids = reader.frame_system_ids
    sampled: Sequence[np.ndarray] | Iterator[np.ndarray] = groups
    if block_targets and system_ids is not None:
        sampled = _resample_groups(
            groups, system_ids, reader.sampling_systems, block_targets, rng
        )

    rows, offsets, rounds = [], [np.zeros(1, dtype=np.int64)], []
    total = 0
    for indices in sampled:
        if not len(indices):
            continue
        if shuffle:
            # A group can alias the reader's index tables.
            indices = rng.permutation(indices)
        frames, ends = chop(reader, indices)
        rows.append(frames)
        offsets.append(ends + total)
        rounds.append(np.arange(len(ends), dtype=np.int64))
        total += len(frames)

    # Batch k of every group precedes batch k+1. Stable sorting on that
    # integer preserves group order without visiting exhausted groups.
    if len(rows) > 1:
        order = np.argsort(np.concatenate(rounds), kind="stable")
        frames = np.concatenate(rows)
    elif rows:
        order, frames = rounds[0], rows[0]
    else:
        order = frames = np.empty(0, dtype=np.int64)
    if shuffle:
        rng.shuffle(order)
    return _LmdbBatchPlan(frames, np.concatenate(offsets), order)


class LmdbBatchSampler:
    """Batch sampler over an LMDB, grouped by atom count.

    Atom count is handled by the reader's batching rule: all rules but
    ``mix:N`` keep a batch uniform in atom count, while ``mix:N`` fills
    batches to the atom budget its decoded layout is measured against.
    Groups are interleaved round-robin and the batch order is then shuffled,
    so training sees a varied mix.

    Stored label signatures partition frames by the requested optional
    fields. Without an index, batches may contain mixed availability flags.
    Mandatory fields are checked when the corresponding frame is decoded.

    Each pass uses ``seed + epoch``. Materializing the pending plan makes its
    length exact even when the shuffled order affects packing. Iteration
    advances the epoch automatically for a single rank. Distributed callers
    and checkpoint cursors choose the pass explicitly with ``set_epoch``.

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
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        shuffle: bool = True,
        seed: int | None = None,
        block_targets: list[tuple[list[int], int]] | None = None,
    ) -> None:
        self._reader = reader
        self._shuffle = shuffle
        self._configured_seed = seed
        # Draw entropy once, not once per epoch, so even an unseeded run can
        # reconstruct its next pass from a compact checkpoint.
        self._seed = int(np.random.SeedSequence().entropy) if seed is None else seed
        self._epoch = 0
        self._block_targets = block_targets
        self._world_size = 1
        self._rank = 0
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
            self._batch_frame_counts = None
            self._batches = self._build_pass()
            self._data_requirements_revision = revision
            self._ragged_batches = ragged
        return self._batches

    def _build_pass(self) -> _LmdbBatchPlan:
        return _build_all_batches(
            self._reader,
            self._shuffle,
            np.random.default_rng(self._seed + self._epoch),
            self._block_targets,
        )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def seed(self) -> int:
        """Effective seed used for both pass order and draw-keyed transforms."""
        return self._seed

    def sampling_config(self) -> dict[str, Any]:
        """Return the rank-independent sampling identity for a checkpoint."""
        config = {
            "shuffle": self._shuffle,
            "configured_seed": self._configured_seed,
            "world_size": self.world_size,
            "block_targets": hashlib.sha256(
                msgpack.packb(self._block_targets, use_bin_type=True)
            ).hexdigest(),
        }
        if self._block_targets:
            # Quota remainders are sampled across the whole block. A cursor
            # using a different allocation rule cannot reproduce this pass.
            config["resampling_version"] = 2
        return config

    def set_seed(self, seed: int) -> None:
        """Restore the effective seed, invalidating any cached pass."""
        if seed != self._seed:
            self._seed = seed
            self._batches = None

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

    def __iter__(self) -> Iterator[list[int]]:
        """Yield the pending pass, and move the epoch on to its successor."""
        batches = self.batches()
        self.set_epoch(self._epoch + 1)
        yield from batches

    def __len__(self) -> int:
        """Number of batches the pending pass holds."""
        return len(self.batches())

    def batch_frame_counts(self) -> np.ndarray:
        """Return frames per optimizer step, averaged across ranks."""
        batches = self.batches()
        if self._batch_frame_counts is None:
            self._batch_frame_counts = batches.frame_counts()
        return self._batch_frame_counts

    @property
    def total_batches(self) -> int:
        """Number of batches in the pending pass before any rank partition."""
        return len(self)


class DistributedLmdbBatchSampler(LmdbBatchSampler):
    """Partition each global pass into steps of one batch per rank.

    Repeat batches from the start of the pass to fill the last step.
    All ranks select the same epoch explicitly, so padding and the mean
    frame count per step are identical across ranks.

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
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        rank: int,
        world_size: int,
        shuffle: bool = True,
        seed: int | None = None,
        block_targets: list[tuple[list[int], int]] | None = None,
    ) -> None:
        if not 0 <= rank < world_size:
            raise ValueError(f"LMDB rank {rank} is outside [0, {world_size})")
        # Unseeded distributed ranks must still build the same global plan.
        super().__init__(reader, shuffle, seed or 0, block_targets)
        self._configured_seed = seed
        self._rank = rank
        self._world_size = world_size

    def __iter__(self) -> Iterator[list[int]]:
        """Distributed callers select the epoch explicitly on every rank."""
        yield from self.batches()

    def _build_pass(self) -> _LmdbBatchPlan:
        batches = super()._build_pass()
        self._global_count = len(batches)
        if not self._global_count or self.world_size == 1:
            return batches

        # Rank selection and step weights read the same padded order, even
        # when a pass contains fewer batches than one distributed step.
        padding = -self._global_count % self.world_size
        padded = batches.repeat_to(self._global_count + padding)
        counts = padded.frame_counts().reshape(-1, self.world_size)
        self._batch_frame_counts = counts.mean(axis=1)
        return padded[self.rank :: self.world_size]

    @property
    def total_batches(self) -> int:
        """Number of batches before padding for distributed steps."""
        self.batches()
        return self._global_count
