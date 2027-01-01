# SPDX-License-Identifier: LGPL-3.0-or-later
"""Retained LMDB keys, batch layouts and deterministic rank partitions."""

import hashlib
import json
import logging
import math
from collections.abc import (
    Callable,
    Iterator,
    Sequence,
)
from contextlib import (
    ExitStack,
)
from functools import (
    cached_property,
)
from itertools import (
    islice,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Any,
    overload,
)

import lmdb
import msgpack
import numpy as np

from deepmd.atomistic.pair_distance import (
    pair_margin_frame_mask,
)
from deepmd.config.sources import (
    BatchRule,
)
from deepmd.data.lmdb.batch import (
    LmdbSelection,
    LmdbTestData,
    LmdbTestDataNlocView,
    decode_lmdb_batch,
)
from deepmd.data.lmdb.codec import (
    decode_value,
    unpack_record,
)
from deepmd.data.lmdb.fields import (
    _FRAME_LEVEL_KEYS,
    _RECORD_METADATA,
    LmdbDecodeConfig,
    _is_periodic,
    _remap_keys,
    assign_frame_margin,
    decode_lmdb_frame,
    decode_lmdb_geometry,
    require_geometry,
)
from deepmd.data.lmdb.layout import (
    BatchLayout,
)
from deepmd.data.lmdb.source import (
    LmdbSource,
)
from deepmd.data.lmdb.storage import (
    _group_positions_by_value,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
    availability_requirement_keys,
)
from deepmd.train.sampling.plan.probabilities import (
    block_probabilities,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb.availability import (
        _AvailabilityIndex,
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

    blocks = block_probabilities(
        auto_prob_style, system_nframes, system_ids=system_ids, nsystems=nsystems
    )
    quotas = [
        (start, end, sum(system_nframes[start:end]), probability)
        for start, end, probability in blocks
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
        return np.diff(self._offsets)[self._order]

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
        """Restore entropy only for a single reader with no configured seed."""
        if seed == self._seed:
            return
        if self._configured_seed is not None or self.world_size > 1:
            raise ValueError(
                f"LMDB data progress for {self._reader.lmdb_path!r} has seed "
                f"{seed}, expected {self._seed}. "
                "Set training.reset_data_progress=true to restart sampling."
            )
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
        """Return the total frame count of each step across all ranks."""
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
        self._batch_frame_counts = counts.sum(axis=1)
        return padded[self.rank :: self.world_size]

    @property
    def total_batches(self) -> int:
        """Number of batches before padding for distributed steps."""
        self.batches()
        return self._global_count


log = logging.getLogger(__name__)


def _atom_axis(encoded: Any, nloc: int) -> bool:
    """Test whether an undeclared field has one row per atom."""
    array = decode_value(encoded, copy_arrays=False)
    return isinstance(array, np.ndarray) and array.ndim > 0 and array.shape[0] == nloc


class LmdbDataReader:
    """Read LMDB frames as dictionaries of NumPy arrays.

    Element compatibility is checked on decoded real atoms, not on unused
    entries in the dataset's element table.

    An LMDB typically holds frames of many different atom counts. The
    ``batch_size`` rule decides how those frames are grouped:

    - Every rule except ``"mix:N"`` keeps a batch homogeneous in atom count,
      so no padding is ever needed, whichever layout it is decoded in.
    - ``"mix:N"`` allows one batch to span several atom counts. A consumer
      reading a flat node axis takes such a batch concatenated; one reading
      an ``(nf, nloc, ...)`` axis takes it padded to the batch-wide maximum,
      the padded rows carrying ``atype = -1`` so that the neighbor list, the
      atomic model and the loss all skip them. The choice is
      :meth:`use_ragged_batches`.

    Parameters
    ----------
    lmdb_path : str or LmdbSource
        Directory to open or a source borrowed from the training dataset.
    type_map : list[str] or None
        Model element names. A missing map preserves the stored type indices.
    batch_size : int or str
        For each atom count, an integer targets that many frames and
        ``auto:N`` targets ``ceil(N / nloc)`` frames per batch. Bare ``auto``
        uses 32 atoms. The final batch of each group may be shorter.

        ``max:N`` targets ``max(1, floor(N / nloc))`` frames. A frame with more
        than ``N`` atoms forms a batch of its own. ``filter:N`` drops such
        frames before applying the same rule.

        ``mix:N`` can combine different atom counts up to a budget of ``N``
        atom slots. The budget counts concatenated slots for ragged batches
        and ``nframes * max_nloc`` for padded batches. A single oversized
        frame still forms a batch of its own.
    """

    def __init__(
        self,
        lmdb_path: str | LmdbSource,
        type_map: list[str] | None,
        batch_size: int | str = "auto",
    ) -> None:
        self.batch_rule = BatchRule.parse(batch_size)
        if self.batch_rule.mode == "mixed":
            raise ValueError("The 'mixed' batch_size rule requires NPY systems.")
        with ExitStack() as resources:
            if isinstance(lmdb_path, LmdbSource):
                source = lmdb_path
            else:
                source = LmdbSource(Path(lmdb_path).resolve())
                resources.callback(source.close)
            self.lmdb_path = str(source.path)
            self._source = source.index
            self._type_map = list(type_map or [])
            self._decode_config = self._source.decoder(self._type_map)
            self._txn = source.transaction
            self.snapshot_id = self._source.snapshot_id
            self._storage = source
            self._resources = resources.pop_all()
        self._closed = False

        # Filtering changes dataset indices, but system numbers in auto_prob
        # blocks always refer to the original file.
        orig_frame_system_ids = self._source.system_ids
        self._nsystems = (
            int(orig_frame_system_ids.max()) + 1
            if orig_frame_system_ids is not None and orig_frame_system_ids.size
            else 1
        )

        # Dense dataset indices coincide with the original keys until filtering.
        self._retained_keys: np.ndarray | None = None
        if self.batch_rule.mode == "filter":
            orig_frame_nlocs = source.read_slot_counts()
            limit = self.batch_rule.size
            keep = orig_frame_nlocs <= limit
            if not keep.all():
                self._retained_keys = np.flatnonzero(keep)
                if orig_frame_system_ids is not None:
                    orig_frame_system_ids = orig_frame_system_ids[keep]
                log.info(
                    f"LMDB filter:{limit} drops {self._source.nframes - len(self._retained_keys)}/"
                    f"{self._source.nframes} frames with nloc > {limit} "
                    f"({self.lmdb_path})."
                )

        self._frame_system_ids = orig_frame_system_ids
        self.nframes = (
            self._source.nframes
            if self._retained_keys is None
            else len(self._retained_keys)
        )

        # Keep original IDs in block specifications, but only allocate rows
        # for retained systems. Gaps can span the entire int32 domain.
        if self._frame_system_ids is None:
            self.sampling_systems = np.array([0], dtype=np.int32)
            self.system_nframes = [self.nframes]
        else:
            self.sampling_systems, counts = np.unique(
                self._frame_system_ids, return_counts=True
            )
            self.system_nframes = counts.tolist()
        self.sampling_nsystems = len(self.sampling_systems) if self.nframes else 0

        self._data_requirements_frozen = False
        self._data_requirements_revision = 0
        self._test_views: list[LmdbTestDataNlocView] | None = None
        self._saved_atomic_keys: tuple[str, ...] = ()
        self._availability_index: _AvailabilityIndex | None = None
        self._availability_index_revision = -1
        # Which fields carry an atom axis follows from the registered
        # requirements, so this cache is invalidated when they change.
        self._inferred_strides: dict[str, int] = {}
        # Batches are rectangular until a consumer that reads a flat node axis
        # asks otherwise; see :meth:`use_ragged_batches`.
        self._ragged_batches = False

    def __del__(self) -> None:
        """Release the parent LMDB transaction and environment."""
        self.close()

    def close(self) -> None:
        """Release parent-process LMDB resources idempotently."""
        if hasattr(self, "_resources"):
            self._resources.close()
        self._txn = None
        self._test_views = None
        self._closed = True

    def _transaction(self) -> lmdb.Transaction:
        """Return the active parent transaction or fail after closure."""
        transaction = self._txn
        if transaction is None:
            raise RuntimeError("cannot read from a closed LMDB reader")
        return transaction

    def get_batch_size_for_nloc(self, nloc: int) -> int:
        """Resolve a rectangular batch size at the supplied atom count."""
        return self.batch_rule.frames(nloc)

    def __len__(self) -> int:
        return self.nframes

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Read frame from LMDB, decode, remap keys, return dict of numpy arrays.

        ``index`` addresses the retained dataset. Under ``filter:N``, the
        original file key may differ from the dataset index.
        """
        self._data_requirements_frozen = True
        original_key = self._original_key(index)
        raw = self._source.read_frame(self._transaction(), original_key)
        frame = decode_lmdb_frame(
            raw,
            original_key,
            self._decode_config,
            copy_arrays=True,
        )
        require_geometry(frame, original_key, self._decode_config)
        self._source.check_slot_count(original_key, len(frame["atype"]))
        # A direct read exposes a field-sized default. Only batch consumers
        # expand missing Cartesian matrices to a shared atom width.
        for key, field in self._decode_config.hessians.items():
            if key not in frame:
                frame[key] = np.full(
                    field.ndof, field.default, dtype=field.resolved_dtype
                )
        return frame

    def _original_key(self, index: int) -> int:
        if index < 0 or index >= self.nframes:
            raise IndexError(f"dataset index {index} out of range [0, {self.nframes})")
        return int(index if self._retained_keys is None else self._retained_keys[index])

    def original_keys(self, indices: Sequence[int]) -> list[int]:
        """Translate dataset indices to original integer LMDB keys."""
        return [self._original_key(index) for index in indices]

    def batch_layout(
        self,
        indices: Sequence[int],
        *,
        ragged: bool | None = None,
        draw: tuple[int, ...] = (),
    ) -> BatchLayout:
        """Return where one batch's per-atom rows belong once decoded.

        The layout fixes the shape of every field of the decoded batch, so a
        decode split across worker processes resolves it here once and cuts a
        chunk's share from it. Resolving it per chunk would let two chunks
        disagree, both on the padded width and on the field classification,
        which falls back to comparing a leading axis against the atom count of
        whichever frame the chunk happens to start with.

        Parameters
        ----------
        indices : Sequence[int]
            Dataset indices forming one batch.
        ragged : bool, optional
            Layout to use, overriding the one configured for training batches.
            Consumers with a layout of their own, such as statistics, name it
            rather than inherit it.
        draw : tuple[int, ...]
            Logical batch key for transforms that sample per occurrence.

        Returns
        -------
        BatchLayout
            The per-frame atom counts, the per-atom strides, and whether the
            frames are concatenated or padded to a common width.
        """
        # Widened after gathering, and only to the batch's own size: a layout
        # carries int64 counts wherever it is built, including in the decode
        # workers a chunk of it is shipped to.
        return BatchLayout.over(
            self.frame_nlocs[np.asarray(indices, dtype=np.int64)].astype(np.int64),
            self.per_atom_strides(indices[0]),
            ragged=self._ragged_batches if ragged is None else ragged,
            draw=draw,
        )

    @property
    def ragged_batches(self) -> bool:
        """Whether decoded batches concatenate their frames rather than pad."""
        return self._ragged_batches

    def use_ragged_batches(self, ragged: bool) -> None:
        """Use a flat atom axis for mix:N when the model supports it."""
        self._ragged_batches = ragged and self.mixed_nloc

    def per_atom_strides(self, index: int | None = None) -> dict[str, int]:
        """Return the leading-axis entries per atom of each per-atom field.

        A task's selected columns have known axes, so layout planning needs
        no frame reads. For an unknown field in a general reader,
        the leading axis is compared with the atom count on the selected frame
        and on a representative record of every other atom-count group that
        carries it. Missing optional fields do not settle the classification.
        These probes read raw field shapes, without validating, transforming,
        or deriving labels in records outside the selected batch.

        Parameters
        ----------
        index : int, optional
            Inspect undeclared fields in the selected frame. Without an
            index, return the strides resolved for the current batches.

        Returns
        -------
        dict[str, int]
            Entries per atom, keyed by field name.
        """
        config = self._decode_config
        if config.select_fields:
            return config.atom_strides
        if index is not None:
            self._infer_atom_axes(index)
        return config.atom_strides | {
            key: stride for key, stride in self._inferred_strides.items() if stride
        }

    def _infer_atom_axes(self, index: int) -> None:
        """Classify newly observed optional fields using raw shapes alone."""
        config = self._decode_config
        record = self._raw_fields(index)
        nloc = self.frame_nlocs[index]
        unknown = record.keys() - self._inferred_strides.keys()
        unknown -= (
            _FRAME_LEVEL_KEYS
            | _RECORD_METADATA
            | config.batch_fields
            | config.atom_strides.keys()
        )
        fields = {
            key
            for key in unknown
            if not key.startswith("find_") and record[key] is not None
        }
        atomic = {key for key in fields if _atom_axis(record[key], nloc)}
        # A frame property's width can match one of the system sizes.
        # Check the other sizes once per new field. A missing value gives
        # no evidence about the field's axis.
        for size, indices in self.nloc_groups.items():
            if not atomic:
                break
            if size != nloc:
                self._check_atom_axes(atomic, size, indices)
        self._inferred_strides.update({key: int(key in atomic) for key in fields})

    def _check_atom_axes(
        self, atomic: set[str], size: int, indices: np.ndarray
    ) -> None:
        unseen = atomic.copy()
        for index in indices:
            sample = self._raw_fields(int(index))
            for key in unseen.intersection(sample):
                if sample[key] is None:
                    continue
                unseen.remove(key)
                if not _atom_axis(sample[key], size):
                    atomic.remove(key)
            if not unseen:
                break

    def _raw_fields(self, index: int) -> dict[str, Any]:
        """Inspect available shapes without transforming or requiring a frame."""
        raw = self._source.read_optional_frame(
            self._transaction(), self._original_key(index)
        )
        return _remap_keys(unpack_record(raw)) if raw is not None else {}

    def decode_batch(
        self,
        indices: Sequence[int],
        *,
        ragged: bool | None = None,
        draw: tuple[int, ...] = (),
        config: LmdbDecodeConfig | None = None,
    ) -> dict[str, Any]:
        """Decode one batch directly into contiguous NumPy arrays.

        Parameters
        ----------
        indices : Sequence[int]
            Dataset indices forming one batch.
        ragged : bool, optional
            Layout to decode into, overriding the one configured for training
            batches. See :meth:`batch_layout`.
        draw : tuple[int, ...]
            Logical batch key for transforms that sample per occurrence.
        config
            An independently bound set of columns for the same frame layout.

        Returns
        -------
        dict[str, Any]
            One collated batch of contiguous NumPy arrays.
        """
        self._data_requirements_frozen = True
        return decode_lmdb_batch(
            self._transaction(),
            self.original_keys(indices),
            self.frame_format,
            self._decode_config if config is None else config,
            self.batch_layout(indices, ragged=ragged, draw=draw),
        )

    @property
    def frame_format(self) -> str:
        """Format specification used for integer LMDB frame keys."""
        return self._source.frame_format

    @property
    def decode_config(self) -> LmdbDecodeConfig:
        """Decoder state for in-process consumers.

        The returned object shares the reader's live requirement mapping and
        reading it does not freeze registration, unlike
        :meth:`worker_decode_config`, which hands the state to another process
        and so must fix it first.
        """
        return self._decode_config

    def worker_decode_config(self) -> LmdbDecodeConfig:
        """Freeze and return decoder state for worker serialization."""
        self._data_requirements_frozen = True
        return self._decode_config

    @property
    def closed(self) -> bool:
        """Whether parent-process LMDB resources have been released."""
        return self._closed

    def add_data_requirements(
        self,
        data_requirement: list[DataRequirementItem],
        *,
        select_fields: bool = False,
    ) -> None:
        """Register the consumer data contract before resolving any frame.

        Training selects structural fields and declared labels so that unrelated
        variable-size arrays never enter collation. General readers retain all
        fields by default.
        """
        if self._data_requirements_frozen:
            raise RuntimeError(
                "LMDB data requirements must be registered before reading any frame"
            )
        self._decode_config.add_data_requirements(data_requirement)
        self._decode_config.select_fields |= select_fields
        self._data_requirements_revision += 1
        self._inferred_strides.clear()
        self._test_views = None

    @property
    def _sampling_requirements(self) -> dict[str, DataRequirementItem]:
        """Project labels onto the field names used to partition a saved pass."""
        if not self._saved_atomic_keys:
            return self._decode_config.data_requirements
        # A cursor may be restored before the training labels are registered.
        names = self._decode_config.source_names
        aliases = {names[key]: key for key in self._saved_atomic_keys if key in names}
        return {
            aliases.get(key, key): item
            for key, item in self._decode_config.data_requirements.items()
        }

    @cached_property
    def _layout_digest(self) -> str:
        """Identify the frame order and grouping tables of this immutable snapshot."""
        labels = self._source.availability
        description = (
            self._source.frame_format,
            self._source.stored_types,
            None if labels is None else [sorted(keys) for keys in labels.signatures],
        )
        digest = hashlib.sha256(json.dumps(description).encode())
        for table in (
            self._retained_keys,
            self.frame_nlocs,
            self._frame_system_ids,
            None if labels is None else labels.frame_ids,
        ):
            if table is None:
                digest.update(b"-")
            else:
                digest.update(f"{table.dtype.str}:{table.size}:".encode())
                digest.update(np.ascontiguousarray(table))
        return digest.hexdigest()

    def sampling_config(self) -> dict[str, Any]:
        """Identify the source and grouping rules without reading frame data."""
        rule = self.batch_rule
        threshold = self._decode_config.pair_margin
        return {
            "path": self.lmdb_path,
            "source_index": self._decode_config.source_index,
            "layout": self._layout_digest,
            "min_pair_dist": float(threshold.default) if threshold is not None else 0.0,
            "transaction": self._transaction().id(),
            "nframes": self.nframes,
            "type_map": list(self.type_map),
            # The checkpoint has one slot per budget. Filtering also uses max.
            "batch_rule": [
                self.batch_size,
                rule.size if rule.mode == "auto" else None,
                rule.size if rule.mode in {"max", "filter"} else None,
                rule.size if rule.mode == "filter" else None,
                self.atom_budget,
            ],
            "ragged": self.ragged_batches,
            "availability_keys": list(
                availability_requirement_keys(self._sampling_requirements)
            ),
        }

    def restore_sampling_keys(self, saved_keys: Sequence[str]) -> None:
        """Project saved atomic label aliases onto the registered fields."""
        # A cursor can name atomic_* labels that never matched the atom_*
        # source signatures. Preserve that partition only for sampling.
        atomic_keys = tuple(key for key in saved_keys if key.startswith("atomic_"))
        if self._saved_atomic_keys != atomic_keys:
            self._saved_atomic_keys = atomic_keys
            self._data_requirements_revision += 1

    def availability_groups(self, indices: np.ndarray) -> list[np.ndarray]:
        """Partition by declared signatures, preserving order within each.

        Training reads labels only for selected frames. Files without a label
        index can produce mixed batches, with frame-aligned availability.
        """
        if not len(indices):
            return []
        stored = self._source.availability
        if stored is None:
            return [indices]
        if self._availability_index_revision != self._data_requirements_revision:
            keys = availability_requirement_keys(self._sampling_requirements)
            self._availability_index = stored.project(keys)
            self._availability_index_revision = self._data_requirements_revision
        if self._availability_index is None:
            return [indices]
        return self._availability_index.groups(indices, self._retained_keys)

    @property
    def data_requirements(self) -> list[DataRequirementItem]:
        """Registered data requirements in insertion order."""
        return list(self._decode_config.data_requirements.values())

    @property
    def data_requirements_revision(self) -> int:
        """Monotonic revision used to invalidate dependent sampling plans."""
        return self._data_requirements_revision

    def print_summary(self, name: str) -> None:
        """Print basic dataset info."""
        n_groups = len(self.nloc_groups)
        rule = self.batch_rule
        bs_str = str(rule.size) if rule.mode == "fixed" else f"{rule.mode}:{rule.size}"

        log.info(
            f"LMDB {name}: {self.lmdb_path}, "
            f"{self.nframes} frames, {n_groups} nloc groups, "
            f"batch_size={bs_str}, "
            f"mixed_nloc={self.mixed_nloc}"
        )
        # Print nloc groups in rows of ~10 for readability
        items = [
            f"{nloc}({len(idxs)})" for nloc, idxs in sorted(self.nloc_groups.items())
        ]
        per_row = 10
        for i in range(0, len(items), per_row):
            row = ", ".join(items[i : i + per_row])
            log.info(f"  nloc groups: {row}")

    def set_frame_transform(
        self, transform: Callable[[dict[str, Any], int], dict[str, Any]] | None
    ) -> None:
        """Install a per-frame transform, or remove it with ``None``.

        Draw-keyed transforms may run in decoder workers. Other callables
        receive ``(frame, frame_index)`` in the consuming process and retain
        their state between training batches.
        """
        self._decode_config.frame_transform = transform
        self._inferred_strides.clear()
        self._test_views = None

    def test_data(self) -> "LmdbTestData":
        """Build a fixed validation view of the same input and label contract."""
        # Validation reads original LMDB keys, including for the label index
        # and the periodicity probe. Reader groups hold dense dataset indices.
        return LmdbTestData(
            LmdbSelection(
                self._source,
                self._decode_config.for_validation(),
                self.nloc_groups.copy()
                if self._retained_keys is None
                else {
                    nloc: self._retained_keys[indices]
                    for nloc, indices in self.nloc_groups.items()
                },
            )
        )

    @property
    def data_systems(self) -> list[LmdbTestDataNlocView]:
        """Cache validation views of the same source and registered fields."""
        if self._test_views is None:
            snapshot = self.test_data()
            self._test_views = [
                LmdbTestDataNlocView(snapshot, nloc)
                for nloc in sorted(snapshot.nloc_groups)
            ]
        return self._test_views

    @property
    def batch_sizes(self) -> list[int]:
        return [self.batch_size]

    @property
    def mixed_nloc(self) -> bool:
        """Whether one batch may span several atom counts."""
        return self.batch_rule.mode == "mix"

    @property
    def atom_budget(self) -> int | None:
        """Atom-axis budget of a ``mix:N`` batch, or ``None`` in other modes.

        The budget counts stored slots before removing vacant sites. Rectangular
        batches also count the padding up to the largest frame.
        """
        return self.batch_rule.size if self.mixed_nloc else None

    @property
    def type_map(self) -> list[str]:
        """Model-side type map used when constructing the reader."""
        return self._type_map

    @cached_property
    def frame_nlocs(self) -> np.ndarray:
        """Load missing widths only for operations that need the complete layout."""
        counts = self._storage.read_slot_counts(self._retained_keys)
        counts.setflags(write=False)
        return counts

    @cached_property
    def nloc_groups(self) -> dict[int, np.ndarray]:
        """Group retained indices in ascending order by slot count."""
        groups = _group_positions_by_value(self.frame_nlocs)
        for indices in groups.values():
            indices.setflags(write=False)
        return groups

    @cached_property
    def batch_size(self) -> int:
        """Report a nominal size independently of the sampler's actual packing."""
        if self.mixed_nloc and self.nframes:
            mean_nloc = max(1.0, float(self.frame_nlocs.mean()))
            return max(1, int(self.batch_rule.size / mean_nloc))
        width = int(self.frame_nlocs[0]) if self.nframes else 0
        return self.batch_rule.frames(width)

    @property
    def nsystems(self) -> int:
        """Number of original systems merged into this LMDB."""
        return self._nsystems

    @property
    def frame_system_ids(self) -> np.ndarray | None:
        """Per-frame system index, or None when the metadata omits it."""
        return self._frame_system_ids

    def get_type_map(self) -> list[str]:
        """Name the element rows in the decoded geometry."""
        return self._decode_config.type_map or []

    def get_ntypes(self) -> int:
        """Return the decoded type count, including unobserved elements."""
        return self._decode_config.ntypes

    def _geometries(
        self, keys: np.ndarray | range, *, training: bool
    ) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
        """Decode retained keys independently of labels, transforms and sampling."""
        margin = self._decode_config.pair_margin if training else None
        transaction = self._transaction()
        for key in keys:
            index = int(key)
            raw = self._source.read_frame(transaction, index)
            frame = decode_lmdb_geometry(raw, index, self._decode_config)
            self._source.check_slot_count(index, len(frame["atype"]))
            self._storage.check_boundary(_is_periodic(frame.get("box")), index)
            if margin is not None:
                assign_frame_margin(frame, margin)
                if not pair_margin_frame_mask(frame, True).item():
                    continue
            yield index, frame

    def check_batch_boundary(self, batch: dict[str, Any]) -> None:
        """Record the consumed batch after joining any worker results."""
        self._storage.check_boundary("box" in batch, int(batch["fid"][0]))

    def has_eligible_frame(self) -> bool:
        """Scan retained keys outside the current rank's shuffled subsample."""
        if self._decode_config.pair_margin is None:
            return bool(len(self))
        keys = range(len(self)) if self._retained_keys is None else self._retained_keys
        frames = self._geometries(keys, training=True)
        return next(frames, None) is not None

    def iter_neighbor_sets(
        self, max_frames: int = 2000, *, training: bool = True
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray | None, str]]:
        """Sample eligible geometries by atom count and periodicity.

        A fixed permutation selects the same frames at every descriptor cutoff
        without advancing the training RNG. Rejected frames spend no budget.
        """
        keys = self._retained_keys
        if len(self) > max_frames:
            keys = np.random.RandomState(42).permutation(
                len(self) if keys is None else keys
            )
        elif keys is None:
            keys = range(len(self))
        geometries = self._geometries(keys, training=training)
        sampled = sorted(islice(geometries, max_frames))
        if len(keys) > max_frames:
            log.info(
                "LMDB neighbor survey of %s sampled %d frames without replacement "
                "from %d size-selected frames. Extrema refer to this sample.",
                self.lmdb_path,
                len(sampled),
                len(keys),
            )
        groups: dict[
            tuple[int, bool], list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]
        ] = {}
        for _, frame in sampled:
            atype = frame["atype"]
            box = frame.get("box")
            groups.setdefault((len(atype), _is_periodic(box)), []).append(
                (frame["coord"], atype, box)
            )

        for (nloc, periodic), frames in groups.items():
            coord = np.stack([c.reshape(nloc * 3) for c, _, _ in frames])
            types = np.stack([a.reshape(nloc) for _, a, _ in frames])
            boxes = np.stack([b.reshape(9) for _, _, b in frames]) if periodic else None
            yield coord, types, boxes, f"{self.lmdb_path} [nloc={nloc}]"
