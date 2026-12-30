# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB data system for training and statistics."""

from collections.abc import (
    Callable,
    Iterator,
)
from functools import (
    cached_property,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.fields import (
    DataBatch,
    DataRequirementItem,
)
from deepmd.data.lmdb.batch import (
    _prepare_model_box,
)
from deepmd.data.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.data.lmdb.reader import (
    LmdbDataReader,
)
from deepmd.data.lmdb.sampling import (
    DistributedLmdbBatchSampler,
    LmdbBatchSampler,
    compute_block_targets,
)
from deepmd.data.lmdb.storage import (
    _group_positions_by_value,
)
from deepmd.data.lmdb.validation import (
    LmdbTestDataNlocView,
)
from deepmd.data.lmdb.workers import (
    get_lmdb_num_workers,
)

__all__ = ["LmdbDataSystem"]


class LmdbDataSystem:
    """LMDB-backed data system with prefetching and grouped statistics.

    Each file forms one batch stream. The reader supplies frame data and the
    sampler controls the order and rank assignment of training draws.
    Statistics visit each original system and atom count independently of
    the training shuffle, label index, batching layout and prefetch queue.

    Parameters
    ----------
    lmdb_path
        Path to the LMDB directory.
    type_map
        Model element names. Without a map, the LMDB atom counts define the type count.
    batch_size
        Batch size spec; ``int``, ``"auto"``, ``"auto:N"``, ``"max:N"``,
        ``"filter:N"``, or ``"mix:N"`` for mixed-nloc batching.
    auto_prob_style
        Optional ``auto_prob`` string (e.g. ``"prob_sys_size"``) for
        per-system reweighting via :func:`compute_block_targets`.
    seed
        Optional seed for the shuffle in :class:`LmdbBatchSampler`.
    num_workers
        Number of LMDB decoder worker processes. ``None`` selects the
        hardware-aware default; zero or one disables multiprocessing.
    rank
        Rank of this process in distributed training.
    world_size
        Number of distributed training processes. Values greater than one
        select :class:`DistributedLmdbBatchSampler`, which pads incomplete
        steps with batches from the beginning of the same epoch.
    """

    def __init__(
        self,
        lmdb_path: str,
        type_map: list[str] | None,
        batch_size: int | str = "auto",
        auto_prob_style: str | None = None,
        seed: int | None = None,
        num_workers: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self._reader = LmdbDataReader(lmdb_path, type_map, batch_size)

        block_targets = None
        if auto_prob_style is not None and self._reader.frame_system_ids is not None:
            block_targets = compute_block_targets(
                auto_prob_style,
                self._reader.nsystems,
                self._reader.system_nframes,
            )

        if world_size > 1:
            self._sampler: LmdbBatchSampler | DistributedLmdbBatchSampler = (
                DistributedLmdbBatchSampler(
                    self._reader,
                    rank=rank,
                    world_size=world_size,
                    shuffle=True,
                    seed=seed,
                    block_targets=block_targets,
                )
            )
        else:
            self._sampler = LmdbBatchSampler(
                self._reader,
                shuffle=True,
                seed=seed,
                block_targets=block_targets,
            )
        num_workers = (
            get_lmdb_num_workers() if num_workers is None else int(num_workers)
        )
        self._batch_iterator = LmdbBatchIterator(
            self._reader,
            self._sampler,
            num_workers,
        )

    def use_ragged_batches(self, ragged: bool) -> None:
        """Select the layout :meth:`get_batch` delivers.

        See :meth:`deepmd.data.lmdb.reader.LmdbDataReader.use_ragged_batches`.
        The trainer calls this once it knows whether the model reads a flat
        node axis, before training draws its first batch.

        Parameters
        ----------
        ragged : bool
            Whether to concatenate frames instead of padding them.
        """
        self._reader.use_ragged_batches(ragged)

    def get_batch(self) -> dict[str, Any]:
        """Consume the pending batch and schedule its successor."""
        return next(self._batch_iterator)

    def peek_batch(self) -> dict[str, Any] | None:
        """Decode queued frames without consuming them or mutating transform state."""
        return self._batch_iterator.peek()

    def state_dict(self) -> dict[str, Any]:
        """Return the next training-batch cursor, excluding statistical reads."""
        return self._batch_iterator.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore training progress without drawing or decoding any batch."""
        self._batch_iterator.load_state_dict(state)

    def prepare_initial_epoch(self, state: dict[str, Any]) -> None:
        """Recover the original batch packing for the training schedule."""
        self._batch_iterator.load_state_dict(state, initial_epoch=True)

    def get_model_sampling_size(self) -> int:
        """Count retained frames for multi-task sampling weights."""
        return len(self._reader)

    @property
    def uniform_sampling_mass(self) -> float:
        """Return the queued batch's systems-per-frame selection weight."""
        return self._batch_iterator.uniform_sampling_mass

    @property
    def uniform_nominal_mass(self) -> float:
        """Return the pending pass's mean systems-per-frame selection weight."""
        return self._batch_iterator.uniform_nominal_mass

    def get_epoch_batch_counts(self, world_size: int) -> np.ndarray:
        """Return the actual local workload after distributed batch padding."""
        return np.asarray([len(self._sampler)], dtype=np.float64)

    def get_type_map(self) -> list[str]:
        return self.type_map

    @property
    def system_dirs(self) -> list[str]:
        return [self._reader.lmdb_path]

    @cached_property
    def _stat_groups(self) -> list[tuple[int, np.ndarray]]:
        """Split only at physical system and atom-count boundaries."""
        reader = self._reader
        if reader.frame_system_ids is None or reader.sampling_nsystems == 1:
            return sorted(reader.nloc_groups.items())

        groups = []
        for indices in reader.system_groups.values():
            counts = reader.frame_nlocs[indices]
            if np.all(counts == counts[0]):
                groups.append((int(counts[0]), indices))
            else:
                for nloc, rows in _group_positions_by_value(counts).items():
                    groups.append((nloc, indices[rows]))
        return groups

    def get_stat_nsystems(self) -> int:
        """Return the number of rectangular statistical populations."""
        return len(self._stat_groups)

    def iter_stat_batches(self, sys_idx: int) -> Iterator[dict[str, Any]]:
        """Read each frame once, retaining a short last batch without padding."""
        nloc, indices = self._stat_groups[sys_idx]
        size = self._reader.get_batch_size_for_nloc(nloc)
        for start in range(0, len(indices), size):
            batch = self._reader.decode_batch(
                indices[start : start + size], ragged=False
            )
            _prepare_model_box(batch)
            yield DataBatch(
                batch, optional_labels=self._reader.decode_config.optional_labels
            )

    def add_data_requirements(
        self, data_requirement: list[DataRequirementItem]
    ) -> None:
        self._reader.add_data_requirement(data_requirement, select_fields=True)

    def set_frame_transform(
        self,
        transform: Callable[[dict[str, Any], int], dict[str, Any]] | None,
    ) -> None:
        """Install a per-frame transform on the underlying reader."""
        self._reader.set_frame_transform(transform)

    def close(self) -> None:
        """Cancel prefetched work and release decoder processes."""
        iterator = getattr(self, "_batch_iterator", None)
        if iterator is not None:
            iterator.close()
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.close()

    def __del__(self) -> None:
        """Release worker processes during interpreter teardown."""
        self.close()

    def get_nsystems(self) -> int:
        """Return one logical LMDB training dataset."""
        return 1

    def get_batch_pass_length(self) -> int:
        """Return the local pass length belonging to the last returned batch."""
        return self._batch_iterator.batch_pass_length

    def get_ntypes(self) -> int:
        """Return the type count used to decode frames."""
        return self._reader.decode_config.ntypes

    @property
    def nbatches(self) -> list[int]:
        """Return the global batch count of one full pass."""
        return [self._sampler.total_batches]

    @property
    def sys_probs(self) -> list[float]:
        """Return the sampling probability of each logical system."""
        return [1.0]

    @property
    def type_map(self) -> list[str]:
        return self._reader.type_map

    @property
    def mixed_type(self) -> bool:
        return True

    @property
    def data_systems(self) -> list[LmdbTestDataNlocView]:
        """Share the reader's bounded, label-aware validation views."""
        return self._reader.data_systems

    def print_summary(self, name: str) -> None:
        self._reader.print_summary(name)
