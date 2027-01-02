# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB data system for training and statistics."""

from collections.abc import (
    Callable,
    Iterator,
)
from dataclasses import (
    replace,
)
from fractions import (
    Fraction,
)
from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.lmdb.batch import (
    LmdbTestDataNlocView,
    _prepare_model_box,
)
from deepmd.data.lmdb.source import (
    LmdbSource,
)
from deepmd.data.reading.fields import (
    DataRequirementItem,
)
from deepmd.data.reading.paths import (
    SystemPath,
)
from deepmd.train.sampling.lmdb.plan import (
    DistributedLmdbBatchSampler,
    LmdbBatchSampler,
    LmdbDataReader,
    collect_lmdb_sampling_groups,
    compute_block_targets,
)
from deepmd.train.sampling.lmdb.prefetch import (
    LmdbBatchIterator,
)
from deepmd.train.sampling.lmdb.workers import (
    get_lmdb_num_workers,
)

if TYPE_CHECKING:
    from deepmd.data.reading.dataset import (
        Dataset,
    )

__all__ = ["LmdbDataSystem"]


class LmdbDataSystem:
    """LMDB-backed data system with prefetching and grouped statistics.

    Each file forms one batch stream. The reader supplies frame data and the
    sampler controls the order and rank assignment of training draws.
    Statistics share a budget across original systems with equal slot counts
    and indexed label availability. They traverse each group in source order.

    Parameters
    ----------
    lmdb_path
        Path to the LMDB directory.
    type_map
        Model element names. Without a model map, use the stored element
        names or, when absent, the number of per-type atom counts.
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
    source_index
        Position of this library in the expanded input list.
    """

    def __init__(
        self,
        lmdb_path: str | LmdbSource,
        type_map: list[str] | None,
        batch_size: int | str = "auto",
        auto_prob_style: str | None = None,
        seed: int | None = None,
        num_workers: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        source_index: int = 0,
    ) -> None:
        self.owned_dataset: Dataset | None = None
        self._reader = LmdbDataReader(lmdb_path, type_map, batch_size)
        self._reader.decode_config.source_index = source_index

        block_targets = None
        if auto_prob_style is not None:
            block_targets = (
                []
                if auto_prob_style == "prob_sys_size"
                else compute_block_targets(
                    auto_prob_style,
                    self._reader.nsystems,
                    self._reader.system_nframes,
                    system_ids=self._reader.sampling_systems,
                )
            )
            if self._reader.frame_system_ids is None:
                # Without a system table the cursor identifies one unweighted source.
                block_targets = None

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

    @property
    def source_index(self) -> int:
        """Return the file occurrence used by sampling and frame transforms."""
        return self._reader.decode_config.source_index

    @property
    def ragged_batches(self) -> bool:
        """Whether this stream packs draws along a single atom axis."""
        return self._reader.ragged_batches

    def use_ragged_batches(self, ragged: bool) -> None:
        """Select the layout :meth:`get_batch` delivers.

        See :meth:`deepmd.train.sampling.lmdb.plan.LmdbDataReader.use_ragged_batches`.
        The trainer calls this once it knows whether the model reads a flat
        node axis, before training draws its first batch.

        Parameters
        ----------
        ragged : bool
            Whether to concatenate frames instead of padding them.
        """
        if (
            self._reader.mixed_nloc
            and self._reader.ragged_batches != ragged
            and self._batch_iterator.layout_bound
        ):
            raise RuntimeError("Choose the LMDB batch layout before the first draw.")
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
    def uniform_nominal_mass(self) -> Fraction:
        """Return the nominal selection weight for the pending pass."""
        return self._batch_iterator.uniform_nominal_mass

    epoch_shares = (Fraction(1),)

    def get_epoch_batch_counts(self, world_size: int) -> list[int]:
        """Return the actual local workload after distributed batch padding."""
        return [len(self._sampler)]

    @property
    def pair_filter_enabled(self) -> bool:
        """Whether this source computes pair margins for training."""
        return self._reader.decode_config.pair_margin is not None

    def get_type_map(self) -> list[str]:
        return self._reader.get_type_map()

    @cached_property
    def _stat_groups(self) -> list[tuple[int, np.ndarray]]:
        """Use the same rectangular populations as ordinary training batches."""
        return collect_lmdb_sampling_groups(self._reader)

    def has_eligible_frame(self) -> bool:
        """Check all retained frames independently of the training cursor."""
        return self._reader.has_eligible_frame()

    def stat_sampling_config(self) -> dict[str, Any]:
        """Identify retained keys and effective label groups in this snapshot."""
        return self._reader.sampling_config()

    def get_stat_nsystems(self) -> int:
        """Return the number of rectangular statistical populations."""
        return len(self._stat_groups)

    def iter_stat_batches(self, sys_idx: int) -> Iterator[dict[str, Any]]:
        """Read each frame once, retaining a short last batch without padding."""
        nloc, indices = self._stat_groups[sys_idx]
        size = self._reader.get_batch_size_for_nloc(nloc)
        config = self._reader.decode_config
        fields = config.data_requirements
        # Legacy atomic energy can accompany total energy without affecting
        # supervision, sampling signatures or the explicit atom_ener column.
        if "energy" in fields and not {"atom_ener", "atom_energy"} & fields.keys():
            config = replace(
                config,
                data_requirements={
                    **fields,
                    "atom_energy": DataRequirementItem("atom_energy", 1, atomic=True),
                },
            )
        for start in range(0, len(indices), size):
            batch = self._reader.decode_batch(
                indices[start : start + size],
                ragged=False,
                config=config,
            )
            _prepare_model_box(batch)
            self._reader.check_batch_boundary(batch)
            yield batch

    def add_data_requirements(
        self, data_requirement: list[DataRequirementItem]
    ) -> None:
        self._reader.add_data_requirements(data_requirement, select_fields=True)
        self.__dict__.pop("_stat_groups", None)

    def set_frame_transform(
        self,
        transform: Callable[[dict[str, Any], int], dict[str, Any]] | None,
    ) -> None:
        """Install a per-frame transform on the underlying reader."""
        self._batch_iterator.discard_prefetch()
        self._reader.set_frame_transform(transform)

    def iter_source_paths(self) -> Iterator[SystemPath]:
        """Yield the database once if the slot budget retains any frames."""
        if self._reader.nframes:
            yield SystemPath(self._reader.lmdb_path, "lmdb")

    def close(self) -> None:
        """Cancel prefetched work and release decoder processes."""
        iterator = getattr(self, "_batch_iterator", None)
        if iterator is not None:
            iterator.close()
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.close()
        if self.owned_dataset is not None:
            self.owned_dataset.close()

    def __del__(self) -> None:
        """Release worker processes during interpreter teardown."""
        self.close()

    def get_nsystems(self) -> int:
        """Return one logical LMDB training dataset."""
        return 1

    def get_batch_pass_length(self, *, planned: bool = False) -> int:
        """Return the local length of the last draw's pass or the next planned pass."""
        if planned:
            return self._batch_iterator.planned_pass_length
        return self._batch_iterator.batch_pass_length

    def get_ntypes(self) -> int:
        """Return the type count used to decode frames."""
        return self._reader.get_ntypes()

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
        return self._reader.get_type_map()

    @property
    def mixed_type(self) -> bool:
        return True

    @property
    def data_systems(self) -> list[LmdbTestDataNlocView]:
        """Share one validation view per atom count in original frame order."""
        return self._reader.data_systems

    def print_summary(self, name: str) -> None:
        self._reader.print_summary(name)
