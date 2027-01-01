# SPDX-License-Identifier: LGPL-3.0-or-later
"""Consumption-based sampling progress for LMDB iterators."""

import copy
from fractions import (
    Fraction,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.data.reading.fields import (
    SampledFrameTransform,
)
from deepmd.train.sampling.lmdb.plan import (
    LmdbBatchSampler,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    import numpy as np

    from deepmd.train.sampling.lmdb.plan import (
        LmdbDataReader,
    )


class BatchCursor:
    """One rank's consumed position, independent of decoding and prefetch."""

    def __init__(self, reader: "LmdbDataReader", sampler: LmdbBatchSampler) -> None:
        self._reader = reader
        self._sampler = sampler
        self._epoch = 0
        self._batch_index = 0
        self._restore_config: dict[str, Any] | None = None
        self._iterator: Iterator[list[int]] | None = None
        self._counts: np.ndarray | None = None
        self._pass_length = 0
        self._last_pass_length: int | None = None
        self.pending: list[int] | None = None

    def _begin_epoch(self) -> None:
        if self._restore_config is not None:
            self._check_restore_config(self._restore_config)
            self._restore_config = None
        self._sampler.set_epoch(self._epoch)
        batches = self._sampler.batches()
        self._pass_length = len(batches)
        if not self._pass_length and not self._batch_index:
            raise StopIteration
        if not 0 <= self._batch_index < self._pass_length:
            raise ValueError(
                f"LMDB batch index {self._batch_index} is out of range "
                f"for epoch {self._epoch} with {self._pass_length} batches"
            )
        self._counts = self._sampler.batch_frame_counts()
        # A slice selects the remaining order without materializing earlier
        # batches or advancing the sampler to its next pass.
        self._iterator = iter(batches[self._batch_index :])

    def peek_indices(self) -> list[int]:
        """Return the pending draw without advancing the saved position."""
        if self.pending is None:
            if self._iterator is None:
                self._begin_epoch()
            assert self._iterator is not None
            self.pending = next(self._iterator)
        return self.pending

    def commit(self) -> None:
        """Advance exactly once when the consumer receives a decoded batch."""
        self.pending = None
        self._last_pass_length = self._pass_length
        self._batch_index += 1
        if self._batch_index == self._pass_length:
            self._epoch += 1
            self._batch_index = 0
            self._sampler.set_epoch(self._epoch)
            self._pass_length = 0
            self._iterator = None
            self._counts = None

    @property
    def started(self) -> bool:
        """Whether this cursor has consumed a draw since initialization or restore."""
        return self._last_pass_length is not None

    @property
    def planned_pass_length(self) -> int:
        """Local length of the pass containing the next draw."""
        self._sampler.set_epoch(self._epoch)
        return len(self._sampler)

    @property
    def batch_pass_length(self) -> int:
        """Length of the pass containing the most recently consumed draw."""
        if self._last_pass_length is not None:
            return self._last_pass_length
        return self.planned_pass_length

    def draw_key(self) -> tuple[int, ...]:
        """Name the queued batch by the cursor that a checkpoint restores."""
        if not isinstance(
            self._reader.decode_config.frame_transform, SampledFrameTransform
        ):
            return ()
        return (
            self._sampler.seed,
            self._sampler.rank,
            self._epoch,
            self._batch_index,
        )

    @property
    def uniform_sampling_mass(self) -> float:
        """Use the rank-averaged pending size without decoding the batch."""
        nsystems = self._reader.sampling_nsystems
        if not nsystems:
            return 0.0
        self.peek_indices()
        assert self._counts is not None
        return (
            nsystems * self._sampler.world_size / int(self._counts[self._batch_index])
        )

    @property
    def uniform_nominal_mass(self) -> Fraction:
        """Divide retained systems by the mean frames per step of the pending pass.

        Distributed runs average frame counts across ranks first.
        """
        nsystems = self._reader.sampling_nsystems
        if not nsystems:
            return Fraction(0)
        self._sampler.set_epoch(self._epoch)
        counts = self._sampler.batch_frame_counts()
        return Fraction(
            nsystems * self._sampler.world_size * len(counts), int(counts.sum())
        )

    def _sampling_config(self) -> dict[str, Any]:
        """Describe sampling without building a pass or reading any frames."""
        return self._reader.sampling_config() | self._sampler.sampling_config()

    def _check_restore_config(
        self, config: dict[str, Any], *, final: bool = True
    ) -> None:
        """Reject changed sampling, deferring trainer-selected configuration."""
        current = self._sampling_config()
        for key in sorted(current.keys() | config.keys()):
            if not final and key in {"ragged", "availability_keys"}:
                continue
            if config.get(key) != current.get(key):
                raise ValueError(
                    f"LMDB data progress is incompatible: {key} changed. "
                    "Set training.reset_data_progress=true to restart sampling."
                )

    def state_dict(self) -> dict[str, Any]:
        """Return a compact next-batch checkpoint for this rank.

        No decoded frames, permutations or prefetched work are serialized.
        Each rank restores its deterministic partition using its own consumed
        cursor. Filtering can advance ranks differently, so distributed
        checkpoint writers must retain every rank's state.
        """
        config = (
            self._restore_config
            if self._restore_config is not None
            else self._sampling_config()
        )
        return {
            "version": 2,
            "epoch": self._epoch,
            "batch_index": self._batch_index,
            "seed": self._sampler.seed,
            "config": copy.deepcopy(config),
        }

    def load_state_dict(
        self, state: dict[str, Any], *, initial_epoch: bool = False
    ) -> None:
        """Restore without sampling or decoding, even before trainer setup.

        Data requirements and the ragged layout may still be registered after
        this call. Their identity and the saved offset are checked lazily on
        the first batch, before decoding it. Rebuilding only the saved pass
        skips batch indices, never the frames of earlier batches or epochs.

        For scheduling, the trainer has registered the final configuration
        and needs epoch zero under the saved grouping rule and effective seed.
        """
        if state.get("version") != 2:
            raise ValueError(
                f"Unsupported LMDB data progress version {state.get('version')!r}. "
                "Set training.reset_data_progress=true to restart sampling."
            )
        for key in ("epoch", "batch_index", "seed"):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError(f"LMDB data progress {key} must be a non-negative int")
        config = state.get("config")
        if not isinstance(config, dict):
            raise ValueError("LMDB data progress is missing its sampling configuration")
        self._check_restore_config(config, final=False)
        self._reader.restore_sampling_keys(config.get("availability_keys", ()))
        if initial_epoch:
            self._check_restore_config(config)
        self._sampler.set_seed(state["seed"])
        self._epoch = 0 if initial_epoch else state["epoch"]
        self._batch_index = 0 if initial_epoch else state["batch_index"]
        self._sampler.set_epoch(self._epoch)
        self._restore_config = None if initial_epoch else copy.deepcopy(config)
        self._pass_length = 0
        self._last_pass_length = None
        self.pending = None
        self._iterator = None
        self._counts = None
