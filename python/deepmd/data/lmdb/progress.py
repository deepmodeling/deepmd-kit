# SPDX-License-Identifier: LGPL-3.0-or-later
"""Consumption-based sampling progress for LMDB iterators."""

import copy
import hashlib
from itertools import (
    islice,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import msgpack
import numpy as np

from deepmd.data.fields import (
    SampledFrameTransform,
    availability_requirement_keys,
)

from .sampling import (
    LmdbBatchSampler,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )


class BatchCursor:
    """One rank's consumed position, independent of decoding and prefetch."""

    def __init__(self, reader: "LmdbDataReader", sampler: Any) -> None:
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
        set_epoch = getattr(self._sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self._epoch)
        # Standalone iteration advances an LMDB sampler. Keep this pass
        # intact until its last consumed draw, including diagnostic rewinds.
        batches = (
            self._sampler.batches()
            if isinstance(self._sampler, LmdbBatchSampler)
            else self._sampler
        )
        self._pass_length = len(batches)
        if not self._pass_length and not self._batch_index:
            raise StopIteration
        if not 0 <= self._batch_index < self._pass_length:
            raise ValueError(
                f"LMDB batch index {self._batch_index} is out of range "
                f"for epoch {self._epoch} with {self._pass_length} batches"
            )
        frame_counts = getattr(self._sampler, "batch_frame_counts", None)
        self._counts = frame_counts() if frame_counts is not None else None
        if isinstance(self._sampler, LmdbBatchSampler):
            # The compact plan slices its order array without materializing
            # the earlier batches of a partially consumed epoch.
            self._iterator = iter(batches[self._batch_index :])
        else:
            self._iterator = islice(batches, self._batch_index, None)

    def indices(self) -> list[int]:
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
            self._iterator = None

    @property
    def batch_pass_length(self) -> int:
        """Length of the pass containing the most recently consumed draw."""
        return self._last_pass_length or self._pass_length or len(self._sampler)

    def draw_key(self) -> tuple[int, ...]:
        """Name the queued batch by the cursor that a checkpoint restores."""
        if not isinstance(
            self._reader.decode_config.frame_transform, SampledFrameTransform
        ):
            return ()
        return (
            getattr(self._sampler, "_seed", 0),
            getattr(self._sampler, "rank", 0),
            self._epoch,
            self._batch_index,
        )

    @property
    def uniform_sampling_mass(self) -> float:
        """Use the rank-averaged pending size without decoding the batch."""
        nsystems = self._reader.sampling_nsystems
        if not nsystems:
            return 0.0
        indices = self.indices()
        count = (
            len(indices) if self._counts is None else self._counts[self._batch_index]
        )
        return nsystems / float(count)

    @property
    def uniform_nominal_mass(self) -> float:
        """Return the systems-per-frame weight averaged over a sampler pass."""
        nsystems = self._reader.sampling_nsystems
        if not nsystems:
            return 0.0
        return nsystems / float(np.mean(self._sampler.batch_frame_counts()))

    def _sampling_config(self) -> dict[str, Any]:
        """Describe sampling without building a pass or reading any frames."""
        reader, sampler = self._reader, self._sampler
        if not isinstance(sampler, LmdbBatchSampler):
            raise TypeError("LMDB progress requires an LMDB batch sampler")
        rule = reader.batch_rule
        return {
            "path": reader.lmdb_path,
            "transaction": reader._transaction().id(),
            "nframes": len(reader),
            "type_map": list(reader.type_map),
            # Stored sampler identity uses one slot per atom-budget mode.
            # A filtering reader also applies the maximum-size rule.
            "batch_rule": [
                reader.batch_size,
                rule.size if rule.mode == "auto" else None,
                rule.size if rule.mode in {"max", "filter"} else None,
                rule.size if rule.mode == "filter" else None,
                reader.atom_budget,
            ],
            "ragged": reader.ragged_batches,
            "availability_keys": list(
                availability_requirement_keys(reader._sampling_requirements)
            ),
            "shuffle": sampler._shuffle,
            "configured_seed": sampler._configured_seed,
            "world_size": getattr(sampler, "world_size", 1),
            "block_targets": hashlib.sha256(
                msgpack.packb(sampler._block_targets, use_bin_type=True)
            ).hexdigest(),
        }

    def _check_restore_config(
        self, config: dict[str, Any], *, final: bool = True
    ) -> None:
        """Reject changed sampling, deferring trainer-selected configuration."""
        current = self._sampling_config()
        for key in sorted(current.keys() | config.keys()):
            if not final and key in {"ragged", "availability_keys"}:
                continue
            if config.get(key) != current.get(key):
                raise ValueError(f"LMDB data progress is incompatible: {key} changed")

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
            "version": 1 if self._reader._scalar_groups else 2,
            "epoch": self._epoch,
            "batch_index": self._batch_index,
            "seed": self._sampler._seed,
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
        if state.get("version") not in (1, 2):
            raise ValueError("Unsupported LMDB data progress version")
        for key in ("epoch", "batch_index", "seed"):
            if type(state.get(key)) is not int or state[key] < 0:
                raise ValueError(f"LMDB data progress {key} must be a non-negative int")
        config = state.get("config")
        if not isinstance(config, dict):
            raise ValueError("LMDB data progress is missing its sampling configuration")
        self._check_restore_config(config, final=False)
        # Version one derived its grouping rule from the source and saved
        # only the active keys.
        self._reader._use_scalar_groups(
            state["version"] == 1, saved_keys=config.get("availability_keys", ())
        )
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
