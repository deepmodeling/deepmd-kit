# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded prefetch and ordered collection of decoded batches."""

from concurrent.futures import (
    Future,
)
from concurrent.futures import wait as futures_wait
from concurrent.futures.process import (
    BrokenProcessPool,
)
from fractions import (
    Fraction,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

from deepmd.data.lmdb.batch import (
    _prepare_model_box,
)
from deepmd.data.reading.batch import (
    DataBatch,
)
from deepmd.data.reading.fields import (
    SampledFrameTransform,
)
from deepmd.train.sampling.lmdb.cursor import (
    BatchCursor,
)
from deepmd.train.sampling.lmdb.workers import (
    _acquire_lmdb_executor,
    _decode_lmdb_worker_chunk,
    _LmdbPoolEntry,
    _merge_worker_chunks,
    _release_lmdb_executor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.train.sampling.lmdb.plan import (
        LmdbBatchSampler,
        LmdbDataReader,
    )


#: Seconds between two liveness checks while waiting on the decoder pool. The
#: wait ends as soon as the chunks arrive, so this bounds only how long a pool
#: that has stopped delivering goes unnoticed.
_DECODER_LIVENESS_INTERVAL = 5.0


class LmdbBatchIterator:
    """Decode batches in sampler order and prefetch at most one batch.

    The sampler remains in the parent process. Worker tasks receive only the
    selected integer frame keys and compact decoder state, so the dataset-wide
    metadata is never duplicated. Data tasks in the same rank share one
    process pool while retaining independent samplers and pending batches.
    The cursor selects each epoch before scheduling its first batch.

    Parameters
    ----------
    reader
        LMDB reader that owns metadata and the synchronous transaction.
    sampler
        LMDB sampler providing an indexed plan and frame counts per step.
    num_workers
        Decoder process count. Zero or one selects synchronous decoding.
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        sampler: "LmdbBatchSampler",
        num_workers: int,
    ) -> None:
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}")
        self._reader = reader
        self._cursor = BatchCursor(reader, sampler)
        self._num_workers = num_workers
        self._pool: _LmdbPoolEntry | None = None
        self._futures: list[Future[dict[str, Any]]] | None = None
        self._decoded: dict[str, Any] | None = None
        self._closed = False

    def __iter__(self) -> "LmdbBatchIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("cannot read from a closed LMDB batch iterator")

        batch = self._decoded
        self._decoded = None
        if batch is None:
            batch = self._read()
        self._reader.check_batch_boundary(batch)
        self._cursor.commit()
        if (
            self._num_workers > 1
            and self._can_prefetch
            and (self._pool is None or self._pool.healthy)
        ):
            self._futures = self._offer(self._cursor.peek_indices())
        return batch

    def peek(self) -> dict[str, Any] | None:
        """Decode the pending draw without advancing the consumed position.

        A single consumer may offload this call between successive reads. It
        must join the decode before accessing the iterator again. Stateful
        transforms run only on the regular read path.
        """
        if self._decoded is not None:
            return self._decoded
        if self._closed or not self._cursor.started or not self._can_prefetch:
            return None
        self._decoded = self._read()
        return self._decoded

    def _read(self) -> dict[str, Any]:
        indices = self._cursor.peek_indices()
        futures, self._futures = self._futures, None
        if futures is None:
            futures = self._offer(indices)
        batch = self._collect(futures) if futures else None
        if batch is None:
            # The cursor still owns this draw, including its transform key.
            batch = self._reader.decode_batch(indices, draw=self._cursor.draw_key())
        _prepare_model_box(batch)
        if "n_node" in batch:
            # Atom and frame axes can have the same length in a ragged batch.
            # Filtering uses the resolved strides in either decoder mode.
            return DataBatch(batch, per_atom_strides=self._reader.per_atom_strides())
        return batch

    def _offer(self, indices: list[int]) -> list[Future[dict[str, Any]]] | None:
        """Hand a batch to the pool, or ``None`` if it will not take it."""
        if not 1 < self._num_workers <= len(indices) or not self._can_prefetch:
            return None
        if self._pool is None:
            self._pool = _acquire_lmdb_executor(self._num_workers)
        if not self._pool.healthy:
            return None
        # A shared layout gives all contiguous chunks the same field widths.
        keys = self._reader.original_keys(indices)
        layout = self._reader.batch_layout(indices, draw=self._cursor.draw_key())
        config = self._reader.worker_decode_config()
        size, remainder = divmod(len(keys), self._num_workers)
        futures = []
        start = 0
        try:
            for worker in range(self._num_workers):
                stop = start + size + int(worker < remainder)
                futures.append(
                    self._pool.executor.submit(
                        _decode_lmdb_worker_chunk,
                        self._reader.lmdb_path,
                        self._reader.snapshot_id,
                        self._reader.frame_format,
                        config,
                        keys[start:stop],
                        layout.chunk(start, stop),
                    )
                )
                start = stop
        except BrokenProcessPool:
            self._retire_decoder(futures)
            return None
        return futures

    def _collect(self, futures: list[Future[dict[str, Any]]]) -> dict[str, Any] | None:
        """Collect in draw order, leaving a failed pool's draw unconsumed."""
        if not self._wait_for_decoder(futures):
            self._retire_decoder(futures)
            return None
        return _merge_worker_chunks(
            [future.result() for future in futures], self._reader.decode_config
        )

    def _wait_for_decoder(
        self,
        futures: "Sequence[Future[dict[str, Any]]]",
    ) -> bool:
        """Wait for submitted work while checking that its decoder survives."""
        assert self._pool is not None
        remaining = set(futures)
        while remaining:
            _, remaining = futures_wait(remaining, timeout=_DECODER_LIVENESS_INTERVAL)
            if remaining and self._pool.decoder_exited():
                return False
        return not any(
            isinstance(future.exception(), BrokenProcessPool) for future in futures
        )

    def _retire_decoder(self, futures: "Sequence[Future[dict[str, Any]]]") -> None:
        assert self._pool is not None
        self._pool.invalidate()
        for future in futures:
            future.cancel()

    @property
    def uniform_sampling_mass(self) -> float:
        """Return the pending draw's rank-averaged sampling mass."""
        return self._cursor.uniform_sampling_mass

    @property
    def uniform_nominal_mass(self) -> Fraction:
        """Return the nominal selection weight for the pending pass."""
        return self._cursor.uniform_nominal_mass

    @property
    def batch_pass_length(self) -> int:
        """Return the local length of the last consumed pass."""
        return self._cursor.batch_pass_length

    @property
    def planned_pass_length(self) -> int:
        """Return the local length of the pass containing the next draw."""
        return self._cursor.planned_pass_length

    def state_dict(self) -> dict[str, Any]:
        """Checkpoint consumed progress without serializing queued work."""
        return self._cursor.state_dict()

    def load_state_dict(
        self, state: dict[str, Any], *, initial_epoch: bool = False
    ) -> None:
        """Rewind the cursor and retire any outstanding decode."""
        if self._closed:
            raise RuntimeError("cannot restore a closed LMDB batch iterator")
        self._cursor.load_state_dict(state, initial_epoch=initial_epoch)
        self.discard_prefetch()

    @property
    def _can_prefetch(self) -> bool:
        # A stateful transform must run in draw order on the consumer.
        # Worker processes would each advance a private copy of its state.
        transform = self._reader.decode_config.frame_transform
        return transform is None or isinstance(transform, SampledFrameTransform)

    @property
    def layout_bound(self) -> bool:
        """Whether a pending or consumed draw fixes the current layout."""
        return self._cursor.started or self._cursor.pending is not None

    @property
    def closed(self) -> bool:
        """Whether this iterator has released its resources."""
        return self._closed

    def discard_prefetch(self) -> None:
        """Discard queued reads while preserving the shared pool's health state."""
        self._decoded = None
        futures, self._futures = self._futures, None
        if futures is not None:
            running = [future for future in futures if not future.cancel()]
            if running and not self._wait_for_decoder(running):
                self._retire_decoder(running)

    def close(self) -> None:
        """Finish or cancel prefetched work and release the decoder pool."""
        if self._closed:
            return
        self._closed = True
        self.discard_prefetch()
        if self._pool is not None:
            self._pool = None
            _release_lmdb_executor(self._num_workers)
