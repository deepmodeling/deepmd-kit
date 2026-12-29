# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded prefetch and ordered collection of decoded batches."""

import logging
from concurrent.futures import (
    Future,
)
from concurrent.futures import wait as futures_wait
from concurrent.futures.process import (
    BrokenProcessPool,
)
from dataclasses import (
    dataclass,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from deepmd.data.fields import (
    DataBatch,
)

from .batch import (
    _merge_lmdb_chunks,
    _prepare_model_box,
)
from .fields import (
    SampledFrameTransform,
)
from .progress import (
    BatchCursor,
)
from .workers import (
    _acquire_lmdb_executor,
    _decode_lmdb_worker_chunk,
    _LmdbPoolEntry,
    _release_lmdb_executor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )

    from .layout import (
        BatchLayout,
    )

log = logging.getLogger(__name__)


#: Seconds between two liveness checks while waiting on the decoder pool. The
#: wait ends as soon as the chunks arrive, so this bounds only how long a pool
#: that has stopped delivering goes unnoticed.
_DECODER_LIVENESS_INTERVAL = 5.0


@dataclass
class _PendingBatch:
    """A batch handed to the decoder pool, and the indices that produced it.

    The indices are retained so that the batch can still be decoded in this
    process should the pool fail to deliver it.
    """

    indices: list[int]
    futures: list[Future[dict[str, Any]]]


class LmdbBatchIterator:
    """Deterministic same-nloc batches with parallel decode and one prefetch.

    The sampler remains in the parent process. Worker tasks receive only the
    selected integer frame keys and compact decoder state, so the dataset-wide
    metadata is never duplicated. Data tasks in the same rank share one
    process pool while retaining independent samplers and pending batches.
    Before a new pass is prefetched, samplers exposing ``set_epoch`` are
    advanced to the next deterministic shuffle state.

    Parameters
    ----------
    reader
        LMDB reader that owns metadata and the synchronous transaction.
    sampler
        Finite sized iterable yielding dataset-index batches.
    num_workers
        Decoder process count. Zero or one selects synchronous decoding.
    """

    def __init__(
        self,
        reader: "LmdbDataReader",
        sampler: Any,
        num_workers: int,
    ) -> None:
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}")
        self._reader = reader
        self._cursor = BatchCursor(reader, sampler)
        self._num_workers = num_workers
        self._pool: _LmdbPoolEntry | None = None
        self._pending: _PendingBatch | None = None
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
        self._cursor.commit()
        indices = self._cursor.indices()
        futures = self._offer(indices)
        if futures:
            self._pending = _PendingBatch(indices, futures)
        return batch

    def peek(self) -> dict[str, Any] | None:
        """Finish an already scheduled decode without drawing or committing a batch.

        A single consumer may offload this call between successive reads. It
        must join the decode before accessing the iterator again. Stateful
        transforms run only on the regular read path.
        """
        if self._decoded is not None:
            return self._decoded
        transform = self._reader.decode_config.frame_transform
        if transform is not None and not isinstance(transform, SampledFrameTransform):
            return None
        if self._closed or self._cursor.pending is None:
            return None
        self._decoded = self._read()
        return self._decoded

    def _read(self) -> dict[str, Any]:
        indices = self._cursor.indices()
        pending, self._pending = self._pending, None
        if pending is None:
            futures = self._offer(indices)
            if futures:
                pending = _PendingBatch(indices, futures)
        if pending is not None:
            batch = self._collect(pending)
        else:
            batch = self._reader.decode_batch(indices, draw=self._cursor.draw_key())
        _prepare_model_box(batch)
        if "n_node" in batch:
            # Atom and frame axes can have the same length in a ragged batch.
            # Filtering uses the resolved strides in either decoder mode.
            return DataBatch(batch, per_atom_strides=self._reader.per_atom_strides())
        return batch

    def _offer(self, indices: list[int]) -> list[Future[dict[str, Any]]] | None:
        """Hand a batch to the pool, or ``None`` if it will not take it."""
        if not self._worth_decoding_in_parallel(indices):
            return None
        if self._pool is None:
            self._pool = _acquire_lmdb_executor(self._num_workers)
        if not self._pool.healthy:
            return None
        try:
            return self._submit(indices)
        except BrokenProcessPool:
            self._lose_the_pool()
            return None

    def _collect(self, pending: _PendingBatch) -> dict[str, Any]:
        """Return a batch from the pool, decoding it here if the pool cannot.

        A decoder killed from outside -- by the kernel under memory pressure,
        or by a signal aimed at the session the run was launched from -- ends
        the batch one of two ways. Usually the pool notices and fails every
        future it holds. Should the decoder die midway through writing a
        result, however, the pool reads that partial result forever instead of
        reporting itself broken, and the run stops with no diagnosis and no
        error; punctuating the wait with a liveness check covers that case.
        """
        try:
            if self._wait_for_decoder(pending.futures):
                batch = _merge_lmdb_chunks(
                    [future.result() for future in pending.futures]
                )
                if self._reader.decode_config.frame_transform is None:
                    for key in ("natoms", "real_natoms_vec"):
                        batch[key] = batch[key].astype(np.int64, copy=False)
                return batch
        except BrokenProcessPool:
            pass
        self._lose_the_pool(pending.futures)
        return self._reader.decode_batch(pending.indices, draw=self._cursor.draw_key())

    def _wait_for_decoder(
        self,
        futures: "Sequence[Future[dict[str, Any]]]",
    ) -> bool:
        """Wait for submitted work while checking that its decoder survives."""
        remaining = set(futures)
        while remaining:
            _, remaining = futures_wait(remaining, timeout=_DECODER_LIVENESS_INTERVAL)
            if remaining and self._decoder_exited():
                return False
        return not any(
            isinstance(future.exception(), BrokenProcessPool) for future in futures
        )

    def _decoder_exited(self) -> bool:
        """Whether any decoder has exited, which the pool reports nowhere else."""
        processes = getattr(self._pool.executor, "_processes", None) or {}
        return any(process.exitcode is not None for process in processes.values())

    def _lose_the_pool(self, futures: "Sequence[Future[dict[str, Any]]]" = ()) -> None:
        """Disable the pool for every iterator sharing it, reporting it once."""
        for future in futures:
            future.cancel()
        if self._pool is None or not self._pool.healthy:
            return
        self._pool.healthy = False
        log.warning(
            "An LMDB decoder process exited unexpectedly; decoding continues "
            "in the training process. Throughput may drop. Set "
            "DP_LMDB_NUM_WORKERS=1 to select in-process decoding from the "
            "start, and launch the run under nohup or setsid so that the "
            "decoders outlive the session that started it."
        )

    @property
    def uniform_sampling_mass(self) -> float:
        """Return the pending draw's rank-averaged sampling mass."""
        return self._cursor.uniform_sampling_mass

    @property
    def uniform_nominal_mass(self) -> float:
        """Return the mean sampling mass of this pass."""
        return self._cursor.uniform_nominal_mass

    @property
    def batch_pass_length(self) -> int:
        """Return the local length of the last consumed pass."""
        return self._cursor.batch_pass_length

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
        self._discard_prefetch()

    def _submit(self, indices: list[int]) -> list[Future[dict[str, Any]]]:
        """Submit one batch as balanced contiguous chunks.

        The batch layout is resolved here rather than per chunk, so that every
        chunk decodes to the same field shapes and the results concatenate.
        """
        original_keys = self._reader.original_keys(indices)
        layout = self._reader.batch_layout(indices, draw=self._cursor.draw_key())
        workers = min(self._num_workers, len(original_keys))
        base_size, remainder = divmod(len(original_keys), workers)
        chunks: list[tuple[list[int], BatchLayout]] = []
        start = 0
        for worker_index in range(workers):
            stop = start + base_size + int(worker_index < remainder)
            chunks.append((original_keys[start:stop], layout.chunk(start, stop)))
            start = stop
        decode_config = self._reader.worker_decode_config()
        return [
            self._pool.executor.submit(
                _decode_lmdb_worker_chunk,
                self._reader.lmdb_path,
                self._reader.frame_format,
                decode_config,
                chunk,
                chunk_layout,
            )
            for chunk, chunk_layout in chunks
        ]

    def _worth_decoding_in_parallel(self, indices: list[int]) -> bool:
        """Whether process decoding amortizes its scheduling and IPC cost."""
        return self._num_workers > 1 and len(indices) >= self._num_workers

    @property
    def started(self) -> bool:
        """Whether this iterator has acquired the shared process pool."""
        return self._pool is not None

    @property
    def closed(self) -> bool:
        """Whether this iterator has released its resources."""
        return self._closed

    def _discard_prefetch(self) -> None:
        """Discard queued reads while preserving the shared pool's health state."""
        self._decoded = None
        if self._pending is not None:
            running = [
                future for future in self._pending.futures if not future.cancel()
            ]
            if running and not self._wait_for_decoder(running):
                self._lose_the_pool(running)
            self._pending = None

    def close(self) -> None:
        """Finish or cancel prefetched work and release the decoder pool."""
        if self._closed:
            return
        self._closed = True
        self._discard_prefetch()
        if self._pool is not None:
            self._pool = None
            _release_lmdb_executor(self._num_workers)
