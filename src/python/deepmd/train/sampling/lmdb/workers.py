# SPDX-License-Identifier: LGPL-3.0-or-later
"""Process-local LMDB transactions and shared decoder pools."""

import logging
import multiprocessing
import os
import signal
import threading
from collections import (
    OrderedDict,
)
from concurrent.futures import (
    ProcessPoolExecutor,
)
from contextlib import (
    ExitStack,
)
from dataclasses import (
    dataclass,
)
from typing import (
    Any,
)

import lmdb
import numpy as np

from deepmd.data.lmdb.batch import (
    _merge_lmdb_chunks,
    decode_lmdb_batch,
)
from deepmd.data.lmdb.fields import (
    LmdbDecodeConfig,
)
from deepmd.data.lmdb.layout import (
    BatchLayout,
)
from deepmd.data.lmdb.storage import (
    read_snapshot,
)

log = logging.getLogger(__name__)

# A pooled decoder can outlive many input datasets. Limit resident read
# transactions per process and retain the most recently used sources.
_WORKER_CACHE_SIZE = 128
_WORKER_LMDB_READERS: OrderedDict[
    str,
    tuple[tuple[int, int, int], lmdb.Transaction, ExitStack],
] = OrderedDict()


def get_lmdb_num_workers() -> int:
    """Return the per-rank LMDB decoder process count.

    ``DP_LMDB_NUM_WORKERS`` provides an explicit override. The automatic policy
    limits one rank to 32 workers and approximately 64 workers per node, then
    respects the process CPU affinity. Values zero and one select synchronous
    decoding.

    Returns
    -------
    int
        Number of LMDB decoder processes.

    Raises
    ------
    ValueError
        If ``DP_LMDB_NUM_WORKERS`` is not a non-negative integer.
    """
    configured = os.environ.get("DP_LMDB_NUM_WORKERS")
    if configured is not None:
        try:
            workers = int(configured)
        except ValueError:
            raise ValueError(
                "DP_LMDB_NUM_WORKERS must be a non-negative integer, "
                f"got {configured!r}"
            ) from None
        if workers < 0:
            raise ValueError(
                f"DP_LMDB_NUM_WORKERS must be non-negative, got {configured!r}"
            )
        return workers

    try:
        available_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        available_cpus = os.cpu_count() or 1
    try:
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    except ValueError:
        raise ValueError(
            "LOCAL_WORLD_SIZE must be a positive integer, "
            f"got {os.environ['LOCAL_WORLD_SIZE']!r}"
        ) from None
    if local_world_size <= 0:
        raise ValueError(f"LOCAL_WORLD_SIZE must be positive, got {local_world_size}")

    cpu_share = max(1, available_cpus // local_world_size)
    node_share = max(1, 64 // local_world_size)
    return min(32, cpu_share, node_share)


def _decode_lmdb_worker_chunk(
    lmdb_path: str,
    snapshot_id: tuple[int, int, int],
    frame_format: str,
    config: LmdbDecodeConfig,
    original_keys: list[int],
    layout: BatchLayout,
) -> dict[str, Any]:
    """Decode one chunk using process-local LMDB state.

    ``layout`` is this chunk's slice of the batch layout decided by the parent
    process. Deriving it there rather than per chunk is what lets
    :func:`_merge_lmdb_chunks` concatenate the results.
    """
    readers = _WORKER_LMDB_READERS
    reader = readers.get(lmdb_path)
    if reader is not None and reader[0] == snapshot_id:
        readers.move_to_end(lmdb_path)
        transaction = reader[1]
    else:
        # Reopening a replaced database must first release the old mapping,
        # even when its transaction number matches that of the replacement.
        if reader is not None or len(readers) >= _WORKER_CACHE_SIZE:
            expired = lmdb_path if reader is not None else next(iter(readers))
            readers.pop(expired)[2].close()
        with ExitStack() as resources:
            actual, transaction = resources.enter_context(read_snapshot(lmdb_path))
            if actual != snapshot_id:
                raise RuntimeError(
                    f"LMDB changed while opening a worker reader: {lmdb_path}"
                )
            readers[lmdb_path] = snapshot_id, transaction, resources.pop_all()
    batch = decode_lmdb_batch(
        transaction,
        original_keys,
        frame_format,
        config,
        layout,
    )
    if config.frame_transform is None:
        # Both structural tables contain the same per-frame counts. Transfer
        # a single array at the width of its largest count through the process
        # pipe. A transform may have supplied two independent tables.
        counts = batch["natoms"]
        packed = counts.astype(np.min_scalar_type(int(counts.max())), copy=False)
        batch["natoms"] = packed
        batch["real_natoms_vec"] = packed
    return batch


def _merge_worker_chunks(
    chunks: list[dict[str, Any]], config: LmdbDecodeConfig
) -> dict[str, Any]:
    """Restore independent int64 tables after concatenating packed counts."""
    batch = _merge_lmdb_chunks(chunks)
    if config.frame_transform is None:
        for key in ("natoms", "real_natoms_vec"):
            batch[key] = batch[key].astype(np.int64, copy=False)
    return batch


@dataclass
class _LmdbPoolEntry:
    """Reference-counted process pool shared by data tasks in one rank.

    Attributes
    ----------
    executor : ProcessPoolExecutor
        The pool itself.
    users : int
        Number of iterators holding the pool, which is retired by its last one.
    healthy : bool
        Whether the pool still decodes. Losing a decoder disables the pool for
        every iterator sharing it, and marks it as one that must not be waited
        on: a pool stuck reading the partial result of a decoder killed
        mid-write never finishes shutting down.
    """

    executor: ProcessPoolExecutor
    users: int
    healthy: bool = True

    def decoder_exited(self) -> bool:
        """Detect an exit even if the executor waits for an incomplete result."""
        processes = getattr(self.executor, "_processes", None) or {}
        return not self.healthy or any(
            process.exitcode is not None for process in processes.values()
        )

    def invalidate(self) -> None:
        """Stop submissions across all users and report the failure once."""
        with _LMDB_POOL_LOCK:
            if not self.healthy:
                return
            self.healthy = False
        log.warning(
            "An LMDB decoder process exited unexpectedly. Decoding continues "
            "in the training process. Set DP_LMDB_NUM_WORKERS=1 to disable "
            "multiprocessing."
        )


_LMDB_POOL_LOCK = threading.Lock()
_LMDB_POOLS: dict[int, _LmdbPoolEntry] = {}


def _detach_decoder_from_session() -> None:
    """Shield a decoder from the hangup that ends its launching session.

    A decoder is a background helper of the training process and owns no
    terminal, so the ``SIGHUP`` delivered when the session a run was launched
    from goes away carries no meaning for it, while the default disposition
    makes it fatal. The signals by which a run is actually stopped, ``SIGINT``
    and ``SIGTERM``, keep their disposition.

    This protects the decoders alone. It is effective because the pool is
    built on the ``spawn`` start method, whose workers are direct children of
    the training process with no intermediary of their own to lose.
    """
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def _create_lmdb_executor(num_workers: int) -> ProcessPoolExecutor:
    """Create a CUDA-safe LMDB decoder process pool.

    The ``spawn`` start method is chosen over ``forkserver`` for the sake of
    the shielding above: a fork server is an unshielded intermediary whose own
    death is reported as the death of every decoder it started, which breaks
    the pool however well the decoders themselves are protected.
    """
    return ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_detach_decoder_from_session,
    )


def _acquire_lmdb_executor(num_workers: int) -> _LmdbPoolEntry:
    """Acquire the process-wide pool for one worker count."""
    with _LMDB_POOL_LOCK:
        entry = _LMDB_POOLS.get(num_workers)
        if entry is None:
            entry = _LmdbPoolEntry(
                executor=_create_lmdb_executor(num_workers),
                users=0,
            )
            _LMDB_POOLS[num_workers] = entry
        entry.users += 1
        return entry


def _release_lmdb_executor(num_workers: int) -> None:
    """Release one pool user and stop the pool after its final user."""
    retired: _LmdbPoolEntry | None = None
    with _LMDB_POOL_LOCK:
        entry = _LMDB_POOLS.get(num_workers)
        if entry is None:
            return
        entry.users -= 1
        if entry.users == 0:
            retired = entry
            del _LMDB_POOLS[num_workers]
    if retired is not None:
        if not retired.healthy:
            _dismantle_lmdb_executor(retired.executor)
        retired.executor.shutdown(wait=retired.healthy, cancel_futures=True)


def _dismantle_lmdb_executor(executor: ProcessPoolExecutor) -> None:
    """Force a pool that stopped delivering to finish shutting down.

    A pool reading the partial result of a decoder killed mid-write waits for
    bytes that never arrive, because the training process itself holds the
    last write end of that queue. The interpreter joins every pool manager
    thread before it exits, so a run would complete its training and then
    never terminate. Closing the write end delivers the awaited end of file;
    the surviving decoders are stopped first so that none of them writes into
    a queue about to close. The pool offers no public way to release a manager
    thread already committed to a read.
    """
    for process in list((getattr(executor, "_processes", None) or {}).values()):
        if process.exitcode is None:
            process.kill()
    writer = getattr(getattr(executor, "_result_queue", None), "_writer", None)
    if writer is not None:
        writer.close()
