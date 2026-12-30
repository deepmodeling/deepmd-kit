# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reconstruction of scalar-only LMDB sampling plans."""

import logging
import time
from collections.abc import (
    Callable,
    Iterable,
    Sequence,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import lmdb
import msgpack
import numpy as np

from deepmd.loggers import (
    WorkerLogConfig,
    is_node_main_process,
)

from .availability import (
    _AvailabilityIndex,
)
from .fields import (
    _decode_value,
)
from .storage import (
    _ENV_CACHE,
    _close_lmdb,
    _open_lmdb,
    _parse_metadata,
    _read_metadata,
)
from .workers import (
    _create_lmdb_executor,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb.reader import (
        LmdbDataReader,
    )

log = logging.getLogger(__name__)


_AVAILABILITY_PROBE_FRAMES = 256
_AVAILABILITY_SCAN_CHUNK = 4096
_AVAILABILITY_LOG_SECONDS = 60.0


def _raw_frame_availability(
    raw: bytes,
    key_bits: dict[str, int],
) -> int:
    """Return one undecoded frame's selected availability bit mask.

    A selected field is available when the frame carries it unless an
    explicit ``find_*`` flag says otherwise. Fields outside
    ``key_bits`` are deliberately ignored, so auxiliary raw data cannot alter
    a training run's batch partition.

    Only the msgpack map is walked; the arrays it describes stay encoded.

    Parameters
    ----------
    raw : bytes
        The msgpack payload of one LMDB frame.
    key_bits : dict[str, int]
        Bit assigned to each source name of an availability-sensitive field.

    Returns
    -------
    int
        Availability mask in ``key_bits`` bit positions.
    """
    frame = msgpack.unpackb(raw, raw=False)
    present = 0
    explicit_known = 0
    explicit_true = 0
    for name, value in frame.items():
        bit = key_bits.get(name)
        if bit is None:
            continue
        if name.startswith("find_"):
            explicit_known |= bit
            if float(np.asarray(_decode_value(value)).item()) != 0.0:
                explicit_true |= bit
        else:
            present |= bit
    return present & (~explicit_known | explicit_true)


def _probe_keys(keys: np.ndarray) -> np.ndarray:
    """Positions used to select the version-one grouping strategy."""
    if len(keys) <= _AVAILABILITY_PROBE_FRAMES:
        return keys
    positions = np.arange(_AVAILABILITY_PROBE_FRAMES, dtype=np.int64)
    return keys[positions * len(keys) // _AVAILABILITY_PROBE_FRAMES]


def _probe_uniform_availability(
    transaction: lmdb.Transaction,
    keys: Iterable[int],
    frame_format: str,
    key_bits: dict[str, int],
) -> bool:
    """Whether the sampled frames all supply the same labels.

    Parameters
    ----------
    transaction : lmdb.Transaction
        Open read transaction on the LMDB environment.
    keys : Iterable[int]
        Integer LMDB frame keys to probe, already reduced to a bounded
        sample by :func:`_probe_keys`.
    frame_format : str
        Format specification for integer LMDB frame keys.
    key_bits : dict[str, int]
        Source names and their bits for the active consumer.

    Returns
    -------
    bool
        True when every probed frame supplies the same labels. A dataset
        larger than the sample may still be mixed. The probe reproduces
        the grouping decision encoded by a version-one sampler cursor.
    """
    reference: int | None = None
    for key in keys:
        raw = transaction.get(format(int(key), frame_format).encode())
        if raw is None:
            continue
        availability = _raw_frame_availability(raw, key_bits)
        if reference is None:
            reference = availability
        elif availability != reference:
            return False
    return True


def _widen_signature_ids(ids: np.ndarray, written: int) -> np.ndarray:
    """Return the next wider unsigned ID buffer, preserving written entries."""
    widths = {
        np.dtype(np.uint8): np.dtype(np.uint16),
        np.dtype(np.uint16): np.dtype(np.uint32),
        np.dtype(np.uint32): np.dtype(np.uint64),
    }
    target_dtype = widths.get(ids.dtype)
    if target_dtype is None:
        raise OverflowError("LMDB availability signatures exceed uint64 capacity")
    widened = np.empty(ids.shape, dtype=target_dtype)
    widened[:written] = ids[:written]
    return widened


def _scan_availability_index(
    frame_count: int,
    read_raw: Callable[[int], bytes | None],
    key_bits: dict[str, int],
    dataset: str,
) -> _AvailabilityIndex:
    """Build compact signature IDs with one exact source scan.

    The scan stores one unsigned integer per frame and one dictionary entry per
    distinct signature. It never accumulates frame indices as Python objects.

    Parameters
    ----------
    frame_count : int
        Number of positions in the index domain.
    read_raw : Callable[[int], bytes or None]
        Function returning the encoded frame for one domain position.
    key_bits : dict[str, int]
        Source names and their bits defining the partition.
    dataset : str
        Dataset path included in progress messages.

    Returns
    -------
    _AvailabilityIndex
        Compact signature IDs aligned with domain positions.
    """
    report_progress = is_node_main_process()
    if report_progress:
        log.info(
            "LMDB label-availability scan started: dataset=%s, frames=%d, labels=%s",
            dataset,
            frame_count,
            [name for name in key_bits if not name.startswith("find_")],
        )

    signature_ids = np.empty(frame_count, dtype=np.uint8)
    signature_map: dict[int, int] = {}
    next_log = time.monotonic() + _AVAILABILITY_LOG_SECONDS if report_progress else 0.0
    for start in range(0, frame_count, _AVAILABILITY_SCAN_CHUNK):
        stop = min(start + _AVAILABILITY_SCAN_CHUNK, frame_count)
        for position in range(start, stop):
            raw = read_raw(position)
            if raw is None:
                raise RuntimeError(
                    f"LMDB frame at position {position} is missing from {dataset}"
                )
            signature = _raw_frame_availability(raw, key_bits)
            signature_id = signature_map.get(signature)
            if signature_id is None:
                signature_id = len(signature_map)
                signature_map[signature] = signature_id
                if signature_id > np.iinfo(signature_ids.dtype).max:
                    signature_ids = _widen_signature_ids(signature_ids, position)
            signature_ids[position] = signature_id

        if report_progress:
            now = time.monotonic()
            if stop < frame_count and now >= next_log:
                log.info(
                    "LMDB label-availability scan progress: dataset=%s, "
                    "frames=%d/%d (%.1f%%)",
                    dataset,
                    stop,
                    frame_count,
                    100.0 * stop / frame_count,
                )
                next_log = now + _AVAILABILITY_LOG_SECONDS

    if report_progress:
        log.info(
            "LMDB label-availability scan completed: dataset=%s, frames=%d, "
            "groups=%d, index_dtype=%s",
            dataset,
            frame_count,
            len(signature_map),
            signature_ids.dtype,
        )
    return _AvailabilityIndex(signature_ids, len(signature_map))


def _scan_lmdb_path_sequential(
    lmdb_path: str,
    key_bits: dict[str, int],
    log_config: WorkerLogConfig,
) -> _AvailabilityIndex:
    """Scan a complete LMDB under a sequential-readahead environment."""
    log_config.configure()
    environment = lmdb.open(
        lmdb_path,
        readonly=True,
        lock=False,
        readahead=True,
        meminit=False,
    )
    try:
        with environment.begin() as transaction:
            metadata = _read_metadata(transaction)
        frame_count, frame_format, _natoms_per_type = _parse_metadata(metadata)
        with environment.begin() as transaction:

            def read_raw(position: int) -> bytes | None:
                return transaction.get(format(position, frame_format).encode())

            return _scan_availability_index(
                frame_count,
                read_raw,
                key_bits,
                lmdb_path,
            )
    finally:
        environment.close()


def _scan_lmdb_path_in_worker(
    lmdb_path: str,
    key_bits: dict[str, int],
) -> _AvailabilityIndex:
    """Run a sequential scan outside a process holding this LMDB open."""
    executor = _create_lmdb_executor(1)
    try:
        return executor.submit(
            _scan_lmdb_path_sequential,
            lmdb_path,
            key_bits,
            WorkerLogConfig.capture(),
        ).result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def _scan_exact_availability(
    reader: "LmdbDataReader",
    key_bits: dict[str, int],
) -> _AvailabilityIndex:
    """Build the exact index under sequential kernel readahead."""

    def scan(transaction: lmdb.Transaction) -> _AvailabilityIndex:
        def read_raw(position: int) -> bytes | None:
            original_key = int(reader._retained_keys[position])
            return transaction.get(format(original_key, reader._frame_fmt).encode())

        return _scan_availability_index(
            reader.nframes,
            read_raw,
            key_bits,
            reader.lmdb_path,
        )

    environment = reader._env
    if environment is None:
        raise RuntimeError("cannot scan a closed LMDB reader")
    if bool(environment.flags().get("readahead", False)):
        return scan(reader._transaction())

    resolved = str(Path(reader.lmdb_path).resolve())
    cache_entry = _ENV_CACHE.get(resolved)
    owns_environment_exclusively = (
        cache_entry is not None
        and cache_entry[0] is environment
        and cache_entry[1] == 1
    )
    if not owns_environment_exclusively:
        if is_node_main_process():
            log.info(
                "LMDB label-availability scan uses an isolated sequential "
                "reader because the random-read environment is shared: %s",
                reader.lmdb_path,
            )
        source_index = _scan_lmdb_path_in_worker(
            reader.lmdb_path,
            key_bits,
        )
        if reader._keys_are_identity:
            return source_index
        return _AvailabilityIndex(
            source_index.ids[reader._retained_keys],
            source_index.signature_count,
        )

    transaction = reader._txn
    if transaction is not None:
        transaction.abort()
    reader._txn = None
    reader._env = None
    _close_lmdb(reader.lmdb_path)
    try:
        sequential_environment = _open_lmdb(reader.lmdb_path, sequential=True)
        with sequential_environment.begin() as sequential_transaction:
            return scan(sequential_transaction)
    finally:
        _close_lmdb(reader.lmdb_path)
        reader._env = _open_lmdb(reader.lmdb_path, sequential=False)
        reader._txn = reader._env.begin()


def _scalar_group_index(
    reader: "LmdbDataReader", keys: Sequence[str]
) -> _AvailabilityIndex | None:
    """Reconstruct a scalar-only plan before sampling any of its batches."""
    # The same raw aliases feed the probe and the full scan. A saved key
    # outside the current canonical names never contributed to its partition.
    key_bits = {}
    for position, key in enumerate(keys):
        if key in reader._data_requirements:
            key_bits[key] = key_bits[f"find_{key}"] = 1 << position
    for source, target in reader._decode_config.source_names.items():
        if target in key_bits:
            key_bits[source] = key_bits[target]
    if not key_bits or _probe_uniform_availability(
        reader._transaction(),
        _probe_keys(reader._retained_keys),
        reader.frame_format,
        key_bits,
    ):
        return None
    return _scan_exact_availability(reader, key_bits)
