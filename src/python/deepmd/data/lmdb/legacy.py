# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reconstruction of scalar-only LMDB sampling plans."""

import logging
import time
from collections.abc import (
    Callable,
    Iterable,
    Sequence,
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
from .storage import (
    _decode_value,
    _read_frame,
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
    dataset: str,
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
    dataset : str
        Source path for missing record diagnostics.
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
        raw = _read_frame(transaction, key, frame_format, dataset=dataset)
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
    read_raw: Callable[[int], bytes],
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
    read_raw : Callable[[int], bytes]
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
    signature_ids = np.empty(frame_count, dtype=np.uint8)
    signature_map: dict[int, int] = {}
    next_log = time.monotonic() + _AVAILABILITY_LOG_SECONDS if report_progress else 0.0
    for start in range(0, frame_count, _AVAILABILITY_SCAN_CHUNK):
        stop = min(start + _AVAILABILITY_SCAN_CHUNK, frame_count)
        for position in range(start, stop):
            raw = read_raw(position)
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

    return _AvailabilityIndex(signature_ids, len(signature_map))


def _scan_selection(
    transaction: lmdb.Transaction,
    retained_keys: range | np.ndarray,
    key_bits: dict[str, int],
    path: str,
    frame_format: str,
) -> _AvailabilityIndex:
    """Index only the original records retained by this reader."""

    def read_raw(position: int) -> bytes:
        return _read_frame(
            transaction, retained_keys[position], frame_format, dataset=path
        )

    return _scan_availability_index(len(retained_keys), read_raw, key_bits, path)


def _scan_lmdb_path_sequential(
    path: str,
    retained_keys: range | np.ndarray,
    key_bits: dict[str, int],
    frame_format: str,
    log_config: WorkerLogConfig,
) -> _AvailabilityIndex:
    """Open an independent sequential reader in the scan worker."""
    log_config.configure()
    with (
        lmdb.open(
            path, readonly=True, lock=False, readahead=True, meminit=False
        ) as environment,
        environment.begin() as transaction,
    ):
        return _scan_selection(transaction, retained_keys, key_bits, path, frame_format)


def _scan_exact_availability(
    reader: "LmdbDataReader", key_bits: dict[str, int]
) -> _AvailabilityIndex:
    """Use a sequential worker when another reader shares the environment."""
    retained = (
        range(reader.nframes) if reader._keys_are_identity else reader._retained_keys
    )
    path = reader.lmdb_path
    report_progress = is_node_main_process()
    if report_progress:
        log.info(
            "LMDB label-availability scan started: dataset=%s, frames=%d, labels=%s",
            path,
            len(retained),
            [name for name in key_bits if not name.startswith("find_")],
        )
    with reader.sequential_transaction() as transaction:
        if transaction is not None:
            index = _scan_selection(
                transaction, retained, key_bits, path, reader.frame_format
            )
        else:
            if report_progress:
                log.info(
                    "LMDB label-availability scan uses an isolated sequential "
                    "reader because the random-read environment is shared: %s",
                    path,
                )
            with _create_lmdb_executor(1) as executor:
                index = executor.submit(
                    _scan_lmdb_path_sequential,
                    path,
                    retained,
                    key_bits,
                    reader.frame_format,
                    WorkerLogConfig.capture(),
                ).result()
    if report_progress:
        log.info(
            "LMDB label-availability scan completed: dataset=%s, frames=%d, "
            "groups=%d, index_dtype=%s",
            path,
            len(retained),
            index.signature_count,
            index.ids.dtype,
        )
    return index


def _scalar_group_index(
    reader: "LmdbDataReader", keys: Sequence[str]
) -> _AvailabilityIndex | None:
    """Reconstruct a scalar-only plan before sampling any of its batches."""
    # The same raw aliases feed the probe and the full scan. A saved key
    # outside the current canonical names never contributed to its partition.
    key_bits = {}
    for position, key in enumerate(keys):
        if key in reader.decode_config.data_requirements:
            key_bits[key] = key_bits[f"find_{key}"] = 1 << position
    for source, target in reader.decode_config.source_names.items():
        if target in key_bits:
            key_bits[source] = key_bits[target]
    if not key_bits or _probe_uniform_availability(
        reader._transaction(),
        _probe_keys(reader._retained_keys),
        reader.frame_format,
        reader.lmdb_path,
        key_bits,
    ):
        return None
    return _scan_exact_availability(reader, key_bits)
