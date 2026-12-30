# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB environments, transactions and structural metadata."""

from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np

from .fields import (
    _decode_array,
    _is_encoded_array,
)

# Process-level cache: python-lmdb does not allow opening the same path twice
# in one process.  We ref-count so the Environment is closed (and freed from
# the cache) once every reader that shares it is garbage-collected.
_ENV_CACHE: dict[str, tuple[lmdb.Environment, int]] = {}


def _open_lmdb(path: str, *, sequential: bool = False) -> lmdb.Environment:
    """Open (or reuse) a readonly LMDB environment with reference counting.

    The python-lmdb binding raises ``lmdb.Error`` if the same path is opened
    more than once in a single process.  We cache by resolved absolute path
    and bump a reference count.  Call :func:`_close_lmdb` when done to
    decrement the count; when it reaches zero the environment is closed and
    removed from the cache.

    Parameters
    ----------
    path : str
        Path to the LMDB directory.

    sequential : bool, optional
        Whether the caller reads frames in ascending key order. Kernel
        readahead is then left on, which turns the many small faults such a
        walk would make into few large reads. Measured against NFS: 45 000
        frames/s with readahead against 1 300 without. A caller reading in
        shuffled order leaves this false, where readahead instead fetches
        neighbours it will not use and costs about 12% of the throughput.

        One path admits one environment, so a path already open keeps the
        setting its first caller asked for.

    Returns
    -------
    lmdb.Environment
        The shared read-only environment for ``path``.
    """
    resolved = str(Path(path).resolve())
    entry = _ENV_CACHE.get(resolved)
    if entry is not None:
        env, refcount = entry
        _ENV_CACHE[resolved] = (env, refcount + 1)
        return env
    env = lmdb.open(
        path, readonly=True, lock=False, readahead=sequential, meminit=False
    )
    _ENV_CACHE[resolved] = (env, 1)
    return env


def _close_lmdb(path: str) -> None:
    """Decrement the ref-count for *path* and close the env when it hits zero."""
    resolved = str(Path(path).resolve())
    entry = _ENV_CACHE.get(resolved)
    if entry is None:
        return
    env, refcount = entry
    if refcount <= 1:
        del _ENV_CACHE[resolved]
        env.close()
    else:
        _ENV_CACHE[resolved] = (env, refcount - 1)


def _read_metadata(txn: lmdb.Transaction) -> dict:
    """Read and decode __metadata__ from LMDB transaction."""
    raw = txn.get(b"__metadata__")
    if raw is None:
        raise ValueError("LMDB file missing __metadata__ key")
    return msgpack.unpackb(raw, raw=False)


def _read_metadata_of(path: str) -> dict:
    """Read ``__metadata__`` through an environment that keeps readahead on.

    The value is a single contiguous run of overflow pages -- hundreds of
    megabytes once the writer records a per-frame table. ``MDB_NORDAHEAD``,
    which a reader of shuffled frames asks :func:`_open_lmdb` for, advises
    the kernel ``MADV_RANDOM`` over the whole map, and that turns this
    sequential run into one synchronous fault per 4 KiB page. Measured
    against NFS on a 665 MiB table: 379 s without readahead, 8.2 s with it.

    The environment is closed before the caller opens its own, because
    python-lmdb refuses a second open of one path. A path already open for
    frame serving is read through that environment instead, its pages being
    warm by then in the only case that matters.

    Parameters
    ----------
    path : str
        Path to the LMDB directory.

    Returns
    -------
    dict
        The decoded metadata mapping.
    """
    env = _open_lmdb(path, sequential=True)
    try:
        with env.begin() as transaction:
            return _read_metadata(transaction)
    finally:
        _close_lmdb(path)


def _parse_metadata(meta: dict) -> tuple[int, str, list[int]]:
    """Parse LMDB metadata into (nframes, frame_fmt, natoms_per_type).

    Handles system_info as list or dict, and natoms as plain ints or encoded arrays.
    """
    nframes = meta["nframes"]
    frame_fmt = meta.get("frame_idx_fmt", "012d")
    raw_sys_info = meta.get("system_info", {})

    if isinstance(raw_sys_info, list):
        sys_info = raw_sys_info[0] if raw_sys_info else {}
    else:
        sys_info = raw_sys_info

    raw_natoms = sys_info.get("natoms", [])
    natoms_per_type = []
    for item in raw_natoms:
        if _is_encoded_array(item):
            natoms_per_type.append(int(_decode_array(item).item()))
        else:
            natoms_per_type.append(int(item))

    return nframes, frame_fmt, natoms_per_type


def _frame_nloc(raw: bytes, fallback: int) -> int:
    """Read the encoded type-array length without materializing the array."""
    record = msgpack.unpackb(raw, raw=False)
    types = record.get("atom_types", record.get("atype"))
    if isinstance(types, dict):
        shape = types.get("shape") or types.get(b"shape")
        if shape:
            return int(shape[0])
    return fallback


def _frame_table(meta: dict, key: str) -> np.ndarray | None:
    """Read a per-frame integer table, accepting arrays and lists."""
    values = meta.get(key)
    if values is None:
        return None
    if _is_encoded_array(values):
        return (
            _decode_array(values, copy=False).reshape(-1).astype(np.int32, copy=False)
        )
    return np.fromiter(values, dtype=np.int32, count=len(values))


def _frame_nlocs(
    meta: dict, env: lmdb.Environment, frame_format: str, fallback: int
) -> np.ndarray:
    """Atom counts are required for planning even on files without a table."""
    counts = _frame_table(meta, "frame_nlocs")
    if counts is not None:
        return counts
    counts = np.empty(meta["nframes"], dtype=np.int32)
    with env.begin() as txn:
        for index in range(len(counts)):
            raw = txn.get(format(index, frame_format).encode())
            counts[index] = _frame_nloc(raw, fallback) if raw is not None else fallback
    return counts


def _group_positions_by_value(values: np.ndarray) -> dict[int, np.ndarray]:
    """Group the positions of ``values`` by the value each holds.

    Sorting once and cutting at the value boundaries keeps the work inside
    NumPy. Accumulating Python lists instead costs one interpreter iteration
    and one boxed integer per element, which at the 10^8 frames a large LMDB
    holds is minutes of runtime and tens of gigabytes of resident memory.

    Parameters
    ----------
    values : numpy.ndarray
        Integer values to group by, with shape ``(n,)``.

    Returns
    -------
    dict[int, numpy.ndarray]
        Value → the ascending positions holding it. Each array is a slice of
        one shared buffer, so the mapping costs one extra array in total.
    """
    if values.size == 0:
        return {}
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    cuts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    starts = np.concatenate(([0], cuts))
    stops = np.concatenate((cuts, [values.size]))
    return {
        int(ordered[start]): order[start:stop]
        for start, stop in zip(starts.tolist(), stops.tolist(), strict=True)
    }
