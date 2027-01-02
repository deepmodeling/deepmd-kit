# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB environments, transactions and structural metadata."""

from collections.abc import (
    Iterator,
)
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)
from threading import (
    RLock,
)
from typing import (
    Any,
)

import lmdb
import numpy as np

from deepmd.files.identity import (
    FileIdentity,
    file_identity,
)

from .codec import (
    decode_array,
    is_array,
    unpack_record,
)

# python-lmdb permits only one open environment per data file in each process.
_ENV_CACHE: dict[FileIdentity, tuple[lmdb.Environment, int]] = {}
_ENV_LOCK = RLock()
_INT32_MAX = int(np.iinfo(np.int32).max)


def _source_suffix(source: str | None) -> str:
    """Format an optional dataset path for diagnostic messages."""
    return f" in {source!r}" if source is not None else ""


def _frame_key(frame_index: int, frame_format: str) -> bytes:
    """Encode an integer LMDB frame index using its declared key format."""
    return format(int(frame_index), frame_format).encode()


def _read_optional_frame(
    transaction: lmdb.Transaction,
    frame_index: int,
    frame_format: str,
) -> bytes | None:
    """Read one raw LMDB record by integer frame index, or ``None`` if absent."""
    return transaction.get(_frame_key(frame_index, frame_format))


def _read_frame(
    transaction: lmdb.Transaction,
    frame_index: int,
    frame_format: str,
    *,
    dataset: str,
) -> bytes:
    """Read a required record, identifying the source and original key on failure."""
    key = _frame_key(frame_index, frame_format)
    raw = transaction.get(key)
    if raw is None:
        raise IndexError(
            f"LMDB frame {int(frame_index)} (key {key.decode()!r}) "
            f"not found in {dataset!r}"
        )
    return raw


def _is_lmdb_open(path: str) -> bool:
    """Whether any reader in this process holds the environment."""
    return file_identity(Path(path) / "data.mdb") in _ENV_CACHE


@contextmanager
def read_snapshot(
    path: str, *, sequential: bool = False
) -> Iterator[tuple[tuple[int, int, int], lmdb.Transaction]]:
    """Share a read-only mapping and bind the transaction to its file identity.

    A worker can release its last reference after the file has been replaced.
    The identity from acquisition determines which mapping to close. The first
    reader selects readahead for the lifetime of the mapping.
    """
    data = Path(path) / "data.mdb"
    identity = file_identity(data)
    if len(identity) != 2:
        raise FileNotFoundError(f"Missing LMDB data file: {data}")
    with _ENV_LOCK:
        entry = _ENV_CACHE.get(identity)
        if entry is None:
            env = lmdb.open(
                path, readonly=True, lock=False, readahead=sequential, meminit=False
            )
            refcount = 0
        else:
            env, refcount = entry
        _ENV_CACHE[identity] = (env, refcount + 1)
    try:
        with env.begin() as txn:
            if file_identity(data) != identity:
                raise RuntimeError(f"LMDB changed while opening {path!r}")
            yield (*identity, txn.id()), txn
    finally:
        with _ENV_LOCK:
            _, refcount = _ENV_CACHE[identity]
            if refcount == 1:
                del _ENV_CACHE[identity]
                env.close()
            else:
                _ENV_CACHE[identity] = (env, refcount - 1)


def _read_metadata(txn: lmdb.Transaction) -> dict[str, Any]:
    """Read and decode __metadata__ from LMDB transaction."""
    raw = txn.get(b"__metadata__")
    if raw is None:
        raise ValueError("LMDB file missing __metadata__ key")
    return unpack_record(raw)


def _parse_nframes(meta: dict[str, Any], *, source: str | None = None) -> int:
    """Validate and return the declared non-negative integer frame count."""
    nframes = meta.get("nframes")
    if type(nframes) is not int or nframes < 0:
        raise ValueError(
            f"Invalid LMDB frame count: {nframes!r}{_source_suffix(source)}"
        )
    return nframes


def _validate_frame_format(
    frame_format: Any,
    nframes: int = 0,
    *,
    source: str | None = None,
) -> str:
    """Verify that ``frame_format`` losslessly encodes non-negative decimal keys."""
    if not isinstance(frame_format, str):
        raise ValueError(
            f"Invalid LMDB frame key format: {frame_format!r}{_source_suffix(source)}"
        )
    # 0 checks padding, 10 rejects non-decimal bases and trailing-zero padding,
    # and 10**18 + 1 exceeds float64 integer precision to reject float formats.
    samples = (0, 10, 10**18 + 1, nframes - 1) if nframes > 1 else (0, 10, 10**18 + 1)
    for sample in samples:
        try:
            key = format(sample, frame_format)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid LMDB frame key format {frame_format!r}"
                f"{_source_suffix(source)}"
            ) from exc
        if not key.isascii() or not key.isdecimal() or int(key) != sample:
            raise ValueError(
                f"Invalid LMDB frame key format {frame_format!r}"
                f"{_source_suffix(source)}"
            )
    return frame_format


def _parse_metadata(
    meta: dict[str, Any], *, source: str | None = None
) -> tuple[int, str, list[int]]:
    """Parse and validate LMDB metadata into (nframes, frame_fmt, natoms_per_type).

    Handles ``system_info`` as a list or dict, and ``natoms`` entries as plain
    integers or single-element encoded integer arrays.
    """
    if not isinstance(meta, dict):
        raise ValueError(
            f"Invalid LMDB metadata{_source_suffix(source)}: expected a mapping"
        )
    nframes = _parse_nframes(meta, source=source)
    frame_fmt = _validate_frame_format(
        meta.get("frame_idx_fmt", "012d"), nframes, source=source
    )
    raw_sys_info = meta.get("system_info")
    if raw_sys_info is None:
        sys_info: dict[str, Any] = {}
    elif isinstance(raw_sys_info, list):
        sys_info = raw_sys_info[0] if raw_sys_info else {}
    else:
        sys_info = raw_sys_info
    if not isinstance(sys_info, dict):
        raise ValueError(
            f"Invalid LMDB system_info{_source_suffix(source)}: expected a mapping"
        )

    raw_natoms = sys_info.get("natoms", [])
    if not isinstance(raw_natoms, (list, tuple)):
        raise ValueError(
            f"Invalid LMDB system_info.natoms{_source_suffix(source)}: "
            "expected a sequence"
        )
    natoms_per_type = []
    for item in raw_natoms:
        if is_array(item):
            try:
                array = decode_array(item, copy=False)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid LMDB natoms entry{_source_suffix(source)}: {item!r}"
                ) from exc
            if array.size != 1 or array.dtype.kind not in "iu":
                raise ValueError(
                    f"Invalid LMDB natoms entry{_source_suffix(source)}: {item!r}"
                )
            count = int(array.item())
        elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            count = int(item)
        else:
            raise ValueError(
                f"Invalid LMDB natoms entry{_source_suffix(source)}: {item!r}"
            )
        if count < 0:
            raise ValueError(
                f"Invalid LMDB natoms entry{_source_suffix(source)}: {count}"
            )
        natoms_per_type.append(count)

    return nframes, frame_fmt, natoms_per_type


def _frame_table_values(
    meta: dict[str, Any], key: str, *, source: str | None = None
) -> list | np.ndarray | None:
    """Read a list or encoded array without coercing its entries."""
    values = meta.get(key)
    if values is None or isinstance(values, list):
        return values
    suffix = _source_suffix(source)
    if is_array(values):
        try:
            return decode_array(values, copy=False)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid encoded array for LMDB {key}{suffix}") from exc
    raise ValueError(f"Expected a list or encoded array for LMDB {key}{suffix}")


def _frame_table(
    meta: dict[str, Any], key: str, *, nframes: int, source: str
) -> np.ndarray | None:
    """Validate the per-frame table before converting its entries to int32."""
    values = _frame_table_values(meta, key, source=source)
    if values is None:
        return None
    suffix = _source_suffix(source)
    min_value = 1 if key == "frame_nlocs" else 0
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(
            f"Expected a 1-D array for LMDB {key}{suffix}, got shape {values.shape}"
        )
    if len(values) != nframes:
        raise ValueError(
            f"Expected {nframes} entries in LMDB {key}{suffix}, got {len(values)}"
        )
    if isinstance(values, np.ndarray):
        if values.dtype.kind not in "iu":
            raise ValueError(
                f"Expected integer entries in LMDB {key}{suffix}, "
                f"got dtype {values.dtype}"
            )
        bounds = (int(values.min()), int(values.max())) if values.size else None
    else:
        if not (set(map(type, values)) <= {int}):
            raise ValueError(f"Expected integer entries in LMDB {key}{suffix}")
        bounds = (min(values), max(values)) if values else None
    if bounds is not None and (bounds[0] < min_value or bounds[1] > _INT32_MAX):
        raise ValueError(
            f"LMDB {key}{suffix} entries must lie in "
            f"[{min_value}, {_INT32_MAX}], got [{bounds[0]}, {bounds[1]}]"
        )
    if isinstance(values, np.ndarray):
        table = values.astype(np.int32, copy=False)
    else:
        table = np.fromiter(values, dtype=np.int32, count=len(values))
    table.setflags(write=False)
    return table


def _group_positions_by_value(values: np.ndarray) -> dict[int, np.ndarray]:
    """Group the positions of ``values`` by the value each holds.

    Stable sorting and slicing avoid a separate Python integer per frame.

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
