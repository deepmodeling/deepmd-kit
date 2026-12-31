# SPDX-License-Identifier: LGPL-3.0-or-later
"""LMDB environments, transactions and structural metadata."""

import math
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import lmdb
import msgpack
import numpy as np

# python-lmdb permits only one open environment per path in each process.
_ENV_CACHE: dict[str, tuple[lmdb.Environment, int]] = {}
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


def _decode_array(obj: dict, *, copy: bool = True) -> np.ndarray:
    """Decode an array with text or byte keys, optionally borrowing its buffer."""
    dtype_key = "type" if "type" in obj else b"type"
    data_key = "data" if "data" in obj else b"data"
    shape_key = "shape" if "shape" in obj else b"shape"
    dtype_name = obj[dtype_key]
    # NumPy interprets None as the host default floating-point dtype.
    if not isinstance(dtype_name, (str, bytes)):
        raise ValueError(f"Expected an LMDB array dtype name, got {dtype_name!r}")
    dtype = np.dtype(dtype_name)
    data = obj[data_key]
    array = np.frombuffer(data, dtype=dtype)
    if shape_key in obj:
        shape = tuple(obj[shape_key])
        array = array.reshape(shape)
        if array.shape != shape:
            raise ValueError(f"Invalid LMDB array shape {shape}")
    return array.copy() if copy else array


def _is_encoded_array(val: Any) -> bool:
    """Check if a value is a msgpack-encoded ndarray dict."""
    if not isinstance(val, dict):
        return False
    return ("data" in val and "type" in val) or (b"data" in val and b"type" in val)


def _decode_value(val: Any, *, copy_arrays: bool = True) -> Any:
    """Decode array values or lists of arrays, leaving other fields unchanged."""
    if _is_encoded_array(val):
        return _decode_array(val, copy=copy_arrays)
    if isinstance(val, list) and val and _is_encoded_array(val[0]):
        return [_decode_array(item, copy=copy_arrays) for item in val]
    return val


def _snapshot_id(path: str, transaction: lmdb.Transaction) -> tuple[int, int, int]:
    """Identify one local database snapshot across worker processes."""
    file = (Path(path) / "data.mdb").stat()
    return file.st_dev, file.st_ino, transaction.id()


def _is_lmdb_open(path: str) -> bool:
    """Whether any reader in this process holds the environment."""
    return str(Path(path).resolve()) in _ENV_CACHE


def _open_lmdb(path: str, *, sequential: bool = False) -> lmdb.Environment:
    """Acquire a shared read-only environment until the matching _close_lmdb.

    Enable readahead for sequential scans and large metadata records. Random
    draws avoid reading adjacent pages. An open environment keeps the setting
    chosen by its first reader.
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


def _read_metadata(txn: lmdb.Transaction) -> dict[str, Any]:
    """Read and decode __metadata__ from LMDB transaction."""
    raw = txn.get(b"__metadata__")
    if raw is None:
        raise ValueError("LMDB file missing __metadata__ key")
    meta = msgpack.unpackb(raw, raw=False)
    if not isinstance(meta, dict):
        raise ValueError("LMDB __metadata__ must be a mapping")
    return meta


def _read_metadata_of(path: str) -> dict[str, Any]:
    """Read contiguous metadata pages before opening a random-read mapping."""
    env = _open_lmdb(path, sequential=True)
    try:
        with env.begin() as transaction:
            return _read_metadata(transaction)
    finally:
        _close_lmdb(path)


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
        if _is_encoded_array(item):
            try:
                array = _decode_array(item, copy=False)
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


def _frame_nloc(raw: bytes, fallback: int) -> int:
    """Read the encoded type-array length without materializing the array."""
    record = msgpack.unpackb(raw, raw=False)
    types = record.get("atom_types", record.get("atype"))
    if isinstance(types, dict):
        shape = types.get("shape") or types.get(b"shape")
        if shape:
            return math.prod(shape)
        if _is_encoded_array(types):
            return int(_decode_array(types, copy=False).size)
    return fallback


def _frame_table_values(
    meta: dict[str, Any], key: str, *, source: str | None = None
) -> list | np.ndarray | None:
    """Read a list or encoded array without coercing its entries."""
    values = meta.get(key)
    if values is None or isinstance(values, list):
        return values
    suffix = _source_suffix(source)
    if _is_encoded_array(values):
        try:
            return _decode_array(values, copy=False)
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
        return values.astype(np.int32, copy=False)
    return np.fromiter(values, dtype=np.int32, count=len(values))


def _scan_frame_nlocs(
    nframes: int, env: lmdb.Environment, frame_format: str, fallback: int
) -> np.ndarray:
    """Retain missing keys in the plan so a draw reports the original absent frame."""
    counts = np.empty(nframes, dtype=np.int32)
    missing: list[int] = []
    observed = 0
    with env.begin() as txn:
        for index in range(nframes):
            raw = _read_optional_frame(txn, index, frame_format)
            if raw is None:
                missing.append(index)
                continue
            nloc = _frame_nloc(raw, fallback)
            counts[index] = nloc
            if observed == 0 and nloc > 0:
                observed = nloc
    if missing:
        counts[missing] = observed or fallback
    return counts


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
