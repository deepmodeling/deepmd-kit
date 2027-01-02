# SPDX-License-Identifier: LGPL-3.0-or-later
"""Local MessagePack and NumPy codecs for DeePMD records."""

from typing import (
    Any,
)

import numpy as np
from msgpack.exceptions import (
    OutOfData,
)

# dpdata can install process-wide NumPy hooks on the public msgpack functions.
# Use the underlying codec directly so only requested columns decode as arrays.
try:
    from msgpack import _cmsgpack as _codec
except ImportError:
    from msgpack import fallback as _codec


def pack_record(record: dict[str, Any]) -> bytes:
    """Encode a record without process-wide object hooks."""
    return _codec.Packer(use_bin_type=True).pack(record)


def unpack_record(raw: bytes) -> dict[str, Any]:
    """Unpack the record while retaining array descriptors and their bytes."""
    record = _codec.unpackb(raw, raw=False)
    if not isinstance(record, dict):
        raise ValueError("Expected an LMDB record to be a mapping")
    return record


def encode_array(array: np.ndarray) -> dict[str, Any]:
    """Write C-order bytes with the original element byte order."""
    return {"type": array.dtype.str, "shape": array.shape, "data": array.tobytes()}


def is_array(value: Any) -> bool:
    """Recognize numeric columns before materializing their array views."""
    if isinstance(value, dict):
        return (
            "type" in value
            or "data" in value
            or "shape" in value
            or b"type" in value
            or b"data" in value
            or b"shape" in value
        )
    return isinstance(value, np.ndarray)


def decode_array(value: dict | np.ndarray, *, copy: bool = False) -> np.ndarray:
    """Validate a numeric array and optionally detach it from the record."""
    if not isinstance(value, dict):
        if not isinstance(value, np.ndarray):
            raise ValueError("Expected an LMDB array descriptor")
        if value.dtype.kind not in "biufc":
            raise ValueError(f"Expected a numeric array, got dtype {value.dtype}")
        return value.copy() if copy else value

    # Text and binary keys represent the same fields. A record may mix the
    # two spellings, but may not provide the same field twice.
    if b"type" in value or b"data" in value or b"shape" in value:
        value = value.copy()
        for key in ("type", "data", "shape"):
            encoded = key.encode()
            if encoded in value:
                if key in value:
                    raise ValueError(f"Duplicate LMDB array descriptor key {key!r}")
                value[key] = value.pop(encoded)

    name = value.get("type")
    if not isinstance(name, (str, bytes)):
        raise ValueError(f"Expected an LMDB array dtype name, got {name!r}")
    dtype = np.dtype(name)
    if dtype.kind not in "biufc":
        raise ValueError(f"Expected a numeric array, got dtype {dtype}")
    data = value.get("data")
    if not isinstance(data, bytes):
        raise ValueError("Expected LMDB array data to be a byte string")
    if "shape" in value:
        if not isinstance(value["shape"], (list, tuple)):
            raise ValueError(f"Invalid LMDB array shape {value['shape']!r}")
        shape = tuple(value["shape"])
        try:
            array = np.ndarray(shape, dtype, data)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Invalid LMDB array shape {shape!r} for {len(data)} bytes of {dtype}"
            ) from exc
        # NumPy accepts inferred dimensions and trailing bytes for buffer
        # views. A stored shape must describe the complete payload exactly.
        if array.shape != shape or array.nbytes != len(data):
            raise ValueError(
                f"Invalid LMDB array shape {shape!r} for {len(data)} bytes"
            )
    else:
        array = np.frombuffer(data, dtype=dtype)
    return array.copy() if copy else array


def decode_value(value: Any, *, copy_arrays: bool = True) -> Any:
    """Decode a column or a list of arrays while retaining literal scalars."""
    if is_array(value):
        return decode_array(value, copy=copy_arrays)
    if isinstance(value, list):
        return [
            decode_array(item, copy=copy_arrays) if is_array(item) else item
            for item in value
        ]
    return value


class SlotCounter:
    """Read only type vectors, reusing a decoder for a single width query."""

    def __init__(self) -> None:
        self._stream = _codec.Unpacker(raw=False, max_buffer_size=0)

    def count(self, raw: bytes) -> int:
        """Skip other columns without allocating their payloads."""
        stream = self._stream
        end = stream.tell() + len(raw)
        stream.feed(raw)
        types = None
        try:
            for _ in range(stream.read_map_header()):
                if stream.unpack() in ("atype", "atom_types"):
                    if types is not None:
                        raise ValueError("Duplicate 'atype' column")
                    types = decode_array(stream.unpack())
                else:
                    stream.skip()
        except OutOfData as exc:
            raise ValueError("Incomplete LMDB frame") from exc
        if stream.tell() != end:
            raise ValueError("Unexpected trailing LMDB frame data")
        if types is None or not types.size or types.squeeze().ndim > 1:
            raise ValueError("Expected a nonempty LMDB atom_types vector")
        return types.size
