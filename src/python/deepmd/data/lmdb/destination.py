# SPDX-License-Identifier: LGPL-3.0-or-later
"""Staging and safe replacement of DeePMD LMDB datasets."""

from collections.abc import (
    Iterator,
    Sequence,
)
from contextlib import (
    contextmanager,
)
from pathlib import (
    Path,
)

import lmdb
import msgpack
import numpy as np

from deepmd.files import (
    check_directory_inputs,
    staged_directory,
)

from .fields import (
    _remap_keys,
)
from .storage import (
    _decode_array,
    _frame_table_values,
    _is_encoded_array,
    _is_lmdb_open,
    _parse_metadata,
    _read_metadata,
)


def _validate_destination(destination: Path, *, check_records: bool) -> None:
    """Check the destination path and optionally validate its records."""
    if not destination.is_dir():
        raise ValueError(f"Refusing to replace a non-directory: {destination}")
    if not any(destination.iterdir()):
        return
    dst_path = str(destination)
    if (
        any(
            entry.name not in {"data.mdb", "lock.mdb"}
            or entry.is_symlink()
            or not entry.is_file()
            for entry in destination.iterdir()
        )
        or not (destination / "data.mdb").is_file()
    ):
        raise ValueError(f"Refusing to replace a non-LMDB directory: {dst_path}")
    if _is_lmdb_open(dst_path):
        raise ValueError(f"Cannot replace an open LMDB: {dst_path}")
    if not check_records:
        return
    with (
        lmdb.open(dst_path, readonly=True, lock=False, readahead=True) as env,
        env.begin() as txn,
    ):
        meta = _read_metadata(txn)
        nframes, fmt, _ = _parse_metadata(meta, source=dst_path)
        # Only a list of literal integer counts or an absent table permits
        # replacement. Other encodings can be read as sources without granting
        # permission to overwrite their directories.
        nlocs = _frame_table_values(meta, "frame_nlocs")
        if txn.stat()["entries"] != nframes + 1 or (
            nlocs is not None and (not isinstance(nlocs, list) or len(nlocs) != nframes)
        ):
            raise ValueError(f"Unexpected LMDB contents: {dst_path}")
        for i in range(nframes):
            key = format(i, fmt)
            if not key.isdecimal() or int(key) != i:
                raise ValueError(f"Invalid LMDB frame key: {key}")
            payload = txn.get(key.encode())
            if payload is None:
                raise ValueError(f"Unexpected LMDB contents: {dst_path}")
            try:
                frame = msgpack.unpackb(payload, raw=False)
                coord = _remap_keys(frame)["coord"] if isinstance(frame, dict) else None
                array = (
                    _decode_array(coord, copy=False)
                    if _is_encoded_array(coord)
                    else np.asarray(coord)
                )
                if array.dtype.kind not in "iuf" or not array.size:
                    raise ValueError("Expected numeric coordinates")
                if nlocs is not None and (
                    type(nlocs[i]) is not int or array.size != 3 * nlocs[i]
                ):
                    raise ValueError("Inconsistent atom count")
                array.reshape(-1, 3)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid LMDB frame {i}: {dst_path}") from exc


@contextmanager
def staged_lmdb(
    src_paths: Sequence[str], dst_path: str, map_size: int
) -> Iterator[lmdb.Environment]:
    """Validate both the destination's contents and its ownership before replacing it."""
    destination = Path(dst_path).resolve()
    inputs = []
    for source in map(Path, src_paths):
        if destination.is_relative_to(source.resolve(strict=True)):
            raise ValueError(
                f"LMDB source and destination overlap: {source} and {dst_path}"
            )
        # Directory datasets may link the actual database file independently.
        inputs.append(source / "data.mdb" if source.is_dir() else source)
    check_directory_inputs([Path(dst_path)], inputs)
    if destination.exists():
        _validate_destination(destination, check_records=False)
    with staged_directory(destination) as staged:
        with lmdb.open(str(staged), map_size=map_size) as env:
            yield env
        if destination.exists():
            _validate_destination(destination, check_records=True)
