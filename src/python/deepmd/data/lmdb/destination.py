# SPDX-License-Identifier: LGPL-3.0-or-later
"""Staging and safe replacement of DeePMD LMDB datasets."""

import os
import shutil
import stat
import tempfile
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


def _resolve_destination(src_paths: Sequence[str], dst_path: str) -> Path:
    """Exclude aliases of a source and directories needed to reach one."""

    def is_link(info: os.stat_result) -> bool:
        return stat.S_ISLNK(info.st_mode) or (
            os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
        )

    target = Path(dst_path)
    if os.path.lexists(target) and is_link(target.lstat()):
        raise ValueError("LMDB destination must not be a link or overlap a source")
    destination = target.resolve()
    destination_stat = destination.stat() if destination.exists() else None
    for source in map(Path, src_paths):
        path = source.resolve(strict=True)
        if (
            path == destination
            or path in destination.parents
            or destination in path.parents
        ):
            raise ValueError(
                f"LMDB source and destination overlap: {source} and {dst_path}"
            )
        # Walk each symlink hop: deleting an intermediate link also breaks the input.
        absolute = source.absolute()
        current = Path(absolute.anchor)
        pending = list(reversed(absolute.parts[1:]))
        while pending:
            part = pending.pop()
            current = current.parent if part == ".." else current / part
            if destination_stat is not None and os.path.samestat(
                current.stat(), destination_stat
            ):
                raise ValueError(
                    f"LMDB source and destination overlap: {source} and {dst_path}"
                )
            info = current.lstat()
            if is_link(info):
                target = current.readlink()
                current = (
                    Path(target.anchor) if target.is_absolute() else current.parent
                )
                pending.extend(
                    reversed(target.parts[1:] if target.is_absolute() else target.parts)
                )
    return destination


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
    """Publish only a complete dataset and restore the original on failure.

    The backup lives outside the staging directory so an unsuccessful rollback
    cannot remove the last copy. Both directories have unique names alongside
    the destination to keep renames on one filesystem.
    """
    destination = _resolve_destination(src_paths, dst_path)
    if destination.exists():
        _validate_destination(destination, check_records=False)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset.partial"
        with lmdb.open(str(staged), map_size=map_size) as env:
            yield env

        if destination.exists():
            _validate_destination(destination, check_records=True)
            backup = Path(tempfile.mkdtemp(dir=destination.parent))
            original = backup / "original"
            try:
                destination.rename(original)
            except OSError:
                backup.rmdir()
                raise
            try:
                staged.rename(destination)
            except BaseException:
                original.rename(destination)
                backup.rmdir()
                raise
            shutil.rmtree(backup)
        else:
            staged.rename(destination)
