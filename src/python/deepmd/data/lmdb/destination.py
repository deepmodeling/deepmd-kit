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

from deepmd.files import (
    check_directory_inputs,
    staged_directory,
)

from .source import (
    LmdbIndex,
)
from .storage import (
    _is_lmdb_open,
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
        index = LmdbIndex.from_metadata(dst_path, meta)
        source = index.source
        # An empty database has no identifiable frames. Only an absent table
        # or the literal integer list written by the dataset writers can grant
        # replacement of an existing destination.
        if (
            not source.nframes
            or txn.stat()["entries"] != source.nframes + 1
            or (index.nlocs is not None and not isinstance(meta["frame_nlocs"], list))
        ):
            raise ValueError(f"Unexpected LMDB contents: {dst_path}")
        for i in range(source.nframes):
            raw = source.read_optional_frame(txn, i)
            if raw is None:
                raise ValueError(f"Unexpected LMDB contents: {dst_path}")
            index.frame_structure(raw, i)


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
