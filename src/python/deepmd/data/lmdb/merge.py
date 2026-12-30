# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transactional merging of LMDB datasets."""

import logging
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import lmdb
import msgpack
import numpy as np

from .availability import (
    _StoredAvailability,
)
from .fields import (
    _decode_array,
    _is_encoded_array,
    _remap_keys,
)
from .storage import (
    _ENV_CACHE,
    _close_lmdb,
    _frame_nloc,
    _frame_table,
    _open_lmdb,
    _parse_metadata,
    _read_metadata,
    _read_metadata_of,
)

log = logging.getLogger(__name__)


def _validate_merge_type_maps(
    source_metadata: list[tuple[str, dict[str, Any]]],
) -> list[str] | None:
    """Return the shared type map required for byte-for-byte frame merging.

    ``merge_lmdb`` does not decode and rewrite atom-type arrays, so every
    source must use exactly the same index-to-species mapping. All-missing
    legacy metadata remains supported, but mixing explicit and missing maps is
    rejected because compatibility cannot be established.
    """
    source_type_maps = [(path, meta.get("type_map")) for path, meta in source_metadata]
    explicit_type_maps = [
        (path, list(type_map))
        for path, type_map in source_type_maps
        if type_map is not None
    ]
    if not explicit_type_maps:
        return None

    formatted_maps = ", ".join(
        f"{path}: {list(type_map)!r}" if type_map is not None else f"{path}: missing"
        for path, type_map in source_type_maps
    )
    if len(explicit_type_maps) != len(source_type_maps):
        raise ValueError(
            "Cannot merge LMDB datasets with mixed type_map metadata because "
            f"raw atom-type indices cannot be validated ({formatted_maps})"
        )

    canonical_type_map = explicit_type_maps[0][1]
    if any(type_map != canonical_type_map for _, type_map in explicit_type_maps[1:]):
        raise ValueError(
            "Cannot merge LMDB datasets with incompatible type_map values "
            f"because frames are copied without remapping ({formatted_maps})"
        )
    return canonical_type_map


def _copy_lmdb_source(
    src_path: str,
    metadata: dict[str, Any],
    dst_env: lmdb.Environment,
    dst_format: str,
    frame_idx: int,
    frame_nlocs: list[int],
    frame_system_ids: list[int],
    system_id_offset: int,
    parsed: tuple[int, str, list[int]],
    index: _StoredAvailability | None,
    merged: _StoredAvailability | None,
) -> tuple[int, dict, int]:
    """Copy one validated source under a ref-counted environment lease.

    The caller supplies metadata collected during the validation preflight so
    this copy pass does not read and decode it a second time.
    """
    src_env = _open_lmdb(src_path, sequential=True)
    try:
        nframes, src_format, natoms_per_type = parsed
        merged_ids = merged.frame_ids if merged is not None else None
        remap = (
            merged.remap(index)
            if merged_ids is not None and merged is not None
            else None
        )
        fallback_natoms = sum(natoms_per_type)
        source_nlocs = _frame_table(metadata, "frame_nlocs")
        source_system_ids = _frame_table(metadata, "frame_system_ids")

        with src_env.begin() as src_txn, dst_env.begin(write=True) as dst_txn:
            for source_index in range(nframes):
                source_key = format(source_index, src_format).encode()
                raw = src_txn.get(source_key)
                if raw is None:
                    continue
                destination_key = format(frame_idx, dst_format).encode()
                dst_txn.put(destination_key, raw)
                if merged_ids is not None and remap is not None and index is not None:
                    merged_ids[frame_idx] = remap[
                        0 if index.frame_ids is None else index.frame_ids[source_index]
                    ]

                if source_nlocs is not None:
                    frame_nlocs.append(int(source_nlocs[source_index]))
                else:
                    frame_nlocs.append(_frame_nloc(raw, fallback_natoms))

                if source_system_ids is not None and source_index < len(
                    source_system_ids
                ):
                    frame_system_ids.append(
                        int(source_system_ids[source_index]) + system_id_offset
                    )
                else:
                    frame_system_ids.append(system_id_offset)
                frame_idx += 1

        if source_system_ids is not None and len(source_system_ids) > 0:
            system_id_offset += max(int(value) for value in source_system_ids) + 1
        else:
            system_id_offset += 1
        return (
            frame_idx,
            metadata.get("system_info", {}),
            system_id_offset,
        )
    finally:
        _close_lmdb(src_path)


def _validate_merge_destination(destination: Path, *, check_records: bool) -> None:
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
    if str(destination) in _ENV_CACHE:
        raise ValueError(f"Cannot replace an open LMDB: {dst_path}")
    if not check_records:
        return
    with (
        lmdb.open(dst_path, readonly=True, lock=False, readahead=True) as env,
        env.begin() as txn,
    ):
        meta = _read_metadata(txn)
        nframes, fmt, _ = _parse_metadata(meta)
        if type(nframes) is not int or nframes < 0:
            raise ValueError(f"Invalid LMDB frame count: {dst_path}")
        nlocs = meta.get("frame_nlocs")
        if txn.stat()["entries"] != nframes + 1 or (
            nlocs is not None and len(nlocs) != nframes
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
                if nlocs is not None and array.size != 3 * nlocs[i]:
                    raise ValueError("Inconsistent atom count")
                array.reshape(-1, 3)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid LMDB frame {i}: {dst_path}") from exc


def merge_lmdb(
    src_paths: list[str],
    dst_path: str,
    *,
    map_size: int = 1024**4,  # 1 TB default
) -> str:
    """Merge multiple LMDB datasets into one.

    Frames are concatenated in order. The output metadata includes a
    ``frame_nlocs`` list for fast init (skips per-frame scan).

    Parameters
    ----------
    src_paths : list[str]
        Paths to source LMDB directories.
    dst_path : str
        Path for the merged LMDB output.
    map_size : int
        Maximum size of the output LMDB (default 1 TB).

    Returns
    -------
    str
        Path to the created LMDB.

    Raises
    ------
    ValueError
        If sources use different explicit type maps, or mix explicit type-map
        metadata with legacy metadata where the mapping is missing.
    """
    import os
    import shutil
    import stat
    import tempfile

    # Validate every source before replacing or creating the destination. A
    # type-map validation failure must not destroy an existing dataset or
    # leave a partial output.
    if not src_paths:
        raise ValueError("At least one source LMDB is required")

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
    source_metadata = [(path, _read_metadata_of(path)) for path in src_paths]
    parsed = [_parse_metadata(meta) for _, meta in source_metadata]
    indexes = [
        _StoredAvailability.from_metadata(meta, info[0])
        for (_, meta), info in zip(source_metadata, parsed, strict=True)
    ]
    merged = _StoredAvailability.for_merge(indexes, sum(info[0] for info in parsed))

    merged_type_map = _validate_merge_type_maps(source_metadata)

    if destination.exists():
        _validate_merge_destination(destination, check_records=False)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "merged"
        dst_env = lmdb.open(str(staged), map_size=map_size)
        frame_idx = 0
        fmt = "012d"
        frame_nlocs: list[int] = []
        frame_system_ids: list[int] = []
        first_system_info: dict | None = None
        sys_id_offset = 0
        try:
            for (src_path, metadata), info, index in zip(
                source_metadata, parsed, indexes, strict=True
            ):
                (
                    frame_idx,
                    source_system_info,
                    sys_id_offset,
                ) = _copy_lmdb_source(
                    src_path,
                    metadata,
                    dst_env,
                    fmt,
                    frame_idx,
                    frame_nlocs,
                    frame_system_ids,
                    sys_id_offset,
                    info,
                    index,
                    merged,
                )
                if first_system_info is None:
                    first_system_info = source_system_info

            merged_meta = {
                "nframes": frame_idx,
                "frame_idx_fmt": fmt,
                "system_info": first_system_info or {},
                "frame_nlocs": frame_nlocs,
                "frame_system_ids": frame_system_ids,
            }
            if merged is not None:
                merged_meta["label_availability"] = merged.to_metadata(frame_idx)
            if merged_type_map is not None:
                merged_meta["type_map"] = merged_type_map
            with dst_env.begin(write=True) as transaction:
                transaction.put(
                    b"__metadata__",
                    msgpack.packb(merged_meta, use_bin_type=True),
                )
        finally:
            dst_env.close()

        if destination.exists():
            _validate_merge_destination(destination, check_records=True)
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

    nloc_counts: dict[int, int] = {}
    for n in frame_nlocs:
        nloc_counts[n] = nloc_counts.get(n, 0) + 1
    log.info(
        f"Merged {len(src_paths)} LMDBs → {dst_path}: "
        f"{frame_idx} frames, nloc groups: {dict(sorted(nloc_counts.items()))}"
    )
    return dst_path
