# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transactional merging of LMDB datasets."""

import logging

import lmdb
import msgpack

from .availability import (
    _StoredAvailability,
)
from .destination import (
    staged_lmdb,
)
from .source import (
    LmdbIndex,
)
from .storage import (
    _close_lmdb,
    _frame_key,
    _frame_nloc,
    _open_lmdb,
)

log = logging.getLogger(__name__)


def _validate_merge_type_maps(sources: list[LmdbIndex]) -> list[str] | None:
    """Return the shared type map required for byte-for-byte frame merging.

    ``merge_lmdb`` does not decode and rewrite atom-type arrays, so every
    source must use exactly the same index-to-species mapping. All-missing
    legacy metadata remains supported, but mixing explicit and missing maps is
    rejected because compatibility cannot be established.
    """
    source_type_maps = [
        (entry.source.path, entry.source.stored_types) for entry in sources
    ]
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
    entry: LmdbIndex,
    dst_env: lmdb.Environment,
    dst_format: str,
    frame_idx: int,
    frame_nlocs: list[int],
    frame_system_ids: list[int],
    system_id_offset: int,
    merged: _StoredAvailability | None,
) -> tuple[int, int]:
    """Copy available frames, advancing the frame and system offsets."""
    source = entry.source
    src_env = _open_lmdb(source.path, sequential=True)
    try:
        index = source.availability
        merged_ids = merged.frame_ids if merged is not None else None
        remap = (
            merged.remap(index)
            if merged_ids is not None and merged is not None
            else None
        )
        source_nlocs = entry.nlocs
        source_system_ids = entry.system_ids
        copied = 0
        missing = 0
        missing_keys: list[str] = []

        with src_env.begin() as src_txn, dst_env.begin(write=True) as dst_txn:
            for source_index in range(source.nframes):
                raw = source.get_frame(src_txn, source_index)
                if raw is None:
                    missing += 1
                    if len(missing_keys) < 5:
                        missing_keys.append(source.frame_key(source_index).decode())
                    continue
                destination_key = _frame_key(frame_idx, dst_format)
                dst_txn.put(destination_key, raw)
                if merged_ids is not None and remap is not None and index is not None:
                    merged_ids[frame_idx] = remap[
                        0 if index.frame_ids is None else index.frame_ids[source_index]
                    ]

                if source_nlocs is not None:
                    frame_nlocs.append(int(source_nlocs[source_index]))
                else:
                    nloc = _frame_nloc(raw, source.natoms)
                    if nloc <= 0:
                        raise ValueError(
                            f"LMDB frame {source_index} in {source.path!r} "
                            f"has invalid atom count {nloc}"
                        )
                    frame_nlocs.append(nloc)

                if source_system_ids is not None:
                    frame_system_ids.append(
                        int(source_system_ids[source_index]) + system_id_offset
                    )
                else:
                    frame_system_ids.append(system_id_offset)
                frame_idx += 1
                copied += 1

        if source.nframes > 0 and copied == 0:
            raise ValueError(
                f"LMDB source {source.path!r} declares {source.nframes} frames "
                f"with key format {source.frame_format!r}, but no frame keys "
                "were found"
            )
        if missing > 0:
            sample = ", ".join(repr(key) for key in missing_keys)
            suffix = ", ..." if missing > len(missing_keys) else ""
            log.warning(
                "Skipped %d/%d missing frame keys while merging %r (e.g. %s%s).",
                missing,
                source.nframes,
                source.path,
                sample,
                suffix,
            )

        if copied > 0:
            if source_system_ids is not None and source_system_ids.size:
                system_id_offset += int(source_system_ids.max()) + 1
            else:
                system_id_offset += 1
        return frame_idx, system_id_offset
    finally:
        _close_lmdb(source.path)


def merge_lmdb(
    src_paths: list[str],
    dst_path: str,
    *,
    map_size: int = 1024**4,  # 1 TB default
) -> str:
    """Merge multiple LMDB datasets into one.

    Frames are concatenated in source order. The output metadata includes a
    ``frame_nlocs`` list so readers can group frames without scanning them.
    Individual missing frame keys in a partially readable source are skipped
    and reported in a warning. Every source's structural metadata is validated
    before staging, and publication is aborted without modifying ``dst_path``
    if any nonempty source has no matching frame keys or if zero frames are
    copied in total.

    Parameters
    ----------
    src_paths : list[str]
        Paths to source LMDB directories.
    dst_path : str
        Path for the merged LMDB output. Replaces an existing DeePMD dataset.
    map_size : int
        Maximum size of the output LMDB (default 1 TB).

    Returns
    -------
    str
        Path to the created LMDB.

    Raises
    ------
    ValueError
        If ``src_paths`` is empty, any source has malformed structural metadata
        or incompatible ``type_map``, a nonempty source yields no readable
        frame keys, or the merge produces zero frames.
    """
    if not src_paths:
        raise ValueError("At least one source LMDB is required")

    sources = [LmdbIndex.read(path) for path in src_paths]
    merged_type_map = _validate_merge_type_maps(sources)
    merged = _StoredAvailability.for_merge(
        [entry.source.availability for entry in sources],
        sum(entry.source.nframes for entry in sources),
    )

    with staged_lmdb(src_paths, dst_path, map_size) as dst_env:
        frame_idx = 0
        fmt = "012d"
        frame_nlocs: list[int] = []
        frame_system_ids: list[int] = []
        sys_id_offset = 0
        for entry in sources:
            frame_idx, sys_id_offset = _copy_lmdb_source(
                entry,
                dst_env,
                fmt,
                frame_idx,
                frame_nlocs,
                frame_system_ids,
                sys_id_offset,
                merged,
            )

        if frame_idx == 0:
            raise ValueError(
                "Cannot publish an empty merged LMDB: sources produced no frames"
            )

        merged_meta = {
            "nframes": frame_idx,
            "frame_idx_fmt": fmt,
            "system_info": next(
                (entry.system_info for entry in sources if entry.system_info), {}
            ),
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

    nloc_counts: dict[int, int] = {}
    for n in frame_nlocs:
        nloc_counts[n] = nloc_counts.get(n, 0) + 1
    log.info(
        f"Merged {len(src_paths)} LMDBs → {dst_path}: "
        f"{frame_idx} frames, nloc groups: {dict(sorted(nloc_counts.items()))}"
    )
    return dst_path
