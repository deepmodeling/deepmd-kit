# SPDX-License-Identifier: LGPL-3.0-or-later
"""Transactional merging of LMDB datasets."""

import logging
from dataclasses import (
    dataclass,
    field,
)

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
    _INT32_MAX,
    _close_lmdb,
    _frame_key,
    _open_lmdb,
)

log = logging.getLogger(__name__)


def _validate_merge_type_maps(sources: list[LmdbIndex]) -> list[str] | None:
    """Require identical source element order when copying raw type indices."""
    expected = sources[0].source
    for entry in sources[1:]:
        source = entry.source
        if source.stored_types != expected.stored_types:
            reason = (
                "mixed"
                if None in (expected.stored_types, source.stored_types)
                else "incompatible"
            )
            raise ValueError(
                f"Cannot merge LMDB datasets with {reason} type_map metadata. "
                f"Frames are copied without remapping: {expected.path!r} uses "
                f"{expected.stored_types!r}, {source.path!r} uses {source.stored_types!r}."
            )
        if source.stored_types is None and source.ntypes != expected.ntypes:
            raise ValueError(
                f"Cannot merge unnamed LMDB type domains of different widths: "
                f"{expected.path!r} declares {expected.ntypes} types, "
                f"{source.path!r} declares {source.ntypes}."
            )
    return list(expected.stored_types) if expected.stored_types is not None else None


@dataclass
class _MergedFrames:
    """Per-frame tables and the shared boundary condition of the staged dataset."""

    availability: _StoredAvailability | None
    nlocs: list[int] = field(default_factory=list)
    system_ids: list[int] = field(default_factory=list)
    system_offset: int = 0
    periodic: bool | None = None
    atom_names: tuple[str, ...] | None = None
    frame_format = "012d"

    def append_source(self, entry: LmdbIndex, dst_env: lmdb.Environment) -> None:
        """Copy existing records in key order and align their output indices."""
        source = entry.source
        src_env = _open_lmdb(source.path, sequential=True)
        try:
            with src_env.begin() as src_txn, dst_env.begin(write=True) as dst_txn:
                self._copy(entry, src_txn, dst_txn)
        finally:
            _close_lmdb(source.path)

    def _copy(
        self, entry: LmdbIndex, src_txn: lmdb.Transaction, dst_txn: lmdb.Transaction
    ) -> None:
        source = entry.source
        index = source.availability
        merged = self.availability
        remap = (
            merged.remap(index)
            if merged is not None and merged.frame_ids is not None
            else None
        )
        missing = 0
        missing_keys: list[str] = []
        for i in range(source.nframes):
            raw = source.read_optional_frame(src_txn, i)
            if raw is None:
                missing += 1
                if len(missing_keys) < 5:
                    missing_keys.append(source.frame_key(i).decode())
                continue
            nloc, periodic, names = entry.frame_structure(raw, i)
            if names is not None:
                if self.atom_names is not None and self.atom_names != names:
                    raise ValueError(
                        f"Cannot merge conflicting atom_names: frame {i} of "
                        f"{source.path!r} uses {names!r}, expected {self.atom_names!r}"
                    )
                self.atom_names = names
            if self.periodic is not None and periodic != self.periodic:
                raise ValueError(
                    f"Cannot merge periodic and nonperiodic frames: "
                    f"frame {i} of {source.path!r} has a different boundary condition"
                )
            self.periodic = periodic
            sid = self.system_offset
            if entry.system_ids is not None:
                sid += int(entry.system_ids[i])
            if sid > _INT32_MAX:
                raise ValueError(
                    f"LMDB frame_system_ids exceeds {_INT32_MAX} after merging "
                    f"frame {i} of {source.path!r}"
                )
            target = len(self.nlocs)
            dst_txn.put(_frame_key(target, self.frame_format), raw)
            if remap is not None:
                assert (
                    merged is not None
                    and merged.frame_ids is not None
                    and index is not None
                )
                merged.frame_ids[target] = remap[
                    0 if index.frame_ids is None else index.frame_ids[i]
                ]
            self.nlocs.append(nloc)
            self.system_ids.append(sid)

        if not source.nframes:
            return
        if missing == source.nframes:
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

        self.system_offset += (
            1 if entry.system_ids is None else int(entry.system_ids.max()) + 1
        )


def merge_lmdb(
    src_paths: list[str],
    dst_path: str,
    *,
    map_size: int = 1024**4,  # 1 TB default
) -> str:
    """Merge multiple LMDB datasets into one.

    Frames are concatenated in source order. The output metadata includes a
    ``frame_nlocs`` list so readers can group frames without scanning them.
    Each stored record must contain consistent atomic coordinates and types.
    Sources must agree on element order and periodicity. Missing keys in a
    partially readable source are skipped and reported in a warning. If a
    nonempty source has no matching frame keys, or validation fails, the
    original destination remains unchanged.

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
        If ``src_paths`` is empty, a source has malformed or incompatible
        structures or metadata, a nonempty source yields no readable frame
        keys, or the merge produces zero frames.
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
        frames = _MergedFrames(merged)
        for entry in sources:
            frames.append_source(entry, dst_env)

        nframes = len(frames.nlocs)
        if not nframes:
            raise ValueError(
                "Cannot publish an empty merged LMDB: sources produced no frames"
            )

        merged_meta = {
            "nframes": nframes,
            "frame_idx_fmt": frames.frame_format,
            "system_info": next(
                (entry.system_info for entry in sources if entry.system_info), {}
            ),
            "frame_nlocs": frames.nlocs,
            "frame_system_ids": frames.system_ids,
        }
        if merged is not None:
            merged_meta["label_availability"] = merged.to_metadata(nframes)
        if merged_type_map is not None:
            merged_meta["type_map"] = merged_type_map
        with dst_env.begin(write=True) as transaction:
            transaction.put(
                b"__metadata__",
                msgpack.packb(merged_meta, use_bin_type=True),
            )

    nloc_counts: dict[int, int] = {}
    for n in frames.nlocs:
        nloc_counts[n] = nloc_counts.get(n, 0) + 1
    log.info(
        f"Merged {len(src_paths)} LMDBs → {dst_path}: "
        f"{nframes} frames, nloc groups: {dict(sorted(nloc_counts.items()))}"
    )
    return dst_path
