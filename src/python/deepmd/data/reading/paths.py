# SPDX-License-Identifier: LGPL-3.0-or-later
"""Discovery and input-file protection for data systems."""

from __future__ import (
    annotations,
)

import hashlib
import json
import os
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

from deepmd.files.identity import (
    FileIdentity,
    case_sensitive,
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )


DatasetFormat = Literal["deepmd", "lmdb"]


def _reject_container(path: Path) -> None:
    container, separator, _ = str(path).partition("#")
    if path.is_file() or (separator and Path(container).is_file()):
        raise ValueError(
            f"Expected an NPY or LMDB directory, got {path}. "
            "Convert file-based datasets before use."
        )


def read_system_list(datafile: str, *, base: str | Path = ".") -> list[str]:
    """Read nonempty paths in file order, preserving repeated entries."""
    with Path(datafile).open(encoding="utf-8") as stream:
        systems = [path for line in stream if (path := line.strip())]
    if not systems:
        raise RuntimeError(f"No system paths found in {datafile!r}.")
    for system in systems:
        path = Path(base) / system
        if not path.is_dir():
            _reject_container(path)
    return systems


def is_lmdb(systems: str) -> bool:
    """Return whether a path identifies an LMDB dataset."""
    return systems.endswith(".lmdb") or Path(systems, "data.mdb").is_file()


_SYSTEM_MARKERS = ("type.raw", "type_map.raw", "nopbc", "data.mdb")


@dataclass(frozen=True)
class SystemPath:
    """A dataset location with its storage format and NPY set pattern."""

    path: str
    format: DatasetFormat
    pattern: str = "set.*"


def _is_array_name(name: str, directory: Path) -> bool:
    return name.endswith(".npy") or (
        name.lower().endswith(".npy") and not case_sensitive(directory)
    )


def _is_system_entry(path: Path, pattern: str) -> bool:
    if path.name in _SYSTEM_MARKERS or path.match(pattern):
        return True
    return (
        path.name.casefold() in _SYSTEM_MARKERS
        or path.match(pattern, case_sensitive=False)
    ) and not case_sensitive(path.parent)


def _array_inputs(
    path: Path,
    pattern: str,
    columns: dict[FileIdentity, list[Path]],
    *,
    include_regular: bool,
) -> Iterator[Path]:
    """Find aliases, including dangling links to a proposed output."""
    for name in _SYSTEM_MARKERS:
        marker = path / name
        if include_regular or marker.is_symlink():
            yield marker
    for directory in path.glob(pattern):
        if columns:
            # A set can link to a directory with an unrelated name.
            yield from columns.get(file_identity(directory), ())
        if not directory.is_dir():
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                if not include_regular and not entry.is_symlink():
                    continue
                if _is_array_name(entry.name, directory):
                    yield Path(entry.path)


def system_files(
    systems: Iterable[str | SystemPath], *, outputs: Iterable[str | Path] | None = None
) -> Iterator[Path]:
    """Yield files protected from writes for the selected dataset paths.

    Creating a marker, a set or an array column also changes the input. Only existing outputs can be hard
    links, so new destinations need no per-column metadata lookups.
    """
    sources = [
        source
        if isinstance(source, SystemPath)
        else SystemPath(str(source), "lmdb" if is_lmdb(str(source)) else "deepmd")
        for source in dict.fromkeys(systems)
    ]
    patterns = {source.pattern for source in sources}
    include_regular = outputs is None
    columns: dict[FileIdentity, list[Path]] = {}
    new_entries: dict[tuple[FileIdentity, str], list[Path]] = {}
    if outputs is not None:
        for target in map(Path, outputs):
            resolved = target.resolve()
            # Recursive directory creation visits missing parents even when
            # a later ".." removes them from the resolved destination.
            for part in (resolved, *resolved.parents, *target.parents):
                if _is_array_name(part.name, part.parent):
                    columns.setdefault(file_identity(part.parent), []).append(resolved)
                for pattern in patterns:
                    if _is_system_entry(part, pattern) and not part.exists():
                        key = file_identity(part.parent), pattern
                        new_entries.setdefault(key, []).append(resolved)
            if resolved.exists():
                include_regular = True
    for source in sources:
        path = Path(source.path)
        if not path.is_dir():
            yield path
        elif source.format == "lmdb":
            yield path / "data.mdb"
            yield path / "lock.mdb"
        else:
            if new_entries:
                yield from new_entries.get((file_identity(path), source.pattern), ())
            yield from _array_inputs(
                path, source.pattern, columns, include_regular=include_regular
            )


def source_snapshot(systems: Iterable[SystemPath]) -> str:
    """Identify the retained files without reading any frame values.

    File status changes distinguish in-place rewrites that preserve size
    and modification time. The LMDB lock follows reader activity.
    """
    revisions = []
    for path in system_files(systems):
        if path.name == "lock.mdb":
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            # Input protection also enumerates absent optional markers.
            continue
        revisions.append(
            (
                str(path),
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    return hashlib.sha256(json.dumps(sorted(revisions)).encode()).hexdigest()


def _inside_lmdb(path: Path, root: Path) -> bool:
    for parent in path.parents:
        if parent == root:
            break
        if is_lmdb(str(parent)):
            return True
    return False


def _system_candidates(root: Path, patterns: list[str] | None) -> Iterator[Path]:
    for pattern in ("*",) if patterns is None else patterns:
        yield from root.rglob(pattern)
    if patterns is None:
        yield root


def expand_sys_str(
    root_dir: str | Path,
    *,
    formats: tuple[DatasetFormat, ...] = ("deepmd",),
    patterns: list[str] | None = None,
) -> list[str]:
    """Discover NPY systems and LMDB databases in traversal order.

    An explicit database is terminal even when the patterns exclude it.
    Overlapping patterns keep the first occurrence within a root. With no
    patterns, a root system follows its descendants.
    """
    root = Path(root_dir)
    if not root.is_dir():
        _reject_container(root)
        if not is_lmdb(str(root)):
            raise FileNotFoundError(f"Dataset directory {root} does not exist")
    if is_lmdb(str(root)):
        return [str(root)] if "lmdb" in formats else []

    systems = {}
    for path in _system_candidates(root, patterns):
        if not path.is_dir() or (path != root and _inside_lmdb(path, root)):
            continue
        if is_lmdb(str(path)):
            if "lmdb" in formats:
                systems[str(path)] = None
        elif "deepmd" in formats and (path / "type.raw").is_file():
            systems[str(path)] = None
    return list(systems)


def process_systems(
    systems: str | list[str],
    patterns: list[str] | None = None,
    *,
    formats: tuple[DatasetFormat, ...] = ("deepmd", "lmdb"),
) -> list[str]:
    """Expand every input path through the same format-aware discovery.

    Explicit input order and repeated input paths are preserved, so an
    input list defines the order used by per-system sampling probabilities.
    Each entry may name a dataset directly or a parent containing datasets.
    """
    paths = [systems] if isinstance(systems, str) else systems
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError(
            f"Invalid systems value {systems!r}: expected str or list[str]."
        )
    return [
        system
        for path in paths
        for system in expand_sys_str(path, formats=formats, patterns=patterns)
    ]
