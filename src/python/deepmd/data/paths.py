# SPDX-License-Identifier: LGPL-3.0-or-later
"""Discovery and input-file protection for data systems."""

from __future__ import (
    annotations,
)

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

from deepmd.files import (
    FileIdentity,
    case_sensitive,
    file_identity,
)
from deepmd.files.paths import (
    DPH5Path,
    DPOSPath,
    DPPath,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )


DatasetFormat = Literal["deepmd", "lmdb"]


def read_system_list(datafile: str) -> list[str]:
    """Read nonempty paths in file order, preserving repeated entries."""
    with Path(datafile).open(encoding="utf-8") as stream:
        systems = [path for line in stream if (path := line.strip())]
    if not systems:
        raise RuntimeError(f"No system paths found in {datafile!r}.")
    return systems


def is_lmdb(systems: str) -> bool:
    """Return whether a path identifies an LMDB dataset."""
    # A group inside an HDF5 file may itself have a .lmdb suffix.
    if "#" in systems and not Path(systems).is_dir():
        return False
    return systems.endswith(".lmdb") or Path(systems, "data.mdb").is_file()


_SYSTEM_MARKERS = ("type.raw", "type_map.raw", "nopbc", "data.mdb")


@dataclass(frozen=True)
class SystemPath:
    """A physical dataset location and the reader's set naming pattern."""

    path: str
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

    HDF5 groups share the entire container. Creating a marker, a set or an
    array column also changes the input. Only existing outputs can be hard
    links, so new destinations need no per-column metadata lookups.
    """
    sources = dict.fromkeys(
        source if isinstance(source, SystemPath) else SystemPath(str(source))
        for source in systems
    )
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
        system = source.path
        path = Path(system)
        if not path.is_dir():
            yield Path(system.partition("#")[0])
        elif is_lmdb(system):
            yield path / "data.mdb"
            yield path / "lock.mdb"
        else:
            if new_entries:
                yield from new_entries.get((file_identity(path), source.pattern), ())
            yield from _array_inputs(
                path, source.pattern, columns, include_regular=include_regular
            )


def _inside_lmdb(path: Path, root: Path) -> bool:
    for parent in path.parents:
        if parent == root:
            break
        if is_lmdb(str(parent)):
            return True
    return False


def _system_candidates(root: DPPath, patterns: list[str] | None) -> Iterator[DPPath]:
    """Visit matching directories and groups, preserving source traversal order."""
    searches = ["*"] if patterns is None else patterns
    if isinstance(root, DPH5Path):
        # One traversal supplies all patterns. Only groups with a type marker
        # need an HDF5 lookup to distinguish a dataset from a nested group.
        keys = root.descendant_names()
        marked = {key.rsplit("/", 1)[0] for key in keys if key.endswith("/type.raw")}
        groups = [key for key in keys if key in marked]
        for pattern in searches:
            yield from root.match_names(groups, "**/" + pattern)
    else:
        for pattern in searches:
            yield from root.rglob(pattern)
    if patterns is None:
        yield root


def expand_sys_str(
    root_dir: str | Path,
    *,
    formats: tuple[DatasetFormat, ...] = ("deepmd",),
    patterns: list[str] | None = None,
) -> list[str]:
    """Discover data systems beneath one directory or HDF5 container.

    Parameters
    ----------
    root_dir : str or Path
        A data system, a parent directory, or a DeePMD HDF5 path.
    formats : tuple of str
        Accepted leaf formats. ``deepmd`` recognizes ``type.raw`` in NPY
        directories and HDF5 groups; ``lmdb`` recognizes LMDB directories.
    patterns : list of str, optional
        Recursive glob patterns selecting system paths. A directly supplied
        LMDB dataset is terminal and does not require a glob match.

    Returns
    -------
    list[str]
        Discovered system paths. Unpatterned DeePMD traversal retains its
        established order, with the root system last. Overlapping patterns
        include each matched path once.
    """
    root_name = str(root_dir)
    if is_lmdb(root_name):
        return [root_name] if "lmdb" in formats else []

    root = DPPath(root_name)
    systems: dict[str, None] = {}
    for candidate in _system_candidates(root, patterns):
        name = str(candidate)
        if isinstance(candidate, DPOSPath):
            path = candidate.path
            if not candidate.is_dir():
                continue
            if path != root.path and _inside_lmdb(path, root.path):
                continue
            if is_lmdb(name):
                if "lmdb" in formats:
                    systems[name] = None
                continue
        if "deepmd" in formats and (candidate / "type.raw").is_file():
            systems[name] = None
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
