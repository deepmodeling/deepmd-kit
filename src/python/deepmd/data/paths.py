# SPDX-License-Identifier: LGPL-3.0-or-later
"""Paths and system discovery for NumPy directories and HDF5 containers."""

from __future__ import (
    annotations,
)

import os
from abc import (
    ABC,
    abstractmethod,
)
from dataclasses import (
    dataclass,
)
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
    Literal,
    Self,
)
from weakref import (
    WeakValueDictionary,
)

import h5py
import numpy as np
from wcmatch.glob import (
    GLOBSTAR,
    globfilter,
)

from deepmd.files import (
    FileIdentity,
    file_identity,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    from numpy.typing import (
        DTypeLike,
    )


class DPPath(ABC):
    """Access a dataset or statistics group in a directory or HDF5 file.

    Parameters
    ----------
    path
        Directory or HDF5 file name, optionally followed by ``#/group``.
    mode
        File access mode. A read-only path rejects every write operation.
    """

    mode: str

    def __new__(cls, path: str | Path, mode: str = "r") -> Self:
        if cls is DPPath:
            if Path(path).is_dir():
                return super().__new__(DPOSPath)
            if Path(str(path).partition("#")[0]).is_file():
                return super().__new__(DPH5Path)
            raise FileNotFoundError(f"{path} not found")
        return super().__new__(cls)

    @abstractmethod
    def load_numpy(self) -> np.ndarray:
        """Read an array."""

    @abstractmethod
    def load_txt(
        self, dtype: DTypeLike = None, *, ndmin: Literal[0, 1, 2] = 0
    ) -> np.ndarray:
        """Read a text field with at least zero, one or two dimensions.

        By default text is parsed as floating point and HDF5 retains the
        stored dtype. An explicit dtype converts either source.
        """

    @abstractmethod
    def save_numpy(self, arr: np.ndarray) -> None:
        """Write an array, replacing a previous value at this path."""

    @abstractmethod
    def glob(self, pattern: str) -> list[DPPath]:
        """Match paths relative to this directory or group."""

    def rglob(self, pattern: str) -> list[DPPath]:
        """Match a pattern recursively."""
        return self.glob("**/" + pattern)

    @abstractmethod
    def is_file(self) -> bool:
        """Return whether the path identifies a file or dataset."""

    @abstractmethod
    def is_dir(self) -> bool:
        """Return whether the path identifies a directory or group."""

    @abstractmethod
    def __truediv__(self, key: str) -> DPPath:
        """Resolve a relative path."""

    @abstractmethod
    def __lt__(self, other: DPPath) -> bool:
        """Order paths within a container."""

    @abstractmethod
    def __str__(self) -> str:
        """Return the path including its container."""

    def __repr__(self) -> str:
        return f"{type(self)} ({self!s})"

    def __eq__(self, other: object) -> bool:
        return str(self) == str(other)

    def __hash__(self) -> int:
        return hash(str(self))

    @property
    @abstractmethod
    def name(self) -> str:
        """Final path component."""

    @abstractmethod
    def mkdir(self, parents: bool = False, exist_ok: bool = False) -> None:
        """Create a directory or group."""

    def _check_writable(self) -> None:
        if self.mode == "r":
            raise ValueError(f"Cannot write to read-only path {self}.")


class DPOSPath(DPPath):
    """Data stored in a directory."""

    def __init__(self, path: str | Path, mode: str = "r") -> None:
        self.mode = mode
        self.path = Path(path)

    def __getnewargs__(self) -> tuple[Path, str]:
        return self.path, self.mode

    def load_numpy(self) -> np.ndarray:
        return np.load(self.path)

    def load_txt(
        self, dtype: DTypeLike = None, *, ndmin: Literal[0, 1, 2] = 0
    ) -> np.ndarray:
        return np.loadtxt(self.path, dtype=dtype, ndmin=ndmin)

    def save_numpy(self, arr: np.ndarray) -> None:
        self._check_writable()
        with self.path.open("wb") as stream:
            np.save(stream, arr)

    def glob(self, pattern: str) -> list[DPPath]:
        return [type(self)(p, mode=self.mode) for p in self.path.glob(pattern)]

    def is_file(self) -> bool:
        return self.path.is_file()

    def is_dir(self) -> bool:
        return self.path.is_dir()

    def __truediv__(self, key: str) -> DPOSPath:
        return type(self)(self.path / key, mode=self.mode)

    def __lt__(self, other: DPOSPath) -> bool:
        return self.path < other.path

    def __str__(self) -> str:
        return str(self.path)

    @property
    def name(self) -> str:
        return self.path.name

    def mkdir(self, parents: bool = False, exist_ok: bool = False) -> None:
        self._check_writable()
        self.path.mkdir(parents=parents, exist_ok=exist_ok)


# Several systems may share one HDF5 file. Its readers own the handle,
# so releasing the last live path also releases the file descriptor.
_readers: WeakValueDictionary[FileIdentity, h5py.File] = WeakValueDictionary()


class DPH5Path(DPPath):
    """Data stored in HDF5, with groups as directories and datasets as files."""

    def __init__(self, path: str | Path, mode: str = "r") -> None:
        self.mode = mode
        self.root_path, _, name = str(path).partition("#")
        self._name = name or "/"
        identity = file_identity(self.root_path) if mode == "r" else None
        handle = _readers.get(identity) if identity is not None else None
        if handle is None or not handle.id.valid:
            handle = h5py.File(self.root_path, mode)
            if identity is not None:
                _readers[identity] = handle
        self._handle = handle

    @property
    def root(self) -> h5py.File:
        """Live file shared by all views of this container."""
        return self._handle

    def writable_file(self) -> h5py.File:
        """Acquire write access before mutating the container."""
        self._check_writable()
        return self.root

    def _at(self, name: str) -> Self:
        child = object.__new__(type(self))
        child.mode = self.mode
        child.root_path = self.root_path
        child._handle = self._handle
        child._name = name
        return child

    def dataset(self) -> h5py.Dataset:
        """Borrow the dataset for slicing while this path owns its handle."""
        return self.root[self._name]

    def load_numpy(self) -> np.ndarray:
        return self.dataset()[...]

    def load_txt(
        self, dtype: DTypeLike = None, *, ndmin: Literal[0, 1, 2] = 0
    ) -> np.ndarray:
        if ndmin not in (0, 1, 2):
            raise ValueError(f"Expected ndmin of 0, 1 or 2, got {ndmin}.")
        values = np.asarray(self.load_numpy(), dtype=dtype)
        return np.array(values, ndmin=ndmin, copy=False)

    def save_numpy(self, arr: np.ndarray) -> None:
        file = self.writable_file()
        if self._name in file:
            del file[self._name]
        file.create_dataset(self._name, data=arr)
        file.flush()

    def _descendants(self) -> list[str]:
        group = self.root.get(self._name)
        if not isinstance(group, h5py.Group):
            return []
        keys: list[str] = []
        group.visit(keys.append)
        return keys

    def _matching(self, keys: list[str], pattern: str) -> list[DPPath]:
        return [self / name for name in globfilter(keys, pattern, flags=GLOBSTAR)]

    def glob(self, pattern: str) -> list[DPPath]:
        if "/" in pattern or "**" in pattern:
            return self._matching(self._descendants(), pattern)
        group = self.root.get(self._name)
        return (
            self._matching(list(group), pattern)
            if isinstance(group, h5py.Group)
            else []
        )

    def is_file(self) -> bool:
        return isinstance(self.root.get(self._name), h5py.Dataset)

    def is_dir(self) -> bool:
        return isinstance(self.root.get(self._name), h5py.Group)

    def __truediv__(self, key: str) -> Self:
        return self._at(self._connect_path(key))

    def _connect_path(self, key: str) -> str:
        return f"{self._name.rstrip('/')}/{key.lstrip('/')}"

    def __lt__(self, other: DPH5Path) -> bool:
        return (self.root_path, self._name) < (other.root_path, other._name)

    def __str__(self) -> str:
        return f"{self.root_path}#{self._name}"

    @property
    def name(self) -> str:
        return self._name.rsplit("/", 1)[-1]

    def mkdir(self, parents: bool = False, exist_ok: bool = False) -> None:
        self._check_writable()
        entry = self.root.get(self._name)
        if entry is not None:
            if not isinstance(entry, h5py.Group) or not exist_ok:
                raise FileExistsError(f"{self} already exists.")
            return
        file = self.writable_file()
        if parents:
            file.require_group(self._name)
        else:
            file.create_group(self._name)
        file.flush()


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


def _array_inputs(
    path: Path, pattern: str, columns: dict[Path, list[Path]], *, include_regular: bool
) -> Iterator[Path]:
    """Find aliases, including dangling links to a proposed output."""
    for name in _SYSTEM_MARKERS:
        marker = path / name
        if include_regular or marker.is_symlink():
            yield marker
    for directory in path.glob(pattern):
        if columns:
            # A set can link to a directory with an unrelated name.
            yield from columns.get(directory.resolve(), ())
        if not directory.is_dir():
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith(".npy") and (
                    include_regular or entry.is_symlink()
                ):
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
    columns: dict[Path, list[Path]] = {}
    new_entries: dict[tuple[Path, str], list[Path]] = {}
    if outputs is not None:
        for target in map(Path, outputs):
            resolved = target.resolve()
            # Recursive directory creation visits missing parents even when
            # a later ".." removes them from the resolved destination.
            for part in (resolved, *resolved.parents, *target.parents):
                if part.suffix == ".npy":
                    columns.setdefault(part.parent.resolve(), []).append(resolved)
                for pattern in patterns:
                    if part.name in _SYSTEM_MARKERS or part.match(pattern):
                        if not part.exists():
                            key = part.parent.resolve(), pattern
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
                yield from new_entries.get((path.resolve(), source.pattern), ())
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
        keys = root._descendants()
        marked = {key.rsplit("/", 1)[0] for key in keys if key.endswith("/type.raw")}
        groups = [key for key in keys if key in marked]
        for pattern in searches:
            yield from root._matching(groups, "**/" + pattern)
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
