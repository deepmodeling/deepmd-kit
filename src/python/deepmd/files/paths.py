# SPDX-License-Identifier: LGPL-3.0-or-later
"""Array paths for NumPy directories and HDF5 containers."""

from __future__ import (
    annotations,
)

from abc import (
    ABC,
    abstractmethod,
)
from contextlib import (
    ExitStack,
)
from pathlib import (
    Path,
    PurePosixPath,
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
        Mapping,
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


def _check_dataset_path(file: h5py.File, name: str) -> None:
    """Reject indirect writes through links and replacement of non-datasets."""
    parts = PurePosixPath(name.lstrip("/")).parts
    if not parts:
        raise ValueError(f"Expected a dataset path inside {file.filename}.")
    parent: h5py.Group = file
    for index, part in enumerate(parts):
        link = parent.get(part, getlink=True)
        if link is None:
            return
        expected = h5py.Dataset if index == len(parts) - 1 else h5py.Group
        if (
            not isinstance(link, h5py.HardLink)
            or parent.get(part, getclass=True) is not expected
        ):
            raise ValueError(
                f"Expected a local HDF5 dataset path, got {file.filename}#{name}."
            )
        if expected is h5py.Group:
            parent = parent[part]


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
        parent, _, name = self._name.rpartition("/")
        self._at(parent).replace_datasets({name: arr})

    def replace_datasets(
        self, items: Mapping[str, np.ndarray | None], *, marker: str | None = None
    ) -> None:
        """Replace dataset links as a group, retiring entries with no value.

        The optional interruption marker remains visible until all changes
        reach the file. A later reader can then reject an incomplete group.
        """
        self._check_writable()
        targets = {self._connect_path(key): value for key, value in items.items()}
        for name in targets:
            _check_dataset_path(self.root, name)
        if marker is not None:
            marker = self._connect_path(marker)
            if marker in targets:
                raise ValueError(f"Dataset path {marker} is the transaction marker.")
            _check_dataset_path(self.root, marker)

        # The anonymous group keeps all new values off the visible paths.
        # Retained dataset handles keep unlinked originals alive for rollback.
        file = self.writable_file()
        staged = file.create_group(None)
        updates = {
            name: staged.create_dataset(name.lstrip("/"), data=value)
            for name, value in targets.items()
            if value is not None
        }
        # Staging failures leave the previous cache readable. Only link
        # replacement can expose a mixture of current and previous values.
        if marker is not None and marker not in file:
            file.create_dataset(marker, data=np.array([1], dtype=np.uint8))
            file.flush()
        with ExitStack() as restore:
            for name in targets:
                if name in file:
                    original = file[name]
                    del file[name]
                    restore.callback(file.__setitem__, name, original)
                if name in updates:
                    file[name] = updates[name]
                    restore.callback(file.__delitem__, name)
            file.flush()
            restore.pop_all()
        if marker is not None:
            del file[marker]
            file.flush()

    def descendant_names(self) -> list[str]:
        """List descendant names in HDF5 traversal order."""
        group = self.root.get(self._name)
        if not isinstance(group, h5py.Group):
            return []
        keys: list[str] = []
        group.visit(keys.append)
        return keys

    def match_names(self, keys: list[str], pattern: str) -> list[DPPath]:
        """Filter a name list without traversing the container again."""
        return [self / name for name in globfilter(keys, pattern, flags=GLOBSTAR)]

    def glob(self, pattern: str) -> list[DPPath]:
        if "/" in pattern or "**" in pattern:
            return self.match_names(self.descendant_names(), pattern)
        group = self.root.get(self._name)
        return (
            self.match_names(list(group), pattern)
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
