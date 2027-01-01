# SPDX-License-Identifier: LGPL-3.0-or-later
"""NPY set headers, file names and column mappings."""

import sys
from dataclasses import (
    dataclass,
)
from dataclasses import field as dataclass_field
from functools import (
    lru_cache,
)
from pathlib import (
    Path,
)
from weakref import (
    ref,
)

import numpy as np

from deepmd.data.reading.fields import (
    frame_point_count,
)
from deepmd.files.arrays import (
    DPPath,
)


def _mapping_capacity() -> int:
    """Leave file descriptors available for readers, workers and logging."""
    if sys.platform == "win32":
        return 512

    import resource

    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit == resource.RLIM_INFINITY:
        return 512
    return min(512, limit // 2)


@lru_cache(maxsize=_mapping_capacity())
def _mmap(path: Path, device: int, inode: int, mtime_ns: int) -> np.memmap:
    """Reuse a read-only mapping until the source file changes."""
    return np.load(path, mmap_mode="r")


def _array(path: DPPath) -> np.memmap:
    name = Path(str(path)).absolute()
    # Replacing a column can preserve its modification time.
    info = name.stat()
    return _mmap(name, info.st_dev, info.st_ino, info.st_mtime_ns)


def frame_count(directory: DPPath) -> int:
    """Read only the coordinate header, including the flat one-frame format."""
    path = directory / "coord.npy"
    # Counting systems must not keep a descriptor open for each set.
    shape = np.load(str(path), mmap_mode="r").shape
    return shape[0] if len(shape) > 1 else 1


def column_path(
    directory: DPPath, key: str, must: bool, names: dict[str, tuple[str, ...]]
) -> DPPath | None:
    """Resolve the first available source in the field's search order."""
    candidates = names.get(key, (key,))
    for name in candidates:
        path = directory / f"{name}.npy"
        if path.is_file():
            return path
    if must:
        expected = " or ".join(f"{name}.npy" for name in candidates)
        raise RuntimeError(
            f"Missing required field {key!r} in {directory}. Expected {expected}."
        )
    return None


def grid_extent(
    path: DPPath, nframes: int, ndof: int, shape: tuple[int, ...] | None = None
) -> int:
    """Validate frame-major metadata before slicing or budgeting a grid."""
    if shape is None:
        shape = _array(path).shape
    if len(shape) not in (2, 3):
        raise ValueError(
            f"The frame-major data {path} must have shape "
            f"(nframes, npoints * ndof) or (nframes, npoints, ndof), but got {shape}"
        )
    if shape[0] != nframes:
        raise ValueError(
            f"The frame count of data {path} is {shape[0]}, expected {nframes}"
        )
    return frame_point_count(shape[1:], ndof, path)


Column = tuple[DPPath, np.memmap]


@dataclass
class SetColumns:
    """Resolve names once per set. Only the bounded cache owns file mappings."""

    directory: DPPath
    nframes: int
    names: dict[str, tuple[str, ...]]
    _paths: dict[str, DPPath | None] = dataclass_field(default_factory=dict, init=False)
    _arrays: dict[str, ref[np.memmap]] = dataclass_field(
        default_factory=dict, init=False
    )

    def column(self, key: str, must: bool) -> Column | None:
        if key not in self._paths:
            self._paths[key] = column_path(self.directory, key, must, self.names)
        path = self._paths[key]
        if path is None:
            return None
        cached = self._arrays.get(key)
        array = cached() if cached is not None else None
        if array is None:
            # A mapping must release its file descriptor on LRU eviction.
            array = _array(path)
            self._arrays[key] = ref(array)
        return path, array
