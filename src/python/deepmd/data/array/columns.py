# SPDX-License-Identifier: LGPL-3.0-or-later
"""Set-local column reads and layout conversion for NumPy and HDF5 sources."""

import sys
from collections.abc import (
    Iterable,
)
from dataclasses import (
    dataclass,
    field,
)
from functools import (
    cached_property,
    lru_cache,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)
from weakref import (
    ref,
)

import h5py
import numpy as np

from deepmd.data.fields import (
    DataRequirementItem,
    batch_find_flag,
    expand_atomic_labels,
    frame_point_count,
)
from deepmd.dpmodel.charge_state import (
    check_charge_state_cast,
    check_charge_state_layout,
)
from deepmd.files.paths import (
    DPH5Path,
    DPPath,
)
from deepmd.numeric import (
    is_real_dtype,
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


def _array(path: DPPath) -> np.memmap | h5py.Dataset:
    if isinstance(path, DPH5Path):
        return path.dataset()
    name = Path(str(path)).absolute()
    # Replacing a column can preserve its modification time.
    info = name.stat()
    return _mmap(name, info.st_dev, info.st_ino, info.st_mtime_ns)


def frame_count(directory: DPPath) -> int:
    """Read only the coordinate header, including the flat one-frame format."""
    path = directory / "coord.npy"
    if isinstance(path, DPH5Path):
        shape = _array(path).shape
    else:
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


Column = tuple[DPPath, np.memmap | h5py.Dataset]


@dataclass
class SetColumns:
    """Resolve names once per set. Only the bounded cache owns file mappings."""

    directory: DPPath
    nframes: int
    names: dict[str, tuple[str, ...]]
    _paths: dict[str, DPPath | None] = field(default_factory=dict, init=False)
    _arrays: dict[str, ref[np.memmap] | h5py.Dataset] = field(
        default_factory=dict, init=False
    )

    def column(self, key: str, must: bool) -> Column | None:
        if key not in self._paths:
            self._paths[key] = column_path(self.directory, key, must, self.names)
        path = self._paths[key]
        if path is None:
            return None
        cached = self._arrays.get(key)
        array = cached() if isinstance(cached, ref) else cached
        if array is None:
            # An HDF5 dataset borrows the path's shared file. A NumPy mapping
            # owns a descriptor and must be releasable on LRU eviction.
            array = _array(path)
            self._arrays[key] = ref(array) if isinstance(array, np.memmap) else array
        return path, array


@dataclass(frozen=True)
class SetRows:
    """One selection shared by every column of a set.

    NumPy can gather arbitrary source rows directly. HDF5 requires increasing
    unique indices. The inverse permutation restores all sampled occurrences,
    including repeated rows, after one read of each requested column.
    """

    source: SetColumns
    rows: np.ndarray | None = None

    @property
    def count(self) -> int:
        return self.source.nframes if self.rows is None else len(self.rows)

    @cached_property
    def _hdf5_selection(self) -> tuple[slice | np.ndarray, np.ndarray | None]:
        rows = self.rows
        if rows is None:
            return slice(None), None
        if not len(rows):
            return slice(0), None
        if len(rows) == 1 or np.all(np.diff(rows) == 1):
            return slice(rows[0], rows[-1] + 1), None
        unique, inverse = np.unique(rows, return_inverse=True)
        if unique[-1] - unique[0] == len(unique) - 1:
            return slice(unique[0], unique[-1] + 1), inverse
        return unique, inverse

    def read(self, array: np.memmap | h5py.Dataset) -> np.ndarray:
        """Read the selected frames before dtype conversion or reordering."""
        if self.rows is None:
            return array[...]
        if self.source.nframes == 1:
            # A single frame may omit its leading frame dimension.
            return array[...].reshape(1, -1)[self.rows]
        if array.ndim == 1 and array.size != self.source.nframes:
            # Flat Cartesian matrices span consecutive scalar entries.
            width = array.size // self.source.nframes
            if isinstance(array, np.memmap):
                return array.reshape(self.source.nframes, width)[self.rows]
            result = np.empty((len(self.rows), width), dtype=array.dtype)
            for row, source in enumerate(self.rows):
                result[row] = array[source * width : (source + 1) * width]
            return result
        if isinstance(array, np.memmap):
            return array[self.rows]
        selection, inverse = self._hdf5_selection
        values = array[selection]
        return values if inverse is None else values[inverse]

    def atom_types(self, natoms: int) -> np.ndarray:
        """Read the real types of just the selected mixed-type frames."""
        column = self.source.column("real_atom_types", must=True)
        assert column is not None
        path, array = column
        self._check_shape(path, array, (natoms,))
        return self.read(array).reshape(self.count, natoms)

    def _check_shape(
        self,
        path: DPPath,
        array: np.memmap | h5py.Dataset,
        widths: tuple[int, ...],
    ) -> None:
        if (
            self.source.nframes > 1
            and array.ndim > 1
            and array.shape[0] != self.source.nframes
        ) or not any(array.size == self.source.nframes * width for width in widths):
            raise ValueError(
                f"Invalid shape {array.shape} in {path}: expected {self.source.nframes} "
                f"frames of {' or '.join(map(str, widths))} entries"
            )

    def field(
        self,
        key: str,
        requirement: DataRequirementItem,
        atom_type: np.ndarray,
        order: np.ndarray,
    ) -> tuple[np.float32, np.ndarray]:
        """Resolve one stored or defaulted column in model atom order."""
        column = self.source.column(key, requirement.must)
        dtype = requirement.resolved_dtype
        ndof = requirement.ndof
        special = requirement.special_shape
        if special == "frame_major":
            if column is None:
                return np.float32(0), np.empty((self.count, 0, ndof), dtype=dtype)
            path, array = column
            npoints = grid_extent(path, self.source.nframes, ndof, array.shape)
            values = self.read(array).reshape(self.count, npoints, ndof)
        elif special == "hessian":
            values = self._hessian(column, requirement.default, dtype, order)
        elif requirement.atomic:
            values = self._atomic(column, requirement, dtype, atom_type, order)
        elif column is None:
            values = np.full((self.count, ndof), requirement.default, dtype=dtype)
        else:
            path, array = column
            self._check_shape(path, array, (ndof,))
            values = self.read(array)
            if key == "charge_spin":
                check_charge_state_layout(array.shape, real=is_real_dtype(array.dtype))
                check_charge_state_cast(values, dtype)
            values = values.reshape(self.count, ndof)

        if requirement.repeat != 1:
            values = np.repeat(values, requirement.repeat, axis=-1)
        available = column is not None or requirement.source_policy == "default"
        if key == "numb_copy" and column is not None:
            _validate_numb_copy(values, dtype, self.source.directory)
        values = values.astype(dtype, copy=not values.flags.writeable)
        return np.float32(available), values

    def _hessian(
        self,
        column: Column | None,
        default: float,
        dtype: np.dtype,
        order: np.ndarray,
    ) -> np.ndarray:
        width = 3 * len(order)
        if column is None:
            return np.full((self.count, width * width), default, dtype=dtype)
        path, array = column
        self._check_shape(path, array, (width * width,))
        values = self.read(array)
        if np.any(order[1:] < order[:-1]):
            # Apply the coordinate permutation to both Cartesian axes.
            axes = (order[:, None] * 3 + np.arange(3, dtype=np.int64)).ravel()
            values = values.reshape(self.count, width, width)[:, axes[:, None], axes]
        return values.reshape(self.count, width * width)

    def _atomic(
        self,
        column: Column | None,
        requirement: DataRequirementItem,
        dtype: np.dtype,
        atom_type: np.ndarray,
        order: np.ndarray,
    ) -> np.ndarray:
        ndof = requirement.ndof
        selected = requirement.type_sel
        full = not requirement.compact
        natoms = len(order)
        stored = natoms
        if selected is not None and column is not None and self.source.nframes:
            stored = column[1].size // (self.source.nframes * ndof)
        nsel = stored
        if selected is not None and (not full or stored != natoms):
            mask = np.isin(atom_type, selected)
            counts = np.atleast_1d(mask.sum(axis=-1))
            if counts.size:
                nsel = int(counts[0])
            if np.any(counts != nsel):
                raise ValueError(
                    f"Compact labels in {self.source.directory} require the same "
                    f"number of atoms of types {selected} in each frame. "
                    "Use full-width labels and output_natoms_for_type_sel=True."
                )
        count = natoms if full else nsel
        if column is None:
            return np.full(
                (self.count, count, ndof), requirement.default, dtype=dtype
            ).reshape(self.count, count * ndof)

        path, array = column
        widths = (natoms * ndof,) if nsel == natoms else (natoms * ndof, nsel * ndof)
        self._check_shape(path, array, widths)
        values = self.read(array).reshape(self.count, stored, ndof)
        if stored != natoms and full:
            values = expand_atomic_labels(values, mask)
        elif count != natoms:
            if mask.ndim == 2:
                # Mixed frames keep source order but select different positions.
                if stored == natoms:
                    values = values[mask]
                return values.reshape(self.count, count * ndof)
            # Fixed types select the same subsequence of the model order.
            order = order[mask[order]]
            if stored == nsel:
                order = np.cumsum(mask)[order] - 1
        if count != natoms or np.any(order[1:] < order[:-1]):
            values = values[:, order]
        return values.reshape(self.count, count * ndof)


def _validate_numb_copy(
    values: np.ndarray,
    dtype: np.dtype,
    directory: DPPath,
) -> None:
    """Ensure stored copy weights are exact non-negative integers in range."""
    kind = values.dtype.kind
    if kind not in "iuf":
        raise ValueError(
            f"Invalid numb_copy dtype {values.dtype} in {directory}: "
            "expected non-negative integer counts."
        )
    if kind == "f":
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite numb_copy in {directory}")
        if np.any(values < 0):
            raise ValueError(f"Negative numb_copy in {directory}")
        if np.any(np.floor(values) != values):
            raise ValueError(f"Non-integer numb_copy in {directory}")
        if np.issubdtype(dtype, np.integer):
            # Signed integer upper bound + 1 is an exact power of two in binary
            # floating point, so strict inequality prevents overflow on cast.
            limit = float(np.iinfo(dtype).max + 1)
            if float(np.finfo(values.dtype).max) >= limit and np.any(values >= limit):
                raise ValueError(f"Out-of-range numb_copy in {directory}")
        return
    if kind == "i" and np.any(values < 0):
        raise ValueError(f"Negative numb_copy in {directory}")
    if np.issubdtype(dtype, np.integer) and np.any(values > np.iinfo(dtype).max):
        raise ValueError(f"Out-of-range numb_copy in {directory}")


def _merged_column(
    value: np.ndarray,
    nframes: int,
    key: str,
    field: DataRequirementItem | None,
    pad_atoms: int | None,
) -> np.ndarray:
    """Allocate a destination with neutral padding for unavailable entries."""
    if key.startswith("find_"):
        return np.empty(nframes, dtype=np.float32)
    if field is not None and field.special_shape == "frame_major":
        return np.full((nframes, *value.shape[1:]), field.default, dtype=value.dtype)
    if pad_atoms is not None:
        if key == "type":
            return np.full((nframes, pad_atoms), -1, dtype=value.dtype)
        if field is not None and field.special_shape == "hessian":
            return np.zeros((nframes, (3 * pad_atoms) ** 2), dtype=value.dtype)
        if field is not None and field.atomic and not field.compact:
            width = pad_atoms * field.ndof * field.repeat
            return np.zeros((nframes, width), dtype=value.dtype)
    return np.empty((nframes, *value.shape[1:]), dtype=value.dtype)


def assemble_rows(
    parts: Iterable[tuple[np.ndarray, dict[str, Any]]],
    nframes: int,
    fields: dict[str, DataRequirementItem],
    *,
    pad_atoms: int | None = None,
) -> dict[str, Any]:
    """Scatter set-local batches back into sample order.

    A mixed-system batch pads atom axes to a common width. For a Cartesian
    Hessian both axes refer to atoms, so each square block is embedded in
    the upper left corner of the padded matrix.
    """
    batch: dict[str, Any] = {}
    for positions, data in parts:
        for key, value in data.items():
            field = fields.get(key)
            special = field.special_shape if field is not None else None
            # The first labelled set determines a missing grid's extent.
            if key not in batch or (special == "frame_major" and not batch[key].size):
                batch[key] = _merged_column(value, nframes, key, field, pad_atoms)
            dest = batch[key]
            if special == "frame_major" and not value.size:
                continue
            # Compact labels follow the selected subsequence, independent of
            # the number of unselected atoms or padding slots in each frame.
            fixed_width = special == "frame_major" or (
                field is not None and field.compact
            )
            if fixed_width and dest.shape[1:] != value.shape[1:]:
                raise ValueError(
                    f"The data {key} has inconsistent extents "
                    f"{dest.shape[1:]} and {value.shape[1:]}"
                )
            if pad_atoms is not None and special == "hessian":
                width = 3 * pad_atoms
                size = 3 * data["type"].shape[1]
                square = dest.reshape(nframes, width, width)
                square[positions, :size, :size] = value.reshape(-1, size, size)
            elif pad_atoms is not None and (
                key == "type" or (field is not None and field.atomic)
            ):
                dest[positions, : value.shape[1]] = value
            else:
                dest[positions] = value
    for key, values in batch.items():
        if key.startswith("find_"):
            batch[key] = batch_find_flag(values)
    return batch
