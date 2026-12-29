# SPDX-License-Identifier: LGPL-3.0-or-later
"""Set-local column reads and layout conversion for NumPy and HDF5 sources."""

import math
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

import h5py
import numpy as np

from deepmd.data.fields import (
    batch_find_flag,
)
from deepmd.env import (
    GLOBAL_ENER_FLOAT_PRECISION,
    GLOBAL_NP_FLOAT_PRECISION,
    LRU_CACHE_SIZE,
)
from deepmd.utils.path import (
    DPH5Path,
    DPPath,
)


@lru_cache(maxsize=LRU_CACHE_SIZE)
def _mmap(path: Path, mtime_ns: int) -> np.memmap:
    """Reuse a read-only mapping until the source file changes."""
    return np.load(path, mmap_mode="r")


def _array(path: DPPath) -> np.memmap | h5py.Dataset:
    if isinstance(path, DPH5Path):
        return path.root[path._name]
    name = Path(str(path)).absolute()
    return _mmap(name, name.stat().st_mtime_ns)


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
    for name in names.get(key, (key,)):
        path = directory / f"{name}.npy"
        if path.is_file():
            return path
    if must:
        path = directory / f"{key}.npy"
        raise RuntimeError(f"{path} not found!")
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
    if (len(shape) == 3 and shape[-1] != ndof) or shape[-1] % ndof:
        raise ValueError(
            f"The data {path} has trailing dimension {shape[-1]} "
            f"incompatible with the declared ndof {ndof}"
        )
    points = shape[1] if len(shape) == 3 else shape[1] // ndof
    if points == 0:
        raise ValueError(
            f"The frame-major data {path} must contain at least one point per frame"
        )
    return points


Column = tuple[DPPath, np.memmap | h5py.Dataset]


@dataclass
class SetColumns:
    """Open each requested column once during a training pass over a set."""

    directory: DPPath
    nframes: int
    names: dict[str, tuple[str, ...]]
    _columns: dict[str, Column | None] = field(default_factory=dict, init=False)

    def column(self, key: str, must: bool) -> Column | None:
        if key not in self._columns:
            path = column_path(self.directory, key, must, self.names)
            self._columns[key] = (path, _array(path)) if path else None
        return self._columns[key]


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
        requirement: dict[str, Any],
        atom_type: np.ndarray,
        order: np.ndarray,
    ) -> tuple[np.float32, np.ndarray]:
        """Resolve one stored or defaulted column in model atom order."""
        column = self.source.column(key, requirement["must"])
        dtype = requirement["dtype"]
        if dtype is None:
            dtype = (
                GLOBAL_ENER_FLOAT_PRECISION
                if requirement["high_prec"]
                else GLOBAL_NP_FLOAT_PRECISION
            )
        ndof = requirement["ndof"]
        special = requirement.get("special_shape")
        if special == "frame_major":
            if column is None:
                return np.float32(0), np.empty((self.count, 0, ndof), dtype=dtype)
            path, array = column
            grid_extent(path, self.source.nframes, ndof, array.shape)
            values = self.read(array).reshape(self.count, *array.shape[1:])
        elif special == "hessian" or key == "hessian":
            values = self._hessian(column, requirement["default"], dtype, order)
        elif requirement["atomic"]:
            values = self._atomic(column, requirement, dtype, atom_type, order)
        elif column is None:
            values = np.full((self.count, ndof), requirement["default"], dtype=dtype)
        else:
            path, array = column
            self._check_shape(path, array, (ndof,))
            values = self.read(array).reshape(self.count, ndof)

        if requirement["repeat"] != 1:
            values = np.repeat(values, requirement["repeat"], axis=-1)
        available = column is not None or requirement["source_policy"] == "default"
        return np.float32(available), values.astype(
            dtype, copy=not values.flags.writeable
        )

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
        requirement: dict[str, Any],
        dtype: np.dtype,
        atom_type: np.ndarray,
        order: np.ndarray,
    ) -> np.ndarray:
        ndof = requirement["ndof"]
        selected = requirement["type_sel"]
        full = selected is None or requirement["output_natoms_for_type_sel"]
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
                (self.count, count, ndof), requirement["default"], dtype=dtype
            ).reshape(self.count, count * ndof)

        path, array = column
        widths = (natoms * ndof,) if nsel == natoms else (natoms * ndof, nsel * ndof)
        self._check_shape(path, array, widths)
        values = self.read(array).reshape(self.count, stored, ndof)
        if stored != natoms and full:
            expanded = np.zeros((self.count, natoms, ndof), dtype=dtype)
            if mask.ndim == 1:
                expanded[:, mask] = values
            else:
                expanded[mask] = values.reshape(-1, ndof)
            values = expanded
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


def _merged_column(
    value: np.ndarray,
    nframes: int,
    key: str,
    field: dict[str, Any],
    pad_atoms: int | None,
) -> np.ndarray:
    """Allocate a destination with neutral padding for unavailable entries."""
    if key.startswith("find_"):
        return np.empty(nframes, dtype=np.float32)
    if field.get("special_shape") == "frame_major":
        return np.full((nframes, *value.shape[1:]), field["default"], dtype=value.dtype)
    if pad_atoms is not None:
        if key == "type":
            return np.full((nframes, pad_atoms), -1, dtype=value.dtype)
        if key == "hessian" or field.get("special_shape") == "hessian":
            return np.zeros((nframes, (3 * pad_atoms) ** 2), dtype=value.dtype)
        if field.get("atomic"):
            width = pad_atoms * field["ndof"] * field["repeat"]
            return np.zeros((nframes, width), dtype=value.dtype)
    return np.empty((nframes, *value.shape[1:]), dtype=value.dtype)


def assemble_rows(
    parts: Iterable[tuple[np.ndarray, dict[str, Any]]],
    nframes: int,
    fields: dict[str, dict[str, Any]],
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
            field = fields.get(key, {})
            special = field.get("special_shape")
            # The first labelled set determines a missing grid's extent.
            if key not in batch or (special == "frame_major" and not batch[key].size):
                batch[key] = _merged_column(value, nframes, key, field, pad_atoms)
            dest = batch[key]
            if special == "frame_major" and not value.size:
                continue
            fixed_width = special == "frame_major" or (
                pad_atoms is None and field.get("type_sel") is not None
            )
            if fixed_width and dest.shape[1:] != value.shape[1:]:
                # grid_extent validates ndof for both flat and structured sets.
                width = math.prod(dest.shape[1:])
                if special != "frame_major" or math.prod(value.shape[1:]) != width:
                    raise ValueError(
                        f"The data {key} has inconsistent extents "
                        f"{dest.shape[1:]} and {value.shape[1:]}"
                    )
                value = value.reshape(len(positions), *dest.shape[1:])
            if pad_atoms is not None and (key == "hessian" or special == "hessian"):
                width = 3 * pad_atoms
                size = 3 * data["type"].shape[1]
                square = dest.reshape(nframes, width, width)
                square[positions, :size, :size] = value.reshape(-1, size, size)
            elif pad_atoms is not None and (key == "type" or field.get("atomic")):
                dest[positions, : value.shape[1]] = value
            else:
                dest[positions] = value
    for key, values in batch.items():
        if key.startswith("find_"):
            batch[key] = batch_find_flag(values)
    return batch
