# SPDX-License-Identifier: LGPL-3.0-or-later
"""Set-local column reads and layout conversion for NPY systems."""

import sys
from collections.abc import (
    Iterable,
)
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
from typing import (
    Any,
)
from weakref import (
    ref,
)

import numpy as np

from deepmd.data.batch import (
    FrameSelection,
    SampleBatch,
    padded_hessian,
)
from deepmd.data.dataset import (
    BatchReader,
    Dataset,
)
from deepmd.data.distance import (
    assign_pair_margin,
)
from deepmd.data.fields import (
    DataRequirementItem,
    batch_find_flag,
    frame_point_count,
)
from deepmd.dpmodel.charge_state import (
    check_charge_state_cast,
)
from deepmd.files.paths import (
    DPPath,
)
from deepmd.quantities import (
    ENERGY,
    FORCE,
    MAGNETIC_FORCE,
    VIRIAL,
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    FrameRequirements,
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


def batch_columns(
    dataset: Dataset,
    requirements: dict[str, DataRequirementItem],
    type_map: tuple[str, ...] | None,
) -> BatchReader:
    """Resolve physical axes and bind one dataset read per training request."""
    conditions = {}
    columns = {}
    selected = {}
    precision = {}
    for key, requirement in requirements.items():
        if requirement.source_policy == "derived":
            continue
        name = requirement.source or key
        dtype = requirement.resolved_dtype
        if dtype.kind == "f":
            precision[{"coord": "positions", "box": "cell"}.get(name, name)] = (
                dtype.name
            )
        if key in {"coord", "box"}:
            continue
        if requirement.special_shape == "hessian":
            spec = QuantitySpec(("atom", "xyz", "atom", "xyz"), "eV/Å²")
        elif requirement.special_shape == "frame_major":
            spec = QuantitySpec(("point", requirement.ndof))
        elif requirement.quantity is not None:
            spec = requirement.quantity
        elif requirement.atomic:
            if name == "force" and requirement.ndof == 3:
                spec = FORCE
            elif name == "force_mag" and requirement.ndof == 3:
                spec = MAGNETIC_FORCE
            else:
                spec = QuantitySpec(("atom", requirement.ndof))
        elif name == "energy" and requirement.ndof == 1:
            spec = ENERGY
        elif name == "virial" and requirement.ndof == 9:
            spec = VIRIAL
        else:
            spec = QuantitySpec((requirement.ndof,))
        if requirement.atomic and requirement.type_sel is not None:
            selected[name] = requirement.type_sel
        if name in {"fparam", "aparam", "spin", "charge_spin"} or (
            name == "grid" and requirement.special_shape == "frame_major"
        ):
            conditions[name] = spec
        else:
            columns[name] = spec
    return dataset.reader(
        type_map=type_map,
        frames=FrameRequirements(conditions=conditions, precision=precision),
        columns=columns,
        selected_types=selected,
    )


def _cartesian_matrices(
    observations: ObservedValues,
    types: np.ndarray,
    order: np.ndarray | None,
    selection: FrameSelection,
    source: str,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Restore both Cartesian axes to the slot order used by the training loss."""
    width = 3 * types.shape[1]
    result = np.zeros((len(selection), width, width), dtype=dtype)
    provided = np.zeros(len(selection), dtype=bool)
    if order is not None:
        axes = (3 * order[:, None] + np.arange(3, dtype=np.int64)).ravel()
    for index, block in enumerate(observations.values):
        if block is None:
            continue
        matrix = padded_hessian(
            block,
            types[index] != -1,
            types.shape[1],
            selection.frame_indices[index],
            source,
        )
        provided[index] = True
        result[index] = matrix if order is None else matrix[axes[:, None], axes]
    return result.reshape(len(selection), -1), provided


def _field_values(
    key: str,
    field: DataRequirementItem,
    observation: ObservedValues | None,
    types: np.ndarray,
    order: np.ndarray | None,
    selection: FrameSelection,
    source: str,
) -> tuple[np.ndarray, np.float32 | np.ndarray]:
    """Materialize one declared field with its own default and availability."""
    size = len(selection)
    dtype = field.resolved_dtype
    if observation is None:
        if field.must:
            raise ValueError(
                f"Missing required field {key!r} in frame {selection.frame_indices[0]} of {source}"
            )
        if field.special_shape == "frame_major":
            return np.empty((size, 0, field.ndof), dtype=dtype), np.float32(0)
        if field.special_shape == "hessian":
            shape = (size, (3 * types.shape[1]) ** 2)
        else:
            shape = (
                (size, types.shape[1], field.ndof)
                if field.atomic
                else (size, field.ndof)
            )
        values = np.full(shape, field.default, dtype=dtype)
        present = np.float32(field.source_policy == "default")
    else:
        if field.special_shape == "hessian":
            values, flags = _cartesian_matrices(
                observation, types, order, selection, source, dtype
            )
        else:
            values = observation.values
            if key == "charge_spin":
                check_charge_state_cast(values, dtype)
            values = values.astype(dtype, copy=False)
            flags = observation.frame_present
            if observation.row_present is not None:
                flags = observation.row_present.any(axis=1)
        present = np.float32(1)
        if flags is not None and not flags.all():
            if field.must:
                row = int(np.flatnonzero(~flags)[0])
                raise ValueError(
                    f"Missing required field {key!r} in frame {selection.frame_indices[row]} of {source}"
                )
            if field.source_policy != "default":
                present = batch_find_flag(flags)
            if np.any(field.default):
                values = values.copy()
                values[~flags] = field.default
    if field.atomic:
        if order is not None:
            values = np.take(values, order, axis=1)
        if field.compact:
            source_types = types if order is None else np.take(types, order, axis=1)
            keep = np.isin(source_types, field.type_sel)
            counts = keep.sum(axis=1)
            if np.any(counts != counts[0]):
                raise ValueError(
                    f"Compact labels in {source} require equal selected counts"
                )
            values = values[keep]
    if field.special_shape != "frame_major":
        values = values.reshape(size, -1)
    if field.repeat != 1:
        values = np.repeat(values, field.repeat, axis=-1)
    return values, present


def project_batch(
    sample: SampleBatch,
    requirements: dict[str, DataRequirementItem],
    order: np.ndarray | None,
    source: str,
    *,
    include_missing: bool,
) -> dict[str, Any]:
    """Place physical quantities on the rectangular axes used by training."""
    frames = sample.frames
    size = len(sample.selection)
    types = frames.atom_types
    coord = frames.positions
    sorted_types = types
    if order is not None:
        coord = np.take(coord, order, axis=1)
        sorted_types = np.take(types, order, axis=1)
    coord = coord.astype(requirements["coord"].resolved_dtype, copy=False)
    box_dtype = requirements["box"].resolved_dtype
    box = (
        np.zeros((size, 9), dtype=box_dtype)
        if frames.cell is None
        else frames.cell.reshape(size, 9).astype(box_dtype, copy=False)
    )
    data = {
        "type": sorted_types.astype(np.int32, copy=False),
        "coord": coord.reshape(size, -1),
        "box": box,
        "find_coord": np.float32(1),
        "find_box": np.float32(frames.cell is not None),
    }
    # A source frame has the same margin on every draw, independently of
    # the model's coordinate precision and the order of cached rows.
    if "pair_margin" in requirements:
        assign_pair_margin(
            data,
            requirements["pair_margin"],
            coord=frames.positions,
            types=types,
            boxes=frames.cell,
        )
    if sample.eligible_frames is not True:
        data["frame_mask"] = sample.eligible_frames
    for key, field in requirements.items():
        if key in {"coord", "box"} or field.source_policy == "derived":
            continue
        name = field.source or key
        value = sample.columns.get(name, frames.conditions.get(name))
        if not include_missing and field.special_shape == "hessian" and value is None:
            data["find_" + key] = np.float32(0)
            continue
        data[key], data["find_" + key] = _field_values(
            key, field, value, types, order, sample.selection, source
        )
    return data


def _merged_column(
    value: np.ndarray,
    nframes: int,
    key: str,
    field: DataRequirementItem | None,
    pad_atoms: int | None,
) -> np.ndarray:
    """Allocate a destination with neutral padding for unavailable entries."""
    if key == "frame_mask":
        # Systems without an eligibility column contribute every drawn frame.
        return np.ones(nframes, dtype=bool)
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
