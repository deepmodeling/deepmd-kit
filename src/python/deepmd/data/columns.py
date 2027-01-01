# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind source columns to physical axes and place rows in request order."""

from collections.abc import (
    Mapping,
    Sequence,
)
from math import (
    prod,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.data.batch import (
    FrameSelection,
    SampleBatch,
    compact_hessian,
)
from deepmd.data.fields import (
    frame_point_count,
)
from deepmd.numeric import (
    is_real_dtype,
)
from deepmd.quantities import (
    Axis,
    ObservedValues,
    QuantitySpec,
)
from deepmd.structures import (
    AtomicFrames,
    FrameRequirements,
    InvalidFrameError,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb import (
        LmdbSource,
    )
    from deepmd.data.npy import (
        NpySource,
    )

type Group = tuple[np.ndarray, dict[str, np.ndarray], NpySource | LmdbSource]
type Block = tuple[np.ndarray, np.ndarray, np.ndarray | None]

_TYPES = QuantitySpec(("atom",), "1", "index")
_POSITIONS = QuantitySpec(("atom", "xyz"), "Å")
_CELL = QuantitySpec(("xyz", "xyz"), "Å")
_CARTESIAN_MATRIX = ("atom", "xyz", "atom", "xyz")


def column_names(
    specs: Mapping[str, QuantitySpec], frames: bool
) -> dict[str, tuple[str, ...]]:
    """Resolve atomic synonyms only when no literal field owns the alias."""
    names = {"frame_mask": ("frame_mask",)}
    if frames:
        names.update({"coord": ("coord",), "box": ("box",)})
    if frames or any("atom" in spec.axes for spec in specs.values()):
        names["atype"] = ("atype",)
    for key, spec in specs.items():
        if not key or "/" in key or "\\" in key:
            raise ValueError(f"Invalid column name {key!r}")
        if key == "atom_types":
            if spec.axes != _TYPES.axes or spec.value_kind != _TYPES.value_kind:
                raise ValueError(f"Expected {_TYPES} for atom_types, got {spec}")
            continue
        candidates = (key,)
        if (
            spec.row_axis == 0
            and spec.axes[0] == "atom"
            and key.startswith(("atom_", "atomic_"))
        ):
            name = key.split("_", 1)[1]
            alias = ("atomic_" if key.startswith("atom_") else "atom_") + name
            if alias not in specs:
                candidates += (alias,)
        names[key] = candidates
    return names


def _extent(axis: Axis) -> int:
    if isinstance(axis, int) and axis > 0:
        return axis
    if isinstance(axis, tuple) and axis:
        return len(axis)
    if axis == "xyz":
        return 3
    raise ValueError(f"Unknown component axis {axis!r}")


def _decode(
    key: str,
    spec: QuantitySpec,
    group: Group,
    selection: FrameSelection,
    selected: Sequence[int] | None,
) -> Block:
    rows, data, source = group
    path = source.path
    values = data[key]
    if key == "charge_spin" and not is_real_dtype(values.dtype):
        raise ValueError(f"Charge and multiplicity in {path} must be real integers.")
    if (
        spec.value_kind == "index"
        and key != "atype"
        and (
            values.dtype.kind not in "iuf"
            or np.any(values < -(2**63))
            or np.any(values >= 2**63)
            or (values.dtype.kind == "f" and np.any(values != np.floor(values)))
        )
    ):
        raise ValueError(f"Expected signed integer indices for {key} in {path}")
    if spec.value_kind == "flag" and np.any((values != 0) & (values != 1)):
        raise ValueError(f"Expected boolean values for {key} in {path}")
    row = spec.row_axis
    components = tuple(_extent(axis) for axis in spec.axes[int(row is not None) :])
    dimensions = components
    if row is not None:
        if row != 0:
            raise ValueError(f"Source column {key!r} must start with its row axis")
        if spec.axes[0] == "atom":
            width = data["atype"].shape[1]
        else:
            width = values[0].size // prod(components)
            if width == 0:
                raise ValueError(f"Expected positive point count for {key} in {path}")
        dimensions = (width, *components)
    count = len(rows)
    shape = values.shape[1:]
    shapes = (shape,)
    if source.format == "lmdb" and len(shape) > 1 and shape[0] == 1:
        shapes += (shape[1:],)
    if dimensions in shapes or (prod(dimensions),) in shapes:
        return rows, values.reshape(count, *dimensions), None
    if selected is not None and row == 0 and spec.axes[0] == "atom":
        present = np.isin(data["atype"], selected) & (data["atype"] != -1)
        sizes = present.sum(axis=1)
        compact = (sizes[0], *components)
        if np.all(sizes == sizes[0]) and (
            compact in shapes or (prod(compact),) in shapes
        ):
            expanded = np.zeros((count, *dimensions), dtype=values.dtype)
            expanded[present] = values.reshape(-1, *components)
            return rows, expanded, present
    raise ValueError(
        f"Invalid {key} in {path}, frame {selection.frame_indices[rows[0]]}: "
        f"expected shape {dimensions} or flattened, got {shape}"
    )


def _collect(
    blocks: list[Block],
    count: int,
    dtype: np.dtype,
    *,
    offsets: np.ndarray | None = None,
    width: int | None = None,
    fill: int = 0,
) -> ObservedValues:
    """Place each block once, carrying missing frames and rows independently."""
    rows, first, mask = blocks[0]
    # Each source groups increasing request positions. A complete block
    # therefore already has the caller's exact order, even for repeated keys.
    if len(blocks) == 1 and len(rows) == count:
        values = first.astype(dtype, copy=False)
        if offsets is not None:
            values = values.reshape(-1, *first.shape[2:])
            mask = None if mask is None else mask.reshape(-1)
        return ObservedValues(values, row_present=mask)
    shape = (count, *first.shape[1:])
    if offsets is not None:
        shape = (offsets[-1], *first.shape[2:])
    elif width is not None:
        shape = (count, width, *first.shape[2:])
    values = np.full(shape, fill, dtype=dtype)
    partial = any(
        mask is not None or (width is not None and block.shape[1] != width)
        for _, block, mask in blocks
    )
    row_present = None
    if partial:
        row_present = np.zeros(shape[: 1 if offsets is not None else 2], dtype=bool)
    provided = np.zeros(count, dtype=bool)
    for rows, block, mask in blocks:
        provided[rows] = True
        index = rows
        if offsets is not None:
            index = offsets[rows, None] + np.arange(block.shape[1], dtype=np.int64)
        elif width is not None:
            index = (rows, slice(0, block.shape[1]))
        values[index] = block
        if row_present is not None:
            row_present[index] = True if mask is None else mask
    flags = None if partial or provided.all() else provided
    return ObservedValues(values, frame_present=flags, row_present=row_present)


def _hessians(
    groups: list[Group], selection: FrameSelection, precision: str
) -> ObservedValues:
    blocks = [None] * len(selection)
    for rows, data, source in groups:
        path = source.path
        if "hessian" not in data:
            continue
        values = data["hessian"]
        dtype = np.result_type(values.dtype, precision)
        for row, matrix, types in zip(rows, values, data["atype"], strict=True):
            frame_index = selection.frame_indices[row]
            present = types != -1
            widths = (len(types),)
            shape = matrix.shape
            if source.format == "lmdb":
                widths += (int(present.sum()),)
                if len(shape) in (2, 3, 5) and shape[0] == 1:
                    shape = shape[1:]
            if not any(
                shape in (((3 * n) ** 2,), (3 * n, 3 * n), (n, 3, n, 3)) for n in widths
            ):
                raise ValueError(
                    f"Expected hessian with two atom and xyz axes in {path}, "
                    f"got {matrix.shape} in frame {frame_index}"
                )
            blocks[row] = compact_hessian(
                matrix, present, frame_index, str(path)
            ).astype(dtype, copy=False)
    return ObservedValues(tuple(blocks))


def assemble(
    selection: FrameSelection,
    groups: list[Group],
    type_map: tuple[str, ...] | None,
    frames: FrameRequirements | None,
    columns: Mapping[str, QuantitySpec],
    specs: Mapping[str, QuantitySpec],
    selected_types: Mapping[str, Sequence[int]],
) -> SampleBatch:
    """Assemble selected source rows without reordering their atom or point axes."""
    count = len(selection)
    packed = frames is not None and frames.layout == "packed"
    eligible = True
    sizes = np.empty(count, dtype=np.int64) if "atype" in groups[0][1] else None
    for rows, data, source in groups:
        path = source.path
        if sizes is not None:
            if data["atype"].ndim != 2:
                raise ValueError(
                    f"Expected one vector of atom types per frame in {path}"
                )
            sizes[rows] = data["atype"].shape[1]
        if "frame_mask" in data:
            mask = data["frame_mask"]
            if mask.size != len(rows) or np.any((mask != 0) & (mask != 1)):
                raise ValueError(
                    f"Expected a frame_mask of zero or one per frame in {path}"
                )
            if eligible is True:
                eligible = np.ones(count, dtype=bool)
            eligible[rows] = mask.reshape(len(rows))
    slot_offsets = np.cumsum(np.r_[0, sizes]) if sizes is not None and packed else None
    slot_width = int(sizes.max()) if sizes is not None and not packed else None
    # The physical grid determines the point domain even if density labels
    # are absent in some sets. Other point quantities must align with it.
    point_offsets = None
    point_width = None
    point_keys = [key for key, spec in specs.items() if "point" in spec.axes]
    if point_keys:
        points = np.zeros(count, dtype=np.int64)
        for key in point_keys:
            components = prod(_extent(axis) for axis in specs[key].axes[1:])
            for rows, data, source in groups:
                if key not in data:
                    continue
                shape = data[key].shape[1:]
                if source.format == "lmdb" and len(shape) > 1 and shape[0] == 1:
                    shape = shape[1:]
                width = frame_point_count(shape, components, f"{key} in {source.path}")
                if np.any((points[rows] != 0) & (points[rows] != width)):
                    raise ValueError(
                        f"Inconsistent point extents for {key} in {source.path}"
                    )
                points[rows] = width
        if packed:
            point_offsets = np.cumsum(np.r_[0, points])
        elif np.any((points != 0) & (points != points.max())):
            raise ValueError("Variable point counts require packed frames")
        else:
            point_width = int(points.max())

    def read(key: str, spec: QuantitySpec) -> ObservedValues | None:
        name = {"coord": "positions", "box": "cell"}.get(key, key)
        precision = frames.precision.get(name, "float64") if frames else "float64"
        if key == "hessian" and spec.axes == _CARTESIAN_MATRIX:
            if any(key in data for _, data, _ in groups):
                return _hessians(groups, selection, precision)
            return None
        blocks = [
            _decode(key, spec, group, selection, selected_types.get(key))
            for group in groups
            if key in group[1]
        ]
        if not blocks:
            return None
        if spec.value_kind == "real":
            if key == "energy" and spec.axes == ():
                precision = "float64"
            dtype = np.result_type(precision, *(block.dtype for _, block, _ in blocks))
        else:
            dtype = np.int64 if spec.value_kind == "index" else np.bool_
        if spec.row_axis is None:
            return _collect(blocks, count, dtype)
        if spec.axes[0] == "atom":
            return _collect(
                blocks,
                count,
                dtype,
                offsets=slot_offsets,
                width=slot_width,
                fill=-1 if key == "atype" else 0,
            )
        return _collect(blocks, count, dtype, offsets=point_offsets, width=point_width)

    observed = {
        name: read("atype" if name == "atom_types" else name, spec)
        for name, spec in specs.items()
    }
    configurations = None
    if frames is not None:
        types = observed.get("atom_types") or read("atype", _TYPES)
        positions = read("coord", _POSITIONS)
        cells = read("box", _CELL)
        if cells is not None and cells.frame_present is not None:
            raise ValueError("Cannot mix periodic and isolated frames in one batch")
        try:
            configurations = AtomicFrames(
                positions.values,
                types.values,
                type_map,
                cells is not None,
                None if cells is None else cells.values,
                {key: observed[key] for key in frames.conditions},
                slot_offsets,
                point_offsets,
            )
        except InvalidFrameError as error:
            source = next(source for rows, _, source in groups if error.frame in rows)
            frame = selection.frame_indices[error.frame]
            raise ValueError(f"{source.path}, frame {frame}: {error}") from error
    return SampleBatch(
        selection,
        configurations,
        {key: observed[key] for key in columns},
        eligible,
        sizes
        if sizes is not None
        and (
            frames is None
            or (not packed and len(groups) > 1 and np.any(sizes != sizes[0]))
        )
        else None,
    )
