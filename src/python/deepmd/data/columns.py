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
from deepmd.numeric import (
    is_real_dtype,
)
from deepmd.quantities import (
    ObservedValues,
    QuantitySpec,
    component_size,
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
        if "real_atom" in spec.axes:
            raise ValueError(
                f"Source column {key!r} cannot use the compact real_atom axis. "
                "Use the atom axis to preserve source slots."
            )
        row = spec.row_axis
        if key == "atom_types":
            if spec.axes != _TYPES.axes or spec.value_kind != _TYPES.value_kind:
                raise ValueError(f"Expected {_TYPES} for atom_types, got {spec}")
            continue
        candidates = (key,)
        if (
            row is not None
            and spec.axes[row] == "atom"
            and key.startswith(("atom_", "atomic_"))
        ):
            name = key.split("_", 1)[1]
            alias = ("atomic_" if key.startswith("atom_") else "atom_") + name
            if alias not in specs:
                candidates += (alias,)
        names[key] = candidates
    return names


def _matches_shape(
    dimensions: tuple[int, ...], row: int | None, shapes: tuple[tuple[int, ...], ...]
) -> bool:
    """Accept structured values, a flat frame or contiguous component channels."""
    if dimensions in shapes or (prod(dimensions),) in shapes:
        return True
    # A row can have one explicit scalar channel or a flattened tensor.
    # Components on opposite sides of a row axis cannot be merged in place.
    if row == 0:
        return (dimensions[0], prod(dimensions[1:])) in shapes
    if row == len(dimensions) - 1:
        return (prod(dimensions[:-1]), dimensions[-1]) in shapes
    return False


def _decode(
    key: str,
    spec: QuantitySpec,
    group: Group,
    selection: FrameSelection,
    selected: Sequence[int] | None,
) -> Block:
    """Validate source axes and place row axes next to the frame axis for assembly."""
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
    components = tuple(
        component_size(axis) for i, axis in enumerate(spec.axes) if i != row
    )
    dimensions = components
    if row is not None:
        if spec.axes[row] == "atom":
            width = data["atype"].shape[1]
        else:
            width, remainder = divmod(values[0].size, prod(components))
            if remainder:
                raise ValueError(
                    f"{key} in {path}, frame {selection.frame_indices[rows[0]]} "
                    f"has {values[0].size} values for ndof {prod(components)}"
                )
            if width == 0:
                raise ValueError(
                    f"Expected at least one point for {key} in {path}, "
                    f"frame {selection.frame_indices[rows[0]]}"
                )
        dimensions = (*components[:row], width, *components[row:])
    count = len(rows)
    shape = values.shape[1:]
    shapes = (shape,)
    if row is None and shape == ():
        # A scalar frame value can represent a single-channel observable.
        shapes += ((1,),)
    if source.format == "lmdb" and len(shape) > 1 and shape[0] == 1:
        shapes += (shape[1:],)
    if _matches_shape(dimensions, row, shapes):
        block = values.reshape(count, *dimensions)
        if row:
            block = np.moveaxis(block, row + 1, 1)
        return rows, block, None
    if selected is not None and row is not None and spec.axes[row] == "atom":
        present = np.isin(data["atype"], selected) & (data["atype"] != -1)
        sizes = present.sum(axis=1)
        compact = (*components[:row], sizes[0], *components[row:])
        if np.all(sizes == sizes[0]) and _matches_shape(compact, row, shapes):
            expanded = np.zeros(
                (count, present.shape[1], *components), dtype=values.dtype
            )
            block = np.moveaxis(values.reshape(count, *compact), row + 1, 1)
            expanded[present] = block.reshape(-1, *components)
            return rows, expanded, present
    raise ValueError(
        f"{key} in {path}, frame {selection.frame_indices[rows[0]]} must have shape "
        f"{dimensions} or flattened (ndof {prod(components)}), got {shape}"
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
    # All supplied point conditions and references share one domain per frame.
    point_offsets = None
    point_width = None
    point_blocks: dict[str, list[Block]] = {
        key: [] for key, spec in specs.items() if "point" in spec.axes
    }
    if point_blocks:
        points = np.zeros(count, dtype=np.int64)
        for group in groups:
            rows, data, source = group
            extents = {}
            for key, blocks in point_blocks.items():
                if key not in data:
                    continue
                block = _decode(key, specs[key], group, selection, None)
                blocks.append(block)
                extents[key] = block[1].shape[1]
            if len(set(extents.values())) > 1:
                raise ValueError(
                    f"Inconsistent point extents in {source.path}, "
                    f"frame {selection.frame_indices[rows[0]]}: {extents}"
                )
            points[rows] = next(iter(extents.values()), 0)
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
        blocks = point_blocks.get(key)
        if blocks is None:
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
        row = spec.row_axis
        if row is None:
            return _collect(blocks, count, dtype)
        atomic = spec.axes[row] == "atom"
        result = _collect(
            blocks,
            count,
            dtype,
            offsets=slot_offsets if atomic else point_offsets,
            width=slot_width if atomic else point_width,
            fill=-1 if key == "atype" else 0,
        )
        if not row:
            return result
        start = 0 if packed else 1
        return ObservedValues(
            np.moveaxis(result.values, start, start + row),
            result.frame_present,
            result.row_present,
        )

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
