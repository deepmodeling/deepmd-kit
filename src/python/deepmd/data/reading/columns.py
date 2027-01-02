# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind source columns to physical axes and place rows in request order."""

from collections.abc import (
    Collection,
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

from deepmd.atomistic.frames import (
    AtomicFrames,
    FrameRequirements,
    InvalidFrameError,
)
from deepmd.atomistic.quantities import (
    ObservedValues,
    QuantitySpec,
    component_size,
)
from deepmd.data.reading.batch import (
    FrameSelection,
    SampleBatch,
)
from deepmd.tensors.dtypes import (
    is_real_dtype,
)

if TYPE_CHECKING:
    from deepmd.data.lmdb import (
        LmdbSource,
    )
    from deepmd.data.npy.source import (
        NpySource,
    )
    from deepmd.data.reading.fields import (
        DataRequirementItem,
    )

type Group = tuple[np.ndarray, dict[str, np.ndarray], NpySource | LmdbSource]
type Block = tuple[np.ndarray, np.ndarray, np.ndarray | None]

_TYPES = QuantitySpec(("atom",), "1", "index")
_POSITIONS = QuantitySpec(("atom", "xyz"), "Å")
_CELL = QuantitySpec(("xyz", "xyz"), "Å")
_CARTESIAN_MATRIX = ("atom", "xyz", "atom", "xyz")


def canonical_data_key(key: str, *, atomic: bool = True) -> str:
    """Resolve atomic label aliases while preserving literal frame field names."""
    if not atomic:
        return key
    if key.startswith("atomic_"):
        return "atom_" + key.removeprefix("atomic_")
    if key.startswith("find_atomic_"):
        return "find_atom_" + key.removeprefix("find_atomic_")
    return key


def _column_candidates(
    key: str, atomic: bool, declared: Collection[str]
) -> tuple[str, ...]:
    """Keep a literal column distinct from another field's atomic alias."""
    if atomic and key.startswith(("atom_", "atomic_")):
        prefix, suffix = key.split("_", 1)
        alias = ("atomic_" if prefix == "atom" else "atom_") + suffix
        if alias not in declared:
            return "atom_" + suffix, "atomic_" + suffix
    return (key,)


def source_columns(
    requirements: Mapping[str, "DataRequirementItem"],
) -> dict[str, tuple[str, ...]]:
    """List source names for each stored field in order of preference.

    A literal frame label takes precedence over an atomic alias. Derived
    fields consume no source column, even when a frame label has their name.
    """
    names = {
        key: field.source or key
        for key, field in requirements.items()
        if field.source_policy != "derived"
    }
    declared = set(names.values())
    return {
        key: _column_candidates(source, requirements[key].atomic, declared)
        for key, source in names.items()
    }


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
        atomic = row is not None and spec.axes[row] == "atom"
        names[key] = _column_candidates(key, atomic, specs)
    return names


def source_shapes(
    shape: tuple[int, ...], row: int | None, *, lmdb: bool
) -> tuple[tuple[int, ...], ...]:
    """Account for scalar channels and the optional frame axis of an LMDB record."""
    if row is None and not shape:
        return (shape, (1,))
    if lmdb and len(shape) > 1 and shape[0] == 1:
        return (shape, shape[1:])
    return (shape,)


def matches_shape(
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


def expand_atomic_labels(values: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """Scatter compact labels onto the full atom axis in source order.

    Values have shape (..., nselected, ndof). The selection has shape
    (natoms,) for a single frame or fixed types, or (nframes, natoms) for
    mixed types. Excluded and unoccupied sites have zero components.
    """
    shape = (*values.shape[:-2], selected.shape[-1], values.shape[-1])
    expanded = np.zeros(shape, dtype=values.dtype)
    if selected.ndim == 1:
        expanded[..., selected, :] = values
    else:
        expanded[selected] = values.reshape(-1, values.shape[-1])
    return expanded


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
    if spec.value_kind == "real" and not is_real_dtype(values.dtype):
        expected = "real integers" if key == "charge_spin" else "real values"
        raise ValueError(
            f"Expected {expected} for {key} in {path}, "
            f"frame {selection.frame_indices[rows[0]]}, got {values.dtype}"
        )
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
    shapes = source_shapes(shape, row, lmdb=source.format == "lmdb")
    if matches_shape(dimensions, row, shapes):
        block = values.reshape(count, *dimensions)
        if row:
            block = np.moveaxis(block, row + 1, 1)
        return rows, block, None
    if selected is not None and row is not None and spec.axes[row] == "atom":
        present = np.isin(data["atype"], selected) & (data["atype"] != -1)
        sizes = present.sum(axis=1)
        invalid = sizes * prod(components) != values[0].size
        if np.any(invalid):
            index = invalid.argmax()
            raise ValueError(
                f"{key} in {path}, frame {selection.frame_indices[rows[index]]} "
                f"must have shape {dimensions} or {sizes[index]} selected rows "
                f"(ndof {prod(components)}), got {shape}. Compact labels require "
                "the selected elements of the data task."
            )
        compact = (*components[:row], sizes[0], *components[row:])
        if matches_shape(compact, row, shapes):
            block = np.moveaxis(values.reshape(count, *compact), row + 1, 1)
            expanded = expand_atomic_labels(
                block.reshape(count, sizes[0], prod(components)), present
            ).reshape(count, present.shape[1], *components)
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


def compact_hessian(
    hessian: np.ndarray,
    present: np.ndarray,
    frame_index: int,
    dataset: str,
) -> np.ndarray:
    """Read a Cartesian Hessian in real-atom order, removing stored padding."""
    h = np.asarray(hessian)
    d = 3 * int(present.sum())
    if h.size == d * d:
        return h.reshape(d, d)
    width = 3 * len(present)
    if h.size != width * width:
        raise ValueError(
            f"Invalid Hessian in frame {frame_index} of {dataset}: "
            f"expected a {d} by {d} matrix for the real atoms, got {h.shape}"
        )
    keep = np.repeat(present, 3)
    return h.reshape(width, width)[np.ix_(keep, keep)]


def padded_hessian(
    hessian: np.ndarray,
    present: np.ndarray,
    width: int,
    frame_index: int,
    dataset: str,
) -> np.ndarray:
    """Embed a frame's real Hessian into both Cartesian axes of its batch."""
    matrix = compact_hessian(hessian, present, frame_index, dataset)
    if matrix.shape[0] == 3 * width:
        return matrix
    padded = np.zeros((3 * width, 3 * width), dtype=matrix.dtype)
    indices = np.flatnonzero(np.repeat(present, 3))
    padded[np.ix_(indices, indices)] = matrix
    return padded


def cartesian_matrices(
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


def _hessians(
    groups: list[Group], selection: FrameSelection, precision: str
) -> ObservedValues:
    blocks = [None] * len(selection)
    for rows, data, source in groups:
        path = source.path
        if "hessian" not in data:
            continue
        values = data["hessian"]
        if not is_real_dtype(values.dtype):
            raise ValueError(
                f"Expected real hessian in {path}, frame {selection.frame_indices[rows[0]]}"
            )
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
