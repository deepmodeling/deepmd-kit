# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic configurations and the physical inputs required for evaluation."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from numbers import (
    Integral,
)
from typing import (
    Literal,
)

import numpy as np

from deepmd.atomistic.cell import (
    valid_cells,
)
from deepmd.atomistic.quantities import (
    Array,
    ObservedValues,
    QuantitySpec,
    as_array,
)
from deepmd.tensors.dtypes import (
    is_real_dtype,
)
from deepmd.tensors.segments import (
    check_offsets,
    segments,
)

# Parameter channel counts are supplied by the model or inferred for slicing.
_CONDITION_AXES = {
    "grid": ("point", "xyz"),
    "aparam": ("atom", "channels"),
    "spin": ("atom", "xyz"),
    "charge_spin": (2,),
    "fparam": ("channels",),
}


@dataclass(frozen=True, slots=True)
class FrameRequirements:
    """Specify the inputs and layout for reading a batch of atomic frames.

    Pass an evaluator's ``frame_requirements`` to ``Dataset.reader`` to read
    positions, atom types, cells and the conditions for that calculation.

    Attributes
    ----------
    conditions : Mapping[str, QuantitySpec]
        Single-frame declarations keyed by condition name, including fixed
        conditions read for consistency checks. Selecting a subset of reference
        columns retains all conditions. A name used in both mappings must have
        the same declaration.
    layout : {"padded", "packed"}
        The default, ``"padded"``, pads atom rows to the maximum slot count
        with type -1 and zero values. Supplied point columns must have equal
        point counts across frames. ``"packed"`` concatenates atom rows and
        point rows independently, even for equal counts. The reader returns
        int64 slot offsets and, for requested point columns, point offsets.
    precision : Mapping[str, str]
        Minimum floating-point dtypes for ``"positions"`` (source ``coord``),
        ``"cell"`` (source ``box``) and declared real conditions or reference
        columns by name. The reader promotes each source dtype with the
        requested dtype, defaulting to ``"float64"``. Scalar energy uses at
        least float64. Index and flag columns use int64 and bool respectively.
    """

    conditions: Mapping[str, QuantitySpec] = field(default_factory=dict)
    layout: Literal["padded", "packed"] = "padded"
    precision: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layout not in ("padded", "packed"):
            raise ValueError(f"Expected padded or packed frames, got {self.layout!r}")
        for name, spec in self.conditions.items():
            _condition_axes(name, spec)
        for name, dtype in self.precision.items():
            if np.dtype(dtype).kind != "f":
                raise ValueError(
                    f"Expected floating-point precision for {name}, got {dtype}"
                )


def _point_width(name: str, spec: QuantitySpec, observed: ObservedValues | None) -> int:
    rank = len(spec.axes)
    if (
        observed is None
        or isinstance(observed.values, tuple)
        or observed.values.ndim not in (rank, rank + 1)
    ):
        raise ValueError(f"Expected {name} with point axes {spec.axes}")
    return observed.values.shape[spec.axes.index("point") - rank]


def condition_shape(
    frames: "AtomicFrames", name: str, spec: QuantitySpec
) -> tuple[int, ...]:
    """Resolve shared conditions to their declared frame, atom and query axes."""
    observed = frames.conditions.get(name)
    sizes = {"xyz": 3, "atom": frames.positions.shape[-2]}
    if "point" in spec.axes:
        sizes["point"] = _point_width(name, spec, observed)
    tail = tuple(
        len(axis) if isinstance(axis, tuple) else sizes.get(axis, axis)
        for axis in spec.axes
    )
    packed = ("atom" in spec.axes and frames.slot_offsets is not None) or (
        "point" in spec.axes and frames.point_offsets is not None
    )
    shape = tail if packed else (frames.nframes, *tail)
    if observed is not None:
        accepted = {shape, tail}
        if name == "aparam":
            accepted.update({(tail[-1],), (1, tail[-1])})
        if not packed and name != "grid":
            accepted.add((1, *tail))
        if tail == (1,):
            accepted.add(())
        if observed.values.shape not in accepted:
            raise ValueError(
                f"Expected {name} with shape {shape} or shared rows, got {observed.values.shape}"
            )
    return shape


def _check_names(names: tuple[str, ...]) -> None:
    if (
        not names
        or len(names) != len(set(names))
        or not all(isinstance(name, str) and name.strip() for name in names)
    ):
        raise ValueError(f"Expected unique nonempty type names, got {names!r}")


class InvalidFrameError(ValueError):
    """A geometry error localized to a physical frame in the submitted batch."""

    def __init__(self, frame: int, message: str) -> None:
        self.frame = frame
        super().__init__(message)


def _slot_error(
    invalid: np.ndarray, offsets: Array | None, message: str
) -> InvalidFrameError:
    first = int(invalid.argmax())
    # A slot at a repeated boundary belongs to the next nonempty frame.
    frame = (
        first // invalid.shape[-1]
        if offsets is None
        else int(np.searchsorted(offsets, first, side="right")) - 1
    )
    return InvalidFrameError(frame, message)


def check_type_index(index: object, ntypes: int) -> int:
    """Validate the model row assigned to a real atom by a simulation client."""
    if (
        isinstance(index, Integral)
        and not isinstance(index, bool)
        and 0 <= index < ntypes
    ):
        return int(index)
    raise ValueError(f"Expected a type index in [0, {ntypes - 1}], got {index!r}.")


def remap_atom_types(
    atom_types: np.ndarray,
    source: tuple[str, ...] | None,
    target: tuple[str, ...] | None,
    *,
    slot_offsets: Array | None = None,
) -> np.ndarray:
    """Translate source indices by element name without moving or filling slots."""
    names = source if source is not None else target
    if names is not None:
        _check_names(names)
    if atom_types.dtype.kind not in "iuf":
        raise InvalidFrameError(
            0, f"Expected integer atom types, got {atom_types.dtype}"
        )
    if atom_types.dtype.kind == "f":
        invalid = atom_types != np.floor(atom_types)
        if invalid.any():
            raise _slot_error(
                invalid, slot_offsets, "Atom types must be integer indices"
            )
    limit = len(names) if names is not None else 2**63
    invalid = (atom_types < -1) | (atom_types >= limit)
    if invalid.any():
        raise _slot_error(
            invalid,
            slot_offsets,
            f"Atom types must be in [-1, {limit}), got {atom_types[invalid][0]}",
        )
    indices = atom_types.astype(np.int64, copy=False)
    if source is None or target is None or source == target:
        return indices
    _check_names(target)
    lookup = {name: i for i, name in enumerate(target)}
    # The last entry maps the vacancy index -1 to itself.
    table = np.array([lookup.get(name, -2) for name in source] + [-1])
    mapped = table[indices]
    invalid = mapped == -2
    if invalid.any():
        missing = [source[i] for i in np.unique(indices[invalid])]
        raise _slot_error(
            invalid, slot_offsets, f"Model type map does not include {missing}"
        )
    return mapped


def _condition_axes(
    name: str, spec: QuantitySpec | None
) -> tuple[int, int | None, str | None]:
    """Resolve single-frame rank, row axis and domain before slicing a condition."""
    expected = _CONDITION_AXES.get(name)
    if spec is None:
        if expected is None:
            raise ValueError(
                f"Selecting frames requires the axes of condition {name!r}"
            )
        spec = QuantitySpec(expected)
    row = spec.row_axis
    domain = spec.axes[row] if row is not None else None
    if domain == "real_atom":
        raise ValueError(f"Condition {name!r} requires atom slots, got real_atom")
    if expected is not None:
        expected_row = QuantitySpec(expected).row_axis
        if (
            len(spec.axes) != len(expected)
            or row != expected_row
            or (row is not None and domain != expected[row])
        ):
            raise ValueError(f"Incompatible axes for {name!r}: {spec.axes}")
    return len(spec.axes), row, domain


@dataclass(frozen=True, slots=True)
class AtomicFrames:
    """Atomic configurations in input order, with no reference labels.

    F is the number of frames, S the number of atom slots per frame and
    P the number of query points per frame. Arrays can be NumPy arrays or
    PyTorch tensors. Host sequences are converted to NumPy arrays. Direct
    tensor evaluation requires inputs on the evaluator's device.

    Attributes
    ----------
    positions : Array
        Cartesian coordinates in Å with shape (S, 3) for one frame, (F, S, 3)
        for equal widths or (sum(S), 3) with ``slot_offsets``. Real atoms
        require finite coordinates. Tensor evaluation uses floating-point
        positions.
    atom_types : Array
        Element indices with shape ``positions.shape[:-1]`` or a shared
        vector with shape (S,) for equal widths. A vacant slot has type -1.
        Host integer indices and integral floats become int64. Element names
        are encoded using ``type_map`` or, if omitted, their sorted unique
        names. Tensor inputs use int32 or int64.
    type_map : tuple[str, ...] or None
        Unique element names in index order. Without a table, integer indices
        must already follow the agreed order.
    pbc : bool or Array
        A scalar applies to every lattice direction in every frame. A boolean
        array with shape (3,) specifies shared directions, even for F = 3.
        Shape (F, 3) specifies directions per frame. Host scalars become
        Python booleans. Entries requiring a single boundary use a Python bool.
    cell : Array or None
        Lattice vectors in rows, in Å, with shape (3, 3) or (F, 3, 3).
        A frame with any periodic direction needs a finite, invertible cell.
    conditions : Mapping[str, ObservedValues | Array | None] or None
        Complete values may be supplied as arrays. Each entry becomes an
        ``ObservedValues`` or remains ``None`` for an absent column. Frame
        parameters (``fparam``) and atom parameters (``aparam``) have shape
        (F, D) and (F, S, D) for their respective channel counts D. Total
        charge in e and multiplicity (``charge_spin``) have shape (F, 2).
        Magnetic moments (``spin``) in μB have shape (F, S, 3). Query
        coordinates (``grid``) in Å have shape (F, P, 3). Shared values omit
        the frame axis. Without point offsets a shared (P, 3) grid is
        stored as a broadcast view with shape (F, P, 3), even if P equals F.
        Packed rows replace the first two axes by sum(S)
        or sum(P). A presence mask covers either F frames or the corresponding
        rows, excluding component axes. Supply task-specific declarations
        to ``take`` when selecting frames.
    slot_offsets : Array or None
        Boundaries of packed atom rows, including vacancies. Offsets are
        nondecreasing integers with shape (F + 1,) from zero to the total
        number of slots. Equal adjacent offsets preserve an empty frame.
    point_offsets : Array or None
        Independent boundaries of packed point rows with the same convention.
        The last offset counts all query points. Point references can define
        these boundaries even when the batch has no ``grid`` condition.
    """

    positions: Array
    atom_types: Array
    type_map: tuple[str, ...] | None = None
    pbc: bool | Array = False
    cell: Array | None = None
    conditions: Mapping[str, ObservedValues | Array | None] | None = None
    slot_offsets: Array | None = None
    point_offsets: Array | None = None

    def __post_init__(self) -> None:
        for name in (
            "positions",
            "atom_types",
            "cell",
            "slot_offsets",
            "point_offsets",
        ):
            value = getattr(self, name)
            if value is not None:
                value = as_array(value)
                if (
                    name in ("positions", "cell")
                    and isinstance(value, np.ndarray)
                    and not is_real_dtype(value.dtype)
                ):
                    raise ValueError(f"Expected real {name}, got {value.dtype}")
                object.__setattr__(self, name, value)
        if self.type_map is not None:
            names = tuple(self.type_map)
            if not isinstance(self.atom_types, np.ndarray):
                _check_names(names)
            object.__setattr__(self, "type_map", names)
        positions = self.positions
        if positions.ndim not in (2, 3) or positions.shape[-1] != 3:
            raise ValueError(
                f"Expected positions ending in (slots, 3), got {positions.shape}"
            )
        if self.slot_offsets is not None:
            if positions.ndim != 2 or self.slot_offsets.ndim != 1:
                raise ValueError(
                    "Packed frames need flat rows and one-dimensional offsets"
                )
            check_offsets(
                self.slot_offsets, "slot_offsets", len(positions), self.nframes
            )
        if self.nframes < 1:
            raise ValueError("Expected at least one frame")
        self._check_types()
        self._check_cell()
        self._bind_conditions()

    def _check_types(self) -> None:
        types = self.atom_types
        shape = self.positions.shape[:-1]
        if types.shape not in (shape, (shape[-1],)):
            raise ValueError(
                f"Atom types with shape {types.shape} do not match slots {shape}"
            )
        if not isinstance(types, np.ndarray):
            if str(types.dtype) not in ("torch.int32", "torch.int64"):
                raise TypeError(f"Expected integer atom types, got {types.dtype}")
            return
        shared = types.ndim == 2 and types.strides[0] == 0
        if shared:
            types = types[0]
        source, target = self.type_map, None
        if types.dtype.kind in "UO":
            names, inverse = np.unique(types, return_inverse=True)
            source, target = tuple(names.tolist()), self.type_map
            types = inverse.reshape(types.shape)
            if target is None:
                object.__setattr__(self, "type_map", source)
        types = remap_atom_types(types, source, target, slot_offsets=self.slot_offsets)
        if shared:
            types = (
                self.atom_types
                if types.dtype == self.atom_types.dtype
                else np.broadcast_to(types, shape)
            )
        object.__setattr__(self, "atom_types", types)
        if isinstance(self.positions, np.ndarray):
            finite = np.isfinite(self.positions)
            if not finite.all():
                invalid = ~finite.all(axis=-1) & (types != -1)
                if invalid.any():
                    raise _slot_error(
                        invalid,
                        self.slot_offsets,
                        "Real atoms must have finite positions",
                    )

    def _check_cell(self) -> None:
        periodic = self.pbc
        if not isinstance(periodic, bool):
            periodic = as_array(periodic)
            if periodic.shape not in ((), (3,), (self.nframes, 3)) or str(
                periodic.dtype
            ) not in ("bool", "torch.bool"):
                raise ValueError(
                    "pbc must be boolean with shape (), (3,) or (frames, 3)"
                )
            if periodic.ndim == 0 and (
                isinstance(periodic, (np.ndarray, np.bool_))
                or periodic.device.type == "cpu"
            ):
                periodic = bool(periodic)
            object.__setattr__(self, "pbc", periodic)
        if self.cell is not None and self.cell.shape not in (
            (3, 3),
            (self.nframes, 3, 3),
        ):
            raise ValueError(
                f"Expected a shared or per-frame cell, got {self.cell.shape}"
            )
        if not isinstance(periodic, (bool, np.ndarray, np.bool_)):
            if self.cell is None and periodic.device.type == "cpu":
                import torch

                torch._check_tensor_all_with(
                    ValueError, ~periodic, lambda: "Periodic frames require a cell"
                )
            return
        active = periodic if isinstance(periodic, bool) else np.any(periodic)
        if not active:
            return
        if self.cell is None:
            raise ValueError("Periodic frames require a cell")
        if isinstance(self.cell, np.ndarray):
            cell = self.cell
            selected = None
            if not isinstance(periodic, bool) and periodic.ndim == 2:
                selected = np.flatnonzero(periodic.any(axis=1))
                if cell.ndim == 3:
                    cell = cell[selected]
            valid = valid_cells(cell)
            if not valid.all():
                frame = int(np.flatnonzero(~valid)[0])
                if selected is not None:
                    frame = int(selected[frame])
                raise InvalidFrameError(
                    frame, "Periodic frames require finite, invertible cells"
                )

    def _bind_conditions(self) -> None:
        conditions = {}
        point_count = None
        for name, value in (self.conditions or {}).items():
            if value is None:
                conditions[name] = None
                continue
            if not isinstance(value, ObservedValues):
                value = ObservedValues(as_array(value))
            if name == "grid":
                grid = value.values
                ranks = (2,) if self.point_offsets is not None else (2, 3)
                if (
                    isinstance(grid, tuple)
                    or grid.ndim not in ranks
                    or grid.shape[-1] != 3
                ):
                    raise ValueError(
                        "Expected grid coordinates with three components per point"
                    )
                if grid.ndim == 3 and grid.shape[0] != self.nframes:
                    raise ValueError(
                        f"Expected grid for {self.nframes} frames, got {grid.shape}"
                    )
                point_count = grid.shape[-2]
                # Without boundaries each point belongs to every frame. Keep
                # a view so graph construction and restoration see the same P.
                if grid.ndim == 2 and self.point_offsets is None:
                    shape = (self.nframes, point_count, 3)
                    grid = (
                        np.broadcast_to(grid, shape)
                        if isinstance(grid, np.ndarray)
                        else grid.expand(shape)
                    )
                    value = ObservedValues(grid, value.frame_present, value.row_present)
            if value.frame_present is not None and value.frame_present.shape != (
                self.nframes,
            ):
                raise ValueError(f"{name} needs one presence flag per frame")
            if value.row_present is not None and name in _CONDITION_AXES:
                _, _, domain = _condition_axes(name, None)
                self._check_row_mask(name, value.row_present, domain, point_count)
            conditions[name] = value
        if self.point_offsets is not None:
            # Reference columns can define the point domain without a query grid.
            check_offsets(
                self.point_offsets, "point_offsets", point_count, self.nframes
            )
        object.__setattr__(self, "conditions", conditions)

    def _check_row_mask(
        self, name: str, mask: Array, domain: str | None, point_count: int | None
    ) -> None:
        if domain is None:
            raise ValueError(f"{name} is a frame condition and cannot use row_present")
        width = point_count if domain == "point" else self.positions.shape[-2]
        offsets = self.point_offsets if domain == "point" else self.slot_offsets
        shape = (width,) if offsets is not None else (self.nframes, width)
        if mask.shape != shape and not (self.nframes == 1 and mask.shape == (width,)):
            raise ValueError(
                f"Expected {name} row_present with shape {shape}, got {mask.shape}"
            )

    def check_condition_rows(
        self, declarations: Mapping[str, QuantitySpec]
    ) -> int | None:
        """Validate declared row masks and return the common point count.

        A packed count covers all selected frames. Dense frames share one
        width. The point columns must agree before choosing any batch split.
        """
        grid = self.conditions.get("grid")
        count = grid.values.shape[-2] if grid is not None else None
        for name, spec in declarations.items():
            observed = self.conditions.get(name)
            if observed is None:
                continue
            if "point" in spec.axes:
                width = _point_width(name, spec, observed)
                if count is not None and width != count:
                    raise ValueError(f"Expected {count} points for {name}, got {width}")
                count = width
            if observed.row_present is not None and name not in _CONDITION_AXES:
                _, _, domain = _condition_axes(name, spec)
                self._check_row_mask(name, observed.row_present, domain, count)
        if self.point_offsets is not None and count is not None and grid is None:
            check_offsets(self.point_offsets, "point_offsets", count, self.nframes)
        return count

    def _selection_axes(
        self, declarations: Mapping[str, QuantitySpec]
    ) -> dict[str, tuple[str | None, int | None]]:
        """Resolve the original layout before gathering any subset of rows."""
        axes = {}
        offsets = {"point": self.point_offsets, "atom": self.slot_offsets}
        self.check_condition_rows(declarations)
        for key, value in self.conditions.items():
            if value is None:
                continue
            values = value.values
            if isinstance(values, tuple):
                raise ValueError(f"Expected an array for condition {key!r}")
            spec = declarations.get(key)
            rank, row, domain = _condition_axes(key, spec)
            packed = offsets.get(domain) is not None
            if spec is None:
                # Without a model, only parameter channel counts are unknown.
                channels = values.shape[-1] if values.ndim else 1
                spec = QuantitySpec(
                    tuple(
                        channels if axis == "channels" else axis
                        for axis in _CONDITION_AXES[key]
                    )
                )
            shape = condition_shape(self, key, spec)
            if packed:
                axes[key] = (domain, row if values.shape == shape else None)
            else:
                framed = values.ndim == rank + 1 and len(values) == self.nframes
                axes[key] = (None, 0 if framed else None)
        return axes

    @property
    def nframes(self) -> int:
        """Return the number of physical frames, including empty segments."""
        if self.slot_offsets is not None:
            return len(self.slot_offsets) - 1
        return self.positions.shape[0] if self.positions.ndim == 3 else 1

    def take(
        self,
        indices: slice | np.ndarray,
        *,
        conditions: Mapping[str, QuantitySpec] | None = None,
    ) -> "AtomicFrames":
        """Select frames without slicing shared values or mixing row domains.

        For task-specific conditions, pass their single-frame declarations.
        Contiguous host slices preserve views of concatenated row storage.
        """
        axes = self._selection_axes(conditions or {})
        slots, slot_offsets = segments(self.slot_offsets, indices)
        points, point_offsets = segments(self.point_offsets, indices)
        positions = self.positions
        types = self.atom_types
        if slots is None:
            positions = (positions if positions.ndim == 3 else positions[None])[indices]
            if types.ndim == 2:
                types = types[indices]
        else:
            positions = positions[slots]
            types = types[slots]
        pbc = self.pbc
        if getattr(pbc, "ndim", 0) == 2:
            pbc = pbc[indices]
        cell = self.cell
        if cell is not None and cell.ndim == 3:
            cell = cell[indices]

        selected = {}
        packed = {"point": points, "atom": slots}
        for key, value in self.conditions.items():
            if value is None:
                selected[key] = None
                continue
            domain, axis = axes[key]
            values = value.values
            mask = value.row_present
            frame_mask = value.frame_present
            rows = packed.get(domain, indices)
            if axis is not None:
                values = values[(slice(None),) * axis + (rows,)]
            if mask is not None:
                if domain is None and mask.ndim == 1:
                    mask = mask[None]
                mask = mask[rows]
            if frame_mask is not None:
                frame_mask = frame_mask[indices]
            selected[key] = ObservedValues(values, frame_mask, mask)
        return AtomicFrames(
            positions,
            types,
            self.type_map,
            pbc,
            cell,
            selected,
            slot_offsets,
            point_offsets,
        )
