# SPDX-License-Identifier: LGPL-3.0-or-later
"""Atomic configurations and the physical inputs required for evaluation."""

from collections.abc import (
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    Literal,
)

import numpy as np

from deepmd.quantities import (
    Array,
    ObservedValues,
    QuantitySpec,
    as_array,
)


@dataclass(frozen=True, slots=True)
class FrameRequirements:
    """Columns to read, including conditions used only for consistency checks.

    Layout controls whether unequal slot counts are padded or concatenated.
    Precision specifies the minimum floating-point dtype by column name.
    """

    conditions: Mapping[str, QuantitySpec] = field(default_factory=dict)
    layout: Literal["padded", "packed"] = "padded"
    precision: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.layout not in ("padded", "packed"):
            raise ValueError(f"Expected padded or packed frames, got {self.layout!r}")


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


def _type_error(invalid: np.ndarray, message: str) -> InvalidFrameError:
    first = int(np.flatnonzero(invalid)[0])
    return InvalidFrameError(first // invalid.shape[-1], message)


def remap_atom_types(
    atom_types: np.ndarray,
    source: tuple[str, ...] | None,
    target: tuple[str, ...] | None,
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
            raise _type_error(invalid, "Atom types must be integer indices")
    limit = len(names) if names is not None else 2**63
    invalid = (atom_types < -1) | (atom_types >= limit)
    if invalid.any():
        raise _type_error(
            invalid,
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
    if np.any(mapped == -2):
        missing = [source[i] for i in np.unique(indices[mapped == -2])]
        raise _type_error(mapped == -2, f"Model type map does not include {missing}")
    return mapped


def _check_offsets(offsets: Array, name: str, total: int, count: int) -> None:
    if count < 1:
        raise ValueError(f"{name} must describe at least one frame")
    if offsets.shape != (count + 1,):
        raise ValueError(f"{name} must have {count + 1} entries, got {offsets.shape}")
    message = f"{name} must be nondecreasing integers from 0 to {total}"
    if isinstance(offsets, np.ndarray):
        if (
            offsets.dtype.kind not in "iu"
            or offsets[0] != 0
            or offsets[-1] != total
            or np.any(offsets[1:] < offsets[:-1])
        ):
            raise ValueError(message)
        return
    import torch

    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError(message)
    if offsets.device.type == "cpu":
        valid = (
            (offsets[0] == 0)
            & (offsets[-1] == total)
            & (offsets[1:] >= offsets[:-1]).all()
        )
        torch._check_tensor_all_with(ValueError, valid, lambda: message)


@dataclass(frozen=True, slots=True)
class AtomicFrames:
    """Atomic configurations in input order, with no reference labels.

    Positions in Å have shape (S, 3), (F, S, 3), or (sum(S), 3) with
    slot offsets. A type index of -1 denotes a vacant slot. A shared
    cell has shape (3, 3) with lattice vectors in rows. A three-component
    periodicity flag applies to the three lattice directions in every frame.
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
                object.__setattr__(self, name, as_array(value))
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
            _check_offsets(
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
        if not isinstance(types, np.ndarray) and str(types.dtype) not in (
            "torch.int32",
            "torch.int64",
        ):
            raise TypeError(f"Expected integer atom types, got {types.dtype}")
        if isinstance(types, np.ndarray):
            if types.dtype.kind in "UO":
                names, inverse = np.unique(types, return_inverse=True)
                source = tuple(names.tolist())
                types = remap_atom_types(
                    inverse.reshape(types.shape), source, self.type_map
                )
                if self.type_map is None:
                    object.__setattr__(self, "type_map", source)
            elif types.ndim == 2 and types.strides[0] == 0:
                checked = remap_atom_types(types[0], self.type_map, None)
                if checked.dtype != types.dtype:
                    types = np.broadcast_to(checked, types.shape)
            else:
                types = remap_atom_types(types, self.type_map, None)
            object.__setattr__(self, "atom_types", types)
            if isinstance(self.positions, np.ndarray):
                finite = np.isfinite(self.positions)
                if not finite.all():
                    invalid = np.flatnonzero(~finite.all(axis=-1) & (types != -1))
                    if invalid.size:
                        frame = (
                            invalid[0] // shape[-1]
                            if self.slot_offsets is None
                            else np.searchsorted(
                                self.slot_offsets, invalid[0], side="right"
                            )
                            - 1
                        )
                        raise InvalidFrameError(
                            int(frame), "Real atoms must have finite positions"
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
            valid = np.isfinite(cell).all(axis=(-2, -1))
            if valid.all():
                valid = np.linalg.det(cell.astype(np.float64, copy=False)) != 0
            if not valid.all():
                frame = int(np.flatnonzero(~valid)[0])
                if selected is not None:
                    frame = int(selected[frame])
                raise InvalidFrameError(
                    frame, "Periodic frames require finite, invertible cells"
                )

    def _bind_conditions(self) -> None:
        conditions = {}
        for name, value in (self.conditions or {}).items():
            if value is not None and not isinstance(value, ObservedValues):
                value = ObservedValues(as_array(value))
            if value is not None:
                if value.frame_present is not None and value.frame_present.shape != (
                    self.nframes,
                ):
                    raise ValueError(f"{name} needs one presence flag per frame")
                if value.row_present is not None:
                    self._check_row_mask(name, value)
            conditions[name] = value
        if self.point_offsets is not None:
            grid = conditions.get("grid")
            if grid is None or grid.values.ndim != 2 or grid.values.shape[-1] != 3:
                raise ValueError(
                    "point_offsets require a packed grid with shape (points, 3)"
                )
            _check_offsets(
                self.point_offsets, "point_offsets", len(grid.values), self.nframes
            )
        object.__setattr__(self, "conditions", conditions)

    def _check_row_mask(self, name: str, value: ObservedValues) -> None:
        if name in ("fparam", "charge_spin"):
            raise ValueError(f"{name} is a frame condition and cannot use row_present")
        if name not in ("grid", "aparam", "spin"):
            return
        rows = value.values if name == "grid" else self.positions
        offsets = self.point_offsets if name == "grid" else self.slot_offsets
        width = rows.shape[-2]
        shape = (width,) if offsets is not None else (self.nframes, width)
        if value.row_present.shape != shape and not (
            self.nframes == 1 and value.row_present.shape == (width,)
        ):
            raise ValueError(
                f"Expected {name} row_present with shape {shape}, got {value.row_present.shape}"
            )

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
        slots, slot_offsets = _segments(self.slot_offsets, indices)
        points, point_offsets = _segments(self.point_offsets, indices)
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
        for key, value in self.conditions.items():
            if value is None:
                selected[key] = None
                continue
            spec = conditions.get(key) if conditions is not None else None
            if spec is None:
                if key not in ("aparam", "spin", "grid", "charge_spin", "fparam"):
                    raise ValueError(
                        f"Selecting frames requires the axes of condition {key!r}"
                    )
                domain = {"grid": "point", "aparam": "atom", "spin": "atom"}.get(key)
                rank = 2 if domain is not None else 1
            else:
                domain = spec.axes[spec.row_axis] if spec.row_axis is not None else None
                rank = len(spec.axes)
            packed_rows = {"point": points, "atom": slots}.get(domain)
            values = value.values
            mask = value.row_present
            frame_mask = value.frame_present
            if packed_rows is not None:
                if values.ndim == rank:
                    values = values[packed_rows]
                if mask is not None:
                    mask = mask[packed_rows]
            else:
                if values.ndim == rank + 1:
                    values = values[indices]
                if mask is not None:
                    if mask.ndim == 1:
                        mask = mask[None]
                    mask = mask[indices]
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


def _segments(
    offsets: Array | None, indices: slice | np.ndarray
) -> tuple[slice | Array | None, Array | None]:
    """Gather concatenated rows and retain repeated and zero-length segments."""
    if offsets is None:
        return None, None
    if (
        isinstance(offsets, np.ndarray)
        and isinstance(indices, slice)
        and indices.step in (None, 1)
    ):
        first, stop, _ = indices.indices(len(offsets) - 1)
        if first >= stop:
            raise ValueError("Expected at least one frame")
        span = slice(offsets[first], offsets[stop])
        return span, offsets[first : stop + 1] - offsets[first]
    starts = offsets[:-1][indices]
    sizes = offsets[1:][indices] - starts
    if isinstance(offsets, np.ndarray):
        sizes = sizes.astype(np.int64, copy=False)
        starts = starts.astype(np.int64, copy=False)
        boundaries = np.cumsum(np.r_[0, sizes])
        index = np.arange(boundaries[-1], dtype=np.int64) + np.repeat(
            starts - boundaries[:-1], sizes
        )
    else:
        import torch

        boundaries = torch.cat((offsets[:1], sizes.cumsum(0)))
        shifts = torch.repeat_interleave(starts - boundaries[:-1], sizes)
        index = (
            torch.arange(len(shifts), device=offsets.device, dtype=torch.int64) + shifts
        )
    return index, boundaries
