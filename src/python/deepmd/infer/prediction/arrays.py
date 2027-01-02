# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bind whole-frame input axes and restore the corresponding NumPy results."""

from __future__ import (
    annotations,
)

from dataclasses import (
    replace,
)
from functools import (
    cached_property,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.atomistic.frames import (
    AtomicFrames,
    condition_shape,
    remap_atom_types,
)
from deepmd.atomistic.quantities import (
    ModelOutputs,
)
from deepmd.tensors.transfer import (
    host_tensor,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Mapping,
        Sequence,
    )

    import torch

    from deepmd.atomistic.frames import (
        FrameRequirements,
    )
    from deepmd.atomistic.quantities import (
        ObservedValues,
        QuantitySpec,
    )


def _condition(
    frames: AtomicFrames,
    name: str,
    spec: QuantitySpec,
    observed: ObservedValues,
    default_value: Callable[[str], Sequence[float] | None],
) -> np.ndarray:
    """Expand shared values on their declared axis before selecting frames."""
    values = observed.values
    kinds = "biuf" if spec.value_kind == "flag" else "iuf"
    if values.dtype.kind not in kinds:
        raise ValueError(f"Expected numeric {name}, got {values.dtype}")
    mask = observed.frame_present
    shape = condition_shape(frames, name, spec)
    values = np.broadcast_to(values, shape)
    packed = len(shape) == len(spec.axes)
    offsets = frames.slot_offsets if "atom" in spec.axes else frames.point_offsets
    if mask is not None and packed:
        mask = np.repeat(mask, np.diff(offsets))
    mask_shape = (frames.nframes,) + (1,) * len(spec.axes)
    if spec.row_axis is not None:
        # A row mask is ordered by frame and row, independent of the
        # position of the row axis in the condition's value tensor.
        row = spec.row_axis + int(not packed)
        row_shape = tuple(
            n if axis == row or (axis == 0 and not packed) else 1
            for axis, n in enumerate(shape)
        )
        if packed or observed.row_present is not None:
            mask_shape = row_shape
        if observed.row_present is not None:
            mask = observed.row_present
            if "atom" in spec.axes:
                mask = mask | (frames.atom_types < 0)
    if mask is not None and not mask.all():
        default = default_value(name)
        if default is None:
            raise ValueError(
                f"Missing {name} for some input rows and no default is defined"
            )
        present = mask.reshape(mask_shape)
        values = np.where(present, values, default)
    if "atom" in spec.axes:
        slots = (shape[row],) if packed else (frames.nframes, shape[row])
        valid = np.broadcast_to(frames.atom_types >= 0, slots)
        values = np.where(valid.reshape(row_shape), values, 0)
    if name == "charge_spin":
        from deepmd.atomistic.charge_state import (
            validate_charge_states,
        )

        return validate_charge_states(values, nframes=frames.nframes)
    if not np.isfinite(values).all():
        raise ValueError(f"Expected finite values for {name}")
    return values


def bind_frames(
    frames: AtomicFrames,
    type_map: tuple[str, ...],
    requirements: FrameRequirements,
    default_value: Callable[[str], Sequence[float] | None],
) -> AtomicFrames:
    """Resolve elements and conditions before splitting a host batch."""
    if not isinstance(frames.positions, np.ndarray):
        raise TypeError("Use session.prepare for device tensors")
    if not frames.conditions and frames.type_map == type_map:
        return frames
    types = remap_atom_types(
        frames.atom_types, frames.type_map, type_map, slot_offsets=frames.slot_offsets
    )
    points = frames.check_condition_rows(requirements.conditions)
    conditions = {
        name: _condition(frames, name, spec, observed, default_value)
        for name, spec in requirements.conditions.items()
        if (observed := frames.conditions.get(name)) is not None
    }
    return replace(
        frames,
        atom_types=types,
        type_map=type_map,
        conditions=conditions,
        point_offsets=frames.point_offsets if points is not None else None,
    )


def groups(frames: AtomicFrames) -> Iterator[tuple[int, int, bool]]:
    """Yield consecutive intervals with a common boundary and rectangular shape."""
    if (
        isinstance(frames.pbc, bool)
        and frames.slot_offsets is None
        and frames.point_offsets is None
    ):
        yield frames.nframes, frames.positions.shape[-2], frames.pbc
        return
    pbc = np.broadcast_to(frames.pbc, (frames.nframes, 3))
    if np.any(pbc != pbc[:, :1]):
        raise ValueError("Partial periodicity is unavailable for this computation")
    split = pbc[1:, 0] != pbc[:-1, 0]
    slots = None
    if frames.slot_offsets is not None:
        slots = np.diff(frames.slot_offsets)
        split |= slots[1:] != slots[:-1]
    if frames.point_offsets is not None:
        points = np.diff(frames.point_offsets)
        split |= points[1:] != points[:-1]
    for end in (*list(np.flatnonzero(split) + 1), frames.nframes):
        width = frames.positions.shape[-2] if slots is None else int(slots[end - 1])
        yield end, width, bool(pbc[end - 1, 0])


def device_frames(
    frames: AtomicFrames,
    device: torch.device,
    dtypes: tuple[torch.dtype, torch.dtype | None],
    specs: Mapping[str, QuantitySpec],
) -> AtomicFrames:
    """Transfer one rectangular group while preserving shared types and cells."""
    nf = frames.nframes
    precision, cell_dtype = dtypes

    def tensor(values: np.ndarray) -> torch.Tensor:
        return host_tensor(values, device=device, dtype=precision)

    positions = tensor(frames.positions)
    types = host_tensor(frames.atom_types, device=device)
    if frames.slot_offsets is not None:
        positions = positions.reshape(nf, -1, 3)
        types = types.reshape(positions.shape[:-1])
    conditions = {}
    for name, observed in frames.conditions.items():
        values = tensor(observed.values)
        spec = specs[name]
        row = spec.row_axis
        if row is not None:
            offsets = (
                frames.point_offsets
                if spec.axes[row] == "point"
                else frames.slot_offsets
            )
            if offsets is not None:
                # Restore the leading frame dimension independently of the
                # component axes before the packed atom or point axis.
                values = values.unflatten(row, (nf, -1)).movedim(row, 0)
        conditions[name] = values
    return AtomicFrames(
        positions=positions,
        atom_types=types,
        type_map=frames.type_map,
        pbc=cell_dtype is not None,
        cell=(
            host_tensor(frames.cell, device=device, dtype=cell_dtype)
            if cell_dtype is not None
            else None
        ),
        conditions=conditions,
    )


def _snapshot_offsets(offsets: np.ndarray | None) -> np.ndarray | None:
    if offsets is None:
        return None
    snapshot = offsets.copy()
    snapshot.setflags(write=False)
    return snapshot


class HostResults:
    """Write completed frame intervals directly into independently owned arrays."""

    def __init__(self, frames: AtomicFrames) -> None:
        self.frames = frames
        self.values: dict[str, np.ndarray] = {}
        self.blocks: dict[str, list[np.ndarray]] = {}
        self.validity: dict[str, np.ndarray] = {}
        self.contributions: dict[str, np.ndarray] = {}
        self.specs: Mapping[str, QuantitySpec]

    @cached_property
    def _variable_atoms(self) -> bool:
        frames = self.frames
        mask = frames.atom_types >= 0
        if frames.slot_offsets is not None:
            counts = np.diff(np.r_[0, mask.cumsum()][frames.slot_offsets])
        elif mask.ndim == 2:
            counts = mask.sum(axis=1)
        else:
            return False
        return bool(np.any(counts != counts[0]))

    def _write(
        self,
        target: dict[str, np.ndarray],
        name: str,
        tensor: torch.Tensor,
        rows: slice,
        offsets: np.ndarray | None,
        axis: int,
    ) -> None:
        values = tensor.numpy(force=True)
        capacity = self.frames.nframes
        if offsets is not None:
            # A tensor response can have component axes before its row axis.
            values = np.moveaxis(values, 0, axis)
            values = values.reshape(*values.shape[:axis], -1, *values.shape[axis + 2 :])
            rows = slice(offsets[rows.start], offsets[rows.stop])
            capacity = int(offsets[-1])
        if rows.start == 0 and rows.stop == capacity:
            # Host outputs may alias inputs or borrowed parameters. A device
            # transfer already creates an independent host allocation.
            target[name] = values.copy() if tensor.device.type == "cpu" else values
            return
        if name not in target:
            shape = list(values.shape)
            shape[axis] = capacity
            # A missing mask in any other batch denotes full validity there.
            allocate = np.ones if target is self.validity else np.empty
            target[name] = allocate(shape, dtype=values.dtype)
        elif not np.can_cast(values.dtype, target[name].dtype):
            # Different boundaries may deliver the same quantity at different
            # precisions. Preserve all completed rows when widening the result.
            previous = target[name]
            dtype = np.result_type(previous.dtype, values.dtype)
            target[name] = np.empty(previous.shape, dtype=dtype)
            prefix = (slice(None),) * axis + (slice(rows.start),)
            target[name][prefix] = previous[prefix]
        target[name][(slice(None),) * axis + (rows,)] = values

    def put(self, rows: slice, batch: ModelOutputs) -> None:
        self.specs = batch.specs
        for name, value in batch.items():
            spec = self.specs[name]
            row = spec.row_axis
            offsets = None
            if row is not None:
                offsets = (
                    self.frames.point_offsets
                    if spec.axes[row] == "point"
                    else self.frames.slot_offsets
                )
            mask = batch.validity_mask(name)
            if mask is not None:
                self._write(self.validity, name, mask, rows, offsets, 0)
            contributors = batch.contributions(name)
            if contributors is not None:
                self._write(
                    self.contributions,
                    name,
                    contributors,
                    rows,
                    self.frames.slot_offsets,
                    0,
                )
            if spec.axes.count("atom") == 2 and self._variable_atoms:
                blocks = self.blocks.setdefault(name, [])
                blocks.extend(block.numpy(force=True).copy() for block in value)
            else:
                axis = row if offsets is not None else 0
                self._write(self.values, name, value, rows, offsets, axis)

    def result(self) -> ModelOutputs:
        values = self.values
        if self.blocks:
            values = {
                name: tuple(self.blocks[name])
                if name in self.blocks
                else self.values[name]
                for name in self.specs
            }
        return ModelOutputs(
            values,
            self.specs,
            self.validity,
            contributions=self.contributions,
            slot_offsets=_snapshot_offsets(self.frames.slot_offsets),
            point_offsets=_snapshot_offsets(self.frames.point_offsets),
        )
