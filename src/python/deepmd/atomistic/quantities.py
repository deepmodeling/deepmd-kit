# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical axes, observations and named results of a model evaluation."""

from collections.abc import (
    Iterator,
    Mapping,
)
from dataclasses import (
    dataclass,
)
from types import (
    MappingProxyType,
)
from typing import (
    TYPE_CHECKING,
    Literal,
)

import numpy as np

from deepmd.tensors.segments import (
    check_offsets,
)

if TYPE_CHECKING:
    import torch

    from deepmd.atomistic.frames import (
        AtomicFrames,
    )


type Array = np.ndarray | torch.Tensor
type Axis = str | int | tuple[str, ...]
type Output = Array | tuple[Array, ...]


def component_size(axis: Axis) -> int:
    """Return the extent of a fixed component axis within one physical row."""
    if isinstance(axis, int) and axis > 0:
        return axis
    if isinstance(axis, tuple) and axis:
        return len(axis)
    if axis == "xyz":
        return 3
    raise ValueError(f"Unknown component axis {axis!r}")


@dataclass(frozen=True, slots=True)
class QuantitySpec:
    """Describe one frame. A missing unit denotes an unspecified unit."""

    axes: tuple[Axis, ...]
    unit: str | tuple[str, ...] | None = None
    value_kind: Literal["real", "index", "flag"] = "real"

    @property
    def row_axis(self) -> int | None:
        """Return the slot or point axis for a quantity defined per row.

        A Cartesian Hessian has two coupled atom axes and is valid per frame.
        """
        rows = [
            i
            for i, axis in enumerate(self.axes)
            if axis in ("atom", "point", "real_atom")
        ]
        return rows[0] if len(rows) == 1 else None


ENERGY = QuantitySpec((), "eV")
FORCE = QuantitySpec(("atom", "xyz"), "eV/Å")
VIRIAL = QuantitySpec(("xyz", "xyz"), "eV")
MAGNETIC_FORCE = QuantitySpec(("atom", "xyz"), "eV/μB")
POPULATION = QuantitySpec(("atom", ("alpha", "beta")), "1")
DENSITY = QuantitySpec(("point",))
GRID = QuantitySpec(("point", "xyz"), "Å")


def as_array(value: Array) -> Array:
    """Keep device arrays on their device and accept host sequences."""
    return value if hasattr(value, "shape") else np.asarray(value)


@dataclass(frozen=True, slots=True)
class ObservedValues:
    """Values supplied by a caller or file, independent of model validity.

    A boolean mask covers either frames or rows, never component axes.
    A tuple contains one matrix per frame with None for absent blocks.
    """

    values: Array | tuple[Array | None, ...]
    frame_present: Array | None = None
    row_present: Array | None = None

    def __post_init__(self) -> None:
        if self.frame_present is not None and self.row_present is not None:
            raise ValueError("frame_present and row_present are mutually exclusive")
        if isinstance(self.values, tuple):
            if self.frame_present is not None or self.row_present is not None:
                raise ValueError("Matrix blocks encode missing frames with None")
            return
        object.__setattr__(self, "values", as_array(self.values))
        for name, ranks in (("frame_present", (1,)), ("row_present", (1, 2))):
            mask = getattr(self, name)
            if mask is not None:
                mask = as_array(mask)
                if mask.ndim not in ranks or str(mask.dtype) not in (
                    "bool",
                    "torch.bool",
                ):
                    raise ValueError(
                        f"{name} must be a boolean array with rank in {ranks}, "
                        f"got {mask.dtype} with shape {mask.shape}"
                    )
                object.__setattr__(self, name, mask)


class ModelOutputs(Mapping[str, Output]):
    """Read-only named views of one evaluation, including valid physical rows."""

    def __init__(
        self,
        values: Mapping[str, Output],
        specs: Mapping[str, QuantitySpec],
        validity: Mapping[str, Array] | None = None,
        *,
        frames: "AtomicFrames | None" = None,
        slot_offsets: Array | None = None,
        point_offsets: Array | None = None,
        real_atom_offsets: Array | None = None,
        contributions: Mapping[str, Array] | None = None,
    ) -> None:
        self._values = dict(values)
        self.specs = MappingProxyType({name: specs[name] for name in values})
        self._validity = dict(validity or {})
        if frames is not None:
            if slot_offsets is not None or point_offsets is not None:
                raise ValueError("Supply row offsets either through frames or directly")
            slot_offsets = frames.slot_offsets
            point_offsets = frames.point_offsets
        self.slot_offsets = slot_offsets
        self.point_offsets = point_offsets
        self.real_atom_offsets = real_atom_offsets
        self._contributions = dict(contributions) if contributions else {}
        if self._contributions:
            self._check_contributions()
        self._check_domains(frames)
        for name, mask in self._validity.items():
            expected = self._domain_shape(name)
            if mask.shape != expected or str(mask.dtype) not in ("bool", "torch.bool"):
                raise ValueError(
                    f"Expected a boolean validity mask for {name!r} with shape "
                    f"{expected}, got {mask.dtype} with shape {mask.shape}"
                )

    def __getitem__(self, name: str) -> Output:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def _check_contributions(self) -> None:
        """Contributions always refer to source slots, including vacant rows."""
        offsets = self.slot_offsets
        expected = next(iter(self._contributions.values())).shape
        for name, mask in self._contributions.items():
            if self.specs[name].row_axis is not None:
                raise ValueError(f"Expected a frame reduction for {name!r}")
            frames = len(self[name])
            if offsets is None:
                aligned = mask.ndim == 2 and len(mask) == frames
            else:
                aligned = mask.ndim == 1 and offsets.shape == (frames + 1,)
            if (
                not aligned
                or mask.shape != expected
                or str(mask.dtype) not in ("bool", "torch.bool")
            ):
                raise ValueError(
                    f"Expected one boolean contribution flag per slot for {name!r}, "
                    f"got {mask.dtype} with shape {mask.shape}"
                )

    def _check_domains(self, frames: "AtomicFrames | None") -> None:
        """Check each row domain once, reusing boundaries validated by the input."""
        widths = {}
        count = frames.nframes if frames is not None else None
        if frames is not None:
            if self.slot_offsets is not None:
                widths["atom"] = frames.positions.shape[0]
            grid = frames.conditions.get("grid")
            if grid is not None:
                widths["point"] = grid.values.shape[-2]
        verified = set(widths)
        if self._contributions:
            mask = next(iter(self._contributions.values()))
            if widths.setdefault("atom", mask.shape[-1]) != mask.shape[-1]:
                raise ValueError(
                    "Packed contribution masks must cover the source slots"
                )
        for name, spec in self.specs.items():
            row = spec.row_axis
            shape = self._domain_shape(name)
            if row is not None:
                domain = spec.axes[row]
                if widths.setdefault(domain, shape[-1]) != shape[-1]:
                    raise ValueError(f"Inconsistent {domain} row count for {name!r}")
                if len(shape) == 1:
                    continue
            if count is None:
                count = shape[0]
            elif count != shape[0]:
                raise ValueError(
                    f"Expected {count} frames for {name!r}, got {shape[0]}"
                )
        for domain, key, offsets in (
            ("atom", "slot_offsets", self.slot_offsets),
            ("point", "point_offsets", self.point_offsets),
            ("real_atom", "real_atom_offsets", self.real_atom_offsets),
        ):
            if offsets is None:
                continue
            if count is None:
                count = len(offsets) - 1
            if domain in verified:
                continue
            if domain == "atom" and self._contributions:
                key = "slot_offsets for contribution masks"
            check_offsets(offsets, key, widths.get(domain), count)

    def contributions(self, name: str) -> Array | None:
        """Return the source row mask of a reduction when explicitly supplied."""
        if name not in self._values:
            raise KeyError(name)
        return self._contributions.get(name)

    def row_offsets(self, name: str) -> Array | None:
        """Return the packed row boundaries, or None for dense and frame quantities."""
        spec = self.specs[name]
        row = spec.row_axis
        if row is None:
            return None
        axis = spec.axes[row]
        if axis == "atom":
            return self.slot_offsets
        if axis == "point":
            return self.point_offsets
        return self.real_atom_offsets

    def _domain_shape(self, name: str) -> tuple[int, ...]:
        value = self[name]
        row = self.specs[name].row_axis
        if row is None:
            return (len(value),)
        packed = self.row_offsets(name) is not None
        rank = len(self.specs[name].axes) + int(not packed)
        if isinstance(value, tuple) or value.ndim != rank:
            raise ValueError(f"Expected {name!r} with {rank} axes")
        if packed:
            return (value.shape[row],)
        return (value.shape[0], value.shape[row + 1])

    def validity_mask(self, name: str) -> Array | None:
        """Return the stored mask, or None when every position is valid."""
        if name not in self._values:
            raise KeyError(name)
        return self._validity.get(name)

    def valid(self, name: str) -> Array:
        """Return boolean validity per frame, atom or point on the result device."""
        mask = self.validity_mask(name)
        if mask is not None:
            return mask
        value = self[name]
        shape = self._domain_shape(name)
        if isinstance(value, tuple):
            value = value[0]
        if isinstance(value, np.ndarray):
            return np.broadcast_to(True, shape)
        import torch

        return value.new_ones((), dtype=torch.bool).expand(shape)


@dataclass(frozen=True, slots=True)
class Prediction:
    """Physical outputs and features obtained in one joint evaluation."""

    outputs: ModelOutputs
    features: ModelOutputs
