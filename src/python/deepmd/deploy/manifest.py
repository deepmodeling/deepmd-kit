# SPDX-License-Identifier: LGPL-3.0-or-later
"""Physical declarations and signature validation for deployment programs."""

from __future__ import (
    annotations,
)

import json
import math
import re
from collections.abc import (
    Mapping,
    Sequence,
)
from dataclasses import (
    MISSING,
    dataclass,
    fields,
    is_dataclass,
)
from types import (
    MappingProxyType,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.atomistic.neighbors import (
    candidate_specs,
)
from deepmd.atomistic.quantities import (
    QuantitySpec,
)

_REVISION = 2


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Physical axes per frame or the flat row axis of external neighbors."""

    name: str
    dtype: str
    axes: tuple[str | int | tuple[str, ...], ...]
    unit: str | None
    validity: str | None = None
    reference: str | None = None
    contributors: str | None = None
    default_values: tuple[float, ...] | None = None
    fixed_values: tuple[float, ...] | None = None
    index_ranges: tuple[tuple[int, int], ...] | None = None

    def shape(
        self, frames: int, atoms: int, points: int | None = None
    ) -> tuple[int, ...]:
        """Resolve a padded result shape for one batch."""
        extents = {"atom": atoms, "xyz": 3, "point": points}
        return (
            frames,
            *(
                len(axis) if isinstance(axis, tuple) else extents.get(axis, axis)
                for axis in self.axes
            ),
        )

    @property
    def quantity(self) -> QuantitySpec:
        unit = self.unit
        if self.name in ("fparam", "aparam") and unit and "," in unit:
            unit = tuple(unit.split(","))
        return QuantitySpec(
            self.axes, unit, "index" if self.dtype == "int64" else "real"
        )


def frame_inputs(
    dtype: str,
    *,
    periodic: bool,
    cell_dtype: str | None = None,
    candidates: bool = False,
    stable_ids: bool = False,
) -> tuple[TensorSpec, ...]:
    """Define whole-frame argument order for both generation and validation."""
    inputs = [
        TensorSpec("positions", dtype, ("atom", "xyz"), "Å"),
        TensorSpec("atom_types", "int64", ("atom",), "1"),
    ]
    if periodic:
        inputs.append(TensorSpec("cell", cell_dtype or dtype, ("xyz", "xyz"), "Å"))
    if candidates:
        inputs.extend(
            TensorSpec(name, "int64", spec.axes, spec.unit)
            for name, spec in candidate_specs(stable_ids=stable_ids).items()
        )
    return tuple(inputs)


@dataclass(frozen=True, slots=True)
class Constant:
    """A contiguous, little-endian array owned by the archive."""

    member: str
    dtype: str
    shape: tuple[int, ...]
    device: str


@dataclass(frozen=True, slots=True)
class Entry:
    """Ordered arguments and results of a generated or installed function."""

    entry_id: str
    device: str
    boundary: str
    layout: str
    frame_count: int
    slot_count: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    program: str | None
    size: int
    torch_version: str
    edge_count: int | None = None
    exchange: Mapping[str, str] | None = None
    remote_sources: bool | None = None
    min_frame_size: int = 0
    max_frame_size: int | None = None
    operator: str | None = None
    operators: tuple[str, ...] | None = None
    constants: tuple[Constant, ...] | None = None
    neighbor_slots: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.exchange is not None:
            object.__setattr__(self, "exchange", _immutable(self.exchange))

    @property
    def requires_native(self) -> bool:
        """Whether the main call or a dependency needs the installed SDK."""
        return self.operator is not None or self.operators is not None

    @property
    def _neighbor_slice(self) -> slice:
        start = 2 + (self.boundary == "periodic")
        stop = start
        if self.layout != "padded":
            stop += 3
            if len(self.inputs) > stop and self.inputs[stop].name == "stable_ids":
                stop += 1
        return slice(start, stop)

    @property
    def neighbor_inputs(self) -> tuple[TensorSpec, ...]:
        """External neighbor tensors in the program's positional order."""
        return self.inputs[self._neighbor_slice]

    @property
    def conditions(self) -> tuple[TensorSpec, ...]:
        return self.inputs[self._neighbor_slice.stop :]

    @property
    def arguments(self) -> tuple[TensorSpec, ...]:
        return tuple(slot for slot in self.inputs if slot.fixed_values is None)

    @property
    def output_specs(self) -> dict[str, QuantitySpec]:
        return {slot.name: slot.quantity for slot in self.outputs}


@dataclass(frozen=True, slots=True)
class Manifest:
    """Physical identity and ordered entry points, independent of device state."""

    identity: str
    task: str | None
    type_map: tuple[str, ...]
    cutoff: float
    entries: tuple[Entry, ...]
    bounded_neighbors: bool = False
    supports_partial_pbc: bool = False
    revision: int = _REVISION
    output_kind: str | None = None
    selected_types: tuple[int, ...] = ()
    citations: tuple[str, ...] = ()
    compression: Mapping[str, Any] | None = None
    periodic: tuple[Mapping[str, Any], ...] = ()
    spin_scheme: str | None = None
    virtual_scale: tuple[float, ...] | None = None
    independent_points: bool = False
    intensive: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "compression", _immutable(self.compression))
        object.__setattr__(self, "periodic", _immutable(self.periodic))

    @property
    def input_specs(self) -> dict[str, QuantitySpec]:
        return {
            slot.name: slot.quantity
            for entry in self.entries
            for slot in entry.conditions
        }

    @property
    def default_values(self) -> dict[str, tuple[float, ...]]:
        return {
            slot.name: default
            for entry in self.entries
            for slot in entry.conditions
            if (default := slot.fixed_values or slot.default_values) is not None
        }

    @property
    def reference_columns(self) -> dict[str, str]:
        return {
            slot.name: slot.reference
            for entry in self.entries
            for slot in entry.outputs
            if slot.reference is not None
        }

    @property
    def output_specs(self) -> dict[str, QuantitySpec]:
        """List all declared outputs without implying joint availability."""
        return {k: v for entry in self.entries for k, v in entry.output_specs.items()}


def as_record(value: object) -> Any:
    """Convert an immutable deployment declaration to plain JSON-compatible values."""
    if is_dataclass(value):
        return {
            field.name: as_record(item)
            for field in fields(value)
            if (item := getattr(value, field.name)) is not None
            or field.default is MISSING
        }
    if isinstance(value, Mapping):
        return {key: as_record(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(map(as_record, value))
    return value


def _immutable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _immutable(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(_immutable, value))
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite value in deployment metadata")
    return value


def _record(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate deployment field {key!r}")
        result[key] = value
    return result


def _check_fields(record: dict, kind: type) -> None:
    names = {f.name for f in fields(kind)}
    required = {f.name for f in fields(kind) if f.default is MISSING}
    if not isinstance(record, dict) or not required <= record.keys() <= names:
        raise ValueError(
            f"Expected deployment {kind.__name__} fields {sorted(required)}"
        )


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def encode_parameter_units(name: str, width: int, units: Sequence[str]) -> str:
    """Encode one unit per parameter column in the ABI's single unit string."""
    if (
        not isinstance(units, Sequence)
        or isinstance(units, str)
        or len(units) != width
        or any(not _name(unit) or "," in unit for unit in units)
    ):
        raise ValueError(
            f"Expected {width} nonempty {name} units without commas or nulls, "
            f"got {units!r}"
        )
    return ",".join(units)


def _slots(records: list[dict]) -> tuple[TensorSpec, ...]:
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of tensor declarations")
    slots = []
    names = set()
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Expected a tensor declaration")
        _check_fields(item, TensorSpec)
        name = item["name"]
        if (
            not _name(name)
            or name in names
            or name.startswith(("valid:", "contributors:"))
        ):
            raise ValueError(f"Invalid or duplicate tensor name {name!r}")
        names.add(name)
        axes = item["axes"]
        if not isinstance(axes, list) or not all(
            axis in ("atom", "point", "xyz", "edge", "center_offsets")
            or (type(axis) is int and axis > 0)
            or (
                isinstance(axis, list)
                and axis
                and all(map(_name, axis))
                and len(set(axis)) == len(axis)
            )
            for axis in axes
        ):
            raise ValueError(f"Unsupported axes {axes!r} for {name!r}")
        item["axes"] = _immutable(axes)
        for key in ("default_values", "fixed_values", "index_ranges"):
            if key in item:
                if not isinstance(item[key], list):
                    raise ValueError(f"Invalid {key} for {name!r}")
                item[key] = _immutable(item[key])
        slot = TensorSpec(**item)
        if (
            slot.dtype not in ("float64", "float32", "int64")
            or (slot.unit is not None and not _name(slot.unit))
            or slot.validity not in (None, f"valid:{name}")
            or slot.contributors not in (None, f"contributors:{name}")
            or (slot.reference is not None and not _name(slot.reference))
        ):
            raise ValueError(f"Invalid tensor declaration for {name!r}")
        slots.append(slot)
    return tuple(slots)


def _check_condition(slot: TensorSpec) -> None:
    if not slot.axes or slot.name not in (
        "charge_spin",
        "fparam",
        "aparam",
        "spin",
        "grid",
    ):
        raise ValueError(f"Unknown deployment condition {slot.name!r}")
    width = slot.axes[-1]
    if slot.name == "charge_spin":
        if (
            slot.dtype != "int64"
            or slot.axes != (2,)
            or slot.unit != "1"
            or not slot.index_ranges
            or len(slot.index_ranges) != 2
            or any(
                not isinstance(pair, tuple)
                or len(pair) != 2
                or any(type(x) is not int for x in pair)
                or not -(2**63) <= pair[0] < pair[1] < 2**63
                for pair in slot.index_ranges
            )
        ):
            raise ValueError("Expected charge and multiplicity with two integer ranges")
    else:
        axes = {
            "fparam": (width,),
            "aparam": ("atom", width),
            "spin": ("atom", "xyz"),
            "grid": ("point", "xyz"),
        }
        if (
            slot.axes != axes[slot.name]
            or slot.dtype not in ("float32", "float64")
            or (slot.name == "spin" and slot.unit != "μB")
            or (slot.name == "grid" and slot.unit != "Å")
            or (slot.name not in ("spin", "grid") and not isinstance(width, int))
            or slot.fixed_values is not None
            or slot.index_ranges is not None
        ):
            raise ValueError(f"Invalid deployment condition {slot.name}")
        if slot.name in ("fparam", "aparam") and slot.unit is not None:
            encode_parameter_units(slot.name, width, slot.unit.split(","))
    if slot.default_values is not None and slot.fixed_values is not None:
        raise ValueError(f"Conflicting default and fixed values for {slot.name}")
    values = slot.fixed_values if slot.fixed_values is not None else slot.default_values
    if values is not None:
        limit = math.inf if slot.index_ranges else float(np.finfo(slot.dtype).max)
        if (
            slot.name not in ("fparam", "charge_spin")
            or len(values) != width
            or not all(type(v) in (float, int) and abs(v) <= limit for v in values)
        ):
            raise ValueError(f"Invalid constants for {slot.name}")
        if slot.index_ranges and not all(
            lo <= v < hi and int(v) == v
            for v, (lo, hi) in zip(values, slot.index_ranges, strict=True)
        ):
            raise ValueError(f"Out-of-range constant {slot.name} indices")


def _constant(item: dict, members: dict[str, int]) -> Constant:
    _check_fields(item, Constant)
    dtype = item["dtype"]
    shape = item["shape"]
    member = item["member"]
    sizes = {"float32": 4, "float64": 8, "int32": 4, "int64": 8}
    if (
        not _name(member)
        or not re.fullmatch(r"data/deepmd/constants/[0-9]+\.bin", member)
        or item["device"] not in ("cpu", "cuda")
        or not _name(dtype)
        or dtype not in sizes
        or not isinstance(shape, list)
        or len(shape) > 64
        or not all(type(i) is int and 0 <= i < 2**63 for i in shape)
        or members.get(member) != math.prod(shape) * sizes[dtype]
    ):
        raise ValueError(f"Invalid or missing operator constant {member!r}")
    return Constant(member, dtype, tuple(shape), item["device"])


def _entry(record: dict, members: dict[str, int], *, reciprocal: bool) -> Entry:
    _check_fields(record, Entry)
    if record["layout"] == "selected":
        slots = record.get("neighbor_slots")
        if (
            not isinstance(slots, list)
            or any(type(n) is not int or n < 0 for n in slots)
            or not 0 < sum(slots) < 2**63
        ):
            raise ValueError(
                "Expected nonnegative neighbor_slots with positive total width"
            )
        record["neighbor_slots"] = tuple(slots)
    elif "neighbor_slots" in record:
        raise ValueError("Only selected entries may declare neighbor_slots")
    for key in ("inputs", "outputs"):
        record[key] = _slots(record[key])
    if "operators" in record:
        operators = record["operators"]
        if (
            not isinstance(operators, list)
            or not operators
            or not all(_name(name) and name.isidentifier() for name in operators)
            or len(set(operators)) != len(operators)
        ):
            raise ValueError("Expected unique installed operator names")
        record["operators"] = tuple(operators)
    if "constants" in record:
        if not isinstance(record["constants"], list) or not record["constants"]:
            raise ValueError("Expected nonempty operator constants")
        record["constants"] = tuple(
            _constant(item, members) for item in record["constants"]
        )
    entry = Entry(**record)
    minimum = entry.min_frame_size
    maximum = entry.max_frame_size
    if (
        type(minimum) is not int
        or minimum < 0
        or (
            maximum is not None
            and (type(maximum) is not int or maximum < max(1, minimum))
        )
    ):
        raise ValueError("Invalid frame size limits")
    if not _name(entry.entry_id) or not re.fullmatch(r"[A-Za-z0-9_-]+", entry.entry_id):
        raise ValueError(f"Invalid entry id {entry.entry_id!r}")
    if (
        entry.device not in ("cpu", "cuda")
        or entry.layout not in ("padded", "candidates", "selected", "domain")
        or (
            entry.layout != "padded"
            and (type(entry.edge_count) is not int or entry.edge_count < 0)
        )
        or (entry.layout == "selected" and entry.edge_count != 0)
        or (entry.layout == "padded" and entry.edge_count is not None)
        or entry.boundary not in ("open", "periodic")
        or not _name(entry.torch_version)
        or any(
            type(n) is not int or n < 0 for n in (entry.frame_count, entry.slot_count)
        )
    ):
        raise ValueError(f"Invalid target or dimensions for {entry.entry_id}")
    if entry.operator is not None:
        if (
            entry.program is not None
            or type(entry.size) is not int
            or entry.size != 0
            or not _name(entry.operator)
            or not entry.operator.isidentifier()
            or entry.operators is not None
            or any(
                item.device not in ("cpu", entry.device)
                for item in entry.constants or ()
            )
            or (
                entry.layout != "padded"
                and (entry.device != "cuda" or entry.layout != "candidates")
            )
            or len(entry.neighbor_inputs) not in (0, 3)
            or any(
                slot.fixed_values is None
                and (entry.device != "cuda" or slot.name != "spin")
                for slot in entry.conditions
            )
        ):
            raise ValueError(f"Invalid installed function for {entry.entry_id}")
    elif (
        entry.constants is not None
        or entry.program != f"data/deepmd/programs/{entry.entry_id}.pt2"
        or type(entry.size) is not int
        or entry.size <= 0
        or members.get(entry.program) != entry.size
    ):
        raise ValueError(
            f"Invalid or missing program for {entry.entry_id}: {entry.program!r}"
        )
    dtype = entry.inputs[0].dtype
    stable_ids = any(slot.name == "stable_ids" for slot in entry.inputs)
    signature = frame_inputs(
        dtype,
        periodic=entry.boundary == "periodic",
        cell_dtype="float64" if reciprocal else dtype,
        candidates=entry.layout != "padded",
        stable_ids=stable_ids,
    )
    if (
        dtype not in ("float32", "float64")
        or entry.inputs[: len(signature)] != signature
        or (entry.layout == "selected" and stable_ids)
    ):
        raise ValueError(f"Invalid frame signature for {entry.entry_id}")
    if "remote_sources" in record and (
        entry.remote_sources is not True
        or entry.layout != "domain"
        or entry.boundary != "open"
    ):
        raise ValueError("Remote sources require an open domain program")
    if entry.layout == "domain":
        if entry.frame_count != 1 or not isinstance(entry.exchange, Mapping):
            raise ValueError(
                "A domain program requires exchange rules and exactly one frame"
            )
        for slot in entry.outputs:
            if (
                slot.quantity.row_axis not in (None, 0)
                or slot.contributors is not None
                or (slot.quantity.row_axis is None and slot.validity is not None)
            ):
                raise ValueError(f"Unsupported domain axes or mask on {slot.name!r}")
        for name, rule in entry.exchange.items():
            spec = entry.output_specs.get(name)
            if spec is None or rule != (
                "frame_sum" if spec.row_axis is None else "add_to_owners"
            ):
                raise ValueError(f"Invalid domain exchange for {name!r}")
    elif entry.exchange is not None:
        raise ValueError("Only a domain program may declare exchanges")
    for slot in entry.conditions:
        if slot.name == "first_atom_type":
            if (
                entry.layout == "padded"
                or not any(item.name == "stable_ids" for item in entry.neighbor_inputs)
                or slot != TensorSpec("first_atom_type", "int64", (1,), "1")
            ):
                raise ValueError("Invalid first_atom_type for ranked candidate rows")
        else:
            _check_condition(slot)
        if slot.validity or slot.contributors or slot.reference:
            raise ValueError(f"Output metadata on input {slot.name}")
    grid = any(field.name == "grid" for field in entry.conditions)
    if grid and entry.layout != "padded":
        raise ValueError("Grid inputs require a padded entry")
    for slot in entry.outputs:
        if "point" in slot.axes and (not grid or slot.quantity.row_axis is None):
            raise ValueError("Point outputs require a single row axis and a grid input")
        if any(
            value is not None
            for value in (slot.default_values, slot.fixed_values, slot.index_ranges)
        ):
            raise ValueError(f"Input metadata on output {slot.name}")
        if slot.contributors and slot.quantity.row_axis is not None:
            raise ValueError(f"Expected a frame reduction for {slot.name}")
    return entry


def _positive(value: object) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def _check_method(method: dict) -> None:
    kind = method.get("method")
    source = method.get("source")
    if source not in ("fixed", "ragged", "pme") or kind not in (source, "pme"):
        raise ValueError(f"Invalid periodic method {source!r} -> {kind!r}")
    if kind == "pme":
        order = method.get("order")
        channels = method.get("channels")
        if (
            not _positive(method.get("spacing"))
            or type(order) is not int
            or not 2 <= order <= np.iinfo(np.int64).max
            or type(channels) is not int
            or not 1 <= channels <= np.iinfo(np.int64).max
        ):
            raise ValueError(
                "Invalid PME spacing, interpolation order or channel count"
            )
    elif not _positive(method.get("k_max")):
        raise ValueError("Invalid wave-number cutoff")
    if kind == "fixed":
        from deepmd.dpmodel.neighbor.topology.reciprocal import (
            validate_k_grid_bounds,
        )

        bounds = method.get("bounds")
        if not isinstance(bounds, list) or not np.any(validate_k_grid_bounds(bounds)):
            raise ValueError("Expected three wave-number bounds, not all zero")


def decode(data: bytes, members: dict[str, int]) -> Manifest:
    record = json.loads(data.decode("utf-8"), object_pairs_hook=_record)
    _check_fields(record, Manifest)
    revision = record.get("revision")
    if type(revision) is not int or revision != _REVISION:
        raise ValueError(f"Unsupported deployment revision {revision!r}")
    if type(record.get("independent_points", False)) is not bool:
        raise ValueError("Expected a boolean for independent_points")
    elements = record["type_map"]
    cutoff = record["cutoff"]
    if (
        type(record.get("supports_partial_pbc", False)) is not bool
        or type(record.get("bounded_neighbors", False)) is not bool
        or not _name(record["identity"])
        or (record["task"] is not None and not _name(record["task"]))
        or not isinstance(elements, list)
        or not elements
        or not all(map(_name, elements))
        or len(set(elements)) != len(elements)
        or type(cutoff) not in (float, int)
        or not math.isfinite(cutoff)
        or cutoff < 0
    ):
        raise ValueError("Invalid task, type map, cutoff or deployment identity")
    if not isinstance(record["entries"], list) or not record["entries"]:
        raise ValueError("Expected at least one deployment entry")
    periodic = record.get("periodic", [])
    if not isinstance(periodic, list) or not all(
        isinstance(item, dict) for item in periodic
    ):
        raise ValueError("Invalid periodic methods")
    for method in periodic:
        _check_method(method)
    entries = tuple(
        _entry(entry, members, reciprocal=bool(periodic)) for entry in record["entries"]
    )
    if len({entry.entry_id for entry in entries}) != len(entries):
        raise ValueError("Duplicate deployment entry id")
    if len({entry.device for entry in entries}) != 1:
        raise ValueError("All entries of a deployment must target one device type")
    quantities = {}
    conditions = {}
    for entry in entries:
        if entry.neighbor_slots is not None and (
            len(entry.neighbor_slots) not in (1, len(elements))
            or not record.get("bounded_neighbors")
            or record.get("virtual_scale") is not None
        ):
            raise ValueError(
                "Selected entries require bounded physical neighbors and "
                "one mixed or one per-type neighbor_slots width"
            )
        for slot in entry.conditions:
            if conditions.setdefault(slot.name, slot) != slot:
                raise ValueError(f"Inconsistent condition {slot.name!r}")
        for slot in entry.outputs:
            definition = (slot.quantity, slot.reference)
            if quantities.setdefault(slot.name, definition) != definition:
                raise ValueError(f"Inconsistent definitions for output {slot.name!r}")
    for slot in conditions.values():
        if slot.name == "spin" or slot.fixed_values is not None:
            if any(slot not in entry.conditions for entry in entries):
                raise ValueError(
                    f"Missing {slot.name} constraint in a deployment entry"
                )
    kind = record.get("output_kind")
    if kind is not None and not _name(kind):
        raise ValueError("Invalid output kind")
    if "intensive" in record and (
        kind != "property" or not isinstance(record["intensive"], bool)
    ):
        raise ValueError("Expected a boolean intensive flag for a property output")
    selected = record.get("selected_types", [])
    if (
        not isinstance(selected, list)
        or any(type(i) is not int or not 0 <= i < len(elements) for i in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError(f"Invalid selected types: {selected!r}")
    record["selected_types"] = tuple(selected)
    citations = record.get("citations", [])
    if not isinstance(citations, list) or not all(map(_name, citations)):
        raise ValueError("Invalid citation keys")
    compression = record.get("compression")
    if compression is not None:
        if not isinstance(compression, dict):
            raise ValueError("Expected a compression declaration")
        tables = compression.get("tables")
        if (
            not isinstance(tables, list)
            or not tables
            or not all(
                isinstance(table, dict)
                and all(
                    _name(table.get(name)) for name in ("buffer", "function", "dtype")
                )
                for table in tables
            )
        ):
            raise ValueError("Expected a nonempty list of compressed functions")
        state = compression.get("charge_spin")
        charge = conditions.get("charge_spin")
        if (state is not None or charge is not None) and (
            not isinstance(state, list)
            or charge is None
            or charge.fixed_values != tuple(state)
        ):
            raise ValueError(
                "Compressed charge state does not match the program inputs"
            )
    spin = record.get("spin_scheme")
    scale = record.get("virtual_scale")
    if (
        spin not in (None, "virtual", "native")
        or (spin == "virtual") != (scale is not None)
        or (spin is not None) != ("spin" in conditions)
    ):
        raise ValueError("Invalid spin scheme or virtual-site scale")
    if scale is not None and (
        not isinstance(scale, list)
        or len(scale) != len(elements)
        or not all(type(x) in (float, int) and math.isfinite(x) for x in scale)
    ):
        raise ValueError("Expected one finite virtual-site scale per element")
    record.update(
        type_map=tuple(elements),
        entries=entries,
        citations=tuple(citations),
        compression=compression,
        periodic=periodic,
        virtual_scale=_immutable(scale),
    )
    return Manifest(**record)
