# SPDX-License-Identifier: LGPL-3.0-or-later
"""The deployment declaration and executable members of one immutable archive."""

from __future__ import (
    annotations,
)

import json
import math
import re
from contextlib import (
    ExitStack,
)
from dataclasses import (
    asdict,
    dataclass,
    field,
    fields,
)
from typing import (
    TYPE_CHECKING,
    Any,
    Self,
)
from zipfile import (
    ZipFile,
)

from deepmd.quantities import (
    QuantitySpec,
)

if TYPE_CHECKING:
    from pathlib import (
        Path,
    )
    from typing import (
        BinaryIO,
    )

    import torch
    from torch._inductor.package import (
        AOTICompiledModel,
    )

_MANIFEST = "extra/deepmd.json"
_REVISION = 1


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Physical axes per frame or the flat row axis of a candidate list."""

    name: str
    dtype: str
    axes: tuple[str | int, ...]
    unit: str | None
    validity: str | None = None
    reference: str | None = None

    @property
    def quantity(self) -> QuantitySpec:
        return QuantitySpec(
            self.axes, self.unit, "index" if self.dtype == "int64" else "real"
        )


def frame_inputs(
    dtype: str, *, periodic: bool, candidates: bool = False
) -> tuple[TensorSpec, ...]:
    """Define whole-frame argument order for both generation and validation."""
    inputs = [
        TensorSpec("positions", dtype, ("atom", "xyz"), "Å"),
        TensorSpec("atom_types", "int64", ("atom",), "1"),
    ]
    if periodic:
        inputs.append(TensorSpec("cell", dtype, ("xyz", "xyz"), "Å"))
    if candidates:
        inputs.extend(
            (
                TensorSpec("offsets", "int64", ("center_offsets",), "1"),
                TensorSpec("source", "int64", ("edge",), "1"),
                TensorSpec("image_shifts", "int64", ("edge", "xyz"), "1"),
            )
        )
    return tuple(inputs)


@dataclass(frozen=True, slots=True)
class Entry:
    """Ordered positional inputs and named outputs of one compiled calculation."""

    entry_id: str
    device: str
    boundary: str
    layout: str
    frame_count: int
    atom_count: int
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    program: str
    size: int
    torch_version: str
    edge_count: int | None = None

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
    revision: int = _REVISION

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


@dataclass(frozen=True, slots=True)
class Package:
    """Pin an archive generation and share runners between compatible requests."""

    info: Manifest
    _archive: ZipFile
    _root: str
    bindings: dict[tuple[str, torch.device], AOTICompiledModel] = field(
        default_factory=dict
    )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.bindings.clear()
        self._archive.close()

    def open_program(self, entry: Entry) -> BinaryIO:
        return self._archive.open(self._root + entry.program)


def write(path: Path, info: Manifest, programs: tuple[bytes, ...]) -> None:
    """Write an unpublished archive, preserving the generator's bytes exactly."""
    from torch.export.pt2_archive import (
        PT2ArchiveWriter,
    )

    with PT2ArchiveWriter(str(path)) as archive:
        declaration = asdict(info)
        for entry in declaration["entries"]:
            if entry["edge_count"] is None:
                del entry["edge_count"]
            for slot in (*entry["inputs"], *entry["outputs"]):
                for key in ("validity", "reference"):
                    if slot[key] is None:
                        del slot[key]
        archive.write_string(_MANIFEST, json.dumps(declaration, allow_nan=False))
        for entry, program in zip(info.entries, programs, strict=True):
            archive.write_bytes(entry.program, program)


def _record(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate deployment field {key!r}")
        result[key] = value
    return result


def _check_fields(record: dict, kind: type) -> None:
    names = {f.name for f in fields(kind)}
    if not isinstance(record, dict) or record.keys() != names:
        raise ValueError(f"Expected deployment {kind.__name__} fields {sorted(names)}")


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\x00" not in value


def _slots(records: list[dict]) -> tuple[TensorSpec, ...]:
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty array of tensor declarations")
    slots = []
    names = set()
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Expected a tensor declaration")
        item.setdefault("validity", None)
        item.setdefault("reference", None)
        _check_fields(item, TensorSpec)
        name = item["name"]
        if not _name(name) or name in names or name.startswith("valid:"):
            raise ValueError(f"Invalid or duplicate tensor name {name!r}")
        names.add(name)
        axes = item["axes"]
        if not isinstance(axes, list) or not all(
            axis in ("atom", "xyz", "edge", "center_offsets")
            or (type(axis) is int and axis > 0)
            for axis in axes
        ):
            raise ValueError(f"Unsupported axes {axes!r} for {name!r}")
        item["axes"] = tuple(axes)
        slot = TensorSpec(**item)
        if (
            slot.dtype not in ("float64", "float32", "int64")
            or (slot.unit is not None and not _name(slot.unit))
            or slot.validity not in (None, f"valid:{name}")
            or (slot.reference is not None and not _name(slot.reference))
        ):
            raise ValueError(f"Invalid tensor declaration for {name!r}")
        slots.append(slot)
    return tuple(slots)


def _entry(record: dict, members: dict[str, int]) -> Entry:
    if isinstance(record, dict):
        record.setdefault("edge_count", None)
    _check_fields(record, Entry)
    for key in ("inputs", "outputs"):
        record[key] = _slots(record[key])
    entry = Entry(**record)
    if not _name(entry.entry_id) or not re.fullmatch(r"[A-Za-z0-9_-]+", entry.entry_id):
        raise ValueError(f"Invalid entry id {entry.entry_id!r}")
    if (
        entry.device not in ("cpu", "cuda")
        or entry.layout not in ("padded", "candidates")
        or (
            entry.layout == "candidates"
            and (type(entry.edge_count) is not int or entry.edge_count < 0)
        )
        or (entry.layout == "padded" and entry.edge_count is not None)
        or entry.boundary not in ("open", "periodic")
        or not _name(entry.torch_version)
        or any(
            type(n) is not int or n < 0 for n in (entry.frame_count, entry.atom_count)
        )
    ):
        raise ValueError(f"Invalid target or dimensions for {entry.entry_id}")
    if (
        entry.program != f"data/deepmd/programs/{entry.entry_id}.pt2"
        or type(entry.size) is not int
        or entry.size <= 0
        or members.get(entry.program) != entry.size
    ):
        raise ValueError(
            f"Invalid or missing program for {entry.entry_id}: {entry.program!r}"
        )
    dtype = entry.inputs[0].dtype
    if dtype not in ("float32", "float64") or entry.inputs != frame_inputs(
        dtype,
        periodic=entry.boundary == "periodic",
        candidates=entry.layout == "candidates",
    ):
        raise ValueError(f"Invalid frame signature for {entry.entry_id}")
    return entry


def _decode(data: bytes, members: dict[str, int]) -> Manifest:
    record = json.loads(data.decode("utf-8"), object_pairs_hook=_record)
    _check_fields(record, Manifest)
    revision = record["revision"]
    if type(revision) is not int or revision != _REVISION:
        raise ValueError(f"Unsupported deployment revision {revision!r}")
    elements = record["type_map"]
    cutoff = record["cutoff"]
    if (
        not _name(record["identity"])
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
    entries = tuple(_entry(entry, members) for entry in record["entries"])
    if len({entry.entry_id for entry in entries}) != len(entries):
        raise ValueError("Duplicate deployment entry id")
    quantities = {}
    for entry in entries:
        for slot in entry.outputs:
            definition = (slot.quantity, slot.reference)
            if quantities.setdefault(slot.name, definition) != definition:
                raise ValueError(f"Inconsistent definitions for output {slot.name!r}")
    record.update(type_map=tuple(elements), entries=entries)
    return Manifest(**record)


def open_package(path: str | Path, *, expected: str | None = None) -> Package:
    """Pin a single file for inspection and all subsequent program reads."""
    with ExitStack() as resources:
        archive = resources.enter_context(ZipFile(path))
        records = archive.infolist()
        if not records:
            raise ValueError("Empty deployment archive")
        prefix, sep, _ = records[0].filename.partition("/")
        if not sep or prefix in ("", ".", "..") or "\\" in prefix:
            raise ValueError("Invalid deployment archive root")
        root = prefix + "/"
        members = {}
        for item in records:
            name = item.filename.removeprefix(root)
            if (
                not item.filename.startswith(root)
                or name in members
                or "\\" in name
                or any(part in ("", ".", "..") for part in name.split("/"))
            ):
                raise ValueError(
                    f"Invalid or duplicate archive member {item.filename!r}"
                )
            members[name] = item.file_size
        if _MANIFEST not in members:
            raise ValueError(f"Expected a deployment archive with {_MANIFEST}")
        info = _decode(archive.read(root + _MANIFEST), members)
        if expected is not None and info.identity != expected:
            raise ValueError(f"Expected deployment {expected!r}, got {info.identity!r}")
        resources.pop_all()
        return Package(info, archive, root)


def inspect(path: str | Path) -> Manifest:
    """Read a deployment declaration without loading a model or a runtime."""
    with open_package(path) as package:
        return package.info
