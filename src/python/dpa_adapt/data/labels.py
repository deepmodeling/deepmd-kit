# SPDX-License-Identifier: LGPL-3.0-or-later
"""Attach frame labels to the original sets of a DeePMD NPY system."""

import json
import tempfile
from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
)
from pathlib import (
    Path,
    PureWindowsPath,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.reading.paths import (
    is_lmdb,
    system_files,
)
from deepmd.files.identity import (
    check_output_paths,
)
from deepmd.files.publication import (
    publish_dataset,
)
from deepmd.tensors.dtypes import (
    is_real_dtype,
)

_STRUCTURE_FIELDS = frozenset(
    {
        "coord",
        "box",
        "type_map",
        "real_atom_types",
        "stru_id",
        "numb_copy",
        "frame_mask",
        "grid",
        "orig",
        "atom_types",
        "atype",
        "atom_names",
        "atom_numbs",
        "coords",
        "cells",
        "real_atom_names",
        "nopbc",
    }
)
_CONDITION_FIELDS = frozenset({"fparam", "aparam", "charge_spin", "spin", "spins"})
_RESERVED_LABEL_FIELDS = _STRUCTURE_FIELDS | _CONDITION_FIELDS
METADATA = "dpa_adapt.json"
type _Head = str | dict[str, Any]
type _Values = np.ndarray | tuple[np.ndarray, ...]
type _Targets = dict[Path, np.ndarray | dict[str, Any]]


def validate_fparam_dim(fparam_dim: int) -> None:
    """Raise ``ValueError`` unless *fparam_dim* is a non-negative int.

    ``0`` means "no fparam conditioning"; any positive value is the width of
    the per-frame ``fparam.npy`` arrays.
    """
    if (
        not isinstance(fparam_dim, int)
        or isinstance(fparam_dim, bool)
        or fparam_dim < 0
    ):
        raise ValueError(f"fparam_dim must be a non-negative int; got {fparam_dim!r}.")


def _reserved_label(name: str) -> bool:
    key = name.casefold()
    return key in _RESERVED_LABEL_FIELDS or key.startswith("find_")


def validate_property(property_name: str | None, task_dim: int) -> None:
    """Check the file stem and width of a neural property target."""
    if not isinstance(property_name, str) or not property_name.isidentifier():
        raise ValueError(
            "property_name must be a valid Python identifier "
            f"(no spaces or slashes), got {property_name!r}."
        )
    if _reserved_label(property_name):
        raise ValueError(
            f"property_name {property_name!r} conflicts with a reserved "
            "structure, condition or observation column."
        )
    if not isinstance(task_dim, int) or isinstance(task_dim, bool) or task_dim < 1:
        raise ValueError(f"task_dim must be an int >= 1, got {task_dim!r}.")


def label_name(name: str) -> str:
    """Require one file stem distinct from geometry, types, conditions and source row IDs."""
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or name.casefold().endswith(".npy")
        or PureWindowsPath(name).name != name
        or _reserved_label(name)
    ):
        raise ValueError(
            f"Expected a non-structural, non-condition label name without .npy, got {name!r}."
        )
    return name


def check_target_conditions(
    target_key: str | list[str] | None,
    selected_conditions: frozenset[str] | set[str],
) -> None:
    """Reject targets that also serve as selected model or regressor conditions."""
    if target_key is None or not selected_conditions:
        return
    keys = [target_key] if isinstance(target_key, str) else target_key
    selected = {name.casefold() for name in selected_conditions}
    for key in keys:
        if isinstance(key, str) and key.casefold() in selected:
            raise ValueError(
                f"Target {key!r} cannot also serve as a selected model condition."
            )


def label_key(head: str | dict) -> str:
    """Select the property name before consulting the fitting type."""
    if isinstance(head, str):
        return label_name(head)
    if not isinstance(head, dict):
        raise TypeError(f"head must be str or dict, got {type(head).__name__!r}")
    if "property_name" in head:
        return label_name(head["property_name"])
    kind = head.get("type")
    if kind is None:
        raise ValueError("head dict must contain 'property_name' or 'type'.")
    if kind == "property":
        raise ValueError("head type 'property' requires a 'property_name' key.")
    if kind not in ("dos", "dipole", "polar"):
        raise ValueError(
            f"Unknown dict head type {kind!r}. Use dos, dipole, polar or "
            "a plain label name."
        )
    return "polarizability" if kind == "polar" else kind


def metadata(root: Path) -> dict[str, Any]:
    """Read application units and molecular groups, when supplied."""
    path = root / METADATA
    return json.loads(path.read_text()) if path.is_file() else {}


def column_unit(key: str, units: Mapping[str, str]) -> str | None:
    """Energy has a physical unit even in systems without application metadata."""
    unit = units.get(key)
    if unit is not None and (not isinstance(unit, str) or not unit.strip()):
        raise ValueError(f"Expected a unit for column {key!r}, got {unit!r}.")
    if key == "energy":
        if unit not in (None, "eV"):
            raise ValueError(f"Expected energy in eV, got {unit!r}.")
        return "eV"
    return unit


def column_units(
    records: Iterable[Mapping[str, Any]],
    keys: Iterable[str],
    expected: Mapping[str, str | None] | None = None,
) -> dict[str, str | None]:
    """Merge declared units across all sources of a task without rescaling."""
    tables = [record.get("units", {}) for record in records]
    result = {}
    for key in keys:
        units = {column_unit(key, table) for table in tables} - {None}
        if len(units) > 1:
            raise ValueError(f"Conflicting units for {key!r}: {sorted(units)}.")
        unit = next(iter(units), None)
        if (
            expected is not None
            and unit is not None
            and expected.get(key) not in (None, unit)
        ):
            raise ValueError(f"Expected {key} in {expected[key]}, got {unit}.")
        result[key] = unit
    return result


def _layout(head: _Head) -> tuple[str, int | None, str | None]:
    key = label_key(head)
    fields = head if isinstance(head, dict) else {}
    width = fields.get("task_dim", fields.get("numb_dos"))
    required = {"dipole": 3, "polar": 9}.get(fields.get("type"))
    if key == "energy":
        required = 1
    if width is not None and (
        type(width) is not int or width < 1 or required not in (None, width)
    ):
        raise ValueError(f"Invalid width {width!r} for label {key!r}.")
    unit = column_unit(key, {key: fields.get("unit")})
    return key, required or width, unit


def _sets(system: Path, values: _Values) -> Iterator[tuple[Path, np.ndarray]]:
    from dpa_adapt.data.systems import (
        _set_directories,
        _set_nframes,
    )

    folders = _set_directories(system)
    if not folders or is_lmdb(str(system)):
        raise ValueError(f"Expected an NPY system with set.* directories in {system}.")
    counts = []
    for folder in folders:
        count = _set_nframes(folder)
        if count is None:
            raise ValueError(f"coord.npy not found in {folder}.")
        counts.append(count)
    if isinstance(values, tuple) and all(isinstance(v, np.ndarray) for v in values):
        if len(values) != len(folders):
            raise ValueError(f"Expected {len(folders)} label sets for {system}.")
        parts = values
    else:
        values = np.asarray(values)
        if not values.ndim or len(values) != sum(counts):
            raise ValueError(
                f"Expected {sum(counts)} frames for {system}, got {values.shape}."
            )
        parts = np.split(values, np.cumsum(counts)[:-1])
    for folder, count, part in zip(folders, counts, parts, strict=True):
        rows = np.asarray(part)
        if rows.ndim not in (1, 2) or len(rows) != count or not rows.size:
            raise ValueError(
                f"Expected {count} scalar or vector frames in {folder}, got {rows.shape}."
            )
        if not is_real_dtype(rows.dtype) or not np.isfinite(rows).all():
            raise ValueError(f"Expected finite real labels for {folder}.")
        yield folder.resolve(), rows


def label_targets(
    data: Path,
    head: _Head | list[_Head],
    values: _Values | Mapping[str, _Values],
    *,
    overwrite: bool,
) -> _Targets:
    """Bind every column, system and original frame before starting publication."""
    from dpa_adapt.data.systems import (
        _set_directories,
    )

    if not data.is_dir():
        raise ValueError(f"Data path is not a directory: {data}")
    single = bool(_set_directories(data))
    systems = (
        [data]
        if single
        else sorted(
            path
            for path in data.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and ((path / "type.raw").is_file() or _set_directories(path))
        )
    )
    if not systems:
        raise ValueError(f"No set.* directories or system subdirectories in {data}.")
    layouts = [_layout(item) for item in (head if isinstance(head, list) else [head])]
    keys = [name for name, _, _ in layouts]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError(f"Expected distinct nonempty label columns, got {keys}.")
    if isinstance(values, Mapping):
        if list(values) != keys:
            raise ValueError(f"Expected labels in order {keys}, got {list(values)}.")
        columns = values
    elif len(keys) == 1:
        columns = {keys[0]: values}
    else:
        raise ValueError(f"Supply an ordered mapping of arrays for {keys}.")
    systems = [system.resolve() for system in systems]
    targets: _Targets = {}
    records = {system: metadata(system) for system in dict.fromkeys(systems)}
    for key, width, unit in layouts:
        arrays = [columns[key]] if single else columns[key]
        if len(arrays) != len(systems):
            raise ValueError(f"Expected {len(systems)} entries along the first axis.")
        existing = {
            column_unit(key, record.get("units", {})) for record in records.values()
        }
        declared = (existing | {unit}) - {None}
        if len(declared) > 1:
            raise ValueError(f"Conflicting units for {key!r}: {sorted(declared)}.")
        for system, array in zip(systems, arrays, strict=True):
            info = records[system]
            if unit is not None and key not in info.get("units", {}):
                info.setdefault("units", {})[key] = unit
                targets[system / METADATA] = info
            rows = array if single else np.atleast_1d(array)
            for folder, part in _sets(system, rows):
                path = folder / f"{key}.npy"
                actual = 1 if part.ndim == 1 else part.shape[1]
                width = width or actual
                if actual != width:
                    raise ValueError(
                        f"Expected width {width} for {path}, got {actual}."
                    )
                if path in targets and not np.array_equal(targets[path], part):
                    raise ValueError(f"Conflicting labels for repeated source {path}.")
                targets[path] = part

    inputs = list(system_files(map(str, records)))
    inputs.extend(system / METADATA for system in records)
    check_output_paths(
        targets, (p for p in inputs if p.parent.resolve() / p.name not in targets)
    )
    for path in targets:
        if path.is_symlink():
            raise ValueError(f"Label destination must not be a link: {path}.")
        if path.name != METADATA and path.exists() and not overwrite:
            raise FileExistsError(f"Label {path} exists. Request overwrite explicitly.")
    return targets


def write_labels(data: Path, targets: _Targets) -> None:
    """Stage all selected labels before replacing any existing file."""
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        entries = {}
        for index, (path, value) in enumerate(targets.items()):
            if path.exists() and not path.is_file():
                raise ValueError(f"Label destination must be a file: {path}.")
            staged = Path(tmp) / f"{index}{path.suffix}"
            if isinstance(value, dict):
                staged.write_text(json.dumps(value, indent=2))
            else:
                np.save(staged, value)
            entries[path] = staged
        publish_dataset(entries, data)


def attach_labels(
    data: str | Path,
    head: _Head | list[_Head],
    values: _Values | Mapping[str, _Values],
    *,
    overwrite: bool = False,
) -> None:
    """Write one or more named NPY targets in original frame order.

    A head is a file stem or a definition with a property name, optional
    task dimension and unit. Supply multiple heads with a mapping of arrays
    in the same order. For a single system, each array spans all frames,
    or a tuple supplies one array per original set. For a parent directory
    the first axis indexes systems in sorted order. Existing labels require
    explicit replacement.
    """
    root = Path(data)
    write_labels(root, label_targets(root, head, values, overwrite=overwrite))
