# SPDX-License-Identifier: LGPL-3.0-or-later
"""Attach frame labels to the original sets of a DeePMD NPY system."""

import json
import tempfile
from collections.abc import (
    Iterator,
    Mapping,
)
from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.data.paths import (
    is_lmdb,
    system_files,
)
from deepmd.files import (
    check_output_paths,
    publish_dataset,
)
from deepmd.numeric import (
    is_real_dtype,
)
from dpa_adapt._validation import (
    label_key,
)
from dpa_adapt.data.loader import (
    _set_directories,
    _set_nframes,
)

METADATA = "dpa_adapt.json"
type _Head = str | dict[str, Any]
type _Values = np.ndarray | tuple[np.ndarray, ...]
type _Targets = dict[Path, np.ndarray | dict[str, Any]]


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
