# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read dpdata systems, their DeePMD labels and frame conditions."""

from __future__ import (
    annotations,
)

import glob as _glob
import logging
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import dpdata
import numpy as np
from dpdata.data_type import (
    Axis,
    DataError,
)
from dpdata.plugins.deepmd import (
    register_spin,
)

from deepmd.data.array.columns import (
    SetColumns,
    column_path,
    frame_count,
)
from deepmd.data.fields import (
    validate_atom_types,
)
from deepmd.data.paths import (
    is_lmdb,
)
from deepmd.data.sources import (
    DataSelection,
)
from deepmd.files.paths import (
    DPOSPath,
)
from dpa_adapt._validation import (
    label_name,
)
from dpa_adapt.data.errors import (
    DPADataError,
)
from dpa_adapt.data.type_map import (
    system_types,
    validate_type_map,
)

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
        Iterator,
        Sequence,
    )


_LOG = logging.getLogger(__name__)
_SOURCE_ATTR = "_dpa_source"
_SETS_ATTR = "_dpa_sets"
BOX_DET_TOLERANCE = 1e-10

# dpdata uses plural field names for energies and forces.
_LABEL_KEY_ALIASES = {
    "energy": "energies",
    "force": "forces",
    "virial": "virials",
}
_STORED_LABELS = {field: key for key, field in _LABEL_KEY_ALIASES.items()}


# Type alias covering every form the public API accepts.
_SystemLike = str | Path | dpdata.System | dpdata.LabeledSystem
_DataInput = _SystemLike | list[_SystemLike]
_NpySets = tuple[tuple[DPOSPath, int], ...]


def _get_source(system: dpdata.System) -> str | None:
    """Return the source path stored on a system, or None."""
    return getattr(system, _SOURCE_ATTR, None)


def _system_sets(system: dpdata.System) -> _NpySets:
    """Return the exact set order and frame counts used to load the geometry."""
    return getattr(system, _SETS_ATTR, ())


def _set_directories(root: Path) -> list[Path]:
    """List array sets in frame order, excluding files such as archives."""
    return sorted(folder for folder in root.glob("set.*") if folder.is_dir())


def _set_nframes(set_dir: Path) -> int | None:
    """Frame count of a deepmd/npy ``set.*`` directory.

    Read from the ``coord.npy`` header (memory-mapped, so no array data is
    loaded).  Returns ``None`` when the set has no ``coord.npy`` to count
    against.
    """
    coord = set_dir / "coord.npy"
    if not coord.is_file():
        return None
    return frame_count(DPOSPath(set_dir))


def _check_frame_parameters(
    shape: tuple[int, ...],
    count: int,
    width: int,
    source: str,
) -> None:
    if len(shape) != 2 or (width and shape[1] != width):
        raise DPADataError(
            f"{source} has shape {shape}, expected a 2-D array "
            f"with shape ({count}, {width or 'fparam_dim'})."
        )
    if shape[0] != count:
        raise DPADataError(f"{source} has {shape[0]} rows for {count} frames.")


def resolve_system_paths(patterns: Sequence[str | Path], label: str) -> list[Path]:
    """Expand string globs once, retaining literal paths and repeated matches."""
    systems = []
    for pattern in patterns:
        if isinstance(pattern, Path):
            systems.append(pattern)
            continue
        matches = sorted(_glob.glob(pattern))
        if not matches:
            raise ValueError(f"{label} pattern {pattern!r} resolved to 0 systems.")
        systems.extend(map(Path, matches))
    if not systems:
        raise ValueError(f"{label} resolved to 0 systems.")
    return systems


def data_selection(spec: str | Sequence[str | Path], label: str) -> DataSelection:
    """Discover systems under the same ordered input roots for all neural tasks."""
    patterns = [spec] if isinstance(spec, (str, Path)) else spec
    paths = resolve_system_paths(patterns, label)
    return DataSelection({"systems": [str(path) for path in paths]})


def training_selection(
    spec: str | Sequence[str | Path] | DataSelection, label: str, fparam_dim: int = 0
) -> DataSelection:
    """Use training discovery for log protection and condition checks."""
    selection = spec if isinstance(spec, DataSelection) else data_selection(spec, label)
    if not fparam_dim:
        return selection
    for system in selection.systems:
        # LMDB stores parameters per record. The bound task validates those
        # on decode, without opening a second cursor over all frames.
        if is_lmdb(system):
            continue
        directories = _set_directories(Path(system))
        if not directories:
            raise DPADataError(f"No set.* directories in {system}.")
        for folder in map(DPOSPath, directories):
            columns = SetColumns(folder, frame_count(folder), {})
            column = columns.column("fparam", must=False)
            if column is None:
                raise DPADataError(
                    f"fparam_dim={fparam_dim} but {folder}/fparam.npy is missing."
                )
            path, values = column
            _check_frame_parameters(
                values.shape,
                columns.nframes,
                fparam_dim,
                str(path),
            )
    return selection


def _column_source(system: dpdata.System, key: str) -> tuple[str, np.ndarray | None]:
    """Resolve the physical column and its optional in-memory representation.

    A literal energies.npy is a separate property. Only in its absence
    does dpdata's plural field refer to the energy.npy observations.
    """
    field = _LABEL_KEY_ALIASES.get(key, key)
    stored = _STORED_LABELS.get(field, key)
    if field not in system.data or (
        key != stored
        and any(
            (folder.path / f"{key}.npy").is_file() for folder, _ in _system_sets(system)
        )
    ):
        return key, None
    return stored, np.asarray(system.data[field])


def _column_batches(
    system: dpdata.System,
    keys: Collection[str],
    include: np.ndarray | None,
) -> Iterator[tuple[slice | np.ndarray, dict[str, np.ndarray]]]:
    """Align measured columns with the original frames of an in-memory system.

    The system's own arrays take precedence. Otherwise, each set supplies
    its own conditions and labels, which can be absent in neighboring sets.
    """
    nframes = len(system)
    arrays = {}
    missing = []
    for key in keys:
        _, values = _column_source(system, key)
        if values is None:
            missing.append(key)
            continue
        if not values.ndim or len(values) != nframes:
            raise DPADataError(
                f"Expected {key} for {nframes} frames, got shape {values.shape}."
            )
        arrays[key] = values
    folders = _system_sets(system) if missing else ()
    start = 0
    for directory, count in folders or ((None, nframes),):
        span = slice(start, start + count)
        start += count
        selected = None if include is None else include[span]
        if selected is not None and not selected.any():
            continue
        frames = span if selected is None else span.start + np.flatnonzero(selected)
        batch = {key: value[frames] for key, value in arrays.items()}
        if directory is not None:
            for key in missing:
                column = column_path(directory, key, must=False, names={})
                if column is not None:
                    values = column.load_numpy()
                    _check_frame_axis(Path(str(column)), values, count)
                    batch[key] = values if selected is None else values[selected]
        yield frames, batch
    if start != nframes:
        raise DPADataError(
            f"Expected {nframes} frames for the system, found {start} in {_get_source(system)}."
        )


def _check_frame_axis(path: Path, values: np.ndarray, count: int) -> None:
    """Check frame indices before reading or copying a set column."""
    flat = count == 1 and path.stem in {"coord", "box"}
    if not flat and values.shape[:1] != (count,):
        raise DPADataError(
            f"{path} must match the {count} coordinate frames, got shape {values.shape}"
        )


def _find_label_npys(system: dpdata.System, key: str) -> list[Path]:
    """Validate label headers against each coordinate set in loading order."""
    sets = _system_sets(system)
    paths = [folder.path / f"{key}.npy" for folder, _ in sets]
    if not any(path.is_file() for path in paths):
        return []
    for path, (_, count) in zip(paths, sets, strict=True):
        if not path.is_file():
            raise DPADataError(f"{path.parent} requires both coord.npy and {path.name}")
        _check_frame_axis(path, np.load(path, mmap_mode="r"), count)
    return paths


def _npy_types(path: Path) -> tuple[list[str], np.ndarray]:
    """Read the local element order without allowing dpdata to renumber types."""
    name_file = path / "type_map.raw"
    names = []
    if name_file.is_file():
        names = name_file.read_text().split()
        validate_type_map(names)
    types = np.loadtxt(path / "type.raw", ndmin=1)
    if types.ndim != 1 or not types.size:
        raise DPADataError(f"Expected one type per atom in {path / 'type.raw'}.")
    validate_atom_types(
        types, str(path / "type.raw"), len(names) or None, dtype=np.int64
    )
    return names, types.astype(np.int64)


def _physical_column(
    sets: _NpySets,
    key: str,
    shape: tuple[int, ...],
    ntypes: int | None,
    *,
    required: bool,
) -> np.ndarray | None:
    """A physical column, when present, must cover every coordinate set."""
    parts = []
    missing = None
    for directory, count in sets:
        file = column_path(directory, key, must=required, names={})
        if file is None:
            missing = directory
            continue
        # Eager concatenation must not hold a mapping open for every set.
        values = file.load_numpy()
        _check_frame_axis(Path(str(file)), values, count)
        if key == "real_atom_types":
            validate_atom_types(values, str(file), ntypes, dtype=np.int64)
        expected = (count, *shape)
        try:
            parts.append(values.reshape(expected))
        except ValueError as exc:
            raise DPADataError(
                f"Expected {file} with shape {expected}, got {values.shape}."
            ) from exc
    if not parts:
        return None
    if missing is not None:
        raise DPADataError(f"Missing {missing}/{key}.npy.")
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def _read_npy(path: Path) -> dpdata.System:
    """Read all physical columns in the same set and atom order."""
    names, types = _npy_types(path)
    atoms = len(types)
    directories = map(DPOSPath, _set_directories(path.resolve()))
    sets = tuple((directory, frame_count(directory)) for directory in directories)
    if not sets:
        raise DPADataError(f"No set.* directories in {path}.")

    # Use dpdata's field definitions, including registered extensions, without
    # handing the literal path back to a format reader for glob expansion.
    register_spin()
    nopbc = (path / "nopbc").is_file()
    data = {"orig": np.zeros(3, dtype=np.float64)}
    for field in dpdata.LabeledSystem.DTYPES:
        if not field.shape or field.shape[0] != Axis.NFRAMES:
            continue
        key = field.deepmd_name
        if nopbc and key == "box":
            continue
        shape = tuple(atoms if n == Axis.NATOMS else n for n in field.shape[1:])
        values = _physical_column(
            sets, key, shape, len(names) or None, required=key in {"coord", "box"}
        )
        if values is not None:
            data[field.name] = values

    if nopbc:
        data["nopbc"] = True
        data["cells"] = np.zeros((len(data["coords"]), 3, 3), dtype=np.float64)
    if not names:
        highest = int(types.max())
        mixed = data.get("real_atom_types")
        if mixed is not None and mixed.size:
            highest = max(highest, int(mixed.max()))
        names = [f"Type_{index}" for index in range(highest + 1)]
    if np.any(types < 0):
        # dpdata counts every static slot. Represent vacancies on its mixed
        # axis and use a complete placeholder population for the static axis.
        if not names:
            raise DPADataError(f"System {path} has no real atoms.")
        data.setdefault(
            "real_atom_types", np.broadcast_to(types, data["coords"].shape[:2])
        )
        types = np.zeros_like(types)
    data["atom_names"] = names
    data["atom_types"] = types
    data["atom_numbs"] = np.bincount(types, minlength=len(names)).tolist()
    reader = dpdata.LabeledSystem if "energies" in data else dpdata.System
    system = reader(data=data)
    setattr(system, _SETS_ATTR, sets)
    return system


def read_system(
    path: str, fmt: str, type_map: list[str] | None = None
) -> dpdata.System:
    """Read structures and available labels without retrying a malformed label."""
    try:
        if fmt in {"deepmd/npy", "deepmd/comp"}:
            system = _read_npy(Path(path))
        else:
            try:
                system = dpdata.LabeledSystem(path, fmt=fmt, type_map=type_map)
            except NotImplementedError:
                # Structure-only formats such as POSCAR do not implement labeled reads.
                system = dpdata.System(path, fmt=fmt, type_map=type_map)
        setattr(system, _SOURCE_ATTR, str(Path(path).resolve()))
        return system
    except (DataError, OSError, ValueError, IndexError, KeyError, RuntimeError) as exc:
        raise DPADataError(f"Failed to load {path!r} (fmt={fmt!r}): {exc}") from exc


def load_data(
    data: _DataInput,
    fmt: str | None = None,
) -> list[dpdata.System]:
    """
    Load structures in request order as a list of ``dpdata.System``.

    Parameters
    ----------
    data : str | Path | dpdata.System | dpdata.LabeledSystem | list
        - **str / Path** — a deepmd/npy system directory (or any path that
          dpdata can open).  If the string contains glob wildcards (``*``,
          ``?``) it is expanded and every match is loaded.
        - **dpdata.System / dpdata.LabeledSystem** — passed through as-is
          (no deep copy).
        - **list** — each element is processed recursively and the results
          are flattened into a single list.
    fmt : str, optional
        dpdata format string.  Defaults to ``"deepmd/npy"`` for paths;
        ignored when *data* is already a dpdata object.

    Returns
    -------
    list[dpdata.System]
        One ``dpdata.System`` (or ``LabeledSystem``) per resolved input.
    """
    load_fmt = fmt.lower() if fmt is not None else "deepmd/npy"
    if load_fmt == "deepmd/comp":
        load_fmt = "deepmd/npy"

    if isinstance(data, list):
        result: list[dpdata.System] = []
        for item in data:
            result.extend(load_data(item, fmt=fmt))
        return result

    if isinstance(data, str) and _glob.has_magic(data):
        matches = sorted(Path(p) for p in _glob.glob(data))
        if not matches:
            raise DPADataError(
                f"Glob pattern {data!r} matched no files or directories."
            )

        # Fail-fast: deepmd/npy (the default) only works on directories.
        if load_fmt == "deepmd/npy":
            non_dirs = [str(m) for m in matches if not m.is_dir()]
            if non_dirs:
                raise DPADataError(
                    f"Glob pattern {data!r} matched non-directory paths "
                    f"incompatible with fmt={load_fmt!r}: {non_dirs}. "
                    "Pass fmt= explicitly or load these separately."
                )

        result: list[dpdata.System] = []
        for match in matches:
            result.extend(load_data(match, fmt=fmt))
        return result

    if isinstance(data, (dpdata.System, dpdata.LabeledSystem)):
        return [data]

    path = str(data)
    if not Path(path).exists():
        raise DPADataError(f"Path does not exist: {path!r}")

    return [read_system(path, load_fmt)]


def _label_source(system: dpdata.System, key: str) -> np.ndarray | list[Path] | None:
    """Resolve a validated label name against explicit files and dpdata aliases."""
    stored, values = _column_source(system, key)
    if values is not None:
        return values
    return _find_label_npys(system, stored) or None


def load_dataset(data: _DataInput, label_key: str = "energy") -> list[dpdata.System]:
    """Return systems carrying the requested label in input order.

    Labels can be supplied by dpdata or by per-set NumPy arrays. Systems
    missing this label are reported and excluded. At least one labeled
    system is required.
    """
    label_name(label_key)
    validated = []
    missing = []
    for index, system in enumerate(load_data(data)):
        if _label_source(system, label_key) is not None:
            validated.append(system)
        else:
            missing.append(_get_source(system) or f"system[{index}]")
    if missing:
        _LOG.warning("Skipped systems missing label %r: %s", label_key, missing)
    if not validated:
        raise DPADataError(f"no valid systems found with label_key={label_key!r}.")
    return validated


def _normalize_label(values: np.ndarray) -> np.ndarray:
    """Represent a single scalar per frame as 1-D so (N,) and (N, 1) concatenate."""
    return values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values


def load_labels(
    systems: list[dpdata.System],
    target_key: str | list[str],
) -> np.ndarray:
    """Read labels in system order, stacking named scalar properties as columns."""
    keys = [target_key] if isinstance(target_key, str) else target_key
    if not keys or any(not key for key in keys) or len(set(keys)) != len(keys):
        raise DPADataError(f"Expected distinct, nonempty target names, got {keys!r}.")
    columns = []
    for key in keys:
        label_name(key)
        labels = []
        for system in systems:
            source = _label_source(system, key)
            if source is None:
                where = _get_source(system) or "the supplied system"
                raise DPADataError(
                    f"Label {key!r} not found in {where}. "
                    f"Available fields: {sorted(system.data)}."
                )
            if isinstance(source, np.ndarray):
                if not source.ndim or len(source) != len(system):
                    raise DPADataError(
                        f"Expected {key!r} for {len(system)} frames in "
                        f"{_get_source(system) or 'the supplied system'}, got {source.shape}."
                    )
                labels.append(_normalize_label(source))
            else:
                labels.extend(_normalize_label(np.load(path)) for path in source)
        if any(row.shape[1:] != labels[0].shape[1:] for row in labels):
            raise DPADataError(f"Inconsistent label widths for {key!r} across sets.")
        column = np.concatenate(labels)
        if isinstance(target_key, list) and column.ndim != 1:
            raise DPADataError(
                "Each named target in a list must provide one scalar per frame. "
                f"Got {column.shape} for {key!r}."
            )
        columns.append(column)
    return columns[0] if len(columns) == 1 else np.column_stack(columns)


def cell_volumes(cells: np.ndarray) -> np.ndarray:
    """Return absolute volumes in cubic angstroms for flattened or matrix cells."""
    return np.abs(np.linalg.det(cells.reshape(-1, 3, 3)))


def system_inputs(
    system: dpdata.System,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return flattened coordinates, optional cells and local species indices."""
    data = system.data
    coords = np.asarray(data["coords"]).reshape(len(system), -1)
    boxes = None
    if not data.get("nopbc", False):
        boxes = np.asarray(data["cells"]).reshape(len(system), 9)
        if not np.isfinite(boxes).all() or np.any(
            cell_volumes(boxes) < BOX_DET_TOLERANCE
        ):
            raise DPADataError(
                f"Expected finite, nondegenerate periodic cells in "
                f"{_get_source(system) or 'the supplied system'}. "
                "Mark isolated systems with nopbc."
            )
    return coords, boxes, system_types(system)
