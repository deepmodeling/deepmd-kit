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
    DPPath,
)
from dpa_adapt.conditions import (
    DPAConditionError,
    check_condition_values,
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

    from deepmd.infer import (
        DeepEval,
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


def _set_directories[T: (Path, DPPath)](root: T) -> list[T]:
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
    return frame_count(DPPath(str(set_dir)))


def _check_frame_parameters(
    shape: tuple[int, ...],
    count: int,
    width: int,
    source: str,
    error: type[DPADataError | DPAConditionError],
) -> None:
    if len(shape) != 2 or (width and shape[1] != width):
        raise error(
            f"{source} has shape {shape}, expected a 2-D array "
            f"with shape ({count}, {width or 'fparam_dim'})."
        )
    if shape[0] != count:
        raise error(f"{source} has {shape[0]} rows for {count} frames.")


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
    # A group inside an existing HDF5 file is a literal dataset path.
    # Filesystem globbing cannot see groups and can reinterpret their names.
    patterns = [spec] if isinstance(spec, str) else spec
    roots = [
        Path(p)
        if isinstance(p, str) and "#" in p and Path(p.partition("#")[0]).is_file()
        else p
        for p in patterns
    ]
    paths = resolve_system_paths(roots, label)
    return DataSelection({"systems": list(dict.fromkeys(map(str, paths)))})


def training_selection(
    spec: str | Sequence[str | Path] | DataSelection, label: str, fparam_dim: int = 0
) -> DataSelection:
    """Use training discovery for log protection, conditions and run identity."""
    selection = spec if isinstance(spec, DataSelection) else data_selection(spec, label)
    if not fparam_dim:
        return selection
    for system in selection.systems:
        # LMDB stores parameters per record. The bound task validates those
        # on decode, without opening a second cursor over all frames.
        if is_lmdb(system):
            continue
        directories = _set_directories(DPPath(system))
        if not directories:
            raise DPADataError(f"No set.* directories in {system}.")
        for folder in directories:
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
                DPADataError,
            )
    return selection


def _condition_batches(
    system: dpdata.System,
    keys: Collection[str] = ("fparam", "aparam", "charge_spin"),
) -> Iterator[tuple[slice, dict[str, np.ndarray]]]:
    """Align condition columns with dpdata's concatenated coordinate frames.

    Explicit arrays on the system take precedence. For the other fields,
    retain set boundaries so an absent file can select the model default
    independently of the neighboring sets.
    """
    nframes = len(system)
    arrays = {key: np.asarray(system.data[key]) for key in keys if key in system.data}
    for key, values in arrays.items():
        if not values.ndim or len(values) != nframes:
            raise DPADataError(
                f"Expected {key} for {nframes} frames, got shape {values.shape}."
            )
    missing = [key for key in keys if key not in arrays]
    folders = _system_sets(system) if missing else ()
    if not folders:
        yield slice(0, nframes), arrays
        return

    start = 0
    for directory, count in folders:
        frames = slice(start, start + count)
        batch = {key: value[frames] for key, value in arrays.items()}
        for key in missing:
            column = column_path(directory, key, must=False, names={})
            if column is not None:
                batch[key] = column.load_numpy()
        yield frames, batch
        start += count
    if start != nframes:
        raise DPADataError(
            f"Expected {nframes} frames for the system, found {start} in {_get_source(system)}."
        )


def frame_parameters(systems: list[dpdata.System], width: int) -> np.ndarray:
    """Read regressor conditions in frame order, retaining the input column order."""
    rows = []
    for index, system in enumerate(systems):
        source = _get_source(system) or f"system {index}"
        for frames, batch in _condition_batches(system, ("fparam",)):
            values = batch.get("fparam")
            if values is None:
                raise DPAConditionError(
                    f"A fit with fparam requires fparam.npy in {source} for "
                    f"frames {frames.start}:{frames.stop}."
                )
            name = f"fparam.npy in {source}"
            _check_frame_parameters(
                values.shape,
                frames.stop - frames.start,
                width,
                name,
                DPAConditionError,
            )
            check_condition_values(values, name)
            rows.append(values)
    return np.concatenate(rows)


def _descriptor_conditions(
    system: dpdata.System, model: DeepEval
) -> Iterator[tuple[slice, dict[str, np.ndarray]]]:
    """Read only the selected head's inputs and preserve the per-frame layout."""
    from deepmd.data.sampling import (
        frames_per_test_chunk,
        test_chunk_atoms,
    )
    from deepmd.evaluation.inputs import (
        condition_batches,
        model_conditions,
    )

    natoms = len(system.data["atom_types"])
    stride = frames_per_test_chunk(test_chunk_atoms(), natoms, has_hessian=False)
    # Embedding extraction accepts frame, atom and charge conditions.
    # Spin inputs belong to prediction and are outside the descriptor API.
    widths = {
        field.key: field.ndof * natoms if field.atomic else field.ndof
        for field in model_conditions(model)
        if field.key != "spin"
    }
    for frames, conditions in _condition_batches(system, widths):
        count = frames.stop - frames.start
        for key, values in conditions.items():
            width = widths[key]
            if values.size != count * width or (
                count > 1 and values.ndim > 1 and len(values) != count
            ):
                raise DPADataError(
                    f"Expected {key} with {count} frames of {width} values, "
                    f"got shape {values.shape}."
                )
            # The inference runtime shares writable NumPy buffers.
            conditions[key] = np.require(
                values.reshape(count, width), requirements=["C", "W"]
            )
        for span, chunk in condition_batches(
            conditions, count, uniform_charge_spin=model.requires_uniform_charge_spin
        ):
            for start in range(span.start, span.stop, stride):
                stop = min(span.stop, start + stride)
                yield (
                    slice(frames.start + start, frames.start + stop),
                    {
                        key: value[start - span.start : stop - span.start]
                        for key, value in chunk.items()
                    },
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
    """Resolve explicit file names before aliases and exclude structural metadata."""
    if key not in _LABEL_KEY_ALIASES:
        paths = _find_label_npys(system, key)
        if paths:
            return paths
    field = _LABEL_KEY_ALIASES.get(key, key)
    if field in system.data and field not in {
        "orig",
        "atom_types",
        "atom_names",
        "atom_numbs",
        "coords",
        "cells",
        "real_atom_types",
        "real_atom_names",
        "nopbc",
    }:
        return np.asarray(system.data[field])
    return None


def load_dataset(data: _DataInput, label_key: str = "energy") -> list[dpdata.System]:
    """Return systems carrying the requested label in input order.

    Labels can be supplied by dpdata or by per-set NumPy arrays. Systems
    missing this label are reported and excluded. At least one labeled
    system is required.
    """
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


def regression_targets(
    systems: list[dpdata.System],
    target_key: str | list[str] | None,
    labels: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Resolve one source of labels and flatten a single output for scikit-learn."""
    if target_key is not None:
        if labels is not None:
            raise ValueError("target_key and labels are mutually exclusive.")
        values = load_labels(systems, target_key)
    elif labels is not None:
        values = np.asarray(labels)
    else:
        raise ValueError("Either target_key or labels must be provided.")
    count = sum(map(len, systems))
    if values.ndim not in (1, 2) or len(values) != count or not values.shape[-1]:
        raise DPADataError(
            f"Expected a scalar or vector per frame for {count} frames, got {values.shape}."
        )
    return _normalize_label(values), 1 if values.ndim == 1 else values.shape[1]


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
