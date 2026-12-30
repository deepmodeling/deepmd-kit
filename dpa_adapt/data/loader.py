# SPDX-License-Identifier: LGPL-3.0-or-later
"""Read dpdata systems, their DeePMD labels and frame conditions."""

from __future__ import (
    annotations,
)

import glob as _glob
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import dpdata
import numpy as np

from deepmd.data.columns import (
    SetColumns,
    frame_count,
)
from deepmd.utils.path import (
    DPPath,
)
from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
        Iterator,
    )

    from deepmd.infer import (
        DeepEval,
    )

_SOURCE_ATTR = "_dpa_source"

# dpdata uses plural field names for energies and forces.
_LABEL_KEY_ALIASES = {
    "energy": "energies",
    "force": "forces",
}


def _resolve_label_key(key: str) -> str:
    """Map DeePMD labels to dpdata field names."""
    return _LABEL_KEY_ALIASES.get(key, key)


# Type alias covering every form the public API accepts.
_SystemLike = str | Path | dpdata.System | dpdata.LabeledSystem
_DataInput = _SystemLike | list[_SystemLike]


def _get_source(system: dpdata.System) -> str | None:
    """Return the source path stored on a system, or None."""
    return getattr(system, _SOURCE_ATTR, None)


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
    source = _get_source(system)
    folders = sorted(Path(source).glob("set.*")) if source and missing else []
    if not folders:
        yield slice(0, nframes), arrays
        return

    start = 0
    for folder in folders:
        directory = DPPath(str(folder))
        count = frame_count(directory)
        frames = slice(start, start + count)
        columns = SetColumns(directory, count, {})
        batch = {key: value[frames] for key, value in arrays.items()}
        for key in missing:
            column = columns.column(key, must=False)
            if column is not None:
                batch[key] = column[1]
        yield frames, batch
        start += count
    if start != nframes:
        raise DPADataError(
            f"Expected {nframes} frames for the system, found {start} in {source}."
        )


def _descriptor_conditions(
    system: dpdata.System, model: DeepEval
) -> Iterator[tuple[slice, dict[str, np.ndarray]]]:
    """Read only the selected head's inputs and preserve the per-frame layout."""
    from deepmd.infer.inputs import (
        model_conditions,
    )

    natoms = len(system.data["atom_types"])
    widths = {
        key: width * natoms if atomic else width
        for key, width, atomic, _ in model_conditions(model)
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
            conditions[key] = np.require(values, requirements=["C", "W"])
        yield frames, conditions


def _find_label_npys(source: str | Path, key: str) -> list[Path]:
    """Validate label headers against each coordinate set in loading order."""
    paths = [
        folder / f"{key}.npy"
        for folder in sorted(Path(source).glob("set.*"))
        if folder.is_dir()
    ]
    if not any(path.is_file() for path in paths):
        return []
    labels = []
    for path in paths:
        count = _set_nframes(path.parent)
        if count is None and not path.exists():
            continue
        if count is None or not path.is_file():
            raise DPADataError(f"{path.parent} requires both coord.npy and {path.name}")
        shape = np.load(path, mmap_mode="r").shape
        if not shape or shape[0] != count:
            raise DPADataError(
                f"{path} must match the {count} coordinate frames, got shape {shape}"
            )
        labels.append(path)
    return labels


def load_data(
    data: _DataInput,
    fmt: str | None = None,
) -> list[dpdata.System]:
    """
    Normalise arbitrary data input into a flat list of ``dpdata.System``.

    This is the single polymorphic entry point for all data in dpa_adapt.
    Every internal consumer receives its data through this function so that
    disk-access logic lives in exactly one place.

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

    # 1. List → recurse and flatten
    if isinstance(data, list):
        result: list[dpdata.System] = []
        for item in data:
            result.extend(load_data(item, fmt=fmt))
        return result

    # 2. Glob string → expand, then recurse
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

    # 3. dpdata object → pass through (no copy)
    if isinstance(data, (dpdata.System, dpdata.LabeledSystem)):
        return [data]

    # 4. str / Path → delegate to dpdata
    path = str(data)
    if not Path(path).exists():
        raise DPADataError(f"Path does not exist: {path!r}")

    if load_fmt == "deepmd/npy":
        _find_label_npys(path, "energy")

    # Try labeled first so that training labels are preserved when present.
    try:
        system: dpdata.System = dpdata.LabeledSystem(path, fmt=load_fmt)
    except Exception:
        try:
            system = dpdata.System(path, fmt=load_fmt)
        except Exception as exc:
            raise DPADataError(
                f"Failed to load {path!r} via dpdata (fmt={load_fmt!r}): {exc}"
            ) from exc

    # Stamp source path so downstream consumers (e.g. cv formula extraction)
    # can recover the original filesystem location.
    setattr(system, _SOURCE_ATTR, str(Path(path).resolve()))

    return [system]


def load_labels(
    systems: list[dpdata.System],
    target_key: str | list[str],
) -> np.ndarray:
    """Read labels in system order, stacking named scalar properties as columns."""
    keys = [target_key] if isinstance(target_key, str) else target_key
    columns = []
    for key in keys:
        resolved = _resolve_label_key(key)
        labels = []
        for system in systems:
            if resolved in system.data:
                labels.append(np.asarray(system.data[resolved]))
                continue
            source = _get_source(system)
            paths = _find_label_npys(source, resolved) if source else []
            if not paths:
                raise DPADataError(
                    f"Label {key!r} not found in {source or 'the supplied system'}. "
                    f"Available fields: {sorted(system.data)}."
                )
            labels.extend(np.load(path) for path in paths)
        columns.append(np.concatenate(labels))
    return columns[0] if len(columns) == 1 else np.column_stack(columns)


def system_inputs(
    system: dpdata.System,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return flattened coordinates, optional cells and local species indices."""
    data = system.data
    coords = np.asarray(data["coords"]).reshape(len(system), -1)
    boxes = np.asarray(data["cells"]).reshape(len(system), 9)
    if data.get("nopbc", False) or np.allclose(boxes, 0):
        boxes = None
    return coords, boxes, np.asarray(data["atom_types"])
