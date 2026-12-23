# SPDX-License-Identifier: LGPL-3.0-or-later
# data/loader.py
#
# Polymorphic entry point: normalises str / Path / glob / dpdata objects
# into a flat list[dpdata.System].  Disk I/O and format detection are
# delegated to dpdata.

from __future__ import (
    annotations,
)

import glob as _glob
from pathlib import (
    Path,
)

import dpdata
import numpy as np

from dpa_adapt.data.errors import (
    DPADataError,
)

_SOURCE_ATTR = "_dpa_source"

# Backward-compat key aliases: old code used "energy"/"force" but dpdata
# stores them as "energies"/"forces".  Single source of truth — all other
# modules import from here.
_LABEL_KEY_ALIASES = {
    "energy": "energies",
    "force": "forces",
}


def _resolve_label_key(key: str) -> str:
    """Map legacy label keys to dpdata's canonical names."""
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
    return int(np.load(str(coord), mmap_mode="r").shape[0])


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
