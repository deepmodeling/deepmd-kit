# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element identity in data, selected checkpoints and descriptor inputs."""

from __future__ import (
    annotations,
)

from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.data.fields import (
    validate_atom_types,
)
from deepmd.dpmodel.elements.type_map import (
    source_rows_for_target_types,
)
from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    import os

    import dpdata


def validate_type_map(names: list[str]) -> None:
    """Require unique, nonempty names that survive a whitespace-delimited file."""
    if (
        not names
        or any(not isinstance(name, str) or name.split() != [name] for name in names)
        or len(set(names)) != len(names)
    ):
        raise DPADataError(
            f"Expected distinct element names without whitespace, got {names}."
        )


def read_checkpoint_type_map(
    pretrained: str | os.PathLike[str],
    branch: str | None = None,
) -> list[str]:
    """Read a supported model's element order, inspecting the first task by default.

    Accepts ``.pt``, ``.pt2`` and ``.pte`` models, registered names and
    unambiguous prefixes within those formats.
    """
    from deepmd.inspection import (
        inspect_model,
    )
    from deepmd.pretrained import (
        TORCH_MODEL_SUFFIXES,
        resolve_model_path,
    )

    path = resolve_model_path(pretrained, suffixes=TORCH_MODEL_SUFFIXES)
    if not path.endswith(TORCH_MODEL_SUFFIXES):
        raise ValueError(
            f"Unsupported model file {path!r}. Expected a .pt, .pt2 or .pte file."
        )
    tasks = inspect_model(Path(path), ("type-map",), head=branch or None)["tasks"]
    if not tasks:
        raise ValueError(f"No model task found in {path!r}.")
    return list(next(iter(tasks.values()))["type-map"])


def data_type_map(system: dpdata.System) -> list[str]:
    """Return actual element names, excluding dpdata's generated Type_N names."""
    data = system.data
    names = list(data.get("real_atom_names", data.get("atom_names", [])))
    return [] if all(str(name).startswith("Type_") for name in names) else names


def system_types(system: dpdata.System) -> np.ndarray:
    """Validate both type axes before using the species for selection or counting."""
    data = system.data
    frames, atoms, _ = data["coords"].shape

    def checked(key: str, shape: tuple[int, ...], names: list[str]) -> np.ndarray:
        types = np.asarray(data.get(key))
        if types.shape != shape:
            raise ValueError(f"{key} has shape {types.shape}, expected {shape}.")
        validate_atom_types(types, key, len(names) if names else None, dtype=np.int64)
        return types.astype(np.int64, copy=False)

    static = checked("atom_types", (atoms,), data.get("atom_names", []))
    if "real_atom_types" in data:
        return checked("real_atom_types", (frames, atoms), data_type_map(system))
    return static


def _element_indices(
    checkpoint: list[str],
    names: list[str],
    label: str,
    error: type[ValueError | DPADataError],
) -> list[int]:
    indices = source_rows_for_target_types(checkpoint, names)
    missing = [name for name, i in zip(names, indices, strict=True) if i < 0]
    if missing:
        raise error(
            f"Element(s) in {label} not supported by the target type map "
            f"{checkpoint}: {missing}."
        )
    return indices


def remap_atom_types(
    atom_types: np.ndarray,
    names: list[str],
    checkpoint: list[str],
    type_map: list[str] | None = None,
) -> np.ndarray:
    """Map the system's species into checkpoint order, preserving atom order."""
    if not checkpoint:
        return atom_types
    indices = []
    if type_map:
        indices = _element_indices(checkpoint, type_map, "type_map", DPADataError)
    if names:
        indices = _element_indices(checkpoint, names, "atom_names", DPADataError)
    size = len(indices or checkpoint)
    try:
        validate_atom_types(atom_types, "Atom types", size, dtype=np.int64)
    except ValueError as exc:
        raise DPADataError(f"Atom type index out of range or invalid. {exc}") from exc
    atom_types = atom_types.astype(np.int64, copy=False)
    if not indices:
        return atom_types
    # A final sentinel preserves virtual atoms under NumPy's negative indexing.
    return np.asarray([*indices, -1], dtype=np.int64)[atom_types]


def read_data_type_map_union(systems: list) -> list[str]:
    """Read ``atom_names`` from every system and return the union.

    Each system may declare a subset of elements (different dopants per
    formula).  The union covers all elements present across the dataset.

    Parameters
    ----------
    systems : list[dpdata.System]
        Systems to scan for element names.

    Returns
    -------
    list[str]
        Sorted union of all element symbols appearing in any system.
    """
    elems = {str(name) for sys in systems for name in data_type_map(sys) if name}
    if not elems:
        raise ValueError(
            "No atom_names found in any system. "
            "Ensure data has been loaded with dpdata correctly."
        )
    return sorted(elems)


def validate_type_map_subset(
    data_elements: list[str],
    checkpoint_elements: list[str],
    *,
    label: str = "data",
) -> None:
    """Raise ``ValueError`` if *data_elements* is not a subset of *checkpoint_elements*.

    Parameters
    ----------
    data_elements : list[str]
        Element symbols appearing in the data (typically from
        ``read_data_type_map_union``).
    checkpoint_elements : list[str]
        Element symbols covered by the checkpoint (from
        ``read_checkpoint_type_map``).
    label : str
        Human-readable label for the error message (e.g. ``"OER data"``).

    Raises
    ------
    ValueError
        If any data element is not in the checkpoint type_map.
    """
    _element_indices(checkpoint_elements, data_elements, label, ValueError)
