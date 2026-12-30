# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element identity in data, selected checkpoints and descriptor inputs."""

from __future__ import (
    annotations,
)

from typing import (
    TYPE_CHECKING,
)

import numpy as np

from dpa_adapt.data.errors import (
    DPADataError,
)

if TYPE_CHECKING:
    import dpdata


def read_checkpoint_type_map(
    pretrained: str,
    branch: str | None = None,
) -> list[str]:
    """Read the selected task's element order, inspecting the first task by default."""
    from deepmd.execution.checkpoint import (
        load_model_state,
        select_checkpoint_head,
    )
    from deepmd.pretrained import (
        resolve_model_path,
    )

    state = load_model_state(resolve_model_path(str(pretrained)))
    selected = select_checkpoint_head(state, branch if branch else 0)
    return list(selected.params["type_map"])


def data_type_map(system: dpdata.System) -> list[str]:
    """Return actual element names, excluding dpdata's generated Type_N names."""
    data = system.data
    names = list(data.get("real_atom_names", data.get("atom_names", [])))
    return [] if all(str(name).startswith("Type_") for name in names) else names


def remap_atom_types(
    atom_types: np.ndarray,
    system: dpdata.System,
    checkpoint: list[str],
    type_map: list[str] | None = None,
) -> np.ndarray:
    """Map the system's species into checkpoint order, preserving atom order."""
    if not checkpoint:
        return atom_types
    names = data_type_map(system)
    for elements, label in ((type_map, "type_map"), (names, "atom_names")):
        if elements:
            unsupported = [name for name in elements if name not in checkpoint]
            if unsupported:
                raise DPADataError(
                    f"Element(s) in {label} not supported by this checkpoint: "
                    f"{unsupported}. Checkpoint type_map: {checkpoint}."
                )
    local = names or type_map
    size = len(local or checkpoint)
    if atom_types.size and int(atom_types.max()) >= size:
        raise DPADataError(
            f"Atom type index {int(atom_types.max())} is out of range for "
            f"a type map of size {size}. Check type_map and atom_types."
        )
    if np.any(atom_types < -1):
        raise DPADataError("Only -1 may denote a virtual atom in mixed-type data.")
    if not local:
        return atom_types
    # A final sentinel preserves virtual atoms under NumPy's negative indexing.
    indices = [checkpoint.index(name) for name in local]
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
    ckpt_set = set(checkpoint_elements)
    unsupported = [e for e in data_elements if e not in ckpt_set]
    if unsupported:
        ckpt_repr = (
            f"{checkpoint_elements[:3]}...{checkpoint_elements[-1:]} "
            f"({len(checkpoint_elements)} elements)"
            if len(checkpoint_elements) > 8
            else str(checkpoint_elements)
        )
        raise ValueError(
            f"Element(s) in {label} are not covered by the checkpoint.\n"
            f"  {label} type_map: {data_elements}\n"
            f"  Unsupported elements: {unsupported}\n"
            f"  Checkpoint covers: {ckpt_repr}\n"
            "Use a checkpoint whose type_map includes these elements, "
            "or filter the data to remove unsupported elements."
        )
