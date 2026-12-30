# SPDX-License-Identifier: LGPL-3.0-or-later
# data/type_map.py
#
# Automatic type_map resolution: read from checkpoint, union from data,
# validate subsets.  Users should never need to touch ``_extra_state``.

from __future__ import (
    annotations,
)


def read_checkpoint_type_map(
    pretrained: str,
    branch: str | None = None,
) -> list[str]:
    """Read the selected task's element order, inspecting the first task by default."""
    from deepmd.pretrained.registry import (
        resolve_model_source,
    )
    from deepmd.pt_expt.checkpoint import (
        load_model_state,
        select_checkpoint_head,
    )

    state = load_model_state(resolve_model_source(str(pretrained)))
    _, script, name = select_checkpoint_head(state, branch if branch else 0)
    params = script if name is None else script["model_dict"][name]
    return list(params["type_map"])


def _is_placeholder_type_map(names: list[str] | tuple[str, ...]) -> bool:
    """Return ``True`` if *names* is dpdata's all-``Type_N`` placeholder map.

    dpdata invents ``Type_0``, ``Type_1``, ... when the source data had no
    ``type_map.raw``.  Such a map carries no real element identity, so callers
    treat it as "no atom_names" and fall back to raw atom indices.  Shared by
    ``read_data_type_map_union`` here and ``_read_data_type_map`` in
    ``finetuner`` so both apply the same rule.
    """
    return bool(names) and all(str(n).startswith("Type_") for n in names)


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
    elems: set[str] = set()
    for sys in systems:
        names = sys.data.get("atom_names", [])
        # Skip dpdata's all-"Type_N" placeholder maps so callers fall back to
        # raw atom indices instead of rejecting valid data as unsupported
        # elements (consistent with _read_data_type_map in finetuner.py).
        if _is_placeholder_type_map(names):
            continue
        for name in names:
            if name:
                elems.add(str(name))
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
