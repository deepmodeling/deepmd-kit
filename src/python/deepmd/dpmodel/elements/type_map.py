# SPDX-License-Identifier: LGPL-3.0-or-later
"""Index mappings between atom type lists."""

import array_api_compat

from deepmd.tensors.array_api import (
    Array,
    xp_take_rows,
)


def validate_type_map(type_map: list[str]) -> None:
    """Require an unambiguous correspondence between names and row indices."""
    if not type_map or len(set(type_map)) != len(type_map):
        raise ValueError(f"type_map must be nonempty and unique, got {type_map!r}.")


def source_rows_for_target_types(source: list[str], target: list[str]) -> list[int]:
    """Index source rows in target order, with negative indices for unseen types.

    A transfer can append one fresh row per target to its source table. The
    index ``i - len(target)`` then selects the fresh row for target ``i``.
    Quantities with no initializer, such as prescribed energies, instead
    leave those rows unassigned.
    """
    indices = {name: i for i, name in enumerate(source)}
    if not source or len(indices) != len(source):
        raise ValueError("A unique source type map is required for fine-tuning.")
    validate_type_map(target)
    return [indices.get(name, i - len(target)) for i, name in enumerate(target)]


def transfer_rows_and_has_new_types(
    old_map: list[str],
    new_map: list[str],
) -> tuple[list[int], bool]:
    """Return transfer indices and whether the target requires fresh rows."""
    indices = source_rows_for_target_types(old_map, new_map)
    return indices, any(i < 0 for i in indices)


def remap_type_rows(value: Array, remap_index: list[int]) -> Array:
    """Select rows in target order, including appended rows for unseen types.

    Negative indices refer to rows at the end of the extended source table.
    Convert them to nonnegative indices for the device gather.
    """
    xp = array_api_compat.array_namespace(value)
    indices = xp.asarray(
        [i if i >= 0 else i + value.shape[0] for i in remap_index],
        dtype=xp.int64,
        device=array_api_compat.device(value),
    )
    return xp_take_rows(value, indices)


def map_atom_ener(
    atom_ener: list[float | None], remap_index: list[int]
) -> list[float | None]:
    """Reorder the prescribed atomic energies, leaving unseen types unspecified."""
    return [atom_ener[i] if 0 <= i < len(atom_ener) else None for i in remap_index]


def resolve_atom_ener(
    source: list[float | None] | None,
    target: dict,
    types: list[str],
    indices: list[int] | None,
) -> list[float | None] | None:
    """Resolve explicit target references or inherit them in target type order.

    A single prescribed energy enables subtraction at the zero descriptor for
    every type in a shared fitting network. Dropping the last reference thus
    changes the energy of the remaining types and requires an explicit choice.
    """
    if "atom_ener" in target:
        values = target["atom_ener"]
        if values is None or (
            isinstance(values, list) and len(values) in (0, len(types))
        ):
            return values or []
        # A copied source script can retain its full list when the target
        # changes size. Only a target-sized list can override it.
        if indices is None or values != source:
            raise ValueError(
                f"Expected atom_ener to have one entry per target type {types} "
                f"or be empty, got {values}."
            )
    if not source or indices is None:
        return source
    mapped = map_atom_ener(source, indices)
    if any(x is not None for x in source) and all(x is None for x in mapped):
        raise ValueError(
            f"Mapping atom_ener to {types} drops every prescribed energy and "
            "would disable subtraction at the zero descriptor for the shared "
            "fitting network. Set fitting_net.atom_ener explicitly in the "
            "target order or use [] to disable subtraction."
        )
    return mapped


def _retained_indices(remap_index: list[int]) -> dict[int, int]:
    """Map each surviving source type to its first target position."""
    target = {}
    for new, old in enumerate(remap_index):
        if old >= 0:
            target.setdefault(old, new)
    return target


def map_atom_exclude_types(
    atom_exclude_types: list[int],
    remap_index: list[int],
) -> list[int]:
    """Retain exclusions for surviving types and express them in target order."""
    target = _retained_indices(remap_index)
    return [target[i] for i in atom_exclude_types if i in target]


def map_pair_exclude_types(
    pair_exclude_types: list[tuple[int, int]],
    remap_index: list[int],
) -> list[tuple[int, int]]:
    """Retain a pair exclusion only when both types occur in the target."""
    target = _retained_indices(remap_index)
    return [
        (target[i], target[j])
        for i, j in pair_exclude_types
        if i in target and j in target
    ]
