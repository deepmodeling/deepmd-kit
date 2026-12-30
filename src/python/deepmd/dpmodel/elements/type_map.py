# SPDX-License-Identifier: LGPL-3.0-or-later
"""Index mappings between atom type lists."""

import logging

log = logging.getLogger(__name__)


def type_indices(source: list[str], target: list[str]) -> list[int]:
    """Index source rows in target order, with negative indices for unseen types.

    A transfer can append one fresh row per target to its source table. The
    index ``i - len(target)`` then selects the fresh row for target ``i``.
    Quantities with no initializer, such as prescribed energies, instead
    leave those rows unassigned.
    """
    indices = {}
    for i, name in enumerate(source):
        indices.setdefault(name, i)
    return [indices.get(name, i - len(target)) for i, name in enumerate(target)]


def get_index_between_two_maps(
    old_map: list[str],
    new_map: list[str],
) -> tuple[list[int], bool]:
    """Return transfer indices and whether the target requires fresh rows."""
    indices = type_indices(old_map, new_map)
    missing = [name for name, i in zip(new_map, indices, strict=True) if i < 0]
    if missing:
        log.warning("Initializing parameters for unseen atom types %s.", missing)
    return indices, bool(missing)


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
