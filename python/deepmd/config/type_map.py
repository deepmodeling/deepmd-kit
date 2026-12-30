# SPDX-License-Identifier: LGPL-3.0-or-later
"""Index mappings between atom type lists."""

import logging

log = logging.getLogger(__name__)


def get_index_between_two_maps(
    old_map: list[str],
    new_map: list[str],
) -> tuple[list[int], bool]:
    """Returns the mapping index of types in new_map to those in the old_map.

    Parameters
    ----------
    old_map : list[str]
        The old list of atom type names.
    new_map : list[str]
        The new list of atom type names.

    Returns
    -------
    index_map: list[int]
        List contains `len(new_map)` indices, where `index_map[i]` is the index of `new_map[i]` in `old_map`.
        If `new_map[i]` is not in the `old_map`, the index will be `i - len(new_map)`.
    has_new_type: bool
        Whether there are unseen types in the new type_map.
        If True, some type related params in the model, such as statistics, need to be extended
        to have a length of `len(old_map) + len(new_map)` in the type related dimension.
        Then positive indices from 0 to `len(old_map) - 1` will select old params of types in `old_map`,
        while negative indices from `-len(new_map)` to -1 will select new params of types in `new_map`.
    """
    missing_type = [i for i in new_map if i not in old_map]
    has_new_type = False
    if len(missing_type) > 0:
        has_new_type = True
        log.warning(
            f"These types are not in the pretrained model and related params will be randomly initialized: {missing_type}."
        )
    index_map = []
    for ii, t in enumerate(new_map):
        index_map.append(old_map.index(t) if t in old_map else ii - len(new_map))
    return index_map, has_new_type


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


def map_atom_exclude_types(
    atom_exclude_types: list[int],
    remap_index: list[int],
) -> list[int]:
    """Return the remapped atom_exclude_types according to remap_index.

    Parameters
    ----------
    atom_exclude_types : list[int]
        Exclude the atomic contribution of the given types.
    remap_index : list[int]
        The indices in the old type list that correspond to the types in the new type list.

    Returns
    -------
    remapped_atom_exclude_types: list[int]
        Remapped atom_exclude_types that only keeps the types in the new type list.

    """
    remapped_atom_exclude_types = [
        remap_index.index(i) for i in atom_exclude_types if i in remap_index
    ]
    return remapped_atom_exclude_types


def map_pair_exclude_types(
    pair_exclude_types: list[tuple[int, int]],
    remap_index: list[int],
) -> list[tuple[int, int]]:
    """Return the remapped atom_exclude_types according to remap_index.

    Parameters
    ----------
    pair_exclude_types : list[tuple[int, int]]
        Exclude the pair of atoms of the given types from computing the output
        of the atomic model.
    remap_index : list[int]
        The indices in the old type list that correspond to the types in the new type list.

    Returns
    -------
    remapped_pair_exclude_typess: list[tuple[int, int]]
        Remapped pair_exclude_types that only keeps the types in the new type list.

    """
    remapped_pair_exclude_typess = [
        (remap_index.index(pair[0]), remap_index.index(pair[1]))
        for pair in pair_exclude_types
        if pair[0] in remap_index and pair[1] in remap_index
    ]
    return remapped_pair_exclude_typess
