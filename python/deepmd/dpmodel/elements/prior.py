# SPDX-License-Identifier: LGPL-3.0-or-later
"""Periodic-table descriptors that give every element type a smooth prior.

The eight descriptors place an element on the axes that decide its chemistry:
its period and group, its covalent radius, the logarithm of its atomic number,
and the occupations of its valence ``s``, ``p``, ``d`` and ``f`` subshells.
They vary continuously along the table, so a model that reads them can share
strength between neighbouring elements instead of learning every type from the
data alone.

The descriptors are deliberately independent of any data set: they are a
function of the element symbol and of published tables only, which makes a
model built from them reproducible from its ``type_map``.
"""

from __future__ import (
    annotations,
)

from functools import (
    cache,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from deepmd.config.preset_data import (
    PERIODIC_TABLE,
)
from deepmd.dpmodel.elements.radii import (
    COVALENT_RADII,
)

if TYPE_CHECKING:
    from collections.abc import (
        Sequence,
    )

#: Column order of :func:`element_descriptors`.
ELEMENT_PRIOR_FEATURES: tuple[str, ...] = (
    "period",
    "group",
    "r_cov",
    "log_Z",
    "val_s",
    "val_p",
    "val_d",
    "val_f",
)

#: Atomic number of the last element of each period.
_PERIOD_LAST_Z: tuple[int, ...] = (2, 10, 18, 36, 54, 86, 118)
#: Atomic number of the first element of every period beyond the first.
_PERIOD_FIRST_Z: dict[int, int] = {2: 3, 3: 11, 4: 19, 5: 37, 6: 55, 7: 87}


def atomic_number(element: str) -> int:
    """Return the atomic number of an element symbol.

    Parameters
    ----------
    element
        Element symbol.

    Returns
    -------
    int
        Atomic number, from one for hydrogen.

    Raises
    ------
    ValueError
        If the symbol is not an element of the periodic table.
    """
    try:
        return PERIODIC_TABLE.index(element) + 1
    except ValueError as error:
        raise ValueError(
            f"Unknown chemical element symbol {element!r}; expected a periodic-table symbol."
        ) from error


def period_of(element: str) -> int:
    """Return the period of an element symbol."""
    return _period_of_z(atomic_number(element))


def _period_of_z(z: int) -> int:
    """Return the period of an atomic number."""
    for period, last in enumerate(_PERIOD_LAST_Z, 1):
        if z <= last:
            return period
    raise ValueError(f"Atomic number {z} is outside the periodic table")


def _group_of_z(z: int) -> int:
    """Return the group of an atomic number.

    Main-group, transition and post-transition elements take their IUPAC
    group. The fifteen lanthanides and the fifteen actinides carry group 3, the
    group of the column they are placed under, so the descriptor stays
    continuous across the f block instead of leaving those elements undefined.
    """
    period = _period_of_z(z)
    if period == 1:
        return 1 if z == 1 else 18
    index = z - _PERIOD_FIRST_Z[period]
    if index < 2:
        return index + 1
    index -= 2
    if period in (6, 7):
        if index < 15:
            return 3
        index -= 15
        if index < 9:
            return index + 4
        index -= 9
        return index + 13
    if period in (4, 5):
        if index < 10:
            return index + 3
        index -= 10
        return index + 13
    return index + 13


def subshell_occupations(element: str) -> dict[tuple[int, str], int]:
    """Return the ground-state electron count of every subshell of an element.

    Parameters
    ----------
    element
        Element symbol.

    Returns
    -------
    dict[tuple[int, str], int]
        Electron count keyed by ``(principal quantum number, subshell letter)``.
        A subshell absent from the ground-state configuration is missing.

    Notes
    -----
    The configuration table stores two entries per spatial orbital, one per
    spin, so the electrons of an orbital are the ``+1`` entries of its pair.
    """
    from deepmd.dpmodel.elements.configuration import (
        conf_keys,
        electronic_configuration_embedding,
        lett_to_ln,
    )

    vector = electronic_configuration_embedding[element]
    occupations: dict[tuple[int, str], int] = {}
    offset = 0
    for key in conf_keys:
        width = 2 * (2 * lett_to_ln[key[1]] + 1)
        pairs = np.asarray(vector[offset : offset + width]).reshape(-1, 2)
        occupations[key] = int(np.count_nonzero(pairs == 1))
        offset += width
    if offset != np.shape(vector)[0]:
        raise ValueError(
            f"Configuration of {element!r} holds {np.shape(vector)[0]} entries, "
            f"expected {offset}"
        )
    return occupations


def valence_occupations(element: str) -> tuple[int, int, int, int]:
    """Return the ``(s, p, d, f)`` valence electrons of an element.

    The valence shell is the period's own shell: ``s`` and ``p`` of the
    period's principal quantum number, ``d`` of the shell below it and ``f`` of
    the shell below that. Elements without a valence subshell report zero.

    Parameters
    ----------
    element
        Element symbol.

    Returns
    -------
    tuple[int, int, int, int]
        Electron counts of the valence ``s``, ``p``, ``d`` and ``f`` subshells.
    """
    period = period_of(element)
    occupations = subshell_occupations(element)
    counts = (
        occupations.get((period, "s"), 0),
        occupations.get((period, "p"), 0),
        occupations.get((period - 1, "d"), 0),
        occupations.get((period - 2, "f"), 0),
    )
    return counts


def element_descriptors(type_map: Sequence[str]) -> np.ndarray:
    """Return the eight descriptors of every element of a type map.

    Parameters
    ----------
    type_map
        Element symbols; the index in this list is the ``atype`` value.

    Returns
    -------
    np.ndarray
        Descriptors in the order of :data:`ELEMENT_PRIOR_FEATURES`, with shape
        ``(len(type_map), 8)`` in float64.

    Raises
    ------
    ValueError
        If a symbol is not an element of the periodic table.
    """
    rows = []
    for element in type_map:
        z = atomic_number(element)
        rows.append(
            (
                float(_period_of_z(z)),
                float(_group_of_z(z)),
                float(COVALENT_RADII[z - 1]),
                float(np.log(z)),
                *map(float, valence_occupations(element)),
            )
        )
    return np.asarray(rows, dtype=np.float64).reshape(
        len(type_map), len(ELEMENT_PRIOR_FEATURES)
    )


def standardize_descriptors(
    descriptors: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize descriptor columns over the elements of a type map.

    Parameters
    ----------
    descriptors
        Descriptor matrix with shape ``(n_types, 8)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Standardized descriptors, the per-column mean and the per-column scale,
        the last two with shape ``(8,)``. A column without spread keeps unit
        scale, so its standardized values are exactly zero.
    """
    mean = descriptors.mean(axis=0)
    scale = descriptors.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    return (descriptors - mean) / scale, mean, scale


@cache
def _periodic_table_prior() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return standardize_descriptors(element_descriptors(PERIODIC_TABLE))


def element_prior(
    type_map: Sequence[str], *, padding: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select standardized rows and the statistics of the full periodic table.

    Parameters
    ----------
    type_map
        Element symbols in model type order.
    padding
        Appends a zero row after standardization for the padding type.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Features with shape (ntypes + padding, 8), column means and scales.
        Each model owns its arrays independently of the cached table.
    """
    table, mean, scale = _periodic_table_prior()
    indices = [atomic_number(symbol) - 1 for symbol in type_map]
    features = table[indices]
    if padding:
        features = np.pad(features, ((0, 1), (0, 0)))
    return features, mean.copy(), scale.copy()
