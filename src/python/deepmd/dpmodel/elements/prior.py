# SPDX-License-Identifier: LGPL-3.0-or-later
"""Element features for the periodic-table prior.

For new models, ``element_prior`` standardizes eight columns over all 118
elements before selecting rows in ``type_map`` order. These features are
period, group, covalent radius, log atomic number and the occupations of
the valence ``s``, ``p``, ``d`` and ``f`` subshells. La-Lu and Ac-Lr use group 3.
Optional padding appends a zero row. Saved priors retain their recorded values.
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

from deepmd.dpmodel.elements import (
    PERIODIC_TABLE,
    atomic_number,
)
from deepmd.dpmodel.elements.configuration import (
    subshell_occupations,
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
    """Return the IUPAC group, assigning all lanthanides and actinides to 3."""
    period = _period_of_z(z)
    if period == 1:
        return 1 if z == 1 else 18
    position = z - _PERIOD_LAST_Z[period - 2]
    if position <= 2:
        return position
    if period <= 3:
        return position + 10
    if period >= 6:
        return max(3, position - 14)
    return position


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
